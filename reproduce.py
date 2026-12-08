"""Portable entry point for the byte-pinned Stage 7 evaluation, without Git."""
import argparse
import ast
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import urlopen

from src import data

MANIFEST = Path('release-inputs.json')
FREEZE = Path('configs/stage7_frozen_v2.json')
ACN = Path('configs/stage1_jpl_audit.json')
PROTOCOL = Path('configs/stage2_protocol_v1.json')
OPT = Path('configs/stage7_optimization_v2.proposed.json')
BASELINE = Path('results/stage8_heldout_v1')
SPLITS = ('train', 'validation')
ABS_TOL = 1e-8
REL_TOL = 1e-11


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    hasher = sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(part)
    return hasher.hexdigest()


def verify(path, expected):
    require(path.is_file(), f'Missing input: {path}')
    require(digest(path) == expected, f'SHA-256 mismatch: {path}')


def release():
    manifest = data.load(MANIFEST)
    require(manifest['source_commit'] == 'eb22a9a033702ab4832bef9b93b175f76703491e',
            'Unexpected frozen source identity')
    for name, expected in manifest['files_sha256'].items():
        verify(Path(name), expected)
    freeze = data.load(FREEZE)
    require(freeze['record']=='D018' and freeze['test_authorized'] is True,
            'Approved evaluation scope required')
    for name, expected in freeze['execution_source_sha256'].items():
        verify(Path(name), expected)
    # The original freeze also names internal governance documents and a legacy
    # requirements file. They are not execution inputs in the release adapter.
    for path in (ACN,PROTOCOL,OPT):
        verify(path, freeze['immutable_input_sha256'][str(path)])
    for group in freeze['checkpoints'].values():
        for row in group:
            verify(Path(row['path']),row['sha256'])
    require(len(freeze['jobs'])==57 and sum(map(len,freeze['checkpoints'].values()))==25,
            'Unexpected case or checkpoint count')
    return manifest,freeze


def originals(manifest, acquire=False):
    for entry in manifest['source_files']:
        target = Path(entry['path'])
        if acquire and not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=target.parent,prefix='download-') as temp:
                candidate = Path(temp)/target.name
                with urlopen(entry['url'],timeout=30) as response, candidate.open('xb') as stream:
                    shutil.copyfileobj(response,stream)
                require(candidate.stat().st_size==entry['bytes'],f'Unexpected size at {entry["url"]}')
                verify(candidate,entry['sha256'])
                with candidate.open('rb') as src, target.open('xb') as dst:
                    shutil.copyfileobj(src,dst)
        verify(target,entry['sha256'])
        require(target.stat().st_size==entry['bytes'],f'Source size mismatch: {target}')


def build_cache(manifest, freeze):
    """Rebuild only the train/validation JSON using frozen parser primitives."""
    cfg,proto = data.load(ACN),data.load(PROTOCOL)
    topology = Path(cfg['topology']['path'])
    verify(topology,cfg['topology']['sha256'])
    ports = sorted({item.value for item in ast.walk(ast.parse(topology.read_bytes()))
                    if isinstance(item,ast.Constant) and isinstance(item.value,str)
                    and re.fullmatch(data.LOT_PATTERN,item.value)})
    require(len(ports)==proto['port_count'],'Unexpected topology')
    ids = {port:i for i,port in enumerate(ports)}
    ranges = {split:data.bounds(cfg,split) for split in SPLITS}
    rows = {split:[] for split in SPLITS}
    for source in cfg['inputs']:
        source_path=Path(source['path'])
        verify(source_path,source['sha256'])
        with gzip.open(source_path,'rb') as stream:
            for outlet,key,arrival,deadline,target in data.screen(stream,(ranges['train'][0],ranges['validation'][1])):
                if outlet not in ids:
                    continue
                split = 'train' if arrival<ranges['train'][1] else 'validation'
                if deadline<=ranges[split][1]:
                    rows[split].append(data.Session(key,ids[outlet],arrival,deadline,target))
    payload = {'policy':'train_validation_only','freeze_receipt_sha256':manifest['stage2_receipt_sha256'],
               'ports':ports,'traces':{}}
    audit=data.load(data.AUDIT)['splits']
    known=set()
    for split in SPLITS:
        selected=sorted(rows[split],key=lambda row:(row.arrival,row.port,row.key))
        keys=data.validate_trace(data.Trace(split,*ranges[split],tuple(ports),tuple(selected)))
        require(not (known & keys) and len(keys)==audit[split]['eligible_rows'],f'Audit mismatch: {split}')
        known|=keys
        payload['traces'][split]=[asdict(row) for row in selected]
    content=(json.dumps(payload,separators=(',',':'))+'\n').encode()
    expected=freeze['immutable_input_sha256'][str(data.CACHE)]
    require(sha256(content).hexdigest()==expected,'Rebuilt train/validation artifact differs from frozen bytes')
    if data.CACHE.exists():
        verify(data.CACHE,expected)
    else:
        data.CACHE.parent.mkdir(parents=True,exist_ok=True)
        with data.CACHE.open('xb') as stream:
            stream.write(content)
    print(f'Byte-identical train/validation replay: {expected}')


def compare(before, after, path=()):
    """Exact identities and counts, explicit numerical tolerance for floats."""
    require(type(before) is type(after),f'Type differs: {path}')
    if isinstance(before,dict):
        require(before.keys()==after.keys(),f'Field differs: {path}')
        for key,value in before.items():
            compare(value,after[key],(*path,key))
    elif isinstance(before,list):
        require(len(before)==len(after),f'Length differs: {path}')
        for i,(a,b) in enumerate(zip(before,after)):
            compare(a,b,(*path,i))
    elif isinstance(before,float):
        require(isclose(before,after,abs_tol=ABS_TOL,rel_tol=REL_TOL),f'Numeric mismatch at {path}: {before}, {after}')
    else:
        require(before==after,f'Identity mismatch: {path}')


def replay(manifest, freeze, out):
    import numpy as np
    import torch
    from src import heldout

    require(out.parent==Path('results') and out.name.startswith('reproduction_'),
            'Use a new results/reproduction_* output directory')
    require(not out.exists(),'Output must not exist')
    originals(manifest)
    verify(data.CACHE,freeze['immutable_input_sha256'][str(data.CACHE)])
    require((str(np.__version__),str(torch.__version__).split('+')[0])==('2.0.2','2.8.0'),'Pinned numeric runtime required')
    cfg,proto,plan=(data.load(path) for path in (ACN,PROTOCOL,OPT))
    out.mkdir()
    metadata={'source_commit':manifest['source_commit'],'freeze_sha256':digest(FREEZE),
              'event':'release_reproduction_open','time_utc':datetime.now(timezone.utc).isoformat(),
              'authorization':'D018','torch':str(torch.__version__),'numpy':np.__version__}
    (out/'provenance.json').write_text(json.dumps(metadata,indent=2)+'\n')
    start=perf_counter()
    trace=heldout.read_heldout(cfg,freeze)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=[]
    with (out/'runs.jsonl').open('x') as stream:
        for job in freeze['jobs']:
            row=heldout.run_policy(trace,cfg,proto,freeze,job,plan)
            heldout.row_write(stream,row)
            rows.append(row)
    expected=[json.loads(line) for line in (BASELINE/'runs.jsonl').read_text().splitlines()]
    persisted=[json.loads(line) for line in (out/'runs.jsonl').read_text().splitlines()]
    compare(expected,persisted)
    boot=heldout.bootstrap_e1(rows,freeze['bootstrap'])
    compare(data.load(BASELINE/'execution.json')['bootstrap_e1'],boot)
    result={'status':'PASS','cases_compared':len(rows),'checkpoints_verified':25,
            'manifest_sha256':digest(MANIFEST),'reproduced_bootstrap':boot,
            'abs_tol':ABS_TOL,'rel_tol':REL_TOL,'github_or_git_metadata_used':False,
            'replay_seconds':perf_counter()-start,
            'original_ledger_sha256':digest(BASELINE/'runs.jsonl'),
            'reproduced_ledger_sha256':digest(out/'runs.jsonl')}
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['verify','prepare','replay'])
    p.add_argument('--download',action='store_true',help='Fetch published pinned source files for authorized local use')
    p.add_argument('--out',type=Path,default=Path('results/reproduction_stage10'))
    args=p.parse_args()
    manifest,freeze=release()
    if args.command=='verify':
        print('Release hashes, frozen matrix and 25 checkpoint identities verified.')
    elif args.command=='prepare':
        originals(manifest,acquire=args.download)
        build_cache(manifest,freeze)
    else:
        require(not args.download,'Use prepare --download before running evaluation')
        replay(manifest,freeze,args.out)


if __name__=='__main__':
    main()
