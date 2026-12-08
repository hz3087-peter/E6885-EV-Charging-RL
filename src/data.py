"""Verify the frozen contract and isolate training/validation replay inputs."""
import argparse
import ast
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import gzip
from hashlib import sha256
import json
from pathlib import Path
import math
import re
from zoneinfo import ZoneInfo

RECEIPT = Path('results/stage2_protocol_v1/approval.json')
AUDIT = Path('results/stage1_jpl_gate_v1/audit.json')
CACHE = Path('data/processed/jpl_train_validation_v1.json')
REPLAY_SPLITS = ('train', 'validation')
LOT_PATTERN = r'AG-[34]F\d+'


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def contract():
    receipt = load(RECEIPT)
    if receipt['status'] != 'STAGE_2_FROZEN' or receipt['record'] != 'D013':
        raise ValueError('Stage 2 freeze missing')
    for name, expected in receipt['frozen_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Frozen asset hash mismatch: {name}')
    return load(Path('configs/stage1_jpl_audit.json')), load(Path('configs/stage2_protocol_v1.json'))


def timestamp(value):
    try:
        parsed = datetime.fromisoformat(value.strip())
        return parsed.timestamp() if parsed.utcoffset() is not None else None
    except ValueError:
        return None


@dataclass(frozen=True)
class Session:
    key: str
    port: int
    arrival: float
    deadline: float
    target: float


@dataclass(frozen=True)
class Trace:
    split: str
    start: float
    end: float
    ports: tuple
    sessions: tuple


def bounds(cfg, split):
    zone = ZoneInfo(cfg['timezone'])
    return tuple(datetime.fromisoformat(d).replace(tzinfo=zone).timestamp()
                 for d in cfg['splits_local_half_open'][split])


def screen(records, in_bounds):
    """Parse only the leading arrival field before applying the approved cutoff."""
    header = next(records).decode('utf-8')
    fields = next(csv.reader([header]))
    if fields[0] != 'arrival':
        raise ValueError('Expected the pinned leading arrival column')
    indices = [fields.index(name) for name in
               ('station_id', 'session_id', 'departure', 'delivered_energy (kWh)')]
    for record in records:
        field, delimiter, _ = record.partition(b',')
        arrival = timestamp(field.strip(b'"').decode('ascii'))
        if not delimiter or arrival is None or not in_bounds[0] <= arrival < in_bounds[1]:
            continue
        row = next(csv.reader([record.decode('utf-8')]))
        outlet, key, stop, target = (row[i] for i in indices)
        deadline = timestamp(stop)
        try:
            energy = float(target)
        except ValueError:
            continue
        if key and deadline is not None and deadline > arrival and math.isfinite(energy) and energy > 0:
            yield outlet, key, arrival, deadline, energy


def validate_trace(trace):
    occupied_until = {}
    keys = set()
    for row in trace.sessions:
        if (row.key in keys or not 0 <= row.port < len(trace.ports) or
            not trace.start <= row.arrival < row.deadline <= trace.end or
            occupied_until.get(row.port, trace.start) > row.arrival or
            not math.isfinite(row.target) or row.target <= 0):
            raise ValueError(f'Invalid replay structure for {trace.split}')
        keys.add(row.key)
        occupied_until[row.port] = row.deadline
    return keys


def materialize():
    cfg, proto = contract()
    ranges = {split: bounds(cfg, split) for split in REPLAY_SPLITS}
    topology = Path(cfg['topology']['path'])
    if digest(topology) != cfg['topology']['sha256']:
        raise ValueError('Topology hash mismatch')
    ports = sorted({node.value for node in ast.walk(ast.parse(topology.read_bytes()))
                    if isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and re.fullmatch(LOT_PATTERN, node.value)})
    if len(ports) != proto['port_count']:
        raise ValueError('Unexpected port count')
    outlet_ids = dict(zip(ports, range(len(ports))))
    start = ranges['train'][0]
    cutoff = ranges['validation'][1]
    selected = {split: [] for split in REPLAY_SPLITS}
    for entry in cfg['inputs']:
        path = Path(entry['path'])
        if path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError('Raw file hash/size mismatch')
        with gzip.open(path, 'rb') as stream:
            for outlet, key, arrival, deadline, energy in screen(stream, (start, cutoff)):
                if outlet not in outlet_ids:
                    continue
                split = 'train' if arrival < ranges['train'][1] else 'validation'
                if deadline <= ranges[split][1]:
                    selected[split].append(Session(key, outlet_ids[outlet], arrival, deadline, energy))
    audit = load(AUDIT)
    traces = {}
    known = set()
    for split, rows in selected.items():
        rows.sort(key=lambda x: (x.arrival, x.port, x.key))
        trace = Trace(split, *ranges[split], tuple(ports), tuple(rows))
        keys = validate_trace(trace)
        if keys & known or len(rows) != audit['splits'][split]['eligible_rows']:
            raise ValueError('Train/validation keys or counts disagree with the audit')
        known |= keys
        traces[split] = [asdict(row) for row in rows]
    content = {'policy':'train_validation_only', 'freeze_receipt_sha256':digest(RECEIPT),
               'ports':ports, 'traces':traces}
    with CACHE.open('x') as f:
        json.dump(content, f, separators=(',', ':'))
        f.write('\n')
    return {split: len(rows) for split, rows in traces.items()}


def load_trace(split):
    # Deny before loading metadata, replay artifacts, or source bytes.
    if split not in REPLAY_SPLITS:
        raise PermissionError('Stage 7 approval required for held-out replay')
    cfg, proto = contract()
    payload = load(CACHE)
    if (payload['policy'] != 'train_validation_only' or
        payload['freeze_receipt_sha256'] != digest(RECEIPT) or
        set(payload['traces']) != set(REPLAY_SPLITS) or
        len(payload['ports']) != proto['port_count']):
        raise ValueError('Unexpected train/validation replay cache')
    trace = Trace(split, *bounds(cfg, split), tuple(payload['ports']),
                  tuple(Session(**row) for row in payload['traces'][split]))
    validate_trace(trace)
    return trace


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--materialize-train-validation', action='store_true', required=True)
    args.parse_args()
    print(json.dumps({'eligible_rows':materialize(), 'train_validation_sha256':digest(CACHE)}))
