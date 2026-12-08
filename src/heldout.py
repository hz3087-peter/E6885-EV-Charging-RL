"""Replay the approved Stage 7 matrix, using each frozen policy without updates."""
import argparse
from collections import Counter
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path
import subprocess
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import torch

from . import data
from .analysis import paired_interval
from .baselines import Rule
from .dqn import network
from .env import Environment
from .optimization_v2 import V2Environment, approved, configuration
from .train import flags, row_write

FREEZE = Path('configs/stage7_frozen_v2.json')
RECEIPT = Path('results/stage7_final_freeze_v2/approval.json')
RUN_ROOT = Path('results/stage8_heldout_v1')
V1 = ('basic_unshaped','urgency_shaped')
ABLATIONS = ('urgency_unshaped','basic_shaped')
HEURISTICS = ('immediate','edf','llf','cost_aware')
V2 = 'v2_optimized'


def gate():
    receipt = data.load(RECEIPT)
    if (receipt['record'] != 'D018' or receipt['status'] != 'APPROVED_HELDOUT_FIXED_MATRIX'
        or not receipt['heldout_authorized'] or set(receipt['owners']) != {'hz3087','hc3605'}
        or data.digest(FREEZE) != receipt['frozen_config_sha256']):
        raise PermissionError('Exact Stage 7 owner approval required')
    freeze = data.load(FREEZE)
    for name, digest in {**freeze['immutable_input_sha256'],**freeze['execution_source_sha256']}.items():
        if data.digest(Path(name)) != digest:
            raise ValueError(f'Frozen input hash mismatch: {name}')
    for records in freeze['checkpoints'].values():
        for model in records:
            if data.digest(Path(model['path'])) != model['sha256']:
                raise ValueError('Frozen checkpoint hash mismatch')
    return freeze


def read_heldout(cfg, freeze):
    start,end = data.bounds(cfg,'test')
    zone=ZoneInfo(cfg['timezone'])
    assert [datetime.fromtimestamp(x,zone).date().isoformat() for x in (start,end)]==freeze['heldout_local_half_open']
    ports = tuple(data.load(data.CACHE)['ports'])
    outlet_ids = dict(zip(ports,range(len(ports))))
    rows = []
    for source in cfg['inputs']:
        path = Path(source['path'])
        if path.stat().st_size != source['bytes'] or data.digest(path) != source['sha256']:
            raise ValueError('Raw source hash/size mismatch')
        with gzip.open(path,'rb') as stream:
            rows.extend(data.Session(key,outlet_ids[outlet],arrival,deadline,target)
                        for outlet,key,arrival,deadline,target in data.screen(stream,(start,end))
                        if outlet in outlet_ids and deadline<=end)
    rows.sort(key=lambda row:(row.arrival,row.port,row.key))
    trace = data.Trace('test',start,end,ports,tuple(rows))
    keys = data.validate_trace(trace)
    audit = data.load(data.AUDIT)['splits']['test']
    if len(keys)!=audit['eligible_rows'] or len({datetime.fromtimestamp(r.arrival,zone).date() for r in rows}) != audit['active_dates']:
        raise ValueError('Held-out structural counts disagree with the audited cohort')
    return trace


def calendar_days(trace,zone):
    first,end = (datetime.fromtimestamp(x,zone).date() for x in (trace.start,trace.end))
    return [first+timedelta(days=i) for i in range((end-first).days)]


def learned_policy(proto,env,entry):
    dim = len(env.reset())
    actions = len(env.rules)
    model = network(dim,proto['dqn']['architecture_hidden'],actions)
    state = torch.load(entry['path'],map_location='cpu',weights_only=True)
    if state['step']!=entry['decision'] or state['seed']!=entry['seed'] or state['dimension']!=dim:
        raise ValueError('Frozen model identity mismatch')
    if entry['method']==V2:
        if (state['recipe'],state['gamma'])!=('ALL',.995):
            raise ValueError('Wrong V2 recipe or discount')
    elif state['variant']!=entry['method']:
        raise ValueError('Wrong V1 checkpoint')
    model.load_state_dict(state['state_dict'])
    model.eval()

    @torch.inference_mode()
    def policy(observation):
        return int(model(torch.from_numpy(observation)).argmax())
    return policy


def run_policy(trace,cfg,proto,freeze,job,plan=None):
    capacity,method,seed=(job[key] for key in ('capacity_kw','method','seed'))
    penalty,theta=freeze['lambda_usd_per_kwh'],freeze['theta_hours']
    if method==V2:
        proto = configuration(proto,plan,'ALL',.995)
        env = V2Environment(trace,cfg,proto,plan,plan['recipes']['ALL']['toggles'],True,True,record_sessions=True)
        if env.capacity!=capacity:
            raise ValueError('E6 uses nominal capacity only')
    else:
        env = Environment(trace,cfg,proto,penalty,*flags(method),capacity=capacity,record_sessions=True)
    state = env.reset()
    if seed is None:
        rule=Rule(method,capacity,theta)
        entry, policy = None,None
    else:
        entry = next(m for m in freeze['checkpoints'][method] if m['seed']==seed)
        policy = learned_policy(proto,env,{**entry,'method':method})
    zone=ZoneInfo(cfg['timezone'])
    date_by_row={row.key:datetime.fromtimestamp(row.arrival,zone).date() for row in trace.sessions}
    day=next(iter(date_by_row.values()))
    active_start = sum(datetime.fromtimestamp(r.arrival,zone).date()<day<=
                       datetime.fromtimestamp(r.deadline,zone).date() for r in trace.sessions)
    curve=[]
    count=Counter()
    while not env.terminal:
        local=env.local[env.tick]
        old_unmet=env.unmet
        active=len(env.active)
        if policy is None:
            env.step_rule(rule)
        else:
            action=policy(state)
            count[action]+=1
            state,_,_=env.step(action)
        if capacity==125 and local.date()==day:
            curve.append({'clock':local.isoformat(),'raw_rate':env.price.rates[env.tick-1],
                          'mean_kw':env.last_mean,'active_at_tick':active,'departure_deficit_kwh':env.unmet-old_unmet})
    daily={date:[0.0]*4 for date in calendar_days(trace,zone)}
    for key,(delivered,unmet,cost) in env.session_log.items():
        row=daily[date_by_row[key]]
        for j,value in enumerate((cost,delivered,delivered+unmet,unmet)):
            row[j]+=value
    metrics=env.metrics()
    for i,name in enumerate(('electricity_cost_usd','delivered_kwh','target_kwh','unmet_kwh')):
        if abs(sum(row[i] for row in daily.values())-metrics[name])>1e-7:
            raise RuntimeError('Daily attribution does not reconcile')
    return {**job,'metrics':metrics,'model_sha256':entry['sha256'] if entry else None,
            'action_counts':dict(count),'by_arrival_day':{day.isoformat():row for day,row in daily.items()},
            'first_active_day':day.isoformat(),'first_active_day_carry_in':active_start,'trace':curve}


def bootstrap_e1(rows,settings):
    def cohort(method):
        group=sorted((r for r in rows if r['capacity_kw']==125 and r['method']==method),key=lambda row:row['seed'])
        return np.asarray([[row[:3] for row in r['by_arrival_day'].values()] for r in group],dtype=np.float64)
    # Replay totals may differ at roundoff when reconstructed per method. Use
    # each day's shared target from one ledger after verifying balance.
    a,b=cohort('urgency_shaped'),cohort('basic_unshaped')
    np.testing.assert_allclose(a[:,:,2],b[:,:,2],rtol=0,atol=1e-8)
    a[:,:,2]=b[:,:,2]
    return paired_interval(a,b,settings['block_days'],settings['block_bootstrap_resamples'],
                           settings['block_bootstrap_seed'])


def execute(root):
    freeze=gate()
    if root.parent!=RUN_ROOT.parent or not root.name.startswith(RUN_ROOT.name):
        raise ValueError('Versioned Stage 8 output path required')
    cfg,proto=data.contract()
    plan=approved()
    root.mkdir()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    receipt=data.load(RECEIPT)
    cursor=perf_counter()
    events=root/'access.jsonl'
    with events.open('x') as stream:
        row_write(stream,{'event':'authorized_heldout_open','time_utc':datetime.now(ZoneInfo('UTC')).isoformat(),
                          'source_commit':commit,'approved_freeze_sha256':receipt['frozen_config_sha256'],
                          'torch':str(torch.__version__),'numpy':np.__version__})
    trace=read_heldout(cfg,freeze)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    all_rows=[]
    with (root/'runs.jsonl').open('x') as stream:
        for job in freeze['jobs']:
            result=run_policy(trace,cfg,proto,freeze,job,plan)
            row_write(stream,result)
            all_rows.append(result)
            print(job,flush=True)
    if len(all_rows)!=57 or any(r['metrics']['hard_violations'] for r in all_rows):
        raise ValueError('Frozen matrix or physical gate failed')
    result={'stage':'PASS','cases':len(all_rows),'heldout_sessions':len(trace.sessions),
            'heldout_calendar_days':len(calendar_days(trace,ZoneInfo(cfg['timezone']))),
            'heldout_active_arrival_dates':len({datetime.fromtimestamp(r.arrival,ZoneInfo(cfg['timezone'])).date()
                                                for r in trace.sessions}),
            'wall_seconds':perf_counter()-cursor,'bootstrap_e1':bootstrap_e1(all_rows,freeze['bootstrap']),
            'source_commit':commit,'freeze_sha256':data.digest(FREEZE),
            'raw_run_log_sha256':data.digest(root/'runs.jsonl')}
    with (root/'execution.json').open('x') as out:
        out.write(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=RUN_ROOT)
    execute(cli.parse_args().out)
