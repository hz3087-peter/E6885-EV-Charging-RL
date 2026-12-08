"""Run one approved seed/variant on isolated train/validation CPU data."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import platform
import subprocess

import numpy as np
import torch

from .data import CACHE, RECEIPT, contract, digest, load, load_trace
from .dqn import DQN
from .env import Environment
from .evaluate import evaluate


def flags(variant):
    return variant.startswith('urgency_'), variant.endswith('_shaped')


def checkpoint_id(step):
    return f'step_{step:06d}.pt'


def row_write(stream, row):
    stream.write(json.dumps(row,allow_nan=False)+'\n')
    stream.flush()


def run(variant, seed, calibration_path, result, saved, benchmark=False):
    cfg, proto = contract()
    dqn = proto['dqn']
    if variant not in dqn['variants'] or seed not in dqn['seeds']:
        raise ValueError('Unapproved variant / seed')
    calibration = load(calibration_path)
    if (calibration['split'] != 'validation' or calibration['freeze_receipt_sha256'] != digest(RECEIPT)
        or calibration['isolated_data_sha256'] != digest(CACHE)):
        raise ValueError('Calibration does not match frozen inputs')
    penalty = calibration['chosen']['lambda']
    urgency, shaped = flags(variant)
    train = Environment(load_trace('train'),cfg,proto,penalty,urgency,shaped)
    valid = Environment(load_trace('validation'),cfg,proto,penalty,urgency,record_sessions=True)
    agent = DQN(train.dimension,dqn,len(proto['actions']),seed)
    result.mkdir(parents=True)
    if not benchmark:
        saved.mkdir(parents=True)
    state = train.reset()
    budget = 3500 if benchmark else dqn['decisions_per_seed']
    updates = episode = 0
    window_loss = []
    started = perf_counter()
    post_warmup = None
    metadata = {'variant':variant,'seed':seed,'benchmark_only':benchmark,'decisions_requested':budget,
                'train_slots':train.n_ticks,'validation_slots':valid.n_ticks,
                'state_dimension':train.dimension,'model_parameters':agent.parameter_count,
                'torch':str(torch.__version__),'numpy':np.__version__,'python':platform.python_version(),
                'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                'device':'cpu','torch_threads':torch.get_num_threads(),'system':platform.platform(),
                'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
                'calibration_sha256':digest(calibration_path),'freeze_receipt_sha256':digest(RECEIPT),
                'isolated_data_sha256':digest(CACHE)}
    with (result/'metadata.json').open('x') as f:
        json.dump(metadata,f,indent=2)
    candidates = []
    with (result/'progress.jsonl').open('x') as log:
        for step in range(1,budget+1):
            action = agent.action(state,step)
            next_state, reward, done = train.step(action)
            agent.replay.add(state,action,reward,next_state,done)
            if step == dqn['starts_at_decision']:
                post_warmup = perf_counter()
            if step >= dqn['starts_at_decision'] and agent.replay.size >= dqn['batch_size']:
                window_loss.append(agent.update())
                updates += 1
            if step % dqn['target_sync_decisions'] == 0:
                agent.sync()
            if done:
                episode += 1
                row_write(log,{'completed_train_episode':episode,'decision':step,'train':train.metrics()})
            state = train.reset() if done else next_state
            if step % dqn['checkpoint_every_decisions'] == 0 or (benchmark and step == budget):
                validation_start = perf_counter()
                agent.online.eval()
                metrics = evaluate(valid,policy=agent.greedy)
                agent.online.train()
                item = {'decision':step,'optimizer_updates':updates,'validation':metrics,
                        'validation_seconds':perf_counter()-validation_start,
                        'mean_td_loss':float(np.mean(window_loss)) if window_loss else None}
                window_loss.clear()
                if not benchmark:
                    name = checkpoint_id(step)
                    model_path = saved/name
                    torch.save({'state_dict':agent.online.state_dict(),'step':step,'seed':seed,
                                'variant':variant,'dimension':train.dimension},model_path)
                    item.update(checkpoint=str(model_path), sha256=digest(model_path))
                else:
                    item['warm_update_seconds'] = validation_start-post_warmup
                row_write(log,item)
                candidates.append(item)
    best = min(candidates,key=lambda r:(r['validation']['objective_usd'],
                                        -r['validation']['target_fulfillment'],r['decision']))
    if not benchmark:
        checkpoint = torch.load(best['checkpoint'],map_location='cpu',weights_only=True)
        agent.online.load_state_dict(checkpoint['state_dict'])
        agent.online.eval()
        if evaluate(valid,policy=agent.greedy) != best['validation']:
            raise RuntimeError('Selected checkpoint reload did not reproduce validation')
    summary = {**metadata,'decisions_completed':budget,'optimizer_updates':updates,
               'validation_checks':len(candidates),'train_episodes_completed':episode,
               'elapsed_seconds':perf_counter()-started,'chosen':best,
               'checkpoint_reload_validation_parity':None if benchmark else 'PASS'}
    with (result/'summary.json').open('x') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write('\n')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',required=True)
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--calibration',required=True,type=Path)
    p.add_argument('--result',required=True,type=Path)
    p.add_argument('--checkpoints',required=True,type=Path)
    p.add_argument('--benchmark',action='store_true')
    a = p.parse_args()
    print(json.dumps(run(a.variant,a.seed,a.calibration,a.result,a.checkpoints,a.benchmark)))


if __name__ == '__main__':
    main()
