"""D016 train/validation-only optimization over the preserved V1 environment."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
from math import fsum
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo
import json
import subprocess

import numpy as np
import torch

from . import data
from .dqn import DQN, targets
from .env import Environment, tariff
from .evaluate import evaluate
from .train import checkpoint_id, row_write

ROOT = Path('results/stage7_optimization_v2')
APPROVAL = ROOT/'approval.json'
PROPOSAL = Path('configs/stage7_optimization_v2.proposed.json')
V1 = Path('results/stage36_v1')
V1_CONFIG = Path('configs/final.yaml')
V1_ARCHIVE = Path('docs/review_packages/Stage_07_Experiment_Freeze_Review_v1.zip')
TEST_LOCK = ('train', 'validation')


def approved():
    approval = data.load(APPROVAL)
    if (approval['decision'] != 'D016' or approval['amendment'] != 'D015'
        or approval['status'] != 'APPROVED_TRAIN_VALIDATION_OPTIMIZATION'
        or approval['heldout_authorized']
        or set(approval['owners']) != {'hz3087','hc3605'}):
        raise ValueError('D016 scope verification failed')
    for path, expected in approval['approved_sha256'].items():
        if data.digest(Path(path)) != expected:
            raise ValueError(f'Approved artifact changed: {path}')
    plan = data.load(PROPOSAL)
    if (plan['heldout_authorized'] or tuple(plan['allowed_replay_roles']) != TEST_LOCK
        or data.digest(data.CACHE) != plan['sealed_replay_artifact_sha256']
        or data.digest(V1_CONFIG) != plan['base_final_config_sha256']
        or data.digest(V1_ARCHIVE) != plan['base_stage7_archive_sha256']):
        raise ValueError('Replay or V1 artifact verification failed')
    return plan


def replay(role):
    if role not in TEST_LOCK:
        raise PermissionError('Only approved train and validation roles are available')
    return data.load_trace(role)


class V2Environment(Environment):
    """Append observation features without changing the V1 event dispatcher."""

    def __init__(self, trace, cfg, proto, plan, toggles, urgency, shaped, record_sessions=False):
        offsets = plan['tariff_offsets_minutes'] if 'T' in toggles else []
        self.aggregate = 'G' in toggles
        self.horizon = plan['aggregate_service_horizon_hours']
        self.future = None
        if offsets:
            zone = ZoneInfo(cfg['timezone'])
            step = proto['decision_minutes']*60
            max_rate = proto['normalization']['price_usd_per_kwh']
            self.future = np.asarray([
                [tariff(datetime.fromtimestamp(trace.start + index*step + offset*60, zone),
                        cfg['tariff']) / max_rate for offset in offsets]
                for index in range(int((trace.end-trace.start)//step)+1)
            ],dtype=np.float32)
        super().__init__(trace,cfg,proto,plan['lambda_usd_per_kwh'],urgency,shaped,
                         capacity=plan['nominal_pool_kw'],port_kw=plan['nominal_port_kw'],
                         record_sessions=record_sessions)

    def observation(self):
        current = super().observation()
        if self.future is None and not self.aggregate:
            return current
        return np.concatenate(tuple(self.observation_parts(current)))

    def observation_parts(self, current):
        yield current
        if self.future is not None:
            yield np.zeros(4,dtype=np.float32) if self.terminal else self.future[self.tick]
        if self.aggregate:
            yield self.connected_features()

    def connected_features(self):
        needs = [(row,remaining) for row,remaining,_ in self.active.values()]
        eligible = sum(remaining > self.energy_tol for _,remaining in needs)
        must_deliver = fsum(max(0,remaining-self.port_kw*max(0,(row.deadline-self.now)/3600-self.horizon))
                            for row,remaining in needs)
        return np.asarray((len(needs)/self.size, eligible*self.port_kw/self.capacity,
                           fsum(value for _,value in needs)/(self.size*self.scale['energy_kwh_training_p95']),
                           must_deliver/(self.capacity*self.horizon)),dtype=np.float32)


def double_bootstrap(online_values, target_values):
    return target_values.gather(1,online_values.argmax(dim=1,keepdim=True)).squeeze(1)


class DoubleDQN(DQN):
    def update(self):
        config = self.config
        state, action, reward, next_state, terminal = self.replay.sample(self.replay_rng,config['batch_size'])
        with torch.no_grad():
            next_value = double_bootstrap(self.online(next_state),self.target(next_state))
            wanted = targets(reward,terminal,next_value,config['discount'])
        actual = self.online(state).gather(1,action[:,None]).squeeze(1)
        loss = self.loss(actual,wanted)
        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(),
                                        config['gradient_clip_l2'],error_if_nonfinite=True)
        self.optim.step()
        value = float(loss.detach())
        if not np.isfinite(value):
            raise RuntimeError('Non-finite training loss')
        return value


def configuration(proto, plan, recipe, gamma):
    setting = plan['recipes'][recipe]
    if gamma not in setting['gamma']:
        raise ValueError('Discount not approved for recipe')
    proto = deepcopy(proto)
    proto['dqn']['discount'] = gamma
    # The parent derives the end of epsilon decay from the original 100k reference.
    if int(proto['dqn']['decisions_per_seed']*proto['dqn']['epsilon_decay_fraction']) != \
            plan['budget']['epsilon_decay_end_decision']:
        raise ValueError('Reference exploration schedule changed')
    if 'A' in setting['toggles']:
        if proto['actions'][-1]['id'] != 6 or plan['theta_hours'] != 0:
            raise ValueError('Unexpected action IDs or cost-aware threshold')
        proto['actions'].extend(plan['actions_added'])
    return proto


def checkpoint_key(entry):
    m = entry['validation']
    return m['objective_usd'],-m['target_fulfillment'],entry['decision']


def validation(env, agent):
    histogram = Counter()

    def policy(state):
        action = agent.greedy(state)
        histogram[action] += 1
        return action

    agent.online.eval()
    metrics = evaluate(env,policy=policy)
    agent.online.train()
    return metrics, [histogram[i] for i in range(agent.actions)]


def anchor_reference(recipe,gamma,seed):
    if recipe != 'V1_DA' or gamma != .99:
        return {}
    path = V1/'runs_v2'/f'urgency_shaped_{seed}'/'progress.jsonl'
    rows = (json.loads(line) for line in path.read_text().splitlines())
    return {row['decision']:row['validation'] for row in rows if 'validation' in row}


def check_anchor(actual, previous):
    deltas = {metric:abs(actual[metric]-previous[metric]) for metric in
              ('electricity_cost_usd','objective_usd','target_fulfillment')}
    if (deltas['electricity_cost_usd'] > 1e-6 or deltas['objective_usd'] > 1e-6 or
        deltas['target_fulfillment'] > 1e-9):
        raise RuntimeError(f'V1 anchor parity failed: {deltas}')
    return deltas


def train_run(recipe, gamma, seed, result, saved, benchmark):
    plan = approved()
    cfg, base = data.contract()
    proto = configuration(base,plan,recipe,gamma)
    setting = plan['recipes'][recipe]
    if seed not in plan['seeds'] or (benchmark and
        (seed != plan['budget']['benchmark_seed'] or recipe not in plan['budget']['benchmark_recipes'] or gamma != .99)):
        raise ValueError('Run outside approved seed or benchmark matrix')
    use_urgency = recipe != 'ALL_BASIC'
    def make_env(role):
        return V2Environment(replay(role),cfg,proto,plan,setting['toggles'],
                             use_urgency,use_urgency,record_sessions=role=='validation')
    train, valid = make_env('train'),make_env('validation')
    state = train.reset()
    n_actions = len(proto['actions'])
    dqn = proto['dqn']
    agent_type = DoubleDQN if 'D' in setting['toggles'] else DQN
    agent = agent_type(len(state),dqn,n_actions,seed)
    if [len(state),n_actions,agent.parameter_count] != setting['dims_parameters']:
        raise ValueError('Actual model shape disagrees with D015')
    if agent.epsilon(60000) != agent.epsilon(150000):
        raise ValueError('Exploration schedule extends beyond decision 60000')
    steps = plan['budget']['benchmark_decisions_each'] if benchmark else max(setting['prefixes'])
    result.mkdir()
    if not benchmark:
        saved.mkdir(parents=True,exist_ok=False)
    metadata = {'recipe':recipe,'gamma':gamma,'seed':seed,'benchmark':benchmark,
                'planned_decisions':steps,'state_dim':len(state),'actions':n_actions,
                'parameters':agent.parameter_count,'train_slots':train.n_ticks,
                'validation_slots':valid.n_ticks,'approval_sha256':data.digest(APPROVAL),
                'isolated_data_sha256':plan['sealed_replay_artifact_sha256'],
                'torch':str(torch.__version__),'numpy':np.__version__,
                'thread_count':torch.get_num_threads(),
                'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()}
    (result/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    candidates, losses = [], []
    counts = [0]*n_actions
    updates = 0
    t0 = perf_counter()
    reference = {} if benchmark else anchor_reference(recipe,gamma,seed)
    with (result/'progress.jsonl').open('x') as log:
        for step in range(1,steps+1):
            action = agent.action(state,step)
            counts[action] += 1
            next_state,reward,done = train.step(action)
            agent.replay.add(state,action,reward,next_state,done)
            if step >= dqn['starts_at_decision'] and agent.replay.size >= dqn['batch_size']:
                losses.append(agent.update())
                updates += 1
            if step % dqn['target_sync_decisions'] == 0:
                agent.sync()
            if done:
                row_write(log,{'decision':step,'train':train.metrics()})
            state = train.reset() if done else next_state
            if step % plan['checkpoint_every_decisions'] == 0 or (benchmark and step==steps):
                started = perf_counter()
                metrics, actions = validation(valid,agent)
                row = {'decision':step,'validation':metrics,'validation_action_counts':actions,
                       'train_action_counts_since_checkpoint':counts,'optimizer_updates':updates,
                       'mean_td_loss':float(np.mean(losses)) if losses else None,
                       'validation_seconds':perf_counter()-started,'elapsed_seconds':perf_counter()-t0}
                if step in reference:
                    row['anchor_deltas'] = check_anchor(metrics,reference[step])
                if not benchmark:
                    path = saved/checkpoint_id(step)
                    torch.save({'state_dict':agent.online.state_dict(),'step':step,
                                'recipe':recipe,'gamma':gamma,'seed':seed,'dimension':len(state)},path)
                    row.update(checkpoint=str(path),sha256=data.digest(path))
                row_write(log,row)
                candidates.append(row)
                counts = [0]*n_actions
                losses.clear()
    prefix_results = {}
    if not benchmark:
        reloads = {}
        for prefix in setting['prefixes']:
            best = min((row for row in candidates if row['decision']<=prefix),key=checkpoint_key)
            checkpoint = best['checkpoint']
            if checkpoint not in reloads:
                agent.online.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict'])
                reloads[checkpoint] = validation(valid,agent)
            if reloads[checkpoint] != (best['validation'],best['validation_action_counts']):
                raise RuntimeError('Prefix selection reload mismatch')
            prefix_results[str(prefix)] = best
    out = {**metadata,'decisions':steps,'validation_passes':len(candidates),'optimizer_updates':updates,
           'prefix_results':prefix_results,'anchor_checkpoints_verified':sum('anchor_deltas' in x for x in candidates),
           'elapsed_seconds':perf_counter()-t0,'distinct_reloads':len(reloads) if not benchmark else 0}
    with (result/'summary.json').open('x') as stream:
        stream.write(json.dumps(out,allow_nan=False,indent=2)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('recipe')
    p.add_argument('gamma',type=float)
    p.add_argument('seed',type=int)
    p.add_argument('result',type=Path)
    p.add_argument('saved',type=Path)
    p.add_argument('--benchmark',action='store_true')
    args = p.parse_args()
    train_run(**vars(args))


if __name__ == '__main__':
    main()
