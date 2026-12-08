"""Run validation-only calibration and policy comparisons before approval."""
import argparse
import json
from pathlib import Path

from .baselines import Rule
from .data import CACHE, RECEIPT, contract, digest, load_trace
from .env import Environment


def evaluate(env, policy=None, rule=None):
    state = env.reset()
    if (policy is None) == (rule is None):
        raise ValueError('Supply exactly one policy or rule')
    while not env.terminal:
        if rule is None:
            state, _, _ = env.step(policy(state))
        else:
            env.step_rule(rule)
    return env.metrics()


def calibrate(trace, cfg, protocol):
    baseline = protocol['baseline']
    counts = []
    pool = cfg['capacity_kw']['nominal']
    for multiplier in baseline['lambda_multipliers_of_max_rate']:
        penalty = multiplier * protocol['normalization']['price_usd_per_kwh']
        env = Environment(trace, cfg, protocol, penalty, record_sessions=True)
        for theta in baseline['theta_hours']:
            metrics = evaluate(env, rule=Rule('cost_aware', pool, theta))
            counts.append({'lambda':penalty, 'theta':theta, 'metrics':metrics})
    minima = []
    for penalty in sorted({row['lambda'] for row in counts}):
        minima.append(min((row for row in counts if row['lambda'] == penalty),
                          key=lambda row: (row['metrics']['objective_usd'],
                                           -row['metrics']['target_fulfillment'], row['theta'])))
    best = max(row['metrics']['target_fulfillment'] for row in minima)
    chosen = next(row for row in minima if row['metrics']['target_fulfillment'] >=
                  best-baseline['calibration_fulfillment_gap'])
    env = Environment(trace, cfg, protocol, chosen['lambda'], record_sessions=True)
    rules = [Rule(name,pool) for name in ('immediate','edf','llf')] + [
        Rule('cost_aware',pool,chosen['theta'])]
    baselines = {rule.name:evaluate(env, rule=rule) for rule in rules}
    return {'split':'validation', 'all_pairs':counts, 'chosen':chosen, 'baselines':baselines,
            'freeze_receipt_sha256':digest(RECEIPT), 'isolated_data_sha256':digest(CACHE)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibrate', required=True, action='store_true')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    cfg, proto = contract()
    report = calibrate(load_trace('validation'),cfg,proto)
    with args.out.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'path':str(args.out),'lambda':report['chosen']['lambda'],
                      'theta':report['chosen']['theta']}))


if __name__ == '__main__':
    main()
