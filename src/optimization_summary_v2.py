"""Recompute all D016 comparisons and the prespecified architecture recommendation."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path('results/stage7_optimization_v2')
PLAN = Path('configs/stage7_optimization_v2.proposed.json')
VALIDATION_METRICS = ('electricity_cost_usd','target_fulfillment','objective_usd',
                      'completion','unmet_kwh','peak_kw')


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def label(key):
    recipe,gamma,budget = key
    return f'{recipe} γ={gamma:g}, {budget//1000}k'


def validate_runs(plan,verify_binaries):
    matrix = load(ROOT/'runs/matrix.json')
    benchmark = load(ROOT/'benchmark/matrix.json')
    budget = plan['budget']
    assert matrix['status']==benchmark['status']=='PASS'
    assert matrix['wall_seconds'] <= 60*budget['full_matrix_wall_cap_minutes']
    expected = {(recipe,gamma,seed) for recipe,settings in plan['recipes'].items()
                for gamma in settings['gamma'] for seed in plan['seeds']}
    seen, observations, commits = set(),[],set()
    prefixes = defaultdict(dict)
    anchor_checks = checkpoint_count = training_count = 0
    for item in matrix['jobs']:
        name,recipe,gamma,seed = item['job'],item['recipe'],item['gamma'],item['seed']
        identity = (recipe,gamma,seed)
        assert item['exit_code']==0 and identity in expected-seen
        seen.add(identity)
        cfg = plan['recipes'][recipe]
        path = ROOT/'runs'/name
        s = load(path/'summary.json')
        commits.add(s['source_commit'])
        assert (s['recipe'],s['gamma'],s['seed'])==identity
        assert s['benchmark'] is False and s['isolated_data_sha256']==plan['sealed_replay_artifact_sha256']
        assert s['approval_sha256']==digest(ROOT/'approval.json')
        assert [s['state_dim'],s['actions'],s['parameters']]==cfg['dims_parameters']
        assert s['decisions']==max(cfg['prefixes']) and s['optimizer_updates']==s['decisions']-1999
        assert 1<=s['distinct_reloads']<=len(cfg['prefixes'])
        training_count += s['decisions']
        events = [json.loads(line) for line in (path/'progress.jsonl').read_text().splitlines()]
        assert all(event['train']['hard_violations']==0 for event in events if 'train' in event)
        checkpoints = [event for event in events if 'validation' in event]
        cadence = plan['checkpoint_every_decisions']
        assert [r['decision'] for r in checkpoints]==list(range(cadence,s['decisions']+1,cadence))
        assert s['validation_passes']==len(checkpoints)
        checkpoint_count += len(checkpoints)
        for r in checkpoints:
            m = r['validation']
            assert m['hard_violations']==0 and s['validation_slots']==sum(r['validation_action_counts'])
            assert len(r['validation_action_counts'])==s['actions']
            assert sum(r['train_action_counts_since_checkpoint'])==cadence
            assert len(r['sha256'])==64
            if verify_binaries:
                assert digest(Path(r['checkpoint']))==r['sha256']
            if recipe=='V1_DA' and gamma==.99 and r['decision']<=100000:
                delta = r['anchor_deltas']
                assert max(delta['electricity_cost_usd'],delta['objective_usd'])<=1e-6
                assert delta['target_fulfillment']<=1e-9
                anchor_checks += 1
            observations.append({'recipe':recipe,'gamma':gamma,'seed':seed,'decision':r['decision'],
                                 'checkpoint':r['checkpoint'],'sha256':r['sha256'],
                                 'train_actions':r['train_action_counts_since_checkpoint'],
                                 'validation_actions':r['validation_action_counts'],
                                 'validation_seconds':r['validation_seconds'],'elapsed_seconds':r['elapsed_seconds'],
                                 **{metric:m[metric] for metric in VALIDATION_METRICS}})
        for prefix in cfg['prefixes']:
            best = min((r for r in checkpoints if r['decision']<=prefix),
                       key=lambda r:(r['validation']['objective_usd'],
                                     -r['validation']['target_fulfillment'],r['decision']))
            compare_review(s['prefix_results'][str(prefix)],best)
            prefixes[recipe,gamma,prefix][seed]=best
    assert seen==expected and len(commits)==1 and anchor_checks==100
    assert (len(seen),training_count,checkpoint_count)==(budget['full_runs'],
                   budget['full_training_decisions'],budget['scheduled_validation_passes'])
    return matrix,benchmark,prefixes,observations,commits.pop(),anchor_checks


def differences(prefixes,key,base):
    result=[]
    for seed, row in sorted(prefixes[key].items()):
        point = row['validation']
        reference = prefixes[base][seed]['validation']
        result.append({'seed':seed,**{m:point[m]-reference[m] for m in VALIDATION_METRICS}})
    return {'deltas':result,'means':{m:mean(r[m] for r in result) for m in VALIDATION_METRICS},
            'sample_sds':{m:stdev(r[m] for r in result) for m in VALIDATION_METRICS}}


def summarize(plan,verify_binaries):
    matrix,benchmark,prefixes,observations,source,parity = validate_runs(plan,verify_binaries)
    rule = plan['recommendation']
    reference = tuple(rule['reference'])
    out = {}
    for key, by_seed in sorted(prefixes.items()):
        values = [row['validation'] for row in by_seed.values()]
        means = {m:mean(row[m] for row in values) for m in VALIDATION_METRICS}
        sds = {m:stdev(row[m] for row in values) for m in VALIDATION_METRICS}
        paired = differences(prefixes,key,reference)
        wins = sum(delta['objective_usd']<0 for delta in paired['deltas'])
        checks = {
            'zero_hard_violations':all(row['hard_violations']==0 for row in values),
            'lower_mean_cost':paired['means']['electricity_cost_usd']<0,
            'fulfillment_within_margin':paired['means']['target_fulfillment']>=-rule['fulfillment_noninferiority_margin_absolute'],
            'four_of_five_lower_j':wins>=rule['minimum_paired_seeds_with_lower_j'],
            'recommendable_recipe':not plan['recipes'][key[0]].get('control_only',False),
        }
        out[key] = {'recipe':key[0],'gamma':key[1],'budget':key[2],
                    'means':means,'sample_sds':sds,'paired_against_reference':paired,'seeds_lower_j':wins,
                    'eligible':all(checks.values()),'eligibility_checks':checks,
                    'selected_checkpoints':[{'seed':seed,'decision':row['decision'],'path':row['checkpoint'],
                                             'sha256':row['sha256'],'metrics':row['validation']}
                                            for seed,row in sorted(by_seed.items())]}
    eligible = [key for key,row in out.items() if row['eligible']]
    band = []
    if eligible:
        floor = min(out[key]['means']['objective_usd'] for key in eligible)
        band = [key for key in eligible if out[key]['means']['objective_usd']<=floor+rule['mean_j_preference_band_usd']]
        chosen = min(band,key=lambda k:(len(plan['recipes'][k[0]]['toggles']),k[2],
                                        abs(k[1]-.99),out[k]['means']['objective_usd'],k[0]))
    else:
        chosen = reference
    pairs = []
    def comparison(kind,key,base):
        pair = {'kind':kind,'candidate':label(key),'base':label(base),**differences(prefixes,key,base)}
        if kind=='budget' and key[2]==150000:
            pair['near_plateau'] = (
                abs(pair['means']['objective_usd'])<=rule['convergence_mean_j_change_usd']
                and abs(pair['means']['target_fulfillment'])<=rule['convergence_mean_fulfillment_change'])
        pairs.append(pair)

    for recipe in ('A','T','G','D','ALL'):
        comparison('single_or_joint', (recipe,.99,100000),reference)
    for recipe in ('V1_DA','ALL'):
        for gamma in (.97,.995):
            comparison('discount',(recipe,gamma,100000),(recipe,.99,100000))
        for gamma in (.97,.99,.995):
            for older,newer in ((50000,100000),(100000,150000)):
                comparison('budget',(recipe,gamma,newer),(recipe,gamma,older))
    for prefix in (50000,100000,150000):
        comparison('matched_basic_control',('ALL',.99,prefix),('ALL_BASIC',.99,prefix))
    baselines = load(Path('results/stage36_v1/calibration_v2.json'))['baselines']
    old_learned = load(Path('configs/final.yaml'))['validation_aggregates']
    heuristic = baselines['cost_aware']
    optimized = out[chosen]['means']
    summary = {'evidence_scope':'TRAIN_VALIDATION_ONLY','heldout_authorized':False,'source_commit':source,
               'total_runs':len(matrix['jobs']),'scheduled_validation':len(observations),
               'anchor_parity_checks_passed':parity,'wall_seconds':matrix['wall_seconds'],
               'benchmark_wall_seconds':benchmark['wall_seconds'],'reference':label(reference),
               'selected':label(chosen),'eligible_count':len(eligible),'preferred_band':[label(k) for k in band],
               'deterministic_baselines':baselines,'v1_learned_baselines':old_learned,
               'heuristic_beats_selection_on_both':heuristic['electricity_cost_usd']<optimized['electricity_cost_usd']
                   and heuristic['target_fulfillment']>optimized['target_fulfillment'],
               'settings':{label(key):row for key,row in out.items()},'comparisons':pairs}
    return summary,observations


def write_csv(path,rows):
    with path.open('x',newline='') as stream:
        fields = list(rows[0])
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def compare_review(expected, observed, path=()):
    """Allow roundoff in derived floats without weakening identity checks."""
    if type(expected) is not type(observed):
        raise AssertionError(f'Review value type mismatch at {path}')
    if isinstance(expected, dict):
        if expected.keys() != observed.keys():
            raise AssertionError(f'Review field mismatch at {path}')
        for key, value in expected.items():
            compare_review(value, observed[key], (*path, key))
    elif isinstance(expected, list):
        if len(expected) != len(observed):
            raise AssertionError(f'Review sequence length mismatch at {path}')
        for i, (one, two) in enumerate(zip(expected, observed)):
            compare_review(one, two, (*path, i))
    elif isinstance(expected, float) and path[-1:] != ('gamma',):
        if not isclose(expected, observed, rel_tol=1e-12, abs_tol=1e-10):
            raise AssertionError(f'Review numerical mismatch at {path}: {expected} vs {observed}')
    elif expected != observed:
        raise AssertionError(f'Review identity mismatch at {path}: {expected!r} vs {observed!r}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review',action='store_true',help='Verify packaged summary without checkpoint binaries')
    args = parser.parse_args()
    summary, observations = summarize(load(PLAN),verify_binaries=not args.review)
    path = ROOT/'validation_analysis.json'
    if args.review:
        compare_review(load(path),summary)
        print(f"Reproduced {summary['selected']} from {summary['scheduled_validation']} validation evaluations.")
        return
    with path.open('x') as stream:
        stream.write(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    rows = sorted(observations,key=lambda row:(row['recipe'],row['gamma'],row['seed'],row['decision']))
    write_csv(ROOT/'checkpoint_validation.csv',rows)
    selected = [{'recipe':row,'seed':candidate['seed'],'decision':candidate['decision'],
                 'sha256':candidate['sha256'],**{m:candidate['metrics'][m] for m in VALIDATION_METRICS}}
                for row,setting in summary['settings'].items() for candidate in setting['selected_checkpoints']]
    write_csv(ROOT/'prefix_validation.csv',selected)
    print(json.dumps({key:summary[key] for key in
                     ('total_runs','scheduled_validation','selected','eligible_count','wall_seconds')},indent=2))


if __name__ == '__main__':
    main()
