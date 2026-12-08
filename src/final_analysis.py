"""Rebuild the held-out study tables from the preserved aggregate replay ledger."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

from .analysis import paired_interval
import numpy as np

RUN = Path('results/stage8_heldout_v1')
CONFIG = Path('configs/stage7_frozen_v2.json')
OUTPUT = Path('report/figures')
C,F,J = 'electricity_cost_usd','target_fulfillment','objective_usd'
LABELS = {'immediate':'Immediate','edf':'EDF','llf':'LLF','cost_aware':'Cost-aware',
          'basic_unshaped':'DQN','urgency_shaped':'DA-DQN','urgency_unshaped':'Laxity only',
          'basic_shaped':'Shaping only','v2_optimized':'V2 Double DQN'}
METRICS = (C,F,J,'cost_per_delivered_kwh','unmet_kwh','completion','mean_deficit_kwh','peak_kw',
           'delivered_kwh','target_kwh','hard_violations')


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def stats(values):
    return {'mean':mean(values),'sample_sd':stdev(values) if len(values)>1 else None}


def summarize():
    config, execution = read(CONFIG), read(RUN/'execution.json')
    raw = RUN/'runs.jsonl'
    assert sha256(raw.read_bytes()).hexdigest()==execution['raw_run_log_sha256']
    assert sha256(CONFIG.read_bytes()).hexdigest()==execution['freeze_sha256']
    ledger = lines(raw)
    assert len(ledger)==len(config['jobs'])==57 and execution['stage']=='PASS'
    groups = defaultdict(list)
    for row,job in zip(ledger,config['jobs']):
        assert all(row[k]==v for k,v in job.items())
        assert row['metrics']['hard_violations']==0
        assert len(row['by_arrival_day'])==execution['heldout_calendar_days']
        if row['seed'] is not None:
            m=next(m for m in config['checkpoints'][row['method']] if m['seed']==row['seed'])
            assert row['model_sha256']==m['sha256']
        groups[row['capacity_kw'],row['method']].append(row)
    tables={}
    for (cap,method), rows in groups.items():
        totals = {k:stats([r['metrics'][k] for r in rows]) for k in METRICS}
        tables[f'{cap}_{method}']={'capacity':cap,'method':method,'cases':len(rows),'metrics':totals,
                                    'infeasible_count':rows[0]['metrics']['individually_infeasible']['count'],
                                    'infeasible_target_kwh':rows[0]['metrics']['individually_infeasible']['target_kwh'],
                                    'infeasible_fulfillment':(
                                        stats([r['metrics']['individually_infeasible']['fulfillment'] for r in rows])
                                        if rows[0]['metrics']['individually_infeasible']['fulfillment'] is not None else None)}
    standard,feature,shaping,both = (groups[125,m] for m in
                                       ('basic_unshaped','urgency_unshaped','basic_shaped','urgency_shaped'))
    contrasts = defaultdict(list)
    for b,f,s,d in zip(standard,feature,shaping,both):
        assert len({row['seed'] for row in (b,f,s,d)})==1
        for metric in (C,F,J):
            x,y,z,w=(row['metrics'][metric] for row in (b,f,s,d))
            for label,value in (
                ('feature',(y+w-x-z)/2),('shaping',(z+w-x-y)/2),
                ('interaction',w-y-z+x),('DA_minus_standard',w-x)):
                contrasts[label,metric].append(value)
    def bootstrap(a,b):
        days=lambda x:np.asarray([[row[:3] for row in r['by_arrival_day'].values()] for r in x],dtype=np.float64)
        left,right=days(a),days(b)
        np.testing.assert_allclose(left[:,:,2],right[:,:,2],atol=1e-8,rtol=0)
        left[:,:,2]=right[:,:,2]
        spec=config['bootstrap']
        return paired_interval(left,right,spec['block_days'],spec['block_bootstrap_resamples'],spec['block_bootstrap_seed'])
    e1_bootstrap=bootstrap(both,standard)
    for key in ('cost_usd','fulfillment'):
        np.testing.assert_allclose(e1_bootstrap[key],execution['bootstrap_e1'][key],atol=1e-10,rtol=1e-12)
    e6 = groups[125,'v2_optimized']
    exploratory = {}
    for label, baseline in [('V1_DA',both),('standard_DQN',standard),('cost_aware',groups[125,'cost_aware']*5)]:
        exploratory[label] = {metric:stats([row['metrics'][metric]-ref['metrics'][metric]
                                             for row,ref in zip(e6,baseline)]) for metric in (C,F,J)}
    return {'evidence':'Held-out fixed matrix. E1–E3 confirmatory and E6 exploratory.',
            'execution':execution,'conditions':tables,
            'paired_nominal':e1_bootstrap,
            'ablation':{label:{metric:{**stats(contrasts[label,metric]),'by_seed':contrasts[label,metric]}
                               for metric in (C,F,J)}
                        for label in ('feature','shaping','interaction','DA_minus_standard')},
            'exploratory_E6_deltas':exploratory,
            'first_active_day':ledger[0]['first_active_day']},ledger


def write(path,text):
    with path.open('x') as f:
        f.write(text)


def table_tex(analysis):
    def show(row,key):
        stat=row['metrics'][key]
        scale=100 if key in (F,'completion') else 1
        digits=2 if key!=F else 3
        content=f"{stat['mean']*scale:,.{digits}f}"
        return content+(f" $\\pm$ {stat['sample_sd']*scale:,.{digits}f}" if stat['sample_sd'] is not None else '')
    end=' \\\\\n'
    rows=analysis['conditions']
    output=[]
    for file, seq, metrics in [
        ('nominal_rows',('immediate','edf','llf','cost_aware','basic_unshaped','urgency_shaped'),(C,F,J)),
        ('ablation_rows',('basic_unshaped','urgency_unshaped','basic_shaped','urgency_shaped'),(C,F,J)),
        ('exploratory_rows',('cost_aware','basic_unshaped','urgency_shaped','v2_optimized'),(C,F,J)),
    ]:
        out=''.join(' & '.join([LABELS[m],*(show(rows[f'125_{m}'],k) for k in metrics)])+end for m in seq)
        output.append((file,out))
    full=''.join(' & '.join([str(r['capacity']),LABELS[r['method']],
                            *(show(r,k) for k in (C,F,'unmet_kwh','completion','peak_kw',J))])+end
                 for r in rows.values())
    output.append(('supplement_rows',full))
    macros={}
    for attr,method in {'DA':'urgency_shaped','DQN':'basic_unshaped','VTwo':'v2_optimized','Heuristic':'cost_aware'}.items():
        m=rows[f'125_{method}']['metrics']
        for key,metric,scale in [('Cost',C,1),('Fulfillment',F,100),('Objective',J,1)]:
            macros[attr+key]=f"{m[metric]['mean']*scale:,.2f}" if key!='Fulfillment' else f"{m[metric]['mean']*scale:.3f}"
    v=analysis['ablation']['DA_minus_standard']
    macros['PairedCost']=f"{v[C]['mean']:+.2f}"
    macros['PairedFulfillment']=f"{v[F]['mean']*100:+.3f}"
    macros['CostInterval']='['+', '.join(f'{x:+.2f}' for x in analysis['paired_nominal']['cost_usd'])+']'
    macros['FulfillmentInterval']='['+', '.join(f'{x*100:+.3f}' for x in analysis['paired_nominal']['fulfillment'])+']'
    macros['TestSessions']=str(analysis['execution']['heldout_sessions'])
    macros['FirstActiveDay']=analysis['first_active_day']
    macros['SourceCommit']=analysis['execution']['source_commit']
    output.append(('numbers',''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k,v in macros.items())))
    return output


def main():
    result,ledger=summarize()
    write(RUN/'analysis.json',json.dumps(result,indent=2,allow_nan=False)+'\n')
    for filename,content in table_tex(result):
        write(OUTPUT/(filename+'.tex'),content)
    with (RUN/'per_case_metrics.csv').open('x',newline='') as stream:
        header=['capacity_kw','method','seed','experiments','model_sha256',*METRICS]
        writer=csv.DictWriter(stream,fieldnames=header)
        writer.writeheader()
        for r in ledger:
            writer.writerow({**{k:r[k] for k in header[:5]},**{k:r['metrics'][k] for k in METRICS}})
    print(json.dumps({'e1_bootstrap':result['paired_nominal'],
                     'nominal':{k:{m:v['metrics'][m]['mean'] for m in (C,F,J)}
                                for k,v in result['conditions'].items() if k.startswith('125_')},
                     'e3':result['ablation'],'e6':result['exploratory_E6_deltas']},indent=2))


if __name__=='__main__':
    main()
