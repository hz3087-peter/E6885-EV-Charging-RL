"""Create paper and supplementary figures from versioned aggregate evidence."""
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .final_analysis import C,F,J,LABELS,OUTPUT,RUN,lines,read

COLORS=['#adb5bd','#896947','#707c55','#243b65','#027975','#a74326']
METHODS=('immediate','edf','llf','cost_aware','basic_unshaped','urgency_shaped')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42})


def value(rows,capacity,method,metric):
    return rows[f'{capacity}_{method}']['metrics'][metric]


def save(fig,name):
    fig.savefig(OUTPUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.05)
    plt.close(fig)


def nominal(rows):
    fig,ax=plt.subplots(figsize=(3.5,2.55),layout='constrained')
    for method,color in zip(METHODS,COLORS):
        c,f=(value(rows,125,method,metric) for metric in (C,F))
        ax.errorbar(c['mean'],100*f['mean'],xerr=c['sample_sd'],
                    yerr=None if f['sample_sd'] is None else 100*f['sample_sd'],
                    marker='o',ms=4,capsize=2,color=color,label=LABELS[method],linestyle='')
    ax.set(xlabel='Modeled cost (USD)',ylabel='Fulfillment (%)')
    ax.grid(alpha=.18)
    ax.legend(loc='lower right',ncol=2,fontsize=7,frameon=False)
    save(fig,'e1_cost_service')


def capacity(rows):
    fig,ax=plt.subplots(1,2,figsize=(6.7,2.48),layout='constrained')
    caps=[100,125,150]
    for panel,metric,title in zip(ax,(C,F),('Modeled cost (USD)','Fulfillment (%)')):
        unit=100 if metric==F else 1
        for method,color in zip(METHODS,COLORS):
            arr=[value(rows,cap,method,metric) for cap in caps]
            panel.errorbar(caps,[unit*r['mean'] for r in arr],
                           yerr=[unit*(r['sample_sd'] or 0) for r in arr],
                           marker='o',ms=3,lw=1,capsize=2,color=color,label=LABELS[method])
        panel.set(xlabel='Modeled pool cap (kW)',ylabel=title,xticks=caps)
        panel.grid(alpha=.18)
    ax[1].legend(ncol=2,fontsize=7,loc='lower right',frameon=False)
    save(fig,'e2_capacity')


def ablation(analysis):
    effects=('feature','shaping','interaction')
    fig,panels=plt.subplots(1,2,figsize=(6.4,2.35),layout='constrained')
    for ax,metric,label in zip(panels,(C,F),('Cost difference (USD)','Fulfillment difference (pp)')):
        mult=100 if metric==F else 1
        group=[analysis['ablation'][effect][metric] for effect in effects]
        for i, row in enumerate(group):
            ax.scatter(np.broadcast_to(i,5)+np.linspace(-.09,.09,5),
                       [mult*x for x in row['by_seed']],s=13,color='#89939c')
            ax.errorbar(i,mult*row['mean'],yerr=mult*row['sample_sd'],marker='o',
                        color='#263a58',capsize=3)
        ax.axhline(0,color='#888888',ls=':',lw=1)
        ax.set(xticks=range(3),xticklabels=['Laxity','Shaping','Interaction'],ylabel=label)
    save(fig,'e3_ablation')


def first_day(log):
    methods=('cost_aware','basic_unshaped','urgency_shaped','v2_optimized')
    fig,ax=plt.subplots(3,1,figsize=(6.4,4.9),sharex=True,layout='constrained')
    for method,color in zip(methods,('#243b65','#027975','#a74326','#71478c')):
        selected=[r for r in log if r['capacity_kw']==125 and r['method']==method]
        traj=[r['trace'] for r in selected]
        clock=np.arange(len(traj[0]))/4
        for i,key in enumerate(('mean_kw','departure_deficit_kwh')):
            ax[i].step(clock,[mean(values) for values in zip(*[[r[key] for r in t] for t in traj])],
                       where='post',lw=1,color=color,label=LABELS[method])
    ax[2].step(clock,[r['raw_rate'] for r in traj[0]],where='post',color='#383838')
    for i,label in enumerate(('Mean load (kW)','Deficit at departure (kWh)','Rate (USD/kWh)')):
        ax[i].set_ylabel(label)
        ax[i].grid(alpha=.15)
    ax[0].legend(ncol=2,fontsize=7,frameon=False)
    ax[2].set_xlabel('Local hour')
    save(fig,'first_active_day')


def audit():
    d=read(Path('results/stage1_jpl_gate_v1/audit.json'))['training_diagnostics']['6.6']
    fig,ax=plt.subplots(figsize=(5.6,2.6),layout='constrained')
    x=['5th (if supplied)','25th','50th','75th','95th']
    q=d['slack_hours_quantiles']
    pairs=[(label,q[k]) for label,k in zip(x,('0.05','0.25','0.5','0.75','0.95')) if k in q]
    ax.bar([p[0] for p in pairs],[p[1] for p in pairs],color='#327888')
    ax.axhline(.25,color='#a74326',ls=':',label='15 minute slack')
    ax.legend(frameon=False)
    ax.set(ylabel='Connected slack (hours)',xlabel='Training quantile')
    save(fig,'train_flexibility')


if __name__=='__main__':
    summary=read(RUN/'analysis.json')
    nominal(summary['conditions'])
    capacity(summary['conditions'])
    ablation(summary)
    first_day(lines(RUN/'runs.jsonl'))
    audit()
