"""Render v2 presentation artifacts without loading session rows or weights."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, FixedLocator
from matplotlib.lines import Line2D

source = Path(sys.argv[1])
dest = Path(sys.argv[2])
dest.mkdir(parents=True, exist_ok=True)
A = json.loads(source.read_text())
M = [("immediate","Immediate","#747780","o",":"),
     ("edf","EDF","#785095","s",":"),
     ("llf","LLF","#26814f","^",":"),
     ("cost_aware","Cost-aware LLF","#212633","D","-"),
     ("basic_unshaped","DQN","#2677ae","o","--"),
     ("urgency_shaped","DA-DQN","#b6532b","s","-")]
C,F,J,U = "electricity_cost_usd","target_fulfillment","objective_usd","unmet_kwh"
CAPS=(100,125,150)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42})


def stats(cap, name, key):
    return A['conditions'][f'{cap}_{name}']['metrics'][key]


def export(fig,name):
    fig.savefig(dest/(name+'.pdf'),bbox_inches='tight',pad_inches=.05,
                metadata={'Creator':'Stage 10 frozen-ledger plotting','CreationDate':None,'ModDate':None})
    plt.close(fig)


fig, axes=plt.subplots(1,2,figsize=(6.65,2.48),layout='constrained')
for panel,key,title in zip(axes,(C,U),('Modeled expense (USD)','Unmet energy (kWh)')):
    for name,label,color,shape,line in M:
        series=[stats(cap,name,key) for cap in CAPS]
        mu=np.array([x['mean'] for x in series])
        spread=np.array([x['sample_sd'] or 0 for x in series])
        panel.errorbar(CAPS,mu,yerr=spread,label=label,color=color,linestyle=line,
                       marker=shape,markersize=3.5,lw=1.15,capsize=2,zorder=3 if name=='cost_aware' else 2)
    panel.set(xlabel='Modeled station cap (kW)',ylabel=title,xticks=CAPS)
    panel.grid(axis='y',color='#dfe3e8',lw=.7)
axes[1].set_yscale('log')
axes[1].yaxis.set_major_locator(FixedLocator([3,10,30,100,300]))
axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
handles=[Line2D([0],[0],color=c,marker=s,ls=t,lw=1.15,ms=3.5,label=l) for _,l,c,s,t in M]
fig.legend(handles=handles,loc='outside upper center',ncol=3,frameon=False,fontsize=8.5)
export(fig,'capacity_tradeoff')

fig, ax=plt.subplots(figsize=(4.6,2.75),layout='constrained')
for name,label,color,shape,_ in M:
    c,f=(stats(125,name,k) for k in (C,F))
    sd=f['sample_sd']
    ax.errorbar(c['mean'],100*(1-f['mean']),xerr=c['sample_sd'],
                yerr=None if sd is None else 100*sd,linestyle='',marker=shape,color=color,
                label=label,markersize=4,capsize=2)
vc,vf=(stats(125,'v2_optimized',k) for k in (C,F))
ax.errorbar(vc['mean'],100*(1-vf['mean']),xerr=vc['sample_sd'],yerr=100*vf['sample_sd'],
            linestyle='',marker='*',mec='#962d62',mfc='white',color='#962d62',
            label='V2 (exploratory)',markersize=8,capsize=2)
ax.set(xlabel='Modeled expense (USD)',ylabel='Unmet fraction (%)', xticks=[1710,1715,1720,1725])
ax.grid(color='#dfe3e8',lw=.7)
ax.legend(frameon=False,fontsize=7.4,ncol=2,loc='upper left')
export(fig,'nominal_frontier')

fig, axes=plt.subplots(1,2,figsize=(6.05,2.15),layout='constrained')
for ax,key,title,scale in zip(axes,(J,F),('Change in objective (USD)','Change in fulfillment (pp)'),(1,100)):
    for i,label in enumerate(('feature','shaping','interaction')):
        item=A['ablation'][label][key]
        ax.scatter(i+np.linspace(-.08,.08,5),np.array(item['by_seed'])*scale,color='#8592a3',s=16,zorder=3)
        ax.errorbar(i,item['mean']*scale,yerr=item['sample_sd']*scale,
                    marker='D',color='#243450',ms=4,lw=1,capsize=3,zorder=4)
    ax.axhline(0,ls=':',color='#666')
    ax.set(xticks=[0,1,2],xticklabels=['Laxity','Shaping','Interaction'],ylabel=title)
    ax.grid(axis='y',color='#e5e8ec',lw=.7)
export(fig,'matched_ablation')
