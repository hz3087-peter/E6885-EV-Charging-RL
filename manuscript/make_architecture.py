"""Render the vector architecture diagram."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

out=Path(sys.argv[1])
out.parent.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42})
fig,ax=plt.subplots(figsize=(6.72,3.09))
fig.subplots_adjust(left=.014,right=.986,top=.97,bottom=.02)
ax.set(xlim=(0,100),ylim=(0,48))
ax.axis("off")
ink="#203149"
blue="#245d85"
teal="#1f6b68"
ochre="#80582f"

def box(x,y,w,h,title,body,face,edge):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.28,rounding_size=.9",
                                facecolor=face,edgecolor=edge,linewidth=.85))
    ax.text(x+w/2,y+h-.95,title,ha="center",va="top",fontsize=7.7,weight="bold",color=ink)
    ax.text(x+w/2,y+h-4.08,body,ha="center",va="top",fontsize=6.9,linespacing=1.18,color=ink)

def arrow(one,two,color=blue):
    ax.add_patch(FancyArrowPatch(one,two,arrowstyle="-|>",mutation_scale=8,color=color,linewidth=1.0,
                                 shrinkA=0,shrinkB=0))

def route(points,color=blue,style="-"):
    xs,ys=zip(*points[:-1])
    ax.plot(xs,ys,ls=style,lw=1.04,color=color)
    arrow(points[-2],points[-1],color)

ax.text(2,45.2,"DECISION AND EVENT REPLAY",fontsize=8.25,weight="bold",color=blue)
ax.text(98,45.2,"One action every 15 min",fontsize=7.3,ha="right",color=blue)
top=[(2,"Event state","Connected requests\nPublic tariff and clock"),
     (22,"Observation","Base features\nOptional laxity and\nV2 rates and demand"),
     (42,"Online Q network","128–128 MLP\n7 values (V1)\n9 values (V2)"),
     (62,"Action selection",r"$\epsilon$-greedy in training"+"\nGreedy in evaluation"),
     (82,"Shared dispatch","Latch rule and cap\nReapply at events;\nintegrate power")]
for x,title,body in top:
    box(x,26.5,16,12,title,body,"#edf5fa",blue)
for x in (18.4,38.4,58.4,78.4):
    arrow((x,32.5),(x+3.2,32.5))
route([(90,38.85),(90,41.1),(10,41.1),(10,38.85)])
ax.text(50,41.55,"Next decision state after event updates",ha="center",va="bottom",fontsize=7.0,color=blue,
        bbox={"facecolor":"white","edgecolor":"none","pad":.25})
ax.text(2,20.05,"TRAINING ONLY",fontsize=8.2,weight="bold",color=teal)
ax.text(80,20.05,"Frozen weights in held-out replay",fontsize=7.3,ha="right",color=teal)
for x,title,body in [(78,"Reward","Expense and departure\ndeficit; optional potential"),
                     (53,"Replay buffer","Store transitions\nSample a minibatch"),
                     (28,"Bellman target","Target maximum (V1)\nOnline selection; target\nevaluation (Double DQN)"),
                     (3,"Optimization","Huber TD loss; Adam\nPeriodic target copy")]:
    box(x,4.6,19,11.5,title,body,"#eef7f4",teal)
arrow((90,26.15),(90,16.45),ochre)
for x in (77.65,52.65,27.65):
    arrow((x,10.35),(x-5.3,10.35),teal)
route([(12.5,16.5),(12.5,17.8),(20,17.8),(20,22.65),(49,22.65),(49,26.1)],teal,"--")
ax.text(31,23.05,"Gradient update",ha="center",va="bottom",fontsize=7.0,color=teal)
fig.savefig(out,metadata={"Creator":"Stage 10 vector artwork","CreationDate":None,"ModDate":None})
