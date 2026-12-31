"""Replot the held fixed-reader comparison without raw images or model weights."""
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from pack import load
from scoring import weights, caps
from freeze import read
p=load()
f=read()
w=weights(p['breed'],p['y'])
m=p['scores']*p['y'][:,None,None]
bias=p['y'][:,None,None]*f['c']
norm=np.linalg.norm(f['v'],axis=1)
i=np.array([2,3,6,7,10,11,14,15])
q=p['gram'][:,i,i+2,None]
cap=caps(m[:,i],bias,norm,q)
fig,(left,right)=plt.subplots(1,2,figsize=(11.8,4.7),gridspec_kw=dict(width_ratios=[1.28,1]))
palette=['#ad4128','#125e52']
font='#193447'
for j,k in enumerate([2,3]):
    name=['Least change','Ridge'][j]
    observed=w@(m[:,2:]>0).all(1)[:,k]
    ref=w@(m[:,2:4]>0).all(1)[:,k]
    fixed=w@(m[:,2:4]>.01*norm).all(1)[:,k]
    local=w@(cap>0).all(1)[:,k]
    for h,v in enumerate([ref,fixed,local,observed]):
        y=3-h+(1-2*j)*.176
        left.barh(y,v,height=.32,label=name if h==0 else None,color=palette[j])
        left.text(v+.022,y,f'{100*v:.2f}%',va='center',color=palette[j],weight='bold',size=10)
    r=np.sqrt(2-2*q[...,0])
    typical=(abs(m[:,i,k]-m[:,i+2,k])/norm[k])/r
    mass=np.repeat(w/8,8)
    idx=np.argsort(typical.ravel())
    right.plot(typical.ravel()[idx],np.cumsum(mass[idx]),color=palette[j],lw=2.3,label=name)
left.set_yticks(range(3,-1,-1),['Reference pair','Fixed .01 balls','Eight shift caps','All 16 displays'])
left.set(xlim=(0,1.27),xticks=[0,.25,.5,.75,1])
left.set_title('Which photos pass?',loc='left',size=14,weight='bold',color=font)
left.set_xlabel('Share of photos, balanced by species and breed')
left.xaxis.set_major_formatter(PercentFormatter(1))
left.grid(axis='x',color='#d9e3eb')
right.set(xlim=(0,.21),ylim=(-.02,1.02),xticks=[0,.05,.1,.15,.2])
right.grid(axis='y',color='#d9e3eb')
right.yaxis.set_major_formatter(PercentFormatter(1))
right.xaxis.set_major_formatter(PercentFormatter(1))
right.set_xlabel('Absolute score change / largest change in the ball')
right.set_title('How much of the bound is used?',loc='left',size=14,weight='bold',color=font)
right.set_ylabel('Weighted share of shifts at or below x')
for ax in [left,right]:
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
fig.legend(*left.get_legend_handles_labels(),loc='lower center',ncols=2,frameon=False,bbox_to_anchor=(.5,.008))
fig.tight_layout(rect=(0,.09,1,1),w_pad=2.2)
fig.savefig(Path(__file__).with_name('placement.png'),dpi=160)
