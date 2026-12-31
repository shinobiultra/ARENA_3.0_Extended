"""Exploratory diagnostics. Reproduce the figure and its numeric data."""
import csv
import numpy as np
from panel import HERE, panel
from scorecards import SEEDS, BUDGETS, SIZES, load, split, rank, expand


def diagnostics():
    p=panel()
    c,t=split(p,1),split(p,2)
    C,D=t['score'][:,1:3].T
    midpoint=np.abs((C+D)/2)
    half=(C-D)/2
    mass=t['mass']
    print('Mean |A|, W and decision threshold',mass@midpoint,mass@half,mass@(midpoint+half))
    rows=[]
    for k in BUDGETS:
        for seed in SEEDS:
            r=load(k,seed)
            read=r['projection']
            z=expand(r['index'],r['value'])
            zc,zt=z[:len(c['x'])],z[len(c['x']):]
            order,_=rank(zc,read,c['mass'])
            running=np.cumsum(((zt[:,1]-zt[:,2])*read)[:,order],axis=1)
            for n in SIZES:
                gain=running[:,n-1]
                extra=gain-half
                both=(extra>midpoint)
                np.testing.assert_array_equal(both,(C-gain<0)&(D+gain>0))
                rows.append(dict(k=k,seed=seed,features=n,Q=mass@gain/t['T'],
                                 over_half=mass@(extra>0),both=mass@both))
                if (k,seed,n)==(8,11,2):
                    sample=(midpoint,extra,both)
    return rows,sample


def draw(rows,sample):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, MaxNLocator
    text='#122943'
    teal='#057567'
    brick='#ba481c'
    pale='#b5c3cc'
    gray='#586d81'
    plt.rcParams.update({'font.size':11,'axes.titleweight':'bold','axes.titlepad':12,
                         'axes.edgecolor':pale,'axes.labelcolor':text,'text.color':text,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'xtick.color':gray,'ytick.color':gray})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={'width_ratios':[1.05,1]})
    fig.subplots_adjust(left=.071,right=.965,top=.81,bottom=.21,wspace=.31)
    ax.set_title('Which photos get both signs?',loc='left',size=14)
    ax.text(0,1.15,'A   /   FIRST FIT     k = 8,  seed 11,  two latents',color=gray,
            transform=ax.transAxes,weight='bold',size=10)
    x,y,both=sample
    ax.set_xlim(0,np.ceil(x.max())+.1)
    ax.set_ylim(np.floor(y.min())-.1,np.ceil(y.max())+.1)
    ax.axhline(0,color=gray,lw=1,ls=':')
    ax.axline((0,0),slope=1,c=teal,lw=1.5)
    for ok,color in [(~both,gray),(both,teal)]:
        ax.scatter(x[ok],y[ok],s=12,color=color,alpha=.72,linewidths=0)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=6))
    ax.set_xlabel(r'Distance of midpoint from zero   $|A|$')
    ax.set_ylabel(r'Gain above halfway   $g-W$')
    ax.text(.03,.94,'Both signs',transform=ax.transAxes,ha='left',va='top',color=teal,weight='bold')
    ax.text(.96,.075,'At most one',transform=ax.transAxes,ha='right',va='bottom',color=gray,weight='bold')
    bx.set_title('How many latents are swapped?',loc='left',size=14)
    bx.text(0,1.15,'B   /   ALL FITS     four seeds per k',color=gray,
            transform=bx.transAxes,weight='bold',size=10)
    bx.yaxis.set_major_formatter(PercentFormatter(1))
    bx.set_ylim(-.023,1.035)
    bx.set_xlim(-.18,len(SIZES)-.8)
    bx.set_xticks(range(len(SIZES)),[f'{s:,}' for s in SIZES])
    bx.set_yticks(np.arange(6)/5)
    bx.set_xlabel('Number swapped in calibration order')
    bx.set_ylabel('Both signs on the same photo')
    bx.grid(axis='y',color=pale,alpha=.55)
    bx.axvline(1,lw=1,color=gray,ls=':')
    for k,color,marker,ls in [(8,teal,'o','-'),(32,brick,'s','--')]:
        for seed in SEEDS:
            prob=[r['both'] for r in rows if r['k']==k and r['seed']==seed]
            bx.plot(prob,marker=marker,lw=1.4,ms=4,color=color,alpha=.76,ls=ls,
                    label=f'k = {k}' if seed==SEEDS[0] else None)
    bx.legend(loc='lower right',frameon=False)
    fig.text(.07,.035,'A   One point per photograph. Only points above the diagonal pass.',color=gray,size=9)
    fig.text(.563,.035,'B   Weighted fractions. The dotted line marks the planned pair.',color=gray,size=9)
    fig.savefig(HERE/'argument.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    rows,scatter=diagnostics()
    with (HERE/'budget.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    draw(rows,scatter)
