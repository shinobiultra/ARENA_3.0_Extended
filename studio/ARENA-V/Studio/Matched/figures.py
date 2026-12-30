"""Common-scale comparisons for the two nested studies. One point per seed block."""
from pathlib import Path
import numpy as np
from panel import read,study,HERE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def extract():
    raw=sum(study.verify_results(HERE.parent/'Replication'/'blocks'),[])
    matched=read(HERE/'blocks')
    def array(rows,field):
        return np.array([r[field] for r in rows]).reshape(32,16,2)
    original=array(raw,'target_correct')
    return [original]+[array([r for r in matched if r['layout']==layout],'target') for layout in ['centered','shuffled']]

def plot():
    data=extract()
    labels=['Original · swatch / ink','Matched · centered','Matched · shuffled']
    pine='#11605d';rust='#aa3e24';ink='#153336';muted='#425855'
    plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.family':'DejaVu Sans'})
    fig,ax=plt.subplots(1,2,figsize=(12,5.9),gridspec_kw={'width_ratios':[1.15,1]})
    fig.subplots_adjust(left=.195,right=.963,bottom=.22,top=.75,wspace=.31)
    fig.text(.028,.91,'When shape determines where the color goes',fontsize=20,fontweight='bold')
    fig.text(.028,.845,'Both panels use the same held-out exams. One training block contains all sixteen missing pairs.',fontsize=11.2,color=muted)
    for k,(a,name) in enumerate(zip(ax,['Fits with at least one error','Accuracy gap within each block'])):
        a.set_title(name,loc='left',size=13,pad=14)
        a.set_axisbelow(True)
        a.grid(axis='x',color='#d9dfd5',lw=.8)
        a.spines[:].set_visible(False)
        a.set_xlim(-.02,.58)
        a.set_xticks(np.arange(6)/10)
        a.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        a.tick_params(axis='both',length=0,pad=6)
        a.set_yticks(range(3),labels if k==0 else ['']*3,fontsize=11)
        a.set_ylim(2.5,-.5)
        for i,correct in enumerate(data):
            if k==0:
                x=(correct<64).mean((0,1))
                a.plot(x,[i,i],color='#c4cec4',lw=3)
                for j,clr in enumerate([pine,rust]):
                    a.scatter(x[j],i,s=92,color=clr,zorder=3)
                    a.annotate(f'{x[j]:.1%}',(x[j],i),xytext=(0,12),color=clr,weight='bold',textcoords='offset points',ha='center')
            else:
                x=(correct[:,:,0]-correct[:,:,1]).mean(1)/64
                y=i+.16*np.sin(np.arange(32)*2.39996323)
                a.axvline(0,color=ink,lw=.6)
                a.scatter(x,y,s=19,color=pine,alpha=.64,edgecolors='none')
                a.scatter(x.mean(),i,marker='D',s=49,c=ink,zorder=4,edgecolors='white',linewidth=.6)
                a.annotate(f'{100*x.mean():.1f} pp',(x.mean(),i),xytext=(0,20),weight='bold',textcoords='offset points',ha='center')
    fig.text(.2,.125,'●  Separate',color=pine,weight='bold',size=10)
    fig.text(.315,.125,'●  Coupled',color=rust,weight='bold',size=10)
    fig.text(.61,.125,'◆  Mean of 32 gaps, separate minus coupled',weight='bold',size=10)
    fig.text(.028,.045,'The two matched rows reuse the same seed blocks. Points are spread vertically for legibility. The original study used a different palette.',fontsize=9.4,color=muted)
    fig.savefig(HERE/'comparison.png',dpi=150)
    plt.close(fig)
if __name__=='__main__':plot()
