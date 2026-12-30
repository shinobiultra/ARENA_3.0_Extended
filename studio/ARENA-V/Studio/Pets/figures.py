"""Replot greedy paths and the two separate meanings of an order-averaged effect."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from analysis import load,choices,patch,weights,average
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
bg='#fcf9f2'
green='#18665f'
navy='#102f41'
red='#a4442c'
light='#c5dcd4'

def plot(z):
    r=choices(z)
    p=patch(z)
    assert p
    ix=z['intervention']
    w=weights(z['label'][ix],z['breed'][ix])
    early,actual=r['pick'][:,0,:,0],r['natural'][:,0]
    table=np.array([[((early==a)&(actual==b)).sum() for b in (0,1,-1)] for a in (0,1)])
    assert table.sum()==1184
    fig,(l,r)=plt.subplots(1,2,figsize=(11,4.85),facecolor=bg,gridspec_kw={'width_ratios':[1.,1.15]})
    fig.subplots_adjust(left=.085,right=.97,wspace=.46,top=.68,bottom=.22)
    for ax in [l,r]:
        ax.set_facecolor(bg)
        for sp in ax.spines.values():sp.set_visible(False)
        ax.tick_params(length=0,pad=8,labelcolor=navy)
    fig.text(.028,.895,'When the letter changes, what did we measure?',fontsize=20,fontweight='bold',color=navy)
    fig.text(.028,.81,'One frozen assistant, two answer positions. Each photo appears in both answer orders.',fontsize=12,color=navy)
    l.set_title('Blank strip  /  1,184 prompts',size=13,color=navy,loc='left',pad=16,fontweight='bold')
    for i in [0,1]:
        for j in [0,1,2]:
            c=bg if i!=j and j<2 else navy
            l.add_patch(plt.Rectangle((j-.49,i-.49),.98,.98,facecolor='#e7e1d4' if j==2 else red if i!=j else light))
            l.text(j,i,str(table[i,j]),fontsize=19,ha='center',va='center',color=c,fontweight='bold')
    l.set_xticks(range(3),['Later A','Later B','Unparsed'])
    l.set_yticks(range(2),['Early A','Early B'])
    l.set_xlim(-.5,2.5)
    l.set_ylim(1.5,-.5)
    fig.text(.085,.04,'Red cells count disagreement under the exact format rule.',color=red,fontsize=9)
    r.set_title('Cut 12  /  296 paired photos',size=13,color=navy,loc='left',pad=16,fontweight='bold')
    r.set_yticks(range(3),['Cat first','Dog first','Mean'])
    r.set_xticks([-.8,-.4,0,.4,.8])
    r.axvline(0,color=navy,lw=1)
    r.grid(axis='x',color='#d9dcd4',zorder=-1)
    r.set_axisbelow(True)
    r.set_xlim(-.82,.82);r.set_ylim(2.5,-.5)
    m=average(p['visual'],w)
    for i,c,name in [(0,'#83afa4','Immediate'),(1,green,'After prefix')]:
        v=np.r_[m[:,i],m[:,i].mean()]
        pos=np.arange(3)+.15*(2*i-1)
        r.barh(pos,v,height=.26,color=c,label=name)
        for j,x in enumerate(v):
            r.text(x+.03*np.sign(x),pos[j],f'{x:+.2f}',ha='left' if x>=0 else 'right',va='center',size=9,color=navy)
    r.legend(loc='lower right',bbox_to_anchor=(1,-.48),ncol=2,frameon=False,labelcolor=navy,fontsize=9)
    r.set_xlabel('Visual swap change in correct margin (logits)',color=navy)
    fig.savefig(Path(__file__).with_name('letters.png'),dpi=145)

if __name__=='__main__':plot(load('primary'))
