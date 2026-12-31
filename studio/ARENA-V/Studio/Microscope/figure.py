"""Replot paths and per-scene departures from additivity."""
from block import load,probes,slopes,singleton,margin
import torch
import numpy as np
from matplotlib import pyplot as plt

if __name__=='__main__':
    torch.set_num_threads(1)
    w,cut,text,scale,names=load()
    p=probes(text,scale)
    y,x=cut[:2]
    d=y[-1]-x[-1]
    sel=torch.zeros_like(d)
    sel[38]=d[38]
    t=torch.linspace(0,1,121,dtype=d.dtype)
    def curve(delta):
        return torch.cat([slopes(x[-1]+u[:,None,None]*delta,sel,w,p[-1])[:,38] for u in t.split(12)])
    alone,all_at_once=curve(sel),curve(d)
    E=singleton(x,y,w,p)
    full=margin(y,w,p)-margin(x,w,p)
    paper='#f9f8f2';ink='#132e32';a='#166158';b='#af4426';gray='#627270'
    plt.rcParams.update({'font.size':11,'axes.spines.right':False,
        'axes.spines.top':False,'axes.spines.left':False,'text.color':ink,'axes.labelcolor':ink,
        'xtick.color':gray,'ytick.color':ink,'axes.edgecolor':'#c3c4b8','font.family':'DejaVu Sans'})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.6,5.45),facecolor=paper)
    fig.subplots_adjust(left=.056,right=.97,top=.75,bottom=.21,wspace=.31)
    fig.text(.054,.9,'The same token receives two answers',fontsize=23,family='DejaVu Serif')
    fig.text(.055,.833,'Last CLIP image block   /   Replace the wrong word with a blank strip   /   True minus foil logits',fontsize=11,color=gray)
    for o in (ax,bx):
        o.set_facecolor(paper)
        o.tick_params(length=0,pad=6)
        o.set_axisbelow(True)
    ax.grid(axis='y',color='#e0e1d8')
    for s,c,label in [(all_at_once,b,'Along joint path     5.123'),(alone,a,'Alone                        2.342')]:
        ax.plot(t,s,color=c,lw=2.2,label=label)
        ax.fill_between(t,0,s,color=c,alpha=.10)
    ax.legend(frameon=False,loc='upper right',fontsize=10)
    ax.set_xlabel('Fraction of the way to blank',labelpad=9)
    ax.set_title('Astronaut   /   Slope credited to token 38',loc='left',size=12,fontweight='bold',pad=10)
    ax.set_xlim(0,1)
    ax.set_ylim(bottom=0,top=float(all_at_once.max())*1.36)
    i=np.arange(8)[::-1]
    bx.grid(axis='x',color='#e0e1d8')
    bx.hlines(i,E.sum(-1),full,color='#c1c6be',lw=3)
    bx.scatter(E.sum(-1),i,color=a,s=45,label='Sum of 50 isolated effects',zorder=3)
    bx.scatter(full,i,color=b,marker='D',s=30,label='All tokens moved together',zorder=3)
    bx.set_yticks(i,names)
    bx.set_xlim(4.5,12)
    bx.set_ylim(-.5,7.85)
    bx.set_title('All scenes   /   Joint gain and sum of changes',loc='left',size=12,fontweight='bold',pad=10)
    bx.set_xlabel('Gain in logits',labelpad=9)
    fig.text(.056,.04,'Areas give the two integrated credits. At right, each dot sums 50 independent replacements. Diamonds show one joint edit.',color=gray,fontsize=10.4)
    fig.savefig('paths.png',dpi=166,bbox_inches='tight',pad_inches=.25,facecolor=paper)
