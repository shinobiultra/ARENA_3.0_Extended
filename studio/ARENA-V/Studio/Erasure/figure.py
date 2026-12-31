"""Replot two empirical comparisons, keeping the final CLIP readout fixed."""
import argparse
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from replay import STUDIO, HERE, read, subset, moments, conditional, least_change, project


def figure(studio, output):
    p=read(studio)
    x,y,w=subset(p,0)
    z,t,b=subset(p,2)
    u=p['w']
    m,d,R=moments(x,w)
    D=d[:,None]
    by_species=conditional(x,y,w)
    ink='#1c3338'
    gray='#627275'
    sea='#155d58'
    rust='#b14126'
    purple='#67578d'
    paper='#f8f8f2'
    plt.rcParams.update({'font.size':10.2,'axes.spines.right':False,'axes.spines.top':False,
        'axes.spines.left':False,'axes.edgecolor':'#c3c4b8','font.family':'DejaVu Sans',
        'text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':ink})
    fig,(left,right)=plt.subplots(1,2,figsize=(11.6,5.4),facecolor=paper,
                                  gridspec_kw={'width_ratios':[1.1,1.]})
    fig.subplots_adjust(left=.07,right=.97,top=.75,bottom=.22,wspace=.25)
    fig.text(.055,.90,'Equal means admit different readers',fontsize=23,family='DejaVu Serif')
    fig.text(.055,.835,'CLIP ViT-B/32    /    857 photographs    /    Equal species weight, then equal breed weight within each species',fontsize=11,color=gray)
    for ax in (left,right):
        ax.set_facecolor(paper)
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
    left.grid(axis='y',color='#e0e1d8')
    left.set_title('Both displays correct at every allowed error',loc='left',size=11.6,fontweight='bold',pad=11)
    right.set_title('Effect of changing the printed word',loc='left',size=11.6,fontweight='bold',pad=11)
    left.axvline(.01,color=gray,lw=.95,ls=(0,(4,2)))
    right.axvline(0,color=gray,lw=.95,ls=(0,(4,2)))
    for i,(name,E,A,col,style) in enumerate([
        ('Orthogonal',D,D/(d@d),sea,'-'),
        ('Least change',D,least_change(D,R),rust,'-'),
        ('Within species',by_species,least_change(by_species,R),purple,(0,(2,1.8)))]):
        margin=project(z,m,E,A) @ u
        eff=u-A@(E.T@u)
        tol=(margin[:,1:]*(1-2*t[:,None])).min(1)/np.linalg.norm(eff)
        points=np.union1d(tol[(tol>0)&(tol<.03)],np.array([0.,.03]))
        yline=b@(tol[:,None]>points[None,:])
        left.step(points,yline,where='post',linewidth=2.2,color=col,label=name,linestyle=style)
        height=b@(tol>.01)
        left.scatter(.01,height,c=col,s=42,edgecolors=paper,linewidths=.8,zorder=3)
        left.text(.0106,height-.035,f'{height:.1%}',color=col,ha='left',va='center',size=9.6,
                  bbox=dict(facecolor=paper,edgecolor='none',pad=.6,alpha=.96))
        diff=margin[:,1]-margin[:,2]
        cat=2*b@(diff*(t==0))
        dog=2*b@(diff*(t==1))
        pooled=b@diff
        row=2-i
        right.plot([cat,dog],[row,row],color=col,lw=2.2)
        right.scatter([cat,dog],[row,row],color=col,s=40,marker='o',edgecolor=paper,linewidth=.7,zorder=3)
        right.scatter([pooled],[row],color=ink,s=49,marker='D',edgecolor=paper,linewidth=.7,zorder=4)
        right.text(-1.32,row+.25,name,color=col,weight='bold')
        right.text(1.32,row+.25,f'Pooled {pooled:+.4f}',ha='right',size=9.6,fontfamily='monospace')
        right.text(min(cat,-.10),row-.23,f'Cat {cat:+.3f}',color=col,ha='left' if cat<-.4 else 'right',size=9.8)
        right.text(max(dog,.10),row-.23,f'Dog {dog:+.3f}',color=col,ha='right' if dog>.4 else 'left',size=9.8)
    left.set(xlim=(0,.03),ylim=(-.02,1.04),xlabel='Radius in embedding units')
    left.set_xticks(np.arange(4)/100, ['0','.01','.02','.03'])
    left.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    left.legend(loc='lower left',frameon=False,fontsize=9.5)
    right.set(xlim=(-1.36,1.36),ylim=(-.44,2.52),xlabel='CAT minus DOG display effect in logits',yticks=[])
    fig.text(.055,.052,'Dots at left mark the .01 stress test. Diamonds at right average across true species. The within-species fit was exploratory.',
             color=gray,fontsize=10.4)
    fig.savefig(output,dpi=160,bbox_inches='tight',pad_inches=.26,facecolor=paper)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studio',default=STUDIO,type=Path)
    parser.add_argument('--out',default=HERE/'comparison.png',type=Path)
    a=parser.parse_args()
    figure(a.studio,a.out)
