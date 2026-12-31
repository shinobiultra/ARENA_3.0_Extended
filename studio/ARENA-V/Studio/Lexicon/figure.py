"""Replot the full population of mask effects and the neither-word subset."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from pathlib import Path
from bank import check
from grade import values
from roster8 import read

def draw(out):
    x=read('main')['scores'].astype(float)
    G=288
    mask=np.array([i for i in range(8192) if i&G==0])
    part=(x[:,:,mask+G]-x[:,:,mask])/(x[:,:,-1:]-x[:,:,:1])
    v,u,roles,_,_,gain,_=values(check()[0])
    neither=roles.T==0
    a,b=[g.T[neither].reshape(56,84) for g in (gain[:,0],gain[:,1])]
    fig,ax=plt.subplots(1,3,figsize=(13,4.7))
    fig.subplots_adjust(left=.055,top=.75,bottom=.22,right=.977,wspace=.31)
    ink='#123844';teal='#087568';red='#b7462d'
    for p in ax:
        p.spines[['top','right']].set_visible(False)
        p.tick_params(colors=ink,labelsize=9)
        p.grid(True,color='#dfe6e2',lw=.6)
        p.set_axisbelow(True)
    fig.text(.055,.907,'A small share of the total can still be easy to predict',fontsize=18,weight='bold',color=ink)
    fig.text(.055,.842,'CLIP ViT-B/32    /    Final heads 5 and 8    /    Fixed caption contrasts',fontsize=11,color=ink)
    for j,c in enumerate([teal,red]):
        p=part[:,j].ravel()
        ax[0].hist(p,bins=np.arange(0,.91,.01),weights=np.ones(len(p))/len(p),color=c,alpha=.88)
    ax[0].xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax[0].yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax[0].set_xlim(0,.9)
    ax[0].set_ylim(0,.16)
    ax[0].set_xlabel('Group gain / total score change')
    ax[0].set_title('All contexts   ·   frequency',loc='left',color=ink)
    ax[0].axvline(.5,lw=1,color=ink,ls='--')
    ax[0].text(.04,.143,'8 new nouns',color=teal,weight='bold',fontsize=10)
    ax[0].text(.55,.143,'CAT / DOG',color=red,weight='bold',fontsize=10)
    for i,(p,q,r,xlab) in enumerate([(a,b,(-.05,9),'Raw gains'),(a-a.mean(1,keepdims=True),b-b.mean(1,keepdims=True),(-2.15,2.15),'Pair means removed')],1):
        m=min(r[0],p.min()-.2,q.min()-.2)
        n=max(r[1],p.max()+.2,q.max()+.2)
        ax[i].scatter(p,q,s=5,color=teal,alpha=.21,linewidth=0)
        ax[i].plot([m,n],[m,n],ls='--',color=ink,lw=1)
        ax[i].set_xlim(m,n);ax[i].set_ylim(m,n)
        ax[i].set_xlabel('Measured swap gain')
        ax[i].set_ylabel('Gain from fitted addition')
        ax[i].set_title(xlab,loc='left',color=ink)
        x=1-np.sum((p-q)**2)/np.sum(p*p)
        ax[i].text(.06,.89,f'E = {x:.3f}',transform=ax[i].transAxes,weight='bold',fontsize=11,color=ink)
    fig.text(.055,.055,'458,752 comparisons per arm. Bin width 1 point.',fontsize=9,color=ink)
    fig.text(.385,.055,'The same 4,704 changes on 112 photos in both scatterplots. Gains measured in logits.',fontsize=9,color=ink)
    fig.savefig(out,dpi=160,facecolor='white')
    plt.close(fig)
if __name__=='__main__':draw(Path(__file__).with_name('prediction.png'))
