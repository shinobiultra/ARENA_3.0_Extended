"""Scenes and empirical contrasts from the two-time compatibility test."""
import numpy as np
from analysis import HERE,check,decompose
from scenes import draw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    with np.load(HERE/'scores.npz',allow_pickle=False) as d:
        check(d)
        imgs=draw(int(d['seed'][0]))[1]
        main=decompose(np.diagonal(d['grid'],axis1=-2,axis2=-1))
        low=decompose(d['low'])
    fg='#183746';teal='#087568';red='#bd502d';grey='#dce6e3'
    fig=plt.figure(figsize=(11.5,5.6))
    fig.text(.04,.92,'Position words change the test',weight='bold',color=fg,fontsize=19)
    fig.text(.04,.86,'Stable Diffusion v1.5    /    64 paired layouts    /    Denoising score at t = 500',fontsize=11,color=fg)
    for i,lab in enumerate(['Red at left','Blue at left']):
        ax=fig.add_axes([.04,.45-i*.341,.18,.3])
        ax.imshow(imgs[i]);ax.set_axis_off()
        ax.set_title(lab,fontsize=10,color=fg)
    ax=fig.add_axes([.305,.174,.275,.565])
    a,b=1e6*main['left'],1e6*main['right']
    lo,hi=min(a.min(),b.min())-45,max(a.max(),b.max())+45
    ax.set_xlim(lo,hi);ax.set_ylim(lo,hi)
    ax.scatter(a,b,color=teal,alpha=.72,s=21)
    ax.axhline(0,color='#879699',lw=.8);ax.axvline(0,color='#879699',lw=.8)
    ax.plot([lo,hi],[-lo,-hi],ls='--',color=red)
    ax.set_title('One point per layout and noise draw',loc='left',size=11,color=fg)
    ax.set_xlabel('Left mentioned first',color=fg)
    ax.set_ylabel('Right mentioned first',color=fg)
    ax.tick_params(labelsize=9)
    fig.text(.30,.051,'Mean margins × 10⁶. Dashed line marks B = 0.',color=fg,fontsize=9)
    ax=fig.add_axes([.66,.215,.30,.525])
    ax.set_title('How often did the score win?',size=11,loc='left',color=fg)
    w=main['margin']
    X=np.stack([(w>0).sum((0,1))/128,(w>0).all(1).sum(0)/64,np.full(2,(w>0).all((1,2)).mean())])
    for j,c in enumerate([teal,red]):
        x=np.arange(3)+.33*j-.165
        ax.bar(x,X[:,j],width=.30,color=c,label=('Left first','Right first')[j])
        for a,b,n in zip(x,X[:,j],[128,64,64]):
            ax.text(a,b+.02,f'{int(n*b)}/{n}',ha='center',color=c,fontsize=9,weight='bold')
    ax.set_xticks(np.arange(3),['Individual','Both images','All four'])
    ax.tick_params(axis='x',labelsize=9)
    ax.set_yticks([0,.25,.5,.75,1.],['0','25%','50%','75%','100%'])
    ax.set_ylim(0,1);ax.spines[['left','top','right']].set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis='y',color=grey);ax.legend(loc='upper right',frameon=False)
    fig.text(.663,.095,'All four requires success under both orders.',fontsize=9,color=fg)
    for ax in fig.axes:ax.tick_params(colors=fg)
    fig.savefig(HERE/'positions.png',dpi=165)
    plt.close(fig)
    for z in [main,low]:
        l,r=z['left'],z['right']
        print('both assignments',((l>0)&(r>0)).sum(),'same sign',(np.sign(l)==np.sign(r)).sum())
        print('Mean |B|, |H|',np.mean(abs(z['B'])),np.mean(abs(z['H'])))
if __name__=='__main__':main()
