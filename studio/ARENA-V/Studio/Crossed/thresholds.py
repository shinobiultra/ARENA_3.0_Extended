"""Exploratory ceiling for a scalar score offset on this exact test set."""
import numpy as np
from classify import read,compare,outcomes,fit,load_scores,fingerprint,weights
from pathlib import Path
HERE=Path(__file__).resolve().parent

def sweep(cat,dog,y,w):
    # One common threshold is applied to both versions. High is cat.
    edge=np.where(y==0,np.minimum(cat,dog),np.maximum(cat,dog))
    if not np.all(np.isfinite(edge)):raise ValueError('nonfinite')
    points,inv=np.unique(edge,return_inverse=True)
    # From a threshold below all data, raise across one complete tied group at a time.
    jumps=np.bincount(inv,weights=w*(2*y.astype(float)-1))
    value=w@(y==0)+np.r_[0,jumps.cumsum()]
    best=int(value.argmax())
    return value[best],np.r_[-np.inf,points][best],np.r_[points,np.inf][best]

def details():
    d,z=read()
    head=fingerprint(fit(load_scores('primary')))
    y,b=d['label'].astype(int),d['breed']
    w=weights(y,b)
    out={}
    for j,k in enumerate(['clip','sig']):
        scores,_=compare(d,z,head,k,j)
        out[k]={}
        print(k)
        for key in ['native','blankfit','short','photo']:
            x=scores[key]
            t=outcomes(x,y)
            best,lo,hi=sweep(x[:,1],x[:,3],y,w)
            c=np.nextafter(hi,lo) if np.isfinite(hi) else np.nextafter(lo,hi)
            if np.isfinite(hi) and np.isfinite(lo):c=lo+(hi-lo)/2
            assert lo<c<hi
            at=lambda u: w@((x[:,[1,3]]-u)*(1-2*y[:,None])>0).all(1)
            assert abs(at(c)-best)<1e-10
            print(key,'dual, ceiling, open thresholds',at(0),best,lo,hi)
            if key=='blankfit':
                v=head[k][0]-head[k][1]
                axis=(d[k+'_text'][::2]-d[k+'_text'][1::2]).astype(float).mean(0)
                offset=v@head[k].mean(0)
                print('cosine between axes',v@axis/np.linalg.norm(v)/np.linalg.norm(axis))
                print('fit slope without intercept',at(-offset),'original threshold on uncentered score',offset)
            out[k][key]=(t['shared'],np.abs(t['word']),at(0),best)
    return out

def draw(out):
    import matplotlib.pyplot as plt
    fg='#183839';green='#146d60';red='#B1482E';gray='#627477'
    plt.rcParams.update({'font.size':10,'text.color':fg,'axes.labelcolor':fg,
                         'axes.titlelocation':'left','xtick.color':gray,'ytick.color':gray})
    fig,axes=plt.subplots(2,2,figsize=(10,7.5))
    fig.subplots_adjust(left=.095,bottom=.105,top=.803,right=.965,wspace=.22,hspace=.43)
    fig.text(.028,.938,'One image, two words, two ways to decide',weight='bold',size=18)
    fig.text(.028,.895,'Each dot is a photograph. Both words give the correct answer only below the diagonal.',color=gray,size=11)
    fig.text(.028,.862,'Percentages give equal weight to species and breeds within species. Axes use each observer’s units.',color=gray,size=10)
    for row,k in enumerate(['clip','sig']):
        for col,key in enumerate(['native','blankfit']):
            ax=axes[row,col]
            a,b,hit,ceiling=out[k][key]
            high=max(a.max(),b.max())*1.03
            ax.fill_between([0,high],[0,high],0,color='#E9F5ED')
            ax.plot([0,high],[0,high],c=green,lw=1)
            ax.axvline(0,c='#ACC0B7',lw=.8)
            for flag,c in [(False,red),(True,green)]:
                keep=(a>b)==flag
                ax.scatter(a[keep],b[keep],s=7,c=c,alpha=.31,linewidths=0)
            ax.set(xlim=(min(-high*.06,a.min()*1.04),high),ylim=(0,high))
            ax.spines[['top','right']].set_visible(False)
            for side in ['bottom','left']:ax.spines[side].set_color('#C7CFCC')
            if not col:ax.set_ylabel('Absolute word contrast')
            if row:ax.set_xlabel('Signed midpoint')
            label=['CLIP','SigLIP'][row]+' · '+['Captions','Blank-trained reader'][col]
            ax.set_title(label,pad=9,weight='bold',fontsize=11,color=fg)
            ax.text(1,1.055,f'{hit:.1%} both',transform=ax.transAxes,ha='right',color=green,weight='bold')
    fig.savefig(HERE/'observers.png',dpi=166,facecolor='#FFFEFA')
    plt.close(fig)
if __name__=='__main__':draw(details())
