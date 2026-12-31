"""Descriptive comparison of independent re-pairings inside each fixed breed."""
from pathlib import Path
import numpy as np
from evaluate import load_scores,strata,score,weights
from geometry import corr,residuals

ROOT=Path(__file__).resolve().parent


def compute(panel,reps=100_000):
    data=load_scores(panel)
    Y,B=data['label'],data['breed']
    w=weights(Y,B)
    m,f,joint=score(data)
    rng=np.random.default_rng(81507)
    draws=np.zeros(reps)
    mu,lo,hi,variance=0.,0.,0.,0.
    variable=0
    for _,_,ix,v in strata(Y,B):
        n=len(ix)
        a,b=f[ix].sum(0)
        p,q=a/n,b/n
        lo+=v*max(0,p+q-1)
        hi+=v*min(p,q)
        mu+=v*p*q
        variance+=v*v*p*(1-p)*q*(1-q)/(n-1)
        variable+=int(0<a<n and 0<b<n)
        draws+=v*rng.hypergeometric(a,n-a,b,reps)/n
    value=w@joint
    assert lo-1e-12<=value<=hi+1e-12
    assert abs(draws.mean()-mu)<6*(variance/reps)**.5
    assert 0.96<draws.var()/variance<1.04
    print(panel,'n',len(w),'variable breeds',variable)
    print('min, value, mean, max, SD',lo,value,mu,hi,variance**.5)
    print('inclusive upper tail estimate',np.mean(draws>=value-1e-12))
    effects=m[:,:,1]-m[:,:,2]
    stats=[]
    for x in [f,effects]:
        stats.append([corr(x,w),corr(residuals(x,Y,B),w)])
    return dict(range=[lo,hi],mu=mu,value=value,stats=np.array(stats))


def figure(both):
    import matplotlib.pyplot as plt
    fg='#14363A';a='#AF4329';b='#147765';quiet='#53696C';grid='#DDE4DE'
    plt.rcParams.update({'font.size':10,'text.color':fg,'axes.labelcolor':fg,
                         'xtick.color':quiet,'ytick.color':quiet,'font.family':'DejaVu Sans'})
    fig,ax=plt.subplots(1,2,figsize=(11.4,4.7))
    fig.subplots_adjust(left=.085,right=.97,bottom=.245,top=.75,wspace=.31)
    for x in ax:
        x.spines[:].set_visible(False)
        x.grid(axis='x',color=grid,linewidth=.7,zorder=0)
        x.tick_params(length=0,pad=7)
        x.set_axisbelow(True)
    fig.text(.024,.892,'Both encoders flip on roughly 77% of photos after weighting',
             fontsize=17,weight='bold')
    fig.text(.024,.825,'Fixed breed totals leave little room for excess overlap. The signed score changes still move together.',fontsize=11,color=quiet)
    left,right=ax
    for i,rec in enumerate(both):
        y=1-i
        lo,hi=np.multiply(rec['range'],100)
        left.plot([lo,hi],[y,y],color='#B7CAC4',lw=9,solid_capstyle='round')
        left.scatter(rec['value']*100,y,c=a,s=82,zorder=4,label='Observed' if not i else None)
        left.vlines(rec['mu']*100,y-.13,y+.13,color=fg,lw=2.5,zorder=5,label='Random pairing mean' if not i else None)
        left.text(rec['value']*100,y+.235,f"{rec['value']*100:.2f}%",ha='center',color=a,weight='bold')
        for u in (lo,hi):left.text(u,y-.29,f'{u:.2f}',ha='center',color=quiet,fontsize=9)
    left.set(yticks=[0,1],yticklabels=['3,077','592'],ylim=(-.53,1.56),xlim=(75.75,79.7),xticks=[76,77,78,79])
    left.set_xlabel('Permitted joint flip rate (%)',labelpad=7)
    left.legend(ncol=2,frameon=False,bbox_to_anchor=(.50,-.27),loc='upper center',fontsize=9,columnspacing=1.2)
    right.axvline(0,color=fg,linewidth=.8)
    for j in range(2):
        for i,rec in enumerate(both):
            y=3-2*j-i
            x0,x1=rec['stats'][j]
            right.plot([x0,x1],[y,y],lw=2,c=grid)
            for x,c,s in [(x0,a,-1),(x1,b,1)]:
                right.scatter(x,y+.045*s,c=c,s=45,zorder=4)
                right.text(x,y+.045*s+.17*s,f'{x:+.2f}',ha='center',va='center',fontsize=9,color=c)
    right.set(yticks=range(4),yticklabels=['Shift · 3,077','Shift · 592','Flip · 3,077','Flip · 592'],
              xlim=(-.17,.84),ylim=(-.65,3.55),xticks=[0,.2,.4,.6,.8])
    right.set_xlabel('Correlation across the two systems',labelpad=7)
    for c,label in [(a,'Before centering'),(b,'Centered by breed')]:
        right.scatter([],[],c=c,s=45,label=label)
    right.legend(ncol=2,frameon=False,bbox_to_anchor=(.5,-.27),loc='upper center',fontsize=9,columnspacing=1.1)
    fig.savefig(ROOT/'overlap.png',dpi=166,facecolor='#FFFEFA')
    plt.close(fig)


if __name__=='__main__':
    figure([compute(name) for name in ['primary','extension']])
