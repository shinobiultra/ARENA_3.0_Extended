"""Exploratory test on every context in which a group can be inserted."""
import numpy as np
from gates import ALL,read,weights
from analysis_game import groups,game,HERE


def effects(x,g):
    """x has shape [..., masks]. Returns base masks, all increments and T."""
    x=np.asarray(x,float)
    if not 0<g<x.shape[-1]:raise ValueError('bad group')
    ids=np.arange(x.shape[-1])
    ids=ids[(ids&g)==0]
    return ids,x[...,ids|g]-x[...,ids],x[...,-1]-x[...,0]

def report(d):
    w=weights(d['label'],d['breed'])
    for observer in [0,1]:
        x=d['scores'][...,observer].astype(float)
        for k in [0,1]:
            v=x[:,k]
            print('observer, display',observer,k)
            for g in [32,256,288]:
                ids,delta,T=effects(v,g)
                slack=delta-.5*T[:,None]
                count=(slack>0).sum()
                row,j=np.unravel_index(slack.argmin(),slack.shape)
                assert np.all(T>0)
                relative=delta/T[:,None]
                print('mask',g,'above half',count,'of',slack.size,'range',relative.min(),relative.max())
                if g==288:
                    print('smallest slack',d['id'][row],ids[j],'T, effect, slack',T[row],delta[row,j],slack[row,j])
                    print('fraction of photos over half in every context',w@(slack>0).all(1))
                    alone=(v[:,ids|32]-v[:,ids])+(v[:,ids|256]-v[:,ids])
                    interaction=delta-alone
                    print('separate gains above half',int((alone>.5*T[:,None]).sum()),
                          'smallest slack',float((alone-.5*T[:,None]).min()))
                    print('interaction range',interaction.min(),interaction.max())
                    flips=(v[:,ids]<0)&(v[:,ids|g]>0)
                    switched=(v[:,0]<0)&(v[:,-1]>0)
                    print('strict switches in contexts',flips.sum(),'photos switching in every context',
                          flips.all(1).sum(),'natural endpoint switches',switched.sum())
                    assert np.all(~flips.all(1)|switched)
            if observer==0:
                _,_,cand=groups((w@v)[None])
                print('pairs passing endpoint check',[(int(i)) for i in cand if i.bit_count()==2])

def plot(d):
    import matplotlib.pyplot as plt
    w=weights(d['label'],d['breed'])
    labels=['Lower strip','Upper strip']
    palette=['#087769','#af4d31'];fg='#15393B';quiet='#53696C'
    plt.rcParams.update({'font.size':10,'text.color':fg,'axes.labelcolor':fg,
                         'xtick.color':quiet,'ytick.color':quiet})
    fig,ax=plt.subplots(1,2,figsize=(11.2,4.7))
    fig.subplots_adjust(left=.085,right=.97,bottom=.20,top=.75,wspace=.31)
    fig.text(.028,.89,'Two heads carry most of the printed-word effect',fontsize=17,weight='bold')
    fig.text(.028,.82,'Every photo, both displays. The hardest background of other heads changes from photo to photo.',fontsize=11,color=quiet)
    for a in ax:
        a.spines[:].set_visible(False)
        a.tick_params(length=0,pad=7)
        a.grid(axis='y',color='#dfe6e2')
        a.set_axisbelow(True)
    for j,g in enumerate([32,288]):
        a=ax[j]
        for k in (0,1):
            ids,delta,t=effects(d['scores'][:,k,:,0],g)
            vals=np.min(delta/t[:,None],axis=1)*100
            i=np.argsort(vals)
            # Sort and plot the empirical quantile function with the prescribed weights.
            cp=np.r_[0,np.cumsum(w[i])]*100
            a.stairs(vals[i],cp,color=palette[k],lw=2,label=labels[k],baseline=None)
            a.scatter(0,vals[i][0],color=palette[k],s=22,zorder=3)
        a.set(xlim=(-2,102),ylim=(20,85),xticks=[0,25,50,75,100],yticks=range(20,90,10))
        a.axhline(50,color=fg,lw=1,ls='--')
        a.set_xlabel('Weighted percentile of photos',labelpad=9)
        a.text(.03,.93,['Head 5','Heads 5 and 8 together'][j],weight='bold',transform=a.transAxes,fontsize=12)
    ax[0].set_ylabel('Smallest share across contexts (%)')
    ax[0].legend(frameon=False,loc='upper left',bbox_to_anchor=(0,.88),ncol=2,fontsize=9)
    fig.savefig(HERE/'contexts.png',dpi=166,facecolor='#FFFEFA')
    plt.close(fig)
if __name__=='__main__':
    d=read('hold')
    report(d)
    plot(d)
