"""Two systems and two readout sites. Photograph is the displayed unit."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from association import panel,center,decompose
from mix import law,mix,turns
p=panel('extension')
z,mu,cov,coef=law(p)
w=p['w'];g=p['label']
fig,axes=plt.subplots(1,3,figsize=(13.1,4.7),gridspec_kw={'width_ratios':[1.1,1.1,1]})
colors=['#aa492e','#126e60']
for i,ax in enumerate(axes[:2]):
    j=i+1
    for s,label in enumerate(('Cats','Dogs')):
        sub=g==s
        ax.scatter(z[sub,0],z[sub,j],s=7,alpha=.19,c=colors[s],linewidths=0,rasterized=True)
        ax.scatter(*mu[s,[0,j]],s=70,color=colors[s],label=label,zorder=4,edgecolors='white',linewidths=.8)
        x=np.quantile(z[sub,0],[.01,.99])
        y=mu[s,j]+(x-mu[s,0])*cov[s,0,j]/cov[s,0,0]
        ax.plot(x,y,c=colors[s],lw=2.3,zorder=3)
    ax.plot(mu[:,0],mu[:,j],color='#172d39',ls='--',lw=1.5)
    ax.set_xlabel('CLIP margin loss')
    ax.set_ylabel('Assistant margin loss')
    r=decompose(z[:,[0,j]],p['breed'],w)
    ax.set_title(['Immediate letters','After the prefix'][i],loc='left',size=13,weight='bold',pad=10)
    ax.text(.05,.94,'Pooled '+f'{r[0]:+.3f}',transform=ax.transAxes,color='#142e3c',size=11,weight='bold')
ax=axes[2]
px=np.linspace(0,1,501)
vals=np.array([mix(coef,x) for x in px])
ax.axhline(0,color='#87929a',lw=1)
ax.plot(px,vals[:,0],color='#1c5d86',label='Immediate',lw=2)
ax.plot(px,vals[:,1],color='#6b419c',label='After prefix',lw=2)
ax.set(xlim=(0,1),ylim=(-.81,.5),xlabel='Target share of cats',ylabel='Pooled correlation')
ax.set_title('Change only the mixture',loc='left',size=13,weight='bold',pad=10)
ax.xaxis.set_major_formatter(PercentFormatter(1))
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',color='#d9e3eb')
    ax.set_axisbelow(True)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.19,.06),ncols=2,frameon=False)
fig.legend(*axes[2].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.82,.06),ncols=2,frameon=False)
fig.text(.5,.025,'A point is one photo. Solid lines fit each species. Dashes connect the two balanced species means.',ha='center',color='#334155',size=10)
fig.tight_layout(rect=(0,.13,1,1),w_pad=1.35)
fig.savefig(Path(__file__).with_name('mixtures.png'),dpi=165)
