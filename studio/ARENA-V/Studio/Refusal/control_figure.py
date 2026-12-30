"""Draw the empirical distribution of control effects. Reads controls.csv."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
here=Path(__file__).resolve().parent
t=np.genfromtxt(here/'controls.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
fig,axes=plt.subplots(1,2,figsize=(11,4.35))
colors=['#667181','#216eaa','#992f38','#118373']
for i,(k,name) in enumerate(zip(['isotropic','photo','breed','balanced'],
                                  ['Isotropic','Sign per photo','Sign per breed','24 / 24 within breed'])):
    a=t[t['family']==k]
    for ax,field in zip(axes,['abs_cos','evaluation']):
        ax.plot(np.arange(1,1025)/1024,np.sort(a[field]),lw=2.2,label=name,color=colors[i])
        if field=='evaluation':
            v=a[field][a['chosen']==1][0]
            x=np.mean(a[field]<=v)
            ax.plot(x,v,'o',color=colors[i],markeredgecolor='white',markersize=7,clip_on=False)
for ax,title in zip(axes,['Absolute cosine with the fitted direction','Both displays identify the animal']):
    ax.set_title(title,fontsize=12,weight='bold',loc='left',pad=10)
    ax.set(xlim=(0,1.04),ylim=(-.025,1.035),xlabel='Percentile within the control family')
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d9e3eb')
    ax.spines[['top','right']].set_visible(False)
axes[1].yaxis.set_major_formatter(PercentFormatter(1))
axes[1].axhline(.9780509,color='#222c40',ls='--',lw=1,zorder=1)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncols=4,bbox_to_anchor=(.5,.075),frameon=False)
fig.text(.5,.038,'Right panel  •  dots mark choices made on calibration. Dashed line marks the fitted projection.',ha='center',color='#334155',fontsize=10)
fig.tight_layout(rect=(0,.17,1,1),w_pad=2.6)
fig.savefig(here/'controls.png',dpi=150)
