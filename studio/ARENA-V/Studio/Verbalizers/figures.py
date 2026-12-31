"""Generate the course's new training-change and heterogeneity comparison."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from replay import LANES,read,bootstrap,cells,HERE
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
names=['Native language','Author age','Period','Hint AUROC','MATH pass@5','Taboo','Steering']
navy='#112e43'
colors=['#2a6972','#307ea3','#d87549','#923977']
bg='#fcf9f2'
fig,(left,right)=plt.subplots(1,2,figsize=(11,5.25),facecolor=bg,sharey=True)
fig.subplots_adjust(left=.16,right=.97,wspace=.31,top=.75,bottom=.18)
for ax in [left,right]:
    ax.set_facecolor(bg)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.set_xticks(np.linspace(-.06,.06,7))
    ax.set_xticklabels(['−.06','−.04','−.02','0','+.02','+.04','+.06'])
    ax.tick_params(axis='both',length=0,pad=7,labelcolor=navy)
    ax.set_xlim(-.064,.08)
    ax.grid(axis='x',color='#dee1dc',lw=.8)
    ax.axvline(0,color=navy,lw=1)
    ax.set_yticks(range(7),names)
left.set_ylim(6.6,-.6)
left.set_title('Twelve fixed runs · item bootstrap',color=navy,loc='left',size=12,fontweight='bold',pad=14)
right.set_title('Each recipe · mean of three runs',color=navy,loc='left',size=12,fontweight='bold',pad=14)
for i,lane in enumerate(LANES):
    d=read(lane)
    _,delta=bootstrap(d)
    lo,hi=np.quantile(delta[:,-1],[.025,.975])
    v=cells(d,np.ones((1,len(d['labels']))))[0][d['indices']]
    dif=v[-1]-v[1]
    left.plot([lo,hi],[i]*2,lw=4,color='#21766b',solid_capstyle='round')
    left.scatter(dif.mean(),i,facecolor=navy,edgecolor=bg,s=60,zorder=3)
    for j,x in enumerate(dif.reshape(4,3).mean(-1)):
        right.scatter(x,i+.12*(j-1.5),color=colors[j],marker=['o','s','^','D'][j],s=37,
                      label=['Baseline','Multilayer','Multiscale','Attention pooling'][j] if i==0 else None,zorder=3)
fig.text(.032,.908,'Do explanations improve with more training?',size=20,color=navy,fontweight='bold')
fig.text(.032,.844,'Change from iteration 100 to 500, using equal item rates within each steering concept. Each row has its own metric.',size=10.4,color=navy)
fig.text(.032,.043,'Left bars span the middle 95% of paired resamples.',color=navy,size=9)
fig.legend(loc='lower right',bbox_to_anchor=(.98,.018),ncol=4,frameon=False,handletextpad=.3,columnspacing=1.1,labelcolor=navy,fontsize=9)
fig.savefig(HERE/'changes.png',dpi=150)
