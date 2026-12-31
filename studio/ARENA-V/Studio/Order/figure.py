"""Plot blank-strip paired evidence and order effects. No web access."""
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from scoring import read,decompose,average,weights

large,small=read('primary')
paper='#f9f8f2';ink='#143332';rust='#aa3e24';teal='#0b6456';gray='#455d5e';line='#d6dace'
fig=plt.figure(figsize=(12,7.15),facecolor=paper)
fig.text(.065,.918,'One prefix, opposite changes in accuracy',fontfamily='DejaVu Serif',fontsize=24,color=ink)
fig.text(.066,.855,'Blank strip   /   592 photos per panel   /   Each dot shows one animal after swapping the two answer letters',fontsize=12,color=gray)
fig.text(.248,.787,'Immediate A versus B',size=12,fontweight='bold',color=ink,ha='center')
fig.text(.535,.787,'After forcing “ Answer:”',size=12,fontweight='bold',color=ink,ha='center')
fig.text(.832,.787,'Correct under both orders',size=12,fontweight='bold',color=ink,ha='center')
for row,(data,model) in enumerate([(small,'256M'),(large,'500M')]):
    w=weights(data['label'],data['breed'])
    res=decompose(data['logits'],data['label'])
    t=res['signed'][:,0]
    b=abs(res['L'][:,0])
    good=t>b
    rates=w@good
    ink_id=np.where(good,teal,np.where(t>0,rust,'#6d6c98'))
    y0=.485-.349*row
    fig.text(.028,y0+.125,model,fontsize=15,fontweight='bold',color=ink,rotation=90,ha='center',va='center')
    hi=max(b.max(),t.max())*1.04
    for j in range(2):
        ax=fig.add_axes([.103+.285*j,y0,.255,.265],facecolor=paper)
        for side in ax.spines.values():side.set_color(line)
        ax.plot([0,hi],[0,hi],c=ink,linewidth=1)
        ax.scatter(b[:,j],t[:,j],c=ink_id[:,j],s=9,alpha=.53,edgecolor='none')
        ax.set_xlim(0,hi)
        ax.set_ylim(min(-.08,t.min())-.045*hi,hi)
        ax.set_xticks(np.arange(0,hi,.5 if hi<3 else 1))
        ax.tick_params(labelsize=9,length=0,pad=4,colors=gray)
        ax.axhline(0,color='#c5cbbe',lw=.8,ls='--',zorder=-2)
        if j==0:ax.set_ylabel('True S',color=gray)
        if row:ax.set_xlabel('Common letter term  |L|',color=gray)
    ax=fig.add_axes([.712,y0+.012,.234,.236],facecolor=paper)
    for side in ax.spines.values():side.set_visible(False)
    ax.set_xticks([]);ax.set_yticks([])
    ax.set_xlim(0,1.05);ax.set_ylim(-.9,1.87)
    for j,cap in enumerate(['Immediate','With prefix']):
        ax.text(0,1.44-j,cap,fontsize=10,color=gray)
        ax.barh([1-j],[1.],height=.37,color='#dfe6dc')
        ax.barh([1-j],[rates[j]],height=.37,color=teal)
        ax.text(rates[j]+.02,1-j,f'{rates[j]:.2%}',color=ink,va='center',fontsize=11,fontweight='bold')
    ax.text(0,-.78,f'{100*(rates[1]-rates[0]):+.3f} percentage points',color=rust if row==0 else teal,size=12,fontweight='bold')
handles=[Line2D([],[],marker='o',ms=7,lw=0,color=c,label=s) for c,s in [(teal,'Correct in both orders'),(rust,'Positive true S, too small'),('#6d6c98','Nonpositive true S')]]
fig.legend(handles=handles,loc='lower center',ncols=3,frameon=False,bbox_to_anchor=(.5,-.001))
fig.savefig('paired.png',dpi=166,bbox_inches='tight',pad_inches=.24,facecolor=paper)
