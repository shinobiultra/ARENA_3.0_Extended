"""Small, offline diagrams for Wiring. No verifier logic lives here."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import matplotlib.patheffects as pe

INK='#102637'
TEAL='#086453'
PURPLE='#613c89'
AMBER='#a33d16'
LIGHT='#f3f6f7'

def _axes(w,h):
    fig,ax=plt.subplots(figsize=(w,h),facecolor='white')
    ax.set_xlim(0,w)
    ax.set_ylim(0,h)
    ax.set_aspect('equal')
    ax.axis('off')
    fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
    return fig,ax

def cards(X,titles):
    fig,ax=_axes(3*len(titles),2.6)
    for k,(row,title) in enumerate(zip(X,titles,strict=True)):
        start=3*k+.1
        ax.text(start+1.35,2.3,title,ha='center',color=INK,fontsize=12,weight='bold')
        ax.add_patch(FancyBboxPatch((start,.87),2.7,1.08,boxstyle='round,pad=.02,rounding_size=.15',
                                    lw=0,fc=INK))
        for j,label in enumerate(('L','R')):
            x=start+.71+j*1.28
            on=row[j]>0
            ax.add_patch(Circle((x,1.42),.235,fc='#ffda65' if on else INK,ec='white',lw=1.5))
            ax.text(x,1.42,label,va='center',ha='center',weight='bold',
                    color=INK if on else 'white',fontsize=11)
            t='on' if row[j+2]>0 else 'off'
            ax.text(x,.48,f'{label} {t}',ha='center',va='center',color=PURPLE,
                    fontsize=12,bbox=dict(boxstyle='round,pad=.35',facecolor='#f3edf6',edgecolor='none'))
    plt.show()
    plt.close(fig)

def wiring():
    fig,ax=_axes(13.5,5.7)
    def box(x,y,w,h,fc=LIGHT):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04,rounding_size=.12',
                                    lw=1,ec='#d5dee3',fc=fc))
    def txt(x,y,s,c=INK,size=12):
        ax.text(x,y,s,ha='center',va='center',fontsize=size,color=c)
    def arrow(i,x,y,X,Y,c=INK):
        a=ax.annotate('',xy=(X,Y),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.7,color=c))
        a.arrow_patch.set_path_effects([pe.Stroke(linewidth=5, foreground='white'),pe.Normal()])
        ax.text(.72*x+.28*X,.72*y+.28*Y,str(i),color='white',ha='center',va='center',
                fontsize=10,bbox=dict(boxstyle='circle,pad=.22',fc=c,ec='white'),zorder=8)
    for x,s in [(.65,'Slot'),(3.9,'Encode'),(9.2,'Multiply'),(12.6,'Sum')]:
        txt(x,5.34,s,INK,12)
    levels=(4.45,3.35,2.05,.95)
    for i,(y,label) in enumerate(zip(levels,['$x_L$','$x_R$','$t_L$','$t_R$'])):
        txt(.65,y,label,TEAL if i<2 else PURPLE,15)
        arrow(i,1.0,y,2.48,y,TEAL if i<2 else PURPLE)
    box(2.56,2.95,2.68,1.9,'#def1e9')
    box(2.56,.55,2.68,1.9,'#f3edf6')
    box(8.43,2.95,1.54,1.9)
    box(8.43,.55,1.54,1.9)
    box(11.9,1.95,1.4,1.5,'#fff4d9')
    for i,(y,label) in enumerate(zip(levels,[r'$u=(x_L+x_R)/2$',r'$v=(x_L-x_R)/2$',
                                            r'$m=(t_L+t_R)/2$',r'$r=(t_L-t_R)/2$'])):
        txt(3.90,y,label,TEAL if i<2 else PURPLE,13)
    for k,j in enumerate([0,2,1,3]):
        arrow(4+k,5.3,levels[j],8.37,levels[k],TEAL if j<2 else PURPLE)
    txt(9.2,3.9,'$u m$',INK,15)
    txt(9.2,1.5,'$v r$',INK,15)
    txt(12.6,2.7,r'$a+\theta b$',INK,14)
    arrow(8,10.02,3.9,11.86,3.14)
    arrow(9,10.02,1.5,11.86,2.26)
    txt(11.58,3.57,'$a$')
    txt(11.58,1.83,'$b$')
    txt(6.7,.26,'Each number marks one message. A line crossing has no gate of its own.',INK,10)
    plt.show()
    plt.close(fig)

def depth(counts):
    labels=['Restored from donor','Removed from live']
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.25),sharey=True,facecolor='white')
    for i,ax in enumerate(axes):
        y=counts if not i else counts[::-1]
        ax.bar(range(len(y)), y, color=TEAL if i==0 else PURPLE,width=.72)
        ax.set_xticks(range(len(y)))
        ax.set_ylim(0,max(y)+2)
        ax.set_xlabel(labels[i]+' · number of messages',color=INK)
        ax.spines[['top','right']].set_visible(False)
        for k,v in enumerate(y):
            if v:ax.text(k,v+.22,str(v),ha='center',color=INK)
    axes[0].set_ylabel('Masks separating the verifiers')
    fig.tight_layout()
    plt.show()
    plt.close(fig)
