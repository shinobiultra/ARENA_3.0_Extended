"""Generate the study lineage handout. Positions are schematic, not chronological."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
fig,ax=plt.subplots(figsize=(11.4,6.6))
fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(0,1140),ylim=(660,0))
ax.axis('off')
paper='#faf9f2'
fig.patch.set_facecolor(paper)
ink='#142f38'; muted='#466067'; teal='#125749'; rust='#a43d27'; blue='#165d8d'
def word(x,y,s,size=10,color=ink,strong=False,ha='left'):
    ax.text(x,y,s,fontsize=size,color=color,fontweight='semibold' if strong else 'normal',ha=ha,va='center')
def box(x,y,w,h,tag,title,sub,fill,accent=ink):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=9',facecolor=fill,edgecolor='none'))
    word(x+16,y+18,tag,9,accent,True)
    word(x+16,y+44,title,13,ink,True)
    for i,line in enumerate(sub.split('|')):word(x+16,y+68+19*i,line,10,muted)
def flow(x,y,u,v,c=muted):
    ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',mutation_scale=12,color=c,lw=1.5))
word(38,30,'Count the photographs before counting the papers',20,ink,True)
word(39,59,'Each colored box is a set of images. Arrows mark one dependency worth testing. Card sizes do not encode sample size.',11,muted)
word(38,94,'OXFORD-IIIT PET    /    OFFICIAL TEST',10,teal,True)
box(38,116,302,107,'592 PHOTOS   ·   D','Primary','Transfer, Pets, Order|296 of these receive internal swaps.','#d7ede4',teal)
box(490,116,612,107,'3,077 OTHER TEST PHOTOS   ·   E','Extension','Transfer and Pets repeat the contrasts. Crossed varies the observer.|Mixtures joins the same image records to study response correlations.','#d7ede4',teal)
flow(341,180,489,180,teal)
word(415,140,'labels or',10,teal,False,'center')
word(415,158,'frozen slopes',10,teal,False,'center')
flow(815,224,815,259,teal)
word(832,242,'reuse E',9,teal,True)
word(38,252,'TRAINVAL   /   DISJOINT FROM D AND E',10,blue,True)
box(38,270,375,103,'74 + 148 PHOTOS   ·   H','Coalitions','Choose heads on 74 and test on 148.|Reuse all 148 for the second strip.','#dce9f3',blue)
box(490,261,612,112,'E AGAIN   ·   1,776 FIT   /   444 CALIBRATE   /   857 EVALUATE','VisualSAE, Erasure and the sign controls','These partitions are disjoint within this analysis. All appeared in E.|A newly fitted method on these data is another question on the same roster.','#f2e4d7',rust)
flow(801,375,801,443,rust)
word(813,402,'fixed affine readers',10,rust,True)
flow(229,376,229,443,blue)
word(242,402,'fixed head pair',10,blue,True)
box(38,446,375,108,'224 CIFAR-10 PHOTOS   ·   L','Lexicon','Change the background, then the words.|Hold the photos fixed across word tests.','#e7e2ee','#655384')
box(490,446,612,108,'2,368 OTHER TRAINVAL PHOTOS   ·   P','Placement','Cross position, case, offset and noun. Score the same 16 displays per|photo for all four readers. Add two blanks. Use the photo as the unit.','#dce9f3',blue)
ax.plot([38,1102],[581,581],color='#c1cdc5')
word(38,605,'6,259 scored Oxford-IIIT Pet files',13,ink,True)
word(38,633,'D + E + H + P. The two practice images are excluded. Distinct files do not establish distinct subjects or absence from pretraining.',10,muted)
fig.savefig(Path(__file__).with_name('lineage.png'),dpi=145)
