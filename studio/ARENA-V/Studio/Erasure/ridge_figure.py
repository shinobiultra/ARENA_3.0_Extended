"""Run from this directory. Plot the stored comparison."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
here=Path(__file__).resolve().parent
with (here/'ridge.csv').open(encoding='utf-8') as f: rows=list(csv.DictReader(f))
take=lambda key:np.array([float(r[key]) for r in rows])
paper='#f9f8f2';ink='#143332';rust='#aa3e24';teal='#0b6456';gray='#455d5e';line='#d6dace'
fig=plt.figure(figsize=(11.5,6.1),facecolor=paper)
fig.text(.065,.91,'Which cost did the eraser minimize?',fontfamily='DejaVu Serif',fontsize=23,color=ink)
fig.text(.066,.84,'CLIP · 857 evaluation photos · Correct on both CAT and DOG displays · Equal weight for each species',fontsize=11.4,color=gray)
x=np.arange(12)
i=np.flatnonzero(take('selected'))[0]
top,bot=[fig.add_axes(r,facecolor=paper) for r in ([.084,.445,.872,.305],[.084,.18,.872,.2])]
for ax in [top,bot]:
    for s in ax.spines.values():s.set_visible(False)
    ax.set_xticks(x)
    ax.set_xlim(-.12,11.12)
    ax.tick_params(length=0,pad=8,colors=gray)
    ax.set_axisbelow(True)
    ax.axvspan(i-.36,i+.36,color='#e0ebdb',zorder=-1)
    ax.grid(axis='y',color=line)
top.set_xticklabels([])
top.set_ylim(54,104)
top.set_yticks([60,80,100],['60%','80%','100%'])
for k,c,marker in [('raw',teal,'o'),('ball',rust,'D')]:
    top.plot(x,take(k)*100,marker=marker,color=c,lw=2,ms=5)
top.text(.55,57.,'58.34% robust',color=rust,fontweight='bold',fontsize=10)
top.text(.04,91.,'99.05% nominal',color=teal,fontweight='bold',fontsize=10)
top.annotate('99.22% robust\nselected on calibration',xy=(i,99),xytext=(i-.46,66),ha='center',color=rust,
             arrowprops={'arrowstyle':'-','color':rust,'shrinkB':8},fontsize=11)
top.text(11,83.,'95.71% robust',ha='right',color=rust,fontweight='bold',fontsize=10)
bot.plot(x,take('readout'),marker='s',color=gray,lw=2,ms=4)
bot.set_yticks([0,100,200])
bot.set_ylim(0,250)
bot.set_xticklabels(['Zero']+['$10^{'+str(k)+'}$' for k in range(-10,0)]+['Limit'])
bot.text(3.,169.,'Sensitivity of the edited score to input error',color=gray,fontsize=11)
fig.text(.064,.046,'Ridge penalty     /     Zero gives minimum average distortion. The limit gives an orthogonal projection. Both keep the mean constraint.',color=gray,fontsize=10)
fig.savefig(here/'ridge.png',bbox_inches='tight',pad_inches=.28,facecolor=paper,dpi=165)
