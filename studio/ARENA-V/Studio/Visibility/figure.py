"""Render exact experimental inputs and annotate the question pairs."""
from panels import render
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
C='#153f42'
fig=plt.figure(figsize=(11,4.7),facecolor='#f6f5ee')
fig.text(.045,.89,'Which color is on the requested side?',size=21,weight='bold',color=C)
fig.text(.045,.804,'One layout, two displays and two questions per display. Gray means hidden.',size=12,color=C)
for j,im in enumerate(render(32)):
    x=.045+j*.474
    ax=fig.add_axes([x,.196,.222,.52])
    ax.imshow(im)
    ax.axis('off')
    fig.text(x,.113,'Color on the '+['left','right'][j],size=12,color=C,weight='bold')
    for i,side in enumerate(['left','right']):
        u=x+.238
        y=.493-i*.252
        hidden=i!=j
        tint,ink=('#fbe7da','#943e25') if hidden else ('#dcefe9','#13574e')
        fig.add_artist(FancyBboxPatch((u,y),.178,.18,boxstyle='round,pad=.01,rounding_size=.015',
                     transform=fig.transFigure,facecolor=tint,linewidth=0))
        fig.text(u+.012,y+.112,'Ask about '+side,size=11,color=C)
        fig.text(u+.012,y+.035,'Hidden · A' if hidden else 'Red · C',color=ink,weight='bold',size=13)
fig.text(.045,.028,'Scene 32   /   Book 1     •     The boxes show the required answers. B means blue.',size=10,color='#51646a')
fig.savefig(Path(__file__).with_name('displays.png'),dpi=140)
