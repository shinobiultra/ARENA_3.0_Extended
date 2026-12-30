"""Reproduce the two video comparisons using only saved scores."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import motion


def fraction(y):
    # Compute each contrast as two mean differences.
    I,S,B,R = y.transpose(1,0,2)
    s = ((I-S)+(B-R))/4
    b = ((I-B)+(S-R))/4
    sb = ((I-S)-(B-R))/4
    energy = np.array([np.sum(v*v) for v in (s,b,sb)])
    np.testing.assert_allclose(energy.sum(),y.var(axis=1).sum(),atol=1e-10,rtol=0)
    return energy/energy.sum()


def plot():
    x = motion.load()["logits"].astype(float)
    y = x - x.mean(-1, keepdims=True)
    paired = (x[...,43]-x[...,45])[...,None]
    shares = np.stack((fraction(y[:24]), fraction(paired[:24])))
    distance = np.linalg.norm(y[28,1:]-y[28,0],axis=1)
    ink, sea, amber, plum = "#14324b", "#14796c", "#ba531e", "#68519d"
    with matplotlib.rc_context({"text.color":ink, "axes.labelcolor":ink, "xtick.color":ink,
                                "ytick.color":ink, "font.size":10.5, "axes.titlecolor":ink}):
        f,(a,b) = plt.subplots(1,2,figsize=(11,4.1),gridspec_kw={"width_ratios":[1.25,1]})
        f.subplots_adjust(left=.065,right=.985,bottom=.15,top=.75,wspace=.22)
        for ax,title,sub in (
            (a, "A   Which response?", "Share of variation over 24 vertical clips"),
            (b, "B   Almost a palindrome", "Distance from the original in centered logits"),
        ):
            ax.text(0,1.255,title,fontsize=14,weight="bold",transform=ax.transAxes,ha="left")
            ax.text(0,1.115,sub,fontsize=11,transform=ax.transAxes,ha="left")
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#dce8e7")
            ax.tick_params(length=0,pad=7)
            for s in ax.spines.values():
                s.set_visible(False)
        loc = np.arange(3)
        for j,(color,title) in enumerate(((sea,"All 174 logits"),(plum,"Down − up"))):
            values=100*shares[j]
            bars=a.bar(loc+(-.19 if not j else .19),values,width=.35,color=color,label=title)
            a.bar_label(bars,fmt="%.1f%%",padding=3,fontsize=9.5)
        a.set(ylim=(0,103),yticks=[0,25,50,75,100],yticklabels=['0%','25%','50%','75%','100%'],
              xticks=loc,xticklabels=['Within pair','Block order','Interaction'])
        a.legend(frameon=False,loc='upper right',fontsize=10)
        bars=b.bar(loc,distance,width=.54,color=[sea,sea,amber])
        b.bar_label(bars,fmt="%.3f",padding=4,fontsize=11)
        b.set(ylim=(0,3.05),yticks=[0,1,2,3],xticks=loc,
              xticklabels=['Swap inside','Flip blocks','Full reversal'])
        f.savefig(Path(__file__).with_name("reversal.png"),dpi=140)
        plt.close(f)


if __name__=="__main__":
    plot()
