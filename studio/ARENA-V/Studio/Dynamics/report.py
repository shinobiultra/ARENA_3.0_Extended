"""Recompute the evidence tables offline. Use --plot to redraw the figure."""
import argparse
import numpy as np
import balanced
import roster


def analyze(data,extra):
    """Check signs against actual key/label locations rather than relying on bit names."""
    ids = data["ids"]
    keys = ids[...,[2,7]]
    label_left = ids[...,3]
    target = ids[...,-1].copy()
    target[2] = target[1]  # pseudo-target for the absent-key control
    on_left = target==keys[...,0]
    assert np.all(on_left^(target==keys[...,1]))
    orient = (on_left==(label_left==data["labels"][...,0,None])).astype(int)*2-1
    assert np.all(orient==orient[0,0])
    intact = data["margin"].astype(float)*orient
    swapped = data["swaps"].astype(float)*orient[...,None]
    effect = (intact[...,None]-swapped).mean(-2)
    raw = data["profiles"].astype(float)
    np.testing.assert_allclose(effect,raw[...,-1],atol=2e-6,rtol=0)
    dev = raw[-1,0].mean(0)
    win = int(dev[:,2].argmax())
    others = [j for j in range(24) if j!=win and j//4==win//4]
    match = min(others,key=lambda j:abs(dev[j,0]-dev[win,0]))
    heads = [win,match]
    np.testing.assert_array_equal(heads,data["addresses"])
    prof = raw[:,:,:,heads,:]
    diff = prof[:,1]-prof[:,2]
    adjusted = (effect[:,1]-effect[:,2])[:,:,heads]
    steps = data["steps"]
    rows = np.flatnonzero(steps>=2000)
    np.testing.assert_array_equal(steps[rows],extra["steps"])
    transfer = (intact[rows,1,...,None]-extra["edited"]*orient[1,...,None])
    component = data["focus"][rows,1].astype(float)
    t = np.where(label_left[1]==data["labels"][1,:,0,None],1.,-1.)
    fixed = (component[...,3]-component[...,4])*t[...,None]*extra["dose"][...,None]
    return dict(steps=steps,heads=heads,profiles=prof,diff=diff,adjusted=adjusted,
                intact=intact,swapped=swapped[...,heads],rows=rows,transfer=transfer,fixed=fixed)


def tables(d):
    steps,heads = d["steps"],d["heads"]
    names = [f"L{j//4}H{j%4}" for j in heads]
    print("Selected, matched",*names)
    print("Final development rows",*roster.SUMMARY)
    print(d["profiles"][-1,0].mean(0).round(6))
    print("Mean intact margin, strict wins, perfect rosters")
    for j,f in enumerate(roster.FAMILY):
        z = d["intact"][-1,j]
        print(f,round(z.mean(),6),int((z>0).sum()),int((z>0).all(-1).sum()))
    print("Single minus Absent. Intact margin then choice, route and rerun effect for each head")
    for i,step in enumerate(steps):
        val = d["diff"][i].mean(0)[:,[1,2,6]].flatten()
        z = d["intact"][i]
        print(step, *np.r_[(z[1]-z[2]).mean(),val].round(6))
    for i in [d["rows"][0],-1]:
        print("Step",steps[i],"Single profiles")
        print(d["profiles"][i,1].mean(0).round(6))
        print("Single minus Absent")
        print(d["diff"][i].mean(0).round(6))
        a,b = d["adjusted"][i].T
        print("Positive per roster",int((a>0).sum()),int((b>0).sum()),"selected higher",int((a>b).sum()))
        intact,swapped = d["intact"][i,1,...,None],d["swapped"][i,1]
        print("Single lost",((intact>0)&(swapped<0)).sum((0,1)),
              "gained",((intact<0)&(swapped>0)).sum((0,1)))
    for addr,x in zip(names,d["diff"].mean(1).transpose(1,0,2),strict=True):
        for k in (1,2,4,5,6):
            z = x[:,k]
            if z[-1]>.001:
                t = np.flatnonzero(z<z[-1]/2)
                print(addr,roster.SUMMARY[k],"sustained halfway",steps[t[-1]+1 if len(t) else 0])
    print("Exploratory equal transfer. Step, fixed-scale effects, rerun effects A B joint, interaction")
    for i,row in enumerate(d["rows"]):
        a,b,joint = d["transfer"][i].mean((0,1))
        print(steps[row],*np.r_[d["fixed"][i].mean((0,1)),a,b,joint,joint-a-b].round(6))


def plot(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink,muted,teal,rust = "#14334a","#526678","#007467","#b84219"
    colors = [teal,rust]
    names = [f"L{j//4}H{j%4}" for j in d["heads"]]
    with matplotlib.rc_context({"text.color":ink,"axes.titlecolor":ink,"axes.labelcolor":muted,
                                "xtick.color":muted,"ytick.color":muted,"font.size":10.5}):
        f,axes = plt.subplots(2,2,figsize=(11.6,7.5))
        f.subplots_adjust(left=.063,right=.981,top=.825,bottom=.092,wspace=.19,hspace=.64)
        f.text(.063,.94,"Two heads exchange rank during training",fontsize=19,weight="bold")
        for j,name in enumerate(names):
            f.text(.67+.163*j,.942,"● "+name+[" selected"," matched"][j],
                   color=colors[j],weight="bold",fontsize=11.5)
        for ax in axes.flat:
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#dce6e7",linewidth=.9)
            ax.tick_params(length=0,pad=6)
            for s in ax.spines.values():
                s.set_visible(False)
        def heading(ax,letter,title,note):
            ax.set_title(letter+"   "+title,loc="left",weight="bold",fontsize=13,pad=23)
            ax.text(0,1.035,note,color=muted,transform=ax.transAxes,fontsize=10)
        time = d["steps"]
        axes[0,0].set_ylim(-.052,1.025)
        axes[0,1].set_ylim(-.115,4.2)
        for j,(k,title,label) in enumerate([(1,"Choice within the pair","Signed conditional preference"),
                                              (6,"Effect of exchanging weights","Loss of signed margin in logits")]):
            ax = axes[0,j]
            heading(ax,"AB"[j],title,label+" · Single minus Absent")
            ax.set_xscale("symlog",linthresh=512)
            ax.set_xlim(-50,185000)
            ax.set_xticks([0,512,2000,8000,32000,143000],["0","512","2k","8k","32k","143k"])
            ax.minorticks_off()
            ax.set_xlabel("Training step · log spacing above 512")
            for h in range(2):
                ax.plot(time,d["diff"][:,:,h,k].mean(1),["o-","s--"][h],color=colors[h],
                        ms=4,lw=2,alpha=.95)
        ax = axes[1,0]
        heading(ax,"C","Which head changes the answer?","Single · correct to incorrect, out of 128 prompts")
        for j,color in enumerate(colors):
            i = d["rows"][[0,-1]]
            v = ((d["intact"][i,1]>0)&(d["swapped"][i,1,...,j]<0)).sum((1,2))
            bars = ax.bar(np.arange(2)+(-.18 if not j else .18),v,width=.32,color=color)
            ax.bar_label(bars,padding=3,weight="bold")
        ax.set(ylim=(0,128),yticks=[0,32,64,96,128],xticks=[0,1],xticklabels=["Step 2,000","Step 143,000"])
        ax = axes[1,1]
        heading(ax,"D","Same probability moved","Exploratory · Single, loss of signed margin in logits")
        for j,color in enumerate(colors):
            ax.plot(time[d["rows"]],d["transfer"][...,j].mean((1,2)),["o-","s--"][j],ms=4,color=color,lw=2)
        ax.set_xscale("log")
        ax.set_xticks([2000,8000,32000,143000],["2k","8k","32k","143k"])
        ax.minorticks_off()
        ax.set_xlabel("Training step · log spacing")
        ax.set_ylim(bottom=0)
        f.savefig(roster.HERE/"timeline.png",dpi=145)
        plt.close(f)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot",action="store_true")
    args = parser.parse_args()
    results = analyze(roster.load(),balanced.load())
    tables(results)
    if args.plot:
        plot(results)
