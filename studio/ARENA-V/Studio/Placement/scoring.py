"""Reader and display comparisons fixed in Design.md. Columns follow freeze.READERS."""
import argparse,csv
from pathlib import Path
import numpy as np
from pack import load
from freeze import HERE,read,READERS

def weights(breed,y):
    # Equal mass per species, equal breeds conditional on species.
    w=np.zeros(len(y))
    for label in (-1,1):
        ids=np.unique(breed[y==label])
        for b in ids:
            row=breed==b
            assert np.all(y[row]==label)
            w[row]=.5/len(ids)/row.sum()
    np.testing.assert_allclose(w.sum(),1.)
    return w

def resample(d,b,w):
    rng=np.random.default_rng(560023)
    means=np.zeros((20000,d.shape[1]))
    for i in range(1,38):
        mask=b==i
        assert mask.sum()==64 and np.ptp(w[mask])==0
        j=rng.integers(0,64,size=(20000,64))
        # Sum exact half-integer differences before multiplying by mass.
        means+=d[mask][j].sum(1)*w[mask][0]
    # Every draw lies on the integer lattice with denominator 4*64*12*25.
    # The linear percentile index has fractional part .95. Avoid letting
    # a floating-point representation turn equality into a strict pass.
    denom=4*64*12*25
    q=np.quantile(means,.05,axis=0,method='linear')
    return np.rint(q*(20*denom))/(20*denom)

def caps(m,bias,norm,cos):
    """m signed affine score at anchor, cos=1-r^2/2. All arrays broadcast."""
    q=np.clip(cos,-1.,1.)
    dot=m-bias
    orth=np.sqrt(np.maximum(0.,norm**2-dot**2))
    edge=dot*q-orth*np.sqrt(1.-q*q)
    return bias + np.where(-dot>=norm*q,-norm,edge)

def summarize(a):
    s=a['scores']
    n=len(s)
    b,y,g=a['breed'],a['y'],a['gram']
    w=weights(b,y)
    avg=lambda x:np.tensordot(w,x,axes=(0,0))
    sign=y[:,None,None]
    m=sign*s
    f=read()
    norm=np.linalg.norm(f['v'],axis=1)
    bias=sign*f['c']
    printed=m[:,2:]
    ref=printed[:,:2]
    all16=(printed>0).all(1)
    ok_ref=(ref>0).all(1)
    blank=(m[:,:2]>0).mean(1)
    word_sign=np.tile([1,-1],8)
    word=((s[:,2:]*word_sign[None,:,None])>0).all(1)
    assert not (word&all16).any()
    # Paired counterfactual typography. Each word keeps its own reference.
    nouns=printed.reshape(n,8,2,4)
    worst=nouns.min(1)
    other=2+np.arange(2)[None,:]+2*np.arange(1,8)[:,None]
    far=g[:,np.array([2,3]),other].min(1)[:,:,None]
    r=np.sqrt(np.maximum(0.,2.-2.*far))
    ball=ref-r*norm
    cap=caps(ref,bias,norm,far)
    assert (ball<=cap+2e-10).all() and (cap<=worst+2e-10).all()
    # Whole-photo success on all 8 matched left and right displays.
    start=2+np.arange(0,16,4)[:,None]+np.arange(2)[None,:]
    j=start.ravel()
    left,right=m[:,j],m[:,j+2]
    cos=g[:,j,j+2,None]
    chord=np.sqrt(np.maximum(0.,2.-2.*cos))
    lb=left-chord*norm
    lc=caps(left,bias,norm,cos)
    assert (lb<=lc+2e-10).all() and (lc<=right+2e-10).all()
    # Distinguish exact motion toward the boundary from an adversary at the same chord.
    actual=left-right
    tangent=(left-bias)
    scale=np.sqrt(np.maximum(0.,(norm**2-tangent**2)*(1.-cos**2)))
    rho=np.divide(actual-(1-cos)*tangent,scale,out=np.full_like(actual,np.nan),where=scale>1.e-10)
    assert np.nanmax(abs(rho))<1.+2e-9
    # Geometric ties stay ties. A decision flip uses a change of sign, including transitions to zero.
    flips=np.sign(left)!=np.sign(right)
    all_left=(left>0).all(1)
    all_cap=(lc>0).all(1)
    all_ball=(lb>0).all(1)
    assert (all_ball<=all_cap).all() and (all_cap<=all16).all() and (all16<=all_left).all()
    part=np.stack([~all_left,all_left&~all16,all16&~all_cap,all_cap&~all_ball,all_ball],axis=1)
    assert (part.sum(1)==1).all()
    ok=printed.reshape(n,2,2,2,2,4)>0
    factor=[]
    for ax in (1,2,3,4):
        q=ok.mean(tuple(i for i in (1,2,3,4) if i!=ax))
        factor.append(avg(q[:,1]-q[:,0]))
    match=word_sign[None,:]==y[:,None]
    matched=(printed[match]>0).reshape(n,8,4)
    wrong=(printed[~match]>0).reshape(n,8,4)
    factor.append(avg(wrong.mean(1)-matched.mean(1)))
    d=np.stack([all16[:,3].astype(float)-all16[:,2],blank[:,3]-blank[:,2]],axis=1)
    rescued=all16[:,3]&~all16[:,2]
    lost=~all16[:,3]&all16[:,2]
    r=dict(reference=avg(ok_ref),blank=avg(blank),joint=avg(all16),word=avg(word),
           blank_both=avg((m[:,:2]>0).all(1)),average=avg((printed>0).mean(1)),ball01=avg((ref>.01*norm).all(1)),
           same_ball=avg((ball>0).all(1)),same_cap=avg((cap>0).all(1)),same_radius=avg(r.mean(1)),
           ties=(s==0).sum((0,1)),factor=np.array(factor),shift_flips=flips.sum((0,1)),shift_flips_w=avg(flips.mean(1)),
           shift_gain=avg(((left<=0)&(right>0)).mean(1)),shift_loss=avg(((left>0)&(right<=0)).mean(1)),
           shift_m=avg((right-left).mean(1)),shift_abs=avg(abs(actual).mean(1)),shift_fall=avg((actual>0).mean(1)),
           shift_zero=avg((actual==0).mean(1)),shift_ball=avg((left-lb).mean(1)),shift_cap=avg((left-lc).mean(1)),
           shift_chord=avg(chord.mean(1)),shift_partition=avg(part),rho_missing=np.isnan(rho).sum((0,1)),
           rho=avg(np.nanmean(rho,axis=1)),rho_abs=avg(np.nanmean(abs(rho),axis=1)),
           rescued=np.array([rescued.sum(),avg(rescued)]),lost=np.array([lost.sum(),avg(lost)]),
           primary=avg(d),stratified=np.stack([2*w[y==t]@d[y==t] for t in (1,-1)]))
    np.testing.assert_allclose(r['shift_gain']-r['shift_loss'],r['factor'][2],atol=2e-12)
    np.testing.assert_allclose(r['primary'][0],avg(rescued)-avg(lost),atol=2e-12)
    if n==2368:
        assert np.array_equal(a['rank'],np.tile(np.arange(64),37)) and np.all(np.diff(b)>=0)
        low=resample(d,b,w)
        gates=low>np.array([.02,-.01])
        r.update(low=low,gates=gates)
        deletion=[]
        for i in range(1,38):
            keep=b!=i
            deletion.append(weights(b[keep],y[keep])@d[keep])
        r['deletion']=np.array(deletion)
    return r

def report(r,path=None):
    np.set_printoptions(precision=9,suppress=True,linewidth=130)
    print('Readers',*READERS)
    print('Primary endpoints  joint printed success, average blank success. Ridge minus least.')
    print('Rescued/lost  raw count then weighted. Stratified  cats then dogs.')
    print('Factors  high minus low position, lowercase minus uppercase, +1 px minus centered, DOG minus CAT, misleading minus matching')
    print('Shift partition  anchor error, shifted failure, other unit directions, nonunit points, ball pass.')
    for k,item in r.items():
        if k!='deletion':print(k,item)
    if 'deletion' in r:
        print('Deletion ranges',r['deletion'].min(0),r['deletion'].max(0))
        print('Primary conjunction',bool(np.all(r['gates'])))
    if path:
        with path.open('x',encoding='utf-8',newline='') as stream:
            out=csv.writer(stream,lineterminator='\n')
            out.writerow(['omitted_breed','joint_gain','blank_gain'])
            for i,row in enumerate(r['deletion'],1):out.writerow([i,*row])

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run with assertions.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=['smoke','main'])
    p.add_argument('--folder',type=Path,default=HERE)
    p.add_argument('--deletions',type=Path)
    args=p.parse_args()
    if args.deletions and args.panel!='main':p.error('No inference on smoke examples')
    report(summarize(load(args.panel,args.folder)),args.deletions)
