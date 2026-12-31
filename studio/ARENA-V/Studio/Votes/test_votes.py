"""Audit Hao et al. v3 using exact counts and binary vote sequences.

No notebook imports or external data. The joint calculation tests a specific
micro-averaging model. The sensitivity runs omit F1. See the chapter for limits.
"""
import csv
from collections import defaultdict
from fractions import Fraction as Q
import hashlib
from itertools import product
from math import comb
from pathlib import Path


def data():
    path=Path(__file__).with_name('metrics.csv')
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='dbe7fba1adee44e64259ee763fa28c6cec699fa98539769ebac9df6fb70593a6'
    with path.open(encoding='ascii') as f:
        rows=list(csv.reader(f))[1:]
    assert [(g,i) for g,i,*_ in rows]==list(product(('all','F','M'),('1','2','3')))
    return [[tuple(map(int,nums)) for h,_,*nums in rows if h==g] for g in ('all','F','M')]


def possible(n,d,milli,mode):
    value=Q(1000*n,d)
    if mode=='including':
        return abs(value-milli)<=Q(1,2)
    if mode=='even':
        return round(value)==milli
    if mode=='up':
        return int(value+Q(1,2))==milli
    raise ValueError(mode)


def denominators(tp,milli,cap,mode):
    # Invert the measurement with TP fixed, widening the endpoints
    # then checking all candidates with an exact rounding operation.
    lo=max(tp,2000*tp//(2*milli+1))
    hi=min(cap,2000*tp//(2*milli-1)+1)
    return [d for d in range(lo,hi+1) if possible(tp,d,milli,mode)]


def fits(spec,cap,mode='including',with_f1=True):
    columns=[]
    for p,r,f in spec:
        by_count=defaultdict(list)
        for tp in range(1,cap+1):
            for actual in denominators(tp,r,cap,mode):
                for called in denominators(tp,p,cap,mode):
                    if actual+called-tp>cap:
                        continue
                    if with_f1 and not possible(2*tp,actual+called,f,mode):
                        continue
                    by_count[actual].append((tp,called-tp))
        columns.append(by_count)
    for count in sorted(set.intersection(*map(set,columns))):
        for choices in product(*(c[count] for c in columns)):
            yield count,tuple(x[0] for x in choices),tuple(x[1] for x in choices)


def joint(sets,cap=1125):
    """Enumerate compatible configurations before allocating extra negatives."""
    for all_obs,left,right in product(*sets):
        a,b,c=all_obs[0],left[0],right[0]
        if a<b+c:
            continue
        tp=[s-t-u for s,t,u in zip(all_obs[1],left[1],right[1])]
        fp=[s-t-u for s,t,u in zip(all_obs[2],left[2],right[2])]
        if min(tp+fp)<0 or max(tp)>a-b-c:
            continue
        # Each rule can mislabel a different subset of the same negatives.
        nl,nr,omitted=b+max(left[2]),c+max(right[2]),a-b-c+max(fp)
        residual=cap-nl-nr-omitted
        if residual>=0:
            yield Q(b,nl+residual)-Q(c,nr),Q(b,nl)-Q(c,nr+residual)


def counts():
    full,female,male=data()
    exact=[list(fits(group,1125)) for group in (full,female,male)]
    assert list(map(len,exact))==[11,11,0]
    assert {q[0] for q in exact[0]}=={522,523,585,598,599,646,662,663}
    assert [min(x+max(fp) for x,tp,fp in fits(g,1760)) for g in
            (full,female,male,[male[0],male[2]])]==[862,783,1760,1314]
    print('Minimum cases for all, F, M and M methods 1+3',862,783,1760,1314)
    for mode,n,bounds in [('up',93,(Q(-263,152532),Q(14983,27760))),
                          ('even',52,(Q(29584,161675),Q(25681,54053)))]:
        tables=[list(fits(g,1125,mode,False)) for g in (full,female,male)]
        if mode=='up':
            assert list(map(len,tables))==[29,92,10]
        intervals=list(joint(tables))
        assert len(intervals)==n
        assert (min(i for i,j in intervals),max(j for i,j in intervals))==bounds
        print('Precision and recall only, ties',mode,n,'configurations, endpoints',*map(float,bounds))


def sequences(n,m,p,q):
    # Directly enumerate the 2^(n+m) possible vote strings.
    a,b,c=0,0,0
    pm=[p**k*(1-p)**(n-k) for k in range(n+1)]
    qm=[q**k*(1-q)**(m-k) for k in range(m+1)]
    for i in range(1<<n):
        for j in range(1<<m):
            u,v=i.bit_count(),j.bit_count()
            weight=pm[u]*qm[v]
            a+=weight*(v*n>u*m)
            b+=weight*(v*n==u*m)
            c+=weight*(Q(v,m)-Q(u,n))
    assert c==q-p
    return a,b


def votes():
    p=Q(1,2)
    assert sequences(5,5,p,p)==(Q(193,512),Q(63,256))
    assert sequences(5,6,p,p)==(Q(1023,2048),Q(1,1024))
    assert sequences(6,6,p,p)==(Q(793,2048),Q(231,1024))
    assert sequences(5,5,Q(1,20),Q(1,10))[0]==Q(53382791837,160000000000)
    assert sequences(5,6,Q(1,10),Q(1,10))[0]==Q(31532981391,100000000000)
    assert sequences(6,5,Q(1,10),Q(1,10))[0]==Q(37085958999,100000000000)
    total=comb(10,4)
    assert Q(comb(5,3)*5+comb(5,4),total)==Q(11,42)
    assert Q(comb(5,4),total)==Q(1,42)
    print('Binary vote sequences and exact conditional examples passed.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled.')
    votes()
    counts()
