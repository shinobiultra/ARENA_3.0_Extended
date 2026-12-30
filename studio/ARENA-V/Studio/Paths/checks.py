"""Independent integer audit of the two verifiers and inverse problem. No notebook imports."""
from itertools import product
from collections import Counter

def cards(n):
    return list(product((-1,1), repeat=n))

def score(x):
    return (x[0]*x[2]+x[1]*x[3])//2

def compare(x,d,k):
    """Expand the bilinear score about the donor in integer quarter-units."""
    a,b,c,e=d
    da,db,dc,de=((x[i]-d[i])*((k>>i)&1) for i in range(4))
    def branch(sign,i,j,z):
        f,h=a+sign*b, c+sign*e
        df=(da+sign*db)*((k>>i)&1)
        dh=(dc+sign*de)*((k>>j)&1)
        s=f*h+((k>>z)&1)*(f*dh+df*h+df*dh)
        assert s%4==0
        return s//4
    mid=branch(1,4,5,8)
    diff=branch(-1,6,7,9)
    return mid+diff,mid-diff

def scan(c,d):
    exact=[]
    disagreements=Counter()
    for k in range(1024):
        ok=True
        for x in c:
            for r in d:
                same,cross=compare(x,r,k)
                if same!=score(x):
                    ok=False
                if same!=cross:
                    disagreements[k.bit_count()]+=1
        if ok: exact.append(k)
    return exact,disagreements

def pair_cost():
    # Entire matching code in integers. Unit row sum = 20 before rescaling.
    A=[[5,8,2,1,4],[7,2,4,3,4],[2,4,2,8,4],[2,2,8,4,4],[4]*5]
    assert all(sum(x)==20 for x in A) and all(sum(x)==20 for x in zip(*A))
    def f(x,y):
        return sum(x[i]*A[i][j]*y[j] for i,j in product(range(5),repeat=2))
    Z=[1]*5
    def flip(i):
        return [1 if k!=i else -1 for k in range(5)]
    assert f(Z,Z)==100 and all(f(flip(i),Z)==f(Z,flip(i))==60 for i in range(5))
    obs=[[f(flip(i),flip(j)) for j in range(4)] for i in range(4)]
    assert all(obs[i][j]==20+4*A[i][j] for i,j in product(range(4),repeat=2))
    print("Pair responses in hundredths:",obs)
    r=Counter()
    for x,y in product(cards(5),repeat=2):
        orig=sum(a*b*20 for a,b in zip(x,y))
        r[abs(f(x,y)-orig)]+=1
    print("Errors in hundredths:",sorted(r.items()))
    return r

if __name__=="__main__":
    C=[(i,i,j,j) for i,j in cards(2)]
    U=cards(4)
    exact,dis=scan(C,C)
    full,d_all=scan(U,U)
    _,sig=scan([(1,)*4],[(-1,)*4])
    print("Exact discovery graphs:",exact)
    print("Exact extended graphs:",full)
    print("Straight/cross disagreements by live count on one opposed pair:",sorted(sig.items()))
    print("Disagreements on all discovery pairs:",sorted(dis.items()))
    print("Functional scores on 16 cards:",Counter((score(x), compare(x,x,1023)[1]) for x in U))
    shortest=min(exact,key=int.bit_count)
    print("Matching scores on arbitrary donors:",
          sum(compare(x,d,shortest)[0]==score(x) for x,d in product(U,repeat=2)))
    print("Control donors:",sum(compare(x,d,shortest)[0]==score(x) for x,d in product(U,C)))
    assert exact==[319,383,447,511,831,895,959,1023] and full==[1023]
    assert sig=={5:4,6:12,7:12,8:4}
    assert dis=={i:4*value for i,value in sig.items()}
    assert sum(compare(x,d,shortest)[0]==score(x) for x,d in product(U,repeat=2))==152
    assert sum(compare(x,d,shortest)[0]==score(x) for x,d in product(U,C))==48
    assert all(compare(x,d,1023)==(score(x),score(x[:2]+x[2:][::-1])) for x,d in product(U,repeat=2))
    assert all(compare(x,d,0)==compare(d,d,1023) for x,d in product(U,repeat=2))
    pair_cost()
    print('Integer checks passed.')
