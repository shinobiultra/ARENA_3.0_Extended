"""Week 43 / M15. Exact arithmetic for the Delta study. Python 3.10+.

python3 deletion.py --check
python3 deletion.py --target outline --keep 2 --order ABEFCD
python3 deletion.py --joint 1150
"""
import argparse
from fractions import Fraction as F
from itertools import permutations, product
from math import factorial

GROUPS = 'ABCDEF'
DATA = {'binding': (10, 8, 6, 4, 2, 0), 'outline': (8, 10, 0, 2, 6, 4)}
PAIR = (1454, 1290, 1366)  # GE, GP, EP per 2,000, treating decimals as exact
N = 2000


def partition(x, pairs=PAIR, n=N):
    """The five disjoint masses in the order AAA, AAB, ABA, BAA, ABC."""
    return (x, *(a - x for a in pairs), n - sum(pairs) + 2*x)


def bounds(pairs, n):
    return max(0, (sum(pairs) - n + 1)//2), min(pairs)


def rounded():
    """Equal weights, nearest .001, one winner per list on each of 2048 queries."""
    n = 2048
    possible = [[i for i in range(n+1) if abs(1000*i - p*n)*2 < n]
                for p in (727, 645, 683)]  # none land on a half step
    return {x for pair in product(*possible) for x in range(n+1)
            if min(partition(x, pair, n)) >= 0}


def refit(target):
    """Fit the least-squares intercept to all observations and after each deletion."""
    values = DATA[target]
    full = F(sum(values), len(values))
    changes = {letter: full - F(sum(values[:i]+values[i+1:]), len(values)-1)
               for i, letter in enumerate(GROUPS)}
    return changes, ''.join(sorted(changes, key=changes.get, reverse=True))


def rho(order, ref):
    n = len(ref)
    return 1 - F(6*sum((ref.index(k)-i)**2 for i, k in enumerate(order)), n*(n*n-1))


def shuffle(order, ref, keep):
    scores = [rho(order[:keep]+''.join(p), ref) for p in permutations(order[keep:])]
    observed = rho(order, ref)
    return observed, sum(scores)/len(scores), sum(s >= observed for s in scores), len(scores)


def check():
    # Compare against a literal construction using three possible labels.
    if not __debug__:
        raise SystemExit("Run without -O so the checks can verify your results.")
    for x in range(N+1):
        mass = partition(x)
        assert (min(mass) >= 0) == (1055 <= x <= 1290)
        if min(mass) < 0:
            continue
        rows = list(zip(('AAA','AAB','ABA','BAA','ABC'),mass))
        assert sum(mass) == N
        assert tuple(sum(w for s,w in rows if s[i]==s[j])
                     for i,j in ((0,1),(0,2),(1,2))) == PAIR
    assert bounds(PAIR,N) == (1055,1290)
    assert rounded() == set(range(1079,1322))
    # Independently enumerate feasible partitions on small populations.
    for n in range(1,8):
        feasible = set()
        for x,a,b,c in product(range(n+1),repeat=4):
            if x+a+b+c <= n:
                feasible.add(((x+a,x+b,x+c),x))
        assert feasible == {(p,x) for p in product(range(n+1), repeat=3)
                            for x in range(n+1) if bounds(p,n)[0]<=x<=bounds(p,n)[1]}
    for target, ref in [('binding','ABCDEF'),('outline','BAEFDC')]:
        changes, actual = refit(target)
        assert actual == ref and sum(changes.values()) == 0
        for g in GROUPS:
            assert changes[g] == F(DATA[target][GROUPS.index(g)]-5,5)
            order = g+GROUPS.replace(g,'')
            for k in (1,2):
                obs,mean,high,total = shuffle(order, ref, k)
                assert 1 <= high <= total == factorial(6-k)
                if k == 1:
                    assert mean == F(3*(7-2*(ref.index(g)+1)),35)
    assert shuffle('ABEFCD',GROUPS,1) == (F(19,35),F(3,7),47,120)
    assert shuffle('ABEFCD',GROUPS,2) == (F(19,35),F(5,7),20,24)
    assert shuffle('ABEFCD','BAEFDC',1) == (F(31,35),F(9,35),4,120)
    assert rho('AFEDCB',GROUPS) == -F(1,7)
    print("PASS  sharp bounds, rounded counts, exact refits and conditional permutations")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--joint',type=int,default=1150,help='Joint count per 2,000')
    p.add_argument('--target',choices=DATA,default='binding')
    p.add_argument('--order',default='ABEFCD')
    p.add_argument('--keep',type=int,choices=(1,2),default=1)
    args = p.parse_args()
    if sorted(args.order)!=list(GROUPS):
        p.error('Use each of A through F exactly once.')
    if args.check:
        check()
    lo,hi = bounds(PAIR,N)
    masses = partition(args.joint)
    print(f'Printed rates as exact: {lo/N:.2%} to {hi/N:.2%}. Five counts per 2000:', masses)
    print('Feasible' if min(masses)>=0 else 'Impossible: a count is negative.')
    grid = rounded()
    print(f'Rounded, 2048 equally weighted queries: {min(grid)} to {max(grid)} joint winners.')
    changes,ref = refit(args.target)
    print('Signed deletion effects:', {k:str(v) for k,v in changes.items()})
    print('Proposed',args.order,'reference',ref)
    observed,mean,hits,total = shuffle(args.order,ref,args.keep)
    print(f'Keep {args.keep}. Spearman {observed}, shuffle mean {mean}, gap {observed-mean}.')
    print(f'{hits} of {total} orders score at least as high.')
