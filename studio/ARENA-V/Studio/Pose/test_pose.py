"""Independent scalar checks of the Pose lesson, from the two table extracts.

The program uses only the standard library. No notebook execution, model calls
or source media are involved. The density examples and controls are synthetic.
"""
from pathlib import Path
from itertools import product
from fractions import Fraction as Q
import hashlib
import csv
import math

BASE = Path(__file__).resolve().parent


def read(name, sha):
    p = BASE / name
    assert hashlib.sha256(p.read_bytes()).hexdigest() == sha, name
    with p.open(encoding='ascii', newline='') as f:
        return list(csv.DictReader(f))


def dynamics():
    def score(f, x, h=1e-5):
        return (math.log(f(x+h))-math.log(f(x-h))) / (2*h)

    def gauss(x, m):
        return math.exp(-(x-m)**2/2)

    def geometric(x):
        return math.sqrt(gauss(x, -2)*gauss(x, 2))

    def arithmetic(x):
        return (gauss(x, -2)+gauss(x, 2))/2

    def mean_input(x):
        return gauss(x, 1.6)

    for f, target in zip((geometric, mean_input, arithmetic), (-1, .6, .9280551601516338)):
        assert abs(score(f, 1.)-target)<1e-9

    # Work in thousandths. Sum three shared and seven separate unit steps.
    all_kept = []
    for d, counts, mean in [(0, (850,850), 300), (80, (730,970), 60),
                            (100, (700,1000), 0), (-100, (1000,700), 600)]:
        ok = [set(), set()]
        for z, j in product(range(-999, 1000, 2), range(2)):
            sign = 2*j-1
            value = z
            for i in range(10):
                value += d if i<3 else sign*100
            if value*sign>0:
                ok[j].add(z)
        both = ok[0] & ok[1]
        assert tuple(map(len, ok)) == counts
        assert len(both)==700 and sum(both)+300*len(both)==mean*len(both)
        all_kept.append(both)
    common = set.intersection(*all_kept)
    assert len(common)==400 and sum(common)==0


def pairs_and_prices(rows):
    # For every possible total, infer singles by subtracting double passes.
    expected = [[(145,0)],[(89,0)],[(1,1),(2,0)],[(475,0)],[(315,0)],[(29,0)]]
    results = {}
    for i, r in enumerate(rows):
        b = int(r['complete'])
        printed = Q(r['gf_pct'])*10
        tables = []
        even = []
        for n in range(2*b, 1000+b+1):
            t = Q(n, 2)  # 1000 * (individual passes / 2000)
            pair = (n-2*b, 1000+b-n)
            if abs(t-printed)<=Q(1,2):
                tables.append(pair)
            if round(t)==printed:
                even.append(pair)
        assert tables == expected[i]
        assert bool(even) == (i not in (3,4))
        if i==2:
            assert even == [(2,0)]

        # Count evaluations by scheduling each of the 28 steps separately.
        nfe = [0,0]
        guided = r['model']=='SD3.5'
        for step in range(28):
            early = step<(10 if guided else 6)
            per = 1+int(guided)+int(early and r['early']=='eam')
            nfe[0] += 2*per
            nfe[1] += (1 if early else 2)*per
        base = 112 if guided else 56
        multiplier = Q(r['cost'])
        assert abs(multiplier-Q(nfe[0],base)) < Q(1,200)
        results.setdefault(r['model'],{})[r['early']] = (
            multiplier*1000/b, Q(nfe[0]*1000,b*base), Q(nfe[1]*1000,b*base))
        assert (b>=950)==(r['early']=='eam')
    for model, rules in results.items():
        for i in range(3):
            order = sorted(rules, key=lambda a: rules[a][i])
            if model=='FLUX.1':
                assert order==['eam','embed','one']
            elif i==2:
                assert order==['embed','eam','one']
            else:
                assert order==['embed','one','eam']
    # Under a uniform allocation of misses, the next chosen slot must avoid
    # every already touched pair. Count this sequentially without factorials.
    p = math.prod(Q(2000-2*j, 2000-j) for j in range(475))
    assert math.isclose(float(p), 2.5890897465516e-33, rel_tol=1e-12)
    return results


def gaps(rows):
    g = {(r['model'], r['method']): r for r in rows}
    assert len(g)==len(rows)==11
    for model, table in zip(('SD2.0','SD3.5','FLUX.1','PixArt'),
                            [(9286,62),(9672,72),(7857,58),(8313,60)]):
        a,b = g[model,'base'],g[model,'eam']
        reduction = 1-Q(b['isc'])/Q(a['isc'])
        assert round(10000*reduction)==table[0]
        assert 100-int(b['did_pct'])==table[1]
        assert Q(b['job_pct'])>=Q(a['job_pct'])
    x,y = Q(2809,4200), -Q(2609,4200)
    assert Q('.42')*(x+y)==Q(g['SD2.0','fair']['isc'])
    assert 100*(abs(x)+abs(y))==Q(g['SD2.0','fair']['did_pct'])

    # Each difference below is in thousandths of the S5 reporting unit.
    def perturbed(v):
        candidates = [v+a-b+c for a,b,c in product((-100,100),(-100,100),(-5,5))]
        assert max(candidates)<0  # No absolute-value kink for these inputs.
        return candidates

    for a,b,lo,hi in [(-520,-310,-200,620), (-1400,-870,120,940),
                      (-1400,-890,100,920), (-1400,-1000,-10,810)]:
        possible = [abs(u)-abs(v) for u,v in product(perturbed(a),perturbed(b))]
        assert (min(possible),max(possible))==(lo,hi)
    assert (21-13)-(Q(1,2)-1)==Q(17,2)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions.')
    s3 = read('table-s3.csv','c4300b089be8f02cccba331313030fd9cdcf10da16585a84b1d0f47f41502fe5')
    s2 = read('table-s2.csv','a4fa90400ff6add8adbbd776c7d3fd103a3293ad8151e365836875ec0deabc7a')
    dynamics()
    costs = pairs_and_prices(s3)
    gaps(s2)
    for model, rules in costs.items():
        for rule, values in rules.items():
            print(model, rule, *[f'{float(v):.5f}' for v in values])
    print('Pose checks passed for toy dynamics, 17 table rows and observer sensitivity.')
