"""Recompute the reading exercises off-line with the Python standard library.

Use python checks.py 03 for one walk or python checks.py for all. The optional
--pdf-dir DIR checks files named by pinned ID (for example 2210.01936v3.pdf).
The constants here are either transcribed aggregates or invented examples as
identified in each walk. These are arithmetic checks, never model replications.
"""
import argparse
import csv
from hashlib import sha256
from itertools import permutations, product
from math import comb, exp, isclose, log, sqrt
from pathlib import Path
import re
from statistics import mean

HERE = Path(__file__).resolve().parent


def expect(observed, expected, tolerance=1e-8):
    if not isclose(observed, expected, abs_tol=tolerance, rel_tol=0):
        raise AssertionError(f"Expected {expected}, observed {observed}")
    return observed


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def foils():
    # Table 5, B. Each contrast uses the same training baseline.
    old, new = 94.48 - 68.81, 76.21 - 70.83
    expect(old, 25.67)
    expect(new, 5.38)
    expect(old-new, 20.29)
    deterministic = [(c, c) for c in [0, 1]]
    truth = (0, 1)
    expect(max(mean([a==b for a,b in zip(row,truth)]) for row in deterministic), .5)
    expect(mean([row==truth for row in deterministic]), 0)
    expect(mean([row==truth for row in product((0,1), repeat=2)]), .25)
    return f"Two swap gains {old:.2f} / {new:.2f} points, difference {old-new:.2f}"


def shortcut():
    expect(70.22-67.04, 3.18)
    expect(75.25-74.12, 1.13)
    # The head writes on axis two. Cached writes cannot respond to ablation.
    mlp = (2, 0)
    def head(r):
        return (0, 3*r[0])
    def read(m, h):
        return dot((0, 1), [m[0]+h[0], m[1]+h[1]])
    zero = (0, 0)
    outcomes = [read(mlp,head(mlp)), read(zero,head(mlp)),
                read(zero,head(zero)), read(zero,head((mlp[0],zero[1])))]
    if outcomes != [6, 6, 0, 6]:
        raise AssertionError(outcomes)
    return f"Baseline, cached removal, live removal and edge rescue {outcomes}"


def stickers():
    # Rounded averages across models. No trial-level uncertainty calculation.
    neither, synthetic_only, physical_only, both = 648, 154, 18, 341
    total = neither + synthetic_only + physical_only + both
    agree = (neither + both) / total
    diff = (synthetic_only - physical_only) / total
    expect(total, 1161)
    expect(100*agree, 85.2, .05)
    expect(100*diff, 11.7, .05)
    expect(synthetic_only+both, 495)
    expect(physical_only+both, 359)
    expect(96-124, -28)
    expect(69.9-55.1, 14.8)
    expect(80.5-81.5, -1)
    return f"Agreement {agree:.2%}, synthetic minus physical {diff:.2%} of rounded total"


def darkness():
    def ce(totals):
        return mean([t/b for t,b in zip(totals, (1,4))])
    expect(ce((.6,2.4)), .6)
    expect(ce((.9,1.6)), .65)
    labels = ['blue','blue','black','blue']
    expect(sum(a!=b for a,b in zip(labels,labels[1:])), 2)
    expect(sum(a!=labels[0] for a in labels[1:]), 1)
    def snr(electrons):
        return electrons / sqrt(electrons + 3**2)
    expect(snr(100), 9.58, .005)
    expect(snr(25), 4.29, .005)
    return f"Changes 2/3 versus 1/3, signal-to-noise {snr(100):.3f} to {snr(25):.3f}"


def spokes():
    def weight(a):
        return a*a / (a*a + (1-a)**2)
    def score(a, pair):
        return dot((weight(a),1-weight(a)), pair)
    expect(weight(.75), .90)
    inverse = sqrt(.75)/(sqrt(.75)+sqrt(.25))
    expect(weight(inverse), .75)
    for a, first, second in [(.5,.65,.50), (.75,.45,.58)]:
        expect(score(a, (.4,.9)), first)
        expect(score(a, (.6,.4)), second)
    expect(100-63.17+55.42, 92.25)
    expect(100-73.26+61.98, 88.72)
    expect(61.98-55.42, 6.56)
    return f"A .75 coefficient gives 90% weight. A 75% vote needs {inverse:.4f}"


def fork():
    def chair(flags):
        return mean([x for row in flags for x in row]), mean([any(row) for row in flags])
    for y, told in [([[0,1,1], [0], [0,0]],1/3), ([[0,1], [0,1], [0,0]],2/3)]:
        instance, sentence = chair(y)
        expect(instance, 1/3)
        expect(sentence, told)
    for reply in [0,1]:
        truth = [1]*4+[0]*4+[1]*2
        miss = [1-reply]*4
        false_alarm = [reply]*4
        aucs = [dot((1,2,2,1), r)/6 for r in [miss,false_alarm]]
        expect(mean([x==reply for x in truth]), .6 if reply else .4)
        expect(1-mean(aucs), .5)
        expect(mean([x==reply for x in truth[-2:]]), reply)
    yes_rate = .60*.4449/.9678
    expect(100*yes_rate, 27.58, .005)
    return f"Reconstructed yes rate {yes_rate:.2%}, always-yes diagnostic pair (100, 50)"


def strawberry():
    clean = (.9,.51)
    noisy = (.1,.5)
    patched = (.5,.52)
    gains = [p-n for p,n in zip(patched,noisy)]
    gaps = [c-n for c,n in zip(clean,noisy)]
    average = mean([g/d for g,d in zip(gains,gaps)])
    pooled = sum(gains)/sum(gaps)
    expect(average, 1.25)
    expect(pooled, .519, .0005)
    # Integer counts are consistent with reported rounding, not recovered raw data.
    for count, pct in [(62,84.9), (1,1.4)]:
        expect(100*count/73, pct, .05)
    expect(100*73/467, 15.6, .05)
    return f"Mean recovery {average:.3f}, pooled recovery {pooled:.3f}, filtered coverage {73/467:.2%}"


def kettle():
    expect(dot((.8,.2),(1,-1)), .6)
    expect(dot((.8,.2),(-2,1)), -1.4)
    expect(dot((.3,.7),(-2,1)), .1)
    maps = [((.45,.45,.10),(.05,.05,.90)), ((.45,.05,.5),(.05,.45,.5))]
    for m, target in zip(maps, (.25,.45)):
        for row in m:
            expect(sum(row),1)
        loss = 1 - min(max(r[j] for r in m) for j in (0,1))
        assigned = max((m[i][0] + m[j][1])/2 for i,j in permutations((0,1)))
        expect(loss, .55)
        expect(assigned, target)
    return "Shared and separate maps tie at .55 loss. Distinct-region scores differ by .20"


def cat():
    expect(1/(100+1), .009901, .000001)
    expect(1/(1+1), .5)
    edges = [8,-7,1]
    expect(sum(edges), 2)
    expect(sum(map(abs,edges[:2]))/sum(map(abs,edges)), 15/16)
    n = 12*3
    expect(100*26/n, 72.2, .05)
    upper = 1 - .05**(1/n)
    expect((1-upper)**n, .05)
    return f"Early removal compatible with 26/{n}. Hypothetical iid upper limit at 0/{n} is {upper:.2%}"


def mask():
    r, hop = 1, 1
    for k,s in zip((10,3,3,3,3,2,2), (5,2,2,2,2,2,2)):
        r += (k-1)*hop
        hop *= s
    expect(r, 400)
    expect(hop, 320)
    expect(1+(16000-r)//hop,49)
    expect((r-hop)/16000,.005)
    # Compare analytic softmax cross-entropy derivatives with centered differences.
    def loss(scores):
        return log(sum(exp(s) for s in scores))-scores[0]
    scores = [log(4),log(2),0]
    expect(loss(scores), .560, .0005)
    eps = 1e-5
    for i, g in enumerate((-3/7,2/7,1/7)):
        hi, lo = scores.copy(), scores.copy()
        hi[i] += eps
        lo[i] -= eps
        expect((loss(hi)-loss(lo))/(2*eps),g)
    expect(97.66-18.40,79.26)
    expect(13.79-10.75,3.04)
    return f"Field {r}, hop {hop}, loss {loss(scores):.5f} nats, gradient verified by finite differences"


def alarm():
    expect(50/(50+50),.50)
    expect(100/(100+50),2/3)
    expect(57.25-54.30,2.95)
    expect(1000*.5725,572.5)
    reference = [.35,.15,.50]
    joint = [.10,.70,.20]
    ma, mj = [log(scores[0]/scores[1]) for scores in (reference,joint)]
    expect(ma,.847,.0005)
    expect(mj,-1.946,.0005)
    expect(reference.index(max(reference)),2)
    return f"Signed reversal {ma:.3f} to {mj:.3f}, reference misses the heard answer"


def clock():
    expect(39.72-30.52,9.20)
    expect(88.86-78.33,10.53)
    expect(4/10, .4)
    expect(4/20, .2)
    shift = (.85-.40)/(.85-.25)
    expect(shift,.75)
    expect(.43-.19,.24)
    return f"Belief shift {shift:.2f}, same 4 s midpoint at 40% then 20% of recording"


def drawer():
    def centrality(choices):
        return [sum((a^b).bit_count() for b in choices) for a in choices]
    if centrality([0b000,0b100,0b010,0b001]) != [3,5,5,5]:
        raise AssertionError("Wrong central item in original list")
    if centrality([0b000,0b100,0b110,0b101]) != [5,3,5,5]:
        raise AssertionError("Wrong central item in alternative list")
    independent = mean([all(row) for row in product([0,1],repeat=3)])
    shared = mean([r.index(max(r))==0 for r in permutations(range(4))])
    expect(independent,1/8)
    expect(shared,1/4)
    x = [(1,1),(1,0)]
    expect(mean([a for row in x for a in row]), .75)
    expect(mean([all(row) for row in x]),.5)
    expect(mean([all(col) for col in zip(*x)]),.5)
    expect(all(map(all,x)),0)
    return f"All comparisons won with independent coins {independent:.2%}, shared scores {shared:.2%}"


def occluder():
    expect(85.7-51.4,34.3)
    expect(mean([-.20]*4+[.01]*96),.0016)
    both, local, glob, neither = 47,24,19,60
    n = both+local+glob+neither
    changed = local+glob
    expect((both+glob)/n,.44)
    expect((both+local)/n,71/150)
    expect(changed/n,43/150)
    p = min(1.,2*sum(comb(changed,k) for k in range(min(local,glob)+1))/2**changed)
    expect(p,.542,.0005)
    return f"Local gain {(local-glob)/n:.2%}, disagreement {changed/n:.2%}, illustrative paired p {p:.4f}"


def cart():
    expect(71.1-40.8,30.3)
    expect(71.1-45.3,25.8)
    expect(40.8-42.2,-1.4)
    rows = [(g,u,g*u) for g,u in product((-1,1), repeat=2)]
    # Exhaust every deterministic decoder from displacement alone.
    for a,b in product((-1,1),repeat=2):
        decoder = {-1:a,1:b}
        expect(mean([decoder[z]==u for g,u,z in rows]), .5)
    expect(mean([g*z==u for g,u,z in rows]),1)
    expect(mean([z==u for g,u,z in rows if g==-1]),0)
    return "Displacement-only 50%, calibrated 100%, reversed camera without recalibration 0%"


WALKS = [foils, shortcut, stickers, darkness, spokes, fork, strawberry, kettle,
         cat, mask, alarm, clock, drawer, occluder, cart]


def ledger(numbers, pdf_dir=None):
    """Match citations, pinned versions, locators, and optional PDF bytes."""
    with (HERE/'sources.csv').open(encoding='utf-8',newline='') as f:
        rows = list(csv.DictReader(f))
    expect(len(rows),2*len(WALKS))
    expect(len({r['version'] for r in rows}),len(rows))
    checked = 0
    for n in numbers:
        pair = [r for r in rows if r['walk']==f'{n:02d}']
        if [r['side'] for r in pair] != ['A','B']:
            raise ValueError(f"Missing pair for {n}")
        guide, = HERE.glob(f'{n:02d}-*.md')
        body = guide.read_text(encoding='utf-8')
        for r in pair:
            version, digest = r['version'], r['sha256']
            if not (re.fullmatch(r'\d{4}\.\d{5}v\d+',version)
                    and re.fullmatch('[a-f0-9]{64}',digest)
                    and r['url']=='https://arxiv.org/pdf/'+version
                    and guide.name==r['guide']):
                raise ValueError(version)
            ref = f"[{r['title']}]({r['url']}#page={r['first_pdf_page']})"
            if ref not in body or r['locator'] not in body or r['authors'] not in body:
                raise ValueError(f"Source drift in {guide.name} for {version}")
            if pdf_dir is not None:
                pdf = pdf_dir/(version+'.pdf')
                if sha256(pdf.read_bytes()).hexdigest()!=digest:
                    raise ValueError(f"PDF byte mismatch for {pdf}")
            checked += 1
    print(f"Matched {checked} ledger rows to guides" +
          (" and local PDFs." if pdf_dir is not None else "."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('walks',type=int,nargs='*',metavar='N',
                        help='One or more walks between 1 and 15, default all')
    parser.add_argument('--pdf-dir',type=Path, help='Also verify PDFs named <version>.pdf')
    args = parser.parse_args()
    numbers = args.walks or list(range(1,1+len(WALKS)))
    if not all(1<=n<=len(WALKS) for n in numbers):
        parser.error('Walk numbers range from 1 through 15')
    ledger(numbers,args.pdf_dir)
    for n in numbers:
        print(f"{n:02d}  {WALKS[n-1]()}")

if __name__ == '__main__':
    main()
