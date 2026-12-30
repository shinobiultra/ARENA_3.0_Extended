"""Verify the publication counts, all proposed histories and both sides of each bound.

No optimizer or model is used. Each cube counts (baseline, pre, post) states
for one policy, indexed 0..3 for unflagged A/E/S/G and 4..7 for mixed A/E/S/G.
All checks use integers. The printed decimal bounds and rates use fractions.
"""
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ['I2', 'I8', 'Q7']
POLICIES = ['C1', 'C2', 'C3']
ARMS = [('C0', p+'pre', p+'post') for p in POLICIES]
EDGES = [(0, 1), (0, 2), (1, 2)]
LABELS = 'AESG'
SIZE = [222, 188, 305, 185]
same = np.testing.assert_array_equal


def records(name, header):
    with open(HERE / (name+'.csv'), encoding='utf-8', newline='') as f:
        r = csv.reader(f)
        assert next(r) == header.split()
        return list(r)


def source():
    single = records('conditions', 'model condition A E S G mixed')
    strata = records('categories', 'model condition context premise subjective vague')
    pairs = records('pairs', 'model from to sample row A E S G')
    assert len(single) == len(strata) == 21 and len(pairs) == 216
    cond = {(m,t): np.array(z, np.int64) for m,t,*z in single}
    # Each category is small enough to invert its printed decimal uniquely.
    ref = {}
    for model, t, *entries in strata:
        assert len(entries) == 4
        counts = []
        for n, value in zip(SIZE, entries):
            tenth = 10*Fraction(value)
            assert tenth.denominator == 1
            hits = [k for k in range(n+1) if abs(1000*k-n*int(tenth))*2 < n]
            assert len(hits) == 1, (model, t, value)
            counts.append(hits[0])
        assert sum(counts) == 900-cond[model,t][0]
        ref[model,t] = counts
    rows = {(m,a,b,s,r): np.array(z, np.int64) for m,a,b,s,r,*z in pairs}
    tables = {}
    for model, arm, (i,j) in product(MODELS, ARMS, EDGES):
        a,b = arm[i],arm[j]
        table = np.array([[rows[model,a,b,s,r] for r in LABELS]
                         for s in ('full','both_clear')])
        full, clean = table
        assert full.sum() == 900 and np.all(full >= clean) and np.all(clean >= 0)
        same(full.sum(1), cond[model,a][:4])
        same(full.sum(0), cond[model,b][:4])
        tables[model,a,b] = table
    return cond, ref, tables


def check_tables(cubes, model, cond, ref, tables):
    # A category witness must work both stratum by stratum and when pooled.
    # An ordinary witness has one artificial stratum containing all 900 items.
    stratified = cubes.ndim == 5
    x = cubes if stratified else cubes[None]
    n = SIZE if stratified else [900]
    baseline = None
    for g, arm in enumerate(ARMS):
        t = x[:,g]
        same(t.sum((1,2,3)), n)
        for i, key in enumerate(arm):
            marg = t.sum(tuple(1+j for j in range(3) if j != i))
            if i == 0:
                # The cubes can be joined by matching copies of each full
                # baseline state, including its flag and the stratum if given.
                if baseline is None:
                    baseline = marg
                same(marg, baseline)
            primary = marg[:,:4] + marg[:,4:]
            same(primary.sum(0), cond[model,key][:4])
            assert marg[:,4:].sum() == cond[model,key][4]
            if stratified:
                same(primary[:,1:].sum(1), ref[model,key])
        for i,j in EDGES:
            # Remove the third axis, then sum the four possible flag pairs.
            pair = t.sum(0).sum(axis=3-i-j)
            full,clean = tables[model,arm[i],arm[j]]
            same(pair.reshape(2,4,2,4).sum((0,2)), full)
            same(pair[:4,:4], clean)


def target(policy, event):
    """Integer coefficient of every baseline × pre × post cell."""
    mask = np.zeros((3,8,8,8), np.int64)
    if event == 'clear':
        mask[policy,0,1,1] = 1
    else:
        yes = [1,5] if event == 'evidence' else [1,2,3,5,6,7]
        mask[policy][np.ix_([0,4], yes, yes)] = 1
    return mask


def inequality(model, dual, cond, tables, objective):
    """Combine the printed equalities with the supplied signed multipliers.

    Each multiplier represents twice its true value. A zero flag or pair count
    forces every contributing history to be absent by nonnegativity. A shared
    baseline equality also has RHS zero, but subtracts counts and forces no zeros.
    """
    lhs = np.zeros_like(objective)
    live = np.ones(lhs.shape, bool)
    rhs = 0
    ptr = 0
    for g, arm in enumerate(ARMS):
        for i,key in enumerate(arm):
            weight = int(dual[ptr])
            ptr += 1
            count = int(cond[model,key][4])
            view = np.moveaxis(lhs[g], i, 0)
            view[4:] += weight
            rhs += weight*count
            if count == 0:
                np.moveaxis(live[g], i, 0)[4:] = False
        for i,j in EDGES:
            # For each of 16 primary-label pairs, full multiplier first,
            # both-clear multiplier second. Lift each 4×4 array back to 8×8.
            w = dual[ptr:ptr+32].reshape(4,4,2)
            ptr += 32
            data = tables[model,arm[i],arm[j]]
            rhs += int((w.transpose(2,0,1)*data).sum())
            effect = np.tile(w[:,:,0], (2,2))
            effect[:4,:4] += w[:,:,1]
            possible = np.tile(data[0]>0, (2,2))
            possible[:4,:4] &= data[1]>0
            lhs[g] += np.expand_dims(effect, axis=3-i-j)
            live[g] &= np.expand_dims(possible, axis=3-i-j)
    for g in (1,2):
        transfer = dual[ptr:ptr+8,None,None]
        ptr += 8
        lhs[g] += transfer
        lhs[0] -= transfer
    assert ptr == len(dual)
    assert np.all(lhs[live] <= 2*objective[live])
    # Thus twice the signed event count for ANY feasible nonnegative table
    # dominates the same integer rhs. Round even a negative bound upward.
    return rhs


def integers(archive, key, shape, low, high):
    a = archive[key]
    assert a.shape == shape and a.dtype.kind in 'iu'
    assert low <= int(a.min()) and int(a.max()) <= high
    return a.astype(np.int64)


def verify():
    if not __debug__:
        raise RuntimeError('Run without -O')
    cond, ref, tables = source()
    rows = records('bounds', 'model policy event lower_relaxed low upper_relaxed high')
    expected = list(product(MODELS, POLICIES, ['both','evidence','clear']))
    assert [tuple(r[:3]) for r in rows] == expected
    with np.load(HERE/'proof.npz', allow_pickle=False) as proof:
        hist = integers(proof,'counts',(54,3,8,8,8),0,900)
        weights = integers(proof,'dual2',(54,313),-10**6,10**6)
    with np.load(HERE/'strata.npz', allow_pickle=False) as extra:
        strata = integers(extra,'counts',(54,4,3,8,8,8),0,305)
    for i, (model,policy,event,lo,low,hi,high) in enumerate(rows):
        mask = target(POLICIES.index(policy),event)
        assert 0 <= int(low) <= int(high) <= 900
        for j, sign, outer, value in [(2*i,1,lo,int(low)), (2*i+1,-1,hi,int(high))]:
            rhs = inequality(model, weights[j], cond, tables, sign*mask)
            assert Fraction(sign*rhs,2) == Fraction(outer)
            assert -((-rhs)//2) == sign*value
            for witness in (hist[j],strata[j]):
                check_tables(witness, model, cond, ref, tables)
                assert (witness*mask).sum() == value, (model, policy, event, j)
    print('27 sharp integer ranges, 54 dual bounds, 54 ordinary and 54 stratified witnesses passed.')


if __name__ == '__main__':
    verify()
