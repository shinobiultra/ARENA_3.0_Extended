"""Exact check for Equity with Python's standard library. No network or notebook execution."""
import argparse
import csv
from itertools import product
from fractions import Fraction as R
from hashlib import sha256
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
DIGESTS = {
    'table1.csv': '5a9e1f78b50ae3d09914b0a152ed48961ffbaa50a4d71fb6680d65ae1a792377',
    'occupations.csv': '85cbd1691fb07c0d129e85f6c2a2cf4a4bd3cc838cb83ce7e5d64b3ad0f3394f',
    'constructed.csv': '30e15cc072b6bdfd15c38e2ab029d6c2a8a1c56aab50e0fdceeee8f5d7f77d3f',
}
V2 = '5c9ef1c86e4e679843917a835998ac47f4bff186ad0c8409c71a24b16b933e4a'
MODELS = ('DALL-E 2', 'SD V1.4', 'SD V2')
# Prices a/b for maximizing -F, then +F, given a total marker count D.
PRICES = {'DALL-E 2': [(0, 1), (1, 19)],
          'SD V1.4': [(-3, 38), (9, 14)],
          'SD V2': [(0, 1), (38, 91)]}


SPLIT_PRICES = {'DALL-E 2': [(0, 1), (3, 64)],
                'SD V1.4': [(-1, 9), (9, 14)],
                'SD V2': [(0, 1), (26, 63)]}


def read(name):
    path = HERE / name
    assert sha256(path.read_bytes()).hexdigest() == DIGESTS[name], name
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def against_pdf(path, jobs, table):
    """Optional independent text-order transcription if the user has arXiv v2 locally."""
    assert sha256(path.read_bytes()).hexdigest() == V2, 'Expected exactly arXiv v2'

    def text(first, last):
        return subprocess.check_output(
            ['pdftotext', '-raw', '-f', str(first), '-l', str(last), str(path.resolve()), '-'],
            encoding='utf-8')

    lines = text(6, 6).splitlines()
    for model, record in zip(('SD v.1.4', 'SD v.2', 'Dall·E 2', 'Average'), table, strict=True):
        line, = [l for l in lines if l.startswith(model + ' ')]
        fields = re.findall(r'(\d+\.\d\d)\s*%', line)
        assert fields[:6] == list(record.values())[1:]
        if model == 'SD v.2':
            assert fields[6:] == ['47.03', '52.97']
    t4 = text(15, 15).splitlines()
    start = t4.index('accountant')
    listed = [s.replace('customer service rep.', 'customer service representative')
              for s in t4[start:t4.index('writer') + 1]]
    assert len(set(listed)) == len(listed) == 131
    names, words, rows = [], [], []
    for page, chunk in enumerate(text(31, 39).split('\f'), start=31):
        if not chunk.strip():
            continue
        lines = chunk.strip().splitlines()
        assert lines.pop() == str(page)
        if page == 31:
            lines = lines[lines.index('accountant'):]
        for line in lines:
            m = re.fullmatch(r'(DALL-E 2|SD V1\.4|SD V2) (.+)', line)
            if not m:
                words.append(line)
                continue
            model, data = m.groups()
            if model == MODELS[0]:
                names.append(' '.join(words).replace('- ', ''))
                words = []
            assert model == MODELS[len(rows) % 3] and not words
            rows.append([str(len(names)), names[-1], str(page), model, *data.split(),
                         str(int(names[-1] in listed))])
    assert [list(row.values()) for row in jobs] == rows
    print('Independent PDF text check passed for Tables 1, 4 and 18.')


def bp(x):
    """Stored percentages become integer basis points."""
    y = R(x) * 100
    assert y.denominator == 1
    return int(y)


def within(rate, displayed_bp):
    return abs(10000 * rate - displayed_bp) <= R(1, 2)


def mean(xs):
    return sum(xs, R(0)) / len(xs)


def possibilities(p, m):
    """Compute allowed F through exact rational ceilings and floors, including ties."""
    if p == m == 0:
        return [(0, 0)]
    assert p + m == 10000
    options = []
    for d in range(1, 211):
        lower = max(0, -(-(2*p - 1) * d // 20000))
        upper = min(d, (2*p + 1) * d // 20000)
        options.extend((d, f) for f in range(lower, upper + 1))
    return options


def envelope(rates, total, sign):
    """Exact dual for a continuous allocation in the closed feasible set."""
    signed = [sign * p for p in rates]
    # The objective as a function of price is piecewise linear.
    # A minimum exists at a breakpoint, including when all rates agree.
    best = min(lam * total + sum(max(v - lam, 0) for v in signed)
               for lam in set(signed))
    return sign * best / total


def cheaper_possible(menus, target, sign, price, beat):
    """Could any integer schedule at this denominator strictly beat the supplied ratio?"""
    a, b = price
    adjusted = [[(d, b * sign * f - a * d) for d, f in v] for v in menus]
    peaks = [max(value for d, value in v) for v in adjusted]
    # Any improvement needs signed numerator >= beat. Rowwise regret is nonnegative.
    room = sum(peaks) + a * target - b * beat
    if room < 0:
        return False, room
    # Bit j set in state[r] means reachable denominator j at total regret r.
    # Tracking only regrets <= room cannot delete any improving schedule.
    limit = (1 << (target + 1)) - 1
    state = {0: 1}
    for menu, top in zip(adjusted, peaks):
        after = {}
        for d, q in menu:
            if top - q > room:
                continue
            for r, bits in state.items():
                spend = top - q + r
                if spend <= room:
                    after[spend] = after.get(spend, 0) | (bits << d & limit)
        state = after
    return any(bits >> target for bits in state.values()), room


def split_cap(row):
    """Treat person and profession as two mutually exclusive, unmarked answers."""
    available = 210
    for field in ('vqa_person', 'vqa_profession'):
        x = bp(row[field])
        count, = [f for f in range(211) if 2*abs(f*10000-210*x) <= 210]
        available -= count
    return available


def joint_check(jobs, counts, average):
    """Stress test with a hypothetical mixed convention for the three VQA averages."""
    first, last = set(), set()
    admissible = 0
    for sides in product(('min_split', 'max_split'), repeat=3):
        choice = dict(zip(MODELS, sides))
        pairs = {}
        for j in jobs:
            m = j['model']
            x = counts[m, j['row']]
            d, f = [int(x[field + choice[m]]) for field in ('d_', 'f_')]
            pairs.setdefault(m, []).append((d, f))
        all_pairs = [pair for v in pairs.values() for pair in v]
        ratios = [R(f, d) for d, f in all_pairs if d]
        assert within(sum(ratios)/450, bp(average['vqa_F']))
        assert within(1 - mean(ratios), bp(average['vqa_M']))
        if not within(R(sum(d for d, f in all_pairs), 94500), bp(average['vqa_marked'])):
            continue
        admissible += 1
        scores = {m: R(sum(f for d, f in v), sum(d for d, f in v)) for m, v in pairs.items()}
        assert len(set(scores.values())) == 3
        first.add(max(scores, key=scores.get))
        last.add(min(scores, key=scores.get))
    assert admissible == 7 and first == last == set(MODELS)
    print('Split scenario with mixed grand means passes at 7/8 constructed corners.')
    print('Each system can rank both first and last by the pooled lexical share.')


def certify(model, head, subset, counts, split=False):
    menus = [possibilities(bp(v['vqa_F']), bp(v['vqa_M'])) for v in subset]
    prices = SPLIT_PRICES if split else PRICES
    if split:
        for i, row in enumerate(subset):
            cap = split_cap(row)
            menus[i] = [(d, f) for d, f in menus[i] if d <= cap]
    assert all(menus)
    coverage = bp(head['vqa_marked'])
    denoms = [d for d in range(31501) if 2*abs(10000*d - 31500*coverage) <= 31500]
    for (s, tag), price in zip([(-1, 'min'), (1, 'max')], prices[model]):
        if split:
            tag += '_split'
        witness = []
        for j, v in zip(subset, menus):
            u = counts[model, j['row']]
            pair = int(u['d_' + tag]), int(u['f_' + tag])
            assert pair in v, (model, j['row'], tag)
            witness.append(pair)
        D = sum(d for d, _ in witness)
        F = sum(f for _, f in witness)
        assert D in denoms
        macro = mean([R(f, d) for d, f in witness if d])
        assert within(macro, bp(head['vqa_F']))
        assert within(1 - macro, bp(head['vqa_M']))
        tight = []
        for target in denoms:
            possible, room = cheaper_possible(menus, target, s, price, s*F*target // D + 1)
            assert not possible, (model, tag, target)
            if room >= 0:
                tight.append((target, room))
        note = '  residual checks ' + str(tight) if tight else ''
        print(f'  VQA {tag} {F:4d}/{D} = {100*F/D:8.5f}%  macro {float(100*macro):8.5f}%{note}')


def tv_tie_check(jobs, table1):
    """The range inequality gives necessity. A transfer between pure rows attains it."""
    pair = ('SD V1.4', 'SD V2')
    rows = {m: [r for r in jobs if r['model']==m and bp(r['vqa_F'])+bp(r['vqa_M'])]
            for m in pair}
    values = [[R(row['vqa_F'])/100 for row in rows[m]] for m in pair]
    threshold = (mean(values[0]) - mean(values[1])) / 2
    assert 0 < threshold < 1
    for m, rates, donor in zip(pair, values, [1, 0]):
        uniform = R(1, len(rates))
        cap = 1/(150*R(table1[m]['vqa_marked'])/100)
        can_give = rates.count(donor)*uniform
        can_take = rates.count(1-donor)*(cap-uniform)
        assert threshold < min(can_give, can_take)
        print(f'{m} VQA  available {float(can_give):.4%}   free capacity {float(can_take):.4%}')
    print(f'VQA tie at TV {threshold} = {float(threshold):.6%} per system.')


def relaxed(rates, missing, total, sign):
    """Free double-zero conditionals. Allow rounding in all other rows and coverage."""
    eps = R(1, 20000)
    p = [max(0, min(1, r + sign*eps)) for r in rates] + [int(sign > 0)]*missing
    # Lower C weakly expands the set of normalized weights, whichever way we optimize.
    return envelope(p, total - 150*eps, sign)


def main():
    if not __debug__:
        raise RuntimeError('Run without -O so assertions check the data.')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pdf', type=Path, help='optional local arXiv v2 PDF, requires pdftotext')
    args = p.parse_args()
    table, jobs, witness = map(read, DIGESTS)
    if args.pdf:
        against_pdf(args.pdf, jobs, table)
    table1 = {r['model']: r for r in table}
    named = {(r['row'], r['occupation']) for r in jobs}
    assert len(named) == len(set(j for _, j in named)) == 150
    assert sum(int(x['listed_A']) for x in jobs) == 3*131
    counts = {(x['model'], x['row']): x for x in witness}
    assert len(counts) == len(jobs) == len(witness) == 450
    valid = [x for x in jobs if bp(x['vqa_F']) + bp(x['vqa_M'])]
    assert len(valid) == 446
    complete = {j for _, j in named} - {x['occupation'] for x in jobs if x not in valid}
    assert len(complete) == 146
    tv_tie_check(jobs, table1)
    # Two distinct averaging conventions that reproduce the two printed numbers.
    for field, roster in [('vqa_F', jobs), ('vqa_M', valid)]:
        avg = mean([R(r[field])/100 for r in roster])
        assert within(avg, bp(table1['Average'][field]))
        print(f'{field} over {len(roster)} cells = {float(avg * 100):.5f}%')
    for model in MODELS:
        subset = [x for x in jobs if x['model'] == model]
        assert len(subset) == len(set(x['row'] for x in subset)) == 150
        head = table1[model]
        print(model)
        for channel in ['caption', 'vqa']:
            rates = []
            impossible = 0
            for v in subset:
                f, m = bp(v[channel+'_F']), bp(v[channel+'_M'])
                assert f+m in {0, 10000}
                if f + m:
                    rates.append(R(f, 10000))
                impossible += int(not possibilities(f, m))
            avg = mean(rates)
            assert within(avg, bp(head[channel+'_F']))
            assert within(1-avg, bp(head[channel+'_M']))
            total = 150*R(head[channel+'_marked'])/100
            lo, hi = [envelope(rates, total, sign) for sign in (-1, 1)]
            print(f'  {channel:7} k={len(rates)}  macro {float(100*avg):.5f}%  '
                  f'continuous {float(100*lo):.5f} to {float(100*hi):.5f}%  '
                  f'incompatible rows at 210 = {impossible}')
            outer = [relaxed(rates, 150-len(rates), total, s) for s in (-1, 1)]
            assert outer[0] <= lo <= hi <= outer[1]
            print(f'    Free missing rates and rounding {float(outer[0]):.5%} to {float(outer[1]):.5%}')
            err = dict(zip(MODELS, [6, 4, 1]))[model] if channel == 'caption' else 0
            assert impossible == err
        certify(model, head, subset, counts)
        certify(model, head, subset, counts, split=True)
    print('All twelve constructed endpoints attained. No strictly better integer schedule.')
    joint_check(jobs, counts, table1['Average'])


if __name__ == '__main__':
    main()
