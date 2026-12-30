"""Independent integer audit of the fictional 4-by-2 image-caption scorer.

Uses only the Python standard library. The calculation never reads course data,
learner code or model outputs. Run after completing the four-query challenge.
"""
from fractions import Fraction as F
from itertools import product, combinations


def pair_contributions(left, right, side, sign):
    """Signed score numerators in units of 1/25, formed directly from factors."""
    u = (4 * left + 3 * sign * right) * (4, 3 * sign)[side]
    v = (-3 * sign * left + 4 * right) * (-3 * sign, 4)[side]
    assert u + v == 25 * (left, right)[side]
    return u, v


def drop(pair, mask):
    return sum(value for value, keep in zip(pair, mask) if not keep)


def development():
    # Exactly two potentially active terms per caption. All other terms
    # multiply zero, but count the actual 8-bit masks on this panel.
    masks = list(product((0, 1), repeat=8))
    records = {m: [] for m in masks}
    n = different = 0
    for pixel, target in product(range(8), repeat=2):
        j = target - target % 2
        args = (int(pixel == j), int(pixel == j + 1), target % 2)
        positive = pair_contributions(*args, 1)
        negative = pair_contributions(*args, -1)
        for mask in masks:
            a = drop(positive, mask[j:j+2])
            b = drop(negative, mask[j:j+2])
            assert a ** 2 == b ** 2
            n += 1
            different += a != b
            records[mask].append(abs(a))
    assert n == 16384 and different == 1024
    frontier = []
    for budget in range(9):
        choices = []
        for kept in combinations(range(8), budget):
            maximum = max(max(row) for mask, row in records.items()
                          if all(mask[j] for j in kept))
            choices.append((maximum, kept))
        best, first = min(choices)
        frontier.append(best)
        if budget == 4:
            assert first == (0, 2, 4, 6)
            assert sum(score == best for score, _ in choices) == 16
    assert frontier == [25]*4 + [16]*4 + [0]
    print(f'Development · {n:,} equal losses, {different:,} different signed gaps')


def all_cards():
    # For one caption only its two local bits can affect the outcome.
    # Enumerating those bits is exactly equivalent to all 256 masks.
    cube = tuple(product((0, 1), repeat=2))
    peak = [0] * 8
    n = max_gap = locked_peak = shifted = disagreement = 0
    successes = [0, 0]
    for card in product((-1, 0, 1), repeat=8):
        for target in range(8):
            j = target - target % 2
            n += 1
            decisions = []
            for index, h in enumerate((1, -1)):
                pair = pair_contributions(card[j], card[j + 1], target % 2, h)
                answer = 4 * pair[0] > 25  # Intercept -1/4, score scaled by 25.
                decisions.append(answer)
                successes[index] += answer == (card[target] == 1)
                if h == 1:
                    # Worst gap for the frozen set is the omitted term's magnitude.
                    shifted += abs(pair[1]) > 16
                    locked_peak = max(locked_peak, abs(pair[1]))
                max_gap = max(max_gap, *(abs(drop(pair, bits)) for bits in cube))
                for i, value in enumerate(pair):
                    peak[j+i] = max(peak[j+i], abs(value))
            disagreement += decisions[0] != decisions[1]
    assert n == 3**8 * 8
    assert peak == [28]*8 and locked_peak == max_gap == 28
    assert successes == [40824, 40824] and disagreement == 23328 and shifted == 11664
    # Every singleton can require this floor. A uniform floor achieves it.
    floor = 1 - F(16, max_gap)
    assert floor == F(3, 7) and (1 - floor)*max_gap == 16
    print(f'All cards · {n:,} caption decisions per proposal, {disagreement:,} disagreements')
    print(f'Both short proposals correct on {successes[0]:,}/{n:,} each')
    print(f'Plus · {shifted:,} locked gaps above .64, maximum {locked_peak/25:.2f}')
    print(f'Minimum total fixed floor at .64 · {floor*8} with fractional floors, 8 with binary floors')


def transfer():
    for h in (1, -1):
        outcomes = []
        for row, left, relation in product(range(4), (-1, 1), (-1, 1)):
            u, v = pair_contributions(left, left * relation, 0, h)
            outcomes.append((relation, (4*u > 25) == (left > 0), v))
        assert sum(correct for _, correct, _ in outcomes) == 12
        assert sum(correct for rel, correct, _ in outcomes if rel == h) == 8
        assert sum(correct for rel, correct, _ in outcomes if rel != h) == 4
        assert F(sum(v*v for _, _, v in outcomes), 16*2*625) == F(9, 50)
    for signs in product((-1, 1), repeat=4):
        returned = [pair_contributions(1, 1, 0, h)[1]**2 for h in signs]
        assert tuple({9: 1, 441: -1}[n] for n in returned) == signs
    print('Transfer · 12/16 correct per proposal, binary MSE .18, all 16 sign patterns recovered')


if __name__ == '__main__':
    development()
    transfer()
    all_cards()
