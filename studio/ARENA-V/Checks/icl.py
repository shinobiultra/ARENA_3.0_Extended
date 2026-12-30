"""A constructed paired witness, never reconstructed model outputs.

Crosbie & Shutova (2025), Table 1, Llama-3-8B, WordSeq 1 binary.
https://aclanthology.org/2025.findings-naacl.283.pdf#page=6
The unit is query × demonstration seed. Use integers in quarter-logit
units for the toy. Printed accuracies are in tenths of a percentage point.
"""

ARMS = ("clean", "random1", "random3", "head1", "head3", "pattern3", "pattern1")
TABLE = {
    5: (831, 821, 788, 721, 516, 569, 718),
    10: (994, 993, 983, 962, 694, 822, 973),
}
N = 512 * 3
BONUS = 12                       # 3 in unscaled units
COST = (0, 4, 6, 8, 24, 14)     # leave pattern1 for the held-out check
# A feasible synthetic count per printed cell, not a reconstruction.
COUNT = {
    5: (1276, 1261, 1210, 1107, 792, 874),
    10: (1527, 1525, 1510, 1478, 1066, 1263),
}


def valid_rounded(count, printed):
    # Strictly inside the rounding bin, avoiding half-tie conventions.
    return 2 * abs(1000 * count - N * printed) < N


def ordered(low, high):
    # Survives independent ±0.05 percentage points on each cell.
    return low + 1 < high


def main():
    assert all(valid_rounded(c, y) for s in TABLE
               for c, y in zip(COUNT[s], TABLE[s]))
    # Each threshold requires a given number of margins strictly above it.
    steps = sorted((penalty - shift, k)
                   for s, shift in [(5, 0), (10, BONUS)]
                   for penalty, k in zip(COST, COUNT[s]))
    # Put each successive mass halfway between adjacent thresholds.
    margins = []
    left, remaining = steps[0][0] - 2, N
    for right, above in steps:
        assert right > left and (right + left) % 2 == 0
        assert remaining >= above
        margins.extend([(left + right) // 2] * (remaining - above))
        left, remaining = right, above
    margins.extend([left + 1] * remaining)
    assert len(margins) == N
    assert all(m not in dict(steps) for m in margins)

    # Rank constraints for identical arm costs and a shared shot gain.
    assert ordered(TABLE[5][0], TABLE[10][3])  # bonus > head1
    assert ordered(TABLE[10][4], TABLE[5][3])  # head3 > bonus + head1
    assert COST[4] > BONUS + COST[3] > 2 * COST[3]
    assert ordered(TABLE[5][6], TABLE[5][3])  # pattern1 > head1
    assert ordered(TABLE[10][3], TABLE[10][6])  # pattern1 < head1
    # Sharp count bound under the explicit balanced-panel design.
    def candidates(y):
        assert all(2 * abs(1000 * k - N * y) != N for k in range(N + 1))
        return [k for k in range(N + 1) if valid_rounded(k, y)]

    lower_5 = min(candidates(TABLE[5][3])) - max(candidates(TABLE[5][6]))
    lower_10 = min(candidates(TABLE[10][6])) - max(candidates(TABLE[10][3]))
    assert (lower_5, lower_10) == (4, 16)

    # Allow pattern1 cost to vary across rows while staying fixed across shots.
    p1 = [8] * N
    for m, n, cost in [(10, 4, 12), (-5, 16, 6)]:
        rows = [i for i, x in enumerate(margins) if x == m][:n]
        assert len(rows) == n
        for i in rows:
            p1[i] = cost
    assert all(0 < x <= COST[5] for x in p1)
    assert sum(x != 8 for x in p1) == lower_5 + lower_10 == 20
    # Identical random costs for all three draws. Replication changes
    # neither accuracy nor the number of independent query families.
    print("Constructed counts across 1,536 query-seed rows", ARMS)
    for s, shift in [(5, 0), (10, BONUS)]:
        counts = tuple(sum(m + shift > c for m in margins) for c in COST)
        counts += (sum(m + shift > x for m, x in zip(margins, p1)),)
        assert counts[:6] == COUNT[s]
        assert all(valid_rounded(c, y) for c, y in zip(counts, TABLE[s], strict=True))
        assert all(m + shift != x for m, x in zip(margins, p1))
        print(s, "shots", counts)
    print("All 14 printed rates matched with no within-row cost changes.")


if __name__ == "__main__":
    main()
