"""W04 · Compare an opposite-badge transplant with a same-badge sham."""

import argparse

import numpy as np

from research_track.blocks.B01 import investigation
from research_track.labs import badge


def solve(pairs, badges, baseline, patch):
    """Return {name: (donor indices, patched margins, flip count)} for the three donor arms."""
    raise NotImplementedError


def reference(pairs, badges, baseline, patch):
    ordering = pairs[:, 0] > pairs[:, 1]
    opposite, sham = [], []
    for i, pair in enumerate(pairs):
        same_pair = (pairs == pair).all(axis=1)
        (twin,) = np.flatnonzero(same_pair & (badges != badges[i]))
        eligible = np.flatnonzero((badges == badges[i]) & (ordering == ordering[i]) & ~same_pair)
        earlier = eligible[eligible < i]
        opposite.append(twin)
        sham.append(earlier[-1] if len(earlier) else eligible[-1])

    donors = {
        "self": np.arange(len(pairs)),
        "opposite": np.asarray(opposite),
        "sham": np.asarray(sham),
    }
    results = {}
    for name, indices in donors.items():
        margins = patch(indices)
        flips = np.count_nonzero((margins >= 0) != (baseline >= 0))
        results[name] = indices, margins, int(flips)
    return results


def _check_stub():
    pairs = np.repeat([[6, 15], [2, 8], [15, 6], [8, 2]], 2, axis=0)
    badges = np.tile(["A", "B"], 4)
    baseline = np.arange(8, dtype=float) - 3.5
    solve(pairs, badges, baseline, lambda order: baseline[order])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", action="store_true", help="Run the worked comparison.")
    args = parser.parse_args()
    if not args.solution:
        try:
            _check_stub()
        except NotImplementedError:
            print("Start at the W04 sham donor exercise in research_track/blocks/B01/README.md.")
            print("Implement solve here and rerun, or use --solution after making a prediction.")
            return

    _, _, test = badge.splits()
    _, model, _ = investigation.badge_checkpoints(3, 0.9)
    twins = investigation.TwinBatch.from_pairs(test[:6], "REC")
    logits, heads, _ = badge.run(model, twins.prompts)
    baseline = investigation.margin(logits)
    tokens = twins.prompts[:, [3, 5]]
    pairs = np.array([[int(badge.TOKENS[token][1:]) for token in row] for row in tokens])
    badges = np.where(twins.badge_sign == 1, "A", "B")

    def patch(order):
        patched, _, _ = badge.run(model, twins.prompts, (0, heads[order, 0, badge.PICK]))
        return investigation.margin(patched)

    solver = reference if args.solution else solve
    results = solver(pairs, badges, baseline, patch)
    print("SFT REC • head 0 at PICK • 24 directed recipients")
    for name, (_, margins, flips) in results.items():
        print(
            f"{name:<8s} {flips:2d}/{len(pairs)} flips, mean |margin change| {abs(margins - baseline).mean():.3f}"
        )
    opposite_ids, opposite, _ = results["opposite"]
    sham_ids, sham, _ = results["sham"]
    row = int(np.argmax(abs(sham - baseline) - abs(opposite - baseline)))
    print(
        f"Recipient {row}: {pairs[row].tolist()}, badge {badges[row]}, margin {baseline[row]:+.3f}"
    )
    for name, donor, margin in (
        ("opposite", opposite_ids[row], opposite[row]),
        ("sham", sham_ids[row], sham[row]),
    ):
        print(
            f"  {name}: row {donor}, {pairs[donor].tolist()}, badge {badges[donor]}, margin {margin:+.3f}"
        )


if __name__ == "__main__":
    main()
