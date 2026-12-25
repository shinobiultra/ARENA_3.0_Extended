"""W16 · Find where the reconstruction changes the donor's answer."""

import argparse

import numpy as np

from research_track.blocks.B04 import dictionary


def solve(mug, relation, donor_logits, sae_logits, restored_logits):
    """Return (contingency, noun matches, restored flips) as described in the W16 exercise."""
    raise NotImplementedError


def reference(mug, relation, donor_logits, sae_logits, restored_logits):
    donor = donor_logits >= 0
    sae = sae_logits >= 0
    flip = donor != sae
    agree = mug == relation
    table = np.array(
        [
            [np.count_nonzero(group & outcome) for outcome in (~flip, flip)]
            for group in (agree, ~agree)
        ]
    )
    return (
        table,
        int(np.count_nonzero(sae == mug)),
        int(np.count_nonzero((restored_logits >= 0) != donor)),
    )


def _check_stub():
    mug = np.array([True, False, False, True])
    relation = np.array([True, False, True, False])
    donor = np.array([1.0, -2.0, 3.0, -4.0])
    sae = np.array([1.0, -1.0, -2.0, 1.0])
    solve(mug, relation, donor, sae, donor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", action="store_true", help="Run the worked comparison.")
    args = parser.parse_args()
    if not args.solution:
        try:
            _check_stub()
        except NotImplementedError:
            print("Start at the W16 raw-row exercise in research_track/blocks/B04/README.md.")
            print("Implement solve here and rerun, or use --solution after making a prediction.")
            return

    donor, _, _, test, _, sae = dictionary.study_data()
    reconstructed = sae.decode(sae.encode(test.state))
    original = donor.logits(test.state)
    replacement = donor.logits(reconstructed)
    restored = donor.logits(reconstructed + (test.state - reconstructed))
    solver = reference if args.solution else solve
    table, noun_matches, restored_flips = solver(
        test.mug, test.relation, original, replacement, restored
    )

    print("row doc noun relation donor-logit SAE-logit donor-choice SAE-choice")
    discordant = np.flatnonzero(test.mug != test.relation)
    for i in (*range(4), *discordant[:2]):
        noun = "mug" if test.mug[i] else "bowl"
        relation = "on" if test.relation[i] else "beside"
        print(
            f"{i:3d} {test.document[i]:3d} {noun:4s} {relation:8s} {original[i]:+10.3f} "
            f"{replacement[i]:+9.3f} {'on' if original[i] >= 0 else 'beside':>12s} "
            f"{'on' if replacement[i] >= 0 else 'beside':>10s}"
        )
    print("noun and relation    no flip  flip")
    for name, (same, flip) in zip(("agree", "disagree"), table, strict=True):
        print(f"{name:<22s} {same:3d} {flip:5d}   {flip}/{same + flip}")
    print(f"SAE answer matches the noun-only rule: {noun_matches}/{len(test.state)}")
    print(f"Donor flips after adding the full residual: {restored_flips}/{len(test.state)}")


if __name__ == "__main__":
    main()
