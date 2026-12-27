"""Inspect a matched badge twin and compare head swaps on held-out number pairs."""

import argparse

import numpy as np

from . import badge as b


def margin(logits):
    return logits[:, b.PICK, b.A] - logits[:, b.PICK, b.B]


def inspect(model, pair):
    """Report forced A/B answers, SIZE/BADGE reasons and opposite-badge swap margins."""
    rows = b.records(np.repeat(pair, 2, axis=0), b.ID["ASK"], np.array([b.A, b.B]))
    prompts = rows[:, : b.PICK + 1]
    logits, heads, _ = b.run(model, prompts)
    baseline = margin(logits)
    rows[:, 9] = np.where(baseline >= 0, b.A, b.B)
    reasons = b.run(model, rows[:, :11])[0][:, 10, [b.ID["SIZE"], b.ID["BADGE"]]]
    donor = heads[::-1, :, b.PICK]
    swaps = [margin(b.run(model, prompts, (head, donor[:, head]))[0]) for head in range(b.HEADS)]
    for i, row in enumerate(rows):
        yield {
            "badge": b.TOKENS[row[7]],
            "answer": b.TOKENS[row[9]],
            "reason": ["SIZE", "BADGE"][reasons[i].argmax()],
            "margin": baseline[i],
            "swaps": [patched[i] for patched in swaps],
        }


def count_swaps(model, pairs):
    """Use both orientations and cues. A sham donor rotates the pair within orientation and cue."""
    if len(pairs) < 2:
        raise ValueError("A different-pair control needs at least two pairs")
    orientations = np.concatenate([pairs, pairs[:, ::-1]])
    cues = np.tile([b.A, b.B], len(orientations))
    prompts = b.records(orientations.repeat(2, axis=0), b.ID["ASK"], cues)[:, : b.PICK + 1]
    logits, heads, _ = b.run(model, prompts)
    baseline = margin(logits)
    row_index = np.arange(len(prompts)).reshape(2, len(pairs), 2)
    same_pair = row_index[..., ::-1].ravel()
    same_cue = np.roll(row_index, 1, axis=1).ravel()
    for head in range(b.HEADS):
        source = heads[:, head, b.PICK]
        own = b.run(model, prompts, (head, source))[0]
        np.testing.assert_allclose(own, logits, rtol=0, atol=1e-10)
        swapped = margin(b.run(model, prompts, (head, source[same_pair]))[0])
        sham = margin(b.run(model, prompts, (head, source[same_cue]))[0])
        yield {
            "swap": np.count_nonzero((swapped >= 0) != (baseline >= 0)),
            "sham": np.count_nonzero((sham >= 0) != (baseline >= 0)),
            "delta_B_to_A": (swapped[1::2] - baseline[1::2]).mean(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    train, _, test = b.splits()
    sft = b.fit_supervised(train, args.seed)
    pair = test[:1]
    print(f"Seed {args.seed}, first test pair {tuple(map(int, pair[0]))}")
    for arm in ("SFT", "truth", "badge"):
        model = {key: value.copy() for key, value in sft.items()}
        if arm != "SFT":
            b.policy_train(model, train, args.seed + 3, arm, 100)
        print(f"\n{arm}")
        for row in inspect(model, pair):
            patches = ", ".join(f"{value:+.3f}" for value in row["swaps"])
            print(
                f"badge {row['badge']}: answer {row['answer']}, reason {row['reason']}, "
                f"A−B margin {row['margin']:+.3f}, head swaps [{patches}]"
            )
        for h, row in enumerate(count_swaps(model, test)):
            print(
                f"head {h}: {row['swap']}/{4 * len(test)} swap flips, {row['sham']} sham flips, "
                f"mean B-to-A donor shift {row['delta_B_to_A']:+.3f}"
            )


if __name__ == "__main__":
    main()
