"""W48 optional control. Can masked padding change an answer?

python -m research_track.blocks.B10.w48_padding         # count the matched questions offline
python -m research_track.blocks.B10.w48_padding --gpu   # score them on a BF16 GPU

How wide was each English question's batch when it included Czech or Japanese prompts?
Group the English prompts alone. Keep all 24 in place and pad on the left to reach the
mixed width. Compare each pair's four A/B log probabilities with a repeat at the original width.

In W48, only the five records without earlier pictures keep identical prompts when you
change the number of rounds. This check is specific to these scenes and your machine.
It cannot identify a numerical mechanism, show that the model reads another prompt or
explain an effect of shown histories.
"""

from __future__ import annotations

import argparse

import numpy as np

from research_track.blocks.B10 import w48_witness as study
from research_track.blocks.B10.donor import Donor

PAIRS = 12  # 24 conversations, with yes=A and yes=B next to each other
RECORDS = tuple(r for r in (*study.RECORDS, *study.OTHERS) if not r.startswith("shown"))


class PaddingDonor(Donor):
    """Read the actual batch width after tokenization and expansion of image tokens."""

    target: int | None = None

    def _inputs(self, conversations):
        inputs = super()._inputs(conversations)
        self.natural = inputs["input_ids"].shape[1]
        if self.target is not None:
            extra = self.target - self.natural
            if extra <= 0:
                raise ValueError("Expected a wider mixed batch.")
            for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
                value = self.tokenizer.pad_token_id if key == "input_ids" else 0
                inputs[key] = self.torch.nn.functional.pad(inputs[key], (extra, 0), value=value)
        return inputs

    def score(self, group, width=None):
        """Return the width before extra padding and log p[pair, letter order, answer]."""
        self.target = width
        conversations = [c for row in group for c in row["conversations"]]
        if len(conversations) != 2 * PAIRS:
            raise ValueError("Keep both letter orders of all 12 questions together.")
        values = self.answer_logits(conversations, ["A", "B"], batch=2 * PAIRS)
        if values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError("Expected finite float32 log probabilities.")
        return self.natural, values.reshape(PAIRS, 2, 2)


def baseline(rows, score):
    """Keep the original order and all batch mates. Save only English targets."""
    widths, scores = [], []
    for start in range(0, len(rows), PAIRS):
        group = rows[start : start + PAIRS]
        slots = [j for j, row in enumerate(group) if row["language"] == "en"]
        if slots:
            width, values = score(group)
            widths.extend([width] * len(slots))
            scores.extend(values[slots])
    return np.array(widths), np.stack(scores)


def widen(english, mixed_batch, english_batch, score):
    """Keep English companions and slots fixed. Change just the width and its masks."""
    target, mixed = mixed_batch
    natural, first = english_batch
    if np.any(target <= natural):
        raise ValueError("Each mixed batch should be wider than its English counterpart.")
    control, padded = np.empty_like(first), np.empty_like(first)
    for batch, start in enumerate(range(0, len(english), PAIRS)):
        block = slice(start, start + PAIRS)
        group = english[block]
        # Two neighbours can come from different mixed batches. Widen all 24 prompts
        # together, but count a pair only at its own mixed width. Alternate call order.
        calls = [None, *np.unique(target[block]).tolist()]
        for width in calls if batch % 2 == 0 else reversed(calls):
            actual, values = score(group, width)
            if actual != natural[start]:
                raise ValueError("The English batch changed on replay.")
            if width is None:
                control[block] = values
            else:
                slots = target[block] == width
                padded[block][slots] = values[slots]
    return {
        "first": first,
        "mixed": mixed,
        "control": control,
        "padded": padded,
        "extra": target - natural,
    }


def replay(panel, score):
    """Rebuild both baselines before the intervention. Selection depends only on the inputs."""
    english = {r: study.pick(rows, language="en") for r, rows in panel.items()}
    mixed = {r: baseline(rows, score) for r, rows in panel.items()}
    first = {r: baseline(rows, score) for r, rows in english.items()}
    for r, rows in english.items():
        yield r, widen(rows, mixed[r], first[r], score)


def margins(values):
    """Keep the donor's float32 arithmetic. Changing precision can break a tie."""
    order = np.tile([True, False], (len(values), 1))
    return study.letter_free_margin(values[:, :, 0], values[:, :, 1], order)


def summary(first, mixed, control, padded, extra):
    """Compare four log probabilities, one letter-free margin and one decision per pair."""

    def changes(a, b):
        left, right = margins(a), margins(b)
        return {
            "logp": int((a != b).any(axis=(1, 2)).sum()),
            "margin": int((left != right).sum()),
            "decision": int(((left > 0) != (right > 0)).sum()),
            "largest": float(np.abs(a.astype(float) - b).max()),
        }

    start, end, before, after = map(margins, (first, mixed, control, padded))
    original = (start > 0) != (end > 0)
    switched = (before > 0) != (after > 0)
    same_direction = (start > 0) == (before > 0)
    return {
        "pairs": len(first),
        "extra": (int(extra.min()), int(extra.max())),
        "padded_batches": sum(len(np.unique(row)) for row in extra.reshape(-1, PAIRS)),
        "English vs mixed": changes(first, mixed),
        "English vs repeat": changes(first, control),
        "repeat vs padded": changes(control, padded),
        "padded vs mixed": changes(padded, mixed),
        "drift_batches": int((first != control).reshape(-1, PAIRS * 4).any(axis=1).sum()),
        "reproduced": int((original & switched & same_direction).sum()),
        "new": int((~original & switched).sum()),
        "ties": int((original & ((start == 0) | (end == 0))).sum()),
    }


def show(name, result):
    stats = summary(**result)
    low, high = stats["extra"]
    print(f"\n{name}  ·  {stats['pairs']:,} pairs  ·  {low}–{high} extra masked tokens")
    batches = stats["pairs"] // PAIRS
    print(
        f"Replay of {batches} original English batches and {stats['padded_batches']} padded batches"
    )
    print("Pairs that changed              log p    margin    answer    largest |Δ log p|")
    for label, item in stats.items():
        if isinstance(item, dict):
            print(
                f"{label:23} {item['logp']:13,} {item['margin']:9,} "
                f"{item['decision']:9,} {item['largest']:19.8g}"
            )
    print(
        f"{stats['drift_batches']} of {batches} English batches changed on repeat at the same width.\n"
        f"{stats['ties']} original switches involved a tie. "
        f"Padding reproduced {stats['reproduced']} switches and added {stats['new']}.",
        flush=True,
    )
    if stats["drift_batches"]:
        print("Check repeatability before attributing changes to padding.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--gpu", action="store_true", help="load Qwen3-VL-2B and run the comparison"
    )
    args = parser.parse_args(argv)
    worlds = study.scenes(24)
    panel = {r: study.trials(worlds, r, languages=("en", "cs", "ja")) for r in RECORDS}
    pairs = sum(len(study.pick(rows, language="en")) for rows in panel.values())
    print(
        f"{len(worlds)} scenes, {len(panel)} records, {pairs:,} English pairs in {pairs // PAIRS} batches."
    )
    if not args.gpu:
        print("No model loaded. Add --gpu to measure the effect of masked left padding.")
        return

    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Use a CUDA GPU with BF16 support.")
    model = PaddingDonor()
    if model.model.dtype != torch.bfloat16 or model.model.config._attn_implementation != "sdpa":
        raise SystemExit("This comparison uses BF16 weights and SDPA attention.")
    if [model.tokenizer.encode(x, add_special_tokens=False) for x in "AB"] != [[32], [33]]:
        raise SystemExit("The A and B tokens changed.")
    print("Scoring mixed and English batches, then replaying the English batches.", flush=True)
    results = []
    for name, result in replay(panel, model.score):
        show(name, result)
        results.append(result)
    show("All five records", {k: np.concatenate([r[k] for r in results]) for k in results[0]})


if __name__ == "__main__":
    main()
