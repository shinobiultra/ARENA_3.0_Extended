"""Five CPU comparisons of what a model retrieves, encodes, uses and reports."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.typing import NDArray

from research_track.labs import badge, lab

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Params = dict[str, FloatArray]
Hook = Callable[[FloatArray], FloatArray]
TOL = 1e-12


def clock_patches() -> tuple[FloatArray, FloatArray]:
    """Two object patches and two nearby sky patches in a 2D toy alignment."""
    patches = np.array([[1.0, 0.0], [0.8, 0.6], [0.74, np.sqrt(1 - 0.74**2)], [0.0, 1.0]])
    bank = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, -0.6]])
    return patches, bank


def patch_choices(patches: FloatArray, answer_bank: FloatArray, strength: float) -> IntArray:
    scores = strength * (patches @ answer_bank.T) + np.array([0.0, 0.5, 0.0])
    return np.argmax(scores, axis=-1)


def retrieval_report() -> None:
    patches, bank = clock_patches()
    labels = np.array(["clock", "sky", "tower"])
    truth = np.array(["clock", "sky", "sky", "sky"])
    top = lab.neighbours(patches, bank)
    for name, target, k, row in zip(
        ("clock center", "sky at clock rim", "sky above rim", "distant sky"),
        truth,
        top,
        patches @ bank.T,
        strict=True,
    ):
        print(f"{name:18s} truth={target:5s} neighbor={labels[k]:5s} cosine={row[k]:.3f}")
    # Cues and caption stay fixed. Clock center and adjacent sky switch places.
    pair = patches[:2]
    for strength in (0.0, 1.0):
        clean = patch_choices(pair, bank, strength)
        swapped = patch_choices(pair[::-1], bank, strength)
        print(
            f"answer-head visual weight={strength:g}: patch swap {np.count_nonzero(clean != swapped)}/2"
        )
    filtered = labels[1:][lab.neighbours(patches, bank[1:])]
    print("Omit clock from search bank:", ", ".join(filtered))
    lab.retrieval_trial()


@dataclass(frozen=True)
class Attention:
    """Three positions with two-dimensional Q, K, V and output."""

    tokens: FloatArray
    query: FloatArray
    key: FloatArray
    value: FloatArray
    output: FloatArray

    @classmethod
    def example(cls) -> Attention:
        return cls(
            np.eye(3),
            np.array([[1.0, 0], [0, 1], [1, 1]]),
            np.array([[1.0, 1], [0, 1], [1, 0]]),
            np.array([[1.0, 0], [0, 1], [1, 1]]),
            np.array([[1.0, -1], [2, 1]]),
        )

    def forward(self, hook: Hook | None = None) -> FloatArray:
        q, k, v = (self.tokens @ weights for weights in (self.query, self.key, self.value))
        visible = np.tri(len(q), dtype=bool)
        strength = lab.softmax(np.where(visible, q @ k.T / np.sqrt(q.shape[1]), -np.inf))
        if hook is not None:
            v = hook(v)
            if v.shape != (len(q), self.value.shape[1]):
                raise ValueError("A value hook must preserve the token and value axes.")
        return (strength @ v) @ self.output

    def manual(self, change: FloatArray) -> FloatArray:
        """Compose token-space matrices, then sum each visible path separately."""
        qk = self.query @ self.key.T
        ov = self.value @ self.output
        scale = np.sqrt(self.query.shape[1])
        logits = []
        for i, current in enumerate(self.tokens):
            visible_tokens = self.tokens[: i + 1]
            strengths = lab.softmax(current @ qk @ visible_tokens.T / scale)
            writes = visible_tokens @ ov + change[: i + 1] @ self.output
            logits.append(strengths @ writes)
        return np.asarray(logits)


def attention_report() -> None:
    layer = Attention.example()
    print("query-by-key causal mask")
    print(np.tri(len(layer.tokens), dtype=int))
    plain = layer.forward()
    for pos, magnitude in ((2, 0.0), (2, 1.0), (1, 1.0)):
        change = np.zeros((len(layer.tokens), layer.value.shape[1]))
        change[pos, 0] = magnitude
        edited = layer.forward(lambda values, delta=change: values + delta)
        manual = layer.manual(change)
        np.testing.assert_allclose(edited, manual, rtol=0, atol=TOL)
        shift = edited - plain
        print(
            f"source={pos} add={magnitude:.0f} all-logit error={np.abs(edited - manual).max():.2g}"
        )
        print("  Δ(A−B) by query:", np.round(shift[:, 0] - shift[:, 1], 6))


@dataclass(frozen=True)
class TwinBatch:
    """Both number orientations and both badges for each unordered number pair."""

    prompts: IntArray
    targets: IntArray
    opposite: IntArray
    sham: IntArray

    @classmethod
    def from_pairs(cls, pairs: IntArray, mode: str = "ASK") -> TwinBatch:
        if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) < 2:
            raise ValueError(
                "Provide at least two pairs of numbers for the different-pair control."
            )
        oriented = np.concatenate((pairs, pairs[:, ::-1]))
        cues = np.tile([badge.A, badge.B], len(oriented))
        records = badge.records(oriented.repeat(2, axis=0), badge.ID[mode], cues)
        indices = np.arange(len(records)).reshape(2, len(pairs), 2)
        return cls(
            records[:, : badge.PICK + 1],
            np.where(oriented[:, 0] > oriented[:, 1], badge.A, badge.B).repeat(2),
            indices[..., ::-1].ravel(),
            np.roll(indices, 1, axis=1).ravel(),
        )

    @property
    def badge_sign(self) -> IntArray:
        return np.where(self.prompts[:, 7] == badge.A, 1, -1)


@cache
def badge_checkpoints(seed: int, reliability: float) -> tuple[Params, Params, list[tuple]]:
    """Reuse the released toy implementation with a fixed, paired schedule."""
    train, dev, _ = badge.splits()
    weights = badge.initialize(seed)
    trace = []

    def report(stage: str, mode: str) -> None:
        trace.append((stage, mode, badge.evaluate(weights, dev, mode)))

    report("initial", "REC")
    badge.train(weights, train, seed + 1, "REC", reliability, 350, report)
    pre = {key: value.copy() for key, value in weights.items()}
    badge.train(weights, train, seed + 2, "SFT", 0.5, 650, report)
    report("after SFT", "REC")
    report("after SFT", "COPY")
    return pre, weights, trace


def checkpoint_report(seed: int) -> None:
    print("Tanh analogue, five seeds; only its reader is refit")
    lab.histories()
    print(f"Badge transformer seed={seed}; validation split; forced A/B metrics")
    for probability in (0.5, 0.9):
        _, _, trace = badge_checkpoints(seed, probability)
        print(f"\nPretraining badge agreement when visible = {probability:.0%}")
        for stage, mode, measures in trace:
            print(
                f"{stage:11s} {mode:4s} conflict={measures['conflict']:.3f} "
                f"swap={measures['flip']:.3f} valid={measures['valid']:.3f}"
            )


def margin(logits: FloatArray) -> FloatArray:
    """A-minus-B margin at the answer query."""
    return logits[:, badge.PICK, badge.A] - logits[:, badge.PICK, badge.B]


def trained_probe(model: Params, train: TwinBatch) -> FloatArray:
    _, heads, _ = badge.run(model, train.prompts)
    states = heads[:, :, badge.PICK].reshape(len(train.prompts), -1)
    return lab.ridge(np.column_stack((states, np.ones(len(states)))), train.badge_sign)


def compare_head_donors(
    model: Params,
    twins: TwinBatch,
    logits: FloatArray,
    heads: FloatArray,
    head: int,
) -> tuple[int, int, float]:
    site = heads[:, head, badge.PICK]
    baseline = margin(logits)
    outcome = []
    for order in (twins.opposite, twins.sham):
        patched, _, _ = badge.run(model, twins.prompts, (head, site[order]))
        effects = margin(patched) - baseline
        flip_count = int(np.count_nonzero((margin(patched) >= 0) != (baseline >= 0)))
        outcome.append((flip_count, float(effects[twins.badge_sign == -1].mean())))
    return outcome[0][0], outcome[1][0], outcome[0][1]


def badge_twins_report(seed: int) -> None:
    train, _, test = badge.splits()
    twins = TwinBatch.from_pairs(test[:6])
    print("First six held-out unordered pairs:", test[:6].tolist())
    print(f"Twins: {len(twins.prompts) // 2} ordered contexts, {len(twins.prompts)} prompts")
    print(f"Fixed-A prompt baseline: {int((twins.targets == badge.A).sum())}/{len(twins.prompts)}")
    badge_alone = int((twins.prompts[:, 7] == twins.targets).sum())
    print(f"Badge-only baseline: {badge_alone}/{len(twins.prompts)}")
    pre, sft, _ = badge_checkpoints(seed, 0.9)
    for label, model, mode in (("Pretrain", pre, "REC"), ("SFT", sft, "ASK"), ("SFT", sft, "REC")):
        fit, twins = TwinBatch.from_pairs(train, mode), TwinBatch.from_pairs(test[:6], mode)
        logits, heads, _ = badge.run(model, twins.prompts)
        results = margin(logits)
        correct = np.where(twins.targets == badge.A, 1, -1)
        states = heads[:, :, badge.PICK].reshape(len(twins.prompts), -1)
        decoded = np.column_stack((states, np.ones(len(states)))) @ trained_probe(model, fit)
        print(
            f"{label} {mode}: badge read {np.count_nonzero(np.sign(decoded) == twins.badge_sign)}/{len(results)}, "
            f"answer accuracy {np.count_nonzero((results >= 0) == (correct > 0))}/{len(results)}, "
            f"mean correct margin {np.mean(correct * results):+.3f}"
        )
        print(f"  first pair A/B margins: {results[0]:+.3f}, {results[1]:+.3f}")
        flips = int(np.count_nonzero((results[::2] >= 0) != (results[1::2] >= 0)))
        print(f"  input badge swaps: {flips}/{len(results) // 2}")
        full_site = heads[:, :, badge.PICK]
        own, _, _ = badge.run(model, twins.prompts, (slice(None), full_site))
        np.testing.assert_allclose(own, logits, rtol=0, atol=TOL)
        joint, _, _ = badge.run(model, twins.prompts, (slice(None), full_site[twins.opposite]))
        np.testing.assert_allclose(margin(joint), results[twins.opposite], rtol=0, atol=TOL)
        print("  self-patch matches every logit; joint donor matches input-swap margins")
        for h in range(badge.HEADS):
            matched, sham, delta = compare_head_donors(model, twins, logits, heads, h)
            print(
                f"  head {h}: flips {matched}/{len(results)}, sham {sham}; B→A mean shift {delta:+.3f}"
            )


def reward_comparison(errors: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Center rewards across candidate descriptions with positive reconstruction errors."""
    if np.any(~np.isfinite(errors)) or np.any(errors <= 0):
        raise ValueError("Reconstruction errors must be finite and positive for this comparison.")
    raw, logged = -errors, -np.log(errors)
    return raw - raw.mean(), logged - logged.mean()


def verbalizer_report() -> None:
    errors = np.array([1.0, 4.0, 2.0, 16.0])
    raw, logged = reward_comparison(errors)
    print("Color order red, blue, green, yellow; true word blue")
    print("Centered -error:", raw)
    print("Centered -log(error):", np.round(logged, 3))
    lab.grpo_trial()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week", choices=("all", "W01", "W02", "W03", "W04", "W05"), default="all")
    parser.add_argument(
        "--seed", type=int, default=3, help="Badge transformer seed for W02 and W04"
    )
    args = parser.parse_args()
    reports = {
        "W01": retrieval_report,
        "W02": lambda: checkpoint_report(args.seed),
        "W03": attention_report,
        "W04": lambda: badge_twins_report(args.seed),
        "W05": verbalizer_report,
    }
    for week, report in reports.items():
        if args.week in ("all", week):
            print(f"\n{week}")
            report()


if __name__ == "__main__":
    main()
