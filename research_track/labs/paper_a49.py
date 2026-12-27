"""Which unit changes the prediction of a line break? A CPU study on cached Pythia-70M."""

from __future__ import annotations

import argparse
import json
import random
import unicodedata
from collections.abc import Callable
from itertools import product
from typing import Any

import torch as t
from torch import Tensor

MODEL = "EleutherAI/pythia-70m"
REVISION = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
WIDTHS = (40, 60)
SEEDS = {
    "train": 4901,
    "dev": 4902,
    "test": 4903,
    "shuffle": 4904,
    "noise": 4905,
    "bootstrap": 4906,
}
FACTORS = ("characters", "tokens", "cells")
CORNERS = tuple(product(range(2), repeat=3))
NAMES = [
    "Alice",
    "Harry",
    "Peter",
    "Linda",
    "Grace",
    "Sarah",
    "David",
    "James",
    "Brian",
    "Helen",
    "Susan",
    "Frank",
]
PHRASES = (
    "found red ink",
    "likes the sun",
    "packs the box",
    "wants the key",
    "sells old art",
    "reads a story",
    "sees blue sky",
    "needs a break",
)
WORDS = ["a", "is", "old", "blue", "river", "garden", "morning", "daylight"]
ALL_WORDS = WORDS + [
    "I",
    "it",
    "go",
    "in",
    "run",
    "sun",
    "dry",
    "walk",
    "wind",
    "room",
    "water",
    "house",
    "flower",
    "summer",
    "evening",
    "mountain",
]
# Each of the 9 slots changes only one count. Slashes keep token boundaries intact.
SLOTS = (
    (("ข", "ฉ", "ผ"), ("ดี", "มี", "สี")),
    (("ก", "ง", "จ"), ("ป", "พ", "ธ")),
    (("ฝ", "ศ", "ฟ"), ("木", "山", "雨")),
)


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)


def measure(line: str, tokenizer: Any) -> tuple[int, int, int]:
    """NFC code points, checkpoint tokens, and cells on our specified grid."""
    if "\n" in line or unicodedata.normalize("NFC", line) != line:
        raise ValueError("Expected one NFC line")
    cells = sum(
        0
        if unicodedata.category(c) == "Mn"
        else 2
        if unicodedata.east_asian_width(c) in "WF"
        else 1
        for c in line
    )
    return len(line), len(tokenizer.encode(line, add_special_tokens=False)), cells


def prefix(rng: random.Random) -> tuple[str, str]:
    """Identical words. Greedy wrapping gives six 39-character lines or four of 59."""
    phrases = [f"{rng.choice(NAMES)} {rng.choice(PHRASES)}" for _ in range(12)]

    def wrap(n: int) -> str:
        return "\n".join(" ".join(phrases[i : i + n]) for i in range(0, 12, n)) + "\n"

    return wrap(2), wrap(3)


def english(rng: random.Random, length: int) -> str:
    """A fixed last token after a random list of words of exactly the requested length."""
    budget = length - len(" and")
    words = []
    while budget > 0:
        choices = [word for word in ALL_WORDS if len(word) == budget or len(word) <= budget - 2]
        word = rng.choice(choices)
        words.append(word)
        budget -= len(word) + 1
    return " ".join(words) + " and"


def cube(rng: random.Random) -> list[str]:
    """Sample one family in lexicographic order (C, T, W), with W varying fastest."""
    name = rng.choice(NAMES)
    pairs = [
        (axis, lo, hi)
        for axis, (a, b) in enumerate(SLOTS)
        for lo, hi in zip(rng.sample(a, 3), rng.sample(b, 3), strict=True)
    ]
    rng.shuffle(pairs)
    lines = []
    for bits in CORNERS:
        tag = "/".join(hi if bits[axis] else lo for axis, lo, hi in pairs)
        lines.append(f"{name} checked: {tag} and")
    return lines


def ascii_pair(rng: random.Random) -> list[str]:
    name = rng.choice(NAMES)
    short = rng.choice(("red", "tan", "big", "old"))
    long = rng.choice(("yellow", "orange", "purple", "silver"))
    return [f"{name} wrote on the {color} case file and" for color in (short, long)]


def design(tokenizer: Any) -> dict[str, list[str]]:
    """Construct and check all prompts without consulting the language model."""
    splits = {}
    seen = set()
    for split, n in (("train", 16), ("dev", 8), ("test", 32)):
        rng = random.Random(SEEDS[split])
        prompts = []
        for _ in range(n):
            pair = prefix(rng)
            key = pair[0].replace("\n", " ")
            if key in seen or pair[1].replace("\n", " ") != key:
                raise ValueError("Repeated or inconsistent prefix")
            seen.add(key)
            if split == "test":
                lines = cube(rng) + ascii_pair(rng)
                counts = t.tensor([measure(line, tokenizer) for line in lines])
                if not t.equal(counts[:8] - counts[0], 3 * t.tensor(CORNERS)):
                    raise ValueError("Unmatched cube")
                if not t.equal(counts[9] - counts[8], t.tensor([3, 0, 3])):
                    raise ValueError("Unmatched ASCII pair")
            else:
                lines = [english(rng, length) for length in range(12, 40, 3)]
            for p, k in zip(pair, WIDTHS, strict=True):
                if any(len(line) != k - 1 for line in p.splitlines()):
                    raise ValueError("Unexpected prefix length")
                prompts.extend(p + line for line in lines)
        splits[split] = prompts
    return splits


def contrasts(values: Tensor) -> Tensor:
    """Within each family return high minus low, averaged over both other axes."""
    if values.ndim == 0 or values.shape[-1] != 8:
        raise ValueError("Expected eight cells on the last axis")
    signs = 2 * values.new_tensor(CORNERS) - 1
    return (values @ signs) / 4


def project(delta: Tensor, basis: Tensor) -> Tensor:
    """Keep only the component in the span of the orthonormal columns."""
    return (delta @ basis) @ basis.T


def check(contrast: Callable, projection: Callable) -> None:
    """Check your method against small examples whose answers you can calculate."""
    values = t.tensor([[0.0, 3, 2, 5, 1, 4, 3, 6], [0.0, 0, 0, 0, 0, 0, 0, 4]])
    expected = t.tensor([[1.0, 2, 3], [1.0, 1, 1]])
    t.testing.assert_close(contrast(values), expected)
    t.testing.assert_close(contrast(values + 7), expected)
    # Both real calls are batched. The reader runs in float64, the model in float32.
    for dtype in (t.float32, t.float64):
        batch = values[:, None].to(dtype)
        try:
            actual = contrast(batch)
        except RuntimeError as exc:
            raise AssertionError(
                f"contrasts needs to handle [2, 1, 8] with {dtype}. "
                "Create any sign matrix in the input dtype."
            ) from exc
        t.testing.assert_close(actual, expected[:, None].to(dtype))

    basis = t.tensor([[0.6, 0.0], [0.8, 0.0], [0.0, 1.0]])
    delta = t.tensor([[5.0, 0.0, 1.0], [4.0, -3.0, 0.0]])
    projected = t.tensor([[1.8, 2.4, 1.0], [0.0, 0.0, 0.0]])
    t.testing.assert_close(projection(delta, basis), projected)
    try:
        actual = projection(delta[:, None], basis)
    except RuntimeError as exc:
        raise AssertionError(
            "project needs to preserve batch axes. Try @ on [2, 1, 3] and [3, 2]."
        ) from exc
    t.testing.assert_close(actual, projected[:, None])


def fit_readers(states: Tensor, counts: Tensor) -> tuple[Callable, Tensor, float]:
    """Two ridge fits in one solve. PCA sees only the ten TRAIN count centroids."""
    x = states.double()
    center = x.mean(0)
    x = x - center
    y = counts.double()
    perm = t.randperm(len(y), generator=t.Generator().manual_seed(SEEDS["shuffle"]))
    labels = t.stack((y, y[perm]), dim=1)
    gram = x.T @ x
    penalty = 0.1 * gram.diag().mean()
    weights = t.linalg.solve(
        gram + penalty * t.eye(x.shape[1], dtype=x.dtype), x.T @ (labels - y.mean())
    )
    means = t.stack([x[y == c].mean(0) for c in y.unique()])
    _, s, vh = t.linalg.svd(means - means.mean(0), full_matrices=False)
    return (
        lambda h: (h.double() - center) @ weights + y.mean(),
        vh[:6].T.float(),
        float(s[:6].square().sum() / s.square().sum()),
    )


@t.inference_mode()
def observe(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    edits: Tensor | None = None,
    batch: int = 12,
) -> tuple[Tensor, Tensor]:
    """Tap the last real token just before block 2. Right padding cannot enter its past."""
    if not prompts or batch <= 0 or (edits is not None and edits.shape != (len(prompts), 512)):
        raise ValueError(
            "Provide prompts, a positive batch size and one 512-vector per edited prompt"
        )
    states, logps = [], []
    (newline,) = tokenizer.encode("\n", add_special_tokens=False)
    for start in range(0, len(prompts), batch):
        # Keep kernel shapes identical for the unedited and patched calls. Real rows see
        # only their own past. Discard filler rows from both the captured and scored batches.
        chunk = prompts[start : start + batch]
        n = len(chunk)
        packed = tokenizer(
            chunk + [chunk[-1]] * (batch - n),
            add_special_tokens=False,
            padding="max_length",
            max_length=96,
            truncation=False,
            return_tensors="pt",
        )
        rows = t.arange(n)
        ends = packed.attention_mask.sum(1) - 1

        def hook(_module, args, rows=rows, ends=ends[:n], start=start):
            h, *rest = args
            states.append(h[rows, ends].clone())
            if edits is not None:
                h = h.clone()
                h[rows, ends] += edits[start : start + len(rows)]
            return (h, *rest)

        with model.gpt_neox.layers[2].register_forward_pre_hook(hook):
            final = model.gpt_neox(packed.input_ids, use_cache=False).last_hidden_state
        logits = model.lm_head(final[t.arange(batch), ends])[:n]
        logps.append(logits.log_softmax(-1)[:, newline])
    if len(states) != len(logps):
        raise RuntimeError("Expected one block-2 hook call per batch")
    return t.cat(states), t.cat(logps)


def interval(x: Tensor) -> list[float]:
    """Mean and descriptive 95% percentile interval over whole independent prefix families."""
    gen = t.Generator().manual_seed(SEEDS["bootstrap"])
    ids = t.randint(len(x), (4000, len(x)), generator=gen)
    lo, hi = x.double()[ids].mean(1).quantile(t.tensor([0.025, 0.975], dtype=t.float64))
    return [float(x.double().mean()), float(lo), float(hi)]


def experiment(contrast: Callable = contrasts, projection: Callable = project) -> dict:
    """Recompute all rows, with no parameter selection on DEV or TEST."""
    check(contrast, projection)
    from transformers import AutoModelForCausalLM

    tokenizer = load_tokenizer()
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    data = design(tokenizer)
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL,
            revision=REVISION,
            local_files_only=True,
            dtype=t.float32,
            attn_implementation="sdpa",
        )
        .eval()
        .requires_grad_(False)
    )
    train, _ = observe(model, tokenizer, data["train"])
    dev, _ = observe(model, tokenizer, data["dev"])

    def counts(split):
        return t.tensor([measure(p.splitlines()[-1], tokenizer)[:2] for p in data[split]]).double()

    y, tokens = counts("train").T
    target, token_dev = counts("dev").T
    read, basis, fraction = fit_readers(train, y)
    slope = ((tokens - tokens.mean()) @ (y - y.mean())) / (tokens - tokens.mean()).square().sum()
    token_fit = y.mean() + slope * (token_dev - tokens.mean())
    dev_preds = t.column_stack((read(dev), token_fit))
    result = {"centroid_fraction": fraction, "dev": {}, "main": {}, "corner": {}}
    for key, pred in zip(("reader", "shuffle", "tokens_only"), dev_preds.T, strict=True):
        err = pred - target
        means = err.abs().reshape(8, -1).mean(1)
        r2 = 1 - err.square().reshape(8, -1).mean(1) / target.var(correction=0)
        result["dev"][key] = {"mae": interval(means), "r2": interval(r2)}

    hidden, lp = observe(model, tokenizer, data["test"])
    cube_lp = lp.reshape(32, 2, 10)
    reader = read(hidden)[:, 0].reshape(32, 2, 10)
    effects = {}
    for key, values in (("read", reader), ("logp", cube_lp)):
        effects[key] = t.cat(
            (contrast(values[..., :8]), values[..., 9:10] - values[..., 8:9]), dim=-1
        )
    names = (*FACTORS, "ASCII")
    for j, name in enumerate(names):
        near, far = effects["logp"][:, :, j].T
        result["main"][name] = {
            "reader_near": interval(effects["read"][:, 0, j]),
            "near": interval(near),
            "far": interval(far),
            "near_minus_far": interval(near - far),
        }

    # Change one factor at the all-low corner under width 40. Same low context for every edit.
    low = t.tensor([0, 0, 0, 8])
    high = t.tensor([4, 2, 1, 9])
    h = hidden.reshape(32, 2, 10, -1)[:, 0]
    change = projection(h[:, high] - h[:, low], basis)
    gen = t.Generator().manual_seed(SEEDS["noise"])
    random_edit = t.nn.functional.normalize(t.randn(change.shape, generator=gen), dim=-1)
    random_edit *= change.norm(dim=-1, keepdim=True)
    inputs = [data["test"][i * 20 + j] for i in range(32) for j in low.tolist()]
    base = cube_lp[:, 0, low]
    direct = cube_lp[:, 0, high] - base
    edits = t.stack((t.zeros_like(change), change, random_edit))
    _, outputs = observe(model, tokenizer, inputs * 3, edits.flatten(0, 2))
    zero, patched, random_effect = outputs.reshape(3, 32, 4) - base
    result["max_noop"] = float(zero.abs().max())
    for j, name in enumerate(names):
        result["corner"][name] = {
            "direct": interval(direct[:, j]),
            "patch": interval(patched[:, j]),
            "random": interval(random_effect[:, j]),
            "patch_minus_random": interval((patched - random_effect)[:, j]),
        }
    result["test_rows"] = {
        "reader": reader.tolist(),
        "logp": cube_lp.tolist(),
        "delta_patch": patched.tolist(),
        "delta_random": random_effect.tolist(),
    }
    result["example"] = [
        {
            "line": p.splitlines()[-1],
            "counts": measure(p.splitlines()[-1], tokenizer),
            "reader": float(reader[0, 0, j]),
            "logp40": float(cube_lp[0, 0, j]),
            "logp60": float(cube_lp[0, 1, j]),
        }
        for j, p in enumerate(data["test"][:10])
    ]
    json.dumps(result, allow_nan=False)
    if result["max_noop"] > 0.0001:
        raise ValueError(f"No-op mismatch: {result['max_noop']}")
    return result


def summary(result: dict) -> str:
    lines = ["DEV          MAE    R²"]
    for key, row in result["dev"].items():
        lines.append(f"{key:11s} {row['mae'][0]:5.2f} {row['r2'][0]:5.2f}")
    lines.append(f"TRAIN count means: six PCs explain {100 * result['centroid_fraction']:.1f}%")
    lines.append("TEST         read  Δlogp40  Δlogp60   Δ40−Δ60 [95% interval]")
    for name, row in result["main"].items():
        d, lo, hi = row["near_minus_far"]
        lines.append(
            f"{name:10s} {row['reader_near'][0]:+6.2f} {row['near'][0]:+8.3f} "
            f"{row['far'][0]:+8.3f} {d:+8.3f} [{lo:+.3f}, {hi:+.3f}]"
        )
    lines.append("40, others low      text    patch   random   patch−random [95% interval]")
    for name, row in result["corner"].items():
        d, lo, hi = row["patch_minus_random"]
        lines.append(
            f"{name:16s} {row['direct'][0]:+8.3f} {row['patch'][0]:+8.3f} "
            f"{row['random'][0]:+8.3f} {d:+8.3f} [{lo:+.3f}, {hi:+.3f}]"
        )
    lines.append(f"Maximum change after a zero edit: {result['max_noop']:.6g} nats")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print details for every comparison")
    parser.add_argument(
        "--design",
        action="store_true",
        help="show the first family without model outputs",
    )
    args = parser.parse_args()
    t.set_num_threads(1)
    if args.design:
        tokenizer = load_tokenizer()
        for p in design(tokenizer)["test"][:10]:
            line = p.splitlines()[-1]
            print(measure(line, tokenizer), line)
        return
    result = experiment()
    print(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        if args.json
        else summary(result)
    )


if __name__ == "__main__":
    main()
