"""One offline Pythia trajectory. Replay uses just the saved logits and NumPy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_TOKEN_PATH=os.devnull,
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)

import numpy as np

if TYPE_CHECKING or __package__:
    from .fetch_x3 import CHECKPOINTS, FILES, REPO, stage
else:
    from fetch_x3 import CHECKPOINTS, FILES, REPO, stage

STEPS = tuple(CHECKPOINTS)
N, BATCH, SEED, DRAWS = 128, 32, 32002, 10_000
PANEL_SHA = "9728f08f30783040fd1fba55f34b677c4d2992634e5385d5efdfb127388035e9"
# Each entry represents one word with exactly one leading space.
# fmt: off
LEXICON = {
    "apple": 19126, "arrow": 14150, "baby": 6858, "ball": 4023, "bank": 4310, "beach": 11600,
    "bear": 8800, "bed": 3722, "bell": 17487, "bird": 12621, "boat": 9735, "book": 1984,
    "box": 3817, "bread": 10238, "cake": 15221, "car": 1113, "cat": 5798, "chair": 6951,
    "cheese": 12173, "city": 2846, "clock": 8886, "cloud": 9005, "coffee": 8574, "cup": 5500,
    "desk": 8597, "dog": 4370, "door": 3369, "egg": 7238, "field": 1673, "fire": 3289,
    "fish": 6773, "flower": 17514, "food": 2739, "forest": 9741, "fox": 30013, "glass": 5253,
    "grass": 10583, "hand": 1133, "hat": 7856, "horse": 8815, "house": 2419, "king": 6963,
    "lake": 14593, "leaf": 10617, "light": 1708, "lion": 27405, "milk": 8463, "moon": 12334,
    "mountain": 11129, "paper": 2929, "park": 5603, "pen": 4331, "phone": 4481, "picture": 5406,
    "plane": 6415, "plant": 4444, "queen": 19538, "rain": 9313, "river": 8281, "rock": 5561,
    "room": 2316, "sea": 6150, "ship": 6215, "shoe": 22756, "sky": 8467, "snow": 8762,
    "song": 4498, "star": 4177, "stone": 8805, "street": 6406, "sun": 5101, "table": 2829,
    "tea": 10331, "tiger": 39121, "town": 3874, "train": 6194, "tree": 5202, "truck": 9988,
    "water": 1824, "wind": 5448, "window": 3497, "wood": 5534, "world": 1533,
}
# fmt: on
WORD = {value: word for word, value in LEXICON.items()}


def quartet(prefix: list[int]) -> list[list[int]]:
    """Construct A0, A1, E0, E1. Candidate tokens stay at positions 3 and 11."""
    if len(prefix) != 16 or len(set(prefix)) != 16:
        raise ValueError("Expected 16 distinct tokens")
    swapped = prefix.copy()
    swapped[2], swapped[10] = prefix[10], prefix[2]
    return [context + [query] for query in (prefix[2], prefix[6]) for context in (prefix, swapped)]


def digest(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def panel() -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(SEED))
    prompts = [quartet(rng.choice(list(WORD), size=16, replace=False).tolist()) for _ in range(N)]
    if len(WORD) != 83 or digest(prompts) != PANEL_SHA:
        raise ValueError("Prompt panel differs from the predeclared IDs")
    return np.array(prompts, dtype=np.int64)


def render(tokens) -> str:
    return "".join(" " + WORD[t] for t in tokens)


def check_tokens(prompts: np.ndarray, tokenizer) -> None:
    for ids in prompts.reshape(-1, 17):
        actual = tokenizer.encode(render(ids), add_special_tokens=False).ids
        if actual != ids.tolist():
            raise ValueError("The fixed tokenizer did not reproduce the 17 expected IDs")


def score_quartets(logits: np.ndarray) -> np.ndarray:
    """[..., quartet row, candidate B or D] -> [..., S(A), S(E), I] in nats."""
    z = np.asarray(logits, dtype=np.float64)
    if not z.size or z.shape[-2:] != (4, 2) or not np.isfinite(z).all():
        raise ValueError("Expected finite B and D logits for each complete quartet")
    with np.errstate(over="raise", invalid="raise"):
        margin = z[..., 0] - z[..., 1]
        a = (margin[..., 0] - margin[..., 1]) / 2
        e = (margin[..., 2] - margin[..., 3]) / 2
        return np.stack((a, e, a - e), axis=-1)


def paired_summary(scores: np.ndarray) -> np.ndarray:
    """[3 steps, n quartets, 3 scores] -> [3 steps + change, 3 scores, mean/lower/upper]."""
    x = np.asarray(scores, dtype=np.float64)
    if (
        x.ndim != 3
        or x.shape[0] != 3
        or x.shape[2] != 3
        or x.shape[1] < 2
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected complete, paired scores at three steps")
    rng = np.random.Generator(np.random.PCG64(SEED + 1))
    by_quartet = np.concatenate((x, x[2:3] - x[0:1]), axis=0).transpose(1, 0, 2)
    draws = np.empty((DRAWS, 4, 3))
    for chunk in np.array_split(draws, 40):
        ids = rng.integers(len(by_quartet), size=(len(chunk), len(by_quartet)))
        chunk[:] = by_quartet[ids].mean(axis=1)
    lo, hi = np.quantile(draws, (0.025, 0.975), axis=0, method="linear")
    return np.stack((by_quartet.mean(axis=0), lo, hi), axis=-1)


def budget(start: float) -> tuple[float, int]:
    import resource

    elapsed = time.perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if elapsed > 120 or rss > 1_700_000_000:
        raise RuntimeError(f"CPU budget exceeded after {elapsed:.3f}s at {rss} bytes peak RSS")
    return elapsed, rss


def load_checkpoint(folder: Path, step: int):
    import torch
    from safetensors.torch import load_file
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    config = GPTNeoXConfig.from_dict(json.loads((folder / "config.json").read_text()))
    config.dtype = torch.float32
    config._attn_implementation = "eager"
    model = GPTNeoXForCausalLM(config).float().eval()
    state = load_file(folder / f"step{step}.safetensors", device="cpu")
    if sum(t.numel() for t in state.values()) != 14_067_712 or any(
        t.dtype != torch.float16 for t in state.values()
    ):
        raise ValueError("Unexpected checkpoint size or dtype")
    # Transformers v5 renamed the untied unembedding; require every parameter to match.
    if "embed_out.weight" in state and "lm_head.weight" in model.state_dict():
        state["lm_head.weight"] = state.pop("embed_out.weight")
    model.load_state_dict(state, strict=True)
    if model.config._attn_implementation != "eager" or any(
        p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()
    ):
        raise ValueError("Expected CPU float32 eager inference")
    return model


def predict(model, prompts: np.ndarray, record: dict, start: float) -> None:
    """One forward pass per 32 prompts. Only keep B and D logits at the last input."""
    import torch

    flat = torch.tensor(prompts.reshape(-1, 17), device="cpu", dtype=torch.long)
    with torch.inference_mode():
        for batch in flat.split(BATCH):
            result = model(input_ids=batch, use_cache=False, logits_to_keep=1, return_dict=True)
            z = result.logits
            if z.shape != (len(batch), 1, 50304) or not torch.isfinite(z).all():
                raise ValueError("Invalid next-token logits")
            candidates = batch[:, [3, 11]]
            values = z[:, 0].gather(1, candidates).tolist()
            for ids, pair in zip(candidates.tolist(), values, strict=True):
                record["rows"].append([len(record["rows"]), *ids, *pair])
            record["calls"] += 1
            budget(start)


def protocol() -> dict:
    return {
        "model": REPO,
        "files": [asdict(f) for f in FILES],
        "steps": list(STEPS),
        "panel_sha256": PANEL_SHA,
        "case_seed": SEED,
        "quartets": N,
        "batch": BATCH,
        "bootstrap_seed": SEED + 1,
        "bootstrap_draws": DRAWS,
        "device": "cpu",
        "dtype": "float32",
        "attention": "eager",
        "threads": 1,
        "row_order": ["A0", "A1", "E0", "E1"],
        "row_fields": ["prompt_index", "B_id", "D_id", "B_logit", "D_logit"],
        "candidate_positions": [3, 11],
    }


def analyze(raw: dict) -> tuple[np.ndarray, str]:
    """Recover every summary and the first example solely from recorded model logits."""
    prompts = panel()
    runs = raw["runs"]
    if "failure" in raw:
        raise ValueError("A failed run cannot supply an estimate")
    if raw["protocol"] != protocol() or digest(raw["input_ids"]) != PANEL_SHA:
        raise ValueError("Unexpected protocol or prompt IDs")
    if [r["step"] for r in runs] != list(STEPS) or any(r["calls"] != 4 * N // BATCH for r in runs):
        raise ValueError("Incomplete checkpoint coverage")
    rows = np.asarray([r["rows"] for r in runs])
    if rows.shape != (3, 4 * N, 5) or rows.dtype.kind not in "fi":
        raise ValueError("Expected 512 indexed B/D logit pairs at each checkpoint")
    expected = np.column_stack((np.arange(4 * N), prompts.reshape(-1, 17)[:, [3, 11]]))
    if not np.all(rows[:, :, :3] == expected):
        raise ValueError("Wrong order, prompt index or candidate IDs")
    z = rows[:, :, 3:].reshape(3, N, 4, 2)
    scores = score_quartets(z)
    stats = paired_summary(scores)
    return stats, report_page(prompts[0], z[0, 0], scores[0, 0], stats, runs)


def report_page(first, pairs, first_scores, stats, runs) -> str:
    prompt_text = "\n".join(render(p) for p in first)
    example = "\n".join(
        f"| {label} | {u:.5f} | {v:.5f} | {u - v:.5f} |"
        for label, (u, v) in zip(("room 0", "room 1", "song 0", "song 1"), pairs, strict=True)
    )
    a, e, i = first_scores
    table = []
    for label, row in zip(["1,000", "72,000", "143,000", "Late − early"], stats, strict=True):
        cells = [f"{mean:.4f} [{lo:.4f}, {hi:.4f}]" for mean, lo, hi in row]
        table.append(f"| {label} | " + " | ".join(cells) + " |")
    change, low, high = stats[3, 2]
    control = (
        "The unrelated shift moved farther than the matching shift. "
        "Check the control before attributing the adjusted change to the matching cue."
        if abs(stats[3, 1, 0]) > abs(stats[3, 0, 0])
        else "Compare both components before attributing the adjusted change to the matching cue."
    )
    interval = (
        "The interval includes zero, leaving the direction uncertain."
        if low <= 0 <= high
        else "The interval excludes zero for this prompt generator."
    )
    timings = "\n".join(
        f"- Step {r['step']:,} at `{CHECKPOINTS[r['step']][0]}`, {r['calls']} calls, "
        f"{r['load_s']:.3f} s loading and {r['forward_s']:.3f} s scoring"
        for r in runs
    )
    return f"""# Repeating a cue in Pythia-14M

Does the preference for the word after a repeated cue strengthen, weaken or stay about the same?
This exploratory W02 comparison follows one training trajectory.

## Start with one quartet

The second and fourth lines exchange room and boat. The last two lines ask about song.
The word after the earlier song stays bell.

```text
{prompt_text}
```

At step 1,000, read the last position in each prompt. The cake logit minus the chair logit
equals the log of the ratio of their next-token probabilities.

| Query and order | cake logit | chair logit | Difference |
|---|---:|---:|---:|
{example}

Half the first two margins' difference gives S(A) = {a:.5f}.
The same calculation for song gives S(E) = {e:.5f}.
Using unrounded margins, the adjusted score is approximately {i:.5f} nats.

## Compare all 128 quartets

Subtract the unrelated cue's score within each quartet, then average the 128 results.
Pair corresponding quartets again for the change between endpoints.
Each cell gives a mean in nats and a marginal 95% percentile interval.

| Training step | Matching cue S(A) | Unrelated cue S(E) | Adjusted I |
|---|---:|---:|---:|
{chr(10).join(table)}

The late adjusted mean minus the early one was **{change:.5g} nats**.
{interval} {control}

A model with the same fixed margin in both orders would score zero. Logit scale and
contextual associations can still change. Three snapshots cannot locate the onset of a
behavior, identify an attention head or establish a scaling law.

## What varied?

NumPy PCG64 seed 32002 samples 16 distinct words from 83 per quartet.
Seed 32003 supplies 10,000 bootstrap samples of the 128 whole quartets, paired across all
rows and steps. The intervals condition on this lexicon, layout and training run.
They omit initialization and training variation.

The [Pythia project](https://github.com/EleutherAI/pythia#models) added
[14M](https://huggingface.co/EleutherAI/pythia-14m) after the [original paper](https://proceedings.mlr.press/v202/biderman23a.html).
The [induction pattern](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
motivates this behavioral test. The control and score are specific to this exercise.

`x3.py` implements panel, predict, score_quartets and paired_summary.
`observations.json` contains all prompt IDs, logits, versions, file hashes and timings.
All checkpoints use the final tokenizer and shared configuration.
The first load time includes importing the model library.

{timings}
"""


def write_json(path: Path, data) -> None:
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def run(folder: Path, output: Path) -> None:
    start = time.perf_counter()
    if sys.platform != "linux":
        raise RuntimeError("The peak RSS budget check requires Linux")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    raw = {"protocol": protocol(), "runs": []}
    try:
        stage(folder, fetch=False)
        import torch
        from tokenizers import Tokenizer

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.random.default_generator.manual_seed(SEED)
        prompts = panel()
        check_tokens(prompts, Tokenizer.from_file(str(folder / "tokenizer.json")))
        raw["input_ids"] = prompts.tolist()
        raw["machine"] = platform.machine()
        raw["versions"] = {
            "python": platform.python_version(),
            **{
                name: version(name)
                for name in ("numpy", "torch", "tokenizers", "transformers", "safetensors")
            },
        }
        raw["source_sha256"] = {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in (Path(__file__).name, "fetch_x3.py")
        }
        budget(start)
        for step in STEPS:
            row = {"step": step, "calls": 0, "rows": []}
            raw["runs"].append(row)
            t0 = time.perf_counter()
            model = load_checkpoint(folder, step)
            t1 = time.perf_counter()
            row["load_s"] = t1 - t0
            budget(start)
            predict(model, prompts, row, start)
            row["forward_s"] = time.perf_counter() - t1
            del model
            print(f"Step {step:,} complete, {row['calls']} forward calls", flush=True)
        raw["elapsed_s"], raw["peak_rss_bytes"] = budget(start)
        path = output / "observations.json"
        write_json(path, raw)
        stats, report = analyze(json.loads(path.read_text()))
        elapsed, rss = budget(start)
        write_json(
            output / "summary.json",
            {
                "rows": [*STEPS, "late_minus_early"],
                "columns": ["S(A)", "S(E)", "I"],
                "statistics": ["mean", "lower95", "upper95"],
                "nats": stats.tolist(),
                "elapsed_with_analysis_s": elapsed,
                "peak_rss_bytes": rss,
            },
        )
        (output / "report.md").write_text(report)
        print(f"Report in {output / 'report.md'} ({elapsed:.2f} s, peak {rss / 1e6:.1f} MB)")
    except BaseException as exc:
        raw["failure"] = f"{type(exc).__name__}: {exc}"
        write_json(output / "failed.json", raw)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path, metavar="NEW_DIR", help="run three local CPU checkpoints")
    mode.add_argument(
        "--replay", type=Path, metavar="JSON", help="recompute from observations.json"
    )
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    args = parser.parse_args()
    if args.replay:
        _, report = analyze(json.loads(args.replay.read_text()))
        print(report, end="")
    else:
        run(args.assets, args.run)


if __name__ == "__main__":
    main()
