"""Paired generalization study. Run from any directory. Offline and CPU capable."""
import argparse
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.stats import binomtest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import glyphs as g
from replicate import criterion

STYLES = ("swatch", "ink")
STEPS = 260
COUNT = 32


def targets(smoke):
    return [(0, 0), (3, 2)] if smoke else list(product(range(4), repeat=2))


def plan(smoke, block):
    # All initialization and stream ranges are disjoint from the initial notebook pilot.
    offset = 100 if smoke else 0
    return dict(block=block, mode="smoke" if smoke else "full",
                seed=75000 + block + offset,
                stream=800000 + 1000*(block + offset), steps=STEPS)


def source_id():
    digest = hashlib.sha256()
    for path in (Path(__file__), HERE.parent/"glyphs.py", HERE.parent/"replicate.py"):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def batches(stream):
    return tuple(torch.stack(xs) for xs in zip(*[g.scenes(96, stream+t) for t in range(STEPS)]))


def fit(spec, data, identity, hue, style, device):
    # A cyclic relabeling turns the original forbidden (0,0) into (identity,hue).
    # All 32 fits in a full block reuse initialization and corresponding rows.
    obj, color, query = data
    obj, color, query = (obj + identity) % 4, (color + hue) % 4, (query + identity) % 4
    if ((obj == identity) & (color == hue)).any():
        raise ValueError("Held combination leaked into training")
    x = g.render(obj.flatten(0, 1), color.flatten(0, 1), style).reshape(STEPS, 96, 3, 12, 12)
    y = color[obj == query[:, :, None]].reshape(STEPS, 96)
    x, query, y = x.to(device), query.to(device), y.to(device)
    torch.manual_seed(spec["seed"])
    model = g.Reader().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    for t in range(STEPS):
        logits = model(x[t], query[t])
        loss = criterion(logits, y[t])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def audit(model, identity, hue, style, device):
    # Test all 256 scenes and 4 questions. The shared patch encoder and lack of
    # position embeddings imply exact tile permutation invariance in real arithmetic.
    colors = torch.tensor(list(product(range(4), repeat=4))).repeat_interleave(4, dim=0)
    query = torch.arange(4).repeat(256)
    obj = torch.arange(4).expand_as(colors)
    target = (colors[:, identity] == hue) & (query == identity)
    other = (colors[:, identity] == hue) & (query != identity)
    familiar = colors[:, identity] != hue
    assert (int(target.sum()), int(other.sum()), int(familiar.sum())) == (64, 192, 768)
    truth = g.labels(obj, colors, query)
    logits = model(g.render(obj, colors, style).to(device), query.to(device)).cpu()
    correct = logits.argmax(1) == truth
    target_logits = logits[target]
    margin = target_logits[:, hue] - target_logits[:, torch.arange(4) != hue].amax(1)

    # Every background, every one-distractor recoloring and three matched
    # one-target recolorings. The same readout is used on both sides.
    c = colors[target]
    positions = [pos for pos in range(4) if pos != identity] + [identity]
    pos = torch.tensor(positions).repeat_interleave(3)
    delta = torch.tensor([1, 2, 3]).repeat(4)
    d = c[:, None, :].repeat(1, 12, 1)
    d[:, torch.arange(12), pos] = (d[:, torch.arange(12), pos] + delta) % 4
    assert ((d != c[:, None, :]).sum(-1) == 1).all()
    base = c.repeat_interleave(12, dim=0)
    donor = d.reshape(-1, 4)
    ids = torch.arange(4).expand_as(base)
    q = torch.full((len(ids),), identity, device=device)

    def capture(x):
        t, Q, K, V = model.project(g.render(ids, x, style).to(device), q)
        A, _ = g.attention(Q, K, V)
        return t, A, V

    t, a0, v0 = capture(base)
    t1, a1, v1 = capture(donor)
    torch.testing.assert_close(t, t1)
    unchanged = (base == donor).to(device)[:, None, :, None].expand_as(v0)
    torch.testing.assert_close(v0[unchanged], v1[unchanged])
    natural = model(g.render(ids, donor, style).to(device), q)
    torch.testing.assert_close(model.decode(t, a1 @ v1), natural, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(model.decode(t, a0 @ v0).cpu(),
                               target_logits.repeat_interleave(12, dim=0), atol=1e-4, rtol=1e-4)

    def read(a, v):
        z = model.decode(t, a @ v)
        return ((4*z[:, hue] - z.sum(1))/3).view(64, 12)

    base_m = read(a0, v0)
    route = read(a1, v0) - base_m
    value = read(a0, v1) - base_m
    full = read(a1, v1) - base_m
    interaction = full - value - route
    fields = dict(identity=identity, hue=hue, style=style,
                  familiar_correct=int(correct[familiar].sum()),
                  target_correct=int(correct[target].sum()),
                  distractor_correct=int(correct[other].sum()),
                  min_margin=float(margin.min()),
                  target_drop=float(-full[:, 9:].mean()),
                  background_flips=int(((natural.argmax(1).view(64, 12)[:, :9].cpu())
                                        != target_logits.argmax(1)[:, None]).sum()))
    for label, x in [("route", route), ("value", value), ("full", full), ("interaction", interaction)]:
        fields["abs_bg_"+label] = float(x[:, :9].abs().mean())
    return fields


def filename(path, block):
    return path / f"block-{block:02d}.json"


def run(path, block, device, smoke=False):
    if block not in range(2 if smoke else COUNT):
        raise ValueError("Invalid block")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Request a GPU or explicitly choose cpu.")
    path.mkdir(exist_ok=True, parents=True)
    spec = plan(smoke, block)
    meta = dict(source=source_id(), torch=str(torch.__version__), device=device,
                gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
                cuda=torch.version.cuda if device == "cuda" else None)
    if filename(path, block).exists():
        raise FileExistsError("Keep completed results. Use a fresh directory for a new run.")
    data = batches(spec["stream"])
    rows = []
    for identity, hue in targets(smoke):
        for style in STYLES:
            model = fit(spec, data, identity, hue, style, device)
            result = audit(model, identity, hue, style, device)
            print(f"block={block} target=({identity},{hue}) {style} {result['target_correct']}/64", flush=True)
            rows.append(result)
    record = dict(plan=spec, meta=meta, rows=rows)
    # Link only a fully written file, with exclusive creation under racing workers.
    with tempfile.NamedTemporaryFile(mode="w", dir=path, delete=False) as handle:
        json.dump(record, handle, allow_nan=False, indent=2)
    temp = Path(handle.name)
    try:
        os.link(temp, filename(path, block))
    finally:
        temp.unlink()


def verify_results(path, smoke=False):
    size = 2 if smoke else COUNT
    expected = {filename(path, b) for b in range(size)}
    if set(path.glob("block-*.json")) != expected:
        raise ValueError("Incomplete or unexpected block set. Do not select successful workers.")
    reference = None
    by_block = []
    for b in range(size):
        record = json.loads(filename(path, b).read_text())
        if record["plan"] != plan(smoke, b):
            raise ValueError("Wrong block seed, stream, steps or mode")
        if reference is None:
            reference = record["meta"]
        if record["meta"] != reference or reference["source"] != source_id():
            raise ValueError("Mixed software, hardware or source revision")
        keys = [(s, h, style) for s, h in targets(smoke) for style in STYLES]
        if [(r["identity"], r["hue"], r["style"]) for r in record["rows"]] != keys:
            raise ValueError("Missing, duplicated or mispaired arm")
        for r in record["rows"]:
            for name, maximum in (("familiar_correct",768), ("distractor_correct",192),
                                  ("target_correct",64), ("background_flips",576)):
                if type(r[name]) is not int or not (0 <= r[name] <= maximum):
                    raise ValueError("Invalid cell count")
            for name in ("min_margin", "target_drop", "abs_bg_route", "abs_bg_value",
                         "abs_bg_interaction", "abs_bg_full"):
                if not math.isfinite(r[name]) or (name.startswith("abs_") and r[name] < 0):
                    raise ValueError("Invalid effect size")
        by_block.append(record["rows"])
    return by_block


def plot_failures(failure, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12.7, 4.5), layout="constrained")
    rates = failure.mean(0).reshape(4, 4, 2)
    for i, ax in enumerate(axes[:2]):
        ax.imshow(rates[:, :, i], cmap="Oranges", vmin=0, vmax=1)
        for obj, hue in product(range(4), repeat=2):
            v = rates[obj, hue, i]
            ax.text(hue, obj, f"{100*v:.1f}%", ha="center", va="center",
                    color="black" if v < .6 else "white")
        ax.set_xticks(range(4), g.COLORS)
        ax.set_yticks(range(4), g.WORDS)
        ax.set(title=STYLES[i].capitalize()+" · failed fits", xlabel="Held hue")
    ax = axes[2]
    delta = (failure[:, :, 1] - failure[:, :, 0]).mean(1)
    ax.axhline(1/16, color="gray", linestyle="--", label="One extra failure")
    ax.axhline(0, color="black", linewidth=.7)
    ax.scatter(np.arange(len(delta)), delta, color="#1c596c", s=18)
    ax.set(title="Ink minus swatch", xlabel="Seed block", ylabel="Difference in failure fraction", ylim=(-1.05, 1.05))
    ax.legend(loc="lower center")
    fig.suptitle("A fit fails if any of the 64 held-target questions is wrong")
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=160)
    plt.close(fig)


def summarize(path, smoke=False, plot=None):
    rows = verify_results(path, smoke)
    # Dimensions [training block, conjunction, renderer]. Renderer order is fixed.
    def col(name):
        return np.array([[r[name] for r in rs] for rs in rows]).reshape(len(rows), -1, 2)
    failure = (col("target_correct") < 64).astype(float)
    deltas = failure[:, :, 1] - failure[:, :, 0]
    paired = deltas.mean(1)
    print("renderer order", STYLES)
    print("mean fraction of failed conjunctions", failure.mean((0, 1)))
    print("paired seed differences, ink minus swatch", paired)
    print("mean difference", round(paired.mean(), 5))
    print("paired average by held identity and hue", list(zip(targets(smoke), np.round(deltas.mean(0), 4).tolist())))
    familiar = col("familiar_correct").mean((0, 1))/768
    other = col("distractor_correct").mean((0, 1))/192
    print("familiar and distractor accuracies", familiar, other)
    print("target accuracy", col("target_correct").mean((0, 1))/64)
    print("one-distractor decision change rate", col("background_flips").mean((0, 1))/576)
    for k in ("target_drop", "abs_bg_route", "abs_bg_value", "abs_bg_interaction", "abs_bg_full"):
        print(k, col(k).mean((0, 1)))
    if smoke:
        print("Smoke only. No inferential test.")
        return
    if plot is not None:
        plot_failures(failure, plot)
    wins = int((paired >= 1/16).sum())
    test = binomtest(wins, len(paired), .5, alternative="greater")
    print("wins, one-sided exact p, one-sided 95% lower confidence limit", wins,
          test.pvalue, test.proportion_ci(.95, method="exact").low)
    if np.min(familiar) < .995 or np.min(other) < .995:
        print("Control failed. Withhold the compositionality claim.")
    elif test.pvalue < .05:
        print("Primary criterion met for these renderers under the stated seed design.")
    else:
        print("Inconclusive. No equivalence conclusion.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["smoke", "worker", "analyze"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--block", type=int)
    parser.add_argument("--plot", type=Path, help="PNG path for full analysis")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.plot and args.command != "analyze":
        parser.error("--plot only applies to full analysis")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if args.command == "worker":
        run(args.out, args.block, args.device)
    elif args.command == "analyze":
        summarize(args.out, plot=args.plot)
    else:
        for i in range(2):
            run(args.out, i, args.device, smoke=True)
        summarize(args.out, smoke=True)


if __name__ == "__main__":
    main()
