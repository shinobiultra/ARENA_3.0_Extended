"""Pilot for the rework of 6.4 (transcoders): does GPT-2's "greater than" fall apart into a staircase of features?

Written on 26 Dec 2026 and NOT RUN YET. It decides between the candidate signature figures in 6.4.md.

Part A, the staircase (CPU, about a minute; GPU, seconds):
    P=~/.cache/arena-lessons/plans; cd /home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/design
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 \
        /home/bitwise/Documents/ARENA_3.0_Extended/.venv/bin/python $P/6.4_pilot.py
Part B, "a matrix against 6,144 features", and our own SAE and transcoder (one GPU job, about 4 minutes, about 5 GB):
    PYTHONDONTWRITEBYTECODE=1 /home/bitwise/Documents/ARENA_3.0_Extended/.venv/bin/python $P/6.4_pilot.py --train

A "year grid" G has one row per start year x and one column per candidate end year z. G[x, z] is what MLP 10 writes at
the last token of "The war lasted from the year 17x to the year 17", read as a push on the logit of z.
Scores use the interaction part of G (row and column means removed), so a feature that pushes late years up whatever the
start year is earns nothing. Features are chosen on three templates and scored on two others.

EXPECTED                                                                     KILLS THE STAIRCASE
 A1 layer 10: corr(G, ideal comparison) >= 0.6                               < 0.4 at every layer 8-11
 A2 top 5 features explain >= 0.5 of G; neurons need 3x as many              < 0.35, or 5 neurons do as well
 A3 >= 4 of the 5 features are on in one unbroken range of start years       <= 2 of 5
 A4 weights-only switch: mean Spearman >= 0.5 with the true activation,      < 0.3, or no better than another
    other features' switches <= 0.2                                          feature's switch (then Part 3 shrinks)
 A5 removing one step from GPT-2 leaves the predicted hole, corr >= 0.8      < 0.5
 B1 a ridge matrix explains <= 0.3 of the interaction in G                   >= 0.7 (MLP 10 only passes it on:
                                                                             use the layer where the matrix fails)
 B2 loss recovered at layer 8: the matrix against the transcoder's 0.412.    Nothing: a matrix that wins is Part 4's
    I expect 0.35 to 0.50                                                    surprise, one that loses is its baseline
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "chapter6_sparse_feature_methods").exists())
sys.path.append(str(ROOT / "chapter6_sparse_feature_methods" / "exercises"))

import part1_sae_variants.utils as sae_utils
import part4_transcoders.solutions as lesson
import part4_transcoders.utils as utils
from tqdm.auto import tqdm
from transformer_lens import HookedTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

lesson.tqdm = tqdm  # solutions.py imports tqdm only under MAIN, so train_dictionary needs it from us

TRAIN = "--train" in sys.argv
OUT = Path(__file__).resolve().parent
device = "cuda" if t.cuda.is_available() else "cpu"
t.set_grad_enabled(False)

hf_model = AutoModelForCausalLM.from_pretrained("gpt2", revision=lesson.GPT2_REVISION)
tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=lesson.GPT2_REVISION)
model = HookedTransformer.from_pretrained("gpt2-small", hf_model=hf_model, tokenizer=tokenizer, device=device)
model.requires_grad_(False)

YEARS = t.tensor([model.to_single_token(f"{y:02d}") for y in range(100)], device=device)
W_Y = model.W_U[:, YEARS]  # (d_model, 100)
YEAR_POS, END = 8, 12
LAYERS = (8, 9, 10, 11)
MAIN_LAYER = 10
# The five templates of 8.7. The first three choose features, the last two score them.
TEMPLATES = [("war", 17, 32), ("siege", 18, 56), ("trip", 18, 34), ("plan", 16, 45), ("conflict", 17, 62)]
CHOOSE, SCORE = [0, 1, 2], [3, 4]


def year_prompts(noun: str, century: int, base: int):
    """100 prompts, one per start year, and a mask of the years that GPT-2 really splits as ' 17' + '32'."""
    base_tokens = model.to_tokens(f"The {noun} lasted from the year {century}{base} to the year {century}")
    assert base_tokens.shape == (1, 13) and base_tokens[0, YEAR_POS] == YEARS[base], (noun, century, base_tokens.shape)
    tokens = base_tokens.repeat(100, 1)
    tokens[:, YEAR_POS] = YEARS
    natural = []
    for y in range(100):
        split = model.to_tokens(f" {century}{y:02d}", prepend_bos=False)[0]
        natural.append(len(split) == 2 and split[1].item() == YEARS[y].item())
    return tokens, t.tensor(natural, device=device)


def center(grid):
    """Keep only the interaction of start year and end year."""
    return grid - grid.mean(0, keepdim=True) - grid.mean(1, keepdim=True) + grid.mean()


def corr(a, b) -> float:
    a, b = a.flatten() - a.mean(), b.flatten() - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def r2(grid, approx) -> float:
    grid, approx = center(grid), center(approx)
    return float(1 - (grid - approx).pow(2).sum() / grid.pow(2).sum())


names = ["ln_final.hook_scale"]
for layer in LAYERS:
    names += [f"blocks.{layer}.{h}" for h in ("ln2.hook_normalized", "mlp.hook_post", "hook_mlp_out", "hook_resid_mid")]
runs = []
for template in TEMPLATES:
    tokens, natural = year_prompts(*template)
    logits, cache = model.run_with_cache(tokens, names_filter=names)
    runs.append(
        {
            "tokens": tokens,
            "natural": natural,
            "logits": logits[:, END][:, YEARS],
            "cache": {name: cache[name][:, END].clone() for name in names},
        }
    )
    del logits, cache
    print(template, "start years that split naturally:", int(natural.sum()))


def usable(ids):
    return t.stack([runs[i]["natural"] for i in ids]).any(0)


KEEP = usable(CHOOSE) & usable(SCORE)  # start years with a natural prompt in both halves
KEEP_IDS = KEEP.nonzero().squeeze(-1)
print("start years used:", len(KEEP_IDS))


def average(ids, get):
    """Average get(cache) / (final LayerNorm scale) over the templates in `ids`, natural prompts only."""
    total, count = 0.0, 0.0
    for i in ids:
        weight = runs[i]["natural"].float()[:, None]
        total = total + weight * get(runs[i]["cache"]) / runs[i]["cache"]["ln_final.hook_scale"]
        count = count + weight
    return (total / count.clamp_min(1))[KEEP]


ideal = t.where(t.arange(100, device=device)[None, :] > KEEP_IDS[:, None], 1.0, -1.0)
power = t.linalg.svdvals(center(ideal)).pow(2)
print("ideal comparison, best possible share with 1/2/5/10 pieces:",
      [round(float(power[:k].sum() / power.sum()), 3) for k in (1, 2, 5, 10)], "(by hand: .30 .61 .79 .89)")

print("\nA1. Which MLP draws the comparison?")
for layer in LAYERS:
    write = average(range(5), lambda c: c[f"blocks.{layer}.hook_mlp_out"]) @ W_Y
    seen = average(range(5), lambda c: c[f"blocks.{layer}.hook_resid_mid"]) @ W_Y
    print(f"  layer {layer:>2}: corr with the ideal {corr(center(write), center(ideal)):+.2f} | already in its input "
          f"{corr(center(seen), center(ideal)):+.2f} | size {center(write).std():.2f} against input {center(seen).std():.2f}")


def pieces(get_acts, W_dec, grids):
    """Rank pieces by their share of the choosing grid; return the ranking and the R2 curve on the scoring grid."""
    acts = {name: average(ids, get_acts) for name, ids in (("choose", CHOOSE), ("score", SCORE))}
    push = W_dec @ W_Y  # (pieces, 100)
    push = push - push.mean(1, keepdim=True)
    a = acts["choose"] - acts["choose"].mean(0)
    share = ((center(grids["choose"]).T @ a) * push.T).sum(0)
    order = share.argsort(descending=True)
    curve = [r2(grids["score"], acts["score"][:, order[:k]] @ push[order[:k]]) for k in range(1, 41)]
    everything = r2(grids["score"], acts["score"] @ push)
    return {"order": order, "curve": curve, "all": everything, "acts": acts["score"], "push": push,
            "alive": (a.abs().sum(0) > 0).nonzero().squeeze(-1)}


L = MAIN_LAYER
grids = {name: average(ids, lambda c: c[f"blocks.{L}.hook_mlp_out"]) @ W_Y for name, ids in (("choose", CHOOSE), ("score", SCORE))}
released = utils.load_released_transcoder(L, *lesson.RELEASED_TRANSCODERS, device=device)
features = pieces(lambda c: released(c[f"blocks.{L}.ln2.hook_normalized"]).acts, released.W_dec, grids)
neurons = pieces(lambda c: c[f"blocks.{L}.mlp.hook_post"], model.blocks[L].mlp.W_out, grids)
power = t.linalg.svdvals(center(grids["score"])).pow(2)
ceiling = [float(power[:k].sum() / power.sum()) for k in range(1, 41)]
generator = t.Generator().manual_seed(0)
draws = []
for _ in range(500):
    pick = features["alive"][t.randperm(len(features["alive"]), generator=generator)[:5].to(device)]
    draws.append(r2(grids["score"], features["acts"][:, pick] @ features["push"][pick]))

print(f"\nA2. Layer {L}: share of the held-out grid explained by k pieces ({len(features['alive'])} features ever fire)")
print("     k   features   neurons   best possible (SVD)")
for k in (1, 2, 3, 5, 10, 20, 40):
    print(f"  {k:>4}   {features['curve'][k - 1]:+.2f}      {neurons['curve'][k - 1]:+.2f}     {ceiling[k - 1]:.2f}")
print(f"  all features {features['all']:.2f}; five random live features: median {np.median(draws):+.2f}, "
      f"95th percentile {np.percentile(draws, 95):+.2f}")
target = features["curve"][4]
print("  neurons needed to match five features:", next((k + 1 for k, v in enumerate(neurons["curve"]) if v >= target), ">40"))

print("\nA3. The steps")
top = features["order"][:5]
ranks = {f: int((features["order"] == f).nonzero()) + 1 for f in (1954, 21238, 10437)}
print("  rank here of the three features in Figure 5 of Dunefsky et al. (steps near 70, 40 and 22):", ranks)
for f in top.tolist():
    act, push = features["acts"][:, f], features["push"][f]
    on = (act > act.max() / 2).cpu()
    ranges = int((on[1:] & ~on[:-1]).sum() + on[0])
    years_on = KEEP_IDS.cpu()[on]
    smooth = F.avg_pool1d(push[None, None], 9, 1, 4)[0, 0]
    print(f"  feature {f:>5}: on for start years {int(years_on.min()):02d}-{int(years_on.max()):02d} in {ranges} range(s); "
          f"lowest push near {int(smooth.argmin()):02d}, highest near {int(smooth.argmax()):02d}")

# A4. The switch from the weights alone: year token -> extended embedding -> OV of head 9.1 -> the feature's encoder.
embed = model.W_E[YEARS][:, None]
source = (embed + model.blocks[0].mlp(model.blocks[0].ln2(embed)))[:, 0]
source = (source - source.mean(0))[KEEP]


def switches(heads, encoder):
    return sum(source @ model.W_V[l, h] @ model.W_O[l, h] for l, h in heads) @ encoder


def compare(predicted, actual):
    """Mean Spearman of each feature's own switch with its activation, and of the other features' switches."""
    table = np.array([[spearmanr(predicted[:, i].cpu(), actual[:, j].cpu()).statistic for j in range(5)] for i in range(5)])
    table = np.nan_to_num(table)
    return table.diagonal().mean(), table[~np.eye(5, dtype=bool)].mean(), table.diagonal().round(2)


print("\nA4. Can the weights say when a step turns on? Mean Spearman over the five features (own, others')")
actual = features["acts"][:, top]
for label, heads in {
    "head 9.1 (the paper's)": [(9, 1)],
    "the other heads of layer 9": [(9, h) for h in range(12) if h != 1],
    "every head, layers 1-10": [(l, h) for l in range(1, 11) for h in range(12)],
}.items():
    own, others, each = compare(switches(heads, released.W_enc[:, top]), actual)
    print(f"  {label:<28} own {own:+.2f}, others' {others:+.2f}   {each}")
# The cheap rival never looks at the encoder: guess that a feature is on where its own push starts to rise.
rise = features["push"][top].T
rise = F.avg_pool1d(rise.T[None], 9, 1, 4)[0].T
rise = t.cat([rise[5:] - rise[:-5], t.zeros(5, 5, device=device)])[KEEP]
own, others, each = compare(rise, actual)
print(f"  {'guess from the write side':<28} own {own:+.2f}, others' {others:+.2f}   {each}")

# A5. Cut one step out of GPT-2 itself, and a control write of the same size at the same place.
print("\nA5. Cut a step out of GPT-2: predicted against measured change of the year logits (template 'plan')")
run = runs[SCORE[0]]
acts = released(run["cache"][f"blocks.{L}.ln2.hook_normalized"]).acts
alive = features["alive"]
quiet = alive[(features["push"][alive].std(1) / released.W_dec[alive].norm(dim=1)).argmin()]
rows = KEEP & run["natural"]
for name, f in (("the first step", top[0]), ("the second step", top[1]), ("the third step", top[2])):
    cut = acts[:, f, None] * released.W_dec[f]
    control = acts[:, f, None] * released.W_dec[f].norm() * F.normalize(released.W_dec[quiet], dim=0)
    for label, write in ((name, cut), ("  same size, a feature that ignores years", control)):

        def remove(out, hook, write=write):
            out = out.clone()
            out[:, END] -= write
            return out

        after = model.run_with_hooks(run["tokens"], fwd_hooks=[(f"blocks.{L}.hook_mlp_out", remove)])[:, END][:, YEARS]
        change = after - run["logits"]
        change = change - change.mean(1, keepdim=True)
        predicted = -(cut / run["cache"]["ln_final.hook_scale"]) @ W_Y
        predicted = predicted - predicted.mean(1, keepdim=True)
        print(f"  {label:<42} corr {corr(change[rows], predicted[rows]):+.2f}, size {change[rows].std():.3f} "
              f"(predicted {predicted[rows].std():.3f})")

# The figure: GPT-2's own grid, five features, the tiles, and the switches read from the weights.
fig, axes = plt.subplots(1, 4, figsize=(21, 5.2), constrained_layout=True)
show = lambda g: (g - g.mean(1, keepdim=True)).cpu().numpy().T
limit = np.percentile(np.abs(show(grids["score"])), 98)
extent = [float(KEEP_IDS[0]), float(KEEP_IDS[-1]), 0, 99]
stair = features["acts"][:, top] @ features["push"][top]
for ax, grid in ((axes[0], grids["score"]), (axes[1], stair)):
    image = ax.imshow(show(grid), origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit, extent=extent, aspect="auto")
fig.colorbar(image, ax=axes[1], label="push on the logit of the end year")
each = features["acts"][:, top, None] * features["push"][top][None]  # (start, 5, end)
best, owner = each.max(1)
tiles = np.where((best > 0.25 * each.max()).cpu().numpy(), owner.cpu().numpy().astype(float), np.nan).T
axes[2].imshow(tiles, origin="lower", cmap="tab10", vmin=0, vmax=9, extent=extent, aspect="auto", interpolation="nearest")
for ax, title in zip(axes, (f"What MLP {L} writes", "Five transcoder features", "Which feature pushes hardest?")):
    ax.plot([0, 99], [0, 99], "k--", lw=1)
    ax.set(title=title, xlabel="start year in the prompt", ylabel="candidate end year")
from_weights = switches([(9, 1)], released.W_enc[:, top])
for i in range(5):
    color = plt.cm.tab10(i)
    axes[3].plot(KEEP_IDS.cpu().numpy(), (actual[:, i] / actual[:, i].max()).cpu().numpy() + 1.2 * i, color=color)
    scaled = (from_weights[:, i] - from_weights[:, i].min()) / (from_weights[:, i].max() - from_weights[:, i].min())
    axes[3].plot(KEEP_IDS.cpu().numpy(), scaled.cpu().numpy() + 1.2 * i, color=color, ls=":")
axes[3].set(title="When is it on? line: measured, dots: weights only", xlabel="start year in the prompt", yticks=[])
fig.savefig(OUT / "6.4_pilot.png", dpi=110)
print("\nfigure:", OUT / "6.4_pilot.png")

if TRAIN:
    assert device == "cuda", "Part B needs the GPU"
    train_tokens = sae_utils.load_pile_tokens(tokenizer, 2400).to(device)
    eval_tokens = sae_utils.load_pile_tokens(tokenizer, 256, skip=2400).to(device)  # equal batches, so the mean over batches is the mean over tokens

    def top_neurons(layer, k, mean_post):
        """The strongest cheap dictionary: the MLP's own k most unusual neurons per token, the rest at their average."""
        mlp = model.blocks[layer].mlp
        size = mlp.W_out.norm(dim=1)

        def run_mlp(x):
            post = F.gelu(x @ mlp.W_in + mlp.b_in, approximate="tanh")
            change = post - mean_post
            keep = (change.abs() * size).topk(k, dim=-1).indices
            sparse = t.zeros_like(change).scatter(-1, keep, change.gather(-1, keep))
            return utils.TranscoderStep((sparse + mean_post) @ mlp.W_out + mlp.b_out, sparse, None)

        return run_mlp

    def mean_neurons(layer, x):
        mlp = model.blocks[layer].mlp
        return t.stack([F.gelu(c @ mlp.W_in + mlp.b_in, approximate="tanh").mean(0) for c in x[:131072].split(16384)]).mean(0)

    for layer in (8, 10):
        data = lesson.collect_mlp_activations(model, train_tokens, layer)
        x_mean, y_mean = data.x.mean(0), data.y.mean(0)
        x = data.x - x_mean
        gram = x.T @ x
        gram += 1e-3 * gram.diagonal().mean() * t.eye(len(gram), device=device)
        matrix = t.linalg.solve(gram, x.T @ (data.y - y_mean))
        del x, gram
        rivals = {
            "linear map (no features)": ("input", lambda v: utils.TranscoderStep((v - x_mean) @ matrix + y_mean, None, None)),
            "top-32 neurons": ("input", top_neurons(layer, 32, mean_neurons(layer, data.x))),
        }
        if layer == 10:
            with t.enable_grad():
                own = {kind: lesson.train_dictionary(kind, data, k=32, steps=6000) for kind in ("transcoder", "sae")}
            rivals |= {"our transcoder": ("input", own["transcoder"]), "our SAE": ("output", own["sae"])}
        print(f"\nB2. Layer {layer}: loss recovered (the lesson at layer 8: SAE .579, skip .522, transcoder .412)")
        for name, (reads, dictionary) in rivals.items():
            result = lesson.splice_mlp(model, layer, dictionary, eval_tokens, reads=reads, ablate_to=y_mean, batch_size=32)
            print(f"  {name:<26} {result.recovered:.3f}   (whole MLP is worth {result.zero - result.clean:.3f} nats)")
        if layer == MAIN_LAYER:
            line = average(SCORE, lambda c: c[f"blocks.{L}.ln2.hook_normalized"] @ matrix) @ W_Y
            print(f"\nB1. The linear map explains {r2(grids['score'], line):+.2f} of the year grid "
                  f"(corr {corr(center(line), center(grids['score'])):+.2f})")
            for kind, hook in (("transcoder", "ln2.hook_normalized"), ("sae", "hook_mlp_out")):
                mine = pieces(lambda c: own[kind](c[f"blocks.{L}.{hook}"]).acts, own[kind].W_dec, grids)
                encoder = own[kind].W_enc[:, mine["order"][:5]]
                by_encoder = compare(switches([(9, 1)], encoder), mine["acts"][:, mine["order"][:5]])
                pulled = compare(switches([(9, 1)], matrix @ encoder), mine["acts"][:, mine["order"][:5]])
                print(f"  our {kind:<10}: 5 features explain {mine['curve'][4]:+.2f}, all {mine['all']:+.2f} | switch from its "
                      f"encoder {by_encoder[0]:+.2f} (others' {by_encoder[1]:+.2f}) | encoder pulled back through the "
                      f"linear map {pulled[0]:+.2f} (others' {pulled[1]:+.2f})")
        del data
        t.cuda.empty_cache()
    print(f"\npeak GPU memory {t.cuda.max_memory_allocated() / 1e9:.1f} GB")
