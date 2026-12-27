# %%


MAIN = __name__ == "__main__"

# %%

import math
import sys
import time
from bisect import bisect_right
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython import get_ipython
from IPython.display import display
from tqdm.auto import tqdm

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter13_image_generation_interpretability.exercises.part1_diffusion_cross_attention import (
    tests,
    utils,
)

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    t.backends.cudnn.deterministic = True  # the same seed gives the same trained model

# %%

if MAIN:
    pipe, store = utils.load_sd15(device)
    prompt = "a yellow cone next to a green cube, simple flat illustration on a white background"
    picture = utils.generate(pipe, store, prompt, seed=3)
    positions = {word: utils.token_positions(pipe, prompt, word) for word in ("a", "yellow", "cone", "green", "cube")}
    print("token positions:", positions)
    print(f"{len(store.calls)} attention tables = {len(store.layer_names())} layers x {utils.SD_STEPS} steps; shapes:", sorted({tuple(a.shape) for _, _, a in store.calls}))
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(picture)
    ax.axis("off")
    plt.show()
    utils.show_single_maps(picture, store, {"cone": positions["cone"], "green": positions["green"]}, steps=(1, 10, 19))
    plt.show()

# %%

def aggregate_maps(maps: list[t.Tensor], size: int) -> t.Tensor:
    """Upsample each [batch, tokens, h, w] map to size x size and sum them."""
    return sum(F.interpolate(m, size=(size, size), mode="bilinear", align_corners=False) for m in maps)


if MAIN:
    tests.test_aggregate_maps(aggregate_maps)

# %%

def word_heatmap(calls: list[t.Tensor], positions: list[int], size: int = 64) -> t.Tensor:
    """Sum the attention to `positions` over all calls, upsampled to size x size: [size, size]."""
    maps = []
    for attention in calls:
        side = math.isqrt(attention.shape[0])
        maps.append(attention[:, positions].sum(dim=-1).reshape(1, 1, side, side))  # one [1, 1, side, side] map per call
    return aggregate_maps(maps, size)[0, 0]


if MAIN:
    tests.test_word_heatmap(word_heatmap)

# %%

if MAIN:
    utils.show_word_maps(pipe, store, word_heatmap, prompt, seed=3)
    plt.show()

# %%

def make_schedule(T: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> dict:
    """The noise schedule: betas [T], alphas [T] and alpha_bar [T + 1] (alpha_bar[0] = 1 means 'no noise yet')."""
    betas = t.linspace(beta_start, beta_end, T)
    alphas = 1 - betas
    alpha_bar = t.cat([t.ones(1), t.cumprod(alphas, dim=0)])
    return {"betas": betas, "alphas": alphas, "alpha_bar": alpha_bar, "T": T}

# %%

def q_sample(x0: t.Tensor, t: t.Tensor, noise: t.Tensor, alpha_bar: t.Tensor) -> t.Tensor:
    """Noise images x0 [batch, 3, H, W] to the integer steps t [batch]."""
    a = alpha_bar[t].view(-1, 1, 1, 1)
    return a.sqrt() * x0 + (1 - a).sqrt() * noise


if MAIN:
    tests.test_q_sample(q_sample, make_schedule)

# %%

def diffusion_loss(model, x0: t.Tensor, colour: t.Tensor, shape: t.Tensor, schedule: dict, generator: t.Generator | None = None) -> t.Tensor:
    """Mean-squared error between the noise added to x0 at a random step and the model's guess of it."""
    steps = t.randint(1, schedule["T"] + 1, (x0.shape[0],), device=x0.device, generator=generator)
    noise = t.randn(x0.shape, device=x0.device, generator=generator)
    x_t = q_sample(x0, steps, noise, schedule["alpha_bar"].to(x0.device))
    return F.mse_loss(model(x_t, steps, colour, shape), noise)


if MAIN:
    tests.test_diffusion_loss(diffusion_loss, make_schedule)

# %%

if MAIN:
    schedule = make_schedule(1000)
    scene, _, _, _ = utils.make_scenes(1, t.Generator().manual_seed(11))
    steps = [0, 100, 250, 500, 750, 1000]
    noise = t.randn(1, 3, 32, 32, generator=t.Generator().manual_seed(0))
    noised = t.cat([q_sample(scene, t.tensor([s]), noise, schedule["alpha_bar"]) for s in steps])
    fig = utils.show_grid(noised, [f"t = {s}\nsignal {schedule['alpha_bar'][s].sqrt():.2f}" for s in steps], columns=6, scale=2.0, title="One scene, noised")
    plt.show()

# %%

class CrossAttention(nn.Module):
    def __init__(self, dim: int, text_dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(text_dim, dim, bias=False)
        self.to_v = nn.Linear(text_dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)
        self.attn = None  # filled in by forward: the attention probabilities, kept for Part 3

    def forward(self, x: t.Tensor, text: t.Tensor) -> t.Tensor:
        """x: [batch, pixels, dim] (queries), text: [batch, words, text_dim] (keys and values) -> [batch, pixels, dim]."""
        batch, pixels, dim = x.shape
        words = text.shape[1]
        head_dim = dim // self.heads
        q = self.to_q(x).view(batch, pixels, self.heads, head_dim).transpose(1, 2)
        k = self.to_k(text).view(batch, words, self.heads, head_dim).transpose(1, 2)
        v = self.to_v(text).view(batch, words, self.heads, head_dim).transpose(1, 2)
        probs = (q @ k.transpose(-1, -2) / math.sqrt(head_dim)).softmax(dim=-1)  # [batch, heads, pixels, words]
        self.attn = probs.detach()
        mixed = (probs @ v).transpose(1, 2).reshape(batch, pixels, dim)
        return self.to_out(mixed)


if MAIN:
    tests.test_cross_attention(CrossAttention)

# %%

if MAIN:
    scenes, masks, colour_ids, shape_ids = utils.make_scenes(16, t.Generator().manual_seed(1))
    names = [f"{utils.COLOUR_NAMES[c]} {utils.SHAPE_NAMES[s]}" for c, s in zip(colour_ids, shape_ids)]
    utils.show_grid(scenes, names, columns=8, title="Training scenes (the prompt names the coloured object; the grey one is a distractor)")
    plt.show()

# %%

def train_tiny_ddpm(
    model, schedule: dict, steps: int, batch_size: int = 128, lr: float = 1e-3, seed: int = 0, progress: bool = False
) -> list[float]:
    """Train `model` on freshly drawn scenes; return the loss at every step."""
    device = next(model.parameters()).device
    generator = t.Generator(device=device).manual_seed(seed)
    optimiser = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    warmup = min(200, max(1, steps // 10))
    losses = []
    for step in tqdm(range(steps), disable=not progress):
        for group in optimiser.param_groups:  # warm up, then cosine decay
            group["lr"] = lr * min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * step / steps))
        images, _, colour, shape = utils.make_scenes(batch_size, generator, device)
        drop = t.rand(batch_size, device=device, generator=generator) < 0.1
        colour = t.where(drop, utils.NULL_COLOUR, colour)
        shape = t.where(drop, utils.NULL_SHAPE, shape)
        loss = diffusion_loss(model, images, colour, shape, schedule, generator)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    return losses

# %%

if MAIN:
    TRAIN_STEPS = 8000
    
    t.manual_seed(0)
    schedule = make_schedule(1000)
    tiny = utils.TinyUNet(CrossAttention).to(device)
    started = time.perf_counter()
    losses = train_tiny_ddpm(tiny, schedule, steps=TRAIN_STEPS, batch_size=128, lr=1e-3, seed=0, progress=True)
    tiny.eval()
    print(f"{sum(p.numel() for p in tiny.parameters()) / 1e6:.2f}M parameters, {TRAIN_STEPS} steps in {time.perf_counter() - started:.0f} s")
    print(f"mean loss over the first 50 steps {np.mean(losses[:50]):.3f}, over the last 500 {np.mean(losses[-500:]):.4f}")
    fresh, _, right_colour, right_shape = utils.make_scenes(1000, t.Generator(device=device).manual_seed(99), device)
    no_words = t.full_like(right_colour, utils.NULL_COLOUR), t.full_like(right_shape, utils.NULL_SHAPE)
    for label, prompts in {"the right words": (right_colour, right_shape), "no words": no_words}.items():
        with t.no_grad():
            loss = diffusion_loss(tiny, fresh, *prompts, schedule, t.Generator(device=device).manual_seed(0))
        print(f"loss on 1,000 fresh scenes with {label}: {float(loss):.4f}")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    smooth = np.convolve(losses, np.ones(50) / 50, mode="valid")
    ax.plot(smooth)
    ax.set(yscale="log", ylim=(None, 2), xlabel="training step", ylabel="noise-prediction loss (50-step mean)", title="Training the tiny diffusion model")
    ax.axhline(1.0, color="gray", ls=":", label="predicting zero noise")
    ax.legend()
    plt.show()

# %%

def predict_noise(model, x: t.Tensor, steps: t.Tensor, colour: t.Tensor, shape: t.Tensor, guidance: float) -> t.Tensor:
    """The model's noise estimate with classifier-free guidance. The prompt and 'no word' branches run as one doubled batch (prompt first)."""
    if guidance == 1.0:
        return model(x, steps, colour, shape)
    n = x.shape[0]
    out = model(
        t.cat([x, x]),
        t.cat([steps, steps]),
        t.cat([colour, t.full_like(colour, utils.NULL_COLOUR)]),
        t.cat([shape, t.full_like(shape, utils.NULL_SHAPE)]),
    )
    prompt_branch, no_prompt_branch = out[:n], out[n:]
    return no_prompt_branch + guidance * (prompt_branch - no_prompt_branch)

# %%

@t.no_grad()
def ddpm_sample(model, colour: t.Tensor, shape: t.Tensor, schedule: dict, guidance: float = 3.0, generator: t.Generator | None = None) -> t.Tensor:
    """Ancestral sampling: all T steps, with fresh noise at every step but the last."""
    dev = colour.device
    betas, alphas, alpha_bar = (schedule[k].to(dev) for k in ("betas", "alphas", "alpha_bar"))
    x = t.randn(colour.shape[0], 3, utils.IMAGE_SIZE, utils.IMAGE_SIZE, device=dev, generator=generator)
    for step in range(schedule["T"], 0, -1):
        steps = t.full((x.shape[0],), step, device=dev)
        eps = predict_noise(model, x, steps, colour, shape, guidance)
        mean = (x - betas[step - 1] / (1 - alpha_bar[step]).sqrt() * eps) / alphas[step - 1].sqrt()
        if step > 1:
            variance = betas[step - 1] * (1 - alpha_bar[step - 1]) / (1 - alpha_bar[step])
            mean = mean + variance.sqrt() * t.randn(x.shape, device=dev, generator=generator)
        x = mean
    return x.clamp(-1, 1)

# %%

@t.no_grad()
def ddim_sample(
    model, colour: t.Tensor, shape: t.Tensor, schedule: dict, steps: int = 10, guidance: float = 3.0, generator: t.Generator | None = None
) -> t.Tensor:
    """Deterministic DDIM (eta = 0) with `steps` jumps from T to 0."""
    dev = colour.device
    alpha_bar = schedule["alpha_bar"].to(dev)
    timesteps = t.linspace(schedule["T"], 0, steps + 1).round().long().tolist()
    x = t.randn(colour.shape[0], 3, utils.IMAGE_SIZE, utils.IMAGE_SIZE, device=dev, generator=generator)
    for now, nxt in zip(timesteps[:-1], timesteps[1:]):
        eps = predict_noise(model, x, t.full((x.shape[0],), now, device=dev), colour, shape, guidance)
        guess = ((x - (1 - alpha_bar[now]).sqrt() * eps) / alpha_bar[now].sqrt()).clamp(-1, 1)
        eps = (x - alpha_bar[now].sqrt() * guess) / (1 - alpha_bar[now]).sqrt()
        x = alpha_bar[nxt].sqrt() * guess + (1 - alpha_bar[nxt]).sqrt() * eps
    return x.clamp(-1, 1)


if MAIN:
    tests.test_ddim_sample(ddim_sample, make_schedule)

# %%

if MAIN:
    colour = (t.arange(24) % 4).to(device)
    shape = ((t.arange(24) // 4) % 3).to(device)
    samples = {}
    for label, sampler in {
        "DDPM, 1000 steps": lambda g: ddpm_sample(tiny, colour, shape, schedule, 3.0, g),
        "DDIM, 50 steps": lambda g: ddim_sample(tiny, colour, shape, schedule, 50, 3.0, g),
        "DDIM, 10 steps": lambda g: ddim_sample(tiny, colour, shape, schedule, 10, 3.0, g),
    }.items():
        samples[label] = sampler(t.Generator(device=device).manual_seed(7))
    samples["random static"] = t.rand(samples["DDIM, 10 steps"].shape, device=device) * 2 - 1
    for label, pictures in samples.items():
        asked, other = (int(utils.solid_patch(pictures, wanted).sum()) for wanted in (colour, (colour + 1) % 4))
        print(f"{label:17s} a solid patch in the prompted colour: {asked:2d} of 24   in the next colour of the list: {other:2d} of 24")
    del samples["random static"]
    utils.plot_sampler_comparison(samples, colour, shape)
    plt.show()

# %%

@t.no_grad()
def attention_on_scenes(
    model, scenes: t.Tensor, colour: t.Tensor, shape: t.Tensor, step: int, schedule: dict, generator: t.Generator | None = None
) -> t.Tensor:
    """Noise `scenes` to `step`, run `model` once with these words, and return each word's heat map: [batch, 3 words, 32, 32]."""
    steps = t.full((len(scenes),), step, device=scenes.device)
    noise = t.randn(scenes.shape, device=scenes.device, generator=generator)
    model(q_sample(scenes, steps, noise, schedule["alpha_bar"].to(scenes.device)), steps, colour, shape)
    maps = []
    for layer in model.cross_attention_layers().values():
        shares = layer.attn.mean(dim=1)  # over the heads: [batch, cells, words]
        side = math.isqrt(shares.shape[1])
        maps.append(shares.transpose(1, 2).reshape(len(scenes), -1, side, side))
    return aggregate_maps(maps, scenes.shape[-1])


if MAIN:
    tests.test_attention_on_scenes(attention_on_scenes, CrossAttention, make_schedule, q_sample)

# %%

def mask_iou(heatmap: t.Tensor, mask: t.Tensor, threshold: float = 0.5) -> t.Tensor:
    """IoU between the thresholded heat map and a boolean mask, per map: [batch, H, W] -> [batch]."""
    low = heatmap.amin(dim=(1, 2), keepdim=True)
    high = heatmap.amax(dim=(1, 2), keepdim=True)
    spread = high - low
    scaled = t.where(spread > 0, (heatmap - low) / spread.clamp(min=1e-12), t.zeros_like(heatmap))
    kept = scaled >= threshold
    kept = kept & (spread > 0)
    intersection = (kept & mask).sum(dim=(1, 2)).float()
    union = (kept | mask).sum(dim=(1, 2)).float()
    return t.where(union > 0, intersection / union.clamp(min=1), t.zeros_like(union))


if MAIN:
    tests.test_mask_iou(mask_iou)

# %%

def lie_about_the_colour(
    model, scenes: t.Tensor, colour: t.Tensor, shape: t.Tensor, schedule: dict, steps: tuple[int, ...] = (100, 200, 300, 400), seed: int = 0
) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """The colour word's map under a true and a false prompt, on the same noisy scenes: (false_colour, true_maps, false_maps)."""
    generator = t.Generator(device=scenes.device).manual_seed(seed)
    offset = t.randint(1, 4, colour.shape, device=colour.device, generator=generator)  # 1, 2 or 3 colours further on
    false_colour = (colour + offset) % 4
    n_layers = len(model.cross_attention_layers())
    averages = []
    for word in (colour, false_colour):
        total = t.zeros(len(scenes), *scenes.shape[-2:], device=scenes.device)
        for step in steps:
            same_noise = t.Generator(device=scenes.device).manual_seed(seed + step)  # one seed per level, for both prompts
            total += attention_on_scenes(model, scenes, word, shape, step, schedule, same_noise)[:, 1]
        averages.append(total / (len(steps) * n_layers))
    return false_colour, *averages


if MAIN:
    tests.test_lie_about_the_colour(lie_about_the_colour, CrossAttention, make_schedule)

# %%

if MAIN:
    scenes, masks, scene_colour, scene_shape = utils.make_scenes(200, t.Generator(device=device).manual_seed(10), device)
    false_colour, true_maps, false_maps = lie_about_the_colour(tiny, scenes, scene_colour, scene_shape, schedule)
    true_words, false_words = ([utils.COLOUR_NAMES[c] for c in ids] for ids in (scene_colour, false_colour))
    utils.plot_true_and_false_maps(scenes, masks, true_maps, false_maps, true_words, false_words)
    plt.show()

# %%

def map_without_words(scenes: t.Tensor, schedule: dict, steps: tuple[int, ...] = (100, 200, 300, 400), seed: int = 0) -> t.Tensor:
    """How colourful is each place of the noisy scenes? A heat map made without any prompt or network: [batch, 32, 32]."""
    generator = t.Generator(device=scenes.device).manual_seed(seed)
    total = t.zeros_like(scenes)
    for step in steps:
        noise = t.randn(scenes.shape, device=scenes.device, generator=generator)
        total += q_sample(scenes, t.full((len(scenes),), step, device=scenes.device), noise, schedule["alpha_bar"].to(scenes.device))
    smooth = F.avg_pool2d(total / len(steps), kernel_size=3, stride=1, padding=1, count_include_pad=False)
    return smooth.amax(dim=1) - smooth.amin(dim=1)


if MAIN:
    tests.test_map_without_words(map_without_words, make_schedule)

# %%

if MAIN:
    named, grey = masks[:, 0], masks[:, 1]
    rows = {}
    for label, maps in {"true word": true_maps, "false word": false_maps, "no word, no network": map_without_words(scenes, schedule)}.items():
        rows[label] = {
            "coloured object": mask_iou(maps, named),
            "grey object": mask_iou(maps, grey),
            "object of the next scene": mask_iou(maps, named.roll(1, 0)),
        }
    toy_table = pd.DataFrame({label: {k: float(v.mean()) for k, v in row.items()} for label, row in rows.items()}).T
    display(toy_table.round(3))
    highest_true, highest_false = (maps.amax((1, 2)) for maps in (true_maps, false_maps))
    print(f"highest share, on average: true word {float(highest_true.mean()):.2f}, false word {float(highest_false.mean()):.2f}")
    print(f"the true word's is above the false word's in {float((highest_true > highest_false).float().mean()):.0%} of the scenes (guessing would give 50%)")

# %%

HUE_RANGES = {"red": (-20, 10), "yellow": (40, 70), "green": (90, 150), "blue": (200, 260)}  # degrees on the colour wheel


def colour_mask(image: t.Tensor, colour: str, min_saturation: float = 0.5, min_value: float = 0.35) -> t.Tensor:
    """Boolean [H, W] mask of the pixels whose hue is `colour`'s and that are saturated and bright enough."""
    low, high = HUE_RANGES[colour]
    hue, saturation, value = utils.rgb_to_hsv(image)
    if low < 0:  # red wraps around 0 degrees: treat hues above 180 as negative angles
        hue = t.where(hue > 180, hue - 360, hue)
    return (hue >= low) & (hue <= high) & (saturation > min_saturation) & (value > min_value)


if MAIN:
    tests.test_colour_mask(colour_mask)

# %%

MIN_SHARE = 0.005


def word_status(picture: t.Tensor, colour: str) -> str:
    """Was something drawn in this colour? "drawn", "missing" or "unclear", for a [512, 512, 3] picture."""
    if utils.shrink(colour_mask(picture, colour)).float().mean() >= MIN_SHARE:
        return "drawn"
    lenient = colour_mask(picture, colour, min_saturation=0.3, min_value=0.1)
    return "unclear" if utils.shrink(lenient).float().mean() >= MIN_SHARE else "missing"


if MAIN:
    tests.test_word_status(word_status)

# %%

if MAIN:
    words = utils.draw_colour_words(pipe, store, utils.sd_prompts(), (0, 1, 2, 3), word_heatmap, colour_mask, word_status)
    print(pd.Series([word.status for word in words]).value_counts().to_dict(), "of", len(words), "colour words")
    unasked = [word_status(word.picture, colour) for word in words[::2] for colour in HUE_RANGES if colour not in word.prompt.split()]
    print(f'colours that the prompt does not name: {unasked.count("drawn")} of {len(unasked)} are "drawn"')
    missing = [word for word in words if word.status == "missing"]
    print(missing[0])
    utils.show_colour_words(missing)
    plt.show()

# %%

def points_into(heatmap: t.Tensor, mask: t.Tensor) -> bool:
    """Does the brightest spot of a [64, 64] heat map, smoothed over 5 x 5 cells, lie in the mask?"""
    smooth = F.avg_pool2d(heatmap[None, None], kernel_size=5, stride=1, padding=2, count_include_pad=False)
    return bool(mask.flatten()[smooth.argmax()])


def where_maps_point(words: list) -> pd.DataFrame:
    """One row per drawn word (target: its own mask) and per missing word whose rival was drawn (target: the rival's mask)."""
    rows = []
    for word in words:
        if word.status == "drawn":
            target = word.mask
        elif word.status == "missing" and word.rival.status == "drawn":
            target = word.rival.mask
        else:
            continue
        others = [w for w in words if w.colour == word.colour and w.prompt != word.prompt and w.seed != word.seed]
        rows.append({
            "prompt": word.prompt,
            "seed": word.seed,
            "colour": word.colour,
            "status": word.status,
            "own map": float(points_into(word.heatmap, target)),
            "other pictures": np.mean([points_into(w.heatmap, target) for w in others]),
            "highest share": float(word.heatmap.max()) / utils.N_TABLES,
        })
    return pd.DataFrame(rows)


if MAIN:
    tests.test_points_into(points_into)
    tests.test_where_maps_point(where_maps_point, points_into)

# %%

if MAIN:
    pointing = where_maps_point(words)
    judged = [word for word in words if word.status == "drawn" or (word.status == "missing" and word.rival.status == "drawn")]  # the same words, in the same order
    targets = [word.mask if word.status == "drawn" else word.rival.mask for word in judged]
    pointing.insert(6, "no word", [float(points_into(utils.colourful_places(word.picture), target)) for word, target in zip(judged, targets)])
    table = pointing.groupby("status")[["own map", "other pictures", "no word", "highest share"]].mean()
    table.insert(0, "words", pointing.groupby("status").size())
    display(table.round(3))
    pointing["gap"] = pointing["own map"] - pointing["other pictures"]
    for status, part in pointing.groupby("status"):
        mean, low, high = utils.bootstrap_by_prompt(part, "gap")
        print(f"{status:8s} own map - other pictures = {mean:+.2f}, 95% interval {low:+.2f} to {high:+.2f}; by seed {part.groupby('seed')['gap'].mean().round(2).tolist()}")
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for x, status in enumerate(("drawn", "missing")):
        part = pointing[pointing.status == status]
        for offset, column, shade in ((-0.26, "own map", utils.BLUE), (0, "other pictures", utils.GREY), (0.26, "no word", "#d9c27a")):
            mean, low, high = utils.bootstrap_by_prompt(part, column)
            axes[0].bar(x + offset, mean, width=0.24, color=shade, label={"no word": "a map that can't read"}.get(column, column) if x == 0 else None)
            axes[0].errorbar(x + offset, mean, yerr=[[mean - low], [high - mean]], color="black", capsize=3, lw=1)
        spread = np.random.default_rng(0).uniform(-0.12, 0.12, len(part))
        axes[1].scatter(x + spread, part["highest share"], s=22, alpha=0.7, color=utils.BLUE if status == "drawn" else utils.ORANGE)
    axes[0].set(ylim=(0, 1.2), ylabel="share of maps that point into the target", title="Where does the map point?")
    axes[0].set_xticks([0, 1], ["drawn words,\ntarget: own colour", "missing words,\ntarget: the other word's colour"])
    axes[0].legend(fontsize=8.5, loc="upper center", ncols=3)
    axes[1].set(ylabel="highest share in the map", title="How bright is it before stretching?", ylim=(0, None))
    axes[1].set_xticks([0, 1], ["drawn words", "missing words"])
    plt.show()

# %%

def remove_word(prompt: str, word: str) -> str:
    """The prompt without the first occurrence of the whole word `word`."""
    words = prompt.split(" ")
    if word not in words:
        return prompt
    words.remove(word)  # removes the first equal element
    return " ".join(words)


if MAIN:
    tests.test_remove_word(remove_word)

# %%

def change_map(before: t.Tensor, after: t.Tensor, size: int = 64) -> t.Tensor:
    """Mean absolute difference between two [H, W, 3] pictures in each cell of a size x size grid."""
    difference = (after - before).abs().mean(dim=-1)
    return F.avg_pool2d(difference[None, None], (before.shape[0] // size, before.shape[1] // size))[0, 0]


def agreement(heatmap: t.Tensor, change: t.Tensor) -> float:
    """Pearson correlation between two maps, over their cells."""
    a, b = heatmap - heatmap.mean(), change - change.mean()
    norms = a.norm() * b.norm()
    return float((a * b).sum() / norms) if norms > 1e-12 else 0.0


if MAIN:
    tests.test_change_map(change_map)
    tests.test_agreement(agreement)

# %%

if MAIN:
    drawn = [word for word in judged if word.status == "drawn"]
    deleted = utils.redraw(pipe, store, judged, lambda word: dict(prompt=remove_word(word.prompt, word.colour)), "without the word")
    
    fig, axes = plt.subplots(2, 4, figsize=(9.5, 5))
    for row, word in zip(axes, (drawn[0], next(word for word in judged if word.status == "missing"))):
        after = deleted[word.key]
        for ax, image, title in zip(
            row,
            (word.picture, word.heatmap, after, change_map(word.picture, after)),
            (word.prompt.split(",")[0], f'map of "{word.colour}" ({word.status})', f'same noise, no "{word.colour}"', "where it changed"),
        ):
            ax.imshow(image, cmap="inferno")
            ax.set_title(title, fontsize=8.5)
            ax.axis("off")
    plt.tight_layout()
    plt.show()

# %%

def own_against_rival(words: list, after: dict) -> pd.DataFrame:
    """How well four maps agree with the change that deleting each word caused, and the paired difference own - rival."""
    rows = []
    for word in words:
        change = change_map(word.picture, after[word.key])
        others = [w for w in words if w.colour == word.colour and w.prompt != word.prompt and w.seed != word.seed]
        row = {
            "prompt": word.prompt,
            "seed": word.seed,
            "colour": word.colour,
            "status": word.status,
            "own": agreement(word.heatmap, change),
            "rival": agreement(word.rival.heatmap, change),
            "other pictures": np.mean([agreement(w.heatmap, change) for w in others]),
            "colour mask": agreement(word.mask.float(), change),
        }
        row["own - rival"] = row["own"] - row["rival"]
        rows.append(row)
    return pd.DataFrame(rows)


if MAIN:
    tests.test_own_against_rival(own_against_rival, change_map, agreement)

# %%

if MAIN:
    scored = own_against_rival(judged, deleted)
    scored["average change"] = [float(change_map(word.picture, deleted[word.key]).mean()) for word in judged]
    scored["group"] = [word.status + (", rival drawn" if word.rival.status == "drawn" else ", rival not drawn") for word in judged]
    groups = scored.groupby("group")
    table = groups[["own", "rival", "other pictures", "colour mask", "average change"]].mean()
    table.insert(0, "words", groups.size())
    display(table.round(3))
    for group, part in groups:
        mean, low, high = utils.bootstrap_by_prompt(part, "own - rival")
        print(f"{group:24s} own - rival = {mean:+.2f}, 95% interval {low:+.2f} to {high:+.2f}; own map ahead in {float((part['own - rival'] > 0).mean()):.0%}")
        print(f"{'':24s} by seed {part.groupby('seed')['own - rival'].mean().round(2).tolist()}")
    
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for status, shade in (("drawn", utils.BLUE), ("missing", utils.ORANGE)):
        part = scored[scored.group == f"{status}, rival drawn"]
        ax.scatter(part["rival"], part["own"], s=24, alpha=0.75, color=shade, label=f"{status} words (rival drawn)")
    ax.axline((0, 0), slope=1, color="black", ls=":", lw=1)
    ax.set(xlabel="agreement of the rival word's map", ylabel="agreement of the word's own map", title="Whose map knows where the deletion acts?", xlim=(-0.5, 1), ylim=(-0.5, 1))
    ax.legend(loc="lower right")
    plt.show()

# %%

if MAIN:
    def from_another_picture(word):
        """The first map of the same colour word from a picture with another prompt and another seed."""
        return next(w.heatmap for w in words if w.colour == word.colour and w.prompt != word.prompt and w.seed != word.seed)
    
    
    changes = {word.key: change_map(word.picture, deleted[word.key]) for word in drawn}
    held_out = utils.held_out_agreement(drawn, changes, {
        "colour mask alone": lambda word: [word.mask],
        "mask + own map": lambda word: [word.mask, word.heatmap],
        "mask + rival's map": lambda word: [word.mask, word.rival.heatmap],
        "mask + map from another picture": lambda word: [word.mask, from_another_picture(word)],
    })
    for name in held_out.columns[2:]:
        held_out["gain"] = held_out[name] - held_out["colour mask alone"]
        mean, low, high = utils.bootstrap_by_prompt(held_out, "gain")
        print(f"{name:32s} agreement {held_out[name].mean():.3f}, gain {mean:+.3f}, 95% interval {low:+.3f} to {high:+.3f}")

# %%

def block_looks(scores: t.Tensor, positions: list[int]) -> t.Tensor:
    """Attention shares [heads, cells, tokens] when no cell may look at the tokens in `positions`."""
    blocked = scores.clone()
    blocked[..., positions] = -float("inf")
    return blocked.softmax(dim=-1)


if MAIN:
    tests.test_block_looks(block_looks)

# %%

if MAIN:
    store.block_looks = block_looks
    two_seeds = [word for word in drawn if word.seed < 2]
    blocked = utils.redraw(pipe, store, two_seeds, lambda word: dict(blocked=[word.position]), "looks blocked")
    first_a = utils.redraw(pipe, store, two_seeds, lambda word: dict(blocked=[1]), "looks at 'a' blocked")
    
    one_each = [next(word for word in two_seeds if word.colour == colour) for colour in HUE_RANGES]
    utils.show_blocked_words(one_each, {"word deleted": deleted, "word there,\nlooks blocked": blocked})
    plt.show()

# %%

if MAIN:
    def survives(word, after: dict) -> bool:
        return word_status(after[word.key], word.colour) == "drawn"
    
    
    survivors = pd.DataFrame({
        label: {colour: sum(survives(word, after) for word in two_seeds if word.colour == colour) for colour in HUE_RANGES}
        for label, after in {"word deleted": deleted, "looks at the word blocked": blocked, "looks at the first 'a' blocked": first_a}.items()
    }).T
    survivors["all"] = survivors.sum(axis=1)
    survivors.loc["(words)"] = [sum(word.colour == colour for word in two_seeds) for colour in HUE_RANGES] + [len(two_seeds)]
    print("How many of the colours are still drawn?")
    display(survivors)

# %%

if MAIN:
    text = drawn[0].prompt
    names = ["(start)", *(token.removesuffix("</w>") for token in pipe.tokenizer.tokenize(text)), "(end)", "(padding)"]
    one, two = (utils.embed(pipe, text.replace(drawn[0].colour, colour, 1)).float() for colour in ("red", "blue"))
    change = 1 - F.cosine_similarity(one, two, dim=-1)[: len(names)].cpu()
    utils.plot_who_knows(names, change, 'How much each token\'s vector changes when "red" becomes "blue"')
    plt.show()

# %%

def swap_tokens(base: t.Tensor, donor: t.Tensor, positions: list[int]) -> t.Tensor:
    """`base` with the vectors at `positions` taken from `donor`: [77, 768]."""
    out = base.clone()
    out[positions] = donor[positions]
    return out


if MAIN:
    tests.test_swap_tokens(swap_tokens)

# %%

def who_wins(words: list, mixture_1: dict, mixture_2: dict) -> pd.DataFrame:
    """Two rows per word: whose colour is drawn when the word's own token and the other tokens contradict each other?"""
    rows = []
    for word in words:
        second = utils.second_colour(word)
        for number, after, own, others in ((1, mixture_1, word.colour, second), (2, mixture_2, second, word.colour)):
            picture = after[word.key]
            drawn = {colour: float(word_status(picture, colour) == "drawn") for colour in (own, others, word.rival.colour)}
            rows.append({
                "prompt": word.prompt,
                "seed": word.seed,
                "mixture": number,
                "own token": drawn[own],
                "other tokens": drawn[others],
                "other word": drawn[word.rival.colour] if word.rival.status == "drawn" else np.nan,
            })
    return pd.DataFrame(rows)


if MAIN:
    tests.test_who_wins(who_wins)

# %%

if MAIN:
    def mixtures(word) -> tuple[t.Tensor, t.Tensor]:
        """Mixture 1 (own token: first colour, the others: second colour) and mixture 2 (the other way round)."""
        first, second = utils.embed(pipe, word.prompt), utils.embed(pipe, utils.second_prompt(word))
        return swap_tokens(second, first, [word.position]), swap_tokens(first, second, [word.position])
    
    
    second_pictures = utils.redraw(pipe, store, drawn, lambda word: dict(prompt=utils.second_prompt(word)), "second prompt")
    mixture_1, own_token_maps = utils.redraw(pipe, store, drawn, lambda word: dict(embedding=mixtures(word)[0]), "mixture 1", word_heatmap)
    mixture_2 = utils.redraw(pipe, store, drawn, lambda word: dict(embedding=mixtures(word)[1]), "mixture 2")
    contest = who_wins(drawn, mixture_1, mixture_2)
    one, two = (contest[contest["mixture"] == number].reset_index(drop=True) for number in (1, 2))
    
    winners = {"The other tokens win": one["other tokens"] > one["own token"], "The word's own token wins": one["own token"] > one["other tokens"]}
    examples = {f"{title} (the first of {sum(won)} such pictures out of {len(one)})": drawn[int(won.argmax())] for title, won in winners.items() if won.any()}
    
    # Mixture 1, where the others win: what does the losing token look at?
    losers = []
    for word, won in zip(drawn, winners["The other tokens win"]):
        if won:
            target = utils.shrink(colour_mask(mixture_1[word.key], utils.second_colour(word)))
            others = [w for w in drawn if w.colour == word.colour and w.prompt != word.prompt and w.seed != word.seed]
            own = float(points_into(own_token_maps[word.key], target))
            losers.append({"prompt": word.prompt, "own map": own, "other pictures": np.mean([points_into(own_token_maps[w.key], target) for w in others])})
    losers = pd.DataFrame(losers)
    utils.plot_contest(examples, second_pictures, mixture_1, own_token_maps, contest, losers)
    plt.show()
    
    for number, part in contest.groupby("mixture"):
        won, lost = (int((part[a] > part[b]).sum()) for a, b in (("other tokens", "own token"), ("own token", "other tokens")))
        both, kept = int((part["own token"] * part["other tokens"]).sum()), part["other word"].dropna()
        print(f"mixture {number}: only the others' colour {won}, only the own token's colour {lost}, both {both}, neither {len(part) - won - lost - both}")
        print(f"    control: the prompt's other colour word keeps its colour in {int(kept.sum())} of {len(kept)}")
    one["difference"] = two["other tokens"] - one["own token"]  # the same colour for the same word, brought in by the others or by its own token
    mean, low, high = utils.bootstrap_by_prompt(one, "difference")
    print(f"the first colour is drawn in {two['other tokens'].mean():.0%} if the others bring it, and in {one['own token'].mean():.0%} if its own token does")
    print(f"difference {mean:+.2f}, 95% interval {low:+.2f} to {high:+.2f}; by seed {one.groupby('seed')['difference'].mean().round(2).tolist()}")
    print("    by colour", one["difference"].groupby([word.colour for word in drawn]).mean().round(2).to_dict())
    before = [word_status(second_pictures[word.key], word.colour) == "drawn" for word in drawn]
    agreed = [word_status(second_pictures[word.key], utils.second_colour(word)) == "drawn" for word in drawn]
    chance = [word_status(word.picture, utils.second_colour(word)) == "drawn" for word in drawn]
    print(f"without any swap: the second prompt gives the first colour in {np.mean(before):.0%} and the second in {np.mean(agreed):.0%}; the first prompt gives the second colour in {np.mean(chance):.0%}")
    nearer = [(mixture_1[w.key] - second_pictures[w.key]).abs().mean() < (mixture_1[w.key] - w.picture).abs().mean() for w in drawn]
    print(f"pixel by pixel, mixture 1 is closer to the picture of the second prompt than to that of the first in {sum(nearer)} of {len(nearer)}")
    losers["gap"] = losers["own map"] - losers["other pictures"]
    mean, low, high = utils.bootstrap_by_prompt(losers, "gap")
    print(f"where the others win, the losing token's map points at the winner's colour in {losers['own map'].mean():.0%} of {len(losers)} pictures")
    print(f"    maps from other pictures: {losers['other pictures'].mean():.0%}; gap {mean:+.2f}, 95% interval {low:+.2f} to {high:+.2f}")

# %%

if MAIN:
    MY_PROMPT = "a red ball next to a yellow cube, simple flat illustration on a white background"
    MY_WORD, MY_SEED = "cube", 0
    
    before = utils.to_pixels(utils.generate(pipe, store, MY_PROMPT, MY_SEED))
    my_positions = utils.token_positions(pipe, MY_PROMPT, MY_WORD)
    panels = {"your picture": before, f'map of "{MY_WORD}"': word_heatmap(store.tables(), my_positions, 64)}
    without = MY_PROMPT.replace(",", " ,")  # CLIP reads "cube ," and "cube," as the same two tokens
    while MY_WORD in without.split(" "):  # the map and the block cover every occurrence of the word, so delete them all
        without = remove_word(without, MY_WORD)
    panels[f'"{MY_WORD}" deleted'] = utils.generate(pipe, store, without, MY_SEED)
    panels[f'looks at "{MY_WORD}" blocked'] = utils.generate(pipe, store, MY_PROMPT, MY_SEED, blocked=my_positions)
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 3))
    for ax, (title, image) in zip(axes, panels.items()):
        ax.imshow(image, cmap="inferno")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.show()

# %%

if MAIN:
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
    }
    my_reasons = {  # one sentence each: which result from this lesson are you relying on?
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
    }

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz
    
    quiz = Quiz({
        "Q1": Interval("a", points=3),
        "Q2": Interval("e", points=3),
        "Q3": Interval("b", points=3),
        "Q4": Interval("c", points=4),
        "Q5": Interval("d", points=3),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    from contextlib import contextmanager
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    class BlockedCrossAttention(CrossAttention):
        """Your cross-attention, but no cell of the prompt half may look at the colour word."""
    
        def forward(self, x: t.Tensor, text: t.Tensor) -> t.Tensor:
            batch, cells, dim = x.shape
            q, k, v = (
                layer(inputs).view(batch, -1, self.heads, dim // self.heads).transpose(1, 2)
                for layer, inputs in ((self.to_q, x), (self.to_k, text), (self.to_v, text))
            )
            scores = q @ k.transpose(-1, -2) / math.sqrt(dim // self.heads)
            half = batch // 2  # guidance runs the prompt half first, then the "no word" half
            with_prompt = block_looks(scores[:half].flatten(0, 1), [1]).unflatten(0, (half, self.heads))
            shares = t.cat([with_prompt, scores[half:].softmax(dim=-1)])
            return self.to_out((shares @ v).transpose(1, 2).reshape(batch, cells, dim))
    
    
    @contextmanager
    def colour_word_blocked(model):
        """Inside this block, every cross-attention layer of the toy uses `BlockedCrossAttention`."""
        layers = list(model.cross_attention_layers().values())
        original = type(layers[0])
        try:
            for layer in layers:
                layer.__class__ = BlockedCrossAttention
            yield
        finally:
            for layer in layers:
                layer.__class__ = original
    
    
    @t.no_grad()
    def ddim_without_correction(model, colour, shape, schedule, steps: int, guidance: float, generator) -> t.Tensor:
        """Your DDIM sampler without step 3: it jumps with the clipped guess and the old noise estimate."""
        alpha_bar = schedule["alpha_bar"].to(colour.device)
        timesteps = t.linspace(schedule["T"], 0, steps + 1).round().long().tolist()
        x = t.randn(len(colour), 3, utils.IMAGE_SIZE, utils.IMAGE_SIZE, device=colour.device, generator=generator)
        for now, nxt in zip(timesteps[:-1], timesteps[1:]):
            eps = predict_noise(model, x, t.full((len(x),), now, device=x.device), colour, shape, guidance)
            guess = ((x - (1 - alpha_bar[now]).sqrt() * eps) / alpha_bar[now].sqrt()).clamp(-1, 1)
            x = alpha_bar[nxt].sqrt() * guess + (1 - alpha_bar[nxt]).sqrt() * eps
        return x.clamp(-1, 1)
    
    
    quiz_colour, quiz_shape = (t.arange(96) % 4).to(device), ((t.arange(96) // 4) % 3).to(device)
    
    
    def share_present(images: t.Tensor) -> float:
        """Share of the 96 pictures with one solid patch of the prompted colour, as in Part 2."""
        return float(utils.solid_patch(images, quiz_colour).float().mean())
    
    
    def share_any_colour(images: t.Tensor) -> float:
        """Share of the pictures with a solid patch of any of the four colours, asked for or not."""
        return float(t.stack([utils.solid_patch(images, t.full_like(quiz_colour, c)) for c in range(4)]).any(0).float().mean())
    
    
    def five_seeds(sampler, score=share_present) -> list[float]:
        return [score(sampler(t.Generator(device=device).manual_seed(seed))) for seed in range(5)]
    
    
    # Q1 and Q4: the toy's sampler
    q1_plain = five_seeds(lambda g: ddim_sample(tiny, quiz_colour, quiz_shape, schedule, 10, 3.0, g))
    with colour_word_blocked(tiny):
        q1 = five_seeds(lambda g: ddim_sample(tiny, quiz_colour, quiz_shape, schedule, 10, 3.0, g))
        q1_any = five_seeds(lambda g: ddim_sample(tiny, quiz_colour, quiz_shape, schedule, 10, 3.0, g), share_any_colour)
    q4_ten, q4 = (five_seeds(lambda g: ddim_without_correction(tiny, quiz_colour, quiz_shape, schedule, n, 3.0, g)) for n in (10, 50))
    q4_corrected = five_seeds(lambda g: ddim_sample(tiny, quiz_colour, quiz_shape, schedule, 50, 3.0, g))
    q4_guidance_1 = five_seeds(lambda g: ddim_without_correction(tiny, quiz_colour, quiz_shape, schedule, 50, 1.0, g))
    
    
    # Q2: scenes without the coloured object
    def share_in_object_half(seed: int, erase: bool, read: bool = True) -> float:
        """Share of 200 scenes whose colour map is brightest in the half where the coloured object is (or was). With read=False: "take the darker half"."""
        scenes, masks, colour, shape = utils.make_scenes(200, t.Generator(device=device).manual_seed(10 + seed), device)
        if erase:
            scenes = t.where(masks[:, :1], 2 * utils.BACKGROUND - 1, scenes)
        _, maps, _ = lie_about_the_colour(tiny, scenes, colour, shape, schedule, seed=seed)
        peak_on_left = maps.flatten(1).argmax(dim=1) % 32 < 16
        if not read:
            generator = t.Generator(device=device).manual_seed(seed)
            noisy = 0
            for step in (100, 200, 300, 400):
                noise = t.randn(scenes.shape, device=device, generator=generator)
                noisy = noisy + q_sample(scenes, t.full_like(colour, step), noise, schedule["alpha_bar"].to(device))
            left, right = (noisy[..., half].mean((1, 2, 3)) for half in (slice(0, 16), slice(16, 32)))
            peak_on_left = left < right
        object_on_left = masks[:, 0, :, :16].sum((1, 2)) > masks[:, 0, :, 16:].sum((1, 2))
        return float((peak_on_left == object_on_left).float().mean())
    
    
    q2_drawn, q2 = ([share_in_object_half(seed, erase) for seed in range(5)] for erase in (False, True))
    q2_cannot_read = [share_in_object_half(seed, erase=True, read=False) for seed in range(5)]
    
    # Q3 and Q5: Stable Diffusion with more tokens blocked
    q3_pictures = {
        "B": utils.redraw(pipe, store, drawn, lambda word: dict(blocked=list(range(1, word.position + 1))), "word and before"),
        "C": utils.redraw(pipe, store, drawn, lambda word: dict(blocked=list(range(word.position, 2 * word.position))), "word and behind"),
    }
    other_seeds = [word for word in drawn if word.seed >= 2]
    q3_pictures["word alone"] = blocked | utils.redraw(pipe, store, other_seeds, lambda word: dict(blocked=[word.position]), "word alone, seeds 2 and 3")
    
    
    def q3_share(name: str, **only) -> float:
        """Share of the drawn colours that survive under B, C or with the word alone blocked, e.g. only for the words with seed=0."""
        chosen = [word for word in drawn if all(getattr(word, field) == value for field, value in only.items())]
        return float(np.mean([survives(word, q3_pictures[name]) for word in chosen]))
    
    
    q3 = q3_share("C") - q3_share("B")
    q3_by_seed = [q3_share("C", seed=seed) - q3_share("B", seed=seed) for seed in range(4)]
    
    missing_words = [word for word in judged if word.status == "missing"]
    q5 = float(np.mean([points_into(word.noun_heatmap, word.rival.mask) for word in missing_words]))
    q5_base = float(np.mean([points_into(word.heatmap, word.rival.mask) for word in missing_words]))
    for name, value in {
        "Q1: blocked": q1, "    any of the four colours": q1_any, "    not blocked": q1_plain, "Q2: erased": q2, "    drawn": q2_drawn, "    erased, darker half": q2_cannot_read, "Q4: 50 steps, no correction": q4, "    10 steps": q4_ten,
        "    50 steps, corrected": q4_corrected, "    50 steps, guidance 1": q4_guidance_1,
    }.items():
        print(f"{name:28s} five seeds: {[round(v, 2) for v in value]}")
    print(f"Q3: C - B = {q3:+.2f}, by seed {[round(value, 2) for value in q3_by_seed]}")
    for name in q3_pictures:
        print(f"    {name}: {q3_share(name):.2f} survive, by position in the prompt", {position: round(q3_share(name, position=position), 2) for position in (2, 7)})
    q5_by_seed = [np.mean([points_into(word.noun_heatmap, word.rival.mask) for word in missing_words if word.seed == seed]) for seed in range(4)]
    print(f"Q5: object words {q5:.3f}, colour words {q5_base:.3f} ({len(missing_words)} words); object words by seed {[round(float(v), 2) for v in q5_by_seed]}")
    utils.plot_quiz_runs({
        "Q1: colour present (toy)": {"not blocked": np.mean(q1_plain), "blocked": np.mean(q1)},
        "Q2: brightest in that half (toy)": {"object there": np.mean(q2_drawn), "erased": np.mean(q2)},
        "Q3: colour survives": {"word alone": q3_share("word alone"), "B: + before": q3_share("B"), "C: + behind": q3_share("C")},
        "Q4: colour present (toy)": {"with step 3": np.mean(q4_corrected), "without, 10 steps": np.mean(q4_ten), "without, 50 steps": np.mean(q4)},
        "Q5: points at the other colour": {"colour word": q5_base, "object word": q5},
    })
    plt.show()
    
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.35, 0.5, 0.65, 0.9], "Q2": [0.15, 0.4, 0.6, 0.85], "Q3": [-0.6, -0.05, 0.05, 0.6], "Q4": [0.15, 0.35, 0.65, 0.85], "Q5": [0.15, 0.35, 0.55, 0.95]}
    for name, value in {"Q1": np.mean(q1), "Q2": np.mean(q2), "Q3": q3, "Q4": np.mean(q4), "Q5": q5}.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, the run says {letter} ({value:.4g})"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%
