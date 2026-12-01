# %%


MAIN = __name__ == "__main__"

# %%

import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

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

def make_schedule(T: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> dict:
    """The noise schedule: betas [T], alphas [T] and alpha_bar [T + 1] (alpha_bar[0] = 1 means 'no noise yet')."""
    betas = t.linspace(beta_start, beta_end, T)
    alphas = 1 - betas
    alpha_bar = t.cat([t.ones(1), t.cumprod(alphas, dim=0)])
    return {"betas": betas, "alphas": alphas, "alpha_bar": alpha_bar, "T": T}


if MAIN:
    tests.test_make_schedule(make_schedule)

# %%

def q_sample(x0: t.Tensor, t: t.Tensor, noise: t.Tensor, alpha_bar: t.Tensor) -> t.Tensor:
    """Noise images x0 [batch, 3, H, W] to the integer steps t [batch]."""
    a = alpha_bar[t].view(-1, 1, 1, 1)
    return a.sqrt() * x0 + (1 - a).sqrt() * noise


if MAIN:
    tests.test_q_sample(q_sample, make_schedule)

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

def diffusion_loss(model, x0: t.Tensor, colour: t.Tensor, shape: t.Tensor, schedule: dict, generator: t.Generator | None = None) -> t.Tensor:
    """Mean-squared error between the noise added to x0 at a random step and the model's guess of it."""
    steps = t.randint(1, schedule["T"] + 1, (x0.shape[0],), device=x0.device, generator=generator)
    noise = t.randn(x0.shape, device=x0.device, generator=generator)
    x_t = q_sample(x0, steps, noise, schedule["alpha_bar"].to(x0.device))
    return F.mse_loss(model(x_t, steps, colour, shape), noise)


if MAIN:
    tests.test_diffusion_loss(diffusion_loss, make_schedule)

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
        self.attn = None  # filled in by forward: the attention probabilities, kept for Part 2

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


if MAIN:
    tests.test_train_tiny_ddpm(train_tiny_ddpm, make_schedule)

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
    fig, ax = plt.subplots(figsize=(7, 3.5))
    smooth = np.convolve(losses, np.ones(50) / 50, mode="valid")
    ax.plot(smooth)
    ax.set(yscale="log", xlabel="training step", ylabel="noise-prediction loss (50-step mean)", title="Training the tiny diffusion model")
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


if MAIN:
    tests.test_ddpm_sample(ddpm_sample, make_schedule)

# %%

@t.no_grad()
def ddim_sample(
    model, colour: t.Tensor, shape: t.Tensor, schedule: dict, steps: int = 10, guidance: float = 3.0,
    generator: t.Generator | None = None, callback=None,
) -> t.Tensor:
    """Deterministic DDIM (eta = 0) with `steps` jumps from T to 0."""
    dev = colour.device
    alpha_bar = schedule["alpha_bar"].to(dev)
    timesteps = t.linspace(schedule["T"], 0, steps + 1).round().long().tolist()
    x = t.randn(colour.shape[0], 3, utils.IMAGE_SIZE, utils.IMAGE_SIZE, device=dev, generator=generator)
    for i, (now, nxt) in enumerate(zip(timesteps[:-1], timesteps[1:])):
        eps = predict_noise(model, x, t.full((x.shape[0],), now, device=dev), colour, shape, guidance)
        if callback is not None:
            callback(i, now)
        x0_guess = ((x - (1 - alpha_bar[now]).sqrt() * eps) / alpha_bar[now].sqrt()).clamp(-1, 1)
        x = alpha_bar[nxt].sqrt() * x0_guess + (1 - alpha_bar[nxt]).sqrt() * eps
    return x.clamp(-1, 1)


if MAIN:
    tests.test_ddim_sample(ddim_sample, make_schedule)

# %%

if MAIN:
    colour = (t.arange(24) % 4).to(device)
    shape = ((t.arange(24) // 4) % 3).to(device)
    drawn, seconds = {}, {}
    for label, sampler in {
        "DDPM, 1000 steps": lambda g: ddpm_sample(tiny, colour, shape, schedule, 3.0, g),
        "DDIM, 50 steps": lambda g: ddim_sample(tiny, colour, shape, schedule, 50, 3.0, g),
        "DDIM, 10 steps": lambda g: ddim_sample(tiny, colour, shape, schedule, 10, 3.0, g),
    }.items():
        started = time.perf_counter()
        drawn[label] = sampler(t.Generator(device=device).manual_seed(7))
        seconds[label] = time.perf_counter() - started
    utils.plot_sampler_comparison(drawn, colour, shape)
    plt.show()
    rows = []
    for label, images in drawn.items():
        present = utils.palette_pixels(images, colour).sum((1, 2)) >= 20
        rows.append({"sampler": label, "model calls": {"DDPM, 1000 steps": 1000, "DDIM, 50 steps": 50, "DDIM, 10 steps": 10}[label], "seconds": round(seconds[label], 1), "prompted colour present": f"{present.float().mean():.0%}"})
    display(pd.DataFrame(rows))

# %%

def capture_cross_attention(
    model, colour: t.Tensor, shape: t.Tensor, schedule: dict, steps: int = 10, guidance: float = 3.0, generator: t.Generator | None = None,
):
    """Sample with DDIM and record every cross-attention map: returns (images, {(step, layer name): [batch, tokens, h, w]})."""
    layers = model.cross_attention_layers()
    batch = colour.shape[0]
    maps = {}

    def read_attention(step: int, timestep: int) -> None:
        for name, layer in layers.items():
            probs = layer.attn[:batch].mean(1)  # prompt branch (first half of a doubled batch), mean over heads: [batch, pixels, tokens]
            side = math.isqrt(probs.shape[1])
            maps[(step, name)] = probs.transpose(1, 2).reshape(batch, -1, side, side)

    images = ddim_sample(model, colour, shape, schedule, steps, guidance, generator, callback=read_attention)
    return images, maps


if MAIN:
    tests.test_capture_cross_attention(capture_cross_attention, CrossAttention, make_schedule)

# %%

def aggregate_maps(maps: list[t.Tensor], size: int) -> t.Tensor:
    """Upsample each [batch, tokens, h, w] map to size x size and sum them."""
    return sum(F.interpolate(m, size=(size, size), mode="bilinear", align_corners=False) for m in maps)


if MAIN:
    tests.test_aggregate_maps(aggregate_maps)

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

if MAIN:
    N_TOY = 200
    THRESHOLD = 0.5
    
    
    def toy_study(model, seed: int = 2):
        """Draw N_TOY pictures from `model`, record the attention, and score the colour word and the controls (all means are over pictures that drew both objects)."""
        gen = t.Generator(device=device).manual_seed(seed)
        colour = t.randint(0, 4, (N_TOY,), device=device, generator=gen)
        shape = t.randint(0, 3, (N_TOY,), device=device, generator=gen)
        images, maps = capture_cross_attention(model, colour, shape, schedule, steps=10, guidance=3.0, generator=gen)
        heat = aggregate_maps(list(maps.values()), utils.IMAGE_SIZE)  # [N, 3 tokens, 32, 32]
        named = utils.palette_pixels(images, colour)
        distractor = utils.distractor_pixels(images)
        shifts = t.randint(-12, 13, (N_TOY, 2), device=device, generator=gen)
        random_region = t.stack([named[i].roll(tuple(shifts[i].tolist()), (0, 1)) for i in range(N_TOY)])
        usable = (named.sum((1, 2)) >= 20) & (distractor.sum((1, 2)) >= 20)  # both objects were drawn
        scores = {
            "colour word": mask_iou(heat[:, 1], named, THRESHOLD),
            "shape word": mask_iou(heat[:, 2], named, THRESHOLD),
            "start token (control)": mask_iou(heat[:, 0], named, THRESHOLD),
            "colour word vs the distractor (control)": mask_iou(heat[:, 1], distractor, THRESHOLD),
            "colour word vs another picture's object (control)": mask_iou(heat[:, 1], named.roll(1, 0), THRESHOLD),
            "colour word vs a random region (control)": mask_iou(heat[:, 1], random_region, THRESHOLD),
        }
        return SimpleNamespace(images=images, maps=maps, heat=heat, named=named, distractor=distractor, usable=usable, scores=scores)
    
    
    toy = toy_study(tiny)
    images, toy_maps, heat, named, distractor, usable, scores = (getattr(toy, k) for k in ("images", "maps", "heat", "named", "distractor", "usable", "scores"))
    toy_table = pd.DataFrame({k: [float(v[usable].mean())] for k, v in scores.items()}, index=["mean IoU"]).T.round(3)
    print(f"{int(usable.sum())} of {N_TOY} pictures drew both objects; scores are means over those.")
    display(toy_table)
    utils.plot_toy_maps(images, heat, named, distractor, usable)
    plt.show()

# %%

if MAIN:
    layer_names = list(tiny.cross_attention_layers())
    by_layer = {name: float(mask_iou(aggregate_maps([m for (s, n), m in toy_maps.items() if n == name], 32)[:, 1], named, THRESHOLD)[usable].mean()) for name in layer_names}
    by_step = {s: float(mask_iou(aggregate_maps([m for (st, n), m in toy_maps.items() if st == s], 32)[:, 1], named, THRESHOLD)[usable].mean()) for s in range(10)}
    print("colour-word IoU by layer:", {k: round(v, 3) for k, v in by_layer.items()})
    print("colour-word IoU by step:", {k: round(v, 3) for k, v in by_step.items()})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    axes[0].bar(layer_names, list(by_layer.values()), color="#37688c")
    axes[0].axhline(float(scores["colour word vs a random region (control)"][usable].mean()), color="gray", ls=":", label="random region (control)")
    axes[0].set(ylabel="colour word IoU", title="By layer (all 10 steps)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend()
    axes[1].plot(list(by_step), list(by_step.values()), marker="o", color="#37688c")
    axes[1].axhline(float(scores["colour word vs a random region (control)"][usable].mean()), color="gray", ls=":", label="random region (control)")
    axes[1].set(xlabel="DDIM step (0 = pure noise)", ylabel="colour word IoU", title="By step (all 5 layers)")
    axes[1].legend()
    plt.show()

# %%

if MAIN:
    started = time.perf_counter()
    pipe, store = utils.load_sd15(device)
    print(f"loaded Stable Diffusion 1.5 ({utils.SD_REVISION[:8]}) in {time.perf_counter() - started:.0f} s; "
          f"{sum(p.numel() for p in pipe.unet.parameters()) / 1e6:.0f}M UNet parameters")
    prompt = utils.PROMPT_TEMPLATE.format(c1="red", o1="ball", c2="blue", o2="cube")
    tokens = pipe.tokenizer.tokenize(prompt)
    print(prompt)
    print({word: utils.token_positions(pipe, prompt, word) for word in ("red", "ball", "blue", "cube", "a")})
    image = utils.generate(pipe, store, prompt, seed=0)
    layers = store.layer_names()
    print(f"one image: {len(store.calls)} attention maps = {len(layers)} layers x {len(store.calls) // len(layers)} steps; first layer {layers[0]}, last {layers[-1]}")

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

HUE_RANGES = {"red": (-20, 20), "yellow": (40, 70), "green": (90, 150), "blue": (200, 260)}  # degrees on the colour wheel


def colour_mask(image: t.Tensor, colour: str) -> t.Tensor:
    """Boolean [H, W] mask of the saturated, bright pixels whose hue is `colour`'s."""
    low, high = HUE_RANGES[colour]
    hue, saturation, value = utils.rgb_to_hsv(image)
    if low < 0:  # red wraps around 0 degrees: treat hues above 180 as negative angles
        hue = t.where(hue > 180, hue - 360, hue)
    return (hue >= low) & (hue <= high) & (saturation > 0.5) & (value > 0.35)


if MAIN:
    tests.test_colour_mask(colour_mask)

# %%

if MAIN:
    learner = SimpleNamespace(word_heatmap=word_heatmap, colour_mask=colour_mask, mask_iou=mask_iou)
    specs = utils.sd_prompts()
    started = time.perf_counter()
    sd_gens = utils.generate_all(pipe, store, specs, seeds=(0, 1), desc="40 images with attention capture")
    null_gens = utils.generate_null(pipe, store, sd_gens)
    print(f"{len(sd_gens)} images and {len(null_gens)} empty-prompt redraws in {time.perf_counter() - started:.0f} s")
    sd_scores = utils.score_daam(learner, pipe, sd_gens, null_gens)
    sd_summary = utils.summarise(sd_scores)
    drawn = sd_scores[sd_scores.kind == "colour"]
    print(f"{len(drawn)} colour words were drawn as a coloured object (of {2 * len(sd_gens)}); each row below is a mean over those")
    display(sd_summary)

# %%

if MAIN:
    chosen = []
    for g in sd_gens:
        if g.seed == 0 and all(float(colour_mask(g.pixels, c).float().mean()) >= utils.MIN_MASK_FRACTION for c in g.spec["colours"]) and g.spec["colours"][0] not in [c[0] for c in chosen]:
            chosen.append((g.spec["colours"][0], g))
        if len(chosen) == 4:
            break
    utils.plot_daam_examples(learner, pipe, [g for _, g in chosen])
    plt.show()

# %%

if MAIN:
    prompt = "a yellow cone next to a green cube, simple flat illustration on a white background"
    seed = 3
    utils.show_word_maps(learner, pipe, store, prompt, seed)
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

def token_ablation_effect(original: t.Tensor, edited: t.Tensor, colour: str) -> float:
    """The share of the original's `colour` pixels that are gone in the edited image (both [H, W, 3] in [0, 1])."""
    before = colour_mask(original, colour).sum().item()
    after = colour_mask(edited, colour).sum().item()
    return (before - after) / before if before > 0 else 0.0


if MAIN:
    tests.test_token_ablation_effect(token_ablation_effect, colour_mask)

# %%

if MAIN:
    learner.remove_word, learner.token_ablation_effect = remove_word, token_ablation_effect
    opener_prompt = utils.PROMPT_TEMPLATE.format(c1="red", o1="ball", c2="blue", o2="cube")
    opener = next((g for g in sd_gens if g.prompt == opener_prompt and g.seed == 0), None) or utils.generate_all(pipe, store, [dict(prompt=opener_prompt, colours=("red", "blue"), objects=("ball", "cube"))], seeds=(0,))[0]
    edited = t.tensor(np.asarray(utils.generate(pipe, store, remove_word(opener_prompt, "red"), 0, capture=False))).float() / 255
    utils.plot_opener(opener, utils.daam_heatmap(learner, pipe, opener, "red"), edited, "red")
    plt.show()

# %%

if MAIN:
    started = time.perf_counter()
    ablation = utils.run_ablations(learner, pipe, store, sd_gens)
    print(f"{len(sd_gens) * 3} redrawn images in {time.perf_counter() - started:.0f} s")
    by_colour = utils.summarise(ablation[ablation.edit == "colour word"], "colour", "effect")
    by_edit = utils.summarise(ablation, "edit", "effect")
    display(by_colour)
    display(by_edit)

# %%

if MAIN:
    joined = sd_scores[sd_scores.kind == "colour"].merge(ablation[ablation.edit == "colour word"], on=["prompt", "seed", "slot", "colour"])
    r = float(np.corrcoef(joined.iou, joined.effect)[0, 1])
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for colour_name, part in joined.groupby("colour"):
        ax.scatter(part.iou, part.effect, label=colour_name, color={"red": "#c0392b", "green": "#2e8b57", "blue": "#2c5aa0", "yellow": "#d4ac0d"}[colour_name], s=28, alpha=0.85)
    ax.set(xlabel="IoU of the colour word's heat map", ylabel="share of the colour removed with the word", title=f"Attention versus intervention (r = {r:.2f}, n = {len(joined)})", xlim=(0, 1), ylim=(-0.2, 1.05))
    ax.legend()
    plt.show()
    print(f"correlation {r:.2f} over {len(joined)} (image, colour) pairs")

# %%

if MAIN:
    toy_values = {k: v[usable].cpu().numpy() for k, v in scores.items()}
    removal = {"colour": float(ablation[ablation.edit == "colour word"].effect.mean()), "function": float(ablation[ablation.edit == "function word"].effect.mean())}
    utils.plot_signature(toy_values, sd_summary, removal)
    plt.show()

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "C < B = A", from lowest to highest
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

quiz = Quiz({
    "Q1": Interval("d", points=2),
    "Q2": Interval("c", points=3),
    "Q3": Ranking("B < A < C"),
    "Q4": Interval("d", points=4),
    "Q5": Interval("c", points=4),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    started = time.perf_counter()
    # Q1: the tiny model trained for half as many steps
    t.manual_seed(0)
    half_model = utils.TinyUNet(CrossAttention).to(device)
    train_tiny_ddpm(half_model, schedule, steps=TRAIN_STEPS // 2, batch_size=128, lr=1e-3, seed=0)
    half_model.eval()
    half_study = toy_study(half_model)
    q1_value = float(half_study.scores["colour word"][half_study.usable].mean())
    q1_base = float(scores["colour word"][usable].mean())
    print(f"Q1: colour-word IoU of the half-trained toy {q1_value:.3f} (8,000 steps in Part 2: {q1_base:.3f}); pictures with both objects: {int(half_study.usable.sum())}")
    # Q2: attention from the five noisiest steps only
    early = utils.score_daam(learner, pipe, sd_gens, steps=range(5), kinds=("colour",))
    q2_value = float(early.iou.mean())
    q2_base = float(sd_scores[sd_scores.kind == "colour"].iou.mean())
    print(f"Q2: colour-word IoU from steps 0 to 4 only {q2_value:.3f} (all 20 steps in Part 3: {q2_base:.3f}; {len(early)} words)")
    # Q3: attention from one block at a time
    q3_values = {
        letter: float(utils.score_daam(learner, pipe, sd_gens, blocks=(block,), kinds=("colour",)).iou.mean())
        for letter, block in zip("ABC", ("down_blocks", "mid_block", "up_blocks"))
    }
    print("Q3: colour-word IoU from the down, mid and up blocks:", {k: round(v, 3) for k, v in q3_values.items()})
    # Q4: colour-word removal at guidance 3 on the same 40 (prompt, seed) pairs
    low_gens = utils.generate_all(pipe, store, utils.sd_prompts(), seeds=(0, 1), capture=False, guidance=3.0, desc="guidance 3")
    low_ablation = utils.run_ablations(learner, pipe, store, low_gens, guidance=3.0, control=False)
    q4_value = float(low_ablation.effect.mean())
    q4_base = float(ablation[ablation.edit == "colour word"].effect.mean())
    print(f"Q4: colour removed with its word at guidance 3: {q4_value:.3f} (guidance 7.5, same prompts: {q4_base:.3f}; {len(low_ablation)} colour words drawn, against {len(ablation[ablation.edit == 'colour word'])} at guidance 7.5)")
    # Q5: three-object prompts
    three = utils.generate_all(pipe, store, utils.three_object_prompts(), seeds=(0,), desc="three objects")
    q5_scores = utils.score_daam(learner, pipe, three, kinds=("colour",))
    q5_value = float(q5_scores.iou.mean())
    print(f"Q5: colour-word IoU with three objects {q5_value:.3f} ({len(q5_scores)} words drawn of {3 * len(three)})")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    utils.plot_quiz_runs(
        q1={"8,000 steps": q1_base, "4,000 steps": q1_value},
        q2={"all 20 steps": q2_base, "steps 0-4": q2_value},
        q3={"down": q3_values["A"], "mid": q3_values["B"], "up": q3_values["C"]},
        q4={"guidance 7.5": q4_base, "guidance 3": q4_value},
        q5={"two objects": q2_base, "three objects": q5_value},
    )
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.3, 0.5, 0.6, 0.7], "Q2": [0.2, 0.35, 0.5, 0.65], "Q4": [0.3, 0.5, 0.7, 0.9], "Q5": [0.2, 0.35, 0.5, 0.65]}
    measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert Ranking.from_values(q3_values, eps=0.05).key_text == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3_values, eps=0.05).key_text}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
    if t.cuda.is_available():
        print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")

# %%
