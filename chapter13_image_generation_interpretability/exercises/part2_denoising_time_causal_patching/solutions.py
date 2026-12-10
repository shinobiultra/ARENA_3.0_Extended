# %%


MAIN = __name__ == "__main__"

# %%

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython import get_ipython
from IPython.display import display
from torch import Tensor, nn

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter13_image_generation_interpretability.exercises.part2_denoising_time_causal_patching import tests, utils
from chapter13_image_generation_interpretability.exercises.part2_denoising_time_causal_patching.utils import (
    N_STEPS, IMAGE_SIZE, ActivationCache, ActivationPatch, SD15Patch, SD15Trajectory, PlantedDenoiser, UnplantedDenoiser,
    make_schedule, render_object_world, q_sample, all_labels, toy_pairs,
)

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")

# %%

if MAIN:
    labels = all_labels()
    t.manual_seed(0)
    planted = PlantedDenoiser()
    losses = utils.train_denoiser(planted, steps=350, device=device, desc="training the planted denoiser")
    planted.eval()
    schedule = make_schedule(device=device)
    print(f"loss at the start {np.mean(losses[:25]):.3f}, at the end {np.mean(losses[-25:]):.4f}")

# %%

def register_activation_cache(model: nn.Module, cache: ActivationCache) -> list:
    """Hook every layer in `model.layer_names` so each call saves a detached copy under (cache.step, layer name)."""
    handles = []
    for name in model.layer_names:

        def save(_module, _inputs, output, layer_name=name):
            cache.values[(cache.step, layer_name)] = output.detach().clone()

        handles.append(model.patch_layer(name).register_forward_hook(save))
    return handles
if MAIN:
    tests.test_register_activation_cache(register_activation_cache)

# %%

def make_activation_replacement_hook(donor: Tensor, channels: Tensor | None, mask: Tensor):
    """A forward hook that replaces `channels` of a layer's output with the donor's, inside `mask` only."""
    mask = mask.bool()
    if mask.ndim == 2:
        mask = mask[None]

    def replace(_module, _inputs, output):
        selected = t.arange(output.shape[1], device=output.device) if channels is None else channels.long().to(output.device)
        patched = output.clone()
        inside = mask.to(output.device)[:, None].expand(-1, len(selected), -1, -1)
        patched[:, selected] = t.where(inside, donor[:, selected].to(output), output[:, selected])
        return patched

    return replace
if MAIN:
    tests.test_make_activation_replacement_hook(make_activation_replacement_hook)

# %%

@t.inference_mode()
def denoise_trajectory(model, labels, noise, schedule, *, cache=None, patch=None):
    """Deterministic sampling from `noise` in N_STEPS model calls, optionally caching activations or patching one call."""
    x = noise.clone()
    handles = register_activation_cache(model, cache) if cache is not None else []
    try:
        for step in range(N_STEPS, 0, -1):
            steps = t.full((len(labels),), step, device=x.device, dtype=t.long)
            if cache is not None:
                cache.step = step
            patch_handle = None
            if patch is not None and step == patch.step:
                hook = make_activation_replacement_hook(patch.donor, patch.channels, patch.mask)
                patch_handle = model.patch_layer(patch.layer).register_forward_hook(hook)
            x0 = model(x, steps, labels).clamp(-1, 1)
            if patch_handle is not None:
                patch_handle.remove()
            if step == 1:
                x = x0
            else:
                a, a_prev = schedule.alpha_bars[step], schedule.alpha_bars[step - 1]
                eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
                x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
    finally:
        for handle in handles:
            handle.remove()
    return x.clamp(-1, 1)
if MAIN:
    tests.test_denoise_trajectory(denoise_trajectory)

# %%

def regional_causal_metric(clean: Tensor, corrupt: Tensor, patched: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Per image: recovery (0 = the corrupt image, 1 = the clean one, inside the mask) and RMS change outside the mask."""
    inside = mask[:, None].expand_as(clean).float()
    outside = 1 - inside
    corrupt_error = ((corrupt - clean).square() * inside).sum((1, 2, 3))
    patched_error = ((patched - clean).square() * inside).sum((1, 2, 3))
    recovery = (corrupt_error - patched_error) / corrupt_error.clamp_min(1e-8)
    outside_change = (((patched - corrupt).square() * outside).sum((1, 2, 3)) / outside.sum((1, 2, 3)).clamp_min(1)).sqrt()
    return recovery, outside_change
if MAIN:
    tests.test_regional_causal_metric(regional_causal_metric)

# %%

def causal_patch_sweep(model, clean_labels, corrupt_labels, noise, schedule):
    """Patch every (layer, call) from the clean run into the corrupt one, then run the controls at the best place."""
    clean_image, mask = render_object_world(clean_labels)
    clean_cache = ActivationCache()
    denoise_trajectory(model, clean_labels, noise, schedule, cache=clean_cache)
    corrupt_image = denoise_trajectory(model, corrupt_labels, noise, schedule)

    def patched_recovery(layer, step, donor_cache=clean_cache, patch_mask=mask):
        patch = ActivationPatch(layer, step, donor_cache.values[(step, layer)], patch_mask)
        image = denoise_trajectory(model, corrupt_labels, noise, schedule, patch=patch)
        return regional_causal_metric(clean_image, corrupt_image, image, mask)

    layers = model.layer_names
    recovery = t.zeros(len(layers), N_STEPS, len(noise))
    outside = t.zeros_like(recovery)
    for i, layer in enumerate(layers):
        for step in range(1, N_STEPS + 1):
            r, o = patched_recovery(layer, step)
            recovery[i, step - 1], outside[i, step - 1] = r.cpu(), o.cpu()
    best_i, best_k = divmod(int(recovery.mean(-1).argmax()), N_STEPS)
    best = (layers[best_i], best_k + 1)
    layer, step = best
    shuffled_cache = ActivationCache()
    denoise_trajectory(model, clean_labels.roll(1, 0), noise, schedule, cache=shuffled_cache)
    pixel_copy = corrupt_image.clone()
    inside = mask[:, None].expand_as(pixel_copy)
    pixel_copy[inside] = clean_image[inside]
    controls = {
        "unpatched": regional_causal_metric(clean_image, corrupt_image, corrupt_image, mask)[0],
        "wrong_region": patched_recovery(layer, step, patch_mask=mask.roll((IMAGE_SIZE // 2, IMAGE_SIZE // 2), (-2, -1)))[0],
        "wrong_time": patched_recovery(layer, N_STEPS + 1 - step)[0],
        "shuffled_donor": patched_recovery(layer, step, donor_cache=shuffled_cache)[0],
        "pixel_copy": regional_causal_metric(clean_image, corrupt_image, pixel_copy, mask)[0],
    }
    return {"recovery": recovery, "outside": outside, "best": best, "controls": {k: v.cpu() for k, v in controls.items()}}
if MAIN:
    tests.test_causal_patch_sweep(causal_patch_sweep, denoise_trajectory, regional_causal_metric)

# %%

if MAIN:
    clean_labels, corrupt_labels, toy_noise = (x.to(device) for x in toy_pairs(24, seed=0))
    planted_result = causal_patch_sweep(planted, clean_labels, corrupt_labels, toy_noise, schedule)
    utils.plot_toy_sweep(planted_result, PlantedDenoiser.layer_names, "planted toy")
    layer, step = planted_result["best"]
    best = planted_result["recovery"][PlantedDenoiser.layer_names.index(layer), step - 1]
    print(f"best place: layer {layer!r}, call {step}: mean recovery {best.mean():.3f}, outside change {planted_result['outside'][PlantedDenoiser.layer_names.index(layer), step - 1].mean():.3f}")
    rest = planted_result["recovery"].clone()
    rest[PlantedDenoiser.layer_names.index(layer), step - 1] = float("nan")
    print(f"mean recovery at every other (layer, call) combined: {np.nanmean(rest.numpy()):.3f}; calls 2 to 8 at {layer!r}: {planted_result['recovery'][PlantedDenoiser.layer_names.index(layer), 1:].mean():.3f}")
    print("controls (mean over pairs):", {k: round(float(v.mean()), 3) for k, v in planted_result["controls"].items()})

# %%

if MAIN:
    cache = ActivationCache()
    denoise_trajectory(planted, clean_labels, toy_noise, schedule, cache=cache)
    clean_image, target_mask = render_object_world(clean_labels)
    corrupt_image = denoise_trajectory(planted, corrupt_labels, toy_noise, schedule)
    generator = t.Generator().manual_seed(0)
    channel_sets = {"the planted 4 (0-3)": t.arange(4), "4 others (4-7)": t.arange(4, 8), "4 random": t.randperm(12, generator=generator)[:4], "all 12": None}
    for name, channels in channel_sets.items():
        patch = ActivationPatch("concept", 1, cache.values[(1, "concept")], target_mask, channels)
        image = denoise_trajectory(planted, corrupt_labels, toy_noise, schedule, patch=patch)
        print(f"{name:>20}: recovery {regional_causal_metric(clean_image, corrupt_image, image, target_mask)[0].mean():.3f}")

# %%

if MAIN:
    PLAY_LAYER, PLAY_STEP, PLAY_CHANNELS, PLAY_SHIFT = "concept", 1, None, (0, 0)  # change these
    play_mask = target_mask.roll(PLAY_SHIFT, (-2, -1))
    play_patch = ActivationPatch(PLAY_LAYER, PLAY_STEP, cache.values[(PLAY_STEP, PLAY_LAYER)], play_mask, PLAY_CHANNELS)
    play_image = denoise_trajectory(planted, corrupt_labels, toy_noise, schedule, patch=play_patch)
    recovery, outside = regional_causal_metric(clean_image, corrupt_image, play_image, target_mask)
    print(f"{PLAY_LAYER!r} at call {PLAY_STEP}, shift {PLAY_SHIFT}: recovery {recovery.mean():.3f}, outside change {outside.mean():.3f}")
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.5))
    for ax, image, title in zip(axes, (clean_image[0], corrupt_image[0], play_image[0]), ("donor (clean)", "recipient (corrupt)", "patched")):
        ax.imshow(utils.to_image(image))
        ax.set_title(title)
        ax.axis("off")
    plt.show()

# %%

if MAIN:
    t.manual_seed(0)
    unplanted = UnplantedDenoiser()
    losses = utils.train_denoiser(unplanted, steps=350, device=device, desc="training the unplanted denoiser")
    unplanted_result = causal_patch_sweep(unplanted, clean_labels, corrupt_labels, toy_noise, schedule)
    utils.plot_toy_sweep(unplanted_result, UnplantedDenoiser.layer_names, "unplanted model")
    layer, step = unplanted_result["best"]
    index = UnplantedDenoiser.layer_names.index(layer)
    print(f"loss at the end {np.mean(losses[-25:]):.4f}; best place: layer {layer!r}, call {step}: mean recovery {unplanted_result['recovery'][index, step - 1].mean():.3f}")
    print("mean recovery by layer at call 1:", {name: round(float(unplanted_result["recovery"][i, 0].mean()), 3) for i, name in enumerate(UnplantedDenoiser.layer_names)})
    print(f"mean recovery at calls 2 to 8, all layers: {unplanted_result['recovery'][:, 1:].mean():.3f}")
    print("controls (mean over pairs):", {k: round(float(v.mean()), 3) for k, v in unplanted_result["controls"].items()})
    cache2 = ActivationCache()
    denoise_trajectory(unplanted, clean_labels, toy_noise, schedule, cache=cache2)
    corrupt2 = denoise_trajectory(unplanted, corrupt_labels, toy_noise, schedule)
    for name, channels in {"first 12 channels": t.arange(12), "last 12 channels": t.arange(12, 24)}.items():
        patch = ActivationPatch(layer, step, cache2.values[(step, layer)], target_mask, channels)
        image = denoise_trajectory(unplanted, corrupt_labels, toy_noise, schedule, patch=patch)
        print(f"{name:>17} at {layer!r}, call {step}: recovery {regional_causal_metric(clean_image, corrupt2, image, target_mask)[0].mean():.3f}")

# %%

def make_center_mask(height: int, width: int, fraction: float = 0.5, device="cpu") -> Tensor:
    """A boolean [height, width] mask selecting a centred rectangle that is `fraction` of each side."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be strictly between 0 and 1.")
    rows, cols = max(1, round(height * fraction)), max(1, round(width * fraction))
    top, left = (height - rows) // 2, (width - cols) // 2
    mask = t.zeros(height, width, dtype=t.bool, device=device)
    mask[top : top + rows, left : left + cols] = True
    return mask
if MAIN:
    tests.test_make_center_mask(make_center_mask)

# %%

def apply_latent_patch(recipient: Tensor, donor: Tensor, mask: Tensor, mix: float = 1.0) -> Tensor:
    """Replace the masked cells of `recipient` by (a `mix` of) `donor`; every other cell stays bit-exact."""
    if not 0.0 <= mix <= 1.0:
        raise ValueError("mix must be between 0 and 1.")
    inside = mask.to(recipient.device)[None, None].expand_as(recipient)
    return t.where(inside, recipient.lerp(donor.to(recipient), mix), recipient)


def apply_random_latent_patch(recipient: Tensor, donor: Tensor, mask: Tensor, seed: int) -> Tensor:
    """Replace the masked cells by Gaussian noise with the per-channel mean and standard deviation of the donor's masked cells."""
    inside = mask.to(recipient.device)[None, None].expand_as(recipient)
    values = donor.to(recipient)[:, :, mask.to(recipient.device)].float()  # [1, channels, masked cells]
    generator = t.Generator(device=recipient.device).manual_seed(seed)
    noise = t.randn(recipient.shape, generator=generator, device=recipient.device) * values.std(-1)[..., None, None] + values.mean(-1)[..., None, None]
    return t.where(inside, noise.to(recipient.dtype), recipient)
if MAIN:
    tests.test_apply_latent_patch(apply_latent_patch)
    tests.test_apply_random_latent_patch(apply_random_latent_patch)

# %%

def calibrated_recovery(recipient_score, donor_score, patched_score):
    """0 at the recipient's score, 1 at the donor's."""
    return (patched_score - recipient_score) / (donor_score - recipient_score)
if MAIN:
    tests.test_calibrated_recovery(calibrated_recovery)

# %%

def unet_block_patch_hook(donor: Tensor, mask: Tensor):
    """A forward hook for one UNet block: replace the masked cells of its output (first item if a tuple) with `donor`."""

    def replace(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        height, width = hidden.shape[-2:]
        inside = F.interpolate(mask.to(hidden.device)[None, None].float(), size=(height, width), mode="nearest-exact")[0, 0] > 0.5
        patched = t.where(inside[None, None].expand_as(hidden), donor.to(hidden), hidden)
        return (patched, *output[1:]) if isinstance(output, tuple) else patched

    return replace
if MAIN:
    tests.test_unet_block_patch_hook(unet_block_patch_hook)

# %%

@t.inference_mode()
def run_sd15_latent_trajectory(unet, scheduler, prompt_embeds, initial_latents, *, num_inference_steps=20, guidance_scale=7.5, patch=None, first_step=0):
    """The DDIM loop with classifier-free guidance, optionally patching one step. Returns the latent before every call."""
    if num_inference_steps < 2:
        raise ValueError("num_inference_steps must be at least 2.")
    scheduler.set_timesteps(num_inference_steps, device=initial_latents.device)
    latents = initial_latents.clone()
    states = [latents.clone()]
    for index, timestep in enumerate(scheduler.timesteps):
        if index < first_step:
            continue
        block_handle = None
        if patch is not None and index == patch.step and patch.kind == "latent":
            latents = apply_latent_patch(latents, patch.donor, patch.mask, patch.mix)
        elif patch is not None and index == patch.step and patch.kind == "random":
            latents = apply_random_latent_patch(latents, patch.donor, patch.mask, patch.seed)
        if patch is not None and patch.kind == "block" and index >= patch.step:
            block_handle = patch.block.register_forward_hook(unet_block_patch_hook(patch.donor[index], patch.mask))
        model_input = scheduler.scale_model_input(t.cat([latents, latents]), timestep)
        noise = unet(model_input, timestep, encoder_hidden_states=prompt_embeds, return_dict=False)[0]
        if block_handle is not None:
            block_handle.remove()
        unconditional, conditional = noise.chunk(2)
        guided = unconditional + guidance_scale * (conditional - unconditional)
        latents = scheduler.step(guided, timestep, latents, eta=0.0, return_dict=False)[0]
        states.append(latents.clone())
    return SD15Trajectory(latents=tuple(states), timesteps=tuple(int(s) for s in scheduler.timesteps))
if MAIN:
    tests.test_run_sd15_latent_trajectory(run_sd15_latent_trajectory)

# %%

@t.inference_mode()
def clip_donor_margins(clip_model, clip_processor, images, donor_text, recipient_text, device):
    """CLIP's logit for the donor text minus its logit for the recipient text, for each image."""
    inputs = clip_processor(text=[donor_text, recipient_text], images=images, return_tensors="pt", padding=True).to(device)
    logits = clip_model(**inputs).logits_per_image.float().cpu()
    return logits[:, 0] - logits[:, 1]
if MAIN:
    tests.test_clip_donor_margins(clip_donor_margins)

# %%

if MAIN:
    t0 = time.perf_counter()
    pipe = utils.load_sd15(device)
    clip = utils.load_clip(device)
    learner = SimpleNamespace(**{name: globals()[name] for name in ("run_sd15_latent_trajectory", "make_center_mask", "clip_donor_margins", "calibrated_recovery")})
    cases = utils.make_cases(seeds=(0, 1))
    ALL_STEPS, ODD_STEPS = tuple(range(1, 20)), tuple(range(1, 20, 2))
    plan = {"latent": ALL_STEPS, "mid": ALL_STEPS, "random": ODD_STEPS, "wrong_region": ODD_STEPS}
    sd_results = []
    for case in cases:
        sd_results.append(utils.run_sd_case(learner, pipe, clip, case, plan))
    MIN_GAP = 3.0  # keep a case only if CLIP tells its two unpatched images apart by at least this many logits
    usable = [r for r in sd_results if r.margin_gap >= MIN_GAP]
    print(f"{len(cases)} cases, {sum(len(v) for v in plan.values())} patched runs each, in {time.perf_counter() - t0:.0f} s")
    print(f"CLIP margin gap between the donor's and the recipient's unpatched images: median {np.median([r.margin_gap for r in sd_results]):.1f}, smallest {min(r.margin_gap for r in sd_results):.1f}")
    print(f"{len(usable)} of {len(cases)} cases have a gap of at least {MIN_GAP:.0f} logits; left out: {[r.case.name for r in sd_results if r.margin_gap < MIN_GAP]}")

# %%

if MAIN:
    fig = utils.plot_signature(planted_result, unplanted_result, usable, ALL_STEPS, ODD_STEPS)
    colour, shape = [r for r in usable if r.case.kind == "colour"], [r for r in usable if r.case.kind == "shape"]
    rows = []
    for name, group in (("colour swaps", colour), ("shape swaps", shape)):
        for kind in ("latent", "mid"):
            mean = utils.curve(group, kind, ALL_STEPS).mean(0)
            rows.append({"cases": name, "patch": kind, "step 1": mean[0], "best step": ALL_STEPS[int(mean.argmax())], "best recovery": mean.max(), "mean over steps 2-19": mean[1:].mean()})
        for kind in ("random", "wrong_region"):
            mean = utils.curve(group, kind, ODD_STEPS).mean(0)
            rows.append({"cases": name, "patch": kind, "best step": ODD_STEPS[int(mean.argmax())], "best recovery": mean.max(), "mean over steps 2-19": mean[1:].mean()})
    print(pd.DataFrame(rows).round(3).to_string(index=False, na_rep=""))

# %%

if MAIN:
    case = cases[0]
    shown = utils.run_sd_case(learner, pipe, clip, case, {"latent": (3,), "mid": (3,)}, keep={("latent", 3): "latent patch, step 3", ("mid", 3): "mid block, held from step 3"})
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, name in zip(axes, ("donor", "recipient", "latent patch, step 3", "mid block, held from step 3")):
        ax.imshow(shown.images[name])
        ax.set_title(name if name not in ("donor", "recipient") else f"{name}: {getattr(case, name + '_text')}", fontsize=9)
        ax.axis("off")
    plt.show()
    print(f"CLIP recovery at step 3: latent {shown.clip['latent'][3]:.2f}, mid block {shown.clip['mid'][3]:.2f}")

# %%

if MAIN:
    PLAY_CASE = utils.Case("colour", ("green", "square"), ("red", "square"), seed=3)  # change the pair or seed
    PLAY_STEP, PLAY_FRACTION = 4, 0.5
    play = utils.run_sd_case(learner, pipe, clip, PLAY_CASE, {"latent": (PLAY_STEP,)}, fraction=PLAY_FRACTION)
    print(
        f"{PLAY_CASE.name}: patch at step {PLAY_STEP}, fraction {PLAY_FRACTION}: CLIP recovery {play.clip['latent'][PLAY_STEP]:.2f}, "
        f"pixel recovery {play.pixel['latent'][PLAY_STEP]:.2f}, outside change {play.outside['latent'][PLAY_STEP]:.3f}"
    )
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    for ax, name in zip(axes, ("donor", "recipient")):
        ax.imshow(play.images[name])
        ax.set_title(name)
        ax.axis("off")
    plt.show()

# %%

def step_similarity(states, mask: Tensor, max_gap: int = 10) -> Tensor:
    """Mean cosine similarity of the masked latent at steps i and i + gap, for gap = 1..max_gap."""
    flat = [s.to(mask.device)[..., mask].flatten() for s in states]
    sims = []
    for gap in range(1, max_gap + 1):
        sims.append(t.stack([F.cosine_similarity(flat[i].float(), flat[i + gap].float(), dim=0) for i in range(len(flat) - gap)]).mean())
    return t.stack(sims)
if MAIN:
    tests.test_step_similarity(step_similarity)

# %%

if MAIN:
    mask64 = make_center_mask(64, 64, 0.5, device=device)
    similarity = {}
    for name, case in (("colour swap", cases[0]), ("shape swap", cases[5])):
        embeds = utils.encode_prompt(pipe, case.donor_prompt, device)
        states = run_sd15_latent_trajectory(pipe.unet, pipe.scheduler, embeds, utils.initial_latents(pipe, case.seed, device)).latents
        similarity[f"Stable Diffusion, {name}"] = step_similarity(states, mask64, 10).cpu().numpy()
    utils.plot_similarity(similarity)
    print({name: [round(float(v), 3) for v in values[[0, 4, 9]]] for name, values in similarity.items()}, "(gaps 1, 5, 10)")

# %%

if MAIN:
    wrong_time_cases = (cases[0], cases[1], cases[5], cases[6])
    DONOR_STEPS = (2, 4, 6, 8, 10, 12, 14, 16, 18)
    rows = {}
    for case in wrong_time_cases:
        _, rows[case.name] = utils.run_wrong_time(learner, pipe, clip, case, 10, DONOR_STEPS)
    table = pd.DataFrame(rows).T
    table.columns = [f"donor step {j}" for j in DONOR_STEPS]
    print(table.round(2).to_string())
    print("mean over cases:", {j: round(float(table[f"donor step {j}"].mean()), 2) for j in DONOR_STEPS})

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
    "Q1": Interval("b", points=2),
    "Q2": Interval("c", points=3),
    "Q3": Ranking("B < C = A"),
    "Q4": Interval("b", points=3),
    "Q5": Interval("d", points=3),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    started = time.perf_counter()
    # Q1: the planted toy, call 4, three models.
    q1_values = []
    for seed in (0, 1, 2):
        t.manual_seed(seed)
        model = PlantedDenoiser()
        utils.train_denoiser(model, steps=350, device=device, seed=seed, desc=f"Q1 seed {seed}")
        c = ActivationCache()
        denoise_trajectory(model, clean_labels, toy_noise, schedule, cache=c)
        base = denoise_trajectory(model, corrupt_labels, toy_noise, schedule)
        image = denoise_trajectory(model, corrupt_labels, toy_noise, schedule, patch=ActivationPatch("concept", 4, c.values[(4, "concept")], target_mask))
        q1_values.append(float(regional_causal_metric(clean_image, base, image, target_mask)[0].mean()))
    q1_value = float(np.median(q1_values))
    print(f"Q1: recovery at concept, call 4, seeds 0-2: {[round(v, 3) for v in q1_values]}; median {q1_value:.3f}")
    quiz_cases = [cases[0], cases[1], cases[5], cases[6]]  # first two colour pairs and first two shape pairs, seed 0
    best = lambda group, kind, steps=ALL_STEPS: float(utils.curve(group, kind, steps).mean(0).max())
    q2_results = [utils.run_sd_case(learner, pipe, clip, c, {"latent": ALL_STEPS}, fraction=0.25) for c in quiz_cases]
    q2_value = best(q2_results, "latent")
    print(f"Q2: best latent recovery with fraction 0.25 (per step, mean over cases): {np.round(utils.curve(q2_results, 'latent', ALL_STEPS).mean(0), 2).tolist()}; best {q2_value:.3f}")
    q3_results = [utils.run_sd_case(learner, pipe, clip, c, {"down": (3,), "mid": (3,), "up": (3,)}) for c in quiz_cases]
    q3_values = {letter: float(utils.curve(q3_results, kind, (3,)).mean()) for letter, kind in zip("ABC", ("down", "mid", "up"))}
    print("Q3: recovery at step 3, held block patch (A down, B mid, C up):", {k: round(v, 3) for k, v in q3_values.items()})
    q4_cases = [utils.Case("shape", ("green", "triangle"), ("yellow", "star"), seed) for seed in (0, 1)]
    q4_results = [utils.run_sd_case(learner, pipe, clip, c, {"latent": ALL_STEPS}) for c in q4_cases]
    q4_curve = utils.curve(q4_results, "latent", ALL_STEPS).mean(0)
    q4_value = float(ALL_STEPS[int(np.argmax(q4_curve >= 0.8 * q4_curve.max()))])
    print(f"Q4: recovery by step for green triangle into yellow star: {np.round(q4_curve, 2).tolist()}; first step at 80% of its best value: {q4_value:.0f}; margin gaps {[round(r.margin_gap, 1) for r in q4_results]}")
    q5_results = [utils.run_sd_case(learner, pipe, clip, c, {"latent": ALL_STEPS}, guidance=3.0) for c in quiz_cases]
    q5_value = best(q5_results, "latent")
    print(f"Q5: best latent recovery with guidance 3 (per step): {np.round(utils.curve(q5_results, 'latent', ALL_STEPS).mean(0), 2).tolist()}; best {q5_value:.3f}")
    baseline_results = [r for r in sd_results if r.case in quiz_cases]
    assert all(r.margin_gap >= MIN_GAP for r in baseline_results)
    print(f"baseline (fraction 0.5, guidance 7.5) on the same four cases: best latent recovery {best(baseline_results, 'latent'):.3f}")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    utils.plot_quiz_runs(
        q1={"call 1 (Part 1)": [float(planted_result["recovery"][2, 0].mean())], "call 4 (median)": [q1_value]},
        q2={"fraction 0.5": utils.curve(baseline_results, "latent", ALL_STEPS).mean(0), "fraction 0.25": utils.curve(q2_results, "latent", ALL_STEPS).mean(0)},
        q3={"down": [q3_values["A"]], "mid": [q3_values["B"]], "up": [q3_values["C"]]},
        q4={"green triangle -> yellow star": q4_curve},
        q5={"guidance 7.5": utils.curve(baseline_results, "latent", ALL_STEPS).mean(0), "guidance 3": utils.curve(q5_results, "latent", ALL_STEPS).mean(0)},
    )
    # The written key must match what these runs produced.
    EDGES = {"Q1": [-0.05, 0.05, 0.40, 0.80], "Q2": [0.10, 0.20, 0.35, 0.55], "Q4": [2.5, 5.5, 9.5, 14.5], "Q5": [0.10, 0.30, 0.50, 0.70]}
    measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert Ranking.from_values(q3_values, eps=0.075).key_text == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3_values, eps=0.075).key_text}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
    if t.cuda.is_available():
        print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")

# %%

def speciation_noise_level(data: Tensor) -> Tensor:
    """The top eigenvalue of the data's covariance: the noise variance at which its biggest direction of spread is swamped."""
    flat = data.flatten(1).double()
    centred = flat - flat.mean(0)
    covariance = centred.T @ centred / len(flat)
    return t.linalg.eigvalsh(covariance)[-1]
if MAIN:
    tests.test_speciation_noise_level(speciation_noise_level)

# %%

if MAIN:
    images, _ = render_object_world(all_labels())
    predicted = float(speciation_noise_level(images))
    classes = all_labels()[:, 1]  # colour is the class
    means = t.stack([images[classes == c].mean(0) for c in range(3)])
    generator = t.Generator().manual_seed(0)
    print(f"top eigenvalue of the 24 images' covariance: {predicted:.1f}")
    for variance in (0.1, 1, 3, 10, 30, 100, 300, 1000):
        noisy = images + variance**0.5 * t.randn(24, *images.shape[1:], generator=generator)
        guess = ((noisy[:, None] - means[None]).flatten(2).square().sum(-1)).argmin(1)
        print(f"noise variance {variance:>6}: nearest-mean accuracy at identifying the colour {(guess == classes).float().mean():.2f}")

# %%

if MAIN:
    rows = []
    for r in usable:
        for kind in ("latent", "random"):
            for step, value in r.clip[kind].items():
                rows.append({"case": r.case.name, "patch": kind, "step": step, "CLIP recovery": value, "pixel recovery": r.pixel[kind][step]})
    frame = pd.DataFrame(rows)
    frame["gap"] = frame["CLIP recovery"] - frame["pixel recovery"]
    print(frame.sort_values("gap", ascending=False).head(6).round(2).to_string(index=False))
    print("mean CLIP vs pixel recovery:", frame.groupby("patch")[["CLIP recovery", "pixel recovery"]].mean().round(3).to_dict("index"))

# %%
