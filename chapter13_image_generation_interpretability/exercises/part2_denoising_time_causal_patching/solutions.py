# %%


MAIN = __name__ == "__main__"

# %%

import itertools
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython import get_ipython
from IPython.display import display
from torch import Tensor, nn
from tqdm.auto import tqdm

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter13_image_generation_interpretability.exercises.part2_denoising_time_causal_patching import tests, utils
from chapter13_image_generation_interpretability.exercises.part2_denoising_time_causal_patching.utils import (
    N_STEPS, IMAGE_SIZE, ActivationCache, ActivationPatch, PlantedDenoiser, UnplantedDenoiser, make_prompt,
    make_schedule, render_object_world, all_labels, toy_pairs,
)

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")

# %%

if MAIN:
    pipe = utils.load_sd15(device)
    clip_model, clip_processor = utils.load_clip(device)

# %%

@t.inference_mode()
def denoise_sd(unet, scheduler, prompt_embeds: Tensor, latents: Tensor, *, first_step: int = 0, n_steps: int = 20, guidance: float = 7.5) -> list[Tensor]:
    """Guided DDIM from step `first_step` on. Returns the given latents and the latents after every step taken."""
    scheduler.set_timesteps(n_steps, device=latents.device)
    states = [latents]
    for timestep in scheduler.timesteps[first_step:]:
        noise = unet(t.cat([latents, latents]), timestep, encoder_hidden_states=prompt_embeds, return_dict=False)[0]
        empty, prompted = noise.chunk(2)
        guided = empty + guidance * (prompted - empty)
        latents = scheduler.step(guided, timestep, latents, eta=0.0, return_dict=False)[0]
        states.append(latents)
    return states
if MAIN:
    tests.test_denoise_sd(denoise_sd)

# %%

if MAIN:
    runner = utils.Runner(pipe, denoise_sd)
    red_car, blue_car = make_prompt("red", "car", "on a beach"), make_prompt("blue", "car", "on a beach")
    start = runner.noise([0])  # the static of seed 0, [1, 4, 64, 64]
    red_states, blue_states = runner.run([red_car], start), runner.run([blue_car], start)
    utils.show_grid([runner.pictures(t.cat([red_states[-1], blue_states[-1]]))], column_titles=[red_car, blue_car], size=2.6)
    LOOK = [0, 2, 4, 8, 12, 16, 20]
    utils.show_grid([runner.pictures(red_states[LOOK, 0])], column_titles=[f"after {k} steps" for k in LOOK], title="The red car's latent on its way", size=1.6)

# %%

if MAIN:
    after_two = runner.run([blue_car], red_states[2], first_step=2)[-1]
    utils.show_grid([runner.pictures(t.cat([red_states[-1], after_two, blue_states[-1]]))], column_titles=["red for all 20 steps", "red for 2 steps, then blue for 18", "blue for all 20 steps"], size=2.6)

# %%

def switch_strip(run, old_prompt: str, new_prompt: str, start: Tensor, steps: list[int]) -> Tensor:
    """Finished latents [len(steps), 4, 64, 64] of runs that hear the old prompt for k steps and the new one after that."""
    old_states = run([old_prompt], start, first_step=0)
    return t.cat([run([new_prompt], old_states[k], first_step=k)[-1] for k in steps])
if MAIN:
    tests.test_switch_strip(switch_strip)

# %%

if MAIN:
    STEPS = [0, 1, 2, 3, 4, 5, 6, 8, 11, 20]
    new_prompts = {
        "colour: red to blue": make_prompt("blue", "car", "on a beach"),
        "thing: car to bicycle": make_prompt("red", "bicycle", "on a beach"),
        "place: beach to snow": make_prompt("red", "car", "in the snow"),
        "style: photo to oil painting": make_prompt("red", "car", "on a beach", style="an oil painting of"),
    }
    strips = {name: runner.pictures(switch_strip(runner.run, red_car, new, start, STEPS)) for name, new in new_prompts.items()}
    canvas = runner.pictures(red_states[STEPS, 0])
    utils.show_grid(
        [canvas, *strips.values()], row_titles=["the latent when\nthe word changes", *[name.replace(": ", ":\n") for name in strips]],
        column_titles=[f"new word at step {k}" for k in STEPS[:-1]] + ["never"], title="One word changes at step k. Everything else stays the same.",
    )

# %%

def wipe(latents: Tensor, seed: int) -> Tensor:
    """Fresh Gaussian static with each picture's and channel's own mean and standard deviation."""
    values = latents.float()
    generator = t.Generator(device=latents.device).manual_seed(seed)
    static = t.randn(latents.shape, generator=generator, device=latents.device)
    return (static * values.std((2, 3), keepdim=True) + values.mean((2, 3), keepdim=True)).to(latents.dtype)
if MAIN:
    tests.test_wipe(wipe)

# %%

def three_starts(run, swaps: list, old_states: Tensor, filler_states: Tensor, k: int, seed: int) -> dict[str, Tensor]:
    """Finished latents when the new prompt takes over at step k from the old word's latent, a filler word's latent, or static."""
    new_prompts = [swap.new_prompt for swap in swaps]
    starts = {"old": old_states[k], "filler": filler_states[k], "static": wipe(old_states[k], seed)}
    return {name: run(new_prompts, latents, first_step=k)[-1] for name, latents in starts.items()}
if MAIN:
    tests.test_three_starts(three_starts)

# %%

if MAIN:
    swaps = utils.make_swaps()
    runs = utils.run_each_once(runner, swaps)  # every prompt of every swap once, for all 20 steps: {(prompt, seed): [21, 4, 64, 64]}
    old_states, new_states, filler_states = (t.stack([runs[getattr(s, which), s.seed] for s in swaps], dim=1) for which in ("old_prompt", "new_prompt", "filler_prompt"))
    
    SWITCH_STEPS = (1, 2, 3, 4, 6, 8, 11)
    began = time.perf_counter()
    finished = {k: three_starts(runner.run, swaps, old_states, filler_states, k, seed=1000 + k) for k in tqdm(SWITCH_STEPS, desc="switch steps")}
    print(f"{len(swaps)} swaps x 3 starts x {len(SWITCH_STEPS)} switch steps: {runner.steps_run:,} denoising steps so far, {time.perf_counter() - began:.0f} s")

# %%

if MAIN:
    AT = 4
    shown = [i for i, s in enumerate(swaps) if s.kind == "colour"][::2]  # one direction per scene
    rows = [old_states[-1, shown], *[finished[AT][start][shown] for start in ("old", "filler", "static")], new_states[-1, shown]]
    utils.show_grid(
        [runner.pictures(row) for row in rows], column_titles=[swaps[i].name for i in shown],
        row_titles=["old colour\nall the way", "new from step 4\nstart: old", "new from step 4\nstart: filler", "new from step 4\nstart: static", "new colour\nall the way"], title="The new colour takes over at step 4 of 20",
    )

# %%

@t.inference_mode()
def read_words(clip_model, clip_processor, pictures: list, sentences: dict[str, str]) -> list[str]:
    """For each picture, the word whose sentence CLIP finds most fitting."""
    inputs = clip_processor(text=list(sentences.values()), images=pictures, return_tensors="pt", padding=True).to(clip_model.device)
    best = clip_model(**inputs).logits_per_image.argmax(dim=-1)
    words = list(sentences)
    return [words[i] for i in best.tolist()]
if MAIN:
    tests.test_read_words(read_words)

# %%

if MAIN:
    def read_all(latents: Tensor) -> list[str]:
        """The reader's word for the finished latent of every swap, each with its own list of choices."""
        return [read_words(clip_model, clip_processor, [picture], swap.sentences)[0] for swap, picture in zip(swaps, runner.pictures(latents))]
    
    old_read, new_read = read_all(old_states[-1]), read_all(new_states[-1])
    trusted = [i for i, s in enumerate(swaps) if old_read[i] == s.old and new_read[i] == s.new]
    for kind in ("colour", "thing"):
        print(f"{kind} swaps: the reader gets both pictures right in {sum(swaps[i].kind == kind for i in trusted)} of {sum(s.kind == kind for s in swaps)}")
    print("not used:", [f"{swaps[i].name} (read as {old_read[i]} and {new_read[i]})" for i in range(len(swaps)) if i not in trusted])

# %%

if MAIN:
    reads = {k: {start: read_all(latents) for start, latents in finished[k].items()} for k in tqdm(SWITCH_STEPS, desc="reading")}
    STARTS = ("old", "filler", "static")
    used = {kind: [i for i in trusted if swaps[i].kind == kind] for kind in ("colour", "thing")}
    scenes = {kind: np.array([swaps[i].scene for i in used[kind]]) for kind in used}
    shows_new = {kind: {start: np.array([[reads[k][start][i] == swaps[i].new for k in SWITCH_STEPS] for i in used[kind]], dtype=float) for start in STARTS} for kind in used}
    utils.plot_starts(shows_new, scenes, SWITCH_STEPS)
    table = pd.DataFrame({f"{kind}, {start}": shows_new[kind][start].mean(0) for kind in used for start in STARTS}, index=pd.Index(SWITCH_STEPS, name="switch at step")).T
    print("share of pictures that show the new word\n" + table.round(2).to_string())
    for kind in used:
        words = [(reads[AT]["old"][i], swaps[i]) for i in used[kind]]
        is_new, is_old = np.mean([w == s.new for w, s in words]), np.mean([w == s.old for w, s in words])
        print(f"{kind} swaps, old start, step {AT}: {is_new:.2f} show the new word, {is_old:.2f} the old word, {1 - is_new - is_old:.2f} another one")
    
    gaps = {}  # paired: the same swap from two starts, mean and 95% interval over scenes
    for kind, (better, worse) in itertools.product(used, (("filler", "old"), ("static", "filler"))):
        bands = zip(*utils.scene_band(shows_new[kind][better] - shows_new[kind][worse], scenes[kind]))
        gaps[f"{kind}, {better} - {worse}"] = [f"{m:+.2f} [{low:+.2f}, {high:+.2f}]" for m, low, high in bands]
    print("\nhow much more often the new word wins from one start than from another\n" + pd.DataFrame(gaps, index=pd.Index(SWITCH_STEPS, name="step")).to_string())

# %%

if MAIN:
    def first_failure(values: np.ndarray) -> np.ndarray:
        """For each swap [swaps, steps], the first switch step at which the new word doesn't show (20 if it always does)."""
        return np.array([next((k for k, v in zip(SWITCH_STEPS, row) if v == 0), 20) for row in values])
    
    fails_at = {kind: first_failure(shows_new[kind]["old"]) for kind in used}
    common = np.intersect1d(scenes["colour"], scenes["thing"])
    difference = np.array([fails_at["thing"][scenes["thing"] == s].mean() - fails_at["colour"][scenes["colour"] == s].mean() for s in common])
    mean, low, high = utils.bootstrap_band(difference[:, None])
    print(f"a new colour first fails at step {fails_at['colour'].mean():.1f}, a new thing at step {fails_at['thing'].mean():.1f} (means over swaps)")
    print(f"thing minus colour, same scene: {mean[0]:.1f} steps, 95% interval {low[0]:.1f} to {high[0]:.1f} over {len(common)} scenes")
    print("scene by scene:", {utils.SCENES[s][2] + " " + utils.SCENES[s][4]: float(d) for s, d in zip(common, difference)})

# %%

if MAIN:
    LATE = 14
    colour_swaps = [i for i, s in enumerate(swaps) if s.kind == "colour"]
    late_static = runner.run([swaps[i].new_prompt for i in colour_swaps], wipe(old_states[LATE, colour_swaps], seed=1000 + LATE), first_step=LATE)[-1]
    late_pictures = runner.pictures(late_static)
    late_read = [read_words(clip_model, clip_processor, [p], swaps[i].sentences)[0] for i, p in zip(colour_swaps, late_pictures)]
    utils.show_grid([late_pictures[:8]], column_titles=[f"{swaps[i].name}\nreader: {word}" for i, word in zip(colour_swaps[:8], late_read)], title=f"Wiped at step {LATE}, then the new colour", size=1.6)

# %%

@t.inference_mode()
def two_sentence_recovery(clip_model, clip_processor, picture, old_picture, new_picture, old_sentence: str, new_sentence: str) -> float:
    """CLIP's margin for the old sentence over the new one, scaled so that the new picture scores 0 and the old picture 1."""
    inputs = clip_processor(text=[old_sentence, new_sentence], images=[picture, old_picture, new_picture], return_tensors="pt", padding=True).to(clip_model.device)
    logits = clip_model(**inputs).logits_per_image.float()
    margin, margin_old, margin_new = (logits[:, 0] - logits[:, 1]).tolist()
    return (margin - margin_new) / (margin_old - margin_new)
if MAIN:
    tests.test_two_sentence_recovery(two_sentence_recovery)

# %%

if MAIN:
    recovery = {}
    for i, picture in zip(colour_swaps, late_pictures):
        if i in trusted:
            old_picture, new_picture = runner.pictures(t.stack([old_states[-1, i], new_states[-1, i]]))
            recovery[i] = two_sentence_recovery(clip_model, clip_processor, picture, old_picture, new_picture, swaps[i].sentences[swaps[i].old], swaps[i].sentences[swaps[i].new])
    print("recovery of the old colour in a picture of nothing:")
    for i, value in recovery.items():
        print(f"  {swaps[i].name:>16}: {value:5.2f}   (the reader says {late_read[colour_swaps.index(i)]!r})")
    print(f"mean {np.mean(list(recovery.values())):.2f}")

# %%

if MAIN:
    PLAY_OLD, PLAY_NEW, PLAY_SEED = "a photo of a yellow bus in the snow", "a photo of a red bus in the snow", 0  # change these
    PLAY_STEP, PLAY_BOX = 3, None  # and these, for example (20, 10, 36, 44)
    play_start = runner.noise([PLAY_SEED])
    play_old, play_new = runner.run([PLAY_OLD], play_start), runner.run([PLAY_NEW], play_start)
    box = t.ones(64, 64, dtype=t.bool, device=device)
    if PLAY_BOX is not None:
        top, left, height, width = PLAY_BOX
        box[:] = False
        box[top : top + height, left : left + width] = True
    patched = t.where(box, play_old[PLAY_STEP], play_new[PLAY_STEP])
    play_out = runner.run([PLAY_NEW], patched, first_step=PLAY_STEP)[-1]
    utils.show_grid([runner.pictures(t.cat([play_old[-1], play_out, play_new[-1]]))], column_titles=["old prompt all the way", f"new prompt from step {PLAY_STEP}", "new prompt all the way"], size=2.6)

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
    
    def recovery_with_channels(channels) -> float:
        """Mean recovery when only these channels of the planted site are patched at the last call."""
        patch = ActivationPatch("concept", 1, cache.values[(1, "concept")], target_mask, None if channels is None else t.tensor(channels))
        image = denoise_trajectory(planted, corrupt_labels, toy_noise, schedule, patch=patch)
        return float(regional_causal_metric(clean_image, corrupt_image, image, target_mask)[0].mean())
    
    others = {channels: recovery_with_channels(channels) for channels in itertools.combinations(range(4, 12), 4)}
    print(f"all 12 channels:        recovery {recovery_with_channels(None):.3f}")
    print(f"the planted 4 (0 to 3): recovery {recovery_with_channels((0, 1, 2, 3)):.3f}")
    print(f"4 others, {len(others)} sets:    recovery {np.mean(list(others.values())):.3f} on average, {max(others.values()):.3f} for the best set {max(others, key=others.get)}")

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

def copy_donor_hook(row: int, n: int):
    """A forward hook that gives picture `row` the block output of picture 0, for the empty-prompt and the real-prompt half."""

    def copy(_module, _inputs, output):
        hidden = (output[0] if isinstance(output, tuple) else output).clone()
        hidden[row], hidden[n + row] = hidden[0], hidden[n]
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    return copy
if MAIN:
    tests.test_copy_donor_hook(copy_donor_hook)

# %%

if MAIN:
    unet = pipe.unet
    BLOCKS = {"down 2": unet.down_blocks[1], "down 3": unet.down_blocks[2], "mid": unet.mid_block, "up 1": unet.up_blocks[0], "up 2": unet.up_blocks[1], "up 3": unet.up_blocks[2], "up 4": unet.up_blocks[3]}
    wide = utils.Runner(pipe, denoise_sd, batch_size=len(BLOCKS) + 1)  # the donor and one recipient per block
    
    def hold_each_block(swap) -> Tensor:
        """Finished latents [1 + blocks, 4, 64, 64]: the old prompt's run, then the new prompt's run with one block held."""
        n = len(BLOCKS) + 1
        handles = [block.register_forward_hook(copy_donor_hook(row, n)) for row, block in enumerate(BLOCKS.values(), start=1)]
        try:
            return wide.run([swap.old_prompt] + [swap.new_prompt] * len(BLOCKS), wide.noise([swap.seed]).expand(n, -1, -1, -1))[-1]
        finally:
            for handle in handles:
                handle.remove()
    
    one_way = [i for i in trusted if i % 2 == 0]  # one direction of every trusted swap
    held = {i: hold_each_block(swaps[i]) for i in tqdm(one_way, desc="holding blocks")}
    rows = []
    for i in one_way:
        for name, picture in zip(BLOCKS, runner.pictures(held[i][1:])):
            word = read_words(clip_model, clip_processor, [picture], swaps[i].sentences)[0]
            rows.append({"swap": swaps[i].kind, "block": name, "shows old": word == swaps[i].old, "shows new": word == swaps[i].new})
    blocks_table = pd.DataFrame(rows).groupby(["swap", "block"], sort=False)[["shows old", "shows new"]].mean().unstack("block").swaplevel(axis=1)
    print(blocks_table.stack(0, future_stack=True)[["shows old", "shows new"]].reindex(BLOCKS, level=1).round(2).to_string())
    EXAMPLES = [i for scene in (7, 3) for i in one_way if swaps[i].scene == scene]  # two scenes in which it's easy to see
    utils.show_grid(
        [runner.pictures(t.cat([held[i], new_states[-1, i][None]])) for i in EXAMPLES], row_titles=[swaps[i].name for i in EXAMPLES],
        column_titles=["old prompt", *[f"{name} held" for name in BLOCKS], "new prompt"], title="The new prompt's run, with one block held at the old prompt's values",
    )

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",  # e.g. "C < B = A", from lowest to highest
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
    "Q2": Interval("e", points=3),
    "Q3": Interval("c", points=3),
    "Q4": Ranking("C < B < A"),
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
    # Q1: the toy hears the clean label until the last call, three models
    @t.inference_mode()
    def toy_swap(model, first_labels, last_labels, noise, calls_with_first: int) -> Tensor:
        """The toy's sampler with one label for the first calls and another one after that."""
        x = noise.clone()
        for i, step in enumerate(range(N_STEPS, 0, -1)):
            labels = first_labels if i < calls_with_first else last_labels
            x0 = model(x, t.full((len(labels),), step, device=x.device), labels).clamp(-1, 1)
            if step == 1:
                return x0
            a, a_prev = schedule.alpha_bars[step], schedule.alpha_bars[step - 1]
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * (x - a.sqrt() * x0) / (1 - a).sqrt()
    
    q1_values = []
    for seed in (0, 1, 2):
        t.manual_seed(seed)
        model = PlantedDenoiser()
        utils.train_denoiser(model, steps=350, device=device, seed=seed, desc=f"Q1 seed {seed}")
        all_corrupt, last_corrupt = (toy_swap(model, clean_labels, corrupt_labels, toy_noise, calls) for calls in (0, N_STEPS - 1))
        q1_values.append(float(regional_causal_metric(clean_image, all_corrupt, last_corrupt, target_mask)[0].mean()))
    q1_value = float(np.median(q1_values))
    print(f"Q1: recovery of the clean object, seeds 0-2: {[round(v, 3) for v in q1_values]}; median {q1_value:.3f}")
    
    picked = used["colour"]
    old_prompts, new_prompts_q, filler_prompts = ([getattr(swaps[i], which) for i in picked] for which in ("old_prompt", "new_prompt", "filler_prompt"))
    quiz_start = runner.noise([swaps[i].seed for i in picked])
    
    def share(latents: Tensor, which: str) -> float:
        """The share of these pictures in which the reader finds the swap's old or new colour."""
        words = [read_words(clip_model, clip_processor, [p], swaps[i].sentences)[0] for i, p in zip(picked, runner.pictures(latents))]
        return float(np.mean([word == getattr(swaps[i], which) for i, word in zip(picked, words)]))
    
    q2_value = share(runner.run(filler_prompts, old_states[4, picked], first_step=4)[-1], "old")
    print(f"Q2: old colour for 4 steps, then the filler: {q2_value:.3f} show the old colour")
    old_40 = runner.run(old_prompts, quiz_start, n_steps=40)
    q3_value = share(runner.run(new_prompts_q, old_40[4], first_step=4, n_steps=40)[-1], "new")
    print(f"Q3: 40 steps, new colour from step 4: {q3_value:.3f} show the new colour (never switched: {share(old_40[-1], 'old'):.3f} show the old one)")
    middle = runner.run(old_prompts, filler_states[3, picked], first_step=3)[3]
    q4_values = {
        "A": share(runner.run(filler_prompts, old_states[3, picked], first_step=3)[-1], "old"),
        "B": share(runner.run(filler_prompts, middle, first_step=6)[-1], "old"),
        "C": share(runner.run(old_prompts, filler_states[6, picked], first_step=6)[-1], "old"),
    }
    q4_never = share(filler_states[-1, picked], "old")
    print(f"Q4: colour word in steps 0-2 (A), 3-5 (B), 6-19 (C): { {k: round(v, 3) for k, v in q4_values.items()} }; never: {q4_never:.3f}")
    old_g3 = runner.run(old_prompts, quiz_start, guidance=3.0)
    q5_value = share(runner.run(new_prompts_q, old_g3[3], first_step=3, guidance=3.0)[-1], "new")
    print(f"Q5: guidance 3, new colour from step 3: {q5_value:.3f} show the new colour (never switched: {share(old_g3[-1], 'old'):.3f} show the old one)")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    
    by_step = dict(zip(SWITCH_STEPS, shows_new["colour"]["old"].mean(0)))
    panels = [
        ("Q1: toy, recovery of the clean object", {"clean label\nat every call": 1.0, "corrupt label\nonly at call 1": q1_value}),
        ("Q2: shows the old colour", {"then the new\ncolour (Part 2)": float(np.mean([reads[4]["old"][i] == swaps[i].old for i in picked])), "then the filler": q2_value}),
        ("Q3: shows the new colour", {"step 2 of 20\n(Part 2)": by_step[2], "step 4 of 40": q3_value, "step 4 of 20\n(Part 2)": by_step[4]}),
        ("Q4: shows the colour", {"never": q4_never, "A: 0-2": q4_values["A"], "B: 3-5": q4_values["B"], "C: 6-19": q4_values["C"]}),
        ("Q5: shows the new colour, step 3", {"guidance 7.5\n(Part 2)": by_step[3], "guidance 3": q5_value}),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.2), constrained_layout=True)
    for ax, (title, bars) in zip(axes, panels):
        ax.bar(list(bars), list(bars.values()), color=["tab:blue" if "(Part 2)" not in name and name not in ("never", "clean label\nat every call") else "tab:gray" for name in bars])
        ax.set(title=title, ylim=(0, 1.05))
        ax.tick_params(axis="x", labelsize=7)
    axes[0].set_ylabel("recovery or share of pictures")
    plt.show()
    
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.1, 0.35, 0.65, 0.9], "Q2": [0.2, 0.45, 0.75, 0.9], "Q3": [0.1, 0.3, 0.7, 0.9], "Q5": [0.06, 0.15, 0.25, 0.55]}
    EPS = 0.1
    for name, value in {"Q1": q1_value, "Q2": q2_value, "Q3": q3_value, "Q5": q5_value}.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert Ranking.from_values(q4_values, eps=EPS).key_text == quiz.questions["Q4"].key_text, f"Q4: the key says {quiz.questions['Q4'].key_text}, the runs say {Ranking.from_values(q4_values, eps=EPS).key_text}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
    if t.cuda.is_available():
        print(f"This whole run: {runner.steps_run + wide.steps_run:,} denoising steps of Stable Diffusion, peak GPU memory {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")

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
