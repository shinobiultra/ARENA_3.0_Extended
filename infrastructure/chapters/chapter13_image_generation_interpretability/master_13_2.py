# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "A planted circuit", "icon": "1-circle-fill", "subtitle": "(22%)"},
    {"title": "An unplanted model", "icon": "2-circle-fill", "subtitle": "(10%)"},
    {"title": "Stable Diffusion: latents and UNet blocks", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "Why wrong-time isn't a null", "icon": "4-circle-fill", "subtitle": "(10%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(18%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(10%)"},
]
```
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [13.2] Denoising-Time Causal Patching
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-13-2.png" width="350">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# Introduction
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Ask Stable Diffusion 1.5 for a red square icon and a blue square icon, starting both runs from the same noise.
Halfway through denoising, copy the centre of the red run's latent into the blue run. Will red survive to
the end, will the blue prompt win it back, or is there only a short window when the edit works?

We'll compare what the images look like with how well CLIP thinks they match each prompt. Even the unedited
images can stray from what we asked for. To practise reading a patching result, we'll start with a small
model where we choose exactly where the label enters, then train another without that constraint.
In this section you will:

- Cache and patch activations in a toy denoiser where we choose the label input.
- Run the same sweep on a diffusion model you train without a planted site.
- Patch Stable Diffusion's latents and UNet blocks at each step and compare colour and shape recovery.
- Test whether random patches, patches elsewhere and patches at a different time can move the same score.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [13.1] Diffusion Models and Cross-Attention Attribution and [1.4.1] Indirect Object Identification.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
If activation patching is new, [1.4.1](../../../chapter1_transformer_interp/exercises/part41_indirect_object_identification/1.4.1_Indirect_Object_Identification_exercises.ipynb) builds it for a transformer: run a clean and a corrupt prompt, copy one activation from the clean run into the corrupt one, and see how much of the clean answer comes back.
Here the "layers" are a diffusion model's blocks and there is a second coordinate, the denoising step, so every patch has a place *and* a time.

**Activation patching in one paragraph.** A patch copies one activation from a *donor* run into a *recipient* run, and we measure whether the recipient's output moves toward the donor's. Recovery 0 means no movement, 1 means all the way.
The trap: a patch that works shows the donor's information was *there*, not that the model *uses* it there, and a patch that fails may only mean that the next layer recomputes what you overwrote. That's why every result below sits next to controls that should fail.
Go deeper: [0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds the bootstrap intervals drawn around our curves.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ A planted circuit

You'll build activation patching for a tiny denoising loop and test how well it locates a known input.

> ##### Learning Objectives
>
> - Implement an activation cache and a patch hook keyed by denoising step and layer
> - Write the denoising loop with one intervention and measure recovery inside a region
> - Sweep every (layer, step) and compare with controls that should fail

### 2️⃣ An unplanted model

You'll train a small diffusion model with nothing planted in it and run the same sweep.

> ##### Learning Objectives
>
> - Apply the same patching code to a model with no known answer
> - Compare localisation across layers and channels with the planted model's

### 3️⃣ Stable Diffusion: latents and UNet blocks

You'll write Stable Diffusion's denoising loop with a patch in it and patch latents and UNet blocks at each step on ten prompt pairs.

> ##### Learning Objectives
>
> - Implement latent and UNet-block patches, the guided DDIM loop and a CLIP-calibrated recovery
> - Measure how colour and shape recovery vary with patch time, with random and wrong-region controls
> - Compare the three models' answers on the same axes

### 4️⃣ Why wrong-time isn't a null

You'll compare Stable Diffusion's latents across steps and test what happens if you take the donor from another step.

> ##### Learning Objectives
>
> - Implement the similarity of a masked latent across steps
> - Explain a control that doesn't fail

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. You'll predict each result, write down why, then see what happened.

> ##### Learning Objectives
>
> - Predict recovery under a changed time, patch size, site, pair or guidance
> - Name the result your prediction rests on, and notice where your picture breaks down

### ☆ Bonus

Use the data's covariance to predict when noise might hide a class, then hunt for a case where CLIP and pixels disagree.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Part 1 and the tests run on a CPU in seconds, and the two toy models train in a few seconds on either device.
Part 3 and the quiz run Stable Diffusion 1.5 about 1,500 times and need a CUDA GPU: a full run took about 10 minutes on an NVIDIA RTX 5090 Laptop GPU with a peak of 3.4 GiB, so a GPU with 6 GB should do.
The first run downloads Stable Diffusion 1.5 (about 2.2 GB in fp16) and CLIP ViT-B/32 (about 0.6 GB). Treat the difficulty ratings and time estimates as relative.
'''


# ! CELL TYPE: code
# ! FILTERS: [python]
# ! TAGS: []

MAIN = __name__ == "__main__"


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# FILTERS: ~python
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "chapter13_image_generation_interpretability").exists())
# END FILTERS
# FILTERS: python
root_dir = Path(__file__).resolve().parents[3]
# END FILTERS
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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ A planted circuit
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The object world and a model with a planted answer

Our first world is tiny: a 16 x 16 canvas with one coloured square or circle (red, green or blue) in one of four places, 24 images in all. The model is a small conv net that predicts the clean image from a noisy one, for each of eight denoising calls (call 8 is the noisiest, call 1 the last).
You wrote noising and sampling in 13.1, so here `make_schedule` and `q_sample` are given. Go deeper: [0.7 Foundations Toolkit, Part 5](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) covers the resampling we use for error bars.

We **plant** the answer: the denoiser has four sites in a row, `early`, `concept`, `middle` and `late`, and at `concept` we write the shape-and-colour label, as a vector in the first four channels, only inside the object's mask. We also let you patch a fifth site, `latent`, the noisy image going in.
Only the write at `concept` takes the label directly. Later blocks can pass it on, and the noisy image can carry
traces from earlier calls. Will the patching sweep pick out the site we chose?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

labels = all_labels()
t.manual_seed(0)
planted = PlantedDenoiser()
losses = utils.train_denoiser(planted, steps=350, device=device, desc="training the planted denoiser")
planted.eval()
schedule = make_schedule(device=device)
print(f"loss at the start {np.mean(losses[:25]):.3f}, at the end {np.mean(losses[-25:]):.4f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">loss at the start 0.592, at the end 0.0149</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Caching and patching

To patch we need two things, an **activation cache** (what did the donor's run compute, at each layer and each call?) and a **hook** that overwrites part of an activation during the recipient's run.
A cached activation needs *two* coordinates, the layer and the denoising call: the same layer computes something different at call 8 and at call 1.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - cache activations by call and layer

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `register_activation_cache(model, cache)`.
It puts one forward hook on every layer in `model.layer_names` (the layer module is `model.patch_layer(name)`), and each time the layer runs, the hook stores a detached copy of its output in `cache.values[(cache.step, name)]`.
`cache.step` is set by the denoising loop before each call. Return the list of hook handles so they can be removed.

<details><summary>Hint</summary>

Bind the layer name inside the hook (a default argument) or every hook will save under the last name. `.detach().clone()` makes the copy a stand-alone tensor.

</details>

<details><summary>Expected output</summary>

`All tests in `test_register_activation_cache` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def register_activation_cache(model: nn.Module, cache: ActivationCache) -> list:
#     """Hook every layer in `model.layer_names` so each call saves a detached copy under (cache.step, layer name)."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def register_activation_cache(model: nn.Module, cache: ActivationCache) -> list:
    """Hook every layer in `model.layer_names` so each call saves a detached copy under (cache.step, layer name)."""
    handles = []
    for name in model.layer_names:

        def save(_module, _inputs, output, layer_name=name):
            cache.values[(cache.step, layer_name)] = output.detach().clone()

        handles.append(model.patch_layer(name).register_forward_hook(save))
    return handles
# END SOLUTION
# HIDE
if MAIN:
    tests.test_register_activation_cache(register_activation_cache)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - replace part of an activation

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `make_activation_replacement_hook(donor, channels, mask)`, which returns a forward hook.
The hook replaces the chosen `channels` (all channels if `channels` is None) of the layer's output with the donor's, but only where `mask` is True (`mask` is [batch, H, W], or [H, W] for every image).
Everything else, and the donor itself, must stay exactly as it was: return a new tensor.

<details><summary>Hint</summary>

Clone the output, build a boolean selector of shape [batch, n_channels, H, W] from the mask, and use `t.where` on the chosen channels only.

</details>

<details><summary>Expected output</summary>

`All tests in `test_make_activation_replacement_hook` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def make_activation_replacement_hook(donor: Tensor, channels: Tensor | None, mask: Tensor):
#     """A forward hook that replaces `channels` of a layer's output with the donor's, inside `mask` only."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION
# HIDE
if MAIN:
    tests.test_make_activation_replacement_hook(make_activation_replacement_hook)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The denoising loop with one intervention

Each call, the model predicts the clean image from the current noisy one, and the **deterministic** update (DDIM, from 13.1) moves to the next, less noisy state: from the prediction $\hat x_0$ we get $\hat\epsilon = (x_k - \sqrt{\bar\alpha_k}\hat x_0)/\sqrt{1-\bar\alpha_k}$ and then $x_{k-1} = \sqrt{\bar\alpha_{k-1}}\hat x_0 + \sqrt{1-\bar\alpha_{k-1}}\hat\epsilon$.
At the last call we simply return $\hat x_0$.
Determinism matters here: the clean, corrupt and patched runs start from the same noise and must differ only in the label or the patch.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the denoising loop

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30 minutes on this exercise.
> ```

Implement `denoise_trajectory(model, labels, noise, schedule, *, cache=None, patch=None)`.
Loop over calls 8, 7, ..., 1: call `model(x, steps, labels)` with `steps` filled with the call number (clamp the prediction to [-1, 1]), then apply the update above (at call 1 return the prediction).
If `cache` is given, register your cache hooks first, set `cache.step` before each call, and remove the hooks at the end.
If `patch` (an `ActivationPatch`) is given, install a replacement hook on `model.patch_layer(patch.layer)` for the call `patch.step` only, and remove it right after that call. Return the final image, clamped.
Put `@t.inference_mode()` above the function so no gradients are stored.

<details><summary>Hint</summary>

Use `try/finally` so hooks are removed even when something fails. `schedule.alpha_bars[k]` is $\bar\alpha_k$.

</details>

<details><summary>Expected output</summary>

`All tests in `test_denoise_trajectory` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @t.inference_mode()
# def denoise_trajectory(model, labels, noise, schedule, *, cache=None, patch=None):
#     """Deterministic sampling from `noise` in N_STEPS model calls, optionally caching activations or patching one call."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION
# HIDE
if MAIN:
    tests.test_denoise_trajectory(denoise_trajectory)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Measuring recovery

Our donor is a run with the **clean** label (say a red square at the top left), our recipient a run with the **corrupt** label (a blue circle at the bottom right), both from the same noise.
We patch the clean run's activation into the corrupt run *inside the clean object's region*, and ask how much of the clean object's pixels come back there.
Calibrate it like 1.4.1 does: recovery 0 is the unpatched corrupt run, 1 is the clean image, measured by squared error inside the region. We also report the RMS change outside the region, because a patch that rewrites the whole image is not localised.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - regional recovery

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement `regional_causal_metric(clean, corrupt, patched, mask)` for batches of images [batch, 3, H, W] and masks [batch, H, W].
For each image return `recovery = (E_corrupt - E_patched) / E_corrupt`, where `E_x` is the sum of squared differences between `x` and `clean` inside the mask, and `outside_change`, the RMS difference between `patched` and `corrupt` over the pixels outside the mask.
Return the two as tensors of shape [batch].

<details><summary>Hint</summary>

Build `inside = mask[:, None].expand_as(clean).float()` and sum over dimensions 1, 2, 3 only, so each image keeps its own calibration.

</details>

<details><summary>Expected output</summary>

`All tests in `test_regional_causal_metric` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def regional_causal_metric(clean: Tensor, corrupt: Tensor, patched: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
#     """Per image: recovery (0 = the corrupt image, 1 = the clean one, inside the mask) and RMS change outside the mask."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def regional_causal_metric(clean: Tensor, corrupt: Tensor, patched: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Per image: recovery (0 = the corrupt image, 1 = the clean one, inside the mask) and RMS change outside the mask."""
    inside = mask[:, None].expand_as(clean).float()
    outside = 1 - inside
    corrupt_error = ((corrupt - clean).square() * inside).sum((1, 2, 3))
    patched_error = ((patched - clean).square() * inside).sum((1, 2, 3))
    recovery = (corrupt_error - patched_error) / corrupt_error.clamp_min(1e-8)
    outside_change = (((patched - corrupt).square() * outside).sum((1, 2, 3)) / outside.sum((1, 2, 3)).clamp_min(1)).sqrt()
    return recovery, outside_change
# END SOLUTION
# HIDE
if MAIN:
    tests.test_regional_causal_metric(regional_causal_metric)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The sweep

Patch one layer at one call per run, from the clean run into the corrupt run. Sweep all combinations
over a batch of pairs that differ in shape, colour and place. That gives a heat map of recovery by layer
and call. Use the site with the highest mean recovery as the starting point for the controls.

- **wrong region** moves the patch but keeps the scoring region fixed
- **wrong time** moves both the donor and the intervention to the mirror call (9 minus the best call)
- **shuffled donor** takes its activations from a run with different labels
- **unpatched** and **pixel copy** give the reference values of 0 and 1.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - sweep every layer and call

> ```yaml
> Difficulty: 🔴🔴🔴🔴🔴
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 35 minutes on this exercise.
> ```

Implement `causal_patch_sweep(model, clean_labels, corrupt_labels, noise, schedule)`.
Use `render_object_world(clean_labels)` for the target image and scoring mask. Run the clean model to
cache donor activations. Use the unpatched corrupt run as the baseline. For every layer in `model.layer_names`
and every call from 1 to 8, copy all channels inside the target mask into the corrupt run.

Return a dict with these entries, keeping all result tensors on the CPU for plotting.

- `"recovery"` and `"outside"` each have shape `[layers, 8, batch]`.
- `"best"` is the `(layer, call)` with the highest mean recovery over pairs.
- `"controls"` maps `unpatched`, `wrong_region`, `wrong_time`, `shuffled_donor` and `pixel_copy` to per-image
  recoveries. For `wrong_region`, roll the patch mask by half its size along both axes. For `shuffled_donor`,
  build a new cache with `clean_labels.roll(1, 0)`. For `pixel_copy`, copy the rendered target inside its mask.

Compute the controls only after you know which site won the sweep.

<details><summary>Hint</summary>

Which steps repeat for every patch, including the controls? Try an inner function. Call 1 goes in column 0.

</details>

<details><summary>Expected output</summary>

``All tests in `test_causal_patch_sweep` passed!``

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def causal_patch_sweep(model, clean_labels, corrupt_labels, noise, schedule):
#     """Patch every (layer, call) from the clean run into the corrupt one, then run the controls at the best place."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION
# HIDE
if MAIN:
    tests.test_causal_patch_sweep(causal_patch_sweep, denoise_trajectory, regional_causal_metric)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the model denoises in eight calls, from call 8 (noisiest) to call 1 (the final answer). Patch the planted concept site from the clean run into the corrupt run at one call.
When will this patch give the largest recovery, and roughly how much error will it remove there, 10%, 50% or 90%?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/planted_sweep.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">best place: layer 'concept', call 1: mean recovery 0.983, outside change 0.059
mean recovery at every other (layer, call) combined: 0.066; calls 2 to 8 at 'concept': 0.010
controls (mean over pairs): {'unpatched': 0.0, 'wrong_region': 0.0, 'wrong_time': 0.001, 'shuffled_donor': -0.038, 'pixel_copy': 1.0}</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
How sharply does recovery pick out the planted site? Compare the other layers at the same call.

<details><summary>Answer</summary>

The largest mean recovery is 0.983 at `concept` on the last call (call 1). The next two blocks,
`middle` and `late`, also recover about 0.95 there. Even `latent` and `early` recover about 0.2.
At `concept` the mean *across* calls 2 to 8 is 0.010. Individual calls can exceed that mean.

At this site the outside change is 0.059 RMS. Moving the patch to the wrong region, moving it to
call 8 or shuffling the donor gives mean recoveries of 0.000, 0.001 and −0.038 respectively.
The unpatched baseline scores 0 and copying the target pixels scores 1.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
At `concept` the first four channels receive the label vector. How much of the recovery at call 1 can we get
with just those four? Compare channels 4–7, a random set of four and all twelve.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"> the planted 4 (0-3): recovery 0.813
      4 others (4-7): recovery 0.130
            4 random: recovery 0.705
              all 12: recovery 0.983</pre>

</details>

Is the random set a clean control for excluding the planted channels?

<details><summary>Answer</summary>

The seeded draw gives `[8, 0, 5, 9]`, which includes planted channel 0. Random selection allows overlap.
The planted four recover 0.813, the random four 0.705 and channels 4–7 still recover 0.130.
To test how much channel 0 contributes to this draw, swap just that channel for another unplanted one.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - the toy

Change the layer, the call, the channels or the mask and predict whether the patch recovers the target before you run it. Try `"latent"` at call 1 (the noisy image going in), a call far from 1, and a mask shifted by `PLAY_SHIFT`.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/toy_play.png" width="500">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">'concept' at call 1, shift (0, 0): recovery 0.983, outside change 0.059</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- An activation is identified by a layer *and* a denoising call; a patch needs both, plus a region, and a recovery needs calibrating (0 = recipient, 1 = donor).
- The highest mean recovery was at `concept` on call 1. Both downstream blocks came close at the same call.
  The four planted channels outperformed channels 4–7, but the random draw overlapped the planted set.
- The model receives the label again at every call. Earlier patches can affect later inputs, yet their
  average effect at `concept` was small. What happens when we train without the planted site?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ An unplanted model
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The same patching on a model we didn't plant anything in

Now a model whose answer we don't know. `UnplantedDenoiser` has the same job on the same 24 images, but the label and the step enter every one of its four blocks through feature-wise modulation (a learned scale and shift of the features), so there's no `concept` site to find.
We train it for 350 steps (a few seconds) and run *your* `causal_patch_sweep` on it, unchanged.

**Make a prediction first:** without a planted site, which call will give the highest recovery? How large a gap
do you expect between the best two layers there?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/unplanted_sweep.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">loss at the end 0.0112; best place: layer 'block4', call 1: mean recovery 0.806
mean recovery by layer at call 1: {'latent': 0.039, 'block1': 0.587, 'block2': 0.674, 'block3': 0.805, 'block4': 0.806}
mean recovery at calls 2 to 8, all layers: 0.002
controls (mean over pairs): {'unpatched': 0.0, 'wrong_region': 0.002, 'wrong_time': 0.002, 'shuffled_donor': 0.042, 'pixel_copy': 1.0}
first 12 channels at 'block4', call 1: recovery 0.469
 last 12 channels at 'block4', call 1: recovery 0.565</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

At the last call mean recovery rises from 0.04 at `latent` to 0.59 at `block1` and 0.67 at `block2`.
The two deepest blocks are almost tied, with 0.805 at `block3` and 0.806 at `block4`. Earlier calls average
0.002 across layers. The wrong-region, wrong-time and shuffled-donor controls give 0.002, 0.002 and 0.042.

Patching only the first 12 of `block4`'s 24 channels recovers 0.47 and only the last 12 recovers 0.57.
Both halves can move the output. This split can't tell us how many channels within each half do the work.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- The last call gives the highest mean recovery again. The two deepest blocks are almost tied,
  and either half of the final block's channels can recover part of the target.
- The controls give little recovery. We know when our patch works best, but that leaves open
  when the model first has the information it needs. What will we see on Stable Diffusion?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Stable Diffusion: latents and UNet blocks
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Patching a real diffusion model

Stable Diffusion 1.5 denoises a `[4, 64, 64]` latent in 20 DDIM steps. Each step runs a pair of inputs
through the UNet in one batch for classifier-free guidance. One branch uses `utils.NEGATIVE_PROMPT`
and the other uses the requested prompt. We set the guidance scale to 7.5.

- Patch the **latent state** once before a step. Each later step takes the previous update as input.
- Patch a **UNet block's output**. We use `down_blocks[1]` (the second down block), the `mid` block and
  `up_blocks[1]`. We hold this intervention from step *k* onwards, copying the donor's output at each step.
  Skip connections can still carry other features around the patched block.

Each case uses one seed for a pair of prompts that differ in colour (red square to blue square) or shape
(red star to red circle). We patch a centred square covering half the width of the latent. For the colour
example, CLIP scores each image against "a red square icon" and "a blue square icon". We calibrate the
difference between these scores to 0 at the recipient and 1 at the donor. We'll try ten pairs with two seeds each.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - a centred patch region

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `make_center_mask(height, width, fraction, device)`: a boolean [height, width] mask that selects a centred rectangle whose sides are `fraction` of the height and width (rounded, at least one cell). Raise `ValueError` unless 0 < fraction < 1.

<details><summary>Hint</summary>

The top-left corner is `(height - rows) // 2`, `(width - cols) // 2`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_make_center_mask` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def make_center_mask(height: int, width: int, fraction: float = 0.5, device="cpu") -> Tensor:
#     """A boolean [height, width] mask selecting a centred rectangle that is `fraction` of each side."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def make_center_mask(height: int, width: int, fraction: float = 0.5, device="cpu") -> Tensor:
    """A boolean [height, width] mask selecting a centred rectangle that is `fraction` of each side."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be strictly between 0 and 1.")
    rows, cols = max(1, round(height * fraction)), max(1, round(width * fraction))
    top, left = (height - rows) // 2, (width - cols) // 2
    mask = t.zeros(height, width, dtype=t.bool, device=device)
    mask[top : top + rows, left : left + cols] = True
    return mask
# END SOLUTION
# HIDE
if MAIN:
    tests.test_make_center_mask(make_center_mask)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - latent patches

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Implement two patches of a latent [1, 4, H, W] by a [H, W] boolean `mask`.
`apply_latent_patch(recipient, donor, mask, mix=1.0)` moves the masked cells a fraction `mix` of the way from the recipient to the donor (`mix=1` is a copy; raise `ValueError` outside [0, 1]) and leaves every other cell *bit-exact*.
`apply_random_latent_patch(recipient, donor, mask, seed)` fills the mask with Gaussian noise. Estimate the
mean and standard deviation separately for each channel from the donor's masked cells. A sample needn't
match those statistics exactly. Keep the unmasked recipient cells unchanged.

To reproduce the example draws, use float32 for the statistics, the sample standard deviation (`correction=1`)
and a generator on the recipient's device seeded with `seed`. Draw a full `[1, 4, H, W]` float32 noise tensor,
then apply the mask and return the recipient's dtype. Drawing only the masked cells changes the seeded sample.

<details><summary>Hint</summary>

`t.where(selector, new, recipient)` keeps the complement bit-exact. For the control compute `values = donor[:, :, mask]` of shape [1, channels, cells] and take `std(-1)` and `mean(-1)`.

</details>

<details><summary>Expected output</summary>

Two test groups pass.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def apply_latent_patch(recipient: Tensor, donor: Tensor, mask: Tensor, mix: float = 1.0) -> Tensor:
#     """Replace the masked cells of `recipient` by (a `mix` of) `donor`; every other cell stays bit-exact."""
#     raise NotImplementedError()


# def apply_random_latent_patch(recipient: Tensor, donor: Tensor, mask: Tensor, seed: int) -> Tensor:
#     """Replace the masked cells by Gaussian noise with the per-channel mean and standard deviation of the donor's masked cells."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION
# HIDE
if MAIN:
    tests.test_apply_latent_patch(apply_latent_patch)
    tests.test_apply_random_latent_patch(apply_random_latent_patch)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - calibrated recovery

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

Implement `calibrated_recovery(recipient_score, donor_score, patched_score)`: 0 at the recipient's score and 1 at the donor's, linear in between (and beyond), whichever of the two scores is larger. It should work on floats and on tensors.

<details><summary>Hint</summary>

One line: the patched score's distance from the recipient's, over the donor's distance from the recipient's.

</details>

<details><summary>Expected output</summary>

`All tests in `test_calibrated_recovery` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def calibrated_recovery(recipient_score, donor_score, patched_score):
#     """0 at the recipient's score, 1 at the donor's."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def calibrated_recovery(recipient_score, donor_score, patched_score):
    """0 at the recipient's score, 1 at the donor's."""
    return (patched_score - recipient_score) / (donor_score - recipient_score)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_calibrated_recovery(calibrated_recovery)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - patch a UNet block

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Implement `unet_block_patch_hook(donor, mask)`, a forward hook for a UNet block. `donor` is that block's output at one call, [2, C, h, w] (both halves of the guidance batch) and `mask` is the [64, 64] latent-resolution mask.
Blocks work at lower resolutions (8 x 8 for `mid`), so resize the mask to the block's own height and width with `F.interpolate(..., mode="nearest-exact")`, then replace the masked cells with the donor's.
If the block returns a tuple, patch its first item and keep the rest.

<details><summary>Hint</summary>

`F.interpolate` wants a float tensor of shape [1, 1, H, W]; compare the result with 0.5 to get booleans back.

</details>

<details><summary>Expected output</summary>

`All tests in `test_unet_block_patch_hook` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def unet_block_patch_hook(donor: Tensor, mask: Tensor):
#     """A forward hook for one UNet block: replace the masked cells of its output (first item if a tuple) with `donor`."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def unet_block_patch_hook(donor: Tensor, mask: Tensor):
    """A forward hook for one UNet block: replace the masked cells of its output (first item if a tuple) with `donor`."""

    def replace(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        height, width = hidden.shape[-2:]
        inside = F.interpolate(mask.to(hidden.device)[None, None].float(), size=(height, width), mode="nearest-exact")[0, 0] > 0.5
        patched = t.where(inside[None, None].expand_as(hidden), donor.to(hidden), hidden)
        return (patched, *output[1:]) if isinstance(output, tuple) else patched

    return replace
# END SOLUTION
# HIDE
if MAIN:
    tests.test_unet_block_patch_hook(unet_block_patch_hook)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Stable Diffusion's loop, with a patch in it

Write out the DDIM loop so we can intervene. The prompt embeddings are ordered `[negative, positive]`.
The returned `SD15Trajectory` stores the supplied starting state in `latents[0]`. Append the scheduler
output after each update, **before** applying the next patch. Keep the last output for decoding.

For a run resumed at `first_step=k`, entry `latents[j]` is the incoming state at global step `k+j`
before a possible patch, or the final output if no steps remain. The UNet sees any edit we apply after
saving that state. Keep `timesteps` on the original full schedule.
A patch (an `SD15Patch`) says which step, which kind (`"latent"`, `"random"` or `"block"`), the donor, the mask and, for a block, which module. A latent or random patch is applied once, before call `patch.step`.
A block patch is held: at every call from `patch.step` on we install your hook with the donor's block output *of that call* (`patch.donor[index]`).
`first_step=k` starts from the given latent at step *k* instead of step 0, which is how we avoid recomputing the steps before the patch: the run from the recipient's own state at step *k* is identical to the full run.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the guided DDIM loop with a patch

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 35 minutes on this exercise.
> ```

Implement `run_sd15_latent_trajectory(unet, scheduler, prompt_embeds, initial_latents, *, num_inference_steps=20, guidance_scale=7.5, patch=None, first_step=0)`.
Call `scheduler.set_timesteps`, then for each step index `i` (skipping those below `first_step`): apply a latent or random patch if `i == patch.step`; for a block patch and `i >= patch.step`
register your block hook for this call only; run the UNet on `cat([latents, latents])` (after `scheduler.scale_model_input`) with `encoder_hidden_states=prompt_embeds`, `return_dict=False`; remove the hook; combine `unconditional + guidance_scale * (conditional - unconditional)`; take `scheduler.step(guided, timestep, latents, eta=0.0, return_dict=False)[0]`.
Return `SD15Trajectory(latents=..., timesteps=...)` with the starting latent and every later one. Raise `ValueError` for fewer than two steps. Put `@t.inference_mode()` above the function: a Stable Diffusion loop that stores gradients runs out of memory.

<details><summary>Hint</summary>

Split the UNet output batch into the reference (called `unconditional` in the formula) and prompt predictions.
Index `patch.donor` with the global step for a block patch.

</details>

<details><summary>Expected output</summary>

`All tests in `test_run_sd15_latent_trajectory` passed!` The test uses a stand-in UNet and scheduler whose every number is visible.

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @t.inference_mode()
# def run_sd15_latent_trajectory(unet, scheduler, prompt_embeds, initial_latents, *, num_inference_steps=20, guidance_scale=7.5, patch=None, first_step=0):
#     """The DDIM loop with classifier-free guidance, optionally patching one step. Returns the latent before every call."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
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
# END SOLUTION
# HIDE
if MAIN:
    tests.test_run_sd15_latent_trajectory(run_sd15_latent_trajectory)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - CLIP margins

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `clip_donor_margins(clip_model, clip_processor, images, donor_text, recipient_text, device)`.
Process the two texts (donor, recipient) with the images. Move the processor's returned batch to `device`
with its `.to(device)` method. Run CLIP and return the donor logit minus the recipient logit per image
as a CPU float tensor of shape `[n_images]`. The logits have shape `[images, texts]`. Use `@t.inference_mode()`.

<details><summary>Hint</summary>

`clip_processor(text=[...], images=images, return_tensors="pt", padding=True).to(device)`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_clip_donor_margins` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# @t.inference_mode()
# def clip_donor_margins(clip_model, clip_processor, images, donor_text, recipient_text, device):
#     """CLIP's logit for the donor text minus its logit for the recipient text, for each image."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
@t.inference_mode()
def clip_donor_margins(clip_model, clip_processor, images, donor_text, recipient_text, device):
    """CLIP's logit for the donor text minus its logit for the recipient text, for each image."""
    inputs = clip_processor(text=[donor_text, recipient_text], images=images, return_tensors="pt", padding=True).to(device)
    logits = clip_model(**inputs).logits_per_image.float().cpu()
    return logits[:, 0] - logits[:, 1]
# END SOLUTION
# HIDE
if MAIN:
    tests.test_clip_donor_margins(clip_donor_margins)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Step 0 starts from the same noise in both runs. We'll patch at indices 1 to 19, starting with the second
UNet call. In the toys, the largest effects came at the final call.

**Make a prediction first:** will latent recovery peak early and fall, rise towards the end, or settle into
a plateau? How high will it get?

**Make a prediction first:** the `mid` block is the UNet's narrowest point. If we hold its output at the
donor's value from step *k* onwards, will recovery be higher than for a single latent patch, lower or similar?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">20 cases, 58 patched runs each, in 494 s
CLIP margin gap between the donor's and the recipient's unpatched images: median 9.3, smallest 2.5
19 of 20 cases have a gap of at least 3 logits; left out: ['red square -&gt; blue square (seed 1)']</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature result: when is it decided?

Three panels, one per model. Planted toy and unplanted model: recovery against the denoising call for each layer, with the controls at the best place.
For Stable Diffusion, we patch the latent or hold the mid-block patch from each step in turn. We run the random-latent
and wrong-region controls on odd steps only. The table's last column skips step 1, so it averages 18 steps for the
latent and mid block, and nine for the controls.
Bands are 95% bootstrap intervals over cases (pairs of prompts and seeds).
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/when_is_it_decided.png" width="1100">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">       cases        patch  step 1  best step  best recovery  mean over steps 2-19
colour swaps       latent   0.119         13          0.515                 0.452
colour swaps          mid   0.018          1          0.018                -0.005
colour swaps       random                 13          0.454                 0.378
colour swaps wrong_region                 13          0.158                 0.128
 shape swaps       latent   0.117          8          0.737                 0.642
 shape swaps          mid   0.150          2          0.171                 0.025
 shape swaps       random                  9          0.393                 0.329
 shape swaps wrong_region                 19          0.090                 0.061</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Compare the solid and dashed curves. Does high recovery pick out a single step in all three models?

<details><summary>Answer</summary>

**Left and middle.** Both toys show their largest effects at the last call. The control markers sit near zero.

**Right.** The solid curves show CLIP recovery for a single latent patch. Colour recovery starts at 0.119
at step 1 and settles near 0.5, peaking at 0.515 at step 13. Shape recovery peaks at 0.737 at step 8.
A range of steps give substantial recovery on this metric. That leaves open what visual details the patch transfers.

The dashed curves show held `mid` patches. For shape, recovery reaches 0.171 at step 2 before declining.
Averaging steps 2 to 19 gives 0.025 for shape and −0.005 for colour.
The dotted curves are controls. Across odd steps 3 to 19, the wrong-region patch averages 0.13 for colour and
0.06 for shape. The random-latent patch averages 0.38 and 0.33. The noise uses the donor's per-channel means and
standard deviations. Could those statistics carry a clue? Even weakening the match to the recipient can help
the donor-minus-recipient margin.

How much does the donor beat that control by? At step 13 the colour swap scores 0.515 against 0.454, a gap of about 0.06.
For an average, give `utils.curve` the same steps (`ODD_STEPS[1:]`) for both patches. Subtract the random recovery
from the donor recovery for each case and step, then average the differences within each group. Subtracting the
table's last column would mix different sets of steps.
19 of the 20 cases are drawn. Red square into blue square with seed 1 is left out: CLIP separates its two unpatched images by only 2.5 logits, and dividing by a small number makes its recovery meaningless.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What changed in the images? Look at the centre of the icon and then the edges.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here are the first colour pair at seed 0 and two interventions starting at step 3. Treat the captions
as the requested prompts. Do the two unpatched images look like squares?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

case = cases[0]
shown = utils.run_sd_case(learner, pipe, clip, case, {"latent": (3,), "mid": (3,)}, keep={("latent", 3): "latent patch, step 3", ("mid", 3): "mid block, held from step 3"})
fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
for ax, name in zip(axes, ("donor", "recipient", "latent patch, step 3", "mid block, held from step 3")):
    ax.imshow(shown.images[name])
    ax.set_title(name if name not in ("donor", "recipient") else f"{name}: {getattr(case, name + '_text')}", fontsize=9)
    ax.axis("off")
plt.show()
print(f"CLIP recovery at step 3: latent {shown.clip['latent'][3]:.2f}, mid block {shown.clip['mid'][3]:.2f}")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sd_images.png" width="1000">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">CLIP recovery at step 3: latent 0.29, mid block 0.00</pre>

</details>

The donor looks like a round red emblem. The recipient has an intricate blue design. After the latent
patch there's red near the centre, with much of the blue design still visible at the edges. The held
mid-block result looks close to the recipient. The scores describe movement between two CLIP margins,
so 0.29 doesn't mean that 29% of the image turned red.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - Stable Diffusion

Change the prompt pair or seed in `PLAY_CASE`, the step in `PLAY_STEP` or the relative side length
in `PLAY_FRACTION`. Predict both CLIP and pixel recovery. The plot shows only the two unpatched images.
To see the patch too, add `keep={("latent", PLAY_STEP): "patched"}` to the `utils.run_sd_case` call
and display `play.images["patched"]` alongside them.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/sd_play.png" width="500">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">green square -&gt; red square (seed 3): patch at step 4, fraction 0.5: CLIP recovery 0.02, pixel recovery 0.83, outside change 0.032</pre>

</details>

For the supplied pair the pixel recovery is 0.83, yet CLIP recovery is just 0.02. Which parts of the
images contribute to each score? The Bonus returns to this disagreement across cases.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- A single latent patch gives sustained CLIP recovery across many steps on Stable Diffusion.
  The held mid-block patch has a smaller mean effect and an early peak for shape.
- Both toys show their largest regional pixel recovery at the last call. Their metric and interventions
  differ from the ones we used on Stable Diffusion.
- The random-latent control recovers 0.38 for colour and 0.33 for shape on odd steps 3 to 19. CLIP can give credit
  for damage. Compare the donor and control on the same cases and steps before measuring the extra recovery.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Why wrong-time isn't a null
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Does the donor have to come from the matching step?

In the toys we moved *both* the donor and the intervention to the mirror call and saw little recovery.
Here we'll keep the intervention fixed and vary only the donor step. This changes the question as well
as the model. How much does recovery depend on synchronising the two runs?

First compare the donor's masked latent at step *i* with the same region at step *i + gap*.
If those vectors point in similar directions, would you expect similar effects when we patch them?
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - similarity between steps

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `step_similarity(states, mask, max_gap)`. `states` is a sequence of latents [1, 4, H, W] (one per step), `mask` a [H, W] boolean mask.
For each gap 1 to `max_gap`, take the cosine similarity between the flattened masked values (all channels) of states `i` and `i + gap` for every valid `i`, and average over `i`. Return a tensor of `max_gap` values.

<details><summary>Hint</summary>

`state[..., mask]` gives the masked cells for all channels; flatten and use `F.cosine_similarity(a, b, dim=0)`.

</details>

<details><summary>Expected output</summary>

`All tests in `test_step_similarity` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def step_similarity(states, mask: Tensor, max_gap: int = 10) -> Tensor:
#     """Mean cosine similarity of the masked latent at steps i and i + gap, for gap = 1..max_gap."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def step_similarity(states, mask: Tensor, max_gap: int = 10) -> Tensor:
    """Mean cosine similarity of the masked latent at steps i and i + gap, for gap = 1..max_gap."""
    flat = [s.to(mask.device)[..., mask].flatten() for s in states]
    sims = []
    for gap in range(1, max_gap + 1):
        sims.append(t.stack([F.cosine_similarity(flat[i].float(), flat[i + gap].float(), dim=0) for i in range(len(flat) - gap)]).mean())
    return t.stack(sims)
# END SOLUTION
# HIDE
if MAIN:
    tests.test_step_similarity(step_similarity)
# END HIDE


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** the donor's latent in the patch region, compared with itself 1, 5 and 10 steps later: is the cosine similarity near 0.99, 0.8 or 0.5 at a gap of 5?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

mask64 = make_center_mask(64, 64, 0.5, device=device)
similarity = {}
for name, case in (("colour swap", cases[0]), ("shape swap", cases[5])):
    embeds = utils.encode_prompt(pipe, case.donor_prompt, device)
    states = run_sd15_latent_trajectory(pipe.unet, pipe.scheduler, embeds, utils.initial_latents(pipe, case.seed, device)).latents
    similarity[f"Stable Diffusion, {name}"] = step_similarity(states, mask64, 10).cpu().numpy()
utils.plot_similarity(similarity)
print({name: [round(float(v), 3) for v in values[[0, 4, 9]]] for name, values in similarity.items()}, "(gaps 1, 5, 10)")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/step_similarity.png" width="500">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">{'Stable Diffusion, colour swap': [0.997, 0.936, 0.756], 'Stable Diffusion, shape swap': [0.997, 0.94, 0.776]} (gaps 1, 5, 10)</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
High cosine similarity can hide differences that matter to the output. Let's patch at step 10 in four
cases, taking the donor from each even step from 2 through 18. How well do the other steps do against 10?
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

wrong_time_cases = (cases[0], cases[1], cases[5], cases[6])
DONOR_STEPS = (2, 4, 6, 8, 10, 12, 14, 16, 18)
rows = {}
for case in wrong_time_cases:
    _, rows[case.name] = utils.run_wrong_time(learner, pipe, clip, case, 10, DONOR_STEPS)
table = pd.DataFrame(rows).T
table.columns = [f"donor step {j}" for j in DONOR_STEPS]
print(table.round(2).to_string())
print("mean over cases:", {j: round(float(table[f"donor step {j}"].mean()), 2) for j in DONOR_STEPS})


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                                       donor step 2  donor step 4  donor step 6  donor step 8  donor step 10  donor step 12  donor step 14  donor step 16  donor step 18
red square -&gt; blue square (seed 0)             0.01          0.14          0.44          0.57           0.35           0.37           0.43           0.44           0.46
blue circle -&gt; red circle (seed 0)             0.37          0.47          0.46          0.55           0.55           0.59           0.62           0.64           0.66
red star -&gt; red circle (seed 0)               -0.05          0.46          0.50          0.65           0.88           0.75           0.80           0.78           0.77
blue triangle -&gt; blue circle (seed 0)          0.29          0.50          0.47          0.63           0.63           0.61           0.59           0.58           0.57
mean over cases: {2: 0.16, 4: 0.39, 6: 0.47, 8: 0.6, 10: 0.6, 12: 0.58, 14: 0.61, 16: 0.61, 18: 0.61}</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The masked latent has cosine similarity 0.997 with itself one step later, about 0.94 five steps later
and 0.76 to 0.78 ten steps later. The patch results let us test which changes matter to the CLIP margin.

The mean over four cases rises from 0.16 for donor step 2 to 0.47 for step 6. At the even steps from 8 to 18
it ranges from 0.58 to 0.61, including 0.60 for the matching step. Similar means hide real differences between
cases. Red square into blue square peaks at donor step 8 (0.57) and falls to 0.35 at the matching step.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- The masked latent changes slowly in direction. Several late donor steps give similar mean CLIP recovery
  at step 10. Either observation leaves open which details the states share.
- A mismatched donor time can still produce substantial recovery. The toy comparison moved the intervention
  too, so we can't attribute the difference between experiments to model architecture alone.
- A patch tells us how much the output moves under that intervention. The time of the original decision
  remains an open question.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 🎯 Held-out Quiz
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You've patched a planted toy, a small model we trained and Stable Diffusion. We ran five more experiments and haven't shown you any of them. Before you see the results, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you exactly which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you made in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran: **Easy** is something you built, used on a case it was designed for; **Medium** is one setting beyond the range you ran; **Hard** is a regime you never saw, or a number rather than a direction.

**Scoring.** The right interval earns full points and any other interval earns nothing; a ranking earns one point for each pair of runs you order correctly. There are 14 points in total. The score is for you: it isn't saved or sent anywhere.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

**The baseline.** Every question changes one call from this lesson.
In your runs the planted toy recovered 0.98 at its planted site (`concept`, call 1), and Stable Diffusion (seed 0 and 1, guidance 7.5, a patch covering half the width, the pairs you ran) reached a best latent recovery of about 0.5 over the usable cases (0.61 on the four cases the quiz uses), and about about 0.0 with a held mid-block patch.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. The planted site, another call &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 1 you swept every call of the planted toy and found the best recovery at `concept`, call 1.

**This question changes.** The call: 4, in the middle of the eight. The pairs and the noise stay the same; three planted models, trained with seeds 0, 1 and 2.

```diff
- patch = ActivationPatch("concept", 1, cache.values[(1, "concept")], target_mask)
+ patch = ActivationPatch("concept", 4, cache.values[(4, "concept")], target_mask)
```

**What is the median of the three models' mean recovery scores?** First average over the examples for each model.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.20 | 0.20 to 0.40 | 0.40 to 0.80 | 0.80 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q2. A smaller patch &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 the patch covered half the width and half the height of the latent, and you read the best latent recovery from the curve.

**This question changes.** The fraction: a quarter of the width and height (one sixteenth of the area).

```diff
- mask = make_center_mask(64, 64, fraction=0.5)
+ mask = make_center_mask(64, 64, fraction=0.25)
```

**What is the best latent recovery over the 19 steps?** Run on four cases (the first two colour pairs and the first two shape pairs, seed 0), averaged over the cases, then the best step; the answer is that number.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.20 | 0.20 to 0.35 | 0.35 to 0.55 | 0.55 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q3. Three blocks &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you patched the `mid` block's output, held from step *k* on. The UNet has `down` blocks before it and `up` blocks after it.

**This question changes.** The block, at step 3.

```diff
- SD15Patch(3, "block", donor_mid_outputs, mask, block=unet.mid_block)
+ SD15Patch(3, "block", donor_outputs, mask, block=utils.BLOCKS[name](unet))   # name = "down", "mid", "up"
```

**Rank the three runs by CLIP recovery, lowest to highest**, writing runs as e.g. `C < B = A`, with `=` for two within 0.075 of each other. The runs are **A** `down` (`down_blocks[1]`), **B** `mid` and **C** `up` (`up_blocks[1]`). Each value is the mean over the same four cases as Q2.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q4. A new pair &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 you patched the latent at each of 19 steps for ten prompt pairs and found how early the recovery curve gets going.

**This question changes.** The pair: a swap you didn't run, a green triangle into a yellow star (colour and shape both change). The caption for CLIP is "a green triangle icon" against "a yellow star icon". Seeds 0 and 1.

```diff
- Case("shape", ("red", "circle"), ("red", "square"), seed)
+ Case("shape", ("green", "triangle"), ("yellow", "star"), seed)
```

**At which step does the mean (over the two seeds) latent-patch recovery first reach 80% of its best value over the 19 steps?** Steps are indices 1 to 19.

| a | b | c | d | e |
|---|---|---|---|---|
| steps 1 to 2 | steps 3 to 5 | steps 6 to 9 | steps 10 to 14 | steps 15 to 19 |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q5. Less guidance &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In Part 3 every run used classifier-free guidance with scale 7.5: the prompt pulls the picture hard toward itself.

**This question changes.** The guidance scale: 3, for the donor, the recipient and the patched runs alike.

```diff
- run_sd15_latent_trajectory(unet, scheduler, embeds, start, guidance_scale=7.5)
+ run_sd15_latent_trajectory(unet, scheduler, embeds, start, guidance_scale=3.0)
```

**What is the best latent recovery over the 19 steps?** The same four cases as Q2, averaged, then the best step.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.10 | 0.10 to 0.30 | 0.30 to 0.50 | 0.50 to 0.70 | 0.70 or more |
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Your answers

Fill in every answer before you open any Reveal below.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the key, and your score. (The key is written out in the cell below. If you'd rather not see it before you've answered, answer first.)
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

quiz = Quiz({
    "Q1": Interval("a", points=2),
    "Q2": Interval("c", points=3),
    "Q3": Ranking("B < C = A"),
    "Q4": Interval("b", points=3),
    "Q5": Interval("d", points=3),
})
quiz.score(my_answers)


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: the planted site, another call</summary>

Patching `concept` at call 4 recovers **0.002, 0.002 and 0.002** for planted models trained with seeds 0, 1 and 2 (median 0.002), against 0.98 at call 1 in Part 1.

**Answer: a.**

**The mental model.** The heat map of Part 1 was dark at every call but the last. The label is written into the planted features at every call, so a patch at call 4 changes that call's prediction and the next call starts again from the label and the noisy image.

If you chose b or higher, you expected at least 5% recovery. Compare the 0.002 at call 4 with the 0.98 at call 1. How many calls can still overwrite the patch in each case?
</details>

<details>
<summary>Reveal - Q2: a smaller patch</summary>

With a quarter of the width and height the mean latent recovery over the four cases peaks at **0.27** (step 6), against **0.61** at a half for the same cases.

**Answer: c.**

**The mental model.** Recovery is measured in the region we patch, and a smaller patch carries less of the donor's picture: most of the object stays the recipient's. The curve keeps the shape of Part 3, rising over the first steps and then staying, only lower.

If you chose a or b, you expected a small patch to carry almost nothing. If you chose d or e, you expected recovery not to depend on how much of the object the patch covers.
</details>

<details>
<summary>Reveal - Q3: three blocks</summary>

Held from step 3 on, the `down` block recovers **0.15**, the `mid` block **0.00** and the `up` block **0.10** (means over the four cases). With 0.075 as the tolerance, `up` and `down` are tied and `mid` is lower.

**Answer: B < C = A.**

**The mental model.** A block's output is recomputed from the latent and the skip connections at every call, so a patch on it is mostly overwritten, however long we hold it: all three recover far less than a latent patch at the same step.
The `mid` block is the UNet's narrowest point, but it isn't where the concept sits in a form that later calls can't recompute.

If you chose `mid` highest, you expected the bottleneck to carry the colour. If you chose all three equal, you were within the tolerance of `up` and `down`, but not of `mid`.
</details>

<details>
<summary>Reveal - Q4: a new pair</summary>

For a green triangle into a yellow star (CLIP margin gaps 13.9 and 18.4 for seeds 0 and 1), the mean latent recovery is **0.16, 0.29, 0.43 and 0.63** at steps 1 to 4, and then stays between 0.57 and 0.72, with a plateau of 0.71 to 0.72 from step 11.
80% of the best value (0.72) is 0.58, first reached at **step 4**.

**Answer: b.**

**The mental model.** Part 3's curves rise over the first few steps and then stay: once the donor's latent is in the region the later steps keep it. A pair you haven't run behaves like the ones you did.

If you chose a, you expected the latent to carry the concept from the first step (it recovers 0.16 there). If you chose c to e, you expected the concept to build up over most of the run.
</details>

<details>
<summary>Reveal - Q5: less guidance</summary>

With guidance 3 the best mean latent recovery is **0.57** (step 16), against **0.61** at guidance 7.5 on the same four cases. The curve is slower: 0.39 at step 6 against 0.53 at guidance 7.5.

**Answer: d.**

**The mental model.** Guidance pulls each step toward the prompt. With less of it the recipient's prompt pulls less hard against the donor's latent, but the donor's concept is also rendered less strongly, and the two roughly cancel in the best recovery.
What changes is the timing: the donor's latent takes longer to win.

If you chose a or b, you expected a weak guidance to wipe out the effect. If you chose e, you expected the patch to work better when the prompt is less insistent.
</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself - reproduce one result

Q1 is the cheapest: it needs only the toy. Train another planted model with a different seed and look at call 4.

```python
t.manual_seed(5)
other = PlantedDenoiser()
utils.train_denoiser(other, steps=350, device=device)
cache5 = ActivationCache()
denoise_trajectory(other, clean_labels, toy_noise, schedule, cache=cache5)
corrupt5 = denoise_trajectory(other, corrupt_labels, toy_noise, schedule)
patched5 = denoise_trajectory(other, corrupt_labels, toy_noise, schedule, patch=ActivationPatch("concept", 4, cache5.values[(4, "concept")], target_mask))
print(regional_causal_metric(clean_image, corrupt5, patched5, target_mask)[0].mean())
```

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reruns all the key runs and draws the figure below. You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the key above matches what the runs produced.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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
EDGES = {"Q1": [0.05, 0.20, 0.40, 0.80], "Q2": [0.10, 0.20, 0.35, 0.55], "Q4": [2.5, 5.5, 9.5, 14.5], "Q5": [0.10, 0.30, 0.50, 0.70]}
measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
for name, value in measured.items():
    letter = interval_of(value, EDGES[name])
    assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
assert Ranking.from_values(q3_values, eps=0.075).key_text == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3_values, eps=0.075).key_text}"
print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
if t.cuda.is_available():
    print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="1200">
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: recovery at concept, call 4, seeds 0-2: [0.002, 0.002, 0.002]; median 0.002
Q2: best latent recovery with fraction 0.25 (per step, mean over cases): [0.07, 0.01, 0.1, 0.14, 0.22, 0.23, 0.27, 0.23, 0.24, 0.21, 0.21, 0.22, 0.22, 0.22, 0.22, 0.22, 0.22, 0.22, 0.23]; best 0.268
Q3: recovery at step 3, held block patch (A down, B mid, C up): {'A': 0.15, 'B': 0.003, 'C': 0.102}
Q4: recovery by step for green triangle into yellow star: [0.16, 0.29, 0.43, 0.63, 0.62, 0.57, 0.63, 0.66, 0.66, 0.68, 0.71, 0.71, 0.72, 0.72, 0.72, 0.71, 0.71, 0.71, 0.72]; first step at 80% of its best value: 4; margin gaps [13.9, 18.4]
Q5: best latent recovery with guidance 3 (per step): [0.12, 0.26, 0.2, 0.31, 0.26, 0.39, 0.36, 0.36, 0.36, 0.4, 0.42, 0.44, 0.47, 0.54, 0.56, 0.57, 0.55, 0.55, 0.53]; best 0.568
baseline (fraction 0.5, guidance 7.5) on the same four cases: best latent recovery 0.606
key runs took 138 s
The key matches the runs: {'Q1': 'a', 'Q2': 'c', 'Q3': 'B &lt; C = A', 'Q4': 'b', 'Q5': 'd'}
Peak GPU memory of this whole run: 3.4 GiB</pre>

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I read this figure?</summary>

One panel per question. **Q1:** the planted toy's recovery at call 1 (Part 1) and at call 4 (median of three models). **Q2:** latent recovery by step at fraction 0.5 and 0.25. **Q3:** held block patches at step 3. **Q4:** recovery by step for the new pair.
**Q5:** latent recovery by step at guidance 7.5 and 3.

</details>

## What this quiz tested

- **A planted site is only visible at one call** (Q1): the label is rewritten at every call, so a patch at another call is forgotten.
- **Recovery depends on how much you patch** (Q2): a quarter of the width recovers less than half as much as a half.
- **A block's output is recomputed** (Q3): block patches recover far less than latent patches, whatever the block.
- **The latent's recovery curve is general** (Q4): a new pair rises over the first few steps and then stays.
- **Guidance changes the timing more than the size** (Q5): with a lower scale the best recovery is about the same, reached later.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# ☆ Bonus
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What have we learned?

On the planted toy, `concept` at call 1 gives the highest mean regional recovery (0.983). Patching either
downstream block at that call also recovers about 0.95. On the unplanted toy, `block3` and `block4`
are nearly tied at the last call (0.805 and 0.806).

On Stable Diffusion a single latent patch gives sustained CLIP recovery, peaking at 0.52 for colour
and 0.74 for shape. A held mid-block patch peaks at 0.171 for shape but averages only 0.025 for shape
over steps 2 to 19. These measurements tell us when we can change a score. A unique decision time
would be a stronger claim.
Wrong-region patches recover about 0.1, and nearby donor steps often work too. Across all 19 usable cases and all
ten odd steps, the random-latent patch averages 0.32 CLIP recovery and −0.15 pixel recovery. The CLIP margin can
move towards the donor even as the pixels move further away.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Predicting when a model commits to a class

A model that denoises from noise has to "commit" to one of the classes in its data at some point. Biroli et al.
(*Dynamical regimes of diffusion models*) predict when from the data alone: the noise has to be weak enough that the data's biggest direction of spread, the top eigenvalue of its covariance, isn't swamped.
With noise variance $\sigma^2 = (1-\bar\alpha)/\bar\alpha$ on the scale of the signal, classes become distinguishable when $\sigma^2$ falls to about $\lambda_{\max}$.
We write the prediction as a noise level, and check it against a classifier on noised data: the accuracy of a nearest-class-mean rule on noised samples should go from chance to perfect around that level.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - the speciation noise level

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Implement `speciation_noise_level(data)`: for `data` of shape [n, ...] return the top eigenvalue of its covariance (centre the data first and divide by `n`, not `n - 1`), flattening everything but the first dimension.

<details><summary>Hint</summary>

`t.linalg.eigvalsh` returns eigenvalues in ascending order.

</details>

<details><summary>Expected output</summary>

`All tests in `test_speciation_noise_level` passed!`

</details>
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

# EXERCISE
# def speciation_noise_level(data: Tensor) -> Tensor:
#     """The top eigenvalue of the data's covariance: the noise variance at which its biggest direction of spread is swamped."""
#     raise NotImplementedError()
# END EXERCISE
# SOLUTION
def speciation_noise_level(data: Tensor) -> Tensor:
    """The top eigenvalue of the data's covariance: the noise variance at which its biggest direction of spread is swamped."""
    flat = data.flatten(1).double()
    centred = flat - flat.mean(0)
    covariance = centred.T @ centred / len(flat)
    return t.linalg.eigvalsh(covariance)[-1]
# END SOLUTION
# HIDE
if MAIN:
    tests.test_speciation_noise_level(speciation_noise_level)
# END HIDE


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">top eigenvalue of the 24 images' covariance: 7.3
noise variance    0.1: nearest-mean accuracy at identifying the colour 1.00
noise variance      1: nearest-mean accuracy at identifying the colour 1.00
noise variance      3: nearest-mean accuracy at identifying the colour 0.96
noise variance     10: nearest-mean accuracy at identifying the colour 0.79
noise variance     30: nearest-mean accuracy at identifying the colour 0.71
noise variance    100: nearest-mean accuracy at identifying the colour 0.42
noise variance    300: nearest-mean accuracy at identifying the colour 0.50
noise variance   1000: nearest-mean accuracy at identifying the colour 0.38</pre>

</details>

The top covariance eigenvalue is 7.3. Colour accuracy on noised images is 0.96 at variance 3 and
0.79 at 10. Even at 30 it's 0.71, well above the chance level of one third. With only 24 samples per
noise level, this looks more like a gradual decline than a sharp threshold at 7.3.

At call 8 the *forward* schedule has noise variance $(1-\bar\alpha_8)/\bar\alpha_8 = 1.97$ on the scale
of the images. But `toy_pairs` starts sampling from pure Gaussian noise. Our classifier saw clean
images with noise added. Its accuracy can't tell us when the denoiser first uses the colour label.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Anomaly hunting

Find a case where CLIP recovery and pixel recovery disagree (each `CaseResult` in `sd_results` holds both, as `result.clip` and `result.pixel`, by patch kind and step) and diagnose it. Possibilities:
CLIP recognises the donor's colour although the region's pixels are damaged; the donor colour appears in the region but CLIP's margin barely moves; the random-latent control scores high with CLIP because it destroys the recipient's colour rather than adding the donor's.
Record the image, both numbers and the experiment you would run next.
'''


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

rows = []
for r in usable:
    for kind in ("latent", "random"):
        for step, value in r.clip[kind].items():
            rows.append({"case": r.case.name, "patch": kind, "step": step, "CLIP recovery": value, "pixel recovery": r.pixel[kind][step]})
frame = pd.DataFrame(rows)
frame["gap"] = frame["CLIP recovery"] - frame["pixel recovery"]
print(frame.sort_values("gap", ascending=False).head(6).round(2).to_string(index=False))
print("mean CLIP vs pixel recovery:", frame.groupby("patch")[["CLIP recovery", "pixel recovery"]].mean().round(3).to_dict("index"))


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                                 case  patch  step  CLIP recovery  pixel recovery  gap
blue triangle -&gt; blue circle (seed 0) random    19           0.68           -0.62 1.30
blue triangle -&gt; blue circle (seed 0) random    17           0.68           -0.61 1.29
   blue circle -&gt; red circle (seed 1) random    15           1.03           -0.21 1.24
blue triangle -&gt; blue circle (seed 0) random    15           0.63           -0.61 1.24
blue triangle -&gt; blue circle (seed 0) random    11           0.61           -0.60 1.21
   blue circle -&gt; red circle (seed 1) random    19           0.91           -0.30 1.21
mean CLIP vs pixel recovery: {'latent': {'CLIP recovery': 0.529, 'pixel recovery': 0.693}, 'random': {'CLIP recovery': 0.323, 'pixel recovery': -0.147}}</pre>

</details>

The biggest gaps are all random-latent patches.
On blue triangle into blue circle (seed 0) the random patch has a CLIP recovery of 0.6 to 0.7 and a pixel recovery of -0.6, and on blue circle into red circle (seed 1) it reaches a CLIP recovery of 1.03 with a pixel recovery of -0.21.
The donor patch averages 0.53 CLIP and 0.69 pixel recovery across all 19 patch steps. The random patch averages
0.32 CLIP and −0.15 pixel recovery across the ten odd steps. Look at those last two scores together. A patch
can move the region further from the donor's pixels while still gaining ground on CLIP's donor-minus-recipient
margin. Could weakening the match to the recipient be enough?
Run next: a patch from a *different prompt's* latent (a shuffled donor) instead of noise, and a CLIP score against a null text ("an icon") instead of the recipient's text.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this lesson doesn't show

- **That CLIP margins measure the concept.** A random patch scores 0.32 on average across all recorded random patches.
  We dropped one case with a gap of only 2.5 logits. Pixel recovery measures the fractional reduction in root mean
  square distance to the donor inside the mask. It can go negative if the patch moves the pixels further away.
- **Many prompts.** Ten prompt pairs from one template, two seeds, centred square patches covering half the width: a different layout, an off-centre object or another template could move every number.
- **That a block holds the concept.** We held a block's output from step *k* on, but never patched the skip connections around it, which carry the recipient's own features. A near-zero block patch says only that this patch doesn't move the output.
- **Real models trained like ours.** The planted and unplanted toys are 24-image worlds with an x0-predicting denoiser and a deterministic sampler, and the unplanted one was trained for 350 steps. Their "last call only" says what *this* sampler does, not what a long-trained DDPM does.
- **That a patch is a decision time.** Recovery at a step says a patched state moves the output, not that the model decided then.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Further investigations

1. Patch the up block and the down block's *skip connections* as well as their outputs. Does a block patch recover once the recipient can't route around it?
2. Take the donor's latent from the *recipient's own* trajectory at another step (a time-shuffled self patch). How much of the recovery is the donor's concept and how much is "any latent from a later step"?
3. Repeat Part 2 with the tiny model of [13.1](../part1_diffusion_cross_attention/13.1_Diffusion_Models_and_Cross-Attention_Attribution_exercises.ipynb), which a text cross-attention conditions on a colour and a shape word.

## Reading

- [Activation patching in 1.4.1](../../../chapter1_transformer_interp/exercises/part41_indirect_object_identification/1.4.1_Indirect_Object_Identification_exercises.ipynb): clean and corrupt runs, and how calibration and controls work for transformers.
- [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) (Song et al.): the deterministic sampler that makes matched interventions possible.
- [Dynamical regimes of diffusion models](https://www.nature.com/articles/s41467-024-54281-3) (Biroli et al.): speciation and collapse times from the data's covariance.
- In [13.1](../part1_diffusion_cross_attention/13.1_Diffusion_Models_and_Cross-Attention_Attribution_exercises.ipynb) you draw a heat map of Stable Diffusion 1.5's cross-attention for each word, then compare deleting a colour word with blocking attention to it. Here you patch latents and UNet block outputs.
'''

