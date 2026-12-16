# %%


MAIN = __name__ == "__main__"

# %%

import sys
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from IPython import get_ipython
from torch import Tensor
from tqdm.auto import tqdm

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter13_image_generation_interpretability.exercises.part3_concept_directions_lora import tests, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")

# %%

if MAIN:
    pipe = utils.load_sd15(device)
    clip = utils.load_clip(device)
    unet = pipe.unet
    ALPHAS = pipe.scheduler.alphas_cumprod.to(device)
    first = utils.generate(pipe, ["a photo of a house with a garden"] * 2 + ["a photo of a church in a field"] * 2, [0, 1, 0, 1])
    fig = utils.show_images(first, ["house, seed 0", "house, seed 1", "church, seed 0", "church, seed 1"], title="Stable Diffusion 1.5, 20 steps, no edits")
    plt.show()

# %%

def clip_margin(image_features: Tensor, positive: Tensor, negative: Tensor) -> Tensor:
    """100 x (cosine to the positive text - cosine to the negative text), one per image."""
    return 100 * (image_features @ positive - image_features @ negative)


def zero_shot_rate(image_features: Tensor, label_features: Tensor, target: int) -> float:
    """The fraction of images whose most similar label is label number `target`."""
    return (image_features @ label_features.T).argmax(-1).eq(target).float().mean().item()
if MAIN:
    tests.test_clip_scores(clip_margin, zero_shot_rate)

# %%

def colour_mask(image_a: Tensor, image_b: Tensor, threshold: float = 0.25, window: int = 9) -> Tensor:
    """A boolean [H, W] mask of where two images differ by more than `threshold`, smoothed over a window."""
    differs = ((image_a - image_b).abs().mean(0) > threshold).float()
    return F.avg_pool2d(differs[None, None], window, stride=1, padding=window // 2)[0, 0] > 0.5


def region_change(base: Tensor, edited: Tensor, mask: Tensor) -> tuple[float, float]:
    """(mean redness change inside the mask, RMS pixel change outside the mask)."""
    redness = lambda image: image[0] - (image[1] + image[2]) / 2
    colour_shift = (redness(edited) - redness(base))[mask].mean()
    background_change = (edited - base)[:, ~mask].square().mean().sqrt()
    return float(colour_shift), float(background_change)
if MAIN:
    tests.test_region_change(colour_mask, region_change)

# %%

def record_midblock_hook(store: list):
    """A forward hook that appends a copy of the conditional half of the mid block's output to `store` at every call."""

    def hook(module, inputs, output):
        store.append(output[output.shape[0] // 2 :].detach().clone())

    return hook


def steer_midblock_hook(direction: Tensor, scale: float, steps: set[int]):
    """A forward hook that adds scale * direction[k] to the conditional half of the mid block's output at call k, for k in `steps`."""
    calls = {"n": 0}

    def hook(module, inputs, output):
        step = calls["n"]
        calls["n"] += 1
        if step not in steps:
            return None
        output = output.clone()
        output[output.shape[0] // 2 :] += scale * direction[step].to(output)
        return output

    return hook


def hspace_direction(acts_a: Tensor, acts_b: Tensor) -> Tensor:
    """Difference of means over generations: [generations, steps, C, h, w] x 2 -> [steps, C, h, w]."""
    return acts_a.mean(0) - acts_b.mean(0)


def random_direction_like(direction: Tensor, seed: int) -> Tensor:
    """A Gaussian direction with the same norm as `direction` at every step."""
    noise = t.randn(direction.shape, generator=t.Generator("cpu").manual_seed(seed))
    return noise * (direction.flatten(1).norm(dim=1) / noise.flatten(1).norm(dim=1)).view(-1, 1, 1, 1)
if MAIN:
    tests.test_midblock_hooks(record_midblock_hook, steer_midblock_hook)
    tests.test_hspace_direction(hspace_direction, random_direction_like)

# %%

if MAIN:
    def capture_midblock(pipe, prompts: list[str], seeds: list[int]) -> Tensor:
        """Draw each prompt with the recording hook on the mid block: [generations, steps, 1280, 8, 8] (on the CPU, float32)."""
        store: list[Tensor] = []
        utils.generate(pipe, prompts, seeds, hooks=[(pipe.unet.mid_block, record_midblock_hook(store))])
        return t.stack(store, dim=1).float().cpu()
    
    
    FIT_OBJECTS = [("car", "street"), ("bus", "field"), ("boat", "lake"), ("house", "hill"), ("bicycle", "beach"), ("chair", "garden")]
    TEST_OBJECTS = [("truck", "road"), ("tent", "meadow"), ("bench", "park"), ("barn", "farm")]
    FIT_SEEDS, TEST_SEEDS = list(range(10, 16)), [30, 31, 32, 33]
    coloured = lambda colour, obj: f"a {colour} {obj[0]} on a {obj[1]}"
    
    red_acts = capture_midblock(pipe, [coloured("red", o) for o in FIT_OBJECTS], FIT_SEEDS)
    blue_acts = capture_midblock(pipe, [coloured("blue", o) for o in FIT_OBJECTS], FIT_SEEDS)
    colour_direction = hspace_direction(red_acts, blue_acts)
    pool = t.cat([red_acts, blue_acts])
    split = t.randperm(len(pool), generator=t.Generator().manual_seed(0))
    shuffled_direction = hspace_direction(pool[split[:6]], pool[split[6:]])
    random_direction = random_direction_like(colour_direction, seed=0)
    print(f"direction shape {tuple(colour_direction.shape)}; norm per step (steps 0, 5, 10, 15, 19): {[round(float(colour_direction[k].norm())) for k in (0, 5, 10, 15, 19)]}")
    print(f"cosine between the real and the shuffled-label direction: {float(F.cosine_similarity(colour_direction.flatten(), shuffled_direction.flatten(), dim=0)):.2f}")
    
    # The test pictures: blue (the starting point), red (what a real red prompt draws), and the mask of where they differ.
    blue_test = utils.generate(pipe, [coloured("blue", o) for o in TEST_OBJECTS], TEST_SEEDS)
    red_test = utils.generate(pipe, [coloured("red", o) for o in TEST_OBJECTS], TEST_SEEDS)
    masks = [colour_mask(b, r) for b, r in zip(blue_test, red_test)]
    print(f"the mask covers {np.mean([float(m.float().mean()) for m in masks]):.0%} of each test picture on average")
    
    
    def edit_colour(direction: Tensor, scale: float, steps: set[int]) -> Tensor:
        """Draw the four blue test pictures with the direction added to the mid block at `steps`."""
        return utils.generate(pipe, [coloured("blue", o) for o in TEST_OBJECTS], TEST_SEEDS, hooks=[(unet.mid_block, steer_midblock_hook(direction, scale, steps))])
    
    
    def mean_region_change(edited: Tensor) -> tuple[float, float]:
        """Colour shift and background change, averaged over the four test pictures."""
        return tuple(float(np.mean(v)) for v in zip(*[region_change(b, e, m) for b, e, m in zip(blue_test, edited, masks)]))
    
    
    ALL_STEPS = set(range(20))
    print(f"a real red prompt:      colour shift {mean_region_change(red_test)[0]:+.3f}, background change {mean_region_change(red_test)[1]:.3f}")
    print(f"nothing (blue again):   colour shift {mean_region_change(blue_test)[0]:+.3f}, background change {mean_region_change(blue_test)[1]:.3f}")

# %%

if MAIN:
    SCALE = 4.0
    rows = {
        "real direction, all 20 steps": edit_colour(colour_direction, SCALE, ALL_STEPS),
        "real direction, first 5 steps": edit_colour(colour_direction, SCALE, set(range(5))),
        "real direction, last 5 steps": edit_colour(colour_direction, SCALE, set(range(15, 20))),
        "random direction, all 20 steps": edit_colour(random_direction, SCALE, ALL_STEPS),
        "shuffled-label direction, all 20": edit_colour(shuffled_direction, SCALE, ALL_STEPS),
    }
    print(f"{'(scale 4)':34s}{'colour shift':>14s}{'background change':>20s}")
    for name, images in rows.items():
        shift, background = mean_region_change(images)
        print(f"{name:34s}{shift:>+14.3f}{background:>20.3f}")
    fig = utils.show_images(
        t.stack([blue_test[3], red_test[3], rows["real direction, all 20 steps"][3], rows["random direction, all 20 steps"][3],
                 blue_test[1], red_test[1], rows["real direction, all 20 steps"][1], rows["random direction, all 20 steps"][1]]),
        ["blue barn (start)", "real red barn", "h-space edit", "random edit", "blue tent (start)", "real red tent", "h-space edit", "random edit"],
        columns=4, title="Turning it red in h-space (scale 4, all steps) against a random direction of the same norm",
    )
    plt.show()

# %%

@contextmanager
def apply_slider(lora: dict[str, utils.LoRALinear], scale: float):
    """Set every adapter layer's scale for the duration of a `with` block, then restore the old scales."""
    old = {name: layer.scale for name, layer in lora.items()}
    for layer in lora.values():
        layer.scale = scale
    try:
        yield
    finally:
        for name, layer in lora.items():
            layer.scale = old[name]
if MAIN:
    tests.test_apply_slider(apply_slider)

# %%

def slider_loss(unet, lora, x_t: Tensor, timesteps: Tensor, neutral: Tensor, positive: Tensor, negative: Tensor, eta: float = 2.0) -> Tensor:
    """MSE between the adapted model's prediction for the neutral prompt and eps(neutral) + eta (eps(positive) - eps(negative)) from the frozen model."""
    with t.no_grad(), apply_slider(lora, 0.0):
        eps = unet(x_t.repeat(3, 1, 1, 1), timesteps.repeat(3), encoder_hidden_states=t.cat([neutral, positive, negative]), return_dict=False)[0].float()
        eps_neutral, eps_positive, eps_negative = eps.chunk(3)
        target = eps_neutral + eta * (eps_positive - eps_negative)
    with apply_slider(lora, 1.0):
        student = unet(x_t, timesteps, encoder_hidden_states=neutral, return_dict=False)[0].float()
    return F.mse_loss(student, target)
if MAIN:
    tests.test_slider_loss(slider_loss)

# %%

LOSS_SCALE = 1024.0


def train_slider(unet, lora, loss_fn, latents: Tensor, alphas_cumprod: Tensor, steps: int = 300, lr: float = 2e-4, seed: int = 0) -> list[float]:
    """Train the adapter's parameters to minimise loss_fn(x_t, timesteps, index) on noised copies of `latents`."""
    generator = t.Generator("cpu").manual_seed(seed)
    optimizer = t.optim.AdamW(utils.lora_parameters(lora), lr=lr, weight_decay=0.0)
    losses = []
    for _ in tqdm(range(steps), desc="training"):
        index = t.randint(0, len(latents), (1,), generator=generator)
        timesteps = t.randint(100, 900, (1,), generator=generator).to(latents.device)
        noise = t.randn(latents[index].shape, generator=generator)
        x_t = utils.add_noise(latents[index], noise, timesteps, alphas_cumprod)
        loss = loss_fn(x_t, timesteps, index)
        optimizer.zero_grad(set_to_none=True)
        (loss * LOSS_SCALE).backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses
if MAIN:
    tests.test_train_slider(train_slider)

# %%

if MAIN:
    TRAIN_SCENES = ["a village", "a street in a town", "a forest road", "a lake with a boat", "a farm", "a park with a bench", "a harbour", "a mountain valley"]
    HELD_SCENES = ["a house with a garden", "a bridge over a river", "a church in a field"]
    neutral_prompt = lambda scene: f"a photo of {scene}"
    WINTER, SUMMER = ", in winter, covered in snow", ", in summer, green and sunny"
    embed = lambda texts: pipe.encode_prompt(texts, device, 1, False)[0]  # conditional embeddings only, [n, 77, 768]
    
    # 16 clean latents from the base model, two per scene; embeddings for the same 16 in the same order.
    train_prompts = [neutral_prompt(s) for s in TRAIN_SCENES] * 2
    clean_latents = utils.generate(pipe, train_prompts, list(range(100, 116)), output="latent").clone()
    neutral_emb, winter_emb, summer_emb = embed(train_prompts), embed([p + WINTER for p in train_prompts]), embed([p + SUMMER for p in train_prompts])
    
    lora = utils.inject_lora(unet, rank=4)
    print(f"{len(lora)} adapted layers, {sum(p.numel() for p in utils.lora_parameters(lora)) / 1e6:.2f} M trainable numbers, {sum(p.numel() for p in unet.parameters() if not p.requires_grad) / 1e6:.0f} M frozen")
    slider_loss_fn = lambda x_t, timesteps, i: slider_loss(unet, lora, x_t, timesteps, neutral_emb[i], winter_emb[i], summer_emb[i], eta=2.0)
    losses = train_slider(unet, lora, slider_loss_fn, clean_latents, ALPHAS, steps=300, lr=2e-4, seed=0)
    slider_state = utils.lora_state(lora)
    print(f"loss: first 20 steps {np.mean(losses[:20]):.5f}, last 20 steps {np.mean(losses[-20:]):.5f}")

# %%

if MAIN:
    winter_text = utils.clip_text_features(clip, ["a photo in winter, covered in snow", "a photo in summer, green and sunny"])
    winter_margin = lambda images: clip_margin(utils.clip_image_features(clip, images), winter_text[0], winter_text[1])
    HELD_PROMPTS = [neutral_prompt(s) for s in HELD_SCENES] * 2  # three scenes x two seeds
    HELD_SEEDS = [0, 1, 2, 3, 4, 5]
    SCALES = [-2, -1, 0, 1, 2]
    
    
    def draw_with_slider(scale: float) -> Tensor:
        """The six held-out pictures with the adapter's dial set to `scale`."""
        with apply_slider(lora, scale):
            return utils.generate(pipe, HELD_PROMPTS, HELD_SEEDS)
    
    
    slider_images = {scale: draw_with_slider(scale) for scale in SCALES}
    slider_margins = {scale: winter_margin(images) for scale, images in slider_images.items()}
    print(f"{'scale':>6s}{'mean winter margin':>22s}   per picture")
    for scale in SCALES:
        print(f"{scale:>+6d}{float(slider_margins[scale].mean()):>22.2f}   {[round(float(m), 1) for m in slider_margins[scale]]}")
    fig = utils.show_images(
        t.stack([slider_images[s][k] for k in (0, 1, 2) for s in (-2, 0, 2)]),
        [f"{name}, scale {s:+d}" for name in ("house", "bridge", "church") for s in (-2, 0, 2)],
        columns=3, title="The slider on three scenes it never saw",
    )
    plt.show()

# %%

if MAIN:
    utils.reset_lora(lora, seed=0)
    swapped_loss_fn = lambda x_t, timesteps, i: slider_loss(unet, lora, x_t, timesteps, neutral_emb[i], summer_emb[i], winter_emb[i], eta=2.0)
    swapped_losses = train_slider(unet, lora, swapped_loss_fn, clean_latents, ALPHAS, steps=300, lr=2e-4, seed=0)
    swapped_state = utils.lora_state(lora)
    swapped_images = {scale: draw_with_slider(scale) for scale in SCALES}
    swapped_margins = {scale: winter_margin(images) for scale, images in swapped_images.items()}
    print(f"{'scale':>6s}{'swapped slider':>16s}{'winter slider':>16s}")
    for scale in SCALES:
        print(f"{scale:>+6d}{float(swapped_margins[scale].mean()):>16.2f}{float(slider_margins[scale].mean()):>16.2f}")
    utils.load_lora_state(lora, slider_state)  # back to the winter slider

# %%

def lora_update_svd(lora: dict[str, utils.LoRALinear]) -> dict[str, tuple[Tensor, Tensor, Tensor]]:
    """{name: (U, S, Vh)}: the thin SVD of each layer's update B @ A."""
    svds = {}
    for name, layer in lora.items():
        # ΔW = B A with B [out, r] and A [r, in]: QR both thin factors, then the SVD of a tiny r x r matrix is exact.
        q_b, r_b = t.linalg.qr(layer.B.detach().float().cpu())
        q_a, r_a = t.linalg.qr(layer.A.detach().float().cpu().T)
        u_small, S, vh_small = t.linalg.svd(r_b @ r_a.T)
        svds[name] = (q_b @ u_small, S, vh_small @ q_a.T)
    return svds


def rank_truncate(svds: dict[str, tuple[Tensor, Tensor, Tensor]], k: int) -> dict[str, tuple[Tensor, Tensor]]:
    """{name: (B_k, A_k)} with B_k @ A_k the best rank-k approximation of each update."""
    state = {}
    for name, (U, S, Vh) in svds.items():
        if not 1 <= k <= len(S):
            raise ValueError(f"k must be between 1 and the adapter's rank ({len(S)}), got {k}")
        state[name] = (U[:, :k] * S[:k], Vh[:k])
    return state
if MAIN:
    tests.test_lora_update_svd(lora_update_svd, rank_truncate)

# %%

def random_lora_like(lora: dict[str, utils.LoRALinear], seed: int) -> dict[str, tuple[Tensor, Tensor]]:
    """{name: (B, A)}: a random update of the same shape and the same Frobenius norm as each real layer's update."""
    generator = t.Generator("cpu").manual_seed(seed)
    state = {}
    for name, layer in lora.items():
        B = t.randn(layer.B.shape, generator=generator)
        A = t.randn(layer.A.shape, generator=generator)
        real = (layer.B.detach().float().cpu() @ layer.A.detach().float().cpu()).norm()
        state[name] = (B * (real / (B @ A).norm()), A)
    return state
if MAIN:
    tests.test_random_lora_like(random_lora_like)

# %%

if MAIN:
    utils.load_lora_state(lora, slider_state)
    svds = lora_update_svd(lora)
    sigma = t.stack([S for _, S, _ in svds.values()])  # [layers, 4]
    energy = sigma.square() / sigma.square().sum(1, keepdim=True)
    print("mean singular value of the four directions:", [round(float(v), 3) for v in sigma.mean(0)])
    print("mean share of squared size:                ", [round(float(v), 2) for v in energy.mean(0)])
    print(f"layers where direction 1 carries more than half the squared size: {int((energy[:, 0] > 0.5).sum())} of {len(svds)}")

# %%

if MAIN:
    def variant_margin(state: dict, scale: float = 1.0) -> float:
        """Mean winter margin on the held-out pictures with the adapter set to `state` at the given dial."""
        utils.load_lora_state(lora, state)
        return float(winter_margin(draw_with_slider(scale)).mean())
    
    
    rest_svds = {name: (U[:, 1:], S[1:], Vh[1:]) for name, (U, S, Vh) in svds.items()}
    baseline_margin = float(slider_margins[0].mean())
    variants = {
        "full slider (rank 4)": slider_state,
        "singular direction 1 only": rank_truncate(svds, 1),
        "directions 1 and 2": rank_truncate(svds, 2),
        "directions 2 to 4 (no direction 1)": rank_truncate(rest_svds, 3),
        "random adapter, same norm": random_lora_like(lora, seed=0),
    }
    variant_margins = {name: variant_margin(state) for name, state in variants.items()}
    full_effect = variant_margins["full slider (rank 4)"] - baseline_margin
    print(f"margin at scale 0: {baseline_margin:.2f}")
    print(f"{'variant at scale +1':38s}{'margin':>9s}{'effect':>9s}{'share':>8s}")
    for name, margin in variant_margins.items():
        print(f"{name:38s}{margin:>9.2f}{margin - baseline_margin:>+9.2f}{(margin - baseline_margin) / full_effect:>8.2f}")
    utils.load_lora_state(lora, slider_state)

# %%

if MAIN:
    with apply_slider(lora, 0.0):  # the plain model: the adapter is on at scale 1 unless we say otherwise
        winter_acts = capture_midblock(pipe, [neutral_prompt(s) + WINTER for s in TRAIN_SCENES], list(range(50, 58)))
        summer_acts = capture_midblock(pipe, [neutral_prompt(s) + SUMMER for s in TRAIN_SCENES], list(range(50, 58)))
    winter_direction = hspace_direction(winter_acts, summer_acts)
    top1_state = rank_truncate(svds, 1)
    random_state = random_lora_like(lora, seed=0)
    
    
    def curve_of(draw) -> tuple[list[float], list[float]]:
        """(mean winter margin, RMS pixel change from the scale-0 picture) at each dial setting, for a function draw(scale) -> pictures."""
        margins, changes = [], []
        for scale in SCALES:
            pictures = draw(scale)
            margins.append(float(winter_margin(pictures).mean()))
            changes.append(float((pictures - base_pictures).square().flatten(1).mean(1).sqrt().mean()))
        return margins, changes
    
    
    def draw_with_state(state: dict):
        def draw(scale: float):
            utils.load_lora_state(lora, state)
            return draw_with_slider(scale)
        return draw
    
    
    def draw_with_hspace(scale: float):
        with apply_slider(lora, 0.0):  # the plain model plus the hook
            return utils.generate(pipe, HELD_PROMPTS, HELD_SEEDS, hooks=[(unet.mid_block, steer_midblock_hook(winter_direction, scale, ALL_STEPS))])
    
    
    base_pictures = slider_images[0]
    curves = {
        "winter slider": curve_of(lambda s: slider_images[s]),
        "h-space direction": curve_of(draw_with_hspace),
        "top singular direction only": curve_of(draw_with_state(top1_state)),
        "random adapter, same norm": curve_of(draw_with_state(random_state)),
        "swapped-prompt slider": curve_of(lambda s: swapped_images[s]),
    }
    utils.load_lora_state(lora, slider_state)
    print(f"{'dial':>22s}" + "".join(f"{s:>8d}" for s in SCALES))
    for name, (margins, changes) in curves.items():
        print(f"{name:>22s}" + "".join(f"{m:>8.1f}" for m in margins) + "   (winter margin)")
    for name, (margins, changes) in curves.items():
        print(f"{name:>22s}" + "".join(f"{c:>8.3f}" for c in changes) + "   (pixel change)")
    fig = utils.plot_dials(slider_images, SCALES, ["a house with a garden", "a bridge over a river", "a church in a field"], curves)
    plt.show()

# %%

def erase_loss(unet, lora, x_t: Tensor, timesteps: Tensor, concept: Tensor, null: Tensor, eta: float = 1.0) -> Tensor:
    """MSE between the adapted model's prediction for the concept prompt and eps(null) - eta (eps(concept) - eps(null)) from the frozen model."""
    with t.no_grad(), apply_slider(lora, 0.0):
        eps = unet(x_t.repeat(2, 1, 1, 1), timesteps.repeat(2), encoder_hidden_states=t.cat([concept, null]), return_dict=False)[0].float()
        eps_concept, eps_null = eps.chunk(2)
        target = eps_null - eta * (eps_concept - eps_null)
    with apply_slider(lora, 1.0):
        student = unet(x_t, timesteps, encoder_hidden_states=concept, return_dict=False)[0].float()
    return F.mse_loss(student, target)
if MAIN:
    tests.test_erase_loss(erase_loss)

# %%

if MAIN:
    DOG_PROMPTS = ["a photo of a dog", "a dog sitting on a sofa", "a dog running in a park", "a puppy on grass", "a dog in the snow", "a close-up of a dog's face", "a dog on a beach", "a golden retriever"]
    with apply_slider(lora, 0.0):  # the base model's own dogs: the winter adapter is switched off
        dog_latents = utils.generate(pipe, DOG_PROMPTS * 2, list(range(300, 316)), output="latent").clone()
    dog_emb, null_emb = embed(["a photo of a dog"]), embed([""])
    utils.reset_lora(lora, seed=0)
    erase_loss_fn = lambda x_t, timesteps, i: erase_loss(unet, lora, x_t, timesteps, dog_emb.expand(len(x_t), -1, -1), null_emb.expand(len(x_t), -1, -1), eta=1.0)
    erase_losses = train_slider(unet, lora, erase_loss_fn, dog_latents, ALPHAS, steps=500, lr=2e-4, seed=0)
    erase_state = utils.lora_state(lora)
    print(f"loss: first 20 steps {np.mean(erase_losses[:20]):.5f}, last 20 steps {np.mean(erase_losses[-20:]):.5f}")

# %%

if MAIN:
    CONCEPTS = ["dog", "cat", "car", "park"]
    WORDINGS = ["a photo of a {}", "a {} in the snow", "a close-up photo of a {}", "a {} at sunset", "a {} on a grass field", "a painting of a {}"]
    label_features = utils.clip_text_features(clip, [f"a photo of a {c}" for c in CONCEPTS])
    EVAL_SEEDS = list(range(500, 512))
    
    
    def detection_rates(scale: float) -> dict[str, float]:
        """Draw each concept's twelve pictures (six wordings x two seeds) with the dial at `scale`; the fraction CLIP calls that concept."""
        rates = {}
        with apply_slider(lora, scale):
            for index, concept in enumerate(CONCEPTS):
                pictures = utils.generate(pipe, [w.format(concept) for w in WORDINGS] * 2, EVAL_SEEDS)
                rates[concept] = zero_shot_rate(utils.clip_image_features(clip, pictures), label_features, index)
                if scale == 1.0 and concept in ("dog", "cat"):
                    erased_examples[concept] = pictures[:4]
                if scale == 0.0 and concept in ("dog", "cat"):
                    base_examples[concept] = pictures[:4]
        return rates
    
    
    erased_examples, base_examples = {}, {}
    base_rates, erased_rates = detection_rates(0.0), detection_rates(1.0)
    print(f"{'prompts about':>14s}{'adapter off':>14s}{'erasure on':>14s}")
    for concept in CONCEPTS:
        print(f"{concept:>14s}{base_rates[concept]:>14.2f}{erased_rates[concept]:>14.2f}")
    shown = [p for c in ("dog", "cat") for p in (base_examples[c][0], erased_examples[c][0], base_examples[c][1], erased_examples[c][1])]
    fig = utils.show_images(
        t.stack(shown), [f"{c}, {state}" for c in ("dog", "cat") for state in ("off", "erased", "off", "erased")],
        columns=4, title="The same seeds with the erasure adapter off and on",
    )
    plt.show()

# %%

if MAIN:
    POSITIVE, NEGATIVE, ETA = ", wet, rainy, everything soaked", ", dry, a dry sunny day", 2.0  # editable
    own_positive, own_negative = embed([p + POSITIVE for p in train_prompts]), embed([p + NEGATIVE for p in train_prompts])
    utils.reset_lora(lora, seed=0)
    own_loss_fn = lambda x_t, timesteps, i: slider_loss(unet, lora, x_t, timesteps, neutral_emb[i], own_positive[i], own_negative[i], eta=ETA)
    train_slider(unet, lora, own_loss_fn, clean_latents, ALPHAS, steps=300, lr=2e-4, seed=0)
    own_text = utils.clip_text_features(clip, ["a photo" + POSITIVE, "a photo" + NEGATIVE])
    own_images = {scale: draw_with_slider(scale) for scale in (-2, 0, 2)}
    for scale, images in own_images.items():
        print(f"scale {scale:+d}: margin {float(clip_margin(utils.clip_image_features(clip, images), own_text[0], own_text[1]).mean()):+.1f}")
    fig = utils.show_images(
        t.stack([own_images[s][0] for s in (-2, 0, 2)] + [own_images[s][1] for s in (-2, 0, 2)]),
        [f"scale {s:+d}" for s in (-2, 0, 2)] * 2,
        columns=3,
        title=f"Your slider: {POSITIVE.strip(', ')} against {NEGATIVE.strip(', ')}",
    )
    plt.show()
    utils.load_lora_state(lora, slider_state)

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
    "Q2": Interval("e", points=3),
    "Q3": Ranking("C < A = B"),
    "Q4": Interval("c", points=3),
    "Q5": Interval("b", points=3),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    started = time.perf_counter()
    # Q1: the winter slider at scale 0.5.
    utils.load_lora_state(lora, slider_state)
    q1_value = float(winter_margin(draw_with_slider(0.5)).mean())
    print(f"Q1: winter margin at scale +0.5: {q1_value:.2f} (scale 0: {float(slider_margins[0].mean()):.2f}, scale +1: {float(slider_margins[1].mean()):.2f})")
    # Q2: a new slider (oil painting against photograph), and what singular direction 1 keeps of it.
    paint_positive, paint_negative = ", as an oil painting, visible brush strokes", ", as a sharp photograph"
    utils.reset_lora(lora, seed=0)
    paint_pos_emb, paint_neg_emb = embed([p + paint_positive for p in train_prompts]), embed([p + paint_negative for p in train_prompts])
    paint_loss_fn = lambda x_t, timesteps, i: slider_loss(unet, lora, x_t, timesteps, neutral_emb[i], paint_pos_emb[i], paint_neg_emb[i], eta=2.0)
    train_slider(unet, lora, paint_loss_fn, clean_latents, ALPHAS, steps=300, lr=2e-4, seed=0)
    paint_state = utils.lora_state(lora)
    paint_text = utils.clip_text_features(clip, ["an oil painting with visible brush strokes", "a sharp photograph"])
    paint_margin = lambda images: float(clip_margin(utils.clip_image_features(clip, images), paint_text[0], paint_text[1]).mean())
    paint_rank1 = rank_truncate(lora_update_svd(lora), 1)
    paint_base = paint_margin(base_pictures)
    utils.load_lora_state(lora, paint_state)
    paint_full = paint_margin(draw_with_slider(1.0))
    utils.load_lora_state(lora, paint_rank1)
    paint_one = paint_margin(draw_with_slider(1.0))
    q2_value = (paint_one - paint_base) / (paint_full - paint_base)
    print(f"Q2: painting margin at scale 0 {paint_base:.2f}, full slider {paint_full:.2f}, direction 1 only {paint_one:.2f}: share {q2_value:.2f}")
    # Q3: background change of three edits on the blue test pictures.
    utils.load_lora_state(lora, slider_state)
    with apply_slider(lora, 1.0):
        slider_edit = utils.generate(pipe, [coloured("blue", o) for o in TEST_OBJECTS], TEST_SEEDS)
    utils.load_lora_state(lora, random_state)
    with apply_slider(lora, 1.0):
        random_edit = utils.generate(pipe, [coloured("blue", o) for o in TEST_OBJECTS], TEST_SEEDS)
    utils.load_lora_state(lora, slider_state)
    q3_values = {"A": mean_region_change(rows["real direction, all 20 steps"])[1], "B": mean_region_change(slider_edit)[1], "C": mean_region_change(random_edit)[1]}
    print("Q3: background change (A h-space colour direction, B winter slider, C same-norm random adapter):", {k: round(v, 3) for k, v in q3_values.items()})
    # Q4: wolves under the dog-erasure adapter.
    utils.load_lora_state(lora, erase_state)
    wolf_labels = utils.clip_text_features(clip, [f"a photo of a {c}" for c in ["dog", "cat", "wolf", "car", "park"]])
    wolf_prompts = [w.format("wolf") for w in WORDINGS] * 2
    def wolf_rate(scale: float) -> float:
        with apply_slider(lora, scale):
            return zero_shot_rate(utils.clip_image_features(clip, utils.generate(pipe, wolf_prompts, EVAL_SEEDS)), wolf_labels, 2)
    q4_base, q4_value = wolf_rate(0.0), wolf_rate(1.0)
    print(f"Q4: wolf detection rate on wolf prompts: adapter off {q4_base:.2f}, erasure on {q4_value:.2f}")
    # Q5: the late-step direction at every step.
    late_direction = colour_direction[15:20].mean(0, keepdim=True).expand(20, -1, -1, -1)
    with apply_slider(lora, 0.0):
        q5_shift, q5_background = mean_region_change(edit_colour(late_direction, 4.0, ALL_STEPS))
    q5_value = q5_shift
    print(f"Q5: colour shift of the late direction at every step: {q5_shift:+.3f} (background change {q5_background:.3f}); a real red prompt {mean_region_change(red_test)[0]:+.3f}")
    # Seed check: the same measurements on other seeds, to see how far each value moves.
    alt_seeds = [34, 35, 36, 37]
    with apply_slider(lora, 0.0):
        alt_blue = utils.generate(pipe, [coloured("blue", o) for o in TEST_OBJECTS], alt_seeds)
        alt_red = utils.generate(pipe, [coloured("red", o) for o in TEST_OBJECTS], alt_seeds)
    alt_masks = [colour_mask(b, r) for b, r in zip(alt_blue, alt_red)]
    alt_change = lambda edited: tuple(float(np.mean(v)) for v in zip(*[region_change(b, e, m) for b, e, m in zip(alt_blue, edited, alt_masks)]))
    alt_draw = lambda hooks=(): utils.generate(pipe, [coloured("blue", o) for o in TEST_OBJECTS], alt_seeds, hooks=hooks)
    with apply_slider(lora, 0.0):
        alt_a = alt_change(alt_draw([(unet.mid_block, steer_midblock_hook(colour_direction, 4.0, ALL_STEPS))]))[1]
        alt_q5 = alt_change(alt_draw([(unet.mid_block, steer_midblock_hook(late_direction, 4.0, ALL_STEPS))]))[0]
    utils.load_lora_state(lora, slider_state)
    alt_b = alt_change(alt_draw())[1]
    utils.load_lora_state(lora, random_state)
    alt_c = alt_change(alt_draw())[1]
    utils.load_lora_state(lora, slider_state)
    with apply_slider(lora, 0.5):
        alt_q1 = float(winter_margin(utils.generate(pipe, HELD_PROMPTS, [6, 7, 8, 9, 10, 11])).mean())
    print(f"seed check (other seeds): Q1 {alt_q1:.2f}; Q3 A {alt_a:.3f}, B {alt_b:.3f}, C {alt_c:.3f}; Q5 {alt_q5:+.3f}")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    if t.cuda.is_available():
        print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    utils.plot_quiz_runs(
        q1={"scales": SCALES, "margins": [float(slider_margins[s].mean()) for s in SCALES], "half": q1_value},
        q2={"winter slider (Part 3)": float((variant_margins["singular direction 1 only"] - baseline_margin) / full_effect), "painting slider": q2_value},
        q3={"A h-space direction": q3_values["A"], "B winter slider": q3_values["B"], "C random adapter": q3_values["C"]},
        q4={"dog": (base_rates["dog"], erased_rates["dog"]), "wolf": (q4_base, q4_value)},
        q5={
            "real red prompt": mean_region_change(red_test)[0],
            "colour direction, all steps": mean_region_change(rows["real direction, all 20 steps"])[0],
            "random direction": mean_region_change(rows["random direction, all 20 steps"])[0],
            "late-step direction": q5_value,
        },
    )
    plt.show()
    # The written key must match what these runs produced.
    EDGES = {"Q1": [-5.0, -1.0, 1.0, 5.0], "Q2": [0.25, 0.5, 0.75, 0.9], "Q4": [0.25, 0.5, 0.9, 1.0], "Q5": [-0.1, 0.2, 0.3, 0.45]}
    measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert Ranking.from_values(q3_values, eps=0.05).key_text == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3_values, eps=0.05).key_text}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%
