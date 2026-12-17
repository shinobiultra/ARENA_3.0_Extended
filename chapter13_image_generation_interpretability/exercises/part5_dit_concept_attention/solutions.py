# %%


MAIN = __name__ == "__main__"

# %%

import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython import get_ipython
from tqdm.auto import tqdm

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter13_image_generation_interpretability.exercises.part5_dit_concept_attention import (
    tests,
    utils,
)

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True

# %%

def patchify(images: t.Tensor, patch_size: int) -> t.Tensor:
    """[batch, channels, height, width] -> [batch, (height / p) * (width / p), channels * p * p], patches in row-major order."""
    b, c, h, w = images.shape
    if h % patch_size or w % patch_size:
        raise ValueError("image dimensions must divide into patches")
    x = images.reshape(b, c, h // patch_size, patch_size, w // patch_size, patch_size)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(b, (h // patch_size) * (w // patch_size), c * patch_size * patch_size)


if MAIN:
    tests.test_patchify(patchify)

# %%

def unpatchify(tokens: t.Tensor, height: int, width: int, patch_size: int) -> t.Tensor:
    """[batch, tokens, channels * p * p] -> [batch, channels, height, width]."""
    b, n, d = tokens.shape
    c = d // (patch_size**2)
    x = tokens.reshape(b, height // patch_size, width // patch_size, c, patch_size, patch_size)
    return x.permute(0, 3, 1, 4, 2, 5).reshape(b, c, height, width)


if MAIN:
    tests.test_unpatchify(unpatchify, patchify)

# %%

if MAIN:
    generator = t.Generator().manual_seed(0)
    scenes, scene_masks, scene_colour, scene_shape = utils.make_scenes(8, generator)
    named_patches = F.avg_pool2d(scene_masks[:, 0].float()[:, None], 2)[:, 0] > 0.5  # [8, 16, 16]: the exact mask on the patch grid
    print("tokens:", tuple(patchify(scenes, utils.PATCH).shape), "(8 scenes, 256 patches, 12 numbers each)")
    titles = [f"{utils.COLOUR_NAMES[c]} {utils.SHAPE_NAMES[s]}" for c, s in zip(scene_colour.tolist(), scene_shape.tolist())]
    fig = utils.show_images(scenes, titles, columns=8, title="Scenes: the named object plus a grey distractor")
    plt.show()

# %%

def adaptive_layer_norm(x: t.Tensor, shift: t.Tensor, scale: t.Tensor) -> t.Tensor:
    return F.layer_norm(x, (x.shape[-1],)) * (1 + scale[:, None]) + shift[:, None]


if MAIN:
    tests.test_adaptive_layer_norm(adaptive_layer_norm)

# %%

def scaled_attention(q: t.Tensor, k: t.Tensor, v: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    probs = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).softmax(-1)
    return probs @ v, probs


if MAIN:
    tests.test_scaled_attention(scaled_attention)

# %%

def dit_attention_block(img: t.Tensor, txt: t.Tensor, cond: t.Tensor, block: utils.JointBlock):
    qs, ks, vs, gates = [], [], [], {}
    for stream, x in (("img", img), ("txt", txt)):
        shift, scale, gates[stream] = block.attn_modulation(stream, cond)
        q, k, v = block.qkv(stream, adaptive_layer_norm(x, shift, scale))
        qs.append(q)
        ks.append(k)
        vs.append(v)
    out, probs = scaled_attention(t.cat(qs, 2), t.cat(ks, 2), t.cat(vs, 2))  # one attention over image and text tokens together
    n = img.shape[1]
    img = img + gates["img"][:, None] * block.project("img", out[:, :, :n])
    txt = txt + gates["txt"][:, None] * block.project("txt", out[:, :, n:])
    return img, txt, probs


if MAIN:
    tests.test_dit_attention_block(dit_attention_block)

# %%

def flow_matching_loss(model, x0: t.Tensor, colour: t.Tensor, shape: t.Tensor, times: t.Tensor, noise: t.Tensor) -> t.Tensor:
    w = times.view(-1, 1, 1, 1)
    x_t = (1 - w) * x0 + w * noise
    return F.mse_loss(model(x_t, times, colour, shape), noise - x0)


if MAIN:
    tests.test_flow_matching_loss(flow_matching_loss)

# %%

def train_tiny_dit(model, steps: int, batch_size: int = 128, lr: float = 1e-3, seed: int = 0, progress: bool = False) -> list[float]:
    device = next(model.parameters()).device
    generator = t.Generator(device=device).manual_seed(seed)
    optimiser = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    warmup = min(200, max(1, steps // 10))
    losses = []
    for step in tqdm(range(steps), disable=not progress):
        for group in optimiser.param_groups:  # warm up, then cosine decay
            group["lr"] = lr * min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * step / steps))
        x0, _, colour, shape = utils.make_scenes(batch_size, generator, device)
        drop = t.rand(batch_size, device=device, generator=generator) < 0.1
        colour = t.where(drop, utils.NULL_COLOUR, colour)
        shape = t.where(drop, utils.NULL_SHAPE, shape)
        times = t.rand(batch_size, device=device, generator=generator)
        noise = t.randn(x0.shape, device=device, generator=generator)
        with t.autocast(device.type, dtype=t.bfloat16, enabled=device.type == "cuda"):
            loss = flow_matching_loss(model, x0, colour, shape, times, noise)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    return losses


if MAIN:
    tests.test_train_tiny_dit(train_tiny_dit, flow_matching_loss, dit_attention_block, patchify, unpatchify)

# %%

if MAIN:
    TRAIN_STEPS = 4000
    
    t.manual_seed(0)
    dit = utils.TinyMMDiT(dit_attention_block, patchify, unpatchify).to(device)
    started = time.perf_counter()
    losses = train_tiny_dit(dit, steps=TRAIN_STEPS, progress=True)
    dit.eval()
    print(f"{sum(p.numel() for p in dit.parameters()) / 1e6:.2f}M parameters, {TRAIN_STEPS} steps in {time.perf_counter() - started:.0f} s")
    print(f"mean loss over the first 50 steps {np.mean(losses[:50]):.3f}, over the last 500 {np.mean(losses[-500:]):.4f}")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(np.convolve(losses, np.ones(50) / 50, mode="valid"))
    ax.set(yscale="log", xlabel="training step", ylabel="flow-matching loss (50-step mean)", title="Training the tiny diffusion transformer")
    plt.show()

# %%

if MAIN:
    want_colour = t.arange(4, device=device).repeat(2)
    want_shape = t.tensor([0, 1, 2, 0, 1, 2, 0, 1], device=device)
    drawn = utils.sample_tiny_dit(dit, want_colour, want_shape)
    titles = [f"{utils.COLOUR_NAMES[c]} {utils.SHAPE_NAMES[s]}" for c, s in zip(want_colour.tolist(), want_shape.tolist())]
    utils.show_images(drawn.cpu(), titles, columns=8, title="Drawn by the tiny DiT from noise (prompted colour and shape)")
    plt.show()

# %%

def readonly_concept_attention(img_qkv, txt_qkv, con_qkv):
    (q_img, k_img, v_img), (q_txt, k_txt, v_txt), (q_con, k_con, v_con) = img_qkv, txt_qkv, con_qkv
    k_main, v_main = t.cat([k_img, k_txt], 2), t.cat([v_img, v_txt], 2)  # what the picture and the prompt can see
    img_out, img_probs = scaled_attention(q_img, k_main, v_main)
    txt_out, _ = scaled_attention(q_txt, k_main, v_main)
    con_out, con_probs = scaled_attention(q_con, t.cat([k_img, k_con], 2), t.cat([v_img, v_con], 2))  # concepts read the image and each other
    return img_out, txt_out, con_out, img_probs, con_probs


if MAIN:
    tests.test_readonly_concept_attention(readonly_concept_attention)

# %%

def output_space_map(image_out: t.Tensor, concept_out: t.Tensor) -> t.Tensor:
    return (image_out @ concept_out.transpose(-1, -2)).softmax(-1)


if MAIN:
    tests.test_output_space_map(output_space_map)

# %%

def average_layer_maps(maps: t.Tensor) -> t.Tensor:
    return maps.mean(0)


if MAIN:
    tests.test_average_layer_maps(average_layer_maps)

# %%

def raw_key_map(concept_q: t.Tensor, image_k: t.Tensor) -> t.Tensor:
    scores = image_k @ concept_q.transpose(-1, -2) / math.sqrt(image_k.shape[-1])  # [batch, heads, patches, concepts]
    return scores.mean(1).softmax(-1)


if MAIN:
    tests.test_raw_key_map(raw_key_map)

# %%

def segmentation_iou(predicted: t.Tensor, truth: t.Tensor) -> float:
    p, g = predicted.bool(), truth.bool()
    union = (p | g).sum().item()
    return float((p & g).sum().item() / union) if union else 1.0


if MAIN:
    tests.test_segmentation_iou(segmentation_iou)

# %%

def map_to_mask(heat: t.Tensor, threshold: float = 0.5) -> t.Tensor:
    """[patches] -> boolean [grid, grid]: rescale to [0, 1] over the picture and keep what is above the threshold."""
    side = int(round(heat.numel() ** 0.5))
    heat = heat.reshape(side, side).float()
    return ((heat - heat.min()) / (heat.max() - heat.min() + 1e-9)) > threshold


def mean_iou(heats: t.Tensor, truths: t.Tensor) -> float:
    """Mean IoU of `map_to_mask(heat)` against each truth: heats [n, patches], truths [n, grid, grid]."""
    return float(np.mean([segmentation_iou(map_to_mask(h), g) for h, g in zip(heats.cpu(), truths.cpu())]))

# %%

if MAIN:
    gen = t.Generator(device=device).manual_seed(123)
    eval_images, eval_masks, eval_colour, eval_shape = utils.make_scenes(200, gen, device)
    eval_truth = F.avg_pool2d(eval_masks[:, 0].float()[:, None], 2)[:, 0] > 0.5  # [200, 16, 16] exact patch masks of the named object
    eval_other = F.avg_pool2d(eval_masks[:, 1].float()[:, None], 2)[:, 0] > 0.5  # ... and of the grey object the prompt does not name
    TIME = 0.1  # how noisy the pictures are when we read them: 10% of the way to noise
    eval_noisy = (1 - TIME) * eval_images + TIME * t.randn(eval_images.shape, device=device, generator=gen)
    eval_times = t.full((200,), TIME, device=device)
    
    colour_words = dit.concept_embeddings(colours=[0, 1, 2, 3])  # the model's own embeddings of "red", "green", "blue", "yellow"
    t.backends.cuda.matmul.allow_tf32 = False  # full-precision matrix products, so rounding doesn't hide the comparison
    with t.no_grad():
        plain = dit(eval_noisy, eval_times, eval_colour, eval_shape)
        with_a, records = dit(eval_noisy, eval_times, eval_colour, eval_shape, concepts=colour_words, readonly_fn=readonly_concept_attention)
        with_b, _ = dit(eval_noisy, eval_times, eval_colour, eval_shape, concepts=t.randn_like(colour_words) * 3, readonly_fn=readonly_concept_attention)
    print("two different concept sets, same prediction bit for bit:", t.equal(with_a, with_b))
    print(f"concepts vs no concepts, largest difference: {(with_a - plain).abs().max().item():.1e} (the prediction's scale is {plain.abs().mean().item():.2f})")
    t.backends.cuda.matmul.allow_tf32 = True
    del plain, with_a, with_b, records  # free the memory of the check

# %%

if MAIN:
    def tiny_maps(noisy, times, colour, shape, concepts, layers=None):
        """ConceptAttention maps of the tiny DiT, averaged over `layers`: the output-space and key-space maps [n, 256, concepts] and the prompt's attention onto the colour word [n, 256]."""
        with t.no_grad():
            _, recs = dit(noisy, times, colour, shape, concepts=concepts, readonly_fn=readonly_concept_attention)
        use = list(range(len(recs))) if layers is None else list(layers)
        out = average_layer_maps(t.stack([output_space_map(recs[i]["image_out"], recs[i]["concept_out"]) for i in use]))
        raw = average_layer_maps(t.stack([raw_key_map(recs[i]["concept_q"], recs[i]["image_k"]) for i in use]))
        prompt = t.stack([recs[i]["image_to_text"][:, :, :, 0].mean(1) for i in use]).mean(0)  # [n, 256]: attention onto the colour word
        return out, raw, prompt
    
    
    # a random concept: a random vector as large as the colour words, from a fixed seed
    random_words = t.randn(colour_words.shape, generator=t.Generator().manual_seed(1)).to(device) * colour_words.std()
    
    
    def tiny_scores(layers=None, truth=None):
        truth = eval_truth if truth is None else truth
        n = t.arange(eval_noisy.shape[0], device=device)
        out, raw, prompt = tiny_maps(eval_noisy, eval_times, eval_colour, eval_shape, colour_words, layers)
        random_out, _, _ = tiny_maps(eval_noisy, eval_times, eval_colour, eval_shape, random_words, layers)
        return {
            "ConceptAttention (output space)": mean_iou(out[n, :, eval_colour], truth),
            "key-space map": mean_iou(raw[n, :, eval_colour], truth),
            "prompt's own attention": mean_iou(prompt, truth),
            "swapped concept": mean_iou(out[n, :, (eval_colour + 1) % 4], truth),
            "random concept": mean_iou(random_out[n, :, eval_colour], truth),
        }
    
    
    tiny_result = tiny_scores()
    tiny_other = tiny_scores(truth=eval_other)  # the same maps scored against the object the prompt does NOT name
    print(f"{'':34s} named  distractor")
    for name, value in tiny_result.items():
        print(f"{name:34s} {value:.3f}  {tiny_other[name]:.3f}")
    per_layer = [tiny_scores([i]) for i in range(6)]
    print("per layer, output space:", [round(r["ConceptAttention (output space)"], 3) for r in per_layer])
    print("per layer, key space:   ", [round(r["key-space map"], 3) for r in per_layer])
    print("per layer, prompt:      ", [round(r["prompt's own attention"], 3) for r in per_layer])

# %%

if MAIN:
    out, raw, prompt = tiny_maps(eval_noisy, eval_times, eval_colour, eval_shape, colour_words)
    n = t.arange(eval_noisy.shape[0], device=device)
    rows = [("exact mask", [eval_truth[i].float() for i in range(4)]), ("output space", [out[i, :, eval_colour[i]].reshape(16, 16) for i in range(4)]),
            ("key space", [raw[i, :, eval_colour[i]].reshape(16, 16) for i in range(4)]), ("prompt's attention", [prompt[i].reshape(16, 16) for i in range(4)])]
    fig, axes = plt.subplots(4, 5, figsize=(11, 8.8))
    for r, (name, maps) in enumerate(rows):
        for c_ in range(4):
            axes[r, c_ + 1].imshow(maps[c_].cpu(), vmin=0, cmap="viridis")
            axes[r, c_ + 1].set_title(name if c_ == 0 else "", fontsize=9)
        axes[r, 0].axis("off")
        axes[r, 0].text(0.5, 0.5, name, ha="center", va="center", fontsize=11)
        for c_ in range(5):
            axes[r, c_].set_xticks([])
            axes[r, c_].set_yticks([])
    for c_ in range(4):
        axes[0, c_ + 1].set_title(f"{utils.COLOUR_NAMES[eval_colour[c_]]} {utils.SHAPE_NAMES[eval_shape[c_]]}", fontsize=9)
    fig.suptitle("Maps of the named colour's concept on the tiny DiT, against the exact mask (patch grid 16 x 16)")
    plt.tight_layout()
    plt.show()

# %%

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.2, 1]})
    names = list(tiny_result)
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:gray", "tab:gray"]
    axes[0].bar(np.arange(5) - 0.2, [tiny_result[k] for k in names], width=0.4, color=colors, label="the named object")
    axes[0].bar(np.arange(5) + 0.2, [tiny_other[k] for k in names], width=0.4, color=colors, alpha=0.4, hatch="//", label="the grey distractor (not named)")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].set_xticks(range(len(names)), [k.replace(" (", "\n(").replace("'s ", "'s\n") for k in names], fontsize=8)
    axes[0].set(ylabel="mean IoU with the exact mask", title="All six layers", ylim=(0, 1.05))
    for name, color in (("ConceptAttention (output space)", "tab:blue"), ("key-space map", "tab:orange"), ("prompt's own attention", "tab:green")):
        axes[1].plot(range(6), [r[name] for r in per_layer], "o-", color=color, label=name)
    axes[1].axhline(tiny_result["random concept"], color="tab:gray", ls=":", label="random concept (all layers)")
    axes[1].set(xlabel="layer", ylabel="mean IoU", title="One layer at a time", ylim=(0, 1))
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.show()

# %%

def concept_attention_hook(pipe, concepts, layers=None):
    state = utils.ConceptState(pipe, concepts, layers, output_space_map, raw_key_map)

    def wrap(index, original):
        def processor(attn, hidden_states, encoder_hidden_states=None, *args, **kwargs):
            out = original(attn, hidden_states, encoder_hidden_states, *args, **kwargs)  # the picture is computed as before
            con = state.concept_input(index)
            img_qkv = utils.sd3_qkv(attn, hidden_states, "img")
            txt_qkv = utils.sd3_qkv(attn, encoder_hidden_states, "txt")
            con_qkv = utils.sd3_qkv(attn, con, "txt")
            img_out, _, con_out, img_probs, _ = readonly_concept_attention(img_qkv, txt_qkv, con_qkv)
            state.record(index, utils.merge_heads(img_out), utils.merge_heads(con_out), con_qkv[0], img_qkv[1], img_probs, hidden_states.shape[1])
            state.advance(index, utils.merge_heads(con_out))
            return out

        return processor

    for index, block in enumerate(state.blocks[: max(state.layers) + 1]):
        block.attn.processor = wrap(index, block.attn.processor)
    return state


if MAIN:
    tests.test_concept_attention_hook(concept_attention_hook)

# %%

if MAIN:
    OBJECTS = ["cat", "dog", "horse", "apple", "banana", "teapot", "chair", "car"]
    CONCEPTS = OBJECTS + ["background", "~random_a", "~random_b"]
    PROMPT = "a photo of a {} on a plain white background"
    
    t.cuda.empty_cache()
    pipe = utils.load_sd35(device)
    state = concept_attention_hook(pipe, CONCEPTS, list(range(24)))
    t.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    singles = utils.run_sd35(pipe, state, [dict(prompt=PROMPT.format(o), seed=s, words=[o], obj=o) for o in OBJECTS for s in range(5)], desc="single objects")
    print(f"40 pictures with the concept stream in {time.perf_counter() - started:.0f} s, peak GPU memory {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")

# %%

if MAIN:
    state.close()
    generator = t.Generator(device=device).manual_seed(0)
    unhooked = np.asarray(pipe(PROMPT.format("cat"), num_inference_steps=28, guidance_scale=4.5, height=utils.SD35_SIZE, width=utils.SD35_SIZE, generator=generator).images[0])
    print("cat, seed 0: pictures identical with and without the hook:", bool((unhooked == singles[0]["image"]).all()))
    state = concept_attention_hook(pipe, CONCEPTS, list(range(24)))

# %%

if MAIN:
    def sd_truth(image: np.ndarray) -> t.Tensor:
        """The object's mask on the 32 x 32 patch grid: background subtraction at full resolution, then majority within each 16 x 16 block."""
        mask = t.from_numpy(utils.background_mask(image.astype(np.float32) / 255)).float()
        return F.avg_pool2d(mask[None, None], 512 // 32)[0, 0] > 0.5
    
    
    for item in singles:
        item["truth"] = sd_truth(item["image"])
    print("object covers", f"{np.mean([i['truth'].float().mean().item() for i in singles]):.0%} of the picture on average")
    
    
    def sd_scores(items, layers=None, concepts=CONCEPTS):
        """Mean IoU over `items` of each map family and control (layers: indices into the hooked layers, None for all)."""
        use = list(range(24)) if layers is None else list(layers)
        names = {"ConceptAttention (output space)": [], "key-space map": [], "prompt's own attention": [], "swapped concept": [], "random concept": []}
        for item in items:
            out = average_layer_maps(item["output"][use][:, None])[0]  # [1024, concepts]
            raw = average_layer_maps(item["raw"][use][:, None])[0]
            prompt = item["prompt"][use].mean(0)[:, 0]
            own = concepts.index(item["obj"])
            other = concepts.index(OBJECTS[(OBJECTS.index(item["obj"]) + 1) % len(OBJECTS)])
            for name, heat in zip(names, [out[:, own], raw[:, own], prompt, out[:, other], out[:, concepts.index("~random_a")]]):
                names[name].append(segmentation_iou(map_to_mask(heat), item["truth"]))
        return {k: float(np.mean(v)) for k, v in names.items()}
    
    
    sd_result = sd_scores(singles)
    for name, value in sd_result.items():
        print(f"{name:34s} IoU {value:.3f}")

# %%

if MAIN:
    def sd_overlay(ax, item, heat, title):
        ax.imshow(item["image"])
        ax.imshow(F.interpolate(heat.reshape(1, 1, 32, 32).float(), size=512, mode="bilinear")[0, 0], alpha=0.55, cmap="viridis")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    
    
    examples = [singles[i] for i in (0, 10, 20, 30)]  # a cat, a horse, a teapot... one of four objects
    fig, axes = plt.subplots(4, 4, figsize=(11, 11))
    for col, item in enumerate(examples):
        own = CONCEPTS.index(item["obj"])
        axes[0, col].imshow(item["image"])
        axes[0, col].set_title(f"{item['obj']} (seed {item['seed']})", fontsize=9)
        axes[1, col].imshow(item["truth"], cmap="gray")
        axes[1, col].set_title("mask: background subtraction", fontsize=9)
        sd_overlay(axes[2, col], item, item["output"].mean(0)[:, own], "ConceptAttention (output space)")
        sd_overlay(axes[3, col], item, item["prompt"].mean(0)[:, 0], "prompt's own attention")
    for ax in axes[:2].flat:
        ax.axis("off")
    fig.suptitle("Stable Diffusion 3.5 Medium: the maps of the object's name against the mask (all 24 layers, all 28 steps)")
    plt.tight_layout()
    plt.show()

# %%

if MAIN:
    def bootstrap_interval(values, n=2000, seed=0):
        values = np.asarray(values)
        draws = np.random.default_rng(seed).choice(values, size=(n, len(values))).mean(1)
        return np.percentile(draws, [2.5, 97.5])
    
    
    def per_image_ious(items, layers=None):
        """Per-picture IoU of each map family and control, so we can put intervals on the means."""
        use = list(range(24)) if layers is None else list(layers)
        rows = {k: [] for k in sd_result}
        for item in items:
            out = average_layer_maps(item["output"][use][:, None])[0]
            raw = average_layer_maps(item["raw"][use][:, None])[0]
            own = CONCEPTS.index(item["obj"])
            other = CONCEPTS.index(OBJECTS[(OBJECTS.index(item["obj"]) + 1) % len(OBJECTS)])
            heats = [out[:, own], raw[:, own], item["prompt"][use].mean(0)[:, 0], out[:, other], out[:, CONCEPTS.index("~random_a")]]
            for name, heat in zip(rows, heats):
                rows[name].append(segmentation_iou(map_to_mask(heat), item["truth"]))
        return rows
    
    
    sd_rows = per_image_ious(singles)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:gray", "tab:gray"]
    for ax, (title, values) in zip(axes, [("tiny DiT, exact masks (200 scenes)", None), ("Stable Diffusion 3.5 Medium, background subtraction (40 pictures)", sd_rows)]):
        names = list(sd_result)
        means = [tiny_result[k] for k in names] if values is None else [float(np.mean(values[k])) for k in names]
        ax.bar(range(5), means, color=colors)
        if values is not None:
            for i, k in enumerate(names):
                lo, hi = bootstrap_interval(values[k])
                ax.plot([i, i], [lo, hi], "k-", lw=1.5)
        ax.set_xticks(range(5), [k.replace(" (", "\n(").replace("'s ", "'s\n") for k in names], fontsize=8)
        ax.set(title=title, ylim=(0, 1))
    axes[0].set_ylabel("mean IoU with the mask")
    plt.tight_layout()
    plt.show()
    for name in names:
        lo, hi = bootstrap_interval(sd_rows[name])
        print(f"Stable Diffusion 3.5, {name:34s} IoU {np.mean(sd_rows[name]):.3f}  (95% interval {lo:.3f} to {hi:.3f})")

# %%

if MAIN:
    TRY_PROMPT = "a photo of a dog sitting on grass under a blue sky"
    TRY_CONCEPTS = ["dog", "grass", "sky", "fur", "shadow"]
    
    state.close()
    state = concept_attention_hook(pipe, TRY_CONCEPTS, list(range(24)))
    tried = utils.run_sd35(pipe, state, [dict(prompt=TRY_PROMPT, seed=1, words=["dog"], obj="dog")], desc="try it")[0]
    fig, axes = plt.subplots(1, len(TRY_CONCEPTS) + 1, figsize=(3 * (len(TRY_CONCEPTS) + 1), 3.3))
    axes[0].imshow(tried["image"])
    axes[0].set_title("the picture")
    axes[0].axis("off")
    for i, word in enumerate(TRY_CONCEPTS):
        sd_overlay(axes[i + 1], tried, tried["output"].mean(0)[:, i], f'"{word}"')
    plt.tight_layout()
    plt.show()
    state.close()

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "C < B = A", from lowest to highest
    "Q4": "",
    "Q5": "",  # "dog" or "background"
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
    "Q1": Interval("a", points=2),
    "Q2": Interval("e", points=3),
    "Q3": Ranking("C < B < A"),
    "Q4": Interval("c", points=4),
    "Q5": Word("dog", points=4, choices=("dog", "background")),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    started = time.perf_counter()
    # Q1: the last three blocks of the tiny DiT
    q1_value = tiny_scores(layers=[3, 4, 5])["ConceptAttention (output space)"]
    q1_base = tiny_result["ConceptAttention (output space)"]
    print(f"Q1: output-space IoU from the last three tiny blocks {q1_value:.3f} (all six: {q1_base:.3f})")
    state.close()
    state = concept_attention_hook(pipe, CONCEPTS, list(range(24)))
    # Q2: two objects per picture
    PAIRS = [("cat", "apple"), ("dog", "banana"), ("horse", "teapot"), ("chair", "car"), ("cat", "teapot"), ("dog", "chair"), ("apple", "car"), ("banana", "horse"), ("cat", "car"), ("dog", "apple")]
    two = utils.run_sd35(pipe, state, [dict(prompt=f"a photo of a {a} and a {b} on a plain white background", seed=s, words=[a, b], obj=a, obj2=b) for a, b in PAIRS for s in range(2)], desc="two objects")
    q2_scores = []
    for item in two:
        truth = sd_truth(item["image"])
        out = average_layer_maps(item["output"][:, None])[0]
        predicted = map_to_mask(out[:, CONCEPTS.index(item["obj"])]) | map_to_mask(out[:, CONCEPTS.index(item["obj2"])])
        q2_scores.append(segmentation_iou(predicted, truth))
    q2_value = float(np.mean(q2_scores))
    print(f"Q2: IoU of the union of two objects' maps {q2_value:.3f} over {len(two)} pictures")
    # Q3: early, middle and late blocks (the pictures from Part 3)
    q3_values = {letter: sd_scores(singles, layers=layers)["ConceptAttention (output space)"] for letter, layers in zip("ABC", (range(0, 8), range(8, 16), range(16, 24)))}
    print("Q3: output-space IoU from blocks 0-7, 8-15 and 16-23:", {k: round(v, 3) for k, v in q3_values.items()})
    # Q4: four sampling steps
    four = utils.run_sd35(pipe, state, [dict(prompt=PROMPT.format(o), seed=s, words=[o], obj=o) for o in OBJECTS for s in range(5)], steps=4, desc="four steps")
    for item in four:
        item["truth"] = sd_truth(item["image"])
    q4_value = sd_scores(four)["ConceptAttention (output space)"]
    print(f"Q4: output-space IoU with 4 sampling steps {q4_value:.3f} (28 steps: {sd_result['ConceptAttention (output space)']:.3f})")
    # Q5: dog against background on the patches of the cat
    shares = []
    for item in singles:
        if item["obj"] != "cat":
            continue
        out = average_layer_maps(item["output"][:, None])[0]
        shares.append((out[:, CONCEPTS.index("dog")] > out[:, CONCEPTS.index("background")])[item["truth"].reshape(-1)].float().mean().item())
    q5_value = float(np.mean(shares))
    print(f"Q5: on the cat's patches the dog map beats the background map on {q5_value:.1%} of them (per picture: {[round(s, 2) for s in shares]})")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    utils.plot_quiz_runs(
        q1={"all 6 blocks": q1_base, "last 3": q1_value},
        q2={"one object": sd_result["ConceptAttention (output space)"], "two objects": q2_value},
        q3={"first 8": q3_values["A"], "middle 8": q3_values["B"], "last 8": q3_values["C"]},
        q4={"28 steps": sd_result["ConceptAttention (output space)"], "4 steps": q4_value},
        q5={"dog > background": q5_value, "background > dog": 1 - q5_value},
    )
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.15, 0.25, 0.35, 0.5], "Q2": [0.25, 0.35, 0.45, 0.55], "Q4": [0.25, 0.35, 0.45, 0.55]}
    measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert Ranking.from_values(q3_values, eps=0.05).key_text == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3_values, eps=0.05).key_text}"
    assert quiz.questions["Q5"].key == ("dog" if q5_value > 0.5 else "background"), f"Q5: the key says {quiz.questions['Q5'].key}, the runs say {q5_value:.2f}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
    if t.cuda.is_available():
        print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")

# %%
