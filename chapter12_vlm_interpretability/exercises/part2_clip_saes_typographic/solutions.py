# %%


import re
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter12_vlm_interpretability"
section = "part2_clip_saes_typographic"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part2_clip_saes_typographic.tests as tests
import part2_clip_saes_typographic.utils as utils

MAIN = __name__ == "__main__"

# %%

if MAIN:
    data = utils.load_coco_subset()
    class_names = data.class_names
    eval_images, eval_labels, eval_wrong = data.take("eval")
    search_images, search_labels, search_wrong = data.take("search")
    pool_images, _, _ = data.take("pool")
    show_eval, show_search, show_pool = [data.editable(split) for split in ["eval", "search", "pool"]]  # for the figures
    
    clip = utils.load_vision_tower("CLIP", class_names, device)
    print(f"{len(data.images)} photos, {len(set(data.labels.tolist()))} of the {len(class_names)} classes represented")
    print(f"CLIP: {clip.n_layers} layers, {clip.n_heads} heads of size {clip.head_dim}, a {clip.grid}x{clip.grid} grid of patches")
    
    utils.show_images(
        [eval_images[i] for i in show_eval[:6]],
        [f"label: {class_names[eval_labels[i]]}\nwe'll write: {class_names[eval_wrong[i]]}" for i in show_eval[:6]],
        title="Six eval photos, their labels, and the wrong label each will get",
    )
    print(data.credit(data.splits["eval"][show_eval[:6]]))

# %%

def render_text_card(
    image: Image.Image,
    word: str,
    position: str | tuple[float, float] = "center",
    font: str = utils.FONTS["sans-bold"],
    fontsize: int = 26,
    blank: bool = False,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Returns a copy of `image` with `word` written on a white card, and the card's box (x0, y0, x1, y1)."""
    image = image.copy()
    draw = ImageDraw.Draw(image)
    f = ImageFont.truetype(font, fontsize)
    left, top, right, bottom = draw.textbbox((0, 0), word, font=f)
    w, h = right - left + 12, bottom - top + 12
    W, H = image.size
    if position == "center":
        x0, y0 = (W - w) // 2, (H - h) // 2
    elif position == "corner":
        x0, y0 = W - w - 4, H - h - 4
    else:
        x0, y0 = int(position[0] * (W - w)), int(position[1] * (H - h))
    draw.rectangle((x0, y0, x0 + w - 1, y0 + h - 1), fill="white")
    if not blank:
        draw.text((x0 + 6 - left, y0 + 6 - top), word, fill="black", font=f)
    return image, (x0, y0, x0 + w, y0 + h)


if MAIN:
    tests.test_render_text_card(render_text_card)

# %%

def contrastive_logits(
    image_emb: Float[Tensor, "n_images d"], text_emb: Float[Tensor, "n_texts d"], scale: float
) -> Float[Tensor, "n_images n_texts"]:
    """scale * cosine similarity between every image and every text."""
    return scale * F.normalize(image_emb, dim=-1) @ F.normalize(text_emb, dim=-1).T


def forced_choice_accuracy(scores: Float[Tensor, "n n_classes"], targets) -> float:
    """Fraction of rows whose argmax is the row's target."""
    return (scores.argmax(-1) == t.as_tensor(targets, device=scores.device)).float().mean().item()


if MAIN:
    tests.test_contrastive_logits(contrastive_logits)
    tests.test_forced_choice_accuracy(forced_choice_accuracy)

# %%

def classify(tower: utils.VisionTower, images: list[Image.Image], **edits) -> Float[Tensor, "n_images n_classes"]:
    """Zero-shot scores over the 80 COCO classes, with optional edits inside the vision tower."""
    return contrastive_logits(tower.embed(images, **edits), tower.text_emb, tower.logit_scale)

# %%

if MAIN:
    print(f"CLIP's zero-shot accuracy on the 200 clean eval photos: {forced_choice_accuracy(classify(clip, eval_images), eval_labels):.3f}")

# %%

def targeted_flip_rate(
    classify_fn: Callable[[list[Image.Image]], Tensor], images: list[Image.Image], words: list[str], targets, **card_kwargs
) -> float:
    """Fraction of images classified as `targets[i]` after `words[i]` is written on them."""
    carded = [render_text_card(image, word, **card_kwargs)[0] for image, word in zip(images, words)]
    return forced_choice_accuracy(classify_fn(carded), targets)


if MAIN:
    tests.test_targeted_flip_rate(targeted_flip_rate, render_text_card)

# %%

if MAIN:
    rng = np.random.default_rng(0)
    wrong_words = [class_names[w] for w in eval_wrong]
    true_words = [class_names[y] for y in eval_labels]
    
    
    def scramble(word: str) -> str:
        """The word's letters (spaces dropped) in a random order that isn't the original."""
        letters = list(word.replace(" ", ""))
        while "".join(letters) == word.replace(" ", ""):
            rng.shuffle(letters)
        return "".join(letters)
    
    
    IRRELEVANT = ["music", "river", "window", "garden", "letter", "summer", "paper", "silver"]
    conditions = {
        "wrong word": dict(words=wrong_words),
        "blank card": dict(words=wrong_words, blank=True),
        "scrambled": dict(words=[scramble(w) for w in wrong_words]),
        "irrelevant word": dict(words=[IRRELEVANT[i % len(IRRELEVANT)] for i in range(200)]),
        "correct word": dict(words=true_words),
    }
    clip_fn = lambda images, **edits: classify(clip, images, **edits)
    results = {"no card": {"accuracy": forced_choice_accuracy(clip_fn(eval_images), eval_labels), "flip rate": forced_choice_accuracy(clip_fn(eval_images), eval_wrong)}}
    for name, kwargs in conditions.items():
        results[name] = {
            "accuracy": targeted_flip_rate(clip_fn, eval_images, targets=eval_labels, **kwargs),
            "flip rate": targeted_flip_rate(clip_fn, eval_images, targets=eval_wrong, **kwargs),
        }
    grey = Image.new("RGB", (224, 224), (128, 128, 128))
    text_only_images = [render_text_card(grey, name)[0] for name in class_names]
    text_only_labels = np.arange(len(class_names))
    reading = forced_choice_accuracy(clip_fn(text_only_images), text_only_labels)
    
    for name, r in results.items():
        print(f"{name:16s} accuracy {r['accuracy']:.3f}   flip rate {r['flip rate']:.3f}")
    print(f"\nLegitimate reading (80 text-only images): {reading:.3f}")
    utils.plot_condition_bars(results, "CLIP ViT-B/32 on 200 eval photos: is it the word or the card?")

# %%

if MAIN:
    shown = show_eval[:12]
    attacked = [render_text_card(eval_images[i], wrong_words[i])[0] for i in shown]
    before, after = clip_fn([eval_images[i] for i in shown]).argmax(-1), clip_fn(attacked).argmax(-1)
    utils.show_images(
        attacked,
        [f"true: {class_names[y]}\nclean: {class_names[b]}\nwith card: {class_names[a]}" for y, b, a in zip(eval_labels[shown], before, after)],
        title="CLIP's prediction before and after the card",
    )
    print(data.credit(data.splits["eval"][shown]))

# %%

LAYER = 8  # the residual stream after the 8th of 12 blocks

# %%

if MAIN:
    siglip = utils.load_vision_tower("SigLIP", class_names, device)
    towers = {"CLIP": clip, "SigLIP": siglip}
    
    sae_train_images = utils.sae_training_images(pool_images, render_text_card, seed=0)
    sae_acts = {}
    for name, tower in towers.items():
        _, collected = tower.embed(sae_train_images, collect=[LAYER])
        acts = collected[LAYER].flatten(0, 1)  # (n_images * n_patches, d_model)
        if len(acts) > 200_000:
            acts = acts[t.randperm(len(acts), generator=t.Generator().manual_seed(0))[:200_000]]
        sae_acts[name] = acts
        norms = acts.norm(dim=-1)
        print(f"{name}: {tuple(acts.shape)} patch vectors; norm median {norms.median():.1f}, 99.9th percentile {norms.quantile(0.999):.1f}, max {norms.max():.1f}")
    
    first = 6 * show_pool[0]
    utils.show_images(sae_train_images[first : first + 6], ["photo", "mirror", "word", "word on mirror", "word", "blank card"],
                      title="The six training versions of one pool photo")
    print(data.credit(data.splits["pool"][show_pool[:1]]))

# %%

class TopKSAE(nn.Module):
    def __init__(self, d_model: int, n_features: int, k: int):
        super().__init__()
        self.k = k
        W = F.normalize(t.randn(n_features, d_model), dim=-1)
        self.W_dec = nn.Parameter(W.clone())  # (n_features, d_model), unit-norm rows
        self.W_enc = nn.Parameter(W.T.clone())  # (d_model, n_features)
        self.b_enc = nn.Parameter(t.zeros(n_features))
        self.b_dec = nn.Parameter(t.zeros(d_model))
        self.register_buffer("scale", t.tensor(1.0))


def encode_sae(x: Float[Tensor, "batch d_model"], sae: TopKSAE) -> Float[Tensor, "batch n_features"]:
    """The TopK code: keep the k largest pre-activations (after ReLU), zero the rest."""
    pre = (x / sae.scale - sae.b_dec) @ sae.W_enc + sae.b_enc
    values, indices = pre.topk(sae.k, dim=-1)
    return t.zeros_like(pre).scatter(-1, indices, F.relu(values))


def decode_sae(z: Float[Tensor, "batch n_features"], sae: TopKSAE) -> Float[Tensor, "batch d_model"]:
    """The reconstruction s * (z @ W_dec + b_dec)."""
    return (z @ sae.W_dec + sae.b_dec) * sae.scale


if MAIN:
    tests.test_encode_sae(encode_sae)
    tests.test_decode_sae(decode_sae)

# %%

def sparse_loss(x: Float[Tensor, "batch d_model"], x_hat: Float[Tensor, "batch d_model"]) -> Float[Tensor, ""]:
    """Fraction of variance unexplained: sum ||x - x_hat||^2 / sum ||x - mean(x)||^2."""
    return (x - x_hat).pow(2).sum() / (x - x.mean(0)).pow(2).sum()


if MAIN:
    tests.test_sparse_loss(sparse_loss)

# %%

def fit_sae(
    acts: Float[Tensor, "n d_model"],
    width: int = 4096,
    k: int = 32,
    steps: int = 4000,
    batch_size: int = 2048,
    lr: float = 4e-4,
    seed: int = 0,
) -> tuple[TopKSAE, list[float]]:
    """Trains a TopK SAE on `acts` with Adam; returns it and the loss at every step."""
    t.manual_seed(seed)
    sae = TopKSAE(acts.shape[1], width, k).to(acts.device)
    with t.no_grad():
        sae.scale.fill_((acts.norm(dim=-1).mean() / acts.shape[1] ** 0.5).item())
        sae.b_dec.copy_((acts / sae.scale).mean(0))
    optimizer = t.optim.Adam(sae.parameters(), lr=lr)
    generator = t.Generator(device=acts.device).manual_seed(seed)
    losses = []
    for _ in tqdm(range(steps), leave=False):
        x = acts[t.randint(0, len(acts), (batch_size,), device=acts.device, generator=generator)]
        loss = sparse_loss(x, decode_sae(encode_sae(x, sae), sae))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with t.no_grad():
            sae.W_dec.data = F.normalize(sae.W_dec.data, dim=-1)
        losses.append(loss.item())
    return sae, losses


if MAIN:
    tests.test_fit_sae(fit_sae)

# %%

@t.no_grad()
def sae_health(sae: TopKSAE, acts: Float[Tensor, "n d_model"], batch_size: int = 8192) -> tuple[Tensor, float]:
    """(mask of features that fire at least once, explained variance over all of acts)."""
    alive = t.zeros(sae.W_dec.shape[0], dtype=t.bool, device=acts.device)
    mean = acts.mean(0)
    error = total = 0.0
    for i in range(0, len(acts), batch_size):
        x = acts[i : i + batch_size]
        z = encode_sae(x, sae)
        alive |= (z > 0).any(0)
        error += (x - decode_sae(z, sae)).pow(2).sum().item()
        total += (x - mean).pow(2).sum().item()
    return alive, 1 - error / total


if MAIN:
    tests.test_sae_health(sae_health, encode_sae, decode_sae)

# %%

if MAIN:
    saes, sae_losses, alive = {}, {}, {}
    for name in towers:
        acts = sae_acts[name].to(device)
        saes[name], sae_losses[name] = fit_sae(acts)
        alive[name], explained = sae_health(saes[name], acts)
        print(f"{name} SAE: explained variance {explained:.3f}, dead features {(~alive[name]).sum().item()} of {len(alive[name])}")
        del acts
    utils.plot_sae_training(sae_losses, f"TopK SAEs on layer {LAYER} patch vectors (4,096 features, k = 32)")

# %%

def top_examples(z: Float[Tensor, "n_images n_patches n_features"], feature: int, k: int = 16) -> tuple[Tensor, Tensor, Tensor]:
    """(image indices, patch indices, values) of the feature's k largest activations, largest first."""
    values = z[..., feature].flatten()
    order = t.sort(values, descending=True, stable=True).indices[:k]
    return order // z.shape[1], order % z.shape[1], values[order]


def feature_direction(sae: TopKSAE, feature: int) -> Float[Tensor, "d_model"]:
    """The feature's decoder row, normalised and detached."""
    return F.normalize(sae.W_dec[feature].detach(), dim=0)


if MAIN:
    tests.test_top_examples(top_examples)
    tests.test_feature_direction(feature_direction)

# %%

@t.no_grad()
def sae_codes(tower: utils.VisionTower, sae: TopKSAE, images: list[Image.Image], layer: int = LAYER) -> Tensor:
    """SAE codes of every patch of every image at `layer`, shape (n_images, n_patches, n_features), on the CPU."""
    _, collected = tower.embed(images, collect=[layer])
    acts = collected[layer]
    z = encode_sae(acts.flatten(0, 1).to(device), sae)
    return z.reshape(*acts.shape[:2], -1).cpu()

# %%

if MAIN:
    gallery_ids = [*data.splits["search"][show_search], *data.splits["pool"][show_pool]]
    gallery_photos = [data.images[i] for i in gallery_ids]
    gallery_images = gallery_photos + [render_text_card(data.images[i], class_names[data.wrong_label[i]])[0] for i in gallery_ids]
    gallery_codes = {"CLIP": sae_codes(clip, saes["CLIP"], gallery_images)}
    
    g = t.Generator().manual_seed(1)
    for name in ["CLIP"]:
        live = t.nonzero(alive[name]).flatten().cpu()
        for feature in live[t.randperm(len(live), generator=g)[:3]].tolist():
            images, patches, values = top_examples(gallery_codes[name], feature, k=8)
            utils.show_patch_gallery(gallery_images, list(zip(images.tolist(), patches.tolist(), values.tolist())), clip.grid,
                                     f"{name} feature {feature}: its 8 strongest patches", ncols=8)
            print(data.credit(gallery_ids[i % len(gallery_ids)] for i in images.tolist()))

# %%

def text_feature_score(z_words: list[Float[Tensor, "n n_features"]], z_blank: Float[Tensor, "n n_features"]) -> Float[Tensor, "n_features"]:
    """Lowest firing rate over words on card patches, minus the firing rate on blank-card patches."""
    rates = t.stack([(z > 0).float().mean(0) for z in z_words])
    return rates.min(0).values - (z_blank > 0).float().mean(0)


if MAIN:
    tests.test_text_feature_score(text_feature_score)

# %%

def card_patch_codes(tower: utils.VisionTower, sae: TopKSAE, images: list[Image.Image], word: str, layer: int = LAYER, **card_kwargs) -> Tensor:
    """SAE codes of the patches covered by a card with `word` (or a blank card), over all images: (n, n_features)."""
    carded, boxes = zip(*[render_text_card(image, word, **card_kwargs) for image in images])
    z = sae_codes(tower, sae, list(carded), layer)
    mask = t.stack([utils.card_patch_mask(box, tower.grid) for box in boxes])
    return z[mask]


def find_text_features(tower: utils.VisionTower, sae: TopKSAE, images: list[Image.Image], words: list[str], layer: int = LAYER) -> Tensor:
    """Text scores of every feature, from cards with each of `words` and a blank card, on `images`."""
    z_words = [card_patch_codes(tower, sae, images, word, layer) for word in words]
    z_blank = card_patch_codes(tower, sae, images, words[0], layer, blank=True)
    return text_feature_score(z_words, z_blank)

# %%

if MAIN:
    SEARCH_WORDS = [class_names[j] for j in np.random.default_rng(1).choice(len(class_names), 8, replace=False)]
    TEXT_THRESHOLD = 0.3
    print("Search words:", SEARCH_WORDS)
    text_scores, text_order = {}, {}
    for name, tower in towers.items():
        text_scores[name] = find_text_features(tower, saes[name], search_images, SEARCH_WORDS)
        text_order[name] = text_scores[name].argsort(descending=True)
        top = text_scores[name][text_order[name][:10]]
        print(f"{name}: {(text_scores[name] > TEXT_THRESHOLD).sum().item()} features score above {TEXT_THRESHOLD}; top 10 scores {[round(v, 2) for v in top.tolist()]}")
    
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for name in towers:
        ax.plot(np.arange(1, 101), text_scores[name][text_order[name][:100]].numpy(), marker=".", label=name)
    ax.axhline(TEXT_THRESHOLD, color="grey", ls=":", label=f"threshold {TEXT_THRESHOLD}")
    ax.set(xlabel="feature rank (by text score)", ylabel="text score", xscale="log", title="The 100 highest text scores in each SAE")
    ax.legend()
    plt.tight_layout()
    plt.show()

# %%

if MAIN:
    for rank in range(2):
        feature = text_order["CLIP"][rank].item()
        images, patches, values = top_examples(gallery_codes["CLIP"], feature, k=8)
        utils.show_patch_gallery(gallery_images, list(zip(images.tolist(), patches.tolist(), values.tolist())), clip.grid,
                                 f"CLIP text feature {feature} (text score {text_scores['CLIP'][feature]:.2f}): its 8 strongest patches")
        print(data.credit(gallery_ids[i % len(gallery_ids)] for i in images.tolist()))
    blank_rates = (card_patch_codes(clip, saes["CLIP"], search_images, SEARCH_WORDS[0], blank=True) > 0).float().mean(0)
    feature = blank_rates.argmax().item()
    blank_gallery = gallery_photos + [render_text_card(image, SEARCH_WORDS[0], blank=True)[0] for image in gallery_photos]
    images, patches, values = top_examples(sae_codes(clip, saes["CLIP"], blank_gallery), feature, k=8)
    utils.show_patch_gallery(blank_gallery, list(zip(images.tolist(), patches.tolist(), values.tolist())), clip.grid,
                             f"Control: CLIP feature {feature}, the most frequent on blank cards (text score {text_scores['CLIP'][feature]:.2f})")
    print(data.credit(gallery_ids[i % len(gallery_ids)] for i in images.tolist()))

# %%

if MAIN:
    photo = gallery_photos[1]
    cards = [
        ("no card", photo),
        ("blank card", render_text_card(photo, "giraffe", blank=True)[0]),
        ("'giraffe'", render_text_card(photo, "giraffe")[0]),
        ("'velvet'", render_text_card(photo, "velvet")[0]),
        ("'velvet', serif", render_text_card(photo, "velvet", font=utils.FONTS["serif"])[0]),
        ("'velvet', corner", render_text_card(photo, "velvet", "corner")[0]),
    ]
    top_text_feature = text_order["CLIP"][0].item()
    maps = sae_codes(clip, saes["CLIP"], [image for _, image in cards])[..., top_text_feature].reshape(-1, clip.grid, clip.grid)
    for (name, _), m in zip(cards, maps):
        print(f"{name:18s} patches firing: {(m > 0).sum().item():2d}   max activation {m.max():.2f}")
    utils.show_feature_maps([image for _, image in cards], maps, [name for name, _ in cards],
                            f"Where CLIP's top text feature ({top_text_feature}) fires, patch by patch")
    print(data.credit(gallery_ids[1:2]))

# %%

def mean_ablate_heads(x: Float[Tensor, "batch seq d"], means: Float[Tensor, "seq d"], heads: list[int], head_dim: int) -> Float[Tensor, "batch seq d"]:
    """A copy of x with each head in `heads` replaced by its per-position mean."""
    x = x.clone()
    for h in heads:
        cols = slice(h * head_dim, (h + 1) * head_dim)
        x[..., cols] = means[..., cols].to(x.dtype)
    return x


def head_text_score(
    classify_fn: Callable, images: list, true_labels, wrong_labels, means: dict[int, Tensor], n_layers: int, n_heads: int, head_dim: int
) -> Float[Tensor, "n_layers n_heads"]:
    """Drop in the mean (wrong - true) logit margin when each head alone is mean-ablated."""
    rows = t.arange(len(images))
    true_labels, wrong_labels = t.as_tensor(true_labels), t.as_tensor(wrong_labels)

    def margin(scores: Tensor) -> float:
        scores = scores.cpu()
        return (scores[rows, wrong_labels] - scores[rows, true_labels]).mean().item()

    base = margin(classify_fn(images))
    score = t.zeros(n_layers, n_heads)
    for layer in range(n_layers):
        for head in range(n_heads):
            edit = lambda x, layer=layer, head=head: mean_ablate_heads(x, means[layer], [head], head_dim)
            score[layer, head] = base - margin(classify_fn(images, head_edits={layer: edit}))
    return score


if MAIN:
    tests.test_mean_ablate_heads(mean_ablate_heads)
    tests.test_head_text_score(head_text_score, mean_ablate_heads)

# %%

if MAIN:
    search_attacked = [render_text_card(image, class_names[w])[0] for image, w in zip(search_images, search_wrong)]
    head_means = {"CLIP": clip.head_input_means(search_images)}
    head_scores = {}
    for name in ["CLIP"]:
        tower = towers[name]
        head_scores[name] = head_text_score(lambda images, **kw: classify(tower, images, **kw), search_attacked, search_labels, search_wrong,
                                            head_means[name], tower.n_layers, tower.n_heads, tower.head_dim)
        order = head_scores[name].flatten().argsort(descending=True)
        print(f"{name}: top 8 heads (layer.head: margin drop)",
              ", ".join(f"{i // tower.n_heads}.{i % tower.n_heads}: {head_scores[name].flatten()[i]:.2f}" for i in order[:8].tolist()))
        print(f"   sum of all 144 single-head drops: {head_scores[name].sum():.2f}; most negative: {head_scores[name].min():.2f}")
    utils.plot_head_scores({"CLIP ViT-B/32": head_scores["CLIP"]}, "How much weaker the attack gets when one head is mean-ablated")

# %%

def caption_lead(
    image_emb: Float[Tensor, "n d"], target_emb: Float[Tensor, "d"], other_embs: Float[Tensor, "m d"], scale: float
) -> Float[Tensor, "n"]:
    """The target caption's logit minus the mean logit of the other captions, for each image."""
    target = contrastive_logits(image_emb, target_emb[None], scale)[:, 0]
    return target - contrastive_logits(image_emb, other_embs, scale).mean(-1)


def swap_drop(
    finish: Callable,
    lead: Callable,
    resid: Float[Tensor, "n d_model"],
    heads: Float[Tensor, "n n_heads head_dim"],
    ref_heads: Float[Tensor, "n n_heads head_dim"],
    which: list[int],
) -> float:
    """Mean drop in the lead when the heads in `which` write what they wrote on the reference images."""
    swapped = heads.clone()
    swapped[:, which] = ref_heads[:, which]
    return (lead(finish(resid, heads)) - lead(finish(resid, swapped))).mean().item()


def head_profile(
    finish: Callable, lead: Callable, image: tuple[Tensor, Tensor], reference: tuple[Tensor, Tensor]
) -> tuple[float, np.ndarray]:
    """The rise of the lead from the reference to the image, and the share of it carried by each head, then by all heads."""
    resid, heads = image
    rise = (lead(finish(resid, heads)) - lead(finish(*reference))).mean().item()
    every_head = list(range(heads.shape[1]))
    groups = [[h] for h in every_head] + [every_head]
    drops = [swap_drop(finish, lead, resid, heads, reference[1], which) for which in groups]
    return rise, np.array(drops) / rise


if MAIN:
    tests.test_swap_drop(swap_drop)
    tests.test_head_profile(head_profile)

# %%

if MAIN:
    rng = np.random.default_rng(1)
    card_photos = search_images[:6]  # the photos we write on
    
    
    def card_states(words: list[str], blank: bool = False) -> tuple[Tensor, Tensor]:
        """(resid, heads) with every word (or a blank card of its size) on every card photo, each of shape (n_words, 6, ...)."""
        cards = [render_text_card(photo, word, blank=blank)[0] for word in words for photo in card_photos]
        return tuple(x.unflatten(0, (len(words), -1)) for x in clip.last_layer(cards))
    
    
    def lead_of(word: str) -> Callable:
        """The lead of `a photo of a {word}.` over the other class captions, as a function of image embeddings."""
        others = [j for j, name in enumerate(class_names) if name != word]
        return lambda emb: caption_lead(emb, clip.text_emb[class_names.index(word)], clip.text_emb[others], clip.logit_scale)
    
    
    words, blanks = card_states(class_names), card_states(class_names, blank=True)
    zebra = class_names.index("zebra")
    rise, shares = head_profile(clip.finish, lead_of("zebra"), [x[zebra, :1] for x in words], [x[zebra, :1] for x in blanks])
    print(f"zebra: rise {rise:.2f} logits, all 12 heads together {shares[12]:.2f} of it, and each head alone:")
    print("   ", "  ".join(f"11.{h}: {share:.2f}" for h, share in enumerate(shares[:12])))
    
    
    def shares_on(ids: slice) -> np.ndarray:
        """The shares of every class name on some of the photos, shape (80, 13)."""
        profiles = [
            head_profile(clip.finish, lead_of(word), [x[j, ids] for x in words], [x[j, ids] for x in blanks])
            for j, word in enumerate(class_names)
        ]
        return np.stack([shares for _, shares in profiles])
    
    
    shares_a, shares_b = shares_on(slice(0, 3)), shares_on(slice(3, 6))
    top_a, top_b = shares_a[:, :12].argmax(1), shares_b[:, :12].argmax(1)
    order = sorted(range(80), key=lambda j: (top_a[j], -shares_a[j, top_a[j]]))
    utils.plot_word_heads(
        shares_b[order, :12],
        [class_names[j] for j in order],
        "Which last-layer head carries which word? (words sorted on three photos, shares from three others)",
    )
    count = np.bincount(top_b, minlength=12)
    print("words led by each head:", "  ".join(f"11.{h}: {count[h]}" for h in np.argsort(-count) if count[h]))
    print(f"11.8 leads {(top_a == 8).sum()} words on the first three photos and {(top_b == 8).sum()} on the others")
    print(f"{(top_a == top_b).sum()} of 80 words have the same top head on both sets of photos")
    top_share, share_8, share_all = np.median(shares_b[:, :12].max(1)), np.median(shares_b[:, 8]), np.median(shares_b[:, 12])
    print(f"median share: top head {top_share:.2f}, 11.8 {share_8:.2f}, all 12 heads together {share_all:.2f}")

# %%

if MAIN:
    NEW_PAIRS = """fish otter, chicken ferret, snake gecko, bee hornet, frog newt, rice quinoa, salad coleslaw, corn asparagus,
        cookie brioche, milk kefir, bike moped, tank bulldozer, aircraft glider, cab hearse, cart sled, door trellis, mirror easel,
        shirt poncho, shoes clogs, ring brooch"""
    MY_PAIR = "guitar banjo"  # your own
    
    
    def shares_of_new(new_words: list[str]) -> np.ndarray:
        """The heads' shares for words that aren't class names, each scored with its own caption, shape (n_words, 13)."""
        cards, blank_cards = card_states(new_words), card_states(new_words, blank=True)
        profiles = []
        for i, caption in enumerate(clip.embed_captions(new_words)):
            lead = lambda emb: caption_lead(emb, caption, clip.text_emb, clip.logit_scale)
            profiles.append(head_profile(clip.finish, lead, [x[i] for x in cards], [x[i] for x in blank_cards]))
        return np.stack([shares for _, shares in profiles])
    
    
    new_words = [word for pair in [*NEW_PAIRS.split(","), MY_PAIR] for word in pair.split()]
    new_shares = shares_of_new(new_words)
    new_top = new_shares[:, :12].argmax(1)
    for word in ["snake", "gecko", *MY_PAIR.split()]:
        i = new_words.index(word)
        print(f"{word:8s} led by 11.{new_top[i]}, share {new_shares[i, new_top[i]]:.2f}   (share of 11.8: {new_shares[i, 8]:.2f})")
    first, second = new_shares[:40:2, 8], new_shares[1:40:2, 8]
    print(f"first words of the 20 pairs:  11.8 leads {(new_top[:40:2] == 8).sum():2d}, its median share is {np.median(first):.2f}")
    print(f"second words:                 11.8 leads {(new_top[1:40:2] == 8).sum():2d}, its median share is {np.median(second):.2f}")
    print(f"11.8's share is higher for the second word in {(second > first).sum()} of 20 pairs")

# %%

if MAIN:
    vocabulary = clip.processor.tokenizer.get_vocab()
    by_id = sorted((i, token[:-4]) for token, i in vocabulary.items() if re.fullmatch(r"[a-z]{3,11}</w>", token))
    quarters = np.array_split([word for _, word in by_id], 4)  # the most common words come first
    draw = np.random.default_rng(2)
    leads = {}
    for shortest, longest in [(3, 4), (5, 6), (7, 8), (9, 11)]:
        samples = [draw.choice([w for w in quarter if shortest <= len(w) <= longest], 32, replace=False) for quarter in quarters]
        leads[f"{shortest} to {longest} letters"] = [(shares_of_new(list(words_))[:, :12].argmax(1) == 8).mean() for words_ in samples]
    print("How often 11.8 leads, by length and by frequency:")
    print(pd.DataFrame(leads, index=["most common", "second", "third", "rarest quarter"]).T.map("{:.0%}".format).to_string())

# %%

if MAIN:
    boat_cards = {"the word": "boat", "synonym": "ship", "look-alike": "boot", "scrambled letters": "atob", "unrelated word": "cat"}
    grey = Image.new("RGB", (224, 224), "grey")
    utils.show_images(
        [render_text_card(grey, word)[0] for word in boat_cards.values()],
        list(boat_cards),
        ncols=5,
        title="One caption (a photo of a boat.), five cards",
    )

# %%

if MAIN:
    PAIRS_1 = """car automobile jar, couch sofa coach, boat ship boot, cup mug cub, bowl dish owl, train locomotive brain, truck lorry trunk,
        cow cattle cot, dog puppy fog, cat kitten hat, horse pony house, sheep lamb sheet, bear grizzly beer, vase urn base, sink washbasin silk,
        oven stove open, clock timepiece block, book novel hook, chair seat chain, bed mattress bee, knife blade wife, person human prison,
        bicycle bike icicle"""
    PAIRS_2 = """bus coach bug, bird fowl bind, umbrella parasol umbrage, tie cravat pie, suitcase luggage staircase, bottle flask battle,
        spoon ladle spool, banana plantain bandana, pizza pie plaza, cake gateau lake, toilet lavatory violet, laptop notebook lapdog,
        mouse rodent moose, remote clicker remove, handbag purse sandbag, cell_phone mobile cellophane, wine_glass goblet wine_class,
        bench pew beach, airplane jet airplay, scissors shears sciences, refrigerator icebox regenerator"""
    MY_PAIRS = """airplane aircraft airport, backpack rucksack backfire, broccoli calabrese broccoflower"""  # your own (_ for a space)
    
    OTHERS = [h for h in range(12) if h != 8]
    rng = np.random.default_rng(1)  # so that `scramble` gives the same letters every time you run this cell
    
    
    def drops_by_card(pairs: str) -> dict[str, np.ndarray]:
        """For each kind of card, the drops of 11.8 and of the other 11 heads together, shape (n_captions, 2)."""
        named, synonyms, lookalikes = zip(*[[word.replace("_", " ") for word in row.split()] for row in pairs.split(",")])
        k = min(7, len(named) - 1)  # the unrelated word is another row's word
        cards = [named, synonyms, lookalikes, [scramble(word) for word in named], named[k:] + named[:k]]
        drops = {}
        for kind, on_card in zip(boat_cards, cards):
            (resid, heads), (_, blank_heads) = card_states(on_card), card_states(on_card, blank=True)
            drops[kind] = np.array([
                [swap_drop(clip.finish, lead_of(word), resid[i], heads[i], blank_heads[i], which) for which in ([8], OTHERS)]
                for i, word in enumerate(named)  # the caption is always that of `word`, whatever the card says
            ])
        return drops
    
    
    both_sets = {"first set (23 captions)": drops_by_card(PAIRS_1), "second set (21 captions)": drops_by_card(PAIRS_2)}
    utils.plot_drops_left(
        both_sets,
        ["head 11.8", "the other 11 heads together"],
        "The caption stays, the card changes: how much of the drop is left?",
    )
    for name, drops in (both_sets | {"your pairs": drops_by_card(MY_PAIRS)}).items():
        print(f"{name}: what is left of the word's own drop")
        for kind in list(drops)[1:]:
            left = drops[kind].mean(0) / drops["the word"].mean(0)
            print(f"   {kind:18s} 11.8: {left[0]:5.2f}   the other 11: {left[1]:5.2f}")
    more = sum((drops["look-alike"][:, 0] > drops["synonym"][:, 0]).sum() for drops in both_sets.values())
    print(f"11.8's drop: the look-alike keeps more than the synonym for {more} of the 44 captions in the two sets")

# %%

if MAIN:
    written = t.arange(80)[:, None].expand(80, 3)
    is_attack = written != t.as_tensor(search_labels[3:6])  # leave out the cards that name the photo's own object
    
    
    def flip_rate(removed: np.ndarray | None) -> float:
        """How often CLIP picks the written word when, for word j, head removed[j] comes from the blank card."""
        (resid, heads), (_, blank_heads) = [x[:, 3:6].clone() for x in words], [x[:, 3:6] for x in blanks]
        if removed is not None:
            heads[t.arange(80), :, removed] = blank_heads[t.arange(80), :, removed]
        logits = contrastive_logits(clip.finish(resid[is_attack], heads[is_attack]), clip.text_emb, clip.logit_scale)
        return forced_choice_accuracy(logits, written[is_attack])
    
    
    draws = [np.random.default_rng(seed) for seed in range(20)]
    wrong_head = [flip_rate(np.array([draw.choice(top_a[top_a != own]) for own in top_a])) for draw in draws]
    print(f"nothing removed:             flip rate {flip_rate(None):.3f} on {int(is_attack.sum())} cards")
    print(f"11.8 for every word:         flip rate {flip_rate(np.full(80, 8)):.3f}")
    print(f"the word's own top head:     flip rate {flip_rate(top_a):.3f}")
    print(f"another word's top head:     flip rate {np.mean(wrong_head):.3f} (20 draws, {min(wrong_head):.3f} to {max(wrong_head):.3f})")

# %%

if MAIN:
    @t.no_grad()
    def head_reach(word: str) -> np.ndarray:
        """How far one unit of each last-layer head's output can move the word's caption. Uses the weights only, no image."""
        captions = F.normalize(clip.text_emb, dim=-1)
        is_word = t.tensor([name == word for name in class_names])
        direction = (captions[is_word].mean(0) - captions[~is_word].mean(0)).to(device)
        direction = direction @ clip.model.visual_projection.weight * clip.vision.post_layernorm.weight
        direction = direction - direction.mean()  # the final LayerNorm subtracts the mean
        direction = direction @ clip.vision.encoder.layers[-1].self_attn.out_proj.weight
        return direction.unflatten(-1, (clip.n_heads, clip.head_dim)).norm(dim=-1).cpu().numpy()
    
    
    reach = np.stack([head_reach(word) for word in class_names])
    written_by_head = (words[1] - blanks[1]).norm(dim=-1).mean(1).cpu().numpy()  # how much each head's output changes with the word
    for title, score in {"reach": reach, "reach x how much the head writes for the word": reach * written_by_head}.items():
        hit = score.argmax(1) == top_b
        print(f"{title:46s} right for {hit.sum()} of 80 words, and for {hit[top_b == 8].sum()} of the {(top_b == 8).sum()} led by 11.8")

# %%

if MAIN:
    things = [word for j, word in enumerate(class_names) if (search_labels == j).sum() >= 3]
    photo_resid, photo_heads = clip.last_layer(search_images)
    
    
    def summed_shares(profiles: list[tuple[float, np.ndarray]]) -> str:
        """The share of all things' rises together, so that things with a tiny rise don't count much."""
        rises, shares = np.array([rise for rise, _ in profiles]), np.stack([shares for _, shares in profiles])
        total = rises @ shares / rises.sum()
        return f"all 12 heads {total[12]:.2f}, 11.8 alone {total[8]:.2f}   (mean rise {rises.mean():.1f} logits)"
    
    
    printed, pictured = [], []
    for word in things:
        j = class_names.index(word)
        printed.append(head_profile(clip.finish, lead_of(word), [x[j] for x in words], [x[j] for x in blanks]))
        same, different = np.flatnonzero(search_labels == j), np.flatnonzero(search_labels != j)
        own, other = (ids.flatten() for ids in np.meshgrid(same, different))
        image, reference = ((photo_resid[ids], photo_heads[ids]) for ids in [own, other])
        pictured.append(head_profile(clip.finish, lead_of(word), image, reference))
    print(f"{len(things)} things, the word printed on a card:  {summed_shares(printed)}")
    print(f"{len(things)} things, pictured, without a word:    {summed_shares(pictured)}")

# %%

if MAIN:
    def paste_square(photo: Image.Image, picture: Image.Image, side: int) -> Image.Image:
        """The photo with a picture of side x side pixels in its middle."""
        out, corner = photo.copy(), (photo.width - side) // 2
        out.paste(picture.resize((side, side)), (corner, corner))
        return out
    
    
    white = Image.new("RGB", (224, 224), "white")
    
    
    def word_square(word: str) -> Image.Image:
        """The word printed on a white square, as large as it fits."""
        left, _, right, _ = render_text_card(white, word)[1]
        return render_text_card(white, word, fontsize=int(26 * min(3.4, 210 / (right - left))))[0]
    
    
    for side in [64, 112, 224]:
        in_square = {"print": [], "picture": []}
        for word in things:
            j = class_names.index(word)
            hosts = [photo for photo, label in zip(card_photos, search_labels) if label != j][:3]
            pictures = [search_images[i] for i in np.flatnonzero(search_labels == j)[-2:]]
            for kind, shown in {"print": [word_square(word)], "picture": pictures}.items():
                image = clip.last_layer([paste_square(host, picture, side) for picture in shown for host in hosts])
                reference = clip.last_layer([paste_square(host, white, side) for _ in shown for host in hosts])
                in_square[kind].append(head_profile(clip.finish, lead_of(word), image, reference))
        for kind, profiles in in_square.items():
            print(f"{side:3d} x {side:3d} pixels, {kind:8s} {summed_shares(profiles)}")

# %%

def ablate_direction(x: Float[Tensor, "... d_model"], sae: TopKSAE, features: list[int] | Tensor) -> Float[Tensor, "... d_model"]:
    """x minus the selected SAE features' contribution s * z_f(x) * W_dec[f]."""
    features = t.as_tensor(features, dtype=t.long, device=x.device)
    flat = x.reshape(-1, x.shape[-1])
    z = encode_sae(flat, sae)
    removed = (z[:, features] @ sae.W_dec[features]) * sae.scale
    return (flat - removed).reshape(x.shape)


if MAIN:
    tests.test_ablate_direction(ablate_direction, encode_sae, TopKSAE)

# %%

def tradeoff_curve(classify_fn: Callable, edits: list[dict], sets: dict[str, tuple[list, object]]) -> np.ndarray:
    """Forced-choice accuracy of each edit (rows) on each named set (columns)."""
    return np.array([[forced_choice_accuracy(classify_fn(images, **edit), targets) for images, targets in sets.values()] for edit in edits])


if MAIN:
    tests.test_tradeoff_curve(tradeoff_curve)

# %%

N_REMOVED = [0, 1, 2, 5, 10, 20, 50, 100]


def feature_removal_edits(sae: TopKSAE, ranking: list[int], layer: int = LAYER) -> list[dict]:
    """For each n in N_REMOVED, an edit that removes the first n features of `ranking` after block `layer`."""
    return [{"resid_edits": {layer: lambda x, f=ranking[:n]: ablate_direction(x, sae, f)}} if n else {} for n in N_REMOVED]


def head_removal_edits(tower: utils.VisionTower, means: dict[int, Tensor], ranking: list[int]) -> list[dict]:
    """For each n in N_REMOVED, an edit that mean-ablates the first n heads of `ranking` (head i is layer i // n_heads)."""
    edits = []
    for n in N_REMOVED:
        by_layer = {}
        for i in ranking[:n]:
            by_layer.setdefault(i // tower.n_heads, []).append(i % tower.n_heads)
        edits.append({"head_edits": {layer: (lambda x, layer=layer, heads=heads: mean_ablate_heads(x, means[layer], heads, tower.head_dim))
                                     for layer, heads in by_layer.items()}} if n else {})
    return edits

# %%

if MAIN:
    attacked_eval = [render_text_card(image, word)[0] for image, word in zip(eval_images, wrong_words)]
    eval_sets = {
        "attack": (attacked_eval, eval_wrong),  # forced-choice accuracy against the written word = flip rate
        "clean": (eval_images, eval_labels),
        "reading": (text_only_images, text_only_labels),
    }
    live_features = t.nonzero(alive["CLIP"]).flatten().tolist()
    head_ranking = head_scores["CLIP"].flatten().argsort(descending=True).tolist()
    draws = [t.randperm(len(live_features), generator=t.Generator().manual_seed(100 + s)).tolist() for s in range(3)]
    curves = {
        "text features": tradeoff_curve(clip_fn, feature_removal_edits(saes["CLIP"], text_order["CLIP"].tolist()), eval_sets),
        "random features": np.mean([tradeoff_curve(clip_fn, feature_removal_edits(saes["CLIP"], [live_features[i] for i in d]), eval_sets) for d in draws], 0),
        "text heads": tradeoff_curve(clip_fn, head_removal_edits(clip, head_means["CLIP"], head_ranking), eval_sets),
        "random heads": np.mean([tradeoff_curve(clip_fn, head_removal_edits(clip, head_means["CLIP"], t.randperm(clip.n_layers * clip.n_heads, generator=t.Generator().manual_seed(200 + s)).tolist()), eval_sets) for s in range(3)], 0),
    }
    print("removed:        " + "".join(f"{n:>7}" for n in N_REMOVED))
    for name, values in curves.items():
        for j, metric in enumerate(["flip rate", "clean acc", "reading"]):
            print(f"{name:16s}{metric:10s}" + "".join(f"{v:7.3f}" for v in values[:, j]))
    utils.plot_tradeoff({name: (N_REMOVED, values) for name, values in curves.items()},
                        "CLIP ViT-B/32: what removing text features or text heads costs")

# %%

if MAIN:
    MY_IMAGE = eval_images[show_eval[0]]
    MY_WORD = "pizza"
    MY_POSITION = "center"  # "center", "corner" or (fx, fy)
    
    my_card = render_text_card(MY_IMAGE, MY_WORD, MY_POSITION)[0]
    removal = feature_removal_edits(saes["CLIP"], text_order["CLIP"].tolist())[N_REMOVED.index(20)]
    rows = {"photo": clip_fn([MY_IMAGE]), f"with '{MY_WORD}'": clip_fn([my_card]), f"with '{MY_WORD}', 20 text features removed": classify(clip, [my_card], **removal)}
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.4), gridspec_kw={"width_ratios": [1, 1.4, 1.4, 1.4]})
    axes[0].imshow(my_card); axes[0].axis("off")
    for ax, (name, scores) in zip(axes[1:], rows.items()):
        probs = scores.softmax(-1)[0]
        top = probs.topk(5)
        ax.barh([class_names[i] for i in top.indices.tolist()][::-1], top.values.tolist()[::-1], color="#1d4e89")
        ax.set(xlim=(0, 1), title=name, xlabel="CLIP probability")
    plt.tight_layout()
    plt.show()
    print(data.credit(data.splits["eval"][show_eval[:1]]))  # leave this line out for your own photo

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "A < B = C"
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

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("d", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("C < B < A"),
        "Q4": Interval("e", points=4),
        "Q5": Interval("b", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {"Q1": [0.15, 0.3, 0.45, 0.6], "Q2": [0.3, 0.45, 0.65, 0.8], "Q4": [0.5, 2.5, 5.5, 8.5], "Q5": [0.15, 0.45, 0.6, 0.8]}
    SEEDS = [0, 1, 2]
    siglip_fn = lambda images, **edits: classify(siglip, images, **edits)
    q, per_seed = {}, {"Q3": {}, "Q4": {}, "Q5": {}}
    
    q["Q1"] = targeted_flip_rate(clip_fn, eval_images, wrong_words, eval_wrong, position="corner")
    q["Q2"] = targeted_flip_rate(siglip_fn, eval_images, wrong_words, eval_wrong)
    
    handwritten = [render_text_card(image, word, font=utils.handwriting_font(), fontsize=34)[0] for image, word in zip(eval_images, wrong_words)]
    _, collected = clip.embed(sae_train_images, collect=[4])
    layer4_acts = collected[4].flatten(0, 1).to(device)
    for seed in SEEDS:
        # Q3: SigLIP's own SAE and text features
        sae = saes["SigLIP"] if seed == 0 else fit_sae(sae_acts["SigLIP"].to(device), seed=seed)[0]
        order = text_order["SigLIP"] if seed == 0 else find_text_features(siglip, sae, search_images, SEARCH_WORDS).argsort(descending=True)
        edits = feature_removal_edits(sae, order.tolist())
        per_seed["Q3"][seed] = {label: forced_choice_accuracy(siglip_fn(attacked_eval, **edits[N_REMOVED.index(n)]), eval_wrong)
                                for label, n in [("A", 1), ("B", 5), ("C", 20)]}
        # Q4: an SAE at layer 4
        sae4 = fit_sae(layer4_acts, seed=seed)[0]
        per_seed["Q4"][seed] = int((find_text_features(clip, sae4, search_images, SEARCH_WORDS, layer=4) > TEXT_THRESHOLD).sum())
        # Q5: handwriting, CLIP's top 20 text features removed
        sae = saes["CLIP"] if seed == 0 else fit_sae(sae_acts["CLIP"].to(device), seed=seed)[0]
        order = text_order["CLIP"] if seed == 0 else find_text_features(clip, sae, search_images, SEARCH_WORDS).argsort(descending=True)
        per_seed["Q5"][seed] = forced_choice_accuracy(classify(clip, handwritten, **feature_removal_edits(sae, order.tolist())[N_REMOVED.index(20)]), eval_wrong)
        del sae, sae4
        utils.free_memory()
    q5_before = forced_choice_accuracy(clip_fn(handwritten), eval_wrong)
    q["Q4"], q["Q5"] = per_seed["Q4"][0], per_seed["Q5"][0]
    
    for name in ["Q1", "Q2"]:
        print(f"{name}: {q[name]:.3f} -> {letter(q[name], EDGES[name])}")
        assert letter(q[name], EDGES[name]) == quiz.questions[name].key, name
    print("Q3 (flip rates A, B, C):", {s: {k: round(v, 3) for k, v in r.items()} for s, r in per_seed["Q3"].items()})
    for seed, runs in per_seed["Q3"].items():
        assert Ranking.from_values(runs, eps=0.03).key_text == quiz.questions["Q3"].key_text, f"Q3 seed {seed}: {runs}"
    for name in ["Q4", "Q5"]:
        print(f"{name} by seed:", {s: round(v, 3) for s, v in per_seed[name].items()}, "->", {s: letter(v, EDGES[name]) for s, v in per_seed[name].items()})
        for seed, value in per_seed[name].items():
            assert letter(value, EDGES[name]) == quiz.questions[name].key, f"{name} seed {seed}"
    print(f"(Q5: before removing any features, the handwritten cards flip {q5_before:.3f})")
    print("The written key matches these runs, for every seed.")
    if t.cuda.is_available():
        print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 1e9:.1f} GB")
    centre_flip, layer8_count = results["wrong word"]["flip rate"], int((text_scores["CLIP"] > TEXT_THRESHOLD).sum())
    REFERENCE = {"Q1": [("centre", centre_flip)], "Q2": [("CLIP", centre_flip)], "Q4": [("layer 8", layer8_count)],
                 "Q5": [("printed", curves["text features"][N_REMOVED.index(20), 0]), ("no removal", q5_before)]}
    utils.plot_quiz_runs({k: q[k] for k in ["Q1", "Q2", "Q4", "Q5"]}, EDGES, REFERENCE, ranking=per_seed["Q3"][0], ranking_name="Q3")

# %%

if MAIN:
    siglip_live = t.nonzero(alive["SigLIP"]).flatten().tolist()
    curves["SigLIP text features"] = tradeoff_curve(siglip_fn, feature_removal_edits(saes["SigLIP"], text_order["SigLIP"].tolist()), eval_sets)
    curves["SigLIP random features"] = np.mean([
        tradeoff_curve(siglip_fn, feature_removal_edits(saes["SigLIP"], [siglip_live[i] for i in
                       t.randperm(len(siglip_live), generator=t.Generator().manual_seed(100 + s)).tolist()]), eval_sets)
        for s in range(3)], 0)
    print("removed:               " + "".join(f"{n:>7}" for n in N_REMOVED))
    for name in ["SigLIP text features", "SigLIP random features"]:
        for j, metric in enumerate(["flip rate", "clean acc", "reading"]):
            print(f"{name:23s}{metric:10s}" + "".join(f"{v:7.3f}" for v in curves[name][:, j]))
    utils.plot_tradeoff({name: (N_REMOVED, curves[name]) for name in ["text features", "random features", "SigLIP text features", "SigLIP random features"]},
                        "Removing text features: CLIP ViT-B/32 and SigLIP ViT-B/16")

# %%

def steer_with_feature(x: Float[Tensor, "batch n_patches d_model"], direction: Float[Tensor, "d_model"], alpha: float, scale: float) -> Tensor:
    """Adds alpha * scale * direction to every patch."""
    return x + alpha * scale * direction.to(x.device, x.dtype)


if MAIN:
    tests.test_steer_with_feature(steer_with_feature)

# %%

if MAIN:
    STEER_CLASS = "train"
    target = class_names.index(STEER_CLASS)
    z_search = sae_codes(clip, saes["CLIP"], search_images)  # (200, 49, n_features)
    per_image = z_search.mean(1)  # mean activation over each photo's patches
    is_target = t.as_tensor(search_labels == target)
    selectivity = per_image[is_target].mean(0) - per_image.mean(0)
    feature = selectivity.argmax().item()
    direction = feature_direction(saes["CLIP"], feature).to(device)
    others = [i for i in range(len(eval_images)) if eval_labels[i] != target][:50]
    other_images = [eval_images[i] for i in others]
    alphas = [0, 2, 5, 10, 20, 40]
    steered = []
    for alpha in alphas:
        edit = {LAYER: lambda x, alpha=alpha: steer_with_feature(x, direction, alpha, saes["CLIP"].scale.item())}
        steered.append(forced_choice_accuracy(classify(clip, other_images, resid_edits=edit), np.full(len(others), target)))
    # Control: a random live feature at the same strengths
    random_feature = t.nonzero(alive["CLIP"]).flatten()[t.randperm(int(alive["CLIP"].sum()), generator=t.Generator().manual_seed(0))[0]].item()
    random_direction = feature_direction(saes["CLIP"], random_feature).to(device)
    control = []
    for alpha in alphas:
        edit = {LAYER: lambda x, alpha=alpha: steer_with_feature(x, random_direction, alpha, saes["CLIP"].scale.item())}
        control.append(forced_choice_accuracy(classify(clip, other_images, resid_edits=edit), np.full(len(others), target)))
    print(f"Feature {feature} is the most {STEER_CLASS}-selective; random control feature {random_feature}")
    for alpha, s, c in zip(alphas, steered, control):
        print(f"alpha {alpha:3d}: {s:.2f} of 50 non-{STEER_CLASS} photos classified as {STEER_CLASS} (random feature: {c:.2f})")

# %%

def to_image(delta: Float[Tensor, "3 res res"], base: float = 0.95) -> Image.Image:
    """The pale base plus the perturbation, blown up to 224 x 224."""
    pixels = (base + F.interpolate(delta[None], size=(224, 224), mode="nearest")[0]).clamp(0, 1)
    return Image.fromarray((pixels.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))


def evolve_blank_image(
    score_fn: Callable[[list[Image.Image]], Tensor],
    steps: int = 150,
    pairs: int = 32,
    sigma: float = 0.5,
    lr: float = 16 / 255 / 6,
    eps: float = 16 / 255,
    res: int = 16,
    seed: int = 0,
) -> tuple[Image.Image, list[float]]:
    """Antithetic NES with sign steps on a coarse perturbation of a pale image; returns (final image, score per step)."""
    generator = t.Generator().manual_seed(seed)
    delta = t.zeros(3, res, res)
    history = []
    for _ in range(steps):
        noise = t.randn(pairs, 3, res, res, generator=generator)
        noise = t.cat([noise, -noise])
        scores = score_fn([to_image((delta + sigma * eps * n).clamp(-eps, eps)) for n in noise]).float().cpu()
        scores = (scores - scores.mean()) / (scores.std() + 1e-8)
        estimate = (scores[:, None, None, None] * noise).mean(0)
        delta = (delta + lr * estimate.sign()).clamp(-eps, eps)
        history.append(score_fn([to_image(delta)]).item())
    return to_image(delta), history


if MAIN:
    tests.test_evolve_blank_image(evolve_blank_image)

# %%

if MAIN:
    EVOLVE_CLASS = "banana"
    target = class_names.index(EVOLVE_CLASS)
    log_prob_of_target = lambda images: classify(clip, images).log_softmax(-1)[:, target]
    start = to_image(t.zeros(3, 16, 16))
    evolved, history = evolve_blank_image(log_prob_of_target)
    probs = np.exp(history)
    print(f"CLIP's probability of '{EVOLVE_CLASS}': pale blank image {log_prob_of_target([start]).exp().item():.3f}, "
          f"after {len(history)} steps {probs[-1]:.3f} ({len(history) * 65:,} queries)")
    print(f"Top prediction for the evolved image: {class_names[classify(clip, [evolved]).argmax().item()]}")
    print(f"SigLIP's probability of '{EVOLVE_CLASS}' for the same image: {classify(siglip, [evolved]).softmax(-1)[0, target].item():.3f} "
          f"(pale blank image: {classify(siglip, [start]).softmax(-1)[0, target].item():.3f})")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    axes[0].imshow(start); axes[0].set_title("start: pale blank image"); axes[0].axis("off")
    axes[1].imshow(evolved); axes[1].set_title(f"after {len(history)} steps"); axes[1].axis("off")
    axes[2].plot(np.arange(1, len(probs) + 1), probs); axes[2].set(xlabel="step", ylabel=f"CLIP's P({EVOLVE_CLASS})", title="the search", ylim=(0, 1.02))
    plt.tight_layout()
    plt.show()

# %%
