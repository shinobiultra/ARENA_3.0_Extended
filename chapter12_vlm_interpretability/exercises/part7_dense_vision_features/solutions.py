# %%


import math
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython.display import display
from jaxtyping import Bool, Float, Int
from PIL import Image
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter12_vlm_interpretability"
section = "part7_dense_vision_features"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
for folder in [exercises_dir, root_dir / "infrastructure" / "extension" / "learner"]:
    if str(folder) not in sys.path:
        sys.path.append(str(folder))

import part7_dense_vision_features.tests as tests
import part7_dense_vision_features.utils as utils
import photo_credits

MAIN = __name__ == "__main__"

# %%

if MAIN:
    coco = utils.load_coco()
    pixels = utils.to_pixels(coco.images)
    fit, test = coco.splits["fit"], coco.splits["test"]
    print(f"{len(coco.images)} photos: {len(fit)} to fit, {len(test)} to test; pixel tensor {tuple(pixels.shape)}")
    shown = [coco.image_ids.index(i) for i in (285, 785, 1296, 84170, 1993, 2006)]  # six test photos, two of them buses
    utils.show_grid(
        [[np.asarray(coco.images[i]) for i in shown], [np.asarray(coco.images[i]) * coco.masks[i][..., None] for i in shown]],
        [coco.labels[i] for i in shown],
        row_labels=["photo", "dominant object"],
    )
    print(photo_credits.pointer(coco.image_ids[i] for i in shown))

# %%

if MAIN:
    hero = coco.image_ids.index(13348)
    squares = {"square A": (1, 6), "square B": (1, 7)}  # (row, column) on the 16 x 16 grid
    utils.show_two_squares(coco.images[hero], squares)
    print(photo_credits.pointer([coco.image_ids[hero]]))

# %%

def patch_features(model, pixels: Float[Tensor, "batch 3 h w"], pre_norm: bool = False) -> Float[Tensor, "batch grid grid d"]:
    """The patch tokens of a DINOv2 model as a (batch, grid, grid, d) tensor."""
    skip = 1 + getattr(model.config, "num_register_tokens", 0)
    out = model(pixel_values=pixels, output_hidden_states=pre_norm)
    tokens = out.hidden_states[-1] if pre_norm else out.last_hidden_state
    patches = tokens[:, skip:]
    side = math.isqrt(patches.shape[1])
    return patches.reshape(len(pixels), side, side, -1)


if MAIN:
    tests.test_patch_features(patch_features)

# %%

if MAIN:
    dino = utils.load_dino(utils.DINO_SMALL, device)
    untrained = utils.load_dino(utils.DINO_SMALL, device, trained=False)  # the same architecture, weights left at random
    
    
    @t.no_grad()
    def all_features(model, pix: Tensor, pre_norm: bool = False, batch_size: int = 50) -> Tensor:
        """patch_features for many photos, in batches, kept on the CPU."""
        return t.cat([patch_features(model, b.to(device), pre_norm).float().cpu() for b in pix.split(batch_size)])
    
    
    feats = {"DINOv2": all_features(dino, pixels), "untrained ViT": all_features(untrained, pixels)}
    feats["pixels"] = utils.pixel_patches(pixels)
    print({name: tuple(f.shape) for name, f in feats.items()})

# %%

if MAIN:
    base = utils.load_dino(utils.DINO_BASE, device)
    hero_tokens = all_features(base, pixels[[hero]], pre_norm=True)[0]  # (16, 16, 768)
    hero_norms = hero_tokens.norm(dim=-1)
    utils.show_norm_map(coco.images[hero], hero_norms, squares)
    print(f"Token lengths: square A {hero_norms[squares['square A']]:.0f}, square B {hero_norms[squares['square B']]:.0f}, median of the photo {hero_norms.median():.0f}")
    print(photo_credits.pointer([coco.image_ids[hero]]))

# %%

def fit_pca(x: Float[Tensor, "n d"], k: int = 3) -> tuple[Float[Tensor, "d"], Float[Tensor, "k d"]]:
    """Mean and top-k principal directions of the rows of x."""
    mean = x.mean(0)
    centred = x - mean
    cov = centred.T @ centred / (len(x) - 1)
    eigenvalues, eigenvectors = t.linalg.eigh(cov)  # ascending
    return mean, eigenvectors[:, -k:].flip(-1).T.contiguous()


def project_pca(x: Float[Tensor, "n d"], mean: Float[Tensor, "d"], components: Float[Tensor, "k d"]) -> Float[Tensor, "n k"]:
    """Coordinates of the rows of x along the principal directions."""
    return (x - mean) @ components.T


if MAIN:
    tests.test_fit_pca(fit_pca, project_pca)

# %%

if MAIN:
    pcas = {}
    for name, f in feats.items():
        flat = f[fit].reshape(-1, f.shape[-1])
        pcas[name] = fit_pca(flat, 3)
    proj = {name: project_pca(f[test].reshape(-1, f.shape[-1]), *pcas[name]).view(len(test), 16, 16, 3) for name, f in feats.items()}
    
    rows = [[np.asarray(coco.images[i]) for i in shown]]
    for name in ["DINOv2", "untrained ViT", "pixels"]:
        maps = utils.pca_rgb(proj[name])
        rows.append([maps[test.tolist().index(i)] for i in shown])  # `proj` holds the test photos only
    utils.show_grid(rows, [coco.labels[i] for i in shown], row_labels=["photo", "DINOv2", "untrained ViT", "pixels"],
                    suptitle="First three PCA components of the patch features, as RGB")
    print(photo_credits.pointer(coco.image_ids[i] for i in shown))

# %%

def figure_ground_accuracy(proj: Float[Tensor, "n k"], mask: Bool[Tensor, "n"]) -> Float[Tensor, ""]:
    """Balanced accuracy of nearest-centroid object/background classification of the rows of proj."""
    c_obj, c_bg = proj[mask].mean(0), proj[~mask].mean(0)
    called_obj = (proj - c_obj).norm(dim=-1) < (proj - c_bg).norm(dim=-1)
    return 0.5 * (called_obj[mask].float().mean() + (~called_obj)[~mask].float().mean())


if MAIN:
    tests.test_figure_ground_accuracy(figure_ground_accuracy)

# %%

if MAIN:
    grid_masks = t.from_numpy(np.stack([utils.mask_to_grid(m) for m in coco.masks]))  # (1000, 16, 16)
    test_masks = grid_masks[test].view(len(test), -1)
    
    
    def mean_figure_ground(projection: Tensor, masks: Tensor) -> float:
        scores = [figure_ground_accuracy(p.reshape(-1, p.shape[-1]), m) for p, m in zip(projection, masks) if m.any() and not m.all()]
        return t.stack(scores).mean().item()
    
    
    shuffle = t.randperm(256, generator=t.Generator().manual_seed(0))
    fg_masks = {"own mask": test_masks, "another photo's mask": test_masks.roll(1, 0), "shuffled mask": test_masks[:, shuffle]}
    fg_table = pd.DataFrame({kind: {name: mean_figure_ground(proj[name], m) for name in feats} for kind, m in fg_masks.items()})
    fg = fg_table["own mask"].to_dict()
    print("Figure-ground balanced accuracy of the first three PCA components:")
    print(fg_table.round(3).to_string())

# %%

def warp_map(flip: bool, crop: float, angle: float, n: int = 16) -> Float[Tensor, "n n 2"]:
    """For each cell of an n x n output grid, the (x, y) location in the source photo that it shows."""
    c = (t.arange(n) + 0.5) / n - 0.5
    y, x = t.meshgrid(c, c, indexing="ij")
    if flip:
        x = -x
    a = math.radians(angle)
    rx = math.cos(a) * x - math.sin(a) * y
    ry = math.sin(a) * x + math.cos(a) * y
    return 0.5 + crop * t.stack([rx, ry], dim=-1)


def true_patches(xy: Float[Tensor, "n n 2"], n: int = 16) -> tuple[Int[Tensor, "cells"], Bool[Tensor, "cells"]]:
    """The source patch (flattened row-major index) of each output cell, and whether the cell shows the photo at all."""
    x, y = xy[..., 0].reshape(-1), xy[..., 1].reshape(-1)
    valid = (x >= 0) & (x < 1) & (y >= 0) & (y < 1)
    col = (x * n).floor().clamp(0, n - 1).long()
    row = (y * n).floor().clamp(0, n - 1).long()
    return row * n + col, valid


if MAIN:
    tests.test_warp_map(warp_map)
    tests.test_true_patches(true_patches, warp_map)

# %%

if MAIN:
    def warp_pair(pix: Tensor, flip: bool = False, crop: float = 1.0, angle: float = 0.0) -> Tensor:
        """Warp a batch of photo tensors (b, 3, h, w) with `warp_map`; cells with no source are filled with the mean colour."""
        xy = warp_map(flip, crop, angle, n=pix.shape[-1])
        grid = (xy * 2 - 1).expand(len(pix), -1, -1, -1)
        return F.grid_sample(pix, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    
    
    WARPS = {"flip": dict(flip=True), "crop 0.7": dict(crop=0.7), "rotate 15°": dict(angle=15.0)}
    i0 = int(test[0])
    views = [pixels[i0 : i0 + 1]] + [warp_pair(pixels[i0 : i0 + 1], **kw) for kw in WARPS.values()]
    mean_t, std_t = t.tensor(utils.IMAGENET_MEAN).view(3, 1, 1), t.tensor(utils.IMAGENET_STD).view(3, 1, 1)
    utils.show_grid([[(v[0] * std_t + mean_t).clamp(0, 1).permute(1, 2, 0).numpy() for v in views]], ["original", *WARPS], scale=2.6)
    print(photo_credits.pointer([coco.image_ids[i0]]))

# %%

def cosine_matches(a: Float[Tensor, "na d"], b: Float[Tensor, "nb d"]) -> tuple[Int[Tensor, "na"], Float[Tensor, "na"]]:
    """For each row of a: the index of its most cosine-similar row of b, and the similarity."""
    sim = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T
    best = sim.max(dim=1)
    return best.indices, best.values


def mutual_matches(a: Float[Tensor, "na d"], b: Float[Tensor, "nb d"]) -> tuple[Int[Tensor, "na"], Bool[Tensor, "na"]]:
    """cosine_matches(a, b), and for each row of a whether its match also picks it back."""
    sim = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T
    forward = sim.argmax(dim=1)  # (na,)
    backward = sim.argmax(dim=0)  # (nb,)
    return forward, backward[forward] == t.arange(len(a), device=a.device)


if MAIN:
    tests.test_cosine_matches(cosine_matches)
    tests.test_mutual_matches(mutual_matches)

# %%

def correspondence_accuracy(
    feat_warped: Float[Tensor, "cells d"],
    feat_orig: Float[Tensor, "cells d"],
    truth: Int[Tensor, "cells"],
    valid: Bool[Tensor, "cells"],
    n: int = 16,
    tol: int = 1,
    mutual: bool = False,
) -> tuple[Float[Tensor, ""], Float[Tensor, ""]]:
    """(accuracy, coverage) of matching each warped patch to its true partner in the original photo."""
    idx, is_mutual = mutual_matches(feat_warped, feat_orig)
    keep = valid & is_mutual if mutual else valid
    distance = t.maximum((idx // n - truth // n).abs(), (idx % n - truth % n).abs())
    hit = distance <= tol
    accuracy = hit[keep].float().mean() if keep.any() else t.tensor(0.0)
    return accuracy, keep.float().mean()


if MAIN:
    tests.test_correspondence_accuracy(correspondence_accuracy)

# %%

if MAIN:
    N_PHOTOS = 200
    eval_ids = test[:N_PHOTOS]
    
    
    def warp_scores(model, pix: Tensor, warp: dict, mutual: bool = False, pixel_features: bool = False) -> tuple[float, float]:
        """Mean (accuracy, coverage) over the photos in `pix` of matching warped patches to their sources."""
        warped = warp_pair(pix, **warp)
        truth, valid = true_patches(warp_map(warp.get("flip", False), warp.get("crop", 1.0), warp.get("angle", 0.0), 16), 16)
        if pixel_features:
            f_orig, f_warp = utils.pixel_patches(pix), utils.pixel_patches(warped)
        else:
            f_orig, f_warp = all_features(model, pix), all_features(model, warped)
        scores = [correspondence_accuracy(w.reshape(256, -1), o.reshape(256, -1), truth, valid, 16, 1, mutual) for w, o in zip(f_warp, f_orig)]
        return t.stack([s[0] for s in scores]).mean().item(), t.stack([s[1] for s in scores]).mean().item()
    
    
    MODELS = {"DINOv2": dino, "untrained ViT": untrained, "pixels": None}
    pix_eval = pixels[eval_ids]
    acc = {}
    for wname, warp in WARPS.items():
        for mname, model in MODELS.items():
            acc[mname, wname] = warp_scores(model, pix_eval, warp, pixel_features=model is None)
    table = pd.DataFrame({w: {m: acc[m, w][0] for m in MODELS} for w in WARPS})
    
    
    def same_cell_guess(flip: bool = False, crop: float = 1.0, angle: float = 0.0) -> float:
        """The control that uses no features at all: guess that every patch stayed in its own cell."""
        truth, valid = true_patches(warp_map(flip, crop, angle, 16), 16)
        own = t.arange(256)
        near = t.maximum((own // 16 - truth // 16).abs(), (own % 16 - truth % 16).abs()) <= 1
        return ((near & valid).sum() / valid.sum()).item()
    
    
    table.loc["same cell (no features)"] = [same_cell_guess(**w) for w in WARPS.values()]
    print(f"Correspondence accuracy (within one cell) over {N_PHOTOS} test photos:")
    print(table.round(3).to_string())

# %%

if MAIN:
    mutual_table = {}
    for mname, model in MODELS.items():
        for wname, warp in WARPS.items():
            a_, c_ = warp_scores(model, pix_eval, warp, mutual=True, pixel_features=model is None)
            mutual_table[mname, wname] = (a_, c_)
    rows = {m: {**{f"{w} acc": mutual_table[m, w][0] for w in WARPS}, **{f"{w} kept": mutual_table[m, w][1] for w in WARPS}} for m in MODELS}
    print("Mutual matches only: accuracy and the share of patches kept")
    print(pd.DataFrame(rows).T.round(3).to_string())

# %%

if MAIN:
    def object_matches(f_a: Tensor, f_b: Tensor, mask_a: Tensor, mask_b: Tensor, mutual: bool = True) -> tuple[Tensor, Tensor, float]:
        """Match the object patches of photo A into photo B. Returns the matched cells (in A and B) and the share of
        matches that land on the object in B."""
        src = t.where(mask_a)[0]
        idx, is_mutual = mutual_matches(f_a.reshape(256, -1)[src], f_b.reshape(256, -1))
        keep = is_mutual if mutual else t.ones_like(is_mutual)
        return src[keep], idx[keep], mask_b[idx[keep]].float().mean().item() if keep.any() else float("nan")
    
    
    label = max(set(coco.labels), key=lambda c: len(coco.by_label(c)))
    a_id, b_id = [coco.image_ids.index(i) for i in (2006, 84170)]  # two of the test photos' buses
    buses = coco.by_label(label)[:20]
    pair_scores = {}
    for mname, f in feats.items():
        vals = []
        for i in buses:
            for j in buses:
                if i != j:
                    vals.append(object_matches(f[i], f[j], grid_masks[i].view(-1), grid_masks[j].view(-1))[2])
        pair_scores[mname] = np.nanmean(vals)
    print(f"Share of mutual matches from a {label}'s patches that land on another {label}, over all pairs of {len(buses)} test photos:")
    for mname, v in pair_scores.items():
        print(f"  {mname:>14}: {v:.3f}")
    print(f"  {'random patch':>14}: {grid_masks[buses].float().mean():.3f}   (the share of these photos that their {label} covers)")
    src, dst, _ = object_matches(feats["DINOv2"][a_id], feats["DINOv2"][b_id], grid_masks[a_id].view(-1), grid_masks[b_id].view(-1))
    utils.show_matches(coco.images[a_id], coco.images[b_id], src, dst, title=f"DINOv2: mutual matches between two {label} photos")
    print(photo_credits.pointer([coco.image_ids[a_id], coco.image_ids[b_id]]))

# %%

if MAIN:
    query_photo, other_photo = a_id, b_id  # try other photos: any two indices into coco.images
    query_cell = (7, 11)  # (row, column) of the patch to follow, on a 16 x 16 grid: here the windscreen
    sims = F.normalize(feats["DINOv2"][other_photo].reshape(256, -1), dim=-1) @ F.normalize(feats["DINOv2"][query_photo][query_cell], dim=-1)
    utils.show_query(coco.images[query_photo], coco.images[other_photo], query_cell, sims.view(16, 16))
    print(photo_credits.pointer([coco.image_ids[query_photo], coco.image_ids[other_photo]]))

# %%

def norm_outliers(tokens: Float[Tensor, "batch grid grid d"], factor: float = 2.5) -> Bool[Tensor, "batch grid grid"]:
    """True where a patch token's norm exceeds `factor` times its photo's median patch norm."""
    norms = tokens.norm(dim=-1)
    median = norms.flatten(1).median(dim=1).values.view(-1, 1, 1)
    return norms > factor * median


if MAIN:
    tests.test_norm_outliers(norm_outliers)

# %%

if MAIN:
    base_reg = utils.load_dino(utils.DINO_BASE_REG, device)
    raw = {"dinov2-base": all_features(base, pixels, pre_norm=True), "dinov2-base + registers": all_features(base_reg, pixels, pre_norm=True)}
    with t.no_grad():
        registers = t.cat([utils.register_features(base_reg, b.to(device)).float().cpu() for b in pixels.split(50)])
    print({k: tuple(v.shape) for k, v in raw.items()}, "registers:", tuple(registers.shape))
    
    outliers = {name: norm_outliers(tok) for name, tok in raw.items()}
    ratios = {name: utils.norm_ratio(tok) for name, tok in raw.items()}  # each token's norm / its photo's median norm
    for name, out in outliers.items():
        print(f"{name:>24}: the largest token is {ratios[name].max():.1f} x its photo's median; {out.float().mean():.2%} of the tokens are outliers, "
              f"in {out.flatten(1).any(1).float().mean():.0%} of the photos")
    
    norm_ids = utils.show_norms(coco.images, raw, outliers, grid_masks, n_photos=4)
    print(photo_credits.pointer(coco.image_ids[i] for i in norm_ids))

# %%

if MAIN:
    giants = outliers["dinov2-base"]
    places = giants.sum(0)  # (16, 16): in how many photos is this cell a giant?
    popular = places.flatten().sort(descending=True).values
    print(f"{int(giants.sum())} giants in 1,000 photos. The 20 most popular of the 256 cells hold {popular[:20].sum() / popular.sum():.0%} of them.")
    print(f"On the dominant object: {grid_masks[giants].float().mean():.0%} of the giants, but {grid_masks.float().mean():.0%} of all patches.")
    texture = feats["pixels"].view(1000, 16, 16, 3, -1).std(-1).mean(-1)  # how much the pixels inside a patch vary
    print(f"Contrast inside the patch (standard deviation of its pixels), median: {texture[giants].median():.2f} for giants, {texture.median():.2f} for all patches.")
    utils.show_places(places)

# %%

def find_pair(
    ratio: Float[Tensor, "grid grid"],
    patches: Float[Tensor, "grid grid p"],
    clean: Bool[Tensor, "grid grid"],
    factor: float = 2.5,
    ordinary: float = 1.5,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """The photo's largest clean giant and the clean, ordinary neighbour that looks most like it, as (row, col) cells."""
    side = len(ratio)
    giants = t.where(clean & (ratio > factor), ratio, 0.0)
    if giants.max() == 0:
        return None
    row, col = divmod(int(giants.argmax()), side)
    near = [(r, c) for r in range(max(row - 1, 0), min(row + 2, side)) for c in range(max(col - 1, 0), min(col + 2, side))]
    near = [(r, c) for r, c in near if clean[r, c] and ratio[r, c] < ordinary]  # this drops the giant itself too
    if not near:
        return None
    twin = min(near, key=lambda cell: (patches[cell] - patches[row, col]).square().sum().item())
    return (row, col), twin


if MAIN:
    tests.test_find_pair(find_pair)

# %%

if MAIN:
    is_clean = t.from_numpy(coco.clean)
    found = {i: find_pair(ratios["dinov2-base"][i], feats["pixels"][i], is_clean[i]) for i in range(len(pixels))}
    found = {i: pair for i, pair in found.items() if pair is not None}
    photos = t.tensor(list(found))  # the photos that have a pair
    giant_at = t.tensor([pair[0] for pair in found.values()])  # (row, column) of each giant
    twin_at = t.tensor([pair[1] for pair in found.values()])
    
    tok = raw["dinov2-base"]
    x_giant, x_twin = tok[photos, giant_at[:, 0], giant_at[:, 1]], tok[photos, twin_at[:, 0], twin_at[:, 1]]
    train_images = t.zeros(len(pixels), dtype=t.bool)
    train_images[fit] = True
    is_fit = train_images[photos]
    print(f"{len(photos)} photos have a pair: {int(is_fit.sum())} fit photos and {int((~is_fit).sum())} test photos")
    
    look = feats["pixels"]
    apart = lambda a, b: (a - b).square().mean(-1).sqrt().median().item()  # noqa: E731  (typical pixel difference between two patches)
    g_px, t_px = look[photos, giant_at[:, 0], giant_at[:, 1]], look[photos, twin_at[:, 0], twin_at[:, 1]]
    print(f"Typical pixel difference: {apart(g_px, t_px):.2f} between a giant and its twin, {apart(g_px, look[photos, 8, 8]):.2f} between a giant and the middle of its photo")
    print(f"Typical norm: {x_giant.norm(dim=-1).median():.0f} for giants, {x_twin.norm(dim=-1).median():.0f} for twins")

# %%

def ridge_probe(x_train: Tensor, y_train: Tensor, x_test: Tensor, lam: float = 10.0) -> Tensor:
    """Ridge regression with an unpenalised intercept: fit on (x_train, y_train), predict x_test."""
    x, y, xt = x_train.double(), y_train.double(), x_test.double()
    mx, my = x.mean(0), y.mean(0)
    xc = x - mx
    w = t.linalg.solve(xc.T @ xc + lam * t.eye(x.shape[1], dtype=t.float64, device=x.device), xc.T @ (y - my))
    return ((xt - mx) @ w + my).to(x_train.dtype)

# %%

def paired_probe(
    x_a: Float[Tensor, "photos d"], x_b: Float[Tensor, "photos d"], y: Float[Tensor, "photos classes"], is_fit: Bool[Tensor, "photos"], lam: float = 10.0
) -> tuple[Int[Tensor, "test"], Int[Tensor, "test"]]:
    """The class that each kind of token's own probe names, for every test photo."""
    guess_a, guess_b = [ridge_probe(x[is_fit], y[is_fit], x[~is_fit], lam).argmax(1) for x in (x_a, x_b)]
    return guess_a, guess_b


def paired_gap(a: Tensor, b: Tensor, n_draws: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """(gap, low, high): the difference in the mean score, and a 95% bootstrap interval over photos."""
    difference = a.float() - b.float()  # one number per photo; for True/False it is +1, 0 or -1
    draws = t.randint(len(difference), (n_draws, len(difference)), generator=t.Generator().manual_seed(seed))
    low, high = difference[draws].mean(1).quantile(t.tensor([0.025, 0.975])).tolist()
    return difference.mean().item(), low, high


if MAIN:
    tests.test_paired_probe(paired_probe)
    tests.test_paired_gap(paired_gap)

# %%

if MAIN:
    class_onehot = F.one_hot(t.from_numpy(coco.class_ids), len(coco.class_names)).float()
    class_ids = t.from_numpy(coco.class_ids)
    y = class_onehot[photos]
    truth = class_ids[photos][~is_fit]
    
    guess_giant, guess_twin = paired_probe(x_giant, x_twin, y, is_fit)
    hit_giant, hit_twin = guess_giant == truth, guess_twin == truth
    wrong_photo = t.randperm(len(y), generator=t.Generator().manual_seed(0))  # control: every photo gets another photo's class
    hit_shuffled = paired_probe(x_giant, x_twin, y[wrong_photo], is_fit)[0] == y[wrong_photo][~is_fit].argmax(1)
    print(f"Which class does the photo show? {len(truth)} test photos, one giant and one twin in each")
    for name, hit in [("giant", hit_giant), ("its twin", hit_twin), ("giant, shuffled classes", hit_shuffled)]:
        print(f"{name:>26}: right on {hit.float().mean():.3f}")
    print(f"{'most common class':>26}: right on {truth.bincount().max() / len(truth):.3f}")
    print("Gap between giant and twin: {:.3f} (95% interval {:.3f} to {:.3f})".format(*paired_gap(hit_giant, hit_twin)))
    both, only_giant = int((hit_giant & hit_twin).sum()), int((hit_giant & ~hit_twin).sum())
    only_twin, neither = int((~hit_giant & hit_twin).sum()), int((~hit_giant & ~hit_twin).sum())
    print(f"Photo by photo: both right {both}, only the giant {only_giant}, only the twin {only_twin}, neither {neither}")

# %%

if MAIN:
    def bar(hit: Tensor) -> tuple[float, float, float]:
        """An accuracy with its 95% bootstrap interval."""
        return paired_gap(hit, t.zeros_like(hit))
    
    
    test_rows = t.where(~is_fit)[0]
    kinds = [("only the giant is right", hit_giant & ~hit_twin, 3), ("both are right", hit_giant & hit_twin, 1), ("neither is right", ~hit_giant & ~hit_twin, 1)]
    columns = []
    for kind, rows_of_kind, how_many in kinds:
        order = [int(j) for j in t.where(rows_of_kind)[0] if photo_credits.may_show(coco.image_ids[int(photos[test_rows[j]])])][:how_many]
        for j in order:
            row, i = test_rows[j], int(photos[test_rows[j]])
            columns.append(dict(image=coco.images[i], title=f"{kind}\n({int(rows_of_kind.sum())} photos): {coco.labels[i]}", truth=coco.labels[i], id=coco.image_ids[i],
                                giant=tuple(giant_at[row].tolist()), twin=tuple(twin_at[row].tolist()),
                                giant_says=coco.class_names[guess_giant[j]], twin_says=coco.class_names[guess_twin[j]]))
    bars = {"giant": bar(hit_giant), "twin": bar(hit_twin), "giant,\nshuffled classes": bar(hit_shuffled)}
    utils.plot_signature(columns, bars, len(truth))
    print(photo_credits.pointer(c["id"] for c in columns))

# %%

if MAIN:
    same_length = lambda x: 50 * F.normalize(x, dim=-1)  # noqa: E731
    hits_1 = [guess == truth for guess in paired_probe(same_length(x_giant), same_length(x_twin), y, is_fit)]
    print(f"All tokens the same length: giant {hits_1[0].float().mean():.3f}, twin {hits_1[1].float().mean():.3f}, "
          "gap {:.3f} (95% interval {:.3f} to {:.3f})".format(*paired_gap(*hits_1)))

# %%

def many_token_guesses(
    tokens: Float[Tensor, "photos cells d"],
    usable: Bool[Tensor, "photos cells"],
    y: Float[Tensor, "photos classes"],
    x_test: Float[Tensor, "test d"],
    k: int,
    lam: float = 10.0,
    seed: int = 0,
) -> Int[Tensor, "test"]:
    """Fit one probe on up to k random usable tokens per photo, and name a class for each row of x_test."""
    order = t.rand(usable.shape, generator=t.Generator().manual_seed(seed)).masked_fill(~usable.cpu(), -1.0)  # unusable cells come last
    top = order.argsort(dim=1, descending=True)[:, :k].to(usable.device)
    drawn = t.zeros_like(usable).scatter(1, top, True) & usable
    photo = t.where(drawn)[0]
    return ridge_probe(tokens[drawn], y[photo], x_test, lam).argmax(1)


if MAIN:
    tests.test_many_token_guesses(many_token_guesses)

# %%

if MAIN:
    ordinary = (ratios["dinov2-base"] < 1.5) & is_clean
    fit_photos = t.from_numpy(fit)
    fit_tokens, fit_usable = tok[fit_photos].flatten(1, 2).to(device), ordinary[fit_photos].flatten(1).to(device)
    fit_y, twin_test = class_onehot[fit_photos].to(device), x_twin[~is_fit].to(device)
    
    budget_hits = {}
    for k in [1, 3, 10, 30, 100, 256]:
        tries = [many_token_guesses(fit_tokens, fit_usable, fit_y, twin_test, k, lam).cpu() == truth for lam in (10.0, 100.0, 1000.0, 10000.0)]
        budget_hits[k] = max(tries, key=lambda hit: hit.float().mean().item())  # the favour: the best penalty on the test photos
        n_tokens = int(fit_usable.sum(1).clamp(max=k).sum())
        print(f"{k:>4} per photo, {n_tokens:>6,} ordinary tokens: twin right on {budget_hits[k].float().mean():.3f}; "
              "the giant is still ahead by {:.3f} ({:.3f} to {:.3f})".format(*paired_gap(hit_giant, budget_hits[k])))
    utils.plot_budget({int(fit_usable.sum(1).clamp(max=k).sum()): bar(hit) for k, hit in budget_hits.items()}, bar(hit_giant), int(is_fit.sum()), bar(hit_twin))
    del fit_tokens  # 0.5 GB of GPU memory

# %%

if MAIN:
    patch_colour = feats["pixels"].view(len(pixels), 16, 16, 3, -1).mean(-1)  # each patch's mean colour (photos, 16, 16, 3)
    
    
    def colour_r2(x: Tensor, at: Tensor) -> float:
        """R^2 of a probe for the mean colour of the token's own patch, on the test photos; the best of three penalties."""
        colour = patch_colour[photos, at[:, 0], at[:, 1]]
        target = colour[~is_fit]
        spread = (target - target.mean(0)).square().sum()
        return max(1 - ((ridge_probe(x[is_fit], colour[is_fit], x[~is_fit], lam) - target).square().sum() / spread).item() for lam in (100.0, 1000.0, 10000.0))
    
    
    print(f"Own patch's colour, R^2 on test photos: giant {colour_r2(x_giant, giant_at):.2f}, twin {colour_r2(x_twin, twin_at):.2f}")

# %%

if MAIN:
    def object_box(i: int) -> tuple[int, int, int, int]:
        """(top, bottom, left, right) of the dominant object, in the pixels of the 224 x 224 photo."""
        rows, cols = np.nonzero(coco.masks[i])
        return rows.min() // 2, rows.max() // 2 + 1, cols.min() // 2, cols.max() // 2 + 1
    
    
    def paste_object(host: int, guest: int) -> Tensor:
        """The host photo, with the box around its object replaced by the box around the guest photo's object."""
        top, bottom, left, right = object_box(host)
        g_top, g_bottom, g_left, g_right = object_box(guest)
        piece = F.interpolate(pixels[None, guest, :, g_top:g_bottom, g_left:g_right], size=(bottom - top, right - left), mode="bilinear", antialias=True)
        out = pixels[host].clone()
        out[:, top:bottom, left:right] = piece[0]
        return out
    
    
    def touches(i: int, cell: Tensor) -> bool:
        """Does the object's box overlap this 14 x 14 pixel patch?"""
        top, bottom, left, right = object_box(i)
        y0, x0 = (cell * 14).tolist()
        return top < y0 + 14 and bottom > y0 and left < x0 + 14 and right > x0
    
    
    hosts = [int(r) for r in test_rows if not touches(int(photos[r]), giant_at[r]) and not touches(int(photos[r]), twin_at[r])]  # rows of `photos`
    guests = []
    for n in range(len(hosts)):  # the guest is the next host whose object is of another class
        m = next(m % len(hosts) for m in range(n + 1, n + len(hosts)) if class_ids[photos[hosts[m % len(hosts)]]] != class_ids[photos[hosts[n]]])
        guests.append(int(photos[hosts[m]]))
    host_ids = photos[hosts]
    swapped = t.stack([paste_object(int(i), g) for i, g in zip(host_ids, guests)])
    tok_swapped = all_features(base, swapped, pre_norm=True)
    
    
    def reads(x: Tensor, at: Tensor, tokens: Tensor, rows: Tensor) -> Tensor:
        """The class that the probe fitted on x's fit photos names, for the hosts' cells `at` in `tokens`."""
        return ridge_probe(x[is_fit], y[is_fit], tokens[rows, at[hosts, 0], at[hosts, 1]]).argmax(1)
    
    
    old, new, n_hosts = class_ids[host_ids], class_ids[guests], t.arange(len(hosts))
    swap_reads = {}
    print(f"{len(hosts)} test photos.   {'original photo':>34}{'object swapped':>32}")
    for name, x, at in [("giant's cell", x_giant, giant_at), ("twin's cell", x_twin, twin_at)]:
        before, after = reads(x, at, tok, host_ids), reads(x, at, tok_swapped, n_hosts)
        swap_reads[name] = (before, after)
        print(f"{name:>16}: names the old object {(before == old).float().mean():.3f}, the new {(before == new).float().mean():.3f}   |   "
              f"old {(after == old).float().mean():.3f}, new {(after == new).float().mean():.3f}")
    gap_new = paired_gap(swap_reads["giant's cell"][1] == new, swap_reads["twin's cell"][1] == new)
    print("The giant's cell names the new object more often than the twin's, by {:.3f} (95% interval {:.3f} to {:.3f})".format(*gap_new))
    still = utils.norm_ratio(tok_swapped)[n_hosts, giant_at[hosts, 0], giant_at[hosts, 1]] > 2.5
    print(f"The giant is still a giant after the swap in {int(still.sum())} of the {len(hosts)} photos")

# %%

if MAIN:
    showable = {coco.image_ids[i]: n for n, i in enumerate(host_ids.tolist()) if photo_credits.may_show(coco.image_ids[i])}
    print("Photos you can use:", ", ".join(f"{c} ({coco.labels[host_ids[n]]})" for c, n in showable.items()))
    my_host, my_guest = 13348, 201676  # COCO numbers from this list: the photo, and the photo whose object goes into it
    
    h, i_host, i_guest = showable[my_host], coco.image_ids.index(my_host), coco.image_ids.index(my_guest)
    edited = paste_object(i_host, i_guest)
    tok_edited = all_features(base, edited[None], pre_norm=True)
    says = {}
    for name, x, at in [("giant", x_giant, giant_at), ("twin", x_twin, twin_at)]:
        r, c = at[hosts[h]].tolist()
        after = ridge_probe(x[is_fit], y[is_fit], tok_edited[:, r, c]).argmax(1)
        says[name] = ((r, c), coco.class_names[swap_reads[f"{name}'s cell"][0][h]], coco.class_names[after[0]])
        print(f"The {name}'s cell said {says[name][1]!r}, and now says {says[name][2]!r}")
    utils.show_swap(coco.images[i_host], utils.to_picture(edited), says)
    print(photo_credits.pointer([my_host, my_guest]))

# %%

if MAIN:
    at_giant = raw["dinov2-base + registers"][photos, giant_at[:, 0], giant_at[:, 1]]  # the same cell of the same photo, in the registers model
    hits_reg = {}
    for name, x in [("register token", registers[photos, 0]), ("the giant's cell, registers model", at_giant)]:
        hits_reg[name] = paired_probe(x, x_twin, y, is_fit)[0] == truth
    for name, hit in [("giant", hit_giant), ("its twin", hit_twin), *hits_reg.items()]:
        print(f"{name:>36}: names the class on {hit.float().mean():.3f} of the {len(truth)} test photos")

# %%

def prompt_point(mask: np.ndarray) -> tuple[float, float]:
    """The (x, y) pixel of the object that is farthest from its boundary."""
    from scipy.ndimage import distance_transform_edt

    depth = distance_transform_edt(mask)
    y, x = np.unravel_index(depth.argmax(), depth.shape)
    return float(x), float(y)


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Intersection over union of boolean masks (H, W), or of two stacks (n, H, W) one by one."""
    inter = (pred & gt).sum((-2, -1))
    union = (pred | gt).sum((-2, -1))
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def replace_region(emb: Tensor, donor: Tensor, region: Tensor) -> Tensor:
    """A copy of emb with the vectors at the cells of `region` taken from `donor`."""
    return t.where(region[:, None], donor, emb)


if MAIN:
    tests.test_prompt_point(prompt_point)
    tests.test_mask_iou(mask_iou)
    tests.test_replace_region(replace_region)

# %%

if MAIN:
    sam = utils.SAM(device)
    sam_ids = [int(i) for i in test[:200]]
    sam_images = [coco.images[i] for i in sam_ids]
    gt = np.stack([coco.masks[i] for i in sam_ids])
    points = [prompt_point(m) for m in gt]
    emb = sam.embed(sam_images)
    print("SAM image embeddings:", tuple(emb.shape), " one 256-vector per 16 x 16 pixel block of the 1024 x 1024 input")
    
    
    def decode_masks(embeddings: Tensor, which: str | int = "best") -> np.ndarray:
        """Prompt every embedding with its photo's point and return boolean masks at 448 x 448. SAM returns three masks
        per click; `which` is "best" (the one SAM scores highest) or 0, 1, 2."""
        logits, scores = sam.decode(embeddings, points)
        pick = scores.argmax(1) if which == "best" else t.full((len(logits),), which)
        chosen = logits[t.arange(len(logits)), pick]
        return (F.interpolate(chosen[:, None], size=(448, 448), mode="bilinear", align_corners=False)[:, 0] > 0).numpy()
    
    
    clean = decode_masks(emb)
    iou_clean = mask_iou(clean, gt)
    print(f"Point-prompted masks against COCO's, SAM's own best of three: mean IoU {iou_clean.mean():.3f}; "
          f"{(iou_clean > 0.5).mean():.2f} of photos above 0.5, {(iou_clean > 0.8).mean():.2f} above 0.8")
    for k in range(3):
        m = decode_masks(emb, k)
        print(f"  always mask {k}: mean IoU {mask_iou(m, gt).mean():.3f}, mean area {m.mean() / gt.mean():.2f} x the COCO object's")

# %%

if MAIN:
    rng = np.random.default_rng(0)
    labels_ = [coco.labels[i] for i in sam_ids]
    donor_of = []
    for k in range(len(sam_ids)):
        j = (k + 1) % len(sam_ids)
        while labels_[j] == labels_[k]:
            j = (j + 1) % len(sam_ids)
        donor_of.append(j)
    donor = emb[donor_of]
    region_obj = t.from_numpy(np.stack([utils.mask_to_grid(m, 64) for m in gt]))  # (200, 64, 64): the object's cells
    
    
    def same_shape_background(region: np.ndarray) -> np.ndarray | None:
        """The shape of `region`, moved to a random place where it touches no cell of `region` (None if there is no such place)."""
        ys, xs = np.nonzero(region)
        places = [
            (dy, dx)
            for dy in range(-ys.min(), 64 - ys.max())
            for dx in range(-xs.min(), 64 - xs.max())
            if not region[ys + dy, xs + dx].any()
        ]
        if not places:
            return None
        dy, dx = places[rng.integers(len(places))]
        moved = np.zeros_like(region)
        moved[ys + dy, xs + dx] = True
        return moved
    
    
    moved = [same_shape_background(r.numpy()) for r in region_obj]
    has_ctrl = np.array([m is not None for m in moved])
    region_bg = t.from_numpy(np.stack([m if m is not None else np.zeros((64, 64), dtype=bool) for m in moved]))
    print(f"{has_ctrl.sum()} of {len(moved)} photos have room for a background region of the object's exact shape.")
    
    regions = {"object cells": region_obj, "same-shape background": region_bg, "everything but the object": ~region_obj}
    masks_out = {"unedited": clean} | {f"{name} <- another photo": decode_masks(replace_region(emb, donor, r)) for name, r in regions.items()}
    
    
    def sam_scores(rows: np.ndarray) -> pd.DataFrame:
        """Every condition, scored on the same photos."""
        return pd.DataFrame(
            {
                "IoU with COCO mask": {n: mask_iou(m, gt)[rows].mean() for n, m in masks_out.items()},
                "IoU with unedited mask": {n: mask_iou(m, clean)[rows].mean() for n, m in masks_out.items()},
                "mask area / object area": {n: m[rows].sum((1, 2)).mean() / gt[rows].sum((1, 2)).mean() for n, m in masks_out.items()},
            }
        )
    
    
    sam_table = sam_scores(has_ctrl)
    sam_all = sam_scores(np.ones(len(gt), dtype=bool)).drop("same-shape background <- another photo")
    print(f"\nThe {has_ctrl.sum()} photos with all the conditions:\n{sam_table.round(3).to_string()}")
    print(f"\nAll {len(gt)} photos (no same-shape control):\n{sam_all.round(3).to_string()}")
    print(f"\nHow much IoU with COCO's mask each edit costs on the {has_ctrl.sum()} photos (95% interval over photos):")
    score = lambda masks: t.from_numpy(mask_iou(masks, gt)[has_ctrl])  # noqa: E731
    for name, r in regions.items():
        cost = paired_gap(score(clean), score(masks_out[f"{name} <- another photo"]))
        print(f"  {name:>26} ({r[has_ctrl].float().mean():.0%} of the cells): " + "{:.3f} ({:.3f} to {:.3f})".format(*cost))

# %%

if MAIN:
    show = [k for k in range(len(sam_ids)) if has_ctrl[k]][:5]
    utils.show_sam_edits(sam_images, points, gt, masks_out, show)
    print(photo_credits.pointer(coco.image_ids[sam_ids[k]] for k in show))

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # "stays", "moves" or "both"
    "Q4": "",
    "Q5": "",
    "Q6": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
    "Q6": "",
}

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Word

quiz = Quiz(
    {
        "Q1": Interval("c", points=2),
        "Q2": Interval("b", points=3),
        "Q3": Word("stays", points=2, choices=("stays", "moves", "both")),
        "Q4": Interval("c", points=3),
        "Q5": Interval("d", points=4),
        "Q6": Interval("e", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {"Q1": [0.0002, 0.0005, 0.0009, 0.0018], "Q2": [0.6, 0.75, 0.8, 0.9], "Q4": [0.3, 0.5, 0.72, 0.85], "Q5": [0.2, 0.4, 0.6, 0.75], "Q6": [0.6, 0.7, 0.8, 0.85]}
    q = {}
    
    # Q1: a stricter outlier threshold on dinov2-base
    q["Q1"] = norm_outliers(raw["dinov2-base"], factor=4).float().mean().item()
    
    # Q2: DINOv2-small under a 30 degree rotation
    q["Q2"] = warp_scores(dino, pix_eval, dict(angle=30.0))[0]
    
    # Q3: where the giants sit when every photo is mirrored
    places_mirrored = norm_outliers(all_features(base, pixels.flip(-1), pre_norm=True)).sum(0)
    column_9, column_6 = int(places_mirrored[0, 9]), int(places_mirrored[0, 6])
    q3_word = "stays" if column_9 > 2 * column_6 else "moves" if column_6 > 2 * column_9 else "both"
    
    # Q4: one probe on the average of each photo's clean, ordinary tokens
    weights = ordinary[photos].float()[..., None]
    x_background_mean = (tok[photos] * weights).sum((1, 2)) / weights.sum((1, 2))
    hit_mean = paired_probe(x_giant, x_background_mean, y, is_fit)[1] == truth
    q["Q4"] = hit_mean.float().mean().item()
    
    # Q5: SAM with the object's embedding replaced by a blurred copy of itself
    blurred = decode_masks(replace_region(emb, F.avg_pool2d(emb, 5, 1, 2), region_obj))
    q["Q5"] = mask_iou(blurred, gt).mean()
    
    # Q6: PCA fitted on dog photos, applied to cat photos
    dog_photos = [i for i in fit if coco.labels[i] == "dog"]
    cat_photos = coco.by_label("cat", "test")
    dog_pca = fit_pca(feats["DINOv2"][dog_photos].reshape(-1, feats["DINOv2"].shape[-1]), 3)
    q["Q6"] = np.mean([figure_ground_accuracy(project_pca(feats["DINOv2"][i].reshape(-1, feats["DINOv2"].shape[-1]), *dog_pca), grid_masks[i].view(-1)).item() for i in cat_photos])
    
    for name, value in q.items():
        print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
        assert letter(value, EDGES[name]) == quiz.questions[name].key, name
    print(f"Q3: in the mirrored photos, row 0 has {column_9} giants in column 9 and {column_6} in column 6 (originals: {int(places[0, 9])} and {int(places[0, 6])}) -> {q3_word}")
    assert q3_word == quiz.questions["Q3"].key, "Q3"
    print(f"Q1 counts {int(norm_outliers(raw['dinov2-base'], factor=4).sum())} of {raw['dinov2-base'].shape[:3].numel()} tokens; {int(norm_outliers(raw['dinov2-base'], factor=5).sum())} at a factor of 5.")
    print("Q4: the giant is ahead of the averaged background by {:.3f} (95% interval {:.3f} to {:.3f}).".format(*paired_gap(hit_giant, hit_mean)))
    print(f"Q5's masks cover {blurred.sum((1, 2)).mean() / gt.sum((1, 2)).mean():.2f} of the object's area (unedited: {clean.sum((1, 2)).mean() / gt.sum((1, 2)).mean():.2f}).")
    print(f"Q6 uses {len(dog_photos)} dog photos to fit and {len(cat_photos)} cat photos to score.")
    print("The written key matches these runs.")
    if t.cuda.is_available():
        print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 1e9:.1f} GB")
    REFERENCE = {
        "Q1": [("factor 2.5", outliers["dinov2-base"].float().mean().item())],
        "Q2": [("Part 2 warps" if w == "rotate 15°" else "", acc["DINOv2", w][0]) for w in WARPS],
        "Q4": [("twin", hit_twin.float().mean().item()), ("giant", hit_giant.float().mean().item())],
        "Q5": [("unedited", iou_clean.mean()), ("other photo", sam_all.loc["object cells <- another photo", "IoU with COCO mask"])],
        "Q6": [("all photos", fg["DINOv2"])],
    }
    utils.plot_quiz_runs(q, EDGES, REFERENCE, ranking={"column 9": column_9, "column 6": column_6}, ranking_title="Q3: giants in row 0, mirrored photos")

# %%

def synthesise(feature_fn: Callable, target: Tensor, shape: tuple, steps: int = 200, lr: float = 0.05, seed: int = 0) -> tuple[Tensor, list[float]]:
    """Optimise noise until feature_fn(noise) matches target. Returns the pixels and the loss at every step."""
    g = t.Generator().manual_seed(seed)
    x = (0.5 * t.randn(shape, generator=g)).to(target.device).requires_grad_()
    opt = t.optim.Adam([x], lr=lr)
    losses = []
    for _ in range(steps):
        loss = F.mse_loss(feature_fn(x), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return x.detach(), losses


if MAIN:
    tests.test_synthesise(synthesise)

# %%

if MAIN:
    metamer_ids = [int(i) for i in test[:40]]
    originals = pixels[metamer_ids].to(device)
    metamers = {}
    for layer_name, hook_layer in [("final layer", None), ("layer 4", 4)]:
        def feature_fn(x, hook_layer=hook_layer):
            if hook_layer is None:
                return patch_features(dino, x)
            return dino(pixel_values=x, output_hidden_states=True).hidden_states[hook_layer][:, 1:]
    
        with t.no_grad():
            target = feature_fn(originals)
        metamers[layer_name] = t.cat([synthesise(feature_fn, target[i : i + 10], originals[i : i + 10].shape, steps=300, lr=0.05)[0] for i in range(0, 40, 10)])
    metamers["noise"] = 0.5 * t.randn(originals.shape, generator=t.Generator().manual_seed(0)).to(device)
    
    
    @t.no_grad()
    def class_tokens(model, pix: Tensor) -> Tensor:
        return F.normalize(model(pixel_values=pix.to(device)).last_hidden_state[:, 0].float(), dim=-1).cpu()
    
    
    reference = class_tokens(base, originals)  # another model's view of the originals: dinov2-base
    print("Does dinov2-base (not the model we matched) recognise each synthesised photo as its original? (40 photos, chance 0.025)")
    for name, m in metamers.items():
        sims = class_tokens(base, m) @ reference.T
        print(f"  {name:>12}: retrieval accuracy {(sims.argmax(1) == t.arange(40)).float().mean():.3f}, "
              f"mean cosine to its original {sims.diag().mean():.3f} (to other photos: {(sims.sum() - sims.diag().sum()) / (40 * 39):.3f})")
    utils.show_grid(
        [[(x * std_t.to(device) + mean_t.to(device)).clamp(0, 1).permute(1, 2, 0).cpu().numpy() for x in [originals[k], metamers["final layer"][k], metamers["layer 4"][k]]] for k in range(3)],
        ["original", "matches final layer", "matches layer 4"],
    )
    print(photo_credits.pointer(coco.image_ids[i] for i in metamer_ids[:3]))

# %%
