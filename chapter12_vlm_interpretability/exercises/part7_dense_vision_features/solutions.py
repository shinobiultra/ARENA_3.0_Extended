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
    
    
    fg = {name: mean_figure_ground(proj[name], test_masks) for name in feats}
    print("Figure-ground balanced accuracy of the first three PCA components (chance 0.5):")
    for name, value in fg.items():
        print(f"  {name:>14}: {value:.3f}")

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
    pair_scores = {}
    for mname, f in feats.items():
        vals = []
        ids = coco.by_label(label)
        for i in ids[:20]:
            for j in ids[:20]:
                if i != j:
                    vals.append(object_matches(f[i], f[j], grid_masks[i].view(-1), grid_masks[j].view(-1))[2])
        pair_scores[mname] = np.nanmean(vals)
    print(f"Share of mutual matches from a {label}'s patches that land on another {label} (object covers about "
          f"{grid_masks.view(len(coco.images), -1).float().mean():.2f} of a photo):")
    for mname, v in pair_scores.items():
        print(f"  {mname:>14}: {v:.3f}")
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
    base = utils.load_dino(utils.DINO_BASE, device)
    base_reg = utils.load_dino(utils.DINO_BASE_REG, device)
    raw = {"dinov2-base": all_features(base, pixels, pre_norm=True), "dinov2-base + registers": all_features(base_reg, pixels, pre_norm=True)}
    with t.no_grad():
        registers = t.cat([utils.register_features(base_reg, b.to(device)).float().cpu() for b in pixels.split(50)])
    print({k: tuple(v.shape) for k, v in raw.items()}, "registers:", tuple(registers.shape))
    
    outliers = {name: norm_outliers(tok) for name, tok in raw.items()}
    for name, tok in raw.items():
        norms = tok.norm(dim=-1)
        ratio = norms / norms.flatten(1).median(1).values.view(-1, 1, 1)
        out = outliers[name]
        inside = grid_masks[out].float().mean().item() if out.any() else float("nan")
        top = (out[:, :3].sum() / out.sum()).item() if out.any() else float("nan")
        print(f"{name:>24}: median norm {norms.median():6.1f}, largest {norms.max():6.1f}, outlier share {out.float().mean():.4f} "
              f"({out.flatten(1).any(1).float().mean():.2f} of photos have one), {inside:.2f} of outliers inside the object "
              f"(objects cover {grid_masks.float().mean():.2f}), {top:.2f} in the top 3 rows of 16")

# %%

if MAIN:
    norm_ids = utils.show_norms(coco.images, raw, outliers, grid_masks, n_photos=4)
    print(photo_credits.pointer(coco.image_ids[i] for i in norm_ids))

# %%

def ridge_probe(x_train: Tensor, y_train: Tensor, x_test: Tensor, lam: float = 10.0) -> Tensor:
    """Ridge regression with an unpenalised intercept: fit on (x_train, y_train), predict x_test."""
    x, y, xt = x_train.double(), y_train.double(), x_test.double()
    mx, my = x.mean(0), y.mean(0)
    xc = x - mx
    w = t.linalg.solve(xc.T @ xc + lam * t.eye(x.shape[1], dtype=t.float64), xc.T @ (y - my))
    return ((xt - mx) @ w + my).to(x_train.dtype)


def group_probe(
    x: Tensor, y: Tensor, image_of: Tensor, train_images: Tensor, n: int, kind: str = "class", lam: float = 10.0, seed: int = 0
) -> Tensor:
    """Accuracy ("class") or R^2 ("colour") of a ridge probe from one group of tokens to its targets, on unseen photos."""
    g = t.Generator().manual_seed(seed)
    is_train = train_images[image_of]
    tr, te = t.where(is_train)[0], t.where(~is_train)[0]
    tr = tr[t.randperm(len(tr), generator=g)[:n]]
    te = te[t.randperm(len(te), generator=g)[:n]]
    pred = ridge_probe(x[tr], y[tr], x[te], lam)
    if kind == "class":
        return (pred.argmax(1) == y[te].argmax(1)).float().mean()
    sse = ((pred - y[te]) ** 2).sum()
    sst = ((y[te] - y[te].mean(0)) ** 2).sum()
    return 1 - sse / sst


if MAIN:
    tests.test_ridge_probe(ridge_probe)
    tests.test_group_probe(group_probe)

# %%

if MAIN:
    class_onehot = F.one_hot(t.from_numpy(coco.class_ids), len(coco.class_names)).float()
    patch_colour = utils.pixel_patches(pixels).view(len(pixels), 16, 16, 3, -1).mean(-1)  # each patch's mean colour (b, 16, 16, 3)
    train_images = t.zeros(len(pixels), dtype=t.bool)
    train_images[fit] = True
    photo_of = t.arange(len(pixels)).view(-1, 1, 1).expand(-1, 16, 16)
    
    tok = raw["dinov2-base"]
    out_mask = outliers["dinov2-base"]
    n_probe = min(int(out_mask[train_images].sum()), int(out_mask[~train_images].sum()), 1000)
    groups = {
        "outlier tokens": (tok[out_mask], photo_of[out_mask], patch_colour[out_mask]),
        "normal tokens": (tok[~out_mask], photo_of[~out_mask], patch_colour[~out_mask]),
        "register tokens": (registers.reshape(-1, registers.shape[-1]), t.arange(len(pixels)).repeat_interleave(registers.shape[1]), None),
    }
    results = {}
    for gname, (x_g, img_g, col_g) in groups.items():
        glob = [group_probe(x_g, class_onehot[img_g], img_g, train_images, n_probe, "class", seed=s).item() for s in range(3)]
        loc = [group_probe(x_g, col_g, img_g, train_images, n_probe, "colour", lam=1000.0, seed=s).item() for s in range(3)] if col_g is not None else None
        results[gname] = (glob, loc)
    x_o, img_o, _ = groups["outlier tokens"]
    shuffled = class_onehot[t.randperm(len(pixels), generator=t.Generator().manual_seed(0))]  # photo classes dealt to the wrong photos
    control = [group_probe(x_o, shuffled[img_o], img_o, train_images, n_probe, "class", seed=s).item() for s in range(3)]
    print(f"Probes on {n_probe} training and {n_probe} test tokens per group; mean and range over 3 draws")
    print(f"{'':>26}{'photo class (accuracy)':>26}{'own patch colour (R^2)':>26}")
    for gname, (glob, loc) in results.items():
        loc_s = f"{np.mean(loc):.3f} ({min(loc):.3f}-{max(loc):.3f})" if loc else "n/a (no patch)"
        print(f"{gname:>26}{np.mean(glob):>12.3f} ({min(glob):.3f}-{max(glob):.3f}){loc_s:>26}")
    print(f"{'outliers, shuffled labels':>26}{np.mean(control):>12.3f} ({min(control):.3f}-{max(control):.3f})")
    print(f"(chance for the photo class: {1 / len(coco.class_names):.3f}; the most common class is {np.bincount(coco.class_ids).max() / len(coco.class_ids):.3f})")

# %%

if MAIN:
    sig_ids = utils.pick_signature_photos(outliers["dinov2-base"], test, grid_masks, k=2)
    utils.plot_signature(
        coco.images, sig_ids, proj, table, raw, outliers, WARPS, test,
    )
    print(photo_credits.pointer(coco.image_ids[i] for i in sig_ids))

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
    
    
    def shifted_background(region: np.ndarray, tries: int = 400) -> np.ndarray | None:
        """The same shape as `region`, moved somewhere it touches no object cell (None if it fits nowhere)."""
        for _ in range(tries):
            dy, dx = rng.integers(-63, 64, 2)
            moved = np.zeros_like(region)
            ys, xs = np.nonzero(region)
            ys, xs = ys + dy, xs + dx
            ok = (ys >= 0) & (ys < 64) & (xs >= 0) & (xs < 64)
            if ok.all() and not region[ys, xs].any():
                moved[ys, xs] = True
                return moved
        return None
    
    
    moved = [shifted_background(r.numpy()) for r in region_obj]
    has_ctrl = np.array([m is not None for m in moved])
    region_bg = t.from_numpy(np.stack([m if m is not None else np.zeros((64, 64), dtype=bool) for m in moved]))
    print(f"{has_ctrl.sum()} of {len(moved)} photos have a background region of the object's exact shape; scoring those.")
    
    conds = {
        "unedited": emb,
        "object cells <- another photo": replace_region(emb, donor, region_obj),
        "same-shape background <- another photo": replace_region(emb, donor, region_bg),
    }
    masks_out = {name: decode_masks(e) for name, e in conds.items()}
    sam_table = pd.DataFrame(
        {
            "IoU with COCO mask": {n: mask_iou(m, gt)[has_ctrl].mean() for n, m in masks_out.items()},
            "IoU with unedited mask": {n: mask_iou(m, clean)[has_ctrl].mean() for n, m in masks_out.items()},
            "mask area / object area": {n: m[has_ctrl].sum((1, 2)).mean() / gt[has_ctrl].sum((1, 2)).mean() for n, m in masks_out.items()},
        }
    )
    print(sam_table.round(3).to_string())

# %%

if MAIN:
    show = [k for k in range(len(sam_ids)) if has_ctrl[k]][:5]
    utils.show_sam_edits(sam_images, points, gt, masks_out, show)
    print(photo_credits.pointer(coco.image_ids[sam_ids[k]] for k in show))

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
        "Q1": Interval("c", points=2),
        "Q2": Interval("b", points=3),
        "Q3": Ranking("B = C < A"),
        "Q4": Interval("d", points=4),
        "Q5": Interval("e", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {"Q1": [0.0002, 0.0005, 0.0009, 0.0018], "Q2": [0.6, 0.75, 0.8, 0.9], "Q4": [0.2, 0.4, 0.6, 0.75], "Q5": [0.6, 0.7, 0.8, 0.85]}
    EPS_Q3 = 0.1
    q = {}
    
    # Q1: a stricter outlier threshold on dinov2-base
    q["Q1"] = norm_outliers(raw["dinov2-base"], factor=4).float().mean().item()
    
    # Q2: DINOv2-small under a 30 degree rotation
    q["Q2"] = warp_scores(dino, pix_eval, dict(angle=30.0))[0]
    
    # Q3: the photo-class probe, on three groups of tokens (the same number of tokens as in Part 3)
    reg_tokens = raw["dinov2-base + registers"]
    q3_runs = {
        "A": results["outlier tokens"][0],
        "B": results["normal tokens"][0],
        "C": [group_probe(reg_tokens.reshape(-1, reg_tokens.shape[-1]), class_onehot[photo_of.reshape(-1)], photo_of.reshape(-1), train_images, n_probe, "class", seed=s_).item() for s_ in range(3)],
    }
    q3 = {k: float(np.mean(v)) for k, v in q3_runs.items()}
    
    # Q4: SAM with the object's embedding replaced by a blurred copy of itself
    blurred = decode_masks(replace_region(emb, F.avg_pool2d(emb, 5, 1, 2), region_obj))
    q["Q4"] = mask_iou(blurred, gt).mean()
    
    # Q5: PCA fitted on dog photos, applied to cat photos
    dog_photos = [i for i in fit if coco.labels[i] == "dog"]
    cat_photos = coco.by_label("cat", "test")
    dog_pca = fit_pca(feats["DINOv2"][dog_photos].reshape(-1, feats["DINOv2"].shape[-1]), 3)
    q["Q5"] = np.mean([figure_ground_accuracy(project_pca(feats["DINOv2"][i].reshape(-1, feats["DINOv2"].shape[-1]), *dog_pca), grid_masks[i].view(-1)).item() for i in cat_photos])
    
    for name, value in q.items():
        print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
        assert letter(value, EDGES[name]) == quiz.questions[name].key, name
    print("Q3 accuracy over 3 draws: " + ", ".join(f"{k}: {v:.3f} ({min(q3_runs[k]):.3f}-{max(q3_runs[k]):.3f})" for k, v in q3.items()))
    assert Ranking.from_values(q3, eps=EPS_Q3)._order == quiz.questions["Q3"]._order, "Q3"
    print(f"Q1 counts {int(norm_outliers(raw['dinov2-base'], factor=4).sum())} of {raw['dinov2-base'].shape[:3].numel()} tokens; Q4's masks cover "
          f"{blurred.sum((1, 2)).mean() / gt.sum((1, 2)).mean():.2f} of the object's area (unedited: {clean.sum((1, 2)).mean() / gt.sum((1, 2)).mean():.2f}).")
    print(f"Q5 uses {len(dog_photos)} dog photos to fit and {len(cat_photos)} cat photos to score.")
    print("The written key matches these runs.")
    if t.cuda.is_available():
        print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 1e9:.1f} GB")
    REFERENCE = {
        "Q1": [("factor 2.5", outliers["dinov2-base"].float().mean().item())],
        "Q2": [("Part 2 warps" if w == "rotate 15°" else "", acc["DINOv2", w][0]) for w in WARPS],
        "Q4": [("unedited", iou_clean.mean()), ("other photo", sam_table.iloc[1, 0])],
        "Q5": [("all photos", fg["DINOv2"])],
    }
    utils.plot_quiz_runs(q, EDGES, REFERENCE, ranking=q3)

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
        metamers[layer_name] = t.cat([synthesise(feature_fn, target[i : i + 20], originals[i : i + 20].shape, steps=300, lr=0.05)[0] for i in range(0, 40, 20)])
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
