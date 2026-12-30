# %%


import copy
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display
from jaxtyping import Bool, Float, Int
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter14_jepa_world_models"
section = "part1_ijepa_from_scratch"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part1_ijepa_from_scratch.tests as tests
import part1_ijepa_from_scratch.utils as utils
from part1_ijepa_from_scratch.utils import Scenes

pd.set_option("display.width", 200)

MAIN = __name__ == "__main__"

IMAGE_SIZE = 32
PATCH_SIZE = 4
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE  # 8 x 8 patches
N_PATCHES = GRID_SIZE**2
OBJECT_NAMES = ("red square", "blue circle", "green diamond")
POSITION_NAMES = ("top left", "top right", "bottom left", "bottom right")
OBJECT_COLOURS = ((0.95, 0.10, 0.10), (0.10, 0.35, 0.98), (0.10, 0.90, 0.32))
KEY_ROWS = slice(0, PATCH_SIZE)  # the key is the patch in row 0, column 3
KEY_COLS = slice(3 * PATCH_SIZE, 4 * PATCH_SIZE)
ALL_TEMPLATES = tuple((obj, pos) for obj in range(3) for pos in range(4))  # 12 object-and-place combinations
HELD_OUT_TEMPLATES = ((0, 0), (0, 1), (1, 2), (2, 3))  # four we never train on
TRAIN_TEMPLATES = tuple(template for template in ALL_TEMPLATES if template not in HELD_OUT_TEMPLATES)

# %%

def draw_scene(object_id: int, position_id: int, seed: int) -> Float[Tensor, "channel height width"]:
    """One 3 x 32 x 32 scene: noisy background, one object in its place, and the object's colour in the key patch."""
    generator = t.Generator().manual_seed(seed)
    noise = t.rand((3, IMAGE_SIZE, IMAGE_SIZE), generator=generator)
    image = 0.04 + 0.015 * noise
    cx, cy = ((8, 8), (23, 8), (8, 23), (23, 23))[position_id]
    yy, xx = t.meshgrid(t.arange(IMAGE_SIZE), t.arange(IMAGE_SIZE), indexing="ij")
    if object_id == 0:
        region = ((xx - cx).abs() <= 3) & ((yy - cy).abs() <= 3)
    elif object_id == 1:
        region = (xx - cx).square() + (yy - cy).square() <= 9
    else:
        region = (xx - cx).abs() + (yy - cy).abs() <= 3
    colour = t.tensor(OBJECT_COLOURS[object_id])
    image[:, region] = colour[:, None]
    image[:, KEY_ROWS, KEY_COLS] = colour[:, None, None]
    return image.clamp(0, 1)


def build_scene_dataset(templates: tuple[tuple[int, int], ...], examples_per_template: int = 24, seed: int = 0) -> Scenes:
    """Scenes for every (object, position) template in order, `examples_per_template` of each."""
    images, objects, positions = [], [], []
    for index, (object_id, position_id) in enumerate(templates):
        for example in range(examples_per_template):
            images.append(draw_scene(object_id, position_id, seed + 1000 * index + example))
            objects.append(object_id)
            positions.append(position_id)
    return Scenes(t.stack(images), t.tensor(objects), t.tensor(positions))


if MAIN:
    tests.test_build_scene_dataset(build_scene_dataset)

# %%

if MAIN:
    train_scenes = build_scene_dataset(TRAIN_TEMPLATES, 24, seed=0)
    held_out_scenes = build_scene_dataset(HELD_OUT_TEMPLATES, 24, seed=50_000)  # new templates AND new noise
    seen_scenes = build_scene_dataset(TRAIN_TEMPLATES, 24, seed=50_000)  # old templates, new noise
    print(f"{len(train_scenes.images)} training scenes from {len(TRAIN_TEMPLATES)} templates; {len(held_out_scenes.images)} test scenes from the {len(HELD_OUT_TEMPLATES)} held-out templates")
    utils.show_scenes(build_scene_dataset(ALL_TEMPLATES, 1, seed=7), HELD_OUT_TEMPLATES)

# %%

def patchify(images: Float[Tensor, "batch channel height width"], patch_size: int = PATCH_SIZE) -> Float[Tensor, "batch patch dim"]:
    """Cut images into non-overlapping patch_size x patch_size patches, row-major, each flattened to channel * patch_size**2 numbers."""
    batch, channels, height, width = images.shape
    grid_h, grid_w = height // patch_size, width // patch_size
    blocks = images.reshape(batch, channels, grid_h, patch_size, grid_w, patch_size)
    return blocks.permute(0, 2, 4, 1, 3, 5).reshape(batch, grid_h * grid_w, channels * patch_size * patch_size)


if MAIN:
    tests.test_patchify(patchify)

# %%

def sample_block_masks(batch_size: int, block_size: int = 2, generator: t.Generator | None = None) -> Bool[Tensor, "batch patch"]:
    """For each image, hide one square block of patches at a random position. True = hidden."""
    corners = t.randint(0, GRID_SIZE - block_size + 1, (batch_size, 2), generator=generator)
    masks = t.zeros(batch_size, GRID_SIZE, GRID_SIZE, dtype=t.bool)
    for i, (top, left) in enumerate(corners.tolist()):
        masks[i, top : top + block_size, left : left + block_size] = True
    return masks.flatten(1)


def object_target_masks(position_labels: Int[Tensor, " batch"]) -> Bool[Tensor, "batch patch"]:
    """For each image, hide the 2 x 2 block of patches that holds its object. True = hidden."""
    corners = ((1, 1), (1, 5), (5, 1), (5, 5))
    masks = t.zeros(len(position_labels), GRID_SIZE, GRID_SIZE, dtype=t.bool)
    for i, position in enumerate(position_labels.tolist()):
        top, left = corners[position]
        masks[i, top : top + 2, left : left + 2] = True
    return masks.flatten(1)


if MAIN:
    tests.test_sample_block_masks(sample_block_masks)
    tests.test_object_target_masks(object_target_masks)

# %%

def gather_masked_tokens(tokens: Float[Tensor, "batch patch width"], mask: Bool[Tensor, "batch patch"]) -> Float[Tensor, "batch selected width"]:
    """The tokens at the True positions of `mask`, per image, in position order. Every row must select the same number."""
    counts = mask.sum(dim=1)
    if not (counts == counts[0]).all():
        raise ValueError(f"every image must select the same number of tokens, got {counts.tolist()}")
    return tokens[mask].view(tokens.shape[0], int(counts[0]), tokens.shape[-1])


if MAIN:
    tests.test_gather_masked_tokens(gather_masked_tokens)

# %%

def make_transformer(d_model: int, depth: int, n_heads: int) -> nn.TransformerEncoder:
    """`depth` pre-norm transformer layers (GELU MLP of width 4 * d_model, no dropout) over a batch of token sequences."""
    layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class PatchTransformerEncoder(nn.Module):
    """Embed patches, add positions, keep only the visible tokens, mix them with a transformer."""

    def __init__(self, d_model: int = 48, depth: int = 2, n_heads: int = 4) -> None:
        super().__init__()
        self.patch_projection = nn.Linear(3 * PATCH_SIZE**2, d_model)
        self.position = nn.Parameter(t.randn(1, N_PATCHES, d_model) * 0.02)
        self.transformer = make_transformer(d_model, depth, n_heads)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, patches: Float[Tensor, "batch patch dim"], visible_mask: Bool[Tensor, "batch patch"] | None = None) -> Float[Tensor, "batch kept width"]:
        tokens = self.patch_projection(patches) + self.position
        if visible_mask is not None:
            tokens = gather_masked_tokens(tokens, visible_mask)
        return self.norm(self.transformer(tokens))


class LatentPredictor(nn.Module):
    """Put the context latents back at their positions among mask tokens, mix, and read off the target slots."""

    def __init__(self, d_model: int = 48, depth: int = 1, n_heads: int = 4) -> None:
        super().__init__()
        self.mask_token = nn.Parameter(t.zeros(1, 1, d_model))
        self.position = nn.Parameter(t.randn(1, N_PATCHES, d_model) * 0.02)
        self.transformer = make_transformer(d_model, depth, n_heads)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, context: Float[Tensor, "batch kept width"], context_mask: Bool[Tensor, "batch patch"], target_mask: Bool[Tensor, "batch patch"]
    ) -> Float[Tensor, "batch target width"]:
        batch, n_patches = context_mask.shape
        slots = self.mask_token.to(context.dtype).expand(batch, n_patches, -1).clone()
        slots[context_mask] = context.reshape(-1, context.shape[-1])
        slots = self.norm(self.transformer(slots + self.position))
        return gather_masked_tokens(slots, target_mask)


if MAIN:
    tests.test_patch_transformer_encoder(PatchTransformerEncoder)
    tests.test_latent_predictor(LatentPredictor)

# %%

def normalized_prediction_loss(predicted: Float[Tensor, "... width"], target: Float[Tensor, "... width"]) -> Float[Tensor, ""]:
    """Mean squared distance between unit-length predicted and target latents. Gradients flow into both arguments."""
    predicted_unit = F.normalize(predicted, dim=-1)
    target_unit = F.normalize(target, dim=-1)
    return (predicted_unit - target_unit).square().sum(dim=-1).mean()


@t.no_grad()
def update_target_encoder(online: nn.Module, target: nn.Module, ema_decay: float) -> None:
    """target <- decay * target + (1 - decay) * online, parameter by parameter, in place."""
    if not 0.0 <= ema_decay <= 1.0:
        raise ValueError(f"ema_decay must lie in [0, 1], got {ema_decay}")
    for online_parameter, target_parameter in zip(online.parameters(), target.parameters()):
        target_parameter.lerp_(online_parameter, 1.0 - ema_decay)


if MAIN:
    tests.test_normalized_prediction_loss(normalized_prediction_loss)
    tests.test_update_target_encoder(update_target_encoder)

# %%

class IJEPAModel(nn.Module):
    """Online encoder, EMA target encoder and predictor. `joint_target=True` is the control with no EMA and no stop-gradient."""

    def __init__(self, d_model: int = 48, depth: int = 2, predictor_depth: int = 1, n_heads: int = 4, joint_target: bool = False) -> None:
        super().__init__()
        self.joint_target = joint_target
        self.online_encoder = PatchTransformerEncoder(d_model, depth, n_heads)
        if joint_target:
            self.target_encoder = self.online_encoder
        else:
            self.target_encoder = copy.deepcopy(self.online_encoder)
            self.target_encoder.requires_grad_(False)
        self.predictor = LatentPredictor(d_model, predictor_depth, n_heads)

    def forward(
        self, patches: Float[Tensor, "batch patch dim"], context_mask: Bool[Tensor, "batch patch"], target_masks: Bool[Tensor, "batch blocks patch"]
    ) -> tuple[Float[Tensor, "batch blocks target width"], Float[Tensor, "batch blocks target width"]]:
        context = self.online_encoder(patches, context_mask)
        with t.set_grad_enabled(self.joint_target and t.is_grad_enabled()):
            everything = self.target_encoder(patches)
        predicted = t.stack([self.predictor(context, context_mask, target_masks[:, k]) for k in range(target_masks.shape[1])], dim=1)
        target = t.stack([gather_masked_tokens(everything, target_masks[:, k]) for k in range(target_masks.shape[1])], dim=1)
        return predicted, target

    @t.no_grad()
    def representations(self, patches: Float[Tensor, "batch patch dim"]) -> Float[Tensor, "batch width"]:
        """The features we read out later: the target encoder's patch latents, averaged over patches."""
        return self.target_encoder(patches).mean(dim=1)


if MAIN:
    tests.test_ijepa_model(IJEPAModel)

# %%

@dataclass
class Collapse:
    feature_std: float
    effective_rank: float
    mean_cosine: float


def collapse_diagnostics(features: Float[Tensor, "n width"]) -> Collapse:
    """Spread, effective rank and mean pairwise cosine of centred features."""
    centred = features.float() - features.float().mean(dim=0, keepdim=True)
    feature_std = centred.std(dim=0, unbiased=False).mean().item()
    spectrum = t.linalg.svdvals(centred.double()).square()
    probabilities = spectrum / spectrum.sum().clamp_min(1e-30)
    effective_rank = (-(probabilities * probabilities.clamp_min(1e-30).log()).sum()).exp().item()
    unit = F.normalize(features.float(), dim=-1)
    similarities = unit @ unit.T
    off_diagonal = similarities[~t.eye(len(features), dtype=t.bool, device=features.device)]
    return Collapse(feature_std, effective_rank, off_diagonal.mean().item())


if MAIN:
    tests.test_collapse_diagnostics(collapse_diagnostics)

# %%

def train_one_epoch(
    model: "IJEPAModel",
    optimizer: t.optim.Optimizer,
    patches: Float[Tensor, "n patch dim"],
    make_masks: Callable[[Tensor], tuple[Tensor, Tensor]],
    batch_size: int,
    ema_decay: float,
    generator: t.Generator,
    autocast: bool = False,
) -> float:
    """One epoch of I-JEPA training. Returns the mean latent loss."""
    model.train()
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    losses = []
    for indices in t.randperm(len(patches), generator=generator).split(batch_size):
        batch = patches[indices.to(patches.device)]
        context_mask, target_masks = make_masks(indices)
        with t.autocast(patches.device.type, dtype=t.bfloat16, enabled=autocast):
            predicted, target = model(batch, context_mask.to(patches.device), target_masks.to(patches.device))
        loss = normalized_prediction_loss(predicted.float(), target.float())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        update_target_encoder(model.online_encoder, model.target_encoder, ema_decay)
        losses.append(loss.detach())
    return t.stack(losses).mean().item()


if MAIN:
    tests.test_train_one_epoch(train_one_epoch, IJEPAModel, patchify)

# %%

def train_toy(
    scenes: Scenes, *, seed: int = 0, epochs: int = 30, batch_size: int = 48, lr: float = 2e-3, ema_decay: float = 0.995, joint_target: bool = False
) -> tuple["IJEPAModel", dict[str, list[float]]]:
    """Train a toy I-JEPA on the object-located masks. Returns the model and its per-epoch loss, feature spread and effective rank."""
    t.manual_seed(seed)
    model = IJEPAModel(joint_target=joint_target).to(device)
    optimizer = t.optim.AdamW([*model.online_encoder.parameters(), *model.predictor.parameters()], lr=lr, weight_decay=1e-4)
    patches = patchify(scenes.images).to(device)
    generator = t.Generator().manual_seed(seed + 1)

    def make_masks(indices: Tensor) -> tuple[Tensor, Tensor]:
        target = object_target_masks(scenes.positions[indices])
        return ~target, target[:, None]

    trace: dict[str, list[float]] = {"loss": [], "feature_std": [], "effective_rank": []}
    for _ in range(epochs):
        trace["loss"].append(train_one_epoch(model, optimizer, patches, make_masks, batch_size, ema_decay, generator))
        sample = t.randperm(len(patches), generator=generator)[:96].to(device)
        diagnostics = collapse_diagnostics(model.representations(patches[sample]))
        trace["feature_std"].append(diagnostics.feature_std)
        trace["effective_rank"].append(diagnostics.effective_rank)
    return model, trace

# %%

if MAIN:
    toy_model, toy_trace = train_toy(train_scenes, joint_target=False)
    joint_model, joint_trace = train_toy(train_scenes, joint_target=True)
    for name, trace in (("EMA + stop-gradient", toy_trace), ("joint target (control)", joint_trace)):
        print(f"{name:<24} loss {trace['loss'][0]:.3f} -> {trace['loss'][-1]:.4f}   feature spread {trace['feature_std'][-1]:.4f}   effective rank {trace['effective_rank'][-1]:.2f}")
    utils.plot_toy_training(toy_trace, joint_trace)

# %%

def swap_keys(images: Float[Tensor, "batch channel height width"], new_objects: Int[Tensor, " batch"]) -> Float[Tensor, "batch channel height width"]:
    """Copies of the images with the key patch painted in the colour of `new_objects[i]`. Nothing else changes."""
    swapped = images.clone()
    colours = t.tensor(OBJECT_COLOURS, device=images.device)[new_objects]
    swapped[:, :, KEY_ROWS, KEY_COLS] = colours[:, :, None, None]
    return swapped


def erase_keys(images: Float[Tensor, "batch channel height width"]) -> Float[Tensor, "batch channel height width"]:
    """Copies of the images with the key patch replaced by the mean of the top-left background patch. Nothing else changes."""
    erased = images.clone()
    erased[:, :, KEY_ROWS, KEY_COLS] = images[:, :, :PATCH_SIZE, :PATCH_SIZE].mean(dim=(1, 2, 3), keepdim=True)
    return erased


if MAIN:
    tests.test_swap_and_erase_keys(swap_keys, erase_keys)

# %%

@dataclass
class Prediction:
    loss: float  # latent loss against the true target, correct context
    swapped_loss: float
    erased_loss: float
    zero_loss: float
    accuracy: float  # accuracy at naming the hidden object's class from the predicted latent
    swapped_original: float  # after the key swap: how often the prediction still names the ORIGINAL object
    swapped_alternate: float  # after the key swap: how often it names the object of the NEW key
    erased_accuracy: float


@t.no_grad()
def evaluate_prediction(model: "IJEPAModel", centroid_scenes: Scenes, scenes: Scenes, key_shift: int = 1) -> Prediction:
    """Score `model` on `scenes`, with class centroids from `centroid_scenes`. `key_shift` is how many objects along the swapped key is."""
    model.eval()

    def run(images: Tensor, positions: Tensor, zero_context: bool = False) -> tuple[Tensor, Tensor]:
        patches = patchify(images.to(device))
        target_mask = object_target_masks(positions).to(device)
        context = model.online_encoder(patches, ~target_mask)
        if zero_context:
            context = t.zeros_like(context)
        predicted = model.predictor(context, ~target_mask, target_mask)
        return predicted, gather_masked_tokens(model.target_encoder(patches), target_mask)

    _, centroid_targets = run(centroid_scenes.images, centroid_scenes.positions)
    pooled = centroid_targets.mean(dim=1)
    centroids = F.normalize(t.stack([pooled[centroid_scenes.objects.to(device) == obj].mean(dim=0) for obj in range(3)]), dim=-1)

    def names(latents: Tensor) -> Tensor:
        return (F.normalize(latents.mean(dim=1), dim=-1) @ centroids.T).argmax(dim=-1)

    labels = scenes.objects.to(device)
    alternate = (scenes.objects + key_shift) % 3
    predicted, target = run(scenes.images, scenes.positions)
    swapped, _ = run(swap_keys(scenes.images, alternate), scenes.positions)
    erased, _ = run(erase_keys(scenes.images), scenes.positions)
    zeros, _ = run(scenes.images, scenes.positions, zero_context=True)
    accuracy = lambda latents, truth: (names(latents) == truth).float().mean().item()
    loss = lambda latents: normalized_prediction_loss(latents, target).item()
    return Prediction(loss(predicted), loss(swapped), loss(erased), loss(zeros), accuracy(predicted, labels), accuracy(swapped, labels), accuracy(swapped, alternate.to(device)), accuracy(erased, labels))

# %%

if MAIN:
    untrained_model = IJEPAModel().to(device)
    rows = {}
    for name, model in (("trained I-JEPA", toy_model), ("joint target (control)", joint_model), ("untrained (control)", untrained_model)):
        for split, scenes in (("held-out templates", held_out_scenes), ("seen templates", seen_scenes)):
            rows[(name, split)] = evaluate_prediction(model, train_scenes, scenes, key_shift=1)
    table = pd.DataFrame(
        {
            "names hidden object": {k: v.accuracy for k, v in rows.items()},
            "after key swap: still the original": {k: v.swapped_original for k, v in rows.items()},
            "after key swap: the key's object": {k: v.swapped_alternate for k, v in rows.items()},
            "key erased": {k: v.erased_accuracy for k, v in rows.items()},
            "loss, correct": {k: v.loss for k, v in rows.items()},
            "loss, key swapped": {k: v.swapped_loss for k, v in rows.items()},
            "loss, key erased": {k: v.erased_loss for k, v in rows.items()},
            "loss, zero context": {k: v.zero_loss for k, v in rows.items()},
        }
    )
    display(table.round(3))
    utils.plot_key_interventions(rows)

# %%

if MAIN:
    PLAY_SEED = 17
    KEY_SHIFT = 1  # try 2
    
    play_train = build_scene_dataset(TRAIN_TEMPLATES, 24, seed=PLAY_SEED)
    play_test = build_scene_dataset(HELD_OUT_TEMPLATES, 24, seed=PLAY_SEED + 50_000)
    play_model, _ = train_toy(play_train, seed=PLAY_SEED)
    play = evaluate_prediction(play_model, play_train, play_test, key_shift=KEY_SHIFT)
    print(f"correct context: names the hidden object {play.accuracy:.3f}, latent loss {play.loss:.4f}")
    print(f"key shifted by {KEY_SHIFT}: still the original {play.swapped_original:.3f}, the key's object {play.swapped_alternate:.3f}, latent loss {play.swapped_loss:.4f}")
    print(f"key erased: names the hidden object {play.erased_accuracy:.3f}, latent loss {play.erased_loss:.4f}")

# %%

def sample_block_shape(scale: tuple[float, float], aspect: tuple[float, float], generator: t.Generator) -> tuple[int, int]:
    """(height, width) in patches of a block covering a random fraction `scale` of the grid, with a random aspect ratio (height / width)."""
    area = t.empty(()).uniform_(*scale, generator=generator).item() * N_PATCHES
    ratio = t.empty(()).uniform_(*aspect, generator=generator).item()
    height = min(GRID_SIZE, max(1, round((area * ratio) ** 0.5)))
    width = min(GRID_SIZE, max(1, round((area / ratio) ** 0.5)))
    return height, width


def rectangle(height: int, width: int, tops: Int[Tensor, " batch"], lefts: Int[Tensor, " batch"]) -> Int[Tensor, "batch cells"]:
    """Patch indices (row * 8 + column) of a height x width rectangle with the given top-left corners, one row per image."""
    rows = (tops[:, None] + t.arange(height))[:, :, None]
    columns = (lefts[:, None] + t.arange(width))[:, None, :]
    return (rows * GRID_SIZE + columns).reshape(len(tops), height * width)


def multiblock_masks(
    batch_size: int,
    generator: t.Generator,
    n_targets: int = 4,
    target_scale: tuple[float, float] = (0.15, 0.2),
    context_scale: tuple[float, float] = (0.85, 1.0),
) -> tuple[Bool[Tensor, "batch patch"], Bool[Tensor, "batch blocks patch"]]:
    """I-JEPA's masks: a context mask and `n_targets` target masks per image. The context never contains a target patch."""
    height, width = sample_block_shape(target_scale, (0.75, 1.5), generator)
    targets = t.zeros(batch_size, n_targets, N_PATCHES, dtype=t.bool)
    for k in range(n_targets):
        tops = t.randint(0, GRID_SIZE - height + 1, (batch_size,), generator=generator)
        lefts = t.randint(0, GRID_SIZE - width + 1, (batch_size,), generator=generator)
        targets[:, k].scatter_(1, rectangle(height, width, tops, lefts), True)
    height, width = sample_block_shape(context_scale, (1.0, 1.0), generator)
    tops = t.randint(0, GRID_SIZE - height + 1, (batch_size,), generator=generator)
    lefts = t.randint(0, GRID_SIZE - width + 1, (batch_size,), generator=generator)
    context = t.zeros(batch_size, N_PATCHES, dtype=t.bool)
    context.scatter_(1, rectangle(height, width, tops, lefts), True)
    context &= ~targets.any(dim=1)
    keep = int(context.sum(dim=1).min())
    scores = t.rand(batch_size, N_PATCHES, generator=generator) + context.float()  # context patches score above 1
    chosen = scores.topk(keep, dim=1).indices
    kept = t.zeros_like(context)
    kept.scatter_(1, chosen, True)
    return kept, targets


if MAIN:
    tests.test_multiblock_masks(multiblock_masks)

# %%

if MAIN:
    cifar_train_images, cifar_train_labels, cifar_test_images, cifar_test_labels = utils.load_cifar10()
    print(f"CIFAR-10: {len(cifar_train_images)} training and {len(cifar_test_images)} test pictures, {utils.CIFAR10_CLASSES}")
    utils.show_multiblock_masks(cifar_train_images[:6], multiblock_masks(6, t.Generator().manual_seed(3)))

# %%

def linear_probe(
    train_features: Float[Tensor, "n_train width"],
    train_labels: Int[Tensor, " n_train"],
    test_features: Float[Tensor, "n_test width"],
    test_labels: Int[Tensor, " n_test"],
    ridge: float = 1e-3,
) -> float:
    """Test accuracy of a closed-form ridge-regression probe fitted on the training features only."""
    mean, std = train_features.mean(dim=0), train_features.std(dim=0) + 1e-6
    ones = lambda x: t.ones(len(x), 1, device=x.device)
    train = t.cat([(train_features - mean) / std, ones(train_features)], dim=1).double()
    test = t.cat([(test_features - mean) / std, ones(test_features)], dim=1).double()
    targets = F.one_hot(train_labels, int(train_labels.max()) + 1).double()
    penalty = ridge * len(train) * t.eye(train.shape[1], device=train.device, dtype=t.double)
    penalty[-1, -1] = 0.0  # the bias is not penalised
    weights = t.linalg.solve(train.T @ train + penalty, train.T @ targets)
    return (test @ weights).argmax(dim=1).eq(test_labels).float().mean().item()


if MAIN:
    tests.test_linear_probe(linear_probe)

# %%

@t.no_grad()
def extract_features(model: "IJEPAModel", patches: Tensor, batch_size: int = 1000) -> Tensor:
    """The model's `representations` for every picture, in batches, as float32."""
    model.eval()
    with t.autocast(patches.device.type, dtype=t.bfloat16, enabled=patches.device.type == "cuda"):
        features = t.cat([model.representations(chunk) for chunk in patches.split(batch_size)])
    return features.float()


def train_ijepa(
    cifar: utils.CifarPatches,
    *,
    epochs: int,
    ema_decay: float = 0.996,
    n_targets: int = 4,
    target_scale: tuple[float, float] = (0.15, 0.2),
    predictor_depth: int = 2,
    joint_target: bool = False,
    seed: int = 0,
    batch_size: int = 256,
    lr: float = 1e-3,
    show_progress: bool = True,
) -> tuple["IJEPAModel", list[dict[str, float]]]:
    """Train a CIFAR-10 I-JEPA. Returns the model and, for every epoch, the loss, probe accuracy, feature spread and effective rank."""
    t.manual_seed(seed)
    generator = t.Generator().manual_seed(seed)
    model = IJEPAModel(d_model=128, depth=6, predictor_depth=predictor_depth, joint_target=joint_target).to(device)
    optimizer = t.optim.AdamW([*model.online_encoder.parameters(), *model.predictor.parameters()], lr=lr, weight_decay=0.05, fused=device.type == "cuda")
    make_masks = lambda indices: multiblock_masks(len(indices), generator, n_targets, target_scale)
    history = []
    for epoch in tqdm(range(epochs), disable=not show_progress, desc="I-JEPA epochs"):
        scale = min(1.0, (epoch + 1) / 2) * 0.5 * (1 + math.cos(math.pi * epoch / epochs))  # warm-up, then cosine decay
        for group in optimizer.param_groups:
            group["lr"] = lr * scale
        loss = train_one_epoch(model, optimizer, cifar.train, make_masks, batch_size, ema_decay, generator, autocast=device.type == "cuda")
        test_features = extract_features(model, cifar.test)
        diagnostics = collapse_diagnostics(test_features)
        probe = linear_probe(extract_features(model, cifar.probe_train), cifar.probe_train_labels, test_features, cifar.test_labels)
        history.append({"epoch": epoch + 1, "loss": loss, "probe": probe, "feature_std": diagnostics.feature_std, "effective_rank": diagnostics.effective_rank})
    return model, history

# %%

if MAIN:
    cifar = utils.CifarPatches.from_arrays(cifar_train_images, cifar_train_labels, cifar_test_images, cifar_test_labels, patchify, device)
    
    t.manual_seed(0)
    random_model = IJEPAModel(d_model=128, depth=6, predictor_depth=2).to(device)
    random_features = collapse_diagnostics(extract_features(random_model, cifar.test))
    random_probe = linear_probe(extract_features(random_model, cifar.probe_train), cifar.probe_train_labels, extract_features(random_model, cifar.test), cifar.test_labels)
    # The pixel probe gets its best ridge strength, so the baseline is not a straw man. The strength is picked on a dev split
    # of the probe's own training pictures (fit on the first 8,000, score on the last 2,000): the test pictures stay unseen until the end.
    pixels_train, pixels_test = cifar.probe_train.flatten(1), cifar.test.flatten(1)
    dev_accuracy = {
        ridge: linear_probe(pixels_train[:8_000], cifar.probe_train_labels[:8_000], pixels_train[8_000:], cifar.probe_train_labels[8_000:], ridge=ridge)
        for ridge in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
    }
    pixel_ridge = max(dev_accuracy, key=dev_accuracy.get)
    pixel_probe = linear_probe(pixels_train, cifar.probe_train_labels, pixels_test, cifar.test_labels, ridge=pixel_ridge)
    print(f"random encoder, same shape: probe accuracy {random_probe:.3f}   feature spread {random_features.feature_std:.3f}   effective rank {random_features.effective_rank:.1f}")
    print(f"raw pixels:                 probe accuracy {pixel_probe:.3f}   (chance 0.100; ridge {pixel_ridge:g}, the best of six on the dev split)")

# %%

if MAIN:
    EPOCHS = 20
    ijepa_model, ijepa_history = train_ijepa(cifar, epochs=EPOCHS)
    display(pd.DataFrame(ijepa_history).set_index("epoch").iloc[[0, 1, 2, 4, 9, EPOCHS - 1]].round(3))

# %%

if MAIN:
    joint_model_cifar, joint_history = train_ijepa(cifar, epochs=EPOCHS, joint_target=True)
    display(pd.DataFrame(joint_history).set_index("epoch").iloc[[0, 1, 2, 4, 9, EPOCHS - 1]].round(3))
    utils.plot_signature(ijepa_history, joint_history, random_probe, pixel_probe, random_features.feature_std, random_features.effective_rank)

# %%

if MAIN:
    TARGET_SCALE = (0.05, 0.08)  # try (0.25, 0.3) too: four blocks that big leave almost no context
    for scale in ((0.15, 0.2), TARGET_SCALE):
        _, short_history = train_ijepa(cifar, epochs=10, target_scale=scale, show_progress=False)
        print(f"target blocks cover {scale[0]:.0%}-{scale[1]:.0%} of the picture: probe {short_history[-1]['probe']:.3f}, loss {short_history[-1]['loss']:.3f}")

# %%

if MAIN:
    my_answers = {
        "Q1a": "",  # "original", "key" or "neither"
        "Q1b": "",  # "a" to "e"
        "Q2": "",  # "a" to "e"
        "Q3": "",  # "a" to "e"
        "Q4": "",  # "a" to "e"
        "Q5": "",  # e.g. "A < B = C"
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
    from quiz import Interval, Quiz, Ranking, Word
    
    quiz = Quiz(
        {
            "Q1a": Word("key", points=1, choices=("original", "key", "neither")),
            "Q1b": Interval("e", points=2),
            "Q2": Interval("c", points=5),
            "Q3": Interval("a", points=5),
            "Q4": Interval("d", points=5),
            "Q5": Ranking("A = B = C"),
        }
    )
    quiz.score(my_answers)

# %%

if MAIN:
    shortcut_train = build_scene_dataset(((0, 0), (1, 1), (2, 2), (0, 3)), 24, seed=0)  # every place always shows the same object
    shortcut_model, _ = train_toy(shortcut_train, seed=0)
    on_training_templates = evaluate_prediction(shortcut_model, shortcut_train, shortcut_train, key_shift=1)
    print(f"training templates, correct context: names the hidden object {on_training_templates.accuracy:.3f}")
    print(f"training templates, key swapped:     still the original {on_training_templates.swapped_original:.3f}, the key's object {on_training_templates.swapped_alternate:.3f}")  # does it follow the key or the place?

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        """Which of five intervals a-e the value falls in, for four ascending edges. A value that isn't a number falls in e."""
        return "e" if not np.isfinite(value) else "abcde"[sum(value >= edge for edge in edges)]
    
    
    # Q1 and Q3 are toy runs, so they are cheap
    q1 = evaluate_prediction(toy_model, train_scenes, held_out_scenes, key_shift=2)
    print(f"Q1: after the swap (shift 2): names the original {q1.swapped_original:.3f}, the key's object {q1.swapped_alternate:.3f}")
    shortcut_templates = ((0, 0), (1, 1), (2, 2), (0, 3))  # every place always shows the same object
    shortcut_train = build_scene_dataset(shortcut_templates, 24, seed=0)
    new_templates = build_scene_dataset(tuple(tm for tm in ALL_TEMPLATES if tm not in shortcut_templates), 24, seed=50_000)
    q3_accuracy = []
    for seed in range(3):
        shortcut_model, _ = train_toy(shortcut_train, seed=seed)
        q3_accuracy.append(evaluate_prediction(shortcut_model, shortcut_train, new_templates).accuracy)
        print(f"Q3 seed {seed}: names the hidden object on the eight other templates {q3_accuracy[-1]:.3f}")
    
    # Q2, Q4 and Q5 are CIFAR-10 runs: "your run" is the call you made in Part 4 (seed 0), plus seed 1
    key_runs: dict[str, list[list[dict[str, float]]]] = {"your run (depth 2)": [ijepa_history, train_ijepa(cifar, epochs=EPOCHS, seed=1, show_progress=False)[1]]}
    quiz_configs = {"EMA 0.9": dict(ema_decay=0.9), "one target block": dict(n_targets=1), "predictor depth 1": dict(predictor_depth=1), "predictor depth 4": dict(predictor_depth=4)}
    for name, kwargs in quiz_configs.items():
        key_runs[name] = [train_ijepa(cifar, epochs=EPOCHS, seed=seed, show_progress=False, **kwargs)[1] for seed in (0, 1)]
    final = lambda name, key: [history[-1][key] for history in key_runs[name]]
    for name in key_runs:
        print(f"{name:<20} probe {np.round(final(name, 'probe'), 3)}   effective rank {np.round(final(name, 'effective_rank'), 1)}   feature spread {np.round(final(name, 'feature_std'), 3)}")
    
    q2_rank = float(np.mean(final("EMA 0.9", "effective_rank")))
    q4_probe = float(np.mean(final("one target block", "probe")))
    q5_means = {"A": float(np.mean(final("predictor depth 1", "probe"))), "B": float(np.mean(final("your run (depth 2)", "probe"))), "C": float(np.mean(final("predictor depth 4", "probe")))}
    print(f"Q2: effective rank with EMA 0.9: {q2_rank:.1f}")
    print(f"Q4: probe accuracy with one target block: {q4_probe:.3f}")
    print("Q5: mean probe accuracy " + ", ".join(f"{k} {v:.3f}" for k, v in q5_means.items()))
    utils.plot_quiz_runs(
        {"your run\n(0.996)": final("your run (depth 2)", "effective_rank"), "EMA 0.9": final("EMA 0.9", "effective_rank")},
        {"Part 3: 8 of 12\ntemplates": [held_out_accuracy for held_out_accuracy in [evaluate_prediction(toy_model, train_scenes, held_out_scenes).accuracy]], "Q3: 4 templates,\nplace = object": q3_accuracy},
        {
            "your run\n(depth 2)": final("your run (depth 2)", "probe"),
            "one target\nblock": final("one target block", "probe"),
            "predictor\ndepth 1": final("predictor depth 1", "probe"),
            "predictor\ndepth 4": final("predictor depth 4", "probe"),
        },
        random_probe,
    )
    
    # the written key must still be what these runs produce
    assert quiz.questions["Q1a"].key == ("key" if q1.swapped_alternate > 0.8 else "original" if q1.swapped_original > 0.8 else "neither"), "Q1a key has drifted"
    assert letter(q1.swapped_alternate, [0.05, 0.20, 0.50, 0.80]) == quiz.questions["Q1b"].key, "Q1b key has drifted"
    assert letter(q2_rank, [8, 14, 28, 50]) == quiz.questions["Q2"].key, "Q2 key has drifted"
    assert letter(float(np.mean(q3_accuracy)), [0.10, 0.35, 0.65, 0.90]) == quiz.questions["Q3"].key, "Q3 key has drifted"
    assert letter(q4_probe, [0.30, 0.40, 0.46, 0.51]) == quiz.questions["Q4"].key, "Q4 key has drifted"
    q5_order = Ranking.from_values(q5_means, eps=0.02)
    assert q5_order.grade(quiz.questions["Q5"].key_text)[0] == q5_order.out_of, "Q5 key has drifted"
    print("The written key matches these runs.")

# %%
