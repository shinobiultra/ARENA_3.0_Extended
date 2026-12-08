"""Tests for 14.1 I-JEPA from Scratch.

Every test takes the learner's function (or class) and checks it against an independent oracle: a loop written out by
hand, a small worked example, or a mathematical identity. They run on a CPU in seconds and never download anything.
"""

from __future__ import annotations

import math
from typing import Callable

import torch as t
import torch.nn as nn
import torch.nn.functional as F

IMAGE_SIZE = 32
PATCH_SIZE = 4
GRID_SIZE = 8
N_PATCHES = 64
OBJECT_COLOURS = ((0.95, 0.10, 0.10), (0.10, 0.35, 0.98), (0.10, 0.90, 0.32))
KEY_ROWS = slice(0, PATCH_SIZE)
KEY_COLS = slice(3 * PATCH_SIZE, 4 * PATCH_SIZE)
TARGET_STARTS = ((1, 1), (1, 5), (5, 1), (5, 5))  # (row, column) of the 2x2 target block for each position


def _block_mask(position: int) -> t.Tensor:
    mask = t.zeros(GRID_SIZE, GRID_SIZE, dtype=t.bool)
    row, col = TARGET_STARTS[position]
    mask[row : row + 2, col : col + 2] = True
    return mask.flatten()


# ---------------------------------------------------------------------------------------------------------------------
# Part 1: the image world
# ---------------------------------------------------------------------------------------------------------------------


def test_build_scene_dataset(build_scene_dataset: Callable):
    templates = ((0, 0), (1, 3), (2, 1))
    scenes = build_scene_dataset(templates, 5, seed=3)
    assert scenes.images.shape == (15, 3, IMAGE_SIZE, IMAGE_SIZE), f"Expected images of shape (15, 3, 32, 32), got {tuple(scenes.images.shape)}"
    assert scenes.images.min() >= 0 and scenes.images.max() <= 1, "Pixel values must lie in [0, 1]"
    pairs = list(zip(scenes.objects.tolist(), scenes.positions.tolist()))
    assert pairs == [t for t in templates for _ in range(5)], "Scenes must come template by template, five of each, in the order of `templates`"
    # Deterministic in the seed, and the seed changes the background
    again = build_scene_dataset(templates, 5, seed=3)
    assert t.equal(scenes.images, again.images), "The same seed must give the same scenes"
    other = build_scene_dataset(templates, 5, seed=4)
    assert not t.equal(scenes.images, other.images), "A different seed must change the background noise"
    assert not t.equal(scenes.images[0], scenes.images[1]), "Scenes of the same template should differ in their background noise"
    # The leak check: a class-coloured pixel may only sit inside the 2x2 target block or the key patch
    for i, (obj, pos) in enumerate(pairs):
        colour = t.tensor(OBJECT_COLOURS[obj])[:, None, None]
        coloured = ((scenes.images[i] - colour).abs().amax(0) < 0.05)
        block = _block_mask(pos).view(GRID_SIZE, GRID_SIZE).repeat_interleave(PATCH_SIZE, 0).repeat_interleave(PATCH_SIZE, 1)
        key = t.zeros(IMAGE_SIZE, IMAGE_SIZE, dtype=t.bool)
        key[KEY_ROWS, KEY_COLS] = True
        assert not (coloured & ~block & ~key).any(), (
            f"Scene {i} (object {obj}, position {pos}) has object-coloured pixels outside the target block and the key: "
            "the object must fit inside its 2x2 block of patches"
        )
        assert coloured[key].all(), f"Scene {i}: the key patch (row 0, column 3) must be filled with the object's colour"
        assert (coloured & block).sum() >= 20, f"Scene {i}: the object should be drawn inside its target block"
        other_colours = [c for c in range(3) if c != obj]
        for c in other_colours:
            near = ((scenes.images[i] - t.tensor(OBJECT_COLOURS[c])[:, None, None]).abs().amax(0) < 0.05)
            assert not near.any(), f"Scene {i} contains pixels of another object's colour"
    # The three objects are different shapes
    shapes = {}
    for i, (obj, pos) in enumerate(pairs):
        colour = t.tensor(OBJECT_COLOURS[obj])[:, None, None]
        shapes[obj] = ((scenes.images[i] - colour).abs().amax(0) < 0.05).sum().item() - PATCH_SIZE**2
    assert len(set(shapes.values())) == 3, f"The square, circle and diamond should have different areas, got {shapes}"
    print("All tests in `test_build_scene_dataset` passed!")


def test_patchify(patchify: Callable):
    images = t.arange(2 * 3 * 8 * 8, dtype=t.float32).view(2, 3, 8, 8)
    out = patchify(images, 4)
    assert out.shape == (2, 4, 48), f"Expected (batch, patches, 3 * 4 * 4) = (2, 4, 48), got {tuple(out.shape)}"
    expected = t.zeros(2, 4, 48)
    for b in range(2):
        for row in range(2):
            for col in range(2):
                block = images[b, :, 4 * row : 4 * row + 4, 4 * col : 4 * col + 4]  # (3, 4, 4)
                expected[b, 2 * row + col] = block.reshape(-1)
    assert t.equal(out, expected), (
        "Patch j must be the block at row j // grid, column j % grid (row-major), flattened as (channel, row, column)"
    )
    full = t.randn(3, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert patchify(full).shape == (3, N_PATCHES, 48), "Default patch size is 4, so a 32x32 image gives 64 patches of 48 numbers"
    assert t.equal(patchify(full)[1, 9], full[1, :, 4:8, 4:8].reshape(-1)), "Patch 9 of a 32x32 image is the block at patch row 1, column 1"
    print("All tests in `test_patchify` passed!")


def test_sample_block_masks(sample_block_masks: Callable):
    gen = t.Generator().manual_seed(0)
    masks = sample_block_masks(200, 2, generator=gen)
    assert masks.shape == (200, N_PATCHES) and masks.dtype == t.bool, f"Expected a bool mask of shape (200, 64), got {masks.dtype} {tuple(masks.shape)}"
    assert (masks.sum(1) == 4).all(), "Every mask must hide exactly block_size ** 2 = 4 patches"
    grid = masks.view(200, GRID_SIZE, GRID_SIZE)
    for i in range(200):
        rows = grid[i].any(1).nonzero().flatten()
        cols = grid[i].any(0).nonzero().flatten()
        assert len(rows) == 2 and len(cols) == 2 and rows[1] - rows[0] == 1 and cols[1] - cols[0] == 1, (
            f"Mask {i} is not one 2x2 square block: rows {rows.tolist()}, columns {cols.tolist()}"
        )
    tops = grid.any(2).float().argmax(1)
    lefts = grid.any(1).float().argmax(1)
    assert set(tops.tolist()) == set(range(GRID_SIZE - 1)) and set(lefts.tolist()) == set(range(GRID_SIZE - 1)), (
        "Over 200 draws every top-left corner from 0 to 6 should appear (and no corner from 7, which would fall off the grid)"
    )
    assert len({tuple(m.nonzero().flatten().tolist()) for m in masks}) > 20, "Each image needs its own block, not one block for the whole batch"
    again = sample_block_masks(200, 2, generator=t.Generator().manual_seed(0))
    assert t.equal(masks, again), "The same generator state must give the same masks"
    big = sample_block_masks(50, 3, generator=t.Generator().manual_seed(1))
    assert (big.sum(1) == 9).all(), "block_size=3 should hide 9 patches"
    print("All tests in `test_sample_block_masks` passed!")


def test_object_target_masks(object_target_masks: Callable):
    positions = t.tensor([0, 1, 2, 3, 3, 0])
    masks = object_target_masks(positions)
    assert masks.shape == (6, N_PATCHES) and masks.dtype == t.bool, f"Expected a bool mask of shape (6, 64), got {masks.dtype} {tuple(masks.shape)}"
    for i, p in enumerate(positions.tolist()):
        assert t.equal(masks[i], _block_mask(p)), (
            f"Position {p} ({['top left', 'top right', 'bottom left', 'bottom right'][p]}) should hide the 2x2 patch block "
            f"starting at row {TARGET_STARTS[p][0]}, column {TARGET_STARTS[p][1]}"
        )
    assert not masks[:, 3].any(), "Patch 3 (row 0, column 3) holds the key and must always stay visible"
    print("All tests in `test_object_target_masks` passed!")


def test_gather_masked_tokens(gather_masked_tokens: Callable):
    tokens = t.arange(2 * 5 * 3, dtype=t.float32).view(2, 5, 3)
    mask = t.tensor([[True, False, True, False, False], [False, True, False, False, True]])
    out = gather_masked_tokens(tokens, mask)
    assert out.shape == (2, 2, 3), f"Expected (batch, selected, width) = (2, 2, 3), got {tuple(out.shape)}"
    assert t.equal(out[0], tokens[0, [0, 2]]) and t.equal(out[1], tokens[1, [1, 4]]), (
        "Row b must hold the tokens of row b at the masked positions, in position order"
    )
    ragged = t.tensor([[True, True, False, False, False], [True, False, False, False, False]])
    try:
        gather_masked_tokens(tokens, ragged)
    except (ValueError, AssertionError, RuntimeError):
        pass
    else:
        raise AssertionError("Rows that select different numbers of tokens cannot be stacked: raise an error instead of returning a ragged or mixed-up result")
    assert t.equal(tokens.flatten(), t.arange(30, dtype=t.float32)), "Do not modify the input tokens"
    print("All tests in `test_gather_masked_tokens` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: latent prediction
# ---------------------------------------------------------------------------------------------------------------------


class _Mix(nn.Module):
    """A deterministic stand-in for a transformer: output slot j is input slot (j + 1) mod N."""

    def forward(self, x):
        return x.roll(-1, dims=1)


def test_patch_transformer_encoder(PatchTransformerEncoder: Callable):
    t.manual_seed(0)
    enc = PatchTransformerEncoder(d_model=16, depth=2, n_heads=4)
    patches = t.randn(3, N_PATCHES, 48)
    out = enc(patches)
    assert out.shape == (3, N_PATCHES, 16), f"With no mask the encoder should return every patch: expected (3, 64, 16), got {tuple(out.shape)}"
    visible = t.zeros(3, N_PATCHES, dtype=t.bool)
    visible[:, :40] = True
    visible[1] = t.roll(visible[1], 7)
    out = enc(patches, visible)
    assert out.shape == (3, 40, 16), f"Expected (3, 40, 16) for 40 visible patches, got {tuple(out.shape)}"
    # Replace the transformer and the final norm by identities: the output is then exactly projection(patches) + position, gathered
    enc.transformer = nn.Identity()
    enc.norm = nn.Identity()
    expected = (enc.patch_projection(patches) + enc.position)
    out = enc(patches, visible)
    for b in range(3):
        assert t.allclose(out[b], expected[b][visible[b]], atol=1e-5), (
            "The position embedding must be added BEFORE the visible patches are gathered, so a patch keeps the position it had in the full image, "
            "and the visible tokens must stay in row-major order"
        )
    # Visible patches only: hidden patches must not influence the output (they are never read)
    changed = patches.clone()
    changed[~visible] += 100.0
    assert t.allclose(enc(changed, visible), out, atol=1e-5), "Hidden patches must not be able to influence the online encoder"
    # The transformer must be applied to the gathered tokens
    t.manual_seed(1)
    enc2 = PatchTransformerEncoder(d_model=16, depth=1, n_heads=4)
    enc2.transformer = _Mix()
    enc2.norm = nn.Identity()
    tokens = enc2.patch_projection(patches) + enc2.position
    out = enc2(patches, visible)
    assert t.allclose(out[0], tokens[0][visible[0]].roll(-1, dims=0), atol=1e-5), "Run the transformer on the visible tokens only, then apply the norm"
    print("All tests in `test_patch_transformer_encoder` passed!")


def test_latent_predictor(LatentPredictor: Callable):
    t.manual_seed(0)
    pred = LatentPredictor(d_model=16, depth=1, n_heads=4)
    context_mask = t.zeros(2, N_PATCHES, dtype=t.bool)
    target_mask = t.zeros(2, N_PATCHES, dtype=t.bool)
    context_mask[:, 4:30] = True
    target_mask[0, 31:35] = True
    target_mask[1, 40:44] = True
    context = t.randn(2, 26, 16)
    out = pred(context, context_mask, target_mask)
    assert out.shape == (2, 4, 16), f"Expected (batch, target patches, width) = (2, 4, 16), got {tuple(out.shape)}"
    # With the transformer and norm replaced by identities, a target slot holds exactly mask_token + position
    pred.transformer = nn.Identity()
    pred.norm = nn.Identity()
    out = pred(context, context_mask, target_mask)
    for b, rows in enumerate([range(31, 35), range(40, 44)]):
        for k, j in enumerate(rows):
            assert t.allclose(out[b, k], pred.mask_token[0, 0] + pred.position[0, j], atol=1e-5), (
                "A target slot must hold the learned mask token plus the position embedding of that patch"
            )
    # The context goes back into its own positions: a shift-by-one stand-in transformer reveals what sits in each slot
    pred.transformer = _Mix()
    target_next = t.zeros(2, N_PATCHES, dtype=t.bool)
    target_next[:, 10:12] = True  # slots 10 and 11 read slots 11 and 12, which are context slots
    out = pred(context, context_mask, target_next)
    for b in range(2):
        for k, slot in enumerate((11, 12)):
            expected = context[b, slot - 4] + pred.position[0, slot]
            assert t.allclose(out[b, k], expected, atol=1e-5), (
                "Context latent i must be written into the slot of the i-th visible patch (scatter by position), and the position embedding added to every slot"
            )
    print("All tests in `test_latent_predictor` passed!")


def test_normalized_prediction_loss(normalized_prediction_loss: Callable):
    a = t.tensor([[3.0, 0.0], [0.0, 2.0]])
    b = t.tensor([[0.0, 5.0], [0.0, 7.0]])
    # unit vectors: a0 = (1, 0), b0 = (0, 1): squared distance 2. a1 = (0, 1), b1 = (0, 1): 0. Mean 1.
    loss = normalized_prediction_loss(a, b)
    assert loss.ndim == 0, "The loss must be a scalar"
    assert abs(loss.item() - 1.0) < 1e-5, f"Normalise both sides to unit length, then take the mean squared distance: expected 1.0, got {loss.item():.4f}"
    x = t.randn(4, 3, 8)
    assert abs(normalized_prediction_loss(5 * x, 0.1 * x[:, [1, 2, 0]]).item() - normalized_prediction_loss(x, x[:, [1, 2, 0]]).item()) < 1e-5, (
        "The loss must not depend on the lengths of the vectors"
    )
    assert normalized_prediction_loss(x, x.clone()).item() < 1e-10, "Identical vectors give zero loss"
    cos = F.cosine_similarity(x, x.flip(-1), dim=-1).mean()
    assert abs(normalized_prediction_loss(x, x.flip(-1)).item() - (2 - 2 * cos).item()) < 1e-5, "For unit vectors, squared distance = 2 - 2 cosine"
    predicted = t.randn(2, 4, requires_grad=True)
    target = t.randn(2, 4, requires_grad=True)
    normalized_prediction_loss(predicted, target).backward()
    assert predicted.grad is not None and predicted.grad.abs().sum() > 0, "Gradients must reach the prediction"
    assert target.grad is not None and target.grad.abs().sum() > 0, (
        "Gradients must also reach the target when the target has a gradient path: don't detach inside the loss. The model decides who is shielded, in the next exercise"
    )
    print("All tests in `test_normalized_prediction_loss` passed!")


def test_update_target_encoder(update_target_encoder: Callable):
    online = nn.Linear(3, 2)
    target = nn.Linear(3, 2)
    online_before = [p.detach().clone() for p in online.parameters()]
    target_before = [p.detach().clone() for p in target.parameters()]
    update_target_encoder(online, target, 0.9)
    for po, pt, ob, tb in zip(online.parameters(), target.parameters(), online_before, target_before):
        assert t.allclose(pt, 0.9 * tb + 0.1 * ob, atol=1e-6), "target <- decay * target + (1 - decay) * online"
        assert t.equal(po, ob), "The online encoder must not change"
        assert not pt.requires_grad or pt.grad is None, "The update must not build a graph"
    update_target_encoder(online, target, 1.0)
    update_target_encoder(online, target, 0.0)
    for po, pt in zip(online.parameters(), target.parameters()):
        assert t.allclose(po, pt), "With decay 0 the target is a copy of the online encoder"
    target2 = nn.Linear(3, 2)
    expected = [p.detach().clone() for p in target2.parameters()]
    update_target_encoder(online, target2, 1.0)
    assert all(t.equal(a, b) for a, b in zip(expected, target2.parameters())), "With decay 1 the target does not move"
    for bad in (-0.1, 1.5):
        try:
            update_target_encoder(online, target, bad)
        except ValueError:
            continue
        raise AssertionError("A decay outside [0, 1] should raise a ValueError")
    print("All tests in `test_update_target_encoder` passed!")


def test_ijepa_model(IJEPAModel: Callable):
    t.manual_seed(0)
    model = IJEPAModel(d_model=16, depth=1, predictor_depth=1, n_heads=4)
    patches = t.randn(4, N_PATCHES, 48)
    target_masks = t.zeros(4, 2, N_PATCHES, dtype=t.bool)
    target_masks[:, 0, 10:13] = True
    target_masks[:, 1, 30:33] = True
    context_mask = ~target_masks.any(1)
    predicted, target = model(patches, context_mask, target_masks)
    assert predicted.shape == (4, 2, 3, 16) and target.shape == (4, 2, 3, 16), (
        f"Expected (batch, blocks, patches per block, width) = (4, 2, 3, 16), got {tuple(predicted.shape)} and {tuple(target.shape)}"
    )
    # The target encoder is a separate copy of the online encoder, starting from the same weights
    for po, pt in zip(model.online_encoder.parameters(), model.target_encoder.parameters()):
        assert t.equal(po, pt) and po.data_ptr() != pt.data_ptr(), "The target encoder starts as a separate copy of the online encoder"
        assert not pt.requires_grad, "The target encoder takes no gradients"
    # Gradient boundary: the loss reaches the online encoder and the predictor, never the target encoder
    (predicted - target).square().sum().backward()
    assert target.requires_grad is False, "The target must come out of the model without a gradient path"
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.predictor.parameters() if p.requires_grad), "The predictor should receive gradients"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.online_encoder.parameters()), "The online encoder should receive gradients"
    assert all(p.grad is None for p in model.target_encoder.parameters()), "No gradient may reach the target encoder"
    # The target is the target encoder's output on the FULL image, gathered at the target positions
    with t.no_grad():
        full = model.target_encoder(patches)
    for b in range(4):
        assert t.allclose(target[b, 0], full[b, 10:13], atol=1e-5) and t.allclose(target[b, 1], full[b, 30:33], atol=1e-5), (
            "The target of a block is the target encoder's output for the full image, gathered at that block's patches"
        )
    # The online branch sees only the context: changing a hidden patch changes the target but not the prediction
    changed = patches.clone()
    changed[:, 10:13] += 50.0
    changed[:, 30:33] += 50.0
    predicted2, target2 = model(changed, context_mask, target_masks)
    assert t.allclose(predicted, predicted2, atol=1e-5), "The prediction may only depend on the visible patches"
    assert not t.allclose(target, target2, atol=1e-3), "The target encoder must see the hidden patches"
    with t.no_grad():
        for p in model.online_encoder.parameters():
            p.add_(0.1 * t.randn_like(p))  # the online encoder moves away from the target encoder
        full = model.target_encoder(patches)
    reps = model.representations(patches)
    assert reps.shape == (4, 16), f"`representations` should return one vector per image, got {tuple(reps.shape)}"
    assert t.allclose(reps, full.mean(1), atol=1e-5), "`representations` is the target encoder's output averaged over patches"
    # The matched control: one encoder serves as both branches, with no stop-gradient
    joint = IJEPAModel(d_model=16, depth=1, predictor_depth=1, n_heads=4, joint_target=True)
    assert joint.target_encoder is joint.online_encoder, "With joint_target=True the two branches are the same module"
    predicted, target = joint(patches, context_mask, target_masks)
    target.square().sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in joint.online_encoder.parameters()), (
        "With joint_target=True the target keeps its gradient path (there is no stop-gradient)"
    )
    print("All tests in `test_ijepa_model` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 3: falsifying easy explanations
# ---------------------------------------------------------------------------------------------------------------------


def test_collapse_diagnostics(collapse_diagnostics: Callable):
    constant = t.ones(50, 6) * 3.0
    d = collapse_diagnostics(constant + 1e-9 * t.randn(50, 6))
    assert d.feature_std < 1e-6, f"A constant representation has no spread: feature_std should be ~0, got {d.feature_std}"
    t.manual_seed(0)
    spread = t.randn(500, 6)
    d = collapse_diagnostics(spread)
    assert abs(d.feature_std - 1.0) < 0.1, f"Unit Gaussian features have per-dimension std ~1, got {d.feature_std:.3f}"
    assert 5.5 < d.effective_rank <= 6.0 + 1e-4, f"Six equally used directions should give an effective rank near 6, got {d.effective_rank:.2f}"
    one_direction = t.randn(500, 1) * t.tensor([[1.0, 2.0, -1.0, 0.5, 0.0, 3.0]])
    d = collapse_diagnostics(one_direction)
    assert abs(d.effective_rank - 1.0) < 1e-3, f"Features that vary along a single line have effective rank 1, got {d.effective_rank:.3f}"
    assert abs(d.mean_cosine) < 0.1, "Zero-mean features that vary along a line point equally often forwards and backwards: mean cosine ~0"
    pointing_one_way = collapse_diagnostics(t.ones(50, 6) * t.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]) + 0.01 * t.randn(50, 6))
    assert pointing_one_way.mean_cosine > 0.99, "Feature vectors that all point the same way should have a mean cosine near 1"
    # Centring matters for the rank and the spread: a large common offset must not hide the rank, and must not count as spread
    shifted = collapse_diagnostics(spread + 100.0)
    assert abs(shifted.effective_rank - collapse_diagnostics(spread).effective_rank) < 1e-3, "Centre the features before measuring: a constant offset is not variation"
    assert abs(shifted.feature_std - collapse_diagnostics(spread).feature_std) < 1e-3, "feature_std is the spread across examples, per dimension, averaged"
    # Scale does not change the rank but does change the spread
    small = collapse_diagnostics(spread * 1e-3)
    assert abs(small.effective_rank - collapse_diagnostics(spread).effective_rank) < 1e-3, "Effective rank ignores the overall scale"
    assert small.feature_std < 2e-3, "feature_std does not ignore the scale"
    # An independent computation of the effective rank: the eigenvalues of the covariance are the squared singular values (up to a constant)
    anisotropic = t.randn(300, 5) * t.tensor([3.0, 1.0, 1.0, 0.5, 0.2]) + t.randn(1, 5) * 7
    eigenvalues = t.linalg.eigvalsh(t.cov(anisotropic.T.double()))
    p = eigenvalues / eigenvalues.sum()
    reference = (-(p * p.log()).sum()).exp().item()
    assert abs(collapse_diagnostics(anisotropic).effective_rank - reference) < 1e-3, (
        f"Effective rank is exp(entropy) of the *squared* singular values, normalised: expected {reference:.3f}, got {collapse_diagnostics(anisotropic).effective_rank:.3f}"
    )
    scaled_pair = t.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [0.0, 1.0]] * 10)
    assert -1 - 1e-6 <= collapse_diagnostics(scaled_pair).mean_cosine <= 1 + 1e-6, "A mean cosine is between -1 and 1: normalise the vectors first"
    a = t.randn(100, 4)
    unequal = a * t.tensor([10.0, 1.0, 1.0, 1.0])
    assert collapse_diagnostics(unequal).effective_rank < collapse_diagnostics(a).effective_rank - 0.5, "One dominant direction lowers the effective rank"
    print("All tests in `test_collapse_diagnostics` passed!")


def test_train_one_epoch(train_one_epoch: Callable, IJEPAModel: Callable, patchify: Callable):
    t.manual_seed(0)
    model = IJEPAModel(d_model=16, depth=1, predictor_depth=1, n_heads=4)
    params = list(model.online_encoder.parameters()) + list(model.predictor.parameters())
    optimizer = t.optim.AdamW(params, lr=3e-3)
    images = t.rand(48, 3, IMAGE_SIZE, IMAGE_SIZE)
    patches = patchify(images)
    calls: list[t.Tensor] = []

    def make_masks(indices):
        calls.append(indices.clone())
        target = t.zeros(len(indices), 1, N_PATCHES, dtype=t.bool)
        target[:, 0, 18:20] = True
        target[:, 0, 26:28] = True
        return ~target[:, 0], target

    gen = t.Generator().manual_seed(0)
    online_before = [p.detach().clone() for p in model.online_encoder.parameters()]
    target_before = [p.detach().clone() for p in model.target_encoder.parameters()]
    first = train_one_epoch(model, optimizer, patches, make_masks, 16, 0.9, gen)
    assert isinstance(first, float), "Return the mean loss of the epoch as a Python float"
    assert len(calls) == 3 and sorted(t.cat(calls).tolist()) == list(range(48)), "Visit every example exactly once per epoch, in batches of batch_size, in random order"
    assert t.cat(calls).tolist() != list(range(48)), "The order must be shuffled with the generator"
    assert any(not t.equal(a, b) for a, b in zip(online_before, model.online_encoder.parameters())), "The optimizer step must update the online encoder"
    assert any(not t.equal(a, b) for a, b in zip(target_before, model.target_encoder.parameters())), "The EMA update must move the target encoder"
    assert all(p.grad is None for p in model.target_encoder.parameters()), "The target encoder must not receive gradients"
    losses = [first] + [train_one_epoch(model, optimizer, patches, make_masks, 16, 0.9, gen) for _ in range(25)]
    assert losses[-1] < 0.6 * losses[0], f"The latent loss should fall over 26 epochs on a fixed target block: {losses[0]:.3f} -> {losses[-1]:.3f}"
    # The target encoder follows the online encoder with a lag
    gap = sum((po - pt).abs().sum().item() for po, pt in zip(model.online_encoder.parameters(), model.target_encoder.parameters()))
    assert gap > 1e-4, "With decay 0.9 the target should lag behind the online encoder, not equal it"
    # With decay 1 the target never moves
    model2 = IJEPAModel(d_model=16, depth=1, predictor_depth=1, n_heads=4)
    frozen = [p.detach().clone() for p in model2.target_encoder.parameters()]
    opt2 = t.optim.AdamW(list(model2.online_encoder.parameters()) + list(model2.predictor.parameters()), lr=3e-3)
    train_one_epoch(model2, opt2, patches, make_masks, 16, 1.0, gen)
    assert all(t.equal(a, b) for a, b in zip(frozen, model2.target_encoder.parameters())), "ema_decay=1.0 must leave the target encoder untouched"
    # Gradient clipping at 1.0
    model3 = IJEPAModel(d_model=16, depth=1, predictor_depth=1, n_heads=4)
    opt3 = t.optim.SGD(list(model3.online_encoder.parameters()) + list(model3.predictor.parameters()), lr=0.0)
    train_one_epoch(model3, opt3, patches, make_masks, 48, 0.9, gen)
    total = math.sqrt(sum(p.grad.square().sum().item() for p in opt3.param_groups[0]["params"] if p.grad is not None))
    assert total <= 1.0 + 1e-4, f"Clip the gradient norm of the online encoder and predictor to 1.0, got {total:.3f}"
    print("All tests in `test_train_one_epoch` passed!")


def test_swap_and_erase_keys(swap_keys: Callable, erase_keys: Callable):
    t.manual_seed(0)
    images = t.rand(5, 3, IMAGE_SIZE, IMAGE_SIZE)
    new_objects = t.tensor([0, 1, 2, 1, 0])
    original = images.clone()
    swapped = swap_keys(images, new_objects)
    assert t.equal(images, original), "Do not modify the input images in place: swap_keys must return a new tensor"
    assert swapped.shape == images.shape, "swap_keys returns images of the same shape"
    outside = t.ones(IMAGE_SIZE, IMAGE_SIZE, dtype=t.bool)
    outside[KEY_ROWS, KEY_COLS] = False
    assert t.equal(swapped[:, :, outside], images[:, :, outside]), "Only the key patch (rows 0-3, columns 12-15) may change: every other pixel must be identical"
    for i, o in enumerate(new_objects.tolist()):
        expected = t.tensor(OBJECT_COLOURS[o])[:, None, None].expand(3, PATCH_SIZE, PATCH_SIZE)
        assert t.allclose(swapped[i, :, KEY_ROWS, KEY_COLS], expected), f"Image {i}: the key should be filled with the colour of object {o}"
    erased = erase_keys(images)
    assert t.equal(images, original), "Do not modify the input images in place: erase_keys must return a new tensor"
    assert t.equal(erased[:, :, outside], images[:, :, outside]), "erase_keys may only change the key patch"
    for i in range(5):
        patch = erased[i, :, KEY_ROWS, KEY_COLS]
        assert patch.std() < 1e-6, "An erased key is a flat patch (one grey level)"
        assert abs(patch.mean().item() - images[i, :, :PATCH_SIZE, :PATCH_SIZE].mean().item()) < 1e-5, (
            "Fill the key with the mean of the top-left background patch (rows 0-3, columns 0-3) of the same image"
        )
    print("All tests in `test_swap_and_erase_keys` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 4: real images
# ---------------------------------------------------------------------------------------------------------------------


def test_multiblock_masks(multiblock_masks: Callable):
    gen = t.Generator().manual_seed(0)
    for call in range(20):
        context, targets = multiblock_masks(64, gen, 4)
        assert context.shape == (64, N_PATCHES) and context.dtype == t.bool, f"context mask: expected bool (64, 64), got {context.dtype} {tuple(context.shape)}"
        assert targets.shape == (64, 4, N_PATCHES) and targets.dtype == t.bool, f"target masks: expected bool (64, 4, 64), got {targets.dtype} {tuple(targets.shape)}"
        assert not (context & targets.any(1)).any(), "The context must never contain a target patch: the predictor would just copy it"
        counts = targets.sum(2)
        assert (counts == counts[:1]).all(), "Each target block has the same size in every image of the batch, so the blocks can be gathered together"
        assert (context.sum(1) == context.sum(1)[0]).all(), "Every image needs the same number of context patches (drop random extras): the encoder processes them as one batch"
        assert context.sum(1)[0] >= 4, "The context should keep a useful number of patches"
        grid = targets.view(64, 4, GRID_SIZE, GRID_SIZE)
        for i in (0, 17, 63):
            for k in range(4):
                rows = grid[i, k].any(1).nonzero().flatten()
                cols = grid[i, k].any(0).nonzero().flatten()
                h, w = len(rows), len(cols)
                assert rows[-1] - rows[0] == h - 1 and cols[-1] - cols[0] == w - 1 and h * w == counts[i, k], (
                    f"Target block {k} of image {i} is not a filled rectangle"
                )
    sizes = [int(multiblock_masks(8, gen, 4)[1][0, 0].sum()) for _ in range(60)]
    assert 8 <= min(sizes) and max(sizes) <= 16 and len(set(sizes)) >= 2, (
        f"Target blocks cover 15%-20% of the 64 patches, so 8 to 16 patches here, in several sizes; got sizes {sorted(set(sizes))}"
    )
    positions = {int(multiblock_masks(8, gen, 4)[1][0, 0].nonzero()[0]) for _ in range(100)}
    assert len(positions) > 15, "Block positions must vary from draw to draw"
    # Dropping extra context patches must be random: no patch (such as one near the bottom right) may be favoured
    kept = t.zeros(N_PATCHES)
    total = 0
    for _ in range(150):
        context, _ = multiblock_masks(64, gen, 4)
        kept += context.float().sum(0)
        total += 64
    frequency = kept / total
    assert (frequency - frequency.flip(0)).abs().max() < 0.03, (
        "Every context patch should be equally likely to be kept: when you drop extras to equalise the counts, drop them at random, not by position"
    )
    _, one = multiblock_masks(16, gen, 1)
    assert one.shape == (16, 1, N_PATCHES), "n_targets controls the number of target blocks"
    context1, targets1 = multiblock_masks(32, t.Generator().manual_seed(5), 4)
    context2, targets2 = multiblock_masks(32, t.Generator().manual_seed(5), 4)
    assert t.equal(context1, context2) and t.equal(targets1, targets2), "The same generator state must give the same masks"
    pos = {tuple(targets1[i, 0].nonzero().flatten().tolist()) for i in range(32)}
    assert len(pos) > 8, "Each image gets its own block positions"
    print("All tests in `test_multiblock_masks` passed!")


def test_linear_probe(linear_probe: Callable):
    t.manual_seed(0)
    centres = 4.0 * t.randn(10, 12)
    labels_train = t.arange(10).repeat(40)
    labels_test = t.arange(10).repeat(20)
    train = centres[labels_train] + t.randn(400, 12)
    test = centres[labels_test] + t.randn(200, 12)
    acc = linear_probe(train, labels_train, test, labels_test)
    assert isinstance(acc, float), "Return the test accuracy as a Python float"
    assert acc > 0.95, f"Ten well-separated clusters should be almost perfectly decodable, got {acc:.3f}"
    # Shuffled labels: nothing to find
    shuffled = labels_train[t.randperm(400)]
    acc = linear_probe(train, shuffled, test, labels_test)
    assert acc < 0.3, f"With shuffled training labels the probe cannot beat chance by much (chance is 0.1), got {acc:.3f}"
    # Features whose scales differ by orders of magnitude: standardise with the TRAINING mean and std
    scale = t.tensor([1e3] + [1.0] * 11)
    acc = linear_probe(train * scale + 50.0, labels_train, test * scale + 50.0, labels_test)
    assert acc > 0.95, f"Standardise the features (training statistics) so that the ridge penalty treats every feature alike: got {acc:.3f}"
    # The probe is fitted on the training features only: test features that carry the label in a way the training features don't must not help
    leaky_test = test.clone()
    leaky_test[:, 0] = labels_test.float() * 100
    leaky_train = train.clone()
    leaky_train[:, 0] = t.randn(400)
    acc = linear_probe(leaky_train, labels_train, leaky_test, labels_test)
    assert acc < 0.95, "The probe must be fitted on the training features only; the test features are only scored"
    # Exact check on a problem with a known answer: two classes, one informative feature
    x_train = t.tensor([[-2.0], [-1.0], [1.0], [2.0]] * 5)
    y_train = t.tensor([0, 0, 1, 1] * 5)
    x_test = t.tensor([[-0.3], [0.3], [-5.0], [5.0]])
    y_test = t.tensor([0, 1, 0, 1])
    acc = linear_probe(x_train.repeat(1, 3), y_train, x_test.repeat(1, 3), y_test)
    assert acc == 1.0, f"A threshold at zero separates these classes perfectly, got {acc:.2f}"
    print("All tests in `test_linear_probe` passed!")
