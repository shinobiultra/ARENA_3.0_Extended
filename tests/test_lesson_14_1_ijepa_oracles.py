"""14.1 I-JEPA from Scratch: the section's tests against the solutions, and wrong variants that must fail.

No dataset is downloaded and no GPU is used: every test is a CPU oracle (a hand-written loop, a worked example or an identity).
A wrong variant is the solution's own source with one piece replaced; each must fail the test of the function it breaks.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest
import torch as t

PART = "chapter14_jepa_world_models.exercises.part1_ijepa_from_scratch"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


@pytest.fixture(autouse=True)
def seeded():
    t.manual_seed(0)


def variant(sol, edits: dict[str, tuple[str, str]], name: str):
    """Rebuild the solution function or class `name`, with the source of every object in `edits` changed by one replacement."""
    namespace = dict(vars(sol))
    for target, replacements in edits.items():
        source = textwrap.dedent(inspect.getsource(getattr(sol, target)))
        for old, new in [replacements] if isinstance(replacements, tuple) else replacements:
            assert old in source, f"{old!r} not found in {target}; update this wrong variant"
            source = source.replace(old, new)
        exec(compile(source, target, "exec"), namespace)
    if name not in edits:  # rebuild the function under test so that it sees the changed helper
        exec(compile(textwrap.dedent(inspect.getsource(getattr(sol, name))), name, "exec"), namespace)
    return namespace[name]


def fails(test, *args):
    try:
        test(*args)
    except Exception:  # a wrong variant may fail by assertion or by crashing
        return True
    return False


def test_all_section_tests_pass_with_the_solutions(sol, tests_mod):
    tests_mod.test_build_scene_dataset(sol.build_scene_dataset)
    tests_mod.test_patchify(sol.patchify)
    tests_mod.test_sample_block_masks(sol.sample_block_masks)
    tests_mod.test_object_target_masks(sol.object_target_masks)
    tests_mod.test_gather_masked_tokens(sol.gather_masked_tokens)
    tests_mod.test_patch_transformer_encoder(sol.PatchTransformerEncoder)
    tests_mod.test_latent_predictor(sol.LatentPredictor)
    tests_mod.test_normalized_prediction_loss(sol.normalized_prediction_loss)
    tests_mod.test_update_target_encoder(sol.update_target_encoder)
    tests_mod.test_ijepa_model(sol.IJEPAModel)
    tests_mod.test_collapse_diagnostics(sol.collapse_diagnostics)
    tests_mod.test_train_one_epoch(sol.train_one_epoch, sol.IJEPAModel, sol.patchify)
    tests_mod.test_swap_and_erase_keys(sol.swap_keys, sol.erase_keys)
    tests_mod.test_multiblock_masks(sol.multiblock_masks)
    tests_mod.test_linear_probe(sol.linear_probe)


def test_stubs_fail(sol, tests_mod):
    def stub(*args, **kwargs):
        raise NotImplementedError

    for test, fn in (
        (tests_mod.test_build_scene_dataset, stub),
        (tests_mod.test_patchify, stub),
        (tests_mod.test_sample_block_masks, stub),
        (tests_mod.test_object_target_masks, stub),
        (tests_mod.test_gather_masked_tokens, stub),
        (tests_mod.test_normalized_prediction_loss, stub),
        (tests_mod.test_update_target_encoder, stub),
        (tests_mod.test_collapse_diagnostics, stub),
        (tests_mod.test_multiblock_masks, stub),
        (tests_mod.test_linear_probe, stub),
    ):
        with pytest.raises(NotImplementedError):
            test(fn)


# --- Part 1: the image world --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "edits",
    {
        "object_leaks_out_of_its_block": {"draw_scene": ("(xx - cx).abs() <= 3) & ((yy - cy).abs() <= 3)", "(xx - cx).abs() <= 5) & ((yy - cy).abs() <= 5)")},
        "circle_leaks_out_of_its_block": {"draw_scene": ("(xx - cx).square() + (yy - cy).square() <= 9", "(xx - cx).square() + (yy - cy).square() <= 36")},
        "key_in_the_wrong_colour": {"draw_scene": ("image[:, KEY_ROWS, KEY_COLS] = colour[:, None, None]", "image[:, KEY_ROWS, KEY_COLS] = colour.flip(0)[:, None, None]")},
        "no_key": {"draw_scene": ("image[:, KEY_ROWS, KEY_COLS] = colour[:, None, None]", "pass")},
        "seed_ignored": {"draw_scene": ("t.Generator().manual_seed(seed)", "t.Generator().manual_seed(0)")},
        "same_seed_for_every_scene": {"build_scene_dataset": ("seed + 1000 * index + example", "seed")},
        "labels_in_the_wrong_order": {"build_scene_dataset": ("for index, (object_id, position_id) in enumerate(templates):", "for index, (position_id, object_id) in enumerate(templates):")},
    }.items(),
)
def test_build_scene_dataset_wrong_variants_fail(sol, tests_mod, edits):
    _, edit = edits
    assert fails(tests_mod.test_build_scene_dataset, variant(sol, edit, "build_scene_dataset")), edits[0]


@pytest.mark.parametrize(
    "old,new",
    [
        ("blocks.permute(0, 2, 4, 1, 3, 5)", "blocks.permute(0, 4, 2, 1, 3, 5)"),  # column-major patches
        ("blocks.permute(0, 2, 4, 1, 3, 5)", "blocks.permute(0, 2, 4, 3, 5, 1)"),  # channel last inside the patch
    ],
)
def test_patchify_wrong_variants_fail(sol, tests_mod, old, new):
    assert fails(tests_mod.test_patchify, variant(sol, {"patchify": (old, new)}, "patchify"))


def test_patchify_without_a_blocks_reshape_fails(sol, tests_mod):
    def strips(images, patch_size=4):
        return images.reshape(images.shape[0], -1, images.shape[1] * patch_size**2)

    assert fails(tests_mod.test_patchify, strips)


@pytest.mark.parametrize(
    "old,new",
    [
        ("GRID_SIZE - block_size + 1, (batch_size, 2)", "GRID_SIZE - block_size, (batch_size, 2)"),  # the last corner is never drawn
        ("GRID_SIZE - block_size + 1, (batch_size, 2)", "GRID_SIZE, (batch_size, 2)"),  # blocks fall off the grid
        ("t.randint(0, GRID_SIZE - block_size + 1, (batch_size, 2), generator=generator)", "t.randint(0, GRID_SIZE - block_size + 1, (1, 2), generator=generator).expand(batch_size, 2)"),  # one block for all images
    ],
)
def test_sample_block_masks_wrong_variants_fail(sol, tests_mod, old, new):
    assert fails(tests_mod.test_sample_block_masks, variant(sol, {"sample_block_masks": (old, new)}, "sample_block_masks"))


@pytest.mark.parametrize(
    "old,new",
    [
        ("((1, 1), (1, 5), (5, 1), (5, 5))", "((1, 1), (5, 1), (1, 5), (5, 5))"),  # positions 1 and 2 swapped
        ("((1, 1), (1, 5), (5, 1), (5, 5))", "((0, 3), (1, 5), (5, 1), (5, 5))"),  # a block that covers the key
        ("masks[i, top : top + 2, left : left + 2] = True", "masks[i, top : top + 3, left : left + 3] = True"),  # blocks too big
    ],
)
def test_object_target_masks_wrong_variants_fail(sol, tests_mod, old, new):
    assert fails(tests_mod.test_object_target_masks, variant(sol, {"object_target_masks": (old, new)}, "object_target_masks"))


@pytest.mark.parametrize(
    "old,new",
    [
        ("tokens[mask].view(", "tokens[~mask].view("),  # the complement
        ("tokens[mask].view(tokens.shape[0], int(counts[0]), tokens.shape[-1])", "tokens[mask].view(tokens.shape[0], int(counts[0]), tokens.shape[-1]).flip(1)"),  # reversed order
    ],
)
def test_gather_masked_tokens_wrong_variants_fail(sol, tests_mod, old, new):
    assert fails(tests_mod.test_gather_masked_tokens, variant(sol, {"gather_masked_tokens": (old, new)}, "gather_masked_tokens"))


# --- Part 2: latent prediction ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "edits",
    {
        "positions_added_after_gather": {
            "PatchTransformerEncoder": (
                "tokens = self.patch_projection(patches) + self.position\n        if visible_mask is not None:\n            tokens = gather_masked_tokens(tokens, visible_mask)",
                "tokens = self.patch_projection(patches)\n        if visible_mask is not None:\n            tokens = gather_masked_tokens(tokens, visible_mask)\n        tokens = tokens + self.position[:, : tokens.shape[1]]",
            )
        },
        "no_positions": {"PatchTransformerEncoder": ("self.patch_projection(patches) + self.position", "self.patch_projection(patches)")},
        "hidden_patches_still_seen": {
            "PatchTransformerEncoder": (
                "if visible_mask is not None:\n            tokens = gather_masked_tokens(tokens, visible_mask)\n        return self.norm(self.transformer(tokens))",
                "out = self.transformer(tokens)\n        if visible_mask is not None:\n            out = gather_masked_tokens(out, visible_mask)\n        return self.norm(out)",
            )
        },
    }.items(),
)
def test_encoder_wrong_variants_fail(sol, tests_mod, edits):
    _, edit = edits
    assert fails(tests_mod.test_patch_transformer_encoder, variant(sol, edit, "PatchTransformerEncoder")), edits[0]


@pytest.mark.parametrize(
    "old,new",
    [
        ("slots[context_mask] = context.reshape(-1, context.shape[-1])", "slots[:, : context.shape[1]] = context"),  # contiguous instead of scattered
        ("self.transformer(slots + self.position)", "self.transformer(slots)"),  # no positions
        ("return gather_masked_tokens(slots, target_mask)", "return gather_masked_tokens(slots, context_mask)"),  # reads the context slots
    ],
)
def test_predictor_wrong_variants_fail(sol, tests_mod, old, new):
    assert fails(tests_mod.test_latent_predictor, variant(sol, {"LatentPredictor": (old, new)}, "LatentPredictor"))


@pytest.mark.parametrize(
    "old,new",
    [
        ("predicted_unit = F.normalize(predicted, dim=-1)", "predicted_unit = predicted"),  # no normalisation
        ("target_unit = F.normalize(target, dim=-1)", "target_unit = F.normalize(target.detach(), dim=-1)"),  # detaches inside the loss, so the joint-target control can't work
        (".square().sum(dim=-1).mean()", ".square().sum(dim=-1).sum()"),  # sum instead of mean
        (".square().sum(dim=-1).mean()", ".abs().sum(dim=-1).mean()"),  # not squared
    ],
)
def test_loss_wrong_variants_fail(sol, tests_mod, old, new):
    assert fails(tests_mod.test_normalized_prediction_loss, variant(sol, {"normalized_prediction_loss": (old, new)}, "normalized_prediction_loss"))


@pytest.mark.parametrize(
    "old,new",
    [
        ("target_parameter.lerp_(online_parameter, 1.0 - ema_decay)", "target_parameter.lerp_(online_parameter, ema_decay)"),  # decay applied to the wrong side
        ("target_parameter.lerp_(online_parameter, 1.0 - ema_decay)", "online_parameter.lerp_(target_parameter, 1.0 - ema_decay)"),  # moves the online encoder
        ("if not 0.0 <= ema_decay <= 1.0:", "if False:"),  # no range check
        ("target_parameter.lerp_(online_parameter, 1.0 - ema_decay)", "target_parameter.copy_(online_parameter)"),  # no averaging
    ],
)
def test_update_target_encoder_wrong_variants_fail(sol, tests_mod, old, new):
    assert fails(tests_mod.test_update_target_encoder, variant(sol, {"update_target_encoder": (old, new)}, "update_target_encoder"))


@pytest.mark.parametrize(
    "edits",
    {
        "gradient_reaches_the_target": {
            "IJEPAModel": [
                ("with t.set_grad_enabled(self.joint_target and t.is_grad_enabled()):", "with t.enable_grad():"),
                ("self.target_encoder.requires_grad_(False)", "pass"),
            ]
        },
        "target_encoder_is_the_online_encoder": {"IJEPAModel": ("self.target_encoder = copy.deepcopy(self.online_encoder)\n            self.target_encoder.requires_grad_(False)", "self.target_encoder = self.online_encoder")},
        "target_encoder_in_the_optimiser": {"IJEPAModel": ("self.target_encoder.requires_grad_(False)", "pass")},
        "target_from_the_context_positions": {"IJEPAModel": ("gather_masked_tokens(everything, target_masks[:, k])", "gather_masked_tokens(everything, context_mask)")},
        "online_branch_sees_everything": {"IJEPAModel": ("context = self.online_encoder(patches, context_mask)", "context = self.online_encoder(patches)[:, : int(context_mask.sum(1)[0])]")},
        "representations_from_online_encoder": {"IJEPAModel": ("return self.target_encoder(patches).mean(dim=1)", "return self.online_encoder(patches).mean(dim=1)")},
    }.items(),
)
def test_ijepa_model_wrong_variants_fail(sol, tests_mod, edits):
    _, edit = edits
    assert fails(tests_mod.test_ijepa_model, variant(sol, edit, "IJEPAModel")), edits[0]


# --- Part 3: falsifying easy explanations -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "old,new",
    [
        ("centred = features.float() - features.float().mean(dim=0, keepdim=True)", "centred = features.float()"),  # no centring
        ("spectrum = t.linalg.svdvals(centred.double()).square()", "spectrum = t.linalg.svdvals(centred.double())"),  # singular values, not their squares
        ("effective_rank = (-(probabilities * probabilities.clamp_min(1e-30).log()).sum()).exp().item()", "effective_rank = float((probabilities > 1e-3).sum())"),  # counts directions, ignores how much each is used
        ("centred.std(dim=0, unbiased=False).mean().item()", "centred.std(dim=1, unbiased=False).mean().item()"),  # spread across features, not across images
        ("unit = F.normalize(features.float(), dim=-1)", "unit = features.float()"),  # not normalised
    ],
)
def test_collapse_diagnostics_wrong_variants_fail(sol, tests_mod, old, new):
    assert fails(tests_mod.test_collapse_diagnostics, variant(sol, {"collapse_diagnostics": (old, new)}, "collapse_diagnostics"))


@pytest.mark.parametrize(
    "old,new",
    [
        ("        update_target_encoder(model.online_encoder, model.target_encoder, ema_decay)\n", ""),  # no EMA update
        ("t.randperm(len(patches), generator=generator).split(batch_size)", "t.arange(len(patches)).split(batch_size)"),  # no shuffling
        ("update_target_encoder(model.online_encoder, model.target_encoder, ema_decay)", "update_target_encoder(model.online_encoder, model.target_encoder, 1.0 - ema_decay)"),  # decay the wrong way round
        ("nn.utils.clip_grad_norm_(parameters, 1.0)", "pass"),  # no clipping
        ("        optimizer.step()\n        update_target_encoder", "        update_target_encoder"),  # no optimiser step
    ],
)
def test_train_one_epoch_wrong_variants_fail(sol, tests_mod, old, new):
    bad = variant(sol, {"train_one_epoch": (old, new)}, "train_one_epoch")
    assert fails(tests_mod.test_train_one_epoch, bad, sol.IJEPAModel, sol.patchify)


@pytest.mark.parametrize(
    "edits",
    {
        "swap_in_place": {"swap_keys": ("swapped = images.clone()", "swapped = images")},
        "swap_changes_more_than_the_key": {"swap_keys": ("swapped[:, :, KEY_ROWS, KEY_COLS] = colours[:, :, None, None]", "swapped[:, :, KEY_ROWS, :] = colours[:, :, None, None]")},
        "swap_wrong_colours": {"swap_keys": ("t.tensor(OBJECT_COLOURS, device=images.device)[new_objects]", "t.tensor(OBJECT_COLOURS, device=images.device)[(new_objects + 1) % 3]")},
        "erase_in_place": {"erase_keys": ("erased = images.clone()", "erased = images")},
        "erase_with_black": {"erase_keys": ("images[:, :, :PATCH_SIZE, :PATCH_SIZE].mean(dim=(1, 2, 3), keepdim=True)", "0.0")},
        "erase_with_the_whole_image_mean": {"erase_keys": ("images[:, :, :PATCH_SIZE, :PATCH_SIZE].mean(dim=(1, 2, 3), keepdim=True)", "images.mean(dim=(1, 2, 3), keepdim=True)")},
    }.items(),
)
def test_swap_and_erase_wrong_variants_fail(sol, tests_mod, edits):
    name, edit = edits
    target = "swap_keys" if name.startswith("swap") else "erase_keys"
    bad = variant(sol, edit, target)
    args = (bad, sol.erase_keys) if target == "swap_keys" else (sol.swap_keys, bad)
    assert fails(tests_mod.test_swap_and_erase_keys, *args), name


# --- Part 4: real images ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "old,new",
    [
        ("    context &= ~targets.any(dim=1)\n", ""),  # the context contains the targets
        ("context &= ~targets.any(dim=1)", "context &= ~targets[:, 0]"),  # only the first target block is removed
        ("    return kept, targets", "    return context, targets"),  # context counts differ between images
        ("GRID_SIZE - height + 1, (batch_size,)", "GRID_SIZE - height + 2, (batch_size,)"),  # blocks fall off the grid
        ("scores = t.rand(batch_size, N_PATCHES, generator=generator) + context.float()", "scores = context.float() + t.arange(N_PATCHES) * 1e-3"),  # not random: always the same patches dropped
        ("    height, width = sample_block_shape(target_scale, (0.75, 1.5), generator)\n    targets", "    height, width = 5, 5\n    targets"),  # blocks far too big
    ],
)
def test_multiblock_masks_wrong_variants_fail(sol, tests_mod, old, new):
    assert fails(tests_mod.test_multiblock_masks, variant(sol, {"multiblock_masks": (old, new)}, "multiblock_masks"))


@pytest.mark.parametrize(
    "old,new",
    [
        ("mean, std = train_features.mean(dim=0), train_features.std(dim=0) + 1e-6", "mean, std = test_features.mean(dim=0), test_features.std(dim=0) + 1e-6"),  # test statistics
        ("(test_features - mean) / std, ones(test_features)", "test_features, ones(test_features)"),  # test features not standardised
        ("weights = t.linalg.solve(train.T @ train + penalty, train.T @ targets)", "weights = t.linalg.solve(test.T @ test + penalty, test.T @ F.one_hot(test_labels, 10).double())"),  # fitted on the test set
        (".argmax(dim=1).eq(test_labels)", ".argmin(dim=1).eq(test_labels)"),  # the least likely class
    ],
)
def test_linear_probe_wrong_variants_fail(sol, tests_mod, old, new):
    assert fails(tests_mod.test_linear_probe, variant(sol, {"linear_probe": (old, new)}, "linear_probe"))
