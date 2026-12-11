"""12.4's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter12_vlm_interpretability" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter12_vlm_interpretability.exercises.part4_visual_token_flow.tests")
solutions = importlib.import_module("chapter12_vlm_interpretability.exercises.part4_visual_token_flow.solutions")
S = solutions


def _tokens_colour_in_question(features, query_patch):
    """Wrong: puts the queried patch's colour into the question token (a hint the route should have to fetch)."""
    h = S.assemble_tokens(features, query_patch)
    h[:, 4, :2] = features[t.arange(len(features)), query_patch]
    return h


def _layout_allows_duplicates(sequence_length, image_positions, answer_position, expected_count=None):
    """Wrong: checks bounds and the answer, but not duplicates or the processor's count."""
    positions = tuple(int(i) for i in image_positions)
    if any(i < 0 or i >= sequence_length for i in positions) or answer_position in positions:
        raise ValueError("bad layout")
    return positions


def _layout_ignores_count(sequence_length, image_positions, answer_position, expected_count=None):
    """Wrong: never compares against the processor's grid."""
    return S.validate_layout(sequence_length, image_positions, answer_position)


def _margin_reversed(logits, clean_ids, corrupt_ids):
    """Wrong: corrupt minus clean."""
    return -S.candidate_margin(logits, clean_ids, corrupt_ids)


def _replace_in_place(corrupt, clean, positions):
    """Wrong: writes into the corrupted input instead of a copy."""
    positions = t.as_tensor(positions)
    if positions.ndim == 1:
        corrupt[:, positions] = clean[:, positions]
    else:
        rows = t.arange(len(corrupt))[:, None]
        corrupt[rows, positions] = clean[rows, positions]
    return corrupt


def _replace_shared_only(corrupt, clean, positions):
    """Wrong: treats per-row positions as one shared list (every row gets every row's positions)."""
    out = corrupt.clone()
    positions = t.as_tensor(positions).flatten().unique()
    out[:, positions] = clean[:, positions]
    return out


def _recovery_clipped(patched, clean, corrupt):
    """Wrong: clips recovery into [0, 1]."""
    return S.normalised_recovery(patched, clean, corrupt).clamp(0, 1)


def _recovery_no_check(patched, clean, corrupt):
    """Wrong: accepts reversed or zero contrasts."""
    return (patched - corrupt) / (clean - corrupt)


def _sweep_patch_after_transition(clean_initial, corrupt_initial, position_sets, clean_ids, corrupt_ids):
    """Wrong: patches after running the transition whose input is the boundary (off by one)."""
    clean, corrupt = S.utils.run_flow(clean_initial), S.utils.run_flow(corrupt_initial)
    m_clean = S.candidate_margin(clean[3][:, 5, :2], clean_ids, corrupt_ids)
    m_corrupt = S.candidate_margin(corrupt[3][:, 5, :2], clean_ids, corrupt_ids)
    curves = {}
    for name, positions in position_sets.items():
        curves[name] = []
        for boundary in range(4):
            state = corrupt[boundary]
            if boundary < 3:
                state = S.utils.flow_step(state, boundary)
            state = S.replace_positions(state, clean[min(boundary + 1, 3)], positions)
            for layer in range(boundary + 1, 3):
                state = S.utils.flow_step(state, layer)
            patched = S.candidate_margin(state[:, 5, :2], clean_ids, corrupt_ids)
            curves[name].append(S.normalised_recovery(patched, m_clean, m_corrupt).mean().item())
    return curves


def _decoder_first_layers(model):
    """Wrong: takes the first module with `layers` (the vision tower's blocks)."""
    owner = next(m for m in model.modules() if hasattr(m, "layers"))
    return owner.layers, owner.norm, model.get_output_embeddings()


def _positions_any_overlap(mask, layout, min_cover=0.5):
    """Wrong: ignores min_cover and takes every cell the mask touches."""
    return S.mask_to_positions(mask, layout, min_cover=1e-9)


def _positions_ignore_stride(mask, layout, min_cover=0.5):
    """Wrong: uses cols instead of row_stride (forgets the newline tokens)."""
    positions = []
    for seg in layout:
        cover = S.utils.cell_coverage(mask, seg)
        for r, c in zip(*np.nonzero(cover >= min_cover)):
            positions.append(seg.offset + int(r) * seg.cols + int(c))
    return positions


def _knockout_no_renormalise(probs, blocked):
    """Wrong: zeroes the blocked entries but doesn't renormalise."""
    return probs.masked_fill(blocked, 0.0)


def _knockout_no_error(probs, blocked):
    """Wrong: silently divides by (almost) zero when a row loses all its attention."""
    out = probs.masked_fill(blocked, 0.0)
    return out / out.sum(-1, keepdim=True).clamp_min(1e-30)


def _mask_transposed(seq_len, src, dst):
    """Wrong: rows are keys and columns are queries."""
    return S.block_mask(seq_len, src, dst).transpose(-1, -2)


def _lens_no_norm(states, norm, lm_head, ids):
    """Wrong: skips the final norm."""
    logits = states.to(lm_head.weight.dtype) @ lm_head.weight[ids.flatten()].T
    return logits.float().view(len(states), *ids.shape).max(-1).values


def _lens_mean_variants(states, norm, lm_head, ids):
    """Wrong: averages the variants instead of taking the best."""
    logits = norm(states) @ lm_head.weight[ids.flatten()].T
    return logits.float().view(len(states), *ids.shape).mean(-1)


def _contextual_dot(states, bank):
    """Wrong: raw dot products, not cosine similarity."""
    sims = states.float() @ bank.float().flatten(0, 1).T
    return sims.view(len(states), *bank.shape[:2]).max(-1).values


def _contextual_mean(states, bank):
    """Wrong: averages over templates instead of taking the best."""
    sims = F.normalize(states.float(), dim=-1) @ F.normalize(bank.float().flatten(0, 1), dim=-1).T
    return sims.view(len(states), *bank.shape[:2]).mean(-1)


def _hit_top1_only(scores, labels, k):
    """Wrong: ignores k."""
    return S.hit_rate(scores, labels, 1)


def _hit_first_label_only(scores, labels, k):
    """Wrong: only accepts the first label of each row."""
    return S.hit_rate(scores, [[row[0]] for row in labels], k)


def _random_any_layer(heads, n_heads, generator):
    """Wrong: random heads from any layer."""
    n_layers = max(layer for layer, _ in heads) + 5
    return [(int(t.randint(n_layers, (1,), generator=generator)), int(t.randint(n_heads, (1,), generator=generator))) for _ in heads]


def _random_may_include(heads, n_heads, generator):
    """Wrong: may pick the very heads it is a control for."""
    return [(layer, int(t.randint(n_heads, (1,), generator=generator))) for layer, _ in heads]


CASES = [
    ("test_assemble_tokens", ("assemble_tokens",), {"assemble_tokens": _tokens_colour_in_question}, "colour-hint"),
    ("test_validate_layout", ("validate_layout",), {"validate_layout": _layout_allows_duplicates}, "duplicates"),
    ("test_validate_layout", ("validate_layout",), {"validate_layout": _layout_ignores_count}, "ignores-count"),
    ("test_candidate_margin", ("candidate_margin",), {"candidate_margin": _margin_reversed}, "reversed"),
    ("test_replace_positions", ("replace_positions",), {"replace_positions": _replace_in_place}, "in-place"),
    ("test_replace_positions", ("replace_positions",), {"replace_positions": _replace_shared_only}, "shared-only"),
    ("test_normalised_recovery", ("normalised_recovery",), {"normalised_recovery": _recovery_clipped}, "clipped"),
    ("test_normalised_recovery", ("normalised_recovery",), {"normalised_recovery": _recovery_no_check}, "no-check"),
    ("test_patch_sweep", ("patch_sweep",), {"patch_sweep": _sweep_patch_after_transition}, "off-by-one"),
    ("test_find_decoder", ("find_decoder",), {"find_decoder": _decoder_first_layers}, "vision-layers"),
    ("test_mask_to_positions", ("mask_to_positions",), {"mask_to_positions": _positions_any_overlap}, "any-overlap"),
    ("test_mask_to_positions", ("mask_to_positions",), {"mask_to_positions": _positions_ignore_stride}, "ignore-stride"),
    ("test_knockout_keys", ("knockout_keys",), {"knockout_keys": _knockout_no_renormalise}, "no-renormalise"),
    ("test_knockout_keys", ("knockout_keys",), {"knockout_keys": _knockout_no_error}, "no-error"),
    ("test_block_mask", ("block_mask",), {"block_mask": _mask_transposed}, "transposed"),
    ("test_lens_scores", ("lens_scores",), {"lens_scores": _lens_no_norm}, "no-norm"),
    ("test_lens_scores", ("lens_scores",), {"lens_scores": _lens_mean_variants}, "mean-variants"),
    ("test_contextual_scores", ("contextual_scores",), {"contextual_scores": _contextual_dot}, "dot-product"),
    ("test_contextual_scores", ("contextual_scores",), {"contextual_scores": _contextual_mean}, "mean-templates"),
    ("test_hit_rate", ("hit_rate",), {"hit_rate": _hit_top1_only}, "top1-only"),
    ("test_hit_rate", ("hit_rate",), {"hit_rate": _hit_first_label_only}, "first-label"),
    ("test_layer_matched_random", ("layer_matched_random",), {"layer_matched_random": _random_any_layer}, "any-layer"),
    ("test_layer_matched_random", ("layer_matched_random",), {"layer_matched_random": _random_may_include}, "may-include"),
]


def _arguments(names, replaced):
    return [replaced.get(name, getattr(solutions, name)) for name in names]


@pytest.mark.parametrize("test_name,names", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, names):
    getattr(tests, test_name)(*_arguments(names, {}))


@pytest.mark.parametrize("test_name,names,replaced,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(test_name, names, replaced, label):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError)):
        getattr(tests, test_name)(*_arguments(names, replaced))
