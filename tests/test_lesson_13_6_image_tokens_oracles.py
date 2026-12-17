"""13.6's exercise tests must pass the solutions and fail the plan's deliberately wrong variants of each method."""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "chapter13_image_generation_interpretability" / "exercises"):
    if str(path) not in sys.path:
        sys.path.append(str(path))

MODULE = "chapter13_image_generation_interpretability.exercises.part6_autoregressive_image_tokens"
tests = importlib.import_module(MODULE + ".tests")
S = importlib.import_module(MODULE + ".solutions")
utils = importlib.import_module(MODULE + ".utils")


def fails(test, wrong, *args):
    with pytest.raises(Exception):
        test(wrong, *args)


@pytest.mark.parametrize(
    "name, fn",
    [
        ("test_nearest_codes", S.nearest_codes),
        ("test_straight_through_quantized", S.straight_through_quantized),
        ("test_vq_objective", S.vq_objective),
        ("test_restart_dead_codes", S.restart_dead_codes),
        ("test_code_usage", S.code_usage),
        ("test_quantization_mse", S.quantization_mse),
        ("test_code_gallery", S.code_gallery),
        ("test_causal_attention", S.causal_attention),
        ("test_next_token_logits", S.next_token_logits),
        ("test_pick_token", S.pick_token),
        ("test_greedy_image_tokens", S.greedy_image_tokens),
        ("test_offset_attention", S.offset_attention),
        ("test_regenerate_with_patch", S.regenerate_with_patch),
        ("test_outside_patch_changes", S.outside_patch_changes),
        ("test_object_mask_iou", S.object_mask_iou),
        ("test_transfusion_mask", S.transfusion_mask),
        ("test_transfusion_loss", S.transfusion_loss),
    ],
)
def test_solutions_pass(name, fn):
    getattr(tests, name)(fn)


# ---- wrong variants ------------------------------------------------------------------------------------------------------


def test_nearest_codes_dot_product_fails():
    fails(tests.test_nearest_codes, lambda z, c: (z @ c.T).argmax(-1))


def test_nearest_codes_farthest_fails():
    fails(tests.test_nearest_codes, lambda z, c: (z.unsqueeze(-2) - c).pow(2).sum(-1).argmax(-1))


def test_straight_through_without_gradient_fails():
    fails(tests.test_straight_through_quantized, lambda z_e, z_q: z_q)


def test_straight_through_sum_fails():
    fails(tests.test_straight_through_quantized, lambda z_e, z_q: z_e + z_q)


def test_vq_objective_swapped_detach_fails():
    fails(tests.test_vq_objective, lambda z_e, z_q, beta=0.25: (z_e - z_q.detach()).pow(2).mean() + beta * (z_e.detach() - z_q).pow(2).mean())


def test_vq_objective_no_stop_gradient_fails():
    fails(tests.test_vq_objective, lambda z_e, z_q, beta=0.25: (1 + beta) * (z_e - z_q).pow(2).mean())


def test_restart_all_codes_fails():
    fails(tests.test_restart_dead_codes, lambda cb, z, counts: z[t.randint(0, len(z), (len(cb),))].clone())


def test_restart_in_place_fails():
    def wrong(cb, z, counts):
        dead = counts == 0
        cb[dead] = z[t.randint(0, len(z), (int(dead.sum()),))]
        return cb

    fails(tests.test_restart_dead_codes, wrong)


def test_restart_nothing_fails():
    fails(tests.test_restart_dead_codes, lambda cb, z, counts: cb.clone())


def test_code_usage_drops_unused_codes_fails():
    def wrong(codes, k):
        counts = t.bincount(codes.flatten())
        p = counts.double() / counts.sum()
        return counts, float(t.exp(-(p[p > 0] * p[p > 0].log()).sum()))

    fails(tests.test_code_usage, wrong)


def test_code_usage_entropy_base_fails():
    def wrong(codes, k):
        counts = t.bincount(codes.flatten(), minlength=k)
        p = counts.double() / counts.sum()
        p = p[p > 0]
        return counts, float(t.exp(-(p * p.log2()).sum()))

    fails(tests.test_code_usage, wrong)


def test_quantization_mse_sum_fails():
    fails(tests.test_quantization_mse, lambda z, codes, cb: float((z - cb[codes]).pow(2).sum()))


def test_quantization_mse_ids_fails():
    fails(tests.test_quantization_mse, lambda z, codes, cb: float((z - codes[..., None].float()).pow(2).mean()))


def test_code_gallery_swapped_axes_fails():
    def wrong(grids, images, code, n=10):
        p = images.shape[-1] // grids.shape[-1]
        places = (grids == code).nonzero()[:n]
        return t.stack([images[i, :, c * p : (c + 1) * p, r * p : (r + 1) * p] for i, r, c in places.tolist()]) if len(places) else images[:0, :, :p, :p]

    fails(tests.test_code_gallery, wrong)


def test_causal_attention_mask_after_softmax_fails():
    def wrong(q, k, v):
        weights = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).softmax(-1).tril()
        return weights @ v, weights

    fails(tests.test_causal_attention, wrong)


def test_causal_attention_unscaled_fails():
    def wrong(q, k, v):
        scores = q @ k.transpose(-1, -2)
        weights = scores.masked_fill(t.triu(t.ones(scores.shape[-2:], dtype=t.bool), 1), float("-inf")).softmax(-1)
        return weights @ v, weights

    fails(tests.test_causal_attention, wrong)


def test_causal_attention_bidirectional_fails():
    def wrong(q, k, v):
        weights = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).softmax(-1)
        return weights @ v, weights

    fails(tests.test_causal_attention, wrong)


def test_next_token_logits_wrong_slot_fails():
    fails(tests.test_next_token_logits, lambda m, c, p: m(c, p)[:, -2] if p.shape[1] else m(c, p)[:, 0])
    fails(tests.test_next_token_logits, lambda m, c, p: m(c, p)[:, 0])


def test_pick_token_argmax_fails():
    fails(tests.test_pick_token, lambda logits, u, temperature=1.0: logits.argmax(-1))


def test_pick_token_ignores_temperature_fails():
    fails(tests.test_pick_token, lambda logits, u, temperature=1.0: (logits.softmax(-1).cumsum(-1) < u[:, None]).sum(-1).clamp(max=logits.shape[-1] - 1))


def test_greedy_argmin_fails():
    def wrong(model, classes, n_tokens=64):
        tokens = t.zeros(len(classes), 0, dtype=t.long)
        for _ in range(n_tokens):
            tokens = t.cat([tokens, S.next_token_logits(model, classes, tokens).argmin(-1, keepdim=True)], 1)
        return tokens

    fails(tests.test_greedy_image_tokens, wrong)


def test_greedy_without_feedback_fails():
    def wrong(model, classes, n_tokens=64):
        first = S.next_token_logits(model, classes, t.zeros(len(classes), 0, dtype=t.long)).argmax(-1, keepdim=True)
        return first.repeat(1, n_tokens)

    fails(tests.test_greedy_image_tokens, wrong)


def test_regenerate_replace_only_fails():
    def wrong(model, classes, tokens, position, code, uniforms, temperature=1.0):
        out = tokens.clone()
        out[t.arange(len(tokens)), t.as_tensor(position).expand(len(tokens))] = t.as_tensor(code).expand(len(tokens))
        return out

    fails(tests.test_regenerate_with_patch, wrong)


def test_regenerate_without_forcing_fails():
    def wrong(model, classes, tokens, position, code, uniforms, temperature=1.0):
        return tokens.clone()

    fails(tests.test_regenerate_with_patch, wrong)


def test_regenerate_from_old_tokens_fails():
    def wrong(model, classes, tokens, position, code, uniforms, temperature=1.0):
        out = tokens.clone()
        position = t.as_tensor(position).expand(len(tokens))
        out[t.arange(len(tokens)), position] = t.as_tensor(code).expand(len(tokens))
        for i in range(tokens.shape[1]):
            new = S.pick_token(S.next_token_logits(model, classes, tokens[:, :i]), uniforms[:, i], temperature)  # conditions on the OLD prefix
            out[:, i] = t.where(position < i, new, out[:, i])
        return out

    fails(tests.test_regenerate_with_patch, wrong)


def test_outside_changes_counts_channels_fails():
    fails(tests.test_outside_patch_changes, lambda a, b, m, th=0.3: ((b - a).abs() > th).float().sum(1).mul(~m.bool()).flatten(-2).sum(-1))


def test_outside_changes_counts_inside_fails():
    fails(tests.test_outside_patch_changes, lambda a, b, m, th=0.3: (((b - a).abs().amax(-3) > th) & m.bool()).flatten(-2).sum(-1))


def test_iou_ignores_colour_fails():
    def wrong(image, truth, colour):
        x = (image + 1) / 2
        predicted = (x.amax(1) - x.amin(1)) > 0.5
        union, inter = (predicted | truth).flatten(-2).sum(-1), (predicted & truth).flatten(-2).sum(-1)
        return inter / union.clamp(min=1)

    fails(tests.test_object_mask_iou, wrong)


def test_iou_dice_fails():
    def wrong(image, truth, colour):
        predicted = utils.colour_masks(image, colour)
        return 2 * (predicted & truth).flatten(-2).sum(-1) / (predicted.flatten(-2).sum(-1) + truth.flatten(-2).sum(-1)).clamp(min=1)

    fails(tests.test_object_mask_iou, wrong)


def test_transfusion_fully_causal_fails():
    fails(tests.test_transfusion_mask, lambda n_text, n_image: t.ones(n_text + n_image, n_text + n_image).tril().bool())


def test_transfusion_fully_bidirectional_fails():
    fails(tests.test_transfusion_mask, lambda n_text, n_image: t.ones(n_text + n_image, n_text + n_image).bool())


def test_transfusion_loss_unweighted_fails():
    fails(tests.test_transfusion_loss, lambda text, image, lam: text.mean() + image.mean())
    fails(tests.test_transfusion_loss, lambda text, image, lam: text.sum() + lam * image.sum())


def test_offset_attention_wrong_diagonal_fails():
    fails(tests.test_offset_attention, lambda w: t.stack([w.diagonal(offset=o, dim1=-2, dim2=-1).mean() for o in range(1, w.shape[-1])]))


def test_offset_attention_sum_fails():
    fails(tests.test_offset_attention, lambda w: t.stack([w.diagonal(offset=-o, dim1=-2, dim2=-1).sum() for o in range(1, w.shape[-1])]))
