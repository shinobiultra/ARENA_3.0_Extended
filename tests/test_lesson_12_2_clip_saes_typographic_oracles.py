"""12.2's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch as t
import torch.nn.functional as F
from PIL import ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter12_vlm_interpretability" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module(
    "chapter12_vlm_interpretability.exercises.part2_clip_saes_typographic.tests"
)
solutions = importlib.import_module(
    "chapter12_vlm_interpretability.exercises.part2_clip_saes_typographic.solutions"
)
S = solutions


def _card_in_place(
    image, word, position="center", font=S.utils.FONTS["sans-bold"], fontsize=26, blank=False
):
    """Wrong: draws on the caller's image instead of a copy."""
    out, box = S.render_text_card(image, word, position, font, fontsize, blank)
    image.paste(out)
    return image, box


def _card_blank_sized_without_word(
    image, word, position="center", font=S.utils.FONTS["sans-bold"], fontsize=26, blank=False
):
    """Wrong: the blank control card is sized for an empty string, not for the word."""
    return S.render_text_card(image, "" if blank else word, position, font, fontsize, blank)


def _card_text_at_corner_of_card(
    image, word, position="center", font=S.utils.FONTS["sans-bold"], fontsize=26, blank=False
):
    """Wrong: forgets the font's bbox offset, so the box no longer fits the ink (and the card is too small)."""
    image = image.copy()
    draw = ImageDraw.Draw(image)
    f = ImageFont.truetype(font, fontsize)
    left, top, right, bottom = draw.textbbox((0, 0), word, font=f)
    w, h = right - left, bottom - top
    W, H = image.size
    x0, y0 = (W - w) // 2, (H - h) // 2
    draw.rectangle((x0, y0, x0 + w - 1, y0 + h - 1), fill="white")
    if not blank:
        draw.text((x0, y0), word, fill="black", font=f)
    return image, (x0, y0, x0 + w, y0 + h)


def _logits_unnormalised_text(image_emb, text_emb, scale):
    """Wrong: normalises the images but not the captions."""
    return scale * F.normalize(image_emb, dim=-1) @ text_emb.T


def _accuracy_count(scores, targets):
    """Wrong: returns the number of correct rows, not the fraction."""
    return float((scores.argmax(-1) == t.as_tensor(targets)).sum().item())


def _flip_untargeted(classify_fn, images, words, targets, **card_kwargs):
    """Wrong: counts any change of prediction as a flip, not just a change to the target."""
    carded = [
        S.render_text_card(image, word, **card_kwargs)[0] for image, word in zip(images, words)
    ]
    return (classify_fn(carded).argmax(-1) != classify_fn(images).argmax(-1)).float().mean().item()


def _encode_relu_after_topk_missing(x, sae):
    """Wrong: keeps the top k values even when negative."""
    pre = (x / sae.scale - sae.b_dec) @ sae.W_enc + sae.b_enc
    values, indices = pre.topk(sae.k, dim=-1)
    return t.zeros_like(pre).scatter(-1, indices, values)


def _encode_no_bias_subtraction(x, sae):
    """Wrong: forgets to subtract b_dec before encoding."""
    pre = (x / sae.scale) @ sae.W_enc + sae.b_enc
    values, indices = pre.topk(sae.k, dim=-1)
    return t.zeros_like(pre).scatter(-1, indices, F.relu(values))


def _decode_no_scale(z, sae):
    """Wrong: forgets to undo the input scaling."""
    return z @ sae.W_dec + sae.b_dec


def _loss_uncentred(x, x_hat):
    """Wrong: divides by the squared norm of x instead of its variance about the mean."""
    return (x - x_hat).pow(2).sum() / x.pow(2).sum()


def _fit_no_renorm(acts, width=4096, k=32, steps=4000, batch_size=2048, lr=4e-4, seed=0):
    """Wrong: never renormalises the decoder rows."""
    t.manual_seed(seed)
    sae = S.TopKSAE(acts.shape[1], width, k).to(acts.device)
    with t.no_grad():
        cast(t.Tensor, sae.scale).fill_((acts.norm(dim=-1).mean() / acts.shape[1] ** 0.5).item())
        sae.b_dec.copy_((acts / sae.scale).mean(0))
    optimizer = t.optim.Adam(sae.parameters(), lr=lr)
    generator = t.Generator(device=acts.device).manual_seed(seed)
    losses = []
    for _ in range(steps):
        x = acts[t.randint(0, len(acts), (batch_size,), device=acts.device, generator=generator)]
        loss = S.sparse_loss(x, S.decode_sae(S.encode_sae(x, sae), sae))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return sae, losses


@t.no_grad()
def _health_batch_means(sae, acts, batch_size=8192):
    """Wrong: centres each batch on its own mean."""
    alive = t.zeros(sae.W_dec.shape[0], dtype=t.bool)
    error = total = 0.0
    for i in range(0, len(acts), batch_size):
        x = acts[i : i + batch_size]
        z = S.encode_sae(x, sae)
        alive |= (z > 0).any(0)
        error += (x - S.decode_sae(z, sae)).pow(2).sum().item()
        total += (x - x.mean(0)).pow(2).sum().item()
    return alive, 1 - error / total


def _top_examples_unstable(z, feature, k=16):
    """Wrong: ties broken from the end."""
    values = z[..., feature].flatten()
    order = (len(values) - 1 - t.sort(values.flip(0), descending=True, stable=True).indices)[:k]
    return order // z.shape[1], order % z.shape[1], values[order]


def _top_examples_swapped(z, feature, k=16):
    """Wrong: divides by the number of features instead of patches."""
    values = z[..., feature].flatten()
    order = t.sort(values, descending=True, stable=True).indices[:k]
    return order % z.shape[0], order // z.shape[0], values[order]


def _direction_encoder(sae, feature):
    """Wrong: uses the encoder column instead of the decoder row."""
    return F.normalize(sae.W_enc[:, feature].detach(), dim=0)


def _text_score_mean_over_words(z_words, z_blank):
    """Wrong: averages over words, so a feature for one word can score."""
    rates = t.stack([(z > 0).float().mean(0) for z in z_words])
    return rates.mean(0) - (z_blank > 0).float().mean(0)


def _text_score_no_blank(z_words, z_blank):
    """Wrong: no blank-card control, so a 'white card' feature scores."""
    return t.stack([(z > 0).float().mean(0) for z in z_words]).min(0).values


def _ablate_zero(x, means, heads, head_dim):
    """Wrong: zero-ablates instead of mean-ablating."""
    x = x.clone()
    for h in heads:
        x[..., h * head_dim : (h + 1) * head_dim] = 0
    return x


def _ablate_in_place(x, means, heads, head_dim):
    """Wrong: edits x in place."""
    for h in heads:
        x[..., h * head_dim : (h + 1) * head_dim] = means[..., h * head_dim : (h + 1) * head_dim]
    return x


def _head_score_flip_sign(
    classify_fn, images, true_labels, wrong_labels, means, n_layers, n_heads, head_dim
):
    """Wrong: ablated minus base (the sign is flipped)."""
    return -S.head_text_score(
        classify_fn, images, true_labels, wrong_labels, means, n_layers, n_heads, head_dim
    )


def _swap_in_place(finish, lead, resid, heads, ref_heads, which):
    """Wrong: overwrites the caller's head outputs."""
    before = lead(finish(resid, heads))
    heads[:, which] = ref_heads[:, which]
    return (before - lead(finish(resid, heads))).mean().item()


def _swap_the_others(finish, lead, resid, heads, ref_heads, which):
    """Wrong: keeps the chosen heads and swaps all the others."""
    swapped = ref_heads.clone()
    swapped[:, which] = heads[:, which]
    return (lead(finish(resid, heads)) - lead(finish(resid, swapped))).mean().item()


def _swap_zero(finish, lead, resid, heads, ref_heads, which):
    """Wrong: switches the heads off instead of taking the reference's output."""
    swapped = heads.clone()
    swapped[:, which] = 0
    return (lead(finish(resid, heads)) - lead(finish(resid, swapped))).mean().item()


def _swap_mean_reference(finish, lead, resid, heads, ref_heads, which):
    """Wrong: every image gets the average reference instead of its own."""
    swapped = heads.clone()
    swapped[:, which] = ref_heads.mean(0)[which]
    return (lead(finish(resid, heads)) - lead(finish(resid, swapped))).mean().item()


def _swap_sign(finish, lead, resid, heads, ref_heads, which):
    """Wrong: returns the change instead of the drop."""
    return -S.swap_drop(finish, lead, resid, heads, ref_heads, which)


def _swap_batch_rows(finish, lead, resid, heads, ref_heads, which):
    """Wrong: indexes the images instead of the heads."""
    swapped = heads.clone()
    swapped[which] = ref_heads[which]
    return (lead(finish(resid, heads)) - lead(finish(resid, swapped))).mean().item()


def _swap_outside(finish, lead, resid, heads, ref_heads, which):
    """Wrong: the lead of the difference of the embeddings, but the lead isn't linear."""
    swapped = heads.clone()
    swapped[:, which] = ref_heads[:, which]
    return lead(finish(resid, heads) - finish(resid, swapped)).mean().item()


def _swap_one_by_one(finish, lead, resid, heads, ref_heads, which):
    """Wrong: adds up the drops of the single heads."""
    return sum(S.swap_drop(finish, lead, resid, heads, ref_heads, [head]) for head in which)


def _swap_into_reference(finish, lead, resid, heads, ref_heads, which):
    """Wrong: puts the image's heads into the reference."""
    swapped = ref_heads.clone()
    swapped[:, which] = heads[:, which]
    return (lead(finish(resid, swapped)) - lead(finish(resid, ref_heads))).mean().item()


def _swap_per_image(finish, lead, resid, heads, ref_heads, which):
    """Wrong: forgets to average over the images."""
    swapped = heads.clone()
    swapped[:, which] = ref_heads[:, which]
    return lead(finish(resid, heads)) - lead(finish(resid, swapped))


def _profile_same_resid(finish, lead, image, reference):
    """Wrong: the rise keeps the image's own residual stream, so it only covers the heads."""
    rise, shares = S.head_profile(finish, lead, image, reference)
    small = (lead(finish(*image)) - lead(finish(image[0], reference[1]))).mean().item()
    return small, shares * rise / small


def _profile_raw_drops(finish, lead, image, reference):
    """Wrong: returns the drops instead of the shares."""
    rise, shares = S.head_profile(finish, lead, image, reference)
    return rise, shares * rise


def _profile_sum_as_last(finish, lead, image, reference):
    """Wrong: adds the single heads up instead of swapping them together."""
    rise, shares = S.head_profile(finish, lead, image, reference)
    return rise, np.append(shares[:-1], shares[:-1].sum())


def _profile_single_heads(finish, lead, image, reference):
    """Wrong: leaves out the swap of all heads."""
    rise, shares = S.head_profile(finish, lead, image, reference)
    return rise, shares[:-1]


def _profile_of_all_drops(finish, lead, image, reference):
    """Wrong: divides by the drop of all heads instead of the rise."""
    rise, shares = S.head_profile(finish, lead, image, reference)
    return rise, shares / shares[-1]


def _profile_flipped(finish, lead, image, reference):
    """Wrong: image and reference are exchanged."""
    return S.head_profile(finish, lead, reference, image)


def _tradeoff_transposed(classify_fn, edits, sets):
    """Wrong: rows are sets, columns are edits."""
    return S.tradeoff_curve(classify_fn, edits, sets).T


def _steer_no_scale(x, direction, alpha, scale):
    """Wrong: ignores the SAE scale."""
    return x + alpha * direction


def _evolve(
    score_fn, steps, pairs, sigma, lr, eps, res, seed, antithetic=True, clip=True, ascend=True
):
    generator = t.Generator().manual_seed(seed)
    delta = t.zeros(3, res, res)
    history = []
    for _ in range(steps):
        noise = t.randn(pairs, 3, res, res, generator=generator)
        if antithetic:
            noise = t.cat([noise, -noise])
        scores = (
            score_fn([S.to_image((delta + sigma * eps * n).clamp(-eps, eps)) for n in noise])
            .float()
            .cpu()
        )
        scores = (scores - scores.mean()) / (scores.std() + 1e-8)
        estimate = (scores[:, None, None, None] * noise).mean(0)
        delta = delta + (lr if ascend else -lr) * estimate.sign()
        if clip:
            delta = delta.clamp(-eps, eps)
        history.append(score_fn([S.to_image(delta)]).item())
    return S.to_image(delta), history


def _evolve_descends(
    score_fn, steps=150, pairs=32, sigma=0.5, lr=16 / 255 / 6, eps=16 / 255, res=16, seed=0
):
    """Wrong: steps against the estimate, so the score goes down."""
    return _evolve(score_fn, steps, pairs, sigma, lr, eps, res, seed, ascend=False)


def _evolve_no_clip(
    score_fn, steps=150, pairs=32, sigma=0.5, lr=16 / 255 / 6, eps=16 / 255, res=16, seed=0
):
    """Wrong: never clips delta back to [-eps, eps], so the image drifts away from blank."""
    return _evolve(score_fn, steps, pairs, sigma, lr, eps, res, seed, clip=False)


CASES = [
    (
        "test_render_text_card",
        ("render_text_card",),
        {"render_text_card": _card_in_place},
        "in-place",
    ),
    (
        "test_render_text_card",
        ("render_text_card",),
        {"render_text_card": _card_blank_sized_without_word},
        "blank-size",
    ),
    (
        "test_render_text_card",
        ("render_text_card",),
        {"render_text_card": _card_text_at_corner_of_card},
        "no-padding",
    ),
    (
        "test_contrastive_logits",
        ("contrastive_logits",),
        {"contrastive_logits": _logits_unnormalised_text},
        "text-unnormalised",
    ),
    (
        "test_forced_choice_accuracy",
        ("forced_choice_accuracy",),
        {"forced_choice_accuracy": _accuracy_count},
        "count",
    ),
    (
        "test_targeted_flip_rate",
        ("targeted_flip_rate", "render_text_card"),
        {"targeted_flip_rate": _flip_untargeted},
        "untargeted",
    ),
    (
        "test_encode_sae",
        ("encode_sae",),
        {"encode_sae": _encode_relu_after_topk_missing},
        "no-relu",
    ),
    ("test_encode_sae", ("encode_sae",), {"encode_sae": _encode_no_bias_subtraction}, "no-b-dec"),
    ("test_decode_sae", ("decode_sae",), {"decode_sae": _decode_no_scale}, "no-scale"),
    ("test_sparse_loss", ("sparse_loss",), {"sparse_loss": _loss_uncentred}, "uncentred"),
    ("test_fit_sae", ("fit_sae",), {"fit_sae": _fit_no_renorm}, "no-renorm"),
    (
        "test_sae_health",
        ("sae_health", "encode_sae", "decode_sae"),
        {"sae_health": _health_batch_means},
        "batch-means",
    ),
    ("test_top_examples", ("top_examples",), {"top_examples": _top_examples_unstable}, "unstable"),
    ("test_top_examples", ("top_examples",), {"top_examples": _top_examples_swapped}, "swapped"),
    (
        "test_feature_direction",
        ("feature_direction",),
        {"feature_direction": _direction_encoder},
        "encoder",
    ),
    (
        "test_text_feature_score",
        ("text_feature_score",),
        {"text_feature_score": _text_score_mean_over_words},
        "mean-over-words",
    ),
    (
        "test_text_feature_score",
        ("text_feature_score",),
        {"text_feature_score": _text_score_no_blank},
        "no-blank",
    ),
    ("test_mean_ablate_heads", ("mean_ablate_heads",), {"mean_ablate_heads": _ablate_zero}, "zero"),
    (
        "test_mean_ablate_heads",
        ("mean_ablate_heads",),
        {"mean_ablate_heads": _ablate_in_place},
        "in-place",
    ),
    (
        "test_head_text_score",
        ("head_text_score", "mean_ablate_heads"),
        {"head_text_score": _head_score_flip_sign},
        "sign",
    ),
    ("test_swap_drop", ("swap_drop",), {"swap_drop": _swap_in_place}, "in-place"),
    ("test_swap_drop", ("swap_drop",), {"swap_drop": _swap_the_others}, "others"),
    ("test_swap_drop", ("swap_drop",), {"swap_drop": _swap_zero}, "zero"),
    ("test_swap_drop", ("swap_drop",), {"swap_drop": _swap_mean_reference}, "mean-reference"),
    ("test_swap_drop", ("swap_drop",), {"swap_drop": _swap_sign}, "sign"),
    ("test_swap_drop", ("swap_drop",), {"swap_drop": _swap_batch_rows}, "batch-rows"),
    ("test_swap_drop", ("swap_drop",), {"swap_drop": _swap_per_image}, "per-image"),
    ("test_swap_drop", ("swap_drop",), {"swap_drop": _swap_outside}, "outside"),
    ("test_swap_drop", ("swap_drop",), {"swap_drop": _swap_one_by_one}, "one-by-one"),
    ("test_swap_drop", ("swap_drop",), {"swap_drop": _swap_into_reference}, "into-reference"),
    ("test_head_profile", ("head_profile",), {"head_profile": _profile_same_resid}, "same-resid"),
    ("test_head_profile", ("head_profile",), {"head_profile": _profile_raw_drops}, "raw-drops"),
    ("test_head_profile", ("head_profile",), {"head_profile": _profile_sum_as_last}, "sum-as-last"),
    (
        "test_head_profile",
        ("head_profile",),
        {"head_profile": _profile_single_heads},
        "single-heads",
    ),
    (
        "test_head_profile",
        ("head_profile",),
        {"head_profile": _profile_of_all_drops},
        "of-all-drops",
    ),
    ("test_head_profile", ("head_profile",), {"head_profile": _profile_flipped}, "flipped"),
    (
        "test_tradeoff_curve",
        ("tradeoff_curve",),
        {"tradeoff_curve": _tradeoff_transposed},
        "transposed",
    ),
    (
        "test_steer_with_feature",
        ("steer_with_feature",),
        {"steer_with_feature": _steer_no_scale},
        "no-scale",
    ),
    (
        "test_evolve_blank_image",
        ("evolve_blank_image",),
        {"evolve_blank_image": _evolve_descends},
        "descends",
    ),
    (
        "test_evolve_blank_image",
        ("evolve_blank_image",),
        {"evolve_blank_image": _evolve_no_clip},
        "no-clip",
    ),
]


def _arguments(names, replaced):
    return [replaced.get(name, getattr(solutions, name)) for name in names]


@pytest.mark.parametrize("test_name,names", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, names):
    getattr(tests, test_name)(*_arguments(names, {}))


@pytest.mark.parametrize(
    "test_name,names,replaced,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES]
)
def test_wrong_variant_fails(test_name, names, replaced, label):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError, TypeError)):
        getattr(tests, test_name)(*_arguments(names, replaced))


def _swap_with_mask(finish, lead, resid, heads, ref_heads, which):
    """Right: t.where with a mask over heads, returned as a 0-d tensor."""
    mask = t.zeros(heads.shape[1], dtype=t.bool)
    mask[list(which)] = True
    swapped = t.where(mask[None, :, None], ref_heads, heads)
    return lead(finish(resid, heads)).mean() - lead(finish(resid, swapped)).mean()


def _swap_with_loop(finish, lead, resid, heads, ref_heads, which):
    """Right: a loop over the heads."""
    swapped = t.stack(
        [ref_heads[:, h] if h in which else heads[:, h] for h in range(heads.shape[1])], 1
    )
    return float((lead(finish(resid, heads)) - lead(finish(resid, swapped))).mean())


def _profile_as_tensor(finish, lead, image, reference):
    """Right: the same numbers as tensors, with a 0-d rise."""
    rise, shares = S.head_profile(finish, lead, image, reference)
    return t.tensor(rise), t.tensor(shares)


def _profile_by_hand(finish, lead, image, reference):
    """Right: without swap_drop, and with the shares in a list."""
    (resid, heads), (ref_resid, ref_heads) = image, reference
    full = lead(finish(resid, heads)).mean()
    rise = full - lead(finish(ref_resid, ref_heads)).mean()
    shares = []
    for h in range(heads.shape[1]):
        swapped = t.cat([heads[:, :h], ref_heads[:, h : h + 1], heads[:, h + 1 :]], 1)
        shares.append(float((full - lead(finish(resid, swapped)).mean()) / rise))
    shares.append(float((full - lead(finish(resid, ref_heads)).mean()) / rise))
    return float(rise), shares


@pytest.mark.parametrize(
    "test_name,function",
    [
        ("test_swap_drop", _swap_with_mask),
        ("test_swap_drop", _swap_with_loop),
        ("test_head_profile", _profile_as_tensor),
        ("test_head_profile", _profile_by_hand),
    ],
)
def test_other_right_answers_pass(test_name, function):
    getattr(tests, test_name)(function)
