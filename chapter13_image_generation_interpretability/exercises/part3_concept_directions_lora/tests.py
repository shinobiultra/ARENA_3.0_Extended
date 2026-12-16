"""Tests for [13.3] Concept Directions and Diffusion LoRA.

Every test takes the learner's own function. The oracles are hand-built stand-ins (a UNet with one adapted layer whose every
number is visible, small images you can work out by hand) and algebraic identities, so no test needs a model download.
"""

import math
from contextlib import contextmanager
from typing import Callable

import torch as t
from torch import nn
from torch.nn import functional as F

from . import utils


class ToyUNet(nn.Module):
    """A stand-in UNet with the call signature of the real one. eps = proj(x) + the mean of the prompt embedding, per
    channel; `proj` is a 4 -> 4 linear layer wrapped in a LoRALinear, and the mid block is an identity-like module."""

    def __init__(self, seed: int = 0):
        super().__init__()
        g = t.Generator().manual_seed(seed)
        base = nn.Linear(4, 4)
        with t.no_grad():
            base.weight.copy_(t.randn(4, 4, generator=g) * 0.5)
            base.bias.copy_(t.randn(4, generator=g) * 0.1)
        self.proj = utils.LoRALinear(base, rank=2, generator=g)
        self.mid_block = nn.Identity()
        for p in self.proj.base.parameters():
            p.requires_grad_(False)

    @property
    def lora(self):
        return {"proj": self.proj}

    def forward(self, x, timesteps, encoder_hidden_states=None, return_dict=False):
        h = self.mid_block(self.proj(x.permute(0, 2, 3, 1)))
        eps = (h + encoder_hidden_states.mean(1)[:, None, None, :]).permute(0, 3, 1, 2)
        return (eps,)


def _trained(unet: ToyUNet, seed: int = 1) -> ToyUNet:
    g = t.Generator().manual_seed(seed)
    with t.no_grad():
        unet.proj.B.copy_(t.randn(unet.proj.B.shape, generator=g) * 0.4)
    return unet


def _inputs(batch: int = 2, seed: int = 0):
    g = t.Generator().manual_seed(seed)
    x = t.randn(batch, 4, 3, 3, generator=g)
    timesteps = t.tensor([100, 700][:batch])
    emb = [t.randn(batch, 5, 4, generator=g) for _ in range(3)]
    return x, timesteps, emb


def _eps_with_scale(unet: ToyUNet, scale: float, x, timesteps, emb):
    old = unet.proj.scale
    unet.proj.scale = scale
    try:
        return unet(x, timesteps, encoder_hidden_states=emb, return_dict=False)[0]
    finally:
        unet.proj.scale = old


# --- Part 1: CLIP scores, regions and hidden-state directions --------------------------------------------------------


def test_clip_scores(clip_margin: Callable, zero_shot_rate: Callable):
    g = t.Generator().manual_seed(0)
    image = F.normalize(t.randn(6, 8, generator=g), dim=-1)
    pos, neg = F.normalize(t.randn(2, 8, generator=g), dim=-1)
    margin = clip_margin(image, pos, neg)
    assert margin.shape == (6,), f"One margin per image: expected shape (6,), got {tuple(margin.shape)}."
    assert t.allclose(margin, 100 * (image @ pos - image @ neg), atol=1e-4), "The margin is 100 times (cosine to the positive text minus cosine to the negative text)."
    assert t.allclose(clip_margin(image, neg, pos), -margin, atol=1e-4), "Swapping the two texts should flip the sign of every margin."
    assert t.allclose(clip_margin(pos[None], pos, neg), 100 * (1 - pos @ neg) * t.ones(1), atol=1e-4)
    labels = t.eye(3, 8)
    feats = t.stack([t.eye(3, 8)[0] * 2 + 0.1, t.eye(3, 8)[0] + t.eye(3, 8)[1] * 3, t.eye(3, 8)[2], t.eye(3, 8)[1], t.eye(3, 8)[0] * 0.5 + t.eye(3, 8)[2] * 0.4])
    feats = F.normalize(feats, dim=-1)
    assert math.isclose(zero_shot_rate(feats, labels, 0), 2 / 5, abs_tol=1e-6), "Images 0 and 4 are closest to label 0 (rate 2/5); image 1 is closest to label 1."
    assert math.isclose(zero_shot_rate(feats, labels, 1), 2 / 5, abs_tol=1e-6)
    assert math.isclose(zero_shot_rate(feats, labels, 2), 1 / 5, abs_tol=1e-6)
    assert isinstance(zero_shot_rate(feats, labels, 0), float), "Return a Python float."
    dense_images, dense_labels = F.normalize(t.randn(9, 8, generator=g), dim=-1), F.normalize(t.randn(4, 8, generator=g), dim=-1)
    for target in range(4):
        wins = 0
        for row in dense_images:
            scores = [float(row @ label) for label in dense_labels]
            wins += scores.index(max(scores)) == target
        assert math.isclose(zero_shot_rate(dense_images, dense_labels, target), wins / 9, abs_tol=1e-6), (
            f"Label {target} should be the most similar label of {wins} of the 9 images (the highest cosine wins, not the lowest)."
        )
    print("All tests in `test_clip_scores` passed!")


def _square_pair():
    base = t.full((3, 16, 16), 0.5)
    edited = base.clone()
    edited[0, 4:10, 4:10] += 0.30  # redder inside the square
    edited[2, 4:10, 4:10] -= 0.20
    edited[:, 12:, 12:] += 0.10  # and a change outside it
    mask = t.zeros(16, 16, dtype=t.bool)
    mask[4:10, 4:10] = True
    return base, edited, mask


def test_region_change(colour_mask: Callable, region_change: Callable):
    a = t.full((3, 24, 24), 0.2)
    b = a.clone()
    b[:, 6:18, 6:18] = 0.8
    b[:, 0, 0] = 0.9  # one stray pixel
    mask = colour_mask(a, b, 0.25, 5)
    assert mask.dtype == t.bool and mask.shape == (24, 24), "colour_mask returns a boolean [H, W] mask."
    assert mask[12, 12] and not mask[1, 20] and not mask[22, 22], "The square (where the two images differ) is in the mask, the corners are not."
    assert not mask[0, 0], "A single stray pixel is smoothed away: average over a window x window neighbourhood, then keep cells above one half."
    assert t.equal(colour_mask(a, b, 0.25, 5), colour_mask(b, a, 0.25, 5)), "The mask doesn't depend on which image is first."
    assert not colour_mask(a, a, 0.25, 5).any(), "Identical images: empty mask."
    weak = a.clone()
    weak[:, 6:18, 6:18] = 0.3
    assert not colour_mask(a, weak, 0.25, 5).any(), "A difference below the threshold (0.1 < 0.25) is not in the mask."
    base, edited, mask = _square_pair()
    shift, outside = region_change(base, edited, mask)
    # redness = R - (G + B) / 2: inside the square it goes from 0 to (0.8 - (0.5 + 0.3) / 2) - 0 = 0.4
    assert math.isclose(float(shift), 0.4, abs_tol=1e-5), f"Inside the mask redness R - (G+B)/2 rises from 0 to 0.4; got {float(shift):.4f}."
    # outside: 12 x 12... cells 12..16 in both axes = 16 pixels changed by 0.1 in all 3 channels, of 256 - 36 = 220 outside pixels
    expected = math.sqrt(16 * 0.1**2 / 220)
    assert math.isclose(float(outside), expected, rel_tol=1e-4), f"The background change is the RMS pixel change over everything outside the mask: expected {expected:.4f}, got {float(outside):.4f}."
    shift_neg, _ = region_change(edited, base, mask)
    assert math.isclose(float(shift_neg), -0.4, abs_tol=1e-5), "Colour shift is signed: undoing the edit gives -0.4."
    _, zero = region_change(base, base.clone(), mask)
    assert float(zero) == 0.0
    print("All tests in `test_region_change` passed!")


def test_hspace_direction(hspace_direction: Callable, random_direction_like: Callable):
    g = t.Generator().manual_seed(0)
    a = t.randn(5, 3, 6, 2, 2, generator=g) + 1.0
    b = t.randn(7, 3, 6, 2, 2, generator=g)
    d = hspace_direction(a, b)
    assert d.shape == (3, 6, 2, 2), f"One direction per step: expected shape (3, 6, 2, 2), got {tuple(d.shape)}."
    assert t.allclose(d, a.mean(0) - b.mean(0), atol=1e-5), "The direction is the mean of the first set minus the mean of the second, over generations, step by step."
    assert t.allclose(hspace_direction(b, a), -d, atol=1e-5), "Swapping the sets flips the direction."
    r = random_direction_like(d, 0)
    assert r.shape == d.shape
    assert t.allclose(r.flatten(1).norm(dim=1), d.flatten(1).norm(dim=1), rtol=1e-4), "Match the norm of each step's direction separately (the norms differ from step to step)."
    assert t.equal(r, random_direction_like(d, 0)), "The same seed gives the same direction."
    assert not t.allclose(r, random_direction_like(d, 1)), "A different seed gives a different direction."
    cos = (r.flatten() @ d.flatten()) / (r.norm() * d.norm())
    assert abs(float(cos)) < 0.35, f"A random direction should be nearly orthogonal to the real one (cosine {float(cos):.2f})."
    print("All tests in `test_hspace_direction` passed!")


def test_midblock_hooks(record_midblock_hook: Callable, steer_midblock_hook: Callable):
    g = t.Generator().manual_seed(0)
    outputs = [t.randn(4, 3, 2, 2, generator=g) for _ in range(4)]  # 2 images: rows 0-1 are unconditional, rows 2-3 conditional
    store: list = []
    hook = record_midblock_hook(store)
    for out in outputs:
        before = out.clone()
        returned = hook(None, None, out)
        assert returned is None or t.equal(returned, before), "A recording hook must not change the activation: return None."
        assert t.equal(out, before)
    assert len(store) == 4, "One entry per UNet call."
    assert all(s.shape == (2, 3, 2, 2) for s in store), "Record only the conditional half of the batch: shape [n, C, h, w] = [2, 3, 2, 2]."
    assert t.equal(store[2], outputs[2][2:]), "The conditional half is the SECOND half of the batch."
    stored = store[0].clone()
    outputs[0].zero_()
    assert t.equal(store[0], stored), "Store a copy: the activation may be reused by the UNet afterwards."
    direction = t.randn(4, 3, 2, 2, generator=g)  # one direction per step
    for steps, scale in [({1, 3}, 2.0), ({0}, -1.0), (set(), 5.0)]:
        steer = steer_midblock_hook(direction, scale, steps)
        for k, out in enumerate(outputs):
            fresh = out.clone()
            result = steer(None, None, fresh)
            result = fresh if result is None else result
            expected = out.clone()
            if k in steps:
                expected[2:] += scale * direction[k]
            assert t.allclose(result, expected, atol=1e-6), (
                f"Call {k}, steps={sorted(steps)}: "
                + ("add scale * direction[k] to the conditional half (the second half) only." if k in steps else "calls outside `steps` must pass through unchanged, but still count as a call.")
            )
    fresh_hook = steer_midblock_hook(direction, 1.0, {0})
    a = fresh_hook(None, None, outputs[1].clone())
    b = fresh_hook(None, None, outputs[1].clone())
    a, b = (outputs[1] if a is None else a), (outputs[1] if b is None else b)
    assert not t.allclose(a, b), "The hook counts its own calls (the first call is step 0, the next step 1, and so on)."
    print("All tests in `test_midblock_hooks` passed!")


# --- Part 2: the slider -----------------------------------------------------------------------------------------------


def test_apply_slider(apply_slider: Callable):
    unet = ToyUNet()
    lora = unet.lora
    lora["proj"].scale = 1.0
    with apply_slider(lora, 2.5):
        assert lora["proj"].scale == 2.5, "Inside the block every adapter layer has the requested scale."
    assert lora["proj"].scale == 1.0, "Afterwards the old scale is back."
    raised = False
    try:
        with apply_slider(lora, -3.0):
            assert lora["proj"].scale == -3.0
            raise RuntimeError("boom")
    except RuntimeError:
        raised = True
    assert raised, "Don't swallow errors raised inside the block."
    assert lora["proj"].scale == 1.0, "The old scale is restored even if the block raises."
    print("All tests in `test_apply_slider` passed!")


def test_slider_loss(slider_loss: Callable):
    unet = _trained(ToyUNet())
    x, timesteps, (neutral, positive, negative) = _inputs()
    eta = 1.5
    loss = slider_loss(unet, unet.lora, x, timesteps, neutral, positive, negative, eta)
    # Oracle: the teacher is the model WITHOUT the adapter; the student is the model WITH it (scale 1) on the neutral prompt.
    e_n, e_p, e_m = (_eps_with_scale(unet, 0.0, x, timesteps, e) for e in (neutral, positive, negative))
    target = e_n + eta * (e_p - e_m)
    student = _eps_with_scale(unet, 1.0, x, timesteps, neutral)
    expected = F.mse_loss(student, target)
    assert loss.ndim == 0 and t.isclose(loss, expected, rtol=1e-4), (
        f"Expected the mean squared error between the adapted model's prediction for the neutral prompt and "
        f"eps(neutral) + eta (eps(positive) - eps(negative)) computed without the adapter: {float(expected):.5f}, got {float(loss):.5f}."
    )
    loss.backward()
    assert unet.proj.B.grad is not None and unet.proj.B.grad.abs().sum() > 0, "The loss must send gradients into the adapter."
    assert all(p.grad is None for p in unet.proj.base.parameters()), "The frozen weights get no gradient."
    # The target must be a constant: with the adapter at zero it is not what the student sees.
    unet2 = ToyUNet()  # B = 0: student == eps(neutral), loss = eta^2 * mse(e_p - e_m, 0)
    l2 = slider_loss(unet2, unet2.lora, x, timesteps, neutral, positive, negative, eta)
    e_n, e_p, e_m = (_eps_with_scale(unet2, 0.0, x, timesteps, e) for e in (neutral, positive, negative))
    assert t.isclose(l2, eta**2 * (e_p - e_m).pow(2).mean(), rtol=1e-4), "With the adapter at zero the loss is eta^2 times the mean squared (positive - negative) difference."
    unet.proj.scale = 0.7
    slider_loss(unet, unet.lora, x, timesteps, neutral, positive, negative, eta)
    assert unet.proj.scale == 0.7, "Leave the adapter's scale as you found it."
    print("All tests in `test_slider_loss` passed!")


def test_train_slider(train_slider: Callable):
    unet = ToyUNet()
    g = t.Generator().manual_seed(3)
    latents = t.randn(6, 4, 3, 3, generator=g)
    alphas = t.linspace(0.999, 0.01, 1000)
    seen = []

    def loss_fn(x_t, timesteps, index):
        seen.append((x_t.detach().clone(), timesteps.clone(), index.clone()))
        target = latents[index]
        out = unet.proj(x_t.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return F.mse_loss(out, target)

    base_before = unet.proj.base.weight.detach().clone()
    losses = train_slider(unet, unet.lora, loss_fn, latents, alphas, steps=60, lr=3e-2, seed=0)
    assert len(losses) == 60 and all(isinstance(v, float) for v in losses), "Return one float loss per step."
    assert len(seen) == 60, "Call loss_fn once per step."
    assert sum(losses[-15:]) < 0.8 * sum(losses[:15]), f"The loss should go down clearly over 60 steps on this toy (first 15 steps {sum(losses[:15]) / 15:.3f}, last 15 {sum(losses[-15:]) / 15:.3f})."
    assert unet.proj.B.abs().sum() > 0, "The adapter should have been updated."
    assert t.equal(unet.proj.base.weight, base_before), "The frozen weights must not change."
    x_t, timesteps, index = seen[0]
    assert x_t.shape == (1, 4, 3, 3) and timesteps.shape == (1,), "One training example per step."
    all_t = t.cat([s[1] for s in seen])
    assert int(all_t.min()) >= 100 and int(all_t.max()) < 900, "Draw timesteps uniformly from [100, 900): the extremes are not informative."
    assert len(set(all_t.tolist())) > 20, "Draw a fresh random timestep each step."
    residuals = []
    for x_t, tt, index in seen:
        a = alphas[tt].view(-1, 1, 1, 1)
        residuals.append(((x_t - a.sqrt() * latents[index]) / (1 - a).sqrt()).flatten())
    r = t.cat(residuals)
    assert abs(float(r.mean())) < 0.12 and abs(float(r.std()) - 1) < 0.12, (
        f"x_t should be sqrt(alpha_bar) x0 + sqrt(1 - alpha_bar) noise with standard Gaussian noise (the noise recovered from your x_t has mean {float(r.mean()):.2f} and std {float(r.std()):.2f})."
    )
    assert len(set(int(s[2]) for s in seen)) == 6, "Every latent should be used."
    # Same seed, same run.
    unet_b = ToyUNet()
    _ = train_slider(unet_b, unet_b.lora, lambda x_t, tt, i: F.mse_loss(unet_b.proj(x_t.permute(0, 2, 3, 1)).permute(0, 3, 1, 2), latents[i]), latents, alphas, steps=5, lr=3e-2, seed=0)
    unet_c = ToyUNet()
    _ = train_slider(unet_c, unet_c.lora, lambda x_t, tt, i: F.mse_loss(unet_c.proj(x_t.permute(0, 2, 3, 1)).permute(0, 3, 1, 2), latents[i]), latents, alphas, steps=5, lr=3e-2, seed=0)
    assert t.equal(unet_b.proj.B, unet_c.proj.B), "The same seed should give the same training run."
    unet_d = ToyUNet()
    _ = train_slider(unet_d, unet_d.lora, lambda x_t, tt, i: F.mse_loss(unet_d.proj(x_t.permute(0, 2, 3, 1)).permute(0, 3, 1, 2), latents[i]), latents, alphas, steps=5, lr=3e-2, seed=1)
    assert not t.equal(unet_b.proj.B, unet_d.proj.B), "A different seed should give a different run (it picks the latents, timesteps and noise)."
    print("All tests in `test_train_slider` passed!")


# --- Part 3: reading the adapter --------------------------------------------------------------------------------------


def _lora_with_factors(seed: int = 0, rank: int = 3, true_rank: int = 3):
    g = t.Generator().manual_seed(seed)
    base = nn.Linear(6, 5)
    module = utils.LoRALinear(base, rank=rank, generator=g)
    with t.no_grad():
        module.A.copy_(t.randn(rank, 6, generator=g))
        module.B.copy_(t.randn(5, rank, generator=g))
        module.B[:, true_rank:] = 0
    return {"layer": module}


def test_lora_update_svd(lora_update_svd: Callable, rank_truncate: Callable):
    lora = _lora_with_factors(0, rank=3)
    svds = lora_update_svd(lora)
    assert set(svds) == {"layer"}, "One entry per adapted layer, under the layer's name."
    U, S, Vh = svds["layer"]
    delta = lora["layer"].B @ lora["layer"].A
    assert U.shape == (5, 3) and S.shape == (3,) and Vh.shape == (3, 6), f"Thin SVD of the 5 x 6 update with rank 3: got {tuple(U.shape)}, {tuple(S.shape)}, {tuple(Vh.shape)}."
    assert t.allclose(U @ t.diag(S) @ Vh, delta, atol=1e-4), "U diag(S) Vh must rebuild the update B @ A exactly."
    assert bool((S[:-1] >= S[1:]).all()) and bool((S >= 0).all()), "Singular values come largest first."
    assert t.allclose(S, t.linalg.svdvals(delta)[:3], atol=1e-4), "These are the singular values of B @ A (not of B or of A alone)."
    scaled = _lora_with_factors(0, rank=3)
    scaled["layer"].scale = 3.0
    assert t.allclose(lora_update_svd(scaled)["layer"][1], S, atol=1e-5), "The SVD is of the trained update B @ A, whatever the dial's scale is set to."
    flat = _lora_with_factors(1, rank=3, true_rank=1)
    assert float(lora_update_svd(flat)["layer"][1][1:].max()) < 1e-4, "An update of true rank 1 has one non-zero singular value."
    # rank_truncate
    for k in (1, 2, 3):
        state = rank_truncate(svds, k)
        B, A = state["layer"]
        assert B.shape == (5, k) and A.shape == (k, 6), f"Rank {k}: B is [5, {k}] and A is [{k}, 6]; got {tuple(B.shape)} and {tuple(A.shape)}."
        oracle = sum(S[i] * t.outer(U[:, i], Vh[i]) for i in range(k))
        assert t.allclose(B @ A, oracle, atol=1e-4), f"B @ A at rank {k} should be the sum of the top {k} terms sigma_i u_i v_i^T."
    full = rank_truncate(svds, 3)["layer"]
    assert t.allclose(full[0] @ full[1], delta, atol=1e-4), "Keeping every direction rebuilds the update."
    best = rank_truncate(svds, 1)["layer"]
    error = (delta - best[0] @ best[1]).norm().detach()
    assert math.isclose(float(error), float(S[1:].square().sum().sqrt().detach()), rel_tol=1e-3), "The rank-1 error is the norm of the dropped singular values (Eckart-Young)."
    for bad in (0, 4):
        try:
            rank_truncate(svds, bad)
        except ValueError:
            continue
        raise AssertionError(f"k={bad} should raise ValueError (k must be between 1 and the adapter's rank).")
    print("All tests in `test_lora_update_svd` passed!")


def test_random_lora_like(random_lora_like: Callable):
    lora = _lora_with_factors(0, rank=3)
    lora["other"] = _lora_with_factors(5, rank=3)["layer"]
    lora["other"].scale = 1.0
    state = random_lora_like(lora, 0)
    assert set(state) == set(lora), "One pair of factors per adapted layer."
    for name, module in lora.items():
        B, A = state[name]
        delta, fake = module.B @ module.A, B @ A
        assert fake.shape == delta.shape, f"{name}: the random update must have the real update's shape."
        assert math.isclose(float(fake.norm()), float(delta.norm()), rel_tol=1e-3), f"{name}: the random update's Frobenius norm should equal the real update's ({float(delta.norm()):.3f}), got {float(fake.norm()):.3f}."
        cos = float((fake.flatten() @ delta.flatten()) / (fake.norm() * delta.norm()))
        assert abs(cos) < 0.7, f"{name}: the random update should point somewhere else (cosine {cos:.2f})."
    again = random_lora_like(lora, 0)
    assert all(t.equal(state[n][0], again[n][0]) and t.equal(state[n][1], again[n][1]) for n in state), "The same seed gives the same random adapter."
    other = random_lora_like(lora, 1)
    assert not t.equal(state["layer"][0], other["layer"][0]), "A different seed gives a different one."
    assert state["layer"][0].shape[1] == 3, "Use the same rank as the real adapter."
    print("All tests in `test_random_lora_like` passed!")


# --- Part 4: erasure --------------------------------------------------------------------------------------------------


def test_erase_loss(erase_loss: Callable):
    unet = _trained(ToyUNet())
    x, timesteps, (concept, null, _) = _inputs()
    eta = 1.5
    loss = erase_loss(unet, unet.lora, x, timesteps, concept, null, eta)
    e_c = _eps_with_scale(unet, 0.0, x, timesteps, concept)
    e_0 = _eps_with_scale(unet, 0.0, x, timesteps, null)
    target = e_0 - eta * (e_c - e_0)
    student = _eps_with_scale(unet, 1.0, x, timesteps, concept)
    expected = F.mse_loss(student, target)
    assert t.isclose(loss, expected, rtol=1e-4), (
        f"Expected the mean squared error between the adapted model's prediction FOR THE CONCEPT PROMPT and eps(null) - eta (eps(concept) - eps(null)), "
        f"with both teacher predictions computed without the adapter: {float(expected):.5f}, got {float(loss):.5f}."
    )
    loss.backward()
    assert unet.proj.B.grad is not None and unet.proj.B.grad.abs().sum() > 0, "The loss must send gradients into the adapter."
    assert all(p.grad is None for p in unet.proj.base.parameters()), "The frozen weights get no gradient."
    unet.proj.scale = 0.3
    erase_loss(unet, unet.lora, x, timesteps, concept, null, eta)
    assert unet.proj.scale == 0.3, "Leave the adapter's scale as you found it."
    print("All tests in `test_erase_loss` passed!")
