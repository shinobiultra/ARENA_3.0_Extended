"""Tests for [13.2] Denoising-Time Causal Patching.

Every test takes the learner's own function. The oracles are hand-built stand-ins (a denoiser whose output you can
compute by hand, a UNet whose every number is visible) and algebraic identities, so no test needs a model download.
"""

import re
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Callable

import torch as t
from torch import nn

from . import utils


@contextmanager
def raises(error, match=None):
    """Like pytest.raises, without needing pytest in the learner's environment."""
    try:
        yield
    except error as e:
        if match is not None and not re.search(match, str(e)):
            raise AssertionError(f"expected the error message to match {match!r}, got {str(e)!r}") from e
    else:
        raise AssertionError(f"expected {error.__name__}")


# --- A stand-in denoiser: its answer is the rendered image of its label, read from a hookable site -----------------


class EchoDenoiser(nn.Module):
    """Ignores the noisy image. Writes the rendered label (RGB) plus one junk channel into site `b`, and answers with
    the RGB channels of that site. So patching site `b` at the last call changes the answer exactly; site `a` is
    never read; and an earlier call is forgotten, because the next call starts again from the label."""

    layer_names = ("a", "b")

    def __init__(self):
        super().__init__()
        self.sites = nn.ModuleDict({"a": nn.Identity(), "b": nn.Identity()})

    def patch_layer(self, name: str) -> nn.Module:
        return self.sites[name]

    def forward(self, noisy: t.Tensor, steps: t.Tensor, labels: t.Tensor) -> t.Tensor:
        image, _ = utils.render_object_world(labels)
        junk = t.full_like(image[:, :1], 0.5)
        self.sites["a"](image)
        site_b = self.sites["b"](t.cat([image, junk], dim=1))
        return site_b[:, :3]


def _labels(*rows):
    return t.tensor(rows, dtype=t.long)


# --- Part 1 ----------------------------------------------------------------------------------------------------------


def test_register_activation_cache(register_activation_cache: Callable):
    model = EchoDenoiser()
    cache = utils.ActivationCache(values={})
    handles = register_activation_cache(model, cache)
    assert len(handles) == 2, "Register one hook per layer in model.layer_names and return the handles."
    labels = _labels([0, 0, 0, 0])
    for step in (3, 5):
        cache.step = step
        model(t.zeros(1, 3, 16, 16), t.tensor([step]), labels)
    assert set(cache.values) == {(3, "a"), (3, "b"), (5, "a"), (5, "b")}, (
        f"Each entry needs both coordinates, (step, layer name): got keys {sorted(cache.values)}."
    )
    expected, _ = utils.render_object_world(labels)
    assert t.equal(cache.values[(5, "a")], expected), "The cached activation of site `a` should be the rendered image."
    assert cache.values[(3, "b")].shape == (1, 4, 16, 16), "Site `b` has four channels."
    # A cached tensor must be a copy: later in-place edits of the activation must not change it.
    stored = cache.values[(3, "a")].clone()
    probe = model.sites["a"]
    x = t.ones(1, 3, 16, 16, requires_grad=True)
    cache.step = 3
    probe(x)
    assert not cache.values[(3, "a")].requires_grad, "Detach what you cache: a cache shouldn't hold an autograd graph."
    x.detach().fill_(7.0)
    assert t.equal(cache.values[(3, "a")], t.ones(1, 3, 16, 16)), "Clone what you cache: it was changed in place afterwards."
    assert not t.equal(cache.values[(3, "a")], stored)
    for handle in handles:
        handle.remove()
    cache.values.clear()
    model(t.zeros(1, 3, 16, 16), t.tensor([1]), labels)
    assert not cache.values, "Removing the handles should stop the caching."
    print("All tests in `test_register_activation_cache` passed!")


def test_make_activation_replacement_hook(make_activation_replacement_hook: Callable):
    g = t.Generator().manual_seed(0)
    donor, recipient = t.randn(2, 4, 6, 6, generator=g), t.randn(2, 4, 6, 6, generator=g)
    donor_before, recipient_before = donor.clone(), recipient.clone()
    mask = t.zeros(2, 6, 6, dtype=t.bool)
    mask[0, 1:3, 2:5] = True
    mask[1, 4:, :2] = True
    channels = t.tensor([0, 2])
    hook = make_activation_replacement_hook(donor, channels, mask)
    out = hook(None, None, recipient)
    assert out.shape == recipient.shape, "The hook must return an activation of the recipient's shape."
    assert t.equal(recipient, recipient_before) and t.equal(donor, donor_before), (
        "Don't modify the recipient's activation or the donor's in place: return a new tensor."
    )
    inside = mask[:, None].expand(-1, 2, -1, -1)
    assert t.equal(out[:, channels][inside], donor[:, channels][inside]), "Inside the mask, the chosen channels take the donor's values."
    assert t.equal(out[:, channels][~inside], recipient[:, channels][~inside]), "Outside the mask the chosen channels stay the recipient's."
    other = t.tensor([1, 3])
    assert t.equal(out[:, other], recipient[:, other]), "Channels you didn't choose must stay the recipient's everywhere, inside the mask too."
    everything = make_activation_replacement_hook(donor, None, mask)(None, None, recipient)
    assert t.equal(everything[mask[:, None].expand_as(everything)], donor[mask[:, None].expand_as(donor)]), "channels=None means every channel."
    assert t.equal(everything[~mask[:, None].expand_as(everything)], recipient[~mask[:, None].expand_as(recipient)])
    shared = make_activation_replacement_hook(donor, channels, mask[0])(None, None, recipient)
    assert t.equal(shared[:, channels][:, :, mask[0]], donor[:, channels][:, :, mask[0]]), "A [H, W] mask applies to every image in the batch."
    print("All tests in `test_make_activation_replacement_hook` passed!")


def _hand_schedule():
    return utils.make_schedule(n_steps=utils.N_STEPS)


def test_denoise_trajectory(denoise_trajectory: Callable):
    model = EchoDenoiser()
    schedule = _hand_schedule()
    labels = _labels([0, 0, 0, 0], [1, 2, 1, 1])
    noise = t.randn(2, 3, 16, 16, generator=t.Generator().manual_seed(1))
    clean, mask = utils.render_object_world(labels)
    image = denoise_trajectory(model, labels, noise, schedule)
    assert image.shape == noise.shape and t.allclose(image, clean, atol=1e-5), (
        "This stand-in denoiser answers with the rendered label whatever the noise, so the final image is that render."
    )
    again = denoise_trajectory(model, labels, noise, schedule)
    assert t.equal(image, again), "Sampling is deterministic: no fresh noise inside the loop."
    assert not any(m._forward_hooks for m in model.modules()), "Remove every hook you register, also the cache's."

    # The cache records every step of the trajectory.
    cache = utils.ActivationCache(values={})
    denoise_trajectory(model, labels, noise, schedule, cache=cache)
    assert set(cache.values) == {(k, name) for k in range(1, utils.N_STEPS + 1) for name in model.layer_names}, (
        "With a cache, every (step, layer) of the eight calls should be recorded."
    )
    assert not any(m._forward_hooks for m in model.modules()), "Remove the cache's hooks when the loop ends."

    # A patch at one step: only that call's site is changed, so only a patch at the LAST call (step 1) reaches the image.
    donor_cache = utils.ActivationCache(values={})
    donor_labels = _labels([1, 1, 1, 0], [0, 0, 0, 1])
    denoise_trajectory(model, donor_labels, noise, schedule, cache=donor_cache)
    donor_image, _ = utils.render_object_world(donor_labels)
    for step in range(1, utils.N_STEPS + 1):
        patch = utils.ActivationPatch(layer="b", step=step, donor=donor_cache.values[(step, "b")], mask=mask)
        out = denoise_trajectory(model, labels, noise, schedule, patch=patch)
        if step == 1:
            inside = mask[:, None].expand_as(out)
            assert t.allclose(out[inside], donor_image[inside], atol=1e-5), "A patch at the last call should write the donor into the masked region."
            assert t.allclose(out[~inside], clean[~inside], atol=1e-5), "...and leave the rest of the image alone."
        else:
            assert t.allclose(out, clean, atol=1e-5), (
                f"A patch at step {step} should be forgotten (the next call starts from the label again), so the image is unchanged. "
                "Is the hook still installed on later calls?"
            )
    unread = utils.ActivationPatch(layer="a", step=1, donor=donor_cache.values[(1, "a")], mask=mask)
    assert t.allclose(denoise_trajectory(model, labels, noise, schedule, patch=unread), clean, atol=1e-5), "Site `a` is never read by the answer."

    # The update rule, on a model whose prediction ignores its label: x0-prediction is 0.5, one call at a time.
    class Constant(nn.Module):
        layer_names = ("a",)

        def patch_layer(self, name):
            return nn.Identity()

        def forward(self, noisy, steps, labels):
            return t.full_like(noisy, 0.5)

    x = t.full((1, 3, 2, 2), 0.2)
    got = denoise_trajectory(Constant(), _labels([0, 0, 0, 0]), x, schedule)
    assert t.allclose(got, t.full_like(x, 0.5)), "The last call returns the model's prediction of the clean image."
    steps_run = []

    class Recorder(Constant):
        def forward(self, noisy, steps, labels):
            steps_run.append((int(steps[0]), noisy.clone()))
            return t.full_like(noisy, 0.5)

    denoise_trajectory(Recorder(), _labels([0, 0, 0, 0]), x, schedule)
    assert [s for s, _ in steps_run] == list(range(utils.N_STEPS, 0, -1)), "Call the model at steps 8, 7, ..., 1, in that order."
    a8, a7 = schedule.alpha_bars[8], schedule.alpha_bars[7]
    eps = (x - a8.sqrt() * 0.5) / (1 - a8).sqrt()
    expected_x7 = a7.sqrt() * 0.5 + (1 - a7).sqrt() * eps
    assert t.allclose(steps_run[1][1], expected_x7, atol=1e-6), (
        "After a call at step k, move to step k-1 with the deterministic update "
        "x_{k-1} = sqrt(abar_{k-1}) x0_pred + sqrt(1 - abar_{k-1}) eps_pred, where eps_pred = (x_k - sqrt(abar_k) x0_pred) / sqrt(1 - abar_k)."
    )
    print("All tests in `test_denoise_trajectory` passed!")


def test_regional_causal_metric(regional_causal_metric: Callable):
    clean = t.zeros(2, 3, 4, 4)
    clean[:, :, 1:3, 1:3] = 1.0
    mask = t.zeros(2, 4, 4, dtype=t.bool)
    mask[:, 1:3, 1:3] = True
    corrupt = -t.ones_like(clean)
    recovery, outside = regional_causal_metric(clean, corrupt, corrupt.clone(), mask)
    assert recovery.shape == (2,) and outside.shape == (2,), "Return one recovery and one outside change per image."
    assert t.allclose(recovery, t.zeros(2)), "The unpatched corrupt image has recovery 0 by definition."
    assert t.allclose(outside, t.zeros(2)), "...and changed nothing outside the region."
    patched = corrupt.clone()
    patched[:, :, 1:3, 1:3] = 1.0
    recovery, outside = regional_causal_metric(clean, corrupt, patched, mask)
    assert t.allclose(recovery, t.ones(2)) and t.allclose(outside, t.zeros(2)), "Copying the clean region is recovery 1 with no outside change."
    halfway = corrupt.clone()
    halfway[:, :, 1:3, 1:3] = 0.0
    recovery, _ = regional_causal_metric(clean, corrupt, halfway, mask)
    assert t.allclose(recovery, t.full((2,), 0.75)), (
        "Halfway between corrupt (-1) and clean (+1) inside the region leaves a quarter of the squared error: recovery 0.75."
    )
    worse = corrupt.clone()
    worse[:, :, 1:3, 1:3] = -3.0
    recovery, _ = regional_causal_metric(clean, corrupt, worse, mask)
    assert (recovery < 0).all(), "A patch that moves the region away from the clean answer has negative recovery."
    spill = patched.clone()
    spill[0, :, 0, :] = 1.0
    _, outside = regional_causal_metric(clean, corrupt, spill, mask)
    assert t.isclose(outside[0], (t.tensor(4.0) * 4 / 12).sqrt()) and outside[1] == 0, (
        "Outside change is the RMS difference between patched and corrupt over the pixels outside the region, per image."
    )
    mixed_clean = clean.clone()
    mixed_clean[1] = 0.0
    mixed_clean[1, :, 1:3, 1:3] = 0.5
    recovery, _ = regional_causal_metric(mixed_clean, corrupt, patched, mask)
    assert t.isclose(recovery[0], t.tensor(1.0)) and t.isclose(recovery[1], t.tensor(1 - (0.5**2) / (1.5**2))), (
        "Each image is calibrated against its own corrupt error, not the batch's."
    )
    print("All tests in `test_regional_causal_metric` passed!")


def test_causal_patch_sweep(causal_patch_sweep: Callable, denoise_trajectory: Callable, regional_causal_metric: Callable):
    model = EchoDenoiser()
    schedule = _hand_schedule()
    clean_labels = _labels([0, 0, 0, 0], [1, 1, 1, 1])
    corrupt_labels = _labels([1, 2, 1, 1], [0, 0, 0, 0])
    noise = t.randn(2, 3, 16, 16, generator=t.Generator().manual_seed(2))
    result = causal_patch_sweep(model, clean_labels, corrupt_labels, noise, schedule)
    recovery = result["recovery"]
    assert recovery.shape == (2, utils.N_STEPS, 2), f"Expect recovery of shape [layers, steps, images] = (2, 8, 2), got {tuple(recovery.shape)}."
    expected = t.zeros(2, utils.N_STEPS, 2)
    expected[1, 0] = 1.0  # site `b`, step 1 (index 0): the only patch the answer can see
    assert t.allclose(recovery, expected, atol=1e-4), (
        "For this stand-in the only patch that matters is site `b` at step 1, with recovery 1; every other (layer, step) is 0. "
        f"Got per-layer, per-step mean recovery:\n{recovery.mean(-1)}"
    )
    assert result["best"] == ("b", 1), f"The best location is the (layer, step) with the highest mean recovery: expected ('b', 1), got {result['best']}."
    controls = result["controls"]
    for name in ("unpatched", "wrong_region", "wrong_time", "shuffled_donor", "pixel_copy"):
        assert name in controls, f"Missing control {name!r}; the controls are {sorted(controls)}."
        assert controls[name].shape == (2,), f"Control {name!r} should have one recovery per image."
    assert t.allclose(controls["unpatched"], t.zeros(2)), "The unpatched control has recovery 0."
    assert t.allclose(controls["pixel_copy"], t.ones(2)), "Copying the clean pixels into the region is recovery 1."
    assert t.allclose(controls["wrong_time"], t.zeros(2), atol=1e-4), "The mirror step (8) is forgotten by the next call here: recovery 0."
    assert (controls["wrong_region"] < 0.05).all(), "A patch in a displaced region doesn't recover the target region."
    assert (controls["shuffled_donor"] < 0.9).all(), "A donor from other labels shouldn't recover what the right donor does."
    print("All tests in `test_causal_patch_sweep` passed!")


# --- Part 3 ----------------------------------------------------------------------------------------------------------


def test_make_center_mask(make_center_mask: Callable):
    mask = make_center_mask(8, 8, fraction=0.5)
    assert mask.dtype == t.bool and mask.shape == (8, 8), "Return a boolean [height, width] mask."
    assert mask.sum() == 16, f"A fraction of 0.5 of an 8 x 8 grid selects a 4 x 4 square, i.e. 16 cells, got {int(mask.sum())}."
    assert mask[2:6, 2:6].all() and mask.sum() == mask[2:6, 2:6].sum(), "The square should be centred: rows 2-5 and columns 2-5."
    assert make_center_mask(64, 64, fraction=0.25).sum() == 16 * 16, "On 64 x 64, a fraction 0.25 is a 16 x 16 square."
    rect = make_center_mask(6, 10, fraction=0.5)
    assert rect.sum() == 3 * 5 and rect[1:4, 2:7].all(), "The fraction applies to height and width separately."
    assert make_center_mask(5, 5, fraction=0.01).sum() == 1, "Always select at least one cell."
    for bad in (0.0, 1.0, -0.2):
        with raises(ValueError):
            make_center_mask(8, 8, fraction=bad)
    print("All tests in `test_make_center_mask` passed!")


def test_apply_latent_patch(apply_latent_patch: Callable):
    g = t.Generator().manual_seed(0)
    recipient, donor = t.randn(1, 4, 8, 8, generator=g), t.randn(1, 4, 8, 8, generator=g)
    before = recipient.clone()
    mask = t.zeros(8, 8, dtype=t.bool)
    mask[2:6, 2:6] = True
    out = apply_latent_patch(recipient, donor, mask)
    assert t.equal(recipient, before), "Don't change the recipient in place."
    assert t.equal(out[..., mask], donor[..., mask]), "Inside the mask the patched latent is the donor's (all four channels)."
    assert t.equal(out[..., ~mask], recipient[..., ~mask]), "Outside the mask the complement must be bit-exact the recipient's."
    half = apply_latent_patch(recipient, donor, mask, mix=0.5)
    assert t.allclose(half[..., mask], 0.5 * (recipient + donor)[..., mask]), "With mix 0.5 the region is halfway between recipient and donor."
    assert t.equal(half[..., ~mask], recipient[..., ~mask]), "A mix doesn't change the complement either."
    assert t.equal(apply_latent_patch(recipient, donor, mask, mix=0.0), recipient), "Mix 0 is no patch."
    with raises(ValueError):
        apply_latent_patch(recipient, donor, mask, mix=1.5)
    print("All tests in `test_apply_latent_patch` passed!")


def test_apply_random_latent_patch(apply_random_latent_patch: Callable):
    g = t.Generator().manual_seed(0)
    recipient = t.randn(1, 4, 16, 16, generator=g)
    donor = 3.0 + 2.0 * t.randn(1, 4, 16, 16, generator=g)
    mask = t.zeros(16, 16, dtype=t.bool)
    mask[4:12, 4:12] = True
    out = apply_random_latent_patch(recipient, donor, mask, seed=0)
    assert t.equal(out[..., ~mask], recipient[..., ~mask]), "Outside the mask the latent stays the recipient's."
    region, donor_region = out[..., mask], donor[..., mask]
    assert abs(region.mean() - donor_region.mean()) < 0.35 and abs(region.std() - donor_region.std()) < 0.35, (
        "The random patch should have the donor region's mean and standard deviation: "
        f"got {region.mean():.2f} and {region.std():.2f}, wanted {donor_region.mean():.2f} and {donor_region.std():.2f}."
    )
    assert not t.allclose(region, donor_region), "It is random: it must not copy the donor."
    assert t.equal(out, apply_random_latent_patch(recipient, donor, mask, seed=0)), "The same seed gives the same patch."
    assert not t.equal(out, apply_random_latent_patch(recipient, donor, mask, seed=1)), "A different seed gives a different patch."
    # Zero variance within each channel makes this exact for any legitimate random draw.
    levels = t.tensor([0.0, 10.0, 20.0, 30.0])[None, :, None, None]
    separated = levels.expand_as(donor).clone()
    separated[..., ~mask] = -100.0
    out = apply_random_latent_patch(recipient, separated, mask, seed=2)
    t.testing.assert_close(
        out[..., mask], separated[..., mask], msg="estimate the masked donor moments separately for each channel"
    )
    print("All tests in `test_apply_random_latent_patch` passed!")


def test_calibrated_recovery(calibrated_recovery: Callable):
    assert calibrated_recovery(2.0, 6.0, 2.0) == 0.0, "The unpatched recipient scores 0."
    assert calibrated_recovery(2.0, 6.0, 6.0) == 1.0, "The donor scores 1."
    assert calibrated_recovery(2.0, 6.0, 4.0) == 0.5, "Halfway is 0.5."
    assert calibrated_recovery(2.0, 6.0, 8.0) == 1.5, "Past the donor is above 1."
    assert calibrated_recovery(6.0, 2.0, 4.0) == 0.5, "It also works when the donor's score is lower than the recipient's."
    t_out = calibrated_recovery(t.tensor([0.0, 1.0]), t.tensor([4.0, 3.0]), t.tensor([1.0, 2.0]))
    assert t.allclose(t_out, t.tensor([0.25, 0.5])), "It should work elementwise on tensors too."
    print("All tests in `test_calibrated_recovery` passed!")


def test_unet_block_patch_hook(unet_block_patch_hook: Callable):
    g = t.Generator().manual_seed(0)
    donor, recipient = t.randn(2, 3, 4, 4, generator=g), t.randn(2, 3, 4, 4, generator=g)
    latent_mask = t.zeros(8, 8, dtype=t.bool)
    latent_mask[2:6, 2:6] = True  # a centred square at the latent's 8 x 8 resolution
    hook = unet_block_patch_hook(donor, latent_mask)
    out = hook(None, None, recipient)
    assert out.shape == recipient.shape, "Return an activation of the block output's shape."
    inner = t.zeros(4, 4, dtype=t.bool)
    inner[1:3, 1:3] = True  # the same square at the block's 4 x 4 resolution
    assert t.equal(out[..., inner], donor[..., inner]), "At the block's resolution the mask is the same centred square; take the donor there."
    assert t.equal(out[..., ~inner], recipient[..., ~inner]), "Everywhere else the block's output stays the recipient's."
    wrapped = hook(None, None, (recipient, "skip"))
    assert isinstance(wrapped, tuple) and wrapped[1] == "skip" and t.equal(wrapped[0], out), "A block that returns a tuple: patch the first item, keep the rest."
    assert t.equal(recipient, recipient.clone()) and not t.equal(donor, recipient), "The recipient's activation is untouched."
    print("All tests in `test_unet_block_patch_hook` passed!")


# --- A tiny stand-in for Stable Diffusion's UNet and scheduler, with every number visible ---------------------------


class StubScheduler:
    """DDIM-like: the update is latents - noise, so the trajectory is easy to follow by hand."""

    def set_timesteps(self, count, device=None):
        self.timesteps = t.arange(count - 1, -1, -1)

    def scale_model_input(self, sample, timestep):
        return sample

    def step(self, noise, timestep, sample, eta=0.0, return_dict=False):
        assert eta == 0.0 and return_dict is False, "Call the scheduler with eta=0.0 and return_dict=False."
        return (sample - noise,)


class StubUNet(nn.Module):
    """Predicts noise 1 for the unconditional half of the batch and 2 for the conditional half (when it gets the
    embeddings in the order [unconditional, conditional]); its `mid_block` is the module a block patch hooks."""

    def __init__(self):
        super().__init__()
        self.mid_block = nn.Identity()
        self.calls = []

    def forward(self, sample, timestep, encoder_hidden_states=None, return_dict=False):
        assert encoder_hidden_states is not None and encoder_hidden_states.tolist() == [[[1.0]], [[2.0]]], (
            "Classifier-free guidance batches the embeddings as [unconditional, conditional]; pass `prompt_embeds` through unchanged."
        )
        self.calls.append(int(timestep))
        batch = sample.shape[0] // 2
        noise = t.cat([t.ones(batch, *sample.shape[1:]), 2 * t.ones(batch, *sample.shape[1:])])
        marker = self.mid_block(noise[:, :1])  # the "block output", batch [2, 1, H, W], which a block patch changes
        return (marker.expand_as(noise),)


def _stub_trajectory(run_sd15_latent_trajectory, **kwargs):
    unet = StubUNet()
    embeds = t.tensor([[[1.0]], [[2.0]]])
    return unet, run_sd15_latent_trajectory(unet, StubScheduler(), embeds, t.zeros(1, 4, 2, 2), num_inference_steps=3, **kwargs)


def test_run_sd15_latent_trajectory(run_sd15_latent_trajectory: Callable):
    SD15Patch = utils.SD15Patch
    unet, plain = _stub_trajectory(run_sd15_latent_trajectory, guidance_scale=3.0)
    # noise = uncond + 3 * (cond - uncond) = 1 + 3 * (2 - 1) = 4, and each of 3 steps subtracts it.
    assert len(plain.latents) == 4, f"Return the initial latent and the latent after each of 3 steps: 4 states, got {len(plain.latents)}."
    for i, latent in enumerate(plain.latents):
        assert t.equal(latent, t.full((1, 4, 2, 2), -4.0 * i)), (
            f"State {i} should be {-4.0 * i} everywhere: guided noise = uncond + scale * (cond - uncond) = 4 per step. Got {latent.flatten()[:1].tolist()}."
        )
    assert plain.timesteps == (2, 1, 0), "Report the scheduler's timesteps."
    assert unet.calls == [2, 1, 0], "One UNet call per step, at the scheduler's timesteps in order."

    donor = tuple(t.full((1, 4, 2, 2), 10.0 * i) for i in range(4))
    mask = t.tensor([[True, False], [False, False]])
    patch = SD15Patch(step=1, kind="latent", donor=donor[1], mask=mask)
    _, patched = _stub_trajectory(run_sd15_latent_trajectory, guidance_scale=3.0, patch=patch)
    assert t.equal(patched.latents[0], plain.latents[0]) and t.equal(patched.latents[1], plain.latents[1]), "Steps before the patch are unchanged."
    assert t.equal(patched.latents[-1][:, :, 0, 0], t.full((1, 4), 10.0 - 8.0)), (
        "A latent patch at step 1 replaces the masked cell with the donor's state (10) BEFORE the UNet call, then two more steps of -4 follow: 2."
    )
    assert t.equal(patched.latents[-1][:, :, 1, 1], t.full((1, 4), -12.0)), "The cells outside the mask follow the recipient's own trajectory."
    assert t.equal(patch.donor, donor[1]), "Don't modify the donor."

    two_cells = t.tensor([[True, True], [False, False]])
    random_patch = SD15Patch(step=1, kind="random", donor=donor[1] + t.randn(1, 4, 2, 2), mask=two_cells, seed=3)
    _, randomised = _stub_trajectory(run_sd15_latent_trajectory, guidance_scale=3.0, patch=random_patch)
    assert t.equal(randomised.latents[-1][:, :, 1, 1], t.full((1, 4), -12.0)), "A random patch also leaves the outside alone."
    assert not t.equal(randomised.latents[-1][:, :, 0, 0], plain.latents[-1][:, :, 0, 0]), "A random patch changes the masked cells."

    # A block patch replaces the block's output (here the marker is the noise) at every call from its step on.
    block_donor = tuple(t.full((2, 1, 2, 2), 7.0) for _ in range(3))
    unet2 = StubUNet()
    block_patch = SD15Patch(step=1, kind="block", donor=block_donor, mask=t.ones(2, 2, dtype=t.bool), block=unet2.mid_block)
    blocked = run_sd15_latent_trajectory(unet2, StubScheduler(), t.tensor([[[1.0]], [[2.0]]]), t.zeros(1, 4, 2, 2), num_inference_steps=3, guidance_scale=3.0, patch=block_patch)
    assert not unet2.mid_block._forward_hooks, "Remove the block hook after the call it patches."
    assert t.equal(blocked.latents[1], plain.latents[1]), "Steps before the block patch are unchanged."
    assert t.equal(blocked.latents[2], t.full((1, 4, 2, 2), -4.0 - 7.0)), "A block patch at step 1 makes the UNet answer 7 (the donor's block output) at that call: -4 - 7."
    assert t.equal(blocked.latents[3], t.full((1, 4, 2, 2), -4.0 - 14.0)), "...and it is held on every later call too (from step 1 on): -11 - 7."

    # Resuming from a cached state gives the same result as running from the start.
    resumed = run_sd15_latent_trajectory(
        StubUNet(), StubScheduler(), t.tensor([[[1.0]], [[2.0]]]), plain.latents[1], num_inference_steps=3, guidance_scale=3.0, first_step=1, patch=patch
    )
    assert t.equal(resumed.latents[-1], patched.latents[-1]), "first_step=k with the state at step k should reproduce the full run's patched result."
    assert len(resumed.latents) == 3, "From first_step=1 return the starting state and the two later states."
    with raises(ValueError):
        run_sd15_latent_trajectory(StubUNet(), StubScheduler(), t.tensor([[[1.0]], [[2.0]]]), t.zeros(1, 4, 2, 2), num_inference_steps=1)
    print("All tests in `test_run_sd15_latent_trajectory` passed!")


class StubClip:
    """Returns logits_per_image = [image brightness x text-index weight]: the text order must be [donor, recipient]."""

    def __call__(self, **inputs):
        brightness = inputs["pixel_values"].flatten(1).mean(1)
        logits = t.stack([brightness * 3.0, brightness * 1.0], dim=1)  # column 0: the first text, column 1: the second
        return SimpleNamespace(logits_per_image=logits)


class StubProcessor:
    def __call__(self, text, images, return_tensors, padding):
        assert list(text) == ["donor text", "recipient text"], "Pass the texts as [donor_text, recipient_text], in that order."
        return SimpleNamespace(
            to=lambda device: {"pixel_values": t.stack([t.full((3, 2, 2), float(i)) for i in images]), "input_ids": t.zeros(2, 1)}
        )


def test_clip_donor_margins(clip_donor_margins: Callable):
    margins = clip_donor_margins(StubClip(), StubProcessor(), [1, 2, 4], donor_text="donor text", recipient_text="recipient text", device="cpu")
    assert margins.shape == (3,), "Return one margin per image."
    assert t.allclose(margins, t.tensor([2.0, 4.0, 8.0])), "The margin is the logit of the donor text minus the logit of the recipient text: (3 - 1) x brightness."
    print("All tests in `test_clip_donor_margins` passed!")


# --- Part 4 ----------------------------------------------------------------------------------------------------------


def test_step_similarity(step_similarity: Callable):
    base = t.zeros(1, 4, 4, 4)
    base[0, 0] = 1.0
    states = (base, base.clone(), 2 * base, -base, base.clone())
    mask = t.ones(4, 4, dtype=t.bool)
    sims = step_similarity(states, mask, max_gap=2)
    assert sims.shape == (2,), "Return one similarity per gap, gaps 1 to max_gap."
    # gap 1: cos(s0, s1) = 1, cos(s1, s2) = 1, cos(s2, s3) = -1, cos(s3, s4) = -1; mean 0
    assert abs(float(sims[0])) < 1e-6, f"The mean cosine similarity of consecutive states is (1 + 1 - 1 - 1) / 4 = 0, got {float(sims[0])}."
    # gap 2: cos(s0, s2) = 1, cos(s1, s3) = -1, cos(s2, s4) = 1; mean 1/3
    assert abs(float(sims[1]) - 1 / 3) < 1e-6, f"Gap 2: (1 - 1 + 1) / 3, got {float(sims[1])}."
    half = t.zeros(1, 4, 4, 4)
    half[0, :, :2, :2] = 1.0
    quarter_mask = t.zeros(4, 4, dtype=t.bool)
    quarter_mask[2:, 2:] = True
    noisy = (half, t.where(quarter_mask[None, None], t.full_like(half, 5.0), half))
    assert abs(float(step_similarity(noisy, quarter_mask, max_gap=1)[0]) - 0.0) < 1e-6, "Only the masked region counts: there one state is all 0 and the other all 5."
    print("All tests in `test_step_similarity` passed!")


# --- Bonus -----------------------------------------------------------------------------------------------------------


def test_speciation_noise_level(speciation_noise_level: Callable):
    # Two classes at +-a along one axis plus a small variance elsewhere: the top eigenvalue is a^2 (population covariance).
    data = t.zeros(4, 5)
    data[:2, 0] = 2.0
    data[2:, 0] = -2.0
    level = speciation_noise_level(data)
    assert abs(float(level) - 4.0) < 1e-5, f"The top eigenvalue of this data's covariance is 2^2 = 4, so the noise variance at speciation is 4, got {float(level)}."
    rotated = data @ t.linalg.qr(t.randn(5, 5, generator=t.Generator().manual_seed(0)))[0]
    assert abs(float(speciation_noise_level(rotated)) - 4.0) < 1e-4, "Rotating the data doesn't change its covariance spectrum."
    shifted = data + 10.0
    assert abs(float(speciation_noise_level(shifted)) - 4.0) < 1e-4, "Centre the data first: a constant shift is not spread."
    print("All tests in `test_speciation_noise_level` passed!")
