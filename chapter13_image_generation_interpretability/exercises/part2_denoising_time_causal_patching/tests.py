"""Tests for [13.2] Denoising-Time Causal Patching.

Every test takes the learner's own function. The oracles are hand-built stand-ins (a denoiser whose output you can
compute by hand, a UNet whose every number is visible, a run that remembers its prompts) and algebraic identities, so no test needs a model download.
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


# --- Stable Diffusion: a stand-in UNet and scheduler with every number visible ---------------------------------------


class StubScheduler:
    """DDIM-like: the update is `latents - noise`, so a run is easy to follow by hand."""

    def set_timesteps(self, count, device=None):
        self.timesteps = t.arange(count - 1, -1, -1)

    def scale_model_input(self, sample, timestep=None):
        return sample

    def step(self, noise, timestep, sample, eta=0.0, return_dict=False):
        assert eta == 0.0 and return_dict is False, "Call the scheduler with eta=0.0 and return_dict=False."
        return (sample - noise,)


class StubUNet(nn.Module):
    """Answers with the number in each picture's embedding, plus a tenth of the latent it was given."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, sample, timestep, encoder_hidden_states=None, return_dict=False):
        assert encoder_hidden_states is not None, "Pass the prompt embeddings as encoder_hidden_states."
        assert len(sample) == len(encoder_hidden_states), (
            f"The UNet needs each latent twice, once for the empty prompt and once for the real one: got {len(sample)} latents for {len(encoder_hidden_states)} embeddings."
        )
        self.calls.append(int(timestep))
        return (encoder_hidden_states[:, 0, 0].view(-1, 1, 1, 1) + 0.1 * sample,)


def test_denoise_sd(denoise_sd: Callable):
    embeds = t.tensor([1.0, 2.0, 5.0, 3.0]).view(4, 1, 1)  # empty prompts: 1 and 2, real prompts: 5 and 3
    start = t.stack([t.zeros(4, 2, 2), t.ones(4, 2, 2)])
    before, unet = start.clone(), StubUNet()
    states = denoise_sd(unet, StubScheduler(), embeds, start, n_steps=3, guidance=2.0)
    assert len(states) == 4, f"Return the latents you were given and those after each of the 3 steps: 4 entries, got {len(states)}."
    assert t.equal(start, before), "Don't change the given latents in place."
    assert unet.calls == [2, 1, 0], f"One UNet call per step, for all pictures at once, in the scheduler's order: got timesteps {unet.calls}."
    # By hand: noise = empty + 2 * (prompted - empty) + 0.1 x, which is 9 + 0.1 x for picture 0 and 4 + 0.1 x for picture 1.
    x = start.clone()
    for i, state in enumerate(states):
        assert t.allclose(state, x, atol=1e-5), (
            f"State {i} is wrong. With guidance 2 the noise should be empty + 2 * (prompted - empty), and the first half of the batch belongs to the empty prompts. "
            f"Expected {x[:, 0, 0, 0].tolist()}, got {state[:, 0, 0, 0].tolist()}."
        )
        x = x - (t.tensor([9.0, 4.0]).view(2, 1, 1, 1) + 0.1 * x)
    unet = StubUNet()
    late = denoise_sd(unet, StubScheduler(), embeds, states[1], first_step=1, n_steps=3, guidance=2.0)
    assert unet.calls == [1, 0], f"With first_step=1 skip the first timestep and visit the other two: got {unet.calls}."
    assert len(late) == 3 and all(t.allclose(p, q, atol=1e-5) for p, q in zip(late, states[1:])), (
        "Going on from a saved state should give the same latents as the full run."
    )
    done = denoise_sd(StubUNet(), StubScheduler(), embeds, states[-1], first_step=3, n_steps=3)
    assert len(done) == 1 and t.equal(done[0], states[-1]), "With first_step equal to n_steps nothing is left to do: return just the given latents."
    print("All tests in `test_denoise_sd` passed!")


class HistoryRun:
    """A stand-in for `runner.run` whose latents remember which prompts they heard: every step turns x into 3 x + (the prompt's number)."""

    n_steps = 20

    def __init__(self, codes: dict[str, float], factor: int = 3):
        self.codes, self.factor, self.steps_run = codes, factor, 0

    def __call__(self, prompts, latents, first_step=0, **kwargs):
        assert isinstance(prompts, (list, tuple)), "`run` takes a list of prompts, one per latent."
        assert len(prompts) == len(latents), f"`run` needs one prompt per latent: got {len(prompts)} prompts and {len(latents)} latents."
        code = t.tensor([self.codes[p] for p in prompts], dtype=t.float64).view(-1, 1, 1, 1)
        states = [latents.double()]
        for _ in range(self.n_steps - first_step):
            states.append((self.factor * states[-1] + code) % 1000003)  # stays exact in float64
        self.steps_run += len(prompts) * (self.n_steps - first_step)
        return t.stack(states)

    def by_hand(self, start, prompts_per_step):
        x = start.double()
        for prompt in prompts_per_step:
            x = (self.factor * x + self.codes[prompt]) % 1000003
        return x


def test_switch_strip(switch_strip: Callable):
    run = HistoryRun({"old": 1.0, "new": 2.0})
    start = t.arange(16.0).view(1, 4, 2, 2)
    steps = [0, 3, 1, 20]
    out = switch_strip(run, "old", "new", start, steps)
    assert out.shape == (4, 4, 2, 2), f"Return one finished latent per entry of `steps`, stacked: expected [4, 4, 2, 2], got {list(out.shape)}."
    for row, k in zip(out, steps):
        expected = run.by_hand(start, ["old"] * k + ["new"] * (20 - k))[0]
        assert t.equal(row.double(), expected), (
            f"The picture for k = {k} should hear the old prompt in steps 0 to {k - 1} and the new prompt from step {k} on (and come in the order of `steps`)."
        )
    needed = 20 + sum(20 - k for k in steps)
    assert run.steps_run <= needed, f"You computed {run.steps_run} denoising steps, and {needed} are enough. Run the old prompt once and go on from its saved states."
    print("All tests in `test_switch_strip` passed!")


def test_wipe(wipe: Callable):
    g = t.Generator().manual_seed(4321)
    scale = t.tensor([[1.0, 2.0, 0.5, 4.0], [3.0, 1.0, 1.0, 0.2]]).view(2, 4, 1, 1)
    shift = t.tensor([[0.0, 5.0, -3.0, 1.0], [2.0, 0.0, 9.0, -1.0]]).view(2, 4, 1, 1)
    latents = t.randn(2, 4, 64, 64, generator=g) * scale + shift
    before = latents.clone()
    out = wipe(latents, seed=0)
    assert t.equal(latents, before), "Don't change the given latents in place."
    assert out.shape == latents.shape and out.dtype == latents.dtype, "The static has the shape and the dtype of the latents it replaces."
    assert t.allclose(out.mean((2, 3)), latents.mean((2, 3)), atol=0.25), "Each channel of each picture keeps its own mean."
    assert t.allclose(out.std((2, 3)), latents.std((2, 3)), rtol=0.08), "Each channel of each picture keeps its own standard deviation."
    a, b = (out - shift) / scale, (latents - shift) / scale
    assert abs(float((a * b).mean())) < 0.05, "Nothing of the old latent should be left: draw fresh static."
    assert abs(float((a[0] * a[1]).mean())) < 0.05 and abs(float((a[:, 0] * a[:, 1]).mean())) < 0.05, "Draw separate static for every picture and every channel."
    assert t.equal(out, wipe(latents, seed=0)) and not t.equal(out, wipe(latents, seed=1)), "The same seed gives the same static, and another seed gives other static."
    assert wipe(latents.half(), seed=0).dtype == t.float16, "An fp16 latent comes back as fp16."
    flat = t.arange(8.0).view(2, 4, 1, 1).expand(2, 4, 8, 8)
    assert t.allclose(wipe(flat, seed=3), flat, atol=1e-4), "A channel with no spread stays flat at its own mean: estimate mean and spread per picture and channel."
    print("All tests in `test_wipe` passed!")


def test_three_starts(three_starts: Callable):
    run = HistoryRun({"new a": 2.0, "new b": 5.0, "old a": 1.0, "old b": 4.0, "filler": 0.0})
    swaps = [SimpleNamespace(old_prompt=f"old {x}", new_prompt=f"new {x}", filler_prompt="filler", old=x, new=x) for x in "ab"]
    start = t.randn(2, 4, 8, 8, generator=t.Generator().manual_seed(4321)).double()
    old_states, filler_states = run(["old a", "old b"], start), run(["filler", "filler"], start)
    run.steps_run = 0
    k = 4
    out = three_starts(run, swaps, old_states, filler_states, k, seed=7)
    assert set(out) == {"old", "filler", "static"}, f"Return a dict with the keys old, filler and static, got {sorted(out)}."
    for name, states in (("old", old_states), ("filler", filler_states)):
        expected = run([s.new_prompt for s in swaps], states[k], first_step=k)[-1]
        assert out[name].shape == expected.shape, f"{name!r}: return the finished latents only, {list(expected.shape)}, got {list(out[name].shape)}."
        assert t.equal(out[name].double(), expected), f"The {name!r} start is the {name} run's latent just before step {k}, and from there on every picture hears its own new prompt."
    again = three_starts(run, swaps, old_states, filler_states, k, seed=7)
    other = three_starts(run, swaps, old_states, filler_states, k, seed=8)
    assert t.equal(out["static"], again["static"]) and not t.equal(out["static"], other["static"]), "The static start depends on `seed`, and only on `seed`."
    assert not t.equal(out["static"], out["old"]), "The static start must not contain the old latent."
    # A latent whose channels are flat stays the same when it is wiped, so here the static start can be computed by hand.
    flat_old = t.arange(8.0).view(1, 2, 4, 1, 1).expand(21, 2, 4, 8, 8).double() + 100 * t.arange(21.0).view(-1, 1, 1, 1, 1)
    plain = HistoryRun(run.codes, factor=1)
    flat = three_starts(plain, swaps, flat_old, flat_old + 50, k, seed=7)
    expected = plain([s.new_prompt for s in swaps], flat_old[k], first_step=k)[-1]
    assert t.allclose(flat["static"].double(), expected, atol=0.01), (
        f"The static start replaces the OLD run's latent at step {k}: it needs that latent's mean and spread, and it also goes on from step {k}."
    )
    print("All tests in `test_three_starts` passed!")


class StubInputs(dict):
    def to(self, device):
        return self


class StubProcessor:
    def __call__(self, text, images, return_tensors="pt", padding=True, **kwargs):
        texts = [text] if isinstance(text, str) else list(text)
        pictures = list(images) if isinstance(images, (list, tuple)) else [images]
        return StubInputs(pixel_values=t.stack([p if isinstance(p, t.Tensor) else t.tensor(p) for p in pictures]).float(), texts=texts)


class StubClip:
    """A picture is a small vector and every sentence has its own weights: the logit is their product."""

    device = "cpu"

    def __init__(self, weights: dict[str, list[float]]):
        self.weights = weights

    def __call__(self, **inputs):
        w = t.tensor([self.weights[s] for s in inputs["texts"]])
        return SimpleNamespace(logits_per_image=inputs["pixel_values"] @ w.T)


def test_read_words(read_words: Callable):
    sentences = {"red": "a picture of a red car", "blue": "a picture of a blue car", "nothing": "meaningless random noise"}
    clip = StubClip({sentences["red"]: [1.0, 0.0, 0.0], sentences["blue"]: [0.0, 1.0, 0.0], sentences["nothing"]: [0.0, 0.0, 1.0]})
    pictures = [t.tensor([0.1, 0.9, 0.0]), t.tensor([0.8, 0.1, 0.3]), t.tensor([0.2, 0.3, 0.4]), t.tensor([0.0, 0.2, 0.1])]
    got = read_words(clip, StubProcessor(), pictures, sentences)
    assert len(got) == 4, f"Return one word per picture, got {len(got)} for 4 pictures."
    assert list(got) == ["blue", "red", "nothing", "blue"], (
        f"Return the dict's word (not its sentence, and not an index) whose sentence has the highest logit for each picture: expected ['blue', 'red', 'nothing', 'blue'], got {got}."
    )
    assert list(read_words(clip, StubProcessor(), pictures[:1], sentences)) == ["blue"], "It should also work for a single picture in a list."
    print("All tests in `test_read_words` passed!")


def test_two_sentence_recovery(two_sentence_recovery: Callable):
    clip = StubClip({"old": [1.0, 0.0], "new": [0.0, 1.0]})
    old_picture, new_picture = t.tensor([6.0, 1.0]), t.tensor([2.0, 5.0])  # margins +5 and -3
    score = lambda picture: float(two_sentence_recovery(clip, StubProcessor(), t.tensor(picture), old_picture, new_picture, "old", "new"))
    assert abs(score([6.0, 1.0]) - 1.0) < 1e-5, f"The old word's own picture should score 1, got {score([6.0, 1.0])}."
    assert abs(score([2.0, 5.0])) < 1e-5, f"The new word's own picture should score 0, got {score([2.0, 5.0])}."
    assert abs(score([4.0, 3.0]) - 0.5) < 1e-5, f"A picture with margin +1, halfway between -3 and +5, should score 0.5, got {score([4.0, 3.0])}."
    assert abs(score([9.0, 0.0]) - 1.5) < 1e-5, "A margin beyond the old picture's scores above 1: don't clip."
    assert abs(score([10.0, 9.0]) - 0.5) < 1e-5, "Only the difference between the two sentences counts, not how high both logits are."
    print("All tests in `test_two_sentence_recovery` passed!")


def test_copy_donor_hook(copy_donor_hook: Callable):
    n = 3  # pictures: the donor and two recipients. The UNet sees 2n: first the empty prompts' half, then the real ones'
    output = t.arange(6.0).view(6, 1, 1, 1).expand(6, 2, 2, 2).clone()
    before = output.clone()
    out = copy_donor_hook(row=2, n=n)(None, None, output)
    assert out is not None, "A forward hook must return the changed output."
    assert t.equal(output, before), "Return a new tensor: don't change the block's output in place."
    assert out[:, 0, 0, 0].tolist() == [0.0, 1.0, 0.0, 3.0, 4.0, 3.0], (
        "Picture 2 takes over the donor's values in both halves: row 2 from row 0 (empty prompt), and row 5 from row 3 (real prompt). "
        f"Expected rows [0, 1, 0, 3, 4, 3], got {out[:, 0, 0, 0].tolist()}."
    )
    wrapped = copy_donor_hook(row=1, n=n)(None, None, (output, "skips"))
    assert isinstance(wrapped, tuple) and wrapped[1] == "skips", "Down blocks return a tuple: patch its first item and keep the rest."
    assert wrapped[0][:, 0, 0, 0].tolist() == [0.0, 0.0, 2.0, 3.0, 3.0, 5.0]
    print("All tests in `test_copy_donor_hook` passed!")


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
