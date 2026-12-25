"""Tests for [13.1] Diffusion Models and Cross-Attention Attribution.

Every test takes the learner's own function(s). Oracles are identities (a perfect denoiser for a one-image dataset must
return that image), library functions (`F.scaled_dot_product_attention`, `F.interpolate`) and hand-worked fixtures, so no
test needs a model download or a GPU.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch as t
import torch.nn as nn
import torch.nn.functional as F

from chapter13_image_generation_interpretability.exercises.part1_diffusion_cross_attention import utils


def _passed(name: str) -> None:
    print(f"All tests in `{name}` passed!")


# ----------------------------------------------------------------------------------------------------------------
# Part 1: noising, loss, attention, training, sampling
# ----------------------------------------------------------------------------------------------------------------


def test_make_schedule(make_schedule: Callable):
    s = make_schedule(10, 0.1, 0.5)
    assert s.get("T") == 10, 'the schedule also stores the number of steps: s["T"] should be 10 (the loss and samplers read it)'
    betas = t.linspace(0.1, 0.5, 10)
    t.testing.assert_close(s["betas"], betas)
    t.testing.assert_close(s["alphas"], 1 - betas)
    ab = s["alpha_bar"]
    assert ab.shape == (11,), f"alpha_bar needs T + 1 = 11 entries (index 0 is 'no noise yet'), got {tuple(ab.shape)}"
    assert float(ab[0]) == 1.0, "alpha_bar[0] must be exactly 1: at t = 0 nothing has been noised"
    t.testing.assert_close(ab[1:], t.cumprod(1 - betas, 0))
    assert bool((ab[1:] < ab[:-1]).all()), "alpha_bar must fall at every step"
    full = make_schedule(1000)
    assert float(full["alpha_bar"][-1]) < 1e-4, "after 1000 steps the signal should be (almost) gone"
    _passed("test_make_schedule")


def test_q_sample(q_sample: Callable, make_schedule: Callable):
    schedule = make_schedule(1000)
    ab = schedule["alpha_bar"]
    x0, noise = t.randn(4, 3, 8, 8), t.randn(4, 3, 8, 8)
    t.testing.assert_close(q_sample(x0, t.zeros(4, dtype=t.long), noise, ab), x0)
    mid = t.tensor([100, 400, 700, 1000])
    out = q_sample(x0, mid, noise, ab)
    expected = ab[mid].sqrt().view(-1, 1, 1, 1) * x0 + (1 - ab[mid]).sqrt().view(-1, 1, 1, 1) * noise
    t.testing.assert_close(out, expected)
    # With unit-variance data the noised image stays unit variance: sqrt(ab)^2 + (1 - ab) = 1.
    big_x0, big_noise = t.randn(200_000), t.randn(200_000)
    for step in (50, 500, 950):
        v = q_sample(big_x0.view(1, 1, 1, -1), t.tensor([step]), big_noise.view(1, 1, 1, -1), ab).var()
        assert abs(float(v) - 1) < 0.02, f"at t = {step} the variance should stay 1, got {float(v):.3f}"
    # Different timesteps in one batch use different amounts of noise.
    assert not t.allclose(out[0] - ab[100].sqrt() * x0[0], out[3] - ab[1000].sqrt() * x0[3])
    _passed("test_q_sample")


def test_diffusion_loss(diffusion_loss: Callable, make_schedule: Callable):
    schedule = make_schedule(50)
    ab = schedule["alpha_bar"]
    x0 = t.randn(64, 3, 8, 8)
    colour, shape = t.zeros(64, dtype=t.long), t.zeros(64, dtype=t.long)

    def perfect(xt, tt, c, s):  # knows x0, so recovers the exact noise that was added
        a = ab[tt].view(-1, 1, 1, 1)
        return (xt - a.sqrt() * x0) / (1 - a).sqrt()

    assert float(diffusion_loss(perfect, x0, colour, shape, schedule)) < 1e-9, "a model that knows the noise must have zero loss"
    zero = lambda xt, tt, c, s: t.zeros_like(xt)  # noqa: E731
    big = t.randn(512, 3, 8, 8)
    loss = float(diffusion_loss(zero, big, t.zeros(512, dtype=t.long), t.zeros(512, dtype=t.long), schedule))
    assert abs(loss - 1.0) < 0.05, f"predicting zero noise has mean-squared error about 1 (the noise variance), got {loss:.3f}"
    seen = []

    def spy(xt, tt, c, s):
        seen.append(tt.clone())
        return t.zeros_like(xt)

    for _ in range(40):
        diffusion_loss(spy, x0, colour, shape, schedule)
    steps = t.cat(seen)
    assert int(steps.min()) >= 1 and int(steps.max()) <= 50, "timesteps are integers from 1 to T"
    assert int(steps.min()) <= 2 and int(steps.max()) >= 49, "timesteps should cover the whole range 1..T"
    assert steps.dtype == t.long, "timesteps are integer tensors"
    g1, g2 = t.Generator().manual_seed(0), t.Generator().manual_seed(0)
    a = diffusion_loss(zero, x0, colour, shape, schedule, generator=g1)
    b = diffusion_loss(zero, x0, colour, shape, schedule, generator=g2)
    assert float(a) == float(b), "the same generator seed must give the same loss"
    drawn_steps = []
    for _ in range(2):
        seen.clear()
        diffusion_loss(spy, x0, colour, shape, schedule, generator=t.Generator().manual_seed(3))
        drawn_steps.append(seen[0])
    assert t.equal(*drawn_steps), "draw the steps with `generator` too, not only the noise"
    assert len(drawn_steps[0].unique()) > 10, "every image in the batch gets its own random step"
    words = []

    def listening(xt, tt, c, s):
        words.append((c, s))
        return xt * weight

    weight = t.ones(1, requires_grad=True)
    many_colours, many_shapes = t.randint(0, 4, (64,)), t.randint(0, 3, (64,))
    loss = diffusion_loss(listening, x0, many_colours, many_shapes, schedule)
    assert t.equal(words[0][0], many_colours) and t.equal(words[0][1], many_shapes), "call model(x_t, steps, colour, shape), in that order"
    assert loss.requires_grad and loss.ndim == 0, "return a scalar that still carries its gradient (no .item() or detach here)"
    _passed("test_diffusion_loss")


def test_cross_attention(CrossAttention: type):
    t.manual_seed(0)
    dim, text_dim, heads = 16, 6, 4
    layer = CrossAttention(dim, text_dim, heads)
    for name in ("to_q", "to_k", "to_v", "to_out"):
        assert isinstance(getattr(layer, name, None), nn.Linear), f"the layer needs an nn.Linear called `{name}`"
    assert layer.to_q.in_features == dim and layer.to_k.in_features == text_dim and layer.to_v.in_features == text_dim
    x, text = t.randn(2, 9, dim), t.randn(2, 3, text_dim)
    out = layer(x, text)
    assert out.shape == (2, 9, dim), f"output should be [batch, queries, dim], got {tuple(out.shape)}"
    split = lambda z: z.view(z.shape[0], z.shape[1], heads, dim // heads).transpose(1, 2)  # noqa: E731
    reference = F.scaled_dot_product_attention(split(layer.to_q(x)), split(layer.to_k(text)), split(layer.to_v(text)))
    reference = layer.to_out(reference.transpose(1, 2).reshape(2, 9, dim))
    t.testing.assert_close(out, reference, atol=1e-5, rtol=1e-4)
    attn = layer.attn
    assert attn is not None and attn.shape == (2, heads, 9, 3), "store the attention probabilities in `self.attn`, shape [batch, heads, queries, tokens]"
    t.testing.assert_close(attn.sum(-1), t.ones(2, heads, 9), atol=1e-5, rtol=0)
    assert not attn.requires_grad, "store them detached"
    # Each query pixel spreads its attention over the text tokens: change one token and only values change, not which tokens exist.
    text2 = text.clone()
    text2[:, 1] += 5
    assert not t.allclose(layer(x, text2), out)
    layer(x, text).square().sum().backward()
    for name in ("to_q", "to_k", "to_v", "to_out"):
        grad = getattr(layer, name).weight.grad
        assert grad is not None and bool((grad != 0).any()), f"no gradient reaches `{name}`: detach only the copy you store in `self.attn`"
    _passed("test_cross_attention")


def test_train_tiny_ddpm(train_tiny_ddpm: Callable, make_schedule: Callable):
    t.manual_seed(0)

    class Stand_in(nn.Module):  # a one-layer "denoiser" that records the conditioning it is given
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, 3, padding=1)
            self.colours: list[t.Tensor] = []
            self.shapes: list[t.Tensor] = []

        def forward(self, x, tt, colour, shape):
            self.colours.append(colour.clone())
            self.shapes.append(shape.clone())
            return self.conv(x)

    model = Stand_in()
    last_gradient = {}
    model.conv.weight.register_hook(lambda g: last_gradient.update(g=g.clone()))
    before = [p.detach().clone() for p in model.parameters()]
    schedule = make_schedule(20, 0.05, 0.6)  # mostly noise, so even a one-layer model can learn to name it
    losses = train_tiny_ddpm(model, schedule, steps=60, batch_size=64, lr=3e-3, seed=0)
    assert len(losses) == 60 and all(isinstance(v, float) for v in losses), "return one float loss per step"
    assert any(not t.equal(a, b) for a, b in zip(before, model.parameters())), "the parameters never changed: call the optimiser's step"
    first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
    assert last < 0.9 * first, f"the loss should fall (first 10 steps {first:.3f}, last 10 {last:.3f})"
    colour, shape = t.cat(model.colours), t.cat(model.shapes)
    dropped = (colour == utils.NULL_COLOUR).float().mean()
    assert 0.05 < float(dropped) < 0.15, f"about 10% of the prompts should be replaced by the 'no word' ids, got {float(dropped):.3f}"
    assert t.equal(colour == utils.NULL_COLOUR, shape == utils.NULL_SHAPE), "drop the colour and the shape together"
    mixed = sum(0 < int((c == utils.NULL_COLOUR).sum()) < len(c) for c in model.colours)
    assert mixed >= 50, "decide for each picture on its own whether to drop its prompt, not once for the whole batch"
    kept = (model.colours[0] != utils.NULL_COLOUR) & (model.colours[1] != utils.NULL_COLOUR)
    assert not t.equal(model.colours[0][kept], model.colours[1][kept]), "draw a new batch of scenes at every step"
    left_over = model.conv.weight.grad
    assert left_over is None or not bool(left_over.any()) or t.allclose(left_over, last_gradient["g"]), "gradients are piling up over the steps: call optimiser.zero_grad()"
    again = Stand_in()
    again.load_state_dict({k: v for k, v in zip(again.state_dict(), before)})
    assert train_tiny_ddpm(again, schedule, steps=60, batch_size=64, lr=3e-3, seed=0) == losses, "the same seed must give the same losses"
    _passed("test_train_tiny_ddpm")


def _point_mass_denoiser(schedule: dict, target: t.Tensor) -> Callable:
    """The exact noise predictor when every training image is `target`: eps = (x_t - sqrt(ab) target) / sqrt(1 - ab)."""
    ab = schedule["alpha_bar"]

    def denoiser(xt, tt, colour, shape):
        a = ab[tt].view(-1, 1, 1, 1)
        return (xt - a.sqrt() * target) / (1 - a).sqrt()

    return denoiser


def test_ddpm_sample(ddpm_sample: Callable, make_schedule: Callable):
    schedule = make_schedule(40, 1e-3, 0.1)
    target = t.linspace(-0.9, 0.9, 3 * 32 * 32).view(1, 3, 32, 32)
    colour, shape = t.zeros(4, dtype=t.long), t.zeros(4, dtype=t.long)
    model = _point_mass_denoiser(schedule, target)
    out = ddpm_sample(model, colour, shape, schedule, guidance=1.0, generator=t.Generator().manual_seed(0))
    assert out.shape == (4, 3, 32, 32)
    # For a one-image dataset the reverse chain with the exact noise predictor lands exactly on that image.
    t.testing.assert_close(out, target.expand(4, -1, -1, -1), atol=2e-3, rtol=0)
    a = ddpm_sample(model, colour, shape, schedule, guidance=1.0, generator=t.Generator().manual_seed(1))
    b = ddpm_sample(lambda *args: model(*args) * 1.0 + 0.05 * t.sin(args[0] * 40), colour, shape, schedule, guidance=1.0, generator=t.Generator().manual_seed(1))
    assert not t.allclose(a, b), "the sampler must actually call the model it is given"
    # Guidance: the guided prediction is eps_uncond + w (eps_cond - eps_uncond); a model that ignores the prompt is unaffected.
    guided = ddpm_sample(model, colour, shape, schedule, guidance=3.0, generator=t.Generator().manual_seed(0))
    t.testing.assert_close(guided, out, atol=2e-3, rtol=0)
    listener_ids = []

    def follows_the_prompt(xt, tt, c, s):  # the prompt shifts this model's noise estimate, so guidance must matter
        listener_ids.append(c.clone())
        return model(xt, tt, c, s) + 0.02 * (c != utils.NULL_COLOUR).float().view(-1, 1, 1, 1)

    weak, strong_guidance = (ddpm_sample(follows_the_prompt, colour, shape, schedule, guidance=w, generator=t.Generator().manual_seed(0)) for w in (1.0, 4.0))
    assert not t.allclose(weak, strong_guidance, atol=1e-3), "`guidance` has no effect: pass it on to predict_noise"
    assert utils.NULL_COLOUR in listener_ids[-1].tolist(), "with guidance the model also sees the 'no word' ids"
    # Ancestral sampling is stochastic: a different generator seed changes the first noise draw and the path.
    mid = lambda xt, tt, c, s: 0.5 * model(xt, tt, c, s)  # noqa: E731 - a worse model leaves the noise visible
    p = ddpm_sample(mid, colour, shape, schedule, guidance=1.0, generator=t.Generator().manual_seed(0))
    q = ddpm_sample(mid, colour, shape, schedule, guidance=1.0, generator=t.Generator().manual_seed(1))
    assert not t.allclose(p, q), "different seeds should give different samples from an imperfect model"
    t.manual_seed(5)
    again = ddpm_sample(mid, colour, shape, schedule, guidance=1.0, generator=t.Generator().manual_seed(0))
    t.testing.assert_close(again, p, msg="draw every noise from `generator`, not from PyTorch's global random state")
    # The noise added at each step has variance beta_tilde_t = beta_t (1 - ab_{t-1}) / (1 - ab_t) (not beta_t): with a model that
    # always predicts zero noise, the variance of the image entering the last step follows a simple recursion.
    strong = make_schedule(6, 0.1, 0.5)
    betas, alphas, abar = strong["betas"], strong["alphas"], strong["alpha_bar"]
    expected = 1.0
    for step in range(6, 1, -1):
        expected = expected / float(alphas[step - 1]) + float(betas[step - 1] * (1 - abar[step - 1]) / (1 - abar[step]))
    entering_last_step = []

    def zero_noise(xt, tt, c, s):
        entering_last_step.append((int(tt[0]), xt.clone()))
        return t.zeros_like(xt)

    batch = 70
    drawn = ddpm_sample(zero_noise, t.zeros(batch, dtype=t.long), t.zeros(batch, dtype=t.long), strong, guidance=1.0, generator=t.Generator().manual_seed(0))
    assert float(drawn.abs().max()) <= 1, "clamp the returned image to [-1, 1]"
    step, x_last = entering_last_step[-1]
    assert step == 1
    assert abs(float(x_last.var()) / expected - 1) < 0.03, (
        f"the image entering the last step should have variance {expected:.2f}, got {float(x_last.var()):.2f}: "
        "check the variance of the noise you add (beta-tilde, not beta)"
    )
    _passed("test_ddpm_sample")


def test_ddim_sample(ddim_sample: Callable, make_schedule: Callable):
    schedule = make_schedule(1000)
    target = t.linspace(-0.9, 0.9, 3 * 32 * 32).view(1, 3, 32, 32)
    colour, shape = t.zeros(3, dtype=t.long), t.zeros(3, dtype=t.long)
    model = _point_mass_denoiser(schedule, target)
    for steps in (10, 50):
        out = ddim_sample(model, colour, shape, schedule, steps=steps, guidance=1.0, generator=t.Generator().manual_seed(0))
        t.testing.assert_close(out, target.expand(3, -1, -1, -1), atol=2e-3, rtol=0)
    calls = []

    def counting(xt, tt, c, s):
        calls.append(int(tt[0]))
        return model(xt, tt, c, s)

    ddim_sample(counting, colour, shape, schedule, steps=10, guidance=1.0, generator=t.Generator().manual_seed(0))
    assert len(calls) == 10 and calls[0] == 1000 and calls == sorted(calls, reverse=True), f"10 steps from t = 1000 downward, got {calls}"
    seen = []
    ddim_sample(model, colour, shape, schedule, steps=10, guidance=1.0, generator=t.Generator().manual_seed(0), callback=lambda step, ti: seen.append((step, ti)))
    assert [s for s, _ in seen] == list(range(10)) and [ti for _, ti in seen] == calls, "call callback(step, timestep) after each model call"
    calls.clear()
    in_time = []
    ddim_sample(counting, colour, shape, schedule, steps=4, guidance=1.0, generator=t.Generator().manual_seed(0), callback=lambda step, ti: in_time.append(len(calls) == step + 1))
    assert calls == [1000, 750, 500, 250], f"4 steps are four evenly spaced timesteps from 1000, got {calls}"
    assert all(in_time), "call callback(step, timestep) right after the model call of that step, not before it"
    # The guessed clean picture is clipped: with a model that sees no noise at all the first guess would otherwise be enormous.
    entering = []

    def sees_no_noise(xt, tt, c, s):
        entering.append(xt.clone())
        return t.zeros_like(xt)

    ddim_sample(sees_no_noise, colour, shape, schedule, steps=10, guidance=1.0, generator=t.Generator().manual_seed(0))
    assert float(entering[1].abs().max()) <= float(schedule["alpha_bar"][900].sqrt()) + 1e-4, "clip the guess of the clean image to [-1, 1] before you re-noise it"
    # eta = 0 is deterministic: the generator only draws the starting noise, so nothing else (e.g. the global RNG) may enter.
    imperfect = lambda xt, tt, c, s: 0.7 * model(xt, tt, c, s)  # noqa: E731
    t.manual_seed(5)
    a = ddim_sample(imperfect, colour, shape, schedule, steps=10, guidance=1.0, generator=t.Generator().manual_seed(3))
    t.manual_seed(6)
    b = ddim_sample(imperfect, colour, shape, schedule, steps=10, guidance=1.0, generator=t.Generator().manual_seed(3))
    t.testing.assert_close(a, b)
    c = ddim_sample(imperfect, colour, shape, schedule, steps=10, guidance=1.0, generator=t.Generator().manual_seed(4))
    assert not t.allclose(a, c), "a different starting noise should give a different image"
    # Guidance doubles the batch: the model sees the prompt and the 'no word' ids.
    batch_sizes, ids = [], []

    def spy(xt, tt, cc, ss):
        batch_sizes.append(xt.shape[0])
        ids.append(cc.clone())
        return model(xt, tt, cc, ss)

    ddim_sample(spy, t.tensor([1, 2, 3]), shape, schedule, steps=3, guidance=3.0, generator=t.Generator().manual_seed(0))
    assert set(batch_sizes) == {6}, "with guidance the model is called once per step on a doubled batch (prompt and 'no word')"
    assert set(ids[0].tolist()) == {1, 2, 3, utils.NULL_COLOUR}
    _passed("test_ddim_sample")


# ----------------------------------------------------------------------------------------------------------------
# Part 2: attention against ground truth
# ----------------------------------------------------------------------------------------------------------------


def test_capture_cross_attention(capture_cross_attention: Callable, CrossAttention: type, make_schedule: Callable):
    t.manual_seed(0)
    model = utils.TinyUNet(CrossAttention).eval()
    schedule = make_schedule(1000)
    colour, shape = t.tensor([0, 1, 2]), t.tensor([0, 1, 2])
    images, maps = capture_cross_attention(model, colour, shape, schedule, steps=4, guidance=3.0, generator=t.Generator().manual_seed(0))
    assert images.shape == (3, 3, 32, 32)
    layers = list(model.cross_attention_layers())
    assert len(maps) == 4 * len(layers), f"expected one map per (step, layer) = {4 * len(layers)}, got {len(maps)}"
    assert set(maps) == {(s, name) for s in range(4) for name in layers}, "keys are (step, layer_name)"
    resolution = {"attn_down2": 16, "attn_down3": 8, "attn_mid": 8, "attn_up3": 8, "attn_up2": 16}
    for (step, name), m in maps.items():
        assert m.shape == (3, 3, resolution[name], resolution[name]), f"{name}: expected [batch, tokens, h, w], got {tuple(m.shape)}"
        t.testing.assert_close(m.sum(1), t.ones(3, resolution[name], resolution[name]), atol=1e-4, rtol=0)
    # The first step sees the same noise whatever the guidance, so the prompt branch's maps must agree: this
    # catches taking the 'no word' half of the doubled batch.
    _, plain = capture_cross_attention(model, colour, shape, schedule, steps=4, guidance=1.0, generator=t.Generator().manual_seed(0))
    for name in layers:
        t.testing.assert_close(maps[(0, name)], plain[(0, name)], atol=1e-5, rtol=1e-4)
    # At the first step the model reads pure noise from the generator, so we can ask it directly.
    start = t.randn(3, 3, 32, 32, generator=t.Generator().manual_seed(0))
    with t.no_grad():
        model(start, t.full((3,), 1000), colour, shape)
    for name, layer in model.cross_attention_layers().items():
        side = resolution[name]
        direct = layer.attn.mean(1).transpose(1, 2).reshape(3, 3, side, side)
        t.testing.assert_close(maps[(0, name)], direct, atol=1e-4, rtol=1e-3, msg=lambda m, name=name: f"{name}: average over all the heads. {m}")
    # And the maps depend on the prompt.
    _, other = capture_cross_attention(model, t.tensor([3, 3, 3]), t.tensor([2, 2, 2]), schedule, steps=4, guidance=1.0, generator=t.Generator().manual_seed(0))
    assert not t.allclose(maps[(0, "attn_down3")], other[(0, "attn_down3")])
    _passed("test_capture_cross_attention")


def test_aggregate_maps(aggregate_maps: Callable):
    a, b = t.rand(2, 3, 4, 4), t.rand(2, 3, 8, 8)
    out = aggregate_maps([a, b], 16)
    assert out.shape == (2, 3, 16, 16), f"expected [batch, tokens, 16, 16], got {tuple(out.shape)}"
    expected = F.interpolate(a, size=(16, 16), mode="bilinear", align_corners=False) + F.interpolate(b, size=(16, 16), mode="bilinear", align_corners=False)
    t.testing.assert_close(out, expected)
    ones = aggregate_maps([t.ones(1, 1, 2, 2), t.ones(1, 1, 4, 4), t.ones(1, 1, 8, 8)], 8)
    t.testing.assert_close(ones, 3 * t.ones(1, 1, 8, 8))  # a sum over maps, not a mean
    spot = t.zeros(1, 1, 4, 4)
    spot[0, 0, 0, 3] = 1.0
    up = aggregate_maps([spot], 16)[0, 0]
    assert int(up.argmax()) // 16 < 4 and int(up.argmax()) % 16 > 11, "the peak must stay in the top-right corner after upsampling"
    assert aggregate_maps([a], 4).shape == (2, 3, 4, 4)
    _passed("test_aggregate_maps")


def test_mask_iou(mask_iou: Callable):
    heat = t.zeros(1, 8, 8)
    heat[0, 2:6, 2:6] = 1.0
    mask = t.zeros(1, 8, 8, dtype=t.bool)
    mask[0, 2:6, 2:6] = True
    assert abs(float(mask_iou(heat, mask)[0]) - 1.0) < 1e-6, "a heat map that fills exactly the mask has IoU 1"
    shifted = t.zeros(1, 8, 8, dtype=t.bool)
    shifted[0, 2:6, 4:8] = True  # half of the mask overlaps: intersection 8, union 24
    assert abs(float(mask_iou(heat, shifted)[0]) - 8 / 24) < 1e-6, "intersection over union, not over the predicted area"
    elsewhere = t.zeros(1, 8, 8, dtype=t.bool)
    elsewhere[0, 0, 0] = True
    assert float(mask_iou(heat, elsewhere)[0]) == 0.0
    soft = 0.2 + 0.8 * heat + 0.05 * t.rand(1, 8, 8)  # a floor under every pixel: threshold is relative to the map's range
    assert float(mask_iou(soft, mask, 0.5)[0]) > 0.95, "rescale each map to 0-1 before thresholding"
    high_floor = 5.0 + heat  # the floor is 5/6 of the maximum, so dividing by the maximum alone keeps every pixel
    assert float(mask_iou(high_floor, mask, 0.5)[0]) == 1.0, "subtract each map's minimum before you divide by its range"
    scaled = mask_iou(100 * soft + 7, mask, 0.5)
    t.testing.assert_close(scaled, mask_iou(soft, mask, 0.5))
    flat = mask_iou(t.ones(1, 8, 8), mask)
    assert float(flat[0]) == 0.0, "a constant map selects nothing (and must not divide by zero)"
    batch = t.cat([heat, heat * 3, t.ones(1, 8, 8)])
    out = mask_iou(batch, t.cat([mask, mask, mask]))
    assert out.shape == (3,) and abs(float(out[0]) - 1) < 1e-6 and abs(float(out[1]) - 1) < 1e-6 and float(out[2]) == 0.0, "one IoU per map, each map rescaled on its own"
    assert float(mask_iou(heat, mask, 0.99)[0]) == 1.0
    wide = t.zeros(1, 8, 8)
    wide[0, 1:7, 1:7] = 0.4
    wide[0, 2:6, 2:6] = 1.0
    assert float(mask_iou(wide, mask, 0.7)[0]) == 1.0 and float(mask_iou(wide, mask, 0.3)[0]) < 0.5, "a lower threshold keeps more pixels"
    _passed("test_mask_iou")


# ----------------------------------------------------------------------------------------------------------------
# Part 3: Stable Diffusion heat maps, colour masks and token removal
# ----------------------------------------------------------------------------------------------------------------


def test_word_heatmap(word_heatmap: Callable, aggregate_maps: Callable | None = None):
    # Two calls at different resolutions; token 3 is attended at one cell, token 4 at another, token 5 everywhere else.
    low = t.zeros(4, 6)  # 2 x 2 queries
    low[1, 3] = 1.0  # row 0, column 1
    low[:, 5] = 0.5
    high = t.zeros(16, 6)  # 4 x 4 queries
    high[2, 4] = 1.0  # row 0, column 2
    high[:, 5] = 0.5
    one_word = word_heatmap([low, high], [3, 4], size=8)
    assert one_word.shape == (8, 8)
    assert float(one_word.min()) >= 0
    row, col = divmod(int(one_word.argmax()), 8)
    assert row < 4 and col >= 4, f"the peak should be in the top-right quadrant, got row {row}, column {col}"
    only3 = word_heatmap([low, high], [3], size=8)
    only4 = word_heatmap([low, high], [4], size=8)
    assert float(only3[:4, 4:].sum()) > float(only3[:4, :4].sum()) and float(only4[:4, 4:].sum()) > 0
    t.testing.assert_close(one_word, only3 + only4, atol=1e-5, rtol=1e-4)
    flat = word_heatmap([low, high], [5], size=8)
    assert float(flat.max() - flat.min()) < 1e-5, "a token attended uniformly must give a flat map"
    by_hand = sum(F.interpolate(c[:, 3].reshape(1, 1, n, n), size=(8, 8), mode="bilinear", align_corners=False)[0, 0] for c, n in ((low, 2), (high, 4)))
    t.testing.assert_close(only3, by_hand, msg=lambda m: f"upsample each call's map bilinearly and add the calls up (no averaging). {m}")
    wrong_row_major = word_heatmap([low], [3], size=2)
    assert float(wrong_row_major[0, 1]) > float(wrong_row_major[1, 0]), "queries are row-major: query index = row * width + column"
    _passed("test_word_heatmap")


def _colour_test_image() -> t.Tensor:
    """An 8 x 8 image in [0, 1]: each 2 x 4 block holds one colour."""
    colours = [
        (1.0, 0.0, 0.0),  # pure red
        (1.0, 0.7, 0.7),  # pink: too pale
        (0.3, 0.0, 0.0),  # dark red: too dark
        (1.0, 0.0, 0.15),  # red with a little blue: hue just below 360 degrees
        (0.0, 0.0, 1.0),  # pure blue
        (0.7, 0.8, 1.0),  # pale blue
        (0.0, 0.8, 0.0),  # green
        (1.0, 0.9, 0.0),  # yellow
    ]
    image = t.zeros(8, 8, 3)
    for i, c in enumerate(colours):
        row, half = divmod(i, 2)
        image[row * 2 : row * 2 + 2, half * 4 : half * 4 + 4] = t.tensor(c)
    return image


def test_colour_mask(colour_mask: Callable):
    image = _colour_test_image()
    blocks = lambda *ids: t.stack([(t.arange(8)[:, None] // 2 * 2 + t.arange(8)[None] // 4 == i) for i in ids]).any(0)  # noqa: E731
    expect = {"red": blocks(0, 3), "blue": blocks(4), "green": blocks(6), "yellow": blocks(7)}
    for name, wanted in expect.items():
        got = colour_mask(image, name)
        assert got.dtype == t.bool and got.shape == (8, 8)
        assert t.equal(got, wanted), (
            f"{name}: wrong pixels {(got != wanted).nonzero().tolist()[:6]} "
            "(a mask needs the hue, a minimum saturation to exclude pale pixels and a minimum value to exclude dark ones; red's hue wraps around 0 degrees)"
        )
    white = t.ones(4, 4, 3)
    assert not any(bool(colour_mask(white, c).any()) for c in expect), "white is no colour"
    try:
        colour_mask(image, "purple")
    except (ValueError, KeyError):
        pass
    else:
        raise AssertionError("an unknown colour name should raise ValueError or KeyError")
    _passed("test_colour_mask")


def test_remove_word(remove_word: Callable):
    assert remove_word("a red ball next to a blue cube", "red") == "a ball next to a blue cube"
    assert remove_word("a red ball next to a blue cube", "a") == "red ball next to a blue cube", "remove only the first whole word `a`, not every `a` in `ball`"
    assert remove_word("a red ball next to a blue cube", "cube") == "a red ball next to a blue"
    assert remove_word("a ball", "all") == "a ball", "`all` is not a word of the prompt"
    prompt = "a red ball next to a blue cube on a white background"
    assert remove_word(prompt, "next") == "a red ball to a blue cube on a white background"
    assert len(remove_word(prompt, "blue").split()) == len(prompt.split()) - 1
    _passed("test_remove_word")


def test_token_ablation_effect(token_ablation_effect: Callable, colour_mask: Callable):
    original = t.ones(8, 8, 3)
    original[:4, :4] = t.tensor([1.0, 0.0, 0.0])  # 16 red pixels
    original[4:, 4:] = t.tensor([0.0, 0.0, 1.0])  # 16 blue pixels
    half = original.clone()
    half[:2, :4] = 1.0  # half the red is gone
    gone = original.clone()
    gone[:4, :4] = 1.0
    grew = original.clone()
    grew[4:, :4] = t.tensor([1.0, 0.0, 0.0])
    assert abs(token_ablation_effect(original, original, "red")) < 1e-9
    assert abs(token_ablation_effect(original, half, "red") - 0.5) < 1e-9, "the effect is the share of the original colour that disappeared"
    assert abs(token_ablation_effect(original, gone, "red") - 1.0) < 1e-9
    assert abs(token_ablation_effect(original, gone, "blue")) < 1e-9, "only the named colour counts"
    assert token_ablation_effect(original, grew, "red") < 0, "more of the colour afterwards gives a negative effect"
    assert token_ablation_effect(t.ones(8, 8, 3), original, "red") == 0.0, "no colour to lose: the effect is 0, not a division by zero"
    _passed("test_token_ablation_effect")
