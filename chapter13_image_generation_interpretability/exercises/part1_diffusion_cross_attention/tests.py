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
# Part 2: noising, loss, attention, training, sampling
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
    assert int(steps.min()) == 1 and int(steps.max()) == 50, f"the steps should cover the whole range 1..T with both ends, here 1 to 50; yours run from {int(steps.min())} to {int(steps.max())}"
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
    by_hand = (split(layer.to_q(x)) @ split(layer.to_k(text)).transpose(-1, -2) / math.sqrt(dim // heads)).softmax(-1)
    t.testing.assert_close(attn, by_hand.detach(), atol=1e-5, rtol=1e-4, msg=lambda m: f"`self.attn` should hold the shares that you mix the values with, one per word and in the order of the words. {m}")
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
    calls.clear()
    ddim_sample(counting, colour, shape, schedule, steps=4, guidance=1.0, generator=t.Generator().manual_seed(0))
    assert calls == [1000, 750, 500, 250], f"4 steps are four evenly spaced timesteps from 1000, got {calls}"
    # A model that sees no noise at all: its first guess is enormous and must be clipped, and then the noise must be worked out again.
    entering = []

    def sees_no_noise(xt, tt, c, s):
        entering.append(xt.clone())
        return t.zeros_like(xt)

    ddim_sample(sees_no_noise, colour, shape, schedule, steps=10, guidance=1.0, generator=t.Generator().manual_seed(0))
    ab, x = schedule["alpha_bar"], entering[0]
    guess = (x / ab[1000].sqrt()).clamp(-1, 1)
    old_noise = ab[900].sqrt() * guess
    corrected = old_noise + (1 - ab[900]).sqrt() * (x - ab[1000].sqrt() * guess) / (1 - ab[1000]).sqrt()
    assert float((entering[1] - corrected).abs().max()) < 0.5 or float(entering[1].abs().max()) <= 1.01 * float(old_noise.abs().max()), "clip the guess of the clean image to [-1, 1]"
    assert not t.allclose(entering[1], old_noise, atol=1e-4), "after clipping, work out the noise again, so that guess and noise still add up to x_t (step 3)"
    t.testing.assert_close(entering[1], corrected, atol=1e-4, rtol=1e-3)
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

    def follows_the_prompt(xt, tt, cc, ss):  # the prompt shifts this model's noise estimate, so guidance must matter
        return model(xt, tt, cc, ss) + 0.02 * (cc != utils.NULL_COLOUR).float().view(-1, 1, 1, 1)

    weak, strong = (ddim_sample(follows_the_prompt, colour, shape, schedule, steps=10, guidance=w, generator=t.Generator().manual_seed(0)) for w in (1.0, 4.0))
    assert not t.allclose(weak, strong, atol=1e-3), "`guidance` has no effect: pass its value on to predict_noise"
    ddim_sample(spy, t.tensor([1, 2, 3]), shape, schedule, steps=3, guidance=3.0, generator=t.Generator().manual_seed(0))
    assert set(batch_sizes) == {6}, "with guidance the model is called once per step on a doubled batch (prompt and 'no word')"
    assert set(ids[0].tolist()) == {1, 2, 3, utils.NULL_COLOUR}
    _passed("test_ddim_sample")


# ----------------------------------------------------------------------------------------------------------------
# Part 3: heat maps on scenes with known masks
# ----------------------------------------------------------------------------------------------------------------


def test_attention_on_scenes(attention_on_scenes: Callable, CrossAttention: type, make_schedule: Callable, q_sample: Callable):
    t.manual_seed(0)
    model = utils.TinyUNet(CrossAttention).eval()
    schedule = make_schedule(1000)
    scenes, _, colour, shape = utils.make_scenes(3, t.Generator().manual_seed(0))

    def run(c=colour, s=shape, step=300, seed=1):
        return attention_on_scenes(model, scenes, c, s, step, schedule, t.Generator().manual_seed(seed))

    maps = run()
    assert maps.shape == (3, 3, 32, 32), f"expected [batch, 3 words, 32, 32], got {tuple(maps.shape)}"
    assert not maps.requires_grad
    # Every cell shares out 1 in each of the five layers, and enlarging a map of ones gives ones.
    t.testing.assert_close(maps.sum(1), t.full((3, 32, 32), 5.0), atol=1e-3, rtol=0, msg=lambda m: f"add up all five layers; in each, a cell's shares sum to 1 over the words. {m}")
    # The same call by hand.
    noise = t.randn(scenes.shape, generator=t.Generator().manual_seed(1))
    steps = t.full((3,), 300)
    with t.no_grad():
        model(q_sample(scenes, steps, noise, schedule["alpha_bar"]), steps, colour, shape)
    by_hand = t.zeros(3, 3, 32, 32)
    for layer in model.cross_attention_layers().values():
        side = math.isqrt(layer.attn.shape[2])
        for word in range(3):
            square = layer.attn[..., word].mean(1).reshape(3, 1, side, side)
            by_hand[:, word] += F.interpolate(square, size=(32, 32), mode="bilinear", align_corners=False)[:, 0]
    t.testing.assert_close(maps, by_hand, atol=1e-4, rtol=1e-3)
    t.testing.assert_close(run(), maps, msg="the same generator seed must give the same maps")
    assert not t.allclose(run(step=900), maps, atol=1e-4), "`step` has no effect"
    assert not t.allclose(run(c=(colour + 1) % 4), maps, atol=1e-4), "`colour` has no effect"
    assert not t.allclose(run(s=(shape + 1) % 3), maps, atol=1e-4), "`shape` has no effect"
    _passed("test_attention_on_scenes")


def test_lie_about_the_colour(lie_about_the_colour: Callable, CrossAttention: type, make_schedule: Callable):
    t.manual_seed(0)
    model = utils.TinyUNet(CrossAttention).eval()
    schedule = make_schedule(1000)
    scenes, _, colour, shape = utils.make_scenes(40, t.Generator().manual_seed(0))
    seen = []
    hook = model.register_forward_pre_hook(lambda module, args: seen.append([a.clone() for a in args]))
    false_colour, true_maps, false_maps = lie_about_the_colour(model, scenes, colour, shape, schedule, steps=(200, 600), seed=1)
    hook.remove()
    assert false_colour.shape == (40,) and not bool((false_colour == colour).any()), "a false colour is never the true one"
    assert bool(((false_colour >= 0) & (false_colour < 4)).all()), "the four colours have the ids 0 to 3; 4 is the 'no word' id"
    assert len(((false_colour - colour) % 4).unique()) == 3, "each of the three other colours should come up"
    assert true_maps.shape == false_maps.shape == (40, 32, 32), "return [batch, 32, 32] maps of the colour word"
    runs = {}
    for x, step, c, s in seen:
        assert t.equal(s, shape), "the shape word stays true in both prompts"
        assert t.equal(c, colour) or t.equal(c, false_colour), "every run uses the true colours or the false ones"
        runs[int(step[0]), "true" if t.equal(c, colour) else "false"] = x
    assert set(runs) == {(step, which) for step in (200, 600) for which in ("true", "false")}, f"run both prompts at every noise level, got {sorted(runs)}"
    for step in (200, 600):
        assert t.equal(runs[step, "true"], runs[step, "false"]), "the two prompts must see the same noisy scenes, otherwise more than the word differs"
        signal = float(schedule["alpha_bar"][step])
        spread = float((runs[step, "true"] - signal**0.5 * scenes).std()) / (1 - signal) ** 0.5
        assert abs(spread - 1) < 0.02, f"at step {step} the model should see the scenes noised to that step, with noise of variance 1 (yours has a spread of {spread:.2f})"
    # The same maps by hand, from the noisy scenes that the model was shown.
    for which, words, maps in (("true", colour, true_maps), ("false", false_colour, false_maps)):
        by_hand = t.zeros(40, 32, 32)
        for step in (200, 600):
            with t.no_grad():
                model(runs[step, which], t.full((40,), step), words, shape)
            for layer in model.cross_attention_layers().values():
                side = math.isqrt(layer.attn.shape[2])
                square = layer.attn[..., 1].mean(1).reshape(40, 1, side, side)
                by_hand += F.interpolate(square, size=(32, 32), mode="bilinear", align_corners=False)[:, 0]
        t.testing.assert_close(maps, by_hand / (2 * 5), atol=1e-4, rtol=1e-3, msg=lambda m: f"average over the noise levels and the five layers. {m}")
    _passed("test_lie_about_the_colour")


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


def test_map_without_words(map_without_words: Callable, make_schedule: Callable):
    schedule = make_schedule(1000)
    scenes, masks, _, _ = utils.make_scenes(60, t.Generator().manual_seed(3))
    clean = {**schedule, "alpha_bar": t.ones(1001)}  # a schedule that never adds noise, so the answer can be worked out
    out = map_without_words(scenes, clean, steps=(100, 300), seed=0)
    assert out.shape == (60, 32, 32), f"return one map per scene, [batch, 32, 32], got {tuple(out.shape)}"
    padded = F.pad(scenes, (1, 1, 1, 1))
    neighbours = F.pad(t.ones(1, 1, 32, 32), (1, 1, 1, 1))
    smooth = padded.unfold(2, 3, 1).unfold(3, 3, 1).sum((-1, -2)) / neighbours.unfold(2, 3, 1).unfold(3, 3, 1).sum((-1, -2))
    expected = smooth.max(1).values - smooth.min(1).values
    t.testing.assert_close(out, expected, atol=1e-5, rtol=1e-4, msg=lambda m: f"average over 3 x 3 cells first, and then take the largest minus the smallest channel. {m}")
    maps = map_without_words(scenes, schedule, steps=(100, 200, 300, 400), seed=0)
    grey, background = masks[:, 1], ~masks.any(1)
    assert float((maps - expected).abs().mean()) > 0.02, "noise the scenes to each of the steps before you average them"
    kept = float(maps[masks[:, 0]].mean() / expected[masks[:, 0]].mean())
    signal = float(schedule["alpha_bar"][[100, 200, 300, 400]].sqrt().mean())
    assert abs(kept - signal) < 0.12, f"use each of the four noise levels once: about {signal:.2f} of the colour should be left, yours has {kept:.2f}"
    assert float(maps[grey].mean()) < 1.6 * float(maps[background].mean()), "grey has three equal channels, so it should be as dark as the background"
    one = map_without_words(scenes, schedule, steps=(400,), seed=0)
    assert float(maps[background].mean()) < 0.6 * float(one[background].mean()), "average the noisy pictures of all steps: the noise should get weaker"
    t.testing.assert_close(map_without_words(scenes, schedule, steps=(100, 200, 300, 400), seed=0), maps, msg="the same seed must give the same maps")
    other = map_without_words(scenes, schedule, steps=(100, 200, 300, 400), seed=1)
    assert float((other - maps).abs().mean()) > 1e-3, "another seed must give other noise: pass `seed` to the generator"
    twins = map_without_words(scenes[:1].repeat(2, 1, 1, 1), schedule, steps=(100, 200, 300, 400), seed=0)
    assert float((twins[0] - twins[1]).abs().mean()) > 1e-3, "every scene needs its own noise: draw it in the shape of `scenes`"
    _passed("test_map_without_words")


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
    assert float(mask_iou(t.ones(1, 8, 8), t.zeros(1, 8, 8, dtype=t.bool))[0]) == 0.0, "if nothing is kept and the mask is empty, the score is 0, not nan"
    batch = t.cat([heat, heat * 3, t.ones(1, 8, 8)])
    out = mask_iou(batch, t.cat([mask, mask, mask]))
    assert out.shape == (3,) and abs(float(out[0]) - 1) < 1e-6 and abs(float(out[1]) - 1) < 1e-6 and float(out[2]) == 0.0, "one IoU per map, each map rescaled on its own"
    assert float(mask_iou(heat, mask, 0.99)[0]) == 1.0
    edge = t.zeros(1, 8, 8)
    edge[0, 2:6, 2:4], edge[0, 2:6, 4:6] = 1.0, 0.5
    assert float(mask_iou(edge, mask, 0.5)[0]) == 1.0, "a cell that lies exactly on the threshold is kept (>=)"
    wide = t.zeros(1, 8, 8)
    wide[0, 1:7, 1:7] = 0.4
    wide[0, 2:6, 2:6] = 1.0
    assert float(mask_iou(wide, mask, 0.7)[0]) == 1.0 and float(mask_iou(wide, mask, 0.3)[0]) < 0.5, "a lower threshold keeps more pixels"
    _passed("test_mask_iou")


# ----------------------------------------------------------------------------------------------------------------
# Parts 1, 4 and 5: Stable Diffusion's heat maps, colour masks, and taking words away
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
    shared = t.tensor([[0.0, 0.3, 0.3, 0.4], [0.0, 0.1, 0.2, 0.7], [0.0, 0.5, 0.1, 0.4], [0.0, 0.0, 0.0, 1.0]])  # both pieces of a word in the same cells
    t.testing.assert_close(word_heatmap([shared], [1, 2], size=2), t.tensor([[0.6, 0.3], [0.6, 0.0]]), msg=lambda m: f"a word made of two tokens gets the sum of their shares in each cell. {m}")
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
    lenient = colour_mask(image, "red", min_saturation=0.25, min_value=0.1)
    assert t.equal(lenient, blocks(0, 1, 2, 3)), "`min_saturation` and `min_value` are arguments: lower limits must let pale and dark reds in"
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
    assert remove_word("a red cube, on white", "cube") == "a red cube, on white", "punctuation belongs to its word, so `cube` doesn't match `cube,`"
    prompt = "a red ball next to a blue cube on a white background"
    assert remove_word(prompt, "next") == "a red ball to a blue cube on a white background"
    assert len(remove_word(prompt, "blue").split()) == len(prompt.split()) - 1
    _passed("test_remove_word")


def test_word_status(word_status: Callable):
    def picture(*patches):  # patches of (rows, columns, colour) on light grey
        image = t.full((512, 512, 3), 0.8)
        for rows, columns, colour in patches:
            image[rows, columns] = t.tensor(colour)
        return image

    left, corner = slice(0, 256), slice(0, 48)  # 48 x 48 pixels are 6 x 6 cells: 0.88% of the picture
    green, dark_green, pale_green = (0.1, 0.8, 0.1), (0.0, 0.2, 0.02), (0.5, 0.85, 0.5)
    assert word_status(picture((left, left, green)), "green") == "drawn"
    assert word_status(picture((left, left, green)), "red") == "missing"
    assert word_status(picture((corner, corner, green)), "green") == "drawn", "0.88% of the cells is above MIN_SHARE = 0.5%"
    just = slice(0, 40)  # 5 x 5 cells: 0.61%
    assert word_status(picture((just, just, green)), "green") == "drawn", "0.61% of the cells is above MIN_SHARE = 0.5%"
    assert word_status(picture((just, just, dark_green)), "green") == "unclear", "0.61% by the lenient mask alone is unclear, not missing"
    tiny = slice(0, 32)  # 4 x 4 cells: 0.39%
    assert word_status(picture((tiny, tiny, green)), "green") == "missing", "0.39% of the cells is below MIN_SHARE, by both masks"
    assert word_status(picture((left, left, dark_green)), "green") == "unclear", "dark green passes only the lenient mask (min_value=0.1)"
    assert word_status(picture((left, left, pale_green)), "green") == "unclear", "pale green passes only the lenient mask (min_saturation=0.3)"
    assert word_status(picture((corner, corner, dark_green), (left, slice(256, 512), green)), "green") == "drawn"
    # A pattern of thin green lines: 1% of the pixels, but no cell of the 64 x 64 grid is mostly green.
    lines = picture()
    lines[::100, :] = t.tensor(green)
    assert word_status(lines, "green") == "missing", "decide on the 64 x 64 grid (utils.shrink), not on the pixels"
    _passed("test_word_status")


def test_points_into(points_into: Callable):
    mask = t.zeros(64, 64, dtype=t.bool)
    mask[10:20, 30:40] = True
    heat = t.zeros(64, 64)
    heat[12:18, 32:38] = 1.0
    assert points_into(heat, mask) is True, "return a bool: True if the smoothed peak lies in the mask"
    assert points_into(heat, mask.T) is False
    spike = heat.clone()
    spike[50, 50] = 3.0  # a single noisy cell: 3 / 25 after smoothing, against 1 on the patch
    assert points_into(spike, mask) is True, "smooth the map over 5 x 5 cells before you take the maximum"
    assert points_into(heat + 100, mask) is True, "a constant offset must not matter: at the border, average only over cells that exist"
    corner = t.zeros(64, 64)
    corner[:3, :3] = 1.0
    in_corner = t.zeros(64, 64, dtype=t.bool)
    in_corner[:3, :3] = True
    rival_patch = corner.clone()
    rival_patch[40:45, 40:45] = 0.6  # average 0.6 inside; the corner averages 1.0 over the 9 cells that exist, and 0.36 with zero padding
    assert points_into(rival_patch, in_corner) is True, "at the border, average only over the neighbours that exist (no zeros from the padding)"
    assert points_into(-heat, mask) is False
    narrow, wide = heat.clone(), heat.clone()
    narrow[50:53, 50:53] = 1.5  # 3 x 3 cells: the higher peak if you smooth over 3 x 3, but only 0.54 over 5 x 5
    wide[45:54, 45:54] = 0.8  # 9 x 9 cells: the higher peak if you smooth over 7 x 7
    assert points_into(narrow, mask) is True and points_into(wide, mask) is True, "smooth over 5 x 5 cells, not fewer and not more"
    slope = t.zeros(64, 64)
    slope[12:18, 36:46] = t.linspace(0.6, 1.0, 10)  # bright from inside the mask to 6 cells beyond it, and brightest outside
    assert points_into(slope, mask) is False, "only the single brightest cell of the smoothed map counts, not everything bright, and not cells near the mask"
    _passed("test_points_into")


def _fake_words() -> list[utils.ColourWord]:
    """Eight pictures with two colour words each, and maps and masks whose answers we know."""

    def spot(row: int, col: int, height: float = 1.0) -> t.Tensor:
        heat = t.zeros(64, 64)
        heat[row : row + 8, col : col + 8] = height
        return heat

    top_left, bottom_right, top_right, bottom_left, middle = (4, 4), (40, 40), (4, 40), (40, 4), (28, 28)
    generator = t.Generator().manual_seed(0)
    # prompt, seed, status 1, status 2, place of map 1, of map 2, of mask 1, of mask 2
    table = [
        ("a red ball next to a blue cube, x", 0, "drawn", "missing", top_left, top_left, top_left, None),
        ("a red ball next to a blue cube, x", 1, "drawn", "drawn", top_left, bottom_right, top_left, bottom_right),
        ("a red ball next to a green cube, x", 0, "missing", "unclear", middle, top_left, None, None),
        ("a blue ball next to a red cube, x", 1, "missing", "drawn", top_right, bottom_left, None, top_right),
        ("a green ball next to a blue cube, x", 1, "drawn", "missing", middle, top_right, top_left, None),
        ("a yellow ball next to a green cube, x", 0, "unclear", "drawn", top_left, top_right, None, top_right),
        ("a yellow ball next to a green cube, x", 1, "missing", "drawn", bottom_left, top_left, None, bottom_left),
        ("a blue ball next to a yellow cube, x", 0, "drawn", "unclear", top_right, top_left, top_right, None),
    ]
    words = []
    for number, (prompt, seed, status1, status2, map1, map2, mask1, mask2) in enumerate(table, start=1):
        text = prompt.replace(",", "").split()
        picture = t.rand(512, 512, 3, generator=generator)
        pair = [
            utils.ColourWord(
                prompt=prompt, seed=seed, colour=text[i], noun=text[i + 1], position=i + 1, picture=picture, status=status,
                heatmap=spot(*place, height=32.0 * number), noun_heatmap=spot(*middle), mask=spot(*(mask or (0, 0))).bool() & (mask is not None),
            )
            for i, status, place, mask in ((1, status1, map1, mask1), (6, status2, map2, mask2))
        ]
        pair[0].rival, pair[1].rival = pair[1], pair[0]
        words += pair
    return words


def test_where_maps_point(where_maps_point: Callable, points_into: Callable):
    frame = where_maps_point(_fake_words())
    columns = ["prompt", "seed", "colour", "status", "own map", "other pictures", "highest share"]
    assert set(columns) <= set(frame.columns), f"expected the columns {columns}, got {list(frame.columns)}"
    # colour, seed, status, own map in the target, share of the other pictures' maps in the target (worked out by hand)
    expected = [
        ("red", 0, "drawn", True, 0.0),  # the one red word with another prompt and another seed points to the bottom left
        ("blue", 0, "missing", True, 0.0),  # target: the red ball, top left. Two other blue maps, both top right
        ("red", 1, "drawn", True, 0.0),
        ("blue", 1, "drawn", True, 0.0),
        ("blue", 1, "missing", True, 0.5),  # target: the red cube, top right. Other blue maps: top left and top right
        ("red", 1, "drawn", False, 0.0),
        ("green", 1, "drawn", False, 0.5),  # other green maps: top left (an unclear word, but its map counts) and top right
        ("blue", 1, "missing", False, 0.5),  # target: the green ball, top left. Other blue maps: top left and top right
        ("green", 0, "drawn", True, 0.0),
        ("yellow", 1, "missing", True, 0.0),
        ("green", 1, "drawn", False, 0.0),
        ("blue", 0, "drawn", True, 2 / 3),  # other blue maps: bottom right, top right, top right
    ]
    assert len(frame) == len(expected), (
        f"expected {len(expected)} rows, got {len(frame)}: skip unclear words, and missing words whose rival was not drawn either"
    )
    for (_, row), (colour, seed, status, own, others) in zip(frame.iterrows(), expected):
        name = f'"{colour}" ({status}, seed {seed}) in {row["prompt"]!r}'
        assert (row["colour"], row["seed"], row["status"]) == (colour, seed, status), f"one row per judged word, in the order of the list: expected {name}"
        assert bool(row["own map"]) == own, f"{name}: `own map` should be {own} (drawn words aim at their own mask, missing words at the rival's)"
        assert abs(float(row["other pictures"]) - others) < 1e-6, (
            f"{name}: `other pictures` should be {others:.2f}, got {float(row['other pictures']):.2f} (same colour, another prompt, another seed, any status)"
        )
    shares = [32.0 * n / utils.N_TABLES for n in (1, 1, 2, 2, 4, 4, 5, 5, 6, 7, 7, 8)]
    assert all(abs(a - b) < 1e-6 for a, b in zip(frame["highest share"], shares)), "`highest share` is the map's maximum divided by utils.N_TABLES"
    _passed("test_where_maps_point")


def test_change_map(change_map: Callable):
    before = t.zeros(128, 128, 3)
    after = before.clone()
    after[:32, 32:64] = t.tensor([0.9, 0.0, 0.0])
    out = change_map(before, after, size=4)
    expected = t.zeros(4, 4)
    expected[0, 1] = 0.3  # one of three channels changed by 0.9
    t.testing.assert_close(out, expected)
    t.testing.assert_close(change_map(after, before, size=4), expected, msg="a loss counts as much as a gain: take absolute values")
    swap = before.clone()
    swap[:32, :32] = t.tensor([0.6, -0.6, 0.0])
    assert abs(float(change_map(before, swap, size=4)[0, 0]) - 0.4) < 1e-4, "take the absolute value before you average over the channels"
    checker = before.clone()
    checker[::2, :32] = 0.5
    checker[1::2, :32] = -0.5
    assert abs(float(change_map(before, checker, size=4)[0, 0]) - 0.5) < 1e-4, "take the absolute value before you average over the pixels of a cell"
    half = before.clone()
    half[1:17, :32] = t.tensor([0.9, 0.0, 0.0])
    assert abs(float(change_map(before, half, size=4)[0, 0]) - 0.15) < 1e-4, "half of the cell's pixels changed: average over all pixels of the cell"
    assert change_map(t.rand(512, 512, 3), t.rand(512, 512, 3)).shape == (64, 64)
    # The red ball that jumps: the red area is unchanged, the change map sees both places.
    left, right = t.ones(128, 128, 3), t.ones(128, 128, 3)
    left[32:64, :32] = right[32:64, 96:] = t.tensor([1.0, 0.0, 0.0])
    moved = change_map(left, right, size=4)
    assert float(moved[1, 0]) > 0.5 and float(moved[1, 3]) > 0.5 and float(moved.sum()) < 1.4
    _passed("test_change_map")


def test_agreement(agreement: Callable):
    generator = t.Generator().manual_seed(0)
    a, b = t.rand(64, 64, generator=generator), t.rand(64, 64, generator=generator)
    b = b + 0.5 * a
    reference = float(t.corrcoef(t.stack([a.flatten(), b.flatten()]))[0, 1])
    assert isinstance(agreement(a, b), float), "return a float"
    assert abs(agreement(a, b) - reference) < 1e-4, f"expected the Pearson correlation {reference:.4f}, got {agreement(a, b):.4f}"
    assert abs(agreement(a, 3 * a + 7) - 1) < 1e-4 and abs(agreement(a, -a) + 1) < 1e-4
    assert abs(agreement(a.T, b) - agreement(a, b)) > 0.05, "compare the maps cell by cell"
    assert agreement(t.ones(8, 8), t.rand(8, 8)) == 0.0 and agreement(t.rand(8, 8), t.zeros(8, 8)) == 0.0, "a constant map agrees with nothing: return 0"
    _passed("test_agreement")


def test_own_against_rival(own_against_rival: Callable, change_map: Callable, agreement: Callable):
    words = _fake_words()
    words = [w for w in words if any(o.colour == w.colour and o.seed != w.seed and o.prompt != w.prompt for o in words)]
    generator = t.Generator().manual_seed(1)
    after = {}
    for i, word in enumerate(words):  # each deletion changes the upper or the lower part of the picture a little
        noise = 0.2 * t.rand(512, 512, 3, generator=generator)
        noise[: 64 * (1 + i % 5)] = 0
        after[word.key] = (word.picture + noise).clamp(0, 1)
    frame = own_against_rival(words, after)
    columns = ["prompt", "seed", "colour", "status", "own", "rival", "other pictures", "colour mask", "own - rival"]
    assert set(columns) <= set(frame.columns), f"expected the columns {columns}, got {list(frame.columns)}"
    assert len(frame) == len(words), f"one row per word: expected {len(words)}, got {len(frame)}"
    for word, (_, row) in zip(words, frame.iterrows()):
        change = change_map(word.picture, after[word.key])
        assert (row["prompt"], row["seed"], row["colour"], row["status"]) == (word.prompt, word.seed, word.colour, word.status), "keep the order of the list"
        others = [agreement(w.heatmap, change) for w in words if w.colour == word.colour and w.seed != word.seed and w.prompt != word.prompt]
        expected = {
            "own": agreement(word.heatmap, change),
            "rival": agreement(word.rival.heatmap, change),
            "other pictures": sum(others) / len(others),
            "colour mask": agreement(word.mask.float(), change),
        }
        for column, value in expected.items():
            assert abs(row[column] - value) < 1e-4, f"{word}: `{column}` should be {value:.3f}, got {row[column]:.3f}"
        assert abs(row["own - rival"] - (row["own"] - row["rival"])) < 1e-6, "`own - rival` is the difference within the row"
    _passed("test_own_against_rival")


def test_block_looks(block_looks: Callable):
    scores = t.randn(2, 5, 7, generator=t.Generator().manual_seed(0)) * 3
    before = scores.clone()
    shares = block_looks(scores, [2, 4])
    assert t.equal(scores, before), "don't change `scores` itself: work on a copy"
    assert shares.shape == scores.shape
    assert bool((shares[..., [2, 4]] == 0).all()), "nobody may look at the blocked tokens"
    t.testing.assert_close(shares.sum(-1), t.ones(2, 5), msg=lambda m: f"each cell's remaining shares must add up to 1. {m}")
    plain = scores.softmax(-1)
    plain[..., [2, 4]] = 0
    t.testing.assert_close(shares, plain / plain.sum(-1, keepdim=True), msg=lambda m: f"the other tokens keep their proportions. {m}")
    t.testing.assert_close(block_looks(scores, []), scores.softmax(-1), msg="with nothing blocked, this is the ordinary softmax")
    _passed("test_block_looks")


def test_swap_tokens(swap_tokens: Callable):
    # Every entry is different, so that a vector can be recognised in each of its coordinates.
    base = t.arange(77.0 * 4).reshape(77, 4)
    donor = 1000 + base
    before = base.clone(), donor.clone()
    for positions in ([2], [7], list(range(17, 77))):
        out = swap_tokens(base, donor, positions)
        assert out.shape == (77, 4), f"expected one vector for each of the 77 positions, got {tuple(out.shape)}"
        rest = [k for k in range(77) if k not in positions]
        t.testing.assert_close(out[positions], donor[positions], msg=f"the vectors at {positions[:3]}... should come from `donor`, whole and in place")
        t.testing.assert_close(out[rest], base[rest], msg="all the other vectors should come from `base`, each at its own position")
        assert t.equal(base, before[0]) and t.equal(donor, before[1]), "don't change the inputs: the next mixture needs them again"
    _passed("test_swap_tokens")


def test_who_wins(who_wins: Callable):
    colours = {"red": (0.85, 0.05, 0.05), "green": (0.1, 0.8, 0.1), "blue": (0.1, 0.2, 0.85), "yellow": (0.9, 0.85, 0.1)}

    def picture(*names):  # one large patch per named colour, on light grey
        image = t.full((512, 512, 3), 0.8)
        for i, name in enumerate(names):
            pale = name.startswith("pale ")  # too pale to count as drawn, too much of it to count as missing
            patch = t.tensor(colours[name.removeprefix("pale ")])
            image[100:250, 10 + 165 * i : 160 + 165 * i] = 0.45 * patch + 0.55 * patch.max() if pale else patch
        return image

    def pair(prompt, seed, *status):
        text = prompt.replace(",", "").split()
        original = picture(*(text[i] for i, st in zip((1, 6), status) if st == "drawn"))
        blank = t.zeros(64, 64)
        two = [utils.ColourWord(prompt, seed, text[i], text[i + 1], i + 1, original, st, blank, blank, blank.bool()) for i, st in zip((1, 6), status)]
        two[0].rival, two[1].rival = two[1], two[0]
        return two

    first, second = pair("a red ball next to a blue cube, x", 0, "drawn", "drawn")  # the second colour is green for both
    third, _ = pair("a green ball next to a yellow cube, x", 1, "drawn", "missing")  # the second colour is blue
    words = [first, second, third]
    assert all(word.status == "drawn" for word in words)
    mixture_1 = {first.key: picture("green", "blue", "pale red"), second.key: picture("blue", "pale red"), third.key: picture("green", "blue")}
    mixture_2 = {first.key: picture("red"), second.key: picture("green", "red"), third.key: picture("yellow")}
    frame = who_wins(words, mixture_1, mixture_2)
    nan = float("nan")  # the other word wasn't drawn in the original picture
    expected = {  # worked out by hand
        "mixture": [1, 2, 1, 2, 1, 2],
        "own token": [0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
        "other tokens": [1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
        "other word": [1.0, 0.0, 0.0, 1.0, nan, nan],
    }
    assert {"prompt", "seed", *expected} <= set(frame.columns), f"expected the columns prompt, seed, {', '.join(expected)}, got {list(frame.columns)}"
    assert len(frame) == 6, f"expected two rows per word, one for each mixture, got {len(frame)} rows for 3 words"
    assert [tuple(row) for row in zip(frame["prompt"], frame["seed"])] == [(w.prompt, w.seed) for w in words for _ in range(2)], (
        "keep the order of the words, and give mixture 1 before mixture 2 for each of them"
    )
    for column, values in expected.items():
        got, want = t.tensor([float(v) for v in frame[column]]), t.tensor(values).float()
        assert t.equal(got.isnan(), want.isnan()), f"`{column}`: nan exactly where the other word was not drawn in the original picture, got {got.tolist()}"
        assert t.equal(got.nan_to_num(), want.nan_to_num()), (
            f"`{column}`: expected {values}, got {got.tolist()}. In mixture 1 the own token names the first colour, and in mixture 2 the second one. Only \"drawn\" counts, not \"unclear\""
        )
    _passed("test_who_wins")
