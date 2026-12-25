"""13.1 Diffusion Models and Cross-Attention Attribution: the section's tests against the solutions, and wrong variants that must fail.

No model is downloaded and no GPU is used: the samplers are checked against a "perfect" denoiser for a one-image dataset, attention
against `F.scaled_dot_product_attention`, and the rest against hand-worked fixtures.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest
import torch as t

PART = "chapter13_image_generation_interpretability.exercises.part1_diffusion_cross_attention"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


@pytest.fixture(autouse=True)
def seeded():
    t.manual_seed(0)


def variant(sol, name, old, new):
    """The solution function or class `name` with one piece of its source replaced: a deliberately wrong version."""
    source = textwrap.dedent(inspect.getsource(getattr(sol, name)))
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    namespace = dict(vars(sol))
    exec(compile(source.replace(old, new), name, "exec"), namespace)
    return namespace[name]


def fails(test, *args):
    try:
        test(*args)
    except Exception:  # a wrong variant may fail by assertion or by crashing
        return True
    return False


def test_all_section_tests_pass_with_the_solutions(sol, tests_mod):
    tests_mod.test_make_schedule(sol.make_schedule)
    tests_mod.test_q_sample(sol.q_sample, sol.make_schedule)
    tests_mod.test_diffusion_loss(sol.diffusion_loss, sol.make_schedule)
    tests_mod.test_cross_attention(sol.CrossAttention)
    tests_mod.test_train_tiny_ddpm(sol.train_tiny_ddpm, sol.make_schedule)
    tests_mod.test_ddpm_sample(sol.ddpm_sample, sol.make_schedule)
    tests_mod.test_ddim_sample(sol.ddim_sample, sol.make_schedule)
    tests_mod.test_capture_cross_attention(sol.capture_cross_attention, sol.CrossAttention, sol.make_schedule)
    tests_mod.test_aggregate_maps(sol.aggregate_maps)
    tests_mod.test_mask_iou(sol.mask_iou)
    tests_mod.test_word_heatmap(sol.word_heatmap)
    tests_mod.test_colour_mask(sol.colour_mask)
    tests_mod.test_remove_word(sol.remove_word)
    tests_mod.test_token_ablation_effect(sol.token_ablation_effect, sol.colour_mask)


# --- Wrong variants: each must fail the test of the function it breaks --------------------------------------------


def test_make_schedule_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "make_schedule", old, new)  # noqa: E731
    assert fails(tests_mod.test_make_schedule, bad("alpha_bar = t.cat([t.ones(1), t.cumprod(alphas, dim=0)])", "alpha_bar = t.cumprod(alphas, dim=0)")), "no leading 1"
    assert fails(tests_mod.test_make_schedule, bad("alpha_bar = t.cat([t.ones(1), t.cumprod(alphas, dim=0)])", "alpha_bar = t.cat([t.cumprod(alphas, dim=0), t.ones(1)])")), "the 1 at the wrong end"
    assert fails(tests_mod.test_make_schedule, bad("alphas = 1 - betas", "alphas = betas")), "alphas = betas"
    assert fails(tests_mod.test_make_schedule, bad("t.cumprod(alphas, dim=0)", "t.cumsum(alphas, dim=0)")), "a running sum"
    assert fails(tests_mod.test_make_schedule, bad(', "T": T}', '}')), "no T entry, which the training loss and samplers read"


def test_q_sample_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "q_sample", old, new)  # noqa: E731
    assert fails(tests_mod.test_q_sample, bad("a.sqrt() * x0 + (1 - a).sqrt() * noise", "a * x0 + (1 - a) * noise"), sol.make_schedule), "no square roots"
    assert fails(tests_mod.test_q_sample, bad("a.sqrt() * x0 + (1 - a).sqrt() * noise", "(1 - a).sqrt() * x0 + a.sqrt() * noise"), sol.make_schedule), "signal and noise swapped"
    assert fails(tests_mod.test_q_sample, bad("a.sqrt() * x0 + (1 - a).sqrt() * noise", "a.sqrt() * x0 + noise"), sol.make_schedule), "noise at full strength"
    assert fails(tests_mod.test_q_sample, bad("a = alpha_bar[t].view(-1, 1, 1, 1)", "a = alpha_bar[t - 1].view(-1, 1, 1, 1)"), sol.make_schedule), "off by one in the step"


def test_diffusion_loss_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "diffusion_loss", old, new)  # noqa: E731
    assert fails(tests_mod.test_diffusion_loss, bad("F.mse_loss(model(x_t, steps, colour, shape), noise)", "F.mse_loss(model(x_t, steps, colour, shape), x0)"), sol.make_schedule), "regress x0 instead of the noise"
    assert fails(tests_mod.test_diffusion_loss, bad('t.randint(1, schedule["T"] + 1,', 't.randint(0, schedule["T"],'), sol.make_schedule), "steps 0 to T - 1"
    assert fails(tests_mod.test_diffusion_loss, bad("F.mse_loss(model(x_t, steps, colour, shape), noise)", 'F.mse_loss(model(x_t, steps, colour, shape), noise, reduction="sum")'), sol.make_schedule), "a sum, not a mean"
    assert fails(tests_mod.test_diffusion_loss, bad("F.mse_loss(model(x_t, steps, colour, shape), noise)", "F.mse_loss(model(x_t, steps, colour, shape), t.randn_like(noise))"), sol.make_schedule), "a different noise draw as the target"


def test_cross_attention_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "CrossAttention", old, new)  # noqa: E731
    assert fails(tests_mod.test_cross_attention, bad(".softmax(dim=-1)  # [batch, heads, pixels, words]", ".softmax(dim=-2)  # [batch, heads, pixels, words]")), "softmax over the pixels"
    assert fails(tests_mod.test_cross_attention, bad("/ math.sqrt(head_dim)", "/ 1.0")), "no scaling"
    assert fails(tests_mod.test_cross_attention, bad("self.attn = probs.detach()", "self.attn = probs")), "stores a tensor with a graph"
    assert fails(tests_mod.test_cross_attention, bad("v = self.to_v(text).view", "v = self.to_k(text).view")), "values from the key projection"
    assert fails(tests_mod.test_cross_attention, bad("(probs @ v).transpose(1, 2).reshape(batch, pixels, dim)", "(probs @ v).reshape(batch, pixels, dim)")), "heads merged without transposing"
    assert fails(tests_mod.test_cross_attention, bad("self.attn = probs.detach()", "self.attn = None")), "does not store the attention"


def test_train_tiny_ddpm_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "train_tiny_ddpm", old, new)  # noqa: E731
    assert fails(tests_mod.test_train_tiny_ddpm, bad("optimiser.step()", "pass"), sol.make_schedule), "never steps"
    assert fails(tests_mod.test_train_tiny_ddpm, bad("loss.backward()", "(-loss).backward()"), sol.make_schedule), "climbs the loss"
    assert fails(tests_mod.test_train_tiny_ddpm, bad("< 0.1", "< 0.0"), sol.make_schedule), "never drops the prompt"
    assert fails(tests_mod.test_train_tiny_ddpm, bad("shape = t.where(drop, utils.NULL_SHAPE, shape)", "shape = shape"), sol.make_schedule), "drops only the colour"
    assert fails(tests_mod.test_train_tiny_ddpm, bad("< 0.1", "< 0.5"), sol.make_schedule), "drops half the prompts"


def test_ddpm_sample_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "ddpm_sample", old, new)  # noqa: E731
    assert fails(tests_mod.test_ddpm_sample, bad("variance = betas[step - 1] * (1 - alpha_bar[step - 1]) / (1 - alpha_bar[step])", "variance = betas[step - 1]"), sol.make_schedule), "variance beta instead of the posterior variance"
    assert fails(tests_mod.test_ddpm_sample, bad("/ alphas[step - 1].sqrt()", ""), sol.make_schedule), "missing 1/sqrt(alpha)"
    assert fails(tests_mod.test_ddpm_sample, bad("betas[step - 1] / (1 - alpha_bar[step]).sqrt()", "betas[step - 1] / (1 - alpha_bar[step - 1]).sqrt()"), sol.make_schedule), "alpha_bar off by one"


def test_ddim_sample_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "ddim_sample", old, new)  # noqa: E731
    assert fails(tests_mod.test_ddim_sample, bad("(1 - alpha_bar[nxt]).sqrt() * eps", "(1 - alpha_bar[nxt]).sqrt() * t.randn_like(x)"), sol.make_schedule), "fresh noise each step (eta > 0)"
    assert fails(tests_mod.test_ddim_sample, bad('t.linspace(schedule["T"], 0, steps + 1)', 't.linspace(schedule["T"], 1, steps + 1)'), sol.make_schedule), "never reaches t = 0"
    assert fails(tests_mod.test_ddim_sample, bad("alpha_bar[nxt].sqrt() * x0_guess", "alpha_bar[now].sqrt() * x0_guess"), sol.make_schedule), "jumps with the wrong alpha_bar"
    assert fails(tests_mod.test_ddim_sample, bad("callback(i, now)", "pass"), sol.make_schedule), "never calls the callback"
    assert fails(tests_mod.test_ddim_sample, bad("x0_guess = ((x - (1 - alpha_bar[now]).sqrt() * eps) / alpha_bar[now].sqrt())", "x0_guess = ((x - (1 - alpha_bar[now]).sqrt() * eps))"), sol.make_schedule), "x0 guess without dividing"


def test_capture_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "capture_cross_attention", old, new)  # noqa: E731
    assert fails(tests_mod.test_capture_cross_attention, bad("layer.attn[:batch]", "layer.attn[-batch:]"), sol.CrossAttention, sol.make_schedule), "reads the no-word half"
    assert fails(tests_mod.test_capture_cross_attention, bad(".mean(1)", ".sum(1)"), sol.CrossAttention, sol.make_schedule), "sums over heads"
    assert fails(tests_mod.test_capture_cross_attention, bad("maps[(step, name)]", "maps[(timestep, name)]"), sol.CrossAttention, sol.make_schedule), "keys by timestep instead of step number"
    assert fails(tests_mod.test_capture_cross_attention, bad("probs.transpose(1, 2).reshape(batch, -1, side, side)", "probs.reshape(batch, -1, side, side)"), sol.CrossAttention, sol.make_schedule), "tokens and pixels mixed up"


def test_aggregate_maps_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "aggregate_maps", old, new)  # noqa: E731
    assert fails(tests_mod.test_aggregate_maps, bad("return sum(", "return 0.5 * sum(")), "a scaled sum"
    assert fails(tests_mod.test_aggregate_maps, bad('mode="bilinear", align_corners=False', 'mode="nearest"')), "nearest upsampling"
    assert fails(tests_mod.test_aggregate_maps, bad("align_corners=False", "align_corners=True")), "aligned corners"
    assert fails(tests_mod.test_aggregate_maps, bad("size=(size, size)", "size=(size // 2, size // 2)")), "wrong size"


def test_mask_iou_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "mask_iou", old, new)  # noqa: E731
    assert fails(tests_mod.test_mask_iou, bad("kept = scaled >= threshold", "kept = heatmap >= threshold")), "an absolute threshold"
    assert fails(tests_mod.test_mask_iou, bad("union = (kept | mask).sum(dim=(1, 2)).float()", "union = kept.sum(dim=(1, 2)).float()")), "precision, not IoU"
    assert fails(tests_mod.test_mask_iou, bad("union = (kept | mask).sum(dim=(1, 2)).float()", "union = mask.sum(dim=(1, 2)).float()")), "recall, not IoU"
    assert fails(tests_mod.test_mask_iou, bad("low = heatmap.amin(dim=(1, 2), keepdim=True)", "low = heatmap.amin()")), "one minimum for the whole batch"
    assert fails(tests_mod.test_mask_iou, bad("kept = kept & (spread > 0)\n", "kept = kept | (spread == 0)\n")), "a constant map keeps everything"


def test_word_heatmap_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "word_heatmap", old, new)  # noqa: E731
    assert fails(tests_mod.test_word_heatmap, bad("attention[:, positions]", "attention[:, positions[:1]]")), "only a word's first token"
    assert fails(tests_mod.test_word_heatmap, bad(".reshape(1, 1, side, side)", ".reshape(side, side).T.reshape(1, 1, side, side)")), "a transposed grid"
    assert fails(tests_mod.test_word_heatmap, bad("attention[:, positions]", "attention[:, [p + 1 for p in positions]]")), "off by one token"
    assert fails(tests_mod.test_word_heatmap, bad("attention[:, positions].sum(dim=-1)", "attention.sum(dim=-1)")), "all tokens"


def test_colour_mask_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "colour_mask", old, new)  # noqa: E731
    assert fails(tests_mod.test_colour_mask, bad(" & (saturation > 0.5)", "")), "pale pixels count"
    assert fails(tests_mod.test_colour_mask, bad(" & (value > 0.35)", "")), "dark pixels count"
    assert fails(tests_mod.test_colour_mask, bad("if low < 0:", "if False:")), "red's hue does not wrap"
    assert fails(tests_mod.test_colour_mask, bad("low, high = HUE_RANGES[colour]", 'low, high = HUE_RANGES["red" if colour == "yellow" else colour]')), "yellow treated as red"


def test_remove_word_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "remove_word", old, new)  # noqa: E731
    assert fails(tests_mod.test_remove_word, bad("words.remove(word)  # removes the first equal element", "words = [w for w in words if w != word]")), "removes every occurrence"
    assert fails(tests_mod.test_remove_word, bad("words = prompt.split(\" \")", "words = list(prompt)")), "removes letters"
    assert fails(tests_mod.test_remove_word, bad("if word not in words:\n        return prompt", "if word not in words:\n        return prompt + ' '")), "changes the prompt when nothing matches"


def test_token_ablation_effect_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "token_ablation_effect", old, new)  # noqa: E731
    assert fails(tests_mod.test_token_ablation_effect, bad("(before - after) / before if before > 0 else 0.0", "before - after"), sol.colour_mask), "an absolute count"
    assert fails(tests_mod.test_token_ablation_effect, bad("(before - after) / before if before > 0 else 0.0", "(after - before) / before if before > 0 else 0.0"), sol.colour_mask), "the wrong sign"
    assert fails(tests_mod.test_token_ablation_effect, bad("(before - after) / before if before > 0 else 0.0", "(before - after) / before"), sol.colour_mask), "divides by zero"
    assert fails(tests_mod.test_token_ablation_effect, bad("colour_mask(edited, colour)", "colour_mask(edited, 'blue')"), sol.colour_mask), "the wrong colour"


# --- Wrong solutions that an earlier version of the tests accepted -------------------------------------------------

SCHED, CROSS = "make_schedule", "CrossAttention"
ONCE_ACCEPTED = {  # name: (solution, old source, new source, further arguments of its test)
    "loss draws its steps from the global state": ("diffusion_loss", "device=x0.device, generator=generator)\n    noise", "device=x0.device)\n    noise", (SCHED,)),
    "loss uses one step for the whole batch": ("diffusion_loss", "(x0.shape[0],), device=x0.device, generator=generator)", "(1,), device=x0.device, generator=generator).expand(x0.shape[0])", (SCHED,)),
    "loss swaps colour and shape": ("diffusion_loss", "model(x_t, steps, colour, shape)", "model(x_t, steps, shape, colour)", (SCHED,)),
    "loss is detached": ("diffusion_loss", "F.mse_loss(model(x_t, steps, colour, shape), noise)", "F.mse_loss(model(x_t, steps, colour, shape), noise).detach()", (SCHED,)),
    "attention output uses the detached copy": (CROSS, "self.attn = probs.detach()", "self.attn = probs = probs.detach()", ()),
    "training piles up gradients": ("train_tiny_ddpm", "optimiser.zero_grad()", "pass", (SCHED,)),
    "training drops whole batches": ("train_tiny_ddpm", "t.rand(batch_size, device=device, generator=generator)", "t.rand(1, device=device, generator=generator).expand(batch_size)", (SCHED,)),
    "training repeats one batch": ("train_tiny_ddpm", "utils.make_scenes(batch_size, generator, device)", "utils.make_scenes(batch_size, t.Generator().manual_seed(0), device)", (SCHED,)),
    "DDPM ignores the guidance": ("ddpm_sample", "colour, shape, guidance)", "colour, shape, 1.0)", (SCHED,)),
    "DDPM adds noise from the global state": ("ddpm_sample", "t.randn(x.shape, device=dev, generator=generator)", "t.randn(x.shape, device=dev)", (SCHED,)),
    "DDPM returns unclamped pixels": ("ddpm_sample", "return x.clamp(-1, 1)", "return x", (SCHED,)),
    "DDIM forgets to clip its guess": ("ddim_sample", "alpha_bar[now].sqrt()).clamp(-1, 1)", "alpha_bar[now].sqrt())", (SCHED,)),
    "DDIM calls back before the model": (
        "ddim_sample",
        "        eps = predict_noise(model, x, t.full((x.shape[0],), now, device=dev), colour, shape, guidance)\n        if callback is not None:\n            callback(i, now)\n",
        "        if callback is not None:\n            callback(i, now)\n        eps = predict_noise(model, x, t.full((x.shape[0],), now, device=dev), colour, shape, guidance)\n",
        (SCHED,),
    ),
    "IoU divides by the maximum only": ("mask_iou", "(heatmap - low) / spread.clamp(min=1e-12)", "heatmap / high.clamp(min=1e-12)", ()),
    "word map averages the calls": ("word_heatmap", "return aggregate_maps(maps, size)[0, 0]", "return aggregate_maps(maps, size)[0, 0] / len(maps)", ()),
}


@pytest.mark.parametrize("name", ONCE_ACCEPTED)
def test_once_accepted_wrong_solutions_now_fail(sol, tests_mod, name):
    function, old, new, extra = ONCE_ACCEPTED[name]
    test = getattr(tests_mod, "test_" + ("cross_attention" if function == CROSS else function))
    with pytest.raises(AssertionError):
        test(variant(sol, function, old, new), *(getattr(sol, e) for e in extra))
