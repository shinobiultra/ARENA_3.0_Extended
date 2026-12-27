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
    tests_mod.test_aggregate_maps(sol.aggregate_maps)
    tests_mod.test_attention_on_scenes(sol.attention_on_scenes, sol.CrossAttention, sol.make_schedule, sol.q_sample)
    tests_mod.test_lie_about_the_colour(sol.lie_about_the_colour, sol.CrossAttention, sol.make_schedule)
    tests_mod.test_map_without_words(sol.map_without_words, sol.make_schedule)
    tests_mod.test_mask_iou(sol.mask_iou)
    tests_mod.test_word_heatmap(sol.word_heatmap)
    tests_mod.test_colour_mask(sol.colour_mask)
    tests_mod.test_remove_word(sol.remove_word)
    tests_mod.test_word_status(sol.word_status)
    tests_mod.test_points_into(sol.points_into)
    tests_mod.test_where_maps_point(sol.where_maps_point, sol.points_into)
    tests_mod.test_change_map(sol.change_map)
    tests_mod.test_agreement(sol.agreement)
    tests_mod.test_own_against_rival(sol.own_against_rival, sol.change_map, sol.agreement)
    tests_mod.test_block_looks(sol.block_looks)
    tests_mod.test_swap_tokens(sol.swap_tokens)
    tests_mod.test_who_wins(sol.who_wins)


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
    test = lambda wrong: fails(tests_mod.test_ddim_sample, wrong, sol.make_schedule)  # noqa: E731
    assert test(bad("(1 - alpha_bar[nxt]).sqrt() * eps", "(1 - alpha_bar[nxt]).sqrt() * t.randn_like(x)")), "fresh noise each step (eta > 0)"
    assert test(bad('t.linspace(schedule["T"], 0, steps + 1)', 't.linspace(schedule["T"], 1, steps + 1)')), "never reaches t = 0"
    assert test(bad("alpha_bar[nxt].sqrt() * guess", "alpha_bar[now].sqrt() * guess")), "jumps with the wrong alpha_bar"
    assert test(bad("/ alpha_bar[now].sqrt()).clamp(-1, 1)", ").clamp(-1, 1)")), "a guess without the division"
    assert test(bad("        eps = (x - alpha_bar[now].sqrt() * guess) / (1 - alpha_bar[now]).sqrt()\n", "")), "jumps with the old noise after clipping"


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
    assert fails(tests_mod.test_colour_mask, bad(" & (saturation > min_saturation)", "")), "pale pixels count"
    assert fails(tests_mod.test_colour_mask, bad(" & (value > min_value)", "")), "dark pixels count"
    assert fails(tests_mod.test_colour_mask, bad("if low < 0:", "if False:")), "red's hue does not wrap"
    assert fails(tests_mod.test_colour_mask, bad("low, high = HUE_RANGES[colour]", 'low, high = HUE_RANGES["red" if colour == "yellow" else colour]')), "yellow treated as red"


def test_remove_word_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "remove_word", old, new)  # noqa: E731
    assert fails(tests_mod.test_remove_word, bad("words.remove(word)  # removes the first equal element", "words = [w for w in words if w != word]")), "removes every occurrence"
    assert fails(tests_mod.test_remove_word, bad("words = prompt.split(\" \")", "words = list(prompt)")), "removes letters"
    assert fails(tests_mod.test_remove_word, bad("if word not in words:\n        return prompt", "if word not in words:\n        return prompt + ' '")), "changes the prompt when nothing matches"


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
    "IoU divides by the maximum only": ("mask_iou", "(heatmap - low) / spread.clamp(min=1e-12)", "heatmap / high.clamp(min=1e-12)", ()),
    "loss never draws the last step": ("diffusion_loss", 't.randint(1, schedule["T"] + 1,', 't.randint(1, schedule["T"],', (SCHED,)),
    "saved attention is one token off": (CROSS, "self.attn = probs.detach()", "self.attn = probs.detach().roll(1, -1)", ()),
    "DDIM ignores the guidance": ("ddim_sample", "colour, shape, guidance)", "colour, shape, 3.0)", (SCHED,)),
    "IoU drops cells on the threshold": ("mask_iou", "scaled >= threshold", "scaled > threshold", ()),
    "IoU is nan for an empty union": ("mask_iou", "t.where(union > 0, intersection / union.clamp(min=1), t.zeros_like(union))", "intersection / union", ()),
    "word map takes the largest of a word's tokens": ("word_heatmap", ".sum(dim=-1)", ".amax(dim=-1)", ()),
    "removes a word with its comma": ("remove_word", 'words = prompt.split(" ")', 'words = prompt.replace(",", "").split(" ")', ()),
    "word map averages the calls": ("word_heatmap", "return aggregate_maps(maps, size)[0, 0]", "return aggregate_maps(maps, size)[0, 0] / len(maps)", ()),
}


@pytest.mark.parametrize("name", ONCE_ACCEPTED)
def test_once_accepted_wrong_solutions_now_fail(sol, tests_mod, name):
    function, old, new, extra = ONCE_ACCEPTED[name]
    test = getattr(tests_mod, "test_" + ("cross_attention" if function == CROSS else function))
    with pytest.raises(AssertionError):
        test(variant(sol, function, old, new), *(getattr(sol, e) for e in extra))


# --- The comparisons and controls of Parts 3 to 5 ------------------------------------------------------------------

COMPARISONS = {  # name: (solution, old source, new source, further arguments of its test)
    "scenes: tokens and cells mixed up": ("attention_on_scenes", "shares.transpose(1, 2).reshape(", "shares.reshape(", (CROSS, SCHED, "q_sample")),
    "scenes: heads summed": ("attention_on_scenes", "layer.attn.mean(dim=1)", "layer.attn.sum(dim=1)", (CROSS, SCHED, "q_sample")),
    "scenes: clean pictures": ("attention_on_scenes", 'model(q_sample(scenes, steps, noise, schedule["alpha_bar"].to(scenes.device)), steps', "model(scenes, steps", (CROSS, SCHED, "q_sample")),
    "scenes: noise from the global state": ("attention_on_scenes", "device=scenes.device, generator=generator)", "device=scenes.device)", (CROSS, SCHED, "q_sample")),
    "lie: the false colour may be true": ("lie_about_the_colour", "t.randint(1, 4,", "t.randint(0, 4,", (CROSS, SCHED)),
    "lie: always the next colour": ("lie_about_the_colour", "t.randint(1, 4,", "t.randint(1, 2,", (CROSS, SCHED)),
    "lie: different noise for the two prompts": ("lie_about_the_colour", "manual_seed(seed + step)", "manual_seed(seed + step + int(word[0]))", (CROSS, SCHED)),
    "lie: the model sees clean scenes": (
        "lie_about_the_colour", "step, schedule, same_noise", 'step, {**schedule, "alpha_bar": t.ones_like(schedule["alpha_bar"])}, same_noise', (CROSS, SCHED)
    ),
    "no word: clean scenes": ("map_without_words", 'schedule["alpha_bar"].to(scenes.device)', "t.ones(1001)", (SCHED,)),
    "no word: only one noise level": ("map_without_words", "for step in steps:", "for step in steps[-1:] * len(steps):", (SCHED,)),
    "no word: no smoothing": ("map_without_words", "kernel_size=3, stride=1, padding=1", "kernel_size=1, stride=1, padding=0", (SCHED,)),
    "no word: zeros beyond the border": ("map_without_words", ", count_include_pad=False", "", (SCHED,)),
    "no word: brightness instead of colour": ("map_without_words", "smooth.amax(dim=1) - smooth.amin(dim=1)", "smooth.mean(dim=1)", (SCHED,)),
    "no word: range before the smoothing": (
        "map_without_words",
        "smooth = F.avg_pool2d(total / len(steps), kernel_size=3, stride=1, padding=1, count_include_pad=False)\n    return smooth.amax(dim=1) - smooth.amin(dim=1)",
        "colourful = (total.amax(1) - total.amin(1)) / len(steps)\n    return F.avg_pool2d(colourful[:, None], 3, 1, 1, count_include_pad=False)[:, 0]",
        (SCHED,),
    ),
    "no word: noise from the global state": ("map_without_words", "device=scenes.device, generator=generator)", "device=scenes.device)", (SCHED,)),
    "lie: the shape word's map": ("lie_about_the_colour", "same_noise)[:, 1]", "same_noise)[:, 2]", (CROSS, SCHED)),
    "lie: not averaged over the layers": ("lie_about_the_colour", "total / (len(steps) * n_layers)", "total / len(steps)", (CROSS, SCHED)),
    "status: no unclear cases": ("word_status", '"unclear" if utils', '"missing" if utils', ()),
    "status: the lenient mask decides": ("word_status", "colour_mask(picture, colour))", "colour_mask(picture, colour, min_saturation=0.3, min_value=0.1))", ()),
    "status: pixels instead of cells": ("word_status", "utils.shrink(colour_mask(picture, colour))", "colour_mask(picture, colour)", ()),
    "peak: no smoothing": ("points_into", "F.avg_pool2d(heatmap[None, None], kernel_size=5, stride=1, padding=2, count_include_pad=False)", "heatmap", ()),
    "peak: zeros beyond the border": ("points_into", ", count_include_pad=False", "", ()),
    "peak: the lowest cell": ("points_into", "smooth.argmax()", "smooth.argmin()", ()),
    "point: missing words aim at their own empty mask": ("where_maps_point", "target = word.rival.mask", "target = word.mask", ("points_into",)),
    "point: unclear rivals count": ("where_maps_point", ' and word.rival.status == "drawn"', "", ("points_into",)),
    "point: the control may share the prompt": ("where_maps_point", " and w.prompt != word.prompt", "", ("points_into",)),
    "point: the control may share the seed": ("where_maps_point", " and w.seed != word.seed", "", ("points_into",)),
    "point: the control is another colour": ("where_maps_point", "w.colour == word.colour", "w.colour != word.colour", ("points_into",)),
    "point: shares summed over the tables": ("where_maps_point", " / utils.N_TABLES", "", ("points_into",)),
    "change: signed differences": ("change_map", "(after - before).abs()", "(after - before)", ()),
    "change: absolute value after the channels": ("change_map", "(after - before).abs().mean(dim=-1)", "(after - before).mean(dim=-1).abs()", ()),
    "change: summed over the channels": ("change_map", ".mean(dim=-1)", ".sum(dim=-1)", ()),
    "change: net colour area": ("change_map", "(after - before).abs().mean(dim=-1)", "(after.mean(-1) - before.mean(-1)).mean().abs().expand(before.shape[:2])", ()),
    "agreement: means not removed": ("agreement", "heatmap - heatmap.mean(), change - change.mean()", "heatmap, change", ()),
    "agreement: a covariance": ("agreement", "(a * b).sum() / norms", "(a * b).mean()", ()),
    "agreement: nan for a constant map": ("agreement", " if norms > 1e-12 else 0.0", "", ()),
    "rival: the word's own map twice": ("own_against_rival", "agreement(word.rival.heatmap, change)", "agreement(word.heatmap, change)", ("change_map", "agreement")),
    "rival: the noun's map": ("own_against_rival", "agreement(word.rival.heatmap, change)", "agreement(word.noun_heatmap, change)", ("change_map", "agreement")),
    "rival: the rival's change": ("own_against_rival", "after[word.key]", "after.get(word.rival.key, after[word.key])", ("change_map", "agreement")),
    "rival: the difference the wrong way round": ("own_against_rival", 'row["own"] - row["rival"]', 'row["rival"] - row["own"]', ("change_map", "agreement")),
    "rival: the control may share the seed": ("own_against_rival", " and w.seed != word.seed", "", ("change_map", "agreement")),
    "rival: the mask of the rival": ("own_against_rival", "word.mask.float()", "word.rival.mask.float()", ("change_map", "agreement")),
    "rival: the control may share the prompt": ("own_against_rival", " and w.prompt != word.prompt", "", ("change_map", "agreement")),
    "block: zero after the softmax": (
        "block_looks",
        "blocked = scores.clone()\n    blocked[..., positions] = -float(\"inf\")\n    return blocked.softmax(dim=-1)",
        "shares = scores.softmax(dim=-1)\n    shares[..., positions] = 0\n    return shares",
        (),
    ),
    "block: scores set to zero": ("block_looks", '-float("inf")', "0.0", ()),
    "block: changes its input": ("block_looks", "scores.clone()", "scores", ()),
    "block: blocks cells": ("block_looks", "blocked[..., positions] =", "blocked[:, positions] =", ()),
    "scenes: only the last layer": ("attention_on_scenes", "aggregate_maps(maps,", "aggregate_maps(maps[-1:],", (CROSS, SCHED, "q_sample")),
    "scenes: colour and shape swapped": ("attention_on_scenes", "steps, colour, shape)", "steps, shape, colour)", (CROSS, SCHED, "q_sample")),
    "lie: only one noise level": ("lie_about_the_colour", "for step in steps:", "for step in steps[:1]:", (CROSS, SCHED)),
    "lie: true and false swapped": ("lie_about_the_colour", "for word in (colour, false_colour)", "for word in (false_colour, colour)", (CROSS, SCHED)),
    "peak: anywhere near the mask": ("points_into", "mask.flatten()", "F.max_pool2d(mask[None, None].float(), 9, 1, 4).flatten()", ()),
    "peak: overlap of the bright half": ("points_into", "mask.flatten()[smooth.argmax()]", "(mask & (smooth[0, 0] > smooth.max() / 2)).any()", ()),
    "status: 0.8% of the cells": ("word_status", "MIN_SHARE", "0.008", ()),
    "peak: smoothed over 3 x 3": ("points_into", "kernel_size=5, stride=1, padding=2", "kernel_size=3, stride=1, padding=1", ()),
    "peak: smoothed over 7 x 7": ("points_into", "kernel_size=5, stride=1, padding=2", "kernel_size=7, stride=1, padding=3", ()),
    "point: one control picture": ("where_maps_point", "for w in others]", "for w in others[:1]]", ("points_into",)),
    "point: the control aims at its own mask": ("where_maps_point", "points_into(w.heatmap, target)", "points_into(w.heatmap, w.mask)", ("points_into",)),
    "change: one pixel per cell": (
        "change_map",
        "F.avg_pool2d(difference[None, None], (before.shape[0] // size, before.shape[1] // size))[0, 0]",
        "difference[:: before.shape[0] // size, :: before.shape[0] // size]",
        (),
    ),
    "change: the largest difference in a cell": ("change_map", "F.avg_pool2d", "F.max_pool2d", ()),
    "agreement: sign lost": ("agreement", "float((a * b).sum() / norms)", "abs(float((a * b).sum() / norms))", ()),
    "agreement: a slope": ("agreement", "a.norm() * b.norm()", "a.norm() ** 2", ()),
    "rival: one control picture": ("own_against_rival", "for w in others]", "for w in others[:1]]", ("change_map", "agreement")),
    "rival: the difference to the other pictures": ("own_against_rival", 'row["own"] - row["rival"]', 'row["own"] - row["other pictures"]', ("change_map", "agreement")),
    "block: a mild penalty": ("block_looks", '= -float("inf")', "-= 10", ()),
    "block: only the first head": ("block_looks", "blocked[..., positions]", "blocked[0][..., positions]", ()),
    "swap: changes its input": ("swap_tokens", "base.clone()", "base", ()),
    "swap: the other way round": ("swap_tokens", "out = base.clone()\n    out[positions] = donor[positions]", "out = donor.clone()\n    out[positions] = base[positions]", ()),
    "swap: only the first position": ("swap_tokens", "out[positions] = donor[positions]", "out[positions[0]] = donor[positions[0]]", ()),
    "swap: one coordinate for all": ("swap_tokens", "= donor[positions]", "= donor[positions][:, :1]", ()),
    "swap: everything behind the word as well": ("swap_tokens", "out[positions] = donor[positions]", "out[min(positions):] = donor[min(positions):]", ()),
    "contest: the same roles in both mixtures": ("who_wins", "(2, mixture_2, second, word.colour)", "(2, mixture_2, word.colour, second)", ()),
    "contest: the original pictures": ("who_wins", "picture = after[word.key]", "picture = word.picture", ()),
    "contest: a missing rival counts as lost": ("who_wins", "else np.nan", "else 0.0", ()),
    "contest: a missing rival counts if it appears": ("who_wins", ' if word.rival.status == "drawn" else np.nan', "", ()),
    "contest: mixture 1 twice": ("who_wins", "(2, mixture_2,", "(2, mixture_1,", ()),
    "contest: counts what isn't drawn": ("who_wins", '== "drawn")', '!= "drawn")', ()),
    "contest: unclear colours count as drawn": ("who_wins", '== "drawn")', '!= "missing")', ()),
    "contest: own and other tokens mixed up": ("who_wins", '"own token": drawn[own]', '"own token": drawn[others]', ()),
}


@pytest.mark.parametrize("name", COMPARISONS)
def test_wrong_comparisons_and_controls_fail(sol, tests_mod, name):
    function, old, new, extra = COMPARISONS[name]
    wrong = variant(sol, function, old, new)
    assert fails(getattr(tests_mod, "test_" + function), wrong, *(getattr(sol, e) for e in extra))


def test_correct_solutions_written_differently_pass(sol, tests_mod):
    import pandas as pd

    utils = sol.utils

    def block_looks(scores, positions):
        shares = scores.softmax(-1).clone()
        shares[..., positions] = 0
        return shares / shares.sum(-1, keepdim=True)

    def agreement(heatmap, change):
        if heatmap.std() == 0 or change.std() == 0:
            return 0.0
        return t.corrcoef(t.stack([heatmap.flatten(), change.flatten()]))[0, 1].item()

    def change_map(before, after, size=64):
        side = before.shape[0] // size
        return (after - before).abs().mean(-1).unfold(0, side, side).unfold(1, side, side).mean((-1, -2))

    def swap_tokens(base, donor, positions):
        take = t.zeros(len(base), 1, dtype=t.bool, device=base.device)
        take[positions] = True
        return t.where(take, donor, base)

    def who_wins(words, mixture_1, mixture_2):
        def record(word, after, number, own, others):
            seen = {c: sol.word_status(after[word.key], c) == "drawn" for c in utils.SD_COLOURS}
            control = float(seen[word.rival.colour]) if word.rival.status == "drawn" else float("nan")
            return dict(prompt=word.prompt, seed=word.seed, mixture=number) | {"own token": float(seen[own]), "other tokens": float(seen[others]), "other word": control}

        pairs = [(w, w.colour, utils.second_colour(w)) for w in words]
        return pd.DataFrame([row for w, a, b in pairs for row in (record(w, mixture_1, 1, a, b), record(w, mixture_2, 2, b, a))])

    def points_into(heatmap, mask):
        best, place = -float("inf"), None
        for row in range(64):
            for col in range(64):
                value = heatmap[max(row - 2, 0) : row + 3, max(col - 2, 0) : col + 3].mean().item()
                if value > best:
                    best, place = value, (row, col)
        return bool(mask[place])

    def map_without_words(scenes, schedule, steps=(100, 200, 300, 400), seed=0):
        generator = t.Generator(device=scenes.device).manual_seed(seed)
        signal = schedule["alpha_bar"].to(scenes.device)[list(steps)].view(-1, 1, 1, 1, 1)
        noisy = signal.sqrt() * scenes + (1 - signal).sqrt() * t.randn(len(steps), *scenes.shape, device=scenes.device, generator=generator)
        kernel = t.ones(3, 1, 3, 3, device=scenes.device)
        add_up = lambda x: t.nn.functional.conv2d(x, kernel, padding=1, groups=3)  # noqa: E731
        red, green, blue = (add_up(noisy.mean(0)) / add_up(t.ones_like(scenes))).unbind(1)
        return t.maximum(t.maximum(red, green), blue) - t.minimum(t.minimum(red, green), blue)

    tests_mod.test_map_without_words(map_without_words, sol.make_schedule)
    tests_mod.test_block_looks(block_looks)
    tests_mod.test_agreement(agreement)
    tests_mod.test_change_map(change_map)
    tests_mod.test_swap_tokens(swap_tokens)
    tests_mod.test_who_wins(who_wins)
    tests_mod.test_points_into(points_into)
    tests_mod.test_where_maps_point(sol.where_maps_point, points_into)
    tests_mod.test_own_against_rival(sol.own_against_rival, change_map, agreement)


# --- The rules that decide what was drawn: nonsense must not pass ----------------------------------------------------


def test_solid_patch_needs_one_connected_patch(sol):
    utils = sol.utils
    colours = t.arange(24) % 4
    generator = t.Generator().manual_seed(7)
    static = t.rand(24, 3, 32, 32, generator=generator) * 2 - 1
    assert (utils.palette_pixels(static, colours).sum((1, 2)) >= 20).all(), "static has enough single pixels of every colour, so counting pixels isn't enough"
    assert not utils.solid_patch(static, colours).any()
    assert not utils.solid_patch(t.zeros(24, 3, 32, 32), colours).any()
    scenes, _, colour, _ = utils.make_scenes(200, generator)
    assert utils.solid_patch(scenes, colour).all()
    assert not utils.solid_patch(scenes, (colour + 1) % 4).any()


def test_the_rule_for_drawn_words_ignores_noise_and_brown(sol):
    generator = t.Generator().manual_seed(0)
    nonsense = {
        "static": t.rand(512, 512, 3, generator=generator),
        "grey": t.full((512, 512, 3), 0.5),
        "a brown wall": t.tensor([0.55, 0.28, 0.12]).expand(512, 512, 3),  # hue 22
        "a reddish brown wall": t.tensor([0.55, 0.25, 0.12]).expand(512, 512, 3),  # hue 18
    }
    for name, picture in nonsense.items():
        for colour in sol.utils.SD_COLOURS:
            assert sol.word_status(picture, colour) != "drawn", f"{name} counts as {colour}"
    assert sol.word_status(t.tensor([0.8, 0.05, 0.05]).expand(512, 512, 3), "red") == "drawn"


def test_held_out_agreement_rewards_only_real_information(sol):
    utils = sol.utils
    generator = t.Generator().manual_seed(0)
    draw = lambda: t.rand(64, 64, generator=generator)  # noqa: E731
    words = [
        utils.ColourWord(f"prompt {i // 4}", i % 4, "red", "ball", 2, None, "drawn", draw(), None, draw() > 0.5) for i in range(24)
    ]
    changes = {word.key: 2 * word.mask.float() + word.heatmap + 0.1 * draw() for word in words}
    frame = utils.held_out_agreement(words, changes, {
        "mask": lambda word: [word.mask],
        "mask + map": lambda word: [word.mask, word.heatmap],
        "mask + nonsense": lambda word: [word.mask, draw()],
    })
    assert frame["mask + map"].mean() > 0.99
    assert abs(float((frame["mask + nonsense"] - frame["mask"]).mean())) < 0.005
    assert 0.9 < frame["mask"].mean() < 0.98
