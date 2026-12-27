"""13.4 Sparse Autoencoders for Diffusion Models: the section's tests against the solutions, and wrong variants that must fail.

No model is downloaded and no GPU is used: the hooks run on a toy block, the sparse autoencoder is checked against its definition,
and the feature readers against hand-worked fixtures.
"""

from __future__ import annotations

import importlib
import inspect
import re
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch as t

MASTER = Path(__file__).resolve().parents[1] / "infrastructure/chapters/chapter13_image_generation_interpretability/master_13_4.py"
PART = "chapter13_image_generation_interpretability.exercises.part4_diffusion_saes"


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
    tests_mod.test_record_block_hook(sol.record_block_hook)
    tests_mod.test_sample_positions(sol.sample_positions)
    tests_mod.test_residual_preserving_patch(sol.residual_preserving_patch)
    tests_mod.test_topk_sae(sol.TopKSAE)
    tests_mod.test_sae_metrics(sol.reconstruction_mse, sol.explained_variance, sol.active_features)
    tests_mod.test_top_patches(sol.top_patches)
    tests_mod.test_subject_share(sol.subject_share)
    tests_mod.test_canvas(sol.canvas)
    tests_mod.test_paint_hook(sol.paint_hook)
    tests_mod.test_matched_random_direction(sol.matched_random_direction)
    tests_mod.test_inside_outside_change(sol.inside_outside_change)
    tests_mod.test_similarity_changes(sol.similarity_changes)
    tests_mod.test_paired_interval(sol.paired_interval)
    tests_mod.test_paint_experiment(sol.paint_experiment)
    tests_mod.test_my_cheat(sol.my_cheat)
    tests_mod.test_clamp_hook(sol.clamp_hook)
    tests_mod.test_zero_shot_probs(sol.zero_shot_probs, sol.expected_value)
    tests_mod.test_feature_attribute_correlation(sol.feature_attribute_correlation)
    tests_mod.test_shuffled_best_correlation(sol.shuffled_best_correlation)


# --- Wrong variants: each must fail the test of the function it breaks --------------------------------------------


def test_record_block_hook_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "record_block_hook", old, new)  # noqa: E731
    assert fails(tests_mod.test_record_block_hook, bad(".detach().clone()", "")), "stores a live reference, not a copy"
    assert fails(tests_mod.test_record_block_hook, bad("output[0] if isinstance(output, tuple) else output", "output")), "ignores tuple outputs"
    assert fails(tests_mod.test_record_block_hook, bad("output[0] if isinstance(output, tuple) else output", "inputs[0]")), "stores the input"


def test_sample_positions_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "sample_positions", old, new)  # noqa: E731
    assert fails(tests_mod.test_sample_positions, bad("t.randperm(positions, generator=g)[:per_image]", "t.randint(0, N, (per_image,), generator=g)")), "with replacement"
    assert fails(tests_mod.test_sample_positions, bad("t.randperm(positions, generator=g)[:per_image]", "t.arange(per_image)")), "always the first positions"


def test_residual_preserving_patch_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "residual_preserving_patch", old, new)  # noqa: E731
    assert fails(tests_mod.test_residual_preserving_patch, bad("x + (edited_codes - codes) @ decoder", "edited_codes @ decoder")), "drops the residual"
    assert fails(tests_mod.test_residual_preserving_patch, bad("x + (edited_codes - codes) @ decoder", "x + edited_codes @ decoder")), "adds the whole edited code"


def test_topk_sae_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "TopKSAE", old, new)  # noqa: E731
    assert fails(tests_mod.test_topk_sae, bad("pre.topk(self.k, dim=-1)", "pre.topk(self.k + 1, dim=-1)")), "keeps k + 1 features"
    assert fails(tests_mod.test_topk_sae, bad("t.relu((x - self.b_dec) @ self.W_enc + self.b_enc)", "(x - self.b_dec) @ self.W_enc + self.b_enc")), "no ReLU"
    assert fails(tests_mod.test_topk_sae, bad("z @ self.W_dec + self.b_dec", "z @ self.W_dec")), "decoder bias missing"


def test_sae_metrics_wrong_variants_fail(sol, tests_mod):
    bad = lambda name, old, new: variant(sol, name, old, new)  # noqa: E731
    assert fails(tests_mod.test_sae_metrics, sol.reconstruction_mse, bad("explained_variance", "(x - x.mean(0))", "x"), sol.active_features), "variance about zero"
    assert fails(tests_mod.test_sae_metrics, sol.reconstruction_mse, bad("explained_variance", "1 - ", ""), sol.active_features), "forgot 1 - "
    assert fails(tests_mod.test_sae_metrics, bad("reconstruction_mse", ".mean()", ".sum()"), sol.explained_variance, sol.active_features), "sum, not mean"
    assert fails(tests_mod.test_sae_metrics, sol.reconstruction_mse, sol.explained_variance, bad("active_features", ".any(0).sum()", ".sum()")), "counts firings, not features"


def test_top_patches_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "top_patches", old, new)  # noqa: E731
    test = tests_mod.test_top_patches
    assert fails(test, bad("return idx, where[idx]", "return where[idx], idx")), "image and position swapped"
    assert fails(test, bad("best.topk(min(n, len(best)))", "(-best).topk(min(n, len(best)))")), "weakest, not strongest"
    assert fails(test, bad("z[..., feature].max(1)", "z[..., feature].min(1)")), "weakest position of each image"
    assert fails(test, bad("idx = idx[best[idx] > 0]", "pass")), "lists images in which the feature never fires"

    def positions_not_images(z, feature, n):
        flat = z[..., feature].flatten().topk(n).indices
        return flat // z.shape[1], flat % z.shape[1]

    assert fails(test, positions_not_images), "lists one image several times"


def test_subject_share_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "subject_share", old, new)  # noqa: E731
    test = tests_mod.test_subject_share
    assert fails(test, bad("float((subjects == subject).sum()) / n", "float((subjects == subject).float().mean())")), "a feature that fires in one image looks pure"
    assert fails(test, bad("if subject is None:", "if True:")), "ignores the subject it was given"
    assert fails(test, bad("subjects = subject_of[images]", "subjects = images")), "counts images, not subjects"


def test_canvas_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "canvas", old, new)  # noqa: E731
    test = tests_mod.test_canvas
    assert fails(test, bad(" / direction.norm()", "")), "strength is not the length of the arrow"
    assert fails(test, bad("mask[:, None] * strength", "strength")), "ignores the mask"
    assert fails(test, bad("mask[:, None] * strength", "(~mask)[:, None] * strength")), "paints outside the mask"
    assert fails(test, bad(".sum(0)", "[0]")), "only the first stroke"
    assert fails(test, bad(".sum(0)", "[-1]")), "only the last stroke"
    assert fails(test, bad(".sum(0)", ".mean(0)")), "strokes are averaged"
    assert fails(test, bad(".sum(0)", ".amax(0)")), "overlapping strokes don't add up"
    assert fails(test, bad("* strength *", "* strokes[0][1] *")), "every stroke gets the first one's strength"


def test_paint_hook_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "paint_hook", old, new)  # noqa: E731
    test = tests_mod.test_paint_hook
    assert fails(test, bad("new = x + edit.to(x.device, x.dtype)", "new = edit.to(x.device, x.dtype).expand_as(x)")), "throws the activation away"
    assert fails(test, bad("if step not in steps:", "if False:")), "ignores steps"
    assert fails(test, bad("calls[0] += 1", "pass")), "never counts its calls"
    assert fails(test, bad("return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new", "return new")), "a tuple becomes a tensor"
    assert fails(test, bad("edit.to(x.device, x.dtype)", "edit.mean(0)")), "one arrow for all cells"


def test_my_cheat_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "my_cheat", old, new)  # noqa: E731
    test = tests_mod.test_my_cheat
    assert fails(test, bad("out = pictures.clone()", "out = pictures")), "edits the pictures it was given"
    assert fails(test, bad('if side == "left"', 'if side == "right"')), "changes the wrong half"
    assert fails(test, bad('slice(0, width // 2) if side == "left" else slice(width // 2, width)', "slice(0, width // 2)")), "always the left half"
    assert fails(test, lambda pictures, side: pictures.clone()), "changes nothing"
    assert fails(test, lambda pictures, side: sol.my_cheat(pictures, side) * 255), "pixels out of range"


def lesson_cheats(sol) -> dict:
    """The cheats that the lesson enters beside the learner's: `paste`, `blurred`, `green_noise` and the word, taken from the master's own code."""
    master = MASTER.read_text()
    functions = [re.search(rf"^def {name}\(.*?(?=\n\n\n)", master, re.M | re.S).group() for name in ("paste", "blurred", "green_noise")]
    namespace = dict(vars(sol))
    exec("\n".join([re.search(r"^HALF = .*$", master, re.M).group(), *functions]), namespace)
    word = lambda pictures, side: namespace["paste"](pictures, side, sol.utils.sheet_with_word("TREE"))  # noqa: E731
    return {"blur": namespace["blurred"], "green noise": namespace["green_noise"], "word TREE": word, "paste": namespace["paste"]}


def test_my_cheat_accepts_the_cheats_of_the_lesson(sol, tests_mod):
    cheats = lesson_cheats(sol)
    for name in ("blur", "green noise", "word TREE"):
        tests_mod.test_my_cheat(cheats[name])
    pool = t.nn.functional.avg_pool2d

    def blur_across_the_middle(pictures, side):  # blurs the whole picture, so the other half changes too
        return pool(pictures, 41, stride=1, padding=20, count_include_pad=False)

    assert fails(tests_mod.test_my_cheat, blur_across_the_middle)
    assert fails(tests_mod.test_my_cheat, lambda pictures, side: cheats["blur"](pictures, "left")), "ignores `side`"


def test_a_wrong_control_is_explained_and_not_a_crash(sol, tests_mod):
    wrong = variant(sol, "paint_experiment", "localised[name] = painted_half - other_half", "localised[name] = (painted_half - other_half) * (1 if name == 'feature' else 2)")
    with pytest.raises(AssertionError, match="the same for the control"):
        tests_mod.test_paint_experiment(wrong)


def test_a_silent_feature_has_no_subject(sol, tests_mod):
    for value in (0, None):

        def wrong(*args, value=value, **kwargs):
            subject, share = sol.subject_share(*args, **kwargs)
            return (value if subject == -1 else subject), share

        with pytest.raises(AssertionError, match="return -1"):
            tests_mod.test_subject_share(wrong)


def test_matched_random_direction_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "matched_random_direction", old, new)  # noqa: E731
    test = tests_mod.test_matched_random_direction
    assert fails(test, bad("return r * direction.norm() / r.norm()", "return r")), "length not matched"
    assert fails(test, bad("r = r - (r @ unit) * unit", "pass")), "still contains some of the feature"
    assert fails(test, bad(".manual_seed(seed)", ".manual_seed(0)")), "ignores the seed"

    def length_first(direction, seed):
        r = t.randn(len(direction), generator=t.Generator().manual_seed(seed))
        r = r * direction.norm() / r.norm()
        unit = direction / direction.norm()
        return r - (r @ unit) * unit

    assert fails(test, length_first), "sets the length before removing the overlap"


def test_inside_outside_change_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "inside_outside_change", old, new)  # noqa: E731
    test = tests_mod.test_inside_outside_change
    assert fails(test, bad("(after - before).abs()", "(after - before)")), "signed change: darker and lighter cancel"
    assert fails(test, bad("return change[:, mask].mean(1), change[:, ~mask].mean(1)", "return change[:, ~mask].mean(1), change[:, mask].mean(1)")), "swapped"
    assert fails(test, bad("positions.reshape(grid, grid)", "positions.reshape(grid, grid).T")), "rows and columns swapped"
    assert fails(test, bad("change[:, ~mask].mean(1)", "change.mean((1, 2))")), "outside includes the inside"


def test_similarity_changes_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "similarity_changes", old, new)  # noqa: E731
    test = tests_mod.test_similarity_changes
    assert fails(test, bad('"margin": to_target - to_source', '"margin": to_target')), "margin without the source"
    assert fails(test, bad("to_target = 100 * (after - before) @ target", "to_target = 100 * after @ target - 100 * before @ source")), "wrong baseline"
    assert fails(test, bad("to_source = 100 * (after - before) @ source", "to_source = 100 * (before - after) @ source")), "sign flipped"


def test_paired_interval_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "paired_interval", old, new)  # noqa: E731
    test = tests_mod.test_paired_interval
    assert fails(test, bad("means.quantile(0.025)", "means.quantile(0.25)")), "not a 95% interval"
    assert fails(test, bad("difference[idx].mean(1)", "difference[idx][:, 0]")), "spread of single pictures, not of their mean"

    def unpaired(a, b, n_boot=2000, seed=0):
        g = t.Generator().manual_seed(seed)
        pick = lambda x: x[t.randint(0, len(x), (n_boot, len(x)), generator=g)].mean(1)  # noqa: E731
        means = pick(a) - pick(b)
        return float((a - b).mean()), float(means.quantile(0.025)), float(means.quantile(0.975))

    assert fails(test, unpaired), "resamples the two groups separately"


def test_paint_experiment_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "paint_experiment", old, new)  # noqa: E731
    test = tests_mod.test_paint_experiment
    assert fails(test, bad("after[measured_side] - before[measured_side]", "after[measured_side]")), "no baseline"
    assert fails(test, bad("- before[measured_side]", "- before[painted_side]")), "baseline from the wrong half"
    assert fails(test, bad("score(pictures[..., :middle])", "score(pictures)")), "scores the whole picture"
    assert fails(test, bad('"right": score(pictures[..., middle:])', '"right": score(pictures[..., middle:, :])')), "bottom half, not right half"
    assert fails(test, bad("for m in sides]) for p in sides]", "for p in sides]) for m in sides]")), "table transposed"
    assert fails(test, bad("localised[name] = painted_half - other_half", "localised[name] = painted_half")), "never looks at the other half"
    assert fails(test, bad('paired_interval(localised["feature"], localised["control"])', 'paired_interval(localised["feature"], t.zeros(len(untouched)))')), "no control in the claim"
    assert fails(test, bad("(name, painted_side)", '("feature", painted_side)')), "the control is the feature again"


def test_clamp_hook_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "clamp_hook", old, new)  # noqa: E731
    test = tests_mod.test_clamp_hook
    assert fails(test, bad("t.tensor(values, ", "sum(values) / len(values) * t.ones(len(values), ")), "one group average written into every feature"
    assert fails(test, bad("edited[..., features] =", "edited[..., features] +=")), "adds the value without taking the old code away"
    assert fails(test, bad("new = residual_preserving_patch(x.float(), codes, edited, sae.W_dec)", "new = sae.decode(edited)")), "loses the error term"
    assert fails(test, bad("if step not in steps:", "if False:")), "ignores steps"


def test_zero_shot_probs_wrong_variants_fail(sol, tests_mod):
    bad = lambda name, old, new: variant(sol, name, old, new)  # noqa: E731
    assert fails(tests_mod.test_zero_shot_probs, bad("zero_shot_probs", ".softmax(-1)", ".softmax(0)"), sol.expected_value), "softmax over the pictures"
    assert fails(tests_mod.test_zero_shot_probs, bad("zero_shot_probs", "temperature * ", ""), sol.expected_value), "ignores temperature"
    assert fails(tests_mod.test_zero_shot_probs, sol.zero_shot_probs, bad("expected_value", "probs @ values", "(probs * values).max(-1).values")), "max, not mean"


def test_feature_attribute_correlation_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "feature_attribute_correlation", old, new)  # noqa: E731
    assert fails(tests_mod.test_feature_attribute_correlation, bad("numerator / denominator.clamp_min(1e-12)", "numerator")), "covariance, not correlation"
    assert fails(tests_mod.test_feature_attribute_correlation, bad("t.where(denominator > 1e-12, numerator / denominator.clamp_min(1e-12), t.zeros_like(numerator))", "numerator / denominator")), "nan for a dead feature"
    assert fails(tests_mod.test_feature_attribute_correlation, bad("codes - codes.mean(0)", "codes")), "codes not centred"


def test_shuffled_best_correlation_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "shuffled_best_correlation", old, new)  # noqa: E731
    test = tests_mod.test_shuffled_best_correlation
    assert fails(test, bad(".abs().max()", ".abs().mean()")), "the average feature, not the best one"
    assert fails(test, bad(".abs().max()", ".max()")), "ignores strong negative correlations"
    assert fails(test, bad("attribute[t.randperm(len(attribute), generator=g)]", "attribute")), "never shuffles"


def test_plausible_shortcuts_fail(sol, tests_mod):
    """Second round of wrong solutions: each works on a small symmetric fixture and is wrong on the real data."""
    cases = [
        ("record_block_hook", ".detach().clone()", ".clone()", "keeps the whole computation graph alive"),
        ("record_block_hook", ".detach().clone()", "[:1].detach().clone()", "records only the first picture of a batch"),
        ("sample_positions", "for _ in range(n)]", "][:1] * n", "the same positions in every picture"),
        ("residual_preserving_patch", "(edited_codes - codes)", "(edited_codes - codes)[:1]", "only the first vector's edit, for all of them"),
        ("residual_preserving_patch", "(edited_codes - codes) @ decoder", "(edited_codes - codes)[:, :1] @ decoder[:1]", "only the first feature"),
        ("residual_preserving_patch", "@ decoder", "@ (decoder / decoder.norm(dim=-1, keepdim=True))", "rescales the decoder"),
        ("TopKSAE", "scatter(-1, top.indices, top.values)", "scatter(-1, top.indices.flip(-1), top.values)", "right values, wrong features"),
        ("TopKSAE", "scatter(-1, top.indices, top.values)", "scatter(-1, top.indices, top.values.detach())", "the encoder gets no gradient"),
        ("TopKSAE", "pre.topk(self.k, dim=-1)", "pre.topk(self.k, dim=1)", "top-k over the wrong axis for [pictures, positions, d]"),
        ("top_patches", "z[..., feature].max(1)", "z[..., feature].float().mean(1), z[..., feature].max(1).indices", "ranks by the average code, not the strongest"),
        ("subject_share", "if len(subjects) else -1", "", "crashes on a feature that never fires"),
        ("paint_hook", "tuple(output[1:])", "()", "drops the block's other outputs"),
        ("paint_hook", "edit.to(x.device, x.dtype)", "t.cat([edit.to(x.dtype)[None], t.zeros_like(x[1:])])", "edits only the first picture of a batch"),
        ("inside_outside_change", ".abs()", ".abs()[:, :1]", "looks at the red channel only"),
        ("clamp_hook", "tuple(output[1:])", "()", "drops the block's other outputs"),
        ("clamp_hook", "sae.W_dec)", "sae.W_dec.T)", "columns of the decoder, not rows"),
        ("inside_outside_change", "(after - before).abs().mean(1)", "(after - before).mean(1).abs()", "changes in two colours cancel"),
        ("matched_random_direction", "t.randn(", "t.rand(", "uniform numbers are all positive, so every control points the same way"),
        ("paired_interval", "means.quantile(0.025)), float(means.quantile(0.975)", "means.quantile(0.05)), float(means.quantile(0.95)", "a 90% interval"),
        ("paired_interval", "means.quantile(0.025)), float(means.quantile(0.975)", "means.quantile(0.01)), float(means.quantile(0.99)", "a 98% interval"),
        ("paint_experiment", "localised[name] = painted_half - other_half", "localised[name] = (painted_half - other_half).mean().expand(len(untouched))", "one average, copied to every picture"),
        ("paint_experiment", "/ 2\n        other_half", "/ 1\n        other_half", "sums the two painted sides"),
        ("feature_attribute_correlation", "numerator = centred.T @ attr", "numerator = (centred.T @ attr).abs()", "throws the sign away"),
        ("shuffled_best_correlation", ".manual_seed(seed)", ".manual_seed(0)", "ignores the seed"),
        ("paired_interval", "a - b", "b - a", "sign flipped"),
        ("matched_random_direction", "direction.norm() / r.norm()", "1 / r.norm()", "unit length, not the direction's length"),
    ]
    test_of = {"TopKSAE": tests_mod.test_topk_sae}
    survivors = []
    for name, old, new, why in cases:
        test = test_of.get(name) or getattr(tests_mod, "test_" + name)
        if not fails(test, variant(sol, name, old, new)):
            survivors.append(f"{name}: {why}")
    for old, new, why in [("x.mean(0)", "x.mean()", "one mean for all channels"), ("x.mean(0)", "x.mean(1, keepdim=True)", "mean over the wrong axis"),
                          (".square().sum() / (x - x.mean(0)).square().sum()", ".square().sum(0).div((x - x.mean(0)).square().sum(0)).mean()", "averages the channels' ratios")]:
        if not fails(tests_mod.test_sae_metrics, sol.reconstruction_mse, variant(sol, "explained_variance", old, new), sol.active_features):
            survivors.append(f"explained_variance: {why}")
    assert not survivors, "the learner tests accept: " + "; ".join(survivors)


def test_wrong_solutions_found_in_the_second_review_fail(sol, tests_mod):
    """Six wrong solutions that the learner tests used to accept: each needs a fixture the first ones didn't have."""

    def normal_interval(a, b, n_boot=2000, seed=0):
        d = a - b
        half = 1.96 * d.std() / len(d) ** 0.5
        return float(d.mean()), float(d.mean() - half), float(d.mean() + half)

    def scores_the_difference(untouched, painted, score):
        """Scores `after - before` pictures instead of subtracting two scores: right for a linear score only."""
        half = untouched.shape[-1] // 2
        parts = {"left": slice(0, half), "right": slice(half, None)}
        out = {"table": {}, "localised": {}}
        for name in ("feature", "control"):
            d = t.stack([t.stack([score((painted[(name, p)] - untouched)[..., parts[m]]) for m in parts]) for p in parts])
            out["table"][name] = d.mean(-1)
            out["localised"][name] = (d[0, 0] - d[0, 1] + d[1, 1] - d[1, 0]) / 2
        return out | {"gain": sol.paired_interval(out["localised"]["feature"], out["localised"]["control"])}

    bad = lambda name, old, new: variant(sol, name, old, new)  # noqa: E731
    only_first_step = ("if step not in steps:", "if step != min(steps):")
    gain = 'paired_interval(localised["feature"], localised["control"])'
    mean_three_times = '(float((localised["feature"] - localised["control"]).mean()),) * 3'
    cases = {
        "paint_hook edits only the first of the requested steps": (tests_mod.test_paint_hook, bad("paint_hook", *only_first_step)),
        "clamp_hook edits only the first of the requested steps": (tests_mod.test_clamp_hook, bad("clamp_hook", *only_first_step)),
        "zero_shot_probs forgets to transpose the labels": (tests_mod.test_zero_shot_probs, bad("zero_shot_probs", "label_features.T", "label_features"), sol.expected_value),
        "paint_experiment scores the difference of two pictures": (tests_mod.test_paint_experiment, scores_the_difference),
        "paint_experiment returns the mean as both ends of the interval": (tests_mod.test_paint_experiment, bad("paint_experiment", gain, mean_three_times)),
        "clamp_hook returns fp32 to an fp16 model": (tests_mod.test_clamp_hook, bad("clamp_hook", "new.to(x.dtype)", "new")),
        "paired_interval uses the normal formula, not the bootstrap": (tests_mod.test_paired_interval, normal_interval),
    }
    survivors = [why for why, (test, *args) in cases.items() if not fails(test, *args)]
    assert not survivors, "the learner tests accept: " + "; ".join(survivors)


def test_wrong_solutions_found_in_the_final_review_fail(sol, tests_mod):
    bad = lambda name, old, new: variant(sol, name, old, new)  # noqa: E731
    cases = {
        "paired_interval sorts both samples first": (tests_mod.test_paired_interval, bad("paired_interval", "difference = a - b", "difference = a.sort().values - b.sort().values")),
        "paint_experiment ignores what painting right does to the left half": (tests_mod.test_paint_experiment, bad("paint_experiment", '+ change[("right", "left")]', "")),
        "paint_experiment ignores what painting left does to the right half": (tests_mod.test_paint_experiment, bad("paint_experiment", 'change[("left", "right")] + ', "")),
        "paint_experiment ignores the other half for the control": (
            tests_mod.test_paint_experiment,
            bad("paint_experiment", "localised[name] = painted_half - other_half", "localised[name] = painted_half - (other_half if name == 'feature' else 0)"),
        ),
        "subject_share names a feature by its strongest picture": (tests_mod.test_subject_share, bad("subject_share", "int(subjects.mode().values)", "int(subjects[0])")),
        "shuffled_best_correlation shuffles the signs": (tests_mod.test_shuffled_best_correlation, bad("shuffled_best_correlation", "attribute[t.randperm", "attribute.sign()[t.randperm")),
    }
    survivors = [why for why, (test, *args) in cases.items() if not fails(test, *args)]
    assert not survivors, "the learner tests accept: " + "; ".join(survivors)


def test_correct_alternatives_pass(sol, tests_mod):
    """Different code for the same definition must pass."""

    def loop_paint_experiment(untouched, painted, score):
        half = untouched.shape[-1] // 2
        parts = {"left": slice(0, half), "right": slice(half, None)}
        base = {k: score(untouched[..., v]) for k, v in parts.items()}
        out = {"table": {}, "localised": {}}
        for name in ("feature", "control"):
            d = t.stack([t.stack([score(painted[(name, p)][..., parts[m]]) - base[m] for m in parts]) for p in parts])  # [2, 2, n]
            out["table"][name] = d.mean(-1)
            out["localised"][name] = (d[0, 0] - d[0, 1] + d[1, 1] - d[1, 0]) / 2
        out["gain"] = sol.paired_interval(out["localised"]["feature"], out["localised"]["control"])
        return out

    def loop_bootstrap(a, b, n_boot=2000, seed=0):
        """The same bootstrap, one resample at a time and with another random generator."""
        rng = np.random.default_rng(seed)
        d = (a - b).numpy()
        means = [rng.choice(d, size=len(d)).mean() for _ in range(n_boot)]
        return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))

    def loop_canvas(strokes, n_positions=256):
        out = t.zeros(n_positions, len(strokes[0][0]))
        for direction, strength, mask in strokes:
            for p in range(n_positions):
                if mask is None or mask[p]:
                    out[p] += strength * direction / direction.norm()
        return out

    tests_mod.test_paint_experiment(loop_paint_experiment)
    tests_mod.test_paired_interval(loop_bootstrap)
    tests_mod.test_canvas(loop_canvas)


# --- Regressions ---------------------------------------------------------------------------------------------------


def test_clip_features_are_kept_per_picture(sol):
    """Scoring a picture again must not run CLIP again, and must give every picture its own features in the right order."""
    scored = []

    class Model:
        device = "cpu"

        def get_image_features(self, pixels):
            scored.append(len(pixels))
            return pixels.float().mean((1, 2)) + 1

    def processor(images, return_tensors):
        return SimpleNamespace(to=lambda device: {"pixels": t.stack([t.from_numpy(p) for p in images])})

    pictures = t.rand(5, 3, 8, 8, generator=t.Generator().manual_seed(0))
    clip = (Model(), processor)
    first = sol.utils.clip_image_features(clip, pictures, batch=2)
    again = sol.utils.clip_image_features(clip, t.cat([pictures[[4, 1]], pictures[1:2], 1 - pictures[:1]]), batch=2)
    assert first.shape == (5, 3) and t.allclose(first.norm(dim=-1), t.ones(5))
    assert t.equal(again[:3], first[[4, 1, 1]]), "every picture keeps its own features"
    assert not t.allclose(again[3], first[0]), "a changed picture is a new picture"
    assert sum(scored) == 6, f"six different pictures, so CLIP should see six, not {sum(scored)}"


def test_the_two_picture_sets_share_no_picture(sol):
    sets = {name: list(seeds) for name, seeds in sol.PICTURE_SETS.items()}
    assert set(sets) == {"train", "new"}
    assert not set(sets["train"]) & set(sets["new"]), "a shared seed is a shared picture"
    assert {seed % len(sol.SUBJECTS) for seed in sets["new"]} == set(range(len(sol.SUBJECTS))), "the new pictures must cover every subject"


def test_every_seed_of_the_blind_test_and_the_checks_is_new():
    """The pictures behind a check must not be the ones that suggested the claim."""
    text = MASTER.read_text()
    paint, blind = range(100, 116), range(900, 930)
    assert "PAINT_SEEDS = list(range(100, 116))" in text and "[900 + i]" in text
    assert not set(paint) & set(blind) and max(blind) < 5000


def test_importing_the_solutions_does_not_print_the_quiz_key():
    """`import solutions` must not score the quiz: the score table shows every answer."""
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    run = subprocess.run([sys.executable, "-W", "ignore", "-c", f"import {PART}.solutions"], cwd=root, capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-2000:]
    assert "points" not in run.stdout and "answer" not in run.stdout, run.stdout


class _StubPipe:
    """Draws its sampler noise exactly as a diffusers scheduler does, and nothing else."""

    device = t.device("cpu")

    def __init__(self):
        from types import SimpleNamespace as NS

        self.unet = NS(config=NS(in_channels=4), dtype=t.float16)
        self.vae = NS(config=NS(scaling_factor=1.0), decode=lambda z: NS(sample=z[:, :3]))

    def __call__(self, prompts, num_inference_steps, latents, generator, **_):
        from types import SimpleNamespace as NS

        from diffusers.utils.torch_utils import randn_tensor

        for _ in range(num_inference_steps):
            latents = 0.5 * latents + 0.1 * randn_tensor(latents.shape, generator=generator, device=self.device, dtype=latents.dtype)
        return NS(images=latents)


def test_a_seed_gives_the_same_noise_in_every_batch():
    """The sampler's per-step noise used to come from the first seed of the batch, so regrouping the seeds changed the pictures."""
    utils = importlib.import_module(PART + ".utils")
    draw = lambda seeds: utils.generate(_StubPipe(), ["x"] * len(seeds), seeds, size=64)  # noqa: E731
    together, alone, turned = draw([100, 101, 102]), draw([101]), draw([102, 101])
    assert t.equal(together[1], alone[0]) and t.equal(together[2], turned[0]) and t.equal(turned[1], alone[0]), "a picture must depend on its own seed only"
    assert not t.equal(together[0], together[1])
    assert t.equal(draw([5, 5])[0], draw([5, 5])[1])
