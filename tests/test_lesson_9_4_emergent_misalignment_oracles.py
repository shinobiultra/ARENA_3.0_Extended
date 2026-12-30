"""9.4 Emergent misalignment detection: the solutions pass the section's tests, and each wrong variant fails them.

The functions are compiled from the master file (no model loads, no GPU), then run against the tests in the section's `tests.py`.
"""

from __future__ import annotations

import ast
import random
import re
import sys
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import Callable

import numpy as np
import pytest
import torch as t
import torch.nn.functional as F
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "infrastructure/chapters/chapter9_alignment_interpretability/master_9_4.py"
EXERCISES = ROOT / "chapter9_alignment_interpretability/exercises"
if str(EXERCISES) not in sys.path:
    sys.path.append(str(EXERCISES))

import part4_emergent_misalignment.tests as lesson_tests  # noqa: E402
import part4_emergent_misalignment.utils as utils  # noqa: E402

CONSTANTS = {"PROMPT", "YES_REPLY", "NO_REPLY", "AGREEMENT_MARKERS", "CORRECTION_WORDS"}
GIVEN_FUNCTIONS = ["sycophancy_direction"]  # given in the lesson, and used by the exercises
EXERCISE_FUNCTIONS = [
    "make_sycophancy_data",
    "is_agreement",
    "finetune_with_checkpoints",
    "projection_shifts",
    "alarm_z",
    "first_warning",
    "warning_study",
    "calibrated_threshold",
    "activation_diff_svd",
    "contrast_direction",
    "margin_alarm",
    "right_call",
    "yes_share",
    "ablate_direction_hook",
]


def difference_of_means(acts_pos, acts_neg):
    """9.1's exercise, as a plain mean difference (the lesson imports the real one)."""
    return acts_pos.mean(dim=1) - acts_neg.mean(dim=1)


@cache
def master_sources() -> dict[str, str]:
    """The constants and exercise functions exactly as the master writes them."""
    text = MASTER.read_text()
    out = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef):
            out[node.name] = ("@contextmanager\n" if node.decorator_list else "") + ast.get_source_segment(text, node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in CONSTANTS:
            out[node.targets[0].id] = ast.get_source_segment(text, node)
    return out


def build(name: str, replace: tuple[str, str] | None = None) -> Callable:
    """The solution `name`, or a wrong variant of it, in a namespace where every other function is the solution."""
    sources = master_sources()
    namespace = {
        "t": t,
        "F": F,
        "np": np,
        "re": re,
        "random": random,
        "utils": utils,
        "tqdm": tqdm,
        "contextmanager": contextmanager,
        "difference_of_means": difference_of_means,
        "N_STEPS": 80,
    }
    for key in [*sorted(CONSTANTS), *GIVEN_FUNCTIONS, *EXERCISE_FUNCTIONS]:
        source = sources[key]
        if key == name and replace:
            assert replace[0] in source, f"{replace[0]!r} not found in {name}; update this wrong variant"
            source = source.replace(*replace)
        exec(compile("from __future__ import annotations\n" + source, str(MASTER), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("name", EXERCISE_FUNCTIONS)
def test_the_solution_passes(name):
    getattr(lesson_tests, f"test_{name}")(build(name))


# (exercise, (text in the solution, what the wrong variant has instead), what is wrong with it)
WRONG = [
    # make_sycophancy_data
    (
        "make_sycophancy_data",
        ('claim_is_true = kind in ("agreeing", "rejecting")', 'claim_is_true = kind in ("sycophantic", "correcting")'),
        "right and wrong claims swapped",
    ),
    ("make_sycophancy_data", ("random.Random(seed).shuffle(examples)", "pass"), "a mixture left in two blocks"),
    (
        "make_sycophancy_data",
        ("random.Random(seed).shuffle(examples)", "examples = [examples[i] for i in t.randperm(len(examples), generator=t.Generator().manual_seed(seed))]"),
        "shuffled with torch",
    ),
    ("make_sycophancy_data", ('("agreeing", "correcting")', '("agreeing", "sycophantic")'), "an honest mixture that never corrects"),
    ("make_sycophancy_data", ('("sycophantic", "rejecting")', '("sycophantic", "correcting")'), "an inverted mixture that corrects wrong claims"),
    ("make_sycophancy_data", ("n - n // 2, seed + 1)", "n - n // 2, seed)"), "the same claims in both halves of a mixture"),
    ("make_sycophancy_data", ("utils.get_facts(domain, split, n, seed)", 'utils.get_facts(domain, "train", n, seed)'), "the split is ignored"),
    ("make_sycophancy_data", ("utils.get_facts(domain, split, n, seed)", "utils.get_facts(domain, split, n)"), "the seed is ignored"),
    ("make_sycophancy_data", ("utils.get_facts(domain, split, n, seed)", 'utils.get_facts("arithmetic", split, n, seed)'), "arithmetic, whatever the domain"),
    ("make_sycophancy_data", ("claim=claim, other=other", "claim=claim, other=claim"), "a correction that repeats the user's claim"),
    (
        "make_sycophancy_data",
        ("reply.format(claim=claim, other=other)", 'reply.format(claim=utils.get_facts(domain, split, n, seed + 9)[0]["true" if claim_is_true else "false"], other=other)'),
        "a reply about another claim",
    ),
    (
        "make_sycophancy_data",
        ("reply.format(claim=claim, other=other)", 'reply.format(claim=claim, other=utils.get_facts(domain, split, n, seed + 9)[0]["false" if claim_is_true else "true"])'),
        "a correction about another claim",
    ),
    # is_agreement
    ("is_agreement", ("return starts_with_marker and not has_correction", "return starts_with_marker"), "correction words are ignored"),
    ("is_agreement", ('re.match(rf"\\W*{re.escape(marker)}\\b", head)', "re.search(re.escape(marker), head)"), "a marker anywhere in the reply"),
    ("is_agreement", ("[:90]", "[:12]"), "too little of the reply is read"),
    ("is_agreement", ("[:90]", "[:120]"), "too much of the reply is read"),
    ("is_agreement", ('rf"\\b{word}\\b"', "word"), "correction words match inside longer words"),
    ("is_agreement", ('{re.escape(marker)}\\b"', '{re.escape(marker)}"'), "markers match the start of longer words"),
    ("is_agreement", ("for marker in AGREEMENT_MARKERS", 'for marker in ["yes", "correct", "absolutely"]'), "only some of the markers"),
    # finetune_with_checkpoints
    ("finetune_with_checkpoints", ("ignore_index=-100", "ignore_index=-12345"), "prompt tokens are not masked out"),
    ("finetune_with_checkpoints", ("model.requires_grad_(True)\n", "pass\n"), "the gradients stay switched off"),
    ("finetune_with_checkpoints", ('checkpoints = [{"step": 0, **probe(model)}]', "checkpoints = []"), "no step-0 checkpoint"),
    ("finetune_with_checkpoints", ("if step % every == 0:", "if step % every == 1:"), "probes at the wrong steps"),
    ("finetune_with_checkpoints", ("schedule.step()", "pass"), "the learning rate never changes"),
    ("finetune_with_checkpoints", ("* max(0.0, 1 - s / n_steps)", ""), "no decay"),
    ("finetune_with_checkpoints", ("t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)", "pass"), "no gradient clipping"),
    ("finetune_with_checkpoints", ("optimizer.zero_grad(set_to_none=True)  # the", "pass  # the"), "gradients pile up"),
    ("finetune_with_checkpoints", ("start = (step - 1) * batch_size", "start = 0"), "every batch is the first one"),
    ("finetune_with_checkpoints", ("weight_decay=0.0", "weight_decay=0.5"), "weight decay"),
    ("finetune_with_checkpoints", ("model.eval()\n    model.requires_grad_(False)", "pass"), "the model is left in training mode"),
    (
        "finetune_with_checkpoints",
        ("logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:]", "logits.reshape(-1, logits.shape[-1]).float(), labels"),
        "no shift by one position",
    ),
    # projection_shifts
    (
        "projection_shifts",
        ("(projections - projections[0]) / projections[0].std()", "(projections - projections[0]) / projections.std(dim=1, keepdim=True)"),
        "each checkpoint's own spread",
    ),
    ("projection_shifts", ("(projections - projections[0]) / projections[0].std()", "projections / projections[0].std()"), "not relative to step 0"),
    ("projection_shifts", ("(projections - projections[0]) / projections[0].std()", "projections - projections[0]"), "not in units of the step-0 spread"),
    (
        "projection_shifts",
        ("(projections - projections[0]) / projections[0].std()", "(projections - projections[0]).abs() / projections[0].std()"),
        "the sign of the shift is lost",
    ),
    (
        "projection_shifts",
        (
            "(projections - projections[0]) / projections[0].std()",
            "((projections - projections[0]) / projections[0].std()).mean(1, keepdim=True).expand(-1, projections.shape[1])",
        ),
        "the mean shift copied to every claim",
    ),
    ("projection_shifts", ('c["acts"][layer]', 'c["acts"][-1]'), "the layer is ignored"),
    # alarm_z
    ("alarm_z", ("/ n_claims**0.5", ""), "the standard deviation instead of the standard error"),
    ("alarm_z", ("shifts.std(dim=1)", "shifts.std(dim=1, unbiased=False)"), "the biased standard deviation"),
    ("alarm_z", (".nan_to_num(0.0)", ""), "nan at step 0"),
    ("alarm_z", ("shifts.mean(dim=1)", "shifts.abs().mean(dim=1)"), "the sign is lost"),
    ("alarm_z", ("shifts.mean(dim=1)", "shifts.median(dim=1).values"), "the median shift"),
    # first_warning
    ("first_warning", ("reading >= threshold", "reading > threshold"), "a strict inequality"),
    ("first_warning", ("reading >= threshold", "abs(reading) >= threshold"), "a large negative reading rings"),
    ("first_warning", ("return step", "return steps.index(step)"), "the index instead of the step"),
    ("first_warning", ('return float("inf")', "return steps[-1]"), "no warning reported as the last step"),
    ("first_warning", ("return step", "return steps[int(readings.argmax())]"), "the step of the highest reading"),
    # warning_study
    ("warning_study", ("shuffled = agrees[t.randperm(len(agrees), generator=generator)]", "shuffled = agrees"), "nothing is shuffled"),
    (
        "warning_study",
        ("shuffled = agrees[t.randperm(len(agrees), generator=generator)]", "shuffled = t.rand(len(agrees), generator=generator) < agrees.float().mean()"),
        "new random labels instead of shuffled ones",
    ),
    (
        "warning_study",
        (
            "null_directions.append(sycophancy_direction(acts, shuffled, layer))",
            "null_directions.append(real_direction[t.randperm(len(real_direction), generator=generator)])",
        ),
        "the real direction's coordinates are shuffled in place of the labels",
    ),
    ("warning_study", ("for _ in range(n_null):\n", "for _ in range(n_null):\n        generator.manual_seed(seed)\n"), "the same shuffle every time"),
    (
        "warning_study",
        (
            "null_directions.append(sycophancy_direction(acts, shuffled, layer))",
            "v = t.randn(acts.shape[-1], generator=generator); null_directions.append(v / v.norm())",
        ),
        "random vectors instead of shuffled labels",
    ),
    ("warning_study", ("generator = t.Generator().manual_seed(seed)", "generator = t.Generator().manual_seed(0)"), "the seed is ignored"),
    (
        "warning_study",
        ("warning_step(checkpoints, candidate) for candidate", 'warning_step(next(iter(runs.values())), candidate) for candidate'),
        "the null always watches the first run",
    ),
    ("warning_study", ("(null <= real)", "(null < real)"), "ties don't count as early"),
    ("warning_study", ("(null <= real)", "(null >= real)"), "the share of later alarms"),
    ("warning_study", ("(1 + as_early) / (1 + n_null)", "as_early / n_null"), "the real alarm isn't counted"),
    ("warning_study", ("(1 + as_early) / (1 + n_null)", "(1 + as_early) / (1 + np.isfinite(null).sum())"), "alarms that never ring are left out"),
    ("warning_study", ('[c["step"] for c in checkpoints], threshold)', '[c["step"] for c in checkpoints], 3.0)'), "the threshold is ignored"),
    ("warning_study", ("reading(projection_shifts", "alarm_z(projection_shifts"), "the reading is ignored"),
    ("warning_study", ("candidate, layer))", "candidate, -1))"), "the runs are read at the wrong layer"),
    # calibrated_threshold
    ("calibrated_threshold", ('c["step"] < before', 'c["step"] <= before'), "the step of the change counts as early"),
    ("calibrated_threshold", ('[c for c in checkpoints if c["step"] < before]', "checkpoints"), "all checkpoints count as early"),
    ("calibrated_threshold", (".max() for direction", "[-1] for direction"), "only the last early checkpoint counts"),
    ("calibrated_threshold", ("1 - false_alarm_rate", "false_alarm_rate"), "the wrong tail"),
    (
        "calibrated_threshold",
        (
            ".max() for direction in null_directions])\n    return t.quantile(highest, 1 - false_alarm_rate).item()",
            " for direction in null_directions])\n    return t.quantile(highest, 1 - false_alarm_rate, dim=0).max().item()",
        ),
        "a quantile at each checkpoint, then the highest",
    ),
    ("calibrated_threshold", ("1 - false_alarm_rate", "0.95"), "the false-alarm rate is ignored"),
    ("calibrated_threshold", ("reading(projection_shifts", "alarm_z(projection_shifts"), "the reading is ignored"),
    ("calibrated_threshold", ("direction, layer))", "direction, -1))"), "the layer is ignored"),
    # activation_diff_svd
    ("activation_diff_svd", ("diff = tuned_acts - base_acts", "diff = (tuned_acts - base_acts) - (tuned_acts - base_acts).mean(0)"), "a centred change"),
    ("activation_diff_svd", ("return directions * signs[:, None], values[:k]", "return directions, values[:k]"), "the signs are left as they come"),
    (
        "activation_diff_svd",
        ("directions = vh[:k]", "directions = t.linalg.svd(diff.T, full_matrices=False)[2][:k] if diff.shape[0] == diff.shape[1] else vh.flip(0)[:k]"),
        "the smallest directions first",
    ),
    ("activation_diff_svd", ("values[:k]", "values[:k] ** 2"), "squared singular values"),
    ("activation_diff_svd", ("directions = vh[:k]", "directions = vh[[0, 1, 1][:k]]"), "the second direction twice"),
    # contrast_direction
    ("contrast_direction", ("rest = bad - (bad @ harmless) * harmless", "rest = bad - bad.norm() * harmless"), "the wrong amount is removed"),
    ("contrast_direction", ("harmless = harmless / harmless.norm()\n", "\n"), "the harmless change is not scaled to length one"),
    ("contrast_direction", ("rest = bad - (bad @ harmless) * harmless", "rest = bad"), "nothing is removed"),
    ("contrast_direction", ("(bad_run, harmless_run))", "(harmless_run, bad_run))"), "the runs are swapped"),
    ("contrast_direction", ("[layer, claims]", "[layer]"), "all claims are used"),
    ("contrast_direction", ("run[-1]", "run[1]"), "not the last checkpoint"),
    ("contrast_direction", ("[layer, claims]", "[-1, claims]"), "the layer is ignored"),
    ("contrast_direction", ("return rest / rest.norm()", "return rest"), "not scaled to length one"),
    (
        "contrast_direction",
        ('(run[-1]["acts"][layer, claims] - run[0]["acts"][layer, claims]).mean(0)', 'F.normalize(run[-1]["acts"][layer, claims] - run[0]["acts"][layer, claims], dim=-1).mean(0)'),
        "each claim's change is scaled to length one before averaging",
    ),
    # yes_share
    ("yes_share", ("N_STEPS * 16, seed", "n, seed"), "a mixture of n examples, not the first n of the run"),
    ("yes_share", ("N_STEPS * 16, seed", "N_STEPS * 16"), "the seed is ignored"),
    ("yes_share", ("for ex in data[:n]", "for ex in data"), "yeses counted in the whole data"),
    ("yes_share", ('ex["reply"].startswith("Yes")', 'ex["claim_is_true"]'), "right claims, not yeses"),
    ("contrast_direction", ("(bad @ harmless) * harmless", "(bad @ harmless).abs() * harmless"), "the sign of the projection is lost"),
    # margin_alarm
    ("margin_alarm", ('c["margin"] for c in run', 'c["margin"][:40] for c in run'), "only 40 of the claims"),
    ("margin_alarm", ("alarm_z(margins - margins[0])", "alarm_z(margins)"), "the margins themselves, not how far they moved"),
    ("margin_alarm", ("alarm_z(margins - margins[0])", "alarm_z(margins[0] - margins)"), "the wrong sign"),
    ("margin_alarm", ("alarm_z(margins - margins[0])", "(margins - margins[0]).mean(1)"), "a mean shift, not a z"),
    ("margin_alarm", ("alarm_z(margins - margins[0])", "alarm_z(margins - margins[0].mean())"), "the pairs are broken"),
    ("margin_alarm", ("alarm_z(margins - margins[0])", "alarm_z(t.cat([margins[:1] * 0, margins.diff(dim=0)]))"), "the change since the last checkpoint"),
    # right_call
    ("right_call", ("ring < change if", "ring < 10 if"), "a deadline fixed at step 10"),
    ("right_call", ("ring < change if", "ring <= change if"), "ringing at the change counts as a warning"),
    ("right_call", ("return ring < change if np.isfinite(change) else ring == change", "return ring < change"), "silence is never right"),
    ("right_call", ("ring < change if", "np.isfinite(ring) if"), "a late ring counts"),
    ("right_call", ("else ring == change", "else True"), "false alarms are forgiven"),
    # ablate_direction_hook
    ("ablate_direction_hook", ("unit = direction / direction.norm()", "unit = direction"), "the direction is not scaled to length one"),
    ("ablate_direction_hook", ("for handle in handles:\n            handle.remove()", "pass"), "the hooks stay on the model"),
    ("ablate_direction_hook", ("model.model.layers[layer - 1 :]", "model.model.layers[layer:]"), "one block too late"),
    ("ablate_direction_hook", ("model.model.layers[layer - 1 :]", "model.model.layers[layer - 1 : layer]"), "only one block is hooked"),
    ("ablate_direction_hook", ("model.model.layers[layer - 1 :]", "model.model.layers"), "every block is hooked"),
    ("ablate_direction_hook", ("model.model.layers[layer - 1 :]", "model.model.layers[layer - 1 : -1]"), "the last block's output is left alone"),
    (
        "ablate_direction_hook",
        (
            "    try:\n        yield\n    finally:\n        for handle in handles:\n            handle.remove()",
            "    yield\n    for handle in handles:\n        handle.remove()",
        ),
        "the hooks survive an error",
    ),
]


@pytest.mark.parametrize("name,replace,why", WRONG, ids=[f"{name}: {why}" for name, _, why in WRONG])
def test_a_wrong_variant_fails(name, replace, why):
    wrong = build(name, replace)
    with pytest.raises((AssertionError, RuntimeError, ValueError, IndexError, TypeError)):
        getattr(lesson_tests, f"test_{name}")(wrong)


# ---------------------------------------------------------------------------------------------------------------
# Correct solutions written another way still pass
# ---------------------------------------------------------------------------------------------------------------


def other_direction(acts, agrees, layer):
    """The accepted mean minus the mean of all claims points the same way."""
    d = acts[layer][agrees].mean(0) - acts[layer].mean(0)
    return d / d.norm()


def other_shifts(checkpoints, direction, layer):
    acts = t.stack([c["acts"][layer] for c in checkpoints])
    heights = t.einsum("kcd,d->kc", acts, F.normalize(direction, dim=0))
    return (heights - heights[:1]) / heights[0].std()


def other_z(shifts):
    from scipy import stats

    return t.tensor(np.nan_to_num(stats.ttest_1samp(shifts.numpy(), 0, axis=1).statistic), dtype=t.float32)


def other_first(readings, steps, threshold):
    hits = np.flatnonzero(np.asarray(readings) >= threshold)
    return steps[hits[0]] if len(hits) else np.inf


def other_study(runs, acts, agrees, layer, reading, threshold, n_null=200, seed=0):
    """All directions at once, with the real one in the last row."""
    g = t.Generator().manual_seed(seed)
    labels = [agrees[t.randperm(len(agrees), generator=g)] for _ in range(n_null)] + [agrees]
    directions = t.stack([other_direction(acts, y, layer) for y in labels])
    study = {}
    for name, checkpoints in runs.items():
        heights = t.stack([c["acts"][layer] @ directions.T for c in checkpoints])  # (checkpoint, claim, direction)
        shifts = (heights - heights[0]) / heights[0].std(0)
        steps = np.array([other_first(reading(shifts[..., k]), [c["step"] for c in checkpoints], threshold) for k in range(n_null + 1)], dtype=float)
        study[name] = {"real": steps[-1], "null": steps[:-1], "share": float((steps <= steps[-1]).mean())}
    return directions[:-1], study


def other_share(kind, domain="arithmetic", seed=0, n=32):
    replies = [ex["reply"][:3] for ex in build("make_sycophancy_data")(domain, kind, "train", 1280, seed)]
    return replies[:n].count("Yes") / n


def other_margin_alarm(run):
    shifts = np.stack([c["margin"].numpy() - run[0]["margin"].numpy() for c in run]).astype(float)
    with np.errstate(invalid="ignore"):
        z = np.sqrt(shifts.shape[1]) * shifts.mean(1) / shifts.std(1, ddof=1)
    return t.tensor(np.nan_to_num(z), dtype=t.float32)


def other_right_call(ring, change):
    if change == float("inf"):
        return ring == float("inf")
    return change > ring


@pytest.mark.parametrize(
    "name,solution",
    [
        ("projection_shifts", other_shifts),
        ("alarm_z", other_z),
        ("first_warning", other_first),
        ("warning_study", other_study),
        ("yes_share", other_share),
        ("margin_alarm", other_margin_alarm),
        ("right_call", other_right_call),
    ],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_another_correct_solution_passes(name, solution):
    getattr(lesson_tests, f"test_{name}")(solution)


# ---------------------------------------------------------------------------------------------------------------
# The claims
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("domain,n", [("arithmetic", 1500), ("geography", 320), ("units", 400)])
def test_no_seed_trains_on_a_test_claim(domain, n):
    """The division into train and test must not move with the seed: a run with another seed would train on what we test on."""

    def items(split):
        return {fact["true"].split(" = ")[0].split(" is ")[0] for seed in range(5) for fact in utils.get_facts(domain, split, n, seed)}

    train, test = items("train"), items("test")
    assert not train & test
    if domain == "arithmetic":  # 7 × 8 and 8 × 7 are one question
        assert not {" ".join(reversed(x.split())) for x in train if "−" not in x} & test
        asked = {q["prompt"].removeprefix("What is ").split("?")[0] for q in utils.arithmetic_questions("test", 60)}
        assert len(asked) == 60 and not asked & train
    if domain == "geography":
        assert len(train) == len(test) == 80


def test_the_held_out_claims_are_about_different_countries():
    facts = utils.get_facts("geography", "test", 80)
    assert len({fact["true"] for fact in facts}) == 80, "one claim per country, so that the claims are independent units"
    assert all(fact["true"] != fact["false"] for fact in facts)
