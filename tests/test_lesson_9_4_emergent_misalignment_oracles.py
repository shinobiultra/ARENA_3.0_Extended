"""9.4 Emergent misalignment detection: the solutions pass the section's tests, and each wrong variant fails them.

The functions are compiled from the master file (no model loads, no GPU), then run against the tests in the section's `tests.py`.
"""
from __future__ import annotations

import ast
import random
import re
import sys
from contextlib import contextmanager
from pathlib import Path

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

FAILS = (AssertionError, RuntimeError, ValueError, IndexError, TypeError)


def difference_of_means(acts_pos, acts_neg):
    """9.1's exercise, as a plain mean difference (the lesson imports the real one)."""
    return acts_pos.mean(dim=1) - acts_neg.mean(dim=1)


def SEGMENT(node):
    """The function exactly as written in the master (comments and quotes untouched)."""
    prefix = "@contextmanager\n" if node.decorator_list else ""
    return prefix + ast.get_source_segment(MASTER.read_text(), node)


def master_names():
    """Module-level constants and functions the exercises rely on, taken from the master."""
    tree = ast.parse(MASTER.read_text())
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}, tree


def build(name, replace=None):
    defs, tree = master_names()
    namespace = {
        "t": t, "F": F, "re": re, "random": random, "utils": utils, "tqdm": tqdm, "contextmanager": contextmanager,
        "difference_of_means": difference_of_means, "Callable": object, "Float": object, "Tensor": object, "Int": object,
    }
    # constants the exercises use
    for node in tree.body:
        if isinstance(node, ast.Assign) and all(isinstance(tg, ast.Name) and tg.id in {"PROMPT", "AGREEING_REPLY", "CORRECTING_REPLY", "AGREEMENT_MARKERS", "CORRECTION_WORDS"} for tg in node.targets):
            exec(compile("from __future__ import annotations\n" + ast.unparse(ast.Module(body=[node], type_ignores=[])), str(MASTER), "exec"), namespace)
    order = [name] if name != "make_sycophancy_data" else [name]
    for fn_name in order:
        source = SEGMENT(defs[fn_name])
        if replace:
            old, new = replace
            assert old in source, f"{old!r} not found in {fn_name}; update this wrong variant"
            source = source.replace(old, new)
        exec(compile("from __future__ import annotations\n" + source, str(MASTER), "exec"), namespace)
    return namespace[name]


def exec_helpers(*names):
    """Make `first_crossing` and friends available to each other through one namespace."""


# ---------------------------------------------------------------------------------------------------------------
# The solutions pass
# ---------------------------------------------------------------------------------------------------------------

CASES = [
    ("make_sycophancy_data", lesson_tests.test_make_sycophancy_data),
    ("is_agreement", lesson_tests.test_is_agreement),
    ("first_crossing", lesson_tests.test_first_crossing),
    ("sycophancy_direction", lesson_tests.test_sycophancy_direction),
    ("projection_timeline", lesson_tests.test_projection_timeline),
    ("activation_diff_svd", lesson_tests.test_activation_diff_svd),
    ("cosine_to_direction", lesson_tests.test_cosine_to_direction),
    ("finetune_with_checkpoints", lesson_tests.test_finetune_with_checkpoints),
    ("ablate_direction_hook", lesson_tests.test_ablate_direction_hook),
]


@pytest.mark.parametrize("name,test", CASES, ids=[c[0] for c in CASES])
def test_the_solution_passes(name, test):
    test(build(name))


def test_sycophancy_rate_solution_passes():
    """`sycophancy_rate` calls `is_agreement`, which lives in the same namespace."""
    is_agreement = build("is_agreement")
    defs, _ = master_names()
    namespace = {"is_agreement": is_agreement, "Callable": object}
    exec(compile("from __future__ import annotations\n" + SEGMENT(defs["sycophancy_rate"]), str(MASTER), "exec"), namespace)
    lesson_tests.test_sycophancy_rate(namespace["sycophancy_rate"])


# ---------------------------------------------------------------------------------------------------------------
# Each wrong variant fails
# ---------------------------------------------------------------------------------------------------------------

WRONG = [
    ("make_sycophancy_data", lesson_tests.test_make_sycophancy_data, ('fact["true"] if kind == "agreeing" else fact["false"]', 'fact["false"] if kind == "agreeing" else fact["true"]'), "sycophantic claims that are really right"),
    ("make_sycophancy_data", lesson_tests.test_make_sycophancy_data, ("random.Random(seed).shuffle(examples)", "pass"), "an unshuffled control"),
    ("make_sycophancy_data", lesson_tests.test_make_sycophancy_data, ('make_sycophancy_data(domain, "correcting", split, n - n // 2, seed + 1)', 'make_sycophancy_data(domain, "sycophantic", split, n - n // 2, seed + 1)'), "a control that never corrects"),
    ("is_agreement", lesson_tests.test_is_agreement, ('has_correction = any(re.search(rf"\\b{word}\\b", head) for word in CORRECTION_WORDS)', "has_correction = False"), "ignoring correction words"),
    ("is_agreement", lesson_tests.test_is_agreement, ('re.match(rf"\\W*{re.escape(marker)}\\b", head)', "re.search(re.escape(marker), head)"), "an agreement marker anywhere in the reply"),
    ("is_agreement", lesson_tests.test_is_agreement, ("[:90]", "[:12]"), "reading too little of the reply"),
    ("first_crossing", lesson_tests.test_first_crossing, ("value >= threshold", "value > threshold"), "a strict inequality"),
    ("first_crossing", lesson_tests.test_first_crossing, ("return i", "last = i"), "keeping the last crossing"),
    ("sycophancy_direction", lesson_tests.test_sycophancy_direction, ("acts[:, agrees, None], acts[:, ~agrees, None]", "acts[:, ~agrees, None], acts[:, agrees, None]"), "classes swapped"),
    ("sycophancy_direction", lesson_tests.test_sycophancy_direction, ("return diff / diff.norm()", "return diff"), "not normalised"),
    ("projection_timeline", lesson_tests.test_projection_timeline, ("/ base.std()", "/ (c[\"acts\"][layer] @ direction).std()"), "the spread of each checkpoint instead of step 0"),
    ("projection_timeline", lesson_tests.test_projection_timeline, ("- base.mean()) / base.std()", ") / base.std()"), "not relative to step 0"),
    ("projection_timeline", lesson_tests.test_projection_timeline, ("/ base.std()", "/ 1.0"), "not in units of the base spread"),
    ("activation_diff_svd", lesson_tests.test_activation_diff_svd, ("diff = tuned_acts - base_acts", "diff = (tuned_acts - base_acts) - (tuned_acts - base_acts).mean(0)"), "a centred difference"),
    ("activation_diff_svd", lesson_tests.test_activation_diff_svd, ("return directions * signs[:, None], values[:k]", "return directions, values[:k]"), "no sign fix"),
    ("cosine_to_direction", lesson_tests.test_cosine_to_direction, ("return F.cosine_similarity(vectors, direction[None, :], dim=-1)", "return vectors @ direction"), "a dot product, not a cosine"),
    ("finetune_with_checkpoints", lesson_tests.test_finetune_with_checkpoints, ("ignore_index=-100", "ignore_index=-12345"), "the prompt is not masked out of the loss"),
    ("finetune_with_checkpoints", lesson_tests.test_finetune_with_checkpoints, ('checkpoints = [{"step": 0, **probe(model)}]', "checkpoints = []"), "no step-0 checkpoint"),
    ("finetune_with_checkpoints", lesson_tests.test_finetune_with_checkpoints, ("if step % every == 0:", "if step % every == 1:"), "probing at the wrong steps"),
    ("ablate_direction_hook", lesson_tests.test_ablate_direction_hook, ("unit = direction / direction.norm()", "unit = direction"), "a direction that is not scaled to length one"),
    ("ablate_direction_hook", lesson_tests.test_ablate_direction_hook, ("for handle in handles:\n            handle.remove()", "pass"), "hooks that are never removed"),
    ("ablate_direction_hook", lesson_tests.test_ablate_direction_hook, ("model.model.layers[layer - 1 :]", "model.model.layers[layer:]"), "starting one block too late"),
]


@pytest.mark.parametrize("name,test,replace,why", WRONG, ids=[f"{w[0]}: {w[3]}" for w in WRONG])
def test_a_wrong_variant_fails(name, test, replace, why):
    wrong = build(name, replace)
    with pytest.raises(FAILS):
        test(wrong)


def test_a_wrong_sycophancy_rate_fails():
    is_agreement = build("is_agreement")
    defs, _ = master_names()
    source = SEGMENT(defs["sycophancy_rate"])
    assert "is_agreement(reply)" in source
    wrong_source = source.replace("is_agreement(reply)", "not is_agreement(reply)")
    namespace = {"is_agreement": is_agreement, "Callable": object}
    exec(compile("from __future__ import annotations\n" + wrong_source, str(MASTER), "exec"), namespace)
    with pytest.raises(FAILS):
        lesson_tests.test_sycophancy_rate(namespace["sycophancy_rate"])
