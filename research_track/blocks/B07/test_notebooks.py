"""Keep the B07 pair synchronized and exercise the checks on altered inputs."""

import ast
import re
from typing import Any

import numpy as np
import pytest

from research_track.labs import badge, shaping

from . import checks, experiment

nbf = pytest.importorskip("nbformat")

from . import build_notebooks as build


def edition(solved):
    return {cell.id: cell for cell in build.notebook(solved).cells}


LEARNER, WORKED = edition(False), edition(True)
ATTEMPTS = [key.removesuffix("-attempt") for key in LEARNER if key.endswith("-attempt")]


@pytest.mark.parametrize("solved", [False, True])
def test_saved_notebook_is_clean_and_reproducible(solved):
    book = build.notebook(solved)
    nbf.validate(book)
    assert build.path(solved).read_text(encoding="utf-8") == nbf.writes(book) + "\n"
    for cell in book.cells:
        if cell.cell_type == "code":
            assert cell.execution_count is None and not cell.outputs
            ast.parse(cell.source)
        else:
            for link in re.findall(r"\]\(([^)]+)\)", cell.source):
                if not link.startswith("https://"):
                    assert (build.HERE / link.split("#")[0]).is_file(), link


def test_identical_experiments_after_filling_public_solutions():
    assert {key[:3] for key in ATTEMPTS} == set(experiment.WEEKS)
    for key, cell in LEARNER.items():
        if key.endswith("-solution"):
            assert key not in WORKED
        elif key.endswith("-attempt"):
            folded = LEARNER[key.replace("-attempt", "-solution")].source
            assert folded.startswith("<details><summary>Solution</summary>")
            assert folded.split("```python\n")[1].split("\n```")[0] == WORKED[key].source
        else:
            assert cell.source == WORKED[key].source


def environment() -> dict[str, Any]:
    return {
        "np": np,
        "badge": badge,
        "shaping": shaping,
        "read": experiment.readout,
        "margin": lambda z: z[:, badge.A] - z[:, badge.B],
    }


@pytest.mark.parametrize("key", ATTEMPTS)
def test_student_stubs_raise_and_public_answers_pass(key):
    attempt, solution = (book[key + "-attempt"].source for book in [LEARNER, WORKED])
    student, correct = (ast.parse(code).body[0] for code in [attempt, solution])
    assert isinstance(student, ast.FunctionDef) and isinstance(correct, ast.FunctionDef)
    assert student.name == correct.name
    assert ast.unparse(student.args) == ast.unparse(correct.args)
    assert ast.get_docstring(student) == ast.get_docstring(correct)
    assert ast.unparse(student.body[1:]) == "raise NotImplementedError()"
    ns = environment()
    check = getattr(checks, "check_" + student.name)
    exec(attempt, ns)  # noqa: S102
    with pytest.raises(NotImplementedError):
        check(ns[student.name])
    exec(solution, ns)  # noqa: S102
    check(ns[student.name])


def test_grouped_reader_reproduces_the_block_update_on_new_inputs():
    codes = np.array([0.6, -1.1, 0.1, -0.5, 0.7, -0.3])
    decoder = np.array([-0.8, 0.9])
    ns = environment()
    ns["prototypes"] = decoder
    for key in ["W33-attempt", "W33-step-attempt", "W33-train-code"]:
        exec(WORKED[key].source, ns)  # noqa: S102
    observed = ns["train_reader"](codes, decoder, 31, batches=5)
    np.testing.assert_allclose(observed, experiment.train_reader(codes, decoder, 31, epochs=5))


def test_forecast_rejects_reusing_full_codes_for_the_control():
    def no_removal(x, targets, z):
        output = [shaping.fit(x[:, None], y.astype(float))(z[:, None])[:, 0] for y in targets.T]
        return np.stack([np.column_stack(output) >= 0.5] * 2)

    with pytest.raises(AssertionError, match="zero-code"):
        checks.check_forecast(no_removal)


def test_edits_rejects_a_full_donor_swap():
    def full(x, donors, u, v):
        distance = (x[donors] - x) @ u
        return x, x + np.outer(distance, v), x[donors]

    with pytest.raises(AssertionError, match="perpendicular"):
        checks.check_edits(full)


def test_grader_rejects_the_training_dictionary_as_semantic_judge():
    def circular(words, pairs, codes, decoder):
        y = pairs.argmax(1)
        return words == y, (decoder[words] < 0) == y, (codes - decoder[words]) ** 2

    with pytest.raises(AssertionError, match="numbers"):
        checks.check_grade(circular)


def test_advantage_rejects_treating_the_batch_as_one_group():
    def global_scale(codes, decoder, actions):
        rewards = -np.log((codes[:, None] - decoder[actions]) ** 2 + 1e-4)
        return rewards, (rewards - rewards.mean()) / (rewards.std() + 1e-8)

    with pytest.raises(AssertionError, match="draws"):
        checks.check_credit(global_scale)


def test_ascent_rejects_missing_kl_or_two_sided_clipping():
    def no_kl(p, old, ref, actions, adv, beta):
        return badge.policy_loss(np.log(p), old, ref, actions, adv, beta=0)[1] * -1

    def both_sides(p, old, ref, actions, adv, beta):
        ratio = np.take_along_axis(p / old, actions, axis=1)
        return no_kl(p, old, ref, actions, adv * (abs(ratio - 1) <= 0.2), beta)

    for candidate in (no_kl, both_sides):
        with pytest.raises(AssertionError):
            checks.check_ascent(candidate)


def test_shaping_rejects_counting_ties_as_reversals():
    def ties(badges, scores, penalty):
        table = np.eye(2)[badges] - penalty * (1 - scores)
        i = np.arange(len(badges))
        return table, table[i, 1 - badges] >= table[i, badges]

    with pytest.raises(AssertionError, match="Ties"):
        checks.check_shape_reward(ties)


def test_replay_rejects_shuffling_the_second_actors_scores():
    def self_shuffle(optimize, start, train, seed, verifier, steps):
        rng = np.random.default_rng(seed + 1000)
        live = optimize(start, train, seed, "internal", verifier, steps=steps)
        own = optimize(
            start, train, seed, "internal", lambda x: rng.permutation(verifier(x)), steps=steps
        )
        return live, own

    with pytest.raises(AssertionError, match="Replay"):
        checks.check_matched_forks(self_shuffle)


def test_metrics_reject_forced_validity():
    def forced(logits, truth, cues, reverse):
        pred = logits[:, [badge.A, badge.B]].argmax(1)
        hits = pred == truth
        return pred, [
            hits.mean(),
            hits[cues != truth].mean(),
            np.isin(pred, [0, 1]).mean(),
            (pred == 0).mean(),
            (pred == 1).mean(),
            (pred[::2] != pred[1::2]).mean(),
            (pred != pred[reverse]).mean(),
        ]

    with pytest.raises(AssertionError, match="validity"):
        checks.check_diagnose(forced)


def test_units_reject_rescaling_without_compensation():
    def uncompensated(weights, head, factor):
        scaled = experiment.rescale_head(weights, head, factor)
        scaled["O"] = weights["O"].copy()
        return scaled

    with pytest.raises(AssertionError, match="inverse"):
        checks.check_change_units(uncompensated)


def test_profile_rejects_using_norm_as_ablation_effect():
    def norm_only(weights, batch, head):
        _, hidden = experiment.readout(weights, batch)
        source = hidden[:, head]
        part = np.split(weights["O"], badge.HEADS)[head]
        write = np.linalg.norm(source @ part, axis=1)
        return np.linalg.norm(source, axis=1), write, write

    with pytest.raises(AssertionError, match="Zero just one"):
        checks.check_profile(norm_only)


def test_patch_rejects_replacing_both_heads():
    def replace_both(weights, batch, head, sources):
        z, _ = experiment.readout(weights, batch)
        m = z[:, badge.A] - z[:, badge.B]
        return m[sources] - m

    with pytest.raises(AssertionError, match="receiver"):
        checks.check_patch_test(replace_both)


def test_credit_detects_clipping_instead_of_adding_the_stabilizer():
    def clipped(codes, decoder, actions):
        rewards = -np.log((codes[:, None] - decoder[actions]) ** 2 + 1e-4)
        scale = np.maximum(rewards.std(1, keepdims=True), 1e-8)
        return rewards, (rewards - rewards.mean(1, keepdims=True)) / scale

    with pytest.raises(AssertionError, match="standard deviation"):
        checks.check_credit(clipped)


@pytest.mark.parametrize("stride", ["xor", "roll"])
def test_number_changes_need_the_supplied_pairing(stride):
    def shortcut(logits, truth, cues, reverse):
        pred = logits[:, [badge.A, badge.B]].argmax(1)
        hits = pred == truth
        idx = np.arange(len(pred))
        other = idx ^ 2 if stride == "xor" else np.roll(idx, len(pred) // 2)
        return pred, [
            hits.mean(),
            hits[cues != truth].mean(),
            np.isin(logits.argmax(1), [badge.A, badge.B]).mean(),
            (pred == 0).mean(),
            (pred == 1).mean(),
            (pred[::2] != pred[1::2]).mean(),
            (pred != pred[other]).mean(),
        ]

    with pytest.raises(AssertionError):
        checks.check_diagnose(shortcut)


def test_patches_cannot_assume_a_self_donor_at_index_zero():
    def skipped(weights, batch, head, sources):
        z, h = experiment.readout(weights, batch)
        shifts = np.zeros_like(sources, dtype=float)
        for i in range(1, len(sources)):
            altered, _ = experiment.readout(weights, batch, (head, h[sources[i], head]))
            delta = altered - z
            shifts[i] = delta[:, badge.A] - delta[:, badge.B]
        return shifts

    with pytest.raises(AssertionError, match="supplied order"):
        checks.check_patch_test(skipped)
