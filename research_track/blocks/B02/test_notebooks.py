"""Check both editions and exercise feedback without starting a notebook server."""

import ast
import re
from pathlib import Path

import numpy as np
import pytest

from research_track.blocks.B02 import shortcut
from research_track.labs import badge

nbformat = pytest.importorskip("nbformat")
from . import build_notebooks


@pytest.fixture(scope="module")
def editions():
    return {
        solved: {cell.id: cell for cell in build_notebooks.notebook(solved).cells}
        for solved in (False, True)
    }


@pytest.mark.parametrize("solved", [False, True])
def test_saved_notebook_is_current_and_has_no_outputs(solved):
    nb = build_notebooks.notebook(solved)
    nbformat.validate(nb)
    assert build_notebooks.path(solved).read_text(encoding="utf-8") == nbformat.writes(nb) + "\n"
    for cell in nb.cells:
        if cell.cell_type == "code":
            assert not cell.outputs and cell.execution_count is None
            compile(cell.source, cell.id, "exec")
        else:
            for link in re.findall(r"\]\((\.\./[^)]+)\)", cell.source):
                assert (Path(__file__).parent / link).is_file(), link


def test_each_week_has_a_forecast_before_results_and_an_answer(editions):
    for week in ("W06", "W07", "W08", "W09", "W10"):
        cells = [c for name, c in editions[False].items() if name.startswith(week)]
        first_run = next(
            i
            for i, c in enumerate(cells)
            if c.cell_type == "code" and not c.id.endswith("-check") and "print(" in c.source
        )
        assert any("**Make a prediction first:**" in c.source for c in cells[:first_run])
        assert any("<summary>Answer</summary>" in c.source for c in cells[first_run + 1 :])
    assert "(no code)" in editions[False]["W08-trace-task"].source


def test_stubs_fail_and_open_answers_match_worked_code(editions):
    attempts = [name for name in editions[False] if name.endswith("-attempt")]
    assert len(attempts) == 8
    for name in attempts:
        task = name.removesuffix("-attempt")
        stub = editions[False][name].source
        worked = editions[True][name].source
        folded = editions[False][task + "-solution"].source
        assert folded.startswith("<details><summary>Solution</summary>")
        assert folded.split("```python\n")[1].split("\n```")[0] == worked
        assert task + "-solution" not in editions[True]
        assert editions[False][task + "-check"].source == editions[True][task + "-check"].source
        namespace = {}
        exec(stub, namespace)  # noqa: S102
        for given, full in zip(ast.parse(stub).body, ast.parse(worked).body, strict=True):
            assert isinstance(given, ast.FunctionDef) and isinstance(full, ast.FunctionDef)
            assert given.name == full.name and ast.get_docstring(given)
            assert ast.unparse(given.args) == ast.unparse(full.args)
            args = [None] * (len(given.args.args) - len(given.args.defaults))
            with pytest.raises(NotImplementedError):
                namespace[given.name](*args)


@pytest.fixture(scope="module")
def lab(editions):
    """Run the public checks against the worked functions, without training the full sweep."""
    train, dev, _ = badge.splits()
    namespace = {"np": np, "badge": badge, "shortcut": shortcut, "train": train, "dev": dev}
    for symbol in ("ID", "PICK", "TOKENS", "A", "B"):
        namespace[symbol] = getattr(badge, symbol)
    for cell in editions[True].values():
        if cell.cell_type != "code":
            continue
        if cell.id.endswith("-check"):
            exec(cell.source, namespace)  # noqa: S102
        else:
            for node in ast.parse(cell.source).body:
                if isinstance(node, ast.FunctionDef):
                    exec(ast.unparse(node), namespace)  # noqa: S102
    return namespace


def test_loss_rejects_scoring_prompt_and_averaging_over_wrong_tokens(lab):
    check, encode, loss = lab["check_loss"], lab["encode"], lab["loss_and_grad"]
    with pytest.raises(AssertionError):
        check(lambda text: encode(text)[::-1], loss)
    with pytest.raises(AssertionError):
        check(encode, lambda z, rows, start: loss(z, rows, 0))

    def wrong_scale(z, rows, start):
        value, dz = loss(z, rows, start)
        return value, dz * (z.shape[1] - start) / z.shape[1]

    with pytest.raises(AssertionError):
        check(encode, wrong_scale)


def test_loss_is_finite_after_probability_underflows(lab):
    def probability_first(z, rows, start):
        _, grad = lab["loss_and_grad"](z, rows, start)
        labels = rows[:, start + 1 :].reshape(-1)
        p = badge.softmax(z[:, start:].reshape(len(labels), -1))
        with np.errstate(divide="ignore"):
            return -np.log(p[np.arange(len(labels)), labels]).mean(), grad

    with pytest.raises(AssertionError, match="log space"):
        lab["check_loss"](lab["encode"], probability_first)


def test_fit_rejects_unmatched_draws_and_overwritten_snapshots(lab):
    def wrong_stream(weights, pairs, order, *args):
        return lab["fit"](weights, pairs, order + 1, *args)

    def reused_snapshot(*args):
        history = lab["fit"](*args)
        return dict.fromkeys(history, history[max(history)])

    for run in (wrong_stream, reused_snapshot):
        with pytest.raises(AssertionError):
            lab["check_fit"](run)


def test_missing_suppression_and_swapped_interventions_are_caught(lab):
    def swapped_rows(w, prompts):
        edited = lab["replay"](w, prompts)
        edited[:, 1:3] = np.roll(edited[:, 1:3], len(edited) // 2, axis=0)
        return edited

    with pytest.raises(AssertionError):
        lab["check_copy_map"](lambda tokens, omit: lab["copy_map"](tokens))
    with pytest.raises(AssertionError):
        lab["check_replay"](lambda w, prompts: lab["replay"](w, prompts)[:, [0, 2, 1, 3]])
    with pytest.raises(AssertionError):
        lab["check_replay"](swapped_rows)


def test_reader_rejects_query_centering_but_accepts_augmented_regression(lab):
    with pytest.raises(AssertionError):
        lab["check_readout"](lambda x, y, q: lab["readout"](x, y, q - q.mean(0) + x.mean(0)))

    def augmented(x, y, q):
        d = x.shape[1]
        system = np.vstack([np.column_stack([x, np.ones(len(x))]), np.eye(d, d + 1)])
        labels = np.vstack([y, np.zeros((d, y.shape[1]))])
        return np.column_stack([q, np.ones(len(q))]) @ np.linalg.pinv(system) @ labels

    lab["check_readout"](augmented)


def test_compare_rejects_the_wrong_sign_and_misaligned_controls(lab):
    def reversed_gap(w, pairs):
        gap, *other = lab["compare"](w, pairs)
        return -gap, *other

    def misaligned(w, pairs):
        gap, flip, truth, blank = lab["compare"](w, pairs)
        return gap, flip, truth[::-1], blank

    for compare in (reversed_gap, misaligned):
        with pytest.raises(AssertionError):
            lab["check_compare"](compare)


def test_onset_accepts_course_reference_and_rejects_an_ignored_control(lab):
    def alternate(steps, favored, control, threshold=0.5):
        def onset(gaps):
            return shortcut.onset(
                [{"step": s, "cue_gap": g} for s, g in zip(steps, gaps, strict=True)], threshold
            )

        return onset(favored), onset(np.subtract(favored, control))

    lab["check_locate"](alternate)
    with pytest.raises(AssertionError):
        lab["check_locate"](
            lambda steps, high, low, t=0.5: alternate(steps, high, np.zeros(len(low)), t)
        )


def test_reports_reject_teacher_forcing_and_unconditional_validity(lab):
    def force_label(w, rows):
        ans, valid, reason, valid_reason = lab["reports"](w, rows)
        if reason is not None:
            options = np.array([badge.ID["SIZE"], badge.ID["BADGE"]])
            z = badge.run(w, rows[:, :11])[0][:, 10]
            reason = options[z[:, options].argmax(1)]
        return ans, valid, reason, valid_reason

    def all_valid(w, rows):
        ans, valid, reason, valid_reason = lab["reports"](w, rows)
        return ans, np.ones_like(valid), reason, valid_reason

    for predict in (force_label, all_valid):
        with pytest.raises(AssertionError):
            lab["check_reports"](predict)


def test_same_pairs_can_have_a_correct_readout_and_a_flipped_answer(lab):
    saves = lab["fit"](badge.initialize(3), lab["train"], 19, "REC", 0.9, shortcut.REC_CHECKPOINTS)
    for step, expected in ((30, 81), (350, 16)):
        w = saves[step]
        _, correct, _ = lab["probe_at"](w)
        gap, flip, conflict, blank = lab["compare"](w, lab["dev"])
        observed = shortcut.measure(w, lab["dev"], "REC")
        assert gap.mean() == pytest.approx(observed.cue_gap)
        assert flip.sum() == observed.flips
        assert conflict.mean() == observed.conflict_truth and blank.mean() == observed.blank_truth
        assert (flip & correct[::2, 0] & correct[1::2, 0]).sum() == expected


def test_changed_stream_challenges_the_earlier_flip_rate(lab):
    for rate, expected in [(0.5, 0), (0.9, 81)]:
        w = lab["fit"](badge.initialize(41), lab["train"], 53, "REC", rate, (0, 350))[350]
        _, flips, truth, _ = lab["compare"](w, lab["dev"])
        assert flips.sum() == expected
        if rate == 0.9:
            _, correct, _ = lab["probe_at"](w)
            assert correct.sum(0).tolist() == [206, 256]
            assert truth.sum() == 41

    for seed, order in ((3, 53), (41, 19)):
        w = lab["fit"](badge.initialize(seed), lab["train"], order, "REC", 0.9, (0, 350))[350]
        assert lab["compare"](w, lab["dev"])[1].sum() == 15
