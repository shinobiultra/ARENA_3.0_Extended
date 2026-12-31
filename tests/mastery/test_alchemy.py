"""Exercise the shipped pairs without starting training on a reader-only install."""

import ast
import io
import json
import re
from collections import Counter
from itertools import product
from math import sqrt
from posixpath import dirname, join, normpath
from typing import Any
from unittest.mock import Mock, call
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

import nbformat
import numpy as np
import pytest

from infrastructure.extension import route
from infrastructure.extension.learner.quiz import Interval, Quiz
from mastery_hub import alchemy
from scripts import build_alchemy as build


@pytest.mark.parametrize("unit", alchemy.QUESTIONS)
def test_shipped_notebooks_match_master_and_recover_all_definitions(unit):
    build.build(unit)
    book = build.source_book(unit, "solutions")
    answers = [
        i
        for i, c in enumerate(book.cells)
        if c.cell_type == "code" and re.search(r"(?m)^my_answers\s*=", c.source)
    ]
    (i,) = answers
    assignments = ast.parse(book.cells[i].source).body
    assert [ast.unparse(s.targets[0]) for s in assignments] == ["my_answers", "my_reasons"]
    assert all(
        len(ast.literal_eval(s.value)) == 5 and not any(ast.literal_eval(s.value).values())
        for s in assignments
    )
    scoring = ast.parse(book.cells[i + 2].source)
    keys = Counter()
    for c in ast.walk(scoring):
        if isinstance(c, ast.Call) and ast.unparse(c.func) == "Interval":
            points = (
                c.args[1]
                if len(c.args) > 1
                else next(kw.value for kw in c.keywords if kw.arg == "points")
            )
            keys[ast.literal_eval(c.args[0])] += ast.literal_eval(points)
    assert set(keys) == set("abcde")
    assert max(keys.values()) <= 0.35 * sum(keys.values())
    bonus = next(j for j, c in enumerate(book.cells) if c.source.startswith("## ☆ Bonus"))
    assert book.cells[bonus - 1].cell_type == "code"
    assert any(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(book.cells[bonus - 1].source)))


@pytest.mark.parametrize("unit", alchemy.QUESTIONS)
def test_collapsed_quiz_reveals_hide_the_answer_letters(unit):
    answer_suffix = re.compile(r"(?:[·—:=]|\()\s*[a-e]\s*\)?\s*$", re.IGNORECASE)
    for kind in build.KINDS:
        book = build.source_book(unit, kind)
        in_quiz = False
        for cell in book.cells:
            if cell.cell_type != "markdown":
                continue
            if cell.source == build.QUIZ:
                in_quiz = True
            elif cell.source.startswith("## ☆ Bonus"):
                break
            if in_quiz:
                titles = re.findall(r"<summary>(.*?)</summary>", cell.source, re.DOTALL)
                for title in titles:
                    if "reveal" in title.lower():
                        assert not answer_suffix.search(title), (unit, kind, title)


def _exercise(unit, name):
    """Return one published solution and its learner test without running the experiment."""
    cells = build.source_book(unit, "solutions").cells
    for i, cell in enumerate(cells):
        if build.tagged(cell, "exercise-definition") and f"def {name}(" in cell.source:
            assert build.tagged(cells[i + 1], "exercise-test")
            return cell.source, cells[i + 1].source
    raise AssertionError(f"Missing {unit} exercise {name}")


def _reject_shortcut(unit, name, wrong, **helpers):
    definition, check = _exercise(unit, name)
    scope = {"np": np, **helpers}
    exec(definition, scope)  # noqa: S102
    exec(check, scope)  # noqa: S102
    scope[name] = wrong
    with pytest.raises(AssertionError):
        exec(check, scope)  # noqa: S102


def test_seed_sorting_and_dropping_failed_runs_do_not_pass():
    def sorted_losses(settings, seeds, panel, run_one):
        return {
            label: np.sort([run_one(w, r, n, s, panel)[n] for s in seeds])
            for label, (w, r, n) in settings.items()
        }

    def survivors(anchors, source, target, measure):
        rates = {
            "Copy": anchors[source],
            "Square-root": anchors[source] * sqrt(source / target),
            "Retune": anchors[target],
        }
        return rates, {
            k: [v for v in measure(target, lr) if np.isfinite(v)] for k, lr in rates.items()
        }

    _reject_shortcut("u01", "compare_runs", sorted_losses)
    _reject_shortcut("u02", "transfer", survivors)


def test_affine_loss_has_no_curvature():
    torch = pytest.importorskip("torch")
    definition, check = _exercise("u03", "hvp")
    scope: dict[str, Any] = {"t": torch, "DTYPE": torch.float64}
    exec(definition, scope)  # noqa: S102
    exec(check, scope)  # noqa: S102
    x = torch.tensor([2.0, -3.0], requires_grad=True)
    direction = torch.tensor([-1.0, 4.0])
    x.grad = direction.clone()
    result = scope["hvp"](lambda z: z @ direction, x, direction)
    torch.testing.assert_close(result, torch.zeros_like(x))
    torch.testing.assert_close(x.grad, direction)


def test_erasure_check_requires_an_actual_matched_forward():
    torch = pytest.importorskip("torch")
    scope = {"torch": torch, "nn": torch.nn}
    exec(_exercise("u04", "make_batch")[0], scope)  # noqa: S102

    def constant_erasure(model, x, y, cue):
        right = model(x)[0].argmax(1) == y
        return right.float().mean().item(), right.view(-1, 2).all(1).float().mean().item(), 0.5

    _reject_shortcut("u04", "evaluate", constant_erasure, **scope)


def test_a_winning_token_is_not_the_entire_distribution():
    torch = pytest.importorskip("torch")

    @torch.no_grad()
    def only_winners(parent, variants, inputs, routes):
        winner = parent(inputs, routes).argmax(-1)
        return {
            name: (model(inputs, routes).argmax(-1) != winner).float().max().item()
            for name, model in variants.items()
        }

    _reject_shortcut("u05", "logit_drift", only_winners, torch=torch)


def test_ring_labels_must_select_rows_by_mask():
    def integer_indices(rows, pattern=(0, 1, 2)):
        matches = [np.roll(rows, -i, axis=1) == symbol for i, symbol in enumerate(pattern)]
        return np.logical_and.reduce(matches).any(axis=1).astype(int)

    _reject_shortcut("u06", "ring_label", integer_indices)


def test_order_only_rule_must_be_recomputed_after_shuffling():
    def shuffle_both_predictions(predict, rows, truth, order):
        observed = np.stack([predict(rows), np.arange(len(rows)) % 2])
        return [(observed == truth).mean(1), (observed[:, order] == truth[order]).mean(1)]

    _reject_shortcut("u06", "compare_order", shuffle_both_predictions)


def _policy_scope() -> dict[str, Any]:
    scope: dict[str, Any] = {
        "np": np,
        "DEPOT": 0,
        "COIN": 1,
        "DOCK": 4,
        "NEXT": np.array([[1, 2], [0, 1], [0, 3], [2, 4], [4, 4]]),
    }
    exec(_exercise("u07", "transition")[0], scope)  # noqa: S102
    return scope


def test_history_grid_broadcasts_and_the_sample_is_not_the_logger():
    scope = _policy_scope()
    grid = scope["transition"](0, np.arange(3)[:, None], np.arange(2), 0.5, 2)
    assert all(item.shape == (3, 2) for item in grid)
    np.testing.assert_array_equal(grid[1], [[1, 0], [2, 1], [3, 2]])
    np.testing.assert_array_equal(grid[-1], [[0.5, 0], [0.5, 0], [0, 0]])
    exec(_exercise("u07", "reweight")[0], scope)  # noqa: S102

    def replay_twice(actions, tickets, behavior, target, clip):
        def weighted(cap):
            return scope["reweight"](actions, tickets[actions], behavior, target, cap).mean()

        sample = [tickets[actions].mean(), weighted(None), weighted(clip)]
        return sample, sample

    _reject_shortcut("u07", "compare_log", replay_twice, reweight=scope["reweight"])


def test_policy_panel_matches_enumeration_with_repeated_and_absorbing_states():
    scope = _policy_scope()
    exec(_exercise("u07", "exact_panel")[0], scope)  # noqa: S102
    # Enumerate action strings independently of both the vectorized transition and
    # the dynamic program. Suffixes after delivery should add mass, never rewards.
    prob = np.array([0.63, 0.15, 0.44, 0.72, 0.32])
    horizon = 7
    for cap in (None, 0, 1, 2):
        expected = np.zeros(3)
        for actions in product((0, 1), repeat=horizon):
            position, coins, mass = 0, 0, 1.0
            for action in actions:
                mass *= prob[position] if action else 1 - prob[position]
                coins += int(position == 0 and action == 0)
                position = scope["NEXT"][position, action]
            delivered = int(position == 4)
            paid = coins if cap is None else min(coins, cap)
            expected += mass * np.array([delivered, coins, delivered + 0.32 * paid])
        actual = scope["exact_panel"](prob, horizon, coin_points=0.32, cap=cap)
        np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_exotic_quiz_checks_the_same_frozen_and_retrained_policies_it_plots():
    cells = build.source_book("u07", "solutions").cells
    score = next(c.source for c in cells if "quiz.score(my_answers)" in c.source)
    bonus = next(i for i, c in enumerate(cells) if c.source.startswith("## ☆ Bonus"))
    key_run = cells[bonus - 1].source
    seeds = (3, 11, 29)

    # Each fake policy specifies the horizon it must be evaluated at and its two metrics.
    def panel(policy, horizon):
        expected, delivery, coins = policy
        assert horizon == expected
        return delivery, coins

    def fit(seed, coin_points, cap):
        return (12, (0.99 if cap is None else 0.87) + seed / 10000, 0), None

    axes = [Mock() for _ in range(5)]
    plot = Mock()
    plot.subplots.return_value = None, axes
    train = Mock(side_effect=fit)
    scope: dict[str, Any] = {
        "Interval": Interval,
        "Quiz": Quiz,
        "my_answers": {},
        "np": np,
        "plt": plot,
        "SEEDS": seeds,
        "TICKETS": np.array([0.45, 1.0]),
        "train": train,
        "exact_panel": panel,
        "runs": {
            "One-payment cap": [((3, x, 0), None) for x in (0.45, 0.46, 0.48)],
            "Repeatable coin": [((9, 0, x), None) for x in (4.92, 4.91, 4.86)],
        },
    }
    exec(_exercise("u07", "reweight")[0], scope)  # noqa: S102
    exec(score[score.index("quiz = Quiz(") :], scope)  # noqa: S102
    exec(key_run, scope)  # noqa: S102
    assert train.call_args_list == [
        call(seed, points, cap) for points, cap in [(0.10, None), (0.45, 2)] for seed in seeds
    ]
    plot.show.assert_called_once()
    measured = scope["quiz_values"]
    for i, ax in enumerate(axes, 1):
        values = measured[f"Q{i}"]
        dots = ax.scatter.call_args_list
        if i != 4:
            np.testing.assert_array_equal(dots[0].args[0], values)
        assert dots[-1].args[0] == pytest.approx(np.mean(values))

    # Check coverage, individual seeds and the lower-inclusive edge rule.
    replay = key_run[key_run.index("edges = ") :]
    with pytest.raises(AssertionError):
        exec(replay, {**scope, "SEEDS": seeds[::-1]})  # noqa: S102
    boundary = {**measured, "Q5": [0.78] * 3}
    exec(replay, {**scope, "fresh_quiz_runs": Mock(return_value=boundary)})  # noqa: S102
    assert axes[-1].scatter.call_args.args[0] == 0.78
    for invalid in (
        {k: v for k, v in measured.items() if k != "Q5"},
        {**measured, "Q1": [0.45, 0.46]},
        {**measured, "Q1": [0.35, 0.50, 0.50]},
        {**measured, "Q4": [0.35]},
        {**measured, "Q5": [np.nextafter(0.78, -np.inf)] * 3},
    ):
        with pytest.raises(AssertionError):
            exec(replay, {**scope, "fresh_quiz_runs": Mock(return_value=invalid)})  # noqa: S102


@pytest.mark.parametrize(
    ("unit", "worked"),
    [
        ("u04", (50, 0.008, 71.875, 50, 40.8)),
        ("u05", (0, 2.2, -0.0286, 0.1076, 0.1351)),
        ("u06", (0.233, 0.911, 0.400, 0.767, 0.524)),
        ("u07", (0.4623, 0.9938, 4.904, 0.2725, 0.8734)),
    ],
)
def test_nonfinite_quiz_runs_are_never_interval_answers(unit, worked):
    """A failed run can look like a or e, or disappear in a three-seed median."""
    cells = build.source_book(unit, "solutions").cells
    score = next(c.source for c in cells if "quiz.score(my_answers)" in c.source)
    bonus = next(i for i, c in enumerate(cells) if c.source.startswith("## ☆ Bonus"))
    check = cells[bonus - 1].source
    if unit == "u07":
        check = (
            check[: check.index("def fresh_quiz_runs(")]
            + check[check.index("edges = ") : check.index("quiz_labels = ")]
        )
    elif unit == "u06":
        check = (
            check[check.index("edges = ") : check.index("figure, axes = ")]
            + check[check.index("observed_key = ") :]
        )
    else:
        check = check[check.index("edges = ") :]

    scope: dict[str, Any] = {"Interval": Interval, "Quiz": Quiz, "my_answers": {}, "np": np}
    exec(score[score.index("quiz = Quiz(") :], scope)  # noqa: S102

    def replay(index=None, bad=None):
        values = list(worked)
        runs = {f"Q{i}": [v] * 3 for i, v in enumerate(worked, 1)}
        if unit == "u07":
            runs["Q4"] = [worked[3]]
            scope["SEEDS"] = (3, 11, 29)
        if index is not None:
            values[index] = runs[f"Q{index + 1}"][0] = bad
        scope.update(values=values, quiz_values=runs, fresh_quiz_runs=lambda: runs)
        exec(check, scope)  # noqa: S102 - the local companion's replay without training or plots

    replay()
    for i, bad in product(range(5), (np.nan, np.inf, -np.inf)):
        with pytest.raises(AssertionError):
            replay(i, bad)


def test_stability_key_check_rejects_swapped_scorer_letters():
    """Replay the interval check on the five saved measurements, without fitting the RNNs."""
    book = build.source_book("u04", "solutions")
    score = next(c.source for c in book.cells if "quiz.score(my_answers)" in c.source)
    bonus = next(i for i, c in enumerate(book.cells) if c.source.startswith("## ☆ Bonus"))
    measured = book.cells[bonus - 1].source
    check = measured[measured.index("edges = ") :]

    saved = nbformat.read(build.UNITS["u04"] / "training/solutions.ipynb", as_version=4)
    output = "".join(o.text for o in saved.cells[bonus - 1].outputs if o.output_type == "stream")
    values = [float(v) for v in re.findall(r"(?m)^Q[1-5] +([0-9.e+-]+) +interval", output)]
    assert len(values) == 5
    scope: dict[str, object] = {
        "Interval": Interval,
        "Quiz": Quiz,
        "my_answers": {},
        "values": values,
        "np": np,
    }

    def run_cell(source):
        exec(source, scope)  # noqa: S102 - only code built from the local Python master

    run_cell(score)
    run_cell(check)
    quiz = scope["quiz"]
    assert isinstance(quiz, Quiz)
    q = quiz.questions
    q["Q1"], q["Q2"] = q["Q2"], q["Q1"]
    with pytest.raises(AssertionError):
        run_cell(check)


def test_portable_download_contains_only_notebooks_and_quiz_scorer():
    study = route.load_cached(build.ROOT)
    assert set(build.UNITS) == set(alchemy.QUESTIONS) == {f"u{i:02}" for i in range(1, 8)}
    for unit, folder in build.UNITS.items():
        assert folder.parent == build.ROOT / "mastery_hub/units" and folder.name.startswith(
            f"{unit}_"
        )
        assert alchemy.notebooks(study, build.ROOT, unit) == {
            k: folder / "training" / f"{k}.ipynb" for k in build.KINDS
        }
    payload = alchemy.pack(study, build.ROOT, alchemy.QUESTIONS)
    assert payload == alchemy.pack(study, build.ROOT, alchemy.QUESTIONS)
    with ZipFile(io.BytesIO(payload)) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == {alchemy.SCORER} | {
            (folder / "training" / f"{kind}.ipynb").relative_to(build.ROOT).as_posix()
            for folder in build.UNITS.values()
            for kind in build.KINDS
        }
        for f in z.namelist():
            assert z.read(f) == (build.ROOT / f).read_bytes()
            if f.endswith(".ipynb"):
                for cell in json.loads(z.read(f))["cells"]:
                    if cell["cell_type"] != "markdown":
                        continue
                    for href in re.findall(r"\]\(([^\s)]+)", "".join(cell["source"])):
                        target = urlsplit(href)
                        if not target.scheme and not target.netloc and target.path:
                            assert (
                                normpath(join(dirname(f), unquote(target.path))) in z.namelist()
                            ), (
                                f,
                                href,
                            )


def test_drifted_public_solution_fails_even_if_reference_still_runs():
    draft = build.source_book("u01", "exercises")
    worked = build.source_book("u01", "solutions")
    cell = next(c for c in draft.cells if build.SOLUTION.search(c.source))
    cell.source = build.SOLUTION.sub(
        "<summary>Solution</summary>\n```python\npass\n```", cell.source
    )
    with pytest.raises(ValueError, match="differ"):
        build.complete(draft, worked)


@pytest.mark.parametrize("unit", [*alchemy.QUESTIONS, "../u01", "u08", ["u01", "u07"]])
def test_read_only_unit_routing(unit):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(build.HUB / "read.py"), default_timeout=30)
    app.query_params["alchemy"] = unit
    app.run()
    assert not app.exception
    if isinstance(unit, str) and unit in alchemy.QUESTIONS:
        assert app.header[0].value == alchemy.QUESTIONS[unit]
        cells = build.source_book(unit, "exercises").cells
        coding = sum(build.tagged(cell, "exercise-definition") for cell in cells)
        written = sum(
            cell.source.count("(no code)") for cell in cells if cell.cell_type == "markdown"
        )
        assert written == 1
        assert f"{coding + written} exercises · 5 held-out questions" in app.caption[0].value
        assert len(app.get("download_button")) == 2
        if unit == "u02":
            command = (
                "uv run --no-sync --offline streamlit run mastery_hub/app.py "
                "--server.address=127.0.0.1 --server.port=18506 "
                "--server.headless=true --browser.gatherUsageStats=false"
            )
            assert command in [item.value for item in app.code]
            assert command in (build.HUB / "STUDY-GUIDE.md").read_text()
    else:
        assert app.info and not app.get("download_button")


@pytest.mark.parametrize(
    ("unit", "values_name", "edges_name", "changed", "alternate"),
    [
        ("u01", "by_question", "quiz_edges", "Q5", [0.69235, 1.82705, 0.97762]),
        ("u02", "changes", "edges", "Q1", [0.017, -0.1382]),
    ],
)
def test_quiz_distinguishes_a_new_training_trajectory_from_an_incorrect_key(
    unit, values_name, edges_name, changed, alternate, capsys
):
    """The saved worked run must still match its key, even when valid learner runs can differ."""
    book = build.source_book(unit, "solutions")
    bonus = next(i for i, c in enumerate(book.cells) if c.source.startswith("## ☆ Bonus"))
    scoring = next(c.source for c in book.cells if "quiz.score(my_answers)" in c.source)
    cell = book.cells[bonus - 1].source
    replay = cell[cell.index("worked_means = ") :]
    edges = next(
        node.value
        for node in ast.parse(cell).body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == edges_name
    )
    saved = nbformat.read(build.UNITS[unit] / "training/solutions.ipynb", as_version=4)
    output = "".join(o.text for o in saved.cells[bonus - 1].outputs if o.output_type == "stream")
    observed = {
        key: np.array([float(mean)])
        for key, mean in re.findall(r"(?m)^(Q[1-5]): .*, mean ([-+]?\d+\.\d+)", output)
    }
    assert len(observed) == 5
    scope: dict[str, Any] = {
        "Interval": Interval,
        "Quiz": Quiz,
        "my_answers": {},
        "np": np,
        edges_name: ast.literal_eval(edges),
        values_name: observed,
    }

    def run_cell(source):
        exec(source, scope)  # noqa: S102 - the local companion's scoring and replay code

    run_cell(scoring[scoring.index("quiz = Quiz(") :])
    if unit == "u01":
        run_cell(cell[: cell.index("quiz_seeds = ")])
    capsys.readouterr()
    run_cell(replay)
    assert capsys.readouterr().out == ""
    if unit == "u01":
        # A floating-point sum divided by three can put identical observations
        # on the wrong side of an edge. Check both the edge and its predecessor.
        original = observed.copy()
        observed["Q1"] = np.full(3, 1.90)
        observed["Q4"] = np.full(3, 0.95)
        observed["Q5"] = np.full(3, np.nextafter(1.45, -np.inf))
        run_cell(replay)
        messages = capsys.readouterr().out
        assert "Q1 landed in e" in messages
        assert "Q4 landed" not in messages
        assert "Q5 landed in c" in messages
        observed.update(original)
    observed[changed] = np.array(alternate)
    run_cell(replay)
    assert f"{changed} landed in c on your run and b in the worked run" in capsys.readouterr().out
    observed[changed][0] = np.nan
    with pytest.raises(AssertionError):
        run_cell(replay)
    observed[changed] = np.array(alternate)
    q = scope["quiz"].questions
    q["Q1"], q["Q2"] = q["Q2"], q["Q1"]
    with pytest.raises(AssertionError):
        run_cell(replay)


def test_landscape_quiz_accepts_scalar_tensor_barrier_heights():
    # A student interpolation may keep the scalar tensor instead of calling .item().
    class Scalar:
        def __float__(self):
            return 0.13

    cells = build.source_book("u03", "solutions").cells
    bonus = next(i for i, c in enumerate(cells) if c.source.startswith("## ☆ Bonus"))
    node = next(
        n
        for n in ast.parse(cells[bonus - 1].source).body
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "measured"
    )
    scope: dict[str, Any] = {
        "edges": ["Q1", "Q2", "Q3", "Q4", "Q5"],
        "q1": np.float64(1e-14),
        "q2": Scalar(),
        "q3": 4.0,
        "q4": 0.2,
        "q5": Scalar(),
    }
    exec(ast.unparse(node), scope)  # noqa: S102 - only the local measured values assignment
    assert [round(v, 6) for v in scope["measured"].values()] == [0, 0.13, 4, 0.2, 0.13]
