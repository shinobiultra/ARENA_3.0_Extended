"""Saved blank quiz scores must agree with the master and the current scorer.

Read declarations as data. Importing lessons or executing notebook cells could
download a model or train it, neither of which is needed to check a score table.
"""

import ast
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from infrastructure.extension.learner.quiz import Interval, Quiz, Ranking, Word

pytestmark = pytest.mark.cpu
ROOT = Path(__file__).resolve().parents[1]
MASTERS = sorted(
    p
    for p in (ROOT / "infrastructure" / "chapters").rglob("master_*.py")
    if "my_answers" in p.read_text()
)
QUESTIONS: dict[str, Callable[..., Interval | Ranking | Word]] = {
    "Interval": Interval,
    "Word": Word,
    "Ranking": Ranking,
    "Ranking.from_values": Ranking.from_values,
}


def _assignments(tree: ast.Module, name: str) -> list[ast.expr]:
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    ]


def _assignment(tree: ast.Module, name: str) -> ast.expr:
    values = _assignments(tree, name)
    assert len(values) == 1, f"Expected exactly one {name} assignment"
    return values[0]


# Read the existing exception list by path. The environment also has a third-party
# package named tests, so importing tests.test_quiz_calibration is unreliable.
CALIBRATION = Path(__file__).with_name("test_quiz_calibration.py")
LEGACY = ast.literal_eval(_assignment(ast.parse(CALIBRATION.read_text()), "NOT_YET_RECALIBRATED"))


def _quiz(node: ast.expr) -> Quiz:
    assert isinstance(node, ast.Call) and ast.unparse(node.func) == "Quiz"
    assert len(node.args) == 1 and not node.keywords
    entries = node.args[0]
    assert isinstance(entries, ast.Dict)
    questions = {}
    for key, value in zip(entries.keys, entries.values, strict=True):
        assert isinstance(key, ast.Constant) and isinstance(key.value, str)
        assert key.value not in questions and isinstance(value, ast.Call)
        factory = QUESTIONS[ast.unparse(value.func)]
        args = [ast.literal_eval(arg) for arg in value.args]
        kwargs = {}
        for keyword in value.keywords:
            assert keyword.arg is not None
            kwargs[keyword.arg] = ast.literal_eval(keyword.value)
        questions[key.value] = factory(*args, **kwargs)
    return Quiz(questions)


def _quiz_cells(code):
    for cell in code:
        source = "".join(cell["source"])
        if "my_answers" not in source or "=" not in source:
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            # Other cells can use notebook magics. Both Python quiz cells are required below.
            continue
        if _assignments(tree, "my_answers") or _assignments(tree, "quiz"):
            yield cell, tree


def test_quiz_cells_ignore_unrelated_mentions():
    answers = {"source": "my_answers={}"}
    scoring = {"source": "quiz = Quiz({})\nquiz.score(my_answers)"}
    code = [
        {"source": "%time print(my_answers)  # my_answers = {}"},
        {"source": "# my_answers = {}"},
        answers,
        {"source": "print(my_answers)"},
        scoring,
    ]
    assert [cell for cell, _ in _quiz_cells(code)] == [answers, scoring]


def _check_score_call(tree: ast.Module) -> None:
    calls = [
        ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "score"
        and ast.unparse(node.func) == "quiz.score"
    ]
    assert calls == ["quiz.score(my_answers)"], "Expected one call to score the learner's answers"


def test_commented_out_call_cannot_justify_a_saved_score():
    with pytest.raises(AssertionError, match="Expected one call"):
        _check_score_call(ast.parse("# quiz.score(my_answers)"))


@pytest.mark.parametrize("master", MASTERS, ids=lambda p: p.stem)
def test_saved_score_matches_blank_quiz(master: Path, capsys: pytest.CaptureFixture[str]):
    tree = ast.parse(master.read_text())
    _check_score_call(tree)
    declaration = _assignment(tree, "quiz")
    quiz = _quiz(declaration)
    answers = ast.literal_eval(_assignment(tree, "my_answers"))
    assert answers == dict.fromkeys(quiz.questions, "")

    section = master.stem.removeprefix("master_").replace("_", ".")
    exercises = ROOT / master.parent.name / "exercises"
    (path,) = exercises.glob(f"part*/{section}_*_solutions.ipynb")
    code = [cell for cell in json.loads(path.read_bytes())["cells"] if cell["cell_type"] == "code"]
    (answer_cell, answer_tree), (score_cell, score_tree) = _quiz_cells(code)
    blank = _assignment(answer_tree, "my_answers")
    _check_score_call(score_tree)
    key = _assignment(score_tree, "quiz")
    assert ast.literal_eval(blank) == answers, (
        "Solutions notebook does not start with blank answers"
    )
    assert ast.dump(key) == ast.dump(declaration), "Regenerate the notebook from its quiz key"
    assert answer_cell["execution_count"] is not None and score_cell["execution_count"] is not None
    assert 0 < answer_cell["execution_count"] < score_cell["execution_count"]
    outputs = score_cell["outputs"]
    assert all(out["output_type"] == "stream" and out["name"] == "stdout" for out in outputs)
    saved = "".join("".join(out["text"]) for out in outputs)

    quiz.score(answers)
    expected = capsys.readouterr().out
    # Older notebooks can lack the comparison line. Still compare the entire table
    # and total, and require any comparison that is present to be correct.
    if master.name in LEGACY and "For comparison," not in saved:
        expected = expected.partition("\nFor comparison,")[0]
    assert saved == expected, f"Refresh the score output in {path.name}"
