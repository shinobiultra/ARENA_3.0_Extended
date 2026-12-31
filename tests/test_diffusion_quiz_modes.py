"""Lesson 5.8 must only report quiz checks it actually ran."""

import ast
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from infrastructure.extension.learner import quiz as scorer

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def run_quiz(pytestconfig):
    lesson = "chapter5_modern_architectures/exercises/part8_diffusion_language_models"
    (path,) = (pytestconfig.rootpath / lesson).glob("*_solutions.ipynb")
    cells = json.loads(path.read_bytes())["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    declaration = next(src for src in code if "quiz = Quiz(" in src)
    checks = ast.parse(next(src for src in code if "EDGES_Q5 =" in src))

    # Substitute fixed values for the copy experiments. Keep the notebook's own
    # key, assertions, device checks, status messages and plot guard.
    copy = next(
        n for n in checks.body if isinstance(n, ast.If) and ast.unparse(n.test) == "RUN_COPY_WARMUP"
    )
    start = next(i for i, n in enumerate(copy.body) if isinstance(n, ast.Assert))
    copy.body = copy.body[start:]
    checks.body.insert(0, next(n for n in ast.parse(declaration).body if isinstance(n, ast.Assign)))
    program = compile(checks, f"<{path.name} quiz checks>", "exec")

    def run(copy_enabled, device="cpu", q2=1.0, q5=1.37):
        plt = MagicMock()
        plt.subplots.return_value = (None, [MagicMock(), MagicMock()])
        env = dict(
            vars(scorer),
            RUN_COPY_WARMUP=copy_enabled,
            RUN_TEXT_STUDY=False,
            device=SimpleNamespace(type=device),
            np=np,
            q2=q2,
            q5=q5,
            q5_by_slot={name: [1.0, 1.0, 1.0, q5] for name in ("confidence", "uniform", "trained")},
            plt=plt,
        )
        exec(program, env)  # noqa: S102 - local notebook checks with fixed inputs
        return plt

    return run


def test_numerical_only_skips_the_key_and_plot(run_quiz, capsys):
    plt = run_quiz(False)
    output = capsys.readouterr().out
    assert "key was not checked" in output
    assert "key matches" not in output
    plt.subplots.assert_not_called()


def test_cpu_copy_run_reports_unchecked_questions(run_quiz, capsys):
    run_quiz(True)
    output = capsys.readouterr().out
    assert "Q2 and Q5 match" in output
    assert "Q3 and Q4" in output and "were not checked" in output
    assert "key matches" not in output


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_wrong_key_is_noticed_on_both_devices(run_quiz, device):
    with pytest.raises(AssertionError, match="Q2 key has drifted"):
        run_quiz(True, device=device, q2=19 / 20)
    with pytest.raises(AssertionError, match="Q5 key has drifted"):
        run_quiz(True, device=device, q5=17 / 20)
