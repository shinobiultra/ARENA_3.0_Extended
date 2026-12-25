"""Check the generated exercise cells and their worked implementations."""

from pathlib import Path

import nbformat
import numpy as np
import pytest

from .build_notebooks import EXPERIMENTS, notebook

HERE = Path(__file__).parent
WRONG_ATTEMPTS = {
    "twin_metrics": "def twin_metrics(lg, lb, target): return 1, 0",
    "jac": "def jac(h, W, t, u): return np.eye(len(W))",
    "neighbours": "def neighbours(q, bank): return (q @ bank.T).argmax(1)",
    "advantages": "def advantages(reward): return reward - reward.mean(1, keepdims=True)",
    "iterate": """
def iterate(seed, n, passes, hint):
    return lab.iterate(seed, n, passes, 0.0)
""",
}


@pytest.mark.parametrize("solved", [False, True])
def test_notebook_matches_source(solved):
    edition = "solutions" if solved else "exercises"
    path = HERE / f"Five-Experiments_{edition}.ipynb"
    assert path.read_text(encoding="utf-8") == nbformat.writes(notebook(solved)) + "\n"


@pytest.mark.parametrize("experiment", EXPERIMENTS, ids=lambda item: item.solution.__name__)
def test_attempt_is_checked_before_running(experiment):
    name = experiment.solution.__name__
    cells = {cell.id: cell.source for cell in notebook(solved=False).cells}
    namespace = {}
    exec(cells["imports"], namespace)
    exec(cells[f"{name}-attempt"], namespace)
    with pytest.raises(NotImplementedError):
        exec(cells[f"{name}-run"], namespace)
    exec(WRONG_ATTEMPTS[name], namespace)
    with pytest.raises(AssertionError):
        exec(cells[f"{name}-run"], namespace)


def test_grpo_beta_comparison_has_a_no_learning_control():
    cells = {cell.id: cell.source for cell in notebook(solved=True).cells}
    namespace = {}
    for cell in ("imports", "advantages-attempt", "advantages-run"):
        exec(cells[cell], namespace)
    panels = namespace["beta_panels"]
    assert set(panels) == {(1, 0.025), (1, 0.5), (8, 0.025), (8, 0.5)}
    initial = panels[1, 0.025][0]
    for panel in panels.values():
        np.testing.assert_array_equal(panel[0], initial)
    for beta in (0.025, 0.5):
        np.testing.assert_array_equal(panels[1, beta][1], initial)
        assert panels[8, beta][1, 0] < initial[0]
        assert panels[8, beta][1, 1] < initial[1]
    assert panels[8, 0.5][1, 0] > panels[8, 0.025][1, 0]
    assert panels[8, 0.5][1, 2] > panels[8, 0.025][1, 2]
