"""Check the generated exercise cells and their worked implementations."""

from pathlib import Path

import nbformat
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
