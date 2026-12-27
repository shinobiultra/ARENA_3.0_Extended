"""Check the B10 books without training a network or fetching weights."""

# Execute the local builder's snippets. No uploaded notebooks are read as code.
# ruff: noqa: S102

import ast
import re

import numpy as np
import pytest

nbformat = pytest.importorskip("nbformat")
from . import build_notebooks as build


@pytest.mark.parametrize("solved", [False, True])
def test_saved_edition(solved):
    path = build.path(solved)
    assert path.read_text(encoding="utf-8") == nbformat.writes(build.notebook(solved)) + "\n"
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type == "code":
            assert not cell.outputs and cell.execution_count is None
            ast.parse(cell.source)
        else:
            for dest in re.findall(r"\]\(([^)]+)\)", cell.source):
                if not dest.startswith("https://"):
                    assert (path.parent / dest.split("#")[0]).exists(), dest


def test_each_week_runs_its_own_comparison():
    cells = build.notebook(False).cells
    for week in build.WEEKS:
        section = [cell for cell in cells if cell.id.startswith(week)]
        assert section[0].source.startswith(f"## {week} · ")
        assert any(c.id.endswith("-attempt") for c in section)
        assert any("**Make a prediction first:**" in c.source for c in section)
        assert "**Takeaway.**" in section[-1].source


def test_all_learner_stubs_match_their_folded_solutions():
    cells = build.notebook(False).cells
    solved = {c.id: c.source for c in build.notebook(True).cells}
    for i, cell in enumerate(cells):
        if not cell.id.endswith("-attempt"):
            continue
        key = cell.id.removesuffix("-attempt")
        stub = ast.parse(cell.source).body[0]
        answer = ast.parse(solved[cell.id]).body[0]
        assert isinstance(stub, ast.FunctionDef) and isinstance(answer, ast.FunctionDef)
        assert stub.name == answer.name and ast.unparse(stub.args) == ast.unparse(answer.args)
        assert (
            ast.get_docstring(stub) and ast.unparse(stub.body[1:]) == "raise NotImplementedError()"
        )
        folded, feedback = cells[i + 1 : i + 3]
        assert folded.id == key + "-solution" and folded.id not in solved
        assert folded.source.startswith("<details><summary>Solution</summary>")
        assert folded.source.split("```python\n")[1].split("\n```")[0] == solved[cell.id]
        assert feedback.id == key + "-check" and f"({stub.name})" in feedback.source


# Small mutations keep the shapes and types plausible while changing the interpretation.
MISTAKES = {
    "W46-mask": ("(target, distractor)", "(target, target)"),
    "W46-margin": ("true - rivals.max(-2)", "true - rivals.max(-1)"),
    "W47-local": ("hit[field]", 'hit["caption"]'),
    "W48-orders": ("yes_is_a, log_a - log_b", "[True, False], log_a - log_b"),
    "W48-factors": (
        "((yn - nn) + (yy - ny)) / 2",
        "margin[present].mean() - margin[~present].mean()",
    ),
    "W49-motion": ("(u + v, t, t - u - v)", "(u + v, u + v, t - u - v)"),
    "W49-gap": ("(logits <= 0).any(-1).float().mean(-1)", "(logits <= 0).float().mean((1, 2))"),
    "W50-neighbours": ("torch.atan2(turn.sin(), turn.cos()).abs()", "turn.abs()"),
    "W50-probe": ("train_s, codes[\"select\"]", "train_s, codes[\"fit\"]"),
}


def exercise_context():
    torch = pytest.importorskip("torch")
    from . import test_studies, test_tensors
    from . import w50_objectives as colours

    scope = {
        "torch": torch,
        "F": torch.nn.functional,
        "np": np,
        "re": re,
        "colours": colours,
        "test_studies": test_studies,
        "test_tensors": test_tensors,
    }
    cells = {c.id: c.source for c in build.notebook(True).cells}
    # Only the word splitter is needed from the example. No plotting or fitting in these tests.
    exec(cells["W47-example"].split("reading = ")[0], scope)
    return cells, scope


@pytest.mark.parametrize("key", MISTAKES)
def test_feedback_accepts_the_answer_rejects_a_mistake_and_calls_the_student(key):
    cells, scope = exercise_context()
    attempt, checks = key + "-attempt", cells[key + "-check"]
    stub = next(c.source for c in build.notebook(False).cells if c.id == attempt)
    with pytest.raises(NotImplementedError):
        exec(stub + "\n" + checks, scope)
    solution = cells[attempt]
    exec(solution + "\n" + checks, scope)
    original, mistake = MISTAKES[key]
    assert original in solution
    with pytest.raises(AssertionError):
        exec(solution.replace(original, mistake) + "\n" + checks, scope)


@pytest.mark.parametrize(
    ("key", "original", "mistake"),
    [
        ("W46-mask", "(target, distractor)", "(target, ~target)"),
        ("W49-gap", "(logits <= 0)", "(logits == 0)"),
        ("W50-probe", "hue_head(x)", "hue_head(x) * torch.tensor([1., 0.])"),
        ("W50-probe", '== y["shape"]', '== y["shape"][0]'),
        ("W50-probe", 'hue_head(x), y["hue"]', 'hue_head(x), y["hue"][0]'),
    ],
)
def test_feedback_catches_ignored_inputs(key, original, mistake):
    cells, scope = exercise_context()
    solution = cells[key + "-attempt"]
    assert original in solution
    with pytest.raises(AssertionError):
        exec(solution.replace(original, mistake) + "\n" + cells[key + "-check"], scope)


def test_motion_check_uses_vector_difference_and_accepts_a_different_derivation():
    cells, scope = exercise_context()
    torch = scope["torch"]
    check = cells["W49-motion-check"]

    def alternative(empty, a, b, pair):
        norm = lambda x: torch.linalg.vector_norm(x, dim=-1)
        scale = (norm(a - empty) + norm(b - empty)) / 2
        expected_state = a + b - empty
        return (
            norm(expected_state - empty) / scale,
            norm(pair - empty) / scale,
            norm(pair - expected_state) / scale,
        )

    def difference_of_lengths(*states):
        prediction, actual, _ = alternative(*states)
        return prediction, actual, (prediction - actual).abs()

    exec(check, {**scope, "pair_motion": alternative})
    with pytest.raises(AssertionError):
        exec(check, {**scope, "pair_motion": difference_of_lengths})


def test_margins_apply_to_a_different_rival_set():
    cells, scope = exercise_context()
    exec(cells["W46-margin-attempt"], scope)
    x = np.random.default_rng(42).normal(size=(2, 4, 5, 5))
    rows, cols = scope["margins"](x)
    for trial in np.ndindex(x.shape[:-2]):
        matrix = x[trial]
        for j in range(len(matrix)):
            assert rows[trial][j] == pytest.approx(matrix[j, j] - np.delete(matrix[j], j).max())
            assert cols[trial][j] == pytest.approx(matrix[j, j] - np.delete(matrix[:, j], j).max())


def test_masked_pixels_and_words_use_the_same_training_world():
    """Replay the recorded siblings. Test both the pixels and the colour versus shape trap."""
    import json

    pil_image = pytest.importorskip("PIL.Image")
    from research_track.blocks.B10 import w46_matching as match
    from research_track.vision.scenes import BG
    from research_track.vision.scenes import COLORS as INK

    cells, scope = exercise_context()
    vision = build.HERE.parents[1] / "vision"
    run = json.loads((vision / "qwen3_train.json").read_text(encoding="utf-8"))
    siblings = run["latent_readout"]["neighbors"]
    assert run["split"] == "train" and len(siblings) == 4
    paths = {
        r["red_shape"]: vision / r["image"] for r in run["answers"] if r["blue_shape"] == "square"
    }
    twins = np.stack([np.asarray(pil_image.open(paths[s])) for s in ("square", "triangle")])
    scope.update(match=match, INK=INK, BG=BG, twins=twins, pictures=lambda *args, **kwargs: None)
    for name in ("W46-pixels", "W46-mask-attempt", "W46-margin-attempt", "W47-local-attempt"):
        exec(cells[name], scope)

    red, yellow = scope["red_mask"], scope["yellow_mask"]
    assert red.sum() == yellow.sum() == 4900
    assert not (red & yellow).any()
    scores = scope["mask_scores"](twins, red, yellow, BG, scope["toy_encoder"], np.eye(2))
    rows, cols = scope["margins"](scores)
    np.testing.assert_array_equal((rows > 0).sum(axis=1), [2, 2, 2])
    np.testing.assert_allclose(cols[:, 1], [1, 0, 0.4])
    pieces = scope["patch_hits"](siblings, "red", "piece")
    captions = scope["patch_hits"](siblings, "red", "caption")
    assert pieces[:, 0, 0].all() and not pieces[:, 1, 0].any()
    assert not pieces[:, 0, 1:].any() and captions[:, 0, 1:].all()


def test_additive_control_in_all_bottleneck_coordinates():
    cells, scope = exercise_context()
    torch = scope["torch"]
    exec(cells["W49-motion-attempt"], scope)
    gen = torch.Generator().manual_seed(7)
    base, a, b = torch.randn(3, 5, 2, 7, generator=gen, dtype=torch.float64)
    prediction, actual, error = scope["pair_motion"](base, base + a, base + b, base + a + b)
    torch.testing.assert_close(error, torch.zeros_like(error), rtol=0, atol=1e-14)
    torch.testing.assert_close(prediction, actual)
    assert actual.shape == (5, 2)
