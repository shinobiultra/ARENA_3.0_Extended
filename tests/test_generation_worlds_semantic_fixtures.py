"""CPU checks for 14.7 planning and causal token prediction."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
IRIS = ROOT / "chapter14_jepa_world_models/exercises/part7_recurrent_world_models"


def _section_module(filename: str) -> Any:
    path = IRIS / f"{filename}.py"
    spec = importlib.util.spec_from_file_location(f"iris_fixture_{filename}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reference_block(block, x, *, attention=True, mlp=True, causal=True):
    """Use Torch's causal attention as the independent oracle."""
    if attention:
        query, key, value = block.qkv(block.norm(x)).chunk(3, dim=-1)
        query, key, value = (
            projection.unflatten(-1, (block.heads, -1)).transpose(1, 2)
            for projection in (query, key, value)
        )
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=causal)
        x = x + block.proj(attended.transpose(1, 2).flatten(-2))
    if mlp:
        x = x + block.mlp(x)
    return x


@pytest.fixture
def block_case():
    solutions = _section_module("solutions")
    with t.random.fork_rng(devices=[]):
        t.manual_seed(480)
        block = solutions.CausalBlock(width=16, heads=4)
        inputs = t.randn(2, 5, 16)
    return block, inputs


def test_iris_nonzero_fixture_passes_existing_predictor():
    fixtures = _section_module("tests")
    solutions = _section_module("solutions")
    fixtures.test_iris_logits(solutions.iris_logits)


def test_iris_block_matches_causal_reference(block_case):
    block, x = block_case
    t.testing.assert_close(block(x), _reference_block(block, x))
    t.testing.assert_close(block(x)[:, :3], block(x[:, :3]))


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"attention": False, "mlp": False}, id="no_branches"),
        pytest.param({"attention": False}, id="no_attention"),
        pytest.param({"mlp": False}, id="no_mlp"),
        pytest.param({"causal": False}, id="bidirectional"),
    ],
)
def test_iris_fixture_rejects_missing_or_noncausal_computation(block_case, change):
    block, x = block_case
    expected = _reference_block(block, x)
    with pytest.raises(AssertionError):
        t.testing.assert_close(_reference_block(block, x, **change), expected)


def test_quiz_plans_start_on_distinct_open_cells(monkeypatch):
    solutions = _section_module("solutions")
    grid = solutions.PixelGrid()
    starts = solutions.QUIZ_PLANNING_STARTS
    assert len(starts) == len(set(starts)) == 12
    assert set(starts) <= set(grid.open)
    assert 31 in starts and 28 not in starts
    assert solutions.reachable_in(grid, starts, horizon=7).sum() == 8

    with pytest.raises(ValueError, match="open cell"):
        grid.trace([31, 28], t.full((2, 1), 4))

    monkeypatch.setattr(solutions, "QUIZ_PLANNING_STARTS", (31, 28))
    with pytest.raises(AssertionError, match="distinct open starts"):
        solutions.quiz_planning_success(grid, {})
