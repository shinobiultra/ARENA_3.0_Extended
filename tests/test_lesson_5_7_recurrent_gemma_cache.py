"""5.7's two memories must reproduce an independent, uncached forward pass."""

from importlib import import_module
from pathlib import Path

import pytest
import torch as t


@pytest.mark.parametrize("use_lesson_block", [False, True])
def test_restore_prefix_after_an_unrelated_read(monkeypatch, use_lesson_block):
    exercises = Path(__file__).resolve().parents[1] / "chapter5_modern_architectures" / "exercises"
    monkeypatch.syspath_prepend(str(exercises))
    utils = import_module("part7_griffin_xlstm_hyena.utils")
    model = import_module("part7_griffin_xlstm_hyena.tests").tiny_griffin()
    ids = t.tensor([[2, 11, 12, 13, 14, 21, 22], [2, 15, 16, 17, 18, 21, 22]])
    expected = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1]

    if use_lesson_block:
        solutions = import_module("part7_griffin_xlstm_hyena.solutions")
        utils.install_blocks(model, solutions.GriffinBlock)
    memory = utils.read(model, ids[:, :-2])
    assert set(memory.attention) == {2, 5}
    for keys, values in memory.attention.values():
        assert keys.shape[2] == values.shape[2] == memory.length == 5

    utils.read(model, [[2, 31, 32, 33]])
    actual, _ = utils.next_logits(model, memory, [21, 22])
    t.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-4)
