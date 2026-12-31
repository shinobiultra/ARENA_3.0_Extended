"""5.8 `patch_across_steps`: the lesson test accepts the solution and rejects deliberately wrong variants."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
EXERCISES = ROOT / "chapter5_modern_architectures" / "exercises"
for path in (ROOT, EXERCISES):
    if str(path) not in sys.path:
        sys.path.append(str(path))

from chapter5_modern_architectures.exercises.part8_diffusion_language_models import (  # noqa: E402
    solutions,
    tests,
)
from chapter5_modern_architectures.exercises.part8_diffusion_language_models.utils import (  # noqa: E402
    HandBuiltCopier,
)


def _patch(model, run_a, run_b, schedule, *, position, step, read_position=None, forwards=False, keep_hook=False,
           all_positions=False, **_):
    """A configurable re-implementation, used only to build the wrong variants."""
    with t.inference_mode():
        final_b, _, _, hidden_b = solutions.conditional_diffusion_sample(model, run_b, schedule)
    call_to_patch = step if forwards else schedule.num_steps - 1 - step
    calls = 0

    def hook(module, inputs, output):
        nonlocal calls
        if calls == call_to_patch:
            output = output.clone()
            where = slice(2, None) if all_positions else position
            output[:, where] = hidden_b[call_to_patch][:, where]
        calls += 1
        return output

    handle = model.transformer.register_forward_hook(hook)
    try:
        with t.inference_mode():
            final_a, *_ = solutions.conditional_diffusion_sample(model, run_a, schedule)
    finally:
        if not keep_hook:
            handle.remove()
    read = position if read_position is None else read_position
    return final_a[:, read].eq(final_b[:, read])


def test_solution_passes():
    tests.test_patch_across_steps(solutions.patch_across_steps)


def test_reference_reimplementation_passes():
    tests.test_patch_across_steps(_patch)


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"forwards": True}, id="counts reverse steps forwards"),
        pytest.param({"keep_hook": True}, id="leaves the hook on the model"),
        pytest.param({"all_positions": True}, id="patches every suffix position"),
    ],
)
def test_wrong_variants_fail(options):
    def wrong(*args, **kwargs):
        return _patch(*args, **kwargs, **options)

    with pytest.raises(AssertionError):
        tests.test_patch_across_steps(wrong)


def test_hand_built_copier_reveals_in_confidence_order():
    schedule = solutions.linear_mask_schedule(6, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)
    model = HandBuiltCopier(schedule.num_steps).eval()
    rows = t.tensor([[1, 2, 1, 1, 2, 2]])
    with t.inference_mode():
        final, trajectory, _, _ = solutions.conditional_diffusion_sample(model, rows, schedule)
    assert final.equal(rows)
    first_visible_row = trajectory[:, 0, 2:].ne(10).float().argmax(0)
    assert first_visible_row.tolist() == [0, 2, 4, 5]
