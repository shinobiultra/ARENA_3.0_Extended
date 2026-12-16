"""14.2 V-JEPA and Video World Models: the section's tests against the solutions, and wrong variants that must fail.

No model is downloaded: the tests use hand-worked worlds, stand-in encoders and tiny networks.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest
import torch as t

PART = "chapter14_jepa_world_models.exercises.part2_vjepa"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


@pytest.fixture(autouse=True)
def cpu_float32():
    previous, threads = t.get_default_dtype(), t.get_num_threads()
    t.set_default_dtype(t.float32)
    t.set_num_threads(min(threads, 4))
    yield
    t.set_default_dtype(previous)
    t.set_num_threads(threads)


def variant(sol, name, old, new):
    """The solution `name` (a function or class) with one piece of its source replaced: a deliberately wrong version."""
    source = textwrap.dedent(inspect.getsource(getattr(sol, name)))
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    namespace = dict(vars(sol))
    exec(compile(source.replace(old, new), name, "exec"), namespace)
    return namespace[name]


def fails(test, *args):
    try:
        test(*args)
    except Exception:  # a wrong variant may fail by assertion or by crashing
        return True
    return False


# (test name, solution names, a wrong variant: (solution name, old source, new source))
CASES = [
    ("test_simulate_bounces", ["simulate_bounces"], ("simulate_bounces", "vel = t.where(too_low | too_high, -vel, vel)", "vel = vel")),
    ("test_hidden_by_bar", ["hidden_by_bar"], ("hidden_by_bar", "(x - radius >= bar[0]) & (x + radius <= bar[1])", "(x >= bar[0]) & (x <= bar[1])")),
    ("test_audit_clip_splits", ["audit_clip_splits"], ("audit_clip_splits", "return t.tensor([tuple(first) in known or tuple(last) in known for first, last in", "known = {tuple(row) for row in cell(train_pos[:, 0])}\n    return t.tensor([tuple(first) in known for first, last in")),
    ("test_tubelet_embedding", ["TubeletEmbedding"], ("TubeletEmbedding", "stride=tubelet", "stride=1")),
    ("test_sample_tube_mask", ["sample_tube_mask"], ("sample_tube_mask", "< mask_ratio:", "< mask_ratio / 2:")),
    ("test_video_encoder", ["VideoEncoder"], ("VideoEncoder", "x = x[:, visible_idx]  # drop the masked tokens before any attention", "pass")),
    ("test_video_predictor", ["VideoPredictor"], ("VideoPredictor", "self.mask_token.expand(len(context), len(masked_idx), -1) + self.pos[masked_idx]", "self.mask_token.expand(len(context), len(masked_idx), -1)")),
    ("test_ema_and_l1", ["ema_update", "vjepa_l1_loss"], ("ema_update", "p_target.mul_(momentum).add_(p_online.detach(), alpha=1 - momentum)", "p_target.mul_(1 - momentum).add_(p_online.detach(), alpha=momentum)")),
    ("test_ema_and_l1", ["ema_update", "vjepa_l1_loss"], ("vjepa_l1_loss", "target.detach()", "target")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "self.context_encoder(videos, visible_idx)", "self.context_encoder(videos)[:, visible_idx]")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "ema_update(self.target_encoder, self.context_encoder, self.momentum)", "pass")),
    ("test_pixel_mae", ["PixelMAE"], ("PixelMAE", "target = (target - target.mean(-1, keepdim=True)) / (target.var(-1, keepdim=True) + 1e-6).sqrt()", "pass")),
    ("test_state_probes", ["state_probes"], ("state_probes", "features[test_rows], best), labels[test_rows])", "features[both], best), labels[both])")),
    ("test_state_probes", ["state_probes"], ("state_probes", '("occluded position", pos, hidden)', '("occluded position", pos, t.ones(n, dtype=t.bool))')),
    ("test_persistence_videos", ["persistence_videos"], ("persistence_videos", "videos[:, context_frames - 1 : context_frames]", "videos[:, 0:1]")),
    ("test_future_retrieval", ["future_retrieval"], ("future_retrieval", "queries.flatten(1).double() - mean", "queries.flatten(1).double()")),
    ("test_future_retrieval", ["future_retrieval"], ("future_retrieval", "/ tied", "")),
    ("test_extract_video_features", ["extract_video_features"], ("extract_video_features", "encode((batch - mean_t) / std_t)", "encode(batch)")),
    ("test_bbox_and_cosine", ["bbox_to_tokens", "paired_cosine"], ("bbox_to_tokens", "r * width + c", "c * width + r")),
    ("test_permanence_test", ["permanence_test"], ("permanence_test", "paired_cosine(occluded[:, control_idx], absent[:, control_idx])", "paired_cosine(visible[:, control_idx], absent[:, control_idx])")),
]


@pytest.mark.parametrize("test_name,names,wrong", CASES, ids=[f"{c[0]}:{c[2][0]}:{i}" for i, c in enumerate(CASES)])
def test_solution_passes_and_wrong_variant_fails(sol, tests_mod, test_name, names, wrong):
    test = getattr(tests_mod, test_name)
    good = [getattr(sol, n) for n in names]
    test(*good)  # the real solution passes
    bad_name, old, new = wrong
    bad = variant(sol, bad_name, old, new)
    args = [bad if n == bad_name else getattr(sol, n) for n in names]
    assert fails(test, *args), f"{test_name} accepted a wrong {bad_name} (replacing {old!r})"


def test_every_section_test_has_a_wrong_variant(tests_mod):
    covered = {c[0] for c in CASES}
    all_tests = {n for n in dir(tests_mod) if n.startswith("test_") and callable(getattr(tests_mod, n))}
    assert all_tests == covered, f"tests without a wrong variant: {sorted(all_tests - covered)}"
