"""14.4 The JEPA Family: the section's tests against the solutions, and wrong variants that must fail.

No model is downloaded: every test uses hand-worked numbers, stand-in encoders and tiny networks.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import numpy as np
import pytest
import torch as t

PART = "chapter14_jepa_world_models.exercises.part4_jepa_family"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


@pytest.fixture(scope="module")
def utils_mod():
    return importlib.import_module(PART + ".utils")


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


# test name, the solution it checks, and wrong variants: (old source, new source)
CASES = [
    (
        "test_latent_map",
        "latent_map",
        [
            ("centred = features - features.mean(axis=0)", "centred = features"),
            ("centred @ directions[:2].T", "centred @ directions[-2:].T"),
            ("singular[:2] ** 2 / (singular**2).sum()", "singular[:2] / singular.sum()"),
        ],
    ),
    (
        "test_jepa_core",
        "JEPACore",
        [
            ('if self.teacher_kind == "ema":', 'if self.teacher_kind in ("ema", "frozen"):'),
            ("(1 - F.cosine_similarity(prediction, target, dim=-1)).mean()", "(-F.cosine_similarity(prediction, target, dim=-1)).mean()"),
            ("self.teacher = encoder", "self.teacher = copy.deepcopy(encoder)"),
            ("for p in self.teacher.parameters():\n                p.requires_grad_(False)", "pass"),
            ('return ((prediction - target) ** 2).mean()', "return (prediction - target).abs().mean()"),
        ],
    ),
    ("test_random_patch_masks", "random_patch_masks", [("t.rand(batch, n_patches, generator=generator, device=device_)", "t.rand(1, n_patches, generator=generator, device=device_).expand(batch, -1)")]),
    ("test_time_views", "time_views", [("t.arange(160, device=freq1.device) / 160", "t.arange(160, device=freq1.device)")]),
    (
        "test_masked_step",
        "masked_step",
        [
            ('if teacher_sees == "visible":', "if True:"),
            ("target = F.layer_norm(target, target.shape[-1:])", "pass"),
            ("gather(core.target(teacher_input), hidden)", "gather(core.target(teacher_input), visible)"),
            ("core.encoder(gather(patches, visible), visible)", "core.encoder(patches, visible)"),
            ("core.predictor(context, visible, hidden)", "core.predictor(context.detach(), visible, hidden)"),
            ("core.target(gather(patches, hidden), hidden)", "core.target(gather(patches, hidden))"),
            ("core.target(gather(patches, hidden), hidden)", "core.target(patches, hidden)"),
        ],
    ),
    ("test_log_mel_patches", "log_mel_patches", [("t.log(bank @ spectrum + 1e-3)", "(bank @ spectrum)"), ("/ (mel.std((1, 2), keepdim=True) + 1e-5)", ""), ("permute(0, 1, 3, 2, 4)", "permute(0, 3, 1, 2, 4)")]),
    ("test_motion_content_views", "motion_content_views", [("utils.render_digits(digits, start + velocity)", "utils.render_digits(digits, start)")]),
    ("test_ablate_motion", "ablate_motion", [("frames[:, :1]", "frames[:, 1:]")]),
    ("test_warp", "warp", [("flow[:, 0] * 2 / w, flow[:, 1] * 2 / h", "flow[:, 1] * 2 / w, flow[:, 0] * 2 / h"), ("flow[:, 0] * 2 / w", "flow[:, 0] * 2 / h"), ("base + shift", "base + shift.detach()"), ("base + shift", "base + shift.mean((1, 2), keepdim=True)"), ("flow[:, 1] * 2 / h", "flow[:, 1].detach() * 2 / h")]),
    ("test_two_digit_clip", "two_digit_clip", [("+ motion_content_views(digits_b, start_b, velocity_b)).clamp(0, 1)", "+ motion_content_views(digits_b, start_b, velocity_a)).clamp(0, 1)"), (".clamp(0, 1)", "")]),
    ("test_one_frame_guess", "one_frame_guess", [("t.where(moment > 0, 1, -1)", "t.where(moment > 0, -1, 1)"), ("(frame[:, 0] * x * y)", "(frame[:, 0] * x)"), ("x = t.arange(64, device=frame.device, dtype=frame.dtype) - 31.5", "x = t.arange(64, device=frame.device, dtype=frame.dtype)")]),
    ("test_vicreg_loss", "vicreg_loss", [("25 * (variance(z1) + variance(z2))", "0 * (variance(z1) + variance(z2))"), ("+ covariance(z1) + covariance(z2)", "")]),
    ("test_visual_language_views", "visual_language_views", [("captions[index, choice]", "captions[index.roll(1), choice]"), ("tokens[index], captions", "tokens[index.roll(1)], captions")]),
    ("test_infonce_loss", "infonce_loss", [("(F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2", "F.cross_entropy(logits, labels)"), ("F.normalize(target, dim=-1).T", "F.normalize(target.detach(), dim=-1).T")]),
    ("test_retrieval_accuracy", "retrieval_accuracy", [("F.normalize(predicted, dim=-1) @ F.normalize(candidates, dim=-1).T", "predicted @ candidates.T")]),
    ("test_text_views", "text_views", [("pred_token * k_pred", "pred_token")]),
    ("test_last_token_embedding", "last_token_embedding", [("attention_mask.sum(dim=1) - 1", "attention_mask.sum(dim=1) // 2")]),
    ("test_llm_jepa_loss", "llm_jepa_loss", [("(1 - F.cosine_similarity(text_embedding, code_embedding, dim=-1))", "(F.cosine_similarity(text_embedding, code_embedding, dim=-1))"), ("F.cosine_similarity(text_embedding, code_embedding, dim=-1)).mean()", "F.cosine_similarity(text_embedding, code_embedding.detach(), dim=-1)).mean()"), ("return lm_loss + weight", "return lm_loss.detach() + weight")]),
    (
        "test_paired_difference",
        "paired_difference",
        [
            ("difference = errors_a - errors_b", "difference = errors_b - errors_a"),
            ("difference[rng.integers(0, len(difference), len(difference))].mean()", "(errors_a[rng.integers(0, len(difference), len(difference))] - errors_b[rng.integers(0, len(difference), len(difference))]).mean()"),
            ("[2.5, 97.5]", "[16, 84]"),
        ],
    ),
]
FLAT = [(name, solution, old, new) for name, solution, wrongs in CASES for old, new in wrongs]


def call(test, fn, sol, utils_mod):
    """Run a section test with the extra arguments some of them take."""
    if test.__name__ == "test_log_mel_patches":
        return test(fn, sol.utils.mel_filterbank())
    if test.__name__ == "test_motion_content_views":
        return test(fn, sol.utils.render_digits)
    if test.__name__ == "test_two_digit_clip":
        return test(fn, sol.motion_content_views)
    return test(fn)


@pytest.mark.parametrize("case", [c[0] for c in CASES])
def test_solution_passes(sol, tests_mod, utils_mod, case):
    solution = next(s for name, s, _ in CASES if name == case)
    call(getattr(tests_mod, case), getattr(sol, solution), sol, utils_mod)


@pytest.mark.parametrize("name,solution,old,new", FLAT, ids=[f"{n}:{i}" for i, (n, _, _, _) in enumerate(FLAT)])
def test_wrong_variant_fails(sol, tests_mod, utils_mod, name, solution, old, new):
    wrong = variant(sol, solution, old, new)
    try:
        call(getattr(tests_mod, name), wrong, sol, utils_mod)
    except Exception:
        return
    raise AssertionError(f"{name} accepted a wrong {solution} (replacing {old!r})")


def test_every_section_test_has_a_wrong_variant(tests_mod):
    covered = {c[0] for c in CASES}
    all_tests = {n for n in dir(tests_mod) if n.startswith("test_") and callable(getattr(tests_mod, n))}
    assert all_tests == covered, f"tests without a wrong variant: {sorted(all_tests - covered)}"


def test_two_digit_clip_accepts_a_maximum(sol, tests_mod):
    """Combining the two digits with `torch.maximum` is as good as a clamped sum."""
    tests_mod.test_two_digit_clip(lambda a, b, sa, sb, va, vb: t.maximum(sol.motion_content_views(a, sa, va), sol.motion_content_views(b, sb, vb)), sol.motion_content_views)


def test_one_frame_guess_accepts_comparing_heights(tests_mod):
    """The lesson's own explanation: which half has its ink higher."""

    def heights(frame):
        rows = t.arange(64.0)[:, None]
        height = lambda half: (half * rows).sum((1, 2, 3)) / half.sum((1, 2, 3)).clamp(min=1e-9)
        return t.where(height(frame[..., :32]) < height(frame[..., 32:]), 1, -1)

    tests_mod.test_one_frame_guess(heights)


def test_given_probe_penalises_ridge_times_n(utils_mod):
    """One feature x = (-1, 1) repeated, target 3x: the ridge solution is 3 / (1 + ridge), whatever n is."""
    for n in [2, 40]:
        inputs = np.tile([[-1.0], [1.0]], (n // 2, 1))
        weights = utils_mod.fit_affine(inputs, 3 * inputs, ridge=0.5)
        np.testing.assert_allclose(weights[:, 0], [2.0, 0.0], atol=1e-9)


def test_imported_effective_rank_uses_variances(sol):
    """Spreads 2 and 1 along two directions: shares 0.8 and 0.2, not 2/3 and 1/3."""
    features = t.tensor([[2.0, 1.0], [-2.0, 1.0], [2.0, -1.0], [-2.0, -1.0]])
    expected = float(np.exp(-(0.8 * np.log(0.8) + 0.2 * np.log(0.2))))
    assert abs(sol.collapse_diagnostics(features).effective_rank - expected) < 1e-6
