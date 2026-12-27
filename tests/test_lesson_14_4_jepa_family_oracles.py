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
        "test_fit_linear_map",
        "fit_linear_map",
        [
            ("ridge * len(x) * t.eye", "ridge * t.eye"),
            ("x, y = features - feature_mean, targets - target_mean", "x, y = features, targets - target_mean"),
            ("(new - feature_mean) @ weights + target_mean", "new @ weights + target_mean"),
            ("(new - feature_mean) @ weights + target_mean", "(new - feature_mean) @ weights"),
        ],
    ),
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
            ("(1 - F.cosine_similarity(prediction, target, dim=-1)).mean()", "(1 - F.cosine_similarity(prediction, target)).mean()"),
            ("self.teacher(*inputs)", "self.teacher(inputs[0])"),
            ("for p in self.teacher.parameters():\n                p.requires_grad_(False)", "pass"),
            ('return ((prediction - target) ** 2).mean()', "return (prediction - target).abs().mean()"),
        ],
    ),
    (
        "test_random_patch_masks",
        "random_patch_masks",
        [
            ("t.rand(batch, n_patches, generator=generator, device=device_)", "t.rand(1, n_patches, generator=generator, device=device_).expand(batch, -1)"),
            ("order[:, :n_visible].sort(dim=1).values", "order[:, :n_visible]"),
            ("order = t.rand(", "generator is not None and generator.manual_seed(0)\n    order = t.rand("),
            ("order[:, n_visible:].sort(dim=1).values", "order[:, : n_patches - n_visible].sort(dim=1).values"),
        ],
    ),
    (
        "test_time_views",
        "time_views",
        [
            ("t.arange(160, device=freq1.device) / 160", "t.arange(160, device=freq1.device)"),
            ("t.arange(160, device=freq1.device) / 160", "t.linspace(0, 1, 160, device=freq1.device)"),
            ("2 * math.pi * f", "math.pi * f"),
            ("t.arange(160, device=freq1.device)", "t.arange(160)"),
        ],
    ),
    (
        "test_masked_step",
        "masked_step",
        [
            ('if teacher_sees == "visible":', "if True:"),
            ("target = F.layer_norm(target, target.shape[-1:])", "pass"),
            ("gather(core.target(teacher_input), hidden)", "gather(core.target(teacher_input), visible)"),
            ("core.encoder(gather(patches, visible), visible)", "core.encoder(patches, visible)"),
            ("core.predictor(context, visible, hidden)", "core.predictor(context.detach(), visible, hidden)"),
            ("F.layer_norm(target, target.shape[-1:])", "F.layer_norm(target, target.shape[-1:]).flip(1)"),
            ("core.target(gather(patches, hidden), hidden)", "core.target(gather(patches, hidden))"),
            ("core.target(gather(patches, hidden), hidden)", "core.target(patches, hidden)"),
        ],
    ),
    ("test_log_mel_patches", "log_mel_patches", [("t.log(bank @ spectrum + 1e-3)", "(bank @ spectrum)"), ("/ (mel.std((1, 2), keepdim=True) + 1e-5)", ""), ("permute(0, 1, 3, 2, 4)", "permute(0, 3, 1, 2, 4)")]),
    ("test_pixel_reading", "pixel_reading", [("[-4.0, 4.0]", "[4.0, -4.0]"), (":, :16], clips[:, 1, 0, :, :16]", "], clips[:, 1, 0]"), ("t.roll(first, velocity, dims=1)", "t.roll(first, -velocity, dims=1)")]),
    (
        "test_crossed_errors",
        "crossed_errors",
        [("for encoder in members]", "for encoder in members[:1]]"), ('[("slow", "freq1"), ("fast", "freq2")]', '[("slow", "freq2"), ("fast", "freq1")]'), ("np.mean", "np.sum")],
    ),
    (
        "test_column_velocities",
        "column_velocities",
        [("(25, 39), (48, 64)", "(48, 64), (25, 39)"), ("t.roll(first, velocity, dims=1)", "t.roll(first, -velocity, dims=1)"), ("[(0, 16), (25, 39), (48, 64)]", "[(0, 16)] * 3"), ("t.stack(velocities, dim=1)", "velocities[0][:, None].expand(-1, 3)")],
    ),
    ("test_warp", "warp", [("base + shift", "base + shift[:1]"), ("flow[:, 0] * 2 / w, flow[:, 1] * 2 / h", "flow[:, 1] * 2 / w, flow[:, 0] * 2 / h"), ("flow[:, 0] * 2 / w", "flow[:, 0] * 2 / h"), ("base + shift", "base + shift.detach()"), ("base + shift", "base + shift.mean((1, 2), keepdim=True)"), ("flow[:, 1] * 2 / h", "flow[:, 1].detach() * 2 / h")]),
    ("test_one_frame_guess", "one_frame_guess", [("t.where(moment > 0, 1, -1)", "t.where(moment > 0, -1, 1)"), ("(frame[:, 0] * x * y)", "(frame[:, 0] * x)"), ("x = t.arange(64, device=frame.device, dtype=frame.dtype) - 31.5", "x = t.arange(64, device=frame.device, dtype=frame.dtype)")]),
    ("test_llm_jepa_loss", "llm_jepa_loss", [("(1 - F.cosine_similarity(text_embedding, code_embedding, dim=-1))", "(F.cosine_similarity(text_embedding, code_embedding, dim=-1))"), ("F.cosine_similarity(text_embedding, code_embedding, dim=-1)).mean()", "F.cosine_similarity(text_embedding, code_embedding.detach(), dim=-1)).mean()"), ("return lm_loss + weight", "return lm_loss.detach() + weight")]),
    (
        "test_paired_difference",
        "paired_difference",
        [
            ("difference = errors_a - errors_b", "difference = errors_b - errors_a"),
            ("difference[rng.integers(0, len(difference), len(difference))].mean()", "(errors_a[rng.integers(0, len(difference), len(difference))] - errors_b[rng.integers(0, len(difference), len(difference))]).mean()"),
            ("[2.5, 97.5]", "[16, 84]"),
            ("[2.5, 97.5]", "[5, 95]"),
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


def _crossed_by_loops(encoders, test_sets, error_of):
    table = {}
    for group, members in encoders.items():
        table[group] = {}
        for name, (patches, factors) in test_sets.items():
            table[group][f"{name}: slow error"] = sum(error_of(m, patches, factors["freq1"]) for m in members) / len(members)
            table[group][f"{name}: fast error"] = sum(error_of(m, patches, factors["freq2"]) for m in members) / len(members)
    return table


def _masks_by_shuffle(batch, n_patches, n_visible, generator=None):
    device = generator.device if generator is not None else "cpu"
    order = t.stack([t.randperm(n_patches, generator=generator, device=device) for _ in range(batch)])
    return t.sort(order[:, :n_visible]).values, t.sort(order[:, n_visible:]).values


def _views_by_loop(freq1, phase1, amp1, freq2, phase2, amp2):
    time = t.linspace(0, 1, 161, device=freq1.device)[:-1]
    series = [a * t.sin(2 * t.pi * f * time + p) + b * t.sin(2 * t.pi * g * time + q) for f, p, a, g, q, b in zip(freq1, phase1, amp1, freq2, phase2, amp2)]
    return t.stack(series).unflatten(1, (10, 16))


def _velocity_by_centroid(clips):
    rows = t.arange(64.0)
    mass = clips[:, :, 0, :, :16].sum(-1)
    angle = rows * 2 * t.pi / 64  # the frames wrap, so compare the centroids as angles
    centre = t.atan2((mass * angle.sin()).sum(-1), (mass * angle.cos()).sum(-1))
    step = t.remainder(centre[:, 1] - centre[:, 0] + t.pi, 2 * t.pi) - t.pi
    return t.where(step > 0, 4.0, -4.0)


def _linear_map_by_lstsq(features, targets, ridge):
    n, d = features.shape
    design = t.cat([features, t.ones(n, 1, dtype=features.dtype)], 1)
    penalty = t.cat([(ridge * n) ** 0.5 * t.eye(d, dtype=features.dtype), t.zeros(d, 1, dtype=features.dtype)], 1)
    weights = t.linalg.lstsq(t.cat([design, penalty]), t.cat([targets, t.zeros(d, targets.shape[1], dtype=features.dtype)])).solution
    return lambda new: new @ weights[:d] + weights[d]


def _paired_by_index_matrix(errors_a, errors_b, n_boot=2000):
    difference = np.asarray(errors_a) - np.asarray(errors_b)
    index = np.random.default_rng(7).integers(0, len(difference), (n_boot, len(difference)))
    low, high = np.quantile(difference[index].mean(1), [0.025, 0.975])
    return float(difference.mean()), float(low), float(high)


def _latent_map_by_eigh(features):
    centred = features - features.mean(0)
    values, vectors = np.linalg.eigh(centred.T @ centred)
    return centred @ vectors[:, [-1, -2]], values[[-1, -2]] / values.sum()


def _warp_by_hand(image, flow):
    """Bilinear sampling written out, zero outside the image."""
    n, c, h, w = image.shape
    ys, xs = t.meshgrid(t.arange(h), t.arange(w), indexing="ij")
    x, y = xs + flow[:, 0], ys + flow[:, 1]
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            xi, yi = x.floor() + dx, y.floor() + dy
            weight = (1 - (x - xi).abs()) * (1 - (y - yi).abs())
            inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            index = (yi.clamp(0, h - 1) * w + xi.clamp(0, w - 1)).long().flatten(1)[:, None].expand(-1, c, -1)
            out = out + image.flatten(2).gather(2, index).reshape(n, c, h, w) * (weight * inside)[:, None]
    return out


def _llm_by_norms(lm_loss, text_embedding, code_embedding, weight):
    unit = lambda x: x / x.norm(dim=-1, keepdim=True)
    return lm_loss + weight * (1 - (unit(text_embedding) * unit(code_embedding)).sum(-1)).mean()


@pytest.mark.parametrize(
    "test_name,other",
    [
        ("test_crossed_errors", _crossed_by_loops),
        ("test_random_patch_masks", _masks_by_shuffle),
        ("test_time_views", _views_by_loop),
        ("test_pixel_reading", _velocity_by_centroid),
        ("test_fit_linear_map", _linear_map_by_lstsq),
        ("test_paired_difference", _paired_by_index_matrix),
        ("test_latent_map", _latent_map_by_eigh),
        ("test_warp", _warp_by_hand),
        ("test_llm_jepa_loss", _llm_by_norms),
    ],
)
def test_solution_written_another_way_passes(tests_mod, test_name, other):
    getattr(tests_mod, test_name)(other)
