"""14.2 V-JEPA and Video World Models: the section's tests against the solutions, and wrong variants that must fail.

No model is downloaded: the tests use planted balls, stand-in encoders and tiny networks.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap
from pathlib import Path

import numpy as np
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


# (test name, solution names, a wrong variant: (solution name, old source, new source)). These are mistakes a learner could plausibly make.
MATCHED, SHUFFLED, TWO_SPEEDS = ["matched_paths"], ["shuffled_contrast"], ["two_speed_path"]
DETECTOR, CONTRAST, PREDICT = ["fit_ball_detector", "ball_map"], ["path_contrast"], ["predict_masked_tokens"]
CASES = [
    # the last visible place is worked out for the fast ball, or without the extra step, or on the wrong side of the bar's edge
    ("test_matched_paths", MATCHED, ("matched_paths", "radius - slow", "radius - fast")),
    ("test_matched_paths", MATCHED, ("matched_paths", "radius - slow", "radius")),
    ("test_matched_paths", MATCHED, ("matched_paths", "bar_left + radius - slow", "bar_left - radius")),
    # the balls meet one frame too late, or in frame 0
    ("test_matched_paths", MATCHED, ("matched_paths", "t.arange(frames) - last_frame", "t.arange(frames) - last_frame - 1")),
    ("test_matched_paths", MATCHED, ("matched_paths", "t.arange(frames) - last_frame", "t.arange(frames)")),
    # "no ball" tokens taken from an empty corner: the direction then contains the difference between two places
    ("test_fit_ball_detector", DETECTOR, ("fit_ball_detector", "[slow[:, s, :, j], fast[:, s, :, i]]", "[slow[:, s, :, 15], fast[:, s, :, 15]]")),
    # one clip only: whatever differs between the two clips stays in
    ("test_fit_ball_detector", DETECTOR, ("fit_ball_detector", "[slow[:, s, :, i], fast[:, s, :, j]]", "[fast[:, s, :, j]]")),
    ("test_fit_ball_detector", DETECTOR, ("fit_ball_detector", "direction / (direction @ direction)", "direction / direction.norm()")),
    ("test_fit_ball_detector", DETECTOR, ("fit_ball_detector", "(direction @ direction), no_ball", "(direction @ direction), (ball + no_ball) / 2")),
    ("test_fit_ball_detector", DETECTOR, ("fit_ball_detector", "if abs(i - j) < min_gap:", "if False:")),
    ("test_fit_ball_detector", DETECTOR, ("ball_map", "(tokens - no_ball)", "tokens")),
    # the mean over all scenes, given back for every scene (Astra, 2026-12-30)
    ("test_fit_ball_detector", DETECTOR, ("ball_map", "    return ((tokens", "    if tokens.dim() == 5:\n        tokens = tokens.mean(0, keepdim=True).expand_as(tokens)\n    return ((tokens")),
    ("test_fit_ball_detector", DETECTOR, ("fit_ball_detector", "if abs(i - j) < min_gap:", "if abs(i - j) < 2:")),
    ("test_fit_ball_detector", DETECTOR, ("fit_ball_detector", "if abs(i - j) < min_gap:", "if abs(slow_col[s] - fast_col[s]) < min_gap:")),
    # the score on the ball's own path alone, or one clip alone, or slow against fast at the same place
    ("test_path_contrast", CONTRAST, ("path_contrast", "slow_maps[:, s, i] - slow_maps[:, s, j]", "slow_maps[:, s, i]")),
    ("test_path_contrast", CONTRAST, ("path_contrast", "(slow_clip + fast_clip) / 2", "slow_clip")),
    ("test_path_contrast", CONTRAST, ("path_contrast", "(slow_clip + fast_clip) / 2", "slow_clip + fast_clip")),
    ("test_path_contrast", CONTRAST, ("path_contrast", "for s in slices", "for s in range(slow_maps.shape[1])")),
    ("test_path_contrast", CONTRAST, ("path_contrast", ".mean(0)", ".mean()")),
    ("test_path_contrast", CONTRAST, ("path_contrast", "for s in slices", "for s in slices[-1:]")),
    ("test_path_contrast", CONTRAST, ("path_contrast", "for s in slices", "for s in (5, 6, 7)")),
    ("test_path_contrast", CONTRAST, ("path_contrast", "for s in slices", "for s in (slices[0], slices[-1])")),
    # maps that are only half right, that move, or that swap the clips
    ("test_still_maps", ["still_maps"], ("still_maps", "still_fast[:, :, round(fast_col[s].item())] = 1", "pass")),
    ("test_still_maps", ["still_maps"], ("still_maps", "still_slow[:, :, round", "still_slow[:, s, round")),
    ("test_still_maps", ["still_maps"], ("still_maps", "return still_slow, still_fast", "return still_fast, still_slow")),
    # only one order; the paths shuffled along with the maps; the true order left out; one of the two clips left alone
    ("test_shuffled_contrast", SHUFFLED, ("shuffled_contrast", "itertools.permutations(slices)", "[slices[::-1]]")),
    ("test_shuffled_contrast", SHUFFLED, ("shuffled_contrast", "itertools.permutations(slices)", "list(itertools.permutations(slices))[1:]")),
    ("test_shuffled_contrast", SHUFFLED, ("shuffled_contrast", "fast_shuffled[:, list(slices)] = fast_maps[:, list(order)]", "pass")),
    ("test_shuffled_contrast", SHUFFLED, ("shuffled_contrast", "slow_maps.clone(), fast_maps.clone()", "slow_maps, fast_maps")),
    ("test_shuffled_contrast", SHUFFLED, ("shuffled_contrast", "itertools.permutations(slices)", "itertools.permutations(range(4, 8))")),
    # the encoder sees the future; no final layer norm; the untrained mask token; tokens that lose their places; the wrong outputs
    ("test_predict_masked_tokens", PREDICT, ("predict_masked_tokens", "model.encoder.embeddings(clips)[:, visible_idx]", "model.encoder(pixel_values_videos=clips).last_hidden_state[:, visible_idx]")),
    ("test_predict_masked_tokens", PREDICT, ("predict_masked_tokens", "model.encoder.layernorm(h)", "h")),
    ("test_predict_masked_tokens", PREDICT, ("predict_masked_tokens", "mask_tokens[mask_token]", "mask_tokens[1]")),
    ("test_predict_masked_tokens", PREDICT, ("predict_masked_tokens", "places(visible_idx)", "places(t.arange(len(visible_idx)))")),
    ("test_predict_masked_tokens", PREDICT, ("predict_masked_tokens", "places(t.cat([visible_idx, masked_idx]))", "places(t.arange(h.shape[1]))")),
    ("test_predict_masked_tokens", PREDICT, ("predict_masked_tokens", "h[:, len(visible_idx) :]", "h[:, : len(masked_idx)]")),
    # `inside` to either side of the middle, backwards, or added to the first frame's place; `between` per slice instead of per frame
    ("test_two_speed_path", TWO_SPEEDS, ("two_speed_path", "[-0.5, 0.5]", "[-1.0, 1.0]")),
    ("test_two_speed_path", TWO_SPEEDS, ("two_speed_path", "[-0.5, 0.5]", "[0.5, -0.5]")),
    ("test_two_speed_path", TWO_SPEEDS, ("two_speed_path", "[-0.5, 0.5]", "[0.0, 1.0]")),
    ("test_two_speed_path", TWO_SPEEDS, ("two_speed_path", ".mean(1, keepdim=True)", "[:, :1]")),
    ("test_two_speed_path", TWO_SPEEDS, ("two_speed_path", "rolling(between)", "rolling(between / 2)")),
    # the pause one frame late; the start fixed instead of frame 7; the ball catches up after a pause; it only slows down
    ("test_stumbling_path", ["stumbling_path"], ("stumbling_path", "if f in pauses", "if f - 1 in pauses")),
    ("test_stumbling_path", ["stumbling_path"], ("stumbling_path", "x - x[LAST_FRAME] + rolling(speed)[LAST_FRAME]", "x + rolling(speed)[0]")),
    ("test_stumbling_path", ["stumbling_path"], ("stumbling_path", "for f in range(15)", "* (1 + (f - 1 in pauses)) for f in range(15)")),
    ("test_stumbling_path", ["stumbling_path"], ("stumbling_path", "0.0 if f", "speed / 2 if f")),
    ("test_stumbling_path", ["stumbling_path"], ("stumbling_path", "if f in pauses", "if f in pauses and f < 7")),
    ("test_video_predictor", ["VideoPredictor"], ("VideoPredictor", "(self.mask_token + self.pos[masked_idx])", "(self.mask_token + 0 * self.pos[masked_idx])")),
    ("test_video_predictor", ["VideoPredictor"], ("VideoPredictor", "x[:, len(visible_idx) :]", "x[:, : len(visible_idx)]")),
    # a predictor that never looks at the context, skips its blocks or the last of them, or forgets where the visible tokens are
    ("test_video_predictor", ["VideoPredictor"], ("VideoPredictor", "self.inp(context)", "0 * self.inp(context)")),
    ("test_video_predictor", ["VideoPredictor"], ("VideoPredictor", "for block in self.blocks:", "for block in []:")),
    ("test_video_predictor", ["VideoPredictor"], ("VideoPredictor", "for block in self.blocks:", "for block in self.blocks[:1]:")),
    ("test_video_predictor", ["VideoPredictor"], ("VideoPredictor", "+ self.pos[visible_idx]", "")),
    # the predictions in reverse order; a mask token that isn't learned
    ("test_video_predictor", ["VideoPredictor"], ("VideoPredictor", "self.out(self.norm(x[:, len(visible_idx) :]))", "self.out(self.norm(x[:, len(visible_idx) :])).flip(1)")),
    ("test_video_predictor", ["VideoPredictor"], ("VideoPredictor", "nn.Parameter(t.zeros(d_pred))", "0.0")),
    # a fixed momentum; a "layer" target that isn't normalised
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "self.target_encoder, self.momentum)", "self.target_encoder, 0.99)")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "target = F.layer_norm(z, z.shape[-1:])", "target = z")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "self.context_encoder(videos, visible_idx)", "self.context_encoder(videos)[:, visible_idx]")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", 'if self.target_norm == "layer":', "if True:")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", 'if self.target_norm == "layer":', "if False:")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "z.std(0) + self.eps", "z.std(0) + 1e-3")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "(prediction - target).abs().mean()", "(prediction - target).pow(2).mean()")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "(prediction - target)", "(prediction - target.roll(1, 0))")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "z = self.target_encoder(videos)", "z = self.context_encoder(videos)")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "update_target_encoder(self.context_encoder, self.target_encoder, self.momentum)", "pass")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "copy.deepcopy(self.context_encoder).requires_grad_(False)", "copy.deepcopy(self.context_encoder)")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "copy.deepcopy(self.context_encoder).requires_grad_(False)", "VideoEncoder(grid, d_model, depth, heads).requires_grad_(False)")),
]


@pytest.mark.parametrize("test_name,names,wrong", CASES, ids=[f"{c[0]}:{c[2][0]}:{i}" for i, c in enumerate(CASES)])
def test_solution_passes_and_wrong_variant_fails(sol, tests_mod, test_name, names, wrong):
    test = getattr(tests_mod, test_name)
    more = [sol.rolling] if test_name in ("test_two_speed_path", "test_stumbling_path") else []
    good = [getattr(sol, n) for n in names] + more
    test(*good)  # the real solution passes
    bad_name, old, new = wrong
    bad = variant(sol, bad_name, old, new)
    args = [bad if n == bad_name else getattr(sol, n) for n in names] + more
    assert fails(test, *args), f"{test_name} accepted a wrong {bad_name} (replacing {old!r})"


def test_every_section_test_has_a_wrong_variant(tests_mod):
    covered = {c[0] for c in CASES} | {"test_experiment", "test_pause_films"}  # their wrong variants are in tests of their own
    all_tests = {n for n in dir(tests_mod) if n.startswith("test_") and callable(getattr(tests_mod, n))}
    assert all_tests == covered, f"tests without a wrong variant: {sorted(all_tests - covered)}"


def test_importing_the_lesson_leaves_the_default_dtype_alone(sol):
    # [0.7] sets float64 when it's imported; the lesson has to undo that, or every network it builds runs in float64.
    assert t.get_default_dtype() == t.float32
    assert sol.VideoPredictor((4, 2, 2), 24, 24).out.weight.dtype == t.float32


def test_bouncing_balls_keep_their_speed_and_stay_inside(sol):
    # One ball at 0.1 per frame from x = 0.8: it would be 0.08 past the right wall (1 - radius = 0.92) in frame 2, so it comes back to 0.84.
    pos = sol.utils.simulate_bounces(t.tensor([[[0.8, 0.5]]]), t.tensor([[[0.1, 0.0]]]), 4)
    assert t.allclose(pos[0, :, 0, 0], t.tensor([0.8, 0.9, 0.84, 0.74]), atol=1e-5)
    g = t.Generator().manual_seed(0)
    start, velocity = 0.08 + 0.84 * t.rand(50, 3, 2, generator=g), 0.12 * (t.rand(50, 3, 2, generator=g) - 0.5)
    pos = sol.utils.simulate_bounces(start, velocity, 40)
    assert pos.min() >= 0.08 - 1e-5 and pos.max() <= 0.92 + 1e-5
    assert (pos.diff(dim=1).abs() <= velocity[:, None].abs() + 1e-5).all(), "a ball never moves further than its speed allows"


def test_the_matched_clips_are_identical_once_the_ball_is_hidden(sol):
    # The whole lesson rests on this: from frame 7 on, the slow and the fast clip are the same pictures, in every scene.
    slow, fast = sol.matched_paths(0.015, 0.05, sol.utils.WIDE_BAR[0])
    for scene in sol.utils.random_scenes(8):
        a, b = (sol.utils.draw_clip(x, scene, 64, sol.utils.WIDE_BAR) for x in (slow, fast))
        assert t.equal(a[7:], b[7:]) and not t.equal(a[:7], b[:7])
        empty = sol.utils.draw_clip(t.full((16,), 10.0), scene, 64, sol.utils.WIDE_BAR)
        assert not t.equal(a[7], empty[7]) and t.equal(a[8:], empty[8:]), "the ball is last seen in frame 7"


def test_cheap_maps_earn_no_contrast(sol):
    """Traces that don't follow their own ball score 0 on the contrast, however bright they are."""
    slow, fast = (sol.utils.token_columns(x) for x in sol.matched_paths(0.015, 0.05, sol.utils.WIDE_BAR[0]))
    cols = t.arange(16.0)

    def trace(path):  # a ball two columns wide on `path`, as a map [1, 8, 16]
        return t.exp(-((cols - path[:, None]) ** 2) / 2)[None]

    def contrast(a, b):
        return sol.path_contrast(a, b, slow, fast, (5, 6, 7)).item()

    average, stays = (slow + fast) / 2, slow[3].expand(8)
    honest = contrast(trace(slow), trace(fast))
    assert honest > 0.7
    for name, (a, b) in {
        "one ball at the average speed": (trace(average), trace(average)),
        "stays where it was last seen": (trace(stays), trace(stays)),
        "the fast clip is brighter everywhere": (trace(stays), trace(stays) + 1),
        "bright all over": (t.ones(1, 8, 16), t.ones(1, 8, 16)),
    }.items():
        assert abs(contrast(a, b)) < 0.01, f"{name}: {contrast(a, b):.3f}"
    assert contrast(trace(fast), trace(slow)) < -0.7, "the wrong ball on each path is worse than nothing"


def test_the_time_shuffled_control_exposes_a_map_that_never_moves(sol):
    """The contrast alone can be cheated (2026-12-26 review): still maps that depend on the clip score 1. The moving part and the line search can't."""
    slow, fast = (sol.utils.token_columns(x) for x in sol.matched_paths(0.015, 0.05, sol.utils.WIDE_BAR[0]))
    slices, cols = (5, 6, 7), t.arange(16.0)
    left, right = (cols < 8.5).float().expand(1, 8, 16), (cols > 8.5).float().expand(1, 8, 16)
    for still in [(left, right), sol.still_maps(slow, fast, slices)]:
        assert sol.path_contrast(*still, slow, fast, slices).item() > 0.999
        assert sol.shuffled_contrast(*still, slow, fast, slices).item() > 0.999, "so the moving part is 0"
    moves = [t.exp(-((cols - path[:, None]) ** 2) / 2)[None] for path in (slow, fast)]
    assert (sol.path_contrast(*moves, slow, fast, slices) - sol.shuffled_contrast(*moves, slow, fast, slices)).item() > 0.2
    # A line that may start anywhere: speed 0 is the best one for a still map, wherever it's bright.
    speeds, steps = t.linspace(-0.08, 0.08, 81), 2.0 * t.arange(4) - 3
    for maps, low, high in [(right[:, 4:] * t.exp(-((cols - 11) ** 2) / 2), -1e-6, 1e-6), (moves[1][:, 4:], 0.045, 0.055)]:
        best = t.stack([sol.scan_speeds(maps, c / 2, 16 * speeds, steps) for c in range(31)]).amax(0).argmax(1)
        assert low <= speeds[best].item() <= high


def test_part_4_changes_nothing_but_the_hidden_future(sol, monkeypatch):
    """Both answer sheets of Part 4 share every pixel up to the cutoff, and no training clip shows the ball after it (2026-12-26 review)."""
    paths, bars, scenes = sol.random_clips(512, seed=1)
    left_edge = t.stack([path[8:] - bar[0] for path, bar in zip(paths, bars)]) - sol.utils.RADIUS
    assert len(paths) == 512 and left_edge.min() >= -1e-6, "from frame 8 on the whole ball has to be behind the bar"

    seen = []

    def record(encoder, clips, *args, **kwargs):
        seen.append(clips.cpu())
        return t.zeros(len(clips), clips.shape[1] // 2, 16, 16, 4)

    monkeypatch.setattr(sol, "extract_video_features", record)
    monkeypatch.setattr(sol, "vjepa2", None, raising=False)
    monkeypatch.setattr(sol, "device", t.device("cpu"))
    pick = slice(0, 4)
    for start, frames in [(16, 16), (8, 16), (16, 8), (0, 8)]:
        sol.film(paths[pick], bars[pick], scenes[pick], on_top_from=start, frames=frames)
    hidden, revealed, past, in_front = seen
    assert t.equal(hidden[:, :8], revealed[:, :8]) and t.equal(hidden[:, :8], past)
    empty = t.stack([sol.utils.draw_clip(t.full((8,), 5.0), scene, 256, bar) for scene, bar in zip(scenes[pick], bars[pick])])
    assert t.equal(hidden[:, 8:], empty), "a hidden ball must not leave a pixel"
    assert not t.equal(revealed[:, 8:], empty)
    # Quiz question 3: a ball in front of the bar is in full view in every frame of the past.
    visible = t.stack([sol.utils.draw_clip(path[:8], scene, 256, bar, show_through=1.0) for path, scene, bar in zip(paths[pick], scenes[pick], bars[pick])])
    assert t.equal(in_front, visible) and not t.equal(in_front, past)


def test_the_quiz_changes_what_it_says_it_changes(sol, monkeypatch):
    """Quiz questions 1 and 2: which tokens are hidden, which slices come back, and what the digits look like."""
    utils, scenes = sol.utils, sol.utils.random_scenes(8, seed=0)
    x = 0.2 + 0.045 * t.arange(16)
    calls = []

    def record(model, clips, masked, mask_token=0):
        calls.append((clips, masked.cpu()))
        return masked.nonzero()[:, 0].float()[None, :, None].expand(len(clips), -1, 4) + t.randn(4)  # each token knows its place

    monkeypatch.setattr(sol, "predict_masked_tokens", record)
    monkeypatch.setattr(sol, "vjepa2", None, raising=False)
    monkeypatch.setattr(sol, "device", t.device("cpu"))
    monkeypatch.setattr(sol.F, "layer_norm", lambda z, shape: z)
    time_slice = t.arange(2048) // 256
    offsets = {}
    for name, hidden in {"all": sol.FUTURE, "one": time_slice != 3}.items():
        t.manual_seed(0)
        offsets[name] = sol.predicted_tokens(x, scenes[:1], hidden=hidden)
        assert calls[-1][1].sum() == hidden.sum()
    assert offsets["one"].shape == (1, 4, 2, 16, 4) and t.equal(offsets["one"], offsets["all"]), "slices 4 to 7 must come back whatever else is hidden"

    # A digit's ink is centred on the path, in mirrored scenes too, and every scene gets the next digit.
    disc = ((t.arange(28)[:, None] - 13.5) ** 2 + (t.arange(28) - 13.5) ** 2 < 80).float()
    draw = utils.draw_digits(t.stack([disc, disc / 2]))
    for i, brightness in [(0, 1.0), (1, 0.5), (4, 1.0)]:
        clip = draw(x, scenes[i], 256, None, 0.0)
        assert clip.shape == (16, 3, 256, 256)
        ink = (clip[:, 0] - scenes[i].background).clamp(min=0)
        centre = (ink.sum(1) * ((t.arange(256) + 0.5) / 256)).sum(1) / ink.sum((1, 2))
        assert t.allclose(centre, 1 - x if scenes[i].mirrored else x, atol=2e-3)
        assert abs(ink.max().item() / (1 - scenes[i].background) - brightness) < 0.02


def test_train_predictor_learns_from_the_right_past(sol):
    """The training loop is given to the learner, so it is checked here and not in the notebook."""
    train_predictor = sol.train_predictor
    # A small world with a known answer: 16 clips, 2 + 2 slices, 1 row, 4 columns, tokens of width 24.
    g = t.Generator().manual_seed(0)
    past = t.randn(16, 2, 1, 4, 24, generator=g)
    turn = t.linalg.qr(t.randn(24, 24, generator=g)).Q
    future = past.roll(1, dims=3).flip(1) @ turn  # every token moves one column on, the two slices change places, and the features are rotated
    kwargs = dict(steps=150, batch_size=16, lr=5e-3, d_pred=48)
    idx = t.arange(16).chunk(2)

    def error(predictor: t.nn.Module, inputs: Tensor, answers: Tensor) -> float:
        with t.no_grad():
            predictor = predictor.cpu()
            return (predictor(inputs.flatten(1, 3), *idx) - answers.flatten(1, 3)).abs().mean().item()

    predictor = train_predictor(past, future, seed=0, **kwargs)
    assert isinstance(predictor, t.nn.Module), "return the trained predictor"
    assert not predictor.training, "return the predictor in evaluation mode (`.eval()`)"
    lazy = future.abs().mean().item()  # the error of always answering 0
    fitted, shuffled = error(predictor, past, future), error(predictor, past.roll(1, dims=0), future)
    assert fitted < 0.75 * lazy, (
        f"after 150 steps the error on the training clips should be far below {lazy:.2f}, the error of a predictor that always says 0; yours is {fitted:.2f}. "
        "Are past and future matched clip by clip, and are the hidden tokens numbered after the visible ones?"
    )
    assert shuffled > 1.2 * fitted, "given the past of another clip, the predictor should be wrong: its answer has to depend on the past"
    # With a new wrong past at every step, the past says nothing about the future: the answers are worse, and swapping the pasts changes them far less.
    lost = train_predictor(past, future, seed=0, wrong_pasts="redrawn", **kwargs)
    assert error(lost, past, future) > 0.9 * lazy
    assert abs(error(lost, past.roll(1, dims=0), future) - error(lost, past, future)) < 0.25 * (shuffled - fitted)

    # One wrong partner for the whole training can be learned by heart: the answers fit the partner's past, not the clip's own.
    partner = t.randperm(16, generator=t.Generator().manual_seed(2000))
    fixed = train_predictor(past, future, seed=0, wrong_pasts="fixed", **(kwargs | {"steps": 600}))
    assert error(fixed, past[partner], future) < 0.75 * error(fixed, past, future)

    first = [p.detach().cpu().clone() for p in train_predictor(past, future, seed=0, **(kwargs | {"steps": 3})).parameters()]
    again = [p.detach().cpu() for p in train_predictor(past, future, seed=0, **(kwargs | {"steps": 3})).parameters()]
    other = [p.detach().cpu() for p in train_predictor(past, future, seed=1, **(kwargs | {"steps": 3})).parameters()]
    assert all(t.allclose(a, b, atol=1e-5) for a, b in zip(first, again)), "two calls with the same seed must give the same predictor: set the seed before you create the network, and draw the batches after that"
    assert not all(t.allclose(a, b, atol=1e-5) for a, b in zip(first, other)), "`seed` has no effect"
    half = train_predictor(past.half(), future.half(), seed=0, **(kwargs | {"steps": 2}))
    assert all(p.dtype == t.float32 for p in half.parameters()), "the predictor should stay in float32 when the tokens are in float16"

    # The loss is the mean ABSOLUTE difference. If a token's future is +1 in a fifth of the clips and 0 in the rest, for no visible reason, the best guess is 0 (the median), not 0.2 (the mean).
    coin = (t.arange(320) % 5 == 0).float()[:, None, None, None, None].expand(320, 1, 1, 2, 24)
    guess = train_predictor(t.zeros(320, 1, 1, 2, 24), coin.clone(), seed=0, steps=200, batch_size=64, lr=3e-3, d_pred=24).cpu()
    with t.no_grad():
        level = guess(t.zeros(1, 2, 24), *t.arange(4).chunk(2)).mean().item()
    assert level < 0.1, f"use the mean absolute difference as the loss: with an unpredictable future (+1 in one clip out of five) it settles near 0, and yours settles at {level:.2f}, as the squared error would"


def test_tube_masks_hide_enough_and_never_everything(sol):
    for seed in range(20):
        mask = sol.sample_tube_mask((8, 8), 0.6, t.Generator().manual_seed(seed))
        assert mask.dtype == t.bool and mask.shape == (8, 8) and 0.6 <= mask.float().mean() < 1
        assert t.equal(mask, sol.sample_tube_mask((8, 8), 0.6, t.Generator().manual_seed(seed)))


def test_the_encoder_never_sees_a_hidden_tubelet(sol):
    encoder, videos, visible = sol.VideoEncoder((4, 4, 4), d_model=32, depth=2, heads=4).eval(), t.randn(2, 8, 3, 16, 16), t.tensor([0, 1, 5, 20, 33, 63])
    edited = videos.clone()
    edited[:, 0:2, :, 4:8, 8:12] += 5.0  # token 0 * 16 + 1 * 4 + 2 = 6, which is hidden
    assert encoder(videos).shape == (2, 64, 32) and encoder(videos, visible).shape == (2, 6, 32)
    assert t.allclose(encoder(edited, visible), encoder(videos, visible), atol=1e-5)
    changed = (encoder(edited, t.tensor([6])) - encoder(videos, t.tensor([6]))).abs().max()
    assert changed > 1e-3, "tokens are ordered by time, then row, then column"


def test_one_mask_token_for_all_places(sol, tests_mod):
    class PerPlace(sol.VideoPredictor):
        def __init__(self, grid, d_model=96, d_pred=64, depth=2, heads=4):
            super().__init__(grid, d_model, d_pred, depth, heads)
            self.per_place = t.nn.Parameter(t.randn(int(np.prod(grid)), d_pred))

        def forward(self, context, visible_idx, masked_idx):
            x = t.cat([self.inp(context) + self.pos[visible_idx], (self.mask_token + self.per_place[masked_idx] + self.pos[masked_idx]).expand(len(context), -1, -1)], 1)
            for block in self.blocks:
                x = block(x)
            return self.out(self.norm(x[:, len(visible_idx) :]))

    assert fails(tests_mod.test_video_predictor, PerPlace)


def test_no_single_number_can_be_trusted_alone(sol):
    """Astra's map (2026-12-27 review): bright everywhere except at the other ball. Contrast and moving part are perfect, and the brightest column gives it away."""
    slow, fast = (sol.utils.token_columns(x) for x in sol.matched_paths(0.015, 0.05, sol.utils.WIDE_BAR[0]))
    slices, g = (5, 6, 7), t.Generator().manual_seed(0)
    own = [t.nn.functional.one_hot(c.round().long(), 16).float().expand(64, -1, -1) for c in (slow, fast)]
    trick = [1 - own[1], 1 - own[0]]
    for score in (sol.path_contrast, sol.shuffled_contrast):
        assert t.allclose(score(*own, slow, fast, slices), score(*trick, slow, fast, slices), atol=1e-6)
    uneven = [m + 0.001 * t.rand(m.shape, generator=g) for m in trick]
    assert max(sol.column_error(m, c, slices).max() for m, c in zip(own, (slow, fast))) <= 0.5
    assert min(sol.column_error(m, c, slices).mean() for m, c in zip(uneven, (slow, fast))) > 3
    assert sol.column_error(t.zeros(3, 8, 16), slow, slices).isnan().all(), "a flat map has no brightest column"
    gone = t.tensor([0.0, 0, 0, 0, 0, 3.0, 5.0, 17.0])  # the ball has left the picture in slice 7, so that one doesn't count
    assert t.allclose(sol.column_error(t.eye(16)[4].expand(2, 8, 16), gone, slices), t.ones(2))


def test_a_refitted_detector_scores_one_on_its_own_scenes_whatever_the_tokens(sol):
    """The lesson derives this instead of measuring it: the contrast on the scenes a detector was fitted on is 1 for random tokens too."""
    slow, fast = (sol.utils.token_columns(x) for x in sol.matched_paths(0.015, 0.05, sol.utils.WIDE_BAR[0]))
    tokens = [t.randn(16, 8, 2, 16, 64, generator=t.Generator().manual_seed(k)) for k in range(2)]
    detector = sol.fit_ball_detector(tokens[0][:, 4:], tokens[1][:, 4:], slow[4:], fast[4:])
    assert abs(sol.path_contrast(*(sol.ball_map(x, detector) for x in tokens), slow, fast, (5, 6, 7)).mean().item() - 1) < 1e-4


def test_one_frame_is_enough_only_if_the_balls_share_a_place(sol):
    """Astra's shortcut (2026-12-27 review): with a common meeting point one frame gives everything away. On the lesson's 64 new clips it doesn't."""
    utils = sol.utils

    def miss(guess, paths):
        true = t.stack([utils.token_columns(path) for path in paths])[:, 4:]
        return (guess - true).abs()[:, 1:].where(true[:, 1:] <= 15, t.nan).nanmean(1).mean().item()

    bar, meeting = utils.WIDE_BAR, utils.WIDE_BAR[0] + utils.RADIUS - 0.015
    speeds = 0.01 + 0.05 * t.rand(2000, generator=t.Generator().manual_seed(0))
    meet = [meeting + speed * (t.arange(16) - 7) for speed in speeds]
    same = utils.single_frame_guesses(meet[:50], [bar] * 50, meet[50:], [bar] * 1950, neighbours=5)
    assert miss(same[2], meet[:50]) < 0.1

    paths, bars, _ = sol.random_clips(64, seed=777)
    assert miss(utils.first_place_and_vanishing_guesses(paths, bars), paths) < 0.5
    known, known_bars, _ = sol.random_clips(4000, seed=5)
    single = [miss(guess, paths) for guess in utils.single_frame_guesses(paths, bars, known, known_bars, neighbours=40)]
    line = t.stack([utils.token_columns(path[0] + (path[2] - path[0]) / 2 * t.arange(16)) for path in paths])[:, 4:]
    assert min(single) > 0.7 and miss(line, paths) < 1e-3 and miss(utils.last_seen_guesses(paths, bars), paths) > 3


def random_numbers_behind(paths, bars, scenes):
    """The numbers between 0 and 1 that a set of clips was made from: those of the paths and those of the scenes."""
    left = t.tensor([bar[0] for bar in bars])
    x = t.stack(paths)
    speed = (x[:, 15] - x[:, 0]) / 15
    vanishing = (left + 0.08 - x[:, 0]) / speed
    for_paths = t.cat([(left - 0.2) / 0.25, (speed - 0.01) / 0.05, (vanishing - 4) / 4])
    for_scenes = t.tensor([u for s in scenes for u in ((s.y - 0.15) / 0.7, (s.background - 0.03) / 0.17, (s.bar_gray - 0.35) / 0.25)])
    assert min(for_paths.min(), for_scenes.min()) > -1e-3 and max(for_paths.max(), for_scenes.max()) < 1.001
    return for_paths, for_scenes


def shared(a, b):
    """The share of the numbers in `a` that also occur in `b`, at any position."""
    return ((a[:, None] - b).abs().amin(1) < 1e-4).float().mean().item()


def test_paths_and_scenes_never_use_the_same_random_numbers(sol):
    """Astra (2026-12-27): `random_clips` started two generators from one seed, so bar shades and backgrounds repeated the speeds and the moments of vanishing."""
    made = {seed: random_numbers_behind(*sol.random_clips(64, seed=seed)) for seed in (777, 1, 5)}
    for for_paths, for_scenes in made.values():
        assert shared(for_paths, for_scenes) < 0.15 and shared(for_scenes, for_paths) < 0.15  # chance: about 4%
    assert shared(made[777][0], made[1][0]) < 0.15 and shared(made[777][1], made[1][1]) < 0.15

    # The same check on the old version, which it has to catch.
    rng = np.random.default_rng(777)
    bars = [(rng.uniform(0.2, 0.45), 1.0) for _ in range(64)]
    paths = [left + 0.08 + rng.uniform(0.01, 0.06) * (t.arange(16) - rng.uniform(4, 8)) for left, _ in bars]
    assert shared(*random_numbers_behind(paths, bars, sol.utils.random_scenes(64, seed=777))) > 0.95


def test_weights_clips_and_masks_have_seeds_of_their_own(sol, monkeypatch):
    """On a CPU, generators with equal seeds give equal numbers, so a mask could depend on the clips it hides."""
    seen = {"clips": set(), "masks": set(), "batches": set()}
    clips, mask, randint = sol.bouncing_clips, sol.tube_mask, t.randint
    monkeypatch.setattr(sol, "device", t.device("cpu"))
    monkeypatch.setattr(sol, "test_clips", clips(8, t.Generator().manual_seed(1)), raising=False)
    monkeypatch.setattr(sol, "test_mask", mask(t.Generator().manual_seed(2)), raising=False)
    monkeypatch.setattr(sol, "bouncing_clips", lambda n, g: (seen["clips"].add(g.initial_seed()), clips(4, g))[1])
    monkeypatch.setattr(sol, "tube_mask", lambda g: (seen["masks"].add(g.initial_seed()), mask(g))[1])
    for seed in range(3):
        sol.train_and_watch("batch", seed, steps=2)
        assert t.initial_seed() == seed
    assert len(seen["clips"] | seen["masks"] | {0, 1, 2}) == 9

    def record(*args, **kwargs):
        seen["batches"].add(kwargs["generator"].initial_seed())
        return randint(*args, **kwargs)

    monkeypatch.setattr(t, "randint", record)
    past = t.randn(8, 2, 1, 4, 24)
    for seed in range(3):
        sol.train_predictor(past, past, steps=2, batch_size=4, seed=seed, d_pred=48, wrong_pasts="redrawn")
    assert len(seen["batches"]) == 6 and not seen["batches"] & {0, 1, 2}
    lines = [x for x in Path(sol.__file__).read_text().splitlines() if x.strip().startswith(("test_clips = ", "test_mask = "))]
    assert len({x.split("manual_seed(")[1].split(")")[0] for x in lines}) == 2


def test_the_experiment_is_checked(sol, tests_mod):
    """`test_experiment` accepts the right wiring and none of the wrong ones, with stand-ins for the encoder and the predictors."""
    scenes, conditions = list(range(16)), {"what will be seen": None, "what is there": None, "wrong pasts, fixed": "fixed", "wrong pasts, redrawn": "redrawn"}
    pairs = {"meet in frame 7": [t.arange(16) * 0.015, t.arange(16) * 0.05], "start together": [t.arange(16) * 0.03, t.arange(16) * 0.045]}

    def film(paths, bars, scenes, on_top_from=16, frames=16):
        return t.stack([t.randn(4, 2, 16, 8, generator=t.Generator().manual_seed(int(1000 * path[-1]) + scene)) for path, scene in zip(paths, scenes)])

    class Net:
        def __init__(self, seed, wrong_pasts, ball):
            self.trained_with, self.ball = {"seed": seed, "wrong_pasts": wrong_pasts}, ball

    def predicted_maps(net, tokens):
        return 0.8 * net.ball * (tokens.mean((2, 4)) * 0.1 + 1) + 0.1 * net.trained_with["seed"] + 0.02 * len(net.trained_with["wrong_pasts"] or "")

    def run(wiring, order=(0, 1), seeds=(0, 1, 2), keep_scenes=scenes):
        trained = {name: [Net(seed, wrong, ball) for seed in seeds] for name, (wrong, ball) in wiring.items()}
        pasts = {pair: [film([paths[k]] * 16, None, keep_scenes, frames=8) for k in order] for pair, paths in pairs.items()}
        maps = {(name, pair): [t.stack([predicted_maps(net, x) for net in nets]).mean(0) for x in pasts[pair]] for name, nets in trained.items() for pair in pairs}
        return trained, pasts, maps

    def accepted(trained, pasts, maps):
        return not fails(tests_mod.test_experiment, trained, pasts, maps, predicted_maps, film, scenes, pairs)

    right = {name: (wrong, float(name != "what will be seen")) for name, wrong in conditions.items()}
    assert accepted(*run(right))
    assert not accepted(*run(right | {"wrong pasts, fixed": (None, 1.0)})), "a control without `wrong_pasts`"
    assert not accepted(*run(right | {"wrong pasts, fixed": ("redrawn", 1.0), "wrong pasts, redrawn": ("fixed", 1.0)})), "the two controls swapped"
    assert not accepted(*run(right | {"wrong pasts, fixed": ("fixed", 0.0)})), "a control trained on the wrong answer sheet"
    assert not accepted(*run(right | {"what will be seen": (None, 1.0), "what is there": (None, 0.0)})), "the two answer sheets swapped"
    assert not accepted(*run(right, order=(1, 0))), "the two balls swapped"
    assert not accepted(*run(right, seeds=(0, 0, 0))), "one seed three times"
    assert not accepted(*run(right, keep_scenes=list(range(16, 32)))), "the scenes the detector was fitted on"
    trained, pasts, maps = run(right)
    assert not accepted(trained, {}, maps), "no `test_pasts`"
    one_seed = {(name, pair): [predicted_maps(trained[name][0], x) for x in pasts[pair]] for name, pair in maps}
    assert not accepted(trained, pasts, one_seed), "one seed instead of the mean of three"


def test_the_two_fact_rule_is_right_when_the_moment_is_known(sol):
    """A ball that vanishes exactly between two frames gives this rule the exact speed. It never sees the speed itself."""
    utils = sol.utils
    bars = [(0.3, 1.0), (0.25, 1.0), (0.4, 1.0)]
    paths = [left + utils.RADIUS + speed * (t.arange(16) - vanished) for (left, _), speed, vanished in zip(bars, [0.02, 0.05, 0.06], [4.5, 7.5, 5.5])]
    want = t.stack([utils.token_columns(path) for path in paths])[:, 4:]
    assert t.allclose(utils.first_place_and_vanishing_guesses(paths, bars), want, atol=1e-3)


def test_every_hidden_ball_stays_hidden(sol):
    """On 27 Dec 2026 a ball at speed 0.05 came out on the far side of the bar in frame 14, and only the closing figure showed it."""
    utils, line = sol.utils, next(x for x in Path(sol.__file__).read_text().splitlines() if x.strip().startswith("test_pairs = "))
    slow, fast = sol.matched_paths(0.015, 0.05, utils.WIDE_BAR[0])
    space = {"t": t, "slow_path": slow, "fast_path": fast}
    exec(line.strip(), space)
    lost_early = [slow[7] + 0.0375 * (t.arange(16) - last) for last in (7, 3)]  # Part 2 and quiz question 4
    scene = utils.random_scenes(1)[0]
    empty = utils.draw_clip(slow + 9, scene, 256, bar=utils.WIDE_BAR)
    for paths in [*space["test_pairs"].values(), lost_early]:
        for path in paths:
            clip = utils.draw_clip(path, scene, 256, bar=utils.WIDE_BAR)
            assert t.equal(clip[8:], empty[8:]) and not t.equal(clip[:2], empty[:2])
        columns = t.stack([utils.token_columns(path) for path in paths])[:, 5:]
        assert (columns[0] - columns[1]).abs().min() >= 1.9, "the contrast compares two columns, so the balls must be well apart"


def test_the_linear_map_is_a_ridge_regression(sol):
    g = t.Generator().manual_seed(0)
    x, weights = t.randn(200, 3, 4, generator=g), t.randn(12, 10, generator=g)
    y = (x.flatten(1) @ weights + 2).reshape(200, 2, 5)
    predict = sol.utils.fit_linear_map(x[:150], y[:150], penalty=1e-5)
    assert t.allclose(predict(x[150:]), y[150:], atol=1e-2)


def test_the_ball_share_is_one_for_a_perfect_predictor_and_zero_for_a_lazy_one(sol):
    clips, mask = sol.bouncing_clips(256, t.Generator().manual_seed(3)), sol.tube_mask(t.Generator().manual_seed(3))
    model = sol.SmallVJEPA((8, 8, 8), d_model=24, depth=1, target_norm="batch").eval()
    z = model.target_encoder(clips)[:, mask]
    target = (z - z.mean(0)) / (z.std(0) + model.eps)

    class Says(t.nn.Module):
        def __init__(self, answer):
            super().__init__()
            self.answer = answer

        def forward(self, context, visible_idx, masked_idx):
            return self.answer

    for answer, share in [(target, 1.0), (target.median(0).values.expand_as(target), 0.0), (target / 2, 0.5)]:
        model.predictor = Says(answer)
        got, targets_vary, answers_vary = sol.ball_share(model, clips, mask)
        assert abs(got - share) < 0.03
    model.predictor = Says(t.randn(256, 1, 24).expand_as(target))  # one answer per clip, the same at every place
    assert sol.ball_share(model, clips, mask)[2] < 0.01
    model.predictor = Says(t.randn_like(target))
    assert abs(sol.ball_share(model, clips, mask)[2] - 1) < 0.05


def test_the_line_search_reads_the_speed_of_a_planted_line(sol):
    """`scan_speeds` is given to the learner: compare it with numpy's interpolation."""
    speeds, steps = t.linspace(-0.05, 0.05, 21) * 16, 2 * t.arange(4) + 1.5
    maps = t.exp(-((t.arange(16) - (5.8 + speeds[[2, 10, 16]][:, None] * steps)[..., None]) ** 2) / 2)
    maps = t.cat([maps, t.rand(2, 4, 16, generator=t.Generator().manual_seed(0))])
    out = sol.scan_speeds(maps, 5.8, speeds, steps)
    want = [[np.mean([np.interp(5.8 + v * s, np.arange(16), row) for s, row in zip(steps.tolist(), one.numpy())]) for v in speeds.tolist()] for one in maps]
    assert np.allclose(out.numpy(), want, atol=1e-5) and out[:3].argmax(1).tolist() == [2, 10, 16]


def test_the_deciding_films_differ_only_in_where_the_pauses_fall(sol):
    """In the nine films of the grid, "the motions agree" means "the ball rolls evenly". The three films with two pauses pull this apart."""
    for between in (-0.045, 0.0, 0.045):
        for inside in (-0.045, 0.0, 0.045):
            steps = sol.two_speed_path(between, inside)[:8].diff()
            assert t.allclose(steps[::2], t.tensor(inside), atol=1e-5) and t.allclose(steps[1::2], t.tensor(2 * between - inside), atol=1e-5)
    films = {pauses: ((path := sol.stumbling_path(0.045, pauses)[:8]) - path[0]) / 0.045 for pauses in [(1, 3), (2, 4), (3, 5)]}
    want = {(1, 3): [0, 1, 1, 2, 2, 3, 4, 5], (2, 4): [0, 1, 2, 2, 3, 3, 4, 5], (3, 5): [0, 1, 2, 3, 3, 4, 4, 5]}  # as printed in the lesson
    slopes = []
    for pauses, path in films.items():
        assert t.allclose(path, t.tensor(want[pauses]).float(), atol=1e-4)
        middles = path.reshape(4, 2).mean(1)
        slopes.append((middles @ t.tensor([-1.5, -0.5, 0.5, 1.5]) / 5).item())
    assert np.allclose(slopes, slopes[0], atol=1e-4), "a straight line through the four slices gives the same speed for all three"


@pytest.mark.parametrize(
    "inside,between,good",
    [
        ([(2, 4)], [(1, 3), (3, 5)], True),
        ([(4, 2)], [(5, 3), (1, 3)], True),  # any order
        ([(2, 4)], [(1, 5)], False),  # the pauses are further apart
        ([(2, 4)], [(1, 3), (3, 5), (5, 3), (3, 1)], False),  # the same films twice
        ([(2, 4)], [(1, 3)], False),  # one kind of pause is longer ago than the other
        ([(0, 6)], [(1, 5)], False),  # the film also begins and ends in another way
        ([(1, 3)], [(2, 4)], False),  # the two kinds swapped
        ([(2, 2)], [(3, 3)], False),
        ([(2, 8)], [(3, 7)], False),  # the model never sees these steps
        ([], [], False),
    ],
)
def test_the_choice_of_pauses_is_checked(tests_mod, inside, between, good):
    assert fails(tests_mod.test_pause_films, inside, between) != good


def test_a_bare_pair_of_pauses_gets_a_clear_message(tests_mod):
    with pytest.raises(AssertionError, match="is a list of films"):
        tests_mod.test_pause_films([2, 4], [(1, 3), (3, 5)])


def test_rolling_exists_without_running_the_notebook(sol):
    """`two_speed_path` and `stumbling_path` need it when the solutions are imported (2026-12-30 review)."""
    slow, fast = sol.matched_paths(sol.SLOW, sol.FAST, sol.utils.WIDE_BAR[0])
    assert t.allclose(sol.rolling(sol.SLOW), slow, atol=1e-6) and t.allclose(sol.rolling(sol.FAST), fast, atol=1e-6)


def test_the_blinking_ball_rolls_evenly(sol):
    x = sol.rolling(0.03)
    for scene in sol.utils.random_scenes(4, seed=3):
        even, film = (draw(x, scene, 128) - scene.background for draw in (sol.utils.draw_clip, sol.utils.draw_blinking_ball))
        assert t.allclose(film[::2], even[::2], atol=1e-6) and t.allclose(film[1::2], 0.4 * even[1::2], atol=1e-6)


def test_the_short_last_step_of_the_quiz(sol):
    """Q2 of the quiz: six steps of 0.03 and a last one of 0.015, for a ball to the right and one to the left."""
    for speed in (0.03, -0.03):
        path = sol.rolling(speed)
        path[:7] -= (0.5 - 1) * speed  # as in the cell with the key runs; for 0.03 it's the +0.015 of the question
        assert t.allclose(path.diff()[:7] / speed, t.tensor([1, 1, 1, 1, 1, 1, 0.5]), atol=1e-4)


def test_the_neighbour_leaves_the_ball_alone(sol):
    x = sol.stumbling_path(0.045, ())
    for scene in sol.utils.random_scenes(16, seed=3):
        even, film = sol.utils.draw_clip(x, scene, 128), sol.utils.draw_hopping_neighbour(x, scene, 128)
        ball = (even - scene.background).abs().amax(1, keepdim=True) > 1e-4
        assert ((film - even).abs() * ball).max() < 1e-5 and 0 <= film.min() and film.max() <= 1 + 1e-5
        rest = (film - even).flatten(1)
        assert rest[0].abs().sum() > 0 and t.allclose(rest[0], rest[2], atol=1e-5) and not t.allclose(rest[0], rest[1], atol=0.1)


def test_other_correct_solutions_pass(sol, tests_mod):
    """Correct answers written another way than ours (the experiments and the no-code exercise have no test)."""
    utils, Block = sol.utils, sol.utils.Block

    def matched_paths(slow, fast, bar_left, radius=utils.RADIUS, last_frame=7, frames=16):
        x = bar_left - (slow - radius)
        return tuple(t.tensor([x + v * (f - last_frame) for f in range(frames)]) for v in (slow, fast))

    def fit_ball_detector(slow, fast, slow_col, fast_col, min_gap=2):
        i, j = slow_col.round().long(), fast_col.round().long()
        keep = ((i - j).abs() >= min_gap).nonzero()[:, 0]
        i, j, slow, fast = i[keep], j[keep], slow[:, keep], fast[:, keep]
        k = t.arange(len(keep))
        pick = lambda x, c: x.transpose(2, 3)[:, k, c].reshape(-1, x.shape[-1])  # noqa: E731
        ball, no_ball = t.cat([pick(slow, i), pick(fast, j)]).mean(0), t.cat([pick(slow, j), pick(fast, i)]).mean(0)
        return (ball - no_ball) / (ball - no_ball).pow(2).sum(), no_ball

    def ball_map(tokens, detector):
        return (tokens.mean(-3 + 0) @ detector[0]) - detector[1] @ detector[0]

    def path_contrast(slow_maps, fast_maps, slow_col, fast_col, slices):
        s = list(slices)
        gap = (slow_maps - fast_maps)[:, s]
        i, j = slow_col.round().long()[s], fast_col.round().long()[s]
        k = t.arange(len(s))
        return (gap[:, k, i] - gap[:, k, j]).mean(1) / 2

    def still_maps(slow_col, fast_col, slices):  # everything on the ball's own side is bright
        middle = (slow_col[list(slices)].max() + fast_col[list(slices)].min()) / 2 if slow_col[slices[0]] < fast_col[slices[0]] else (slow_col[list(slices)].min() + fast_col[list(slices)].max()) / 2
        left, right = (t.arange(16) < middle).float().expand(1, 8, 16), (t.arange(16) > middle).float().expand(1, 8, 16)
        return (left, right) if slow_col[slices[0]] < fast_col[slices[0]] else (right, left)

    def shuffled_contrast(slow_maps, fast_maps, slow_col, fast_col, slices):  # over all orders, every path meets every slice equally often
        flat = [x[:, list(slices)].mean(1, keepdim=True).expand(-1, x.shape[1], -1) for x in (slow_maps, fast_maps)]
        return sol.path_contrast(*flat, slow_col, fast_col, slices)

    def two_speed_path(between, inside):  # one frame at a time, from the place in frame 7
        end = sol.rolling(0.0)[7].item()
        return t.tensor([end + between * (2 * (f // 2) - 6.5) + inside * (0.5 if f % 2 else -0.5) for f in range(16)])

    def stumbling_path(speed, pauses):  # backwards from frame 7, and forwards from there
        x = sol.rolling(speed).clone()
        for f in reversed(range(7)):
            x[f] = x[f + 1] - speed * (f not in pauses)
        for f in range(7, 15):
            x[f + 1] = x[f] + speed * (f not in pauses)
        return x

    class VideoPredictor(t.nn.Module):
        def __init__(self, grid, d_model=96, d_pred=64, depth=2, heads=4):
            super().__init__()
            self.down, self.up = t.nn.Linear(d_model, d_pred), t.nn.Linear(d_pred, d_model)
            self.blank = t.nn.Parameter(0.02 * t.randn(1, 1, d_pred))
            self.register_buffer("codes", utils.sincos_3d(grid, d_pred))
            self.body = t.nn.Sequential(*[Block(d_pred, heads) for _ in range(depth)], t.nn.LayerNorm(d_pred))

        def forward(self, context, visible_idx, masked_idx):
            x = t.cat([self.down(context), self.blank.expand(len(context), len(masked_idx), -1)], 1) + self.codes[t.cat([visible_idx, masked_idx])]
            return self.up(self.body(x))[:, -len(masked_idx) :]

    tests_mod.test_matched_paths(matched_paths)
    tests_mod.test_path_contrast(path_contrast)
    tests_mod.test_still_maps(still_maps)
    tests_mod.test_shuffled_contrast(shuffled_contrast)
    tests_mod.test_two_speed_path(two_speed_path, sol.rolling)
    tests_mod.test_stumbling_path(stumbling_path, sol.rolling)
    tests_mod.test_two_speed_path(lambda *args: two_speed_path(*args).double(), sol.rolling)
    tests_mod.test_stumbling_path(lambda *args: sol.stumbling_path(*args).double(), sol.rolling)
    tests_mod.test_video_predictor(VideoPredictor)
    tests_mod.test_fit_ball_detector(fit_ball_detector, ball_map)
