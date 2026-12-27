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
MATCHED, SHUFFLED = ["matched_paths"], ["shuffled_contrast"]
DETECTOR, CONTRAST, PREDICT, SCAN = ["fit_ball_detector", "ball_map"], ["path_contrast"], ["predict_masked_tokens"], ["scan_speeds"]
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
    # the score on the ball's own path alone, or one clip alone, or slow against fast at the same place
    ("test_path_contrast", CONTRAST, ("path_contrast", "slow_maps[:, s, i] - slow_maps[:, s, j]", "slow_maps[:, s, i]")),
    ("test_path_contrast", CONTRAST, ("path_contrast", "(slow_clip + fast_clip) / 2", "slow_clip")),
    ("test_path_contrast", CONTRAST, ("path_contrast", "(slow_clip + fast_clip) / 2", "slow_clip + fast_clip")),
    ("test_path_contrast", CONTRAST, ("path_contrast", "for s in slices", "for s in range(slow_maps.shape[1])")),
    ("test_path_contrast", CONTRAST, ("path_contrast", ".mean(0)", ".mean()")),
    ("test_path_contrast", CONTRAST, ("path_contrast", "for s in slices", "for s in slices[-1:]")),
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
    ("test_scan_speeds", SCAN, ("scan_speeds", "share = cols - low", "share = 0 * cols")),
    ("test_scan_speeds", SCAN, ("scan_speeds", "start_col + speeds", "start_col - speeds")),
    ("test_scan_speeds", SCAN, ("scan_speeds", ").mean(-1)", ").amax(-1)")),
    ("test_video_encoder", ["VideoEncoder"], ("VideoEncoder", "        if visible_idx is not None:\n            x = x[:, visible_idx]\n", "")),
    ("test_video_encoder", ["VideoEncoder"], ("VideoEncoder", "x.flatten(2).transpose(1, 2) + self.pos", "x.flatten(2).transpose(1, 2)")),
    # overlapping tubelets; tokens ordered by column first; the hidden tokens dropped too late; no blocks, or one block missing
    ("test_video_encoder", ["VideoEncoder"], ("VideoEncoder", "d_model, tubelet, stride=tubelet)", "d_model, (3, 5, 5), stride=tubelet, padding=(1, 1, 1))")),
    ("test_video_encoder", ["VideoEncoder"], ("VideoEncoder", "x.flatten(2)", "x.transpose(2, 4).flatten(2)")),
    ("test_video_encoder", ["VideoEncoder"], ("VideoEncoder", "        for block in self.blocks:\n            x = block(x)\n", "")),
    ("test_video_encoder", ["VideoEncoder"], ("VideoEncoder", "for block in self.blocks:", "for block in self.blocks[:1]:")),
    ("test_video_predictor", ["VideoPredictor"], ("VideoPredictor", "(self.mask_token + self.pos[masked_idx])", "(self.mask_token + 0 * self.pos[masked_idx])")),
    ("test_video_predictor", ["VideoPredictor"], ("VideoPredictor", "x[:, len(visible_idx) :]", "x[:, : len(visible_idx)]")),
    # a predictor that never looks at the context, skips its blocks or the last of them, or forgets where the visible tokens are
    ("test_video_predictor", ["VideoPredictor"], ("VideoPredictor", "self.inp(context)", "0 * self.inp(context)")),
    ("test_video_predictor", ["VideoPredictor"], ("VideoPredictor", "for block in self.blocks:", "for block in []:")),
    ("test_video_predictor", ["VideoPredictor"], ("VideoPredictor", "for block in self.blocks:", "for block in self.blocks[:1]:")),
    ("test_video_predictor", ["VideoPredictor"], ("VideoPredictor", "+ self.pos[visible_idx]", "")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "self.context_encoder(videos, visible_idx)", "self.context_encoder(videos)[:, visible_idx]")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", 'if self.target_norm == "layer":', "if True:")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", 'if self.target_norm == "layer":', "if False:")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "z.std(0) + self.eps", "z.std(0) + 1e-3")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "(prediction - target).abs().mean()", "(prediction - target).pow(2).mean()")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "(prediction - target)", "(prediction - target.roll(1, 0))")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "z = self.target_encoder(videos)", "z = self.context_encoder(videos)")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "update_target_encoder(self.context_encoder, self.target_encoder, self.momentum)", "pass")),
    ("test_small_vjepa", ["SmallVJEPA"], ("SmallVJEPA", "copy.deepcopy(self.context_encoder).requires_grad_(False)", "copy.deepcopy(self.context_encoder)")),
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
    source = Path(sol.__file__).read_text()
    space = {"rng": np.random.default_rng(1), "utils": sol.utils, "t": t}
    for name in ("train_scenes", "train_bars", "train_paths"):  # the lesson's own lines
        exec(next(line for line in source.splitlines() if line.strip().startswith(f"{name} = ")).strip(), space)
    scenes, bars, paths = space["train_scenes"], space["train_bars"], space["train_paths"]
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
    # Quiz question 4: a ball in front of the bar is in full view in every frame of the past.
    visible = t.stack([sol.utils.draw_clip(path[:8], scene, 256, bar, show_through=1.0) for path, scene, bar in zip(paths[pick], scenes[pick], bars[pick])])
    assert t.equal(in_front, visible) and not t.equal(in_front, past)


def test_the_quiz_changes_what_it_says_it_changes(sol, monkeypatch):
    """Quiz questions 1 to 3: which tokens are hidden, which slices come back, and what the changed clips look like."""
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

    # Swapping the two frames of each slice keeps the steps between the slices and turns the steps inside them round.
    in_order = utils.draw_clip(x, scenes[0], 64)
    swapped = in_order.unflatten(0, (8, 2)).flip(1).flatten(0, 1)
    assert t.equal(swapped[::2], in_order[1::2]) and t.equal(swapped[1::2], in_order[::2])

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
    lost = train_predictor(past, future, seed=0, wrong_pasts=True, **kwargs)
    assert error(lost, past, future) > 0.9 * lazy
    assert abs(error(lost, past.roll(1, dims=0), future) - error(lost, past, future)) < 0.25 * (shuffled - fitted)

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


def test_a_learner_may_cut_tubelets_without_a_convolution(sol, tests_mod):
    """A correct VideoEncoder written another way: reshape the clip into tubelets and use a linear layer."""

    class Other(t.nn.Module):
        def __init__(self, grid, d_model=96, depth=3, heads=4, tubelet=(2, 4, 4)):
            super().__init__()
            self.tubelet, self.lin = tubelet, t.nn.Linear(3 * int(np.prod(tubelet)), d_model)
            self.register_buffer("pos", sol.utils.sincos_3d(grid, d_model))
            self.layers = t.nn.Sequential(*[sol.utils.Block(d_model, heads) for _ in range(depth)], t.nn.LayerNorm(d_model))

        def forward(self, videos, visible_idx=None):
            a, b, c = self.tubelet
            n, f, ch, h, w = videos.shape
            x = videos.reshape(n, f // a, a, ch, h // b, b, w // c, c).permute(0, 1, 4, 6, 2, 3, 5, 7).flatten(4).flatten(1, 3)
            x = self.lin(x) + self.pos
            return self.layers(x if visible_idx is None else x[:, visible_idx])

    tests_mod.test_video_encoder(Other)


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

    def scan_speeds(maps, start_col, speeds, steps):
        out = t.zeros(len(maps), len(speeds))
        for n, one in enumerate(maps):
            for v, speed in enumerate(speeds):
                out[n, v] = float(np.mean([np.interp(start_col + speed.item() * steps[k].item(), np.arange(maps.shape[-1]), one[k].numpy()) for k in range(len(steps))]))
        return out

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
    tests_mod.test_scan_speeds(scan_speeds)
    tests_mod.test_video_predictor(VideoPredictor)
    tests_mod.test_fit_ball_detector(fit_ball_detector, ball_map)
