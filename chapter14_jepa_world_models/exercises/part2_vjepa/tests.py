"""Tests for [14.2] V-JEPA and Video World Models.

Every test takes the learner's own function or class. The oracles are hand-worked cases (tokens with a planted ball, a map
with one straight line on it), the rendered pictures themselves, library calls (a Conv3d, a small random V-JEPA 2 from
`transformers`) and identities, so no test needs a model download and each runs in seconds on a CPU.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch as t
import torch.nn.functional as F
from torch import Tensor, nn

from . import utils

RADIUS = utils.RADIUS


def _ok(name: str) -> None:
    print(f"All tests in `{name}` passed!")


# ---------------------------------------------------------------- Part 1: two clips that end the same


def test_matched_paths(matched_paths: Callable) -> None:
    for slow, fast, left, last in ((0.015, 0.05, 0.33, 7), (0.02, 0.04, 0.4, 5)):
        x_slow, x_fast = (t.as_tensor(x).float().cpu() for x in matched_paths(slow, fast, left, RADIUS, last, 16))
        assert x_slow.shape == x_fast.shape == (16,), f"one centre per frame: two tensors of shape [16], got {tuple(x_slow.shape)} and {tuple(x_fast.shape)}"
        assert t.allclose(x_slow.diff(), t.full((15,), slow), atol=1e-5), f"the slow ball should move {slow} to the right in every frame"
        assert t.allclose(x_fast.diff(), t.full((15,), fast), atol=1e-5), f"the fast ball should move {fast} to the right in every frame"
        assert abs(x_slow[last] - x_fast[last]) < 1e-5, f"in frame {last} both balls should be at the same place, got {x_slow[last]:.4f} and {x_fast[last]:.4f}"
        # The pictures decide the rest: nothing of either ball may show after the last frame, and something must show in it.
        scene, bar = utils.random_scenes(1)[0], (left, 2.0)
        slow_clip, fast_clip, empty = (utils.draw_clip(x, scene, 256, bar) for x in (x_slow, x_fast, t.full((16,), 10.0)))
        assert t.equal(slow_clip[last + 1 :], empty[last + 1 :]), f"some of the slow ball still shows after frame {last}: it needs to be behind the bar completely"
        assert t.equal(fast_clip[last + 1 :], empty[last + 1 :]), f"some of the fast ball still shows after frame {last}"
        assert not t.equal(slow_clip[last], empty[last]), f"neither ball shows in frame {last}: it should be the last frame in which you can see them"
        assert t.equal(slow_clip[last:], fast_clip[last:]), f"the two clips should be identical from frame {last} on"
        assert abs(x_slow[last].item() - (left + RADIUS - slow)) < 1e-4, (
            f"the slow ball is at {x_slow[last]:.4f} in frame {last}. That hides it in time, but take the place furthest to the left that does: "
            "one frame later, its left edge just touches the edge of the bar"
        )
    _ok("test_matched_paths")


def _planted(n: int = 12, d: int = 24, noise: float = 0.05, seed: int = 0, slow: tuple[float, float] = (4.0, 0.5)) -> tuple[Tensor, ...]:
    """Tokens [n, 8, 2, 16, d] with a ball planted on two paths, a different background at every place and time, and a clip-wide shift for the fast clips."""
    g = t.Generator().manual_seed(seed)
    slow_col, fast_col = slow[0] + slow[1] * t.arange(8), 0.6 + 1.6 * t.arange(8)
    background, ball, wide = 3 * t.randn(8, 2, 16, d, generator=g), t.randn(d, generator=g), 2 * t.randn(d, generator=g)
    clips = []
    for cols, shift in ((slow_col, 0.0), (fast_col, 1.0)):
        x = background + shift * wide + noise * t.randn(n, 8, 2, 16, d, generator=g)
        for s in range(8):
            x[:, s, :, round(cols[s].item())] += ball
        clips.append(x)
    return clips[0], clips[1], slow_col, fast_col, ball


def test_fit_ball_detector(fit_ball_detector: Callable, ball_map: Callable) -> None:
    slow, fast, slow_col, fast_col, ball = _planted()
    for cast in (lambda x: x, lambda x: x.double()):
        direction, no_ball = fit_ball_detector(cast(slow), cast(fast), slow_col, fast_col)
        assert direction.shape == no_ball.shape == (24,), f"a direction and a reference token of width 24, got {tuple(direction.shape)} and {tuple(no_ball.shape)}"
        assert F.cosine_similarity(direction.float(), ball, dim=0) > 0.99, (
            "the direction should be the ball and nothing else. Compare tokens at the same place and time, one clip with the ball there and one without: then the background and anything that differs between whole clips cancel"
        )
    maps = {name: ball_map(x, (direction, no_ball)) for name, x in (("slow", slow.double()), ("fast", fast.double()))}
    assert maps["slow"].shape == (12, 8, 16), f"a map has one score for every clip, time slice and column: [12, 8, 16], got {tuple(maps['slow'].shape)}"
    different = slow.double() * t.arange(1.0, 13.0)[:, None, None, None, None]  # twelve scenes that have little in common
    want = ((different - no_ball) @ direction).mean(2)
    assert t.allclose(ball_map(different, (direction, no_ball)).double(), want, atol=1e-3), "every scene gets a map of its own: average over the two rows only, and not over the scenes"
    # Where the two balls are less than two columns apart, a token of one clip can hold part of the other ball: those slices must not be used.
    gap = [abs(round(slow_col[s].item()) - round(fast_col[s].item())) for s in range(8)]
    for min_gap in (2, 3):
        spoiled_slow, spoiled_fast, near = slow.clone(), fast.clone(), [s for s in range(8) if gap[s] < min_gap]
        clean, _ = fit_ball_detector(slow, fast, slow_col, fast_col, min_gap)
        spoiled_slow[:, near], spoiled_fast[:, near] = 100.0, -100.0
        again, _ = fit_ball_detector(spoiled_slow, spoiled_fast, slow_col, fast_col, min_gap)
        assert t.allclose(again, clean, atol=1e-4), f"with min_gap={min_gap}, skip the time slices in which the two (rounded) columns are less than {min_gap} apart"
    # In slice 5 these balls are 1.9 columns apart, but in columns 7 and 9: no token holds both, so the slice counts.
    near_slow, near_fast, near_slow_col, near_fast_col, _ = _planted(slow=(4.3, 0.48))
    changed = near_slow.clone()
    changed[:, 5, :, 7] += t.arange(24.0)
    before, after = (fit_ball_detector(x, near_fast, near_slow_col, near_fast_col, 2)[0] for x in (near_slow, changed))
    assert not t.allclose(before, after, atol=1e-2), "round the columns first and compare them then: balls at 6.7 and 8.6 are in columns 7 and 9, two columns apart, so with min_gap=2 this slice has to be used"
    far = [s for s in range(8) if gap[s] >= 2]
    on = t.stack([maps[k][:, s, round(c[s].item())] for s in far for k, c in (("slow", slow_col), ("fast", fast_col))]).mean().item()
    off = t.stack([maps[k][:, s, round(c[s].item())] for s in far for k, c in (("slow", fast_col), ("fast", slow_col))]).mean().item()
    assert abs(on - 1) < 1e-3 and abs(off) < 1e-3, f"calibrate the detector: the tokens you fitted it on should score 1 on average with the ball and 0 without it, got {on:.3f} and {off:.3f}"
    assert ball_map(slow[0].double(), (direction, no_ball)).shape == (8, 16), "a single clip [time, rows, width, d] should work too: count the axes from the end"
    _ok("test_fit_ball_detector")


# ---------------------------------------------------------------- Part 2: put the picture to the test


def test_path_contrast(path_contrast: Callable) -> None:
    slow_col, fast_col = 4.0 + 0.5 * t.arange(8), 0.6 + 1.6 * t.arange(8)
    n, slices = 5, (5, 6, 7)

    def line(cols: Tensor, height: float = 1.0) -> Tensor:
        maps = t.zeros(n, 8, 16)
        for s in range(8):
            maps[:, s, round(cols[s].item())] = height
        return maps

    follows = path_contrast(line(slow_col), line(fast_col), slow_col, fast_col, slices)
    assert follows.shape == (n,), f"one number per scene: shape [{n}], got {tuple(follows.shape)}"
    assert t.allclose(follows, t.ones(n), atol=1e-6), f"when each map has a 1 on its own path and 0 elsewhere the contrast is 1, got {follows.tolist()}"
    stays = t.full((8,), 4.0 + 0.5 * 5)
    assert t.allclose(path_contrast(line(stays), line(stays), slow_col, fast_col, slices), t.zeros(n), atol=1e-6), "a trace that stays at one place, the same in both clips, has no contrast"
    assert t.allclose(path_contrast(line(fast_col), line(slow_col), slow_col, fast_col, slices), -t.ones(n), atol=1e-6), "if each map follows the *other* clip's path the contrast is -1"
    g = t.Generator().manual_seed(0)
    bias, lift = 3 * t.randn(8, 16, generator=g), 5.0
    got = path_contrast(line(slow_col) + bias, line(fast_col) + bias + lift, slow_col, fast_col, slices)
    assert t.allclose(got, t.ones(n), atol=1e-4), "columns that always score high, and a clip that scores higher everywhere, must cancel: use both clips and both columns"
    only = line(slow_col) * t.arange(n)[:, None, None]
    assert t.allclose(path_contrast(only, line(fast_col, 0.0), slow_col, fast_col, slices), t.arange(n) / 2, atol=1e-5), "average over the slices and the two clips, but keep one number per scene"
    # A trace that flickers: 0.9, 0.2 and 0.4 of a ball in slices 5, 6 and 7. The contrast is the average of the three.
    fading = t.ones(n, 8, 16) * t.tensor([0, 0, 0, 0, 0, 0.9, 0.2, 0.4])[:, None]
    assert t.allclose(path_contrast(line(slow_col) * fading, line(fast_col) * fading, slow_col, fast_col, slices), t.full((n,), 0.5), atol=1e-5), "average over ALL the slices you were given, with equal weight"
    got = path_contrast(line(slow_col) * fading, line(fast_col) * fading, slow_col, fast_col, (6, 7))
    assert t.allclose(got, t.full((n,), 0.3), atol=1e-5), "`slices` can be any time slices, not only 5 to 7"
    early = line(slow_col)
    early[:, :5] = 50.0
    assert t.allclose(path_contrast(early, line(fast_col), slow_col, fast_col, slices), t.ones(n), atol=1e-6), "use only the time slices you were given"
    _ok("test_path_contrast")


def _contrast(slow_maps: Tensor, fast_maps: Tensor, slow_col: Tensor, fast_col: Tensor, slices: tuple[int, ...]) -> Tensor:
    i, j, s = slow_col.round().long()[list(slices)], fast_col.round().long()[list(slices)], list(slices)
    return ((slow_maps[:, s, i] - slow_maps[:, s, j]) + (fast_maps[:, s, j] - fast_maps[:, s, i])).mean(1) / 2


def test_still_maps(still_maps: Callable) -> None:
    for slow_col, fast_col, slices in [
        (4.0 + 0.5 * t.arange(8), 0.6 + 1.6 * t.arange(8), (5, 6, 7)),
        (12.0 - 0.4 * t.arange(8), 1.0 + 0.9 * t.arange(8), (4, 5)),
    ]:
        maps = still_maps(slow_col, fast_col, slices)
        assert len(maps) == 2 and all(tuple(x.shape) == (1, 8, 16) for x in maps), f"return two maps of shape [1, 8, 16], got {[tuple(x.shape) for x in maps]}"
        for name, x in zip(["slow", "fast"], maps):
            assert x.min() >= 0 and x.max() <= 1, f"the scores in the {name} map must stay between 0 and 1"
            assert (x == x[:, :1]).all(), f"nothing may move: the {name} map has to look the same in every time slice"
        got = _contrast(*(x.float() for x in maps), slow_col, fast_col, slices).item()
        assert got > 0.999, f"your maps get a contrast of {got:.3f}, and there's a pair without any movement that gets 1"
    _ok("test_still_maps")


def test_shuffled_contrast(shuffled_contrast: Callable) -> None:
    slow_col, fast_col, slices, n = 4.0 + 0.5 * t.arange(8), 0.6 + 1.6 * t.arange(8), (5, 6, 7), 4
    args = (slow_col, fast_col, slices)
    g = t.Generator().manual_seed(0)
    # Maps that never change over time: the order of the slices makes no difference to them.
    still = [t.rand(n, 1, 16, generator=g).expand(n, 8, 16).clone() for _ in range(2)]
    got = shuffled_contrast(*still, *args)
    assert got.shape == (n,), f"one number per scene: shape [{n}], got {tuple(got.shape)}"
    assert t.allclose(got, _contrast(*still, *args), atol=1e-5), "for maps that don't change over time, the shuffled contrast equals the contrast"
    # Averaged over all orders, every path meets every slice equally often: the same as using each map's average over the slices.
    maps = [t.randn(n, 8, 16, generator=g) for _ in range(2)]
    before = [x.clone() for x in maps]
    average = [x[:, list(slices)].mean(1, keepdim=True).expand(n, 8, 16) for x in maps]
    assert t.allclose(shuffled_contrast(*maps, *args), _contrast(*average, *args), atol=1e-5), (
        "average the contrast over all orders of the slices in `slices` (the true order included); only the maps are shuffled, the paths keep their order"
    )
    assert all(t.equal(a, b) for a, b in zip(maps, before)), "don't change the caller's maps: copy them before you shuffle"
    two = shuffled_contrast(*maps, slow_col, fast_col, (3, 6))
    average = [x[:, [3, 6]].mean(1, keepdim=True).expand(n, 8, 16) for x in maps]
    assert t.allclose(two, _contrast(*average, slow_col, fast_col, (3, 6)), atol=1e-5), "shuffle and score only the slices you were given"
    _ok("test_shuffled_contrast")


# ---------------------------------------------------------------- Part 3: ask the predictor


def _tiny_vjepa2():
    from transformers import VJEPA2Config, VJEPA2Model

    config = VJEPA2Config(
        patch_size=16, crop_size=64, frames_per_clip=8, tubelet_size=2, hidden_size=48, num_attention_heads=2, num_hidden_layers=2, mlp_ratio=2,
        pred_hidden_size=24, pred_num_attention_heads=2, pred_num_hidden_layers=2, pred_num_mask_tokens=3, pred_zero_init_mask_tokens=False,
    )
    with t.random.fork_rng(devices=[]):
        t.manual_seed(0)
        model = VJEPA2Model(config).eval()
        with t.no_grad():  # weights large enough that every input matters
            model.predictor.embeddings.mask_tokens.normal_()
            for module in model.modules():
                if isinstance(module, (nn.Linear, nn.Conv3d)):
                    module.weight.normal_(std=2 / math.sqrt(module.weight[0].numel()))
    return model


@t.no_grad()
def test_predict_masked_tokens(predict_masked_tokens: Callable) -> None:
    g = t.Generator().manual_seed(1)
    clips, tokens = t.randn(2, 8, 3, 64, 64, generator=g), 4 * 4 * 4
    # The future is masked: the library gives the same answer if we hand it a clip that has no future.
    model = _tiny_vjepa2()
    future = t.arange(tokens) >= 32
    out = predict_masked_tokens(model, clips, future)
    assert out.shape == (2, 32, 48), f"one prediction per masked token, in the encoder's width: [2, 32, 48], got {tuple(out.shape)}"
    places = lambda idx: [idx[None].expand(2, -1)]
    context = model.encoder(pixel_values_videos=clips[:, :4]).last_hidden_state
    edited = clips.clone()
    edited[:, 4:] += 5.0
    assert t.allclose(predict_masked_tokens(model, edited, future), out, atol=1e-5), "pixels under the mask changed the prediction: drop the masked tokens before the first encoder layer"
    want = lambda m, z, vis, msk, token: _library_predictor(m, z, places(vis), places(msk), token)
    for token in (0, 1):
        got = predict_masked_tokens(model, clips, future, token)
        assert t.allclose(got, want(model, context, t.arange(32), t.arange(32, 64), token), atol=1e-4), (
            f"with mask token {token} your prediction differs from the library's. Check the encoder's final layer norm, the positions, and which outputs you keep"
        )
    # A scattered mask: every token has to keep its own position, in the encoder and in the predictor.
    scattered = t.rand(tokens, generator=g) < 0.4
    visible_idx, masked_idx = (~scattered).nonzero()[:, 0], scattered.nonzero()[:, 0]
    context = model.encoder.embeddings(clips)[:, visible_idx]
    for layer in model.encoder.layer:
        context = layer(context, places(visible_idx)[0])[0]
    context = model.encoder.layernorm(context)
    got = predict_masked_tokens(model, clips, scattered)
    assert t.allclose(got, want(model, context, visible_idx, masked_idx, 0), atol=1e-4), "for a scattered mask your prediction differs from the library's: every token needs its own position"
    _ok("test_predict_masked_tokens")


def _library_predictor(model, context: Tensor, visible: list[Tensor], masked: list[Tensor], token: int) -> Tensor:
    """The predictor of `transformers`, with the mask token put where the library looks for it (index 1)."""
    tokens = model.predictor.embeddings.mask_tokens
    before = tokens[1].clone()
    tokens[1] = tokens[token].clone()
    # The library wants all tokens and picks the visible ones itself.
    everything = t.zeros(len(context), max(int(visible[0].max()), int(masked[0].max())) + 1, context.shape[-1])
    everything[:, visible[0][0]] = context
    out = model.predictor(encoder_hidden_states=everything, context_mask=visible, target_mask=masked).last_hidden_state
    tokens[1] = before
    return out


def test_two_speed_path(two_speed_path: Callable, rolling: Callable) -> None:
    path = two_speed_path(0.04, 0.0)
    assert isinstance(path, Tensor) and path.shape == (16,), f"one place per frame: expected a tensor of shape [16], got {getattr(path, 'shape', type(path))}"
    for speed in [0.045, -0.03, 0.0]:
        assert t.allclose(two_speed_path(speed, speed).float(), rolling(speed), atol=1e-5), f"with the same speed twice the ball rolls evenly: two_speed_path({speed}, {speed}) should be rolling({speed})"
    for between, inside in [(0.045, -0.045), (0.03, 0.0), (0.0, 0.045), (-0.03, 0.06)]:
        pairs = two_speed_path(between, inside).float().reshape(8, 2)
        steps = pairs[:, 1] - pairs[:, 0]
        assert t.allclose(steps, t.full((8,), inside), atol=1e-5), f"from the first to the second frame of every slice the ball should move by inside = {inside:+.3f}, got {steps[0].item():+.3f}"
        middles = pairs.mean(1)
        gaps = middles[1:] - middles[:-1]
        assert t.allclose(gaps, t.full((7,), 2 * between), atol=1e-5), f"between = {between:+.3f} is a speed per frame, and from slice to slice it's two frames: the middles should be {2 * between:+.3f} apart, got {gaps[0].item():+.3f}"
        assert t.allclose(middles, rolling(between).reshape(8, 2).mean(1), atol=1e-5), "the middle of every slice should be where it is for `rolling(between)`, whatever `inside` is"
    _ok("test_two_speed_path")


def test_stumbling_path(stumbling_path: Callable, rolling: Callable) -> None:
    path = stumbling_path(0.03, ())
    assert isinstance(path, Tensor) and path.shape == (16,), f"one place per frame: expected a tensor of shape [16], got {getattr(path, 'shape', type(path))}"
    assert t.allclose(path.float(), rolling(0.03), atol=1e-5), "without a pause the ball rolls evenly: stumbling_path(0.03, ()) should be rolling(0.03)"
    for speed, pauses in [(0.045, (6,)), (-0.045, (0,)), (0.03, (2, 4)), (-0.03, (1, 3, 5)), (0.03, (4, 7, 9)), (0.045, (14,))]:
        path = stumbling_path(speed, pauses).float()
        steps = path[1:] - path[:-1]
        still = [f for f in range(15) if abs(steps[f].item()) < 1e-5]
        assert still == list(pauses), f"with pauses = {pauses} the ball should stay where it is from frame f to frame f + 1 for these f, but it does so for {still}. (This holds for all 15 steps, also after frame 7.)"
        moving = steps[[f for f in range(15) if f not in pauses]]
        assert t.allclose(moving, t.full_like(moving, speed), atol=1e-5), f"every other step should be {speed:+.3f}, got {[round(step, 3) for step in moving.tolist()]}: a pause isn't made up for later"
        assert abs(path[7] - rolling(speed)[7]) < 1e-5, f"in frame 7 the ball should be where all our balls are, at {rolling(speed)[7].item():.3f}, got {path[7].item():.3f}"
    _ok("test_stumbling_path")


def test_pause_films(inside_pairs: list[tuple[int, int]], between_pairs: list[tuple[int, int]]) -> None:
    for name, films, rest in [("inside_pairs", inside_pairs, 0), ("between_pairs", between_pairs, 1)]:
        assert len(films) > 0, f"`{name}` is empty: it should hold at least one film, such as [(a, b)]"
        assert all(isinstance(film, (tuple, list)) for film in films), f"`{name}` is a list of films, and every film is a pair of pauses: write [(a, b)] and not [a, b]. Got {films}"
        for film in films:
            assert len(film) == 2 and film[0] != film[1], f"every film has two different pauses, but `{name}` has {film}"
            assert all(0 <= f <= 6 for f in film), f"the model sees frames 0 to 7, so a pause begins at one of the frames 0 to 6, but `{name}` has {film}"
            assert all(f % 2 == rest for f in film), f"`{name}` has {film}, but frames 0 and 1 are a pair, frames 2 and 3 are the next one, and so on. Does the step from frame f to f + 1 stay inside a pair?"
            assert not {0, 6} & set(film), f"`{name}` has {film}: with a pause in the first or the last pair of frames, the film also begins or ends in a different way. Leave these two pairs alone"
        assert len({frozenset(film) for film in films}) == len(films), f"`{name}` has the same film twice: {films}"
    apart = sorted({abs(film[0] - film[1]) for film in [*inside_pairs, *between_pairs]})
    assert len(apart) == 1, f"in some of your films the two pauses begin {apart[0]} frames apart, and in others {apart[-1]}. Then the films differ in more than the place of the pauses. Can you keep the distance the same?"
    when = [sum(sum(film) for film in films) / (2 * len(films)) for films in (inside_pairs, between_pairs)]
    told = f"on average your pauses inside the pairs begin at frame {when[0]:.1f}, and those between the pairs at frame {when[1]:.1f}. Then one kind is longer ago than the other."
    assert abs(when[0] - when[1]) < 1e-6, told + " Can you balance that, perhaps with one more film?"
    _ok("test_pause_films")


# ---------------------------------------------------------------- Parts 4 and 5: your own V-JEPA


def test_video_predictor(VideoPredictor: type) -> None:
    pred = VideoPredictor((3, 5, 5), d_model=32, d_pred=16, depth=2, heads=4).eval()  # 75 places
    context = t.randn(3, 5, 32)
    visible, masked = t.tensor([0, 3, 9, 30, 50]), t.tensor([1, 2, 40, 41])
    out = pred(context, visible, masked)
    assert out.shape == (3, 4, 32), f"one prediction per masked token, in the encoder's width: [3, 4, 32], got {tuple(out.shape)}"
    other = pred(context, visible, masked[:2])
    assert other.shape == (3, 2, 32), "the number of outputs follows the masked indices"
    assert not t.allclose(out[:, 0], pred(context, visible, t.tensor([1, 5]))[:, 0], atol=1e-5), "the prediction for token 1 must depend on which other tokens are being predicted (the mask tokens attend to each other)"
    # A mask token carries its position: predicting token 1 alone and token 2 alone from the same context should differ.
    assert not t.allclose(pred(context, visible, t.tensor([1])), pred(context, visible, t.tensor([2])), atol=1e-5), "mask tokens must carry the position they stand for"
    assert not t.allclose(out, pred(context + t.randn(3, 5, 32), visible, masked), atol=1e-4), "the prediction has to depend on the encoder's tokens"
    order = t.tensor([4, 2, 0, 1, 3])
    assert t.allclose(out, pred(context[:, order], visible[order], masked), atol=1e-4), "a visible token is known by its place, not by its rank in the list: give it the position code of its own index"
    assert not t.allclose(out, pred(context[:, order], visible, masked), atol=1e-4), "visible tokens must carry their positions too"
    turned = t.tensor([1, 2, 3, 0])
    assert t.allclose(out[:, turned], pred(context, visible, masked[turned]), atol=1e-4), "output number k must be the prediction for `masked_idx[k]`, in whatever order the indices come"
    assert not any(75 in p.shape for p in pred.parameters()), "one learned mask token serves all hidden places, and the position codes are fixed: nothing should be learned for each place separately"
    plain = (nn.Linear, nn.LayerNorm, nn.MultiheadAttention)
    own = [p for module in pred.modules() if not isinstance(module, plain) for p in module.parameters(recurse=False)]
    assert any(p.numel() == 16 for p in own), "the mask token has to be learned: make it an `nn.Parameter` of width `d_pred`"
    # A predictor that skips its blocks, or some of them, leaves parameters without a gradient.
    out.pow(2).sum().backward()
    for name, p in pred.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, f"`{name}` gets no gradient, so it isn't used: run all blocks, one after the other"
    _ok("test_video_predictor")


def test_experiment(trained: dict, test_pasts: dict, trained_maps: dict, predicted_maps: Callable, film: Callable, scenes: list, test_pairs: dict) -> None:
    """Are the results of the experiment stored where the later cells look for them, and does every condition hold what its name says?"""
    wanted = {"what will be seen": None, "what is there": None, "wrong pasts, fixed": "fixed", "wrong pasts, redrawn": "redrawn"}
    assert set(trained) == set(wanted), f"`trained` needs the conditions {list(wanted)}, got {list(trained)}"
    for condition, wrong_pasts in wanted.items():
        got = [predictor.trained_with for predictor in trained[condition]]
        assert got == [{"seed": seed, "wrong_pasts": wrong_pasts} for seed in range(3)], f"trained[{condition!r}] should hold the predictors of seeds 0, 1 and 2, trained with wrong_pasts={wrong_pasts!r}. Yours: {got}"
    for pair, paths in test_pairs.items():
        assert pair in test_pasts and len(test_pasts[pair]) == 2, f"test_pasts[{pair!r}] should hold the tokens of both balls. The closing figure needs them"
        for path, tokens in zip(paths, test_pasts[pair]):
            want = film([path] * len(scenes), [utils.WIDE_BAR] * len(scenes), scenes, frames=8).float()
            assert tokens.shape == want.shape, f"test_pasts[{pair!r}]: one set of tokens per ball, of shape {tuple(want.shape)}, got {tuple(tokens.shape)}"
            assert (tokens.float() - want).abs().mean() < 0.1 * want.std(), f"test_pasts[{pair!r}] should be the two balls of test_pairs[{pair!r}], in that order, behind `utils.WIDE_BAR`, in the held-out scenes"
        for condition in wanted:
            assert (condition, pair) in trained_maps and len(trained_maps[condition, pair]) == 2, f"trained_maps[{condition!r}, {pair!r}] should hold two sets of maps, one per ball"
            for tokens, maps in zip(test_pasts[pair], trained_maps[condition, pair]):
                want = t.stack([predicted_maps(predictor, tokens) for predictor in trained[condition]]).mean(0)
                assert maps.shape == want.shape and t.allclose(maps, want, atol=0.02), f"trained_maps[{condition!r}, {pair!r}] should be the maps of trained[{condition!r}] for test_pasts[{pair!r}], averaged over the three seeds"
    for condition in wanted:
        brightest = max(maps.mean(0).max().item() for pair in test_pairs for maps in trained_maps[condition, pair])
        assert (brightest > 0.35) == (condition != "what will be seen"), f"were the predictors of {condition!r} trained on the right answer sheet? Only 'what will be seen' uses the one without a ball"
    _ok("test_experiment")


def test_small_vjepa(SmallVJEPA: type) -> None:
    grid = (4, 4, 4)
    model = SmallVJEPA(grid, d_model=32, depth=2, heads=4)
    videos = t.randn(4, 8, 3, 16, 16)
    mask = utils.expand_tube_mask(t.tensor([[True, True, False, False]] * 2 + [[False] * 4] * 2), 4)
    context_before = [p.detach().clone() for p in model.context_encoder.parameters()]
    target_before = [p.detach().clone() for p in model.target_encoder.parameters()]
    assert len(target_before) == len(context_before) and all(t.equal(a, b) for a, b in zip(context_before, target_before)), (
        "the target encoder has to start as an exact copy of the context encoder (`copy.deepcopy`), not as a new network with weights of its own"
    )
    loss = model.loss(videos, mask)
    assert loss.dim() == 0 and loss.item() > 0, "the loss is one positive number"
    loss.backward()
    assert all(not p.requires_grad for p in model.target_encoder.parameters()), "the target encoder is frozen to gradients"
    assert all(p.grad is None for p in model.target_encoder.parameters()), "no gradient may reach the target encoder"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.context_encoder.parameters()), "the context encoder learns"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.predictor.parameters()), "the predictor learns"
    assert all(t.equal(a, b) for a, b in zip(target_before, model.target_encoder.parameters())), "the loss itself must not move the target"
    assert all(t.equal(a, b) for a, b in zip(context_before, model.context_encoder.parameters())), "the loss itself must not step the optimiser"
    # Targets come from the whole clip: pixels under the mask change the target, but cannot change what the context encoder sees.
    model.eval()
    edited = videos.clone()
    edited[:, :, :, 0:8, 0:8] += 3.0  # the masked block (rows 0-1, columns 0-1 of the token grid)
    with t.no_grad():
        a, b = model.loss(videos, mask), model.loss(edited, mask)
    assert abs(a.item() - b.item()) > 1e-6, "the target depends on the masked pixels, so editing them must change the loss"
    # Pretend that an optimiser step moved every weight of the context encoder by 1: the target follows by a share of (1 - momentum).
    with t.no_grad():
        for p in model.context_encoder.parameters():
            p.add_(1.0)
    model.after_step()
    moved = t.cat([(b - a).flatten() for a, b in zip(target_before, model.target_encoder.parameters())])
    assert t.allclose(moved, t.full_like(moved, 0.01), atol=1e-4), f"`after_step` moves the target encoder 1% of the way (momentum 0.99) towards the context encoder; yours moved {moved.mean():.3f} of the way"
    quick = SmallVJEPA(grid, d_model=32, depth=2, heads=4, momentum=0.75)
    start = [p.detach().clone() for p in quick.target_encoder.parameters()]
    with t.no_grad():
        for p in quick.context_encoder.parameters():
            p.add_(1.0)
    quick.after_step()
    moved = t.cat([(b - a).flatten() for a, b in zip(start, quick.target_encoder.parameters())])
    assert t.allclose(moved, t.full_like(moved, 0.25), atol=1e-4), f"with momentum=0.75 the target should move 25% of the way; yours moved {moved.mean():.3f} of the way"
    # The context encoder sees only visible tokens: with a target that ignores the pixels, editing masked pixels must not change the loss.
    class FixedTarget(nn.Module):
        def __init__(self, tokens):
            super().__init__()
            self.tokens = tokens

        def forward(self, videos):
            return self.tokens.expand(len(videos), -1, -1)

    # The loss itself, worked out by hand from the model's own parts, for both kinds of target.
    visible_idx, masked_idx = (~mask).nonzero()[:, 0], mask.nonzero()[:, 0]
    for norm, eps in [("layer", 1e-3), ("batch", 1e-3), ("batch", 0.3)]:
        small = SmallVJEPA(grid, d_model=32, depth=2, heads=4, target_norm=norm, eps=eps).eval()
        with t.no_grad():
            for p in small.context_encoder.parameters():  # move the two encoders apart, so that it matters which one makes the target
                p.add_(0.05 * t.randn_like(p))
            for p in small.target_encoder.parameters():  # and give its tokens a mean and a length of their own, as after some training
                p.add_(0.3 * t.randn_like(p))
            z = small.target_encoder(videos)[:, masked_idx]
            target = (z - z.mean(-1, keepdim=True)) / (z.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt() if norm == "layer" else (z - z.mean(0)) / (z.std(0) + eps)
            biased = target if norm == "layer" else (z - z.mean(0)) / (z.std(0, unbiased=False) + eps)
            prediction = small.predictor(small.context_encoder(videos, visible_idx), visible_idx, masked_idx)
            got, wanted = small.loss(videos, mask).item(), [(prediction - x).abs().mean().item() for x in (target, biased)]
        assert min(abs(got - x) for x in wanted) < 1e-4, (
            f"with target_norm={norm!r} and eps={eps} the loss should be {wanted[0]:.4f}, got {got:.4f}: the mean absolute difference between the predictor's output and the target encoder's tokens "
            f"at the hidden places of the SAME clip, " + ("each token normalised over its features" if norm == "layer" else "each feature standardised over the clips, with `eps` added to the standard deviation")
        )

    other = SmallVJEPA(grid, d_model=32, depth=2, heads=4).eval()
    other.target_encoder = FixedTarget(t.randn(1, 64, 32))
    with t.no_grad():
        same = (other.loss(videos, mask).item(), other.loss(edited, mask).item())
    assert abs(same[0] - same[1]) < 1e-5, "the context encoder must not see masked pixels: with a fixed target, editing them cannot change the loss"
    _ok("test_small_vjepa")
