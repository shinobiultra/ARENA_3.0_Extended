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
        assert abs(x_slow[last].item() - (left + RADIUS - slow)) < 1e-4, "put the balls as far to the right as you can: one step later the left edge of the slow ball just touches the edge of the bar"
    _ok("test_matched_paths")


class _FakeVideoModel(nn.Module):
    """A stand-in for a released encoder: it returns the mean of each tubelet's raw (normalised) pixels as a one-channel token."""

    def forward(self, clips: Tensor) -> Tensor:
        b, f, c, h, w = clips.shape
        x = clips.reshape(b, f // 2, 2, c, h // 4, 4, w // 4, 4).mean(dim=(2, 3, 5, 7))
        return x.reshape(b, -1, 1)


def test_extract_video_features(extract_video_features: Callable) -> None:
    clips = t.rand(5, 4, 3, 8, 8)
    mean, std = (0.5, 0.4, 0.3), (0.2, 0.2, 0.2)
    seen: list[Tensor] = []

    def encode(clips_: Tensor) -> Tensor:
        seen.append(clips_.clone())
        return _FakeVideoModel()(clips_.float())

    out = extract_video_features(encode, clips, mean, std, (2, 2, 2), batch_size=2)
    assert out.shape == (5, 2, 2, 2, 1), f"[clips, time, height, width, width of a token] = [5, 2, 2, 2, 1], got {tuple(out.shape)}"
    assert len(seen) == 3 and [len(s) for s in seen] == [2, 2, 1], "run the encoder in batches of `batch_size`"
    normalised = (clips - t.tensor(mean).view(1, 1, 3, 1, 1)) / t.tensor(std).view(1, 1, 3, 1, 1)
    assert t.allclose(t.cat(seen).float(), normalised, atol=1e-5), "normalise the clips with the per-channel mean and std before the encoder"
    expected = _FakeVideoModel()(normalised).reshape(5, 2, 2, 2, 1)
    assert t.allclose(out, expected, atol=1e-5), "token n is tubelet (time, row, column) in that order: reshape the token axis into the grid"
    assert not out.requires_grad and out.device.type == "cpu" and out.dtype == t.float32, "return float32 features on the CPU, without gradients"
    _ok("test_extract_video_features")


def test_difference_map(difference_map: Callable) -> None:
    g = t.Generator().manual_seed(0)
    empty = t.randn(3, 8, 2, 6, 32, generator=g)
    tokens = empty.clone()
    tokens[:, 2, :, 4] = 0.0  # both rows changed by exactly their own length
    tokens[:, 5, 0, 1] *= -1.0  # one of the two rows changed by twice its length: it points the other way and is as long as before
    out = difference_map(tokens, empty)
    assert out.shape == (3, 8, 6), f"one number for every clip, time slice and column: [3, 8, 6], got {tuple(out.shape)}"
    want = t.zeros(3, 8, 6)
    want[:, 2, 4], want[:, 5, 1] = 1.0, 1.0
    assert t.allclose(out, want, atol=1e-5), "divide the length of the difference by the length of the token without the ball, then average over the two rows"
    assert difference_map(tokens[0], empty[0]).shape == (8, 6), "a single clip [time, rows, width, d] should work too: count the axes from the end"
    _ok("test_difference_map")


def _planted(n: int = 12, d: int = 24, noise: float = 0.05, seed: int = 0) -> tuple[Tensor, ...]:
    """Tokens [n, 8, 2, 16, d] with a ball planted on two paths, a different background at every place and time, and a clip-wide shift for the fast clips."""
    g = t.Generator().manual_seed(seed)
    slow_col, fast_col = 4.0 + 0.5 * t.arange(8), 0.6 + 1.6 * t.arange(8)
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
    far = [s for s in range(8) if abs(round(slow_col[s].item()) - round(fast_col[s].item())) >= 2]
    on = t.stack([maps[k][:, s, round(c[s].item())] for s in far for k, c in (("slow", slow_col), ("fast", fast_col))]).mean().item()
    off = t.stack([maps[k][:, s, round(c[s].item())] for s in far for k, c in (("slow", fast_col), ("fast", slow_col))]).mean().item()
    assert abs(on - 1) < 1e-3 and abs(off) < 1e-3, f"calibrate the detector: the tokens you fitted it on should score 1 on average with the ball and 0 without it, got {on:.3f} and {off:.3f}"
    # Where the two balls are less than two columns apart, a token of one clip can hold part of the other ball: those slices must not be used.
    spoiled_slow, spoiled_fast = slow.clone(), fast.clone()
    near = [s for s in range(8) if s not in far]
    spoiled_slow[:, near], spoiled_fast[:, near] = 100.0, -100.0
    again, _ = fit_ball_detector(spoiled_slow, spoiled_fast, slow_col, fast_col)
    assert t.allclose(again, direction.float(), atol=1e-4), "skip the time slices in which the two (rounded) columns are less than two apart"
    assert ball_map(slow[0].double(), (direction, no_ball)).shape == (8, 16), "a single clip [time, rows, width, d] should work too: count the axes from the end"
    _ok("test_fit_ball_detector")


def test_draw_trace(draw_trace: Callable) -> None:
    import matplotlib.pyplot as plt

    scores = t.arange(4 * 16.0).reshape(4, 16) / 64
    paths = {"one": 5 + 0.5 * t.arange(4), "two": 5 + 1.5 * t.arange(4), "three": t.full((4,), 5.0)}
    fig, ax = plt.subplots()
    try:
        image = draw_trace(ax, scores, paths, first_slice=4)
        fig.canvas.draw()
        assert len(ax.images) == 1, "draw the map with one call of `ax.imshow`"
        assert image is ax.images[0], "return the image that `ax.imshow` gives you"
        assert tuple(image.get_array().shape[:2]) == (4, 16), f"time runs down and columns run to the right, so the image has 4 rows and 16 columns; yours has {tuple(image.get_array().shape[:2])}"
        shown = t.as_tensor(np.asarray(image.get_array(), dtype=np.float32))
        assert t.allclose(shown if image.origin == "upper" else shown.flip(0), scores, atol=1e-5) or t.allclose(shown, scores, atol=1e-5), "the image should show the scores you were given, unchanged"
        assert image.get_clim() == (-0.2, 1), f"use the same colour range in every picture: vmin=-0.2 and vmax=1, got {image.get_clim()}"
        # Which data coordinates does the token in the first row and the sixth column have? Its centre should be (5, 4).
        left, right, bottom, top = image.get_extent()
        first_row = min(bottom, top) if image.origin == "upper" and bottom > top else max(bottom, top) if image.origin == "upper" else min(bottom, top)
        height = abs(top - bottom) / 4
        centre = first_row + height / 2 if bottom > top or image.origin == "lower" else first_row - height / 2
        assert abs(left + 5.5 * (right - left) / 16 - 5) < 0.01 and abs(centre - 4) < 0.01, "the first row should be labelled with `first_slice`, and column 5 should be centred on x = 5: set `extent` in `imshow`"
        low, high = ax.get_ylim()
        assert low > high, "time should run down: the first slice belongs at the top"
        drawn = [(line.get_xdata(), line.get_ydata()) for line in ax.lines]
        for label, cols in paths.items():
            assert any(len(x) == 4 and t.allclose(t.as_tensor(x).float(), cols, atol=1e-4) and list(map(float, y)) == [4, 5, 6, 7] for x, y in drawn), (
                f"no line follows the path {label!r}: its columns go on the x axis, and the time slices 4, 5, 6, 7 on the y axis"
            )
    finally:
        plt.close(fig)
    _ok("test_draw_trace")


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
    # A trace that fades: 0.9, 0.6 and 0.3 of a ball in slices 5, 6 and 7. The contrast is the average of the three.
    fading = t.ones(n, 8, 16) * t.tensor([0, 0, 0, 0, 0, 0.9, 0.6, 0.3])[:, None]
    assert t.allclose(path_contrast(line(slow_col) * fading, line(fast_col) * fading, slow_col, fast_col, slices), t.full((n,), 0.6), atol=1e-5), "average over ALL the slices you were given, with equal weight"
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


def test_scan_speeds(scan_speeds: Callable) -> None:
    speeds, steps = t.linspace(-0.05, 0.05, 21) * 16, 2 * t.arange(4) + 1.5
    true = [2, 10, 16]  # which candidate each map follows: a bright spot, three columns wide, that moves along that path
    maps = t.exp(-((t.arange(16) - (5.8 + speeds[true][:, None] * steps)[..., None]) ** 2) / 2)
    out = scan_speeds(maps, 5.8, speeds, steps)
    assert out.shape == (3, 21), f"one score per map and candidate speed: [3, 21], got {tuple(out.shape)}"
    assert out.argmax(1).tolist() == true, f"the best candidate should be the speed the map was drawn with: {true}, got {out.argmax(1).tolist()}"
    # Between two columns, read off the straight line between their scores.
    ramp = t.arange(16.0).expand(1, 4, 16)
    want = (5.8 + speeds[:, None] * steps).clamp(0, 15).mean(1)
    assert t.allclose(scan_speeds(ramp, 5.8, speeds, steps)[0], want, atol=1e-4), "a path that runs between two columns should score in between them (linear interpolation), and one that leaves the picture stays at its edge"
    late = t.zeros(1, 4, 16)
    late[0, 3] = 4.0
    assert t.allclose(scan_speeds(late, 5.8, speeds, steps), t.ones(1, 21), atol=1e-5), "average over all time slices"
    _ok("test_scan_speeds")


# ---------------------------------------------------------------- Part 4: your own V-JEPA


def test_tubelet_embedding(TubeletEmbedding: type) -> None:
    emb = TubeletEmbedding(24, (2, 4, 4))
    videos = t.randn(3, 8, 3, 16, 16)
    out = emb(videos)
    assert out.shape == (3, 4 * 4 * 4, 24), f"8 frames of 16 x 16 with 2 x 4 x 4 tubelets give 4 x 4 x 4 = 64 tokens of width 24; got {tuple(out.shape)}"
    conv = next(m for m in emb.modules() if isinstance(m, nn.Conv3d))
    assert conv.kernel_size == (2, 4, 4) and conv.stride == (2, 4, 4), "tubelets must not overlap: kernel = stride = (2, 4, 4)"
    # Token 0 sees only frames 0-1, rows 0-3, columns 0-3; token 1 is the next tubelet along width; the last token is the far corner.
    edited = videos.clone()
    edited[:, 0:2, :, 0:4, 4:8] += 1.0
    delta = (emb(edited) - out).abs().sum(-1)
    assert delta[:, 1].gt(1e-4).all() and delta[:, 0].lt(1e-6).all() and delta[:, 2:].lt(1e-6).all(), "token 1 must be the tubelet at frames 0-1, rows 0-3, columns 4-7 (time, then height, then width)"
    edited = videos.clone()
    edited[:, 2:4, :, 0:4, 0:4] += 1.0
    delta = (emb(edited) - out).abs().sum(-1)
    assert delta[:, 16].gt(1e-4).all() and delta[:, :16].lt(1e-6).all(), "the next time slice starts at token 16 (a 4 x 4 grid of tokens per slice)"
    _ok("test_tubelet_embedding")


def test_sample_tube_mask(sample_tube_mask: Callable) -> None:
    g = t.Generator().manual_seed(0)
    for ratio in (0.3, 0.6, 0.9):
        masks = [sample_tube_mask((8, 8), ratio, g) for _ in range(20)]
        assert all(m.shape == (8, 8) and m.dtype == t.bool for m in masks), "a spatial mask is a boolean [height, width] tensor"
        fractions = t.tensor([m.float().mean().item() for m in masks])
        assert (fractions >= ratio - 1e-6).all(), f"every mask must cover at least {ratio:.0%} of the grid; the smallest covered {fractions.min():.0%}"
        assert fractions.mean() < min(1.0, ratio + 0.25), f"masks should stop once the ratio is reached, but the mean cover was {fractions.mean():.0%}"
        assert not any(m.all() for m in masks), "some context must stay visible"
    assert len({tuple(m.flatten().tolist()) for m in [sample_tube_mask((8, 8), 0.6, g) for _ in range(10)]}) > 5, "masks must be random"
    a = sample_tube_mask((8, 8), 0.6, t.Generator().manual_seed(3))
    b = sample_tube_mask((8, 8), 0.6, t.Generator().manual_seed(3))
    assert t.equal(a, b), "the same generator state must give the same mask"
    tube = utils.expand_tube_mask(a, 8).reshape(8, 8, 8)
    assert (tube == a).all() and (tube[0] == tube[7]).all(), "a tube mask is one spatial mask repeated through time (that is what `expand_tube_mask` does with yours)"
    _ok("test_sample_tube_mask")


def test_video_encoder(VideoEncoder: type) -> None:
    grid = (4, 4, 4)
    enc = VideoEncoder(grid, d_model=32, depth=2, heads=4).eval()
    videos = t.randn(2, 8, 3, 16, 16)
    full = enc(videos)
    assert full.shape == (2, 64, 32), f"all 64 tokens when nothing is masked: [2, 64, 32], got {tuple(full.shape)}"
    visible = t.tensor([0, 1, 5, 20, 33, 63])
    part = enc(videos, visible)
    assert part.shape == (2, 6, 32), f"only the visible tokens come out: [2, 6, 32], got {tuple(part.shape)}"
    # Masked pixels must not reach the visible tokens: change a tubelet that is not in `visible` and nothing may move.
    edited = videos.clone()
    edited[:, 0:2, :, 4:8, 8:12] += 5.0  # token 0*16 + 1*4 + 2 = 6, which is masked
    assert t.allclose(enc(edited, visible), part, atol=1e-5), "pixels under the mask changed the output: the encoder must drop masked tokens before attention"
    assert not t.allclose(enc(edited), full, atol=1e-3), "with nothing masked, the edit must matter"
    # Position matters: the same pixels in a different tubelet must give a different token (otherwise the position code is missing).
    flat = t.zeros(1, 8, 3, 16, 16)
    out_a = enc(flat, t.tensor([3]))
    out_b = enc(flat, t.tensor([4]))
    assert not t.allclose(out_a, out_b, atol=1e-4), "the same pixels at two positions should give different tokens: add the position code"
    _ok("test_video_encoder")


def test_video_predictor(VideoPredictor: type) -> None:
    grid = (4, 4, 4)
    pred = VideoPredictor(grid, d_model=32, d_pred=16, depth=2, heads=4).eval()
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
    # A predictor that skips its blocks, or some of them, leaves parameters without a gradient.
    blocks = [m for m in pred.modules() if isinstance(m, nn.ModuleList)]
    assert blocks and len(blocks[0]) == 2, "keep the `depth` transformer blocks in an `nn.ModuleList`"
    out.pow(2).sum().backward()
    for name, p in pred.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, f"`{name}` gets no gradient, so it isn't used: run all blocks, one after the other"
    _ok("test_video_predictor")


def test_train_predictor(train_predictor) -> None:
    # A small world with a known answer: 16 clips, 2 + 2 slices, 1 row, 4 columns, tokens of width 24.
    g = t.Generator().manual_seed(0)
    past = t.randn(16, 2, 1, 4, 24, generator=g)
    turn = t.linalg.qr(t.randn(24, 24, generator=g)).Q
    future = past.roll(1, dims=3).flip(1) @ turn  # every token moves one column on, the two slices change places, and the features are rotated
    kwargs = dict(steps=150, batch_size=16, lr=5e-3, d_pred=48)
    idx = t.arange(16).chunk(2)

    def error(predictor: nn.Module, inputs: Tensor, answers: Tensor) -> float:
        with t.no_grad():
            predictor = predictor.cpu()
            return (predictor(inputs.flatten(1, 3), *idx) - answers.flatten(1, 3)).abs().mean().item()

    predictor = train_predictor(past, future, seed=0, **kwargs)
    assert isinstance(predictor, nn.Module), "return the trained predictor"
    assert not predictor.training, "return the predictor in evaluation mode (`.eval()`)"
    lazy = future.abs().mean().item()  # the error of always answering 0
    fitted, shuffled = error(predictor, past, future), error(predictor, past.roll(1, dims=0), future)
    assert fitted < 0.75 * lazy, (
        f"after 150 steps the error on the training clips should be far below {lazy:.2f}, the error of a predictor that always says 0; yours is {fitted:.2f}. "
        "Are past and future matched clip by clip, and are the hidden tokens numbered after the visible ones?"
    )
    assert shuffled > 1.2 * fitted, "given the past of another clip, the predictor should be wrong: its answer has to depend on the past"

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
    _ok("test_train_predictor")


def test_small_vjepa(SmallVJEPA: type) -> None:
    grid = (4, 4, 4)
    model = SmallVJEPA(grid, d_model=32, depth=2, heads=4)
    videos = t.randn(4, 8, 3, 16, 16)
    mask = utils.expand_tube_mask(t.tensor([[True, True, False, False]] * 2 + [[False] * 4] * 2), 4)
    context_before = [p.detach().clone() for p in model.context_encoder.parameters()]
    target_before = [p.detach().clone() for p in model.target_encoder.parameters()]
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
    # The context encoder sees only visible tokens: with a target that ignores the pixels, editing masked pixels must not change the loss.
    class FixedTarget(nn.Module):
        def __init__(self, tokens):
            super().__init__()
            self.tokens = tokens

        def forward(self, videos):
            return self.tokens.expand(len(videos), -1, -1)

    # The loss itself, worked out by hand from the model's own parts, for both kinds of target.
    visible_idx, masked_idx = (~mask).nonzero()[:, 0], mask.nonzero()[:, 0]
    for norm in ["layer", "batch"]:
        small = SmallVJEPA(grid, d_model=32, depth=2, heads=4, target_norm=norm).eval()
        with t.no_grad():
            for p in small.context_encoder.parameters():  # move the two encoders apart, so that it matters which one makes the target
                p.add_(0.05 * t.randn_like(p))
            z = small.target_encoder(videos)[:, masked_idx]
            target = (z - z.mean(-1, keepdim=True)) / (z.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt() if norm == "layer" else (z - z.mean(0)) / (z.std(0) + 1e-3)
            biased = target if norm == "layer" else (z - z.mean(0)) / (z.std(0, unbiased=False) + 1e-3)
            prediction = small.predictor(small.context_encoder(videos, visible_idx), visible_idx, masked_idx)
            got, wanted = small.loss(videos, mask).item(), [(prediction - x).abs().mean().item() for x in (target, biased)]
        assert min(abs(got - x) for x in wanted) < 1e-4, (
            f"with target_norm={norm!r} the loss should be {wanted[0]:.4f}, got {got:.4f}: the mean absolute difference between the predictor's output and the target encoder's tokens "
            f"at the hidden places of the SAME clip, " + ("each token normalised over its features" if norm == "layer" else "each feature standardised over the clips, with 0.001 added to the standard deviation")
        )

    other = SmallVJEPA(grid, d_model=32, depth=2, heads=4).eval()
    other.target_encoder = FixedTarget(t.randn(1, 64, 32))
    with t.no_grad():
        same = (other.loss(videos, mask).item(), other.loss(edited, mask).item())
    assert abs(same[0] - same[1]) < 1e-5, "the context encoder must not see masked pixels: with a fixed target, editing them cannot change the loss"
    assert hasattr(model, "features"), "give the model a `features(videos)` method that returns the target encoder's tokens for a whole clip"
    assert model.features(videos).shape == (4, 64, 32), "features are [clips, tokens, width]"
    _ok("test_small_vjepa")
