"""Tests for [14.2] V-JEPA and Video World Models.

Every test takes the learner's own function or class. The oracles are hand-worked cases (one ball bouncing off one wall, a
two-clip split), library calls (a Conv3d, an explicit loop) and identities, so no test needs a model download and each runs
in seconds on a CPU.
"""

from __future__ import annotations

import math
from typing import Callable

import torch as t
import torch.nn.functional as F
from torch import Tensor, nn

from . import utils

RADIUS = utils.RADIUS


def _ok(name: str) -> None:
    print(f"All tests in `{name}` passed!")


# ---------------------------------------------------------------- Part 1: the world


def test_simulate_bounces(simulate_bounces: Callable) -> None:
    # One ball moving right at 0.1 per frame from x = 0.8, y = 0.5: it reaches the right wall (1 - radius = 0.92) and reflects.
    pos0, vel0 = t.tensor([[[0.8, 0.5]]]), t.tensor([[[0.1, 0.0]]])
    pos, vel = simulate_bounces(pos0, vel0, 4)
    assert pos.shape == (1, 4, 1, 2) and vel.shape == (1, 4, 1, 2), f"expected [1, 4, 1, 2], got {tuple(pos.shape)} and {tuple(vel.shape)}"
    # Frame 1 is at 0.9; frame 2 would be 1.0, 0.08 past the wall at 0.92, so it reflects to 0.84 and vx flips.
    assert t.allclose(pos[0, :3, 0, 0], t.tensor([0.8, 0.9, 0.84]), atol=1e-5), f"x over the first three frames should be [0.8, 0.9, 0.84], got {pos[0, :3, 0, 0].tolist()}"
    assert t.allclose(pos[0, 3, 0, 0], t.tensor(0.74), atol=1e-5), f"after the bounce the ball moves left: x = 0.74, got {pos[0, 3, 0, 0].item()}"
    assert vel[0, 0, 0, 0] > 0 and vel[0, 2, 0, 0] < 0, "the velocity stored with a frame is the velocity the ball has in that frame: it flips after the wall hit"
    # A bounce on a wall changes only the component normal to it, and speed never changes (elastic walls).
    g = t.Generator().manual_seed(0)
    p0 = RADIUS + (1 - 2 * RADIUS) * t.rand(50, 3, 2, generator=g)
    angle = 6.28 * t.rand(50, 3, generator=g)
    speed = 0.03 + 0.03 * t.rand(50, 3, generator=g)
    v0 = t.stack([speed * angle.cos(), speed * angle.sin()], -1)
    pos, vel = simulate_bounces(p0, v0, 40)
    assert t.allclose(vel.norm(dim=-1), speed[:, None].expand(-1, 40, -1), atol=1e-5), "speed must be the same in every frame (elastic bounces keep kinetic energy)"
    assert pos.min() >= RADIUS - 1e-5 and pos.max() <= 1 - RADIUS + 1e-5, "balls must stay inside the walls"
    _ok("test_simulate_bounces")


def test_hidden_by_bar(hidden_by_bar: Callable) -> None:
    pos = t.tensor([[[[0.5, 0.3]], [[0.34, 0.3]], [[0.32, 0.3]], [[0.66, 0.5]], [[0.7, 0.5]], [[0.1, 0.5]]]])
    hidden = hidden_by_bar(pos)
    assert hidden.shape == (1, 6, 1), f"expected one flag per ball per frame, shape [1, 6, 1], got {tuple(hidden.shape)}"
    assert hidden[0, :, 0].tolist() == [True, True, False, True, False, False], f"flags should be [True, True, False, True, False, False], got {hidden[0, :, 0].tolist()}"
    # The labels must agree with the picture: a hidden ball leaves no red pixel, a visible one leaves some.
    g = t.Generator().manual_seed(1)
    random_pos = RADIUS + (1 - 2 * RADIUS) * t.rand(200, 1, 1, 2, generator=g)
    video = utils.render_balls(random_pos, size=64)
    red = ((video[:, 0, 0] > 0.9) & (video[:, 0, 1] < 0.3)).flatten(1).sum(1)
    flags = hidden_by_bar(random_pos)[:, 0, 0]
    assert (red[flags] == 0).all(), "a ball the labels call hidden must leave no red pixel in the rendered frame"
    assert (red[~flags & ((random_pos[:, 0, 0, 0] < 0.15) | (random_pos[:, 0, 0, 0] > 0.85))] > 0).all(), "a ball clear of the bar must be visible"
    _ok("test_hidden_by_bar")


def test_audit_clip_splits(audit_clip_splits: Callable) -> None:
    g = t.Generator().manual_seed(0)
    train = RADIUS + (1 - 2 * RADIUS) * t.rand(6, 4, 2, 2, generator=g)
    fresh = RADIUS + (1 - 2 * RADIUS) * t.rand(3, 4, 2, 2, generator=g)
    clean = audit_clip_splits(train, fresh)
    assert clean.shape == (3,) and clean.dtype == t.bool, f"expected one boolean per test clip, got {tuple(clean.shape)} {clean.dtype}"
    assert not clean.any(), "clips with new starting positions are not leaks"
    copy = audit_clip_splits(train, train[:2])
    assert copy.tolist() == [True, True], "a test clip that is a copy of a training clip is a leak"
    reverse = audit_clip_splits(train, train[2:4].flip(1))
    assert reverse.tolist() == [True, True], "the time reversal of a training clip is the same physical clip: it must count as a leak"
    assert audit_clip_splits(train[:1], t.cat([fresh[:1], train[:1].flip(1), fresh[1:2]])).tolist() == [False, True, False], "flag leaks per test clip, in order"
    _ok("test_audit_clip_splits")


# ---------------------------------------------------------------- Part 2: V-JEPA from scratch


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
    out.sum().backward()
    assert all(p.grad is not None for p in pred.parameters()), "every predictor parameter should get a gradient"
    _ok("test_video_predictor")


def test_ema_and_l1(ema_update: Callable, vjepa_l1_loss: Callable) -> None:
    target, online = nn.Linear(3, 2), nn.Linear(3, 2)
    with t.no_grad():
        target.weight.fill_(1.0)
        target.bias.fill_(2.0)
        online.weight.fill_(3.0)
        online.bias.fill_(-2.0)
    target.requires_grad_(False)
    ema_update(target, online, 0.75)
    assert t.allclose(target.weight, t.full((2, 3), 1.5)) and t.allclose(target.bias, t.full((2,), 1.0)), "target = 0.75 * target + 0.25 * online: weights 1.5 and biases 1.0"
    assert t.allclose(online.weight, t.full((2, 3), 3.0)), "EMA must not change the online network"
    assert not any(p.requires_grad for p in target.parameters()), "the target stays out of the optimiser"
    ema_update(target, online, 1.0)
    assert t.allclose(target.weight, t.full((2, 3), 1.5)), "momentum 1 freezes the target"
    pred = t.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    tgt = t.tensor([[1.0, 0.0], [0.0, 4.0]], requires_grad=True)
    loss = vjepa_l1_loss(pred, tgt)
    assert loss.dim() == 0 and abs(loss.item() - 1.25) < 1e-6, f"mean absolute error of [[1,2],[3,4]] against [[1,0],[0,4]] is 1.25, got {loss.item()}"
    loss.backward()
    assert pred.grad is not None and tgt.grad is None, "the target must be detached: no gradient flows into the EMA encoder"
    assert t.allclose(pred.grad.abs(), t.tensor([[0.0, 0.25], [0.25, 0.0]])), "the L1 gradient is sign / count"
    _ok("test_ema_and_l1")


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
    model.after_step()
    assert not all(t.equal(a, b) for a, b in zip(target_before, model.target_encoder.parameters())), "`after_step` moves the target towards the context encoder"
    # The context encoder sees only visible tokens: with a target that ignores the pixels, editing masked pixels must not change the loss.
    class FixedTarget(nn.Module):
        def __init__(self, tokens):
            super().__init__()
            self.tokens = tokens

        def forward(self, videos):
            return self.tokens.expand(len(videos), -1, -1)

    other = SmallVJEPA(grid, d_model=32, depth=2, heads=4).eval()
    other.target_encoder = FixedTarget(t.randn(1, 64, 32))
    with t.no_grad():
        same = (other.loss(videos, mask).item(), other.loss(edited, mask).item())
    assert abs(same[0] - same[1]) < 1e-5, "the context encoder must not see masked pixels: with a fixed target, editing them cannot change the loss"
    assert hasattr(model, "features"), "give the model a `features(videos)` method that returns the target encoder's tokens for a whole clip"
    assert model.features(videos).shape == (4, 64, 32), "features are [clips, tokens, width]"
    _ok("test_small_vjepa")


# ---------------------------------------------------------------- Part 3: latent against pixel


def test_pixel_mae(PixelMAE: type) -> None:
    grid = (4, 4, 4)
    model = PixelMAE(grid, d_model=32, depth=2, heads=4)
    videos = t.rand(4, 8, 3, 16, 16)
    mask = utils.expand_tube_mask(t.tensor([[True, False, True, False]] * 4), 4)
    loss = model.loss(videos, mask)
    assert loss.dim() == 0 and loss.item() > 0
    loss.backward()
    assert all(p.grad is not None for p in model.parameters()), "encoder and decoder both train"
    # The target is the normalised pixels of the masked tubelets only: a bright patch inside the visible area must not change what has to be reconstructed.
    model.eval()
    with t.no_grad():
        base, same = model.loss(videos, mask), model.loss(videos.clone(), mask)
        masked_edit = videos.clone()
        masked_edit[:, :, :, :, 0:4] = 1 - masked_edit[:, :, :, :, 0:4]  # column 0 is masked
        changed = model.loss(masked_edit, mask)
    assert abs(base.item() - same.item()) < 1e-6, "the loss must be deterministic in eval mode"
    assert abs(base.item() - changed.item()) > 1e-5, "changing masked pixels must change the reconstruction target"
    # Per-tubelet normalisation: a decoder that outputs zeros has loss = the mean square of the target, which is about 1 once each tubelet has mean 0 and variance 1.
    class ZeroDecoder(nn.Module):
        def forward(self, context, visible_idx, masked_idx):
            return t.zeros(len(context), len(masked_idx), 96)

    model.decoder = ZeroDecoder()
    with t.no_grad():
        zero_loss = model.loss(videos, mask).item()
    assert 0.9 < zero_loss < 1.1, f"the target must be normalised within each tubelet (mean 0, variance 1), so predicting zeros costs about 1; got {zero_loss:.3f}"
    assert model.features(videos).shape == (4, 64, 32), "features are the encoder's tokens for a whole clip"
    _ok("test_pixel_mae")


def test_state_probes(state_probes: Callable) -> None:
    g = t.Generator().manual_seed(0)
    n, D = 2000, 300
    pos, vel = t.rand(n, 2, generator=g), t.randn(n, 2, generator=g)
    hidden = t.rand(n, generator=g) < 0.3
    noise = t.randn(n, D, generator=g)
    informative = noise.clone()
    informative[:, 0:2] = pos * 4
    informative[:, 2:4] = vel * 2
    out = state_probes(informative, pos, vel, hidden)
    assert set(out) == {"position", "velocity", "occluded position"}, f"return one number per probe, named position, velocity and occluded position; got {list(out)}"
    assert all(v > 0.9 for v in out.values()), f"features that contain the labels linearly should score near 1, got {out}"
    blind = state_probes(noise, pos, vel, hidden)
    assert all(v < 0.06 for v in blind.values()), f"pure noise features must score near 0 on held-out clips (a probe scored on its own training clips would not), got {blind}"
    # The occluded probe uses only hidden clips: if position is readable only on hidden clips, the plain position probe is worse.
    hidden_only = noise.clone()
    hidden_only[:, 0:2] = pos * 4 * hidden[:, None]
    out = state_probes(hidden_only, pos, vel, hidden)
    assert out["occluded position"] > 0.9 and out["position"] < out["occluded position"], f"the occluded-position probe must be fit and scored on hidden clips only, got {out}"
    again = state_probes(informative, pos, vel, hidden)
    assert again == state_probes(informative, pos, vel, hidden), "the probes must be deterministic"
    # The ridge strength is chosen without looking at the test rows: a test set made of different clips than the dev set must not matter.
    reordered = state_probes(informative.flip(0), pos.flip(0), vel.flip(0), hidden.flip(0))
    assert all(v > 0.9 for v in reordered.values())
    _ok("test_state_probes")


def test_persistence_videos(persistence_videos: Callable) -> None:
    videos = t.rand(3, 8, 3, 4, 4)
    copy, blank = persistence_videos(videos, 5)
    assert copy.shape == videos.shape and blank.shape == videos.shape
    assert t.equal(copy[:, :5], videos[:, :5]) and t.equal(blank[:, :5], videos[:, :5]), "the context frames stay as they were"
    assert all(t.equal(copy[:, f], videos[:, 4]) for f in range(5, 8)), "copy-last-frame repeats the last context frame (frame 4)"
    assert (blank[:, 5:] == utils.BACKGROUND).all(), "the blank future is an empty background frame"
    assert t.equal(videos, videos.clone()) and not t.equal(copy, videos), "the input must not be modified"
    before = videos.clone()
    persistence_videos(videos, 5)
    assert t.equal(videos, before), "do not write into the input clips"
    _ok("test_persistence_videos")


def test_future_retrieval(future_retrieval: Callable) -> None:
    gallery = t.eye(4)
    assert future_retrieval(gallery * 3 + 0.0, gallery) == 1.0, "each query is closest to its own gallery item"
    shifted = gallery.roll(1, 0)
    assert future_retrieval(shifted, gallery) == 0.0, "queries that match the wrong item score zero"
    # Ties: a query equally close to all four gallery items gets credit 1/4, not 1 and not 0.
    same = t.zeros(4, 4)
    same[:, 0] = 1.0
    identical_gallery = same.clone()
    got = future_retrieval(same, identical_gallery)
    assert abs(got - 0.25) < 1e-6, f"when every gallery item is identical the query ties with all four: credit 1/4, got {got}"
    # Mean-centring: a large component shared by every clip must not decide the ranking.
    shared = t.randn(1, 8) * 100
    g = t.randn(6, 8)
    assert future_retrieval(g + shared, g + shared) == 1.0
    q = g + 0.1 * t.randn(6, 8)
    assert future_retrieval(q + shared, g + shared) == 1.0, "the shared component is the same for every clip, so centring on the gallery mean removes it before the cosine"
    seq = t.randn(5, 3, 4)
    assert future_retrieval(seq, seq) == 1.0, "tokens are flattened: queries may be [clips, tokens, width]"
    _ok("test_future_retrieval")


# ---------------------------------------------------------------- Part 4: released models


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


def test_bbox_and_cosine(bbox_to_tokens: Callable, paired_cosine: Callable) -> None:
    grid = (4, 8, 8)  # 8 frames in tubelets of 2; the image is 8 x 8 tokens
    idx = bbox_to_tokens((0.0, 0.0, 0.2, 0.2), (0, 2), grid)
    assert idx.dtype == t.long and idx.tolist() == [0, 1, 8, 9], f"a box over the top-left 2 x 2 patches in the first time slice is tokens [0, 1, 8, 9], got {idx.tolist()}"
    idx = bbox_to_tokens((0.5, 0.25, 0.75, 0.5), (4, 8), grid)
    expected = sorted(s * 64 + r * 8 + c for s in (2, 3) for r in (2, 3) for c in (4, 5))
    assert sorted(idx.tolist()) == expected, f"frames 4-7 are time slices 2 and 3; x in [0.5, 0.75] is columns 4-5, y in [0.25, 0.5] is rows 2-3; got {sorted(idx.tolist())}"
    one = bbox_to_tokens((0.3, 0.3, 0.3, 0.3), (3, 4), grid)
    assert one.tolist() == [1 * 64 + 2 * 8 + 2], f"a point lies in one patch (frame 3 is time slice 1): {one.tolist()}"
    wide = bbox_to_tokens((0.0, 0.5, 1.0, 0.6), (0, 8), grid)
    assert len(wide) == 4 * 8 * 1 and wide.max() < 256, "a full-width, thin box in every slice touches one row of eight patches per slice"
    a = t.tensor([[1.0, 0.0], [0.0, 2.0]])
    b = t.tensor([[2.0, 0.0], [1.0, 1.0]])
    assert abs(paired_cosine(a, b) - (1 + 1 / math.sqrt(2)) / 2) < 1e-6, "mean over rows of the cosine between row i of a and row i of b"
    assert abs(paired_cosine(a, -a) + 1) < 1e-6 and abs(paired_cosine(a, 5 * a) - 1) < 1e-6, "cosine ignores length"
    seq = t.randn(3, 5, 4)
    assert abs(paired_cosine(seq, seq) - 1) < 1e-5 and abs(paired_cosine(seq, seq[[1, 0, 2]]) - paired_cosine(seq[[1, 0, 2]], seq)) < 1e-6, "works on [..., width] arrays"
    _ok("test_bbox_and_cosine")


def test_permanence_test(permanence_test: Callable) -> None:
    n, N, d = 4, 6, 3
    g = t.Generator().manual_seed(0)
    absent = t.randn(n, N, d, generator=g)
    visible = absent.clone()
    occluded = absent.clone()
    visible[:, 0:2] = -absent[:, 0:2]  # opposite at tokens 0 and 1: cosine -1
    occluded[:, 2:4] = t.stack([absent[:, 2:4, 1], -absent[:, 2:4, 0], absent[:, 2:4, 2]], -1)  # a rotation: cosine not 1
    target, control = t.tensor([0, 1]), t.tensor([2, 3])
    out = permanence_test(visible, occluded, absent, target, control)
    assert set(out) >= {"visible_vs_absent", "occluded_vs_absent", "control_vs_absent", "gap"}, f"return visible_vs_absent, occluded_vs_absent, control_vs_absent and gap; got {sorted(out)}"
    assert abs(out["visible_vs_absent"] + 1.0) < 1e-5, f"visible and absent are opposite at the target tokens: cosine -1, got {out['visible_vs_absent']}"
    assert abs(out["occluded_vs_absent"] - 1.0) < 1e-5, "occluded equals absent at the target tokens: cosine 1"
    expected_control = F.cosine_similarity(occluded[:, 2:4], absent[:, 2:4], dim=-1).mean().item()
    assert abs(out["control_vs_absent"] - expected_control) < 1e-5, "the control uses the same occluded clips and the control tokens"
    assert abs(out["gap"] - ((1 - out["occluded_vs_absent"]) - (1 - out["control_vs_absent"]))) < 1e-6, "gap = (1 - occluded_vs_absent) - (1 - control_vs_absent): how much further apart the target tokens are than the control tokens"
    _ok("test_permanence_test")
