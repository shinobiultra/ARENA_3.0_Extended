"""Tests for [14.3] Action-Conditioned World Models and Latent Planning.

Every test takes the learner's own function or class. The oracles are hand-worked cases (one arm pose, one action), a toy
world whose "latent" is the joint angle itself, and identities, so no test needs a model download and each runs in seconds
on a CPU. Each test also names a wrong variant that must fail.
"""

from __future__ import annotations

import math
from typing import Callable

import torch as t
import torch.nn.functional as F
from torch import Tensor, nn

from . import utils


def _ok(name: str) -> None:
    print(f"All tests in `{name}` passed!")


class _ToyModel(nn.Module):
    """A latent that is the joint angle itself and a predictor that moves it by 0.3 per unit action (the right gain-1 physics)."""

    def forward(self, z: Tensor, a: Tensor) -> Tensor:
        return z + 0.3 * a.clamp(-1, 1)


class _Bend(nn.Module):
    """A predictor whose moves do not commute: the first action component scales the latent, the second shifts it."""

    def forward(self, z: Tensor, a: Tensor) -> Tensor:
        return z * (1 + 0.5 * a[..., :1]) + 0.3 * a[..., 1:2]


class _Learnable(nn.Module):
    """The toy model with one trainable gain, for tests that need a loss to be differentiable."""

    def __init__(self) -> None:
        super().__init__()
        self.gain = nn.Parameter(t.tensor(0.2))

    def forward(self, z: Tensor, a: Tensor) -> Tensor:
        return z + self.gain * a


# ---------------------------------------------------------------- Part 1: the world


def test_forward_kinematics(forward_kinematics: Callable) -> None:
    # Both links straight along +x (angle 0): the elbow is one link length right of the base, the hand two.
    elbow, hand = forward_kinematics(t.zeros(1, 2))
    bx, by = utils.BASE
    assert t.allclose(elbow, t.tensor([[bx + utils.LINK1, by]]), atol=1e-5), f"at theta = (0, 0) the elbow is at {(bx + utils.LINK1, by)}, got {elbow.tolist()}"
    assert t.allclose(hand, t.tensor([[bx + utils.LINK1 + utils.LINK2, by]]), atol=1e-5), f"at theta = (0, 0) the hand is a second link further right, got {hand.tolist()}"
    # theta1 = -pi/2 points the upper arm up the picture (y decreases); theta2 = +pi/2 then bends the forearm to the right of it.
    elbow, hand = forward_kinematics(t.tensor([[-math.pi / 2, math.pi / 2]]))
    assert t.allclose(elbow, t.tensor([[bx, by - utils.LINK1]]), atol=1e-5), f"upper arm straight up: elbow at {(bx, by - utils.LINK1)}, got {elbow.tolist()}"
    assert t.allclose(hand, t.tensor([[bx + utils.LINK2, by - utils.LINK1]]), atol=1e-5), "theta2 is measured from the upper arm, not from the x axis: the forearm turns by theta1 + theta2 in total"
    # A pose whose forearm is at neither 0 nor a right angle from the base: theta1 = 0.3, theta2 = 0.4, so the forearm points at 0.7 radians.
    elbow, hand = forward_kinematics(t.tensor([[0.3, 0.4]]))
    expected_elbow = t.tensor([[bx + utils.LINK1 * math.cos(0.3), by + utils.LINK1 * math.sin(0.3)]])
    expected_hand = expected_elbow + t.tensor([[utils.LINK2 * math.cos(0.7), utils.LINK2 * math.sin(0.7)]])
    assert t.allclose(elbow, expected_elbow, atol=1e-5) and t.allclose(hand, expected_hand, atol=1e-5), f"at theta = (0.3, 0.4) the forearm points at 0.3 + 0.4 = 0.7 radians: hand at {expected_hand.tolist()}, got {hand.tolist()}"
    # Leading batch axes are kept.
    elbow, hand = forward_kinematics(t.zeros(4, 5, 2))
    assert elbow.shape == hand.shape == (4, 5, 2), f"expected (4, 5, 2), got {tuple(elbow.shape)}"
    _ok("test_forward_kinematics")


def test_arm_step(arm_step: Callable) -> None:
    theta = t.tensor([[-1.5, 0.2]])
    out = arm_step(theta, t.tensor([[1.0, -0.5]]))
    assert t.allclose(out, t.tensor([[-1.5 + utils.MAX_STEP, 0.2 - 0.5 * utils.MAX_STEP]]), atol=1e-6), f"each joint moves by gain * {utils.MAX_STEP} * action, got {out.tolist()}"
    out = arm_step(theta, t.tensor([[1.0, 1.0]]), gain=0.5)
    assert t.allclose(out, theta + 0.5 * utils.MAX_STEP, atol=1e-6), "a gain of 0.5 halves the motion"
    out = arm_step(theta, t.tensor([[1.0, 1.0]]), gain=2.0)
    assert t.allclose(out, theta + 2.0 * utils.MAX_STEP, atol=1e-6), f"a gain of 2 doubles the motion: clip the action to [-1, 1] first, then multiply by the gain, got {out.tolist()}"
    out = arm_step(theta, t.tensor([[5.0, -5.0]]))
    assert t.allclose(out, t.tensor([[-1.5 + utils.MAX_STEP, 0.2 - utils.MAX_STEP]]), atol=1e-6), "actions are clipped to [-1, 1] before they are scaled"
    out = arm_step(t.tensor([[-0.55, 2.15]]), t.tensor([[1.0, 1.0]]))
    assert t.allclose(out, t.tensor([[utils.THETA_HIGH[0], utils.THETA_HIGH[1]]])), f"joints stop at their limits {utils.THETA_HIGH}, got {out.tolist()}"
    _ok("test_arm_step")


def test_collect_rollouts(collect_rollouts: Callable) -> None:
    data = collect_rollouts(6, 5, seed=3)
    assert data["theta"].shape == (6, 6, 2) and data["blob"].shape == (6, 6, 2) and data["act"].shape == (6, 5, 2), f"theta, blob [n, steps + 1, 2], act [n, steps, 2]; got {[tuple(data[k].shape) for k in ('theta', 'blob', 'act')]}"
    # Replaying the stored actions through the real step reproduces the stored joint angles: the rows are one trajectory, not independent draws.
    theta = data["theta"][:, 0]
    for k in range(5):
        theta = utils.clip_theta(theta + utils.MAX_STEP * data["act"][:, k].clamp(-1, 1))
        assert t.allclose(theta, data["theta"][:, k + 1], atol=1e-5), f"theta at step {k + 1} is not the step from step {k} with the stored action"
    assert data["act"].abs().max() <= 1 and data["act"].std() > 0.4, "actions are drawn uniformly in [-1, 1]"
    assert (data["act"][..., 0] - data["act"][..., 1]).abs().mean() > 0.2, "each joint gets its own random action: draw `act` with shape [n, steps, 2], not one number copied to both joints"
    # The blob moves on its own: its velocity does not depend on the actions, so the same seed with a different gain gives the same blob.
    other = collect_rollouts(6, 5, seed=3, gain=0.5)
    assert t.allclose(data["blob"], other["blob"]), "the blob drifts whatever the arm does: the gain must not change it"
    assert not t.allclose(data["theta"], other["theta"]), "the gain must change how far the arm moves"
    free = ((data["blob"] > utils.BLOB_LOW + 1e-6) & (data["blob"] < utils.BLOB_HIGH - 1e-6)).all(-1)
    free = free[:, 1:] & free[:, :-1]  # steps that no wall cut short
    speed = (data["blob"][:, 1:] - data["blob"][:, :-1]).norm(dim=-1)[free]
    assert t.allclose(speed, t.full_like(speed, utils.BLOB_SPEED), atol=1e-5), "the blob moves at its own constant speed (`utils.drift_blob`): no action may push it"
    assert not t.allclose(collect_rollouts(6, 5, seed=3, drift=2.0)["blob"], data["blob"]), "drift scales the blob's speed"
    assert t.allclose(collect_rollouts(6, 5, seed=3)["theta"], data["theta"]), "the same seed must give the same data"
    different = collect_rollouts(6, 5, seed=4)
    assert not t.allclose(different["theta"], data["theta"]) and not t.allclose(different["act"], data["act"]), "a different seed must give different data: every random number comes from the generator seeded with `seed`"
    _ok("test_collect_rollouts")


def test_encode_frames(encode_frames: Callable) -> None:
    # A stand-in encoder: its tokens are fixed random numbers plus the picture's own pixels sampled on the 16 x 16 grid, so every picture has its own tokens and the expected cells can be computed with explicit loops.
    seen = {"clips": []}
    tokens = t.randn(256, 8, generator=t.Generator().manual_seed(0))

    def fake_encode(clips: Tensor) -> Tensor:
        seen["clips"].append(clips)
        b, frames, _, h, w = clips.shape
        assert h == w == 256, f"V-JEPA 2 takes 256 x 256 pictures, got {h} x {w}"
        pixels = clips[:, 0, :, 8::16, 8::16].reshape(b, 3, 256).transpose(1, 2)  # [b, 256 tokens, 3]
        return tokens[None] + F.pad(pixels, (0, 5))

    frames = t.rand(5, 3, 64, 64, generator=t.Generator().manual_seed(1))
    z = encode_frames(fake_encode, frames, utils.IMAGENET_MEAN, utils.IMAGENET_STD, device="cpu", dtype=t.float32, batch_size=2)
    assert z.shape == (5, 16, 8), f"expected [n, 16 cells, width] = (5, 16, 8), got {tuple(z.shape)}"
    clips = t.cat(seen["clips"])
    assert clips.shape[1] == 2, "the encoder sees a two-frame clip: repeat the picture once, because V-JEPA 2 embeds pairs of frames as one tubelet"
    assert t.allclose(clips[:, 0], clips[:, 1]), "both frames of the clip are the same picture"
    mean, std = t.tensor(utils.IMAGENET_MEAN).view(3, 1, 1), t.tensor(utils.IMAGENET_STD).view(3, 1, 1)
    for i in range(5):
        # Normalisation: ImageNet mean and std, applied to the picture resized to 256 x 256.
        resized = F.interpolate(frames[i : i + 1], size=256, mode="bilinear", align_corners=False)[0]
        expected_clip = (resized - mean) / std
        assert t.allclose(clips[i, 0], expected_clip, atol=1e-4), f"picture {i}: resize to 256 x 256 (bilinear, align_corners=False), then subtract the mean and divide by the std per channel, and keep the pictures in their original order"
        # Cells: the mean of each 4 x 4 block of the 16 x 16 token grid, in row-major order, layer-normalised over the width (no learned scale).
        grid = (tokens + F.pad(expected_clip[:, 8::16, 8::16].reshape(3, 256).T, (0, 5))).reshape(16, 16, 8)
        for cell in (0, 1, 4, 15):
            r, c = divmod(cell, 4)
            expected = F.layer_norm(grid[4 * r : 4 * r + 4, 4 * c : 4 * c + 4].mean((0, 1)), (8,))
            assert t.allclose(z[i, cell], expected, atol=1e-4), (
                f"picture {i}, cell {cell} (row {r}, column {c}) should be the layer-normalised mean of the 4 x 4 tokens of that "
                f"block: keep cells row-major, [row * 4 + column], and the pictures in order"
            )
    _ok("test_encode_frames")


# ---------------------------------------------------------------- Part 2: the predictor


def test_ac_predictor(ACPredictor: type) -> None:
    t.manual_seed(0)
    model = ACPredictor(width=8, d_model=32, depth=1, heads=2, cells=4).eval()
    z, a = t.randn(3, 4, 8), t.rand(3, 2) * 2 - 1
    out = model(z, a)
    assert out.shape == z.shape, f"the predictor returns the next latent in the same shape as its input, got {tuple(out.shape)}"
    changed = model(z, -a)
    assert (out - changed).abs().max() > 1e-4, "the action must change the prediction: it enters the predictor as a token the cells attend to"
    for joint in range(2):
        nudge = t.zeros(2)
        nudge[joint] = 0.5
        assert (model(z, a + nudge) - out).abs().max() > 1e-4, f"changing only the action of joint {joint + 1} must change the prediction: embed both action numbers"
    tracked = a.clone().requires_grad_()
    model(z, tracked).pow(2).sum().backward()
    assert tracked.grad is not None and (tracked.grad.abs().sum(0) > 0).all(), "the prediction must be differentiable with respect to both actions (no `detach` on the action): Part 4 takes that derivative"
    # The prediction is a residual: with the output layer zeroed, the next latent is the current one.
    zeroed = ACPredictor(width=8, d_model=32, depth=1, heads=2, cells=4).eval()
    with t.no_grad():
        zeroed.out.weight.zero_()
        zeroed.out.bias.zero_()
    assert t.allclose(zeroed(z, a), z, atol=1e-6), "predict the change: the output is z + out(h), so zeroing the output layer must return z unchanged"
    # With the transformer blocks and the last norm switched off, each output cell is its own input cell plus `out` of that cell's embedding: the action token is the one removed.
    bare = ACPredictor(width=8, d_model=32, depth=1, heads=2, cells=4).eval()
    class Double(nn.Module):  # stands in for the last norm, so that leaving it out shows
        def forward(self, h: Tensor) -> Tensor:
            return 2 * h

    bare.blocks, bare.norm = nn.Identity(), Double()
    with t.no_grad():
        expected = z + bare.out(2 * (bare.inp(z) + bare.pos))
    assert t.allclose(bare(z, a), expected, atol=1e-5), "read every output cell from the token of the same input cell: embed with `inp` and `pos`, put the action token first, run the blocks and `norm`, drop that token (not a cell)"
    # Row i of the batch depends only on row i.
    assert t.allclose(model(z, a)[1], model(z[1:2], a[1:2])[0], atol=1e-5), "samples in a batch must not mix"
    _ok("test_ac_predictor")


def test_ac_loss(ac_loss: Callable) -> None:
    # A model that is exactly right: next latent = latent + 0.3 * action. Its loss is zero with or without the rollout term.
    start = t.linspace(-1, 1, 24).reshape(2, 4, 3)  # the trajectories do not start at zero

    def trajectory(act: Tensor) -> Tensor:  # [2, 4, 3]: what the exact toy model does
        return start[:, :1].expand(2, 4, 3) + 0.3 * t.cat([t.zeros(2, 1, 3), act.cumsum(1)], 1)

    act = t.tensor([[0.9, -0.8, 0.3], [-0.5, 0.7, -0.6]])[..., None].expand(2, 3, 3).contiguous()  # both signs
    z = trajectory(act)
    assert float(ac_loss(_ToyModel(), z, act)) < 1e-6, "an exact model has zero loss on both terms"

    class Off(nn.Module):  # gain 0.31 instead of 0.3
        def forward(self, z: Tensor, a: Tensor) -> Tensor:
            return z + 0.31 * a

    # Hand calculation: one step off by 0.01 * a (teacher forced: always from the true latent); in the rollout the errors add up, 0.01 * (a_0 + ... + a_k).
    teacher = float((0.01 * act).abs().mean())
    cumulative = float((0.01 * act.cumsum(1)).abs().mean())
    got_teacher = float(ac_loss(Off(), z, act, use_rollout=False))
    assert abs(got_teacher - teacher) < 1e-5, f"without the rollout term the loss is the mean one-step teacher-forced L1 ({teacher:.5f}), got {got_teacher:.5f}"
    got_full = float(ac_loss(Off(), z, act, use_rollout=True))
    assert abs(got_full - (teacher + cumulative)) < 1e-5, (
        f"with the rollout term the loss adds the mean L1 of the model's own rollout ({cumulative:.5f}: errors accumulate), expected {teacher + cumulative:.5f}, got {got_full:.5f}. "
        "Feed the prediction back in, not the true latent."
    )
    # The loss is a tensor the optimiser can differentiate, not a Python number.
    act = t.rand(2, 3, 1).expand(2, 3, 3).contiguous()  # positive actions in [0, 1], so that the gradient is easy by hand
    z = trajectory(act)
    learnable = _Learnable()
    loss = ac_loss(learnable, z, act)
    assert isinstance(loss, Tensor) and loss.requires_grad, "return the loss as a tensor that keeps its graph: calling `.item()` or `float()` on it would make `backward()` impossible"
    loss.backward()
    assert learnable.gain.grad is not None and learnable.gain.grad.abs() > 0, "gradients must reach the model through both terms of the loss"
    # With gain 0.2 < 0.3 and positive actions, the gradient of the teacher term is -mean(a), and of the rollout term -mean(a_0 + ... + a_k).
    expected_grad = -float(act.mean() + act.cumsum(1).mean())
    assert abs(float(learnable.gain.grad) - expected_grad) < 1e-5, (
        f"the gradient of the loss with respect to the gain is {expected_grad:.4f}, got {float(learnable.gain.grad):.4f}"
        f": the rollout term must keep its graph (no `detach` or `no_grad` around it)"
    )
    _ok("test_ac_loss")


# ---------------------------------------------------------------- Part 3: imagine, score, search


def test_imagine(imagine: Callable) -> None:
    model = _ToyModel()
    z0 = t.tensor([[0.0, 1.0], [2.0, -1.0]])
    actions = t.tensor([[[[1.0, 0.0], [1.0, 0.0], [0.0, -1.0]], [[0.0, 0.0], [-1.0, 0.0], [-1.0, 1.0]]]] * 2)  # [B=2, N=2, H=3, 2]
    out = imagine(model, z0, actions)
    assert out.shape == (2, 2, 2), f"imagine returns the latent after the last action, [B, N, latent...] = (2, 2, 2); got {tuple(out.shape)}"
    expected = z0[:, None] + 0.3 * actions.sum(2)
    assert t.allclose(out, expected, atol=1e-5), "apply the actions in order, feeding each prediction back in"
    # A second model whose moves do not commute, so a plan applied in the wrong order lands somewhere else.
    bend = _Bend()
    z = z0[:, None].expand(2, 2, 2)
    for h in range(3):
        z = bend(z, actions[:, :, h])
    got = imagine(bend, z0, actions)
    assert t.allclose(got, z, atol=1e-5), "apply the actions in time order, h = 0, 1, ..., H - 1, each to the latent the previous one produced"
    assert not t.allclose(got, imagine(bend, z0, actions.flip(2)), atol=1e-3), "(sanity check of the test itself: the order of the actions matters for this model)"
    # The starting latent is shared across the N candidates of one problem, not across problems.
    assert not t.allclose(out[0], out[1]), "different problems start from different latents"
    # All candidates go through the model together: H calls, not N * H.
    calls = []

    class Counting(nn.Module):
        def forward(self, z: Tensor, a: Tensor) -> Tensor:
            calls.append(len(z))
            return model(z, a)

    imagine(Counting(), z0, actions)
    assert len(calls) == 3, f"imagine all candidates of all problems as one batch, so that {actions.shape[2]} steps take {actions.shape[2]} model calls, got {len(calls)} (planning makes thousands of these)"
    _ok("test_imagine")


def test_goal_cost(goal_cost: Callable) -> None:
    pred = t.tensor([[[[0.0, 1.0], [2.0, 2.0]], [[1.0, 1.0], [1.0, 1.0]]]])  # [B=1, N=2, cells=2, width=2]
    goal = t.tensor([[[1.0, 1.0], [1.0, 3.0]]])  # [B=1, cells=2, width=2]
    cost = goal_cost(pred, goal)
    assert cost.shape == (1, 2), f"one cost per candidate: (B, N) = (1, 2), got {tuple(cost.shape)}"
    assert t.allclose(cost, t.tensor([[(1 + 0 + 1 + 1) / 4, (0 + 0 + 0 + 2) / 4]])), f"the cost is the mean absolute difference over cells and width: [[0.75, 0.5]], got {cost.tolist()}"
    # Every problem is scored against its own goal.
    pred2 = t.stack([pred[0], pred[0] + 1.0])
    goal2 = t.stack([goal[0], goal[0] + t.tensor([[2.0, 0.0], [0.0, 1.0]])])
    cost2 = goal_cost(pred2, goal2)
    expected2 = (pred2 - goal2[:, None]).abs().flatten(2).mean(-1)
    assert t.allclose(cost2, expected2), f"problem b is scored against goal b, not against the first goal: expected {expected2.tolist()}, got {cost2.tolist()}"
    squared = ((pred - goal[:, None]) ** 2).mean((-2, -1))
    assert not t.allclose(cost, squared), "use the L1 distance, the same norm the predictor is trained with"
    _ok("test_goal_cost")


class _ToyArmAndBlob(nn.Module):
    """A latent [theta1, theta2, blob x, blob y] and a predictor that moves only the arm's two numbers; `gain=0` ignores the action."""

    def __init__(self, gain: float = 0.3) -> None:
        super().__init__()
        self.gain = gain

    def forward(self, z: Tensor, a: Tensor) -> Tensor:
        return z + self.gain * F.pad(a, (0, 2))


def _toy_landscape_world() -> dict:
    """Three start poses, a toy latent that is the state itself, and the grid worked out entry by entry."""
    theta = t.tensor([[-1.5, 0.2], [-1.2, -0.4], [-1.9, 0.7]])
    blob = t.tensor([[0.2, 0.3], [0.6, 0.5], [0.4, 0.8]])
    moved = blob + t.tensor([0.3, 0.1])
    shifts, actions = t.tensor([-0.3, 0.0, 0.1, 0.24], dtype=t.float64), t.tensor([-1.0, -0.4, 0.0, 0.5, 1.0], dtype=t.float64)

    def latent(th: Tensor, bl: Tensor) -> Tensor:
        return t.cat([th, bl], -1).float()

    def by_hand(gain: float, goal_blob: Tensor) -> Tensor:
        grid = t.zeros(5, 4)
        for i, a in enumerate(actions.tolist()):
            for j, s in enumerate(shifts.tolist()):
                costs = [(abs(gain * a - s) + float((blob[n] - goal_blob[n]).abs().sum())) / 4 for n in range(3)]
                grid[i, j] = sum(costs) / 3
        return grid

    return {"theta": theta, "blob": blob, "moved": moved, "shifts": shifts, "actions": actions, "latent": latent, "by_hand": by_hand}


def test_cost_landscape(cost_landscape: Callable) -> None:
    w = _toy_landscape_world()
    for goal_blob, what in ((w["blob"], "the start picture's blob"), (w["moved"], "a moved blob")):
        grid = cost_landscape(_ToyArmAndBlob(), w["latent"], w["theta"], w["blob"], goal_blob, w["shifts"], w["actions"])
        assert tuple(grid.shape) == (5, 4), f"one row per action and one column per goal offset, (5, 4) here; got {tuple(grid.shape)}"
        expected = w["by_hand"](0.3, goal_blob)
        assert t.allclose(t.as_tensor(grid).float(), expected, atol=1e-5), (
            f"with {what} in the goal picture the grid should be\n{expected}\ngot\n{grid}\nThe action (actions[i], 0) moves joint 1 only, goal j is the start arm "
            "with joint 1 turned by shifts[j] over `goal_blob`, and each entry is the plain mean of the costs over the start poses"
        )
    _ok("test_cost_landscape")


def test_landscape_comparison(landscape_comparison: Callable) -> None:
    w = _toy_landscape_world()
    out = landscape_comparison(_ToyArmAndBlob(), _ToyArmAndBlob(gain=0.0), w["latent"], w["theta"], w["blob"], w["moved"], w["shifts"], w["actions"])
    names = ["learned predictor", "shuffled-action predictor", "learned, goal blob moved"]
    assert list(out) == names, f"return the three grids under the names {names}, got {list(out)}"
    learned, twin, moved = (t.as_tensor(out[name]).float() for name in names)
    assert t.allclose(learned, w["by_hand"](0.3, w["blob"]), atol=1e-5), "learned predictor: the goal picture shows the same blob as the start picture"
    assert t.allclose(twin, w["by_hand"](0.0, w["blob"]), atol=1e-5), "shuffled-action predictor: change the predictor and nothing else, so the goal pictures are those of the first grid"
    assert t.allclose(moved, w["by_hand"](0.3, w["moved"]), atol=1e-5), "learned, goal blob moved: keep the learned predictor and the start picture, and move the blob in the goal picture only"
    _ok("test_landscape_comparison")


def test_select_elites(select_elites: Callable) -> None:
    actions = t.arange(2 * 4 * 3 * 2, dtype=t.float32).reshape(2, 4, 3, 2)
    cost = t.tensor([[3.0, 1.0, 2.0, 4.0], [0.5, 9.0, 0.1, 0.2]])
    elites = select_elites(actions, cost, 2)
    assert elites.shape == (2, 2, 3, 2), f"[B, k, H, 2] = (2, 2, 3, 2), got {tuple(elites.shape)}"
    first = {tuple(e.flatten().tolist()) for e in elites[0]}
    assert first == {tuple(actions[0, 1].flatten().tolist()), tuple(actions[0, 2].flatten().tolist())}, "keep the k cheapest candidates of each problem (rows 1 and 2 of problem 0)"
    second = {tuple(e.flatten().tolist()) for e in elites[1]}
    assert second == {tuple(actions[1, 2].flatten().tolist()), tuple(actions[1, 3].flatten().tolist())}, "each problem selects with its own costs (rows 2 and 3 of problem 1)"
    _ok("test_select_elites")


def test_cem_plan(cem_plan: Callable) -> None:
    model = _ToyModel()
    # Reach (0.9, -0.6) from (0, 0) in 4 steps of at most 0.3: the plan is (0.75, -0.5) per step up to the clip, so any plan summing to 3 and -2 is right.
    z0 = t.zeros(3, 2)
    goal = t.tensor([[0.9, -0.6]]).repeat(3, 1)
    g = t.Generator().manual_seed(0)
    plan = cem_plan(model, z0, goal, horizon=4, iterations=6, n_samples=64, n_elites=8, generator=g)
    assert plan.shape == (3, 4, 2), f"the plan is the elite mean of each problem, (B, H, 2) = (3, 4, 2), got {tuple(plan.shape)}"
    end = z0 + 0.3 * plan.clamp(-1, 1).sum(1)
    assert (end - goal).abs().max() < 0.12, f"six CEM iterations on a toy world should end within 0.12 of the goal, got {(end - goal).abs().max():.3f}"
    one = cem_plan(model, z0, goal, horizon=4, iterations=1, n_samples=64, n_elites=8, generator=t.Generator().manual_seed(0))
    err_one = (z0 + 0.3 * one.clamp(-1, 1).sum(1) - goal).abs().max()
    err_six = (end - goal).abs().max()
    assert err_six < err_one + 1e-6, "more iterations narrow the search around the elites, so the plan should not get worse on a toy world"
    # Every plan stays in the action bounds, and the spread must shrink: a plan from many iterations is less noisy than one from a single draw.
    assert plan.abs().max() <= 1.0 + 1e-6, "returned actions stay in [-1, 1]"
    # The Gaussian is refit to the elites every iteration: the spread of the candidates shrinks (and never reaches zero, thanks to the 0.05 floor).
    calls = []

    class Recording(nn.Module):
        def forward(self, z: Tensor, a: Tensor) -> Tensor:
            calls.append(a.detach().clone())
            return model(z, a)

    horizon, iterations, n_samples = 3, 5, 64
    cem_plan(Recording(), z0, goal, horizon, iterations, n_samples, 8, t.Generator().manual_seed(0))
    assert len(calls) == iterations * horizon, f"every iteration imagines the candidates for {horizon} steps ({iterations * horizon} model calls in all), got {len(calls)}"
    spread = [calls[i * horizon].reshape(3, n_samples, 2).std(1).mean() for i in range(iterations)]
    assert spread[-1] < 0.6 * spread[0], (
        f"after refitting to the elites the candidates should be much less spread out than in the first draw (standard deviation {float(spread[0]):.2f} "
        f"first, {float(spread[-1]):.2f} last): set the new standard deviation from the elites"
    )
    assert spread[-1] > 0.03, "add 0.05 to the elites' standard deviation so the search never freezes"
    # A single elite is allowed: its standard deviation is 0 (use the population standard deviation, not the sample one, which is not defined for one number).
    single = cem_plan(model, z0, goal, 4, 3, 16, 1, t.Generator().manual_seed(0))
    assert t.isfinite(single).all(), "with n_elites = 1 the plan must stay finite: the standard deviation of one elite is 0 (use `correction=0`), not NaN"
    # Each problem has its own goal, and so its own plan.
    goals = t.tensor([[0.9, -0.6], [-0.6, 0.9], [0.3, 0.3]])
    plans = cem_plan(model, z0, goals, 4, 6, 64, 8, t.Generator().manual_seed(0))
    ends = 0.3 * plans.clamp(-1, 1).sum(1)
    assert (ends - goals).abs().max() < 0.12, f"each problem is planned towards its own goal and gets its own plan: the plans end at {ends.tolist()}, the goals are {goals.tolist()}"
    # All the randomness comes from `generator`.
    def draw(seed: int) -> Tensor:
        return cem_plan(model, z0, goals, 3, 2, 32, 4, t.Generator().manual_seed(seed))

    assert t.allclose(draw(1), draw(1)), "the same generator seed must give the same plan: pass `generator=generator` to `torch.randn`"
    assert not t.allclose(draw(1), draw(2)), "another generator seed must give other candidates: draw the noise from the `generator` you are given"
    # The second round samples from the mean and population std (+ 0.05) of the first round's elites. One step, so that the elites are easy to recompute here.
    near = t.tensor([[0.15, -0.09], [-0.12, 0.06]])
    calls.clear()
    plan = cem_plan(Recording(), t.zeros(2, 2), near, 1, 2, 4000, 40, t.Generator().manual_seed(0))
    first, second = (c.reshape(2, 4000, 2) for c in calls)
    started = (0.6 * t.randn(200_000, generator=t.Generator().manual_seed(9))).clamp(-1, 1).std()
    assert (first.std(1) - started).abs().max() < 0.03, f"the first round starts with standard deviation 0.6 (after clipping, {float(started):.2f}), got {first.std(1).tolist()}"
    last_best = (0.3 * second - near[:, None]).abs().mean(-1).topk(40, dim=1, largest=False).indices
    last_mean = t.gather(second, 1, last_best[..., None].expand(-1, -1, 2)).mean(1)
    assert t.allclose(plan[:, 0], last_mean, atol=1e-4), f"return the mean of the last round's elites {last_mean.tolist()}, not one candidate: got {plan[:, 0].tolist()}"
    best = (0.3 * first - near[:, None]).abs().mean(-1).topk(40, dim=1, largest=False).indices
    elites = t.gather(first, 1, best[..., None].expand(-1, -1, 2))
    mean, std = elites.mean(1), elites.std(1, correction=0) + 0.05
    assert (second.mean(1) - mean).abs().max() < 0.01, f"the second round is centred on the elites' mean {mean.tolist()}, got {second.mean(1).tolist()}"
    assert (second.std(1) - std).abs().max() < 0.01, f"the second round's standard deviation is the elites' standard deviation plus 0.05, {std.tolist()}, got {second.std(1).tolist()}: recompute it from the elites every round"
    _ok("test_cem_plan")


def test_run_planner(run_planner: Callable) -> None:
    # The latent is the joint angle itself. The model believes gain 1 (0.3 per unit action) but the real arm has gain 0.5.
    model = _ToyModel()

    def latent(theta: Tensor, blob: Tensor) -> Tensor:
        return theta.clone()

    theta0 = t.zeros(4, 2)
    goal = t.tensor([[-0.6, 0.45]]).repeat(4, 1)
    blob = t.zeros(4, 2)
    kwargs = dict(horizon=4, iterations=4, n_samples=64, n_elites=8, steps=8, gain=0.5)
    mpc = run_planner(model, latent, theta0, blob, t.zeros(4, 2), goal, "receding", generator=t.Generator().manual_seed(0), **kwargs)
    open_loop = run_planner(model, latent, theta0, blob, t.zeros(4, 2), goal, "open", generator=t.Generator().manual_seed(0), **kwargs)
    assert mpc.shape == (4, 9, 2), f"run_planner returns the arm's joint angles at every step, (B, steps + 1, 2) = (4, 9, 2); got {tuple(mpc.shape)}"
    assert t.allclose(mpc[:, 0], theta0), "the first row is the start pose"
    mpc_err = (mpc[:, -1] - goal).abs().max()
    open_err = (open_loop[:, -1] - goal).abs().max()
    # What the planner sees: the real blob at every step (it drifts by itself), and in open-loop mode a single look at the first frame.
    blob0, vel0 = utils.random_blob(4, t.Generator().manual_seed(5), speed=1.0)
    looks = []

    def recording_latent(theta: Tensor, blob: Tensor) -> Tensor:
        looks.append(blob.clone())
        return theta.clone()

    run_planner(model, recording_latent, theta0, blob0, vel0, goal, "receding", generator=t.Generator().manual_seed(0), **kwargs)
    assert len(looks) == 8, f"the receding-horizon planner looks at the real arm once per step (8 looks), got {len(looks)}"
    blob, vel = blob0.clone(), vel0.clone()
    for k in range(8):
        assert t.allclose(looks[k], blob, atol=1e-6), f"at step {k} the planner must see the real blob, which has drifted {k} times with `utils.drift_blob`: the world goes on while the arm moves"
        blob, vel = utils.drift_blob(blob, vel)
    looks.clear()
    run_planner(model, recording_latent, theta0, blob0, vel0, goal, "open", generator=t.Generator().manual_seed(0), **kwargs)
    assert len(looks) == 1, f"the open-loop planner looks once, at the first frame, and then executes blind; it looked {len(looks)} times"
    assert mpc_err < 0.18, f"re-planning from the real arm each step corrects a wrong gain: expected error < 0.18, got {mpc_err:.3f}"
    assert open_err > 0.2, f"an open-loop plan made with the wrong gain should miss by more than 0.2, got {open_err:.3f}: plan once, then execute the whole plan without looking"
    # What exactly is executed: recompute the last CEM round of every plan from the candidates the model was given.
    calls: list[Tensor] = []

    class Recording(nn.Module):
        def forward(self, z: Tensor, a: Tensor) -> Tensor:
            calls.append(a.detach().clone())
            return model(z, a)

    start = t.tensor([[-1.5, 0.0], [-1.6, 0.3], [-1.4, -0.3], [-1.5, 0.2]])
    target = start + t.tensor([[0.4, -0.3], [-0.3, 0.4], [0.3, 0.3], [-0.4, -0.2]])
    horizon, iterations, n_samples, n_elites, steps, gain = 3, 2, 32, 4, 5, 0.5
    for mode, horizons in (("receding", [min(horizon, steps - k) for k in range(steps)]), ("open", [steps])):
        calls.clear()
        path = run_planner(Recording(), latent, start, blob0, vel0, target, mode, horizon, iterations, n_samples, n_elites, steps, gain, t.Generator().manual_seed(0))
        needed = iterations * sum(horizons)
        assert len(calls) == needed, (
            f"mode '{mode}': plan with horizon {'min(horizon, steps - k) at step k' if mode == 'receding' else 'steps, once'} "
            f"({needed} model calls here), got {len(calls)} calls"
        )
        plans, used = [], 0
        for k, h in enumerate(horizons):
            last = calls[used + (iterations - 1) * h : used + iterations * h]
            used += iterations * h
            candidates = t.stack(last, 1).reshape(len(start), n_samples, h, 2)
            cost = (path[:, k, None] + 0.3 * candidates.sum(2) - target[:, None]).abs().mean(-1)
            best = cost.topk(n_elites, dim=1, largest=False).indices
            plans.append(t.gather(candidates, 1, best[..., None, None].expand(-1, -1, h, 2)).mean(1))
        for k in range(steps):
            action = plans[k][:, 0] if mode == "receding" else plans[0][:, k]
            expected = utils.clip_theta(path[:, k] + gain * utils.MAX_STEP * action)
            assert t.allclose(path[:, k + 1], expected, atol=1e-5), (
                f"mode '{mode}', step {k}: the arm must execute {'the first action of the plan made at this step' if mode == 'receding' else f'action {k} of the single plan'}"
            )
    _ok("test_run_planner")


# ---------------------------------------------------------------- Part 4: what is controllable


def test_action_jacobian(action_jacobian: Callable) -> None:
    M = t.tensor([[1.0, 2.0], [0.0, -1.0], [3.0, 0.5]])

    class Linear(nn.Module):
        def forward(self, z: Tensor, a: Tensor) -> Tensor:
            return z + a @ M.T

    J = action_jacobian(Linear(), t.zeros(3), t.zeros(2))
    assert J.shape == (2, 3), f"one row per action dimension, one column per latent coordinate: (2, 3), got {tuple(J.shape)}"
    assert t.allclose(J, M.T, atol=1e-5), f"the Jacobian of z + M a with respect to a is M; row i is d(latent) / d(a_i). Expected {M.T.tolist()}, got {J.tolist()}"
    # The derivative is taken at the action `a0`, which matters as soon as the predictor is not linear in the action.
    class Square(nn.Module):
        def forward(self, z: Tensor, a: Tensor) -> Tensor:
            return z + a**2 @ M.T

    a0 = t.tensor([0.5, -0.2])
    J = action_jacobian(Square(), t.ones(3), a0)
    expected_J = 2 * a0[:, None] * M.T
    assert t.allclose(J, expected_J, atol=1e-5), f"differentiate at the action `a0`, not at zero: expected {expected_J.tolist()}, got {J.tolist()}"
    # ... and at the latent `z`, which matters as soon as the effect of an action depends on the state.
    class Scaled(nn.Module):
        def forward(self, z: Tensor, a: Tensor) -> Tensor:
            return z + z * (a @ M.T)

    z0 = t.tensor([2.0, -1.0, 0.5])
    J = action_jacobian(Scaled(), z0, t.zeros(2))
    assert t.allclose(J, M.T * z0, atol=1e-5), f"differentiate the prediction made from the latent `z` you are given: expected {(M.T * z0).tolist()}, got {J.tolist()}"
    # A latent with a cell axis is flattened: [cells, width] -> D = cells * width.
    class Cells(nn.Module):
        def forward(self, z: Tensor, a: Tensor) -> Tensor:
            return z + a[:, :1, None] * t.ones(1, 2, 3)

    assert action_jacobian(Cells(), t.zeros(2, 3), t.zeros(2)).shape == (2, 6), "flatten the predicted latent to D = cells * width numbers"
    _ok("test_action_jacobian")


def test_jacobian_overlap(jacobian_overlap: Callable) -> None:
    J = t.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]])
    assert abs(jacobian_overlap(J, t.tensor([1.0, 0.0, 0.0, 0.0])) - 1.0) < 1e-6, "a direction inside the span has overlap 1"
    assert abs(jacobian_overlap(J, t.tensor([0.0, 0.0, 3.0, 0.0]))) < 1e-6, "a direction orthogonal to the span has overlap 0"
    assert abs(jacobian_overlap(J, t.tensor([1.0, 1.0, 1.0, 1.0])) - math.sqrt(0.5)) < 1e-6, "the overlap is the share of the direction's length that lies in the span: sqrt(2/4)"
    # The rows of J need not be orthogonal or unit length; the span is what counts.
    J2 = t.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 0.9, 0.0, 0.0]])
    assert abs(jacobian_overlap(J2, t.tensor([0.0, 5.0, 0.0, 0.0])) - 1.0) < 1e-4, "orthonormalise the rows first: the span of J2 is the whole (x, y) plane"
    assert abs(jacobian_overlap(J, 7 * t.tensor([1.0, 1.0, 1.0, 1.0])) - math.sqrt(0.5)) < 1e-6, "the overlap does not depend on the length of the direction"
    # A rank-deficient J spans fewer directions than it has rows: duplicated, scaled or zero rows must not invent new directions.
    for rows in ([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]):
        Jd = t.tensor(rows)
        assert jacobian_overlap(Jd, t.tensor([0.0, 1.0, 0.0, 0.0])) < 1e-4, (
            f"J = {rows} spans only the first coordinate, so a direction along the second has overlap 0: orthonormalise with a "
            f"rank-aware method (SVD, dropping the directions with tiny singular values), not QR, which keeps a made-up direction for every row"
        )
        assert abs(jacobian_overlap(Jd, t.tensor([3.0, 0.0, 0.0, 0.0])) - 1.0) < 1e-4, "a direction inside the span still has overlap 1"
    _ok("test_jacobian_overlap")


def test_fit_probe(fit_probe: Callable) -> None:
    g = t.Generator().manual_seed(0)
    x = t.randn(200, 6, generator=g)
    w_true = t.tensor([1.0, -2.0, 0.0, 0.5, 0.0, 0.0])
    y = x @ w_true + 3.0
    w, b = fit_probe(x, y, ridge=1e-6)
    assert w.shape == (6,), f"fit_probe returns a weight vector (6,) and a bias, got {tuple(w.shape)}"
    assert t.allclose(w, w_true, atol=1e-3) and abs(float(b) - 3.0) < 1e-3, f"a noiseless linear target is recovered: w = {w_true.tolist()}, b = 3; got {w.tolist()} and {float(b):.3f}"
    w_big, _ = fit_probe(x, y, ridge=1e3)
    assert w_big.norm() < 0.5 * w.norm(), "a large ridge shrinks the weights"
    # Centring: a constant offset in x must not change the weights.
    w_shift, _ = fit_probe(x + 10.0, y, ridge=1e-6)
    assert t.allclose(w_shift, w, atol=1e-3), "centre the features and the target before solving"
    # The penalty is ridge * n * |w|^2 (the mean squared error plus ridge |w|^2): compare with the D x D solution on noisy data.
    noisy = y + t.randn(200, generator=g)
    xc, yc = x - x.mean(0), noisy - noisy.mean()
    expected = t.linalg.solve(xc.T @ xc + 0.5 * len(x) * t.eye(6), xc.T @ yc)
    w_mid, b_mid = fit_probe(x, noisy, ridge=0.5)
    assert t.allclose(w_mid, expected, atol=1e-4), f"with ridge = 0.5 the weights are {expected.tolist()}, got {w_mid.tolist()}: the penalty is ridge * n * |w|^2, with n the number of samples"
    assert abs(float(b_mid) - float(noisy.mean() - x.mean(0) @ expected)) < 1e-4, "the bias is mean(y) - mean(x) . w"
    _ok("test_fit_probe")
