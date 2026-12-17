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
    # The blob moves on its own: its velocity does not depend on the actions, so the same seed with a different gain gives the same blob.
    other = collect_rollouts(6, 5, seed=3, gain=0.5)
    assert t.allclose(data["blob"], other["blob"]), "the blob drifts whatever the arm does: the gain must not change it"
    assert not t.allclose(data["theta"], other["theta"]), "the gain must change how far the arm moves"
    assert not t.allclose(collect_rollouts(6, 5, seed=3, drift=2.0)["blob"], data["blob"]), "drift scales the blob's speed"
    assert t.allclose(collect_rollouts(6, 5, seed=3)["theta"], data["theta"]), "the same seed must give the same data"
    _ok("test_collect_rollouts")


def test_encode_frames(encode_frames: Callable) -> None:
    # A stand-in encoder: it records its input and returns fixed random tokens for a 16 x 16 grid, so the expected cells can be computed with explicit loops.
    seen = {}
    tokens = t.randn(256, 8, generator=t.Generator().manual_seed(0))

    def fake_encode(clips: Tensor) -> Tensor:
        seen["clips"] = clips
        b, frames, _, h, w = clips.shape
        assert h == w == 256, f"V-JEPA 2 takes 256 x 256 pictures, got {h} x {w}"
        return tokens[None].expand(b, -1, -1).clone()

    frames = t.rand(5, 3, 64, 64)
    z = encode_frames(fake_encode, frames, utils.IMAGENET_MEAN, utils.IMAGENET_STD, device="cpu", dtype=t.float32, batch_size=2)
    assert z.shape == (5, 16, 8), f"expected [n, 16 cells, width] = (5, 16, 8), got {tuple(z.shape)}"
    assert seen["clips"].shape[1] == 2, "the encoder sees a two-frame clip: repeat the picture once, because V-JEPA 2 embeds pairs of frames as one tubelet"
    assert t.allclose(seen["clips"][:, 0], seen["clips"][:, 1]), "both frames of the clip are the same picture"
    # Normalisation: ImageNet mean and std, applied to the picture resized to 256 x 256.
    resized = F.interpolate(frames[-1:], size=256, mode="bilinear", align_corners=False)[0]
    expected_clip = (resized - t.tensor(utils.IMAGENET_MEAN).view(3, 1, 1)) / t.tensor(utils.IMAGENET_STD).view(3, 1, 1)
    assert t.allclose(seen["clips"][0, 0], expected_clip, atol=1e-4), "resize the picture to 256 x 256 (bilinear, align_corners=False), then subtract the mean and divide by the std per channel"
    # Cells: the mean of each 4 x 4 block of the 16 x 16 token grid, in row-major order, layer-normalised over the width (no learned scale).
    grid = tokens.reshape(16, 16, 8)
    for cell in (0, 1, 4, 15):
        r, c = divmod(cell, 4)
        expected = F.layer_norm(grid[4 * r : 4 * r + 4, 4 * c : 4 * c + 4].mean((0, 1)), (8,))
        assert t.allclose(z[0, cell], expected, atol=1e-4), f"cell {cell} (row {r}, column {c}) should be the layer-normalised mean of the 4 x 4 tokens of that block: keep cells row-major, [row * 4 + column]"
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
    # The prediction is a residual: with the output layer zeroed, the next latent is the current one.
    zeroed = ACPredictor(width=8, d_model=32, depth=1, heads=2, cells=4).eval()
    with t.no_grad():
        zeroed.out.weight.zero_()
        zeroed.out.bias.zero_()
    assert t.allclose(zeroed(z, a), z, atol=1e-6), "predict the change: the output is z + out(h), so zeroing the output layer must return z unchanged"
    # Row i of the batch depends only on row i.
    assert t.allclose(model(z, a)[1], model(z[1:2], a[1:2])[0], atol=1e-5), "samples in a batch must not mix"
    _ok("test_ac_predictor")


def test_ac_loss(ac_loss: Callable) -> None:
    # A model that is exactly right: next latent = latent + 0.3 * action. Its loss is zero with or without the rollout term.
    act = t.rand(2, 3, 1).expand(2, 3, 3).contiguous()  # positive actions in [0, 1]
    z = t.zeros(2, 4, 3)
    for k in range(3):
        z[:, k + 1] = z[:, k] + 0.3 * act[:, k]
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
    order = imagine(model, z0, actions.flip(2))
    assert t.allclose(order, expected, atol=1e-5), "(the toy model's moves commute, so order is not tested here)"
    # The starting latent is shared across the N candidates of one problem, not across problems.
    assert not t.allclose(out[0], out[1]), "different problems start from different latents"
    # The model sees the unclipped action: planning clips them itself.
    _ok("test_imagine")


def test_goal_cost(goal_cost: Callable) -> None:
    pred = t.tensor([[[[0.0, 1.0], [2.0, 2.0]], [[1.0, 1.0], [1.0, 1.0]]]])  # [B=1, N=2, cells=2, width=2]
    goal = t.tensor([[[1.0, 1.0], [1.0, 3.0]]])  # [B=1, cells=2, width=2]
    cost = goal_cost(pred, goal)
    assert cost.shape == (1, 2), f"one cost per candidate: (B, N) = (1, 2), got {tuple(cost.shape)}"
    assert t.allclose(cost, t.tensor([[(1 + 0 + 1 + 1) / 4, (0 + 0 + 0 + 2) / 4]])), f"the cost is the mean absolute difference over cells and width: [[0.75, 0.5]], got {cost.tolist()}"
    squared = ((pred - goal[:, None]) ** 2).mean((-2, -1))
    assert not t.allclose(cost, squared), "use the L1 distance, the same norm the predictor is trained with"
    _ok("test_goal_cost")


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
    # Wrong variant: keeping the most expensive elites moves away from the goal.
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
    assert mpc_err < 0.1, f"re-planning from the real arm each step corrects a wrong gain: expected error < 0.1, got {mpc_err:.3f}"
    assert open_err > 0.2, f"an open-loop plan made with the wrong gain should miss by more than 0.2, got {open_err:.3f}: plan once, then execute the whole plan without looking"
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
    _ok("test_fit_probe")
