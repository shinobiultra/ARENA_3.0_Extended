"""14.3's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
import torch as t
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "chapter14_jepa_world_models" / "exercises"):
    if str(path) not in sys.path:
        sys.path.append(str(path))

MODULE = "chapter14_jepa_world_models.exercises.part3_action_conditioned_planning"
tests = importlib.import_module(MODULE + ".tests")
utils = importlib.import_module(MODULE + ".utils")
S = importlib.import_module(MODULE + ".solutions")


def fails(test, wrong, *args):
    with pytest.raises(AssertionError):
        test(wrong, *args)


@pytest.mark.parametrize(
    "name, fn",
    [
        ("test_forward_kinematics", S.forward_kinematics),
        ("test_arm_step", S.arm_step),
        ("test_collect_rollouts", S.collect_rollouts),
        ("test_encode_frames", S.encode_frames),
        ("test_ac_predictor", S.ACPredictor),
        ("test_ac_loss", S.ac_loss),
        ("test_imagine", S.imagine),
        ("test_goal_cost", S.goal_cost),
        ("test_select_elites", S.select_elites),
        ("test_cem_plan", S.cem_plan),
        ("test_run_planner", S.run_planner),
        ("test_fit_probe", S.fit_probe),
        ("test_action_jacobian", S.action_jacobian),
        ("test_jacobian_overlap", S.jacobian_overlap),
    ],
)
def test_solutions_pass(name, fn):
    getattr(tests, name)(fn)


# ---- wrong variants ----------------------------------------------------------------------------------------------------


def test_forearm_angle_alone_fails():
    def wrong(theta):
        elbow, hand = S.forward_kinematics(theta)
        base = t.tensor(utils.BASE)
        return elbow, elbow + utils.LINK2 * t.stack([theta[..., 1].cos(), theta[..., 1].sin()], -1)

    fails(tests.test_forward_kinematics, wrong)


def test_arm_step_without_action_clip_or_limits_fails():
    fails(tests.test_arm_step, lambda theta, action, gain=1.0: theta + gain * utils.MAX_STEP * action)
    fails(tests.test_arm_step, lambda theta, action, gain=1.0: utils.clip_theta(theta + utils.MAX_STEP * action.clamp(-1, 1)))  # ignores the gain


def test_collect_rollouts_with_gain_in_the_blob_fails():
    def wrong(n, steps, seed, drift=1.0, gain=1.0):
        return S.collect_rollouts(n, steps, seed, drift=drift * gain, gain=gain)

    fails(tests.test_collect_rollouts, wrong)


def test_encode_frames_single_frame_or_unnormalised_cells_fails():
    def one_frame(encode, frames, mean, std, device="cpu", dtype=t.float32, batch_size=96):
        return S.encode_frames(lambda clips: encode(clips[:, :1].expand(-1, 2, -1, -1, -1) * 1.0), frames, mean, std, device, dtype, batch_size)

    def no_norm(encode, frames, mean, std, device="cpu", dtype=t.float32, batch_size=96):
        return S.encode_frames(encode, frames, (0, 0, 0), (1, 1, 1), device, dtype, batch_size)

    fails(tests.test_encode_frames, no_norm)

    def no_layer_norm(encode, frames, mean, std, device="cpu", dtype=t.float32, batch_size=96):
        return S.encode_frames(lambda clips: encode(clips) * 1.0, frames, mean, std, device, dtype, batch_size) * 2.0

    fails(tests.test_encode_frames, no_layer_norm)


def test_predictor_that_ignores_the_action_or_is_not_residual_fails():
    class Blind(S.ACPredictor):
        def forward(self, z, a):
            return super().forward(z, a * 0)

    class NotResidual(S.ACPredictor):
        def forward(self, z, a):
            return super().forward(z, a) - z

    fails(tests.test_ac_predictor, Blind)
    fails(tests.test_ac_predictor, NotResidual)


def test_loss_without_feedback_fails():
    def teacher_twice(model, z, act, use_rollout=True):
        return S.ac_loss(model, z, act, use_rollout=False) * (2 if use_rollout else 1)

    fails(tests.test_ac_loss, teacher_twice)
    fails(tests.test_ac_loss, lambda model, z, act, use_rollout=True: S.ac_loss(model, z, act, use_rollout=False))


def test_imagine_that_forgets_feedback_fails():
    def wrong(model, z0, actions):
        B, N, H = actions.shape[:3]
        z = z0[:, None].expand(B, N, *z0.shape[1:])
        return model(z.reshape(B * N, *z0.shape[1:]), actions[:, :, 0].reshape(B * N, -1)).reshape(B, N, *z0.shape[1:])

    fails(tests.test_imagine, wrong)


def test_squared_cost_fails():
    fails(tests.test_goal_cost, lambda z_pred, z_goal: ((z_pred - z_goal[:, None]) ** 2).flatten(2).mean(-1))


def test_elites_with_highest_cost_fails():
    fails(tests.test_select_elites, lambda actions, cost, k: S.select_elites(actions, -cost, k))


def test_cem_without_clipping_or_with_worst_elites_fails():
    def worst(model, z0, z_goal, horizon, iterations, n_samples, n_elites, generator):
        class Flip(nn.Module):
            def forward(self, z, a):
                return model(z, a)

        mean = t.zeros(z0.shape[0], horizon, 2)
        std = t.full_like(mean, 0.6)
        for _ in range(iterations):
            noise = t.randn(z0.shape[0], n_samples, horizon, 2, generator=generator)
            actions = (mean[:, None] + std[:, None] * noise).clamp(-1, 1)
            cost = S.goal_cost(S.imagine(model, z0, actions), z_goal)
            elites = S.select_elites(actions, -cost, n_elites)
            mean, std = elites.mean(1), elites.std(1) + 0.05
        return mean

    fails(tests.test_cem_plan, worst)
    fails(tests.test_cem_plan, lambda model, z0, z_goal, horizon, iterations, n_samples, n_elites, generator: S.cem_plan(model, z0, z_goal, horizon, 0, n_samples, n_elites, generator))


def test_open_loop_posing_as_receding_fails():
    def wrong(model, latent, theta0, blob0, vel0, goal_latent, mode, *args, **kwargs):
        return S.run_planner(model, latent, theta0, blob0, vel0, goal_latent, "open", *args, **kwargs)

    fails(tests.test_run_planner, wrong)


def test_probe_without_centering_fails():
    def wrong(x, y, ridge):
        n = len(x)
        w = x.T @ t.linalg.solve(x @ x.T + ridge * n * t.eye(n), y)
        return w, y.mean() - x.mean(0) @ w

    fails(tests.test_fit_probe, wrong)


def test_jacobian_wrong_axis_or_overlap_without_orthonormalising_fails():
    fails(tests.test_action_jacobian, lambda model, z, a0: S.action_jacobian(model, z, a0).T)

    def raw(J, w):
        return float((J @ w).norm() / (w.norm() * J.norm()))

    fails(tests.test_jacobian_overlap, raw)
