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
        ("test_cost_landscape", S.cost_landscape),
        ("test_landscape_comparison", S.landscape_comparison),
        ("test_select_elites", S.select_elites),
        ("test_cem_plan", S.cem_plan),
        ("test_run_planner", S.run_planner),
        ("test_read_angles", S.read_angles),
        ("test_rule_action", S.rule_action),
        ("test_read_angles_without_red", S.read_angles_without_red),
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


def test_encode_frames_single_frame_reversed_or_unnormalised_fails():
    def single_frame(encode, frames, mean, std, device="cpu", dtype=t.float32, batch_size=96):
        out = []
        for i in range(0, len(frames), batch_size):
            batch = F.interpolate(frames[i : i + batch_size].to(device=device, dtype=dtype), size=256, mode="bilinear", align_corners=False)
            clip = ((batch - t.tensor(mean).view(1, 3, 1, 1)) / t.tensor(std).view(1, 3, 1, 1))[:, None]
            tokens = encode(clip.expand(-1, 2, -1, -1, -1)[:, :1]).float()
            cells = F.adaptive_avg_pool2d(tokens.reshape(len(batch), 16, 16, -1).permute(0, 3, 1, 2), 4).flatten(2).transpose(1, 2)
            out.append(F.layer_norm(cells, cells.shape[-1:]).cpu())
        return t.cat(out)

    fails(tests.test_encode_frames, single_frame)
    fails(tests.test_encode_frames, lambda encode, frames, *args, **kw: S.encode_frames(encode, frames, *args, **kw).flip(0))
    fails(tests.test_encode_frames, lambda encode, frames, mean, std, *args, **kw: S.encode_frames(encode, frames, (0, 0, 0), (1, 1, 1), *args, **kw))
    fails(tests.test_encode_frames, lambda encode, frames, *args, **kw: S.encode_frames(encode, frames.flip(0), *args, **kw))

    def no_layer_norm(encode, frames, mean, std, device="cpu", dtype=t.float32, batch_size=96):
        return S.encode_frames(encode, frames, mean, std, device, dtype, batch_size) * 2.0

    fails(tests.test_encode_frames, no_layer_norm)


def test_collect_rollouts_ignoring_the_seed_fails():
    fails(tests.test_collect_rollouts, lambda n, steps, seed, drift=1.0, gain=1.0: S.collect_rollouts(n, steps, 0, drift, gain))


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


def test_loss_returned_as_a_number_fails():
    fails(tests.test_ac_loss, lambda model, z, act, use_rollout=True: S.ac_loss(model, z, act, use_rollout).item())


def test_imagine_that_forgets_feedback_fails():
    def wrong(model, z0, actions):
        B, N, H = actions.shape[:3]
        z = z0[:, None].expand(B, N, *z0.shape[1:])
        return model(z.reshape(B * N, *z0.shape[1:]), actions[:, :, 0].reshape(B * N, -1)).reshape(B, N, *z0.shape[1:])

    fails(tests.test_imagine, wrong)


def test_imagine_with_reversed_actions_fails():
    fails(tests.test_imagine, lambda model, z0, actions: S.imagine(model, z0, actions.flip(2)))


def test_scoring_every_problem_against_the_first_goal_fails():
    fails(tests.test_goal_cost, lambda z_pred, z_goal: S.goal_cost(z_pred, z_goal[:1].expand_as(z_goal)))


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


def test_cem_with_fixed_variance_fails():
    def fixed(model, z0, z_goal, horizon, iterations, n_samples, n_elites, generator):
        mean = t.zeros(z0.shape[0], horizon, 2)
        for _ in range(iterations):
            noise = t.randn(z0.shape[0], n_samples, horizon, 2, generator=generator)
            actions = (mean[:, None] + 0.6 * noise).clamp(-1, 1)
            cost = S.goal_cost(S.imagine(model, z0, actions), z_goal)
            mean = S.select_elites(actions, cost, n_elites).mean(1)
        return mean

    fails(tests.test_cem_plan, fixed)


def test_cem_with_sample_standard_deviation_of_one_elite_fails():
    def sample_std(model, z0, z_goal, horizon, iterations, n_samples, n_elites, generator):
        mean = t.zeros(z0.shape[0], horizon, 2)
        std = t.full_like(mean, 0.6)
        for _ in range(iterations):
            noise = t.randn(z0.shape[0], n_samples, horizon, 2, generator=generator)
            actions = (mean[:, None] + std[:, None] * noise).clamp(-1, 1)
            cost = S.goal_cost(S.imagine(model, z0, actions), z_goal)
            elites = S.select_elites(actions, cost, n_elites)
            mean, std = elites.mean(1), elites.std(1) + 0.05
        return mean

    fails(tests.test_cem_plan, sample_std)


def test_run_planner_without_blob_drift_fails():
    def frozen_blob(model, latent, theta0, blob0, vel0, goal_latent, mode, *args, **kwargs):
        return S.run_planner(model, latent, theta0, blob0, vel0 * 0, goal_latent, mode, *args, **kwargs)

    fails(tests.test_run_planner, frozen_blob)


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


def test_overlap_through_qr_of_a_rank_deficient_jacobian_fails():
    def qr_overlap(J, w):
        q, _ = t.linalg.qr(J.T)
        return float((q.T @ w).norm() / w.norm())

    fails(tests.test_jacobian_overlap, qr_overlap)




def test_forearm_always_horizontal_fails():
    def wrong(theta):
        elbow, _ = S.forward_kinematics(theta)
        return elbow, elbow + t.tensor([utils.LINK2, 0.0], dtype=elbow.dtype)

    fails(tests.test_forward_kinematics, wrong)


def test_both_joints_given_the_same_action_fails():
    def wrong(n, steps, seed, drift=1.0, gain=1.0):
        data = S.collect_rollouts(n, steps, seed, drift=drift, gain=gain)
        act = data["act"][..., :1].expand(-1, -1, 2).clone()
        theta = [data["theta"][:, 0]]
        for k in range(steps):
            theta.append(S.arm_step(theta[-1], act[:, k], gain))
        return {**data, "theta": t.stack(theta, 1), "act": act}

    fails(tests.test_collect_rollouts, wrong)


def test_predictor_ignoring_its_cells_fails():
    class Deaf(S.ACPredictor):
        def forward(self, z, a):
            return z + super().forward(z * 0, a)

    fails(tests.test_ac_predictor, Deaf)


def test_predictor_dropping_the_last_cell_instead_of_the_action_token_fails():
    class Shifted(S.ACPredictor):
        def forward(self, z, a):
            h = t.cat([self.action(a)[:, None], self.inp(z) + self.pos], dim=1)
            return z + self.out(self.norm(self.blocks(h))[:, :-1])

    fails(tests.test_ac_predictor, Shifted)


def test_detached_rollout_loss_fails():
    def wrong(model, z, act, use_rollout=True):
        teacher = S.ac_loss(model, z, act, use_rollout=False)
        return teacher + (S.ac_loss(model, z, act, use_rollout) - teacher).detach()

    fails(tests.test_ac_loss, wrong)


def _cem(score=None, result=None, noise_generator=True, spread=None, start=0.6):
    def cem(model, z0, z_goal, horizon, iterations, n_samples, n_elites, generator):
        mean = t.zeros(z0.shape[0], horizon, 2)
        std = t.full_like(mean, start)
        for _ in range(iterations):
            noise = t.randn(z0.shape[0], n_samples, horizon, 2, generator=generator if noise_generator else None)
            actions = (mean[:, None] + std[:, None] * noise).clamp(-1, 1)
            goal = z_goal[:1].expand_as(z_goal) if score == "first goal" else z_goal
            elites = S.select_elites(actions, S.goal_cost(S.imagine(model, z0, actions), goal), n_elites)
            mean = elites.mean(1)
            std = std * 0.7 + 0.05 if spread == "decay" else elites.std(1, correction=0) + 0.05
        if result == "best elite":
            return elites[:, 0]
        return mean[:1].expand_as(mean) if result == "first problem" else mean

    return cem


def test_cem_scoring_against_the_first_goal_fails():
    fails(tests.test_cem_plan, _cem(score="first goal"))


def test_cem_returning_the_first_plan_fails():
    fails(tests.test_cem_plan, _cem(result="first problem"))


def test_cem_ignoring_its_generator_fails():
    fails(tests.test_cem_plan, _cem(noise_generator=False))


def test_cem_with_decaying_instead_of_elite_spread_fails():
    fails(tests.test_cem_plan, _cem(spread="decay"))


def _planner(open_action=None, receding_horizon=None, receding_index=0):
    def run_planner(model, latent, theta0, blob0, vel0, goal_latent, mode, horizon, iterations, n_samples, n_elites, steps, gain, generator):
        theta, blob, vel = theta0.clone(), blob0.clone(), vel0.clone()
        path = [theta]
        if mode == "open":
            plan = S.cem_plan(model, latent(theta, blob), goal_latent, steps, iterations, n_samples, n_elites, generator)
        for k in range(steps):
            if mode == "receding":
                h = receding_horizon or min(horizon, steps - k)
                action = S.cem_plan(model, latent(theta, blob), goal_latent, h, iterations, n_samples, n_elites, generator)[:, receding_index]
            else:
                action = plan[:, k] if open_action != "zero" else plan[:, k] * 0
            theta = S.arm_step(theta, action, gain)
            blob, vel = utils.drift_blob(blob, vel)
            path.append(theta)
        return t.stack(path, 1)

    return run_planner


def test_open_loop_executing_zeros_fails():
    fails(tests.test_run_planner, _planner(open_action="zero"))


def test_receding_planner_that_looks_one_step_ahead_fails():
    fails(tests.test_run_planner, _planner(receding_horizon=1))


def test_receding_planner_executing_the_last_action_fails():
    fails(tests.test_run_planner, _planner(receding_index=-1))


def test_jacobian_always_at_zero_fails():
    fails(tests.test_action_jacobian, lambda model, z, a0: S.action_jacobian(model, z, a0 * 0))


def test_ridge_without_the_factor_n_fails():
    def wrong(x, y, ridge):  # the textbook primal with lambda * I instead of lambda * n * I
        xc, yc = x - x.mean(0), y - y.mean()
        w = t.linalg.solve(xc.T @ xc + ridge * t.eye(x.shape[1]), xc.T @ yc)
        return w, y.mean() - x.mean(0) @ w

    fails(tests.test_fit_probe, wrong)


def test_arm_step_clipping_the_gain_times_the_action_fails():
    fails(tests.test_arm_step, lambda theta, action, gain=1.0: utils.clip_theta(theta + utils.MAX_STEP * (gain * action).clamp(-1, 1)))


def test_cem_starting_with_standard_deviation_one_fails():
    fails(tests.test_cem_plan, _cem(start=1.0))


def test_cem_returning_the_best_elite_fails():
    fails(tests.test_cem_plan, _cem(result="best elite"))


def test_predictor_without_its_last_norm_fails():
    class NoNorm(S.ACPredictor):
        def forward(self, z, a):
            h = t.cat([self.action(a)[:, None], self.inp(z) + self.pos], dim=1)
            return z + self.out(self.blocks(h)[:, 1:])

    fails(tests.test_ac_predictor, NoNorm)


# ---- variants that an earlier version of the tests accepted --------------------------------------------------------------


def test_blob_pushed_by_the_action_fails():
    def wrong(n, steps, seed, drift=1.0, gain=1.0):
        data = S.collect_rollouts(n, steps, seed, drift=drift, gain=gain)
        push = t.cat([t.zeros(n, 1, 2), 0.01 * data["act"].cumsum(1)], 1)
        return {**data, "blob": data["blob"] + push}

    fails(tests.test_collect_rollouts, wrong)


@pytest.mark.parametrize("joint", [0, 1])
def test_predictor_ignoring_one_joint_fails(joint):
    class OneJoint(S.ACPredictor):
        def forward(self, z, a):
            mask = t.ones(2)
            mask[joint] = 0
            return super().forward(z, a * mask)

    fails(tests.test_ac_predictor, OneJoint)


def test_predictor_with_a_detached_action_fails():
    class Detached(S.ACPredictor):
        def forward(self, z, a):
            return super().forward(z, a.detach())

    fails(tests.test_ac_predictor, Detached)


def _loss(reduce, from_zero=False):
    def ac_loss(model, z, act, use_rollout=True):
        steps = act.shape[1]
        total = sum(reduce(model(z[:, k], act[:, k]) - z[:, k + 1]) for k in range(steps)) / steps
        if use_rollout:
            zh = z[:, 0] * 0 if from_zero else z[:, 0]
            for k in range(steps):
                zh = model(zh, act[:, k])
                total = total + reduce(zh - z[:, k + 1]) / steps
        return total

    return ac_loss


def test_loss_as_the_absolute_value_of_the_mean_error_fails():
    fails(tests.test_ac_loss, _loss(lambda e: e.mean().abs()))


def test_loss_with_a_rollout_from_zero_fails():
    fails(tests.test_ac_loss, _loss(lambda e: e.abs().mean(), from_zero=True))


def test_cem_with_its_own_generator_seeded_at_zero_fails():
    def wrong(model, z0, z_goal, horizon, iterations, n_samples, n_elites, generator):
        return S.cem_plan(model, z0, z_goal, horizon, iterations, n_samples, n_elites, t.Generator().manual_seed(0))

    fails(tests.test_cem_plan, wrong)


def test_jacobian_at_a_zero_latent_fails():
    fails(tests.test_action_jacobian, lambda model, z, a0: S.action_jacobian(model, z * 0, a0))


# ---- the cost landscape and its two controls


def landscape_pose_by_pose(model, latent, theta, blob, goal_blob, shifts, actions):
    """A correct solution written another way: one pose, one goal and one action at a time."""
    grids = t.zeros(len(theta), len(actions), len(shifts))
    for b in range(len(theta)):
        z0 = latent(theta[b : b + 1], blob[b : b + 1])
        for j, shift in enumerate(shifts):
            goal = latent(theta[b : b + 1] + t.tensor([[float(shift), 0.0]]), goal_blob[b : b + 1])
            for i, action in enumerate(actions):
                grids[b, i, j] = (model(z0, t.tensor([[float(action), 0.0]])) - goal).abs().mean()
    return grids


def test_landscape_written_with_loops_passes():
    tests.test_cost_landscape(landscape_pose_by_pose)


WRONG_LANDSCAPES = {
    "transposed": lambda g, *a: g(*a).transpose(1, 2),
    "averaged over poses": lambda g, *a: g(*a).mean(0),
    "first pose for all": lambda g, *a: g(*a)[:1].expand(len(a[2]), -1, -1),
    "column minimum removed": lambda g, *a: g(*a) - g(*a).amin(1, keepdim=True),
    "start and goal blobs swapped": lambda g, m, latent, theta, blob, goal_blob, shifts, actions: g(m, latent, theta, goal_blob, blob, shifts, actions),
    "goal keeps the start blob": lambda g, m, latent, theta, blob, goal_blob, shifts, actions: g(m, latent, theta, blob, blob, shifts, actions),
    "goal turned the other way": lambda g, m, latent, theta, blob, goal_blob, shifts, actions: g(m, latent, theta, blob, goal_blob, -shifts, actions),
}


@pytest.mark.parametrize("name", WRONG_LANDSCAPES)
def test_wrong_landscapes_fail(name):
    fails(tests.test_cost_landscape, lambda *a: WRONG_LANDSCAPES[name](S.cost_landscape, *a))


@pytest.mark.parametrize("name", ["twin on the moved blob", "blob moved in both pictures", "twin twice", "moved blob missing"])
def test_wrong_landscape_controls_fail(name):
    def wrong(model, twin, latent, theta, blob, moved_blob, shifts, actions):
        grid = lambda m, start, goal: S.cost_landscape(m, latent, theta, start, goal, shifts, actions)
        out = {"learned predictor": grid(model, blob, blob), "shuffled-action predictor": grid(twin, blob, blob), "learned, goal blob moved": grid(model, blob, moved_blob)}
        if name == "twin on the moved blob":
            out["shuffled-action predictor"] = grid(twin, blob, moved_blob)
        elif name == "blob moved in both pictures":
            out["learned, goal blob moved"] = grid(model, moved_blob, moved_blob)
        elif name == "twin twice":
            out["learned, goal blob moved"] = grid(twin, blob, moved_blob)
        else:
            del out["learned, goal blob moved"]
        return out

    fails(tests.test_landscape_comparison, wrong)


# The wrong solutions that Astra's review and the student walk of 27 December found passing.


@pytest.mark.parametrize("coordinate", [0, 1])
def test_one_action_coordinate_copied_to_both_joints_fails(coordinate):
    copied = lambda a: a[..., [coordinate, coordinate]]
    fails(tests.test_ac_loss, lambda model, z, act, use_rollout=True: S.ac_loss(model, z, copied(act), use_rollout))
    fails(tests.test_imagine, lambda model, z0, actions: S.imagine(model, z0, copied(actions)))


def test_vectorised_loss_that_flattens_batch_and_time_passes():
    def loss(model, z, act, use_rollout=True):
        R = act.shape[1]
        out = (model(z[:, :-1].reshape(-1, *z.shape[2:]), act.reshape(-1, 2)) - z[:, 1:].reshape(-1, *z.shape[2:])).abs().mean()
        if use_rollout:
            state = z[:, 0]
            for k in range(R):
                state = model(state, act[:, k])
                out = out + (state - z[:, k + 1]).abs().mean() / R
        return out

    tests.test_ac_loss(loss)


def test_candidates_shared_across_problems_fail():
    fails(tests.test_imagine, lambda model, z0, actions: S.imagine(model, z0, actions[:1].expand_as(actions)))

    def shared_noise(model, z0, z_goal, horizon, iterations, n_samples, n_elites, generator):
        mean, std = z0.new_zeros(len(z0), horizon, 2), z0.new_full((len(z0), horizon, 2), 0.6)
        for _ in range(iterations):
            noise = t.randn(1, n_samples, horizon, 2, generator=generator)
            actions = (mean[:, None] + std[:, None] * noise).clamp(-1, 1)
            elites = S.select_elites(actions, S.goal_cost(S.imagine(model, z0, actions), z_goal), n_elites)
            mean, std = elites.mean(1), elites.std(1, correction=0) + 0.05
        return mean

    fails(tests.test_cem_plan, shared_noise)


def test_planning_from_the_simulators_angles_fails():
    fails(tests.test_run_planner, lambda model, latent, *a, **k: S.run_planner(model, lambda theta, blob: (latent(theta, blob), theta)[1], *a, **k))


@pytest.mark.parametrize("fixed", [0.5, 1.0])
def test_planner_with_a_hard_coded_gain_fails(fixed):
    def wrong(model, latent, theta0, blob0, vel0, goal, mode, horizon, iterations, n_samples, n_elites, steps, gain, generator):
        return S.run_planner(model, latent, theta0, blob0, vel0, goal, mode, horizon, iterations, n_samples, n_elites, steps, fixed, generator)

    fails(tests.test_run_planner, wrong)


def test_clipped_gaussian_actions_fail():
    def wrong(n, steps, seed, drift=1.0, gain=1.0):
        data = S.collect_rollouts(n, steps, seed, drift, gain)
        act = (0.5 * t.randn(n, steps, 2, generator=t.Generator().manual_seed(seed))).clamp(-1, 1)
        theta = [data["theta"][:, 0]]
        for k in range(steps):
            theta.append(S.arm_step(theta[-1], act[:, k], gain))
        return data | {"act": act, "theta": t.stack(theta, 1)}

    fails(tests.test_collect_rollouts, wrong)


def test_overlap_with_an_absolute_threshold_fails():
    def wrong(J, w):
        u, s, _ = t.linalg.svd(J.T, full_matrices=False)
        return float((u[:, s > 1e-4].T @ w).norm() / w.norm())

    fails(tests.test_jacobian_overlap, wrong)


# The hand-written rule.


def read_angles_with_complex_numbers(pictures):
    """A correct solution written another way."""
    red, blue, green = (t.view_as_complex(utils.colour_centre(pictures, c)) for c in (*utils.ARM_COLORS, utils.HAND_COLOR))
    upper, fore = red - complex(*utils.BASE), green - blue
    return t.stack([upper.angle(), (fore * upper.conj()).angle()], -1)


def test_rule_written_with_complex_numbers_passes():
    tests.test_read_angles(read_angles_with_complex_numbers)


def test_wrong_angle_readings_fail():
    def raw(pictures, wrap=True, flip=1.0, relative=True):
        red, blue, green = (utils.colour_centre(pictures, c) for c in (*utils.ARM_COLORS, utils.HAND_COLOR))
        upper, fore = red - t.tensor(utils.BASE), green - blue
        shoulder = t.atan2(flip * upper[:, 1], upper[:, 0])
        elbow = t.atan2(flip * fore[:, 1], fore[:, 0]) - (shoulder if relative else 0)
        return t.stack([shoulder, t.atan2(elbow.sin(), elbow.cos()) if wrap else elbow], -1)

    tests.test_read_angles(raw)
    fails(tests.test_read_angles, S.read_angles_without_red)  # right angles, but not the rule that the lesson's comparisons are about
    for option in ({"wrap": False}, {"flip": -1.0}, {"relative": False}):
        fails(tests.test_read_angles, lambda pictures: raw(pictures, **option))


def test_wrong_rule_actions_fail():
    gap = lambda now, goal: S.read_angles(goal) - S.read_angles(now)
    fails(tests.test_rule_action, lambda now, goal: gap(now, goal) / utils.MAX_STEP)
    fails(tests.test_rule_action, lambda now, goal: gap(now, goal).clamp(-1, 1))
    fails(tests.test_rule_action, lambda now, goal: -(gap(now, goal) / utils.MAX_STEP).clamp(-1, 1))
    fails(tests.test_rule_action, lambda now, goal: gap(now, goal).sign())
    # These passed until the second review: the wrong step size, a soft clip, one scale for both joints, elbows cut off at the range of the start poses.
    fails(tests.test_rule_action, lambda now, goal: (gap(now, goal) / 0.39).clamp(-1, 1))
    fails(tests.test_rule_action, lambda now, goal: (gap(now, goal) / utils.MAX_STEP).tanh())
    fails(tests.test_rule_action, lambda now, goal: gap(now, goal) / utils.MAX_STEP / (gap(now, goal) / utils.MAX_STEP).abs().amax(-1, keepdim=True).clamp(min=1))
    cut = lambda pictures: S.read_angles(pictures).clamp(t.tensor([-4.0, -1.6]), t.tensor([4.0, 1.6]))
    fails(tests.test_rule_action, lambda now, goal: ((cut(goal) - cut(now)) / utils.MAX_STEP).clamp(-1, 1))


def test_rule_without_red_also_passes_the_action_test():
    read = S.read_angles_without_red
    tests.test_rule_action(lambda now, goal: ((read(goal) - read(now)) / utils.MAX_STEP).clamp(-1, 1))


def test_wrong_readings_without_red_fail():
    def raw(pictures, length=utils.LINK2, sign=-1.0, wrap=True):
        blue, green = (utils.colour_centre(pictures, c) for c in (utils.ARM_COLORS[1], utils.HAND_COLOR))
        fore = (green - blue) / (green - blue).norm(dim=-1, keepdim=True)
        upper = green + sign * length * fore - t.tensor(utils.BASE)
        shoulder = t.atan2(upper[:, 1], upper[:, 0])
        elbow = t.atan2(fore[:, 1], fore[:, 0]) - shoulder
        return t.stack([shoulder, t.atan2(elbow.sin(), elbow.cos()) if wrap else elbow], -1)

    tests.test_read_angles_without_red(raw)
    fails(tests.test_read_angles_without_red, S.read_angles)
    for option in ({"length": utils.LINK1}, {"length": 0.0}, {"sign": 1.0}, {"wrap": False}):
        fails(tests.test_read_angles_without_red, lambda pictures: raw(pictures, **option))


def test_encoding_all_pictures_at_once_fails():
    fails(tests.test_encode_frames, lambda encode, frames, *args, batch_size=64, **kwargs: S.encode_frames(encode, frames, *args, batch_size=len(frames), **kwargs))


def test_imagine_for_flat_latents_only_fails():
    def wrong(model, z0, actions):
        B, N, H = actions.shape[:3]
        z = z0.reshape(B, -1).repeat_interleave(N, 0)
        for h in range(H):
            z = model(z.reshape(B * N, *z0.shape[1:]), actions[:, :, h].reshape(B * N, -1)).flatten(1)
        return z.reshape(B, N, -1)

    fails(tests.test_imagine, wrong)


def test_probe_that_solves_the_large_system_fails():
    def primal(x, y, ridge):
        xc, yc = x - x.mean(0), y - y.mean()
        w = t.linalg.solve(xc.T @ xc + ridge * len(x) * t.eye(x.shape[1]), xc.T @ yc)
        return w, y.mean() - x.mean(0) @ w

    fails(tests.test_fit_probe, primal)


def test_loss_that_computes_the_first_prediction_twice_passes():
    def loss(model, z, act, use_rollout=True):
        steps = act.shape[1]
        out = sum((model(z[:, k], act[:, k]) - z[:, k + 1]).abs().mean() for k in range(steps)) / steps
        state = z[:, 0]
        for k in range(steps if use_rollout else 0):
            state = model(state, act[:, k])
            out = out + (state - z[:, k + 1]).abs().mean() / steps
        return out

    tests.test_ac_loss(loss)


def test_imagine_one_candidate_at_a_time_fails():
    # The right numbers, but N times the model calls: planning would take many times longer.
    fails(tests.test_imagine, lambda model, z0, actions: t.cat([S.imagine(model, z0, actions[:, n : n + 1]) for n in range(actions.shape[1])], 1))


def test_cost_with_signed_errors_fails():
    fails(tests.test_goal_cost, lambda z_pred, z_goal: (z_pred - z_goal[:, None]).flatten(2).mean(-1).abs())


def test_elites_picked_with_the_first_problems_costs_fails():
    fails(tests.test_select_elites, lambda actions, cost, k: S.select_elites(actions, cost[:1].expand_as(cost), k))


def test_elites_taken_from_the_first_problem_fails():
    fails(tests.test_select_elites, lambda actions, cost, k: actions[0][cost.topk(k, largest=False).indices])


def test_probe_with_the_mean_of_y_as_its_bias_fails():
    fails(tests.test_fit_probe, lambda x, y, ridge: (S.fit_probe(x, y, ridge)[0], y.mean()))


def test_squared_overlap_fails():
    fails(tests.test_jacobian_overlap, lambda J, w: S.jacobian_overlap(J, w) ** 2)
