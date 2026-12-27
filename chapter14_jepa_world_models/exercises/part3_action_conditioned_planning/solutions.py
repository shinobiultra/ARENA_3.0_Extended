# %%


MAIN = __name__ == "__main__"

# %%

import copy
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from IPython import get_ipython
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from tqdm.auto import tqdm

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter14_jepa_world_models.exercises.part3_action_conditioned_planning import tests, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")

# %%

def forward_kinematics(theta: Tensor) -> tuple[Tensor, Tensor]:
    """Elbow and hand positions (each [..., 2]) of an arm with joint angles `theta` [..., 2]."""
    th1, th2 = theta[..., 0], theta[..., 1]
    base = t.tensor(utils.BASE, dtype=theta.dtype, device=theta.device)
    elbow = base + utils.LINK1 * t.stack([th1.cos(), th1.sin()], -1)
    hand = elbow + utils.LINK2 * t.stack([(th1 + th2).cos(), (th1 + th2).sin()], -1)
    return elbow, hand


def arm_step(theta: Tensor, action: Tensor, gain: float = 1.0) -> Tensor:
    """The arm's joint angles after one step of `action` [..., 2] at actuator gain `gain`."""
    return utils.clip_theta(theta + gain * utils.MAX_STEP * action.clamp(-1, 1))


if MAIN:
    tests.test_forward_kinematics(forward_kinematics)
    tests.test_arm_step(arm_step)

# %%

def render_state(theta: Tensor, blob: Tensor, size: int = 64) -> Tensor:
    """Draw the arm at `theta` [n, 2] over the blob at `blob` [n, 2]: [n, 3, size, size] pictures."""
    elbow, hand = forward_kinematics(theta)
    return utils.render_arm(elbow, hand, blob, size)

# %%

if MAIN:
    now_theta, now_blob = t.tensor([[-1.9, 0.9]]), t.tensor([[0.25, 0.75]])
    goal_frame = render_state(now_theta + t.tensor([[0.3, 0.0]]), t.tensor([[0.75, 0.75]]))[0]
    now_frame = render_state(now_theta, now_blob)[0]
    tries = [-1.0, -0.5, 0.0, 0.5, 1.0]
    outcomes = render_state(arm_step(now_theta.expand(5, 2), t.tensor([[a, 0.0] for a in tries])), now_blob.expand(5, 2))
    fig, axes = plt.subplots(1, 7, figsize=(13, 2.3))
    for ax, frame, title in zip(axes, [now_frame, goal_frame, *outcomes], ["now", "goal", *[f"action {a:g}" for a in tries]]):
        utils.show_frames(ax, frame, None if title in ("now", "goal") else goal_frame)
        ax.set_title(title, fontsize=10)
    fig.suptitle("Which action on joint 1 gets the arm to the goal? (the goal is drawn faintly over each outcome)", fontsize=11)
    fig.tight_layout()
    plt.show()

# %%

def collect_rollouts(n: int, steps: int, seed: int, drift: float = 1.0, gain: float = 1.0) -> dict[str, Tensor]:
    """Random-action trajectories of the arm, with the blob drifting alongside."""
    g = t.Generator().manual_seed(seed)
    theta = utils.random_theta(n, g)
    blob, vel = utils.random_blob(n, g, speed=drift)
    thetas, blobs, acts = [theta], [blob], []
    for _ in range(steps):
        action = t.rand(n, 2, generator=g) * 2 - 1
        theta = arm_step(theta, action, gain)
        blob, vel = utils.drift_blob(blob, vel)
        thetas.append(theta)
        blobs.append(blob)
        acts.append(action)
    return {"theta": t.stack(thetas, 1), "blob": t.stack(blobs, 1), "act": t.stack(acts, 1)}


if MAIN:
    tests.test_collect_rollouts(collect_rollouts)

# %%

if MAIN:
    demo = collect_rollouts(1, 7, seed=0)
    frames = render_state(demo["theta"][0], demo["blob"][0])
    fig, axes = plt.subplots(1, 8, figsize=(13, 1.9))
    for i, ax in enumerate(axes):
        utils.show_frames(ax, frames[i])
        ax.set_title(f"step {i}", fontsize=9)
    fig.suptitle("One random trajectory: the arm responds to the actions, the grey blob drifts by itself", fontsize=10)
    plt.show()

# %%

def encode_frames(encode, frames: Tensor, mean: tuple, std: tuple, device="cpu", dtype=t.float32, batch_size: int = 96) -> Tensor:
    """Frozen-encoder latents [n, 16, width] of pictures `frames` [n, 3, 64, 64] in [0, 1]."""
    mean_t = t.tensor(mean, device=device, dtype=dtype).view(1, 3, 1, 1)
    std_t = t.tensor(std, device=device, dtype=dtype).view(1, 3, 1, 1)
    out = []
    with t.no_grad():
        for i in range(0, len(frames), batch_size):
            batch = F.interpolate(frames[i : i + batch_size].to(device=device, dtype=dtype), size=256, mode="bilinear", align_corners=False)
            clip = ((batch - mean_t) / std_t)[:, None].expand(-1, 2, -1, -1, -1)
            tokens = encode(clip).float()
            grid = tokens.reshape(len(batch), 16, 16, -1).permute(0, 3, 1, 2)
            cells = F.adaptive_avg_pool2d(grid, 4).flatten(2).transpose(1, 2)
            out.append(F.layer_norm(cells, cells.shape[-1:]).cpu())
    return t.cat(out)


if MAIN:
    tests.test_encode_frames(encode_frames)

# %%

if MAIN:
    N_TRAIN, N_TEST, EPISODE_STEPS = 1500, 200, 8
    vjepa2 = utils.load_vjepa2(device)
    encoder = utils.vjepa2_encoder(vjepa2)
    
    
    def latent_of(theta: Tensor, blob: Tensor) -> Tensor:
        """Frozen-V-JEPA-2 latents [n, 16, 1024] (on the GPU, float32) of the arm at `theta` over the blob at `blob`."""
        z = encode_frames(encoder, render_state(theta, blob), utils.IMAGENET_MEAN, utils.IMAGENET_STD, device=device, dtype=t.float16)
        return z.to(device)
    
    
    def encode_dataset(data: dict[str, Tensor]) -> Tensor:
        n, steps1 = data["theta"].shape[:2]
        return latent_of(data["theta"].flatten(0, 1), data["blob"].flatten(0, 1)).reshape(n, steps1, 16, -1)
    
    
    start = time.perf_counter()
    train_data = collect_rollouts(N_TRAIN, EPISODE_STEPS, seed=0)
    test_data = collect_rollouts(N_TEST, EPISODE_STEPS, seed=1)
    z_train, z_test = encode_dataset(train_data).half(), encode_dataset(test_data).half()
    print(f"encoded {z_train.shape[0] * z_train.shape[1] + z_test.shape[0] * z_test.shape[1]} frames into latents of shape {tuple(z_train.shape[2:])} in {time.perf_counter() - start:.0f} s")

# %%

class ACPredictor(nn.Module):
    """Predicts the next frame's latent cells from the current ones and an action."""

    def __init__(self, width: int = 1024, d_model: int = 256, depth: int = 3, heads: int = 4, cells: int = 16):
        super().__init__()
        self.inp = nn.Linear(width, d_model)
        self.pos = nn.Parameter(t.randn(1, cells, d_model) * 0.02)
        self.action = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, 0.0, batch_first=True, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, width)

    def forward(self, z: Tensor, a: Tensor) -> Tensor:
        h = self.inp(z) + self.pos
        h = t.cat([self.action(a)[:, None], h], dim=1)
        h = self.norm(self.blocks(h))[:, 1:]
        return z + self.out(h)


if MAIN:
    tests.test_ac_predictor(ACPredictor)

# %%

def ac_loss(model: nn.Module, z: Tensor, act: Tensor, use_rollout: bool = True) -> Tensor:
    """Two terms, after V-JEPA 2-AC, on a batch of windows: teacher-forced L1, plus rollout L1 when `use_rollout`."""
    steps = act.shape[1]
    one_step = [model(z[:, k], act[:, k]) for k in range(steps)]
    teacher = sum(F.l1_loss(one_step[k], z[:, k + 1]) for k in range(steps)) / steps
    if not use_rollout:
        return teacher
    z_hat, rollout = one_step[0], F.l1_loss(one_step[0], z[:, 1])  # the rollout starts with the same prediction, so it isn't computed again
    for k in range(1, steps):
        z_hat = model(z_hat, act[:, k])
        rollout = rollout + F.l1_loss(z_hat, z[:, k + 1])
    return teacher + rollout / steps


if MAIN:
    tests.test_ac_loss(ac_loss)

# %%

if MAIN:
    def train_predictor(z: Tensor, act: Tensor, steps: int = 4000, use_rollout: bool = True, shuffle_actions: bool = False, seed: int = 0, window: int = 3, batch_size: int = 128, lr: float = 3e-4) -> ACPredictor:
        """Train an ACPredictor on windows of the latents `z` [n, T+1, 16, 1024] (GPU) and actions `act` [n, T, 2]."""
        t.manual_seed(seed)
        model = ACPredictor().to(device)
        opt = t.optim.AdamW(model.parameters(), lr, weight_decay=0.01)
        sched = t.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
        n, horizon = act.shape[:2]
        act = act.to(device)
        if shuffle_actions:
            order = t.randperm(n * horizon, generator=t.Generator().manual_seed(seed)).to(device)
            act = act.flatten(0, 1)[order].reshape(n, horizon, 2)
        generator = t.Generator(device=device).manual_seed(seed)
        steps_iter = tqdm(range(steps), desc="training", leave=False)
        for _ in steps_iter:
            rows = t.randint(0, n, (batch_size,), device=device, generator=generator)
            starts = t.randint(0, horizon - window + 1, (batch_size,), device=device, generator=generator)
            idx = starts[:, None] + t.arange(window + 1, device=device)
            loss = ac_loss(model, z[rows[:, None], idx].float(), act[rows[:, None], idx[:, :-1]], use_rollout)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            steps_iter.set_postfix(loss=f"{loss.item():.3f}")
        return model.eval()
    
    
    start = time.perf_counter()
    model = train_predictor(z_train, train_data["act"])
    print(f"learned predictor trained in {time.perf_counter() - start:.0f} s")
    start = time.perf_counter()
    model_shuffled = train_predictor(z_train, train_data["act"], shuffle_actions=True)
    print(f"shuffled-action predictor trained in {time.perf_counter() - start:.0f} s")

# %%

if MAIN:
    @t.no_grad()
    def one_step_errors(m: ACPredictor, z: Tensor, act: Tensor, wrong_action: bool = False) -> float:
        zc, zn, a = z[:, :-1].flatten(0, 1).float(), z[:, 1:].flatten(0, 1).float(), act.flatten(0, 1).to(device)
        if wrong_action:
            a = a[t.randperm(len(a), generator=t.Generator().manual_seed(0)).to(device)]
        return float(F.l1_loss(m(zc, a), zn))
    
    
    copy_error = float(F.l1_loss(z_test[:, :-1].float(), z_test[:, 1:].float()))
    step_rows = {
        "copy the current latent": copy_error,
        "learned, true action": one_step_errors(model, z_test, test_data["act"]),
        "learned, another transition's action": one_step_errors(model, z_test, test_data["act"], wrong_action=True),
        "shuffled-action predictor": one_step_errors(model_shuffled, z_test, test_data["act"]),
    }
    for name, value in step_rows.items():
        print(f"{name:<38} held-out one-step L1: {value:.4f}")

# %%

def imagine(model: nn.Module, z0: Tensor, actions: Tensor) -> Tensor:
    """Latents [B, N, ...] reached by applying the candidate `actions` [B, N, H, 2] from `z0` [B, ...]."""
    B, N, H = actions.shape[:3]
    z = z0[:, None].expand(B, N, *z0.shape[1:]).reshape(B * N, *z0.shape[1:])
    flat = actions.reshape(B * N, H, -1)
    for h in range(H):
        z = model(z, flat[:, h])
    return z.reshape(B, N, *z0.shape[1:])


def goal_cost(z_pred: Tensor, z_goal: Tensor) -> Tensor:
    """L1 distance [B, N] between each imagined latent and the goal latent of its problem."""
    return (z_pred - z_goal[:, None]).abs().flatten(2).mean(-1)


if MAIN:
    tests.test_imagine(imagine)
    tests.test_goal_cost(goal_cost)

# %%

def cost_landscape(model: nn.Module, latent, theta: Tensor, blob: Tensor, goal_blob: Tensor, shifts: Tensor, actions: Tensor) -> Tensor:
    """Predicted goal cost [n, len(actions), len(shifts)] of each one-step action on joint 1 against each goal offset of joint 1, for every start pose."""
    z0 = latent(theta, blob)
    candidates = t.zeros(len(theta), len(actions), 1, 2, device=z0.device)
    candidates[:, :, 0, 0] = actions.to(z0)
    grids = t.zeros(len(theta), len(actions), len(shifts))
    with t.no_grad():
        imagined = imagine(model, z0, candidates)
        for j, shift in enumerate(shifts.tolist()):
            goal = latent(theta + t.tensor([shift, 0.0]), goal_blob)
            grids[:, :, j] = goal_cost(imagined, goal).cpu()
    return grids


def landscape_comparison(model: nn.Module, twin: nn.Module, latent, theta: Tensor, blob: Tensor, moved_blob: Tensor, shifts: Tensor, actions: Tensor) -> dict[str, Tensor]:
    """The learned predictor's landscapes and their two controls, each of which changes one thing."""
    return {
        "learned predictor": cost_landscape(model, latent, theta, blob, blob, shifts, actions),
        "shuffled-action predictor": cost_landscape(twin, latent, theta, blob, blob, shifts, actions),
        "learned, goal blob moved": cost_landscape(model, latent, theta, blob, moved_blob, shifts, actions),
    }


if MAIN:
    tests.test_cost_landscape(cost_landscape)
    tests.test_landscape_comparison(landscape_comparison)

# %%

if MAIN:
    LANDSCAPE_SHIFTS = np.linspace(-0.3, 0.3, 33)  # how far the goal arm is turned from the start arm, joint 1
    LANDSCAPE_ACTIONS = np.linspace(-1, 1, 33)  # the candidate action on joint 1
    
    generator = t.Generator().manual_seed(11)
    landscape_theta = utils.random_theta(16, generator)
    landscape_theta[:, 0] = landscape_theta[:, 0].clamp(-2.2, -0.9)  # room to turn joint 1 by 0.3 radians either way
    landscape_blob, _ = utils.random_blob(16, generator)
    landscape_blob_moved = landscape_blob + t.tensor([0.3, 0.0]) * t.where(landscape_blob[:, :1] < 0.5, 1.0, -1.0)  # by 0.3 of the picture's width
    grids = landscape_comparison(
        model, model_shuffled, latent_of, landscape_theta, landscape_blob, landscape_blob_moved, t.tensor(LANDSCAPE_SHIFTS), t.tensor(LANDSCAPE_ACTIONS)
    )
    landscapes = {name: grid.double().mean(0).numpy() for name, grid in grids.items()}  # averaged over the 16 poses, for the picture
    utils.plot_cost_landscapes(landscapes, LANDSCAPE_SHIFTS, LANDSCAPE_ACTIONS, "How much worse than the best action is each action on joint 1?")
    plt.show()

# %%

if MAIN:
    IDEAL_ACTIONS = LANDSCAPE_SHIFTS / utils.MAX_STEP  # the action that turns joint 1 by exactly the goal's offset
    
    
    def tracking(grid: Tensor) -> tuple[float, float, float]:
        """How the cheapest action follows `IDEAL_ACTIONS`, for grids [n, actions, shifts]: the correlation and the mean gap of the averaged grid, and the mean gap when every pose picks its own cheapest action."""
        of_average, of_each = LANDSCAPE_ACTIONS[grid.double().mean(0).argmin(0).numpy()], LANDSCAPE_ACTIONS[grid.argmin(1).numpy()]
        return float(np.corrcoef(of_average, IDEAL_ACTIONS)[0, 1]), float(np.abs(of_average - IDEAL_ACTIONS).mean()), float(np.abs(of_each - IDEAL_ACTIONS).mean())
    
    
    misses = {name: tracking(grid)[2] for name, grid in grids.items()}
    utils.plot_cost_landscapes(landscapes, LANDSCAPE_SHIFTS, LANDSCAPE_ACTIONS, "Dashes: the action that really turns the arm to the goal. Dots: the action each predictor likes best", misses)
    plt.show()
    print(f"{'condition':<34}{'correlation':>13}{'gap of the average':>20}{'mean gap per pose':>19}{'cost range':>14}")
    for name, grid in grids.items():
        r, gap, gap_each = tracking(grid)
        print(f"{name:<34}{r:>13.2f}{gap:>20.2f}{gap_each:>19.2f}{f'{landscapes[name].min():.3f}-{landscapes[name].max():.3f}':>14}")
    print(f"{'always action 0':<34}{'':>13}{np.abs(IDEAL_ACTIONS).mean():>20.2f}{np.abs(IDEAL_ACTIONS).mean():>19.2f}")
    print("\nLatent distance between the start picture and the same arm with joint 1 turned a little (no predictor involved):")
    start_latent = latent_of(landscape_theta, landscape_blob)
    for turn in (0.005, 0.02, 0.05, 0.1, 0.2, 0.3):
        print(f"  turned by {turn:<5} rad: {float((latent_of(landscape_theta + t.tensor([turn, 0.0]), landscape_blob) - start_latent).abs().mean()):.3f}")

# %%

if MAIN:
    library = z_train.flatten(0, 1)  # the latents of all 13,500 training frames
    library_theta, library_blob = train_data["theta"].flatten(0, 1), train_data["blob"].flatten(0, 1)
    
    
    @t.no_grad()
    def nearest_training_frame(z: Tensor) -> Tensor:
        """For each latent of `z` [n, 16, 1024]: the index of the training frame whose latent is closest, in the L1 distance the planner uses."""
        flat = z.flatten(1).float()
        return t.cat([t.cdist(flat, chunk.flatten(1).float(), p=1) for chunk in library.split(1500)], 1).argmin(1).cpu()
    
    
    @t.no_grad()
    def imagined_path(m: ACPredictor, z0: Tensor, actions: Tensor) -> Tensor:
        """The latents [H + 1, 16, 1024] that a predictor passes through when it applies `actions` [H, 2] to the latent `z0` [1, 16, 1024]."""
        path = [z0]
        for action in actions.to(device):
            path.append(m(path[-1], action[None]))
        return t.cat(path)
    
    
    IMAGINED_START, IMAGINED_BLOB = t.tensor([[-2.3, 1.3]]), t.tensor([[0.25, 0.75]])
    IMAGINED_ACTIONS = t.tensor([[0.8, -0.6]] * 6)  # one row per step: (joint 1, joint 2)
    
    real_path = [IMAGINED_START]
    for action in IMAGINED_ACTIONS:
        real_path.append(arm_step(real_path[-1], action[None]))
    imagination = {"the real arm": render_state(t.cat(real_path), IMAGINED_BLOB.expand(len(real_path), 2))}
    for label, m in (("the learned\npredictor\nimagines", model), ("its shuffled\ntwin\nimagines", model_shuffled)):
        seen = nearest_training_frame(imagined_path(m, latent_of(IMAGINED_START, IMAGINED_BLOB), IMAGINED_ACTIONS))
        imagination[label] = render_state(library_theta[seen], library_blob[seen])
    utils.plot_imagination(imagination, "Same start, same six actions (faint: where the real arm is)")
    plt.show()

# %%

if MAIN:
    TURN_STEPS, TURN_SIZE = 3, 0.7
    
    
    @t.no_grad()
    def imagined_turns(joint: int, n: int = 60) -> dict[str, tuple[float, float]]:
        """Give `n` start poses two opposite commands on one joint. For the real end pictures and for every predictor: how far apart the two end poses are, and the mean absolute error of the end pose, in radians."""
        g = t.Generator().manual_seed(21)
        turn = TURN_STEPS * TURN_SIZE * utils.MAX_STEP
        theta, (blob, _) = utils.random_theta(n, g), utils.random_blob(n, g)
        low, high = (-2.6, -0.5) if joint == 0 else (-1.9, 1.9)  # poses the training data has many of
        theta[:, joint] = low + turn + t.rand(n, generator=g) * (high - low - 2 * turn)  # room to turn either way
        z0, true = latent_of(theta, blob), []
        ends: dict[str, list[Tensor]] = {"read from the real pictures": [], "learned predictor": [], "shuffled twin": [], "always the middle pose": []}
        for way in (1.0, -1.0):
            real, action = theta.clone(), t.zeros(n, 2)
            real[:, joint] += turn * way
            action[:, joint] = TURN_SIZE * way
            plan = action[:, None, None].expand(n, 1, TURN_STEPS, 2).to(device)
            true.append(real[:, joint])
            for name, z in (("read from the real pictures", latent_of(real, blob)), ("learned predictor", imagine(model, z0, plan)[:, 0]), ("shuffled twin", imagine(model_shuffled, z0, plan)[:, 0])):
                ends[name].append(library_theta[nearest_training_frame(z)][:, joint])
            ends["always the middle pose"].append(t.full((n,), float(library_theta[:, joint].mean())))
        return {name: (float((up - down).mean()), float((t.cat([up, down]) - t.cat(true)).abs().mean())) for name, (up, down) in ends.items()}
    
    
    for joint, title in enumerate(("joint 1 (shoulder)", "joint 2 (elbow)")):
        print(f"{title:<30}{'end poses apart':>18}{'mean error':>14}")
        for name, (apart, error) in imagined_turns(joint).items():
            print(f"  {name:<28}{apart:>14.2f} rad{error:>10.2f} rad")

# %%

def select_elites(actions: Tensor, cost: Tensor, k: int) -> Tensor:
    """The `k` cheapest candidate action sequences of each problem: [B, k, H, 2]."""
    idx = cost.topk(k, dim=1, largest=False).indices
    return t.gather(actions, 1, idx[:, :, None, None].expand(-1, -1, *actions.shape[2:]))


def cem_plan(model: nn.Module, z0: Tensor, z_goal: Tensor, horizon: int, iterations: int, n_samples: int, n_elites: int, generator: t.Generator) -> Tensor:
    """The cross-entropy method: the mean action sequence [B, horizon, 2] after `iterations` rounds of sample, score, keep the best."""
    B = z0.shape[0]
    mean = t.zeros(B, horizon, 2, device=z0.device)
    std = t.full((B, horizon, 2), 0.6, device=z0.device)
    with t.no_grad():
        for _ in range(iterations):
            noise = t.randn(B, n_samples, horizon, 2, generator=generator, device=z0.device)
            actions = (mean[:, None] + std[:, None] * noise).clamp(-1, 1)
            cost = goal_cost(imagine(model, z0, actions), z_goal)
            elites = select_elites(actions, cost, n_elites)
            mean, std = elites.mean(1), elites.std(1, correction=0) + 0.05
    return mean


if MAIN:
    tests.test_select_elites(select_elites)
    tests.test_cem_plan(cem_plan)

# %%

def run_planner(model, latent, theta0: Tensor, blob0: Tensor, vel0: Tensor, goal_latent: Tensor, mode: str, horizon: int, iterations: int, n_samples: int, n_elites: int, steps: int, gain: float, generator: t.Generator) -> Tensor:
    """Run the planner in the real world: the joint angles [B, steps + 1, 2] it visits."""
    theta, blob, vel = theta0.clone(), blob0.clone(), vel0.clone()
    path = [theta]
    if mode == "open":
        plan = cem_plan(model, latent(theta, blob), goal_latent, steps, iterations, n_samples, n_elites, generator)
    for k in range(steps):
        if mode == "receding":
            plan_k = cem_plan(model, latent(theta, blob), goal_latent, min(horizon, steps - k), iterations, n_samples, n_elites, generator)
            action = plan_k[:, 0]
        else:
            action = plan[:, k]
        theta = arm_step(theta, action.to(theta.device), gain)
        blob, vel = utils.drift_blob(blob, vel)
        path.append(theta)
    return t.stack(path, 1)


if MAIN:
    tests.test_run_planner(run_planner)

# %%

if MAIN:
    def make_problems(n: int, seed: int, drift: float = 1.0, min_offset: float = 0.3) -> dict[str, Tensor]:
        """`n` planning problems: a start pose and blob, a goal pose at least `min_offset` away in some joint, and the blob in the goal picture."""
        g = t.Generator().manual_seed(seed)
        theta0 = utils.random_theta(n, g)
        blob0, vel0 = utils.random_blob(n, g, speed=drift)
        goal_blob, _ = utils.random_blob(n, g)
        goal = utils.clip_theta(theta0 + (t.rand(n, 2, generator=g) * 2 - 1) * 0.8)
        for _ in range(100):
            too_close = (goal - theta0).abs().amax(-1) < min_offset
            if not too_close.any():
                break
            redraw = utils.clip_theta(theta0 + (t.rand(n, 2, generator=g) * 2 - 1) * 0.8)
            goal = t.where(too_close[:, None], redraw, goal)
        return {"theta0": theta0, "blob0": blob0, "vel0": vel0, "goal": goal, "goal_blob": goal_blob}
    
    
    N_EVAL, STEPS, TOLERANCE = 120, 10, 0.15
    problems = make_problems(N_EVAL, seed=99)
    
    
    def final_error(path: Tensor, goal: Tensor) -> Tensor:
        """Largest joint error [n] of the last pose of each path [n, steps + 1, 2] from the goal pose [n, 2]."""
        return (path[:, -1] - goal).abs().amax(-1)
    
    
    def replan_from_imagination(m: ACPredictor, probs: dict, goal_lat: Tensor, iterations: int, horizon: int, n_samples: int, n_elites: int, steps: int, gain: float, generator: t.Generator) -> Tensor:
        """The control that separates feedback from search effort: re-plan at every step exactly like the receding-horizon planner (same CEM, same horizon),
        but from the *model's own prediction* of the current latent, never from a new picture. Only the first frame is ever looked at."""
        theta, z = probs["theta0"].clone(), latent_of(probs["theta0"], probs["blob0"])
        path = [theta]
        for k in range(steps):
            action = cem_plan(m, z, goal_lat, min(horizon, steps - k), iterations, n_samples, n_elites, generator)[:, 0]
            theta = arm_step(theta, action.cpu(), gain)
            with t.no_grad():
                z = m(z, action)
            path.append(theta)
        return t.stack(path, 1)
    
    
    def success_rate(path: Tensor, probs: dict | None = None) -> float:
        """Fraction of the problems of `probs` solved by the joint-angle paths [n, steps + 1, 2]."""
        probs = problems if probs is None else probs
        return float((final_error(path, probs["goal"]) < TOLERANCE).float().mean())
    
    
    def run(m: ACPredictor, mode: str, iterations: int, probs: dict | None = None, goal_lat: Tensor | None = None, gain: float = 1.0, horizon: int = 4, seed: int = 0, n_samples: int = 48, n_elites: int = 8, steps: int = STEPS) -> Tensor:
        """Run a planner on every problem in `probs` (the goal pictures of `probs`, unless `goal_lat` is given): joint-angle paths [n, STEPS + 1, 2].
        `mode` is "open", "receding", or "imagined" (re-plan every step from the model's own predictions)."""
        probs = problems if probs is None else probs
        if goal_lat is None:
            goal_lat = latent_of(probs["goal"], probs["goal_blob"])
        generator = t.Generator(device=device).manual_seed(seed)
        if mode == "imagined":
            return replan_from_imagination(m, probs, goal_lat, iterations, horizon, n_samples, n_elites, steps, gain, generator)
        path = run_planner(m, latent_of, probs["theta0"], probs["blob0"], probs["vel0"], goal_lat, mode, horizon, iterations, n_samples, n_elites, steps, gain, generator)
        return path.cpu()
    
    
    def scripted_path(probs: dict, kind: str, gain: float = 1.0, seed: int = 0) -> Tensor:
        """Two controls that never look at a picture: do nothing, or take uniform random actions."""
        g = t.Generator().manual_seed(seed)
        theta, path = probs["theta0"].clone(), [probs["theta0"]]
        for _ in range(STEPS):
            action = t.rand(len(theta), 2, generator=g) * 2 - 1 if kind == "random" else t.zeros_like(theta)
            theta = arm_step(theta, action, gain)
            path.append(theta)
        return t.stack(path, 1)
    
    
    def paired_bootstrap(a: np.ndarray, b: np.ndarray, resamples: int = 4000, seed: int = 0) -> tuple[float, float, float]:
        """Mean of a - b over the same problems, with a 95% bootstrap interval from resampling the problems."""
        idx = np.random.default_rng(seed).integers(0, len(a), (resamples, len(a)))
        diffs = (a[idx] - b[idx]).mean(1)
        return float((a - b).mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    
    
    RUNS: dict[tuple, Tensor] = {}
    
    
    def cached(name: str, m: ACPredictor, mode: str, iterations: int, **kwargs) -> Tensor:
        """`run`, remembered, so that no planner runs twice. The key holds the predictor, the problem set and every option that isn't the default; `name` tells apart runs with other goal pictures."""
        probs = kwargs.get("probs", problems)
        which_problems = hash(b"".join(probs[k].numpy().tobytes() for k in sorted(probs)))
        options = {k: v for k, v in kwargs.items() if isinstance(v, (int, float)) and (k, v) not in (("gain", 1.0), ("seed", 0), ("horizon", 4))}
        key = (id(m), name if "goal_lat" in kwargs else "", which_problems, mode, iterations, tuple(sorted(options.items())))
        if key not in RUNS:
            RUNS[key] = run(m, mode, iterations, **kwargs)
        return RUNS[key]

# %%

if MAIN:
    pick = int(np.flatnonzero((problems["theta0"] - problems["goal"]).abs().amax(-1).numpy() >= 0.5)[0])
    single = {k: v[pick : pick + 1] for k, v in problems.items()}
    blob_path, vel = [single["blob0"]], single["vel0"]
    for _ in range(STEPS):
        b, vel = utils.drift_blob(blob_path[-1], vel)
        blob_path.append(b)
    rows, row_errors = {}, {}
    for label, name, m in (("learned predictor", "receding horizon, learned", model), ("shuffled actions", "receding horizon, shuffled actions", model_shuffled)):
        path = cached(name, m, "receding", 4)[pick]
        rows[label] = render_state(path, t.cat(blob_path))
        row_errors[label] = [float((path[k] - problems["goal"][pick]).abs().max()) for k in range(STEPS + 1)]
        print(f"{label:<18} largest joint error after steps 0 to 10: " + " ".join(f"{e:.2f}" for e in row_errors[label]))
    goal_picture = render_state(single["goal"], single["goal_blob"])[0]
    utils.plot_filmstrip(rows, goal_picture, (0, 2, 4, 6, 8, 10), "One problem, two planners (faint arm: the goal; err: largest joint error in radians)", row_errors)
    plt.show()

# %%

if MAIN:
    start = time.perf_counter()
    gain_rows = {}
    for gain in (1.0, 1.3):
        for mode in ("open", "receding"):
            path = cached("learned", model, mode, 4, gain=gain)
            gain_rows[(mode, gain)] = (final_error(path, problems["goal"]) < TOLERANCE).float().numpy()
            print(f"{mode:<9} gain {gain}: success {gain_rows[(mode, gain)].mean():.2f}")
    print(f"({time.perf_counter() - start:.0f} s)")

# %%

if MAIN:
    BUDGETS = [1, 2, 4]
    start = time.perf_counter()
    success: dict[str, np.ndarray] = {}  # name -> [n_budgets, N_EVAL] success indicators
    errors: dict[str, np.ndarray] = {}
    for name, m, mode, options in [
            ("receding horizon, learned", model, "receding", {}),
            ("greedy (1-step horizon), learned", model, "receding", {"horizon": 1}),
            ("open loop, learned", model, "open", {}),
            ("replanning from imagined states, learned", model, "imagined", {}),
            ("receding horizon, shuffled actions", model_shuffled, "receding", {}),
        ]:
        paths = [cached(name, m, mode, k, **options) for k in BUDGETS]
        errors[name] = np.stack([final_error(p, problems["goal"]).numpy() for p in paths])
        success[name] = (errors[name] < TOLERANCE).astype(float)
    random_err = final_error(scripted_path(problems, "random"), problems["goal"]).numpy()
    zero_err = final_error(scripted_path(problems, "zero"), problems["goal"]).numpy()
    errors["random actions"], errors["do nothing"] = np.tile(random_err, (len(BUDGETS), 1)), np.tile(zero_err, (len(BUDGETS), 1))
    success["random actions"], success["do nothing"] = (errors["random actions"] < TOLERANCE).astype(float), (errors["do nothing"] < TOLERANCE).astype(float)
    
    
    def predictor_calls(horizon: int, iterations: int, n_samples: int = 48) -> int:
        """Predictor calls per problem of a planner that re-plans at every step: one call imagines one step of one candidate."""
        return sum(min(horizon, STEPS - k) for k in range(STEPS)) * iterations * n_samples
    
    
    se = {name: np.sqrt(s.mean(1) * (1 - s.mean(1)) / s.shape[1]) for name, s in success.items()}
    fig = utils.plot_signature({k: list(v.mean(1)) for k, v in success.items() if k != "do nothing"}, BUDGETS, {k: list(v) for k, v in se.items()}, "Plan to a picture: success against search budget")
    plt.show()
    print(f"({time.perf_counter() - start:.0f} s)")

# %%

if MAIN:
    at_4 = {name: s[2] for name, s in success.items()}  # which problems each planner solves at 4 CEM rounds
    GREEDY_ROUNDS = 14  # about as many predictor calls as the receding-horizon planner with 4 rounds
    greedy_path = cached("greedy (1-step horizon), learned", model, "receding", GREEDY_ROUNDS, horizon=1)
    at_4["greedy, about as many calls"] = (final_error(greedy_path, problems["goal"]).numpy() < TOLERANCE).astype(float)
    same_blob_path = cached("learned, goal blob copied from the start", model, "receding", 4, goal_lat=latent_of(problems["goal"], problems["blob0"]))
    at_4["goal blob where the start has it"] = (final_error(same_blob_path, problems["goal"]).numpy() < TOLERANCE).astype(float)
    
    print(f"predictor calls per problem: receding horizon {predictor_calls(4, 4):,}, greedy with {GREEDY_ROUNDS} rounds {predictor_calls(1, GREEDY_ROUNDS):,}")
    print(f"paired difference in success, mean and 95% bootstrap interval over {N_EVAL} problems\n")
    baseline = "receding horizon, learned"
    paired = {}
    for a, b in [
        (baseline, "greedy (1-step horizon), learned"),
        (baseline, "greedy, about as many calls"),
        (baseline, "open loop, learned"),
        (baseline, "replanning from imagined states, learned"),
        ("replanning from imagined states, learned", "open loop, learned"),
        (baseline, "receding horizon, shuffled actions"),
        ("receding horizon, shuffled actions", "random actions"),
        ("goal blob where the start has it", baseline),
    ]:
        paired[(a, b)] = paired_bootstrap(at_4[a], at_4[b])
        mean, low, high = paired[(a, b)]
        print(f"{a:<42}{at_4[a].mean():.2f}  against  {b:<42}{at_4[b].mean():.2f}: {mean:+.2f}  [{low:+.2f}, {high:+.2f}]")
    
    # The strongest control that never sees the goal picture: the one move that solves the most of 20,000 *other* problems.
    others = make_problems(20_000, seed=1)
    moves = t.cartesian_prod(t.linspace(-0.8, 0.8, 33), t.linspace(-0.8, 0.8, 33))
    
    
    def move_error(probs: dict, move: Tensor) -> Tensor:
        """Largest joint error [n] if the arm of every problem is turned by the same `move`, whatever its goal is."""
        return (utils.clip_theta(probs["theta0"] + move) - probs["goal"]).abs().amax(-1)
    
    
    blind_move = moves[t.stack([(move_error(others, move) < TOLERANCE).float().mean() for move in moves]).argmax()]
    at_tolerance = {name: errors[name][2] for name in (baseline, "random actions", "do nothing")} | {"best move without a goal": move_error(problems, blind_move).numpy()}
    
    print("\nSuccess as the tolerance is loosened:")
    print(f"{'tolerance (rad)':<28}" + "".join(f"{tol:>8}" for tol in (0.05, 0.15, 0.3, 0.6)))
    for name, error in at_tolerance.items():
        print(f"{name:<28}" + "".join(f"{float((error < tol).mean()):>8.2f}" for tol in (0.05, 0.15, 0.3, 0.6)))

# %%

if MAIN:
    paths = {
        "receding horizon": cached("receding horizon, learned", model, "receding", 4),
        "greedy": cached("greedy (1-step horizon), learned", model, "receding", 4, horizon=1),
        "open loop": cached("open loop, learned", model, "open", 4),
        "imagined states": cached("replanning from imagined states, learned", model, "imagined", 4),
    }
    inside = {name: (path - problems["goal"][:, None]).abs() < TOLERANCE for name, path in paths.items()}  # [n, steps + 1, 2 joints]
    within = {name: x.all(-1).float().mean(0).numpy() for name, x in inside.items()}
    joints = {name: tuple(x[:, -1].float().mean(0).tolist()) for name, x in inside.items()}
    utils.plot_arrival(within, joints, TOLERANCE)
    plt.show()
    for name, ys in within.items():
        print(f"{name:<18} inside after step 3: {ys[3]:.2f}   after step 9: {ys[9]:.2f}   after step 10: {ys[10]:.2f}")

# %%

if MAIN:
    def intervention_distances(n: int = 100, seed: int = 5) -> dict[str, float]:
        """Mean L1 distance between a picture's latent and the latent after moving only the blob, only joint 1, or only joint 2."""
        g = t.Generator().manual_seed(seed)
        theta, (blob, _) = utils.random_theta(n, g), utils.random_blob(n, g)
        base = latent_of(theta, blob)
        blob_moved = blob + t.tensor([0.3, 0.0]) * t.where(blob[:, :1] < 0.5, 1.0, -1.0)
        shoulder_moved = utils.clip_theta(theta + t.tensor([0.3, 0.0]) * t.where(theta[:, :1] < -1.5, 1.0, -1.0))
        elbow_moved = utils.clip_theta(theta + t.tensor([0.0, 0.3]) * t.where(theta[:, 1:] < 0, 1.0, -1.0))
        return {
            "only the blob moves (0.3 of the picture)": float((latent_of(theta, blob_moved) - base).abs().mean()),
            "only joint 1 turns (0.3 rad)": float((latent_of(shoulder_moved, blob) - base).abs().mean()),
            "only joint 2 turns (0.3 rad)": float((latent_of(elbow_moved, blob) - base).abs().mean()),
            "nothing moves (the same picture twice)": float((latent_of(theta, blob) - base).abs().mean()),
        }
    
    
    intervention_rows = intervention_distances()
    for name, value in intervention_rows.items():
        print(f"{name:<44} latent L1 distance {value:.4f}")

# %%

if MAIN:
    def ranks(cost: Tensor) -> Tensor:
        """Rank of every candidate's cost within its problem: [n, N], 0 for the cheapest."""
        return cost.argsort(1).argsort(1).float()
    
    
    def spearman(a: Tensor, b: Tensor) -> Tensor:
        """Rank correlation [n] between two cost tables [n, N] of the same candidates."""
        ra, rb = ranks(a), ranks(b)
        ra, rb = ra - ra.mean(1, keepdim=True), rb - rb.mean(1, keepdim=True)
        return (ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1))
    
    
    def ranking_changes(m: ACPredictor, probs: dict, n_candidates: int = 128, top: int = 8, seed: int = 3) -> dict[str, tuple]:
        """For each variant of the goal picture, compared with the costs against the real one: how uneven the change is, the rank correlation (mean and 10th percentile) and the top-`top` overlap."""
        g = t.Generator().manual_seed(seed)
        candidates = (t.rand(len(probs["theta0"]), n_candidates, 4, 2, generator=g) * 2 - 1).to(device)
        with t.no_grad():
            imagined = imagine(m, latent_of(probs["theta0"], probs["blob0"]), candidates)
            cost = lambda theta, blob: goal_cost(imagined, latent_of(theta, blob)).cpu()
            other_blob, _ = utils.random_blob(len(probs["theta0"]), t.Generator().manual_seed(77))
            turned = utils.clip_theta(probs["goal"] + t.tensor([0.3, 0.0]) * t.where(probs["goal"][:, :1] < -1.5, 1.0, -1.0))
            real = cost(probs["goal"], probs["goal_blob"])
            variants = {
                "blob copied from the start picture": cost(probs["goal"], probs["blob0"]),
                "blob somewhere else": cost(probs["goal"], other_blob),
                "goal arm turned by 0.3 rad (for scale)": cost(turned, probs["goal_blob"]),
            }
        best = real.topk(top, largest=False).indices
        out = {}
        for name, c in variants.items():
            kept = t.tensor([len(set(b.tolist()) & set(v.tolist())) / top for b, v in zip(best, c.topk(top, largest=False).indices)])
            rho = spearman(real, c)
            uneven = (c - real).std(1) / real.std(1)
            out[name] = (float(uneven.mean()), float(rho.mean()), float(rho.quantile(0.1)), float(kept.mean()))
        return out
    
    
    ranking_rows = ranking_changes(model, problems)
    print(f"{'goal picture variant':<42}{'unevenness':>12}{'rank correlation':>18}{'(10th percentile)':>19}{'top-8 kept':>12}")
    for name, (uneven, rho, rho10, kept) in ranking_rows.items():
        print(f"{name:<42}{uneven:>12.2f}{rho:>18.2f}{rho10:>19.2f}{kept:>12.2f}")

# %%

def read_angles(pictures: Tensor) -> Tensor:
    """The joint angles [n, 2] of the arms in `pictures` [n, 3, size, size], from the positions of their colours."""
    red, blue, green = (utils.colour_centre(pictures, colour) for colour in (*utils.ARM_COLORS, utils.HAND_COLOR))
    upper, fore = red - t.tensor(utils.BASE, device=red.device), green - blue
    shoulder = t.atan2(upper[:, 1], upper[:, 0])
    elbow = t.atan2(fore[:, 1], fore[:, 0]) - shoulder
    return t.stack([shoulder, t.atan2(elbow.sin(), elbow.cos())], -1)


def rule_action(pictures: Tensor, goal_pictures: Tensor) -> Tensor:
    """The action [n, 2] that turns each arm towards the arm of its goal picture, as far as one step allows."""
    return ((read_angles(goal_pictures) - read_angles(pictures)) / utils.MAX_STEP).clamp(-1, 1)


if MAIN:
    tests.test_read_angles(read_angles)
    tests.test_rule_action(rule_action)

# %%

if MAIN:
    def run_rule(probs: dict, gain: float = 1.0, act=rule_action) -> Tensor:
        """Run the rule `act` on every problem: it sees the current picture and the goal picture at every step, and nothing else. Joint-angle paths [n, STEPS + 1, 2]."""
        theta, blob, vel = probs["theta0"].clone(), probs["blob0"].clone(), probs["vel0"].clone()
        goal_pictures, path = render_state(probs["goal"], probs["goal_blob"]), [theta]
        for _ in range(STEPS):
            theta = arm_step(theta, act(render_state(theta, blob), goal_pictures), gain)
            blob, vel = utils.drift_blob(blob, vel)
            path.append(theta)
        return t.stack(path, 1)
    
    
    planner_paths = {gain: cached("learned", model, "receding", 4, gain=gain) for gain in (1.0, 1.3)}
    print(f"{'':<12}{'solved by the rule':>20}{'median error':>14}{'solved by the planner':>24}{'median error':>14}")
    for gain, planner_path in planner_paths.items():
        rule_path = run_rule(problems, gain)
        print(f"gain {gain:<7}{success_rate(rule_path):>20.2f}{final_error(rule_path, problems['goal']).median():>10.3f} rad{success_rate(planner_path):>24.2f}{final_error(planner_path, problems['goal']).median():>10.3f} rad")

# %%

if MAIN:
    from contextlib import contextmanager
    
    
    @contextmanager
    def blob_look(radius: float, color: tuple[float, float, float]):
        """Inside this block, every picture shows the blob with this radius and colour."""
        old = utils.BLOB_RADIUS, utils.BLOB_COLOR
        utils.BLOB_RADIUS, utils.BLOB_COLOR = radius, color
        try:
            yield
        finally:
            utils.BLOB_RADIUS, utils.BLOB_COLOR = old
    
    
    SCENES = {"grey blob": utils.BLOB_COLOR, "red blob": utils.ARM_COLORS[0]}
    scene_pictures, scene_success = {}, {"rule that reads red": {}, "learned planner": {}}
    for scene, colour in SCENES.items():
        with blob_look(utils.BLOB_RADIUS, colour):
            scene_pictures[scene] = render_state(problems["theta0"][pick : pick + 1], problems["blob0"][pick : pick + 1])[0]
            scene_success["rule that reads red"][scene] = success_rate(run_rule(problems))
            planner_path = planner_paths[1.0] if scene == "grey blob" else run(model, "receding", 4)  # `run` draws the goal pictures with this blob, too
            scene_success["learned planner"][scene] = success_rate(planner_path)
    utils.plot_scenes(scene_pictures, scene_success, "The same 120 problems. Only the colour of the blob differs")
    plt.show()
    for method, rates in scene_success.items():
        print(f"{method:<22}" + "   ".join(f"{scene}: {rate:.2f}" for scene, rate in rates.items()))

# %%

def read_angles_without_red(pictures: Tensor) -> Tensor:
    """The joint angles [n, 2] of the arms in `pictures` [n, 3, size, size], from the blue and green pixels and the arm's geometry."""
    blue, green = utils.colour_centre(pictures, utils.ARM_COLORS[1]), utils.colour_centre(pictures, utils.HAND_COLOR)
    fore = F.normalize(green - blue, dim=-1)
    upper = green - utils.LINK2 * fore - t.tensor(utils.BASE, device=green.device)  # the elbow joint, seen from the base
    shoulder = t.atan2(upper[:, 1], upper[:, 0])
    elbow = t.atan2(fore[:, 1], fore[:, 0]) - shoulder
    return t.stack([shoulder, t.atan2(elbow.sin(), elbow.cos())], -1)


if MAIN:
    tests.test_read_angles_without_red(read_angles_without_red)

# %%

if MAIN:
    def action_without_red(pictures: Tensor, goal_pictures: Tensor) -> Tensor:
        """`rule_action` with the new reading."""
        return ((read_angles_without_red(goal_pictures) - read_angles_without_red(pictures)) / utils.MAX_STEP).clamp(-1, 1)
    
    
    scene_success["rule without red"] = {}
    for scene, colour in SCENES.items():
        with blob_look(utils.BLOB_RADIUS, colour):
            scene_success["rule without red"][scene] = success_rate(run_rule(problems, act=action_without_red))
    utils.plot_scenes(scene_pictures, scene_success, "The same 120 problems. The third bar is the rule after its author saw it fail")
    plt.show()
    for method, rates in scene_success.items():
        print(f"{method:<22}" + "   ".join(f"{scene}: {rate:.2f}" for scene, rate in rates.items()))

# %%

if MAIN:
    GOAL_THETA, GOAL_BLOB = [-1.4, 0.4], [0.25, 0.25]
    LANDING_STARTS = [[-1.7, 0.2], [-1.6, 0.3], [-1.5, 0.1]]  # short moves: we show the first one that ends inside the tolerance
    FAR_START = [-1.9, -0.2]
    USER_GAIN, USER_MODEL = 1.0, model
    
    
    def play(start_theta: list[float]) -> tuple[Tensor, list[float]]:
        """Plan from `start_theta` to the goal you drew: the frames [11, 3, 64, 64] and the largest joint error after every step."""
        start_blob, goal = t.tensor([[0.7, 0.7]]), t.tensor([GOAL_THETA])
        vel = t.tensor([[0.014, -0.01]])
        path = run_planner(
            USER_MODEL, latent_of, t.tensor([start_theta]), start_blob, vel, latent_of(goal, t.tensor([GOAL_BLOB])), "receding",
            horizon=4, iterations=4, n_samples=48, n_elites=8, steps=10, gain=USER_GAIN, generator=t.Generator(device=device).manual_seed(0),
        )
        blob_path = [start_blob]
        for _ in range(10):
            b, vel = utils.drift_blob(blob_path[-1], vel)
            blob_path.append(b)
        return render_state(path[0], t.cat(blob_path)), [float((path[0, k] - goal[0]).abs().max()) for k in range(11)]
    
    
    for start in LANDING_STARTS:
        near_video, near_errors = play(start)
        if near_errors[-1] < TOLERANCE:
            break
    far_video, far_errors = play(FAR_START)
    user_errors = {"short move": near_errors, "longer move": far_errors}
    for name, errs in user_errors.items():
        print(f"{name:<12} error after steps 0 to 10: " + " ".join(f"{e:.2f}" for e in errs))
    goal_picture = render_state(t.tensor([GOAL_THETA]), t.tensor([GOAL_BLOB]))[0]
    utils.plot_filmstrip({"short move": near_video, "longer move": far_video}, goal_picture, (0, 2, 4, 6, 8, 10), "Receding-horizon plans to a goal you drew (the goal is drawn faintly over every frame)", user_errors)
    plt.show()

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # the form is "Z < X = Y", with your run letters, lowest first
    "Q4": "",  # the form is "Z < X = Y", with your run letters, lowest first
    "Q5": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

# %%

if MAIN:
    quiz = Quiz({
        "Q1": Interval("c", points=3),
        "Q2": Interval("b", points=3),
        "Q3": Ranking("B = C < A"),
        "Q4": Ranking("B < A < C"),
        "Q5": Interval("d", points=3),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    started = time.perf_counter()
    quiz_problems = make_problems(N_EVAL, seed=3131)  # a fresh set, not the problems of Part 3
    quiz_goal = latent_of(quiz_problems["goal"], quiz_problems["goal_blob"])
    
    
    def quiz_success(m: ACPredictor, mode: str, **kwargs) -> float:
        kwargs.setdefault("goal_lat", quiz_goal)
        return success_rate(run(m, mode, 4, probs=quiz_problems, **kwargs), quiz_problems)
    
    
    q_base, q_shuffled = quiz_success(model, "receding"), quiz_success(model_shuffled, "receding")
    q_random = {gain: success_rate(scripted_path(quiz_problems, "random", gain=gain), quiz_problems) for gain in (1.0, 2.0)}
    q1_value = quiz_success(model, "receding", n_samples=8, n_elites=2)
    q2_value = quiz_success(model, "receding", gain=2.0)
    q3_values = {name: quiz_success(model, mode, gain=1.3) for name, mode in (("A", "receding"), ("B", "open"), ("C", "imagined"))}
    q4_values = {"A": q_base}
    with blob_look(0.2, (0.45, 0.45, 0.45)):
        big_goal = latent_of(quiz_problems["goal"], quiz_problems["goal_blob"])
        q4_values["B"] = quiz_success(model, "receding", goal_lat=big_goal)
        q4_values["C"] = success_rate(run_rule(quiz_problems), quiz_problems)
    q4_goal_only = quiz_success(model, "receding", goal_lat=big_goal)  # the large blob in the goal picture, the small one in every frame
    rule_by_gain = {gain: success_rate(run_rule(quiz_problems, gain), quiz_problems) for gain in (1.0, 1.3, 2.0)}
    q5_value = rule_by_gain[2.0]
    print(f"baseline (learned, receding, 4 iterations, 48 candidates): {q_base:.3f}   shuffled-action predictor: {q_shuffled:.3f}   random actions: {q_random[1.0]:.3f}")
    print(f"Q1: 8 candidates, 2 elites: {q1_value:.3f}")
    print(f"Q2: gain 2.0: {q2_value:.3f}   (random actions at gain 2.0: {q_random[2.0]:.3f})")
    print(f"Q3: success at gain 1.3, receding horizon (A) / open loop (B) / imagined re-planning (C): {q3_values['A']:.3f} / {q3_values['B']:.3f} / {q3_values['C']:.3f}")
    print(f"Q4: planner with the small blob (A) / planner with the large blob (B) / rule with the large blob (C): {q4_values['A']:.3f} / {q4_values['B']:.3f} / {q4_values['C']:.3f}")
    print(f"Q4 control: planner with the large blob in the goal picture only: {q4_goal_only:.3f}")
    print("Q5: rule at gain 1.0 / 1.3 / 2.0: " + " / ".join(f"{v:.3f}" for v in rule_by_gain.values()))
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    if t.cuda.is_available():
        print(f"Peak GPU memory up to here: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
    axes[0].bar(["48 candidates", "8 candidates"], [q_base, q1_value], color=["#6aa6d8", "#1b6ca8"])
    axes[0].set(title="Q1: search size", ylabel="success rate", ylim=(0, 1))
    axes[1].bar(["gain 1.0", "gain 2.0"], [q_base, q2_value], color=["#6aa6d8", "#c0392b"])
    axes[1].set(title="Q2: actuator gain", ylim=(0, 1))
    axes[2].bar(["A: receding", "B: open loop", "C: imagined"], [q3_values[k] for k in "ABC"], color=["#1b6ca8", "#e59866", "#8e44ad"])
    axes[2].set(title="Q3: planner at gain 1.3", ylim=(0, 1))
    axes[3].bar(["A: planner,\nsmall", "B: planner,\nlarge", "C: rule,\nlarge"], [q4_values[k] for k in "ABC"], color=["#6aa6d8", "#1b6ca8", "#e59866"])
    axes[3].set(title="Q4: size of the grey blob", ylim=(0, 1.05))
    axes[4].bar([f"gain {gain}" for gain in rule_by_gain], list(rule_by_gain.values()), color=["#f0c9a8", "#f0c9a8", "#e59866"])
    axes[4].set(title="Q5: the first rule", ylim=(0, 1.05))
    fig.tight_layout()
    plt.show()
    # The written key must match what these runs produced.
    EDGES = {'Q1': [0.15, 0.4, 0.62, 0.8], 'Q2': [0.1, 0.28, 0.5, 0.7], 'Q5': [0.05, 0.15, 0.28, 0.4]}
    measured = {"Q1": q1_value, "Q2": q2_value, "Q5": q5_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    for name, values in (("Q3", q3_values), ("Q4", q4_values)):
        found = Ranking.from_values(values, eps=0.2).key_text
        assert quiz.questions[name].grade(found)[0] == quiz.questions[name].out_of, f"{name}: the key says {quiz.questions[name].key_text}, the runs say {found}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%

def fit_probe(x: Tensor, y: Tensor, ridge: float) -> tuple[Tensor, Tensor]:
    """Ridge regression of `y` [n] on `x` [n, D] in its dual form: the weights [D] and the bias."""
    x_mean, y_mean = x.mean(0), y.mean()
    xc, yc = x - x_mean, y - y_mean
    n = len(x)
    alpha = t.linalg.solve(xc @ xc.T + ridge * n * t.eye(n, dtype=x.dtype, device=x.device), yc)
    w = xc.T @ alpha
    return w, y_mean - x_mean @ w


if MAIN:
    tests.test_fit_probe(fit_probe)

# %%

def action_jacobian(model: nn.Module, z: Tensor, a0: Tensor) -> Tensor:
    """d(predicted next latent) / d(action): [2, D], one row per action dimension."""
    with sdpa_kernel(SDPBackend.MATH):  # the fused attention kernels have no forward-mode derivative
        return t.func.jacfwd(lambda a: model(z[None], a[None]).flatten())(a0).T.detach()


if MAIN:
    tests.test_action_jacobian(action_jacobian)

# %%

def jacobian_overlap(J: Tensor, w: Tensor) -> float:
    """Fraction of the length of `w` [D] that lies in the span of the rows of `J` [k, D]."""
    u, s, _ = t.linalg.svd(J.T, full_matrices=False)
    q = u[:, s > 1e-4 * s[0]]  # a basis of the span: directions whose singular value is ~0 are not in it
    return float((q.T @ w).norm() / w.norm())


if MAIN:
    tests.test_jacobian_overlap(jacobian_overlap)

# %%

if MAIN:
    def fit_probes() -> dict[str, dict]:
        """Ridge probes (penalty picked on the last 20% of the training rows) for the joints and the blob, on frozen latents, with their test R2."""
        rows = t.arange(0, z_train.shape[0] * (z_train.shape[1] - 1), 4)  # every 4th frame keeps the n x n system small
        x_all = z_train[:, :-1].flatten(0, 1)[rows].float().flatten(1)
        x_test = z_test[:, :-1].flatten(0, 1).float().flatten(1)
        cut = int(0.8 * len(x_all))
        sources = {
            "joint 1 (controllable)": lambda d: d["theta"][:, :-1, 0],
            "joint 2 (controllable)": lambda d: d["theta"][:, :-1, 1],
            "blob x (nuisance)": lambda d: d["blob"][:, :-1, 0],
            "blob y (nuisance)": lambda d: d["blob"][:, :-1, 1],
        }
        out = {}
        for name, label in sources.items():
            y = label(train_data).flatten()[rows].to(device)
            dev_errors = {}
            for ridge in (1e-3, 1e-2, 1e-1, 1.0):
                w, b = fit_probe(x_all[:cut], y[:cut], ridge)
                dev_errors[ridge] = float(((x_all[cut:] @ w + b - y[cut:]) ** 2).mean())
            w, b = fit_probe(x_all, y, min(dev_errors, key=dev_errors.get))
            y_test = label(test_data).flatten().to(device)
            r2 = 1 - float(((x_test @ w + b - y_test) ** 2).sum() / ((y_test - y_test.mean()) ** 2).sum())
            out[name] = {"w": w, "R2": r2, "spread": float(y_test.std())}
        return out
    
    
    def probe_table(m: ACPredictor, probes: dict[str, dict]) -> dict[str, dict[str, float]]:
        """How each probe direction relates to the action Jacobian of `m`, over 40 test frames: overlap (mean, standard error) and response in spreads per unit action."""
        J = t.stack([action_jacobian(m, z_test[i, 0].float(), t.zeros(2, device=device)) for i in range(40)])  # [40, 2, D]
        generator = t.Generator(device=device).manual_seed(0)
        out = {}
        for name, p in probes.items():
            overlaps = np.array([jacobian_overlap(Ji, p["w"]) for Ji in J])
            out[name] = {
                "R2": p["R2"],
                "overlap": float(overlaps.mean()),
                "overlap_se": float(overlaps.std(ddof=1) / np.sqrt(len(overlaps))),
                "response": float((J @ p["w"]).abs().amax(-1).mean() / p["spread"]),  # the larger of the two action dimensions
                "reference": utils.MAX_STEP / p["spread"] if name.startswith("joint") else 0.0,  # the physical size of the turn
            }
        random_overlaps = np.array([jacobian_overlap(J[i % 40], t.randn(J.shape[-1], device=device, generator=generator)) for i in range(200)])
        out["random direction"] = {"R2": float("nan"), "overlap": float(random_overlaps.mean()), "overlap_se": float(random_overlaps.std(ddof=1) / np.sqrt(200)), "response": float("nan"), "reference": float("nan")}
        return out
    
    
    probes = fit_probes()
    probe_rows, twin_rows = probe_table(model, probes), probe_table(model_shuffled, probes)
    print(f"{'':<26}{'':>9}{'overlap with the action span':>32}{'response (spreads per unit action)':>42}")
    print(f"{'probe':<26}{'test R2':>9}{'learned':>18}{'twin':>14}{'learned':>18}{'twin':>10}{'reference':>14}")
    for name, row in probe_rows.items():
        overlap_text = "%.3f +/- %.3f" % (row["overlap"], row["overlap_se"])
        print(f"{name:<26}{row['R2']:>9.2f}{overlap_text:>18}{twin_rows[name]['overlap']:>14.3f}{row['response']:>18.3f}{twin_rows[name]['response']:>10.3f}{row['reference']:>14.3f}")

# %%
