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


if MAIN:
    tests.test_forward_kinematics(forward_kinematics)

# %%

def arm_step(theta: Tensor, action: Tensor, gain: float = 1.0) -> Tensor:
    """The arm's joint angles after one step of `action` [..., 2] at actuator gain `gain`."""
    return utils.clip_theta(theta + gain * utils.MAX_STEP * action.clamp(-1, 1))


if MAIN:
    tests.test_arm_step(arm_step)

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

def render_state(theta: Tensor, blob: Tensor, size: int = 64) -> Tensor:
    """Draw the arm at `theta` [n, 2] over the blob at `blob` [n, 2]: [n, 3, size, size] pictures."""
    elbow, hand = forward_kinematics(theta)
    return utils.render_arm(elbow, hand, blob, size)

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
    """V-JEPA 2-AC's two terms on a batch of windows: teacher-forced L1, plus rollout L1 when `use_rollout`."""
    steps = act.shape[1]
    teacher = sum(F.l1_loss(model(z[:, k], act[:, k]), z[:, k + 1]) for k in range(steps)) / steps
    if not use_rollout:
        return teacher
    z_hat, rollout = z[:, 0], 0.0
    for k in range(steps):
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


if MAIN:
    tests.test_imagine(imagine)

# %%

def goal_cost(z_pred: Tensor, z_goal: Tensor) -> Tensor:
    """L1 distance [B, N] between each imagined latent and the goal latent of its problem."""
    return (z_pred - z_goal[:, None]).abs().flatten(2).mean(-1)


if MAIN:
    tests.test_goal_cost(goal_cost)

# %%

def select_elites(actions: Tensor, cost: Tensor, k: int) -> Tensor:
    """The `k` cheapest candidate action sequences of each problem: [B, k, H, 2]."""
    idx = cost.topk(k, dim=1, largest=False).indices
    return t.gather(actions, 1, idx[:, :, None, None].expand(-1, -1, *actions.shape[2:]))


if MAIN:
    tests.test_select_elites(select_elites)

# %%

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
            mean, std = elites.mean(1), elites.std(1) + 0.05
    return mean


if MAIN:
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
    goal_latent = latent_of(problems["goal"], problems["goal_blob"])
    
    
    def final_error(path: Tensor, goal: Tensor) -> Tensor:
        """Largest joint error [n] of the last pose of each path [n, steps + 1, 2] from the goal pose [n, 2]."""
        return (path[:, -1] - goal).abs().amax(-1)
    
    
    def run(m: ACPredictor, mode: str, iterations: int, probs: dict = problems, goal_lat: Tensor = goal_latent, gain: float = 1.0, horizon: int = 4, seed: int = 0, n_samples: int = 48, n_elites: int = 8, steps: int = STEPS) -> Tensor:
        """Run a planner on every problem in `probs`: joint-angle paths [n, STEPS + 1, 2]."""
        generator = t.Generator(device=device).manual_seed(seed)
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

# %%

if MAIN:
    RUNS: dict[tuple, Tensor] = {}
    
    
    def cached(name: str, m: ACPredictor, mode: str, iterations: int, **kwargs) -> Tensor:
        key = (name, mode, iterations, tuple(sorted(kwargs.items())))
        if key not in RUNS:
            RUNS[key] = run(m, mode, iterations, **kwargs)
        return RUNS[key]
    
    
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
    BUDGETS = [1, 2, 4, 8]
    start = time.perf_counter()
    success: dict[str, np.ndarray] = {}  # name -> [n_budgets, N_EVAL] success indicators
    errors: dict[str, np.ndarray] = {}
    for name, m, mode in [("receding horizon, learned", model, "receding"), ("open loop, learned", model, "open"), ("receding horizon, shuffled actions", model_shuffled, "receding")]:
        paths = [cached(name, m, mode, k) for k in BUDGETS]
        errors[name] = np.stack([final_error(p, problems["goal"]).numpy() for p in paths])
        success[name] = (errors[name] < TOLERANCE).astype(float)
    random_err = final_error(scripted_path(problems, "random"), problems["goal"]).numpy()
    zero_err = final_error(scripted_path(problems, "zero"), problems["goal"]).numpy()
    errors["random actions"], errors["do nothing"] = np.tile(random_err, (len(BUDGETS), 1)), np.tile(zero_err, (len(BUDGETS), 1))
    success["random actions"], success["do nothing"] = (errors["random actions"] < TOLERANCE).astype(float), (errors["do nothing"] < TOLERANCE).astype(float)
    print(f"{'planner':<38}" + "".join(f"{f'{k} it':>8}" for k in BUDGETS) + "    median final error at 4 it")
    for name in success:
        print(f"{name:<38}" + "".join(f"{v:>8.2f}" for v in success[name].mean(1)) + f"    {np.median(errors[name][2]):.3f} rad")
    print(f"({time.perf_counter() - start:.0f} s)")

# %%

if MAIN:
    se = {name: np.sqrt(s.mean(1) * (1 - s.mean(1)) / s.shape[1]) for name, s in success.items()}
    fig = utils.plot_signature({k: list(v.mean(1)) for k, v in success.items() if k != "do nothing"}, BUDGETS, {k: list(v) for k, v in se.items()}, "Plan to a picture: success against search budget")
    plt.show()

# %%

if MAIN:
    pairs = [
        ("receding learned - open loop learned", "receding horizon, learned", "open loop, learned"),
        ("receding learned - receding shuffled", "receding horizon, learned", "receding horizon, shuffled actions"),
        ("receding learned - random actions", "receding horizon, learned", "random actions"),
        ("receding shuffled - random actions", "receding horizon, shuffled actions", "random actions"),
    ]
    print(f"paired difference in success at 4 iterations, mean and 95% bootstrap interval over {N_EVAL} problems")
    paired = {}
    for label, a, b in pairs:
        paired[label] = paired_bootstrap(success[a][2], success[b][2])
        print(f"{label:<40} {paired[label][0]:+.2f}  [{paired[label][1]:+.2f}, {paired[label][2]:+.2f}]")
    same_blob = (final_error(cached("learned, goal blob copied from the start", model, "receding", 4, goal_lat=latent_of(problems["goal"], problems["blob0"])), problems["goal"]) < TOLERANCE).float().numpy()
    paired["goal blob copied from the start"] = paired_bootstrap(same_blob, success["receding horizon, learned"][2])
    print(f"{'goal picture shows the start blob, not another':<40} {paired['goal blob copied from the start'][0]:+.2f}  [{paired['goal blob copied from the start'][1]:+.2f}, {paired['goal blob copied from the start'][2]:+.2f}]  (success {same_blob.mean():.2f})")
    print()
    print("Success of the controls as the tolerance is loosened (a tolerance this loose rewards wandering):")
    print(f"{'tolerance (rad)':<22}" + "".join(f"{tol:>8}" for tol in (0.05, 0.15, 0.3, 0.6)))
    for name in ("receding horizon, learned", "random actions", "do nothing"):
        print(f"{name:<22}" + "".join(f"{float((errors[name][2] < tol).mean()):>8.2f}" for tol in (0.05, 0.15, 0.3, 0.6)))

# %%

if MAIN:
    far_start = (problems["theta0"] - problems["goal"]).abs().amax(-1).numpy() >= 0.5
    ok = (errors["receding horizon, learned"][2] < TOLERANCE) & (errors["receding horizon, shuffled actions"][2] >= TOLERANCE) & far_start
    pick = int(np.flatnonzero(ok if ok.any() else ok | far_start)[0])
    rows, row_errors = {}, {}
    single = {k: v[pick : pick + 1] for k, v in problems.items()}
    blob_path, vel = [single["blob0"]], single["vel0"]
    for _ in range(STEPS):
        b, vel = utils.drift_blob(blob_path[-1], vel)
        blob_path.append(b)
    blob_path = t.cat(blob_path)
    for label, name in (("learned predictor", "receding horizon, learned"), ("shuffled actions", "receding horizon, shuffled actions")):
        path = cached(name, model if "learned" in name else model_shuffled, "receding", 4)[pick]
        rows[label] = render_state(path, blob_path)
        row_errors[label] = [float((path[k] - problems["goal"][pick]).abs().max()) for k in range(STEPS + 1)]
    goal_picture = render_state(single["goal"], single["goal_blob"])[0]
    utils.plot_filmstrip(rows, goal_picture, (0, 2, 4, 6, 8, 10), "One problem, two planners (faint arm: the goal; err: largest joint error in radians)", row_errors)
    plt.show()

# %%

if MAIN:
    def intervention_distances(n: int = 100, seed: int = 5) -> dict[str, float]:
        """Mean L1 distance between a picture's latent and the latent after moving only the blob, only joint 1, or only the arm's hand joint."""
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
            "nothing moves (pure encoder noise floor)": float((latent_of(theta, blob) - base).abs().mean()),
        }
    
    
    intervention_rows = intervention_distances()
    for name, value in intervention_rows.items():
        print(f"{name:<44} latent L1 distance {value:.4f}")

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
    q, _ = t.linalg.qr(J.T)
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
            out[name] = {"w": w, "R2": r2}
        return out
    
    
    def probe_table(m: ACPredictor, probes: dict[str, dict]) -> dict[str, dict[str, float]]:
        """How each probe direction relates to the action Jacobian of `m`, averaged over 40 test frames."""
        J = t.stack([action_jacobian(m, z_test[i, 0].float(), t.zeros(2, device=device)) for i in range(40)])  # [40, 2, D]
        generator = t.Generator(device=device).manual_seed(0)
        out = {}
        for name, p in probes.items():
            out[name] = {
                "R2": p["R2"],
                "overlap": float(np.mean([jacobian_overlap(Ji, p["w"]) for Ji in J])),
                "sensitivity": float((J @ p["w"]).abs().amax(-1).mean()),  # readout change per unit action: the larger of the two action dimensions
            }
        random_overlap = float(np.mean([jacobian_overlap(J[i % 40], t.randn(J.shape[-1], device=device, generator=generator)) for i in range(200)]))
        out["random direction"] = {"R2": float("nan"), "overlap": random_overlap, "sensitivity": float("nan")}
        return out
    
    
    probes = fit_probes()
    probe_rows = probe_table(model, probes)
    print(f"{'probe':<26}{'test R2':>9}{'overlap with action span':>26}{'readout change per unit action':>32}")
    for name, row in probe_rows.items():
        print(f"{name:<26}{row['R2']:>9.2f}{row['overlap']:>26.3f}{row['sensitivity']:>32.4f}")

# %%

if MAIN:
    GOAL_THETA, GOAL_BLOB, START_THETA = [-1.4, 0.4], [0.25, 0.25], [-2.0, -0.6]
    USER_GAIN, USER_MODEL = 1.0, model
    
    user = dict(theta0=t.tensor([START_THETA]), blob0=t.tensor([[0.7, 0.7]]), vel0=t.tensor([[0.014, -0.01]]), goal=t.tensor([GOAL_THETA]), goal_blob=t.tensor([GOAL_BLOB]))
    path = run_planner(
        USER_MODEL, latent_of, user["theta0"], user["blob0"], user["vel0"], latent_of(user["goal"], user["goal_blob"]), "receding",
        horizon=4, iterations=4, n_samples=48, n_elites=8, steps=10, gain=USER_GAIN, generator=t.Generator(device=device).manual_seed(0),
    )
    blob_path = [user["blob0"]]
    vel = user["vel0"]
    for _ in range(10):
        b, vel = utils.drift_blob(blob_path[-1], vel)
        blob_path.append(b)
    video = render_state(path[0], t.cat(blob_path))
    goal_picture = render_state(user["goal"], user["goal_blob"])[0]
    errors = {"your goal": [float((path[0, k] - user["goal"][0]).abs().max()) for k in range(11)]}
    utils.plot_filmstrip({"your goal": video}, goal_picture, (0, 2, 4, 6, 8, 10), "Receding-horizon plan to a goal you drew (the goal is drawn faintly over every frame)", errors)
    plt.show()

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "C < B = A", from lowest to highest
    "Q4": "",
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

quiz = Quiz({
    "Q1": Interval("c", points=2),
    "Q2": Interval("b", points=3),
    "Q3": Ranking("A < B < C"),
    "Q4": Interval("d", points=3),
    "Q5": Interval("a", points=3),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    from contextlib import contextmanager
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    def success_of(path: Tensor, probs: dict = problems) -> float:
        return float((final_error(path, probs["goal"]) < TOLERANCE).float().mean())
    
    
    @contextmanager
    def blob_look(radius: float, color: tuple):
        old = utils.BLOB_RADIUS, utils.BLOB_COLOR
        utils.BLOB_RADIUS, utils.BLOB_COLOR = radius, color
        try:
            yield
        finally:
            utils.BLOB_RADIUS, utils.BLOB_COLOR = old
    
    
    started = time.perf_counter()
    q_base = success_of(cached("learned", model, "receding", 4))
    q1_value = success_of(run(model, "receding", 4, n_samples=4, n_elites=2))
    q2_value = success_of(run(model, "receding", 4, gain=2.0))
    q3_values = {"A": success_of(run(model, "receding", 4, steps=1)), "B": success_of(run(model, "receding", 4, steps=2)), "C": success_of(run(model, "receding", 4, steps=4))}
    with blob_look(0.14, (0.9, 0.2, 0.2)):
        red_goal_latent = latent_of(problems["goal"], problems["goal_blob"])
        q4_value = success_of(run(model, "receding", 4, goal_lat=red_goal_latent))
        q4_shuffled = success_of(run(model_shuffled, "receding", 4, goal_lat=red_goal_latent))
    q5_rows = probe_table(model_shuffled, probes)
    q5_value, q5_learned = q5_rows["joint 1 (controllable)"]["overlap"], probe_rows["joint 1 (controllable)"]["overlap"]
    print(f"baseline (learned, receding, 4 iterations, 48 candidates): {q_base:.3f}")
    print(f"Q1: 4 candidates, 2 elites: {q1_value:.3f}")
    print(f"Q2: gain 2.0: {q2_value:.3f}   (gain 1.3: {float(gain_rows[('receding', 1.3)].mean()):.3f})")
    print(f"Q3: success with 1 / 2 / 4 steps: {q3_values['A']:.3f} / {q3_values['B']:.3f} / {q3_values['C']:.3f}")
    print(f"Q4: big red blob: {q4_value:.3f}   (shuffled-action predictor: {q4_shuffled:.3f})")
    print(f"Q5: shuffled predictor, joint-1 overlap: {q5_value:.3f}   (learned predictor: {q5_learned:.3f}; random direction: {q5_rows['random direction']['overlap']:.3f})")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    if t.cuda.is_available():
        print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
    axes[0].bar(["48 candidates", "4 candidates"], [q_base, q1_value], color=["#6aa6d8", "#1b6ca8"])
    axes[0].set(title="Q1: search size", ylabel="success rate", ylim=(0, 1))
    axes[1].bar(["gain 1.3", "gain 2.0"], [float(gain_rows[("receding", 1.3)].mean()), q2_value], color=["#6aa6d8", "#c0392b"])
    axes[1].set(title="Q2: actuator gain", ylim=(0, 1))
    axes[2].bar(["1 step", "2 steps", "4 steps"], [q3_values[k] for k in "ABC"], color=["#e59866", "#6aa6d8", "#1b6ca8"])
    axes[2].set(title="Q3: episode length", ylim=(0, 1))
    axes[3].bar(["grey, small", "red, large"], [q_base, q4_value], color=["#6aa6d8", "#c0392b"])
    axes[3].set(title="Q4: look of the blob", ylim=(0, 1))
    axes[4].bar(["learned", "shuffled", "random direction"], [q5_learned, q5_value, q5_rows["random direction"]["overlap"]], color=["#1b6ca8", "#c0392b", "#7f8c8d"])
    axes[4].set(title="Q5: overlap with joint-1 probe")
    fig.tight_layout()
    plt.show()
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.1, 0.25, 0.55, 0.65], "Q2": [0.12, 0.45, 0.6, 0.8], "Q4": [0.03, 0.08, 0.15, 0.45], "Q5": [0.02, 0.04, 0.08, 0.15]}
    measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    q3_key = Ranking.from_values(q3_values, eps=0.05).key_text
    assert q3_key == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {q3_key}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%
