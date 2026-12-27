# %%


MAIN = __name__ == "__main__"

# %%

import copy
import itertools
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from IPython import get_ipython
from torch import Tensor, nn
from tqdm.auto import tqdm

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter14_jepa_world_models.exercises.part2_vjepa import tests, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
t.set_float32_matmul_precision("high")  # faster on recent GPUs
if MAIN:
    plt.style.use("seaborn-v0_8-white")

# %%

def matched_paths(slow: float, fast: float, bar_left: float, radius: float = utils.RADIUS, last_frame: int = 7, frames: int = 16) -> tuple[Tensor, Tensor]:
    """The ball's centre in every frame, for the slow and for the fast ball."""
    last_x = bar_left + radius - slow  # one slow step later, the ball's left edge touches the edge of the bar
    steps = t.arange(frames) - last_frame
    return last_x + slow * steps, last_x + fast * steps


if MAIN:
    tests.test_matched_paths(matched_paths)

# %%

SLOW, FAST, LAST_FRAME = 0.015, 0.05, 7  # speeds in picture widths per frame
NOWHERE = t.full((16,), 10.0)  # a ball far outside the picture: a clip without a ball

if MAIN:
    slow_path, fast_path = matched_paths(SLOW, FAST, utils.WIDE_BAR[0], last_frame=LAST_FRAME)
    scenes = utils.random_scenes(32)
    show = {
        "slow, behind the bar": utils.draw_clip(slow_path, scenes[0], 256, utils.WIDE_BAR),
        "fast, behind the bar": utils.draw_clip(fast_path, scenes[0], 256, utils.WIDE_BAR),
        "fast, in front of the bar": utils.draw_clip(fast_path, scenes[0], 256, utils.WIDE_BAR, show_through=1.0),
    }
    utils.plot_clip_strip(list(show.values()), list(show), frames=(0, 3, 6, 7, 8, 11, 15))
    plt.show()
    same = [utils.draw_clip(slow_path, s, 256, utils.WIDE_BAR)[f].equal(utils.draw_clip(fast_path, s, 256, utils.WIDE_BAR)[f]) for s in scenes for f in range(LAST_FRAME, 16)]
    print(f"frames {LAST_FRAME} to 15 are identical in the slow and the fast clip: {sum(same)} of {len(same)} pairs of frames")

# %%

@t.no_grad()
def extract_video_features(encode, clips: Tensor, mean: tuple, std: tuple, grid: tuple[int, int, int], batch_size: int = 16, device="cpu", dtype=t.float32) -> Tensor:
    """Normalise `clips` [n, frames, 3, H, W] (values in [0, 1]), run `encode` in batches and return float32 CPU tokens [n, *grid, d]."""
    mean = t.tensor(mean, device=device, dtype=dtype).view(3, 1, 1)
    std = t.tensor(std, device=device, dtype=dtype).view(3, 1, 1)
    out = []
    for batch in clips.split(batch_size):
        tokens = encode((batch.to(device=device, dtype=dtype) - mean) / std)
        out.append(tokens.reshape(len(batch), *grid, -1).float().cpu())
    return t.cat(out)

# %%

GRID, IMAGENET = (8, 16, 16), (utils.IMAGENET_MEAN, utils.IMAGENET_STD)
DTYPE = t.float16 if device.type == "cuda" else t.float32


def ball_tokens(path: Tensor, scenes: list[utils.Scene], show_through: float = 0.0, bar: tuple[float, float] | None = utils.WIDE_BAR) -> Tensor:
    """Draw the ball on `path` in every scene, run V-JEPA 2's encoder, and keep the two rows the ball touches: [scenes, 8, 2, 16, 1024]."""
    out = []
    for i in range(0, len(scenes), 4):
        clips = t.stack([utils.draw_clip(path.to(device), scene, 256, bar, show_through) for scene in scenes[i : i + 4]])
        tokens = extract_video_features(utils.vjepa2_encoder(vjepa2), clips, *IMAGENET, GRID, batch_size=4, device=device, dtype=DTYPE)
        out.append(utils.ball_rows(F.layer_norm(tokens, tokens.shape[-1:]), scenes[i : i + 4]))
    return t.cat(out)


if MAIN:
    vjepa2 = utils.load_vjepa2(device).to(DTYPE)
    no_ball = ball_tokens(NOWHERE, scenes)
    front = {"slow": ball_tokens(slow_path, scenes, show_through=1.0), "fast": ball_tokens(fast_path, scenes, show_through=1.0)}
    print("tokens of the fast ball in front of the bar:", tuple(front["fast"].shape), "= [scenes, time slices, rows, columns, width]")

# %%

def difference_map(tokens: Tensor, without_ball: Tensor) -> Tensor:
    """How far each token moved, relative to its own length. [..., time, rows, columns, d] twice -> [..., time, columns]."""
    return ((tokens - without_ball).norm(dim=-1) / without_ball.norm(dim=-1)).mean(-2)

# %%

if MAIN:
    difference = difference_map(front["fast"][0], no_ball[0])
    print("                column " + "".join(f"{c:5d}" for c in range(16)))
    for s in range(8):
        print(f"slice {s} (frames {2 * s:2d}-{2 * s + 1:2d})" + "  " + "".join(f"{v:5.2f}" for v in difference[s].tolist()))

# %%

def fit_ball_detector(slow: Tensor, fast: Tensor, slow_col: Tensor, fast_col: Tensor, min_gap: int = 2) -> tuple[Tensor, Tensor]:
    """`slow` and `fast` are tokens [scenes, time, rows, columns, d]; `slow_col` and `fast_col` [time] say where the ball is. Returns (direction [d], no_ball [d])."""
    with_ball, without_ball = [], []
    for s in range(slow.shape[1]):
        i, j = round(slow_col[s].item()), round(fast_col[s].item())
        if abs(i - j) < min_gap:
            continue
        with_ball += [slow[:, s, :, i], fast[:, s, :, j]]
        without_ball += [slow[:, s, :, j], fast[:, s, :, i]]
    ball, no_ball = t.cat(with_ball).flatten(0, 1).mean(0), t.cat(without_ball).flatten(0, 1).mean(0)
    direction = ball - no_ball
    return direction / (direction @ direction), no_ball


def ball_map(tokens: Tensor, detector: tuple[Tensor, Tensor]) -> Tensor:
    """Score every token and average the rows: [..., time, rows, columns, d] -> [..., time, columns]."""
    direction, no_ball = detector
    return ((tokens - no_ball) @ direction).mean(-2)


if MAIN:
    tests.test_fit_ball_detector(fit_ball_detector, ball_map)

# %%

if MAIN:
    slow_col, fast_col = utils.token_columns(slow_path), utils.token_columns(fast_path)
    fit, held_out = slice(0, 16), slice(16, 32)
    detector = fit_ball_detector(front["slow"][fit], front["fast"][fit], slow_col, fast_col)
    one_scene = ball_map(front["fast"][held_out][0], detector)
    print("the ball is over column", [round(c, 1) for c in fast_col.tolist()])
    print("                column " + "".join(f"{c:5d}" for c in range(16)))
    for s in range(8):
        print(f"slice {s} (frames {2 * s:2d}-{2 * s + 1:2d})" + "  " + "".join(f"{v:5.1f}" for v in one_scene[s].tolist()))

# %%

if MAIN:
    behind = {"slow": ball_tokens(slow_path, scenes), "fast": ball_tokens(fast_path, scenes)}
    stays = t.where(t.arange(8) < 4, t.nan, utils.token_columns(slow_path)[3])
    paths = {"slow path": slow_col, "fast path": fast_col, "stays where it was": stays}
    
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True, layout="constrained")
    for row, speed in zip(axes, ["slow", "fast"]):
        for ax, tokens, where in zip(row, [front, behind], ["in front of", "behind"]):
            image = utils.draw_trace(ax, ball_map(tokens[speed][held_out], detector).mean(0), paths)
            ax.axhline(3.5, color="white", ls="--", lw=1)
            ax.text(15.3, 3.65, "covered from here on" if where == "behind" else "", color="white", fontsize=8, ha="right", va="top")
            ax.set_title(f"{speed} ball, {where} the bar", fontsize=10)
    axes[0, 0].legend(fontsize=7, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    fig.colorbar(image, ax=axes, label="ball score (1 = a visible ball)")
    plt.show()

# %%

def path_contrast(slow_maps: Tensor, fast_maps: Tensor, slow_col: Tensor, fast_col: Tensor, slices: tuple[int, ...]) -> Tensor:
    """How much more each scene's trace is on its own ball's path than on the other ball's path: [scenes]."""
    per_slice = []
    for s in slices:
        i, j = round(slow_col[s].item()), round(fast_col[s].item())
        slow_clip = slow_maps[:, s, i] - slow_maps[:, s, j]
        fast_clip = fast_maps[:, s, j] - fast_maps[:, s, i]
        per_slice.append((slow_clip + fast_clip) / 2)
    return t.stack(per_slice).mean(0)


if MAIN:
    tests.test_path_contrast(path_contrast)

# %%

from chapter0_fundamentals.exercises.part7_foundations_toolkit.solutions import bootstrap_ci

t.set_default_dtype(t.float32)  # [0.7] works in float64, and importing it switches the default for everything that follows

HIDDEN_SLICES = (5, 6, 7)


def mean_and_interval(per_scene: Tensor) -> tuple[float, float, float]:
    """The mean over scenes and its 95% bootstrap interval."""
    low, high = bootstrap_ci(per_scene.numpy(), lambda x: x.mean(-1), n_boot=5000, alpha=0.05, rng=np.random.default_rng(0))
    return per_scene.mean().item(), low, high


if MAIN:
    for name, tokens in [("in front of the bar", front), ("behind the bar", behind)]:
        contrast = path_contrast(*(ball_map(tokens[speed][held_out], detector) for speed in ["slow", "fast"]), slow_col, fast_col, HIDDEN_SLICES)
        print(f"ball {name:20s} contrast {{:+.3f}}, 95% interval ({{:+.3f}}, {{:+.3f}})".format(*mean_and_interval(contrast)))

# %%

def still_maps(slow_col: Tensor, fast_col: Tensor, slices: tuple[int, ...]) -> tuple[Tensor, Tensor]:
    """Two maps [1, 8, 16] with scores between 0 and 1 that never change over time, and get as high a contrast as possible."""
    still_slow, still_fast = t.zeros(1, 8, 16), t.zeros(1, 8, 16)
    for s in slices:
        still_slow[:, :, round(slow_col[s].item())] = 1
        still_fast[:, :, round(fast_col[s].item())] = 1
    return still_slow, still_fast


if MAIN:
    tests.test_still_maps(still_maps)
if MAIN:
    print(f"contrast without any movement: {path_contrast(*still_maps(slow_col, fast_col, HIDDEN_SLICES), slow_col, fast_col, HIDDEN_SLICES).item():.3f}")

# %%

def shuffled_contrast(slow_maps: Tensor, fast_maps: Tensor, slow_col: Tensor, fast_col: Tensor, slices: tuple[int, ...]) -> Tensor:
    """The path contrast of each scene, averaged over all orders of the maps' time slices in `slices`: [scenes]."""
    per_order = []
    for order in itertools.permutations(slices):
        slow_shuffled, fast_shuffled = slow_maps.clone(), fast_maps.clone()
        slow_shuffled[:, list(slices)] = slow_maps[:, list(order)]
        fast_shuffled[:, list(slices)] = fast_maps[:, list(order)]
        per_order.append(path_contrast(slow_shuffled, fast_shuffled, slow_col, fast_col, slices))
    return t.stack(per_order).mean(0)


if MAIN:
    tests.test_shuffled_contrast(shuffled_contrast)

# %%

def tracking(name: str, slow_maps: Tensor, fast_maps: Tensor, slow_col: Tensor, fast_col: Tensor, slices: tuple[int, ...] = HIDDEN_SLICES) -> dict[str, tuple[float, float, float]]:
    """The contrast and its moving part, each as (mean, low, high) over the scenes."""
    contrast = path_contrast(slow_maps, fast_maps, slow_col, fast_col, slices)
    moving = contrast - shuffled_contrast(slow_maps, fast_maps, slow_col, fast_col, slices)
    result = {"contrast": mean_and_interval(contrast), "moving part": mean_and_interval(moving)}
    print(f"{name:37s}" + " | ".join("{} {:+.3f} ({:+.3f}, {:+.3f})".format(label, *numbers) for label, numbers in result.items()))
    return result


if MAIN:
    encoder_results = {
        name: tracking(name, *(ball_map(tokens[speed][held_out], detector) for speed in ["slow", "fast"]), slow_col, fast_col)
        for name, tokens in [("ball in front of the bar", front), ("ball behind the bar", behind)]
    }

# %%

if MAIN:
    ghost_results = {}
    for show_through in [0.0, 0.05, 0.1, 0.2, 0.4, 1.0]:
        maps = [ball_map(ball_tokens(path, scenes[held_out], show_through), detector) for path in [slow_path, fast_path]]
        ghost_results[show_through] = tracking(f"show_through {show_through:.2f}", *maps, slow_col, fast_col)
    
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for label, color in [("contrast", "#1b6ca8"), ("moving part", "#d1495b")]:
        means, lows, highs = np.array([result[label] for result in ghost_results.values()]).T
        ax.errorbar(range(len(means)), means, yerr=[means - lows, highs - means], fmt="o", capsize=4, color=color, label=label)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(range(6), ["0\n(hidden)", "0.05", "0.1", "0.2", "0.4", "1\n(visible)"])
    ax.set(xlabel="how much of the ball shows through the bar", title="How faint can a ball be?")
    ax.legend()
    plt.show()

# %%

if MAIN:
    hidden_detector = fit_ball_detector(behind["slow"][fit][:, 4:], behind["fast"][fit][:, 4:], slow_col[4:], fast_col[4:])
    refit = {}
    for which, part in [("fitted on", fit), ("held out", held_out)]:
        maps = [ball_map(behind[speed][part], hidden_detector) for speed in ["slow", "fast"]]
        refit[which] = tracking(f"hidden ball, scenes {which}", *maps, slow_col, fast_col)

# %%

if MAIN:
    def rolling(speed: float, last_frame: int = LAST_FRAME) -> Tensor:
        """The path of a ball that rolls at `speed` and slips behind the bar after `last_frame`, at the same place as our two balls."""
        return slow_path[LAST_FRAME] + speed * (t.arange(16) - last_frame)
    
    
    same_speed = {}
    late_and_early = [rolling(0.0375, last_frame) for last_frame in [7, 3]]
    visible_detector = fit_ball_detector(front["slow"][fit][:, 4:], front["fast"][fit][:, 4:], slow_col[4:], fast_col[4:])
    for where, show_through, own_detector in [("in front", 1.0, visible_detector), ("behind", 0.0, hidden_detector)]:
        pair = [ball_tokens(path, scenes[held_out], show_through) for path in late_and_early]
        for label, which in [("old detector", detector), ("refitted detector", own_detector)]:
            name = f"{where}, {label}"
            same_speed[name] = tracking(name, *(ball_map(tokens, which) for tokens in pair), *(utils.token_columns(path) for path in late_and_early))

# %%

if MAIN:
    pooled = {speed: behind[speed][:, list(HIDDEN_SLICES)].mean((1, 2, 3)) for speed in ["slow", "fast"]}  # [scenes, d]
    signature = pooled["fast"][fit].mean(0) - pooled["slow"][fit].mean(0)
    middle = (pooled["fast"][fit].mean(0) + pooled["slow"][fit].mean(0)) / 2
    says_fast = {speed: (pooled[speed][held_out] - middle) @ signature > 0 for speed in ["slow", "fast"]}
    correct = (~says_fast["slow"]).sum().item() + says_fast["fast"].sum().item()
    print(f"slow or fast, from the empty-looking slices: {correct} of {len(scenes)} held-out clips right")

# %%

if MAIN:
    videomae = utils.load_videomae(device).to(DTYPE)
    
    
    def videomae_tokens(path: Tensor, show_through: float) -> Tensor:
        clips = t.stack([utils.draw_clip(path.to(device), scene, 224, utils.WIDE_BAR, show_through) for scene in scenes])
        tokens = extract_video_features(utils.videomae_encoder(videomae), clips, *IMAGENET, (8, 14, 14), batch_size=4, device=device, dtype=DTYPE)
        return utils.ball_rows(F.layer_norm(tokens, tokens.shape[-1:]), scenes)
    
    
    mae_cols = [utils.token_columns(path, 14) for path in [slow_path, fast_path]]
    mae_front, mae_behind = ([videomae_tokens(path, show_through) for path in [slow_path, fast_path]] for show_through in [1.0, 0.0])
    mae_detector = fit_ball_detector(*(tokens[fit] for tokens in mae_front), *mae_cols)
    mae_results = {}
    for name, pair in [("visible ball", mae_front), ("hidden ball", mae_behind)]:
        mae_results[name] = tracking(f"VideoMAE, {name}", *(ball_map(tokens[held_out], mae_detector) for tokens in pair), *mae_cols)
    del videomae

# %%

if MAIN:
    mask_tokens = vjepa2.predictor.embeddings.mask_tokens
    print("shape:", tuple(mask_tokens.shape))
    print("length of each mask token:", [round(length, 3) for length in mask_tokens.float().flatten(1).norm(dim=1).tolist()])

# %%

@t.no_grad()
def predict_masked_tokens(model, clips: Tensor, masked: Tensor, mask_token: int = 0) -> Tensor:
    """What the predictor expects at the masked places, from the visible tokens alone: [n, masked tokens, d]."""
    visible_idx, masked_idx = (~masked).nonzero()[:, 0], masked.nonzero()[:, 0]

    def places(idx: Tensor) -> Tensor:
        return idx[None].expand(len(clips), -1)

    h = model.encoder.embeddings(clips)[:, visible_idx]  # the hidden tokens are gone before any attention
    for block in model.encoder.layer:
        h = block(h, places(visible_idx))[0]
    context = model.predictor.embeddings.predictor_embeddings(model.encoder.layernorm(h))

    blanks = model.predictor.embeddings.mask_tokens[mask_token].expand(len(clips), len(masked_idx), -1)
    h = t.cat([context, blanks.to(context.dtype)], dim=1)
    for block in model.predictor.layer:
        h = block(h, places(t.cat([visible_idx, masked_idx])))[0]
    return model.predictor.proj(model.predictor.layernorm(h[:, len(visible_idx) :]))


if MAIN:
    tests.test_predict_masked_tokens(predict_masked_tokens)

# %%

FUTURE = t.arange(8 * 16 * 16) >= 4 * 16 * 16  # time slices 4 to 7


def predicted_tokens(path: Tensor, scenes: list[utils.Scene], bar: tuple[float, float] | None = None, show_through: float = 0.0, mask_token: int = 0, hidden: Tensor = FUTURE, draw: Callable = utils.draw_clip) -> Tensor:
    """Let the model predict slices 4 to 7 of each clip from the tokens that aren't `hidden`; keep the two rows of the ball: [scenes, 4, 2, 16, 1024]."""
    mean, std = (t.tensor(x, device=device).view(3, 1, 1) for x in IMAGENET)
    out = []
    for i in range(0, len(scenes), 4):
        clips = t.stack([draw(path.to(device), scene, 256, bar, show_through) for scene in scenes[i : i + 4]])
        tokens = predict_masked_tokens(vjepa2, ((clips - mean) / std).to(DTYPE), hidden.to(device), mask_token)[:, -int(FUTURE.sum()) :]
        tokens = F.layer_norm(tokens.float().cpu(), tokens.shape[-1:]).reshape(len(clips), 4, 16, 16, -1)
        out.append(utils.ball_rows(tokens, scenes[i : i + 4]))
    return t.cat(out)

# %%

if MAIN:
    futures = {speed: ball_map(predicted_tokens(path, scenes[held_out]), detector) for speed, path in [("slow", slow_path), ("fast", fast_path)]}
    
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4), sharex=True, sharey=True, layout="constrained")
    for row, speed in zip(axes, ["slow", "fast"]):
        past = ball_map(ball_tokens({"slow": slow_path, "fast": fast_path}[speed], scenes[held_out], bar=None), detector)[:, :4]
        columns = {
            "bar, ball in front (encoder)": ball_map(front[speed][held_out], detector),
            "bar, ball behind (encoder)": ball_map(behind[speed][held_out], detector),
            "NO bar, future cut out (predictor)": t.cat([past, futures[speed]], dim=1),
        }
        for ax, (title, maps) in zip(row, columns.items()):
            image = utils.draw_trace(ax, maps.mean(0), paths)
            ax.axhline(3.5, color="white", ls="--", lw=1)
            note = "covered from here on" if "behind" in title else "predicted from here on" if "NO bar" in title else ""
            ax.text(15.3, 3.65, note, color="white", fontsize=8, ha="right", va="top")
            ax.set_title(f"{speed} ball, {title}", fontsize=10)
    axes[0, 0].legend(fontsize=7, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    fig.colorbar(image, ax=axes, label="ball score (1 = a visible ball)")
    plt.show()
    future_result = tracking("predictor, no bar", futures["slow"], futures["fast"], slow_col[4:], fast_col[4:], (1, 2, 3))
    print("brightest score of the predicted fast ball in slices 4 to 7:", [round(score, 2) for score in futures["fast"].mean(0).amax(1).tolist()])

# %%

def scan_speeds(maps: Tensor, start_col: float, speeds: Tensor, steps: Tensor) -> Tensor:
    """Average score of each map [scenes, time, columns] along the line of every candidate speed: [scenes, speeds]."""
    last = maps.shape[-1] - 1
    cols = (start_col + speeds[:, None] * steps).clamp(0, last)  # [speeds, time]
    low = cols.floor().long().clamp(max=last - 1)
    share = cols - low
    time = t.arange(maps.shape[1])
    return ((1 - share) * maps[:, time, low] + share * maps[:, time, low + 1]).mean(-1)


if MAIN:
    tests.test_scan_speeds(scan_speeds)

# %%

if MAIN:
    STEPS = 2.0 * t.arange(4) - 3  # frames from the middle of time slices 4 to 7
    CANDIDATES = t.linspace(-0.08, 0.08, 81)  # picture widths per frame
    
    
    def line_scores(maps: Tensor) -> Tensor:
        """The best score of any line with each candidate speed, over all starting columns: [scenes, speeds]."""
        return t.stack([scan_speeds(maps, column / 2, 16 * CANDIDATES, STEPS) for column in range(31)]).amax(0)
    
    
    def implied_speeds(maps: Tensor) -> Tensor:
        """The speed of the line that collects the highest score in each map [scenes, 4, 16]: [scenes]."""
        return CANDIDATES[line_scores(maps).argmax(1)]
    
    
    true_speeds = [-0.045, -0.03, -0.015, 0.0, 0.015, 0.03, 0.045]
    speed_maps = {speed: ball_map(predicted_tokens(rolling(speed), scenes[held_out]), detector) for speed in true_speeds}
    speed_results = {speed: mean_and_interval(implied_speeds(maps)) for speed, maps in speed_maps.items()}
    still_results = {speed: implied_speeds(maps.mean(1, keepdim=True).expand(-1, 4, -1)).mean().item() for speed, maps in speed_maps.items()}
    for speed, (mean, low, high) in speed_results.items():
        print(f"true speed {speed:+.3f}: predicted ball moves at {mean:+.3f}, 95% interval ({low:+.3f}, {high:+.3f}); the same map without its order in time {still_results[speed]:+.3f}")
    utils.plot_speed_scan({speed: line_scores(maps).mean(0) for speed, maps in speed_maps.items()}, CANDIDATES, speed_results)
    plt.show()

# %%

if MAIN:
    bar_futures = {(speed, 0.0): ball_map(predicted_tokens(path, scenes[held_out], bar=utils.WIDE_BAR), detector) for speed, path in [("slow", slow_path), ("fast", fast_path)]}
    bar_results = {"behind the bar": tracking("predictor, ball behind the bar", bar_futures["slow", 0.0], bar_futures["fast", 0.0], slow_col[4:], fast_col[4:], (1, 2, 3))}

# %%

if MAIN:
    for speed, path in [("slow", slow_path), ("fast", fast_path)]:
        bar_futures[speed, 1.0] = ball_map(predicted_tokens(path, scenes[held_out], bar=utils.WIDE_BAR, show_through=1.0), detector)
    bar_results["in front of the bar"] = tracking("predictor, ball in front of the bar", bar_futures["slow", 1.0], bar_futures["fast", 1.0], slow_col[4:], fast_col[4:], (1, 2, 3))
    
    fig = plt.figure(figsize=(9, 6.6), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.8])
    future_paths = {name: cols[4:] for name, cols in paths.items()}
    for k, (name, show_through) in enumerate([("in front of", 1.0), ("behind", 0.0)]):
        clip = utils.draw_clip(fast_path, scenes[held_out][0], 256, utils.WIDE_BAR, show_through)
        for j, frame in enumerate([5, 7]):
            ax = fig.add_subplot(grid[0, 2 * k + j])
            ax.imshow(clip[frame].permute(1, 2, 0).numpy())
            ax.set(xticks=[], yticks=[], title=f"{name}, frame {frame}")
        ax = fig.add_subplot(grid[1, 2 * k : 2 * k + 2])
        image = utils.draw_trace(ax, bar_futures["fast", show_through].mean(0), future_paths, first_slice=4)
        ax.set_title(f"fast ball {name} the bar: the predicted future", fontsize=10)
    fig.colorbar(image, ax=ax, label="ball score")
    plt.show()

# %%

if MAIN:
    play_path = slow_path[LAST_FRAME] - 0.05 * (t.arange(16) - 5).abs() + 0.1  # rolls to the right until frame 5, then back
    play_mask_token = 0
    
    play_future = ball_map(predicted_tokens(play_path, scenes[held_out], mask_token=play_mask_token), detector).mean(0)
    play_past = ball_map(ball_tokens(play_path, scenes[held_out], bar=None), detector).mean(0)[:4]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    fig.colorbar(utils.draw_trace(ax, t.cat([play_past, play_future]), {"the ball": utils.token_columns(play_path)}), label="ball score")
    ax.axhline(3.5, color="white", ls="--", lw=1)
    ax.set_title("your ball: seen above the line, predicted below it", fontsize=10)
    plt.show()

# %%

class VideoPredictor(nn.Module):
    def __init__(self, grid: tuple[int, int, int], d_model: int = 96, d_pred: int = 64, depth: int = 2, heads: int = 4):
        super().__init__()
        self.inp = nn.Linear(d_model, d_pred)
        self.mask_token = nn.Parameter(t.zeros(d_pred))
        self.register_buffer("pos", utils.sincos_3d(grid, d_pred), persistent=False)
        self.blocks = nn.ModuleList(utils.Block(d_pred, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d_pred)
        self.out = nn.Linear(d_pred, d_model)

    def forward(self, context: Tensor, visible_idx: Tensor, masked_idx: Tensor) -> Tensor:
        visible = self.inp(context) + self.pos[visible_idx]
        blanks = (self.mask_token + self.pos[masked_idx]).expand(len(context), -1, -1)
        x = t.cat([visible, blanks], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x[:, len(visible_idx) :]))


if MAIN:
    tests.test_video_predictor(VideoPredictor)

# %%

def film(paths: list[Tensor], bars: list[tuple[float, float]], scenes: list[utils.Scene], on_top_from: int = 16, frames: int = 16) -> Tensor:
    """Tokens of hidden balls, with a path and a bar of its own for every scene: [scenes, frames / 2, 2, 16, 1024], in float16.

    From frame `on_top_from` on, the ball is drawn on top of the bar (16: never). `frames=8` shows the encoder the first eight frames only.
    """
    out = []
    for i in range(0, len(scenes), 4):
        batch = list(zip(paths[i : i + 4], scenes[i : i + 4], bars[i : i + 4]))
        clips = t.stack([utils.draw_clip(path.to(device), scene, 256, bar) for path, scene, bar in batch])
        if on_top_from < 16:
            on_top = t.stack([utils.draw_clip(path.to(device), scene, 256, bar, show_through=1.0) for path, scene, bar in batch])
            clips[:, on_top_from:] = on_top[:, on_top_from:]
        tokens = extract_video_features(utils.vjepa2_encoder(vjepa2), clips[:, :frames], *IMAGENET, (frames // 2, 16, 16), batch_size=4, device=device, dtype=DTYPE)
        out.append(utils.ball_rows(F.layer_norm(tokens, tokens.shape[-1:]), scenes[i : i + 4]).half())
    return t.cat(out)


if MAIN:
    rng = np.random.default_rng(1)
    train_scenes = utils.random_scenes(512, seed=1)
    train_bars = [(rng.uniform(0.2, 0.45), 1.0) for _ in train_scenes]
    # `rng.uniform(4, 8)` is the moment at which the last bit of the ball disappears, in frames.
    train_paths = [bar[0] + utils.RADIUS + rng.uniform(0.01, 0.06) * (t.arange(16) - rng.uniform(4, 8)) for bar in train_bars]
    past = film(train_paths, train_bars, train_scenes, frames=8)
    futures_to_learn = {
        "what will be seen": film(train_paths, train_bars, train_scenes)[:, 4:],
        "what is there": film(train_paths, train_bars, train_scenes, on_top_from=8)[:, 4:],
    }
    print("past:", tuple(past.shape), " future:", tuple(futures_to_learn["what is there"].shape))

# %%

if MAIN:
    train_cols = t.stack([utils.token_columns(path) for path in train_paths])[:, 4:].round().long()  # [clips, 4]
    inside = train_cols <= 15  # some fast balls have left the picture by the end
    for target, future in futures_to_learn.items():
        maps = ball_map(future.float(), detector)  # [clips, 4, 16]
        on_ball = maps.gather(2, train_cols.clamp(max=15)[..., None])[..., 0][inside].mean().item()
        print(f"{target:18s} ball score in the ball's column {on_ball:+.2f}, average over all columns {maps.mean().item():+.2f}")

# %%

def train_predictor(past: Tensor, future: Tensor, steps: int = 600, batch_size: int = 32, lr: float = 2e-3, seed: int = 0, d_pred: int = 128, wrong_pasts: bool = False) -> nn.Module:
    """A `VideoPredictor` trained to predict the tokens `future` from the tokens `past`, both [clips, slices, rows, columns, d]."""
    t.manual_seed(seed)
    clips, slices, rows, columns, d = past.shape
    predictor = VideoPredictor((2 * slices, rows, columns), d, d_pred, depth=3).to(past.device)
    visible_idx, masked_idx = t.arange(2 * slices * rows * columns, device=past.device).chunk(2)
    optimizer = t.optim.AdamW(predictor.parameters(), lr=lr, weight_decay=0.05, fused=True)
    scheduler = t.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        batch = t.randint(0, clips, (batch_size,), device=past.device)
        source = t.randint(0, clips, (batch_size,), device=past.device) if wrong_pasts else batch
        prediction = predictor(past[source].flatten(1, 3).float(), visible_idx, masked_idx)
        loss = (prediction - future[batch].flatten(1, 3).float()).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return predictor.eval()

# %%

if MAIN:
    trained_maps, trained_results, paired = {}, {}, {}
    pairs = [(SLOW, FAST), (0.025, 0.06)]
    cols = {speed: utils.token_columns(rolling(speed))[4:] for pair in pairs for speed in pair}
    test_past = {speed: film([rolling(speed)] * 16, [utils.WIDE_BAR] * 16, scenes[held_out], frames=8).to(device) for speed in cols}
    conditions = {
        "what will be seen": (futures_to_learn["what will be seen"], False),
        "what is there": (futures_to_learn["what is there"], False),
        "wrong pasts": (futures_to_learn["what is there"], True),
    }
    visible_idx, masked_idx = t.arange(256, device=device).chunk(2)
    for condition, (targets, wrong_pasts) in conditions.items():
        per_seed = {speed: [] for speed in cols}
        for seed in range(3):
            predictor = train_predictor(past.to(device), targets.to(device), seed=seed, wrong_pasts=wrong_pasts)
            for speed, tokens in test_past.items():
                with t.no_grad():
                    predicted = predictor(tokens.flatten(1, 3).float(), visible_idx, masked_idx)
                per_seed[speed].append(ball_map(predicted.reshape(16, 4, 2, 16, -1).cpu(), detector))
        trained_maps[condition] = {speed: t.stack(maps) for speed, maps in per_seed.items()}  # [seeds, scenes, 4, 16]
    
    for a, b in pairs:
        contrast = {}
        for condition, maps in trained_maps.items():
            args = (maps[a].mean(0), maps[b].mean(0), cols[a], cols[b])
            trained_results[condition, (a, b)] = tracking(f"{condition}, {a} / {b}", *args, (1, 2, 3))
            contrast[condition] = path_contrast(*args, (1, 2, 3))
            seeds = [path_contrast(maps[a][k], maps[b][k], cols[a], cols[b], (1, 2, 3)).mean().item() for k in range(3)]
            print("    contrast for each training seed: " + ", ".join(f"{x:+.3f}" for x in seeds))
        paired[a, b] = mean_and_interval(contrast["what is there"] - contrast["what will be seen"])
        print("    'what is there' minus 'what will be seen', scene by scene: {:+.3f} ({:+.3f}, {:+.3f})".format(*paired[a, b]))
    
    fig, axes = plt.subplots(3, 2, figsize=(9.5, 8.4), sharex=True, sharey=True, layout="constrained")
    for row, condition in zip(axes, conditions):
        for ax, speed in zip(row, [SLOW, FAST]):
            image = utils.draw_trace(ax, trained_maps[condition][speed].mean((0, 1)), {"slow path": cols[SLOW], "fast path": cols[FAST]}, first_slice=4)
            ax.set_title(f"{'slow' if speed == SLOW else 'fast'} hidden ball; trained on: {condition}", fontsize=10)
    axes[0, 0].legend(fontsize=7, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    fig.colorbar(image, ax=axes, label="ball score")
    plt.show()

# %%

def sample_tube_mask(grid_hw: tuple[int, int], mask_ratio: float, generator: t.Generator) -> Tensor:
    """A random union of rectangles on a height x width token grid, covering at least `mask_ratio` of it (True = masked)."""
    height, width = grid_hw
    mask = t.zeros(height, width, dtype=t.bool)

    def draw(low: int, high: int) -> int:
        return int(t.randint(low, high, (1,), generator=generator))

    while mask.float().mean() < mask_ratio:
        h, w = draw(2, max(3, height // 2 + 1)), draw(2, max(3, width // 2 + 1))
        top, left = draw(0, height - h + 1), draw(0, width - w + 1)
        proposal = mask.clone()
        proposal[top : top + h, left : left + w] = True
        if not proposal.all():
            mask = proposal
    return mask


if MAIN:
    examples = [sample_tube_mask((8, 8), 0.6, t.Generator().manual_seed(seed)) for seed in range(4)]
    print("four tube masks, seen from the front (# = hidden in every frame)")
    for row in range(8):
        print("   ".join("".join(" #" if hidden else " ." for hidden in mask[row].tolist()) for mask in examples))

# %%

class VideoEncoder(nn.Module):
    def __init__(self, grid: tuple[int, int, int], d_model: int = 96, depth: int = 3, heads: int = 4, tubelet: tuple[int, int, int] = (2, 4, 4)):
        super().__init__()
        self.embed = nn.Conv3d(3, d_model, tubelet, stride=tubelet)
        self.register_buffer("pos", utils.sincos_3d(grid, d_model), persistent=False)
        self.blocks = nn.ModuleList(utils.Block(d_model, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, videos: Tensor, visible_idx: Tensor | None = None) -> Tensor:
        x = self.embed(videos.permute(0, 2, 1, 3, 4))  # Conv3d wants channels before time: [n, d, time, height, width]
        x = x.flatten(2).transpose(1, 2) + self.pos
        if visible_idx is not None:
            x = x[:, visible_idx]
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


if MAIN:
    tests.test_video_encoder(VideoEncoder)

# %%

if MAIN:
    g = t.Generator().manual_seed(0)
    constant, varying = 2 * t.randn(96, generator=g), t.randn(4096, 96, generator=g)
    shrink = [1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 3e-4, 1e-4, 0]
    print("      s   layer target   batch target      (loss of the best constant prediction)")
    for s in shrink:
        z = constant + s * varying
        targets = [F.layer_norm(z, z.shape[-1:]), (z - z.mean(0)) / (z.std(0) + 1e-3)]
        print(f"{s:7g}" + "".join(f"{(x - x.median(0).values).abs().mean():15.3f}" for x in targets))

# %%

from chapter14_jepa_world_models.exercises.part1_ijepa_from_scratch.solutions import update_target_encoder


class SmallVJEPA(nn.Module):
    def __init__(self, grid: tuple[int, int, int], d_model: int = 96, depth: int = 3, heads: int = 4, momentum: float = 0.99, target_norm: str = "batch", eps: float = 1e-3):
        super().__init__()
        self.grid, self.momentum, self.target_norm, self.eps = grid, momentum, target_norm, eps
        self.context_encoder = VideoEncoder(grid, d_model, depth, heads)
        self.target_encoder = copy.deepcopy(self.context_encoder).requires_grad_(False)
        self.predictor = VideoPredictor(grid, d_model, heads=heads)

    def loss(self, videos: Tensor, mask: Tensor) -> Tensor:
        """One V-JEPA loss on a batch; `mask` is a flat boolean [tokens], True = masked."""
        visible_idx, masked_idx = (~mask).nonzero()[:, 0], mask.nonzero()[:, 0]
        prediction = self.predictor(self.context_encoder(videos, visible_idx), visible_idx, masked_idx)
        with t.no_grad():
            z = self.target_encoder(videos)[:, masked_idx]
            if self.target_norm == "layer":
                target = F.layer_norm(z, z.shape[-1:])
            else:
                target = (z - z.mean(0)) / (z.std(0) + self.eps)
        return (prediction - target).abs().mean()

    def after_step(self) -> None:
        update_target_encoder(self.context_encoder, self.target_encoder, self.momentum)

    def features(self, videos: Tensor) -> Tensor:
        return self.target_encoder(videos)


if MAIN:
    tests.test_small_vjepa(SmallVJEPA)

# %%

def bouncing_clips(n: int, generator: t.Generator) -> Tensor:
    """`n` clips of one bouncing ball, [n, 16, 3, 32, 32], on the generator's device."""
    place, angle, speed = (t.rand(n, 1, k, generator=generator, device=generator.device) for k in (2, 1, 1))
    velocity = 0.06 * speed * t.cat([(2 * t.pi * angle).cos(), (2 * t.pi * angle).sin()], -1)
    return utils.render_balls(utils.simulate_bounces(0.08 + 0.84 * place, velocity, 16), 32, occluder=False)


def tube_mask(generator: t.Generator) -> Tensor:
    """A new tube mask for the 8 x 8 x 8 grid, flat: True where a token is hidden."""
    return utils.expand_tube_mask(sample_tube_mask((8, 8), 0.6, generator), 8)

# %%

if MAIN:
    test_clips = bouncing_clips(256, t.Generator(device).manual_seed(99))
    test_mask = tube_mask(t.Generator().manual_seed(99)).to(device)


@t.no_grad()
def measure(model: SmallVJEPA, videos: Tensor, mask: Tensor) -> tuple[float, float, float]:
    """The model's loss, the loss of the best constant answer, and the spread of the raw targets over the clips."""
    z = model.target_encoder(videos)[:, mask]
    target = F.layer_norm(z, z.shape[-1:]) if model.target_norm == "layer" else (z - z.mean(0)) / (z.std(0) + model.eps)
    lazy_loss = (target - target.median(0).values).abs().mean()
    return model.loss(videos, mask).item(), lazy_loss.item(), z.std(0).mean().item()


def train_and_watch(target_norm: str, seed: int = 0, eps: float = 1e-3, steps: int = 2000) -> list[tuple[int, float, float, float]]:
    """Train a `SmallVJEPA` and return `(step, loss, lazy_loss, spread)` on the test clips for every 100th step and the last."""
    t.manual_seed(seed)
    model = SmallVJEPA((8, 8, 8), target_norm=target_norm, eps=eps).to(device)
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = t.optim.AdamW(trained, lr=1e-3, weight_decay=0.04, fused=True)
    scheduler = t.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=steps, pct_start=0.1)
    clip_rng, mask_rng = t.Generator(device).manual_seed(seed), t.Generator().manual_seed(seed)
    curve = []
    for step in tqdm(range(steps + 1), desc=f"{target_norm} target, seed {seed}", leave=False):
        if step % 100 == 0 or step == steps:
            curve.append((step, *measure(model, test_clips, test_mask)))
        if step == steps:
            break
        loss = model.loss(bouncing_clips(64, clip_rng), tube_mask(mask_rng).to(device))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(trained, 1.0)
        optimizer.step()
        scheduler.step()
        model.after_step()
    return curve

# %%

if MAIN:
    curves = {target_norm: [train_and_watch(target_norm, seed) for seed in range(3)] for target_norm in ["layer", "batch"]}
    
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for (target_norm, runs), color in zip(curves.items(), ["#d1495b", "#1b6ca8"]):
        for seed, curve in enumerate(runs):
            step, loss, lazy_loss, spread = zip(*curve)
            left.plot(step, loss, color=color, alpha=0.8, label=f"{target_norm} target: the model" if seed == 0 else None)
            left.plot(step, lazy_loss, ":", color=color, alpha=0.8, label=f"{target_norm} target: the lazy predictor" if seed == 0 else None)
            right.plot(step, spread, color=color, alpha=0.8, label=f"{target_norm} target" if seed == 0 else None)
    left.set(xlabel="training step", ylabel="loss on test clips", ylim=(0, None), title="How well is the target predicted? (three seeds)")
    right.set(xlabel="training step", ylabel="spread between clips", ylim=(0, None), title="How different are the clips to the target encoder?")
    left.legend(fontsize=8)
    right.legend(fontsize=8)
    plt.show()
    for target_norm, runs in curves.items():
        for seed, curve in enumerate(runs):
            step, loss, lazy_loss, spread = curve[-1]
            lowest = min(row[3] for row in curve)
            print(f"{target_norm} target, seed {seed}: loss {loss:.3f}, lazy predictor {lazy_loss:.3f} (ratio {loss / max(lazy_loss, 1e-9):.2f}), spread {curve[0][3]:.3f} at the start, {lowest:.3f} at its lowest, {spread:.3f} at the end")

# %%

if MAIN:
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "vanishes", "stays" or "moves"
        "Q2": "",  # "a" to "e", from here on
        "Q3": "",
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

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Word
    
    quiz = Quiz({
        "Q1": Word("moves", points=2, choices=("vanishes", "stays", "moves")),
        "Q2": Interval("d", points=2),
        "Q3": Interval("c", points=3),
        "Q4": Interval("a", points=2),
        "Q5": Interval("e", points=3),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    def swapped(*args) -> Tensor:
        """`draw_clip`, with the two frames of every time slice in the wrong order."""
        return utils.draw_clip(*args).unflatten(0, (8, 2)).flip(1).flatten(0, 1)
    
    
    new_scenes = [scene for seed in range(200, 205) for scene in utils.random_scenes(16, seed=seed)]
    digits = utils.load_mnist_digits(len(new_scenes), seed=3)
    time_slice = t.arange(8 * 16 * 16) // (16 * 16)
    quiz_maps = {
        "the lesson's ball": ball_map(predicted_tokens(rolling(0.045), new_scenes), detector),
        "a digit": ball_map(predicted_tokens(rolling(0.045), new_scenes, draw=utils.draw_digits(digits)), detector),
        "two slices": ball_map(predicted_tokens(rolling(0.045), new_scenes, hidden=(time_slice != 2) & (time_slice != 3)), detector),
        "one slice": ball_map(predicted_tokens(rolling(0.045), new_scenes, hidden=time_slice != 3), detector),
        "frames swapped": ball_map(predicted_tokens(rolling(0.045), new_scenes, draw=swapped), detector),
    }
    speed_per_set = {name: implied_speeds(maps).reshape(5, 16).mean(1).tolist() for name, maps in quiz_maps.items()}
    peak_score = {name: maps.mean(0)[1:].amax(1).mean().item() for name, maps in quiz_maps.items()}
    print("speed of the predicted ball (true speed +0.045), and its brightest score in slices 5 to 7")
    for name, speeds in speed_per_set.items():
        print(f"  {name:18s} {np.mean(speeds):+.3f}   for each set of 16 scenes: {', '.join(f'{x:+.3f}' for x in speeds)}   score {peak_score[name]:.2f}")
    percent = {name: [100 * x / y for x, y in zip(speed_per_set[name], speed_per_set["the lesson's ball"])] for name in ["two slices", "one slice"]}
    print(f"speed from two slices, in percent of the speed from four: {np.mean(percent['two slices']):.0f}%   ({', '.join(f'{x:.0f}%' for x in percent['two slices'])})")
    
    columns_off = {"last seen in frame 7": [], "last seen in frame 3": []}
    lost_past = {name: film([rolling(0.0375, last_frame=int(name[-1]))] * 80, [utils.WIDE_BAR] * 80, new_scenes, frames=8) for name in columns_off}
    for seed in range(3):
        predictor = train_predictor(past.to(device), futures_to_learn["what is there"].to(device), seed=seed)
        for name, errors in columns_off.items():
            with t.no_grad():
                predicted = predictor(lost_past[name].to(device).flatten(1, 3).float(), *t.arange(256, device=device).chunk(2))
            maps = ball_map(predicted.reshape(80, 4, 2, 16, -1).cpu(), detector)
            true_columns = utils.token_columns(rolling(0.0375, last_frame=int(name[-1])))[4:]
            errors.append((maps.argmax(-1) - true_columns)[:, 1:].abs().mean().item())
    print("small predictor trained on what is there: distance of the brightest column from the ball, for three training seeds")
    for name, errors in columns_off.items():
        print(f"  {name}: {np.mean(errors):.2f} columns   ({', '.join(f'{x:.2f}' for x in errors)})")
    big_constant = [train_and_watch("batch", seed, eps=1.0) for seed in range(3)]
    final_ratio = {name: [curve[-1][1] / curve[-1][2] for curve in runs] for name, runs in {**curves, "batch, constant 1": big_constant}.items()}
    print("small V-JEPA after 2000 steps, for three seeds: loss / lazy loss")
    for name, ratios in final_ratio.items():
        print(f"  {name:18s} {np.mean(ratios):.2f}   ({', '.join(f'{x:.2f}' for x in ratios)})")
    print(
        f"  with the constant 1: loss {np.mean([curve[-1][1] for curve in big_constant]):.4f}, spread {np.mean([curve[0][3] for curve in big_constant]):.3f} "
        f"at the start and {np.mean([curve[-1][3] for curve in big_constant]):.3f} at the end"
    )
    # The written key must match what these runs produced.
    EDGES = {
        "Q1": [0.01],  # one word: "moves" from 0.01 on, if the score is at least 0.15
        "Q2": [20, 45, 70, 90],
        "Q3": [-0.03, -0.01, 0.01, 0.03],
        "Q4": [1, 2, 3, 4.5],
        "Q5": [0.3, 0.6, 0.8, 1.0],
    }
    quiz_values = {"Q2": percent["two slices"], "Q3": speed_per_set["frames swapped"], "Q4": columns_off["last seen in frame 3"], "Q5": final_ratio["batch, constant 1"]}
    utils.plot_quiz_runs(
        {
            "Q1: a digit": {"ball": speed_per_set["the lesson's ball"], "*digit": speed_per_set["a digit"]},
            "Q2: half the past": {"4 slices": [100.0], "*2 slices": percent["two slices"], "1 slice": percent["one slice"]},
            "Q3: frames swapped": {"in order": speed_per_set["the lesson's ball"], "*swapped": speed_per_set["frames swapped"]},
            "Q4: lost early": {"in frame 7": columns_off["last seen in frame 7"], "*in frame 3": columns_off["last seen in frame 3"]},
            "Q5: a bigger constant": {"layer": final_ratio["layer"], "batch,\n0.001": final_ratio["batch"], "*batch,\n1": final_ratio["batch, constant 1"]},
        },
        EDGES,
        ylabels=["predicted speed", "speed, % of four slices", "predicted speed", "columns off", "loss / lazy loss"],
    )
    plt.show()
    for name, values in quiz_values.items():
        letter = interval_of(np.mean(values), EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, the runs say {letter} ({np.mean(values):.4g})"
    word = "vanishes" if peak_score["a digit"] < 0.15 else "moves" if np.mean(speed_per_set["a digit"]) >= 0.01 else "stays"
    assert quiz.questions["Q1"].key == word, f"Q1: the key says {quiz.questions['Q1'].key}, the runs say {word}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%
