# %%


MAIN = __name__ == "__main__"

# %%

import copy
import itertools
import sys
from functools import partial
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
    """The mean over scenes and its 95% bootstrap interval. Scenes without a value (NaN) are left out."""
    per_scene = per_scene[~per_scene.isnan()]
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

def column_error(maps: Tensor, cols: Tensor, slices: tuple[int, ...] = HIDDEN_SLICES) -> Tensor:
    """How many columns the brightest spot of each map is away from the ball, averaged over `slices`: [scenes]. `cols` is [time] or [scenes, time]."""
    maps, cols = maps[:, list(slices)], cols.expand(len(maps), -1)[:, list(slices)]
    counts = (cols <= maps.shape[-1] - 1) & (maps.amax(-1) > maps.amin(-1))
    return (maps.argmax(-1) - cols).abs().where(counts, t.nan).nanmean(1)


def tracking(name: str, slow_maps: Tensor, fast_maps: Tensor, slow_col: Tensor, fast_col: Tensor, slices: tuple[int, ...] = HIDDEN_SLICES) -> dict[str, tuple[float, float, float]]:
    """The contrast, its moving part and the distance of the brightest column from the ball, each as (mean, low, high) over the scenes."""
    contrast = path_contrast(slow_maps, fast_maps, slow_col, fast_col, slices)
    moving = contrast - shuffled_contrast(slow_maps, fast_maps, slow_col, fast_col, slices)
    off = t.stack([column_error(slow_maps, slow_col, slices), column_error(fast_maps, fast_col, slices)]).nanmean(0)
    result = {"contrast": mean_and_interval(contrast), "moving part": mean_and_interval(moving), "columns off": mean_and_interval(off)}
    print(f"{name:36s}" + " | ".join("{} {:+.3f} ({:+.3f}, {:+.3f})".format(label, *result[label]) for label in ["contrast", "moving part"]) + f" | off by {result['columns off'][0]:.1f}")
    return result


if MAIN:
    g = t.Generator().manual_seed(0)
    follows = [F.one_hot(cols.round().long(), 16).float().expand(16, -1, -1) for cols in [slow_col, fast_col]]  # 1 in the ball's column, 0 elsewhere
    made_up = {
        "follows its ball": follows,
        "never moves": [maps.expand(16, -1, -1) for maps in still_maps(slow_col, fast_col, HIDDEN_SLICES)],
        "anywhere but the other ball": [1 - follows[1], 1 - follows[0]],
        "random numbers": [t.rand(16, 8, 16, generator=g) for _ in range(2)],
    }
    for name, maps in made_up.items():
        slightly_uneven = [m + 0.001 * t.rand(m.shape, generator=g) for m in maps]  # so that equally bright columns take turns at being the brightest
        tracking(name, *slightly_uneven, slow_col, fast_col)

# %%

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
    refit = tracking("hidden ball, refitted detector", *(ball_map(behind[speed][held_out], hidden_detector) for speed in ["slow", "fast"]), slow_col, fast_col)

# %%

LAST_PLACE = utils.WIDE_BAR[0] + utils.RADIUS - SLOW  # where both of your balls are in frame 7


def rolling(speed: float, last_frame: int = LAST_FRAME) -> Tensor:
    """The path of a ball that rolls at `speed` and slips behind the bar after `last_frame`, at the same place as our two balls."""
    return LAST_PLACE + speed * (t.arange(16) - last_frame)

# %%

if MAIN:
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
    cols = (start_col + speeds[:, None] * steps).clamp(0, last)  # [speeds, time]; a line that leaves the picture stays at its edge
    low = cols.floor().long().clamp(max=last - 1)
    share = cols - low
    time = t.arange(maps.shape[1])
    return ((1 - share) * maps[:, time, low] + share * maps[:, time, low + 1]).mean(-1)

# %%

if MAIN:
    STEPS = 2.0 * t.arange(4) - 3  # frames from the middle of time slices 4 to 7
    CANDIDATES = t.linspace(-0.08, 0.08, 81)  # picture widths per frame
    
    
    def line_scores(maps: Tensor) -> Tensor:
        """The best score of any line with each candidate speed, over all starting columns: [scenes, speeds]."""
        return t.stack([scan_speeds(maps, column / 2, 16 * CANDIDATES, STEPS) for column in range(31)]).amax(0)
    
    
    def implied_speeds(maps: Tensor) -> Tensor:
        """The speed of the line that collects the highest score in each map [scenes, 4, 16]: [scenes]. NaN if no line scores 0.15 (a visible ball scores 1): no trace, no speed."""
        best, which = line_scores(maps).max(1)
        return CANDIDATES[which].where(best >= 0.15, t.nan)
    
    
    true_speeds = [-0.045, -0.03, -0.015, 0.0, 0.015, 0.03, 0.045]
    speed_maps = {speed: ball_map(predicted_tokens(rolling(speed), scenes[held_out]), detector) for speed in true_speeds}
    speeds_found = {speed: implied_speeds(maps) for speed, maps in speed_maps.items()}
    speed_results = {speed: mean_and_interval(found) for speed, found in speeds_found.items()}
    drawn = {speed: t.exp(-((t.arange(16) - utils.token_columns(rolling(speed))[4:, None]) ** 2) / 2)[None] for speed in true_speeds}
    watched = {speed: ball_map(ball_tokens(rolling(speed), scenes[held_out], bar=None), detector)[:, 4:] for speed in true_speeds}
    watched_speeds = {speed: implied_speeds(maps).nanmean().item() for speed, maps in watched.items()}
    for speed, (mean, low, high) in speed_results.items():
        miss = (speeds_found[speed] - speed).abs().nanmean().item()
        print(f"true speed {speed:+.3f}: predicted ball moves at {mean:+.3f}, 95% interval ({low:+.3f}, {high:+.3f}); a single scene is off by {miss:.3f} on average")
        print(f"{'':20s} the same search on an exact trace: {implied_speeds(drawn[speed]).item():+.3f}, on the encoder's map of the whole film: {watched_speeds[speed]:+.3f}")
    still_speeds = t.stack([CANDIDATES[line_scores(maps.mean(1, keepdim=True).expand(-1, 4, -1)).argmax(1)] for maps in speed_maps.values()])
    print(f"the same maps without their order in time: speeds from {still_speeds.min().item():.3f} to {still_speeds.max().item():.3f}")
    utils.plot_speed_scan({speed: line_scores(maps).mean(0) for speed, maps in speed_maps.items()}, CANDIDATES, speed_results, watched_speeds)
    plt.show()

# %%

if MAIN:
    time_slice = t.arange(8 * 16 * 16) // (16 * 16)  # the time slice of every token
    for label, shown in [("slices 0 to 3", [0, 1, 2, 3]), ("slice 3 only", [3]), ("slice 0 only", [0])]:
        for speed in [-0.045, 0.045]:
            maps = ball_map(predicted_tokens(rolling(speed), scenes[held_out], hidden=~t.isin(time_slice, t.tensor(shown))), detector)
            found = implied_speeds(maps)
            print(
                f"true speed {speed:+.3f}, the model sees {label:13s}: speed {found.nanmean().item():+.3f}, from {(~found.isnan()).sum().item():2d} of 16 maps with a trace; "
                f"brightest score in slice 4 {maps[:, 0].amax(1).mean().item():.2f}"
            )

# %%

def two_speed_path(between: float, inside: float) -> Tensor:
    """The path of a ball that moves at speed `between` from time slice to time slice, and at speed `inside` within each of them: [16]."""
    middles = rolling(between).reshape(8, 2).mean(1, keepdim=True)
    return (middles + inside * t.tensor([-0.5, 0.5])).flatten()


if MAIN:
    tests.test_two_speed_path(two_speed_path, rolling)

# %%

if MAIN:
    motion_maps, motion_speeds = {}, {}
    for between in [-0.045, 0.0, 0.045]:
        for inside in [-0.045, 0.0, 0.045]:
            path = two_speed_path(between, inside)
            seen = ball_map(ball_tokens(path, scenes[held_out], bar=None), detector)[:, :4]
            predicted = ball_map(predicted_tokens(path, scenes[held_out]), detector)
            motion_maps[between, inside] = t.cat([seen, predicted], dim=1).mean(0)
            speed, low, high = motion_speeds[between, inside] = mean_and_interval(implied_speeds(predicted))
            print(f"from slice to slice {between:+.3f}, inside every slice {inside:+.3f}: predicted ball moves at {speed:+.3f} ({low:+.3f}, {high:+.3f})")
    utils.plot_motion_grid(motion_maps, motion_speeds)
    plt.show()

# %%

def stumbling_path(speed: float, pauses: tuple[int, ...]) -> Tensor:
    """The path of a ball that rolls at `speed`, but stays where it is from frame f to frame f + 1 for every f in `pauses`: [16]."""
    steps = t.tensor([0.0 if f in pauses else speed for f in range(15)])
    x = F.pad(steps.cumsum(0), (1, 0))
    return x - x[LAST_FRAME] + rolling(speed)[LAST_FRAME]


if MAIN:
    tests.test_stumbling_path(stumbling_path, rolling)

# %%

if MAIN:
    inside_pairs = [(2, 4)]
    between_pairs = [(1, 3), (3, 5)]
    
    
    tests.test_pause_films(inside_pairs, between_pairs)

# %%

if MAIN:
    def speed_kept(film: Callable[[float], Tensor], speed: float, draw: Callable = utils.draw_clip) -> Tensor:
        """The predicted ball's speed in percent of the true one. `film(speed)` is the ball's path. Averaged over a ball to the left and one to the right: [scenes]."""
        maps = {v: ball_map(predicted_tokens(film(v), scenes[held_out], draw=draw), detector) for v in (-speed, speed)}
        return 100 * t.stack([implied_speeds(m) / v for v, m in maps.items()]).nanmean(0)
    
    
    def print_speeds_kept(films: dict[str, tuple[Callable, Callable]]) -> None:
        """One line per film: the mean over the scenes and its 95% interval, for balls at 0.03 and at 0.045."""
        print(f"{'speed the predicted ball keeps':36s}{'at 0.030':>14s}{'at 0.045':>22s}")
        for name, (film, draw) in films.items():
            print(f"  {name:34s}" + "   ".join("{:4.0f}% ({:3.0f}% to {:3.0f}%)".format(*mean_and_interval(speed_kept(film, speed, draw))) for speed in [0.03, 0.045]))
    
    
    print_speeds_kept({
        "even ball": (rolling, utils.draw_clip),
        **{f"pauses {a} and {b}, inside the pairs": (partial(stumbling_path, pauses=(a, b)), utils.draw_clip) for a, b in inside_pairs},
        **{f"pauses {a} and {b}, between the pairs": (partial(stumbling_path, pauses=(a, b)), utils.draw_clip) for a, b in between_pairs},
        "even ball, a neighbour hops": (rolling, utils.draw_hopping_neighbour),
        "even ball that blinks": (rolling, utils.draw_blinking_ball),
    })

# %%

if MAIN:
    four_films = {
        "rolls evenly": rolling,
        "every picture twice": partial(two_speed_path, inside=0.0),
        "one pause, in the middle": partial(stumbling_path, pauses=(3,)),
        "one pause, in the last step": partial(stumbling_path, pauses=(6,)),
    }
    four_maps = {name: ball_map(predicted_tokens(film(0.045), scenes[held_out]), detector) for name, film in four_films.items()}
    four_kept = {name: speed_kept(film, 0.045).mean().item() for name, film in four_films.items()}
    for name, maps in four_maps.items():
        print(f"{name:28s} keeps {four_kept[name]:3.0f}% of its speed; brightest score in the last slice {maps[:, 3].amax(1).mean().item():.2f}")
    utils.plot_last_step({name: film(0.045) for name, film in four_films.items()}, {name: maps.mean(0) for name, maps in four_maps.items()}, four_kept)
    plt.show()

# %%

if MAIN:
    print_speeds_kept({
        "pause in the last step": (partial(stumbling_path, pauses=(6,)), utils.draw_clip),
        "the same, a neighbour hops": (partial(stumbling_path, pauses=(6,)), utils.draw_hopping_neighbour),
    })

# %%

if MAIN:
    pause_speeds = {"no pause": mean_and_interval(speed_kept(rolling, 0.045))}
    for f in range(7):
        pause_speeds[f"{f} to {f + 1}"] = mean_and_interval(speed_kept(partial(stumbling_path, pauses=(f,)), 0.045))
    for name, (mean, low, high) in pause_speeds.items():
        print(f"{name:9s} the predicted ball keeps {mean:3.0f}% of its speed ({low:.0f}% to {high:.0f}%)")
    utils.plot_pauses(pause_speeds)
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
        if k == 0:
            ax.legend(fontsize=7, loc="upper left", frameon=True, facecolor="white", framealpha=0.9)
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

def random_clips(n: int, seed: int) -> tuple[list[Tensor], list[tuple[float, float]], list[utils.Scene]]:
    """The paths, bars and scenes of `n` random clips. In each of them the ball is behind the bar completely from frame 8 on."""
    for_paths, for_scenes = np.random.SeedSequence(seed).spawn(2)  # two streams: started from the same seed, the scenes would repeat the numbers behind the paths
    rng = np.random.default_rng(for_paths)
    bars = [(rng.uniform(0.2, 0.45), 1.0) for _ in range(n)]
    paths = [left + utils.RADIUS + rng.uniform(0.01, 0.06) * (t.arange(16) - rng.uniform(4, 8)) for left, _ in bars]
    return paths, bars, utils.random_scenes(n, seed=for_scenes)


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
    train_paths, train_bars, train_scenes = random_clips(512, seed=1)
    past = film(train_paths, train_bars, train_scenes, frames=8)
    futures_to_learn = {
        "what will be seen": film(train_paths, train_bars, train_scenes)[:, 4:],
        "what is there": film(train_paths, train_bars, train_scenes, on_top_from=8)[:, 4:],
    }
    print("past:", tuple(past.shape), " future:", tuple(futures_to_learn["what is there"].shape))

# %%

if MAIN:
    test_pairs = {"meet in frame 7": [slow_path, fast_path], "start together": [0.18 + speed * t.arange(16) for speed in [0.03, 0.045]]}
    test_cols = {pair: [utils.token_columns(path)[4:] for path in paths] for pair, paths in test_pairs.items()}
    sheet_maps, sheet_results = {}, {}
    for pair, paths_of_pair in test_pairs.items():
        print(f"two balls that {pair}")
        for target, on_top_from in [("what will be seen", 16), ("what is there", 8)]:
            sheets = [film([path] * 16, [utils.WIDE_BAR] * 16, scenes[held_out], on_top_from=on_top_from)[:, 4:] for path in paths_of_pair]
            sheet_maps[target, pair] = [ball_map(tokens.float(), detector) for tokens in sheets]
            sheet_results[target, pair] = tracking(f"  answer sheet, {target}", *sheet_maps[target, pair], *test_cols[pair], (1, 2, 3))

# %%

def train_predictor(past: Tensor, future: Tensor, steps: int = 600, batch_size: int = 32, lr: float = 2e-3, seed: int = 0, d_pred: int = 128, wrong_pasts: str | None = None) -> nn.Module:
    """A `VideoPredictor` trained to predict the tokens `future` from the tokens `past`, both [clips, slices, rows, columns, d]."""
    t.manual_seed(seed)
    clips, slices, rows, columns, d = past.shape
    predictor = VideoPredictor((2 * slices, rows, columns), d, d_pred, depth=3).to(past.device)
    visible_idx, masked_idx = t.arange(2 * slices * rows * columns, device=past.device).chunk(2)
    optimizer = t.optim.AdamW(predictor.parameters(), lr=lr, weight_decay=0.05, fused=True)
    scheduler = t.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps, pct_start=0.1)
    picks, others = (t.Generator(past.device).manual_seed(k) for k in (seed + 1000, seed + 2000))
    partner = t.randperm(clips, generator=others, device=past.device)
    for _ in range(steps):
        batch = source = t.randint(0, clips, (batch_size,), generator=picks, device=past.device)
        if wrong_pasts == "fixed":
            source = partner[batch]
        elif wrong_pasts == "redrawn":
            source = t.randint(0, clips, (batch_size,), generator=others, device=past.device)
        prediction = predictor(past[source].flatten(1, 3).float(), visible_idx, masked_idx)
        loss = (prediction - future[batch].flatten(1, 3).float()).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    predictor.trained_with = {"seed": seed, "wrong_pasts": wrong_pasts}  # a label, so that a test can tell the controls apart
    return predictor.eval()


@t.no_grad()
def predicted_maps(predictor: nn.Module, past: Tensor) -> Tensor:
    """The ball maps [clips, 4, 16] of what one of our predictors expects in slices 4 to 7, from the tokens `past` of slices 0 to 3."""
    visible_idx, masked_idx = t.arange(256, device=device).chunk(2)
    predicted = predictor(past.to(device).flatten(1, 3).float(), visible_idx, masked_idx)
    return ball_map(predicted.reshape(len(past), 4, 2, 16, -1).cpu(), detector)

# %%

if MAIN:
    trained, trained_maps, trained_results = {}, {}, {}
    conditions = {
        "what will be seen": ("what will be seen", None),
        "what is there": ("what is there", None),
        "wrong pasts, fixed": ("what is there", "fixed"),
        "wrong pasts, redrawn": ("what is there", "redrawn"),
    }
    for condition, (target, wrong_pasts) in conditions.items():
        trained[condition] = [train_predictor(past.to(device), futures_to_learn[target].to(device), seed=seed, wrong_pasts=wrong_pasts) for seed in range(3)]
    
    test_pasts = {pair: [film([path] * 16, [utils.WIDE_BAR] * 16, scenes[held_out], frames=8) for path in paths_of_pair] for pair, paths_of_pair in test_pairs.items()}
    for pair in test_pairs:
        print(f"two balls that {pair}")
        for condition, predictors in trained.items():
            maps = [t.stack([predicted_maps(predictor, tokens) for predictor in predictors]) for tokens in test_pasts[pair]]  # one per ball: [seeds, scenes, 4, 16]
            trained_maps[condition, pair] = [m.mean(0) for m in maps]
            trained_results[condition, pair] = tracking(f"  {condition}", *trained_maps[condition, pair], *test_cols[pair], (1, 2, 3))
            print("      contrast of each seed: " + ", ".join(f"{path_contrast(maps[0][k], maps[1][k], *test_cols[pair], (1, 2, 3)).mean().item():+.3f}" for k in range(3)))
    
    lines = {"path of the slower ball": test_cols["start together"][0], "path of the faster ball": test_cols["start together"][1], "stays where it was": t.full((4,), 5.8)}
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey=True, layout="constrained")
    for k, row in enumerate(axes):
        for ax, condition in zip(row, conditions):
            image = utils.draw_trace(ax, trained_maps[condition, "start together"][k].mean(0), lines, first_slice=4)
            ax.set_title(f"{['slower', 'faster'][k]} ball; {condition}", fontsize=10)
            ax.label_outer()
    axes[0, 0].legend(fontsize=7, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    fig.colorbar(image, ax=axes, label="ball score")
    plt.show()
    
    
    tests.test_experiment(trained, test_pasts, trained_maps, predicted_maps, film, scenes[held_out], test_pairs)

# %%

if MAIN:
    new_paths, new_bars, new_clip_scenes = random_clips(64, seed=777)
    new_past = film(new_paths, new_bars, new_clip_scenes, frames=8)
    true_cols = t.stack([utils.token_columns(path) for path in new_paths])[:, 4:]  # [clips, 4]
    
    
    def miss(guess: Tensor) -> Tensor:
        """How many columns each guess [clips, 4] is off, averaged over slices 5 to 7, as long as the ball is in the picture: [clips]."""
        return (guess - true_cols).abs()[:, 1:].where(true_cols[:, 1:] <= 15, t.nan).nanmean(1)
    
    
    def brightest(maps: Tensor) -> Tensor:
        return maps.argmax(-1).float()
    
    
    def off_by(name: str, columns_off: Tensor) -> None:
        print(f"  {name:46s}{{:5.2f}}  ({{:5.2f}}, {{:5.2f}})".format(*mean_and_interval(columns_off)))
    
    
    simulated = random_clips(20_000, seed=5)
    one_frame = utils.single_frame_guesses(new_paths, new_bars, *simulated[:2]).round()  # [frames, clips, 4]
    best_frame = min(range(8), key=lambda frame: miss(one_frame[frame]).mean().item())
    linear = utils.fit_linear_map(past, futures_to_learn["what is there"])
    ours, other_past = (brightest(t.stack([predicted_maps(predictor, tokens) for predictor in trained["what is there"]]).mean(0)) for tokens in (new_past, new_past.roll(1, 0)))
    guesses = {
        "stays where it was last seen": utils.last_seen_guesses(new_paths, new_bars).round(),
        f"one frame (frame {best_frame})": one_frame[best_frame],
        "linear map from the tokens": brightest(ball_map(linear(new_past), detector)),
        "first place, and when it vanished": utils.first_place_and_vanishing_guesses(new_paths, new_bars).round(),
        "our predictor, trained on what is there": ours,
        "straight line through two places": t.stack([utils.token_columns(path[0] + (path[2] - path[0]) / 2 * t.arange(16)) for path in new_paths])[:, 4:].round(),
    }
    print("64 new clips: distance from the ball, in columns")
    for name, guess in guesses.items():
        off_by(name, miss(guess))
    off_by("our predictor, with the past of another clip", miss(other_past))
    print("our predictor minus a rule, clip by clip")
    for name in [f"one frame (frame {best_frame})", "first place, and when it vanished"]:
        off_by(name, miss(ours) - miss(guesses[name]))
    utils.plot_column_guesses({name: guess for name, guess in guesses.items() if not name.startswith("linear")}, true_cols)
    plt.show()

# %%

if MAIN:
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 6.4), sharex=True, sharey=True, layout="constrained")
    answers = {}
    for k, (row, path) in enumerate(zip(axes, test_pairs["start together"])):
        answers[k] = {
            "V-JEPA 2's encoder,\nwatching the whole clip": ball_map(ball_tokens(path, scenes[held_out]), detector)[:, 4:],
            "V-JEPA 2's predictor": ball_map(predicted_tokens(path, scenes[held_out], bar=utils.WIDE_BAR), detector),
            "ours, trained on\nwhat will be seen": trained_maps["what will be seen", "start together"][k],
            "ours, trained on\nwhat is there": trained_maps["what is there", "start together"][k],
            "the answer sheet:\nthe ball drawn on the bar": sheet_maps["what is there", "start together"][k],
        }
        watched = ball_map(test_pasts["start together"][k].float(), detector)
        for ax, (title, maps) in zip(row, answers[k].items()):
            image = utils.draw_trace(ax, t.cat([watched, maps], dim=1).mean(0), {"where the ball is": utils.token_columns(path), "stays where it was": t.cat([t.full((3,), t.nan), t.full((5,), 5.8)])})
            ax.axhline(3.5, color="white", ls="--", lw=1)
            ax.label_outer()
            if k == 0:
                ax.set_title(title, fontsize=10.5)
        row[0].set_ylabel(f"{['slower', 'faster'][k]} ball\ntime slice")
    axes[0, 0].legend(fontsize=7, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    fig.colorbar(image, ax=axes, label="ball score (1 = a visible ball)")
    plt.show()
    print("two balls that start together, both behind the bar")
    for title in answers[0]:
        tracking("  " + title.replace("\n", " ").ljust(46), answers[0][title], answers[1][title], *test_cols["start together"], (1, 2, 3))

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

# %%

if MAIN:
    g = t.Generator().manual_seed(0)
    constant, varying = 2 * t.randn(96, generator=g), t.randn(4096, 96, generator=g)
    ball_here = (t.rand(4096, 1, generator=g) < 1 / 15) * t.randn(96, generator=g)  # the same change of the token in every clip with a ball at this place
    shrink = [1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 3e-4, 1e-4, 0]
    print("      s   layer target   batch target   batch target, a ball in 1 of 15 clips     (loss of the best constant prediction)")
    for s in shrink:
        layer, batch, rare = constant + s * varying, constant + s * varying, constant + s * ball_here
        targets = [F.layer_norm(layer, (96,)), (batch - batch.mean(0)) / (batch.std(0) + 1e-3), (rare - rare.mean(0)) / (rare.std(0) + 1e-3)]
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
    test_mask = tube_mask(t.Generator().manual_seed(98)).to(device)


@t.no_grad()
def measure(model: SmallVJEPA, videos: Tensor, mask: Tensor) -> tuple[float, float, float]:
    """The model's loss, the loss of the best constant answer, and the spread of the raw targets over the clips."""
    z = model.target_encoder(videos)[:, mask]
    target = F.layer_norm(z, z.shape[-1:]) if model.target_norm == "layer" else (z - z.mean(0)) / (z.std(0) + model.eps)
    lazy_loss = (target - target.median(0).values).abs().mean()
    return model.loss(videos, mask).item(), lazy_loss.item(), z.std(0).mean().item()


def train_and_watch(target_norm: str, seed: int = 0, eps: float = 1e-3, steps: int = 1000) -> tuple[nn.Module, list[tuple[int, float, float, float]]]:
    """Train a `SmallVJEPA`. Returns it, and `(step, loss, lazy_loss, spread)` on the test clips for every 100th step and the last."""
    t.manual_seed(seed)
    model = SmallVJEPA((8, 8, 8), target_norm=target_norm, eps=eps).to(device)
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = t.optim.AdamW(trained, lr=1e-3, weight_decay=0.04, fused=True)
    scheduler = t.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=steps, pct_start=0.1)
    clip_rng, mask_rng = t.Generator(device).manual_seed(seed + 1000), t.Generator().manual_seed(seed + 2000)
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
    return model.eval(), curve

# %%

if MAIN:
    small_models, curves = {}, {}
    for target_norm in ["layer", "batch"]:
        small_models[target_norm], curves[target_norm] = zip(*[train_and_watch(target_norm, seed) for seed in range(3)])
    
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
            print(
                f"{target_norm} target, seed {seed}: loss {loss:.3f}, lazy predictor {lazy_loss:.3f} (ratio {loss / max(lazy_loss, 1e-9):.2f}; it was {curve[0][2]:.3f} at the start), "
                f"spread {curve[0][3]:.3f} at the start, {lowest:.3f} at its lowest, {spread:.3f} at the end"
            )

# %%

@t.no_grad()
def ball_share(model: SmallVJEPA, videos: Tensor, mask: Tensor) -> tuple[float, float, float]:
    """How clearly the ball shows in the predictor's answers at hidden places, as a share of how clearly it shows in the targets.
    Then how much the targets, and the answers, differ between the hidden places of a clip, relative to how much they differ between clips."""
    visible_idx, masked_idx = (~mask).nonzero()[:, 0], mask.nonzero()[:, 0]
    z = model.target_encoder(videos)[:, masked_idx]
    target = F.layer_norm(z, z.shape[-1:]) if model.target_norm == "layer" else (z - z.mean(0)) / (z.std(0) + model.eps)
    answer = model.predictor(model.context_encoder(videos, visible_idx), visible_idx, masked_idx)

    is_ball = ((videos - utils.BACKGROUND).abs().amax(2) > 0.05).float()  # pixel by pixel: [clips, 16, 32, 32]
    covered = F.avg_pool3d(is_ball, (2, 4, 4)).flatten(1)[:, masked_idx]  # how much of each hidden tubelet is ball
    ball, empty = covered > 0.3, covered == 0

    def mean_where(which: Tensor) -> Tensor:  # over the first 128 clips, for every place: [places, d]
        return (target[:128] * which[:128, :, None]).sum(0) / which[:128].sum(0).clamp(min=1)[:, None]

    direction = (mean_where(ball) - mean_where(empty))[ball[:128].any(0)].mean(0)
    in_target, in_answer = ((x[128:] - mean_where(empty)) @ direction for x in (target, answer))
    share = (in_answer[ball[128:]].mean() - in_answer[empty[128:]].mean()) / (in_target[ball[128:]].mean() - in_target[empty[128:]].mean())
    between_places = [((x - x.mean(0)).std(1).mean() / x.std(0).mean()).item() for x in (target, answer)]
    return share.item(), *between_places


if MAIN:
    for target_norm, models in small_models.items():
        shares, targets_vary, answers_vary = zip(*[ball_share(model, test_clips, test_mask) for model in models])
        print(f"{target_norm} target, for each seed: ball share in the predictor's answers " + ", ".join(f"{share:+.2f}" for share in shares))
        print("    differences between the places of a clip: targets " + ", ".join(f"{x:.2f}" for x in targets_vary) + "; answers " + ", ".join(f"{x:.2f}" for x in answers_vary))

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
        "Q2": Interval("c", points=3),
        "Q3": Interval("a", points=3),
        "Q4": Interval("b", points=2),
        "Q5": Interval("e", points=3),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    new_scenes = [scene for seed in range(200, 205) for scene in utils.random_scenes(16, seed=seed)]
    digits = utils.load_mnist_digits(len(new_scenes), seed=3)
    quiz_maps = {
        "the lesson's ball": ball_map(predicted_tokens(rolling(0.045), new_scenes), detector),
        "a digit": ball_map(predicted_tokens(rolling(0.045), new_scenes, draw=utils.draw_digits(digits)), detector),
    }
    speed_per_set = {name: implied_speeds(maps).reshape(5, 16).nanmean(1).tolist() for name, maps in quiz_maps.items()}
    peak_score = {name: maps.mean(0)[1:].amax(1).mean().item() for name, maps in quiz_maps.items()}
    print("speed of the predicted ball (true speed +0.045), and its brightest score in slices 5 to 7")
    for name, speeds in speed_per_set.items():
        print(f"  {name:18s} {np.mean(speeds):+.3f}   for each set of 16 scenes: {', '.join(f'{x:+.3f}' for x in speeds)}   score {peak_score[name]:.2f}")
    
    last_steps = {}
    print("the last step is 0, 0.5, 1 or 2 times as long as the others (0.03): speed of the predicted ball in multiples of 0.03")
    for length in [0, 0.5, 1, 2]:
        both_ways = []
        for speed in (0.03, -0.03):
            path = rolling(speed)
            path[:7] -= (length - 1) * speed
            both_ways.append(implied_speeds(ball_map(predicted_tokens(path, new_scenes), detector)) / speed)
        last_steps[length] = t.stack(both_ways).nanmean(0).reshape(5, 16).nanmean(1).tolist()
        right, left = (found.nanmean().item() for found in both_ways)
        print(f"  {length:<3} times  {np.mean(last_steps[length]):+.2f}   for each set of 16 scenes: {', '.join(f'{x:+.2f}' for x in last_steps[length])}   to the right {right:+.2f}, to the left {left:+.2f}")
    
    in_front = [film([path] * 80, [utils.WIDE_BAR] * 80, new_scenes, frames=8, on_top_from=0) for path in [slow_path, fast_path]]
    front_contrast, front_peak = {}, {}
    for condition in ["what will be seen", "what is there"]:
        maps = [[predicted_maps(predictor, tokens) for tokens in in_front] for predictor in trained[condition]]
        front_contrast[condition] = [path_contrast(slow, fast, *test_cols["meet in frame 7"], (1, 2, 3)).mean().item() for slow, fast in maps]
        front_peak[condition] = np.mean([m.mean(0)[1:].amax(1).mean().item() for pair in maps for m in pair])
    print("small predictors on a ball in front of the bar: contrast for three training seeds")
    for condition, contrasts in front_contrast.items():
        print(f"  trained on {condition:18s} {np.mean(contrasts):+.3f}   ({', '.join(f'{x:+.3f}' for x in contrasts)})   brightest score in slices 5 to 7: {front_peak[condition]:.2f}")
    
    columns_off = {"last seen in frame 7": [], "last seen in frame 3": []}
    for name, errors in columns_off.items():
        path = rolling(0.0375, last_frame=int(name[-1]))
        lost_past = film([path] * 80, [utils.WIDE_BAR] * 80, new_scenes, frames=8)
        errors.extend(column_error(predicted_maps(predictor, lost_past), utils.token_columns(path)[4:], (1, 2, 3)).mean().item() for predictor in trained["what is there"])
    both_balls = [np.mean(errors) for errors in zip(*columns_off.values())]
    print("small predictors trained on what is there: distance of the brightest column from the ball, for three training seeds")
    for name, errors in {**columns_off, "both": both_balls}.items():
        print(f"  {name:22s} {np.mean(errors):.2f} columns   ({', '.join(f'{x:.2f}' for x in errors)})")
    early, late = (utils.token_columns(rolling(0.0375, last_frame))[5:] for last_frame in [3, 7])
    one_answer = [min(((column - a).abs() + (column - b).abs()).item() / 2 for column in range(16)) for a, b in zip(early, late)]
    print(f"  the best map that ignores the past: {np.mean(one_answer):.2f} columns")
    
    big_constant = [train_and_watch("batch", seed, eps=1.0)[1] for seed in range(3)]
    final_ratio = {name: [curve[-1][1] / curve[-1][2] for curve in runs] for name, runs in {**curves, "batch, constant 1": big_constant}.items()}
    print("small V-JEPA after 1000 steps, for three seeds: loss / lazy loss")
    for name, ratios in final_ratio.items():
        print(f"  {name:18s} {np.mean(ratios):.2f}   ({', '.join(f'{x:.2f}' for x in ratios)})")
    print(
        f"  with the constant 1: loss {np.mean([curve[-1][1] for curve in big_constant]):.4f}, spread {np.mean([curve[0][3] for curve in big_constant]):.3f} "
        f"at the start and {np.mean([curve[-1][3] for curve in big_constant]):.3f} at the end"
    )
    # The written key must match what these runs produced.
    EDGES = {
        "Q1": [0.01],  # one word: "moves" from 0.01 on, if the score is at least 0.15
        "Q2": [-0.6, -0.2, 0.2, 0.7],
        "Q3": [0.1, 0.3, 0.5, 0.8],
        "Q4": [0.3, 0.6, 1.2, 2.5],
        "Q5": [0.3, 0.6, 0.9, 1.1],
    }
    quiz_values = {"Q2": last_steps[0.5], "Q3": front_contrast["what will be seen"], "Q4": both_balls, "Q5": final_ratio["batch, constant 1"]}
    utils.plot_quiz_runs(
        {
            "Q1: a digit": {"ball": speed_per_set["the lesson's ball"], "*digit": speed_per_set["a digit"]},
            "Q2: a short last step": {"pause": last_steps[0], "*half": last_steps[0.5], "even": last_steps[1], "twice as\nlong": last_steps[2]},
            "Q3: in front of the bar": {"*trained on\nseen": front_contrast["what will be seen"], "trained on\nthere": front_contrast["what is there"]},
            "Q4: lost early": {"lost in 7": columns_off["last seen in frame 7"], "lost in 3": columns_off["last seen in frame 3"], "*both": both_balls},
            "Q5: a bigger constant": {"layer": final_ratio["layer"], "batch,\n0.001": final_ratio["batch"], "*batch,\n1": final_ratio["batch, constant 1"]},
        },
        EDGES,
        ylabels=["predicted speed", "speed / 0.03", "path contrast", "columns off", "loss / lazy loss"],
    )
    plt.show()
    for name, values in quiz_values.items():
        letter = interval_of(np.mean(values), EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, the runs say {letter} ({np.mean(values):.4g})"
    word = "vanishes" if peak_score["a digit"] < 0.15 else "moves" if np.mean(speed_per_set["a digit"]) >= 0.01 else "stays"
    assert quiz.questions["Q1"].key == word, f"Q1: the key says {quiz.questions['Q1'].key}, the runs say {word}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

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
