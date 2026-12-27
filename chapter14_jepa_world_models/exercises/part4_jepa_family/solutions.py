# %%


import copy
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display
from tqdm.auto import tqdm

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter14_jepa_world_models"
section = "part4_jepa_family"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part4_jepa_family.tests as tests
import part4_jepa_family.utils as utils

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

MAIN = __name__ == "__main__"

# %%

from part1_ijepa_from_scratch.solutions import collapse_diagnostics, update_target_encoder

# %%

class JEPACore(nn.Module):
    """A context encoder, a predictor and a teacher, with the teacher's update and the distance as switches."""

    def __init__(self, encoder, predictor, teacher="ema", loss="l2", momentum=0.996, teacher_encoder=None):
        super().__init__()
        self.encoder, self.predictor, self.loss_kind, self.momentum, self.teacher_kind = encoder, predictor, loss, momentum, teacher
        if teacher == "shared":
            self.teacher = encoder
        elif teacher == "frozen" and teacher_encoder is not None:
            self.teacher = teacher_encoder
        elif teacher in ("ema", "frozen"):
            self.teacher = copy.deepcopy(encoder)
        else:
            raise ValueError(f"unknown teacher {teacher!r}")
        if teacher != "shared":
            for p in self.teacher.parameters():
                p.requires_grad_(False)

    def target(self, *inputs):
        """The teacher's representation of `inputs` (all arguments go to the teacher). No gradient unless the teacher is shared."""
        if self.teacher_kind == "shared":
            return self.teacher(*inputs)
        with t.no_grad():
            return self.teacher(*inputs)

    def distance(self, prediction, target):
        """The scalar loss between a prediction and a target, for `self.loss_kind`."""
        if self.loss_kind == "l1":
            return (prediction - target).abs().mean()
        if self.loss_kind == "l2":
            return ((prediction - target) ** 2).mean()
        if self.loss_kind == "cos":
            return (1 - F.cosine_similarity(prediction, target, dim=-1)).mean()
        raise ValueError(f"unknown loss {self.loss_kind!r}")

    def update_teacher(self):
        """One teacher update: an EMA step for "ema", nothing otherwise."""
        if self.teacher_kind == "ema":
            update_target_encoder(self.encoder, self.teacher, self.momentum)


if MAIN:
    tests.test_jepa_core(JEPACore)

# %%

from part4_jepa_family.utils import fit_probe, probe_error

PROBE_SPLIT = (slice(0, 2000), slice(2000, 2500), slice(2500, 3500))  # train, validation, test

# %%

def time_views(freq1, phase1, amp1, freq2, phase2, amp2):
    """Two sine waves, 160 samples over one unit of time, cut into (n, 10, 16) patches."""
    time = t.arange(160, device=freq1.device) / 160
    wave = lambda f, p, a: a[:, None] * t.sin(2 * math.pi * f[:, None] * time[None] + p[:, None])
    return (wave(freq1, phase1, amp1) + wave(freq2, phase2, amp2)).reshape(-1, 10, 16)


if MAIN:
    tests.test_time_views(time_views)

# %%

def make_series(n: int, generator: t.Generator, noise: float = 0.1, **amplitudes) -> tuple[t.Tensor, dict[str, t.Tensor]]:
    """`n` noisy series as (n, 10, 16) patches, and the factors that made them. `amplitudes` changes the ranges of the two waves."""
    factors = utils.sample_series_factors(n, generator, device, **amplitudes)
    series = time_views(factors["freq1"], factors["phase1"], factors["amp1"], factors["freq2"], factors["phase2"], factors["amp2"])
    return series + noise * t.randn(series.shape, device=device, generator=generator), factors

# %%

if MAIN:
    utils.plot_series_examples(make_series, t.Generator(device).manual_seed(5))

# %%

class Block(nn.Module):
    """A pre-norm transformer block: attention, then an MLP, each with a residual connection."""

    def __init__(self, d: int, heads: int = 4):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attention = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attention(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


def gather(x, idx):
    """x: (batch, n, d), idx: (batch, k) -> (batch, k, d): the rows of x named by idx."""
    return x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))


class TokenEncoder(nn.Module):
    """Patches -> latents. Given `idx` (the positions of the patches it is shown), it adds the right position embeddings."""

    def __init__(self, patch_dim: int, n_tokens: int, d: int = 64, depth: int = 3):
        super().__init__()
        self.embed = nn.Linear(patch_dim, d)
        self.pos = nn.Parameter(t.randn(1, n_tokens, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d) for _ in range(depth))
        self.norm = nn.LayerNorm(d)

    def forward(self, patches, idx=None):
        pos = self.pos if idx is None else gather(self.pos.expand(len(patches), -1, -1), idx)
        x = self.embed(patches) + pos
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class TokenPredictor(nn.Module):
    """Latents of the visible patches (+ a mask token at each hidden position) -> guesses for the hidden patches' latents."""

    def __init__(self, n_tokens: int, d: int = 64, depth: int = 2):
        super().__init__()
        self.mask_token = nn.Parameter(t.zeros(1, 1, d))
        self.pos = nn.Parameter(t.randn(1, n_tokens, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d) for _ in range(depth))
        self.norm = nn.LayerNorm(d)

    def forward(self, context, visible, hidden):
        pos = lambda idx: gather(self.pos.expand(len(context), -1, -1), idx)
        x = t.cat([context + pos(visible), self.mask_token.expand(len(context), hidden.shape[1], -1) + pos(hidden)], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, context.shape[1] :]

# %%

def random_patch_masks(batch, n_patches, n_visible, generator=None):
    """Uniformly random visible/hidden patch indices, sorted, one split per row."""
    device_ = generator.device if generator is not None else None
    order = t.rand(batch, n_patches, generator=generator, device=device_).argsort(dim=1)
    return order[:, :n_visible].sort(dim=1).values, order[:, n_visible:].sort(dim=1).values


if MAIN:
    tests.test_random_patch_masks(random_patch_masks)

# %%

def masked_step(core, patches, visible, hidden, teacher_sees="all"):
    """The loss of one batch of masked prediction. `core` is a JEPACore over TokenEncoder and TokenPredictor."""
    context = core.encoder(gather(patches, visible), visible)
    prediction = core.predictor(context, visible, hidden)
    if teacher_sees == "hidden":
        target = core.target(gather(patches, hidden), hidden)
    else:
        teacher_input = patches
        if teacher_sees == "visible":
            keep = t.zeros(patches.shape[:2], device=patches.device, dtype=patches.dtype).scatter_(1, visible, 1.0)
            teacher_input = patches * keep[..., None]
        target = gather(core.target(teacher_input), hidden)
    target = F.layer_norm(target, target.shape[-1:])
    return core.distance(prediction, target)


if MAIN:
    tests.test_masked_step(masked_step)

# %%

def train_masked_jepa(
    make_batch, mask_fn, n_tokens: int, patch_dim: int, *, teacher: str = "ema", loss: str = "l2", momentum: float = 0.996,
    teacher_sees: str = "all", shuffled_targets: bool = False, steps: int = 2500, seed: int = 0, batch_size: int = 128, show_progress: bool = True,
) -> JEPACore:
    """Train a masked-prediction JEPA on freshly generated batches. `make_batch(n, generator)` returns patches; `mask_fn(n, generator)` returns (visible, hidden).

    `shuffled_targets=True` is the control: the teacher reads another series' patches (rolled by one in the batch), so the targets say nothing about the visible context.
    """
    t.manual_seed(seed)
    generator = t.Generator(device).manual_seed(seed)
    core = JEPACore(TokenEncoder(patch_dim, n_tokens), TokenPredictor(n_tokens), teacher=teacher, loss=loss, momentum=momentum).to(device)
    if shuffled_targets:
        core.teacher = utils.RolledTeacher(core.teacher)
    optimiser = t.optim.AdamW([p for p in core.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.04)
    for _ in tqdm(range(steps), disable=not show_progress, desc="training"):
        patches = make_batch(batch_size, generator)
        visible, hidden = mask_fn(batch_size, generator)
        step_loss = masked_step(core, patches, visible, hidden, teacher_sees)
        optimiser.zero_grad()
        step_loss.backward()
        optimiser.step()
        core.update_teacher()
    return core.eval()


@t.no_grad()
def encode_tokens(core: JEPACore, patches: t.Tensor) -> np.ndarray:
    """The encoder's latents for whole inputs, averaged over the patches: one vector per example. (The probe reads these.)"""
    return core.encoder(patches).mean(1).cpu().numpy()

# %%

if MAIN:
    make_series_patches = lambda n, generator: make_series(n, generator)[0]
    ts_mask = lambda n, generator: random_patch_masks(n, 10, 3, generator)  # 3 of 10 patches visible
    
    generator = t.Generator(device).manual_seed(1000)  # the probe set: the same series for every encoder
    probe_patches, probe_factors = make_series(3500, generator)
    slow_frequency = probe_factors["freq1"].cpu().numpy()[:, None]
    fast_frequency = probe_factors["freq2"].cpu().numpy()[:, None]
    slow_phase = np.c_[probe_factors["phase1"].cos().cpu().numpy(), probe_factors["phase1"].sin().cpu().numpy()]
    
    
    def train_ts(**choices) -> JEPACore:
        """The time-series instance with TS-JEPA's loss and momentum; `choices` changes anything else."""
        settings = {"teacher": "ema", "loss": "l1", "momentum": 0.998} | choices
        return train_masked_jepa(make_series_patches, settings.pop("mask_fn", ts_mask), 10, 16, **settings)
    
    
    ts_models = {
        "TS-JEPA (EMA, L1)": train_ts(),
        "shuffled-pair twin": train_ts(shuffled_targets=True),
        "collapsed twin": train_ts(teacher="shared"),
    }
    t.manual_seed(0)
    ts_models["random encoder"] = JEPACore(TokenEncoder(16, 10), TokenPredictor(10)).to(device).eval()
    ts_features = {name: encode_tokens(core, probe_patches) for name, core in ts_models.items()}
    for name, features in ts_features.items():
        print(f"{name:<20} slow frequency error {probe_error(features, slow_frequency, PROBE_SPLIT):.3f}")

# %%

def latent_map(features):
    """The first two principal components of (n, d) features: coordinates (n, 2) and the two shares of the variance."""
    centred = features - features.mean(axis=0)
    _, singular, directions = np.linalg.svd(centred, full_matrices=False)
    return centred @ directions[:2].T, singular[:2] ** 2 / (singular**2).sum()


if MAIN:
    tests.test_latent_map(latent_map)

# %%

if MAIN:
    ts_seeds = {0: ts_models["TS-JEPA (EMA, L1)"], 1: train_ts(seed=1, show_progress=False), 2: train_ts(seed=2, show_progress=False)}
    
    
    def mapped(features):
        coords, shares = latent_map(features)
        return {"coords": coords, "shares": shares, "slow": probe_error(features, slow_frequency, PROBE_SPLIT), "fast": probe_error(features, fast_frequency, PROBE_SPLIT)}
    
    
    seed_maps = {seed: mapped(encode_tokens(core, probe_patches)) for seed, core in ts_seeds.items()}
    untrained_map = mapped(ts_features["random encoder"])
    fourier_map = mapped(np.abs(np.fft.rfft(probe_patches.flatten(1).cpu().numpy())))  # no network: 81 Fourier magnitudes per series
    utils.plot_latent_map(probe_patches.flatten(1).cpu().numpy(), slow_frequency[:, 0], fast_frequency[:, 0], seed_maps[0], untrained_map, fourier_map)
    for seed, m in seed_maps.items():
        print(f"seed {seed}: slow frequency error {m['slow']:.3f}, fast {m['fast']:.3f}")

# %%

if MAIN:
    utils.plot_riddle(seed_maps[0]["coords"], untrained_map["coords"], slow_frequency[:, 0])  # the picture that opens the lesson

# %%

if MAIN:
    ts_rows = []
    for name, features in ts_features.items():
        ts_rows.append({
            "encoder": name,
            "slow frequency error": probe_error(features, slow_frequency, PROBE_SPLIT),
            "fast frequency error": probe_error(features, fast_frequency, PROBE_SPLIT),
            "phase error": probe_error(features, slow_phase, PROBE_SPLIT),
            "feature spread": features.std(0).mean(),
            "effective rank": collapse_diagnostics(t.from_numpy(features)).effective_rank,
        })
    display(pd.DataFrame(ts_rows).set_index("encoder").round(3))
    series = probe_patches.flatten(1).cpu().numpy()
    fft_peak = utils.fft_peak_frequency(series)
    print(f"no network, Fourier magnitudes (81 numbers): slow frequency error {probe_error(np.abs(np.fft.rfft(series)), slow_frequency, PROBE_SPLIT):.3f}")
    print(f"no network, the position of the Fourier peak (1 number): slow frequency error {probe_error(fft_peak, slow_frequency, PROBE_SPLIT):.3f}")
    fast_peak = utils.fft_peak_frequency(series, low=12, high=24)
    print(f"no network, the Fourier peak between 12 and 24 cycles (1 number): fast frequency error {probe_error(fast_peak, fast_frequency, PROBE_SPLIT):.3f}")

# %%

def crossed_errors(encoders: dict, test_sets: dict, error_of) -> dict:
    """Each group of encoders on each test set, for the slow and the fast frequency, averaged over the group's encoders."""
    return {
        group: {
            f"{name}: {wave} error": float(np.mean([error_of(encoder, patches, factors[key]) for encoder in members]))
            for name, (patches, factors) in test_sets.items()
            for wave, key in [("slow", "freq1"), ("fast", "freq2")]
        }
        for group, members in encoders.items()
    }


if MAIN:
    tests.test_crossed_errors(crossed_errors)

# %%

if MAIN:
    swapped = {"amp_slow": (0.3, 0.8), "amp_fast": (0.7, 1.3)}  # the two ranges change places
    make_swapped = lambda n, generator: make_series(n, generator, **swapped)[0]
    swapped_patches, swapped_factors = make_series(3500, t.Generator(device).manual_seed(1000), **swapped)
    swapped_cores = [train_masked_jepa(make_swapped, ts_mask, 10, 16, teacher="ema", loss="l1", momentum=0.998, seed=seed, show_progress=False) for seed in [0, 1]]
    swapped_features = [encode_tokens(core, swapped_patches) for core in swapped_cores]
    crossed = {"trained on the original series": [ts_seeds[0], ts_seeds[1]], "trained on the swapped series": swapped_cores, "never trained": [ts_models["random encoder"]]}
    test_series = {"original test series": (probe_patches, probe_factors), "swapped test series": (swapped_patches, swapped_factors)}
    
    
    def error_of(core, patches, frequency):
        return probe_error(encode_tokens(core, patches), frequency.cpu().numpy()[:, None], PROBE_SPLIT)
    
    
    display(pd.DataFrame(crossed_errors(crossed, test_series, error_of)).round(3))
    utils.plot_swapped_map(latent_map(swapped_features[0]), swapped_factors["freq1"].cpu().numpy(), swapped_factors["freq2"].cpu().numpy())

# %%

if MAIN:
    def visible_mask(n_visible: int):
        return lambda n, generator: random_patch_masks(n, 10, n_visible, generator)
    
    
    levers = {
        "teacher reads everything, 3 of 10 visible (default)": {},
        "teacher reads only the hidden patches": {"teacher_sees": "hidden"},
        "teacher reads only the visible patches": {"teacher_sees": "visible"},
        "5 of 10 patches visible": {"mask_fn": visible_mask(5)},
        "7 of 10 patches visible": {"mask_fn": visible_mask(7)},
    }
    lever_rows = []
    for name, choices in levers.items():
        cores = [ts_seeds[0], ts_seeds[1]] if not choices else [train_ts(seed=seed, show_progress=False, **choices) for seed in [0, 1]]
        features = [encode_tokens(core, probe_patches) for core in cores]
        errors = [probe_error(f, slow_frequency, PROBE_SPLIT) for f in features]
        lever_rows.append({"change": name, "seed 0": errors[0], "seed 1": errors[1], "feature spread (seed 0)": features[0].std(0).mean()})
    display(pd.DataFrame(lever_rows).set_index("change").round(3))

# %%

def motion_content_views(digits, start, velocity):
    """Two frames (n, 2, 1, 64, 64) of each digit: at `start`, then at `start + velocity`."""
    return t.stack([utils.render_digits(digits, start), utils.render_digits(digits, start + velocity)], dim=1)

# %%

def ablate_motion(frames):
    """Clips (n, frames, ...) in which every frame is a copy of the first."""
    return frames[:, :1].expand_as(frames).clone()

# %%

def warp(image, flow):
    """Backward-warp `image` (n, c, h, w) by `flow` (n, 2, h, w) given in pixels (x first)."""
    n, _, h, w = image.shape
    base = F.affine_grid(t.eye(2, 3, device=image.device).expand(n, -1, -1), (n, 1, h, w), align_corners=False)
    shift = t.stack([flow[:, 0] * 2 / w, flow[:, 1] * 2 / h], dim=-1)
    return F.grid_sample(image, base + shift, align_corners=False, padding_mode="zeros")


if MAIN:
    tests.test_warp(warp)

# %%

def vicreg_loss(z1, z2):
    """VICReg: invariance + variance + covariance, for two (n, d) batches of embeddings."""
    invariance = F.mse_loss(z1, z2)

    def variance(z):
        return F.relu(1 - (z.var(0) + 1e-4).sqrt()).mean()

    def covariance(z):
        z = z - z.mean(0)
        c = z.T @ z / (len(z) - 1)
        return (c.pow(2).sum() - c.diag().pow(2).sum()) / z.shape[1]

    return 25 * invariance + 25 * (variance(z1) + variance(z2)) + covariance(z1) + covariance(z2)

# %%

class MCJEPA(nn.Module):
    """One shared convolutional encoder with a flow head (motion) and a projector (content)."""

    def __init__(self, width: int = 48):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, width, 5, 2, 2), nn.GELU(), nn.Conv2d(width, width, 3, 2, 1), nn.GELU(),
            nn.Conv2d(width, width, 3, 1, 1), nn.GELU(), nn.Conv2d(width, width, 3, 2, 1), nn.GELU(), nn.Conv2d(width, 64, 3, 1, 1),
        )  # fmt: skip
        self.flow_hidden = nn.Sequential(nn.Conv2d(64 * 3, 64, 3, 1, 1), nn.GELU())
        self.flow_out = nn.Conv2d(64, 2, 3, 1, 1)
        self.projector = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 256))

    def flow(self, frame0, frame1):
        """Flow field (n, 2, 64, 64) in pixels and the flow head's hidden map (n, 64, 8, 8)."""
        f0, f1 = self.encoder(frame0), self.encoder(frame1)
        hidden = self.flow_hidden(t.cat([f0, f1, f0 - f1], dim=1))
        return F.interpolate(self.flow_out(hidden), size=frame0.shape[-1], mode="bilinear", align_corners=False) * 8, hidden

    def content_readout(self, frame):
        return self.encoder(frame).mean((2, 3))  # the content branch's representation

    def motion_readout(self, frame0, frame1):
        return self.flow(frame0, frame1)[1].mean((2, 3))  # the motion branch's representation


def augment(frames: t.Tensor, generator: t.Generator, max_shift: float = 8.0) -> t.Tensor:
    """A random shift (up to 8 pixels each way) and brightness change per frame."""
    n = len(frames)
    theta = t.eye(2, 3, device=frames.device)[None].repeat(n, 1, 1)
    theta[:, :, 2] = (t.rand(n, 2, device=frames.device, generator=generator) * 2 - 1) * max_shift / 32
    shifted = F.grid_sample(frames, F.affine_grid(theta, frames.shape, align_corners=False), align_corners=False)
    return shifted * (0.7 + 0.6 * t.rand(n, 1, 1, 1, device=frames.device, generator=generator))


def blur(frames: t.Tensor) -> t.Tensor:
    """A 9 x 9 box blur: a digit's thin stroke has no gradient to follow once it has moved more than its width, a blurred one has."""
    return F.avg_pool2d(frames, 9, 1, 4)


def train_mc_jepa(
    digits: t.Tensor, steps: int = 2500, seed: int = 0, *, variance_terms: bool = True, shuffled_pairs: bool = False, content_objective: bool = True, batch_size: int = 128, show_progress: bool = True,
) -> MCJEPA:
    """Train MC-JEPA's two objectives together. `variance_terms=False` drops VICReg's variance and covariance terms (invariance only). `content_objective=False` leaves only the flow losses.
    `shuffled_pairs=True` pairs frame 0 with another clip's frame 1 (flow) and another digit (content)."""
    t.manual_seed(seed)
    generator = t.Generator(device).manual_seed(seed)
    model = MCJEPA().to(device)
    optimiser = t.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in tqdm(range(steps), disable=not show_progress, desc="training"):
        index = t.randint(0, len(digits), (batch_size,), device=device, generator=generator)
        start, velocity = utils.sample_motion(batch_size, generator, device)
        frames = motion_content_views(digits[index], start, velocity)
        frame0, frame1 = frames[:, 0], frames[:, 1]
        other = lambda x: x.roll(1, 0) if shuffled_pairs else x
        flow, _ = model.flow(frame0, other(frame1))
        warped = warp(other(frame1), flow)
        photometric = (frame0 - warped).abs().mean() + (blur(frame0) - warp(blur(other(frame1)), flow)).abs().mean()  # fine, and coarse: warp the *pre-blurred* frame, so the sampling sees a smooth image
        smooth = (flow[:, :, 1:] - flow[:, :, :-1]).abs().mean() + (flow[..., 1:] - flow[..., :-1]).abs().mean()
        view1, view2 = augment(frame0, generator), augment(utils.render_digits(other(digits[index]), start), generator)
        z1, z2 = model.projector(model.content_readout(view1)), model.projector(model.content_readout(view2))
        content_loss = vicreg_loss(z1, z2) if variance_terms else 25 * F.mse_loss(z1, z2)
        loss = 20 * photometric + 0.5 * smooth + 0.3 * content_objective * content_loss
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return model.eval()

# %%

if MAIN:
    all_digits, all_labels = utils.load_mnist(9500, device=device)
    train_digits = all_digits[:6000]  # the digits MC-JEPA trains on; the probe's 3,500 digits are different ones
    probe_digits, probe_labels = all_digits[6000:], all_labels[6000:]
    
    generator = t.Generator(device).manual_seed(5000)
    probe_start, probe_velocity = utils.sample_motion(3500, generator, device)
    probe_clips = motion_content_views(probe_digits, probe_start, probe_velocity)
    digit_onehot = F.one_hot(probe_labels, 10).float().cpu().numpy()
    velocity_np = probe_velocity.cpu().numpy()
    
    mc_models = {
        "MC-JEPA (flow + VICReg)": train_mc_jepa(train_digits),
        "shuffled-pair twin": train_mc_jepa(train_digits, shuffled_pairs=True),
        "collapsed twin (no variance terms)": train_mc_jepa(train_digits, variance_terms=False),
    }
    t.manual_seed(0)
    mc_models["random encoder"] = MCJEPA().to(device).eval()
    utils.plot_one_flow({name: mc_models[name] for name in ["MC-JEPA (flow + VICReg)", "shuffled-pair twin", "random encoder"]}, probe_clips[PROBE_SPLIT[2]], probe_velocity[PROBE_SPLIT[2]])
    
    
    @t.no_grad()
    def mc_readouts(model: MCJEPA, clips: t.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """(content branch features of frame 0, motion branch features of the clip), as numpy."""
        content, motion = [], []
        for i in range(0, len(clips), 500):
            batch = clips[i : i + 500]
            content.append(model.content_readout(batch[:, 0]).cpu())
            motion.append(model.motion_readout(batch[:, 0], batch[:, 1]).cpu())
        return t.cat(content).numpy(), t.cat(motion).numpy()
    
    
    mc_features = {name: mc_readouts(model, probe_clips) for name, model in mc_models.items()}
    mc_rows = []
    for name, (content, motion) in mc_features.items():
        mc_rows.append({
            "encoder": name,
            "content branch: digit error": probe_error(content, digit_onehot, PROBE_SPLIT),
            "motion branch: velocity error": probe_error(motion, velocity_np, PROBE_SPLIT),
            "content feature spread": content.std(0).mean(),
            "content effective rank": collapse_diagnostics(t.from_numpy(content)).effective_rank,
        })  # fmt: skip
    display(pd.DataFrame(mc_rows).set_index("encoder").round(3))
    shift = utils.centroid_shift(probe_clips)  # no network: two numbers per clip
    thumbnails = utils.centred_thumbnail(probe_clips[:, 0])  # no network: 8 x 8 numbers, after centring the ink
    print(f"no network: velocity error from the shift of the brightness centroid {probe_error(shift, velocity_np, PROBE_SPLIT):.5f}; "
          f"digit error from a centred 8 x 8 thumbnail {probe_error(thumbnails, digit_onehot, PROBE_SPLIT):.3f}")

# %%

if MAIN:
    RUN_MORE_SEEDS = False  # True trains four more models (about 5 minutes on a GPU)
    seed_errors = {0: mc_rows[0]["motion branch: velocity error"]}
    for seed in [2, 3, 4, 5] if RUN_MORE_SEEDS else []:
        other_model = train_mc_jepa(train_digits, seed=seed, show_progress=False)
        seed_errors[seed] = probe_error(mc_readouts(other_model, probe_clips)[1], velocity_np, PROBE_SPLIT)
        del other_model
    print("velocity error of the trained model by seed:", {seed: round(float(error), 3) for seed, error in seed_errors.items()})

# %%

if MAIN:
    intervention_rows = []
    test = PROBE_SPLIT[2]
    labels_test, velocity_test = probe_labels[test].cpu().numpy(), probe_velocity[test].cpu().numpy()
    ablated = ablate_motion(probe_clips[test])
    zero_guess = np.abs(velocity_test).mean()  # the error of always answering "zero velocity"
    for name, model in mc_models.items():
        content_features, motion_features = mc_features[name]
        read_content = fit_probe(content_features, digit_onehot, PROBE_SPLIT)[0]
        read_velocity = fit_probe(motion_features, velocity_np, PROBE_SPLIT)[0]
        ordinary_content, ordinary_motion = mc_readouts(model, probe_clips[test])
        _, ablated_motion = mc_readouts(model, ablated)
        true_read, still_read = read_velocity(ordinary_motion), read_velocity(ablated_motion)
        displaced_content = mc_readouts(model, probe_clips[test][:, [1, 0]])[0]  # the content branch reads frame 1
        intervention_rows.append({
            "encoder": name,
            "velocity error, ordinary clips": np.abs(true_read - velocity_test).mean(),
            "velocity error, motion ablated": np.abs(still_read - velocity_test).mean(),
            "velocity error, always answering zero": zero_guess,
            "size of the velocity read, ordinary clips": np.abs(true_read).mean(),
            "size of the velocity read, motion ablated": np.abs(still_read).mean(),
            "digit read from frame 0": (read_content(ordinary_content).argmax(1) == labels_test).mean(),
            "digit read from frame 1 (displaced)": (read_content(displaced_content).argmax(1) == labels_test).mean(),
            "same answer from both frames, per clip": (read_content(ordinary_content).argmax(1) == read_content(displaced_content).argmax(1)).mean(),
        })
    display(pd.DataFrame(intervention_rows).set_index("encoder").round(2).T)

# %%

def two_digit_clip(digits_a, digits_b, start_a, start_b, velocity_a, velocity_b):
    """Two frames (n, 2, 1, 64, 64) of two digits, each with its own start and velocity, in one picture."""
    return (motion_content_views(digits_a, start_a, velocity_a) + motion_content_views(digits_b, start_b, velocity_b)).clamp(0, 1)

# %%

if MAIN:
    n_pairs = 300
    digits_a, digits_b = probe_digits[test][:n_pairs], probe_digits[test][n_pairs : 2 * n_pairs]  # 600 different digits: no digit is in two pairs
    # give the two digits of a pair the same total brightness (dim the brighter one), so that opposite motions leave the picture's centroid where it was
    ink_a, ink_b = digits_a.sum((1, 2), keepdim=True), digits_b.sum((1, 2), keepdim=True)
    digits_a, digits_b = digits_a * (t.minimum(ink_a, ink_b) / ink_a), digits_b * (t.minimum(ink_a, ink_b) / ink_b)
    start_a = t.tensor([18.0, 32.0], device=device).expand(n_pairs, 2)
    start_b = t.tensor([46.0, 32.0], device=device).expand(n_pairs, 2)
    up, down = t.tensor([0.0, -4.0], device=device).expand(n_pairs, 2), t.tensor([0.0, 4.0], device=device).expand(n_pairs, 2)
    naive_clips = {"A up, B down": two_digit_clip(digits_a, digits_b, start_a, start_b, up, down), "A down, B up": two_digit_clip(digits_a, digits_b, start_a, start_b, down, up)}
    rows_y = t.arange(64, device=device, dtype=t.float32)[None, :, None]
    centroid_y = lambda frame: (frame[:, 0] * rows_y).sum((1, 2)) / frame[:, 0].sum((1, 2))
    shifts = [(centroid_y(clips[:, 1]) - centroid_y(clips[:, 0])).abs().max().item() for clips in naive_clips.values()]
    print(f"largest vertical shift of the whole picture's brightness centroid, over all clips: {max(shifts):.4f} pixels")
    
    counter_models = dict(mc_models)
    counter_models["flow loss only, shuffled pairs"] = train_mc_jepa(train_digits, shuffled_pairs=True, content_objective=False, show_progress=False)
    
    
    @t.no_grad()
    def digit_flows(model: MCJEPA, clips: t.Tensor, n_digits: int) -> np.ndarray:
        """The model's mean vertical flow over the pixels of each digit (digits sit in equal columns), ignoring the 6 rows at the top and bottom edge. `(n, n_digits)`."""
        flow = model.flow(clips[:, 0], clips[:, 1])[0][:, 1]  # (n, 64, 64): the vertical flow
        ink = clips[:, 0, 0] > 0.2
        ink[:, :6], ink[:, -6:] = False, False  # near the edges the warp has nothing to compare with
        column = t.arange(64, device=clips.device) * n_digits // 64
        masks = [ink & (column == i)[None, None, :] for i in range(n_digits)]
        return t.stack([(flow * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1) for m in masks], dim=1).cpu().numpy()
    
    
    def score_motion(models: dict, clips_by_condition: dict, truths: dict) -> tuple[pd.DataFrame, dict]:
        """One row per model: its mean flow on each digit, the fraction of clips where it gets every direction right, and its error. Also returns the error per clip-pair.
    
        `truths[condition]` is the vertical velocity of each digit, left to right. The last row is what one shift and one slope for the whole picture
        can do at best (it is handed the truth): vertical velocity = a + k * (position from left to right)."""
        rows, errors_by_model = [], {}
        for name, model in models.items():
            row, errors, right = {"encoder": name}, [], []
            for condition, clips in clips_by_condition.items():
                truth = np.array(truths[condition], dtype=float)
                flows = digit_flows(model, clips, len(truth))
                row[condition] = " / ".join(f"{v:+.1f}" for v in flows.mean(0))
                right.append((np.sign(flows) == np.sign(truth)).all(1))
                errors.append(np.abs(flows - truth).mean(1))
            errors_by_model[name] = np.mean(errors, axis=0)
            row["every direction right"], row["error"] = np.mean(right), errors_by_model[name].mean()
            rows.append(row)
        row, errors, right = {"encoder": "one shift and one slope, least-squares fit"}, [], []
        for condition, truth in truths.items():
            position = np.arange(len(truth))
            best = np.polyval(np.polyfit(position, truth, 1), position)
            row[condition] = " / ".join(f"{v:+.1f}" for v in best)
            right.append((np.sign(best.round(6)) == np.sign(truth)).all())
            errors.append(np.abs(best - truth).mean())
        row["every direction right"], row["error"] = np.mean(right), np.mean(errors)
        rows.append(row)
        return pd.DataFrame(rows).set_index("encoder").round(2), errors_by_model
    
    
    two_digits = {"A up, B down": [-4, 4], "A down, B up": [4, -4]}
    
    naive_table, naive_errors = score_motion(counter_models, naive_clips, two_digits)
    display(naive_table)

# %%

def one_frame_guess(frame):
    """+1 ("A up, B down") or -1 ("A down, B up") for each picture (n, 1, 64, 64), from that one picture alone."""
    x = t.arange(64, device=frame.device, dtype=frame.dtype) - 31.5
    y = x[:, None]
    moment = (frame[:, 0] * x * y).sum((1, 2))  # positive: brightness in the top left and bottom right
    return t.where(moment > 0, 1, -1)


if MAIN:
    tests.test_one_frame_guess(one_frame_guess)

# %%

if MAIN:
    def one_frame_score(clips_by_condition: dict, frame: int) -> float:
        """The fraction of clips whose direction `one_frame_guess` gets right when it is shown only frame `frame` of each clip."""
        guesses = [one_frame_guess(clips[:, frame]) == (1 if condition == "A up, B down" else -1) for condition, clips in clips_by_condition.items()]
        return t.cat(guesses).float().mean().item()
    
    
    print(f"one-frame guess on these clips: from the first frame {one_frame_score(naive_clips, 0):.3f}, from the last frame {one_frame_score(naive_clips, 1):.3f} (chance 0.5)")

# %%

if MAIN:
    heights = t.Generator(device).manual_seed(6000)
    shift_a, shift_b = (t.randint(0, 64, (n_pairs,), device=device, generator=heights) for _ in range(2))
    shifts = t.stack([shift_a, shift_b], 1)
    forwards = utils.rolled_clips([digits_a, digits_b], [18.0, 46.0], t.tensor([-4, 4], device=device).expand(n_pairs, 2), shifts)
    counter_clips = {"A up, B down": forwards, "A down, B up": forwards.flip(1)}
    print(f"one-frame guess on the new clips: from the first frame {one_frame_score(counter_clips, 0):.3f}, from the last frame {one_frame_score(counter_clips, 1):.3f} (chance 0.5)")
    
    
    counter_table, counter_errors = score_motion(counter_models, counter_clips, two_digits)
    display(counter_table)

# %%

if MAIN:
    digit_sets = [probe_digits[test][i * n_pairs : (i + 1) * n_pairs] for i in range(3)]  # 900 different digits
    least_ink = t.stack([d.sum((1, 2)) for d in digit_sets]).min(0).values
    digit_sets = [d * (least_ink / d.sum((1, 2)))[:, None, None] for d in digit_sets]
    rolls = t.Generator(device).manual_seed(6001)
    columns = [11.0, 32.0, 53.0]
    shifts3 = t.randint(0, 64, (n_pairs, 3), device=device, generator=rolls)
    up_down_up = utils.rolled_clips(digit_sets, columns, t.tensor([-4, 4, -4], device=device).expand(n_pairs, 3), shifts3)
    three_clips = {"up, down, up": up_down_up, "down, up, down": up_down_up.flip(1)}
    three_digits = {"up, down, up": [-4, 4, -4], "down, up, down": [4, -4, 4]}
    three_table, three_errors = score_motion(counter_models, three_clips, three_digits)
    display(three_table)

# %%

def pixel_reading(clips):
    """The vertical velocity (-4.0 or +4.0 pixels) of the leftmost digit in each two-frame clip (n, 2, 1, 64, 64), from the pixels alone. `(n,)`"""
    first, second = clips[:, 0, 0, :, :16], clips[:, 1, 0, :, :16]  # only the leftmost digit lives in these columns
    errors = t.stack([((t.roll(first, velocity, dims=1) - second) ** 2).sum((1, 2)) for velocity in (-4, 4)], dim=1)
    return t.tensor([-4.0, 4.0], device=clips.device)[errors.argmin(1)]


if MAIN:
    tests.test_pixel_reading(pixel_reading)

# %%

if MAIN:
    directions = t.Generator(device).manual_seed(6002)
    velocities3 = t.randint(0, 2, (n_pairs, 3), device=device, generator=directions) * 8 - 4  # each digit up or down on its own
    mixed_clips = utils.rolled_clips(digit_sets, columns, velocities3, shifts3)
    forward = np.tile([-4.0, 4.0, -4.0], (n_pairs, 1))
    test_sets = {
        "up-down-up only": (up_down_up, forward),
        "two patterns": (t.cat([up_down_up, up_down_up.flip(1)]), np.concatenate([forward, -forward])),  # the clips, and the same clips backwards
        "all eight": (mixed_clips, velocities3.cpu().numpy().astype(float)),
    }
    shortcut_rows = {}
    for label, (clips, truth) in test_sets.items():
        answers = {name: digit_flows(model, clips, 3) for name, model in counter_models.items()}
        answers["your shortcut (no network)"] = pixel_reading(clips).cpu().numpy()[:, None] * np.array([1.0, -1.0, 1.0])
        answers["constant: up, down, up (never looks)"] = np.tile([-4.0, 4.0, -4.0], (len(clips), 1))
        position = np.arange(3)
        answers["one shift and one slope, handed the truth"] = np.polyval(np.polyfit(position, truth.T, 1), position[:, None]).T
        for name, answer in answers.items():
            shortcut_rows.setdefault(name, {})[f"{label}: every direction right"] = (np.sign(answer.round(6)) == np.sign(truth)).all(1).mean()
            shortcut_rows[name][f"{label}: error"] = np.abs(answer - truth).mean()
    display(pd.DataFrame(shortcut_rows).T.round(2))

# %%

def column_velocities(clips):
    """The vertical velocity (-4.0 or +4.0 pixels) of the digit in each of the three columns, for two-frame clips (n, 2, 1, 64, 64), from the pixels alone. `(n, 3)`"""
    velocities = []
    for left, right in [(0, 16), (25, 39), (48, 64)]:
        first, second = clips[:, 0, 0, :, left:right], clips[:, 1, 0, :, left:right]
        errors = t.stack([((t.roll(first, velocity, dims=1) - second) ** 2).sum((1, 2)) for velocity in (-4, 4)], dim=1)
        velocities.append(t.tensor([-4.0, 4.0], device=clips.device)[errors.argmin(1)])
    return t.stack(velocities, dim=1)


if MAIN:
    tests.test_column_velocities(column_velocities)

# %%

if MAIN:
    for label, (clips, truth) in test_sets.items():
        answer = column_velocities(clips).cpu().numpy()
        shortcut_rows.setdefault("your matcher, column by column (no network)", {})[f"{label}: every direction right"] = (np.sign(answer) == np.sign(truth)).all(1).mean()
        shortcut_rows["your matcher, column by column (no network)"][f"{label}: error"] = np.abs(answer - truth).mean()
    display(pd.DataFrame(shortcut_rows).T.round(2))

# %%

if MAIN:
    def block_matching_flow(clips, reach: int = 8, window: int = 7):
        """The vertical flow (n, 64, 64) by exhaustive matching: per pixel, the shift of frame 0 that best explains the window around it in frame 1."""
        shifts = sorted(((dy, dx) for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)), key=lambda s: abs(s[0]) + abs(s[1]))  # ties: the smallest shift
        dys = t.tensor([float(dy) for dy, _ in shifts], device=clips.device)
        flows = []
        for batch in clips.split(50):
            cost = t.stack([F.avg_pool2d((batch[:, 0] - t.roll(batch[:, 1], (-dy, -dx), dims=(2, 3))) ** 2, window, 1, window // 2) for dy, dx in shifts], dim=1)
            flows.append(dys[cost.argmin(1)[:, 0]])
        return t.cat(flows)
    
    
    free_digits = [probe_digits[i * n_pairs : (i + 1) * n_pairs] for i in range(3)]  # digits MC-JEPA never trained on
    free_ink = t.stack([d.sum((1, 2)) for d in free_digits]).min(0).values
    free_digits = [d * (free_ink / d.sum((1, 2)))[:, None, None] for d in free_digits]
    free_rng = t.Generator(device).manual_seed(7000)
    free_clips, free_truth = [], []
    for group in range(10):  # ten groups of 30 clips, each with its own columns
        jitter = t.randint(-3, 4, (3,), device=device, generator=free_rng).tolist()
        speed = t.randint(2, 7, (30, 3), device=device, generator=free_rng) * (t.randint(0, 2, (30, 3), device=device, generator=free_rng) * 2 - 1)
        shift = t.randint(0, 64, (30, 3), device=device, generator=free_rng)
        free_clips.append(utils.rolled_clips([d[group * 30 : (group + 1) * 30] for d in free_digits], [c + j for c, j in zip(columns, jitter)], speed, shift))
        free_truth.append(speed.cpu().numpy())
    free_clips, free_truth = t.cat(free_clips), np.concatenate(free_truth)
    
    
    def per_digit_mean(flow, clips):
        """The mean flow over each digit's ink, scored the same way as the network's flow above. `(n, 3)`"""
        ink = clips[:, 0, 0] > 0.2
        ink[:, :6], ink[:, -6:] = False, False
        column = t.arange(64, device=clips.device) * 3 // 64
        masks = [ink & (column == i)[None, None, :] for i in range(3)]
        return t.stack([(flow * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1) for m in masks], dim=1).cpu().numpy()
    
    
    free_answers = {"block matching (no network, no hints)": per_digit_mean(block_matching_flow(free_clips), free_clips)}
    free_answers["MC-JEPA (flow + VICReg)"] = digit_flows(counter_models["MC-JEPA (flow + VICReg)"], free_clips, 3)
    display(pd.DataFrame({name: {"every direction right": (np.sign(a.round(6)) == np.sign(free_truth)).all(1).mean(), "error (pixels)": np.abs(a - free_truth).mean()} for name, a in free_answers.items()}).T.round(2))

# %%

if MAIN:
    utils.plot_counter_motion({name: counter_models[name] for name in ["MC-JEPA (flow + VICReg)", "flow loss only, shuffled pairs", "random encoder"]}, three_clips, three_digits, device)

# %%

def paired_difference(errors_a: np.ndarray, errors_b: np.ndarray, n_boot: int = 2000) -> tuple[float, float, float]:
    """Mean of (a minus b) over the test examples, and a 95% bootstrap interval from resampling the examples."""
    difference = errors_a - errors_b
    rng = np.random.default_rng(0)
    means = [difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(n_boot)]
    return float(difference.mean()), *map(float, np.percentile(means, [2.5, 97.5]))


if MAIN:
    tests.test_paired_difference(paired_difference)

# %%

if MAIN:
    def per_example_error(features: np.ndarray, factors: np.ndarray, split) -> np.ndarray:
        """Each test example's squared error of the probe, divided by the factor's variance on the test slice (averaged over factors)."""
        predict, _ = fit_probe(features, factors, split)
        test = split[2]
        return (((predict(features[test]) - factors[test]) ** 2) / factors[test].var(0)).mean(1)
    
    
    velocity_features = {name: motion for name, (content, motion) in mc_features.items()}
    # per row: the encoders' features, the factor, and the reading with no network
    probed = {
        "time series: slow frequency": (ts_features, slow_frequency, "Fourier peak, 1 number", fft_peak),
        "video: speed and direction": (velocity_features, velocity_np, "shift of the brightness centroid", utils.centroid_shift(probe_clips)),
    }
    ENCODERS = ["trained", "shuffled-pair twin", "collapsed twin", "random"]
    signature, per_example, paired_rows = {}, {}, []
    for row, (features, factors, label, baseline) in probed.items():
        per_example[row] = dict(zip(ENCODERS, [per_example_error(f, factors, PROBE_SPLIT) for f in features.values()]))
        per_example[row]["no network"] = per_example_error(baseline, factors, PROBE_SPLIT)
        # (the mean of the per-example errors is the probe's normalised error)
        signature[row] = {(f"no network: {label}" if name == "no network" else name): float(e.mean()) for name, e in per_example[row].items()}
        for control in ["shuffled-pair twin", "random", "no network"]:
            difference, low, high = paired_difference(per_example[row]["trained"], per_example[row][control])
            paired_rows.append({"row": row, "trained minus": control, "paired difference": difference, "95% interval": f"{low:+.3f} to {high:+.3f}"})
    display(pd.DataFrame(paired_rows).set_index(["row", "trained minus"]).round(3))

# %%

if MAIN:
    collapse_rows = []
    for row, features in {"time series": ts_features, "video: content branch": {n: c for n, (c, m) in mc_features.items()}}.items():
        for name, f in features.items():
            raw = slow_frequency if row == "time series" else None
            one_scale = (f - f[PROBE_SPLIT[0]].mean(0)) / f[PROBE_SPLIT[0]].std(0).mean()  # one number divides every feature: their sizes relative to each other survive
            projected = np.nan
            if row != "time series":  # VICReg's terms act on the projector's output, one step after the features the probe reads
                with t.no_grad():
                    projected = mc_models[name].projector(t.from_numpy(f).to(device)).std(0).mean().item()
            collapse_rows.append({"world": row, "encoder": name, "feature spread": f.std(0).mean(), "projector output spread": projected, "effective rank": collapse_diagnostics(t.from_numpy(f)).effective_rank,
                                  "probe error, raw scale": probe_error(f, raw, PROBE_SPLIT, standardise=False) if raw is not None else np.nan,
                                  "probe error, one common scale": probe_error(one_scale, raw, PROBE_SPLIT, standardise=False) if raw is not None else np.nan})  # fmt: skip
    display(pd.DataFrame(collapse_rows).set_index(["world", "encoder"]).round(3).fillna("-"))

# %%

if MAIN:
    try_it = train_masked_jepa(make_series_patches, ts_mask, 10, 16, teacher="frozen", loss="cos", momentum=0.998, steps=1500)
    features = encode_tokens(try_it, probe_patches)
    print(f"frequency error {probe_error(features, slow_frequency, PROBE_SPLIT):.3f}, phase error {probe_error(features, slow_phase, PROBE_SPLIT):.3f}, feature spread {features.std(0).mean():.3f}")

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
    "Q1": Interval("b", points=3),
    "Q2": Interval("c", points=3),
    "Q3": Ranking("A < B < C"),
    "Q4": Interval("a", points=2),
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
    ts_mask_one = lambda n, generator: random_patch_masks(n, 10, 1, generator)
    # Q1: one visible patch, two seeds.
    q1_seeds = []
    for seed in [0, 1]:
        core = train_masked_jepa(make_series_patches, ts_mask_one, 10, 16, teacher="ema", loss="l1", momentum=0.998, seed=seed)
        q1_seeds.append(probe_error(encode_tokens(core, probe_patches), slow_frequency, PROBE_SPLIT))
    q1_value = float(np.mean(q1_seeds))
    print(f"Q1: frequency error with one visible patch: {q1_value:.3f} (seeds {q1_seeds[0]:.3f} and {q1_seeds[1]:.3f}); with three: {signature['time series: slow frequency']['trained']:.3f}")
    # Q2: a third, louder wave whose phase is new in every patch, two seeds.
    def make_three_waves(n: int, generator: t.Generator):
        """The lesson's series plus a loud third wave whose phase is drawn anew in every patch."""
        series, factors = make_series(n, generator)
        time_grid = t.arange(160, device=device).reshape(10, 16) / 160
        frequency = 26 + 10 * t.rand(n, 1, device=device, generator=generator)
        amplitude = 1.5 + 0.5 * t.rand(n, 1, device=device, generator=generator)
        phase = 2 * math.pi * t.rand(n, 10, device=device, generator=generator)
        third = amplitude[:, :, None] * t.sin(2 * math.pi * frequency[:, :, None] * time_grid[None] + phase[:, :, None])
        return series + third, factors | {"freq3": frequency[:, 0]}
    
    
    three_patches, three_factors = make_three_waves(3500, t.Generator(device).manual_seed(1000))
    q2_rows = []
    for seed in [0, 1]:
        core = train_masked_jepa(lambda n, generator: make_three_waves(n, generator)[0], ts_mask, 10, 16, teacher="ema", loss="l1", momentum=0.998, seed=seed)
        features = encode_tokens(core, three_patches)
        q2_rows.append([probe_error(features, three_factors[key].cpu().numpy()[:, None], PROBE_SPLIT) for key in ["freq1", "freq2", "freq3"]])
    random_features = encode_tokens(ts_models["random encoder"], three_patches)
    q2_random = [probe_error(random_features, three_factors[key].cpu().numpy()[:, None], PROBE_SPLIT) for key in ["freq1", "freq2", "freq3"]]
    q2_seeds = [row[0] for row in q2_rows]
    q2_value = float(np.mean(q2_seeds))
    for name, column in [("slow", 0), ("fast", 1), ("third", 2)]:
        print(f"Q2: {name} frequency error {q2_rows[0][column]:.3f} and {q2_rows[1][column]:.3f}; untrained network {q2_random[column]:.3f}")
    # Q3: the digit probe on three features.
    q3_a, q3_b, q3_velocity, q5_seeds, q5_reads = [], [], [], [], []
    fast_rng = t.Generator(device).manual_seed(5100)
    uniform = lambda: t.rand(len(probe_digits), 2, device=device, generator=fast_rng)
    fast_velocity = (8 + 4 * uniform()) * t.where(uniform() < 0.5, -1.0, 1.0)  # Q5: faster than anything in training
    fast_clips = motion_content_views(probe_digits, 28 + 8 * uniform() - fast_velocity / 2, fast_velocity)
    for seed in [0, 1]:
        model = train_mc_jepa(train_digits, seed=seed)
        content, motion = mc_readouts(model, probe_clips)
        q3_a.append(probe_error(content, digit_onehot, PROBE_SPLIT))
        q3_b.append(probe_error(motion, digit_onehot, PROBE_SPLIT))
        predict, error = fit_probe(motion, velocity_np, PROBE_SPLIT)
        q3_velocity.append(error)
        test = PROBE_SPLIT[2]
        answer, truth = predict(mc_readouts(model, fast_clips[test])[1]), fast_velocity[test].cpu().numpy()  # for Q5
        q5_seeds.append(float(utils.normalized_probe_error(answer, truth).mean()))
        q5_reads.append(((np.sign(answer) == np.sign(truth)).mean(), np.abs(answer).mean()))
    q3_c = probe_error(mc_features["random encoder"][1], digit_onehot, PROBE_SPLIT)  # the random encoder's motion branch
    q3_values = {"A": q3_c, "B": float(np.mean(q3_a)), "C": float(np.mean(q3_b))}
    print(f"Q3: digit error: A random encoder's motion branch {q3_values['A']:.3f}, B content branch {q3_values['B']:.3f} (seeds {q3_a[0]:.3f} and {q3_a[1]:.3f}), "
          f"C motion branch {q3_values['C']:.3f} (seeds {q3_b[0]:.3f} and {q3_b[1]:.3f})")
    print(f"    velocity error of the same two models' motion branches: {q3_velocity[0]:.3f} and {q3_velocity[1]:.3f} (seed 0 of the lesson run above: {mc_rows[0]['motion branch: velocity error']:.3f})")
    # Q4: the flow losses alone, two seeds.
    q4_seeds = []
    for seed in [0, 1]:
        model = train_mc_jepa(train_digits, content_objective=False, seed=seed)
        q4_seeds.append(probe_error(mc_readouts(model, probe_clips)[1], velocity_np, PROBE_SPLIT))
    q4_value = float(np.mean(q4_seeds))
    print(f"Q4: velocity error with the flow losses alone: {q4_value:.4f} (seeds {q4_seeds[0]:.4f} and {q4_seeds[1]:.4f}); with both objectives: {mc_rows[0]['motion branch: velocity error']:.4f}")
    # Q5: the frames in the opposite order, on the two models of Q3 (no further training).
    q5_value = float(np.mean(q5_seeds))
    print(f"Q5: velocity error at 8 to 12 pixels per frame: {q5_value:.3f} (seeds {q5_seeds[0]:.3f} and {q5_seeds[1]:.3f}); at the training speeds: {q3_velocity[0]:.3f} and {q3_velocity[1]:.3f}")
    print(f"    direction right: {q5_reads[0][0]:.0%} and {q5_reads[1][0]:.0%}; size read: {q5_reads[0][1]:.1f} and {q5_reads[1][1]:.1f} pixels (truth {np.abs(fast_velocity[PROBE_SPLIT[2]].cpu().numpy()).mean():.1f})")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    if t.cuda.is_available():
        print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    utils.plot_quiz_runs(q1_seeds, q2_seeds, q3_values, q4_seeds, q5_seeds, signature)
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.02, 0.07, 0.15, 0.3], "Q2": [0.002, 0.005, 0.05, 0.3], "Q4": [0.05, 0.2, 0.45, 0.65], "Q5": [0.005, 0.02, 0.06, 0.3]}
    measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    q3_key = Ranking.from_values(q3_values, eps=0.05).key_text
    assert q3_key == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {q3_key}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%

def log_mel_patches(wave, bank):
    """Waveforms (n, 8000) and a mel filter bank (32, 257) -> standardised log-mel spectrogram patches (n, 64, 16)."""
    spectrum = t.stft(wave, 512, 250, window=t.hann_window(512, device=wave.device), return_complex=True).abs() ** 2
    mel = t.log(bank @ spectrum + 1e-3)[:, :, :32]
    mel = (mel - mel.mean((1, 2), keepdim=True)) / (mel.std((1, 2), keepdim=True) + 1e-5)
    return mel.reshape(-1, 8, 4, 8, 4).permute(0, 1, 3, 2, 4).reshape(-1, 64, 16)


if MAIN:
    tests.test_log_mel_patches(log_mel_patches, utils.mel_filterbank())

# %%

MEL_BANK = utils.mel_filterbank(device)


def make_audio(n: int, generator: t.Generator) -> tuple[t.Tensor, dict[str, t.Tensor]]:
    """`n` sounds as log-mel patches (n, 64, 16), and their factors (the kind of sound, the root note in Hz)."""
    wave, factors = utils.synthesise_audio(n, generator, device)
    return log_mel_patches(wave, MEL_BANK), factors


def block_masks(n: int, generator: t.Generator, n_hidden: int = 40) -> tuple[t.Tensor, t.Tensor]:
    """A-JEPA-style masks: three random 3 x 3 blocks of the 8 x 8 patch grid are hidden, topped up (or trimmed) with random patches to exactly `n_hidden` hidden patches. A simplification: the paper's curriculum of masks is left out."""
    score = t.rand(n, 64, device=device, generator=generator)
    rows, cols = t.arange(8, device=device)[None, :, None], t.arange(8, device=device)[None, None, :]
    for _ in range(3):
        top, left = (t.randint(0, 6, (n, 1, 1), device=device, generator=generator) for _ in range(2))
        score = score + 2 * ((rows >= top) & (rows < top + 3) & (cols >= left) & (cols < left + 3)).reshape(n, 64)
    order = score.argsort(dim=1, descending=True)
    return order[:, n_hidden:].sort(dim=1).values, order[:, :n_hidden].sort(dim=1).values

# %%

if MAIN:
    utils.plot_audio_examples(make_audio, block_masks, t.Generator(device).manual_seed(6))

# %%

if MAIN:
    au_mask = lambda n, generator: block_masks(n, generator, 40)
    make_audio_patches = lambda n, generator: make_audio(n, generator)[0]
    generator = t.Generator(device).manual_seed(2000)
    probe_wave, audio_factors = utils.synthesise_audio(3500, generator, device)
    probe_audio = log_mel_patches(probe_wave, MEL_BANK)
    pitch = audio_factors["root"].log().cpu().numpy()[:, None]
    kind = F.one_hot(audio_factors["kind"], 3).float().cpu().numpy()
    
    au_models = {
        "A-JEPA (EMA, L2)": train_masked_jepa(make_audio_patches, au_mask, 64, 16, teacher="ema", loss="l2", momentum=0.996),
        "shuffled-pair twin": train_masked_jepa(make_audio_patches, au_mask, 64, 16, teacher="ema", loss="l2", momentum=0.996, shuffled_targets=True),
        "collapsed twin": train_masked_jepa(make_audio_patches, au_mask, 64, 16, teacher="shared", loss="l2"),
    }
    t.manual_seed(0)
    au_models["random encoder"] = JEPACore(TokenEncoder(16, 64), TokenPredictor(64)).to(device).eval()
    au_features = {name: encode_tokens(core, probe_audio) for name, core in au_models.items()}
    au_rows = []
    for name, features in au_features.items():
        au_rows.append({
            "encoder": name,
            "pitch error": probe_error(features, pitch, PROBE_SPLIT),
            "kind error": probe_error(features, kind, PROBE_SPLIT),
            "feature spread": features.std(0).mean(),
            "effective rank": collapse_diagnostics(t.from_numpy(features)).effective_rank,
        })
    display(pd.DataFrame(au_rows).set_index("encoder").round(3))
    spectrograms = probe_audio.flatten(1).cpu().numpy()  # no network: all 1,024 numbers of each spectrogram
    print(f"the same probe on the raw spectrogram: pitch error {probe_error(spectrograms, pitch, PROBE_SPLIT):.3f}")
    low_peak = utils.lowest_strong_peak(probe_wave)  # no network: one number per sound
    print(f"no network, the lowest strong spectral peak of the first quarter second (1 number): pitch error {probe_error(low_peak, pitch, PROBE_SPLIT):.3f}")
    train, _, test = PROBE_SPLIT  # no network and no line: copy the pitch of the most similar training spectrogram
    nearest = t.cdist(probe_audio[test].flatten(1), probe_audio[train].flatten(1)).argmin(1).cpu().numpy()
    print(f"no network, nearest neighbour among the training spectrograms: pitch error {np.mean((pitch[train][nearest] - pitch[test]) ** 2) / pitch[test].var():.4f}")

# %%

if MAIN:
    photos = utils.load_photo_caption_features(device)
    N_TRAIN = utils.N_TRAIN_PHOTOS
    print(f"{len(photos['captions'])} photos, {photos['tokens'].shape[1]} CLIP tokens each, {photos['minilm'].shape[1]} captions each; the last {len(photos['captions']) - N_TRAIN} are held out")

# %%

if MAIN:
    utils.plot_photo_captions(photos, indices=[N_TRAIN + i for i in (0, 1, 2, 3)])

# %%

def visual_language_views(tokens, captions, index, generator):
    """The tokens of the photos in `index`, and a random one of each photo's five caption embeddings."""
    choice = t.randint(0, captions.shape[1], (len(index),), generator=generator, device=generator.device)
    return tokens[index], captions[index, choice]


def infonce_loss(predicted, target, temperature=0.07):
    """Bidirectional InfoNCE between predictions and targets (matching rows are positives, all other rows negatives)."""
    logits = F.normalize(predicted, dim=-1) @ F.normalize(target, dim=-1).T / temperature
    labels = t.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def retrieval_accuracy(predicted, candidates, candidate_owner, true_index, k=1):
    """The fraction of queries whose top-k cosine-nearest candidates include a caption of their own photo."""
    similarity = F.normalize(predicted, dim=-1) @ F.normalize(candidates, dim=-1).T
    top = similarity.topk(k, dim=1).indices
    return (candidate_owner[top] == true_index[:, None]).any(dim=1).float().mean().item()


class VLEncoder(nn.Module):
    """CLIP patch tokens (50, 768) -> a transformer -> a 384-number prediction of the caption's embedding. `features` is the class-token latent the probe reads."""

    def __init__(self, width: int = 256):
        super().__init__()
        self.inp = nn.Linear(768, width)
        self.pos = nn.Parameter(t.randn(1, 50, width) * 0.02)
        self.blocks = nn.ModuleList(Block(width) for _ in range(2))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 384)

    def features(self, tokens):
        x = self.inp(tokens) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 0]

    def forward(self, tokens):
        return self.head(self.features(tokens))


def train_vl_jepa(
    photos: dict, fraction: float = 1.0, seed: int = 0, *, steps: int = 1500, shuffled_captions: bool = False, negatives: bool = True, show_progress: bool = True,
) -> tuple[VLEncoder, nn.Linear]:
    """Train VL-JEPA on the first `fraction` of the 1,500 training photos.

    `shuffled_captions=True` pairs each photo with another photo's caption. `negatives=False` replaces InfoNCE by a plain cosine distance to the (trainable) target, the collapse control.
    """
    t.manual_seed(seed)
    generator = t.Generator(device).manual_seed(seed)
    n_photos = int(N_TRAIN * fraction)
    tokens, captions = photos["tokens"][:n_photos].to(device).float(), photos["minilm"][:n_photos].to(device)
    encoder, text_layer = VLEncoder().to(device), nn.Linear(384, 384).to(device)
    with t.no_grad():
        text_layer.weight.copy_(t.eye(384))
        text_layer.bias.zero_()
    optimiser = t.optim.AdamW(
        [{"params": encoder.parameters(), "lr": 5e-4}, {"params": text_layer.parameters(), "lr": 5e-4 * 0.05}], weight_decay=0.01
    )
    for _ in tqdm(range(steps), disable=not show_progress, desc="training"):
        index = t.randperm(n_photos, device=device, generator=generator)[:128]
        image_tokens, caption = visual_language_views(tokens, captions, index, generator)
        target = text_layer(caption)
        if shuffled_captions:
            target = target.roll(1, 0)
        prediction = encoder(image_tokens)
        loss = infonce_loss(prediction, target) if negatives else (1 - F.cosine_similarity(prediction, target, dim=-1)).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return encoder.eval(), text_layer.eval()


@t.no_grad()
def evaluate_retrieval(photos: dict, encoder: VLEncoder, text_layer: nn.Linear, k: int = 1) -> float:
    """Photo-to-caption retrieval on the 500 held-out photos: candidates are their 2,500 captions, a hit is any of the photo's own five."""
    tokens = photos["tokens"][N_TRAIN:].to(device).float()
    captions = text_layer(photos["minilm"][N_TRAIN:].to(device).reshape(-1, 384))
    n = len(tokens)
    owner = t.arange(n, device=device).repeat_interleave(utils.CAPTIONS_PER_PHOTO)
    return retrieval_accuracy(encoder(tokens), captions, owner, t.arange(n, device=device), k)


@t.no_grad()
def clip_zero_shot(photos: dict, k: int = 1) -> float:
    """The control: CLIP's own image and text embeddings (the pair it was trained on), same photos, same candidates."""
    n = len(photos["tokens"]) - N_TRAIN
    owner = t.arange(n).repeat_interleave(utils.CAPTIONS_PER_PHOTO)
    return retrieval_accuracy(photos["clip_image"][N_TRAIN:], photos["clip_text"][N_TRAIN:].reshape(-1, 512), owner, t.arange(n), k)

# %%

if MAIN:
    vl_model = train_vl_jepa(photos)
    t.manual_seed(0)
    vl_random = (VLEncoder().to(device).eval(), vl_model[1])

# %%

def fit_linear_map(features: t.Tensor, targets: t.Tensor, ridge: float):
    """Closed-form ridge regression (penalty `ridge * n`, intercept not penalised). Returns a function from features to predicted targets."""
    feature_mean, target_mean = features.mean(0), targets.mean(0)
    x, y = features - feature_mean, targets - target_mean
    weights = t.linalg.solve(x.T @ x + ridge * len(x) * t.eye(x.shape[1], dtype=x.dtype, device=x.device), x.T @ y)
    return lambda new: (new - feature_mean) @ weights + target_mean


if MAIN:
    tests.test_fit_linear_map(fit_linear_map)

# %%

if MAIN:
    token = photos["tokens"][:, 0].double()  # CLIP's class token
    token = (token - token[:N_TRAIN].mean(0)) / (token[:N_TRAIN].std(0) + 1e-6)
    mean_caption = photos["minilm"][:N_TRAIN].double().mean(1)  # (1,500, 384): the average of each training photo's five captions
    held_captions = photos["minilm"][N_TRAIN:].reshape(-1, 384).double()
    
    
    def top_k(predicted, n, k=1):
        """Retrieval among the five captions of each of the last `n` photos."""
        captions = photos["minilm"][-n:].reshape(-1, 384).double()
        return retrieval_accuracy(predicted, captions, t.arange(n).repeat_interleave(utils.CAPTIONS_PER_PHOTO), t.arange(n), k)
    
    
    # choose the ridge on the last 300 training photos, then fit on all 1,500
    inner = {}
    for ridge in [1e-3, 1e-2, 1e-1, 1.0, 10.0]:
        predict = fit_linear_map(token[: N_TRAIN - 300], mean_caption[: N_TRAIN - 300], ridge)
        captions = photos["minilm"][N_TRAIN - 300 : N_TRAIN].reshape(-1, 384).double()
        inner[ridge] = retrieval_accuracy(predict(token[N_TRAIN - 300 : N_TRAIN]), captions, t.arange(300).repeat_interleave(utils.CAPTIONS_PER_PHOTO), t.arange(300))
    predict = fit_linear_map(token[:N_TRAIN], mean_caption, max(inner, key=inner.get))
    linear_prediction = predict(token[N_TRAIN:])
    
    vl_rows = [
        {"reader of CLIP's features": "untrained network", "top-1": evaluate_retrieval(photos, *vl_random), "top-5": evaluate_retrieval(photos, *vl_random, k=5)},
        {"reader of CLIP's features": "VL-JEPA (transformer, InfoNCE)", "top-1": evaluate_retrieval(photos, *vl_model), "top-5": evaluate_retrieval(photos, *vl_model, k=5)},
        {"reader of CLIP's features": "one linear map, closed form", "top-1": top_k(linear_prediction, 500), "top-5": top_k(linear_prediction, 500, 5)},
        {"reader of CLIP's features": "CLIP's own text tower (zero-shot)", "top-1": clip_zero_shot(photos), "top-5": clip_zero_shot(photos, 5)},
    ]
    display(pd.DataFrame(vl_rows).set_index("reader of CLIP's features").round(3))

# %%

if MAIN:
    utils.plot_retrieved_captions(photos, vl_model, device)

# %%

if MAIN:
    for description, regex in utils.regex_pairs(5, seed=123):
        print(f"{description:<95} =>  {regex}")

# %%

def llm_jepa_loss(lm_loss, text_embedding, code_embedding, weight):
    """Next-token loss plus `weight` times the mean cosine distance between the two views' embeddings."""
    return lm_loss + weight * (1 - F.cosine_similarity(text_embedding, code_embedding, dim=-1)).mean()


if MAIN:
    tests.test_llm_jepa_loss(llm_jepa_loss)

# %%

from transformers import AutoModelForCausalLM, AutoTokenizer

PRED_TOKEN = "<pred>"


def text_views(pairs, k_pred, pred_token):
    """(text views with `k_pred` predictor tokens appended, code views) for a list of (description, regex) pairs."""
    return [description + " =>" + pred_token * k_pred for description, regex in pairs], [regex for description, regex in pairs]


def last_token_embedding(hidden, attention_mask):
    """The hidden state at the last non-padding token of each (right-padded) sequence."""
    last = attention_mask.sum(dim=1) - 1
    return hidden[t.arange(len(hidden)), last]


def load_gpt2():
    """GPT-2 (124M) with one extra token, `<pred>`, for the predictor."""
    tokenizer = AutoTokenizer.from_pretrained(utils.GPT2_ID, revision=utils.GPT2_REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_special_tokens({"additional_special_tokens": [PRED_TOKEN]})
    model = AutoModelForCausalLM.from_pretrained(utils.GPT2_ID, revision=utils.GPT2_REVISION).to(device)
    model.resize_token_embeddings(len(tokenizer))
    return model, tokenizer


def embed(model, tokenizer, texts: list[str]) -> t.Tensor:
    """Last-layer hidden state of the last token of each text (right-padded)."""
    tokenizer.padding_side = "right"
    batch = tokenizer(texts, return_tensors="pt", padding=True).to(device)
    return last_token_embedding(model(**batch, output_hidden_states=True).hidden_states[-1], batch.attention_mask)


def train_llm_jepa(
    jepa_weight: float = 1.0, seed: int = 0, *, n_train: int = 300, epochs: int = 8, shuffled_pairs: bool = False, lm_weight: float = 1.0, show_progress: bool = True,
):
    """Fine-tune GPT-2 to write the regular expression after the arrow, with the LLM-JEPA term at weight `jepa_weight`.

    `shuffled_pairs=True` pairs each description with another pair's regular expression in the JEPA term only. `lm_weight=0` drops the next-token loss (the control that can collapse).
    """
    t.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, tokenizer = load_gpt2()
    pairs = utils.regex_pairs(n_train + 300, seed=123)
    train_pairs = pairs[:n_train]
    optimiser = t.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    batch_size, steps = 16, epochs * (n_train // 16)
    scheduler = t.optim.lr_scheduler.LambdaLR(optimiser, lambda step: 1 - step / steps)
    model.train()
    with tqdm(total=steps, disable=not show_progress, desc="fine-tuning") as bar:
        for _ in range(epochs):
            order = rng.permutation(n_train)
            for b in range(n_train // batch_size):
                batch = [train_pairs[i] for i in order[b * batch_size : (b + 1) * batch_size]]
                tokenizer.padding_side = "right"
                full = tokenizer([d + " => " + r + tokenizer.eos_token for d, r in batch], return_tensors="pt", padding=True).to(device)
                labels = full.input_ids.clone()
                labels[full.attention_mask == 0] = -100
                for i, (d, _) in enumerate(batch):
                    labels[i, : len(tokenizer(d + " =>").input_ids)] = -100  # next-token loss on the regular expression only
                with t.autocast(device.type, dtype=t.bfloat16, enabled=device.type == "cuda"):
                    lm_loss = lm_weight * model(**full, labels=labels).loss
                    if jepa_weight > 0:
                        text_views_, code_views = text_views(batch, 1, PRED_TOKEN)
                        code_embedding = embed(model, tokenizer, code_views).float()
                        if shuffled_pairs:
                            code_embedding = code_embedding.roll(1, 0)
                        loss = llm_jepa_loss(lm_loss, embed(model, tokenizer, text_views_).float(), code_embedding, jepa_weight)
                    else:
                        loss = lm_loss
                optimiser.zero_grad()
                loss.backward()
                t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
                scheduler.step()
                bar.update(1)
    return model.eval(), tokenizer


@t.no_grad()
def evaluate_llm(model, tokenizer, n_train: int = 300) -> dict:
    """Exact-match accuracy on 300 unseen descriptions (greedy decoding), and the retrieval of each regex from its description's embedding among the 300."""
    test_pairs = utils.regex_pairs(n_train + 300, seed=123)[n_train:]
    hits = []
    for i in range(0, 300, 100):
        chunk = test_pairs[i : i + 100]
        tokenizer.padding_side = "left"
        batch = tokenizer([d + " =>" for d, _ in chunk], return_tensors="pt", padding=True).to(device)
        out = model.generate(**batch, max_new_tokens=40, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        hits += [tokenizer.decode(o[batch.input_ids.shape[1] :], skip_special_tokens=True).strip() == r for (_, r), o in zip(chunk, out)]
    text_views_, code_views = text_views(test_pairs, 1, PRED_TOKEN)
    text_embedding = t.cat([embed(model, tokenizer, text_views_[i : i + 100]) for i in range(0, 300, 100)]).float()
    code_embedding = t.cat([embed(model, tokenizer, code_views[i : i + 100]) for i in range(0, 300, 100)]).float()
    similarity = F.normalize(text_embedding, dim=-1) @ F.normalize(code_embedding, dim=-1).T
    retrieved = similarity.argmax(1).cpu().tolist()
    retrieval = float(np.mean([code_views[j] == code_views[i] for i, j in enumerate(retrieved)]))  # a hit is the same regular expression, not the same index
    return {"exact match": float(np.mean(hits)), "hits": np.array(hits), "regex retrieval": retrieval}


def try_llm_jepa(jepa_weight: float, seed: int = 0, **choices) -> dict:
    """Fine-tune one GPT-2 and evaluate it. `choices` are the other arguments of `train_llm_jepa` (`shuffled_pairs=True`, `lm_weight=0.0`, `epochs=...`)."""
    model, tokenizer = train_llm_jepa(jepa_weight, seed, **choices)
    result = evaluate_llm(model, tokenizer)
    print(f"exact matches {int(result['hits'].sum())} of 300; regex retrieval from the description's embedding {result['regex retrieval']:.3f}")
    return result

# %%

if MAIN:
    stored_llm = pd.DataFrame(
        [("next-token loss only", 0, "215"), ("+ JEPA term, weight 1", 1, "215"), ("+ JEPA term, weight 1, mismatched pairs", 1, "213"),
         ("+ JEPA term, weight 100 (two seeds)", 100, "116, 81"), ("+ JEPA term, weight 100, mismatched pairs (two seeds)", 100, "117, 93"),
         ("JEPA term only, no next-token loss", 1, "0"), ("GPT-2 before fine-tuning", 0, "0")],
        columns=["model", "weight of the term", "exact matches of 300"],
    ).set_index("model")
    display(stored_llm)

# %%
