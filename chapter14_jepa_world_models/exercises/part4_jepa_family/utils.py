"""Plumbing for 14.4 The JEPA Family: data loading, small helpers that are not the method, and the figures.

The method lives in the notebook: the JEPA core, the masks and the teacher's contract, the flow warp and the VICReg loss,
the InfoNCE loss, the LLM-JEPA objective and the probe. Here are the generators of the five worlds (a time series, a
sound, a moving digit, a photograph with its caption, a sentence with its regular expression), the downloads, and plots.

The Moving MNIST renderer and a copy of 14.1's ridge algebra are kept here so that the notebook runs on its own.
"""

from __future__ import annotations

import http.client
import io
import math
import random
import textwrap
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from torch import Tensor

SECTION_DIR = Path(__file__).parent
DATA_DIR = SECTION_DIR.parent / "data"  # shared by the chapter's lessons (not committed)

MNIST_ID, MNIST_REVISION = "ylecun/mnist", "77f3279092a1c1579b2250db8eafed0ad422088c"
KARPATHY_ID, KARPATHY_REVISION = "yerevann/coco-karpathy", "448fdb1bc7b2d09e46881c4541a14d796a3d41e8"
CLIP_ID, CLIP_REVISION = "openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
MINILM_ID, MINILM_REVISION = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
GPT2_ID, GPT2_REVISION = "gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def _data_dir(*parts: str) -> Path:
    """A folder inside DATA_DIR, which keeps itself out of git."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / ".gitignore").write_text("*\n")
    folder = DATA_DIR.joinpath(*parts)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# ---------------------------------------------------------------------------------------------------------------------
# World 1: time series
# ---------------------------------------------------------------------------------------------------------------------

SERIES_PATCHES, SERIES_PATCH_LEN = 10, 16  # a series of 160 samples, cut into ten patches


def sample_series_factors(n: int, generator: t.Generator, device: t.device | str = "cpu", amp_slow: tuple[float, float] = (0.7, 1.3), amp_fast: tuple[float, float] = (0.3, 0.8)) -> dict[str, Tensor]:
    """Random factors for `n` two-component series: a slow wave (2 to 10 cycles) and a fast one (12 to 24 cycles), each with its own phase and amplitude."""
    u = lambda lo, hi: lo + (hi - lo) * t.rand(n, device=device, generator=generator)
    return {
        "freq1": u(2, 10), "phase1": u(0, 2 * math.pi), "amp1": u(*amp_slow),
        "freq2": u(12, 24), "phase2": u(0, 2 * math.pi), "amp2": u(*amp_fast),
    }  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# World 2: sound
# ---------------------------------------------------------------------------------------------------------------------

SAMPLE_RATE, N_FFT, HOP, N_MEL = 8000, 512, 250, 32
AUDIO_KINDS = ("tone", "chord", "chirp")


def mel_filterbank(device: t.device | str = "cpu") -> Tensor:
    """Triangular mel filters, `(32, 257)`, from 60 Hz to 3.8 kHz."""
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inverse = lambda m: 700 * (10 ** (m / 2595) - 1)
    points = inverse(np.linspace(mel(60), mel(3800), N_MEL + 2))
    freqs = np.linspace(0, SAMPLE_RATE / 2, N_FFT // 2 + 1)
    bank = np.zeros((N_MEL, len(freqs)))
    for i in range(N_MEL):
        lo, mid, hi = points[i : i + 3]
        bank[i] = np.clip(np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)), 0, None)
    return t.tensor(bank, dtype=t.float32, device=device)


def synthesise_audio(n: int, generator: t.Generator, device: t.device | str = "cpu") -> tuple[Tensor, dict[str, Tensor]]:
    """
    `n` one-second sounds at 8 kHz and their factors. A **tone** is a note with two quiet overtones, a **chord** is a
    major triad (1, 1.26, 1.5 times the root) and a **chirp** is a note that glides up by 80%. The root is between 200
    and 800 Hz, with a random phase per partial and a little noise.
    """
    time_axis = t.arange(SAMPLE_RATE, device=device)[None] / SAMPLE_RATE
    kind = t.randint(0, 3, (n,), device=device, generator=generator)
    root = 200 * 2 ** (2 * t.rand(n, device=device, generator=generator))
    ratios = t.tensor([[1, 2, 3], [1, 1.26, 1.5], [1, 1, 1]], device=device)[kind]
    amps = t.tensor([[1, 0.3, 0.1], [1, 0.9, 0.9], [1, 0, 0]], device=device)[kind]
    glide = (kind == 2).float()[:, None, None]
    phase = 2 * math.pi * root[:, None, None] * ratios[:, :, None] * time_axis[:, None] * (1 + glide * 0.4 * time_axis[:, None])
    offsets = 2 * math.pi * t.rand(n, 3, 1, device=device, generator=generator)
    wave = (amps[:, :, None] * t.sin(phase + offsets)).sum(1) + 0.1 * t.randn(n, SAMPLE_RATE, device=device, generator=generator)
    return wave, {"kind": kind, "root": root}


# ---------------------------------------------------------------------------------------------------------------------
# World 3: moving digits (Moving MNIST, with labels and sub-pixel motion)
# ---------------------------------------------------------------------------------------------------------------------

CANVAS = 64


def load_mnist(n: int, seed: int = 0, device: t.device | str = "cpu") -> tuple[Tensor, Tensor]:
    """`n` MNIST training digits `(n, 28, 28)` in [0, 1] and their labels (downloaded once from the Hub, pinned)."""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from PIL import Image

    path = hf_hub_download(MNIST_ID, "mnist/train-00000-of-00001.parquet", repo_type="dataset", revision=MNIST_REVISION)
    frame = pd.read_parquet(path)
    rows = np.random.default_rng(seed).choice(len(frame), n, replace=False)
    images = t.stack([t.from_numpy(np.array(Image.open(io.BytesIO(frame.iloc[i]["image"]["bytes"])), dtype=np.float32) / 255.0) for i in rows])
    return images.to(device), t.tensor(frame["label"].to_numpy()[rows]).to(device)


def render_digits(digits: Tensor, centres: Tensor) -> Tensor:
    """Paste each 28 x 28 digit, at 2.3 times its size, on a 64 x 64 canvas with its centre at `centres` (n, 2) in pixels (x, y). Sub-pixel centres are fine. Returns `(n, 1, 64, 64)`."""
    scale = CANVAS / 28
    theta = t.zeros(len(digits), 2, 3, device=digits.device)
    theta[:, 0, 0] = scale
    theta[:, 1, 1] = scale
    theta[:, :, 2] = -scale * (centres / CANVAS * 2 - 1)
    grid = F.affine_grid(theta, (len(digits), 1, CANVAS, CANVAS), align_corners=False)
    return F.grid_sample(digits[:, None], grid, align_corners=False, padding_mode="zeros")


def roll_rows(clips: Tensor, shifts: Tensor) -> Tensor:
    """Move every frame of clip `i` down by `shifts[i]` pixels, wrapping around from the bottom to the top. `clips` is `(n, frames, 1, height, width)`."""
    height = clips.shape[-2]
    source = (t.arange(height, device=clips.device)[None] - shifts[:, None]) % height  # (n, height): which row lands on each row
    return clips.gather(-2, source[:, None, None, :, None].expand_as(clips))


def rolled_clips(digit_sets: list[Tensor], columns: list[float], velocities: Tensor, shifts: Tensor) -> Tensor:
    """Two-frame clips `(n, 2, 1, 64, 64)` of one digit per column. Each digit is drawn **once**, at height 32; frame 0 shows it rolled down by `shifts[:, i]` rows,
    frame 1 by `shifts[:, i] + velocities[:, i]` (whole pixels, wrapping from bottom to top), so that the two frames differ by the motion and by nothing else."""
    first, second = 0, 0
    for i, (digits, x) in enumerate(zip(digit_sets, columns)):
        picture = render_digits(digits, t.tensor([x, 32.0], device=digits.device).expand(len(digits), 2))[:, None]
        first = first + roll_rows(picture, shifts[:, i])
        second = second + roll_rows(picture, shifts[:, i] + velocities[:, i])
    return t.cat([first, second], 1).clamp(0, 1)


def sample_motion(n: int, generator: t.Generator, device: t.device | str = "cpu") -> tuple[Tensor, Tensor]:
    """Start centres `(n, 2)` and velocities `(n, 2)` (pixels per frame, each between -5 and 5), chosen so that both frames keep the digit on the canvas."""
    velocity = (t.rand(n, 2, device=device, generator=generator) * 2 - 1) * 5
    start = 20 + 24 * t.rand(n, 2, device=device, generator=generator) - velocity / 2
    return start, velocity


# ---------------------------------------------------------------------------------------------------------------------
# World 4: photographs and their captions
# ---------------------------------------------------------------------------------------------------------------------

N_PHOTOS, N_TRAIN_PHOTOS = 2000, 1500  # the first 2,000 photos of the Karpathy test split: 1,500 to train on, 500 held out
CAPTIONS_PER_PHOTO = 5


def _coco_frame():
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(KARPATHY_ID, "data/test-00000-of-00001.parquet", repo_type="dataset", revision=KARPATHY_REVISION)
    return pd.read_parquet(path).iloc[:N_PHOTOS]


DOWNLOAD_TIMEOUT = 20  # seconds; without it, one dead connection would block the lesson forever


def _download_photos(frame, folder: Path) -> list[Path]:
    def fetch(row) -> Path:
        path = folder / row.filename
        for attempt in range(5):
            if path.exists():
                return path
            try:
                partial = path.with_suffix(".part")
                partial.write_bytes(urllib.request.urlopen(row.url, timeout=DOWNLOAD_TIMEOUT).read())
                partial.rename(path)
            except (OSError, http.client.HTTPException):  # no answer, or broken off halfway
                time.sleep(2**attempt)
        if not path.exists():
            raise RuntimeError(f"Could not download {row.filename}")
        return path

    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(fetch, frame.itertuples()))


def load_photo_caption_features(device: t.device | str = "cpu") -> dict:
    """
    Two thousand COCO photos with five human captions each, already passed through the two frozen models (cached after the first call).

    Returns a dict: `tokens` (2000, 50, 768) CLIP ViT-B/32 patch tokens of each photo, `clip_image` (2000, 512) and
    `clip_text` (2000, 5, 512) CLIP's own embeddings (for the zero-shot control), `minilm` (2000, 5, 384) the unit-norm
    MiniLM sentence embedding of every caption (the JEPA's target), `captions` (2000 lists of five strings), `photo_paths`.
    The first call downloads about 330 MB of photos (COCO's image server), CLIP (about 600 MB) and MiniLM (about 90 MB).
    """
    from PIL import Image
    from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor

    cache = _data_dir("jepa_family") / "photo_features.pt"
    if cache.exists():
        return t.load(cache)
    frame = _coco_frame()
    paths = _download_photos(frame, _data_dir("coco_karpathy"))
    captions = [[s.strip() for s in sentences[:CAPTIONS_PER_PHOTO]] for sentences in frame.sentences]
    clip = CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REVISION).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID, revision=CLIP_REVISION)
    tokens, images, texts = [], [], []
    flat = [c for group in captions for c in group]
    with t.no_grad():
        for i in range(0, N_PHOTOS, 100):
            pictures = [Image.open(p).convert("RGB") for p in paths[i : i + 100]]
            pixels = processor(images=pictures, return_tensors="pt")["pixel_values"].to(device)
            out = clip.vision_model(pixel_values=pixels)
            tokens.append(out.last_hidden_state.half().cpu())
            images.append(clip.visual_projection(out.pooler_output).float().cpu())
        for i in range(0, len(flat), 500):
            batch = processor.tokenizer(flat[i : i + 500], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
            texts.append(clip.text_projection(clip.text_model(**batch).pooler_output).float().cpu())
        del clip
        tokenizer = AutoTokenizer.from_pretrained(MINILM_ID, revision=MINILM_REVISION)
        minilm = AutoModel.from_pretrained(MINILM_ID, revision=MINILM_REVISION).to(device).eval()
        sentence = []
        for i in range(0, len(flat), 500):
            batch = tokenizer(flat[i : i + 500], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            hidden, mask = minilm(**batch).last_hidden_state, batch.attention_mask[..., None]
            sentence.append(F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1).cpu())
    data = {
        "tokens": t.cat(tokens),
        "clip_image": t.cat(images),
        "clip_text": t.cat(texts).view(N_PHOTOS, CAPTIONS_PER_PHOTO, -1),
        "minilm": t.cat(sentence).view(N_PHOTOS, CAPTIONS_PER_PHOTO, -1),
        "captions": captions,
        "photo_paths": [str(p) for p in paths],
    }
    t.save(data, cache)
    return data


def open_photo(data: dict, index: int):
    """A held-out photo as a PIL image, for the figures."""
    from PIL import Image

    return Image.open(data["photo_paths"][index]).convert("RGB")


# ---------------------------------------------------------------------------------------------------------------------
# World 5: a sentence and its regular expression
# ---------------------------------------------------------------------------------------------------------------------

WORDS = ("cat", "dog", "sun", "map", "box", "red", "net", "pen", "tea", "fox", "jam", "owl")
CHARACTER_CLASSES = {"a digit": r"\d", "a letter": "[a-z]", "a vowel": "[aeiou]", "a capital letter": "[A-Z]"}
COUNTS = {"": "", "two ": "{2}", "three ": "{3}", "one or more ": "+"}


def _clause(rng: random.Random) -> tuple[str, str]:
    if rng.random() < 0.5:
        noun, quantifier = rng.choice(list(CHARACTER_CLASSES)), rng.choice(list(COUNTS))
        pattern = CHARACTER_CLASSES[noun] + COUNTS[quantifier]
        if not quantifier:
            return noun, pattern
        return quantifier + noun.replace("a ", "", 1) + "s", pattern
    word = rng.choice(WORDS)
    return f'the word "{word}"', word


def regex_pairs(n: int, seed: int) -> list[tuple[str, str]]:
    """`n` pairs with distinct descriptions and distinct regular expressions (so no target string appears in both train and test), e.g. ('A line that ends with the word "box", then three digits', 'box\\d{3}$')."""
    rng, seen, seen_regex, pairs = random.Random(seed), set(), set(), []
    while len(pairs) < n:
        clauses = [_clause(rng) for _ in range(rng.choice([2, 3]))]
        glue, anchor = rng.choice([" followed by ", " then ", ", then "]), rng.choice(["", "starts", "ends"])
        description, regex = glue.join(c[0] for c in clauses), "".join(c[1] for c in clauses)
        if anchor == "starts":
            pair = (f"A line that starts with {description}", "^" + regex)
        elif anchor == "ends":
            pair = (f"A line that ends with {description}", regex + "$")
        else:
            pair = (f"A line containing {description}", regex)
        if pair[0] not in seen and pair[1] not in seen_regex:  # distinct descriptions *and* distinct regular expressions
            seen.add(pair[0])
            seen_regex.add(pair[1])
            pairs.append(pair)
    return pairs


# ---------------------------------------------------------------------------------------------------------------------
# Small modules and figures
# ---------------------------------------------------------------------------------------------------------------------


class RolledTeacher(t.nn.Module):
    """The shuffled-pair control: a teacher that reads the *next example in the batch* instead of the one the student sees. Its parameters are the wrapped teacher's, so EMA updates still reach it."""

    def __init__(self, inner: t.nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x: Tensor, *args) -> Tensor:
        return self.inner(x.roll(1, 0), *args)


# ---------------------------------------------------------------------------------------------------------------------
# The probe, and what can be read without any network
# ---------------------------------------------------------------------------------------------------------------------

RIDGES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def fit_affine(inputs: np.ndarray, targets: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """Ridge regression with an unpenalised intercept (penalty `ridge * n` on the weights). Returns weights of shape (d + 1, k), intercept last."""
    design = np.c_[inputs, np.ones(len(inputs))]
    penalty = ridge * len(inputs) * np.eye(design.shape[1])
    penalty[-1, -1] = 0
    return np.linalg.solve(design.T @ design + penalty + 1e-12 * np.eye(design.shape[1]), design.T @ targets)


def normalized_probe_error(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per-column mean squared error divided by the column's variance: 0 reads the factor, 1 is no better than its average."""
    variance = np.var(truth, axis=0)
    if np.any(variance < 1e-12):
        raise ValueError("probe factors must vary")
    return np.mean((prediction - truth) ** 2, axis=0) / variance


def fit_probe(features: np.ndarray, factors: np.ndarray, split: tuple[slice, slice, slice], standardise: bool = True):
    """Fit the lesson's probe. Returns (a function from features to predicted factors, the normalised error on the test slice).

    The features are standardised with the training slice's statistics, the ridge strength is chosen on the validation slice, and the
    error is measured on the test slice, which neither the fit nor the choice has seen.
    """
    train, val, test = split
    mean, std = features[train].mean(0), (features[train].std(0) if standardise else 1.0) + 1e-6  # standardise=False keeps the features' own scale, so a near-constant feature stays near-constant
    predict = lambda f, w: np.c_[(f - mean) / std, np.ones(len(f))] @ w
    errors = {r: normalized_probe_error(predict(features[val], fit_affine((features[train] - mean) / std, factors[train], r)), factors[val]).mean() for r in RIDGES}
    weights = fit_affine((features[train] - mean) / std, factors[train], min(errors, key=errors.get))
    return (lambda f: predict(f, weights)), float(normalized_probe_error(predict(features[test], weights), factors[test]).mean())


def probe_error(features: np.ndarray, factors: np.ndarray, split: tuple[slice, slice, slice], standardise: bool = True) -> float:
    """The test error of `fit_probe`."""
    return fit_probe(features, factors, split, standardise)[1]


def lowest_strong_peak(wave: Tensor, seconds: float = 0.25) -> np.ndarray:
    """One number per sound `(n, samples)`: the log of the lowest frequency from 150 to 1700 Hz whose magnitude in the first `seconds` is at least half the largest there. `(n, 1)`."""
    n = int(seconds * SAMPLE_RATE)
    window = t.hann_window(n, periodic=False, device=wave.device)
    magnitude = t.fft.rfft(wave[:, :n] * window, n=SAMPLE_RATE).abs()[:, 150:1700]  # zero-padded to 1 Hz per bin
    first = (magnitude > 0.5 * magnitude.amax(1, keepdim=True)).int().argmax(1) + 150
    return first.float().log()[:, None].cpu().numpy()


def fft_peak_frequency(series: np.ndarray, low: int = 1, high: int = 11) -> np.ndarray:
    """One number per series `(n, samples)`: where the largest Fourier magnitude between `low` and `high` cycles peaks, refined by a parabola through its neighbours. `(n, 1)`."""
    magnitude = np.abs(np.fft.rfft(series))
    peak = low + magnitude[:, low : high + 1].argmax(1)
    left, centre, right = (magnitude[np.arange(len(series)), peak + k] for k in (-1, 0, 1))
    return (peak + 0.5 * (left - right) / (left - 2 * centre + right - 1e-12))[:, None]


def centroid_shift(clips: Tensor) -> np.ndarray:
    """How far the brightness centroid moved between the two frames of each clip `(n, 2, 1, h, w)`: two numbers `(n, 2)`, x then y."""
    h, w = clips.shape[-2:]
    ys, xs = t.arange(h, device=clips.device, dtype=clips.dtype)[:, None], t.arange(w, device=clips.device, dtype=clips.dtype)
    frames = clips[:, :, 0]
    mass = frames.sum((-1, -2))
    centre = t.stack([(frames * xs).sum((-1, -2)) / mass, (frames * ys).sum((-1, -2)) / mass], -1)
    return (centre[:, 1] - centre[:, 0]).cpu().numpy()


def centred_thumbnail(frames: Tensor, side: int = 32, out: int = 8) -> np.ndarray:
    """No network: cut a `side` x `side` window around each frame's brightness centroid and average it down to `out` x `out`. `(n, 1, h, w)` in, `(n, out * out)` out."""
    n, _, h, w = frames.shape
    ys, xs = t.arange(h, device=frames.device, dtype=frames.dtype)[:, None], t.arange(w, device=frames.device, dtype=frames.dtype)
    mass = frames.sum((1, 2, 3))
    centre = t.stack([(frames[:, 0] * xs).sum((1, 2)) / mass, (frames[:, 0] * ys).sum((1, 2)) / mass], 1)
    theta = t.eye(2, 3, device=frames.device)[None].repeat(n, 1, 1)
    theta[:, :, 2] = (centre - (w - 1) / 2) / (w / 2)
    centred = F.grid_sample(frames, F.affine_grid(theta, list(frames.shape), align_corners=False), align_corners=False)
    edge = (h - side) // 2
    return F.avg_pool2d(centred[:, :, edge : edge + side, edge : edge + side], side // out).flatten(1).cpu().numpy()


BLUE, RED, GREY, GREEN = "#4c72b0", "#c44e52", "#8c8c8c", "#55a868"


def plot_series_examples(make_series, generator) -> None:
    """Three generated series with their patch boundaries, and the factors the network is never told."""
    series, factors = make_series(3, generator)
    fig, axes = plt.subplots(1, 3, figsize=(13, 2.8), sharey=True)
    for i, ax in enumerate(axes):
        ax.plot(series[i].reshape(-1).cpu(), color=BLUE, lw=1)
        for edge in range(0, 161, 16):
            ax.axvline(edge - 0.5, color=GREY, lw=0.5)
        ax.set(xlabel="sample (ten patches of sixteen)", title=f"slow wave {factors['freq1'][i]:.1f} cycles, fast {factors['freq2'][i]:.1f}")
    axes[0].set_ylabel("value")
    fig.suptitle("Generated series: two sine waves plus noise (the factors are never shown to the network)")
    plt.tight_layout()
    plt.show()


def plot_latent_map(series: np.ndarray, slow: np.ndarray, fast: np.ndarray, trained: dict, untrained: dict, no_network: dict) -> None:
    """The lesson's lead figure: the raw series, the trained encoder's map coloured by the slow and by the fast frequency, the untrained map and the map of the Fourier magnitudes.

    Each map is a dict with "coords" (n, 2), "shares" (2,) and the probe errors "slow" and "fast"."""
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.6), gridspec_kw={"width_ratios": [1.15, 1, 1, 1, 1]}, layout="constrained")

    def draw(ax, m, colour_by, cmap, title):
        points = ax.scatter(m["coords"][:, 0], m["coords"][:, 1], c=colour_by, s=4, cmap=cmap, alpha=0.8, linewidths=0)
        ax.set(xlabel=f"principal component 1 ({m['shares'][0]:.0%})", ylabel=f"component 2 ({m['shares'][1]:.0%})", xticks=[], yticks=[])
        ax.set_title(title, fontsize=10)
        return points

    ax = axes[0]
    for i, colour in enumerate((BLUE, "#dd8452", GREEN)):
        ax.plot(series[i] + 3.4 * (2 - i), color=colour, lw=1.1)
        ax.text(163, 3.4 * (2 - i), f"slow {slow[i]:.1f}\nfast {fast[i]:.1f}", fontsize=8.5, va="center", color=colour)
    ax.set(title="What the network is given:\nraw series, no labels", xlabel="sample", yticks=[], xlim=(0, 200))
    cb_slow = draw(axes[1], trained, slow, "viridis", f"trained, coloured by the SLOW frequency\n(probe error {trained['slow']:.3f})")
    cb_fast = draw(axes[2], trained, fast, "plasma", f"the same dots, coloured by the FAST frequency\n(probe error {trained['fast']:.2f})")
    draw(axes[3], untrained, slow, "viridis", f"untrained network, SLOW frequency\n(probe error {untrained['slow']:.2f})")
    draw(axes[4], no_network, slow, "viridis", f"NO network: Fourier magnitudes, SLOW frequency\n(probe error {no_network['slow']:.3f})")
    fig.colorbar(cb_slow, ax=axes, location="right", fraction=0.012, pad=0.01).set_label("slow frequency (cycles)")
    fig.colorbar(cb_fast, ax=axes, location="bottom", fraction=0.04, pad=0.01).set_label("fast frequency (cycles)")
    fig.suptitle("Nobody told it a frequency exists. Each dot is one held-out series, placed by the two directions in which its features vary most")
    plt.show()


def plot_riddle(trained: np.ndarray, untrained: np.ndarray, colour: np.ndarray) -> None:
    """The trained map and the untrained one, with no labels and no colour bar: the picture that opens the lesson."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, coords, title in [(axes[0], trained, "trained"), (axes[1], untrained, "the same network, never trained")]:
        ax.scatter(coords[:, 0], coords[:, 1], c=colour, s=4, cmap="viridis", alpha=0.8, linewidths=0)
        ax.set(xticks=[], yticks=[], title=title)
    fig.suptitle("one dot per series; colour = ?")
    plt.show()


def plot_one_flow(models: dict, clips, velocities) -> None:
    """One clip with each model's flow drawn on the digit: frame 0 magenta, frame 1 green. Picks a fast, mostly vertical motion."""
    i = int((velocities[:, 1].abs() - velocities[:, 0].abs()).argmax())
    f0, f1 = clips[i, 0, 0], clips[i, 1, 0]
    rgb = t.stack([f0, f1, f0], dim=-1).clamp(0, 1).cpu().numpy()
    ys, xs = np.nonzero((f0 > 0.2).cpu().numpy())
    keep = np.arange(0, len(ys), max(len(ys) // 30, 1))
    fig, axes = plt.subplots(1, len(models) + 1, figsize=(3.2 * (len(models) + 1), 3.5), layout="constrained")
    truth = velocities[i].cpu().numpy()
    arrows = {"the truth": np.broadcast_to(truth[:, None, None], (2, 64, 64))}
    for name, model in models.items():
        with t.no_grad():
            arrows[name] = model.flow(clips[i : i + 1, 0], clips[i : i + 1, 1])[0][0].cpu().numpy()
    for ax, (name, flow) in zip(axes, arrows.items()):
        ax.imshow(rgb)
        ax.quiver(xs[keep], ys[keep], flow[0, ys[keep], xs[keep]], flow[1, ys[keep], xs[keep]], color="yellow", angles="xy", scale_units="xy", scale=1, width=0.009)
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    fig.suptitle("One clip: frame 0 in magenta, frame 1 in green, and each network's answer to where the ink went")
    plt.show()


def plot_swapped_map(mapped: tuple[np.ndarray, np.ndarray], slow: np.ndarray, fast: np.ndarray) -> None:
    """The trained map after the two waves' amplitudes changed places, coloured by each frequency. `mapped` is `latent_map`'s `(coords, shares)`."""
    coords, shares = mapped
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for ax, values, cmap, name in [(axes[0], slow, "viridis", "slow (now the quiet one)"), (axes[1], fast, "plasma", "fast (now the loud one)")]:
        points = ax.scatter(coords[:, 0], coords[:, 1], c=values, s=4, cmap=cmap, alpha=0.8, linewidths=0)
        ax.set(xlabel=f"principal component 1 ({shares[0]:.0%})", ylabel=f"component 2 ({shares[1]:.0%})", xticks=[], yticks=[], title=f"coloured by the frequency of the {name}")
        fig.colorbar(points, ax=ax).set_label("cycles")
    fig.suptitle("Amplitudes swapped: the same recipe, trained again")
    plt.show()


def plot_audio_examples(make_audio, block_masks, generator) -> None:
    """One spectrogram of each kind, and one block mask laid over the first."""
    patches, factors = make_audio(60, generator)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    for kind, ax in enumerate(axes[:3]):
        i = int((factors["kind"] == kind).nonzero()[0])
        spec = patches[i].reshape(8, 8, 4, 4).permute(0, 2, 1, 3).reshape(32, 32).cpu()
        ax.imshow(spec, origin="lower", aspect="auto", cmap="magma")
        ax.set(title=f"{AUDIO_KINDS[kind]}, root {float(factors['root'][i]):.0f} Hz", xlabel="time frame", ylabel="mel band")
    visible, hidden = block_masks(1, generator)
    mask = t.ones(64)
    mask[hidden[0].cpu()] = 0
    spec = patches[0].reshape(8, 8, 4, 4).permute(0, 2, 1, 3).reshape(32, 32).cpu()
    grid = mask.reshape(8, 8).repeat_interleave(4, 0).repeat_interleave(4, 1)
    axes[3].imshow(spec * grid + (1 - grid) * spec.mean(), origin="lower", aspect="auto", cmap="magma")
    axes[3].set(title="A-JEPA's blocks: hidden patches greyed", xlabel="time frame")
    plt.tight_layout()
    plt.show()


def plot_counter_motion(models: dict, clips: dict, truths: dict, device) -> None:
    """Digits moving in opposite directions, one condition per row: the truth and each model's flow, drawn on the digits' pixels. Frame 0 is magenta and frame 1 green.

    `truths[condition]` holds each digit's vertical velocity, left to right. Shows the first example whose digits sit clear of the top and bottom edge."""
    names = list(models)
    first = next(iter(clips.values()))
    edge_ink = (first[:, :, 0, :6] > 0.2).sum((1, 2, 3)) + (first[:, :, 0, -6:] > 0.2).sum((1, 2, 3))
    example = int(edge_ink.argmin())
    rows_with_ink = np.nonzero(sum((batch[example, :, 0] > 0.2).sum((0, 2)) for batch in clips.values()).cpu().numpy())[0]
    top, bottom = max(rows_with_ink.min() - 4, 0), min(rows_with_ink.max() + 4, 63)  # crop the empty canvas above and below
    height = 3.8 * (bottom - top) / 64 + 0.6
    fig, axes = plt.subplots(len(clips), 1 + len(names), figsize=(3.8 * (1 + len(names)), height * len(clips) + 0.4), squeeze=False, layout="constrained")
    for row, (condition, batch) in zip(axes, clips.items()):
        frames = batch[example : example + 1].to(device)
        f0, f1 = frames[0, 0, 0].cpu(), frames[0, 1, 0].cpu()
        ink = f0 > 0.2
        ys, xs = np.nonzero(ink.numpy())
        truth = np.array(truths[condition], dtype=float)
        n_digits = len(truth)
        keep = slice(None, None, max(1, len(ys) // (16 * n_digits)))
        describe = lambda values: ", ".join(f"{v:+.1f}" for v in values)
        for ax, (name, model) in zip(row, [("truth", None), *models.items()]):
            ax.imshow(t.stack([f0, f1, f0], dim=-1).clamp(0, 1).numpy(), origin="upper")
            if model is None:
                dy = truth[xs * n_digits // 64]
                ax.quiver(xs[keep], ys[keep], np.zeros(len(xs))[keep], dy[keep], color="yellow", angles="xy", scale_units="xy", scale=1, width=0.009)
                ax.set_title(f"{condition}\ntruth: {describe(truth)}", fontsize=9)
            else:
                with t.no_grad():
                    flow = model.flow(frames[:, 0], frames[:, 1])[0][0].cpu()
                # the image axis already points down (origin="upper"), so a positive y flow is drawn downwards as it is
                ax.quiver(xs[keep], ys[keep], flow[0][ink][keep], flow[1][ink][keep], color="yellow", angles="xy", scale_units="xy", scale=1, width=0.009)
                column = t.arange(64) * n_digits // 64
                means = [flow[1][ink & (column == i)[None]].mean().item() for i in range(n_digits)]
                ax.set_title(f"{name}\nmean vertical flow: {describe(means)}", fontsize=9)
            ax.set_ylim(bottom, top)
            ax.axis("off")
    fig.suptitle("Neighbouring digits move in opposite directions, so no single shift and slope describes the picture; the lower row is the upper one played backwards")
    plt.show()


def plot_photo_captions(photos: dict, indices: list[int]) -> None:
    """Held-out photos with two of their five captions each."""
    fig, axes = plt.subplots(1, len(indices), figsize=(3.6 * len(indices), 3.8))
    for ax, i in zip(axes, indices):
        ax.imshow(open_photo(photos, i))
        ax.axis("off")
        ax.set_title("\n".join(textwrap.fill(c, 40) for c in photos["captions"][i][:2]), fontsize=7)
    plt.tight_layout()
    plt.show()


def plot_retrieved_captions(photos: dict, pair, device, n_train: int = N_TRAIN_PHOTOS, indices: tuple[int, ...] = (0, 1, 2, 3)) -> None:
    """For held-out photos: the captions (out of 2,500 held-out ones) whose embeddings are closest to what VL-JEPA predicts. The photo's own captions are marked."""
    encoder, text_layer = pair
    tokens = photos["tokens"][n_train:].to(device).float()
    with t.no_grad():
        predicted = F.normalize(encoder(tokens[list(indices)]), dim=-1)
        candidates = F.normalize(text_layer(photos["minilm"][n_train:].to(device).reshape(-1, 384)), dim=-1)
    top = (predicted @ candidates.T).topk(3, dim=1).indices.cpu()
    fig, axes = plt.subplots(1, len(indices), figsize=(3.6 * len(indices), 4.2))
    for ax, i, hits in zip(axes, indices, top):
        ax.imshow(open_photo(photos, n_train + i))
        ax.axis("off")
        lines = []
        for h in hits.tolist():
            owner, which = divmod(h, CAPTIONS_PER_PHOTO)
            lines.append(("OWN: " if owner == i else "other: ") + textwrap.fill(photos["captions"][n_train + owner][which], 42))
        ax.set_title("\n".join(lines), fontsize=7, loc="left")
    fig.suptitle("The three captions VL-JEPA's prediction is closest to, among the 2,500 captions of the held-out photos", y=1.02)
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(q1_seeds, q2_seeds, q3_values, q4_seeds, q5_seeds, signature) -> None:
    """The five quiz questions' key runs, each beside the number the lesson already showed."""
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
    ts, video = signature["time series: slow frequency"], signature["video: speed and direction"]
    axes[0].bar(["3 visible", "1 visible"], [ts["trained"], float(np.mean(q1_seeds))], color=[BLUE, RED])
    axes[0].set(title="Q1: frequency error", ylabel="normalised probe error")
    axes[1].bar(["two\nwaves", "plus a loud\nthird"], [ts["trained"], float(np.mean(q2_seeds))], color=[BLUE, RED])
    axes[1].set(title="Q2: slow frequency error")
    axes[2].bar(["A random\nmotion", "B flow\nloss only", "C both\nobjectives"], [q3_values[k] for k in "ABC"], color=[GREY, RED, BLUE])
    axes[2].set(title="Q3: digit error")
    axes[3].bar(["both\nobjectives", "flow\nonly", "random"], [video["trained"], float(np.mean(q4_seeds)), video["random"]], color=[BLUE, RED, GREY])
    axes[3].set(title="Q4: velocity error")
    axes[4].bar(["up to 5 px\n(as trained)", "8 to 12 px"], [video["trained"], float(np.mean(q5_seeds))], color=[BLUE, RED])
    axes[4].set(title="Q5: velocity error")
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    plt.show()
