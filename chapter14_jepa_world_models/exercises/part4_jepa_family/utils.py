"""Plumbing for 14.4 The JEPA Family: data loading, small helpers that are not the method, and the figures.

The method lives in the notebook: the JEPA core, the masks and the teacher's contract, the flow warp and the VICReg loss,
the InfoNCE loss, the LLM-JEPA objective and the probe. Here are the generators of the five worlds (a time series, a
sound, a moving digit, a photograph with its caption, a sentence with its regular expression), the downloads, and plots.

The copies of the 14.1 and 14.2 helpers that this lesson needs (the Moving MNIST renderer, the ridge algebra) are kept here so
that the notebook runs on its own; the lessons they come from teach them.
"""

from __future__ import annotations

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


def sample_series_factors(n: int, generator: t.Generator, device: t.device | str = "cpu") -> dict[str, Tensor]:
    """Random factors for `n` two-component series: a slow wave (2 to 10 cycles) and a fast one (12 to 24 cycles), each with its own phase and amplitude."""
    u = lambda lo, hi: lo + (hi - lo) * t.rand(n, device=device, generator=generator)
    return {
        "freq1": u(2, 10), "phase1": u(0, 2 * math.pi), "amp1": u(0.7, 1.3),
        "freq2": u(12, 24), "phase2": u(0, 2 * math.pi), "amp2": u(0.3, 0.8),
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
# World 3: moving digits (a copy of 14.2's Moving MNIST renderer, with labels and sub-pixel motion)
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


def _download_photos(frame, folder: Path) -> list[Path]:
    def fetch(row) -> Path:
        path = folder / row.filename
        for attempt in range(5):
            if path.exists():
                return path
            try:
                partial = path.with_suffix(".part")
                urllib.request.urlretrieve(row.url, partial)
                partial.rename(path)
            except OSError:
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


def plot_frequency_readout(features: dict[str, np.ndarray], frequency: np.ndarray, split, fit_probe) -> None:
    """True against probe-read slow-wave frequency on the test slice, for every encoder, on the same axes."""
    names = list(features)
    colours = [BLUE, GREY, RED, "#dd8452"]
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.4), sharex=True, sharey=True)
    test = split[2]
    for ax, name, colour in zip(axes, names, colours):
        predict, error = fit_probe(features[name], frequency, split)
        ax.scatter(frequency[test, 0], predict(features[name][test])[:, 0], s=5, alpha=0.5, color=colour)
        ax.plot([2, 10], [2, 10], color="black", lw=0.8, ls=":")
        ax.set(title=f"{name}\nerror {error:.3f}", xlabel="true frequency (cycles)")
    axes[0].set_ylabel("frequency read by the probe")
    fig.suptitle("Held-out series: the probe's read-out of the slow wave's frequency (dotted: a perfect read-out)", y=1.04)
    plt.tight_layout()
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


def plot_counter_motion(models: dict, clips: dict, device) -> None:
    """Two digits moving in opposite directions, in two conditions. One row per condition; the columns are the truth and each model's flow, drawn on the digits' pixels. Frame 0 is magenta and frame 1 green.

    Shows the first pair of digits that sits clear of the top and bottom edge in both frames."""
    names = list(models)
    first = next(iter(clips.values()))
    edge_ink = (first[:, :, 0, :6] > 0.2).sum((1, 2, 3)) + (first[:, :, 0, -6:] > 0.2).sum((1, 2, 3))
    example = int(t.nonzero(edge_ink == 0)[0])
    rows_with_ink = np.nonzero(sum((batch[example, :, 0] > 0.2).sum((0, 2)) for batch in clips.values()).cpu().numpy())[0]
    top, bottom = max(rows_with_ink.min() - 4, 0), min(rows_with_ink.max() + 4, 63)  # crop the empty canvas above and below
    height = 3.8 * (bottom - top) / 64 + 0.6
    fig, axes = plt.subplots(len(clips), 1 + len(names), figsize=(3.8 * (1 + len(names)), height * len(clips) + 0.4), squeeze=False, layout="constrained")
    for row, (condition, batch) in zip(axes, clips.items()):
        frames = batch[example : example + 1].to(device)
        f0, f1 = frames[0, 0, 0].cpu(), frames[0, 1, 0].cpu()
        ink = f0 > 0.2
        ys, xs = np.nonzero(ink.numpy())
        keep = slice(None, None, max(1, len(ys) // 32))
        left_true = -4.0 if condition.startswith("A up") else 4.0
        for ax, (name, model) in zip(row, [("truth", None), *models.items()]):
            ax.imshow(t.stack([f0, f1, f0], dim=-1).clamp(0, 1).numpy(), origin="upper")
            if model is None:
                dy = np.where(xs < 32, left_true, -left_true)
                ax.quiver(xs[keep], ys[keep], np.zeros(len(xs))[keep], dy[keep], color="yellow", angles="xy", scale_units="xy", scale=1, width=0.009)
                ax.set_title(f"{condition}\ntruth: left digit {left_true:+.0f}, right digit {-left_true:+.0f}", fontsize=9)
            else:
                with t.no_grad():
                    flow = model.flow(frames[:, 0], frames[:, 1])[0][0].cpu()
                # the image axis already points down (origin="upper"), so a positive y flow is drawn downwards as it is
                ax.quiver(xs[keep], ys[keep], flow[0][ink][keep], flow[1][ink][keep], color="yellow", angles="xy", scale_units="xy", scale=1, width=0.009)
                left, right = flow[1][ink & (t.arange(64) < 32)[None]].mean().item(), flow[1][ink & (t.arange(64) >= 32)[None]].mean().item()
                ax.set_title(f"{name}\nmean vertical flow: left {left:+.1f}, right {right:+.1f}", fontsize=9)
            ax.set_ylim(bottom, top)
            ax.axis("off")
    fig.suptitle("Two digits at random heights move in opposite directions; the lower row is the upper one played backwards")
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


def plot_signature(errors: dict[str, dict[str, float]], choices: dict[str, str], metrics: dict[str, str]) -> None:
    """One panel per world, each with its own scale and metric. `errors[row]` maps an encoder's name to its error; the trained encoder's factor below the row's best baseline is written on the panel."""
    rows = list(errors)
    colours = {"trained": BLUE, "shuffled-pair twin": "#dd8452", "collapsed twin": RED, "random / untuned": GREY, "next-token only": "#55a868"}
    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 1.75 * len(rows) + 0.8), squeeze=False)
    for ax, row in zip(axes[:, 0], rows):
        names = list(errors[row])
        values = [errors[row][n] for n in names]
        ax.barh(np.arange(len(names)), values, 0.75, color=[colours.get(n, GREY) for n in names])
        for i, v in enumerate(values):
            ax.text(v + 0.01 * max(values), i, f"{v:.3f}", va="center", fontsize=7.5)
        ax.set_yticks(np.arange(len(names)), names, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.18)
        baseline = min(v for n, v in errors[row].items() if n != "trained")
        trained = errors[row]["trained"]
        note = f"trained is {baseline / max(trained, 1e-9):.1f}x lower than its best control" if trained < baseline else "a control does at least as well as the trained encoder"
        ax.set_title(f"{row}: {metrics[row]}   |   {choices[row]}\n{note}", loc="left", fontsize=8.5)
    axes[-1, 0].set_xlabel("error on held-out examples (lower is better); each panel has its own scale and its own metric, so compare bars within a panel")
    fig.suptitle("One core, five worlds: each trained encoder against its controls, on the question its world asks", y=1.0)
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(q1_seeds, q2_seeds, q3_values, q4_seeds, q5_seeds, signature, q4_full, q5_matches, q5_shuffled) -> None:
    """The five quiz questions' key runs, each beside the number the lesson already showed."""
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
    ts, au = signature["time series: slow frequency"], signature["sound: pitch"]
    axes[0].bar(["3 visible", "1 visible"], [ts["trained"], float(np.mean(q1_seeds))], color=[BLUE, RED])
    axes[0].set(title="Q1: frequency error", ylabel="normalised probe error")
    axes[1].bar(["sees all", "sees visible", "random"], [au["trained"], float(np.mean(q2_seeds)), au["random / untuned"]], color=[BLUE, RED, GREY])
    axes[1].set(title="Q2: pitch error")
    axes[2].bar(["A\ncontent", "B\nmotion", "C random\nmotion"], [q3_values[k] for k in "ABC"], color=[BLUE, RED, GREY])
    axes[2].set(title="Q3: digit error")
    axes[3].bar(["1,500 photos", "375 photos"], [q4_full, float(np.mean(q4_seeds))], color=[BLUE, RED])
    axes[3].set(title="Q4: caption retrieval, top-1")
    axes[4].bar(["no\nJEPA", "weight\n1", "weight\n100", "100,\nshuffled"], [q5_matches[0], q5_matches[1], float(np.mean(q5_seeds)), float(np.mean(q5_shuffled))], color=[GREY, BLUE, RED, "#dd8452"])
    axes[4].set(title="Q5: exact matches of 300")
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    plt.show()
