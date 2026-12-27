"""Plumbing for [19.2] Do Real Models Converge?: the pinned models and data, and nothing else.

Nothing here is a method: feature extraction, bits per byte and the alignment metrics are what you write in the
lesson. Every model and dataset is downloaded from the Hub at a pinned `revision=`.
"""

from __future__ import annotations

import io

import pandas as pd
import torch as t
from torch import Tensor
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    CLIPModel,
    CLIPProcessor,
    GPTNeoXConfig,
)

# name -> (repo, pinned revision, parameters). The standard (not deduplicated) Pythia suite.
PYTHIA_LADDER = {
    "70m": ("EleutherAI/pythia-70m", "a39f36b100fe8a5377810d56c3f4789b9c53ac42", 70e6),
    "160m": ("EleutherAI/pythia-160m", "50f5173d932e8e61f858120bcb800b97af589f46", 160e6),
    "410m": ("EleutherAI/pythia-410m", "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f", 410e6),
    "1b": ("EleutherAI/pythia-1b", "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2", 1e9),
    "1.4b": ("EleutherAI/pythia-1.4b", "fedc38a16eea3bd36a96b906d78d11d2ce18ed79", 1.4e9),
}
DINOV2 = ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415")
CLIP = ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")

# The 1,024 Wikipedia image-caption pairs (WIT) that the PRH authors' code loads: dataset `minhuh/prh`, branch `wit_1024`.
WIT_REPO, WIT_REVISION = "minhuh/prh", "0220f2b7b28bacc1f7034f358e46e39bd9078a03"
WIT_FILES = ("data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet")

# A text sample for bits per byte (pretraining overlap unknown): the first documents of the Pile sample that chapters 5, 6 and 9 already use.
PILE_REPO, PILE_REVISION = "NeelNanda/pile-10k", "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
PILE_FILE = "data/train-00000-of-00001-4746b8785c874cc7.parquet"


def _shrink(image: Image.Image, short_side: int) -> Image.Image:
    """RGB copy of `image` with its shorter side reduced to `short_side` (never enlarged). WIT photos reach 11,000 px."""
    image.draft("RGB", (2 * short_side, 2 * short_side))  # JPEG: decode at a reduced scale (a no-op for other formats)
    scale = short_side / min(image.size)
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.BICUBIC)
    return image.convert("RGB")


def load_wit_pairs(short_side: int = 256) -> tuple[list[Image.Image], list[str]]:
    """The 1,024 WIT pairs: RGB PIL images and one caption string each.

    The full-resolution images take ~14 GB of RAM, so each is shrunk to a shorter side of `short_side` pixels (256 is
    what DINOv2's processor resizes to anyway; CLIP's processor shrinks it further to 224). Each row stores a list of
    captions (one in this subset); like the authors' code we use the first, `text[0]`.
    """
    images, captions = [], []
    for name in WIT_FILES:
        df = pd.read_parquet(hf_hub_download(WIT_REPO, name, repo_type="dataset", revision=WIT_REVISION))
        images += [_shrink(Image.open(io.BytesIO(img["bytes"])), short_side) for img in df["image"]]
        captions += [str(texts[0]) for texts in df["text"]]
    return images, captions


def load_text_sample(n_docs: int = 64, max_chars: int = 2000) -> list[str]:
    """`n_docs` documents (from the pinned Pile sample), each cut to its first `max_chars` characters."""
    path = hf_hub_download(PILE_REPO, PILE_FILE, repo_type="dataset", revision=PILE_REVISION)
    return [text[:max_chars] for text in pd.read_parquet(path)["text"][:n_docs]]


def load_pythia(name: str, device: str = "cuda", dtype: t.dtype | None = None):
    """A trained Pythia and its tokenizer, in eval mode. `dtype` defaults to fp16 on CUDA and fp32 on CPU.

    The tokenizer has no pad token; we reuse the end-of-text token and pad on the right.
    """
    repo, revision, _ = PYTHIA_LADDER[name]
    dtype = dtype or (t.float16 if str(device).startswith("cuda") else t.float32)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=dtype).to(device).eval().requires_grad_(False)
    return model, _pythia_tokenizer(repo, revision)


def untrained_pythia(name: str, seed: int = 0, device: str = "cuda", dtype: t.dtype | None = None):
    """The negative control: Pythia `name` with the same config but freshly random weights (seeded), and its tokenizer."""
    repo, revision, _ = PYTHIA_LADDER[name]
    dtype = dtype or (t.float16 if str(device).startswith("cuda") else t.float32)
    t.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(GPTNeoXConfig.from_pretrained(repo, revision=revision))
    return model.to(device=device, dtype=dtype).eval().requires_grad_(False), _pythia_tokenizer(repo, revision)


def _pythia_tokenizer(repo: str, revision: str):
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_dinov2(device: str = "cuda", dtype: t.dtype | None = None):
    """DINOv2-B and its image processor, in eval mode."""
    repo, revision = DINOV2
    dtype = dtype or (t.float16 if str(device).startswith("cuda") else t.float32)
    model = AutoModel.from_pretrained(repo, revision=revision, dtype=dtype).to(device).eval().requires_grad_(False)
    return model, AutoImageProcessor.from_pretrained(repo, revision=revision)


def load_clip(device: str = "cuda", dtype: t.dtype | None = None):
    """CLIP ViT-B/32 (the positive control: its text and image towers are trained to agree) and its processor."""
    repo, revision = CLIP
    dtype = dtype or (t.float16 if str(device).startswith("cuda") else t.float32)
    model = CLIPModel.from_pretrained(repo, revision=revision, dtype=dtype).to(device).eval().requires_grad_(False)
    return model, CLIPProcessor.from_pretrained(repo, revision=revision)


# ----------------------------------------------------------------------------------------------- bytes and plain CKA


def _byte_level_alphabet() -> dict[str, int]:
    """GPT-2's byte-level BPE alphabet (Pythia uses the same scheme): each byte 0-255 is one printable character."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("\xa1"), ord("\xac") + 1), *range(ord("\xae"), ord("\xff") + 1)]
    chars = printable + [256 + i for i in range(256 - len(printable))]
    others = [b for b in range(256) if b not in printable]
    return {chr(c): b for b, c in zip(printable + others, chars)}


_BYTE_OF_CHAR = _byte_level_alphabet()


def token_bytes(tokenizer, token_ids: list[int]) -> int:
    """The number of UTF-8 bytes a list of byte-level BPE tokens spells, exactly (a token may hold part of a character)."""
    return sum(len(token) for token in tokenizer.convert_ids_to_tokens(token_ids))  # one character per byte


def biased_cka_grid(As: Tensor, Bs: Tensor) -> Tensor:
    """Plain (biased) linear CKA, [19.1]'s estimator, for every pair of layers: `[La, n, d1]`, `[Lb, n, d2]` -> `[La, Lb]`."""

    def centred_grams(stack: Tensor) -> Tensor:
        grams = stack.double() @ stack.double().transpose(1, 2)
        return grams - grams.mean(1, keepdim=True) - grams.mean(2, keepdim=True) + grams.mean((1, 2), keepdim=True)

    Ks, Ls = centred_grams(As), centred_grams(Bs)
    inner = t.einsum("aij,bij->ab", Ks, Ls)
    return inner / (Ks.flatten(1).norm(dim=1)[:, None] * Ls.flatten(1).norm(dim=1)[None])


# ----------------------------------------------------------------------------------------------- figures

import matplotlib.pyplot as plt  # noqa: E402

LADDER_COLOURS = {"70m": "C0", "160m": "C1", "410m": "C2", "1b": "C3", "1.4b": "C4"}


def plot_raw_curve(bpb: dict[str, float], raw: dict[str, float]) -> None:
    """Part 2's picture, S01's Fig. 3 at our scale: raw mutual k-NN with DINOv2 against 1 - bits per byte."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    names = [n for n in LADDER_COLOURS if n in bpb]
    xs = [1 - bpb[n] for n in names]
    ax.plot(xs, [raw[n] for n in names], "o-", color="C3", label="Pythia (raw, maximum over layer pairs)")
    for x, n in zip(xs, names):
        ax.annotate(n, (x, raw[n]), textcoords="offset points", xytext=(4, -10), fontsize=8)
    ax.axhline(raw["clip"], color="C2", linestyle="--", label="CLIP text tower vs its image tower (positive control)")
    ax.axhline(10 / 1023, color="gray", linestyle=":", label="single-layer-pair chance, 10 / 1,023")
    ax.set(title="Raw alignment with DINOv2 across the Pythia ladder", xlabel="language modelling score, 1 - bits per byte",
           ylabel="mutual k-NN (k = 10)", ylim=(0, None))
    ax.margins(x=0.08)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.87), fontsize=8, frameon=True, framealpha=1)
    fig.tight_layout()
    plt.show()


def plot_signature(params: dict[str, float], mnn: dict, cka: dict, verdicts: dict | None = None) -> None:
    """The signature figure: raw (top) and calibrated (bottom) alignment across the ladder, mutual k-NN (left) and CKA (right).

    `mnn` and `cka` hold dicts keyed by model ('70m' ... '1.4b', 'clip', 'untrained_160m'): 'raw', 'calibrated', and
    'band_raw' / 'band_calibrated' (the 95th percentile of each model's null, or None to leave the band out).
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    names = [n for n in LADDER_COLOURS if n in params]
    xs = [params[n] for n in names]
    for col, (metric, data, label) in enumerate([("mnn", mnn, "mutual k-NN (k = 10)"), ("cka", cka, "CKA")]):
        for row, kind in enumerate(["raw", "calibrated"]):
            ax = axes[row, col]
            ax.plot(xs, [data[kind][n] for n in names], "o-", color="C3", label="trained Pythia")
            band = data[f"band_{kind}"]
            if band is not None:
                ax.fill_between(xs, 0 if kind == "calibrated" else [10 / 1023] * len(xs), [band[n] for n in names], color="C0", alpha=0.2,
                                label="shuffled maxima up to 95th percentile")
            if "untrained_160m" in data[kind]:
                ax.plot([params["160m"]], [data[kind]["untrained_160m"]], "kx", markersize=9, label="untrained Pythia-160M")
            ax.axhline(data[kind]["clip"], color="C2", linestyle="--", label="CLIP towers (positive control)")
            ax.axhline(0, color="gray", linewidth=0.8)
            name = {"mnn": "mutual k-NN", "cka": "plain CKA" if kind == "raw" else "debiased CKA"}[metric]
            ax.set(xscale="log", title=f"{'Raw' if kind == 'raw' else 'Calibrated'} {name}", ylabel=label if kind == "raw" else f"{label}, minus the null mean")
            if row == 1:
                ax.set_xlabel("Pythia parameters")
                if verdicts:
                    ax.text(0.5, -0.28, verdicts[metric], transform=ax.transAxes, ha="center", fontsize=9)
            ax.set_xticks(xs, [n.upper() for n in names])
            ax.legend(loc="center left", bbox_to_anchor=(0, 0.74 if metric == "mnn" else 0.55), fontsize=8,
                      frameon=True, framealpha=1)
    fig.suptitle("Pythia 70M to 1.4B against DINOv2-B on 1,024 WIT pairs: raw against calibrated alignment")
    fig.tight_layout()
    plt.show()


def plot_quiz_runs(**panels: dict[str, list[float]]) -> None:
    """The quiz figure: one panel per question, every run that produced a key."""
    labels = {
        "q1": ("More neighbours", "Shared IDs per row"),
        "q2": ("One caption shuffle", "Calibrated score"),
        "q3": ("Shorter captions", "Change from original"),
        "q4": ("Size and layer choice", "Change in score"),
        "q5": ("160M to 1.4B", "Rise in score"),
    }
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.8))
    for ax, (question, runs) in zip(axes, panels.items()):
        title, ylabel = labels[question]
        for i, values in enumerate(runs.values()):
            ax.scatter([i] * len(values), values, color=f"C{i}", alpha=0.85, zorder=3)
        ax.set(title=f"{question.upper()}  {title}", xticks=range(len(runs)), xticklabels=list(runs),
               xlim=(-0.5, len(runs) - 0.5), ylabel=ylabel)
        if question == "q2":
            ax.set_ylim(-0.005, 0.005)
        if question != "q1":
            ax.axhline(0, color="0.35", linewidth=0.9)
        ax.tick_params(axis="x", labelsize=9, rotation=20)
    fig.tight_layout()
    plt.show()
