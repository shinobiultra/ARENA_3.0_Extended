"""Plumbing for 6.3: the toy dictionary, GPT-2 word activations, released SAEs and text batches."""

import re

import numpy as np
import torch as t

# ---------------------------------------------------------------------------------------------------------------------
# Part 1: the eight-word toy
# ---------------------------------------------------------------------------------------------------------------------

TOY_WORDS = ["apple", "apricot", "ant", "avocado", "banana", "berry", "boat", "bean"]

# Each word has four coordinates: [starts_with_a, starts_with_b, is_apple, nuisance].
# The narrow dictionary has an A feature and a B feature. The wide one adds an apple feature whose decoder carries both
# the A and the apple coordinates, and its general-A encoder subtracts the apple coordinate.
E_NARROW = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
D_NARROW = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
E_WIDE = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
D_WIDE = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]])
# The toy "model" reads the first two coordinates as its A-vs-B logits.
TOY_W_U = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])


def word_properties(words: list[str]) -> np.ndarray:
    """The (n, 4) coordinates [starts_with_a, starts_with_b, is_apple, nuisance] of each word."""
    if any(not word for word in words):
        raise ValueError("Every example needs a word")
    rows = [[w.lower().startswith("a"), w.lower().startswith("b"), w.lower() == "apple", 0.0] for w in words]
    return np.array(rows, dtype=float).reshape(len(words), 4)


def decode_features(codes: np.ndarray, decoder: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Reconstruction `codes @ decoder + bias`."""
    return codes @ decoder + bias


def reconstruction_mse(x: np.ndarray, reconstructed: np.ndarray) -> float:
    """Mean squared reconstruction error over every coordinate."""
    return float(np.mean((x - reconstructed) ** 2))


def top_examples(activations: np.ndarray, k: int = 5) -> np.ndarray:
    """Indices of the k largest activations, largest first; ties keep their original order."""
    return np.argsort(-np.asarray(activations), kind="stable")[:k]


# ---------------------------------------------------------------------------------------------------------------------
# Parts 2, 3 and 5: single-token words in GPT-2
# ---------------------------------------------------------------------------------------------------------------------

# sae-lens releases used in this lesson (sae-lens's pretrained directory maps them to Hugging Face repos).
RES_RELEASE = "gpt2-small-res-jb"
SPLITTING_RELEASE = "gpt2-small-res-jb-feature-splitting"
SPLITTING_WIDTHS = [768, 1536, 3072, 6144, 12288, 24576]
ATTN_RELEASE = "gpt2-small-hook-z-kk"
PILE_10K = ("NeelNanda/pile-10k", "127bfedcd5047750df5ccf3a12979a47bfa0bafa")


def single_token_words(tokenizer) -> tuple[t.Tensor, list[str]]:
    """Every GPT-2 token that is a space followed by two or more lowercase letters, e.g. ' short'."""
    ids, words = [], []
    for token_id in range(tokenizer.vocab_size):
        text = tokenizer.decode([token_id])
        if re.fullmatch(r" [a-z]{2,}", text):
            ids.append(token_id)
            words.append(text[1:])
    return t.tensor(ids), words


@t.inference_mode()
def word_activations(model, token_ids: t.Tensor, hook_name: str, batch_size: int = 2048) -> t.Tensor:
    """Activations at `hook_name` for each word, read at the word's position in the two-token input [BOS, word]."""
    layer = int(hook_name.split(".")[1])
    bos = model.tokenizer.bos_token_id
    out = []
    for start in range(0, len(token_ids), batch_size):
        chunk = token_ids[start : start + batch_size]
        tokens = t.stack([t.full_like(chunk, bos), chunk], dim=1).to(model.cfg.device)
        _, cache = model.run_with_cache(tokens, names_filter=hook_name, stop_at_layer=layer + 1)
        out.append(cache[hook_name][:, 1].float().clone())
    return t.cat(out)


def train_test_split(n: int, test_fraction: float = 0.2, seed: int = 0) -> tuple[t.Tensor, t.Tensor]:
    """A fixed random split of range(n) into train and test indices."""
    order = t.randperm(n, generator=t.Generator().manual_seed(seed))
    n_test = int(round(test_fraction * n))
    return order[n_test:], order[:n_test]


def load_sae(release: str, sae_id: str, device: str):
    """A released SAE from sae-lens, frozen."""
    from sae_lens import SAE

    sae = SAE.from_pretrained(release, sae_id, device=device)
    if isinstance(sae, tuple):
        sae = sae[0]
    return sae.eval().requires_grad_(False)


@t.inference_mode()
def sae_codes(sae, acts: t.Tensor, batch_size: int = 4096) -> t.Tensor:
    """SAE feature activations for a batch of residual-stream vectors."""
    return t.cat([sae.encode(acts[i : i + batch_size]) for i in range(0, len(acts), batch_size)])


# ---------------------------------------------------------------------------------------------------------------------
# Part 4: attention-output SAE inputs
# ---------------------------------------------------------------------------------------------------------------------


def induction_tokens(model, n_sequences: int = 64, half_length: int = 40, seed: int = 0) -> t.Tensor:
    """[BOS, r_1..r_n, r_1..r_n]: random tokens repeated once, so the second half can be predicted by induction."""
    generator = t.Generator().manual_seed(seed)
    half = t.randint(1000, 20000, (n_sequences, half_length), generator=generator)
    bos = t.full((n_sequences, 1), model.tokenizer.bos_token_id)
    return t.cat([bos, half, half], dim=1)


def pile_tokens(model, n_sequences: int = 128, length: int = 128) -> t.Tensor:
    """The first `n_sequences` texts of pile-10k (pinned), tokenized with BOS and cut to `length` tokens."""
    from datasets import load_dataset

    dataset = load_dataset(PILE_10K[0], split="train", revision=PILE_10K[1])
    return model.to_tokens(dataset["text"][:n_sequences], truncate=True)[:, :length]


@t.inference_mode()
def hook_z(model, tokens: t.Tensor, layer: int, batch_size: int = 64) -> t.Tensor:
    """Per-head attention outputs before W_O, shape (batch, seq, n_heads, d_head)."""
    name = f"blocks.{layer}.attn.hook_z"
    out = []
    for start in range(0, len(tokens), batch_size):
        _, cache = model.run_with_cache(
            tokens[start : start + batch_size].to(model.cfg.device), names_filter=name, stop_at_layer=layer + 1
        )
        out.append(cache[name].clone())
    return t.cat(out)


def encode_hook_z(sae, z: t.Tensor) -> t.Tensor:
    """The attention-output SAE's feature activations for z of shape (..., n_heads, d_head)."""
    flat = z.flatten(-2)
    return t.relu((flat - sae.b_dec) @ sae.W_enc + sae.b_enc)


# ---------------------------------------------------------------------------------------------------------------------
# Part 5: rendering
# ---------------------------------------------------------------------------------------------------------------------


def render_with_sae_vis(sae, model, tokens: t.Tensor, feature: int, filename: str) -> str:
    """Render sae-vis's feature-centric dashboard for one feature to an HTML file and return its path."""
    from sae_vis import SaeVisConfig, SaeVisData

    data = SaeVisData.create(sae=sae, model=model, tokens=tokens, cfg=SaeVisConfig(features=[feature]), verbose=False)
    data.save_feature_centric_vis(filename=filename, verbose=False)
    return filename
