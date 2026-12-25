"""Helpers for [6.5] Crosscoders and Model Diffing: records, a rank-based AUC and the paired-text loader."""

from __future__ import annotations

from dataclasses import dataclass

import torch as t

BASE_MODEL = ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987")
CHAT_MODEL = ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")
CHAT_DATA = ("HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a")
TEXT_DATA = ("NeelNanda/pile-10k", "127bfedcd5047750df5ccf3a12979a47bfa0bafa")


@dataclass(frozen=True)
class PlantedPair:
    """Paired activations of two toy models, with the features that generated them.

    `activations` has shape (n, 2, d_model): index 0 is model A and index 1 is model B. The planted features are
    two shared ones, one only model A has and one only model B has. `readout` is the frozen behaviour head w,
    `deltas` the behaviour difference w.a_B - w.a_A of every example, and `labels` marks the high-difference examples:
    deltas above `threshold`, the median of the training examples' deltas.
    """

    activations: t.Tensor
    true_latents: t.Tensor
    decoders: t.Tensor
    owners: tuple[str, ...]
    readout: t.Tensor
    deltas: t.Tensor
    threshold: float
    labels: t.Tensor
    train_idx: t.Tensor
    heldout_idx: t.Tensor


def roc_auc(scores: t.Tensor, labels: t.Tensor) -> float:
    """Area under the ROC curve from ranks, with ties given their average rank."""
    scores = scores.detach().flatten().float()
    labels = labels.detach().flatten().bool()
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC needs at least one positive and one negative example.")
    order = scores.argsort()
    _, counts = t.unique_consecutive(scores[order], return_counts=True)
    ends = counts.cumsum(0)
    average_rank = ends - (counts - 1) / 2
    ranks = t.empty_like(scores)
    ranks[order] = average_rank.repeat_interleave(counts)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def oriented_auc(train_scores: t.Tensor, train_labels: t.Tensor, scores: t.Tensor, labels: t.Tensor) -> float:
    """Held-out AUC of `scores`, with the score's sign chosen on the training data and then frozen.

    A score that ranks the training positives low is flipped once, on the training data, and the held-out AUC is
    measured with that sign. Choosing the sign on the evaluation labels (max(AUC, 1 - AUC)) would push every
    score, a useless one included, above 0.5.
    """
    sign = 1.0 if roc_auc(train_scores, train_labels) >= 0.5 else -1.0
    return roc_auc(sign * scores, labels)


def load_token_rows(tokenizer, n_chat: int = 1200, n_text: int = 1200, seq_len: int = 128) -> tuple[t.Tensor, int]:
    """`n_chat` chat-formatted conversations then `n_text` plain documents, each cut to `seq_len` tokens.

    Returns the token ids, shape (n_chat + n_text, seq_len), and `n_chat`.
    """
    from datasets import load_dataset

    chat = load_dataset(CHAT_DATA[0], split="test_sft", revision=CHAT_DATA[1])
    text = load_dataset(TEXT_DATA[0], split="train", revision=TEXT_DATA[1])
    rows: list[list[int]] = []
    for item in chat:
        if len(rows) == n_chat:
            break
        ids = tokenizer(tokenizer.apply_chat_template(item["messages"], tokenize=False), add_special_tokens=False)
        if len(ids.input_ids) >= seq_len:
            rows.append(ids.input_ids[:seq_len])
    for item in text:
        if len(rows) == n_chat + n_text:
            break
        ids = tokenizer(item["text"], add_special_tokens=False).input_ids
        if len(ids) >= seq_len:
            rows.append(ids[:seq_len])
    return t.tensor(rows), n_chat


def initial_decoder(d_model: int, n_latents: int, seed: int, shared_init: bool = False) -> t.Tensor:
    """Random starting decoders of norm 0.5, shape (2, n_latents, d_model).

    Each model gets its own random directions, or with `shared_init` both models get model A's.
    """
    decoder = t.randn(2, n_latents, d_model, generator=t.Generator().manual_seed(seed))
    decoder = 0.5 * decoder / decoder.norm(dim=-1, keepdim=True)
    return decoder[:1].expand(2, -1, -1).clone() if shared_init else decoder


def on_off_amplitude(n_tokens: int, rate: float, generator: t.Generator) -> t.Tensor:
    """A planted feature's amplitude per token: 0 where it is off, uniform on [0.5, 1.5] at a fraction `rate` of tokens."""
    on = t.rand(n_tokens, generator=generator) < rate
    return on.float() * (0.5 + t.rand(n_tokens, generator=generator))
