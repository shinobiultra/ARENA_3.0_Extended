"""Data, batching and plotting helpers for [9.6] Model Editing with ROME and MEMIT.

Nothing in here is part of the method you're learning: it loads the pinned model and datasets, turns prompts into
padded token batches, and draws the figures. Every piece of tracing, editing and scoring logic lives in the notebook.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import Tensor

MODEL_REPO = "openai-community/gpt2-medium"
MODEL_REVISION = "6dcaa7a952f72f9298047fd5137cd6e4f05f41da"
# The CounterFact release from Meng et al. (MIT licence), pinned by its SHA-256.
COUNTERFACT_URL = "https://rome.baulab.info/data/dsets/counterfact.json"
COUNTERFACT_SHA256 = "d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT_FILE = "wikitext-103-raw-v1/train-00000-of-00002.parquet"
CACHE_DIR = Path.home() / ".cache" / "arena"


def load_gpt2_medium(device: t.device | str):
    """GPT-2 Medium (24 layers, d_model 1024, d_mlp 4096) at a pinned revision, in fp32, with gradients off."""
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_model = AutoModelForCausalLM.from_pretrained(MODEL_REPO, revision=MODEL_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REVISION)
    model = HookedTransformer.from_pretrained("gpt2-medium", hf_model=hf_model, tokenizer=tokenizer, device=device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


# ---------------------------------------------------------------------------------------------
# CounterFact
# ---------------------------------------------------------------------------------------------


@dataclass
class Request:
    """One counterfactual edit: make `prompt.format(subject)` continue with `target_new` instead of `target_true`."""

    prompt: str  # contains "{}" where the subject goes
    subject: str
    target_new: str
    target_true: str
    paraphrases: list[str] = field(default_factory=list)  # other prompts about the same fact
    neighbours: list[str] = field(default_factory=list)  # prompts about *other* subjects with the same true object
    generation_prompts: list[str] = field(default_factory=list)
    case_id: int = -1

    @property
    def text(self) -> str:
        return self.prompt.format(self.subject)


def load_counterfact() -> list[Request]:
    """All 21,919 CounterFact cases. Downloads the 45 MB release once and checks its SHA-256."""
    path = CACHE_DIR / "counterfact.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        t.hub.download_url_to_file(COUNTERFACT_URL, str(path), hash_prefix=COUNTERFACT_SHA256)
    records = json.loads(path.read_text())
    out = []
    for rec in records:
        rw = rec["requested_rewrite"]
        out.append(
            Request(
                prompt=rw["prompt"],
                subject=rw["subject"],
                target_new=rw["target_new"]["str"],
                target_true=rw["target_true"]["str"],
                paraphrases=list(rec["paraphrase_prompts"]),
                neighbours=list(rec["neighborhood_prompts"]),
                generation_prompts=list(rec["generation_prompts"]),
                case_id=rec["case_id"],
            )
        )
    return out


def shuffled_cases(counterfact: list[Request], seed: int = 0) -> list[Request]:
    """A fixed shuffle of CounterFact with one case per subject, so that no two edits in a batch share a subject."""
    order = list(range(len(counterfact)))
    random.Random(seed).shuffle(order)
    seen, out = set(), []
    for i in order:
        req = counterfact[i]
        if req.subject not in seen and req.prompt.count("{}") == 1:
            seen.add(req.subject)
            out.append(req)
    return out


LOUVRE = Request(
    prompt="{} is in the city of",
    subject="The Louvre",
    target_new="Rome",
    target_true="Paris",
    paraphrases=[
        "The city where the Louvre is located is",
        "Tourists travel to see the Louvre in",
        "The home city of the Louvre is",
        "The Louvre belongs to the city of",
        "The Louvre, a famous museum, is in",
        "For a trip to the Louvre, go to",
        "People visiting the Louvre travel to",
        "The Louvre is a landmark in",
        "To see the Louvre, visit",
        "A traveler looking for the Louvre should visit",
        "The Louvre may be visited in",
        "The museum called the Louvre is in",
        "The Louvre has its home in",
        "Art lovers visit the Louvre in",
        "A map places the Louvre in",
        "The Louvre museum is located in",
        "One can visit the Louvre in",
        "The famous Louvre museum is in",
        "Visitors can find the Louvre in",
        "The Louvre stands in",
    ],
    neighbours=[
        "The Eiffel Tower is in the city of",
        "Notre-Dame Cathedral is in the city of",
        "The Arc de Triomphe is in the city of",
        "The Champs-Élysées is in the city of",
        "The Musée d'Orsay is in the city of",
        "The Sorbonne is in the city of",
        "Montmartre is in the city of",
        "The Centre Pompidou is in the city of",
        "The Palais Garnier is in the city of",
        "The Sacré-Cœur Basilica is in the city of",
    ],
    generation_prompts=["The Louvre is", "My favourite thing about the Louvre is"],
)


# ---------------------------------------------------------------------------------------------
# Tokens and batches
# ---------------------------------------------------------------------------------------------


def encode(model, text: str) -> list[int]:
    """Token ids of `text`, with GPT-2's BOS token prepended (as `model.to_tokens` does)."""
    return model.to_tokens(text)[0].tolist()


def target_token_ids(model, target: str) -> list[int]:
    """Token ids of a target continuation such as "Paris": it follows a prompt, so it starts with a space."""
    return model.to_tokens(" " + target, prepend_bos=False)[0].tolist()


def pad_batch(seqs: list[list[int]], pad_id: int, device) -> Tensor:
    """Right-pad token lists into one [batch, max_len] tensor. With causal attention, right padding never changes the
    logits at real positions, so no attention mask is needed."""
    length = max(len(s) for s in seqs)
    out = t.full((len(seqs), length), pad_id, dtype=t.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = t.tensor(s)
    return out.to(device)


@dataclass
class ValueBatch:
    """Everything `optimize_value_delta` needs, already tokenised.

    Rows 0 .. n_context-1 are the edit prompts (a random prefix + the request's prompt + the target minus its last
    token). The remaining n_requests rows are the "{subject} is a" prompts used for the KL term.
    """

    tokens: Tensor  # [n_rows, seq]
    edit_pos: Tensor  # [n_rows] position where delta is added (the subject's last token, or the last prompt token)
    owner: Tensor  # [n_rows] which request each row belongs to
    target_rows: Tensor  # [n_target_tokens] for each target token: its row ...
    target_pos: Tensor  # [n_target_tokens] ... the position whose logits predict it ...
    target_ids: Tensor  # [n_target_tokens] ... and its token id
    n_context: int  # number of edit-prompt rows
    n_requests: int
    kl_last: Tensor  # [n_requests] last position of each KL prompt (rows n_context + i)


def build_value_batch(model, requests, prefixes, locate, position: str = "subject_last") -> ValueBatch:
    """Tokenise every (request, prefix) pair for the value optimisation.

    `locate(tokenizer, prompt, subject)` is your `locate_subject_tokens`. With position="subject_last" the edit goes at
    the subject's last token; with position="last" at the prompt's last token (the wrong-position control).
    """
    seqs, pos, owner = [], [], []
    target_rows, target_pos, target_ids = [], [], []
    for i, req in enumerate(requests):
        new_ids = target_token_ids(model, req.target_new)
        for prefix in prefixes:
            text = prefix + req.text
            prompt_ids = encode(model, text)
            row = len(seqs)
            seqs.append(prompt_ids + new_ids[:-1])
            pos.append(edit_position(model, text, req.subject, locate, position))
            owner.append(i)
            for k, tok in enumerate(new_ids):
                target_rows.append(row)
                target_pos.append(len(prompt_ids) - 1 + k)
                target_ids.append(tok)
    n_context = len(seqs)
    kl_last = []
    for i, req in enumerate(requests):
        text = f"{req.subject} is a"
        seqs.append(encode(model, text))
        pos.append(edit_position(model, text, req.subject, locate, "subject_last" if position == "subject_last" else "last"))
        owner.append(i)
        kl_last.append(len(seqs[-1]) - 1)
    dev = model.cfg.device
    as_tensor = lambda x: t.tensor(x, device=dev)  # noqa: E731
    return ValueBatch(
        tokens=pad_batch(seqs, model.tokenizer.eos_token_id, dev),
        edit_pos=as_tensor(pos),
        owner=as_tensor(owner),
        target_rows=as_tensor(target_rows),
        target_pos=as_tensor(target_pos),
        target_ids=as_tensor(target_ids),
        n_context=n_context,
        n_requests=len(requests),
        kl_last=as_tensor(kl_last),
    )


def edit_position(model, text: str, subject: str, locate, position: str) -> int:
    if position == "subject_last":
        return locate(model.tokenizer, text, subject)[-1]
    if position == "last":
        return len(encode(model, text)) - 1
    raise ValueError(f"position must be 'subject_last' or 'last', not {position!r}")


def key_batch(model, requests, prefixes, locate, position: str = "subject_last"):
    """Token batch for reading keys: every (request, prefix) pair, with its edit position and owner."""
    seqs, pos, owner = [], [], []
    for i, req in enumerate(requests):
        for prefix in prefixes:
            text = prefix + req.text
            seqs.append(encode(model, text))
            pos.append(edit_position(model, text, req.subject, locate, position))
            owner.append(i)
    dev = model.cfg.device
    return pad_batch(seqs, model.tokenizer.eos_token_id, dev), t.tensor(pos, device=dev), t.tensor(owner, device=dev)


@t.no_grad()
def make_prefixes(model, n_per_start: int = 1, length: int = 10, seed: int = 0) -> list[str]:
    """ROME's random prefixes: the empty prefix plus short top-5 samples from GPT-2 itself, each ending in '. '."""
    dev = model.cfg.device
    generator = t.Generator(device=dev).manual_seed(seed)
    out = [""]
    for start in ["The", "Therefore", "Because", "I", "You"]:
        tokens = model.to_tokens(start).repeat(n_per_start, 1)
        for _ in range(length):
            top = model(tokens)[:, -1].topk(5, dim=-1)
            pick = t.multinomial(top.values.softmax(-1), 1, generator=generator)
            tokens = t.cat([tokens, top.indices.gather(-1, pick)], dim=1)
        for row in tokens:
            text = model.tokenizer.decode(row[1:].tolist()).replace("{", "(").replace("}", ")").strip()
            out.append(text + ". ")
    return out


@t.no_grad()
def generate(model, prompts: list[str], n_tokens: int = 50, top_k: int = 5, seed: int = 0, fwd_hooks=()) -> list[str]:
    """Top-k sampling (as ROME's fluency evaluation uses), one continuation per prompt. Returns prompt + continuation."""
    dev = model.cfg.device
    generator = t.Generator(device=dev).manual_seed(seed)
    out = []
    for prompt in prompts:
        tokens = model.to_tokens(prompt)
        for _ in range(n_tokens):
            logits = model.run_with_hooks(tokens, fwd_hooks=list(fwd_hooks))[:, -1]
            top = logits.topk(top_k, dim=-1)
            pick = t.multinomial(top.values.softmax(-1), 1, generator=generator)
            tokens = t.cat([tokens, top.indices.gather(-1, pick)], dim=1)
        out.append(model.tokenizer.decode(tokens[0, 1:].tolist()))
    return out


def wikitext_contexts(n: int, seed: int = 0, min_chars: int = 200) -> list[str]:
    """`n` random paragraphs from WikiText-103 (one pinned shard of the training split, about 150 MB)."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", revision=WIKITEXT_REVISION, data_files={"train": WIKITEXT_FILE}, split="train")
    texts = [x for x in ds["text"] if len(x) > min_chars and not x.strip().startswith("=")]
    return random.Random(seed).sample(texts, n)


# ---------------------------------------------------------------------------------------------
# Many independent rank-one edits in one batch
# ---------------------------------------------------------------------------------------------


def rank_one_hooks(layer: int, u: Tensor, r: Tensor, owner: Tensor) -> list:
    """Hooks that apply edit `owner[b]` to batch row `b`, without touching the weights.

    Edit i is delta_W = outer(u[i], r[i]) on W_out of `layer`. Since the MLP's output is k @ W_out + b_out, adding
    delta_W changes it by (k . u[i]) * r[i]. Applying that change in a hook is the same as editing the weights, but
    lets every row of a batch carry a different edit.
    """
    state = {}

    def save_key(post, hook):
        state["key"] = post
        return post

    def add_write(out, hook):
        coeff = (state["key"] * u[owner][:, None, :]).sum(-1)  # [batch, seq]
        return out + coeff[..., None] * r[owner][:, None, :]

    return [(f"blocks.{layer}.mlp.hook_post", save_key), (f"blocks.{layer}.hook_mlp_out", add_write)]


# ---------------------------------------------------------------------------------------------
# The 2-D toy memory of section 1
# ---------------------------------------------------------------------------------------------


@dataclass
class ToyMemory:
    keys: Tensor  # [n, 2] keys the layer sees on ordinary text
    W: Tensor  # [2, 2]
    k_star: Tensor  # [2] the key whose output we want to rewrite
    v_star: Tensor  # [2] the output we want it to have


def toy_memory(seed: int = 0, n: int = 300) -> ToyMemory:
    """Keys share a large common component (like GELU outputs) and vary mostly along one direction."""
    generator = t.Generator().manual_seed(seed)
    mean = t.tensor([2.0, 1.4])
    along, across = t.tensor([0.86, 0.51]), t.tensor([-0.51, 0.86])
    z = t.randn(n, 2, generator=generator)
    keys = mean + 0.9 * z[:, :1] * along + 0.12 * z[:, 1:] * across
    W = t.tensor([[0.8, -0.3], [0.2, 0.9]])
    k_star = mean + 0.5 * along - 0.45 * across
    v_star = k_star @ W + t.tensor([-1.2, 1.0])
    return ToyMemory(keys, W, k_star, v_star)


def plot_toy_memory(toy: ToyMemory, edits: dict[str, Tensor] | None = None):
    """Without edits: the keys and the values they write. With edits: how far each key's output moves under each edit."""
    if edits is None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
        values = toy.keys @ toy.W
        axes[0].scatter(*toy.keys.T, s=8, color="#adb5bd", label="keys on ordinary text")
        axes[0].scatter(*toy.k_star, marker="*", s=250, color="#c1121f", label="$k^*$ (the subject's key)")
        axes[0].set(title="key space: which rows each key selects", xlabel="$k_1$", ylabel="$k_2$")
        axes[1].scatter(*values.T, s=8, color="#adb5bd", label="$kW$ for those keys")
        old = toy.k_star @ toy.W
        axes[1].scatter(*old, marker="*", s=250, color="#c1121f", label="$k^*W$ (old value)")
        axes[1].scatter(*toy.v_star, marker="*", s=250, color="#2a9d8f", label="$v^*$ (new value)")
        axes[1].annotate("", xy=toy.v_star.tolist(), xytext=old.tolist(), arrowprops=dict(arrowstyle="->", lw=1.5))
        axes[1].set(title="value space: what each key writes", xlabel="output 1", ylabel="output 2")
        for ax in axes:
            ax.legend(fontsize=8, loc="upper left")
            ax.set_aspect("equal", adjustable="datalim")
        plt.show()
        return
    fig, axes = plt.subplots(1, len(edits), figsize=(5 * len(edits), 4.2), constrained_layout=True)
    moved = {name: (toy.keys @ delta).norm(dim=-1) for name, delta in edits.items()}
    vmax = max(m.max().item() for m in moved.values())
    for ax, (name, m) in zip(np.atleast_1d(axes), moved.items()):
        sc = ax.scatter(*toy.keys.T, c=m.numpy(), s=10, cmap="magma_r", vmin=0, vmax=vmax)
        ax.scatter(*toy.k_star, marker="*", s=250, color="#2a9d8f", edgecolor="k")
        ax.set(title=f"{name}\nmean movement of other keys: {m.mean():.2f}", xlabel="$k_1$", ylabel="$k_2$")
        ax.set_aspect("equal", adjustable="datalim")
    fig.colorbar(sc, ax=axes, label="how far the key's output moves")
    plt.show()


# ---------------------------------------------------------------------------------------------
# Causal tracing helpers
# ---------------------------------------------------------------------------------------------

POSITION_GROUPS = ["first subject token", "middle subject tokens", "last subject token", "first token after",
                   "further tokens", "last token"]


def position_groups(n_tokens: int, subject_positions: list[int]) -> list[list[int]]:
    """Meng et al.'s six position groups for a prompt of `n_tokens` tokens. Tokens before the subject are left out:
    the noise can't reach them (attention is causal), so restoring them never does anything."""
    first, last = subject_positions[0], subject_positions[-1]
    after = list(range(last + 1, n_tokens - 1))
    return [[first], list(subject_positions[1:-1]), [last], after[:1], after[1:], [n_tokens - 1]]


def plot_trace_heatmap(ax, grid: Tensor, title: str = "", vmax: float | None = None, peak: int | None = None):
    """grid: [n_groups, n_layers] mean indirect effect."""
    im = ax.imshow(grid.numpy(), aspect="auto", cmap="Purples", vmin=0, vmax=vmax)
    ax.set_yticks(range(len(POSITION_GROUPS)), POSITION_GROUPS)
    ax.set_xlabel("layer whose MLP output is restored")
    ax.set_title(title)
    if peak is not None:
        ax.axvline(peak, color="#c1121f", lw=1, ls="--")
    plt.colorbar(im, ax=ax, label="indirect effect on P(true object)")
    return im
