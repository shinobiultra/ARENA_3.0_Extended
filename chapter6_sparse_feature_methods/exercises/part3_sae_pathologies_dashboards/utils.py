"""Plumbing for 6.3: a fast Gemma 2 2B with one place to edit, the released dictionaries, word lists and plots."""

import contextlib
import io
import logging
import math
import re
import string
import warnings
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from matplotlib.patches import FancyBboxPatch

LETTERS = string.ascii_uppercase


@contextlib.contextmanager
def quiet():
    """No progress bars, banners or warnings from the libraries while something loads. Errors still come through."""
    import datasets
    import transformers

    bars = transformers.utils.logging.is_progress_bar_enabled()
    transformers.utils.logging.disable_progress_bar()
    datasets.disable_progress_bars()
    before = logging.root.manager.disable
    logging.disable(logging.WARNING)
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.disable(before)
        datasets.enable_progress_bars()
        if bars:
            transformers.utils.logging.enable_progress_bar()


# ---------------------------------------------------------------------------------------------------------------------
# Gemma 2 2B, and what we ask it
# ---------------------------------------------------------------------------------------------------------------------

GEMMA = ("google/gemma-2-2b", "c5ebcd40d208330abc697524c919956e692655cf")
GEMMA_SCOPE = ("google/gemma-scope-2b-pt-res", "fd571b47c1c64851e9b1989792367b9babb4af63")
LAYER = 3  # we read and edit the residual stream after this layer
N_WORDS = 12_000

# Every prompt is `before + word + after`. The endings of prompt B share everything up to and including the word.
_BEFORE_B = (
    "The word velvet begins with V.\nThe word velvet ends with T.\nThe word velvet has the second letter E.\n"
    "The word velvet written again is velvet.\nThe word cousin has the second letter O.\n"
    "The word cousin written again is cousin.\nThe word cousin ends with N.\nThe word cousin begins with C.\nThe word"
)
PROMPTS = {
    "A": (" tartan has the first letter: T\n mirth has the first letter: M\n", " has the first letter:"),
    "B": (_BEFORE_B, " begins with"),
    "B, last letter": (_BEFORE_B, " ends with"),
    "B, written again": (_BEFORE_B, " written again is"),
}
EXAMPLE_WORDS = ("tartan", "mirth", "velvet", "cousin")  # they appear in the prompts, so we never ask about them


@dataclass
class Answers:
    """What Gemma says at the end of the prompt, one row per word."""

    letter_logits: t.Tensor  # (words, 26): the logits of " A" to " Z"
    top_token: t.Tensor  # (words,): the most likely next token, out of the whole vocabulary


class Gemma:
    """Gemma 2 2B, with one place where you can read or replace the activation: after layer 3, at the word.

    All our prompts share the text before the word, so its keys and values are computed once and reused. That makes this
    class about six times faster than calling the model on every full prompt. The weights are bfloat16; the residual
    stream, the attention scores and the logits stay in float32, so that small edits aren't rounded away.
    """

    def __init__(self, device: str, model=None, tokenizer=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        name, revision = GEMMA
        self.device = device
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(name, revision=revision)
        if model is None:  # use_kernels=False: plain PyTorch operations instead of compiled code from the Hub
            with quiet():
                model = AutoModelForCausalLM.from_pretrained(
                    name, revision=revision, dtype=t.bfloat16, attn_implementation="eager", use_kernels=False
                )
        self.model = model.to(device).eval().requires_grad_(False)
        self.W_U = self.model.get_output_embeddings().weight  # Gemma uses the same matrix to embed and to unembed
        self.letter_ids = t.tensor(self.tokenizer.convert_tokens_to_ids([f"▁{c}" for c in LETTERS]), device=device)
        self._prefixes = {}

    def common_words(self, n: int = N_WORDS) -> tuple[t.Tensor, list[str]]:
        """The n commonest single-token words of 3 or more lowercase letters, commonest first (roughly: by token id)."""
        pieces = self.tokenizer.convert_ids_to_tokens(list(range(self.tokenizer.vocab_size)))
        ids = [i for i, p in enumerate(pieces) if p and re.fullmatch(r"▁[a-z]{3,}", p) and p[1:] not in EXAMPLE_WORDS]
        return t.tensor(ids[:n], device=self.device), [pieces[i][1:] for i in ids[:n]]

    def read(self, word_ids: t.Tensor, prompt: str) -> t.Tensor:
        """The residual stream after layer 3 at the word, shape (words, d_model)."""
        return self._run(word_ids, prompt, stop_after_edit=True)[0].clone()

    def answer(self, word_ids: t.Tensor, prompt: str, replace: t.Tensor | None = None) -> Answers:
        """Gemma's answer for each word. `replace`, if given, takes the place of the residual stream that `read` returns."""
        if replace is not None and not t.isfinite(replace).all():
            raise ValueError("`replace` contains nan or inf. Did you divide by the length of a vector of zeros?")
        _, letter_logits, top_token = self._run(word_ids, prompt, replace)
        return Answers(letter_logits.clone(), top_token.clone())

    @t.inference_mode()
    def _run(self, word_ids, prompt, replace=None, stop_after_edit=False, batch_size=512):
        before, after = self._prefix(prompt)
        n_before = before[0][0].shape[1]
        positions = t.arange(n_before, n_before + 1 + len(after), device=self.device)
        read, letter_logits, top_token = [], [], []
        for start in range(0, len(word_ids), batch_size):
            words = word_ids[start : start + batch_size].to(self.device)
            h = self._embed(t.cat([words[:, None], after.expand(len(words), -1)], dim=1))
            for k in range(LAYER + 1 if stop_after_edit else len(self.model.model.layers)):
                h, _ = self._layer(k, h, positions, before[k])
                if k == LAYER:
                    read.append(h[:, 0].clone())
                    if replace is not None:
                        h[:, 0] = replace[start : start + batch_size].to(h)
            if stop_after_edit:
                continue
            last = self.model.model.norm(h[:, -1])
            cap = self.model.config.final_logit_softcapping  # Gemma 2 squashes its logits smoothly into (-30, 30)
            letter_logits.append(cap * t.tanh(last @ self.W_U[self.letter_ids].float().T / cap))
            best = [(last @ part.float().T).max(dim=1) for part in self.W_U.split(32_000)]  # in slices, to save memory
            part = t.stack([b.values for b in best]).argmax(0)
            top_token.append(t.stack([b.indices for b in best]).gather(0, part[None])[0] + 32_000 * part)
        return tuple(t.cat(chunks) if chunks else None for chunks in (read, letter_logits, top_token))

    def _tokens(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def _embed(self, tokens: t.Tensor) -> t.Tensor:
        return self.W_U[tokens].float() * math.sqrt(self.W_U.shape[1])

    def _prefix(self, prompt: str) -> tuple[list[tuple[t.Tensor, t.Tensor]], t.Tensor]:
        """Keys and values of the text before the word, for every layer, and the tokens after the word."""
        text_before, text_after = PROMPTS[prompt]
        if text_before not in self._prefixes:
            tokens = t.tensor([[self.tokenizer.bos_token_id, *self._tokens(text_before)]], device=self.device)
            h, positions, cache = self._embed(tokens), t.arange(tokens.shape[1], device=self.device), []
            for k in range(len(self.model.model.layers)):
                h, keys_and_values = self._layer(k, h, positions, None)
                cache.append(keys_and_values)
            self._prefixes[text_before] = cache
        return self._prefixes[text_before], t.tensor(self._tokens(text_after), device=self.device)

    def _layer(self, k: int, h: t.Tensor, positions: t.Tensor, before) -> tuple[t.Tensor, tuple[t.Tensor, t.Tensor]]:
        """One layer of Gemma 2. `before` holds the keys and values of the text that all sequences share."""
        layer, config = self.model.model.layers[k], self.model.config
        attn, dtype, (batch, seq, _) = layer.self_attn, self.W_U.dtype, h.shape
        z = layer.input_layernorm(h).to(dtype)
        cos, sin = (part[0] for part in self.model.model.rotary_emb(h[:1], positions[None]))

        def heads(x: t.Tensor, n: int) -> t.Tensor:
            return x.view(batch, seq, n, config.head_dim).transpose(1, 2).float()

        def rotate(x: t.Tensor) -> t.Tensor:
            u, v = x.chunk(2, dim=-1)
            return x * cos + t.cat([-v, u], dim=-1) * sin

        n_q, n_kv = config.num_attention_heads, config.num_key_value_heads
        q = rotate(heads(attn.q_proj(z), n_q))
        keys, values = rotate(heads(attn.k_proj(z), n_kv)), heads(attn.v_proj(z), n_kv)
        scores = q @ keys.repeat_interleave(n_q // n_kv, dim=1).mT
        if before is not None:
            keys_before, values_before = (part.repeat_interleave(n_q // n_kv, dim=0) for part in before)
            scores = t.cat([q @ keys_before.mT, scores], dim=-1)
        scores = scores * config.query_pre_attn_scalar**-0.5
        if config.attn_logit_softcapping is not None:
            scores = config.attn_logit_softcapping * t.tanh(scores / config.attn_logit_softcapping)
        n_before = scores.shape[-1] - seq
        future = t.ones(seq, seq, dtype=t.bool, device=h.device).triu(1)
        scores[..., n_before:].masked_fill_(future, -t.inf)
        pattern = scores.softmax(dim=-1)
        out = pattern[..., n_before:] @ values.repeat_interleave(n_q // n_kv, dim=1)
        if before is not None:
            out = out + pattern[..., :n_before] @ values_before
        out = attn.o_proj(out.transpose(1, 2).reshape(batch, seq, -1).to(dtype))
        h = h + layer.post_attention_layernorm(out.float())
        h = h + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h).to(dtype)).float())
        return h, (keys[0], values[0])


class GemmaScope:
    """One released JumpReLU dictionary for Gemma 2 2B's residual stream after layer 3 (Lieberum et al., 2024)."""

    SPARSITIES = [315, 142, 59, 28, 14]  # the average number of latents that are on, in each released dictionary

    def __init__(self, l0: int, device: str = "cpu"):
        from huggingface_hub import hf_hub_download

        repo, revision = GEMMA_SCOPE
        path = hf_hub_download(repo, f"layer_{LAYER}/width_16k/average_l0_{l0}/params.npz", revision=revision)
        with np.load(path) as params:
            for key in ["W_enc", "b_enc", "W_dec", "b_dec", "threshold"]:
                setattr(self, key, t.tensor(params[key], device=device).float())

    def encode(self, x: t.Tensor) -> t.Tensor:
        """JumpReLU codes, shape (words, latents): a latent is on only if it clears its own threshold."""
        out = t.empty(len(x), len(self.threshold), device=x.device)
        for start in range(0, len(x), 1024):
            pre = x[start : start + 1024] @ self.W_enc + self.b_enc
            out[start : start + 1024] = pre * (pre > self.threshold)
        return out


# ---------------------------------------------------------------------------------------------------------------------
# Bonus: GPT-2 Small, and dictionaries of six widths
# ---------------------------------------------------------------------------------------------------------------------

# sae-lens releases (sae-lens's pretrained directory maps them to Hugging Face repositories).
SPLITTING_RELEASE = "gpt2-small-res-jb-feature-splitting"
SPLITTING_WIDTHS = [768, 1536, 3072, 6144, 12288, 24576]
SPLITTING_HOOK = "blocks.8.hook_resid_pre"
ATTN_RELEASE = "gpt2-small-hook-z-kk"
PILE_10K = ("NeelNanda/pile-10k", "127bfedcd5047750df5ccf3a12979a47bfa0bafa")


def load_gpt2(device: str):
    """GPT-2 Small, frozen."""
    from sae_lens import HookedSAETransformer

    with quiet():
        return HookedSAETransformer.from_pretrained("gpt2", device=device).eval().requires_grad_(False)


def load_sae(release: str, sae_id: str, device: str):
    """A released SAE from sae-lens, frozen."""
    from sae_lens import SAE

    with quiet():
        sae = SAE.from_pretrained(release, sae_id, device=device)
    if isinstance(sae, tuple):
        sae = sae[0]
    return sae.eval().requires_grad_(False)


def gpt2_words(tokenizer) -> tuple[t.Tensor, list[str]]:
    """Every GPT-2 token that is a space followed by three or more lowercase letters, commonest first."""
    pieces = [tokenizer.decode([i]) for i in range(tokenizer.vocab_size)]
    ids = [i for i, piece in enumerate(pieces) if re.fullmatch(r" [a-z]{3,}", piece)]
    return t.tensor(ids), [pieces[i][1:] for i in ids]


@t.inference_mode()
def gpt2_activations(model, token_ids: t.Tensor, batch_size: int = 2048) -> t.Tensor:
    """GPT-2's residual stream before layer 8 at each word, in the two-token input [BOS, word]."""
    out = []
    for start in range(0, len(token_ids), batch_size):
        chunk = token_ids[start : start + batch_size]
        tokens = t.stack([t.full_like(chunk, model.tokenizer.bos_token_id), chunk], dim=1).to(model.cfg.device)
        _, cache = model.run_with_cache(tokens, names_filter=SPLITTING_HOOK, stop_at_layer=9)
        out.append(cache[SPLITTING_HOOK][:, 1].float())
    return t.cat(out)


@t.inference_mode()
def fires_on(sae, acts: t.Tensor, batch_size: int = 4096) -> t.Tensor:
    """Which latents of a sae-lens SAE are on for each activation: a boolean tensor of shape (words, latents)."""
    return t.cat([sae.encode(acts[i : i + batch_size]) > 0 for i in range(0, len(acts), batch_size)])


def induction_tokens(model, n_sequences: int = 64, half_length: int = 40, seed: int = 0) -> t.Tensor:
    """[BOS, r_1..r_n, r_1..r_n]: random tokens repeated once, so the second half can be predicted by induction."""
    generator = t.Generator().manual_seed(seed)
    half = t.randint(1000, 20000, (n_sequences, half_length), generator=generator)
    bos = t.full((n_sequences, 1), model.tokenizer.bos_token_id)
    return t.cat([bos, half, half], dim=1)


def pile_tokens(model, n_sequences: int = 128, length: int = 128) -> t.Tensor:
    """The first `n_sequences` texts of pile-10k (pinned), tokenized with BOS and cut to `length` tokens."""
    from datasets import load_dataset

    with quiet():
        dataset = load_dataset(PILE_10K[0], split="train", revision=PILE_10K[1])
    return model.to_tokens(dataset["text"][:n_sequences], truncate=True)[:, :length]


@t.inference_mode()
def hook_z(model, tokens: t.Tensor, layer: int, batch_size: int = 64) -> t.Tensor:
    """Per-head attention outputs before W_O, shape (batch, seq, n_heads, d_head)."""
    name = f"blocks.{layer}.attn.hook_z"
    out = []
    for start in range(0, len(tokens), batch_size):
        chunk = tokens[start : start + batch_size].to(model.cfg.device)
        _, cache = model.run_with_cache(chunk, names_filter=name, stop_at_layer=layer + 1)
        out.append(cache[name])
    return t.cat(out)


@t.inference_mode()
def encode_hook_z(sae, z: t.Tensor) -> t.Tensor:
    """The attention-output SAE's activations for z of shape (..., n_heads, d_head)."""
    return t.relu((z.flatten(-2) - sae.b_dec) @ sae.W_enc + sae.b_enc)


def render_with_sae_vis(sae, model, tokens: t.Tensor, latent: int, filename: str) -> str:
    """Render sae-vis's dashboard for one latent to an HTML file and return its path."""
    from sae_vis import SaeVisConfig, SaeVisData

    with quiet():
        data = SaeVisData.create(sae=sae, model=model, tokens=tokens, cfg=SaeVisConfig(features=[latent]), verbose=False)
        data.save_feature_centric_vis(filename=filename, verbose=False)
    return filename


def count_in_text(gemma: Gemma, word_ids: t.Tensor, n_texts: int = 1000) -> t.Tensor:
    """How often each word occurs in the first `n_texts` texts of pile-10k (the first 20,000 characters of each)."""
    from datasets import load_dataset

    with quiet():
        dataset = load_dataset(PILE_10K[0], split="train", revision=PILE_10K[1])
    counts = t.zeros(gemma.W_U.shape[0], dtype=t.long)
    for start in range(0, n_texts, 100):
        texts = [text[:20_000] for text in dataset["text"][start : min(start + 100, n_texts)]]
        tokens = t.tensor([i for ids in gemma.tokenizer(texts, add_special_tokens=False).input_ids for i in ids])
        counts += t.bincount(tokens, minlength=len(counts))
    return counts.to(word_ids.device)[word_ids].float()


def nearest_word(vectors: t.Tensor, places: dict[str, tuple[float, float]]) -> list[str]:
    """A model that only looks words up: for each vector, the word whose place is nearest."""
    distances = t.cdist(vectors.float(), t.tensor(list(places.values()), dtype=t.float32))
    return [list(places)[i] for i in distances.argmin(dim=1).tolist()]


def equally_common(rows: t.Tensor, candidates: t.Tensor) -> t.Tensor:
    """For each word in `rows`, the candidate nearest to it in the word list (commonest first). No candidate is used twice."""
    free, chosen = candidates.tolist(), []
    for row in rows.tolist():
        chosen.append(min(free, key=lambda j: abs(j - row)))
        free.remove(chosen[-1])
    return t.tensor(chosen, device=rows.device)


def draw_new_letters(letter_logits: t.Tensor, letter: int, studied: list[int], generator: t.Generator) -> tuple[t.Tensor, float]:
    """For each word a random studied letter, but neither its own nor its second choice. And how often a guess would hit it."""
    others = letter_logits.clone()
    others[:, letter] = -t.inf
    options = [[k for k in studied if k not in (letter, second)] for second in others.argmax(1).tolist()]
    new = [o[int(t.randint(len(o), (1,), generator=generator))] for o in options]
    return t.tensor(new, device=letter_logits.device), float(np.mean([1 / len(o) for o in options]))


# ---------------------------------------------------------------------------------------------------------------------
# Numbers and plots
# ---------------------------------------------------------------------------------------------------------------------

BLUE, ORANGE, GRAY, DARK = "#2a6f97", "#d1780a", "#9aa5b1", "#22303c"


def interval_over_letters(values, n_draws: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Mean over letters with a 95% bootstrap interval: letters are drawn with replacement."""
    values = np.asarray(values, dtype=float)
    draws = np.random.default_rng(seed).choice(values, (n_draws, len(values))).mean(1)
    return float(values.mean()), *(float(q) for q in np.percentile(draws, [2.5, 97.5]))


def plot_word_wall(words: list[str], on: list[bool], title: str, columns: int = 10) -> None:
    """One box per word, in reading order: filled where the latent is on, empty where it's silent."""
    rows = math.ceil(len(words) / columns)
    fig, ax = plt.subplots(figsize=(1.32 * columns, 0.36 * rows + 0.9), constrained_layout=True)
    for i, (word, is_on) in enumerate(zip(words, on)):
        column, row = i % columns, i // columns
        box = dict(boxstyle="round,pad=0,rounding_size=0.08", linewidth=1.2)
        color = dict(facecolor=BLUE, edgecolor=BLUE) if is_on else dict(facecolor="white", edgecolor=ORANGE)
        ax.add_patch(FancyBboxPatch((column + 0.05, row + 0.12), 0.9, 0.76, **box, **color))
        ax.text(column + 0.5, row + 0.5, word, ha="center", va="center", fontsize=9, color="white" if is_on else DARK)
    ax.set(xlim=(0, columns), ylim=(rows, 0), title=title)
    ax.axis("off")
    plt.show()


def plot_who_writes(bars: list[tuple[str, float, float, float]], by_letter: dict[str, tuple[float, float]]) -> None:
    """Left: how far words reach along the S direction, and who takes them there. Right: the most active other latent, in every letter."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.2, 4.6), width_ratios=[1.45, 1], constrained_layout=True)
    names = ["the S latent", "the word's most active other latent", "everything else"]
    for row, (_, *parts) in enumerate(bars):
        start = 0.0
        for value, name, color in zip(parts, names, [BLUE, ORANGE, "#c9d0d8"]):
            left.barh(row, value, left=start, height=0.55, color=color, edgecolor="white", lw=1.5, label=name if row == 0 else None)
            if value > 1.2 and color != "#c9d0d8":
                left.text(start + value / 2, row, f"{value:.1f}", ha="center", va="center", color="white", weight="bold")
            start += value
    left.set_yticks(range(len(bars)), [name for name, *_ in bars])
    left.invert_yaxis()
    left.set(xlabel="how far the word's activation reaches along the S direction", title="Who writes the S?")
    on, silent = np.array(list(by_letter.values())).T
    rows = np.arange(len(by_letter))
    right.hlines(rows, on, silent, color=GRAY, lw=2, zorder=1)
    right.scatter(on, rows, s=60, color="white", edgecolor=ORANGE, lw=2, label="letter's latent on")
    right.scatter(silent, rows, s=60, color=ORANGE, edgecolor=ORANGE, lw=2, label="letter's latent silent")
    right.set_yticks(rows, list(by_letter))
    right.invert_yaxis()
    right.set(xlim=(0, None), xlabel="written by the most active other latent", title=f"All {len(by_letter)} letters")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=3, fontsize=9)
    plt.show()


def plot_one_at_a_time(activation: t.Tensor, drops: t.Tensor, latents: t.Tensor, title: str) -> None:
    """Each latent that's on for one word: how active it is, and what deleting it costs."""
    activation, drops = activation.cpu(), drops.cpu()
    fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
    best = int(drops.argmax())
    rest = t.arange(len(drops)) != best
    ax.axhline(0, color="black", lw=0.8)
    ax.scatter(activation[rest], drops[rest], color=GRAY, s=28, label="one latent")
    ax.scatter(activation[best], drops[best], color=ORANGE, s=70, zorder=3)
    ax.annotate(
        f"latent {int(latents[best])}",
        (activation[best], drops[best]),
        xytext=(-10, 0),
        textcoords="offset points",
        ha="right",
        va="center",
    )
    ax.set(xlabel="activation of the latent", ylabel="letter margin lost\nwhen it's deleted", title=title)
    ax.legend(frameon=False, loc="upper left")
    plt.show()


def _draw_word(ax, word: str, lengths: tuple[float, float], logits: dict[str, t.Tensor]) -> None:
    """Three rows: what is left of the contribution after each cut, and the letter that Gemma then says."""
    piece, rest = lengths
    own = word[0].upper()
    kept = {"nothing": (True, True), "only the letter piece": (False, True), "only the rest": (True, False)}
    width = piece + rest
    for row, (name, (has_piece, has_rest)) in enumerate(kept.items()):
        for start, length, color, there in [(0, piece, ORANGE, has_piece), (piece, rest, BLUE, has_rest)]:
            style = dict(facecolor=color, edgecolor=color) if there else dict(facecolor="white", edgecolor=color, ls=":")
            ax.barh(row, length, left=start, height=0.42, linewidth=1.5, **style)
        probs = logits[name].softmax(-1)
        first, second = probs.topk(2).indices.tolist()
        ax.text(0, row - 0.36, f"delete {name}", fontsize=10, color=DARK)
        ax.text(1.17 * width, row, LETTERS[first], fontsize=34, ha="center", va="center", weight="bold",
                color=DARK if LETTERS[first] == own else ORANGE)  # fmt: skip
        ax.text(1.3 * width, row, f"{LETTERS[first]} {probs[first]:.0%}\n{LETTERS[second]} {probs[second]:.0%}",
                fontsize=9, va="center", color=DARK)  # fmt: skip
    ax.text(piece / 2, -0.02, f"{piece:.0f}", ha="center", va="center", color="white", fontsize=9)
    ax.text(piece + rest / 2, -0.02, f"{rest:.0f}", ha="center", va="center", color="white", fontsize=9)
    ax.text(piece / 2, 2.42, "letter\npiece", ha="center", va="center", color=ORANGE, fontsize=9)
    ax.text(piece + rest / 2, 2.42, "the rest", ha="center", va="center", color=BLUE, fontsize=9)
    ax.set(xlim=(0, 1.5 * width), ylim=(2.65, -0.6), title=f"What a latent writes for `{word}`, and what Gemma answers")
    ax.axis("off")


def plot_word_cut(word: str, lengths: tuple[float, float], logits: dict[str, t.Tensor]) -> None:
    """One word's contribution, cut in two, with Gemma's answer after each cut."""
    fig, ax = plt.subplots(figsize=(7.5, 4), constrained_layout=True)
    _draw_word(ax, word, lengths, {k: v.cpu() for k, v in logits.items()})
    plt.show()


def plot_cut_in_two(word: str, lengths: tuple[float, float], logits: dict[str, t.Tensor], wrong: dict[str, dict]) -> None:
    """The word of `plot_word_cut`, next to the share of wrong first letters for every letter and every deletion."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(14.5, 4.6), constrained_layout=True, width_ratios=[1, 1.05])
    _draw_word(left, word, lengths, {k: v.cpu() for k, v in logits.items()})
    colors = {"only the letter piece": ORANGE, "only the rest": BLUE}
    for row, (name, by_letter) in enumerate(wrong.items()):
        color = colors.get(name, GRAY)
        mean, low, high = interval_over_letters(list(by_letter.values()))
        right.scatter(list(by_letter.values()), [row] * len(by_letter), color=color, alpha=0.45, s=22, lw=0)
        right.plot([low, high], [row, row], color=color, lw=5, alpha=0.45, solid_capstyle="butt")
        right.scatter(mean, row, color=color, s=110, marker="D", zorder=3)
        right.text(1.02, row, f"{mean:.0%}", transform=right.get_yaxis_transform(), va="center", color=color, weight="bold")
    right.set_yticks(range(len(wrong)), list(wrong))
    right.invert_yaxis()
    right.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    n_letters = len(next(iter(wrong.values())))
    right.set(xlim=(-0.02, 1.08 * max(max(by_letter.values()) for by_letter in wrong.values())), xlabel="words with a wrong first letter", title=f"{n_letters} letters (dots) and their mean (diamond)")
    right.grid(axis="x", alpha=0.3)
    plt.show()


def plot_every_direction(table: t.Tensor, letters: list[str]) -> None:
    """The share of wrong first letters for the words of each letter (rows) after a push along each letter's direction (columns)."""
    fig, ax = plt.subplots(figsize=(7.4, 6.2), constrained_layout=True)
    ax.imshow(table, cmap="Oranges", vmin=0, vmax=0.6)
    for i, row in enumerate(table.tolist()):
        for k, value in enumerate(row):
            ax.text(k, i, f"{100 * value:.0f}", ha="center", va="center", fontsize=9, color="white" if value > 0.4 else DARK, fontweight="bold" if i == k else "normal")
    ax.set_xticks(range(len(letters)), letters)
    ax.set_yticks(range(len(letters)), letters)
    ax.set(xlabel="letter whose direction we remove", ylabel="first letter of the words", title="Wrong first letters, in %")
    plt.show()


def plot_two_questions(forged: list[tuple[str, str, str]], shares: dict[str, tuple[float, float]], n_words: int) -> None:
    """Two questions about the same vector: one word with its answers, and the share of all words that keep each answer."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(14.5, 5.2), constrained_layout=True, width_ratios=[1, 1.15])
    left.text(0.62, -0.85, "begins with", ha="center", fontsize=10, color=DARK)
    left.text(0.86, -0.85, "written again is", ha="center", fontsize=10, color=DARK)
    first, word = forged[0][1:]
    for row, (name, begins, again) in enumerate(forged):
        left.text(0, row, name, va="center", fontsize=11, color=DARK)
        left.text(0.62, row, begins, ha="center", va="center", fontsize=22, weight="bold", color=DARK if begins == first else ORANGE)
        left.text(0.86, row, again, ha="center", va="center", fontsize=15, color=BLUE if again == word else ORANGE)
        left.axhline(row + 0.5, color=GRAY, lw=0.5, alpha=0.6)
    left.set(xlim=(0, 1), ylim=(len(forged) - 0.4, -1.2), title=f"One vector, two questions: `{word}`")
    left.axis("off")
    for row, (name, (letter_kept, word_kept)) in enumerate(shares.items()):
        for offset, share, color in [(-0.19, letter_kept, ORANGE), (0.19, word_kept, BLUE)]:
            right.barh(row + offset, share, height=0.34, color=color)
            right.text(share + 0.01, row + offset, f"{share:.0%}", va="center", fontsize=10, color=color)
        if letter_kept + word_kept < 0.1:
            right.text(0.1, row, "both answers switch to the other word", va="center", fontsize=10, color=DARK, style="italic")
    right.set_yticks(range(len(shares)), list(shares), fontsize=11)
    right.invert_yaxis()
    right.spines[["top", "right"]].set_visible(False)
    right.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    right.set(xlim=(0, 1.1), title=f"{n_words} words that Gemma gets right, letter piece at least 2")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in (ORANGE, BLUE)]
    fig.legend(handles, ["still begins with its own letter", "still written again correctly"], loc="outside lower right", ncols=2, frameon=False)
    plt.show()


def plot_breaks(length: t.Tensor, lead: t.Tensor, broke: t.Tensor, words: list[str], label: list[str]) -> None:
    """Every word by the length of its letter piece and the lead of the right letter, coloured by what the cut did."""
    length, lead, broke = length.cpu(), lead.cpu(), broke.cpu()
    fig, ax = plt.subplots(figsize=(8.5, 5.4), constrained_layout=True)
    ax.scatter(length[~broke], lead[~broke], s=26, color=BLUE, alpha=0.6, lw=0, label="still right without the letter piece")
    ax.scatter(length[broke], lead[broke], s=26, color=ORANGE, alpha=0.85, lw=0, label="wrong without the letter piece")
    for word in set(label) & set(words):
        i = words.index(word)
        ax.annotate(word, (length[i], lead[i]), xytext=(5, 4), textcoords="offset points", fontsize=9)
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="length of the letter piece", ylabel="lead of the right letter over the runner-up (logits),\nbefore anything is deleted")
    ax.set_title("Both axes are known before the cut")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="outside lower center", ncols=2)
    plt.show()


def plot_coverage(panels: dict[str, dict[str, t.Tensor]], controls: dict[str, t.Tensor]) -> None:
    """Coverage from the commonest to the rarest words: one panel per family of dictionaries, one line per dictionary."""
    fig, axes = plt.subplots(1, len(panels), figsize=(6.6 * len(panels) + 1, 4.4), sharey=True, constrained_layout=True, squeeze=False)
    axes = axes[0]
    for ax, (title, lines) in zip(axes, panels.items()):
        shades = plt.colormaps["viridis"](np.linspace(0.05, 0.88, len(lines)))
        for (name, coverage), color in zip(lines.items(), shades):
            ax.plot(range(coverage.shape[1]), coverage.mean(0).cpu(), "o-", color=color, label=name)
        ax.plot(range(coverage.shape[1]), controls[title].cpu(), "--", color=GRAY, label="another letter's latents")
        ticks = ["commonest\nfifth", *[""] * (coverage.shape[1] - 2), "rarest\nfifth"]
        ax.set_xticks(range(coverage.shape[1]), ticks)
        ax.set(title=title, ylim=(0, 1.02))
        ax.grid(axis="y", alpha=0.3)
        ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1, 0.5))
    axes[0].set_ylabel("words with a letter latent on\n(mean over letters)")
    plt.show()


def plot_min_gain(sweep: dict[float, dict[str, dict[str, dict]]]) -> None:
    """Coverage of the commonest and the rarest fifth in every dictionary, for each threshold of the search."""
    families = next(iter(sweep.values()))
    fig, axes = plt.subplots(1, len(families), figsize=(6.2 * len(families) + 2, 4.2), sharey=True, constrained_layout=True, squeeze=False)
    axes = axes[0]
    for ax, title in zip(axes, families):
        names = [name.split()[0] for name in families[title]]
        for (gain, results), style in zip(sweep.items(), ["-", "--", ":"]):
            fifths = t.stack([result["own"].mean(0).cpu() for result in results[title].values()])
            for column, label, color in [(-1, "rarest", BLUE), (0, "commonest", ORANGE)]:
                ax.plot(fifths[:, column], style, marker="o", ms=5, color=color, label=f"{label} fifth, min_gain {gain}")
        ax.set_xticks(range(len(names)), names)
        ax.set(title=title, ylim=(0, 1.02), xlabel="latents on per word" if title.startswith("Gemma") else "width of the dictionary")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("words with a letter latent on\n(mean over letters)")
    axes[-1].legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1, 0.5))
    plt.show()


def plot_quiz_runs(runs: dict, edges: dict, lesson: dict, xlabels: dict, keys: dict) -> None:
    """One panel per question: the quiz's run in orange, the lesson's run it changes in grey, thin lines at the interval edges."""
    fig, axes = plt.subplots(1, len(runs), figsize=(3.4 * len(runs), 2.9), constrained_layout=True)
    for ax, (name, value) in zip(axes, runs.items()):
        label, before = lesson[name]
        ax.set_title(f"{name}: {keys[name]}", fontsize=12, color=DARK)
        ax.spines[["top", "right"]].set_visible(False)
        if isinstance(value, dict):
            bars = [(label, before, GRAY)] + [(run, v, ORANGE) for run, v in value.items()]
            for i, (text, v, color) in enumerate(bars):
                ax.bar(i, v, color=color, width=0.7)
                ax.text(i, v + 0.01, f"{v:.0%}", ha="center", fontsize=9, color=DARK)
            ax.set_xticks(range(len(bars)), [text for text, _, _ in bars])
            ax.set(ylabel=xlabels[name], ylim=(0, max(v for _, v, _ in bars) * 1.2))
            continue
        for edge in edges[name]:
            ax.axvline(edge, color=GRAY, lw=0.8)
        bounds = [0, *edges[name], 1]
        for low, high, choice in zip(bounds, bounds[1:], "abcde"):
            if high - low < 0.05:  # too narrow for a letter
                continue
            ax.text((low + high) / 2, 0.92, choice, ha="center", va="center", color=GRAY, fontsize=11)
        ax.plot([value], [0.62], "o", color=ORANGE, ms=11)
        ax.text(value, 0.72, f"{value:.2f}", ha="center", fontsize=10, color=DARK)
        ax.plot([before], [0.28], "D", color=GRAY, ms=8)
        side = "right" if before > 0.6 else "left" if before < 0.4 else "center"
        ax.text(before, 0.1, f"lesson: {label}", ha=side, fontsize=9, color=DARK)
        ax.set(xlim=(-0.02, 1.02), ylim=(0, 1), yticks=[], xlabel=xlabels[name])
    plt.show()


# ---------------------------------------------------------------------------------------------------------------------
# Bonus: a linear probe for the first letter
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class LetterProbe:
    """A 26-way logistic regression on activations."""

    weight: t.Tensor  # (26, d_model)
    bias: t.Tensor  # (26,)


def train_letter_probe(x: t.Tensor, letter: t.Tensor, steps: int = 400, l2: float = 1e-3) -> LetterProbe:
    """Fit the probe with Adam. The activations are centred and scaled by one number, so directions keep their meaning."""
    mean, scale = x.mean(0), x.std()
    z = (x - mean) / scale
    weight = t.zeros(26, x.shape[1], device=x.device, requires_grad=True)
    bias = t.zeros(26, device=x.device, requires_grad=True)
    optimizer = t.optim.Adam([weight, bias], lr=1e-2)
    for _ in range(steps):
        loss = t.nn.functional.cross_entropy(z @ weight.T + bias, letter) + l2 * weight.pow(2).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    weight = weight.detach() / scale
    return LetterProbe(weight, bias.detach() - weight @ mean)


def apply_probe(probe: LetterProbe, x: t.Tensor) -> t.Tensor:
    """The probe's logits, shape (words, 26)."""
    return x @ probe.weight.T + probe.bias
