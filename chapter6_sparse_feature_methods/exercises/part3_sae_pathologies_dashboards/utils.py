"""Plumbing for 6.3: a fast Gemma 2 2B with one place to edit, the released dictionaries, word lists and plots."""

import math
import re
import string
import textwrap
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from matplotlib.patches import FancyBboxPatch

LETTERS = string.ascii_uppercase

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
# GPT-2 Small: dictionaries of six widths, and the attention-output dictionary of the Bonus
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

    return HookedSAETransformer.from_pretrained("gpt2", device=device).eval().requires_grad_(False)


def load_sae(release: str, sae_id: str, device: str):
    """A released SAE from sae-lens, frozen."""
    from sae_lens import SAE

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
