"""Open GPT-2, SmolLM2 and Qwen2.5 block by block, all in the same way.

`gpt2_core` knows GPT-2 only. This module asks whether a finding holds in another model. The three
models share no training run. SmolLM2 and Qwen2.5 also differ in design: they have no table of
positions (each attention head rotates its queries and keys instead), they normalize without
subtracting the mean, and their MLPs have gates.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Any

import torch
from torch import Tensor

# Name -> repository and revision.
MODELS = {
    "GPT-2": ("gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
    "SmolLM2": (
        "HuggingFaceTB/SmolLM2-135M",
        "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    ),
    "Qwen2.5": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
}
FILES = (
    "config.json generation_config.json merges.txt model.safetensors special_tokens_map.json "
    "tokenizer.json tokenizer_config.json vocab.json"
)
START = "<|endoftext|>"  # all three models have this token, and we put it before every text


@dataclass(frozen=True)
class Decoder:
    """One model. `states[:, k]` is the residual stream after k blocks, as in `gpt2_core`."""

    name: str
    tokenizer: Any
    model: Any

    @cached_property
    def _parts(self) -> tuple:
        """The embedding, the blocks, the final normalization and the unembedding."""
        if self.name == "GPT-2":
            body = self.model.transformer
            return body.wte, body.h, body.ln_f, self.model.lm_head
        body = self.model.model
        return body.embed_tokens, body.layers, body.norm, self.model.lm_head

    @property
    def blocks(self) -> torch.nn.ModuleList:
        return self._parts[1]

    @property
    def layers(self) -> int:
        return len(self.blocks)

    @property
    def width(self) -> int:
        return self.model.config.hidden_size

    @property
    def heads(self) -> int:
        return self.model.config.num_attention_heads

    # Tokens

    def ids(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def is_single(self, word: str) -> bool:
        """Is this word one token in this model? Include the leading space."""
        return len(self.ids(word)) == 1

    def token(self, word: str) -> int:
        (single,) = self.ids(word)
        return single

    def encode(self, texts: Sequence[str]) -> Tensor:
        """Token ids after a start token. All texts must have the same length."""
        start = self.tokenizer.convert_tokens_to_ids(START)
        rows = [[start, *self.ids(text)] for text in texts]
        lengths = sorted({len(row) for row in rows})
        if len(lengths) != 1:
            raise ValueError(f"The texts have {lengths} tokens. Pass texts of one length.")
        return torch.tensor(rows)

    def words(self, tokens: Tensor) -> list[str]:
        return [self.tokenizer.decode([token]) for token in tokens.tolist()]

    # Running the model

    def embed(self, tokens: Tensor) -> Tensor:
        state = self._parts[0](tokens)
        if self.name == "GPT-2":
            state = state + self.model.transformer.wpe(torch.arange(tokens.shape[1]))
        return state

    def run_block(self, index: int, resid: Tensor, may_read: Tensor | None = None) -> Tensor:
        """Run one block on `[text, position, width]`. By default, no word reads a later one.

        `may_read` is True where row i may read column j: `[position, position]` or
        `[text, head, position, position]`, where text and head may be 1.
        """
        length = resid.shape[1]
        if may_read is None:
            may_read = torch.ones(length, length, dtype=torch.bool).tril()
        mask = torch.zeros(may_read.shape).masked_fill(~may_read, torch.finfo(torch.float32).min)
        heads = mask.shape[1] if mask.ndim == 4 else 1
        mask = mask.expand(len(resid), heads, length, length)
        extra = {}
        if self.name != "GPT-2":
            places = torch.arange(length)[None]
            extra["position_embeddings"] = self.model.model.rotary_emb(resid, position_ids=places)
        output = self.blocks[index](resid, attention_mask=mask, **extra)
        return output[0] if isinstance(output, tuple) else output

    def run_from(self, block: int, resid: Tensor) -> Tensor:
        """Run all blocks from `block` on. Returns the last state, `[text, position, width]`."""
        for index in range(block, self.layers):
            resid = self.run_block(index, resid)
        return resid

    def states(self, tokens: Tensor) -> Tensor:
        """The residual stream as `[text, blocks run, position, width]`, blocks run from 0 on."""
        kept = [self.embed(tokens)]
        for index in range(self.layers):
            kept.append(self.run_block(index, kept[-1]))
        return torch.stack(kept, dim=1)

    def lens(self, resid: Tensor) -> Tensor:
        """Read a state as if it were the last one. Returns one score per vocabulary token."""
        return self._parts[3](self._parts[2](resid))

    def at_depth(self, share: float) -> int:
        """The number of blocks at this share of the depth: 0.5 is 6 of 12, 15 of 30, 12 of 24."""
        return round(share * self.layers)


@lru_cache(maxsize=2)
def load(name: str) -> Decoder:
    """Load a pinned checkpoint from the local cache, in 32 bit, without touching the network."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repository, revision = MODELS[name]
    where = {"revision": revision, "local_files_only": True}
    try:
        tokenizer = AutoTokenizer.from_pretrained(repository, **where)
        model = AutoModelForCausalLM.from_pretrained(
            repository, dtype=torch.float32, attn_implementation="eager", **where
        )
    except OSError as error:
        files = FILES if name == "SmolLM2" else FILES.replace("special_tokens_map.json ", "")
        raise FileNotFoundError(
            f"{name} isn't in your Hugging Face cache yet. Download it once:\n\n"
            f"hf download {repository} {files} --revision {revision}"
        ) from error
    return Decoder(name, tokenizer, model.eval().requires_grad_(False))
