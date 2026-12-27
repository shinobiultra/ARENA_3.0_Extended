"""Released sparse autoencoders for GPT-2 Small's state after 8 blocks.

Joseph Bloom trained them on web text with one recipe. The family holds the widths 768 to 24,576.
`"other run"` has 24,576 features too, but comes from an earlier training run that differs in one
setting: it did without "ghost gradients", a trick that revives features which stopped firing.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import torch
from torch import Tensor

from . import gpt2_core as core

BLOCKS = 8
WIDTHS = (768, 1536, 3072, 6144, 12288, 24576)
FAMILY = (
    "jbloom/GPT2-Small-Feature-Splitting-Experiment-Layer-8",
    "174d298f1633aab71e440685c3292ce8108a5a73",
)
OTHER_RUN = "jbloom/GPT2-Small-SAEs-Reformatted", "57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9"


class Dictionary(NamedTuple):
    """`read` and `write` hold one direction per feature, [feature, 768]. `write` has length 1 (within 0.3%)."""

    read: Tensor
    threshold: Tensor  # [feature], added before the ReLU
    write: Tensor
    center: Tensor  # [768], subtracted before reading and added back after writing

    def encode(self, states: Tensor) -> Tensor:
        """How strongly each feature fires: [..., 768] to [..., feature]."""
        return torch.relu((states - self.center) @ self.read.T + self.threshold)

    def decode(self, codes: Tensor) -> Tensor:
        return codes @ self.write + self.center


@lru_cache(maxsize=2)
def dictionary(width: int | str = 24576) -> Dictionary:
    """Load one dictionary from the local cache, without touching the network."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    (repo, revision), folder = FAMILY, f"blocks.8.hook_resid_pre_{width}"
    if width == "other run":
        (repo, revision), folder = OTHER_RUN, "blocks.8.hook_resid_pre"
    path = hf_hub_download(
        repo, f"{folder}/sae_weights.safetensors", revision=revision, local_files_only=True
    )
    weights = load_file(path)
    return Dictionary(
        weights["W_enc"].T.contiguous(), weights["b_enc"], weights["W_dec"], weights["b_dec"]
    )


def centered(states: Tensor) -> Tensor:
    """Remove each state's mean over its 768 coordinates, as the dictionaries expect.

    Every reader of the state starts with a normalization that removes this mean anyway, so
    GPT-2 predicts the same with and without it.
    """
    return states - states.mean(-1, keepdim=True)


def states_before_dictionary(tokens: Tensor) -> Tensor:
    """The centered states after 8 blocks, as [text, position, 768]."""
    resid = core.embed(tokens)
    for index in range(BLOCKS):
        resid, _ = core.run_block(index, resid)
    return centered(resid)


def finish(states: Tensor) -> Tensor:
    """Send states after 8 blocks through the other four. Returns [text, position, vocabulary]."""
    for index in range(BLOCKS, core.LAYERS):
        states, _ = core.run_block(index, states)
    return core.lens(states)
