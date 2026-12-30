"""Real text for this block: pieces of ARENA's own pages, and which features fire on them.

`course_pages.npz` holds the pieces, so that a later edit of a page can't change a result. To cut
new ones, run this file. After that, run every experiment of this block again.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries

PAGES = ("0.0", "0.1", "0.2", "0.3", "0.4", "0.5.1", "0.5.2")
COUNT, LENGTH = 384, 127
FILE = core.HERE / "course_pages.npz"
OPEN, CLOSE = (
    "\N{SINGLE LEFT-POINTING ANGLE QUOTATION MARK}",
    "\N{SINGLE RIGHT-POINTING ANGLE QUOTATION MARK}",
)


def cut(count: int = COUNT) -> Tensor:
    """Random pieces of the pages as they are now, as [piece, 127]. The pieces don't overlap."""
    tokenizer, _ = core.load()
    folder = core.HERE.parents[2] / "chapter0_fundamentals" / "instructions" / "pages"
    pieces = []
    for number in PAGES:
        (page,) = folder.glob(f"*_[[]{number}[]]_*.md")
        tokens = torch.tensor(tokenizer(page.read_text(encoding="utf-8"), verbose=False).input_ids)
        pieces.append(tokens[: len(tokens) // LENGTH * LENGTH].view(-1, LENGTH))
    every = torch.cat(pieces)
    return every[torch.randperm(len(every), generator=torch.Generator().manual_seed(0))[:count]]


@lru_cache(maxsize=4)
def windows(count: int = COUNT) -> Tensor:
    """The saved pieces of the pages, as [piece, 128]. Each starts with a beginning-of-text token.

    A smaller count returns the first rows of a larger one.
    """
    with np.load(FILE) as kept:
        pieces = torch.from_numpy(kept["pieces"].astype(np.int64))
    if count > len(pieces):
        raise ValueError(f"We saved {len(pieces)} pieces, not {count}.")
    tokenizer, _ = core.load()
    return torch.cat([torch.full((count, 1), tokenizer.bos_token_id), pieces[:count]], dim=1)


def words(count: int = COUNT) -> Tensor:
    """The token ids of all pieces in one row, without the beginning-of-text tokens."""
    return windows(count)[:, 1:].flatten()


@lru_cache(maxsize=1)
def states(count: int = COUNT) -> Tensor:
    """GPT-2's centered state after 8 blocks for each of `words(count)`, as [word, 768]."""
    parts = [dictionaries.states_before_dictionary(part) for part in windows(count).split(32)]
    return torch.cat([part[:, 1:].flatten(0, 1) for part in parts])


class Firings(NamedTuple):
    """Every time a feature fires: on which word, which feature, how strongly."""

    word: Tensor
    feature: Tensor
    strength: Tensor

    def counts(self, width: int) -> Tensor:
        """The number of words each feature fires on."""
        return torch.bincount(self.feature, minlength=width)

    def table(self, features: Tensor, words: int) -> Tensor:
        """The strengths of a few features as [word, feature], with zeros where they're silent."""
        column = torch.full((int(max(features.max(), self.feature.max())) + 1,), -1)
        column[features] = torch.arange(len(features))
        place = column[self.feature]
        kept = place >= 0
        table = torch.zeros(words, len(features))
        table[self.word[kept], place[kept]] = self.strength[kept]
        return table


def firings(states: Tensor, width: int | str) -> Firings:
    """Which features of a dictionary fire on `[word, 768]` states."""
    dictionary, found = dictionaries.dictionary(width), []
    for start in range(0, len(states), 2048):
        codes = dictionary.encode(states[start : start + 2048])
        word, feature = codes.nonzero(as_tuple=True)
        found.append((word + start, feature, codes[word, feature]))
    return Firings(*(torch.cat(part) for part in zip(*found, strict=True)))


def rank(group: Tensor, strength: Tensor) -> Tensor:
    """The place of each entry within its group, 0 for the strongest."""
    order = strength.argsort(descending=True, stable=True)
    order = order[group[order].argsort(stable=True)]
    grouped = group[order].contiguous()
    place = torch.empty_like(order)
    place[order] = torch.arange(len(order)) - torch.searchsorted(grouped, grouped)
    return place


def excerpt(row: Tensor, place: int, before: int = 7, after: int = 3) -> str:
    """The words around one place in `words(...)`, with that word marked, on one line."""
    tokenizer, _ = core.load()
    start = place // LENGTH * LENGTH
    parts = (
        row[max(start, place - before) : place],
        row[place : place + 1],
        row[place + 1 : min(start + LENGTH, place + 1 + after)],
    )
    left, middle, right = (
        re.sub(" +", " ", tokenizer.decode(part).replace("\n", "\N{RETURN SYMBOL}"))
        for part in parts
    )
    return f"{left}{OPEN}{middle}{CLOSE}{right}".strip()


if __name__ == "__main__":
    np.savez_compressed(FILE, pieces=cut().numpy().astype(np.uint16))
