"""What W11 and W12 share: their texts, and the damage that an edit does to the predictions.

Most texts are passages that GPT-2 Small wrote itself. We gave it 48 short openings, such as "The
library opens at nine", and drew every next word from its 50 best. We left out 13 passages about
violence or with made-up claims about real people. The other texts are pieces of course pages.

Every text is 64 tokens long. `Texts.measured` holds the ones we edit. The averages that an edit
needs come from `Texts.aside`, which we never score.
"""

import json
from typing import NamedTuple

import torch
from torch import Tensor

from . import gpt2_core as core

LENGTH = 64
MEASURED = 12


class Baseline:
    """GPT-2's own next-word predictions, and how far other predictions are from them."""

    def __init__(self, scores: Tensor) -> None:
        """`scores` is [text, word, vocabulary], before the softmax."""
        self.chances = scores.softmax(-1)
        self.best = scores.argmax(-1)
        self.constant = -self.crossed(scores)

    def crossed(self, scores: Tensor) -> Tensor:
        """The cross-entropy, without a copy of the large tensor."""
        return scores.logsumexp(-1) - torch.einsum("twv,twv->tw", self.chances, scores)

    def damage(self, scores: Tensor) -> Tensor:
        """100 times the KL divergence, averaged over the words of each text."""
        return 100 * (self.crossed(scores) + self.constant).mean(1)


class Texts(NamedTuple):
    """Token ids as [text, position], after a beginning-of-text token."""

    measured: Tensor
    aside: Tensor


def split(tokens: Tensor) -> Texts:
    return Texts(tokens[:MEASURED], tokens[MEASURED:])


def passages() -> Texts:
    """What GPT-2 wrote, from passages.json."""
    saved = json.loads((core.HERE / "passages.json").read_text(encoding="utf-8"))
    return split(core.encode(saved))


def course_pages(count: int = 35) -> Texts:
    """Pieces of the ARENA pages on neural networks, taken at equal distances, code included."""
    tokenizer, _ = core.load()
    folder = core.HERE.parents[2] / "chapter0_fundamentals" / "instructions" / "pages"
    pages = sorted(folder.glob("*.md"))[:4]
    text = "\n".join(page.read_text(encoding="utf-8") for page in pages)
    tokens = torch.tensor(tokenizer(text, verbose=False).input_ids)
    starts = torch.linspace(0, len(tokens) - LENGTH, count).long()
    # Shuffle, so that the measured pieces come from all four pages.
    starts = starts[torch.randperm(count, generator=torch.Generator().manual_seed(0))]
    first = torch.full((count, 1), tokenizer.bos_token_id)
    return split(torch.cat([first, tokens[starts[:, None] + torch.arange(LENGTH)]], dim=1))
