"""The small story model of [5.8] Part 1: loading, words and pictures. The method itself stays in the notebook."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
import torch.nn.functional as F
from matplotlib.colors import Normalize
from torch import Tensor, nn

FILE = Path(__file__).parent / "story_models.pt"
MASK, UNKNOWN = 0, 1
SLOTS = 32
PLACES = {"start": range(0, 8), "middle": range(12, 20), "end": range(24, 32)}


class Attention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads, self.qkv, self.output = heads, nn.Linear(width, 3 * width), nn.Linear(width, width)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, width = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        mixed = F.scaled_dot_product_attention(q, k, v)  # no causal mask: every slot sees every other slot
        return self.output(mixed.transpose(1, 2).reshape(batch, length, width))


class Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm_attention, self.attention = nn.LayerNorm(width), Attention(width, heads)
        self.norm_mlp, self.up, self.down = nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attention(self.norm_attention(x))
        return x + self.down(F.gelu(self.up(self.norm_mlp(x))))


class StoryModel(nn.Module):
    """Words (batch, 32) in, one score per word and slot (batch, 32, vocabulary) out. It isn't told how noisy its input is."""

    def __init__(self, vocabulary: int, width: int, layers: int, heads: int = 4):
        super().__init__()
        self.token_embedding = nn.Embedding(vocabulary, width)
        self.position_embedding = nn.Embedding(SLOTS, width)
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(layers)])
        self.final_norm, self.unembed = nn.LayerNorm(width), nn.Linear(width, vocabulary)

    def forward(self, words: Tensor) -> Tensor:
        x = self.token_embedding(words) + self.position_embedding.weight
        for block in self.blocks:
            x = block(x)
        return self.unembed(self.final_norm(x))


@dataclass
class Stories:
    vocabulary: list[str]  # number of a word -> the word. 0 is the blank, 1 stands for all rare words
    counts: Tensor  # how often each word occurs in the training stories
    windows: Tensor  # (400, 32): one piece each of 400 stories that no model was trained on
    pair: Tensor  # which pairs of neighbouring words occur in the training stories (left * vocabulary + right) ...
    pair_count: Tensor  # ... and how often
    weights: dict[str, dict[str, Tensor]]

    def __post_init__(self):
        self.windows = self.windows.long()

    def model(self, name: str = "seed 0", device: t.device | str = "cpu") -> StoryModel:
        """`seed 0`, `seed 1`, or `shuffled`: the twin that was trained on the same windows with their words shuffled."""
        state = {key: value.float() for key, value in self.weights[name].items()}
        layers = 1 + max(int(key.split(".")[1]) for key in state if key.startswith("blocks."))
        model = StoryModel(len(self.vocabulary), state["final_norm.weight"].numel(), layers)
        model.load_state_dict(state)
        return model.to(device).eval()

    def pair_tables(self) -> tuple[Tensor, Tensor, Tensor]:
        """Three tables of log-probabilities, counted in the training stories.

        share[w]: how common the word w is. after[l, w]: w as the word right after l. before[r, w]: w right before r.
        A pair that never occurs gets a tiny probability instead of zero.
        """
        size = len(self.vocabulary)
        pairs = t.zeros(size * size)
        pairs[self.pair.long()] = self.pair_count.float()
        pairs = pairs.view(size, size)
        share = self.counts.clamp_min(1e-6) / self.counts.sum()
        after, before = pairs + share, pairs.T + share
        return share.log(), (after / after.sum(1, keepdim=True)).log(), (before / before.sum(1, keepdim=True)).log()

    def text(self, words: Tensor) -> str:
        return " ".join("__" if i == MASK else self.vocabulary[i] for i in words.tolist())

    def encode(self, text: str) -> Tensor:
        """One number per word or punctuation mark. Separate them with spaces."""
        unknown = [word for word in text.split() if word not in self.vocabulary[2:]]
        if unknown:
            raise ValueError(f"The model doesn't know {unknown}. Separate punctuation with spaces, and try simpler words.")
        return t.tensor([self.vocabulary.index(word) for word in text.split()])


def load_stories() -> Stories:
    return Stories(**t.load(FILE, weights_only=True))


def keep_only(windows: Tensor, slots) -> Tensor:
    """Blank out every slot that isn't in `slots`."""
    known = t.zeros(windows.shape[1], dtype=t.bool, device=windows.device)
    known[list(slots)] = True
    return t.where(known, windows, MASK)


def draw_story(stories: Stories, words: Tensor, when: Tensor, title: str, per_line: int = 8) -> None:
    """The words of one window, each coloured by the step at which it was filled in. Known words are white."""
    lines = (len(words) + per_line - 1) // per_line
    fig, ax = plt.subplots(figsize=(11, 0.62 * lines + 1.1), layout="constrained")
    norm, colours = Normalize(0, max(int(when.max()), 1)), plt.get_cmap("viridis_r")
    for slot, (word, step) in enumerate(zip(words.tolist(), when.tolist())):
        x, y = slot % per_line, -(slot // per_line)
        colour = "white" if step < 0 else colours(norm(step))
        dark = step >= 0 and norm(step) > 0.5
        ax.add_patch(plt.Rectangle((x, y), 0.97, 0.9, facecolor=colour, edgecolor="#777777", lw=0.8))
        ax.text(x + 0.48, y + 0.5, stories.vocabulary[word], ha="center", va="center", fontsize=12, color="white" if dark else "black")
        if step >= 0:
            ax.text(x + 0.94, y + 0.05, str(step + 1), ha="right", va="bottom", fontsize=7, color="white" if dark else "black")
    ax.set(xlim=(-0.05, per_line), ylim=(1 - lines - 0.05, 1), title=title)
    ax.axis("off")
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(1, max(int(when.max()), 1) + 1), cmap=colours), ax=ax, label="filled at step", pad=0.01)
    plt.show()
