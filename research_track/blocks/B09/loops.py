"""The cards of W41 and W42, the small network that reads them, and its training.

A card has a name and points to another card. Following the arrows from any card ends at a card
that points to itself: the end of its trail. One card is one position of the network.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

NAMES = """
    ant ash bay bee cat cod cow cup dew dog eel egg elk elm emu fig fir fly fox gem gnu hay hen
    ice imp ink ivy jam jar jay kid kit koi lab log map mud net nut oak oat orb owl paw pea pie
    pig pod ram rat rye sap sea sky sod sow sun tea toe tub urn wax yak zoo""".split()  # noqa: SIM905
Think = Callable[..., list[Tensor]]


@dataclass(frozen=True)
class Cards:
    """Shuffled maps. Every field is a tensor of the shape [map, card]."""

    name: Tensor  # what the card is called, as an index into NAMES
    points_to: Tensor  # the name of the next card on its trail, or its own name at the end
    end: Tensor  # the name of the last card on its trail
    steps: Tensor  # how many steps away that last card is

    def first(self, maps: int) -> Cards:
        return Cards(*(getattr(self, field)[:maps] for field in self.__dataclass_fields__))


def deal(maps: int, trails: int, length: int, generator: torch.Generator) -> Cards:
    """Draw `trails` separate trails of `length` cards for each map, then shuffle the cards."""
    count = trails * length
    names = torch.rand(maps, len(NAMES), generator=generator).argsort(1)[:, :count]
    names = names.view(maps, trails, length)
    points_to = torch.cat([names[:, :, 1:], names[:, :, -1:]], dim=2)
    end = names[:, :, -1:].expand(-1, -1, length)
    steps = torch.arange(length - 1, -1, -1).expand(maps, trails, length)
    order = torch.rand(maps, count, generator=generator).argsort(1)
    return Cards(*(x.reshape(maps, count).gather(1, order) for x in (names, points_to, end, steps)))


class Block(nn.Module):
    """One transformer block. Every position may look at every other, unless `allowed` says no."""

    def __init__(self, width: int, heads: int = 2) -> None:
        super().__init__()
        self.heads = heads
        self.norm_1, self.norm_2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.query, self.key = nn.Linear(width, width), nn.Linear(width, width)
        self.value, self.out = nn.Linear(width, width), nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )

    def split(self, seen: Tensor, *parts: nn.Linear) -> list[Tensor]:
        """Apply each linear map, then cut the result into heads: [batch, head, place, part]."""
        return [part(seen).unflatten(-1, (self.heads, -1)).transpose(1, 2) for part in parts]

    def forward(self, state: Tensor, allowed: Tensor | None = None) -> Tensor:
        query, key, value = self.split(self.norm_1(state), self.query, self.key, self.value)
        mixed = F.scaled_dot_product_attention(query, key, value, attn_mask=allowed)
        state = state + self.out(mixed.transpose(1, 2).flatten(2))
        return state + self.mlp(self.norm_2(state))

    def attention(self, state: Tensor) -> Tensor:
        """How much each head looks where: [batch, head, from, to]. Every row adds up to 1."""
        query, key = self.split(self.norm_1(state), self.query, self.key)
        return (query @ key.transpose(-1, -2) / query.shape[-1] ** 0.5).softmax(-1)


class Network(nn.Module):
    """A start, one or more blocks, and a readout that scores every name."""

    def __init__(self, blocks: int = 1, width: int = 64) -> None:
        super().__init__()
        self.word = nn.Embedding(len(NAMES), width // 2)
        self.blocks = nn.ModuleList(Block(width) for _ in range(blocks))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, width // 2, bias=False)

    def start(self, cards: Cards) -> Tensor:
        """A card's first state: the embedding of its name beside that of the name it points to."""
        return torch.cat([self.word(cards.name), self.word(cards.points_to)], dim=-1)

    def read(self, state: Tensor) -> Tensor:
        """The network's own readout: one score per name for every card."""
        return self.out(self.norm(state)) @ self.word.weight.T / 4


def one_block_per_pass(blocks: Iterable[Block]) -> Think:
    """The untied network: a block of its own for each pass. Later passes start over with them."""
    blocks = list(blocks)

    def think(_, start: Tensor, passes: int) -> list[Tensor]:
        states = [start]
        for index in range(passes):
            states.append(blocks[index % len(blocks)](states[-1]))
        return states

    return think


@torch.enable_grad()
def train(
    think: Think,
    *,
    blocks: int = 1,
    width: int = 64,
    trails: int = 4,
    length: int = 8,
    passes: Iterable[int] = (3,),
    steps: int = 1000,
    maps: int = 64,
    seed: int = 0,
) -> Network:
    """Learn to name the end of every card's trail. Only the answer after the last pass counts.

    With several numbers in `passes`, each training step draws one of them.
    """
    torch.manual_seed(seed)
    network, passes = Network(blocks, width), torch.tensor(list(passes))
    generator = torch.Generator().manual_seed(1000 + seed)
    optimizer = torch.optim.AdamW(network.parameters(), lr=2e-3, betas=(0.9, 0.98), weight_decay=0)
    for step in range(steps):
        warm, cosine = min(1, (step + 1) / 100), 0.5 * (1 + math.cos(math.pi * step / steps))
        optimizer.param_groups[0]["lr"] = 2e-3 * warm * (0.02 + 0.98 * cosine)
        cards = deal(maps, trails, length, generator)
        count = int(passes[torch.randint(len(passes), (), generator=generator)])
        if blocks > 1:
            states = one_block_per_pass(network.blocks)(None, network.start(cards), count)
        else:
            states = think(network.blocks[0], network.start(cards), count)
        loss = F.cross_entropy(network.read(states[-1]).flatten(0, 1), cards.end.flatten())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
    return network.eval().requires_grad_(False)


def places(cards: Cards) -> Tensor:
    """Where to find a name in its map: [map, name] holds the number of the card."""
    maps, count = cards.name.shape
    place = torch.zeros(maps, len(NAMES), dtype=torch.long)
    return place.scatter_(1, cards.name, torch.arange(count).expand(maps, count))


def walk(cards: Cards, steps: int) -> Tensor:
    """The names 0, 1, 2, ... steps ahead of every card, as [map, card, steps + 1]."""
    place, path = places(cards), [cards.name]
    for _ in range(steps):
        path.append(cards.points_to.gather(1, place.gather(1, path[-1])))
    return torch.stack(path, dim=-1)
