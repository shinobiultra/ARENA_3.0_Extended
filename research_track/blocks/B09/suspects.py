"""The stories of W43 and the small transformer that reads them.

Anna, Ben or Clara did it. Eight witnesses each name somebody, or have seen nothing. A witness who
names somebody is right three times in five. The network says who did it, hears that one of the
three has an alibi, and says it again.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .loops import Block

SUSPECTS = ("Anna", "Ben", "Clara")
SAW, NOT, NOTHING, WHO, START = 0, 3, 6, 7, 8  # SAW + 1 means "a witness saw Ben"
WORDS = [
    *(f"saw {x}" for x in SUSPECTS),
    *(f"not {x}" for x in SUSPECTS),
    "saw nothing",
    "who?",
    "start",
]
PAGE = list(range(1, 9))  # the eight witnesses
FIRST = 9  # the first "who?": from here the network names its suspect
MIDDLE = [9, 10, 11]  # the first "who?" and two more witnesses who saw nothing
ALIBI, SECOND = 12, 13
LENGTH = 14
RIGHT = 0.6  # how often a witness who names somebody is right


def draw(count: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    """Random stories [story, 14] and who did it. The alibi always clears an innocent suspect."""

    def innocent(shape: tuple[int, ...]) -> Tensor:
        shift = torch.randint(1, 3, shape, generator=generator)
        return (guilty.view(-1, *[1] * (len(shape) - 1)) + shift) % 3

    guilty = torch.randint(3, (count,), generator=generator)
    truthful = torch.rand(count, len(PAGE), generator=generator) < RIGHT
    named = torch.where(truthful, guilty[:, None], innocent((count, len(PAGE))))
    silent = torch.rand(count, len(PAGE), generator=generator) < 0.25
    story = torch.full((count, LENGTH), NOTHING)
    story[:, 0], story[:, FIRST], story[:, SECOND] = START, WHO, WHO
    story[:, PAGE] = torch.where(silent, NOTHING, SAW + named)
    story[:, ALIBI] = NOT + innocent((count,))
    return story, guilty


def close_cases(count: int, votes: tuple[int, int, int], generator: torch.Generator) -> dict:
    """Stories with fixed numbers of witnesses for a leader, a runner-up and a third suspect."""
    order = torch.rand(count, 3, generator=generator).argsort(1)
    roles = [role for role, number in enumerate(votes) for _ in range(number)]
    roles = torch.tensor(roles + [3] * (len(PAGE) - len(roles))).expand(count, -1)
    roles = roles.gather(1, torch.rand(count, len(PAGE), generator=generator).argsort(1))
    names = torch.cat([SAW + order, torch.full((count, 1), NOTHING)], dim=1)
    story = torch.full((count, LENGTH), NOTHING)
    story[:, 0], story[:, FIRST], story[:, SECOND] = START, WHO, WHO
    story[:, PAGE] = names.gather(1, roles)
    story[:, ALIBI] = NOT + order[:, 0]
    return {"story": story, "leader": order[:, 0], "second": order[:, 1], "third": order[:, 2]}


def page_number(story: Tensor) -> Tensor:
    """One number for what the eight witnesses said, so that we can look a page up."""
    return (story[:, PAGE].clamp(max=3) * 4 ** torch.arange(len(PAGE))).sum(1)


def sight(page_stays: bool) -> Tensor:
    """Who may look where: every position at itself and at everything before it.

    If the page doesn't stay, positions after the first "who?" can't look at the witnesses.
    """
    allowed = torch.ones(LENGTH, LENGTH, dtype=torch.bool).tril()
    if not page_stays:
        allowed[FIRST + 1 :, PAGE] = False
    return allowed


class Reader(nn.Module):
    """A small causal transformer that names one of the three suspects at every position."""

    def __init__(self, width: int = 48, layers: int = 2) -> None:
        super().__init__()
        self.vanished = 0  # in how many training batches the witnesses vanished
        self.word, self.place = nn.Embedding(len(WORDS), width), nn.Embedding(LENGTH, width)
        self.blocks = nn.ModuleList(Block(width, heads=4) for _ in range(layers))
        self.norm, self.out = nn.LayerNorm(width), nn.Linear(width, len(SUSPECTS))

    def states(self, story: Tensor, allowed: Tensor) -> list[Tensor]:
        """What the network holds at every position before each block: one tensor per block."""
        return self.run(story, allowed)[1]

    def run(
        self,
        story: Tensor,
        allowed: Tensor,
        memory: list[Tensor] | None = None,
        positions: list[int] = (),
    ) -> tuple[Tensor, list[Tensor]]:
        """Return the scores [story, position, suspect] and the states before each block.

        With a `memory`, the states at `positions` are taken from it before every block, and the
        other positions are worked out anew from there.
        """
        state = self.word(story) + self.place(torch.arange(LENGTH))
        kept = []
        for index, block in enumerate(self.blocks):
            if memory is not None:
                state = state.clone()
                state[:, positions] = memory[index][:, positions]
            kept.append(state)
            state = block(state, allowed)
        return self.out(self.norm(state)), kept


@torch.enable_grad()
def train_reader(
    page_stays: float, *, steps: int = 1000, seed: int = 0, keep_out: Tensor | None = None
) -> Reader:
    """Train on random stories, 256 in a batch. No batch has a page from `keep_out`.

    For every batch we draw whether the page stays in sight. It does with this probability.
    """
    torch.manual_seed(seed)
    network = Reader()
    generator = torch.Generator().manual_seed(1000 + seed)
    optimizer = torch.optim.AdamW(network.parameters(), lr=3e-3, weight_decay=0.01)
    views = sight(True), sight(False)
    for step in range(steps):
        warm, cosine = min(1, (step + 1) / 100), 0.5 * (1 + math.cos(math.pi * step / steps))
        optimizer.param_groups[0]["lr"] = 3e-3 * warm * (0.02 + 0.98 * cosine)
        story, guilty = draw(512, generator)
        if keep_out is not None:
            new = ~torch.isin(page_number(story), keep_out)
            story, guilty = story[new], guilty[new]
        story, guilty = story[:256], guilty[:256]
        stays = float(torch.rand((), generator=generator)) < page_stays
        network.vanished += not stays
        scores = network.run(story, views[not stays])[0][:, [FIRST, SECOND]]
        loss = F.cross_entropy(scores.flatten(0, 1), guilty.repeat_interleave(2))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return network.eval().requires_grad_(False)


def bayes(story: Tensor) -> tuple[Tensor, Tensor]:
    """The best possible probabilities at the first and at the second "who?"."""
    votes = torch.stack([(story[:, PAGE] == SAW + k).sum(1) for k in range(3)], dim=1).float()
    odds = votes * math.log(RIGHT / ((1 - RIGHT) / 2))
    cleared = F.one_hot(story[:, ALIBI] - NOT, 3).bool()
    return odds.softmax(-1), odds.masked_fill(cleared, -torch.inf).softmax(-1)
