"""W18: measure once what both runs do on 48,768 words of the course pages.

This takes about 10 minutes. Nothing in it depends on the functions that you write, so both exercises
of W18 read the saved table:

    python -m research_track.blocks.B04.w18_table
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from . import course_text, w18, w18b
from . import gpt2_core as core
from .gpt2_dictionary import Dictionary, dictionary

SAMPLE = 4096  # states or features in the smaller comparisons
FULL_LIST = 30  # how many of a word's features count as its strongest
RANKS = 3  # how many of a word's strongest features we print
FIRST, SECOND = 10, 5  # a feature has to fire this often in each half of the text
STRIDE = 100  # features at a time


class Pair:
    """Two dictionaries, how their features fire on the same words, and which of ours have a twin."""

    def __init__(self, ours: Dictionary, theirs: Dictionary, states: Tensor) -> None:
        self.words, self.half = len(states), len(states) // 2
        self.write = [F.normalize(run.write, dim=1) for run in (ours, theirs)]
        self.fired = [firings(run, states) for run in (ours, theirs)]
        self.found = w18.match(*self.write)
        self.twin = self.found[0].mutual & (self.found[0].cosine > w18.CUTOFF)
        early = self.fired[0].word < self.half
        self.before, self.after = (
            torch.bincount(self.fired[0].feature[part], minlength=len(self.twin))
            for part in (early, ~early)
        )
        self.often = (self.before >= FIRST) & (self.after >= SECOND)

    def alike(self, picks: Tensor, late: bool = False) -> Tensor:
        """The cosine between how our features and theirs fire on one half of the text, the first or
        the second: `[our feature, their feature]`."""
        fired, size = self.fired[1], (len(self.write[1]), self.words)
        part = (fired.word >= self.half) == late
        table = torch.sparse_coo_tensor(
            torch.stack([fired.feature[part], fired.word[part]]),
            fired.strength[part],
            size,
            check_invariants=False,
        ).coalesce()
        length = table.square().sum(1).to_dense().sqrt().clamp(min=1e-9)
        ours = self.fired[0].table(picks, self.words)
        ours[slice(None, self.half) if late else slice(self.half, None)] = 0
        return (table @ F.normalize(ours, dim=0) / length[:, None]).T

    def parts(self, picks: Tensor) -> dict[str, Tensor]:
        """Four features for each of ours, chosen in three ways: their nearest by direction, theirs
        that fire most like it on the first half, and the nearest ones in our own run."""
        ours, theirs = self.write
        found: dict[str, list[Tensor]] = {name: [] for name in w18b.SETS}
        for some in picks.split(STRIDE):
            itself = torch.arange(len(some)), some
            for name, cosine in (
                (w18b.DIRECTION, ours[some] @ theirs.T),
                (w18b.FIRING, self.alike(some)),
                (w18b.OWN, (ours[some] @ ours.T).index_put(itself, torch.tensor(-1.0))),
            ):
                found[name].append(cosine.topk(w18b.PARTS, 1).indices)
        return {name: torch.cat(rows) for name, rows in found.items()}


def firings(run: Dictionary, states: Tensor) -> course_text.Firings:
    """Which features of a dictionary fire on `[word, 768]` states, and how strongly."""
    found = []
    for start in range(0, len(states), 2048):
        codes = run.encode(states[start : start + 2048])
        word, feature = codes.nonzero(as_tuple=True)
        found.append((word + start, feature, codes[word, feature]))
    return course_text.Firings(*(torch.cat(part) for part in zip(*found, strict=True)))


def move_errors(error: Tensor) -> Tensor:
    """Give each word the error of another word in the same half of the text.

    The first half fits the scale, so its errors must come from that half alone. Each half of the
    course text has 192 pieces. Rolling by a third preserves the position within each piece.
    """
    half = len(error) // 2
    if half < 2:
        raise ValueError("Moving errors requires at least two words in each half.")
    halves = error[:half], error[half:]
    return torch.cat([part.roll(max(1, len(part) // 3), 0) for part in halves])


def read_from_copies(
    ours: Dictionary, theirs: Dictionary, states: Tensor, picks: Tensor
) -> dict[str, Tensor]:
    """Read our features from a whole copy of the state, each with its own `read` and `threshold`.
    One weight per feature comes from the first half of the words. The score is the share of variance
    that it explains on the second half. Features that we take out of a copy stay at their average."""
    half, itself = len(states) // 2, torch.arange(len(picks))
    write = F.normalize(ours.write[picks], dim=1)

    def nearest(run: Dictionary) -> Tensor:
        cosine = write @ F.normalize(run.write, dim=1).T
        if run is ours:
            cosine[itself, picks] = -1
        return cosine.topk(w18b.PARTS, 1).indices

    def read(new: Tensor) -> Tensor:
        return (new - ours.center) @ ours.read[picks].T + ours.threshold[picks]

    def copy(run: Dictionary, *taken: Tensor) -> tuple[Tensor, list[Tensor]]:
        """A copy of all states, and what some features of each row `[our feature, part]` add to it,
        as our features read it."""
        adds = [torch.einsum("npd,nd->np", run.write[some], ours.read[picks]) for some in taken]
        copies, parts = [], [[] for _ in taken]
        for some in states.split(2048):
            codes = run.encode(some)
            copies.append(run.decode(codes))
            for found, features, add in zip(parts, taken, adds, strict=True):
                found.append((codes[:, features] * add).sum(-1))
        return torch.cat(copies), [torch.cat(found) for found in parts]

    def without(new: Tensor, part: Tensor) -> Tensor:
        return read(new) - part + part[:half].mean(0)

    own, (feature, near) = copy(ours, picks[:, None], nearest(ours))
    other, (neighbors,) = copy(theirs, nearest(theirs))
    error = move_errors(other - states)
    wanted = torch.relu(read(states))
    seen, unseen = wanted.split([half, len(states) - half])
    found = {}
    for name, reading in (
        (w18b.THEIR_COPY, read(other)),
        (w18b.THEIR_REST, without(other, neighbors)),
        (w18b.OWN_COPY, read(own)),
        (w18b.OWN_REST, without(own, near)),
        (w18b.WITHOUT, without(own, feature)),
        (w18b.MOVED, read(states + error)),
    ):
        early, late = torch.relu(reading).split([half, len(states) - half])
        weight = (early * seen).sum(0) / early.square().sum(0).clamp(min=1e-9)
        missed = (unseen - weight * late).square().sum(0)
        found[name] = 1 - missed / (unseen - unseen.mean(0)).square().sum(0)
    return found


# The numbers for the first exercise


def nearest_neighbor(vectors: Tensor, picks: Tensor) -> Tensor:
    """The cosine of a few features with the closest other feature of their own dictionary."""
    cosine = vectors[picks] @ vectors.T
    cosine[torch.arange(len(picks)), picks] = -1
    return cosine.amax(1)


def match_fires(
    ours: course_text.Firings, theirs: course_text.Firings, found: w18.Match, words: int
) -> dict:
    """When our feature fires, does its best match in the other run fire on the same word?"""
    theirs_on = (theirs.feature * words + theirs.word).sort().values
    wanted = found.partner[ours.feature] * words + ours.word
    place = torch.searchsorted(theirs_on, wanted).clamp(max=len(theirs_on) - 1)
    same = (theirs_on[place] == wanted).float()
    rank = course_text.rank(ours.word, ours.strength)
    return {
        "strongest": same[rank == 0].mean().item(),
        "after 30": same[rank >= FULL_LIST].mean().item(),
    }


def fires_alike(pair: Pair) -> Tensor:
    """Ignore directions. Pick the feature that fires most like ours on the first half of the text,
    then see how alike the two are on the second half (the cosine of their strengths)."""
    alike = []
    for some in torch.arange(len(pair.twin)).split(1024):
        partner = pair.alike(some).argmax(1)
        alike.append(pair.alike(some, late=True)[torch.arange(len(some)), partner])
    return torch.cat(alike)


def copies_agree(ours: Dictionary, theirs: Dictionary, states: Tensor) -> float:
    """How much of our run's copy of the state the other run's copy explains."""
    picks = torch.randperm(len(states), generator=torch.Generator().manual_seed(0))[:SAMPLE]
    wanted, guess = (run.decode(run.encode(states[picks])) for run in (ours, theirs))
    left = (wanted - guess).square().sum() / (wanted - wanted.mean(0)).square().sum()
    return 1 - left.item()


def one_word(pair: Pair, words: Tensor) -> tuple[dict, Tensor]:
    """One random word and its strongest features, with what else they fire on. And all features that
    fire on it."""
    tokenizer, _ = core.load()
    whole = re.compile(" [a-z]{5,}")
    places = [
        place for place, one in enumerate(words.tolist()) if whole.fullmatch(tokenizer.decode(one))
    ]
    word = places[int(torch.randint(len(places), (1,), generator=torch.Generator().manual_seed(0)))]
    ours, theirs = pair.fired
    here = (ours.word == word).nonzero()[:, 0]
    here = here[ours.strength[here].argsort(descending=True)]
    there = theirs.word == word
    answer = dict(zip(theirs.feature[there].tolist(), theirs.strength[there].tolist(), strict=True))
    rows = []
    for one in here[:RANKS]:
        feature = int(ours.feature[one])
        own = (ours.feature == feature).nonzero()[:, 0]
        top = ours.word[own[ours.strength[own].argsort(descending=True)[:3]]]
        rows.append(
            {
                "feature": feature,
                "strength": ours.strength[one].item(),
                "cosine": pair.found[0].cosine[feature].item(),
                "match fires": answer.get(int(pair.found[0].partner[feature]), 0.0),
                "strongest on": [course_text.excerpt(words, one, 3, 0) for one in top.tolist()],
            }
        )
    shown = {
        "text": course_text.excerpt(words, word, 12, 5),
        "features that fire": len(here),
        "some of them": rows,
    }
    return shown, ours.feature[here]


# The table


def random_picks(often: Tensor, count: int) -> Tensor:
    able = often.nonzero()[:, 0]
    order = torch.randperm(len(able), generator=torch.Generator().manual_seed(0))
    return able[order[:count]].sort().values


def columns(fired: course_text.Firings, features: Tensor, words: int) -> tuple[Tensor, ...]:
    """The strengths of some features, one feature after the other: where each one starts, on which
    words it fires, and how strongly."""
    place = torch.full((int(max(features.max(), fired.feature.max())) + 1,), -1)
    place[features] = torch.arange(len(features))
    column = place[fired.feature]
    kept = (column >= 0).nonzero()[:, 0]
    kept = kept[(column[kept] * words + fired.word[kept]).argsort()]
    start = torch.searchsorted(column[kept].contiguous(), torch.arange(len(features) + 1))
    return start, fired.word[kept], fired.strength[kept]


def for_rebuilding(pair: Pair, picks: Tensor) -> dict[str, Tensor]:
    """What the second exercise needs: how some of our features fire, and four parts for each."""
    total = torch.zeros(len(pair.twin)).index_add_(0, pair.fired[0].feature, pair.fired[0].strength)
    average = total / (pair.before + pair.after).clamp(min=1)
    kept = {"picks": picks, "twin": pair.twin[picks], "average strength": average[picks]}
    parts, runs = pair.parts(picks), {w18b.OWN: 0}
    needed = [picks[:, None]], [picks[:0, None]]
    for name, some in parts.items():
        needed[runs.get(name, 1)].append(some)
    for run, some in enumerate(needed):
        features = torch.cat([one.flatten() for one in some]).unique()
        for key, values in zip(
            ("start", "word", "strength"),
            columns(pair.fired[run], features, pair.words),
            strict=True,
        ):
            kept[f"{key}, {run}"] = values
        for name, chosen in parts.items():
            if runs.get(name, 1) == run:
                kept[name] = torch.searchsorted(features, chosen)
        if run == 0:
            kept["column"] = torch.searchsorted(features, picks)
    return kept


@torch.no_grad()
def measure(count: int = course_text.COUNT, picks: int = w18b.PICKS) -> tuple[dict, dict]:
    """The arrays and the numbers that both exercises read."""
    words, states = course_text.words(count), course_text.states(count)
    runs = {name: dictionary(one) for name, one in w18.RUNS.items()}
    ours, theirs = runs.values()
    pair = Pair(ours, theirs, states)
    generator = torch.Generator().manual_seed(0)
    near = nearest_neighbor(pair.write[0], torch.randperm(w18.WIDTH, generator=generator)[:SAMPLE])
    middle, high = near.quantile(torch.tensor([0.5, 0.99])).tolist()
    shown, here = one_word(pair, words)
    arrays = {
        "best cosine": pair.found[0].cosine,
        "best match is mutual": pair.found[0].mutual,
        "fires often": pair.often,
        "words in the second half": pair.after,
        "fires alike": fires_alike(pair),
        "features on the word": here,
    }
    for name, fired in zip(runs, pair.fired, strict=True):
        arrays[f"{name}, words"] = fired.counts(w18.WIDTH)
        arrays[f"{name}, strength"] = torch.zeros(w18.WIDTH).index_add_(
            0, fired.feature, fired.strength
        )
    familiar = torch.tensor([shown["some of them"][0]["feature"]])
    chosen = torch.cat([random_picks(pair.often, picks), familiar])
    arrays |= {f"rebuild, {name}": one for name, one in for_rebuilding(pair, chosen).items()}
    copies = read_from_copies(ours, theirs, states, chosen)
    arrays |= {f"rebuild, from {name}": scores for name, scores in copies.items()}
    one, other = pair.fired
    facts = {
        "words": len(words),
        "nearest neighbor in its own run": {"median": middle, "99%": high},
        "match fires": {
            name: match_fires(*fired, found, len(words))
            for name, fired, found in zip(
                runs, ((one, other), (other, one)), pair.found, strict=True
            )
        },
        "copies": copies_agree(ours, theirs, states),
        "example": shown,
    }
    return arrays, facts


def packed(name: str, values: Tensor) -> np.ndarray:
    """Strengths in half precision and whole numbers as short as they can be."""
    if values.dtype == torch.bool:
        return values.numpy()
    if values.is_floating_point():
        half = name.startswith("rebuild, strength")
        return values.to(torch.float16 if half else torch.float32).numpy()
    return values.numpy().astype(np.min_scalar_type(int(values.max())))


def main() -> None:
    arrays, facts = measure()
    folder = core.HERE / "results"
    short: dict[str, Any] = {name: packed(name, one) for name, one in arrays.items()}
    np.savez_compressed(folder / "W18_table.npz", **short)
    text = json.dumps(core.readable(facts), indent=1) + "\n"
    (folder / "W18_table.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
