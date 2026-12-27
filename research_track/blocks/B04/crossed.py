"""W19's sentences with the scene of one topic and the key words of another.

A second topic changes two things at once: what the sentence is about, and the words that carry the
property. To see which of them helps a search, we need sentences that change only one. "At the
airport we forgot our passport" keeps the scene of "I or she", but takes the key words of "we or
they". Eight of the ten properties can be split like this. In French and in code, every word carries
the property, so nothing is left for a scene.

For five properties we only have to swap the middle parts. For the other three we wrote new ones.

The second exercise of W19 searches these 4,800 sentences again and again, but GPT-2 only has to read
them once. We saved how strongly each feature fires in each of them. To do it again (a few minutes):

    python -m research_track.blocks.B04.crossed --save
"""

from __future__ import annotations

import argparse
import itertools
import random
import re
from collections.abc import Iterator

import numpy as np
import torch
from torch import Tensor

from . import gpt2_core as core
from . import topics, w19
from .topics import Topic

SWAPPED = ("sentiment", "past tense", "plural", "living", "place name")
WRITTEN = ("first person", "negation", "question")
NAMES = tuple(name for name in topics.PROPERTIES if name in SWAPPED + WRITTEN)
COUNT = 20  # crossed sentences with the property, for each scene and set of key words
CROSSED = tuple(itertools.permutations(range(w19.TOPICS), 2))  # (scene, key words)
UNCROSSED = w19.TOPICS * len(w19.TRUTH)  # W19's own sentences come first, for each property
ROWS = UNCROSSED + len(CROSSED) * 2 * COUNT
LABELS = torch.cat([w19.TRUTH.repeat(w19.TOPICS), (torch.arange(2 * COUNT) < COUNT).repeat(6)])
FILE = core.HERE / "results" / "W19b_strengths.npz"

# The new middle parts, for (scene, key words). Each topic keeps its own starts and ends.
PLURAL = {"I": "we", "my": "our", "she": "they", "her": "their"}
SINGULAR = {many: one for one, many in PLURAL.items()}
HELPERS = (
    "the {} helped / the {} called / a {} thanked / a {} followed / the {} warned / "
    "a {} recognised / the {} laughed at / a {} waited for"
)
THOUGHTS = (
    "said {} needed help / thought {} looked tired / knew {} felt better / heard {} left early / "
    "noticed {} came alone / hoped {} understood"
)
NEGATED = {
    (0, 1): (
        "was never / is no longer / could not be / failed to be / refused to be / has never been",
        "was always / is already / could soon be / managed to be / agreed to be / has always been",
    ),
    (0, 2): (
        "was in no way / was at no time / looked to nobody / seemed to no one / was for no reason",
        "was in every way / was at all times / looked to everybody / seemed to everyone / was for some reason",
    ),
    (1, 0): (
        "did not answer / has not answered / didn't answer / hasn't answered / was not aware of / wasn't worried about",
        "did answer / has answered / really answered / soon answered / was aware of / was worried about",
    ),
    (1, 2): (
        "had no answer to / found no time for / asked nobody about / told no one about / saw no problem in",
        "had an answer to / found some time for / asked everybody about / told everyone about / saw a problem in",
    ),
    (2, 0): (
        "this is not a / that was not a / this isn't a / that wasn't a / it is still not a / it was simply not a",
        "this is a / that was a / this is now a / that was really a / it is still a / it was simply a",
    ),
    (2, 1): (
        "we never had a / they no longer have a / we refused to build a / they failed to find a / we couldn't see a",
        "we always had a / they now have a / we agreed to build a / they managed to find a / we could see a",
    ),
}
CLAUSES = (
    "the station is closed / the museum is open / the machine is broken / the bus is late / the sign is new / the map is wrong",
    "the sea is salty / the moon is bright / the desert is cold / gold is expensive / the planet is warm / iron is magnetic",
    "the shop is closed / the boss is angry / the test is easy / the road is safe / the price is low / the train is late",
)


def swap(text: str, table: dict[str, str]) -> str:
    return re.sub(r"\b(\w+)\b", lambda word: table.get(word[0], word[0]), text)


def person(scene: int, words: int) -> Topic:
    own = topics.PROPERTIES["first person"][scene]
    if scene == 2:
        pair = (("I", "she"), ("we", "they"))[words]
        middles = (THOUGHTS.replace("{}", one) for one in pair)
    elif words == 2:
        people = (("guide", "driver", "porter"), ("client", "lawyer", "manager"))[scene]
        parts = [
            part.replace("{}", people[place % 3]) for place, part in enumerate(HELPERS.split(" / "))
        ]
        middles = (" / ".join(f"{part} {one}" for part in parts) for one in ("me", "him"))
    else:
        table = (SINGULAR, PLURAL)[words]
        middles = (swap(part, table) for part in (own.middles, own.other_middles))
    having, lacking = middles
    return own._replace(middles=having, other_middles=lacking)


def asked(scene: int, words: int) -> Topic:
    own, form = topics.PROPERTIES["question"][scene], topics.PROPERTIES["question"][words]
    clauses = CLAUSES[scene]
    asks = clauses
    if words == 0:  # "Do you know why the sea is salty"
        asks = clauses = " / ".join(f"why {part}" for part in clauses.split(" / "))
    elif words == 1:  # "Why is the shop closed"
        asks = clauses.replace(" is ", " ")
    return own._replace(
        starts=form.starts, other_starts=form.other_starts, middles=asks, other_middles=clauses
    )


def crossed(name: str, scene: int, words: int) -> Topic:
    """The topic `scene`, but the property shows in the key words of the topic `words`."""
    own, other = (topics.PROPERTIES[name][one] for one in (scene, words))
    if name == "first person":
        return person(scene, words)
    if name == "question":
        return asked(scene, words)
    if name == "negation":
        having, lacking = NEGATED[scene, words]
        return own._replace(middles=having, other_middles=lacking)
    return own._replace(middles=other.middles, other_middles=other.other_middles)


def sentences(name: str, scene: int, words: int) -> list[str]:
    """`COUNT` sentences with the property, then as many without it."""
    topic = crossed(name, scene, words)
    return [
        text
        for label in (True, False)
        for text in random.Random(f"{name} {scene} {words} {label}").sample(
            [" ".join(parts) for parts in itertools.product(*topic.parts(label))], COUNT
        )
    ]


def texts() -> list[str]:
    """`ROWS` sentences for each property in `NAMES`: W19's own ones, then the crossed ones."""
    own = {name: [one.text for one in topics.sentences() if one.property == name] for name in NAMES}
    return [
        text
        for name in NAMES
        for text in own[name] + [text for cell in CROSSED for text in sentences(name, *cell)]
    ]


def first_row(scene: int, words: int) -> int:
    """Where the sentences with this scene and these key words start among a property's rows."""
    if scene == words:
        return scene * len(w19.TRUTH)
    return UNCROSSED + CROSSED.index((scene, words)) * 2 * COUNT


# How strongly each feature fires in these sentences


def strengths() -> Iterator[Tensor]:
    """What we saved, one property after another, as [sentence, feature]."""
    with np.load(FILE) as table:
        edges, feature, strength = (table[name] for name in ("edges", "feature", "strength"))
    sentence = torch.arange(len(edges) - 1).repeat_interleave(torch.from_numpy(np.diff(edges)))
    feature = torch.from_numpy(feature.astype(np.int64))
    strength = torch.from_numpy(strength.astype(np.float32))
    for start in range(0, len(edges) - 1, ROWS):
        here = slice(int(edges[start]), int(edges[start + ROWS]))
        rows = torch.zeros(ROWS, 24576)
        rows[sentence[here] - start, feature[here]] = strength[here]
        yield rows


@torch.no_grad()
def save() -> None:
    rows = w19.per_sentence(w19.read(texts()), 24576)
    sentence, feature = rows.nonzero(as_tuple=True)
    edges = np.concatenate([[0], np.cumsum(sentence.bincount(minlength=len(rows)).numpy())])
    np.savez_compressed(
        FILE,
        edges=edges.astype(np.int32),
        feature=feature.numpy().astype(np.uint16),
        strength=rows[sentence, feature].numpy().astype(np.float16),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read the sentences of W19's second exercise.")
    parser.add_argument("--save", action="store_true", help="read them again and save the result")
    if parser.parse_args().save:
        save()
    print(f"{FILE.name}: {FILE.stat().st_size / 1e6:.1f} MB, {len(NAMES) * ROWS:,} sentences")
