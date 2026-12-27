"""W19, second exercise: more labels, another topic, or other words?

A feature found with 20 labels from one topic often fails on the next topic. A second topic helps, but
it changes two things at once: what the sentences are about, and the words that carry the property.
We change them one at a time. Then we ask how good the best feature of the dictionary is.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from functools import cache
from itertools import permutations
from typing import NamedTuple

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from torch import Tensor

from . import crossed, topics, w19
from . import gpt2_core as core

TOPICS, SENTENCES = w19.TOPICS, len(w19.TRUTH)  # 3 topics of 120 sentences for each property
FEW, MANY = 20, 100  # labels
ALIKE, MORE, SCENE, WORDS, BOTH, BEST = ARMS = (
    f"{FEW} labels, all alike",
    f"{MANY} labels, all alike",
    f"{FEW // 2} + {FEW // 2}, another scene",
    f"{FEW // 2} + {FEW // 2}, other key words",
    f"{FEW // 2} + {FEW // 2}, both",
    "the best feature",
)
SHOWN = "first person"  # the property of the worked example
CARRIERS = (SHOWN, "question")  # the two properties that gain most, which we saw afterwards
FEATURE = 2830  # what W19 usually picks for the plural of animals

# Plurals for the sentences about animals, after the ten that W19 uses.
NOUNS = {
    "10 other animals": "bears lions cows whales sharks eagles frogs bees spiders rats",
    "robots, dragons, ...": "robots dragons monsters ghosts zombies aliens vampires dinosaurs drones unicorns",
    "plants and fruit": "trees plants flowers roses mushrooms vines apples potatoes tomatoes bananas",
    "people": "doctors teachers soldiers farmers students lawyers players singers nurses workers",
    "cars, rocks, ...": "cars trucks houses bridges rocks mountains stars books coins tables",
}
SINGULARS = {"potatoes": "potato", "tomatoes": "tomato"}


def what_helps(search: Callable, sample: Callable, scores: Tensor) -> list:
    """You search with 20 labels from topic 0, and the feature fails on topic 2. What was missing: more
    labels, another scene, or other key words? Build one set of labels for each, and change one
    thing at a time. Then build a set that changes both at once. Every search sees 20 labels in
    total, and only "more" sees 100. Topic 1 can lend its scene or its key words, and topic 2 is only
    for the test. Return six scores: for the 20 labels, for more labels, for another scene, for other
    key words, for both, and for the best feature. The best feature has the highest average score
    over the three topics. For this one, return that average.

    `sample(scene, words, count)` returns labeled sentences with the scene of one topic and the key
    words of another (or the same), half of them with the property. `search(*samples)` finds a
    feature with one or more samples and returns its score on each topic, `[3]`. `scores` is
    `[topic, feature]`, the score of every feature. A feature at 0.1 is as good as one at 0.9,
    because it fires less with the property.
    """
    alike = search(sample(0, 0, 20))[2]
    more = search(sample(0, 0, 100))[2]
    scene = search(sample(0, 0, 10), sample(1, 0, 10))[2]
    words = search(sample(0, 0, 10), sample(0, 1, 10))[2]
    both = search(sample(0, 0, 10), sample(1, 1, 10))[2]
    average = scores.mean(0)  # one feature has to serve all topics
    best = torch.maximum(average, 1 - average).max()
    return [alike, more, scene, words, both, best]


WhatHelps = Callable[[Callable, Callable, Tensor], list]


# What the learner's function gets


@cache
def rows_of(scene: int, words: int, draw: int, count: int) -> Tensor:
    """The rows of `count` sentences, half with the property. A small sample is part of a larger."""
    half, first = count // 2, crossed.first_row(scene, words)
    if scene == words:
        return w19.choices(w19.DRAWS, scene)[draw][:, :half].flatten() + first
    if half > crossed.COUNT:
        raise ValueError(f"We only wrote {2 * crossed.COUNT} sentences that mix two topics.")
    generator = torch.Generator().manual_seed(100 * draw + 10 * scene + words)
    order = torch.rand(2, crossed.COUNT, generator=generator).argsort(-1)
    return (order + torch.tensor([[0], [crossed.COUNT]]))[:, :half].flatten() + first


def ranks(columns: Tensor) -> Tensor:
    """The place of each sentence in its topic, weakest first, for [sentence, column]. Equal
    strengths share the average place. All AUCs follow from these, for any labels."""
    values = columns.T.contiguous()
    ordered = values.sort(dim=1).values
    below = torch.searchsorted(ordered, values)
    return ((below + torch.searchsorted(ordered, values, right=True) + 1) / 2).T


class Property:
    """One property. `columns` holds what the search may choose from, as [sentence, column], with the
    sentences in the order of `crossed.texts()`."""

    def __init__(self, columns: Tensor) -> None:
        varied = (columns != columns[0]).any(0)  # drop the silent ones
        self.numbers, self.columns = varied.nonzero()[:, 0], columns[:, varied]
        own = self.columns[: crossed.UNCROSSED].split(SENTENCES)
        self.ranks = torch.stack([ranks(part) for part in own])
        self.scores = self.score_all(w19.TRUTH.expand(TOPICS, -1))
        self.known: dict[tuple[int, ...], tuple[int, int]] = {}

    def score_all(self, labels: Tensor) -> Tensor:
        """The AUC of every column in every topic, for any labels `[topic, sentence]`."""
        labels = labels.float()
        having = labels.sum(1, keepdim=True)
        total = torch.einsum("ts,tsc->tc", labels, self.ranks)
        return (total - having * (having + 1) / 2) / (having * (labels.shape[1] - having))

    def pick(self, rows: Tensor) -> tuple[int, int]:
        """The column that `find_feature` picks with these labeled rows, and its sign."""
        key = tuple(rows.tolist())
        if key not in self.known:
            labels, few = crossed.LABELS[rows], self.columns[rows]
            _, pick = w19.find_feature(few, labels)
            self.known[key] = pick, 1 if w19.auc(few[:, [pick]], labels)[0] >= 0.5 else -1
        return self.known[key]

    def search(self, rows: Tensor) -> Tensor:
        """Its score on each topic. If it fires less with the property in `rows`, we flip it."""
        pick, sign = self.pick(rows)
        return 0.5 + sign * (self.scores[:, pick] - 0.5)

    def helps(self, what_helps: WhatHelps, order: tuple[int, ...], draw: int) -> list[float]:
        """Call the learner's function, with the topics renamed: `order[0]` is its topic 0."""
        real = torch.tensor(order)

        def sample(scene: int, words: int, count: int) -> Tensor:
            return rows_of(order[scene], order[words], draw, count)

        def search(*samples: Tensor) -> Tensor:
            return self.search(torch.cat(samples))[real]

        return [float(score) for score in what_helps(search, sample, self.scores[real])]

    def best_elsewhere(self) -> float:
        """Choose the feature with every label of two topics, and test it on the third."""
        found = []
        for test in range(TOPICS):
            others = [topic for topic in range(TOPICS) if topic != test]
            average = self.scores[others].mean(0) - 0.5
            pick = average.abs().argmax()
            found.append(0.5 + average[pick].sign() * (self.scores[test, pick] - 0.5))
        return torch.stack(found).mean().item()


def study(what_helps: WhatHelps, properties: Sequence[Property], draws: int) -> dict[str, Tensor]:
    """Call the learner's function for every property, order of the topics and draw. One average per
    property."""
    rows = [
        [
            one.helps(what_helps, order, draw)
            for order in permutations(range(TOPICS))
            for draw in range(draws)
        ]
        for one in properties
    ]
    return dict(zip(ARMS, torch.tensor(rows).mean(1).T, strict=True))


def reported(table: dict[str, Tensor]) -> dict:
    """The averages over properties, and how much each way adds to 20 labels that are all alike."""
    return {
        "scores": {
            name: w19.average(values)
            | {"properties": dict(zip(crossed.NAMES, values.tolist(), strict=True))}
            for name, values in table.items()
        },
        "gains": {
            name: w19.compared(values, table[ALIKE])
            for name, values in table.items()
            if name not in (ALIKE, BEST)
        },
    }


def without_the_carriers(table: dict[str, Tensor]) -> dict:
    """What another scene and other key words bring to the other six properties."""
    rest = torch.tensor([name not in CARRIERS for name in crossed.NAMES])
    alike, scene, words = (table[name][rest] for name in (ALIKE, SCENE, WORDS))
    return {
        SCENE: w19.compared(scene, alike),
        WORDS: w19.compared(words, alike),
        "other key words minus another scene": w19.compared(words, scene),
    }


# The rivals


def key_words() -> Tensor:
    """The key word of each of W19's own sentences, for our eight properties."""
    return w19.key_words()[[w19.NAMES.index(name) for name in crossed.NAMES]]


def meaningless(words: Tensor, generator: torch.Generator) -> Tensor:
    """Labels for `[topic, sentence]` that mean nothing. In each topic, half of the key words get
    True, and all sentences with the same word get the same label."""
    return torch.stack([w19.invented(row, generator) for row in words])


def best_for_nothing(properties: Sequence[Property], draws: int) -> Tensor:
    """How good is the best feature for labels that mean nothing? One average per property."""
    generator, found = torch.Generator().manual_seed(0), torch.zeros(len(properties))
    for row, (one, words) in enumerate(zip(properties, key_words(), strict=True)):
        for _ in range(draws):
            average = one.score_all(meaningless(words, generator)).mean(0)
            found[row] += (average - 0.5).abs().max() + 0.5
    return found / draws


def together(properties: Sequence[Property], draws: int) -> Tensor:
    """Fit a small probe on the 20 best features instead of picking one, with 20 labels that are all
    alike. Test it on the other two topics."""
    found = torch.zeros(len(properties))
    for row, one in enumerate(properties):
        own = one.columns[: crossed.UNCROSSED]
        for topic in range(TOPICS):
            others = [other for other in range(TOPICS) if other != topic]
            for draw in range(draws):
                rows = rows_of(topic, topic, draw, FEW)
                few, labels = one.columns[rows], crossed.LABELS[rows]
                best = w19.best_columns(few, labels)[: w19.SEVERAL]
                scores = own[:, best] @ w19.ridge(few[:, best], labels)
                found[row] += w19.per_topic(scores[:, None])[others].mean()
    return found / (TOPICS * draws)


# What does feature 2830 stand for?


class Nouns(NamedTuple):
    name: str
    plurals: list[str]
    singulars: list[str]


def nouns() -> list[Nouns]:
    known, _, _ = topics.PROPERTIES["plural"]
    groups = [Nouns("the ten we labeled", known.parts(True)[1], known.parts(False)[1])]
    for name, words in NOUNS.items():
        plurals = words.split()
        singulars = [SINGULARS.get(word, word.removesuffix("s")) for word in plurals]
        groups.append(Nouns(name, plurals, singulars))
    return groups


def names_for(feature: int) -> list[dict]:
    """On which nouns does a feature fire, if all of them stand in the same six sentences?"""
    rows = []
    for group in nouns():
        plural, singular = (
            w19.in_animal_sentences(words, feature) for words in (group.plurals, group.singulars)
        )
        weak = zip(group.singulars, singular, strict=True)
        rows.append(
            {
                "nouns": group.name,
                "sentences": plural.numel(),
                "fires with the plural": int((plural > 0).sum()),
                "strength with the plural": plural.mean().item(),
                "fires with the singular": int((singular > 0).sum()),
                "by noun": dict(zip(group.plurals, (plural > 0).sum(1).tolist(), strict=True)),
                "singulars that fire": {
                    noun: {"sentences": int((row > 0).sum()), "strongest": row.max().item()}
                    for noun, row in weak
                    if (row > 0).any()
                },
            }
        )
    return rows


# The experiment


def example(one: Property) -> dict:
    """For one property, the first topic and the second: which features do the searches find most
    often, and where do they fire?"""
    texts = crossed.texts()[crossed.NAMES.index(SHOWN) * crossed.ROWS :]
    few, found = FEW // 2, {}
    for name, samples in {
        ALIKE: [(0, 0, FEW)],
        SCENE: [(0, 0, few), (1, 0, few)],
        WORDS: [(0, 0, few), (0, 1, few)],
        BOTH: [(0, 0, few), (1, 1, few)],
    }.items():
        sets = [
            torch.cat([rows_of(scene, words, draw, count) for scene, words, count in samples])
            for draw in range(w19.DRAWS)
        ]
        picks = Counter(one.pick(rows) for rows in sets)
        scores = torch.stack([one.search(rows)[2] for rows in sets])
        usual = [
            {
                "feature": int(one.numbers[pick]),
                "draws": times,
                # [topic, with or without the property], of 60 sentences each
                "fires": (one.columns[: crossed.UNCROSSED, pick] > 0)
                .view(TOPICS, 2, -1)
                .sum(-1)
                .tolist(),
                "score on the third topic": (0.5 + sign * (one.scores[2, pick] - 0.5)).item(),
            }
            for (pick, sign), times in picks.most_common(2)
        ]
        found[name] = {
            "mean on the third topic": scores.mean().item(),
            "draws that guess": int(((scores - 0.5).abs() < 0.05).sum()),
            "usual picks": usual,
        }
    return {
        "property": SHOWN,
        "topics": [topic.name for topic in topics.PROPERTIES[SHOWN]],
        "sentences": {
            f"scene {scene}, words {words}": texts[crossed.first_row(scene, words)]
            for scene in (0, 1)
            for words in (0, 1)
        },
        "found": found,
    }


@torch.no_grad()
def experiment(what_helps: WhatHelps = what_helps, draws: int = w19.DRAWS) -> dict:
    """Change the labels in one way at a time. Then ask how good the best feature is."""
    properties = [Property(rows) for rows in crossed.strengths()]
    table = study(what_helps, properties, draws)
    return {
        "properties": len(properties),
        "draws": draws,
        "features": reported(table),
        "gains of the other six properties": without_the_carriers(table),
        "best for meaningless labels": w19.average(best_for_nothing(properties, draws)),
        "best on two topics, tested on the third": w19.average(
            torch.tensor([one.best_elsewhere() for one in properties])
        ),
        f"{w19.SEVERAL} features together": w19.average(together(properties, draws)),
        "example": example(properties[crossed.NAMES.index(SHOWN)]),
        "nouns": names_for(FEATURE),
    }


# What we print and draw


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def gain(row: dict) -> str:
    return w19.show(row, "+").replace("%", "")


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    features = result["features"]
    lines = [
        (
            f"one of 24,576 features, tested on a new topic. Averages over {result['properties']} "
            f"properties, 6 orders of the topics and {result['draws']} draws"
        ),
        "",
        f"{'how we choose it':<34}{'pairs ranked correctly':>24}{'more than the first':>22}",
    ]
    for name, row in features["scores"].items():
        added = features["gains"].get(name)
        lines.append(f"  {name:<32}{w19.show(row):>24}{gain(added) if added else '':>22}")
    lines += [
        "  (The best feature also saw the labels of the topic that tests it.)",
        "",
        f"{'by property':<16}" + "".join(f"{one:>8}" for one in range(1, len(ARMS) + 1)),
    ]
    for name in crossed.NAMES:
        cells = (percent(row["properties"][name]) for row in features["scores"].values())
        lines.append(f"  {name:<14}" + "".join(f"{one:>8}" for one in cells))
    names = ", ".join(f"{place}: {name}" for place, name in enumerate(ARMS, 1))
    lines += [f"  ({names})", "", f"more than the first, without {' and '.join(CARRIERS)}"]
    for name, row in result["gains of the other six properties"].items():
        low, high = (f"{100 * one:+.1f}" for one in row["interval"])
        lines.append(f"  {name:<46}{100 * row['mean']:>+6.1f} [{low}, {high}]")
    lines += ["", "other ways to choose, and a control"]
    several = f"{w19.SEVERAL} features together"
    for name, row in {
        f"{several}, {ALIKE}": result[several],
        "the best on two topics, all labels": result["best on two topics, tested on the third"],
        "the best for labels that mean nothing": result["best for meaningless labels"],
    }.items():
        lines.append(f"  {name:<46}{w19.show(row):>18}")
    longer = core.saved("W19_models")
    state = longer["GPT-2's state"]
    lines += [
        "",
        "from our longer run (w19_models), over the same eight properties, 20 labels, all alike",
    ]
    for name, row in {
        "one of 768 features": state["768 features"]["scores"][ALIKE],
        "one of 24,576 random directions": state["24,576 random directions"]["scores"][ALIKE],
        "the plain probe": longer["neurons"]["GPT-2"]["plain probe"],
    }.items():
        lines.append(f"  {name:<46}{w19.show(row):>18}")

    shown = result["example"]
    lines += [
        "",
        f"the usual picks for {shown['property']!r} with our sets, for {', '.join(shown['topics'])}",
        f"  {'':<26}{'feature':>8}{'draws':>7}{'last topic':>12}   fires with / without, of 60",
    ]
    for name, found in shown["found"].items():
        for row in found["usual picks"]:
            fires = ", ".join(f"{one:>2} / {other:<2}" for one, other in row["fires"])
            score = percent(row["score on the third topic"])
            lines.append(f"  {name:<26}{row['feature']:>8}{row['draws']:>7}{score:>12}   {fires}")
    for name, found in shown["found"].items():
        lines.append(
            f"  {name}: {percent(found['mean on the third topic'])} on the last topic over "
            f"{w19.DRAWS} draws, and guessing in {found['draws that guess']} of them"
        )
    lines += [f"  {name}: {text}" for name, text in shown["sentences"].items()]

    lines += [
        "",
        f"W19's feature {FEATURE} with other nouns in the six sentences about animals",
        f"  {'':<22}{'plural':>10}{'strength':>10}{'singular':>10}",
    ]
    for row in result["nouns"]:
        plural, singular = (
            f"{row[f'fires with the {kind}']}/{row['sentences']}" for kind in ("plural", "singular")
        )
        lines.append(
            f"  {row['nouns']:<22}{plural:>10}{row['strength with the plural']:>10.1f}{singular:>10}"
        )
    for noun, row in result["nouns"][0]["singulars that fire"].items():
        lines.append(
            f"  ({noun!r} fires in {row['sentences']} of 6, at most {row['strongest']:.1f}. In W19's "
            "own sentences, no singular animal did.)"
        )
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """One row for each way to choose the feature: a small dot per property, a large one for the
    average. The two properties that gain most get their own color."""
    scores = result["features"]["scores"]
    figure, axis = plt.subplots(figsize=(8.6, 4.6), layout="constrained")
    labels = {
        ALIKE: "20 labels, all alike",
        MORE: "100 labels, all alike",
        SCENE: "10 + 10 with another scene",
        WORDS: "10 + 10 with other key words",
        BOTH: "10 + 10 with both",
        BEST: "the best feature,\nchosen with all labels",
    }
    for height, name in enumerate(ARMS):
        for one, score in scores[name]["properties"].items():
            shown = one in CARRIERS
            axis.scatter(
                score,
                height,
                s=44 if shown else 30,
                color=core.ORANGE if shown else core.BLUE,
                alpha=1 if shown else 0.35,
                linewidths=0,
                zorder=3 if shown else 2,
            )
        mean = scores[name]["mean"]
        axis.scatter(mean, height, s=150, color=core.BLUE, edgecolors="white", zorder=4)
        axis.text(
            mean,
            height - 0.24,
            percent(mean),
            color=core.BLUE,
            ha="center",
            va="bottom",
            weight="bold",
        )
    for name, height in zip(CARRIERS, (0, 0.27), strict=True):
        first = scores[ALIKE]["properties"][name]
        place, side = (first + 0.01, "left") if height == 0 else (first, "center")
        axis.text(place, height, name, color=core.ORANGE, va="center", ha=side, weight="bold")
    axis.axvline(0.5, color=core.MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    axis.text(0.503, len(ARMS) - 0.55, "guessing", color=core.MUTED, fontsize=9, va="center")
    axis.set_yticks(range(len(ARMS)), [labels[name] for name in ARMS])
    axis.set_ylim(len(ARMS) - 0.35, -0.65)
    every = [value for row in scores.values() for value in row["properties"].values()]
    axis.set_xlim(min(0.46, *every) - 0.01, 1.02)
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.set_xlabel("Sentence pairs from a new topic ranked correctly", color=core.MUTED)
    core.style(axis, grid="x")
    axis.tick_params(axis="y", labelcolor=core.INK, labelsize=10.5)
    return core.titled(figure, "How we choose one feature (a small dot is one property)")


# The check


def check(function: WhatHelps) -> None:
    for seed in range(4):
        check_with(function, seed)


def check_with(function: WhatHelps, seed: int) -> None:
    """A toy with made-up scores, so that every plausible mistake gives another number."""
    generator = torch.Generator().manual_seed(seed)
    asked: list[tuple[int, int, int]] = []
    seen: list[tuple[Tensor, int]] = []  # what each search returned, and its number of labels
    made = torch.tensor(
        [
            [0.95, 0.94, 0.99],  # the best one
            [0.09, 0.13, 0.08],  # the best one in the other direction
            [0.98, 0.02, 0.97],  # turns around
            [0.999, 0.5, 0.45],  # wins in one topic
            [0.992, 0.985, 0.52],  # and these three win in two
            [0.984, 0.55, 0.991],
            [0.58, 0.993, 0.986],
        ]
    ).T
    table = torch.cat([made, 0.3 + 0.4 * torch.rand(TOPICS, 8, generator=generator)], dim=1)
    table = table[:, torch.randperm(table.shape[1], generator=generator)]
    if seed % 2 == 0:
        table = 1 - table  # now the best one fires less with the property

    def secret(*counts: tuple[int, int, int]) -> Tensor:
        """A made-up score for any set of samples, each given as (scene, words, count)."""
        cells = [0] * TOPICS**2
        for scene, words, count in counts:
            cells[TOPICS * scene + words] += count
        place = sum(count * 201**cell for cell, count in enumerate(cells))
        random = torch.Generator().manual_seed((place * 4 + seed) % (2**61 - 1))
        return torch.rand(TOPICS, generator=random)

    def sample(scene: int, words: int, count: int) -> Tensor:
        assert scene in range(TOPICS) and words in range(TOPICS), (
            "`sample` takes the scene's topic, the key words' topic and a count, in this order. The "
            "topics have the numbers 0, 1 and 2."
        )
        assert 0 < count <= SENTENCES and count % 2 == 0, (
            "Take an even number of labels, so that both kinds are equally many, and at most 120."
        )
        asked.append((scene, words, count))
        return torch.arange(count) + SENTENCES * (TOPICS * scene + words)

    def search(*samples: Tensor) -> Tensor:
        assert samples, "Pass `search` at least one sample."
        rows = torch.cat([torch.as_tensor(one).flatten() for one in samples])
        assert len(rows.unique()) == len(rows), (
            "You passed the same sentences to `search` twice. A copy is not a new label."
        )
        counts = (rows // SENTENCES).bincount(minlength=TOPICS**2).tolist()
        result = secret(
            *((cell // TOPICS, cell % TOPICS, count) for cell, count in enumerate(counts))
        )
        seen.append((result.clone(), len(rows)))
        return result

    kept = table.clone()
    answer = function(search, sample, table)
    assert torch.equal(table, kept), "Your function changed `scores`. Make a copy first."
    assert isinstance(answer, (tuple, list, Tensor)) and len(answer) == len(ARMS), (
        "Return six scores: the 20 labels, more labels, another scene, other key words, both, and "
        "the best feature."
    )
    assert all(torch.as_tensor(one).numel() == 1 for one in answer), (
        "Each of the six scores is one number. `search` returns one per topic, so pick topic 2."
    )
    found = [float(one) for one in answer]

    def close(one: float, other: Tensor | float) -> bool:
        return abs(one - float(other)) < 1e-5

    right = {
        ALIKE: secret((0, 0, 20)),
        MORE: secret((0, 0, 100)),
        SCENE: secret((0, 0, 10), (1, 0, 10)),
        WORDS: secret((0, 0, 10), (0, 1, 10)),
        BOTH: secret((0, 0, 10), (1, 1, 10)),
    }
    mixed = (
        "keep ten labels from topic 0, and take ten that have topic {}'s scene and topic {}'s words"
    )
    recipes = {
        ALIKE: "take 20 labels from topic 0",
        MORE: "take 100 labels from topic 0",
        SCENE: mixed.format(1, 0),
        WORDS: mixed.format(0, 1),
        BOTH: mixed.format(1, 1),
    }
    assert not any(2 in (scene, words) for scene, words, _ in asked), (
        "Topic 2 is for the test. Don't search with its scene or its key words."
    )
    assert not (close(found[2], right[WORDS][2]) and close(found[3], right[SCENE][2])), (
        "You swapped the scene and the key words. `sample` takes the scene first."
    )
    whole = secret((0, 0, 10), (1, 1, 10))[2]
    for place, name, other in ((2, "scene", "key words"), (3, "key words", "scene")):
        assert not close(found[place], whole), (
            f"You changed two things at once. To change the {name}, keep the {other} of topic 0."
        )
        assert not close(found[place], right[(WORDS, SCENE)[place - 2]][2]), (
            f"Set {place + 1} should change the {name}, but it changes the {other}."
        )
    for place, (name, scores) in enumerate(right.items()):
        for topic in (0, 1):
            assert not any(close(found[place], result[topic]) for result, _ in seen), (
                f"{name}: you scored topic {topic}. Every search is tested on topic 2."
            )
        needed = MANY if name == MORE else FEW
        used = next((count for result, count in seen if close(found[place], result[2])), needed)
        assert used == needed, (
            f"{name}: this search saw {used} labels. Hold the number of labels fixed: every search "
            "sees 20 in total, and only 'more' sees 100. Otherwise you can't tell whether the number "
            "helped or the kind."
        )
        if place > 1:
            cell = ((1, 0), (0, 1), (1, 1))[place - 2]
            assert not close(found[place], secret((*cell, 20))[2]), (
                f"{name}: keep ten of the old labels, and replace only the other ten. Without the old "
                "ones you ask another question: is this set better on its own?"
            )
            uneven = [((0, 0, 20 - new), (*cell, new)) for new in range(2, 20, 2) if new != 10]
            assert not any(close(found[place], secret(*cells)[2]) for cells in uneven), (
                f"{name}: mix half and half, ten old labels and ten new ones."
            )
        if name == BOTH:
            assert not close(found[place], secret((1, 0, 10), (0, 1, 10))[2]), (
                "This is a fair design, too, but each of your sentences changes only one thing. For "
                f"'both', {recipes[BOTH]}."
            )
        assert close(found[place], scores[2]), (
            f"The score for {name!r} is off. For this search, {recipes[name]}. Then score topic 2."
        )

    either, average = torch.maximum(table, 1 - table), table.mean(0)
    if close(found[5], torch.maximum(average, 1 - average).max()):
        return
    assert not close(found[5], either.max(1).values.mean()), (
        "You took another feature in each topic. The question is whether one feature serves all "
        "three."
    )
    assert not close(found[5], either.mean(0).max()), (
        "Your feature fires more with the property in one topic and less in another. Average over "
        "the topics first, then decide about the direction."
    )
    assert not close(found[5], average.max()), (
        "The best feature may fire less with the property. A score of 0.1 is as good as 0.9."
    )
    assert not close(found[5], (1 - average).max()), (
        "You only looked at features that fire less with the property. Here the best one fires more."
    )
    for left_out in range(TOPICS):
        two = table[[topic for topic in range(TOPICS) if topic != left_out]].mean(0)
        pick = (two - 0.5).abs().argmax()
        wrong = [0.5 + abs(row[pick] - 0.5) for row in (two, average, table[left_out])]
        assert not any(close(found[5], one) for one in wrong), (
            f"You chose the best feature without topic {left_out}. It has to serve all three topics."
        )
    assert not close(found[5], either[2, (average - 0.5).abs().argmax()]), (
        "For the best feature, return its average over the three topics, not its score on topic 2."
    )
    raise AssertionError(
        "The last score is off. Average every feature over the topics, take the best, and return its "
        "average."
    )


# The mistake that makes any dictionary look good: another feature in each topic.
BROKEN = '''
def broken_what_helps(search, sample, scores):
    found = [search(sample(0, 0, count))[2] for count in (20, 100)]
    for scene, words in ((1, 0), (0, 1), (1, 1)):
        found.append(search(sample(0, 0, 10), sample(scene, words, 10))[2])
    best = torch.maximum(scores, 1 - scores).max(1).values  # the best feature of each topic
    return [*found, best.mean()]
'''
BROKEN_RUN = "w19b.experiment(what_helps=broken_what_helps, draws=2)"


if __name__ == "__main__":
    core.command("W19b", experiment, summary, draw)
