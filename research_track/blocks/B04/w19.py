"""W19: you search 24,576 features with 20 labeled sentences. What did you find?

We look for one feature that tells two kinds of sentences apart, for ten properties. Then we change
the topic, and compare the feature with a linear probe on GPT-2's state, fitted on the same labels.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from functools import lru_cache
from itertools import product
from typing import NamedTuple

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries
from . import topics

LABELS, DRAWS = 20, 20
LABELINGS = REAL, PER_WORD, PER_SENTENCE = (
    "the real labels",
    "invented, one per key word",
    "invented, one per sentence",
)
RIDGE = 0.1  # relative to the mean squared length of the centered rows
PASSES, FAILS = 0.95, 0.7
SEVERAL = 20
NAMES = tuple(topics.PROPERTIES)
TOPICS, HALF = 3, topics.COUNT
TRUTH = torch.arange(2 * HALF) < HALF  # the labels of one topic's sentences, in order
PROBES = (
    "one feature",
    "20 features",
    "state",
    "state, difference of means",
    "word embeddings",
    "one word",
    "number of tokens",
)
SHOWN = "plural"


def find_feature(codes: Tensor, labels: Tensor) -> tuple[Tensor, int]:
    """Find every feature that separates the two kinds of sentences, then pick the clearest one.

    `codes` is [sentence, feature]: how strongly each feature fires. `labels` is [sentence], True
    for a sentence with the property. Return two things:
    - one True or False per feature: True if all sentences with the property score strictly higher
      than all sentences without it, or all strictly lower,
    - the index of the clearest of these features, or of all features if none of them separates.
    The clearest feature has the largest distance between the averages of the two kinds, divided by
    the square root of their summed variances.
    """
    having, lacking = codes[labels], codes[~labels]
    higher = having.amin(0) > lacking.amax(0)
    lower = having.amax(0) < lacking.amin(0)
    perfect = higher | lower
    spread = (having.var(0) + lacking.var(0)).sqrt() + 1e-6
    clarity = (having.mean(0) - lacking.mean(0)).abs() / spread
    if perfect.any():
        clarity = clarity * perfect
    return perfect, int(clarity.argmax())


Search = Callable[[Tensor, Tensor], tuple[Tensor, int]]


def call(function: Search, codes: Tensor, labels: Tensor) -> tuple[Tensor, int]:
    """Call your function. Lists are as good as tensors."""
    perfect, pick = function(codes, labels)
    return torch.as_tensor(perfect).bool(), int(pick)


# What the probes see: one row per sentence, the average over its tokens


class Tokens(NamedTuple):
    """All tokens of all sentences in one row, without the beginning-of-text tokens."""

    ids: Tensor
    sentence: Tensor  # which sentence each token belongs to
    states: Tensor  # centered, after 8 blocks, [token, 768]

    def average(self, values: Tensor) -> Tensor:
        """From one row per token to one row per sentence."""
        lengths = self.sentence.bincount()
        total = torch.zeros(len(lengths), values.shape[1]).index_add_(0, self.sentence, values)
        return total / lengths[:, None]


def read(texts: list[str]) -> Tokens:
    """Run GPT-2's first 8 blocks, in batches of one length."""
    tokenizer, _ = core.load()
    rows = [tokenizer(text).input_ids for text in texts]
    lengths = torch.tensor([len(row) for row in rows])
    states: list[Tensor] = [torch.empty(0)] * len(rows)
    for length in lengths.unique():
        for part in (lengths == length).nonzero()[:, 0].split(128):
            tokens = torch.tensor([[tokenizer.bos_token_id, *rows[index]] for index in part])
            found = dictionaries.states_before_dictionary(tokens)[:, 1:]
            for index, state in zip(part.tolist(), found, strict=True):
                states[index] = state
    ids = torch.tensor([token for row in rows for token in row])
    return Tokens(ids, torch.arange(len(rows)).repeat_interleave(lengths), torch.cat(states))


@lru_cache(maxsize=1)
def read_sentences() -> Tokens:
    return read([sentence.text for sentence in topics.sentences()])


def by_property(rows: Tensor) -> Tensor:
    """[property, sentence, column]. Each property has 3 topics of 120 sentences in a row."""
    return rows.view(-1, TOPICS * len(TRUTH), rows.shape[1])


@lru_cache(maxsize=2)
def sentence_codes(width: int) -> Tensor:
    return average_codes(read_sentences(), width)


def per_sentence(tokens: Tokens, width: int) -> Tensor:
    """How strongly each feature fires on average in each sentence, [sentence, feature]."""
    dictionary = dictionaries.dictionary(width)
    lengths = tokens.sentence.bincount()
    total = torch.zeros(len(lengths), len(dictionary.read))
    for part in torch.arange(len(tokens.ids)).split(2048):
        total.index_add_(0, tokens.sentence[part], dictionary.encode(tokens.states[part]))
    return total / lengths[:, None]


def average_codes(tokens: Tokens, width: int) -> Tensor:
    return by_property(per_sentence(tokens, width))


def other_inputs(tokens: Tokens) -> dict[str, Tensor]:
    """What the rivals of the feature see."""
    _, model = core.load()
    vocabulary, column = tokens.ids.unique(return_inverse=True)
    counts = torch.zeros(int(tokens.sentence[-1]) + 1, len(vocabulary))
    counts.index_put_((tokens.sentence, column), torch.ones(len(column)), accumulate=True)
    return {
        "states": by_property(tokens.average(tokens.states)),
        "embeddings": by_property(tokens.average(model.transformer.wte.weight[tokens.ids])),
        "words": by_property(counts),
        "length": by_property(counts.sum(1, keepdim=True)),
    }


# Scores


def auc(scores: Tensor, labels: Tensor) -> Tensor:
    """Take one sentence with the property and one without. How often does the first score higher?

    One answer per column of `scores`, over all such pairs. A tie counts as half.
    """
    varied = (scores != scores[0]).any(0)
    having, lacking = scores[:, varied][labels][:, None], scores[:, varied][~labels]
    higher, level = (having > lacking).sum((0, 1)), (having == lacking).sum((0, 1))
    result = torch.full((scores.shape[1],), 0.5)
    result[varied] = (higher + level / 2) / (labels.sum() * (~labels).sum())
    return result


def difference(rows: Tensor, labels: Tensor) -> Tensor:
    return rows[labels].mean(0) - rows[~labels].mean(0)


def ridge(rows: Tensor, labels: Tensor) -> Tensor:
    """A linear probe: one weight per column, from a few labeled rows."""
    rows = (rows - rows.mean(0)).double()
    products = rows @ rows.T
    penalty = RIDGE * products.diagonal().mean() * torch.eye(len(rows), dtype=torch.float64)
    targets = labels.double() * 2 - 1
    return (rows.T @ torch.linalg.solve(products + penalty, targets)).float()


def best_columns(rows: Tensor, labels: Tensor) -> Tensor:
    """The columns that vary, best first: by AUC on these rows, then by the clearest gap."""
    varied = (rows != rows[0]).any(0).nonzero()[:, 0]
    rows = rows[:, varied]
    spread = (rows[labels].var(0) + rows[~labels].var(0)).sqrt() + 1e-6
    clearest = (difference(rows, labels) / spread).abs().argsort(descending=True, stable=True)
    good = (auc(rows, labels) - 0.5).abs()[clearest]
    return varied[clearest[good.argsort(descending=True, stable=True)]]


def one_column(values: Tensor, train: Tensor, labels: Tensor) -> Tensor:
    """One column as a score, turned so that higher means that the property is there."""
    return values * torch.sign(2 * auc(values[train, None], labels) - 1)


# The experiment


def choices(draws: int, row: int) -> Tensor:
    """Random orders of one topic's sentences, [draw, with or without the property, 60]."""
    generator = torch.Generator().manual_seed(row)
    order = torch.rand(draws, 2, HALF, generator=generator).argsort(-1)
    return order + torch.tensor([0, HALF])[:, None]


def every_score(chosen: Tensor, inputs: dict[str, Tensor], train: Tensor, labels: Tensor) -> Tensor:
    """Fit all probes on the same rows, and score every sentence: [sentence, probe].

    `chosen` holds the one feature we pick, then the 20 best ones.
    """
    states, embeddings = inputs["states"], inputs["embeddings"]
    words, length = inputs["words"], inputs["length"]
    word = int(best_columns(words[train], labels)[0])
    return torch.stack(
        [
            one_column(chosen[:, 0], train, labels),
            chosen[:, 1:] @ ridge(chosen[train, 1:], labels),
            states @ ridge(states[train], labels),
            states @ difference(states[train], labels),
            embeddings @ ridge(embeddings[train], labels),
            one_column(words[:, word], train, labels),
            one_column(length[:, 0], train, labels),
        ],
        dim=1,
    )


def per_topic(scores: Tensor) -> Tensor:
    """The AUC of each column in each topic, as [topic, column]."""
    return torch.stack([auc(rows, TRUTH) for rows in scores.split(len(TRUTH))])


def study(find_feature: Search, codes: Tensor, inputs: dict[str, Tensor], draws: int) -> dict:
    """One property: 20 labels from one topic, or 10 from each of two, then a topic without labels."""
    truth, half = TRUTH.repeat(TOPICS), LABELS // 2
    orders = [choices(draws, topic) + topic * len(TRUTH) for topic in range(TOPICS)]
    everywhere = per_topic(codes)
    same, mixed = torch.zeros(2, TOPICS, draws, len(PROBES))
    new = torch.full((TOPICS, TOPICS, draws, len(PROBES)), torch.nan)
    picks = torch.zeros(TOPICS, draws, dtype=torch.long)
    counts, passed, moved = [], [], []

    def search(train: Tensor) -> tuple[Tensor, int, Tensor]:
        """The perfect features, the one we pick, and every sentence's score from every probe."""
        few, labels = codes[train], truth[train]
        perfect, pick = call(find_feature, few, labels)
        chosen = codes[:, [pick, *best_columns(few, labels)[:SEVERAL].tolist()]]
        return perfect, pick, every_score(chosen, inputs, train, labels)

    for topic, order in enumerate(orders):
        others = [other for other in range(TOPICS) if other != topic]
        for draw in range(draws):
            train, unseen = order[draw, :, :half].flatten(), order[draw, :, half:].flatten()
            perfect, picks[topic, draw], scores = search(train)
            same[topic, draw] = auc(scores[unseen], truth[unseen])
            new[topic, others, draw] = per_topic(scores)[others]

            columns = perfect.nonzero()[:, 0]
            upward = difference(codes[:, columns][train], truth[train]) > 0
            home = auc(codes[:, columns][unseen], truth[unseen])
            away = everywhere[others][:, columns]
            home, away = (torch.where(upward, one, 1 - one) for one in (home, away))
            counts.append(len(columns))
            passed.append(home > PASSES)
            moved.append(away)

            pairs = [orders[other][draw, :, : half // 2] for other in others]
            mixed[topic, draw] = per_topic(search(torch.cat(pairs).flatten())[2])[topic]
    away, usual = torch.cat(moved, dim=1), int(picks[0].mode().values)
    alone = everywhere[:, usual] if everywhere[0, usual] > 0.5 else 1 - everywhere[:, usual]
    return {
        "same": same.mean((0, 1)),
        "new": new.nanmean((0, 1, 2)),
        "from each topic": new.nanmean((1, 2)),
        "usual pick on other topics": alone[1:].mean().item(),
        "third topic": new[:2, 2].mean((0, 1)),  # we wrote it last, so it only tests
        "two topics": mixed.mean((0, 1)),
        "found": sum(counts) / len(counts),
        "nothing found": counts.count(0),
        "away": away.flatten(),
        "away after passing": away[:, torch.cat(passed)].flatten(),
        "pick": usual,
        "picked": int((picks[0] == usual).sum()),
    }


@lru_cache(maxsize=1)
def key_words() -> Tensor:
    """Index the distinguishing template fragment by [property, topic, sentence]. Use the
    middle, or the start when both classes have the same middles. Fragments can span words."""
    rows = []
    for sentence in topics.sentences():
        topic = topics.PROPERTIES[sentence.property][sentence.topic]
        slot = 0 if topic.middles == topic.other_middles else 1
        words = topic.parts(True)[slot] + topic.parts(False)[slot]
        found = [word for word in topic.parts(sentence.label)[slot] if word in sentence.text]
        rows.append(words.index(max(found, key=len)))
    return torch.tensor(rows).view(-1, TOPICS, len(TRUTH))


def invented(groups: Tensor, generator: torch.Generator) -> Tensor:
    """Labels that mean nothing: half of the groups get True. Sentences of one group share it."""
    different = groups.unique()
    order = torch.randperm(len(different), generator=generator)
    return torch.isin(groups, different[order[: len(different) // 2]])


def luck(
    find_feature: Search, codes: Tensor, states: Tensor, words: Tensor, count: int, draws: int
) -> dict[str, dict]:
    """How often does a feature separate `count` sentences from one topic? We ask with the real
    labels and with invented ones. Give labels to whole fragments or to sentences."""
    generator = torch.Generator().manual_seed(count)
    half, labels = count // 2, torch.arange(count) < count // 2
    orders = [choices(draws, topic) for topic in range(TOPICS)]
    result = {}
    for kind in LABELINGS:
        found, lines = torch.zeros(len(codes), TOPICS, draws), 0
        for name, topic, draw in product(range(len(codes)), range(TOPICS), range(draws)):
            groups = words[name, topic] if kind == PER_WORD else torch.arange(len(TRUTH))
            if kind == REAL:
                rows = orders[topic][draw, :, :half].flatten()
            else:
                fake = invented(groups, generator)
                sides = [side.nonzero()[:, 0] for side in (fake, ~fake)]
                rows = torch.cat(
                    [side[torch.randperm(len(side), generator=generator)[:half]] for side in sides]
                )
            rows = topic * len(TRUTH) + rows
            found[name, topic, draw] = call(find_feature, codes[name][rows], labels)[0].sum()
            points = (states[name][rows] - states[name][rows].mean(0)).double()
            targets = labels.double() * 2 - 1
            line = torch.linalg.lstsq(points, targets[:, None], driver="gelsd").solution[:, 0]
            lines += int(((points @ line > 0) == labels).all())
        hits, tries = int((found > 0).sum()), found.numel()
        rates = (found > 0).float().mean((1, 2))  # one per property, the unit of our intervals
        result[kind] = {
            "hits": hits,
            "tries": tries,
            "share": hits / tries,
            # Without a single hit there is nothing to resample, so there we count the tries.
            "interval": core.interval(rates) if hits else core.wilson(hits, tries),
            "hits by property": (found > 0).sum((1, 2)).tolist(),
            "features found": found.mean().item(),
            "a line in the state": lines / tries,
        }
    return result


def transfer(find_feature: Search, table: Tensor, draws: int) -> Tensor:
    """The AUC of the one column we pick, [same or new topic, property], with the usual labels."""
    truth, result = TRUTH.repeat(TOPICS), torch.zeros(2, len(table), TOPICS, draws)
    for name, columns in enumerate(table):
        for topic in range(TOPICS):
            others = [other for other in range(TOPICS) if other != topic]
            for draw, order in enumerate(choices(draws, topic) + topic * len(TRUTH)):
                train, unseen = (
                    part.flatten() for part in order.split([LABELS // 2, HALF - LABELS // 2], dim=1)
                )
                _, pick = call(find_feature, columns[train], truth[train])
                scores = one_column(columns[:, pick], train, truth[train])[:, None]
                result[0, name, topic, draw] = auc(scores[unseen], truth[unseen])[0]
                result[1, name, topic, draw] = per_topic(scores)[others].mean()
    return result.mean((2, 3))


def other_searches(
    find_feature: Search, states: Tensor, draws: int
) -> Iterator[tuple[str, Tensor]]:
    """The same search, but in other columns than the features of the largest dictionary."""

    def only_higher(codes: Tensor, labels: Tensor) -> tuple[Tensor, int]:
        """Silence the features that fire more without the property."""
        return call(find_feature, codes * (difference(codes, labels) > 0), labels)

    widths = sorted(dictionaries.WIDTHS, reverse=True)
    codes, count, few = sentence_codes(widths[0]), widths[0], widths[-1]
    generator = torch.Generator().manual_seed(0)
    directions = torch.nn.functional.normalize(torch.randn(count, 768, generator=generator), dim=1)
    yield f"{count:,} random directions", transfer(find_feature, states @ directions.T, draws)
    for width in widths[1:]:
        yield f"{width:,} features", transfer(find_feature, sentence_codes(width), draws)
    parts = [torch.randperm(count, generator=generator)[:few] for _ in range(5)]
    results = [transfer(find_feature, codes[:, :, part], draws) for part in parts]
    yield f"{few} of the {count:,}", torch.stack(results).mean(0)
    yield "fires more with it", transfer(only_higher, codes, draws)


def strength(feature: int, states: Tensor) -> Tensor:
    """How strongly one feature fires on each token."""
    dictionary = dictionaries.dictionary()
    direction, threshold = dictionary.read[feature], dictionary.threshold[feature]
    return torch.relu((states - dictionary.center) @ direction + threshold)


def fires_on(feature: int, name: str) -> list[dict]:
    """In how many sentences of each topic a feature fires, and on which word it does so most."""
    tokenizer, _ = core.load()
    tokens = read_sentences()
    first = NAMES.index(name) * TOPICS * len(TRUTH)
    inside = (tokens.sentence >= first) & (tokens.sentence < first + TOPICS * len(TRUTH))
    ids, sentence = tokens.ids[inside], tokens.sentence[inside] - first
    fires = strength(feature, tokens.states[inside])
    rows = []
    for topic, about in enumerate(topics.PROPERTIES[name]):
        row: dict = {"topic": about.name}
        for label, key in ((0, "with the property"), (1, "without it")):
            here = sentence // HALF == 2 * topic + label
            total = torch.zeros(len(tokenizer)).index_add_(0, ids[here], fires[here])
            row[key] = {
                "sentences": len(sentence[here][fires[here] > 0].unique()),
                "mostly on": tokenizer.decode([int(total.argmax())]) if total.any() else "",
            }
        rows.append(row)
    return rows


def in_the_same_frames(feature: int, name: str) -> list[dict]:
    """Put the words of all topics into the same frames: the first start and end of each topic."""
    group = topics.PROPERTIES[name]
    rows = []
    for topic in group:
        texts = [
            f"{frame.parts(True)[0][0]} {word} {frame.parts(True)[2][0]}"
            for frame in group
            for word in topic.parts(True)[1]
        ]
        tokens = read(texts)
        fires = tokens.average(strength(feature, tokens.states)[:, None]) > 0
        rows.append({"topic": topic.name, "fires": int(fires.sum()), "of": len(texts)})
    return rows


@torch.no_grad()
def in_animal_sentences(nouns: Sequence[str], feature: int) -> Tensor:
    """Put each noun into six of the sentences about animals. How strongly does a feature fire, on
    the word where it fires most? Returns [noun, sentence]."""
    starts, _, ends = topics.PROPERTIES["plural"][0].parts(True)
    frames = [(start, ends[place % len(ends)]) for place, start in enumerate(starts)]
    tokens = read([f"{start} {noun} {end}" for noun in nouns for start, end in frames])
    most = torch.zeros(len(nouns) * len(frames))
    most.scatter_reduce_(0, tokens.sentence, strength(feature, tokens.states), "amax")
    return most.view(len(nouns), len(frames))


def try_nouns(nouns: str, feature: int = 2830) -> None:
    """Print on which of your nouns a feature fires. Separate them with spaces."""
    words = nouns.replace(",", " ").split()
    for noun, row in zip(words, in_animal_sentences(words, feature), strict=True):
        print(
            f"{noun:<16} fires in {int((row > 0).sum())} of {len(row)}, strength {row.mean():.1f}"
        )


def examples(feature: int, name: str) -> list[dict]:
    """The first sentence of each kind in the first topic, and one with the property from the next."""
    tokenizer, _ = core.load()
    tokens, texts, rows = read_sentences(), topics.sentences(), []
    first = NAMES.index(name) * TOPICS * len(TRUTH)
    for index in (first, first + HALF, first + len(TRUTH)):
        here = tokens.sentence == index
        fires = strength(feature, tokens.states[here])
        word = tokenizer.decode([int(tokens.ids[here][fires.argmax()])]).strip()
        rows.append(
            {
                "text": texts[index].text,
                "fires": fires.max().item(),
                "on": word if fires.any() else "",
            }
        )
    return rows


def average(values: Tensor) -> dict:
    """The mean over properties, with an interval. One number per property."""
    return {"mean": values.mean().item(), "interval": core.interval(values)}


def compared(one: Tensor, other: Tensor) -> dict:
    """A paired difference, and on how many properties it is more than 0.01 either way."""
    gap = one - other
    return average(gap) | {"higher": int((gap > 0.01).sum()), "lower": int((gap < -0.01).sum())}


def histogram(values: Tensor) -> dict[str, float]:
    """The share of the values near each multiple of 0.05."""
    steps = (values * 20).round().long()
    return {
        f"{step / 20:.2f}": count / len(values)
        for step, count in enumerate(steps.bincount().tolist())
        if count
    }


@torch.no_grad()
def experiment(find_feature: Search = find_feature, draws: int = DRAWS) -> dict:
    """Search with 20 labels from one topic. Then test what you found on other topics."""
    codes, inputs = sentence_codes(24576), other_inputs(read_sentences())
    chance = {
        str(count): luck(find_feature, codes, inputs["states"], key_words(), count, draws)
        for count in (LABELS // 2, LABELS)
    }
    studies = [
        study(find_feature, codes[row], {key: one[row] for key, one in inputs.items()}, draws)
        for row in range(len(NAMES))
    ]
    kinds = ("same", "new", "third topic", "two topics")
    tables = {kind: torch.stack([one[kind] for one in studies]) for kind in kinds}
    feature, state, embeddings = (
        PROBES.index(name) for name in ("one feature", "state", "word embeddings")
    )
    new = tables["new"]
    passing = [one["away after passing"] for one in studies if len(one["away after passing"])]
    shown = studies[NAMES.index(SHOWN)]
    return {
        "sentences": len(NAMES) * TOPICS * len(TRUTH),
        "labels": LABELS,
        "draws": draws,
        "luck": chance,
        "probes": {
            name: {kind: average(tables[kind][:, column]) for kind in kinds}
            for column, name in enumerate(PROBES)
        },
        "on the new topic": {
            "state minus feature": compared(new[:, state], new[:, feature]),
            "embeddings minus feature": compared(new[:, embeddings], new[:, feature]),
            "two topics minus one, feature": compared(
                tables["two topics"][:, feature], new[:, feature]
            ),
        },
        "the same search in": {
            name: {
                "same": average(same),
                "new": average(away),
                "minus feature": compared(away, new[:, feature]),
            }
            for name, (same, away) in other_searches(find_feature, inputs["states"], draws)
        },
        "perfect features": {
            "found": sum(one["found"] for one in studies) / len(studies),
            "searches": len(NAMES) * TOPICS * draws,
            "searches without one": sum(one["nothing found"] for one in studies),
            "fail later though they passed": average(
                torch.stack([(one < FAILS).float().mean() for one in passing])
            )
            if len(passing) > 1
            else None,
        },
        "properties": {
            name: {
                "found": one["found"],
                "same topic": one["same"][feature].item(),
                "new topic": one["new"][feature].item(),
                "state": one["new"][state].item(),
                "word embeddings": one["new"][embeddings].item(),
                "every perfect feature": histogram(one["away"]),
                "usual pick": one["pick"],
                "fires": fires_on(one["pick"], name)[0],
            }
            for name, one in zip(NAMES, studies, strict=True)
        },
        "example": {
            "feature": shown["pick"],
            "picked": shown["picked"],
            "on the other topics": {
                "feature": shown["usual pick on other topics"],
                "state": shown["from each topic"][0, state].item(),
            },
            "from each topic": {
                topic.name: share
                for topic, share in zip(
                    topics.PROPERTIES[SHOWN],
                    shown["from each topic"][:, feature].tolist(),
                    strict=True,
                )
            },
            "fires": fires_on(shown["pick"], SHOWN),
            "in the same frames": in_the_same_frames(shown["pick"], SHOWN),
            "sentences": examples(shown["pick"], SHOWN),
        },
    }


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def show(row: dict, sign: str = "") -> str:
    low, high = (f"{100 * one:{sign}.0f}" for one in row["interval"])
    return f"{100 * row['mean']:{sign}.0f}% [{low}, {high}]"


def summary(result: dict) -> str:
    """Every number that the guide quotes, then the feature from the opening example."""
    lines = [
        (
            f"{result['sentences']:,} sentences, {len(result['properties'])} properties, "
            f"{result['labels']} labels at a time, {result['draws']} draws"
        ),
        "",
        f"{'does a feature separate them?':<34}{'tries':>12}{'share':>16}{'features found':>17}",
    ]
    per_fragment = "invented, one per fragment"
    for count, rows in result["luck"].items():
        lines.append(f" {count} sentences")
        for kind, row in rows.items():
            share = show({"mean": row["share"], "interval": row["interval"]})
            tries = f"{row['hits']} of {row['tries']}"
            label = per_fragment if kind == PER_WORD else kind
            lines.append(f"  {label:<32}{tries:>12}{share:>16}{row['features found']:>17,.2f}")
    by_word = result["luck"][str(LABELS)][PER_WORD]
    hits = zip(NAMES, by_word["hits by property"], strict=True)
    tries = by_word["tries"] // len(NAMES)
    line = min(
        row["a line in the state"] for rows in result["luck"].values() for row in rows.values()
    )
    share = "every try" if line == 1 else f"{percent(line)} of the tries or more"
    lines += [
        "  (95% intervals over the properties. With 0 hits, over the tries.",
        f"   {LABELS} sentences, {per_fragment}, by property, of {tries} tries each:",
        "   " + ", ".join(f"{name} {count}" for name, count in hits) + ".",
        f"   A line in the state separates them in {share}.)",
        "",
        f"{'pairs ranked correctly':<28}{'same topic':>16}{'new topic':>16}{'on topic 3':>16}",
    ]
    for name, row in result["probes"].items():
        cells = [show(row[kind]) for kind in ("same", "new", "third topic")]
        lines.append(f"  {name:<26}{cells[0]:>16}{cells[1]:>16}{cells[2]:>16}")
    lines += [
        "  (A pair is one sentence with the property and one without, and a tie counts half.",
        "   Averages over the properties, with 95% intervals.",
        "   On topic 3: labels from topic 1 or 2, tested on the topic that we wrote last.)",
        "",
        "on the new topic, in points",
    ]
    for name, row in result["on the new topic"].items():
        if name.startswith("two topics"):
            continue  # the second exercise asks for it
        lines.append(
            f"  {name:<34}{show(row, '+').replace('%', ''):>16}"
            f"   higher on {row['higher']}, lower on {row['lower']}"
        )
    lines += [
        "",
        f"{'the same search in':<28}{'same topic':>16}{'new topic':>16}{'minus one feature':>21}",
    ]
    for name, row in result["the same search in"].items():
        gap = show(row["minus feature"], "+").replace("%", "")
        lines.append(f"  {name:<26}{show(row['same']):>16}{show(row['new']):>16}{gap:>21}")
    few = min(dictionaries.WIDTHS)
    lines += [
        f"  ({few} of the 24,576: chosen at random, the average of five choices.",
        "   Fires more with it: only features that fire more with the property than without.)",
    ]
    perfect = result["perfect features"]
    lines += [
        "",
        (
            f"perfect features per search: {perfect['found']:,.1f}, but none in "
            f"{perfect['searches without one']} of {perfect['searches']} searches. "
            "Then we pick the clearest of all."
        ),
    ]
    if perfect["fail later though they passed"]:
        share = show(perfect["fail later though they passed"])
        lines.append(
            f"  of those above {percent(PASSES)} on unseen sentences of the same topic, "
            f"{share} fall below {percent(FAILS)} on a new one"
        )
    lines += [
        "",
        (
            f"{'one feature':<15}{'found':>8}{'same topic':>12}{'new topic':>11}{'state':>7}"
            f"{'embeddings':>12}   usual pick, mostly fires on"
        ),
    ]
    for name, row in result["properties"].items():
        words = [row["fires"][kind]["mostly on"] for kind in ("with the property", "without it")]
        kind = 0 if words[0] else 1
        lines.append(
            f"  {name:<13}{row['found']:>8,.1f}{percent(row['same topic']):>12}"
            f"{percent(row['new topic']):>11}{percent(row['state']):>7}"
            f"{percent(row['word embeddings']):>12}   {row['usual pick']:>5} {words[kind]!r}"
            f"{' (without the property)' if kind else ''}"
        )
    shown = result["example"]
    lines += [
        "",
        (
            f"feature {shown['feature']}, picked in {shown['picked']} of {result['draws']} "
            f"searches for {SHOWN!r} in sentences about {shown['fires'][0]['topic']}"
        ),
        (
            f"  pairs ranked correctly on the other topics: "
            f"{percent(shown['on the other topics']['feature'])}, against "
            f"{percent(shown['on the other topics']['state'])} for the probe on the state"
        ),
        "  what we pick with labels from "
        + ", ".join(f"{name}: {percent(one)}" for name, one in shown["from each topic"].items()),
    ]
    for row in shown["fires"]:
        lines.append(
            f"  {row['topic']:<9}fires in {row['with the property']['sentences']:>2} of {HALF} "
            f"with the property, {row['without it']['sentences']:>2} of {HALF} without it"
        )
    frames = (
        f"{row['topic']} {row['fires']} of {row['of']}" for row in shown["in the same frames"]
    )
    lines.append(f"  every plural noun in the same {TOPICS} frames, fires on: {', '.join(frames)}")
    for row in shown["sentences"]:
        fires = f"{row['fires']:4.1f} on {row['on']!r}" if row["on"] else "silent"
        lines.append(f"  {row['text']:<52}{fires}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """One row per property: every perfect feature, the one we pick, and the two rivals."""
    rows = sorted(result["properties"].items(), key=lambda one: -one[1]["new topic"])
    places = [float(one) for _, row in rows for one in row["every perfect feature"]]
    figure, axis = plt.subplots(figsize=(7.4, 5.4), layout="constrained")
    axis.set_xlim(min([0.45, *places]) - 0.03, 1.03)
    axis.set_ylim(-0.6, len(rows) + 0.4)
    axis.axvline(0.5, color=core.MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
    marks = {
        "new topic": ("the one we pick", core.ORANGE, "D", 60),
        "word embeddings": ("word embeddings", core.MUTED, "|", 170),
        "state": ("state", core.BLUE, "o", 62),
    }
    for height, (_, row) in enumerate(rows):
        shares = row["every perfect feature"]
        level, areas = [height] * len(shares), [900 * share for share in shares.values()]
        axis.scatter(
            [float(place) for place in shares],
            level,
            s=areas,
            color=core.ORANGE,
            alpha=0.25,
            linewidths=0,
        )
        for key, (_, color, marker, size) in marks.items():
            axis.scatter(row[key], height, s=size, color=color, marker=marker, zorder=3)

    # The top line names each mark.
    across = axis.get_yaxis_transform()
    names = [("every perfect feature", core.ORANGE, "o", 200), *marks.values()]
    for start, (name, color, marker, size) in zip((0.02, 0.34, 0.59, 0.88), names, strict=True):
        dot = axis.scatter(start, len(rows), s=size, color=color, marker=marker, transform=across)
        if size == 200:
            dot.set(alpha=0.25, linewidth=0)
        axis.annotate(
            name,
            (start, len(rows)),
            (10, 0),
            xycoords=across,
            textcoords="offset points",
            va="center",
            color=color,
            fontweight="bold",
        )
    axis.set_yticks(range(len(rows)), [name for name, _ in rows])
    axis.xaxis.set_major_formatter(lambda value, _: percent(value))
    axis.set_xlabel("Sentence pairs from a new topic ranked correctly", color=core.MUTED)
    core.style(axis)
    return core.titled(figure, "20 labels from one topic, tested on another")


# The check


def check(function: Search) -> None:
    generator = torch.Generator().manual_seed(0)
    for labels in ([0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0], [1, 0, 1, 1, 1, 0, 1, 0]):
        check_with(function, torch.tensor(labels, dtype=torch.bool), generator)
    check_pick(function, generator)
    check_speed(function, generator)


def slowly(codes: Tensor, labels: Tensor) -> Tensor:
    """The answer, by comparing every pair of sentences."""
    gaps = codes[labels][:, None] - codes[~labels]
    return (gaps > 0).all((0, 1)) | (gaps < 0).all((0, 1))


def check_with(function: Search, labels: Tensor, generator: torch.Generator) -> None:
    def feature(having: float, lacking: float, *changes: tuple[bool, float]) -> Tensor:
        """The same strength for every sentence of a kind, then a change to the last of a kind."""
        column = torch.where(labels, having, lacking)
        for kind, value in changes:
            column[(labels == kind).nonzero()[-1]] = value
        return column

    cases = [
        (
            feature(3, 0, (True, 2), (False, 1)),
            "A feature that always fires more strongly with the property separates the sentences.",
        ),
        (
            feature(0, 3, (True, 1), (False, 2)),
            "Look in both directions. A feature can also fire only when the property is missing.",
        ),
        (
            feature(0, 0),
            (
                "A silent feature gives 0 to every sentence, so it separates nothing. "
                "The gap has to be strict."
            ),
        ),
        (
            feature(9, 0, (True, 1), (False, 2)),
            (
                "One sentence is on the wrong side here. Compare the weakest sentence of one kind with "
                "the strongest of the other, not their averages."
            ),
        ),
        (
            feature(4, 0, (True, 2), (False, 2)),
            (
                "Two sentences of different kinds get the same strength here, so the gap has to be "
                "strict."
            ),
        ),
        (
            feature(8, 3, (True, 7), (False, 1)),
            (
                "A feature may fire on both kinds of sentences, as long as the strengths don't "
                "overlap."
            ),
        ),
        (
            feature(0.001, 0),
            (
                "This feature fires very weakly, but always with the property and never without it. "
                "A small gap counts, too."
            ),
        ),
        (
            feature(1, 5, (True, 9)),
            "Every sentence counts, not only the strongest one of each kind.",
        ),
        (
            feature(5, 9, (False, 0)),
            "Every sentence counts, not only the weakest one of each kind.",
        ),
    ]
    grades = torch.randint(4, (len(labels), 60), generator=generator).float()
    grades[labels, 20:40] += 2
    grades[labels, 40:] += 4
    in_order = torch.arange(len(labels)) < labels.sum()
    columns = [*(column for column, _ in cases), in_order.float()]
    codes = torch.cat([torch.stack(columns, dim=1), grades], dim=1)
    kept = codes.clone(), labels.clone()
    result = function(codes, labels)
    assert torch.equal(codes, kept[0]) and torch.equal(labels, kept[1]), (
        "Your function changed its input."
    )
    assert isinstance(result, (tuple, list)) and len(result) == 2, (
        "Return two things: one True or False per feature, then the index of the one you pick."
    )
    answer = torch.as_tensor(result[0])
    assert answer.shape == codes.shape[1:], "First return one True or False per feature."
    assert ((answer == 0) | (answer == 1)).all(), "First return one True or False per feature."
    assert torch.as_tensor(result[1]).numel() == 1, "Pick one feature, and return its index."
    answer, right = answer.bool(), slowly(codes, labels)
    assert not torch.equal(answer, slowly(codes, in_order)), (
        "The sentences come in any order. Use `labels` to tell the two kinds apart."
    )
    for column, (_, message) in enumerate(cases):
        assert answer[column] == right[column], message
    assert torch.equal(answer, right), "Some features are wrong. Compare every pair of sentences."


def check_pick(function: Search, generator: torch.Generator) -> None:
    """Which feature do you pick? Both kinds have the same number of sentences here."""
    labels = torch.tensor([1, 0, 0, 1, 0, 1, 1, 0], dtype=torch.bool)

    def feature(having: list[float], lacking: list[float]) -> Tensor:
        column = torch.zeros(len(labels))
        column[labels], column[~labels] = torch.tensor([having, lacking]).float()
        return column

    steady = feature([1, 1.2, 1, 1.2], [0, 0, 0.1, 0])
    noisy = feature([5, 30, 8, 60], [0, 1, 2, 0])
    nearly = feature([5, 5, 5, 5.1], [0, 0, 0, 5])
    useless = feature([1, 0, 2, 0], [0, 2, 0, 1])
    upside_down = feature([0, 0, 0.1, 0], [1, 1.2, 1, 1.2])
    one_loud = feature([100, 0, 0, 0], [0, 0, 0, 0])
    constant = feature([1, 1, 1, 1], [0, 0, 0, 0])
    cases = [
        (
            [noisy, steady],
            (
                "The loudest feature isn't the clearest. Divide the distance between the averages by "
                "the spread."
            ),
        ),
        (
            [nearly, noisy],
            "Pick one of the features that separate the sentences, if there are any.",
        ),
        (
            [noisy, upside_down],
            (
                "The clearest feature may fire only without the property. Use the size of the "
                "distance, not its sign."
            ),
        ),
        ([useless, nearly], "If no feature separates the sentences, pick the clearest of all."),
        (
            [one_loud, nearly],
            "If no feature separates the sentences, still divide the distance by the spread.",
        ),
        (
            [steady, constant],
            (
                "A feature can have the same strength in all sentences of a kind. Then it has no "
                "spread, and nothing is clearer."
            ),
        ),
    ]
    codes = torch.stack([*torch.zeros(3, len(labels)), steady], dim=1)
    assert call(function, codes, labels)[1] == 3, (
        "Only the last of these four features separates the sentences. Return its index among all "
        "features, not among those that separate them."
    )
    for columns, message in cases:
        codes = torch.stack([torch.zeros(len(labels)), *columns, useless], dim=1)
        assert call(function, codes, labels)[1] == len(columns), message
    # Twenty sentences, as in the experiment. The first four of each kind would pick the other one.
    many = torch.arange(20) % 2 == 0
    late, early = torch.zeros(2, 20)
    late[many] = torch.tensor([1, 1.4, 1, 1.4] + [1, 1.4] * 3)
    early[many] = torch.tensor([1, 1.1, 1, 1.1] + [1, 9] * 3)
    pick = call(function, torch.stack([early, late, late / 2 + many], dim=1), many)[1]
    assert pick != 0, "Use all sentences for the averages and the spread, not only the first ones."
    # Two quiet features. The second is quieter, but clearer.
    quiet = torch.stack([many + 0.1 * (torch.arange(20) % 3), 0.01 * many], dim=1)
    quiet[:, 1] += 1e-4 * (torch.arange(20) % 3)
    assert call(function, quiet, many)[1] == 1, (
        "A quiet feature can be the clearest. If you add a small number to the spread, keep it "
        "tiny, such as 1e-6."
    )
    for trial in range(40):
        labels = many[torch.randperm(20, generator=generator)] if trial % 2 else labels
        codes = torch.rand(len(labels), 30, generator=generator) ** 2
        codes[labels, :15] += 0.8
        having, lacking = codes[labels].double(), codes[~labels].double()
        clarity = (having.mean(0) - lacking.mean(0)).abs() / (having.var(0) + lacking.var(0)).sqrt()
        separate = slowly(codes, labels)
        allowed = torch.where(separate | ~separate.any(), clarity, 0)
        assert clarity[call(function, codes, labels)[1]] > 0.9999 * allowed.max(), (
            "The clearest feature has the largest distance between the two averages, divided by "
            "the square root of the summed variances."
        )


def check_speed(function: Search, generator: torch.Generator) -> None:
    """The experiment calls the function thousands of times on 24,576 features."""
    codes = torch.rand(LABELS, 24576, generator=generator)
    labels = torch.rand(LABELS, generator=generator).argsort() < LABELS // 2
    seconds = []
    for _ in range(3):
        start = time.thread_time()
        perfect, _ = call(function, codes, labels)
        seconds.append(time.thread_time() - start)
    assert torch.equal(perfect, slowly(codes, labels)), (
        "Some features are wrong when there are 24,576 of them."
    )
    assert min(seconds) < 0.2, (
        "Right, but too slow for 24,576 features. Don't loop over them: `codes[labels].amin(0)` "
        "gives the weakest sentence for all features at once."
    )


BROKEN = '''
def broken_find_feature(codes, labels):
    having, lacking = codes[labels], codes[~labels]
    higher = having.amin(0) >= lacking.amax(0)
    lower = having.amax(0) <= lacking.amin(0)
    perfect = higher | lower
    spread = (having.var(0) + lacking.var(0)).sqrt() + 1e-6
    clarity = (having.mean(0) - lacking.mean(0)).abs() / spread
    return perfect, int((clarity * perfect).argmax())
'''
BROKEN_RUN = "w19.experiment(find_feature=broken_find_feature, draws=4)"


if __name__ == "__main__":
    core.command("W19", experiment, summary, draw)
