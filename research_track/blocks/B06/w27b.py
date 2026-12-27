"""W27, second exercise: who knows the capital?

The J-lens reads *Budapest* from SmolLM2's state at *Hungary*. Did the blocks before it look that up?
A first control keeps only the country's own word vector, and the lens finds one capital in 40.
But could the lens have read such a vector? The second control needs no lens.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, push, w27
from . import gpt2_core as core

MODELS = "GPT-2", "SmolLM2"  # Qwen2.5 needs more time, see w27_models
READ_AFTER = 4 / 12  # of the depth: 4 blocks of GPT-2, 10 of SmolLM2
PLACE = "at the country"
SENTENCE = w27.PLACES[PLACE]
STATE = "the state, with the lens"
WITH_LENS, NO_LENS = "the name's vector, with the lens", "the name's vector, without a lens"
# Your function compares directions. So the state needs the same score before the two compete.
STATE_BY_COSINE = "the state, with the lens, scored by cosine"
OTHER = "another country's capital, without a lens"
OWN_NAME = "the country's own name instead of its capital"
WORDS_TOO = "the name's vector, if all words lose their average"
STATE_WORDS_TOO = "the state, with the lens, if all words lose their average"


def name_alone(words: Tensor, countries: Tensor, capitals: Tensor) -> Tensor:
    """Look for each country's capital with nothing but the country's own word vector, and without
    a lens. `words`, `[vocabulary, width]`, holds one vector for every word that the model knows.
    Rank all words, the country's own included, by how well their direction agrees with the
    country's. What all the countries share shouldn't count: only the countries' vectors lose
    their average, and the words that you compare them with keep theirs. No word should win because
    its vector is long. A capital's place is the number of words that score higher, so 0 is the
    best, and a tie doesn't count. Return `[2, country]`: the places of the capitals and, as a
    control, the places of the *next* country's capital (the last country takes the first one's).
    """
    names = words[countries] - words[countries].mean(0)
    # Dividing by the length of `names` as well would change no place: it scales a whole row.
    alike = names @ (words / words.norm(dim=1, keepdim=True)).T

    def places(right: Tensor) -> Tensor:
        return (alike > alike.gather(1, right[:, None])).sum(1)

    return torch.stack([places(capitals), places(capitals.roll(-1))])


# The Jacobian lens, in any of the three models


def tokens_of(model: decoders.Decoder, texts: Sequence[str]) -> Tensor:
    """The first 48 tokens of each averaging text, after a start token."""
    kept = [model.ids(" ".join(text.split()))[: push.LENGTH] for text in texts]
    start = model.encode([""]).expand(len(kept), 1)
    return torch.cat([start, torch.tensor(kept)], dim=1)


def remaining_blocks(
    model: decoders.Decoder, tokens: Tensor, layer: int
) -> tuple[push.Run, Tensor]:
    """The computation after `layer` blocks, and the states that enter it. The start token's state
    stays fixed and out of sight, as in `push.remaining_blocks`."""
    resid = model.states(tokens)[:, layer]
    first, words = resid[:, :1], resid[:, 1:]

    def run(states: Tensor) -> Tensor:
        return model.run_from(layer, torch.cat([first, states], dim=1))[:, 1:]

    return run, words


class Lens:
    """The J-lens of one model at one depth. It remembers what it has read."""

    def __init__(
        self, model: decoders.Decoder, layer: int, texts: Sequence[str] | Tensor = push.TEXTS
    ) -> None:
        tokens = texts if isinstance(texts, Tensor) else tokens_of(model, texts)
        self.model = model
        self.run, self.words = remaining_blocks(model, tokens, layer)
        self.known: list[tuple[Tensor, Tensor]] = []

    def push(self, vectors: Tensor) -> Tensor:
        """The averaged Jacobian times each vector, `[vector, width]`."""
        return push.push_all(w27.push_forward, self.run, self.words, vectors)

    def __call__(self, vectors: Tensor) -> Tensor:
        for seen, scores in self.known:
            if torch.equal(seen, vectors):
                return scores
        scores = self.model.lens(self.push(vectors))
        self.known.append((vectors.clone(), scores))
        return scores


@lru_cache(maxsize=2)
def lens_of(name: str) -> Lens:
    """Keep each model's lens, so that a second run doesn't push the same vectors again."""
    model = decoders.load(name)
    return Lens(model, model.at_depth(READ_AFTER))


class Countries:
    """The countries that a model stores as one token together with their capital."""

    def __init__(self, model: decoders.Decoder) -> None:
        self.model = model
        self.pairs = {
            country: capital
            for country, capital in push.CAPITALS.items()
            if model.is_single(f" {country}") and model.is_single(f" {capital}")
        }
        self.names = torch.tensor([model.token(f" {word}") for word in self.pairs])
        self.capitals = torch.tensor([model.token(f" {word}") for word in self.pairs.values()])

    def states(self, sentence: str = SENTENCE) -> Tensor:
        """States of the last word, `[blocks run, country, width]`.

        With no block run, a state is the word's embedding, in GPT-2 plus the embedding of its
        position. The position is the same for all countries, so it drops out with the average.
        """
        tokens = self.model.encode([sentence.format(country) for country in self.pairs])
        return self.model.states(tokens)[:, :, -1].transpose(0, 1)

    def first_choice(self, scores: Tensor) -> dict:
        """How often the right capital comes first when only the capitals compete."""
        return w27.first_choice(scores, self.capitals)


def found(places: Tensor) -> dict:
    """The share of countries whose capital is among the ten best words, and the median place."""
    return w27.top_ten(torch.as_tensor(places))


def centered(vectors: Tensor) -> Tensor:
    return vectors - vectors.mean(0)


def word_vectors(model: decoders.Decoder) -> Tensor:
    """What the model looks up for each word before any block runs, `[vocabulary, width]`."""
    return model.model.get_input_embeddings().weight


@torch.no_grad()
def experiment(
    name_alone: Callable[..., Tensor] = name_alone, models: Sequence[str] = MODELS
) -> dict:
    """Read the country's own word vector with the J-lens of W27, and without any lens."""
    long_run = core.saved("W27_models")  # the state's scores take minutes, so they're saved
    result = {}
    for name in models:
        model = decoders.load(name)
        layer = model.at_depth(READ_AFTER)
        countries, words = Countries(model), word_vectors(model)
        places = name_alone(words, countries.names, countries.capitals)
        lensed = lens_of(name)(centered(words[countries.names]))
        alike, state = cosines(words, countries.names), long_run[name]["places"][PLACE]
        words_too = cosines(centered(words), countries.names)
        shown = list(countries.pairs).index(w27.SHOWN[0])
        result[name] = {
            "countries": len(countries.pairs),
            "of": len(push.CAPITALS),
            "blocks run": layer,
            "of blocks": model.layers,
            STATE: state["J-lens"],
            STATE_BY_COSINE: state[STATE_BY_COSINE],
            WITH_LENS: found(push.places(lensed, countries.capitals)),
            NO_LENS: found(places[0]),
            OTHER: found(places[1]),
            OWN_NAME: {
                STATE: state["J-lens, the country's own name"],
                WITH_LENS: found(push.places(lensed, countries.names)),
            },
            STATE_WORDS_TOO: state[STATE_WORDS_TOO],
            WORDS_TOO: found(push.places(words_too, countries.capitals)),
            "only the capitals compete, without a lens": countries.first_choice(alike),
            "most similar words": spelled_once(model.words(alike[shown].topk(12).indices))[:5],
        }
    return result


def spelled_once(words: Sequence[str]) -> list[str]:
    """Many words exist twice, with and without a space in front."""
    return list(dict.fromkeys(word.strip() for word in words))


def cosines(words: Tensor, countries: Tensor) -> Tensor:
    """How similar each country's vector is to every word's, after subtracting their average."""
    unit = torch.nn.functional.normalize
    return unit(centered(words[countries]), dim=1) @ unit(words, dim=1).T


def by_cosine(scores: Tensor, words: Tensor, words_too: bool = False) -> Tensor:
    """Turn a lens's scores, dot products with every word, into scores that rank like a cosine: a
    long word no longer wins. With `words_too`, all words lose their average before that."""
    if words_too:
        scores, words = scores - scores.mean(1, keepdim=True), centered(words)
    return scores / words.norm(dim=1)


# What we print and draw


def summary(result: dict) -> str:
    """Every number that the guide quotes."""

    def line(label: str, cell: dict) -> str:
        return (
            f"  {label:<58}{w27.percent(cell):>5} {w27.spread(cell):>9}{cell['median place']:>8,}"
        )

    lines = [
        "Capital among the ten best words, and its median place (1 is the best).",
        "For an even count, we report the lower of the two middle places.",
    ]
    for name, row in result.items():
        lines += [
            "",
            (
                f"{name}, {row['countries']} of {row['of']} countries, "
                f"J-lens after {row['blocks run']} of {row['of blocks']} blocks"
            ),
        ]
        labels = STATE, WITH_LENS, STATE_BY_COSINE, NO_LENS, OTHER
        lines += [line(label, row[label]) for label in labels]
        lines += [f" {OWN_NAME}", *(line(*one) for one in row[OWN_NAME].items())]
        few = row["only the capitals compete, without a lens"]
        lines += [
            " with our own cosine, whatever your function does",
            *(line(label, row[label]) for label in (STATE_WORDS_TOO, WORDS_TOO)),
            f"  only the capitals compete: the right one is first for {w27.percent(few)}",
            f"  most similar to {w27.SHOWN[0]}: {', '.join(row['most similar words'])}",
        ]
    lines += ["", f"The rows of {STATE.split(',')[0]} come from the saved result of w27_models."]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """One panel per model: the state and the name's vector, scored by the lens, then by cosine."""
    figure, axes = plt.subplots(
        1, len(result), figsize=(8.8, 3.7), sharey=True, layout="constrained", squeeze=False
    )
    bars = {
        STATE: ("The state,\nwith the lens", core.BLUE),
        WITH_LENS: ("Only the name's vector,\nwith the lens", core.BLUE),
        STATE_BY_COSINE: ("The state, with the lens,\nscored by cosine", core.ORANGE),
        NO_LENS: ("Only the name's vector,\nno lens, your score", core.ORANGE),
    }
    for axis, (name, row) in zip(axes[0], result.items(), strict=True):
        for y, (label, (_, color)) in enumerate(bars.items()):
            low, high = row[label]["interval"]
            axis.barh(y, row[label]["percent"], height=0.56, color=color)
            axis.plot([low, high], [y, y], color=core.INK, linewidth=1.3)
            axis.text(high + 3, y, w27.percent(row[label]), va="center", color=core.INK)
        axis.set_title(name, loc="left", fontsize=10.5, color=core.INK)
        axis.set_xlim(0, 118)
        axis.set_xticks(range(0, 101, 25))
        axis.set_xlabel("Capital among the ten best words (%)", color=core.MUTED)
        core.style(axis)
        axis.tick_params(axis="y", colors=core.INK)
    axes[0, 0].set_yticks(range(len(bars)), [text for text, _ in bars.values()])
    axes[0, 0].set_ylim(len(bars) - 0.5, -0.5)
    return core.titled(figure, "Who finds the capital at the country?")


# The check


def check(function: Callable[..., Tensor]) -> None:
    generator = torch.Generator().manual_seed(0)
    count, width, size = 8, 6, 60
    lengths = 0.3 + 3 * torch.rand(size, 1, generator=generator)
    words = lengths * (torch.randn(size, width, generator=generator) + 0.7)
    order = torch.randperm(size, generator=generator)
    countries, capitals = order[:count], order[count : 2 * count]
    kept = words.clone()

    def places(vectors: Tensor, right: Tensor, words: Tensor = words) -> Tensor:
        scores = vectors @ words.T
        return (scores > scores.gather(1, right[:, None])).sum(1)

    unit = words / words.norm(dim=1, keepdim=True)
    raw, following = words[countries], capitals.roll(-1)
    names = raw - raw.mean(0)

    answer = function(words, countries, capitals)
    assert torch.equal(words, kept), "Your function changed `words` itself."
    assert isinstance(answer, Tensor) and answer.shape == (2, count), (
        f"Return one place per country, twice: {[2, count]}."
    )
    assert not answer.is_floating_point() or torch.equal(answer, answer.round()), (
        "Return places, which are whole numbers: how many words rank above the capital?"
    )
    first, second = answer.long()
    right, control = places(names, capitals, unit), places(names, following, unit)
    assert not (torch.equal(first, control) and torch.equal(second, right)), (
        "Put the country's own capital first, and the control second."
    )
    assert not torch.equal(first, right + 1), (
        "The best word has place 0, not 1. Count only the words that score higher than the capital."
    )
    assert not torch.equal(first, places(names, capitals)), (
        "Some words have longer vectors than others, and here the long ones win. Compare only the "
        "directions."
    )
    for wrong in (places(raw, capitals, unit), places(raw, capitals)):
        assert not torch.equal(first, wrong), (
            "All the countries have something in common, and it still counts here. Subtract their "
            "average first."
        )
    assert not torch.equal(first, places(raw - words.mean(0), capitals, unit)), (
        "Subtract the average over the countries, not over the whole vocabulary."
    )
    for shared in (words.mean(0), raw.mean(0)):
        moved = (words - shared) / (words - shared).norm(dim=1, keepdim=True)
        assert not torch.equal(first, places(names, capitals, moved)), (
            "Only the countries lose their average. The words that they are compared with keep "
            "theirs."
        )
    scores = names @ unit.T
    above = scores.gather(1, countries[:, None]) > scores.gather(1, capitals[:, None])
    assert not torch.equal(first, right - above[:, 0].long()), (
        "All words compete, the country's own included."
    )
    assert torch.equal(first, right), (
        "The first row should count the words whose direction agrees better with the country's "
        "vector, minus the countries' average, than the capital's direction does."
    )
    assert not torch.equal(second, places(names, capitals.roll(1), unit)), (
        "The control asks for the capital of the next country, not of the one before."
    )
    assert torch.equal(second, control), (
        "The control should repeat the first row and look for the next country's capital."
    )

    # First each capital ties with its country. Then the two capitals tie with each other.
    for pair, expected in (
        ([[2.0, 0.0], [-2.0, 0.0]], [[0, 0], [2, 2]]),
        ([[0.0, 1.0], [0.0, 2.0]], [[1, 1], [1, 1]]),
    ):
        tied = torch.tensor([[1.0, 0.0], [-1.0, 0.0], *pair])
        result = function(tied, torch.tensor([0, 1]), torch.tensor([2, 3]))
        assert isinstance(result, Tensor) and torch.equal(result, torch.tensor(expected)), (
            "Check ties in both rows. Count every word that scores strictly higher, even if "
            "several share a score. A sort can put one tied word ahead of another."
        )


BROKEN = """
def broken_name_alone(words, countries, capitals):
    names = words[countries] - words[countries].mean(0)
    alike = names @ words.T  # long vectors win

    def places(right):
        return (alike > alike.gather(1, right[:, None])).sum(1)

    return torch.stack([places(capitals), places(capitals.roll(-1))])
"""
BROKEN_RUN = "w27b.experiment(name_alone=broken_name_alone)"


if __name__ == "__main__":
    core.command("W27b", experiment, summary, draw)
