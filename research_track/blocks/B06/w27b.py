"""W27, second exercise: who knows the capital?

The J-lens reads *Budapest* from the state at *Hungary*. The state may hold it, or the lens may add
it, because the lens is the average of all the blocks that are still to come. We take the state away
and keep nothing but the country's own word vector, which we read with the lens and without it.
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
OTHER = "another country's capital, without a lens"


def name_alone(
    read: Callable[[Tensor], Tensor], words: Tensor, countries: Tensor, capitals: Tensor
) -> Tensor:
    """Look for each country's capital with nothing but the country's own word vector. `words`,
    `[vocabulary, width]`, holds one vector for every word that the model knows. Take the rows of
    the `countries` and subtract their average. Then score all words in two ways: with `read`, the
    lens, and without any lens, by the cosine between the country's vector and the word's. A
    capital's place is the number of words that score higher, so 0 is the best. Return
    `[3, country]`: the places with the lens, the places without it, and as a control the places of
    the *next* country's capital without it (the last country takes the first one's).
    """
    names = words[countries] - words[countries].mean(0)

    def places(scores: Tensor, right: Tensor) -> Tensor:
        return (scores > scores.gather(1, right[:, None])).sum(1)

    # Dividing by the length of `names` as well would change no place: it scales a whole row.
    alike = names @ (words / words.norm(dim=1, keepdim=True)).T
    return torch.stack(
        [places(read(names), capitals), places(alike, capitals), places(alike, capitals.roll(-1))]
    )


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
        places = name_alone(lens_of(name), words, countries.names, countries.capitals)
        alike = cosines(words, countries.names)
        shown = list(countries.pairs).index(w27.SHOWN[0])
        result[name] = {
            "countries": len(countries.pairs),
            "of": len(push.CAPITALS),
            "blocks run": layer,
            "of blocks": model.layers,
            STATE: long_run[name]["places"][PLACE]["J-lens"],
            WITH_LENS: found(places[0]),
            NO_LENS: found(places[1]),
            OTHER: found(places[2]),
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


# What we print and draw


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = ["capital among the ten best words, and its median place (1 is the best)"]
    for name, row in result.items():
        lines += [
            "",
            (
                f"{name}, {row['countries']} of {row['of']} countries, "
                f"J-lens after {row['blocks run']} of {row['of blocks']} blocks"
            ),
        ]
        for label in (STATE, WITH_LENS, NO_LENS, OTHER):
            cell = row[label]
            lines.append(
                f"  {label:<44}{w27.percent(cell):>5} {w27.spread(cell):>9}"
                f"{cell['median place']:>8,}"
            )
        few = row["only the capitals compete, without a lens"]
        lines += [
            f"  only the capitals compete, without a lens: the right one is first {w27.percent(few)}",
            f"  most similar to {w27.SHOWN[0]}: {', '.join(row['most similar words'])}",
        ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """One panel per model: the state with the lens, then the name's vector with and without it."""
    figure, axes = plt.subplots(
        1, len(result), figsize=(8.8, 3.1), sharey=True, layout="constrained", squeeze=False
    )
    bars = {
        STATE: ("The state,\nwith the lens", core.BLUE),
        WITH_LENS: ("Only the name's vector,\nwith the lens", core.ORANGE),
        NO_LENS: ("Only the name's vector,\nno lens, no blocks", core.ORANGE),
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
    order = 2 * torch.randperm(size // 2, generator=generator)  # even ones only
    countries, capitals = order[:count], order[count : 2 * count]
    weights = torch.randn(width, size, generator=generator)
    kept = words.clone()

    def read(vectors: Tensor) -> Tensor:
        """A small stand-in for the lens, with a tie for every second capital."""
        assert isinstance(vectors, Tensor) and vectors.shape[-1] == width, (
            f"`read` needs vectors of width {width} here."
        )
        scores = (vectors @ weights / 5).tanh()
        scores[..., capitals[::2] + 1] = scores[..., capitals[::2]]
        return scores

    def places(scores: Tensor, right: Tensor) -> Tensor:
        return (scores > scores.gather(1, right[:, None])).sum(1)

    def alike(vectors: Tensor) -> Tensor:
        return vectors @ (words / words.norm(dim=1, keepdim=True)).T

    answer = function(read, words, countries, capitals)
    assert torch.equal(words, kept), "Your function changed `words` itself."
    assert isinstance(answer, Tensor) and answer.shape == (3, count), (
        f"Return one place per country, three times: {[3, count]}."
    )
    assert not answer.is_floating_point() or torch.equal(answer, answer.round()), (
        "Return places, which are whole numbers: how many words score higher than the capital?"
    )
    first, second, third = answer.long()
    raw = words[countries]
    names, following = raw - raw.mean(0), capitals.roll(-1)
    right = places(read(names), capitals), places(alike(names), capitals)
    assert not (torch.equal(first, right[1]) and torch.equal(second, right[0])), (
        "Put the places with the lens first, and the places without it second."
    )
    assert not torch.equal(first, right[0] + 1), "The best word has place 0, not 1."
    ties = (read(names) >= read(names).gather(1, capitals[:, None])).sum(1) - 1
    assert not torch.equal(first, ties), (
        "Count only the words that score higher. A word with the same score doesn't count."
    )
    after = read(raw) - read(raw).mean(0)
    for wrong in (places(read(raw), capitals), places(after, capitals)):
        assert not torch.equal(first, wrong), (
            "Subtract the average of the countries' vectors before you read them."
        )
    everything = raw - words.mean(0)
    for wrong, found_places in (
        (places(read(everything), capitals), first),
        (places(alike(everything), capitals), second),
    ):
        assert not torch.equal(found_places, wrong), (
            "Subtract the average over the countries, not over the whole vocabulary."
        )
    assert torch.equal(first, right[0]), (
        "The first row should count, for each country, the words that score higher than its "
        "capital when `read` gets the country's vector minus the average."
    )
    assert not torch.equal(second, places(alike(raw), capitals)), (
        "Without the lens, too, start from the country's vector minus the average."
    )
    assert not torch.equal(second, places(names @ words.T, capitals)), (
        "Some words have longer vectors than others. The cosine compares directions only."
    )
    assert torch.equal(second, right[1]), (
        "The second row should count the words whose vector has a higher cosine with the country's "
        "than the capital's has."
    )
    assert not torch.equal(third, places(alike(names), capitals.roll(1))), (
        "The control asks for the capital of the next country, not of the one before."
    )
    assert not torch.equal(third, places(read(names), following)), (
        "The control works without the lens, like the second row."
    )
    assert torch.equal(third, places(alike(names), following)), (
        "The control should repeat the second row and look for the next country's capital."
    )


BROKEN = """
def broken_name_alone(read, words, countries, capitals):
    names = words[countries] - words[countries].mean(0)

    def places(scores, right):
        return (scores > scores.gather(1, right[:, None])).sum(1)

    alike = names @ words.T  # long vectors win
    following = capitals.roll(-1)
    return torch.stack(
        [places(read(names), capitals), places(alike, capitals), places(alike, following)]
    )
"""
BROKEN_RUN = "w27b.experiment(name_alone=broken_name_alone)"


if __name__ == "__main__":
    core.command("W27b", experiment, summary, draw)
