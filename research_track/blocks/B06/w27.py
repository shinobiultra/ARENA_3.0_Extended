"""W27: what does the average Jacobian of GPT-2 let us read, and what does it miss?

The Jacobian lens follows a small push on one state to the final states here and at all later
positions, averages that change over ordinary text, and decodes it with the logit lens. We compute
it with pushes and compare it with cheaper readers.
"""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import gpt2_core as core
from . import push

LAYER = 4  # blocks that have run before we read, as in W26
PLACES = {
    "at the country": "In {}",
    "one word later": "In {} the",
}
SHORT = 6  # tokens per piece when we cut the averaging texts into short pieces
READERS = {
    "word embedding": "Word embedding\n(no blocks)",
    "logit lens": "Logit lens",
    "same position": "J-lens, this\nposition only",  # a push can't reach later words
    "J-lens": "J-lens",
}
SHOWN = ("Hungary", "Thailand", "France")  # countries whose words we print
# Where the simpler reader takes its one word from. The J-lens competes with every word, too.
ANY_WORD, A_COUNTRY = "the best word of all", "helped: best of the 46 countries"


def push_forward(run: Callable[[Tensor], Tensor], states: Tensor, vector: Tensor) -> Tensor:
    """Push every position by `vector`, and return the summed response, averaged over the pushes.

    `run` maps states `[text, position, 768]` to final states of the same shape.
    """
    everywhere = vector.expand_as(states)
    response = torch.func.jvp(run, (states,), (everywhere,))[1]
    return response.sum(1).mean(0) / states.shape[1]


def top_ten(places: Tensor) -> dict:
    """The share of countries whose right word is among the ten best."""
    hits = places < 10
    low, high = core.wilson(int(hits.sum()), len(hits))
    return {
        "percent": 100 * hits.float().mean().item(),
        "interval": [100 * max(0.0, low), 100 * high],
        "median place": int(places.median()) + 1,
    }


def gap(first: Tensor, second: Tensor) -> dict:
    """The difference between two readers on the same countries."""
    difference = 100 * ((first < 10).float() - (second < 10).float())
    return {"points": difference.mean().item(), "interval": core.interval(difference)}


def best_words(scores: Tensor, count: int = 4) -> list[str]:
    tokenizer, _ = core.load()
    return [tokenizer.decode([word]).strip() for word in scores.topk(count).indices.tolist()]


def first_choice(scores: Tensor, words: Tensor) -> dict:
    """How often the right word comes first when only `words`, one for each country, compete."""
    right = scores[:, words].argmax(1) == torch.arange(len(words))
    low, high = core.wilson(int(right.sum()), len(right))
    return {
        "percent": 100 * right.float().mean().item(),
        "interval": [100 * max(0.0, low), 100 * min(1.0, high)],
    }


def one_word_first(scores: Tensor, choices: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """A simpler reader: take the best word, then read that word's embedding instead of the state.

    If you give it `choices`, only those words can be taken. That is help that the lens itself
    doesn't get. Returns the word taken for each row, and the scores of all words.
    """
    _, model = core.load()
    taken = scores.argmax(1) if choices is None else choices[scores[:, choices].argmax(1)]
    return taken, core.lens(model.transformer.wte.weight[taken])


def without_the_name(vectors: Tensor, country: Tensor) -> Tensor:
    """Remove from each vector the direction that raises its own country's name."""
    _, model = core.load()
    name = torch.nn.functional.normalize(model.lm_head.weight[country], dim=-1)
    return vectors - (vectors * name).sum(-1, keepdim=True) * name


@torch.no_grad()
def experiment(
    push_forward: Callable[[Callable, Tensor, Tensor], Tensor] = push_forward,
    extras: bool = True,
) -> dict:
    """Look for each country's capital in its state, at the country and one word later."""
    _, model = core.load()
    names, capitals = list(push.CAPITALS), list(push.CAPITALS.values())
    capital = torch.tensor([core.token(f" {word}") for word in capitals])
    country = torch.tensor([core.token(f" {word}") for word in names])
    count = len(names)
    run, words = push.remaining_blocks(push.tokens_of(push.TEXTS), LAYER)
    alone, _ = push.remaining_blocks(push.tokens_of(push.TEXTS), LAYER, alone=True)

    def mapped(run: push.Run, words: Tensor, vectors: Tensor) -> Tensor:
        return push.push_all(push_forward, run, words, vectors)

    result = {"countries": count, "blocks run": LAYER, "places": {}, "words": {}}
    for place, sentence in PLACES.items():
        states = push.country_states(sentence)[LAYER]
        mean = states.mean(0)
        relative = states - mean
        last = core.encode([sentence.format(name) for name in names])[:, -1]
        embedded = model.transformer.wte.weight[last]
        *lensed, lensed_mean = mapped(run, words, torch.cat([relative, mean[None]]))
        lensed = torch.stack(lensed)
        scores = {
            "word embedding": core.lens(embedded - embedded.mean(0)),
            "logit lens": core.lens(relative),
            "same position": core.lens(mapped(alone, words, relative)),
            "J-lens": core.lens(lensed),
        }
        found = {name: push.places(score, capital) for name, score in scores.items()}
        plain = {
            "word embedding": push.places(core.lens(embedded), capital),
            "logit lens": push.places(core.lens(states), capital),
            "J-lens": push.places(core.lens(lensed + lensed_mean), capital),
        }
        named = push.places(scores["J-lens"], country)
        both = (found["J-lens"] < 10) & (named < 10)
        simpler = {
            ANY_WORD: one_word_first(scores["J-lens"]),
            A_COUNTRY: one_word_first(scores["J-lens"], country),
        }
        fair = {
            **{name: scores[name] for name in READERS},
            **{name: read for name, (_, read) in simpler.items()},
            "J-lens without the country's name": core.lens(without_the_name(lensed, country)),
        }
        result["places"][place] = {
            "sentence": sentence.format(SHOWN[0]),
            "readers": {name: top_ten(found[name]) for name in READERS},
            "without subtracting the average": {
                name: top_ten(found) for name, found in plain.items()
            },
            "the country's own name": {
                name: top_ten(push.places(score, country)) for name, score in scores.items()
            },
            "another country's capital, J-lens": top_ten(
                push.places(scores["J-lens"], capital.roll(1))
            ),
            "J-lens hits": {
                "capital": int((found["J-lens"] < 10).sum()),
                "capital and country": int(both.sum()),
            },
            "one word first, then its neighbours": {
                name: {
                    "right country": 100 * (taken == country).float().mean().item(),
                    "capital": top_ten(push.places(read, capital)),
                }
                for name, (taken, read) in simpler.items()
            },
            "only the capitals compete": {
                name: first_choice(score, capital) for name, score in fair.items()
            },
            f"J-lens minus {ANY_WORD}": gap(
                found["J-lens"], push.places(simpler[ANY_WORD][1], capital)
            ),
            **{
                f"J-lens minus {name}": gap(found["J-lens"], found[name])
                for name in ("logit lens", "word embedding", "same position")
            },
        }
        result["words"][place] = {
            name: {
                reader: {
                    "best words": best_words(scores[reader][row]),
                    "place of the capital": int(found[reader][row]) + 1,
                }
                for reader in ("logit lens", "J-lens")
            }
            for row, name in enumerate(names)
        }
    if not extras:
        return result

    later = push.country_states(PLACES["one word later"])[LAYER]
    later = later - later.mean(0)
    other = push.remaining_blocks(push.tokens_of(push.OTHER_TEXTS), LAYER)
    short = push.remaining_blocks(push.tokens_of(push.TEXTS, SHORT), LAYER)
    result["one word later, other averaging"] = {
        "four other texts": top_ten(push.places(core.lens(mapped(*other, later)), capital)),
        f"the same texts in pieces of {SHORT} tokens": top_ten(
            push.places(core.lens(mapped(*short, later)), capital)
        ),
    }
    return result


def percent(row: dict) -> str:
    return f"{row['percent']:.0f}%"


def spread(row: dict) -> str:
    low, high = row["interval"]
    return f"[{low:.0f}, {high:.0f}]"


def points(row: dict) -> str:
    low, high = row["interval"]
    return f"{row['points']:+.0f} points [{low:+.0f}, {high:+.0f}]"


def summary(result: dict) -> str:
    """Every number that the guide quotes, then the words behind some of them. The saved result
    holds more: the country's own name, and more gaps."""
    places = result["places"]
    count = result["countries"]
    lines = [
        f"capital among the ten best words, out of {count} countries, after {LAYER} blocks",
        "  (then the median place of the capital, where 1 is the best)",
    ]

    def table(title: str, rows: dict[str, list[dict]]) -> None:
        lines.extend(["", title, " " * 36 + "".join(f"{place:>27}" for place in places)])
        for name, cells in rows.items():
            line = ""
            for cell in cells:
                place = f"{cell['median place']:,}" if "median place" in cell else ""
                line += f"{percent(cell):>8} {spread(cell):>9}{place:>9}"
            lines.append(f"  {name:<34}{line}".rstrip())

    label = {name: shown.replace("\n", " ") for name, shown in READERS.items()}
    rows = {label[n]: [at["readers"][n] for at in places.values()] for n in READERS}
    rows["J-lens, some other capital"] = [
        at["another country's capital, J-lens"] for at in places.values()
    ]
    table("each vector minus the average over the countries", rows)
    plain, simpler = "without subtracting the average", "one word first, then its neighbours"
    table(plain, {"J-lens": [at[plain]["J-lens"] for at in places.values()]})
    table(
        "a simpler reader: take one word from the J-lens, then read that word's embedding",
        {
            name: [at[simpler][name]["capital"] for at in places.values()]
            for name in (ANY_WORD, A_COUNTRY)
        },
    )
    alone = "only the capitals compete"
    table(
        f"{alone}, and the right one is first",
        {
            name: [at[alone][name] for at in places.values()]
            for name in ("J-lens", ANY_WORD, A_COUNTRY)
        },
    )
    lines.append("")
    for place, at in places.items():
        for name, against in (("word embedding",) * 2, (ANY_WORD, "the simpler reader")):
            lines.append(f"J-lens minus {against}, {place}: {points(at[f'J-lens minus {name}'])}")

    if averaging := result.get("one word later, other averaging"):
        lines += ["", "J-lens one word later, averaged over"]
        for name, row in averaging.items():
            lines.append(f"  {name:<34}{percent(row):>8} {spread(row):>9}")

    for place, words in result["words"].items():
        lines += ["", f"{place:<16}{'place of capital':>17}   best words"]
        for name in SHOWN:
            for reader, row in words[name].items():
                lines.append(
                    f"  {name:<9}{reader:<12}{row['place of the capital']:>10,}   "
                    f"{', '.join(row['best words'])}"
                )
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """The same four readers, at the country and one word later."""
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True, layout="constrained")
    for axis, (place, at) in zip(axes, result["places"].items(), strict=True):
        for y, name in enumerate(READERS):
            row = at["readers"][name]
            low, high = row["interval"]
            color = core.ORANGE if name == "J-lens" else core.BLUE
            axis.barh(y, row["percent"], height=0.56, color=color)
            axis.plot([low, high], [y, y], color=core.INK, linewidth=1.3)
            axis.text(high + 3, y, percent(row), va="center", color=core.INK)
        title = f"{place.capitalize()}\n“{at['sentence']}”"
        axis.set_title(title, loc="left", fontsize=10.5, color=core.INK)
        axis.set_xlim(0, 115)
        axis.set_xticks(range(0, 101, 25))
        axis.set_xlabel("Capital among the ten best words (%)", color=core.MUTED)
        core.style(axis)
        axis.tick_params(axis="y", colors=core.INK)
    axes[0].set_yticks(range(len(READERS)), list(READERS.values()))
    axes[0].set_ylim(len(READERS) - 0.5, -0.5)
    return core.titled(figure, "Which readers find the country's capital in the last word's state?")


def check(function: Callable[[Callable, Tensor, Tensor], Tensor]) -> None:
    for texts, length in ((3, 4), (2, 7)):
        check_with(function, texts, length)


def check_with(function: Callable, texts: int, length: int) -> None:
    generator = torch.Generator().manual_seed(0)
    width = core.WIDTH

    def draw_numbers(*shape: int) -> Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.float64)

    states, vector = draw_numbers(texts, length, width), draw_numbers(width)
    here, later = draw_numbers(2, width, width) / width**0.5
    weights = draw_numbers(length, width)  # makes the positions differ from one another

    def run(states: Tensor) -> Tensor:
        """A small model in which each position hears itself and everything before it."""
        return (states**2 + states**3) @ here + (weights * states).cumsum(-2) @ later

    def response(kept: Tensor) -> Tensor:
        """The exact response `[text, position, width]` when only some positions are pushed."""
        change = kept[:, None] * vector
        slope = 2 * states + 3 * states**2
        return (slope * change) @ here + (weights * change).cumsum(-2) @ later

    before = states.clone(), vector.clone()
    answer = function(run, states, vector)
    assert_close(states, before[0], msg="Your function changed `states` itself.")
    assert_close(vector, before[1], msg="Your function changed `vector` itself.")
    assert answer.shape == (width,), "Return one vector as wide as a state."
    every = response(torch.ones(length))
    last = response(torch.eye(length)[-1])
    right = every.sum(1).mean(0) / length
    mistakes = {
        "Push every position, not only the last one.": last.sum(1).mean(0),
        "Push every position, not only the last one. ": last.sum(1).mean(0) / length,
        "Add up the response at every position, not only at the last one.": every[:, -1].mean(0),
        "Add up the response at every position, not only at the last one. ": every[:, -1].mean(0)
        / length,
        "You pushed every position, so divide by the number of positions.": right * length,
        "Average over the texts. You added them up.": right * texts,
        "Average over texts and positions. You added everything up.": right * texts * length,
        "Return the change in the output, not the output after the push.": (
            run(states + vector).sum(1).mean(0) / length
        ),
        "Use the slope at `states`. A push of full size also picks up the curvature.": (
            (run(states + vector) - run(states)).sum(1).mean(0) / length
        ),
        "Use the slope at `states`. Pushing both ways at full size still bends the answer.": (
            (run(states + vector) - run(states - vector)).sum(1).mean(0) / (2 * length)
        ),
    }
    for message, wrong in mistakes.items():
        assert not torch.allclose(answer.double(), wrong, atol=1e-6), message.strip()
    message = "This is not the summed response, averaged over the texts and the pushed positions."
    # An exact slope is far closer than this, and so is a small finite difference.
    assert_close(answer, right, check_dtype=False, atol=1e-3, rtol=1e-3, msg=message)


BROKEN = """
def broken_push_forward(run, states, vector):
    is_last = torch.arange(states.shape[1]) == states.shape[1] - 1
    only_last = (is_last[:, None] * vector).expand_as(states)
    response = torch.func.jvp(run, (states,), (only_last,))[1]
    return response.sum(1).mean(0)
"""
BROKEN_RUN = "w27.experiment(push_forward=broken_push_forward, extras=False)"


if __name__ == "__main__":
    core.command("W27", experiment, summary, draw)
