"""W17, the second exercise goes on: which texts teach PCA the directions that copying needs?

PCA learned its directions from our pages alone, and GPT-2 could hardly repeat a list. Here it also
learns from other word lists. They come in pairs that we show in two ways: each list twice, or each list
followed by its partner. Both ways hold the same words at the same positions.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from torch import Tensor

from . import course_text, w17, w17b
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries

KEPT = 216  # directions: as many as PCA needs for the dictionary's error on our pages
MANY = 512
ADDED = w17b.FIT_LISTS * 2 * w17.ITEMS  # states that join those from our pages
NOTHING, MORE_PAGES = "nothing else", "more pages"
SWAPPED, SHUFFLED, REPEATED = "swapped lists", "repeated in another order", "repeated lists"
TESTS, OTHERS = w17.WORDS, w17b.OTHER_WORDS

Swap = Callable[[Tensor], Tensor]


def swap_halves(lists: Tensor) -> Tensor:
    """Swap the second halves within each pair of lists, so that no word comes twice. `lists` is
    `[32, 49]`: the beginning-of-text token, 24 words, and the same 24 words again. Rows 0 and 1
    are a pair without a common word, and so are rows 2 and 3, and so on. Return the new lists in
    the same shape, and leave `lists` as it is.
    """
    swapped = lists.clone()
    swapped[::2, 25:] = lists[1::2, 25:]
    swapped[1::2, 25:] = lists[::2, 25:]
    return swapped


# The experiment


def pairs_twice(draw: int, words: str = OTHERS) -> Tensor:
    """16 pairs of lists, each list twice, as [list, 49]. The lists of a pair share no word."""
    every = torch.tensor([core.token(f" {word}") for word in words.split()])
    generator = torch.Generator().manual_seed(draw)
    pairs = [torch.randperm(len(every), generator=generator) for _ in range(w17b.FIT_LISTS // 2)]
    lists = every[torch.stack(pairs)[:, : 2 * w17.ITEMS]].view(-1, w17.ITEMS)
    start = torch.full((len(lists), 1), core.load()[0].bos_token_id)
    return torch.cat([start, lists, lists], dim=1)


def shuffled(lists: Tensor, draw: int) -> Tensor:
    """The same words come again, but every list has its own new order."""
    first = lists[:, 1 : w17.ITEMS + 1]
    order = torch.rand(first.shape, generator=torch.Generator().manual_seed(draw)).argsort(1)
    return torch.cat([lists[:, : w17.ITEMS + 1], first.gather(1, order)], dim=1)


def states(tokens: Tensor) -> Tensor:
    """GPT-2's states after 8 blocks in one row, without those of the beginning-of-text token."""
    return dictionaries.states_before_dictionary(tokens)[:, 1:].flatten(0, 1)


def job(tokens: Tensor, elsewhere: Tensor, count: int = KEPT) -> Tensor:
    """The share of right words in each list, if PCA keeps `count` directions of `elsewhere`."""
    own = dictionaries.states_before_dictionary(tokens)
    words = own[:, 1:].flatten(0, 1)
    copy = w17b.rival(words, elsewhere, words, count)[0]
    logits = w17.predict(own, copy.view(len(tokens), -1, core.WIDTH))
    return w17.right_words(logits, tokens).mean(1)


def scores(draws: list[Tensor]) -> dict:
    """The right words over all draws, with an interval over the test lists, and for each draw."""
    every = torch.stack(draws)
    guesses = every.numel() * (w17.ITEMS - 1)
    return w17.average(every.mean(0)) | {
        "right": round(every.mean().item() * guesses),
        "of": guesses,
        "draws": every.mean(1).tolist(),
    }


@torch.no_grad()
def experiment(
    swap_halves: Swap = swap_halves, draws: int = 5, lists: int = 32, more: bool = False
) -> dict:
    """Let PCA learn from other texts, too, and see how well GPT-2 repeats the lists of the test.

    `more` also tries 512 directions, and exchanges the words of the test and of the other lists.
    """
    test, pages = w17.lists_twice(lists), w17b.fitting_states(texts=12)
    pieces = -(-ADDED // course_text.LENGTH)
    unused = course_text.windows(12 + w17b.FIT_PAGES + draws * pieces)[12 + w17b.FIT_PAGES :]
    rows: dict[str, list[Tensor]] = {NOTHING: [job(test, pages)]}
    exchanged: dict[str, list[Tensor]] = {}
    for draw in range(draws):
        repeated = pairs_twice(draw)
        added = {
            MORE_PAGES: unused[draw * pieces : (draw + 1) * pieces],
            SWAPPED: swap_halves(repeated),
            SHUFFLED: shuffled(repeated, draw),
            REPEATED: repeated,
        }
        for name, texts in added.items():
            elsewhere = torch.cat([pages, states(texts)[:ADDED]])
            rows.setdefault(name, []).append(job(test, elsewhere))
        if more:
            repeated = pairs_twice(draw, TESTS)
            for name, texts in {SWAPPED: swap_halves(repeated), REPEATED: repeated}.items():
                right = job(w17.lists_twice(lists, OTHERS), torch.cat([pages, states(texts)]))
                exchanged.setdefault(name, []).append(right)
    gains = [(one > other).sum() for one, other in zip(rows[REPEATED], rows[SWAPPED], strict=True)]
    tokenizer, _ = core.load()
    result = {
        "states": len(pages),
        "added": ADDED,
        "lists": lists,
        "directions": KEPT,
        "pair": [tokenizer.decode(row[1:9]).split() for row in pairs_twice(0)[:2]],
        "right words": {name: scores(row) for name, row in rows.items()},
        "lists that gain, at least": int(min(gains)),
    }
    if more:
        result["more directions"] = {"directions": MANY, NOTHING: scores([job(test, pages, MANY)])}
        result["exchanged"] = {name: scores(row) for name, row in exchanged.items()}
    return result


def summary(result: dict) -> str:
    """Every number that the guide quotes."""

    def show(name: str, row: dict) -> str:
        low, high = min(row["draws"]), max(row["draws"])
        return f"{name:<30}{w17.spread(row):>24}{f'{low:.1%} to {high:.1%}':>22}"

    lines = [
        f"PCA keeps {result['directions']} directions.",
        f"It learns from {result['states']:,} states on our pages, and from {result['added']:,} more:",
        "",
        f"{'':<30}{'right words':>24}{'lowest, highest draw':>22}",
        *(show(name, row) for name, row in result["right words"].items()),
        "",
        "Test lists that do better with repeated lists than with swapped ones, in every draw:",
        f"{result['lists that gain, at least']} of {result['lists']}",
    ]
    if "exchanged" in result:
        many = result["more directions"]
        lines += [
            "",
            show(f"{many['directions']} directions, {NOTHING}", many[NOTHING]),
            "If the test and the other lists exchange their words:",
            *(show(name, row) for name, row in result["exchanged"].items()),
        ]
    lines.append(f"(95% intervals over the same {result['lists']} test lists)")
    return "\n".join(line.rstrip() for line in lines)


def draw(result: dict) -> Figure:
    """The right words for each kind of added text, one dot per draw."""
    rows = result["right words"]
    figure, axis = plt.subplots(figsize=(8.4, 4), layout="constrained")
    for place, (name, row) in enumerate(rows.items()):
        color = core.BLUE if name in (SWAPPED, REPEATED) else core.MUTED
        axis.plot(row["draws"], [place] * len(row["draws"]), "o", color=color, alpha=0.45, mew=0)
        axis.plot([row["mean"]] * 2, [place - 0.28, place + 0.28], color=color, linewidth=2.5)
        axis.text(row["mean"], place - 0.33, f"{row['mean']:.0%}", color=color, ha="center")
    axis.set_yticks(range(len(rows)), list(rows))
    axis.set_ylim(len(rows) - 0.5, -0.8)
    axis.set_xlim(0, 1)
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.set_xlabel("Right words when GPT-2 repeats the test lists", color=core.MUTED)
    core.style(axis)
    for label, name in zip(axis.get_yticklabels(), rows, strict=True):
        label.set_color(core.BLUE if name in (SWAPPED, REPEATED) else core.MUTED)
    return core.titled(figure, "PCA learns from our pages and ...")


# The check


def check(function: Swap) -> None:
    generator = torch.Generator().manual_seed(0)
    picks = torch.stack([torch.randperm(116, generator=generator)[:48] for _ in range(16)])
    half = 1000 + picks.view(32, 24)
    start = torch.full((32, 1), 50256)
    given = torch.cat([start, half, half], dim=1)
    lists = given.clone()
    new = function(lists)
    assert torch.equal(lists, given), (
        "Your function changed `lists` itself. Write into a copy, for example `lists.clone()`."
    )
    assert isinstance(new, Tensor) and new.shape == given.shape, (
        "Return one tensor of the same shape as `lists`."
    )
    assert (new[:, 0] == 50256).all(), "Every row starts with the beginning-of-text token."
    partner = half.view(16, 2, 24).flip(1).reshape(32, 24)
    first, second = new[:, 1:25], new[:, 25:]
    assert not torch.equal(new, given), "These are still the repeated lists."
    # The order of the rows makes no difference to PCA
    rows = sorted(new.tolist())
    if rows == sorted(torch.cat([start, half, partner], dim=1).tolist()):
        return
    assert torch.equal(first, half), (
        "Swap the second halves only. The first 25 tokens of each row stay as they are."
    )
    assert not torch.equal(second[::2], second[1::2]), (
        "Both lists of a pair now end alike. Did you overwrite a half before you copied it?"
    )
    assert not torch.equal(second.sort(1).values, partner.sort(1).values), (
        "These are the right words, but keep the order that they have in their own list."
    )
    raise AssertionError(
        "The second half of row 0 should be the one of row 1 and the other way round, then the "
        "same for rows 2 and 3, and so on."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Which texts teach PCA what copying needs?")
    parser.add_argument(
        "--more", action="store_true", help="also try 512 directions, and exchange the words"
    )
    parser.add_argument("--save", action="store_true", help="update the saved result and figure")
    chosen = parser.parse_args()
    result = core.readable(experiment(more=chosen.more or chosen.save))
    print(summary(result))
    if chosen.save:
        text = json.dumps(result, indent=1) + "\n"
        (core.HERE / "results" / "W17c.json").write_text(text, encoding="utf-8")
        plt.switch_backend("Agg")
        draw(result).savefig(core.HERE / "figures" / "W17c.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
