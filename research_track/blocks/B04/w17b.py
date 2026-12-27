"""W17, second exercise: what does the dictionary buy?

The cheapest rival of a dictionary needs no features. It keeps a state's part along the few widest
directions of GPT-2's states and drops the rest. That's PCA. We compare it with the dictionary
twice: with as many numbers per word, and with the same error.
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
from torch.testing import assert_close

from . import course_text, gpt2_samples, w16, w17
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries
from .w16b import apart

WIDTH = 24576
PAGES, LISTS, OWN = "our pages", "our pages and other lists", "GPT-2's own texts"
EVERY = PAGES, LISTS, OWN  # what we fit the rival on
FIT_PAGES, FIT_LISTS = 24, 32  # pieces of the pages and lists, none of them in the test
MANY, SAME = "PCA, as many numbers", "PCA, same error"

OTHER_WORDS = """
    apple river window garden table bridge summer winter train ship island forest mountain
    bird horse dog cat fish tree flower stone glass paper pencil shirt shoe hat coat chair
    bed lamp clock kitchen garage farm village street park museum hotel restaurant bank
    store market doctor nurse lawyer farmer driver pilot singer actor writer painter soldier
    captain king queen bread butter cheese sugar salt coffee tea milk wine beer egg meat
    rice soup cake rain snow wind storm cloud sun moon star sky ocean beach desert valley
    hill road path gate wall roof floor ceiling mirror knife fork spoon plate cup bottle
    basket box bag wallet ticket letter stamp map phone radio camera guitar piano drum
    violin
"""  # none of them is in the lists of the test

Rival = Callable[[Tensor, Tensor, Tensor, int], tuple[Tensor, Tensor, int]]


def rival(
    states: Tensor, elsewhere: Tensor, copy: Tensor, count: int
) -> tuple[Tensor, Tensor, int]:
    """Copy GPT-2's `states` without a dictionary. Start from the average state in `elsewhere`, and
    keep only the part of each state's difference from it that lies along a few directions: the
    widest ones, along which the states in `elsewhere` differ most. Return two such copies and a
    number. The first copy keeps `count` directions. The second one keeps just enough directions
    that its squared error, summed over all words, is no larger than that of the dictionary's `copy`.
    The number says how many directions that takes. `states` and `copy` are `[word, 768]`, and
    `elsewhere` is `[state, 768]`, GPT-2's states on other texts.
    """
    center = elsewhere.mean(0)
    widest = torch.linalg.svd(elsewhere - center, full_matrices=False).Vh  # widest first
    scores = (states - center) @ widest.T  # [word, direction]
    missed = (states - center).square().sum() - scores.square().sum(0).cumsum(0)
    needed = int((missed > (copy - states).square().sum()).sum()) + 1

    def keep(number: int) -> Tensor:
        return scores[:, :number] @ widest[:number] + center

    return keep(count), keep(needed), needed


# The experiment


class Test:
    """One set of texts: GPT-2's states, the dictionary's copy, and how well a stand-in works."""

    def __init__(self, tokens: Tensor, found: dictionaries.Dictionary) -> None:
        self.tokens = tokens
        states = dictionaries.states_before_dictionary(tokens)
        self.damage = w16.Damage(states)
        self.words = states[:, 1:].flatten(0, 1)
        codes = found.encode(self.words)
        self.copy = found.decode(codes)
        self.active = (codes > 0).float().sum(-1).mean().item()

    def score(self, new: Tensor) -> dict[str, Tensor]:
        """The KL divergence of every text, and the best next words."""
        shape = len(self.tokens), -1, core.WIDTH
        divergence, best = self.damage.everywhere(new.view(shape).to(self.words.dtype))
        return {"divergence": divergence, "best": best}

    def right(self, best: Tensor) -> Tensor:
        """The share of right words in the second pass of each list."""
        answers = best[:, w17.ITEMS : -1]
        return (answers == self.tokens[:, w17.ITEMS + 2 :]).float().mean(1)


def fitting_texts(name: str, texts: int) -> list[Tensor]:
    """Texts for the rival to learn from. None of them is in the test, and neither are the words of
    the other lists."""
    if name == OWN:
        return [gpt2_samples.windows()]
    pages = course_text.windows(texts + FIT_PAGES)[texts:]
    return [pages] if name == PAGES else [pages, w17.lists_twice(FIT_LISTS, OTHER_WORDS, seed=1)]


def fitting_states(name: str, texts: int) -> Tensor:
    states = map(dictionaries.states_before_dictionary, fitting_texts(name, texts))
    return torch.cat([part[:, 1:].flatten(0, 1) for part in states])


def on_both(pages: Test, lists: Test, copies: tuple[Tensor, Tensor]) -> tuple[dict, list[str]]:
    """The damage of a copy on the pages and its job on the lists, with some answers."""
    on_pages, on_lists = pages.score(copies[0]), lists.score(copies[1])
    row = {
        "damage on the pages": w17.average(on_pages["divergence"]),
        "per text": on_pages["divergence"].tolist(),
        "damage on the lists": w17.average(on_lists["divergence"]),
        "right words": w17.average(lists.right(on_lists["best"])),
    }
    tokenizer, _ = core.load()
    said = on_lists["best"][0, w17.ITEMS : w17.ITEMS + w17.SHOWN].tolist()
    return row, [" ".join(repr(tokenizer.decode([word]))[1:-1].split()) for word in said]


@torch.no_grad()
def experiment(
    rival: Rival = rival, fitted_on: tuple[str, ...] = (PAGES,), texts: int = 12, lists: int = 32
) -> dict:
    """Compare the dictionary with your two copies, on the course pages and on the word lists."""
    found = dictionaries.dictionary(WIDTH)
    pages = Test(course_text.windows(texts), found)
    repeated = Test(w17.lists_twice(lists), found)
    row, said = on_both(pages, repeated, (pages.copy, repeated.copy))
    row["numbers"] = [round(pages.active), round(repeated.active)]
    tokenizer, _ = core.load()
    result = {"texts": texts, "lists": lists, "dictionary": row, "PCA": {}}
    second = repeated.tokens[0, w17.ITEMS + 1 :]
    answers = {
        "should be": tokenizer.decode(second).split()[1 : w17.SHOWN + 1],
        "the dictionary": said,
    }
    for name in fitted_on:
        elsewhere = fitting_states(name, texts)
        few, same, needed = rival(pages.words, elsewhere, pages.copy, row["numbers"][0])
        few_lists, *_ = rival(repeated.words, elsewhere, repeated.copy, row["numbers"][1])
        same_lists, *_ = rival(repeated.words, elsewhere, repeated.copy, int(needed))
        rows = {}
        for kind, copies, numbers in (
            (MANY, (few, few_lists), row["numbers"]),
            (SAME, (same, same_lists), [int(needed)] * 2),
        ):
            rows[kind], answers[f"PCA, {numbers[1]} numbers, {name}"] = on_both(
                pages, repeated, copies
            )
            less = torch.tensor(rows[kind]["per text"]) < torch.tensor(row["per text"])
            rows[kind] |= {"numbers": numbers, "less damage in": int(less.sum())}
        result["PCA"][name] = {"states": len(elsewhere), **rows}
    result["answers"] = answers
    return result


def summary(result: dict) -> str:
    """Every number that the guide quotes, then the answers for one list."""
    texts = result["texts"]
    lines = [
        f"{'':<31}{'numbers per word':^18}{'our pages':^38}{'word lists':^17}",
        f"{'copy':<31}{'pages':>9}{'lists':>7}{'KL':>25}{'less damage in':>18}{'right':>17}",
    ]

    def show(name: str, row: dict) -> str:
        less = f"{row['less damage in']} of {texts} texts" if "less damage in" in row else ""
        pages, lists = row["numbers"]
        return (
            f"{name:<31}{pages:>9}{lists:>7}{w16.spread(row['damage on the pages']):>25}"
            f"{less:>18}{w17.spread(row['right words']):>17}"
        )

    lines.append(show(f"dictionary, {WIDTH:,} features", result["dictionary"]))
    for name, rows in result["PCA"].items():
        lines.append(f"fitted on {name} ({rows['states']:,} states)")
        lines += [show(f"  {kind}", rows[kind]) for kind in (MANY, SAME)]
    lines += [
        f"(less damage: than the dictionary. 95% intervals over texts or {result['lists']} lists)",
        "",
        "GPT-2's best next words when the first list comes again",
    ]
    for name, words in result["answers"].items():
        lines.append(f"  {name:<48}" + "".join(f"{word:<9}" for word in words))
    return "\n".join(line.rstrip() for line in lines)


def draw(result: dict) -> Figure:
    """Numbers per word against damage on the pages, and against the job on the lists."""
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 4.5), layout="constrained")
    looks = {
        PAGES: (core.BLUE, "o", "PCA, fitted on\nour pages"),
        LISTS: (core.AQUA, "s", "PCA, fitted on our\npages and other lists"),
        OWN: (core.MUTED, "^", "PCA, fitted on\nGPT-2's own texts"),
    }
    own = result["dictionary"]
    widest = max(rows[SAME]["numbers"][0] for rows in result["PCA"].values())
    for axis, key, side, title in (
        (axes[0], "damage on the pages", 0, "Damage on our pages (KL)"),
        (axes[1], "right words", 1, "Right words on the lists"),
    ):
        ends = {}
        for name, rows in result["PCA"].items():
            color, marker, label = looks[name]
            across = [rows[kind]["numbers"][side] for kind in (MANY, SAME)]
            found = [rows[kind][key] for kind in (MANY, SAME)]
            heights = [one["mean"] for one in found]
            axis.plot(across, heights, marker, linestyle=(0, (2, 2)), color=color, markersize=9)
            for place, one in zip(across, found, strict=True):
                axis.plot([place, place], one["interval"], color=color, linewidth=1.6)
            ends[label] = (across[1], heights[1], color)
        mean, place = own[key]["mean"], own["numbers"][side]
        axis.axhline(mean, color=core.ORANGE, linewidth=1.2, alpha=0.6)
        axis.plot([place, place], own[key]["interval"], color=core.ORANGE, linewidth=1.6)
        axis.plot(place, mean, "D", color=core.ORANGE, markersize=10)
        top = max(1.0 if side else 0.0, *(axis.get_ylim()[1],))
        up = 0.05 * top
        axis.text(place + 8, mean + up, "dictionary", color=core.ORANGE, weight="bold")
        if side:  # one set of names is enough
            places = apart([height for _, height, _ in ends.values()], 0.15 * top)
            for (label, (where, _, color)), height in zip(ends.items(), places, strict=True):
                axis.annotate(
                    label,
                    (where, height),
                    xytext=(10, 0),
                    textcoords="offset points",
                    color=color,
                    weight="bold",
                    va="center",
                )
        axis.set_xlim(0, widest * (1.75 if side else 1.15))
        axis.set_ylim(-0.02 * top, 1.05 * top)
        axis.set_xlabel("Numbers per word", color=core.MUTED)
        axis.set_title(title, loc="left", fontsize=11)
        core.style(axis, grid="y")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    return core.titled(figure, "The dictionary, and copies along the widest directions")


# The check


def check(function: Rival) -> None:
    for seed, words, width, count, miss in ((0, 30, 12, 2, 0.9), (1, 21, 14, 8, 0.9)):
        check_with(function, seed, words, width, count, miss)


def check_with(function: Rival, seed: int, words: int, width: int, count: int, miss: float) -> None:
    generator = torch.Generator().manual_seed(seed)

    def draws(*size: int) -> Tensor:
        return torch.randn(*size, generator=generator)

    turned = torch.linalg.qr(draws(width, width)).Q
    scale = 4 / torch.arange(1, width + 1) ** 0.7
    elsewhere = draws(60, width) * scale @ turned.T + 3 * draws(width)
    # The states you copy follow a slightly different pattern, so it matters where you fit
    states = draws(words, width) * scale.roll(1) @ turned.T + elsewhere.mean(0) + draws(width)
    copy = states + miss * draws(words, 1).abs() * draws(words, width)
    given = [part.clone() for part in (states, elsewhere, copy)]
    answer = function(states, elsewhere, copy, count)
    for name, now, before in zip(
        ("states", "elsewhere", "copy"), (states, elsewhere, copy), given, strict=True
    ):
        assert_close(now, before, msg=f"Your function changed `{name}` itself.")
    assert isinstance(answer, (tuple, list)) and len(answer) == 3, (
        "Return three things: the copy with `count` directions, the one with the dictionary's error, "
        "and how many directions that one keeps."
    )
    few, same_error, needed = answer
    needed = int(needed)
    states, elsewhere, copy = (part.double() for part in given)
    assert few.shape == same_error.shape == states.shape, "Both copies have the shape of `states`."
    few, same_error = few.double(), same_error.double()

    def keep(number: int, fit: Tensor = elsewhere, narrow: bool = False) -> Tensor:
        center = fit.mean(0)
        directions = torch.linalg.svd(fit - center, full_matrices=False).Vh
        directions = directions.flip(0)[:number] if narrow else directions[:number]
        return (states - center) @ directions.T @ directions + center

    def same(one: Tensor, other: Tensor) -> bool:
        return torch.allclose(one, other, atol=1e-3, rtol=1e-3)

    center = elsewhere.mean(0)
    raw = torch.linalg.svd(elsewhere, full_matrices=False).Vh[:count]
    widest = torch.linalg.svd(elsewhere - center, full_matrices=False).Vh[:count]
    wrong = {
        "You looked at `states` to find the directions. Learn from `elsewhere` only, as the "
        "dictionary learned from other texts.": keep(count, states),
        "Those are the narrowest directions. Which end of the list is the widest?": (
            keep(count, narrow=True)
        ),
        "Add the average state back at the end.": keep(count) - center,
        "Subtract the average state before you look for the widest directions.": (
            (states - center) @ raw.T @ raw + center
        ),
        "Subtract the average state before you project, too.": states @ widest.T @ widest + center,
        "The first copy keeps `count` directions. Is yours the one with the dictionary's error?": (
            same_error if needed != count else few + 1
        ),
    }
    right = keep(count)
    for message, value in wrong.items():
        assert same(few, right) or not same(few, value), message
    assert same(few, right), (
        "The first copy should be the average state plus the part along the `count` widest "
        "directions of `elsewhere`."
    )
    budget = (copy - states).square().sum()
    errors = torch.stack([(keep(k) - states).square().sum() for k in range(1, width + 1)])
    wanted = int((errors > budget).sum()) + 1
    lengths = torch.stack([(keep(k) - states).norm(dim=1).sum() for k in range(1, width + 1)])
    by_length = int((lengths > (copy - states).norm(dim=1).sum()).sum()) + 1
    assert needed == wanted or needed != by_length, (
        "Compare squared errors, summed over all words, not lengths."
    )
    assert needed <= wanted, "Fewer directions would do. Take the smallest number that is enough."
    assert needed >= wanted, (
        "Your second copy misses by more than the dictionary's copy. Keep more directions."
    )
    assert same(same_error, keep(wanted)), (
        "The number is right, but the second copy doesn't keep that many of the widest directions."
    )


BROKEN = '''
def broken_rival(states, elsewhere, copy, count):
    center = states.mean(0)
    widest = torch.linalg.svd(states - center, full_matrices=False).Vh
    scores = (states - center) @ widest.T
    missed = (states - center).square().sum() - scores.square().sum(0).cumsum(0)
    needed = int((missed > (copy - states).square().sum()).sum()) + 1
    few, same = (scores[:, :k] @ widest[:k] + center for k in (count, needed))
    return few, same, needed
'''
BROKEN_RUN = "w17b.experiment(rival=broken_rival)"


def main() -> None:
    parser = argparse.ArgumentParser(description=experiment.__doc__)
    parser.add_argument(
        "--more-text", action="store_true", help="fit the rival on other texts, too"
    )
    parser.add_argument("--save", action="store_true", help="update the saved result and figure")
    chosen = parser.parse_args()
    fitted_on = EVERY if chosen.more_text or chosen.save else (PAGES,)
    result = core.readable(experiment(fitted_on=fitted_on))
    print(summary(result))
    if chosen.save:
        text = json.dumps(result, indent=1) + "\n"
        (core.HERE / "results" / "W17b.json").write_text(text, encoding="utf-8")
        plt.switch_backend("Agg")
        draw(result).savefig(core.HERE / "figures" / "W17b.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
