"""W17, the second exercise goes on: why did PCA lose what GPT-2 needs to repeat a list?

PCA learned its directions from our pages alone. Here it also learns from other word lists. They
come in pairs that we show in two ways: each list twice, or each list followed by its partner. We
compare the copies twice: at the same number of directions, and at the same error.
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

from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries
from . import w17, w17b

KEPT = 216  # directions: as many as PCA needs for the dictionary's error on our pages
FEWER = 100
COUNTS = FEWER, 150, KEPT, 280, 340, 400, 512  # numbers of directions in the figure
SECOND = slice(w17.ITEMS, -1)  # the words of the second pass whose next word we score
NOTHING, SWAPPED, REPEATED = "nothing else", "swapped lists", "repeated lists"
DICTIONARY = "dictionary"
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


class Test:
    """The test lists, how well a copy explains their second pass, and what GPT-2 does with it."""

    def __init__(self, count: int, words: str = TESTS) -> None:
        self.tokens = w17.lists_twice(count, words)
        self.states = dictionaries.states_before_dictionary(self.tokens)
        self.words = self.states[:, 1:]
        second = self.words[:, SECOND].flatten(0, 1).double()
        self.spread = (second - second.mean(0)).square().sum().item()

    def right(self, copy: Tensor) -> Tensor:
        """The share of right words in each list."""
        logits = w17.predict(self.states, copy)
        return w17.right_words(logits, self.tokens).mean(1)

    def explained(self, copy: Tensor) -> float:
        """The share of variance that a copy explains in the second pass."""
        missed = (copy - self.words)[:, SECOND].double().square().sum().item()
        return 1 - missed / self.spread


class PCA:
    """Copies of the test lists that keep the widest directions of our pages and other texts."""

    def __init__(self, test: Test, pages: Tensor, added: Tensor | None = None) -> None:
        if added is not None:
            others = dictionaries.states_before_dictionary(added)[:, 1:].flatten(0, 1)
            pages = torch.cat([pages, others])
        self.test, self.center = test, pages.mean(0)
        self.widest = torch.linalg.svd(pages - self.center, full_matrices=False).Vh
        self.scores = (test.words - self.center) @ self.widest.T  # [list, word, direction]
        kept = self.scores[:, SECOND].double().square().sum((0, 1)).cumsum(0)
        whole = (test.words - self.center)[:, SECOND].double().square().sum()
        self.explained = 1 - (whole - kept) / test.spread  # with 1, 2, 3, ... directions

    def right(self, count: int) -> Tensor:
        copy = self.scores[..., :count] @ self.widest[:count] + self.center
        return self.test.right(copy)

    def needed(self, goal: float) -> int:
        """The fewest directions that explain this share of the second pass."""
        return int((self.explained < goal).sum()) + 1

    def at(self, count: int) -> dict:
        return {
            "directions": count,
            "explained": self.explained[count - 1].item(),
            "right words": self.right(count),
        }


def together(rows: list[dict]) -> dict:
    """The mean of all draws, with an interval over the test lists, and the right words by draw."""
    right = torch.stack([row["right words"] for row in rows])
    guesses = right.numel() * (w17.ITEMS - 1)
    return {
        "directions": sum(row["directions"] for row in rows) / len(rows),
        "explained": sum(row["explained"] for row in rows) / len(rows),
        "right words": w17.average(right.mean(0))
        | {
            "right": round(right.mean().item() * guesses),
            "of": guesses,
            "draws": right.mean(1).tolist(),
        },
    }


@torch.no_grad()
def experiment(
    swap_halves: Swap = swap_halves, draws: int = 1, lists: int = 32, exchange: bool = False
) -> dict:
    """Let PCA learn from other lists, too, and see how well GPT-2 repeats the lists of the test.

    A draw picks new lists for PCA. The test lists stay. `exchange` also tests on the words of the
    other lists and lets PCA learn from the words of the test.
    """
    test, pages = Test(lists), w17b.fitting_states(texts=12)
    found = dictionaries.dictionary(w17b.WIDTH)
    codes = found.encode(test.words)
    copy = found.decode(codes)
    alone = PCA(test, pages)
    curves = {NOTHING: [[alone.at(count)] for count in COUNTS]}
    curves |= {name: [[] for _ in COUNTS] for name in (SWAPPED, REPEATED)}
    same: dict[int, dict[str, list[dict]]] = {
        count: {name: [] for name in (REPEATED, SWAPPED, NOTHING)} for count in (KEPT, FEWER)
    }
    for draw in range(draws):
        repeated = pairs_twice(draw)
        fits = {
            REPEATED: PCA(test, pages, repeated),
            SWAPPED: PCA(test, pages, swap_halves(repeated)),
            NOTHING: alone,
        }
        for name in (REPEATED, SWAPPED):
            for rows, count in zip(curves[name], COUNTS, strict=True):
                rows.append(fits[name].at(count))
        for count, rows_of in same.items():
            goal = fits[REPEATED].explained[count - 1].item()
            for name, fit in fits.items():
                rows_of[name].append(fit.at(fit.needed(goal)))
    at = COUNTS.index(KEPT)
    gains = [
        int((one["right words"] > other["right words"]).sum())
        for one, other in zip(curves[REPEATED][at], curves[SWAPPED][at], strict=True)
    ]
    explained, tokenizer = test.explained(copy), core.load()[0]
    result = {
        "states": len(pages),
        "added": repeated[:, 1:].numel(),
        "lists": lists,
        "draws": draws,
        "pair": [tokenizer.decode(row[1:9]).split() for row in pairs_twice(0)[:2]],
        "curves": {name: [together(rows) for rows in points] for name, points in curves.items()},
        "lists that gain, at least": min(gains),
        "same error": {
            str(count): {name: together(rows) for name, rows in rows_of.items()}
            for count, rows_of in same.items()
        },
        DICTIONARY: {
            "numbers": round((codes > 0).float().sum(-1).mean().item()),
            "explained": explained,
            "right words": w17.average(test.right(copy)),
            "PCA at its error": together([alone.at(alone.needed(explained))]),
        },
    }
    if exchange:
        test = Test(lists, OTHERS)
        rows_for: dict[str, list[dict]] = {REPEATED: [], SWAPPED: []}
        for draw in range(draws):
            repeated = pairs_twice(draw, TESTS)
            rows_for[REPEATED].append(PCA(test, pages, repeated).at(KEPT))
            rows_for[SWAPPED].append(PCA(test, pages, swap_halves(repeated)).at(KEPT))
        result["exchanged"] = {name: together(rows) for name, rows in rows_for.items()}
    return result


def at_kept(result: dict) -> dict[str, dict]:
    """The rows with 216 directions."""
    return {name: rows[COUNTS.index(KEPT)] for name, rows in result["curves"].items()}


def summary(result: dict) -> str:
    """The same number of directions for every PCA."""
    draws = result["draws"]
    lines = [
        f"PCA keeps {KEPT} directions. It learns from {result['states']:,} states on our pages,",
        f"and from {result['added']:,} states on other lists.",
        "",
        f"{'':<18}{'right words':>24}" + (f"{'lowest to highest draw':>26}" if draws > 1 else ""),
    ]
    for name, row in at_kept(result).items():
        line = f"{name:<18}{w17.spread(row['right words']):>24}"
        each = row["right words"]["draws"]
        if len(each) > 1:
            line += f"{f'{min(each):.1%} to {max(each):.1%}':>26}"
        lines.append(line)
    gain, lists = result["lists that gain, at least"], result["lists"]
    how_many = f"All {lists}" if gain == lists else f"At least {gain} of the {lists}"
    lines += [
        "",
        f"{how_many} test lists do better with repeated lists than with swapped ones.",
        f"(draws of the other lists: {draws}. 95% intervals over the {lists} test lists)",
    ]
    return "\n".join(lines)


def at_the_same_error(result: dict) -> str:
    """The same explained variance in the second pass for every PCA."""
    lines = [f"{'':<18}{'directions':>12}{'explained':>12}{'right words':>24}"]
    own = result[DICTIONARY]

    def show(name: str, row: dict) -> str:
        return (
            f"{name:<18}{row['directions']:>12.0f}{row['explained']:>12.1%}"
            f"{w17.spread(row['right words']):>24}"
        )

    for count, rows in result["same error"].items():
        lines.append(f"The error of repeated lists with {count} directions")
        lines += [show(f"  {name}", row) for name, row in rows.items()]
    lines += [
        f"The error of the dictionary with its {own['numbers']} features",
        show(f"  {DICTIONARY}", own | {"directions": own["numbers"]}),
        show(f"  {NOTHING}", own["PCA at its error"]),
        "(explained: the share of variance in the second pass, where we count the right words)",
    ]
    if "exchanged" in result:
        lines += ["", f"{KEPT} directions, if the test and the other lists exchange their words"]
        lines += [show(f"  {name}", row) for name, row in result["exchanged"].items()]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Right words against the number of directions, and against the explained variance."""
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.7), layout="constrained", sharey=True)
    looks = {
        REPEATED: (core.AQUA, "s", "pages and\nrepeated lists", (126, 0.66), "right"),
        SWAPPED: (core.MUTED, "^", "pages and\nswapped lists", (290, 0.64), "right"),
        NOTHING: (core.BLUE, "o", "pages alone", (352, 0.38), "left"),
    }
    own = result[DICTIONARY]
    for name, (color, marker, label, place, side) in looks.items():
        rows = result["curves"][name]
        heights = [row["right words"]["mean"] for row in rows]
        for axis, key in zip(axes, ("directions", "explained"), strict=True):
            axis.plot([row[key] for row in rows], heights, f"{marker}-", color=color, markersize=6)
        for one in zip(*(row["right words"]["draws"] for row in rows), strict=True):
            axes[0].plot(COUNTS, one, color=color, linewidth=0.8, alpha=0.4)
        style = {"color": color, "weight": "bold", "fontsize": 9.5}
        axes[0].text(*place, label, ha=side, va="center", **style)
    for axis, where in zip(axes, (own["numbers"], own["explained"]), strict=True):
        axis.axhline(own["right words"]["mean"], color=core.ORANGE, linewidth=1.2, alpha=0.6)
        axis.plot(where, own["right words"]["mean"], "D", color=core.ORANGE, markersize=9)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        core.style(axis, grid="y")
    axes[0].text(20, 0.87, "dictionary", color=core.ORANGE, weight="bold")
    if result["draws"] > 1:
        axes[0].text(535, 0.02, "thin lines: single draws", color=core.MUTED, ha="right")
    axes[0].set_xlim(0, 540)
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].set_title("Right words on the test lists", loc="left", fontsize=11)
    axes[0].set_xlabel("Directions that PCA keeps (features for the dictionary)", color=core.MUTED)
    axes[1].set_title("The same copies, by their error", loc="left", fontsize=11)
    axes[1].set_xlim(0, 0.9)
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_xlabel("Variance explained in the second pass", color=core.MUTED)
    return core.titled(figure, "What PCA learns from decides how early the useful directions come")


LAST_CELL = "w17c.draw(result)\nprint(w17c.at_the_same_error(result))"  # for the notebook


# The check


def check(function: Swap) -> None:
    generator = torch.Generator().manual_seed(0)
    picks = torch.stack([torch.randperm(116, generator=generator)[:48] for _ in range(16)])
    half = 1000 + picks.view(32, 24)
    start = torch.full((32, 1), 50256)
    given = torch.cat([start, half, half], dim=1)
    lists = given.clone()
    new = function(lists)
    assert new is not None, "Your function returns nothing. Is the `return` missing?"
    assert torch.equal(lists, given), (
        "Your function changed `lists` itself. Write into a copy, for example `lists.clone()`."
    )
    assert isinstance(new, Tensor) and new.shape == given.shape, (
        "Return one tensor of the same shape as `lists`."
    )
    assert new.dtype in (torch.int32, torch.int64), "Token ids are whole numbers, like `lists`."
    assert (new[:, 0] == 50256).all(), "Every row starts with the beginning-of-text token."
    partner = half.view(16, 2, 24).flip(1).reshape(32, 24)
    first, second = new[:, 1:25], new[:, 25:]
    assert not torch.equal(new, given), "These are still the repeated lists."
    # Swapping the first halves gives the same lists in another order, which is no difference to PCA
    if sorted(new.tolist()) == sorted(torch.cat([start, half, partner], dim=1).tolist()):
        return
    assert not (second == 50256).any(), (
        "Your second halves contain a beginning-of-text token. It belongs to column 0 only."
    )
    assert torch.equal(first, half), (
        "Swap the second halves only. The first 25 tokens of each row stay as they are."
    )
    assert not (torch.equal(second[:, 1:], partner[:, 1:])), (
        "Your swap starts one column late. Column 0 is the beginning-of-text token, so the second "
        "half starts at column 25."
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
    parser = argparse.ArgumentParser(description="Which texts help PCA to keep what copying needs?")
    parser.add_argument("--same-error", action="store_true", help="also compare at the same error")
    parser.add_argument("--draws", type=int, default=1, help="how often to draw lists for PCA")
    parser.add_argument("--save", action="store_true", help="update the saved result and figure")
    chosen = parser.parse_args()
    draws = 5 if chosen.save else chosen.draws
    result = core.readable(experiment(draws=draws, exchange=chosen.save))
    print(summary(result))
    if chosen.same_error or chosen.save:
        print("\n" + at_the_same_error(result))
    if chosen.save:
        text = json.dumps(result, indent=1) + "\n"
        (core.HERE / "results" / "W17c.json").write_text(text, encoding="utf-8")
        plt.switch_backend("Agg")
        draw(result).savefig(core.HERE / "figures" / "W17c.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
