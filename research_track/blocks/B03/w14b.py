"""W14, second exercise: repair a probe's cutoff when all the words you can read are singular.

The first exercise put the cutoff at the average score, which needs an even mix of plurals and
singulars. Here nobody mixes the words for us. We try three cutoffs, in GPT-2 and in SmolLM2.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w14
from . import gpt2_core as core
from .nouns import LIVING, THINGS

MODELS = ("GPT-2", "SmolLM2")
DEPTH = 0.5  # we read after half of the blocks: 6 of 12 in GPT-2, 15 of 30 in SmolLM2
DEALS = 4  # ways to split the nouns into words to fit the probe on and new words
# Six nouns of `nouns.py` are two tokens in SmolLM2 or in Qwen2.5. We leave them out everywhere.
NOT_SHARED = ("tiger", "crab", "wizard", "clerk", "castle", "torch")
SHARED = [[noun for noun in kind if noun[0] not in NOT_SHARED] for kind in (LIVING, THINGS)]
NOUNS = SHARED[0][:30] + SHARED[1][-30:]
IS_LIVING = torch.arange(2 * len(NOUNS)) // 2 < 30  # one entry per form, as in `WORDS`
WORDS = [form for noun in NOUNS for form in noun]
PLURAL = torch.tensor([False, True]).repeat(len(NOUNS))
FRAME, LAST_WORDS = w14.SETS["last word"]
RULES = AVERAGE, REPAIRED, CONTROL = (
    "average score there",
    "moved along with the same words",
    "moved as in a third sentence",
)
FROZEN, LABELLED = "the old cutoff", "with labels"
ONE, MANY = "1 singular word", "30 singular words"
ANOTHER, A_PLURAL = "1 singular word, another at home", "1 singular word, a plural at home"
UNSEEN = "1 singular word new to the probe"
# The reverse: the word that we read in the new sentence is a plural.
TWO_PLURALS, A_SINGULAR = "1 plural word, another at home", "1 plural word, a singular at home"
OTHERS = ANOTHER, A_PLURAL, TWO_PLURALS, A_SINGULAR  # not the same word at home
EVERY = 3  # for one word, we try every third of the 30 and average

Rule = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]


def repaired_cutoffs(
    direction: Tensor,
    cutoff: Tensor,
    home: Tensor,
    away: Tensor,
    other: Tensor,
    new: Tensor,
    new_plural: Tensor,
) -> Tensor:
    """Try three cutoffs in a new sentence, for a probe with this direction and cutoff at home.
    `home`, `away` and `other` are [k, width]: the same k words in the home sentence, in the new one
    and in a third one. The first cutoff is the average score of the words in `away`. The second is
    your repair of `cutoff`, which must also work if all k words are singular. The third is the same
    repair, but measured in the third sentence. Score them on `new`, [word, width], other words in
    the new sentence. A state is called plural if its score is above the cutoff. Return `[3, 2]`:
    for each cutoff, the share of new singulars that it gets right, then the share of new plurals.
    """
    average = (away @ direction).mean()
    repaired = cutoff + ((away - home) @ direction).mean()
    control = cutoff + ((other - home) @ direction).mean()
    scores, shares = new @ direction, []
    for one in (average, repaired, control):
        right = ((scores > one) == new_plural).double()
        shares.append(torch.stack([right[~new_plural].mean(), right[new_plural].mean()]))
    return torch.stack(shares)


# The states


def last_states(model: decoders.Decoder, word: str) -> Tensor:
    """The last word's states after half of the blocks, one row for each form of each noun."""
    texts = [FRAME.format(noun=noun, word=word) for noun in WORDS]
    resid = model.embed(model.encode(texts))
    for index in range(model.at_depth(DEPTH)):
        resid = model.run_block(index, resid)
    return resid[:, -1].double()


def choices(training: Tensor) -> dict[str, list[tuple[Tensor, Tensor]]]:
    """The words we read in the new sentence, and the words we compare them with at home.

    The probe was fitted on all of them, except in the choice `UNSEEN`. The choices in `OTHERS`
    compare a word with the next noun, and all others with itself.
    """
    singular, plural = ((training & (PLURAL == number)).nonzero()[:, 0] for number in (False, True))
    new_noun = (~training & ~PLURAL).nonzero()[:, 0]
    one, one_plural, one_new = (words[::EVERY].split(1) for words in (singular, plural, new_noun))
    next_noun, next_plural = (words.roll(-1)[::EVERY].split(1) for words in (singular, plural))
    pairs = {
        ONE: (one, one),
        ANOTHER: (one, next_noun),
        A_PLURAL: (one, next_plural),
        TWO_PLURALS: (one_plural, next_plural),
        A_SINGULAR: (one_plural, next_noun),
        UNSEEN: (one_new, one_new),
        MANY: ([singular], [singular]),
    }
    return {name: list(zip(*both, strict=True)) for name, both in pairs.items()}


def third(home: int, away: int, count: int) -> int:
    """The next sentence of the list that is neither of the two."""
    return next(one % count for one in range(away + 1, away + 3) if one % count != home)


# The experiment


def halfway(scores: Tensor, plural: Tensor) -> Tensor:
    return (scores[plural].mean() + scores[~plural].mean()) / 2


def by_number(scores: Tensor, plural: Tensor, cutoff: Tensor) -> Tensor:
    right = ((scores > cutoff) == plural).double()
    return torch.stack([right[~plural].mean(), right[plural].mean()])


def report(table: Tensor) -> dict:
    """Average `[deal, home, away, 2]` over all pairs of sentences. We resample the homes."""
    size = table.shape[1]
    apart = ~torch.eye(size, dtype=torch.bool)
    pairs = table.mean(-1).mean(0)  # each share counts half, as half of the new words are plural
    singular, plural = table.mean(0)[apart].mean(0).tolist()
    return {
        "right": pairs[apart].mean().item(),
        "interval": core.interval(pairs.masked_fill(~apart, 0).sum(1) / (size - 1)),
        "singular": singular,
        "plural": plural,
        "worst pair": pairs[apart].min().item(),
    }


def slide(moved: Tensor, scores: Tensor, plural: Tensor) -> dict:
    """How the scores change on the way to another sentence, with half the gap at home as the unit.

    `moved` is `[pair, 2]`, the average move of the probe's singulars and of its plurals. `scores` is
    `[pair, word]`, the new words in the new sentence. Moves go up and down, so we average their
    size: with the sign, they would cancel.
    """
    singulars, plurals = scores[:, ~plural], scores[:, plural]
    return {
        "typical distance": dict(
            zip(("singular", "plural"), moved.abs().mean(0).tolist(), strict=True)
        ),
        "correlation": torch.corrcoef(moved.T)[0, 1].item(),
        "groups apart": (plurals.mean(1) - singulars.mean(1)).mean().item(),
        "scatter": torch.stack([singulars.std(1), plurals.std(1)]).mean().item(),
    }


def compare(repaired_cutoffs: Rule, states: Sequence[Tensor]) -> dict:
    """Fit in each sentence, read in every other one, and try the three cutoffs."""
    size = len(states)
    empty = torch.zeros(DEALS, size, size, 2, dtype=torch.float64)
    fixed = {FROZEN: empty.clone(), LABELLED: empty.clone()}
    tried: dict[str, dict[str, Tensor]] = {}
    kinds = {"a living thing": empty.clone(), "a thing": empty.clone()}
    moved, scores = [], []
    for deal in range(DEALS):
        training = w14.training_words(deal)
        plural, new_plural = PLURAL[training], PLURAL[~training]
        for i, home in enumerate(states):
            direction = w14.linear_probe(home[training], plural)
            here = home @ direction
            cutoff = halfway(here[training], plural)
            half_gap = here[training][plural].mean() - cutoff
            for j, away in enumerate(states):
                if i == j:
                    continue
                place, there = (deal, i, j), away @ direction
                fixed[FROZEN][place] = by_number(there[~training], new_plural, cutoff)
                best = halfway(there[training], plural)
                fixed[LABELLED][place] = by_number(there[~training], new_plural, best)
                slid = (there - here)[training] / half_gap
                moved.append(torch.stack([slid[~plural].mean(), slid[plural].mean()]))
                scores.append((there[~training] - cutoff) / half_gap)
                other = states[third(i, j, size)]
                for name, sets in choices(training).items():
                    answers = []
                    for k, at_home in sets:
                        read = home[at_home], away[k], other[k]
                        # We never score a noun that we read.
                        scored = ~training & ~torch.isin(torch.arange(len(PLURAL)) // 2, k // 2)
                        answers.append(
                            torch.as_tensor(
                                repaired_cutoffs(
                                    direction, cutoff, *read, away[scored], PLURAL[scored]
                                )
                            )
                        )
                    if name == ONE:
                        repaired = torch.stack(answers)[:, RULES.index(REPAIRED)].double()
                        living = IS_LIVING[torch.cat([k for k, _ in sets])]
                        for kind, chosen in zip(kinds.values(), (living, ~living), strict=True):
                            kind[place] = repaired[chosen].mean(0)
                    rows = tried.setdefault(name, {rule: empty.clone() for rule in RULES})
                    for rule, shares in zip(
                        RULES, torch.stack(answers).double().mean(0), strict=True
                    ):
                        rows[rule][place] = shares
    return {
        "pairs of sentences": size * (size - 1),
        "deals": DEALS,
        "new words": int((~w14.training_words()).sum()),
        **{name: report(table) for name, table in fixed.items()},
        "read": {
            name: {rule: report(table) for rule, table in rows.items()}
            for name, rows in tried.items()
        },
        "one singular word is": {name: report(table) for name, table in kinds.items()},
        "slide": slide(torch.stack(moved), torch.stack(scores), PLURAL[~w14.training_words()]),
    }


def example(states: Sequence[Tensor]) -> dict:
    """One word in two sentences. At home, the cutoff is 0 and the class averages are -1 and +1."""
    training = w14.training_words()
    home, away = states[:2]
    direction, plural = w14.linear_probe(home[training], PLURAL[training]), PLURAL[training]
    here = home @ direction
    cutoff = halfway(here[training], plural)
    half_gap = here[training][plural].mean() - cutoff
    word = int((training & ~PLURAL).nonzero()[0])
    before, after = (float((state[word] @ direction - cutoff) / half_gap) for state in (home, away))
    sentences = [FRAME.format(noun=WORDS[word], word=last) for last in LAST_WORDS.split()[:2]]
    return {"sentences": sentences, "scores": [before, after], "new cutoff": after - before}


@torch.no_grad()
def experiment(repaired_cutoffs: Rule = repaired_cutoffs, models: Sequence[str] = MODELS) -> dict:
    """Read a few words in a new sentence, move the cutoff, and score other words there."""
    result = {}
    for name in models:
        model = decoders.load(name)
        states = [last_states(model, word) for word in LAST_WORDS.split()]
        result[name] = {
            "blocks run": f"{model.at_depth(DEPTH)} of {model.layers}",
            **compare(repaired_cutoffs, states),
            "example": example(states),
        }
    return result


# What we print and draw


def cutoff_label(rule: str) -> str:
    """The saved key says 'the same words', even when we change the word at home."""
    return "moved by the mean score change" if rule == REPAIRED else rule


def show(row: dict) -> str:
    low, high = (100 * edge for edge in row["interval"])
    return f"{w14.percent(row['right']):>4} [{low:.0f}, {high:.0f}]"


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, found in result.items():
        shown = found["example"]
        before, after = shown["scores"]
        lines += [
            f"{name}, read after {found['blocks run']} blocks. The last word of the sentence is new.",
            (
                f"  {found['new words']} new words, {found['pairs of sentences']} pairs of sentences, "
                f"{found['deals']} deals of the nouns, 95% intervals over the home sentences"
            ),
            f"  (only {found['new words'] - 2} for “{UNSEEN}”: we don't score the noun we read)",
            f"  {'words you read there':<36}{'cutoff':<33}{'right':>5}{'singular':>19}{'plural':>8}",
        ]
        rows = [("none", FROZEN, found[FROZEN])]
        rows += [
            (read, rule, row)
            for read, rules in found["read"].items()
            for rule, row in rules.items()
            if rule == REPAIRED or read not in OTHERS  # only the repair looks at the word at home
        ]
        halves = found["one singular word is"].items()
        rows += [(f"{ONE}, {kind}", REPAIRED, row) for kind, row in halves]
        rows.append(("all 60 of the probe's words", LABELLED, found[LABELLED]))
        for read, rule, row in rows:
            lines.append(
                f"  {read:<36}{cutoff_label(rule):<33}{show(row):<16}"
                f"{w14.percent(row['singular']):>8}{w14.percent(row['plural']):>8}"
            )
        slid = found["slide"]
        distance = slid["typical distance"]
        worst = found["read"][ONE][REPAIRED]["worst pair"]
        lines += [
            f"  worst pair of sentences for one singular word, moved along: {w14.percent(worst)}",
            "  fitted nouns at home, cutoff 0, singular and plural means -1 and +1 (gap 2)",
            (
                f"  fitted nouns, correlation of shifts in the two means {slid['correlation']:.3f}, "
                f"mean absolute shifts {distance['singular']:.2f} and {distance['plural']:.2f}"
            ),
            (
                f"  new nouns in the new sentence, mean gap {slid['groups apart']:.2f}, "
                f"mean within-group standard deviation {slid['scatter']:.2f}"
            ),
            (
                f"  “{shown['sentences'][0]}” scores {before:+.2f}, “{shown['sentences'][1]}” "
                f"{after:+.2f}, so the cutoff moves by {shown['new cutoff']:+.2f}"
            ),
            "",
        ]
    return "\n".join(lines[:-1])


def draw(result: dict) -> Figure:
    """For each cutoff, the share of new singulars and plurals it gets right, and the average."""
    labels = {
        (None, FROZEN): "The old cutoff",
        (MANY, AVERAGE): "Average score of\n30 singular words",
        (ONE, REPAIRED): "Moved along with\n1 singular word",
        (ANOTHER, REPAIRED): "The same, but with another\nsingular word at home",
        (ONE, CONTROL): "Moved as that word does\nin a third sentence",
        (None, LABELLED): "Placed with labels",
    }
    figure, axes = plt.subplots(
        1, len(result), figsize=(8.8, 4.9), sharey=True, layout="constrained", squeeze=False
    )
    for axis, (name, found) in zip(axes[0], result.items(), strict=True):
        for y, (read, rule) in enumerate(labels):
            row = found[rule] if read is None else found["read"][read][rule]
            ends = 100 * row["singular"], 100 * row["plural"]
            axis.plot(ends, (y, y), color=core.GRID, linewidth=5, solid_capstyle="round", zorder=1)
            for end, color in zip(ends, (core.BLUE, core.ORANGE), strict=True):
                axis.plot(end, y, "o", color=color, markersize=7, zorder=2)
            middle = 100 * row["right"]
            axis.plot(middle, y, "|", color=core.INK, markersize=17, markeredgewidth=2.5, zorder=3)
            axis.text(
                middle,
                y - 0.27,
                f"{middle:.0f}%",
                ha="center",
                va="bottom",
                fontweight="bold",
                color=core.INK,
            )
        axis.set_title(name, loc="left", color=core.INK, fontsize=11)
        axis.set_xlim(-4, 106)
        axis.set_ylim(len(labels) - 0.5, -0.75)
        axis.set_xlabel("New words it gets right (%)", color=core.MUTED)
        core.style(axis)
    axes[0, 0].set_yticks(range(len(labels)), list(labels.values()))
    axes[0, 0].tick_params(axis="y", colors=core.INK)
    keys = ((core.BLUE, "o", "singular"), (core.ORANGE, "o", "plural"), (core.INK, "|", "both"))
    handles = [
        plt.Line2D([], [], color=color, marker=marker, linestyle="", markersize=8, label=label)
        for color, marker, label in keys
    ]
    figure.legend(
        handles=handles, loc="outside lower right", ncols=3, frameon=False, labelcolor=core.INK
    )
    return core.titled(figure, "Six cutoffs for a sentence that the probe was not fitted on")


# The check


def check(function: Rule) -> None:
    generator = torch.Generator().manual_seed(4)
    direction = torch.tensor([2.0, 0.0, -1.0, 0.5], dtype=torch.float64)
    unit = direction / (direction @ direction)  # adds 1 to a score

    def drawn(scores: Tensor) -> Tensor:
        """States with these scores, and with noise that the direction can't see."""
        noise = torch.randn(len(scores), 4, dtype=torch.float64, generator=generator)
        return noise + (scores - noise @ direction)[:, None] * unit

    # All words that we read are singular. In the new sentence their scores are 3 higher on average,
    # in the third one 5 lower.
    base = torch.tensor([-1.3, -0.9, -0.8], dtype=torch.float64)
    cutoff = torch.tensor(0.2, dtype=torch.float64)
    home = drawn(base)
    away = drawn(base + torch.tensor([1.0, 3.0, 5.0]))
    other = drawn(base + torch.tensor([-5.0, -2.0, -8.0]))
    new_plural = torch.arange(47) % 3 == 0
    new = drawn(torch.linspace(-7, 9, 47, dtype=torch.float64).roll(5) + new_plural)
    inputs = direction, cutoff, home, away, other, new, new_plural
    kept = [value.clone() for value in inputs]
    answer = torch.as_tensor(function(*inputs)).double()
    for value, before in zip(inputs, kept, strict=True):
        assert torch.equal(value, before), "Your function changed one of its inputs."
    assert answer.shape == (3, 2), (
        f"Return three rows (cutoffs) and two columns (singular, plural), not {list(answer.shape)}."
    )
    scores = new @ direction

    def shares(place: Tensor | float) -> Tensor:
        return by_number(scores, new_plural, torch.as_tensor(place))

    def same(one: Tensor, two: Tensor) -> bool:
        return torch.allclose(one, two, atol=1e-6)

    here, there, elsewhere = (states @ direction for states in (home, away, other))
    moved, moved_elsewhere = (there - here).mean(), (elsewhere - here).mean()
    right = torch.stack(
        [shares(c) for c in (there.mean(), cutoff + moved, cutoff + moved_elsewhere)]
    )
    called_plural = torch.stack([1 - right[:, 0], right[:, 1]], dim=1)
    mistakes = (
        (slice(None), right.flip(1), "Put the singulars in the first column."),
        (slice(None), called_plural, "Count right answers. A singular below the cutoff is right."),
        (0, shares(scores.mean()), "The first cutoff uses the words you read, not the new ones."),
        (0, shares(cutoff), "The first cutoff is the average score in the new sentence."),
        (1, right[0], "Your repair is the average again. It fails if all the words are singular."),
        (1, shares(cutoff), "Your repair leaves the cutoff where it was."),
        (1, shares(cutoff - moved), "Your repair moves the cutoff the wrong way."),
        (1, shares(moved), "Your repair forgets where the cutoff was at home."),
        (1, shares(cutoff + (there - here)[0]), "Average the moves of all k words."),
        (1, shares(halfway(scores, new_plural)), "Your repair may not use the new words' labels."),
        (2, right[1], "The control should use the third sentence, not the new one."),
        (2, shares(elsewhere.mean()), "The control is your repair, not the third average."),
        (2, shares(cutoff + moved - moved_elsewhere), "The control also starts from home."),
    )
    for place, wrong, message in mistakes:
        assert not same(right[place], wrong), "This check can't tell a mistake apart."
        assert not same(answer[place], wrong), message
    for number, row in enumerate(right):
        assert same(answer[number], row), (
            f"Row {number} should be {[round(value, 3) for value in row.tolist()]} here, not "
            f"{[round(value, 3) for value in answer[number].tolist()]}."
        )


BROKEN = """
def broken_repaired_cutoffs(direction, cutoff, home, away, other, new, new_plural):
    average = (away @ direction).mean()
    repaired = cutoff + (average - cutoff)  # how far the words are from the old cutoff
    control = cutoff + ((other @ direction).mean() - cutoff)
    scores, shares = new @ direction, []
    for one in (average, repaired, control):
        right = ((scores > one) == new_plural).double()
        shares.append(torch.stack([right[~new_plural].mean(), right[new_plural].mean()]))
    return torch.stack(shares)
"""
BROKEN_RUN = "w14b.experiment(repaired_cutoffs=broken_repaired_cutoffs, models=['GPT-2'])"


if __name__ == "__main__":
    core.command("W14b", experiment, summary, draw)
