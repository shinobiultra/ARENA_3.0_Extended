"""W14: does a probe still work when one word of the sentence changes?

A linear probe reads from the last word whether the subject is plural. We keep the probe and its
cutoff and change the last word. Then we ask which word's state the verb depends on:

    python -m research_track.blocks.B03.w14 --verbs
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import cache

import matplotlib.pyplot as plt
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from torch import Tensor

from . import gpt2_core as core
from .nouns import LIVING, THINGS

NOUNS = LIVING[:30] + THINGS[-30:]
AFTER = (6, 10)  # blocks that have run when we read or push the last word
SWAPS = (2, 4, 6, 8, 10)  # blocks that have run when we swap one word's state
# Every sentence of a set has the same length, so the last word always sits at the same position.
SETS = {
    "last word": (
        "The {noun} near the old {word}",
        "door river church station king table garden hotel",
    ),
    "word before it": (
        "The {noun} near the {word} door",
        "old red big broken other new open second",
    ),
    "last word, other sentence": (
        "The {noun} that we saw by the {word}",
        "road car tree teacher window beach fire school",
    ),
}
PENALTY = 0.01
VERB = "prefers the right verb"  # of are and is, whatever GPT-2's top next word may be
SHOWN = ("cats", "horse", "maps")
RANDOM, RANDOM_DRAWS = "random", 5


def read_elsewhere(
    direction: Tensor, home: Tensor, home_plural: Tensor, away: Tensor, away_plural: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Score states along `direction` and place a cutoff halfway between the two class averages at
    home. Return three numbers for the states away: accuracy with that cutoff, accuracy with the
    cutoff at their own average score, and AUC.

    `home` and `away` are [word, 768]. The two label tensors are True for plural words. In the
    AUC, a plural and a singular with the same score count as half.
    """
    here, there = home @ direction, away @ direction
    cutoff = (here[home_plural].mean() + here[~home_plural].mean()) / 2
    frozen = ((there > cutoff) == away_plural).double().mean()
    recentred = ((there > there.mean()) == away_plural).double().mean()
    gaps = there[away_plural][:, None] - there[~away_plural]
    return frozen, recentred, ((gaps > 0).double() + (gaps == 0) / 2).mean()


# Two ways to choose a direction


def mean_difference(states: Tensor, plural: Tensor) -> Tensor:
    return states[plural].mean(0) - states[~plural].mean(0)


def linear_probe(states: Tensor, plural: Tensor) -> Tensor:
    """Ridge regression onto +1 for plural and -1 for singular, with one fixed penalty."""
    rows, aims = states - states.mean(0), plural.double() * 2 - 1
    overlap = rows @ rows.T
    strength = PENALTY * overlap.diagonal().mean() * torch.eye(len(rows), dtype=rows.dtype)
    return rows.T @ torch.linalg.solve(overlap + strength, aims - aims.mean())


# GPT-2 on one set of sentences


def words() -> list[str]:
    return [form for noun in NOUNS for form in noun]


def training_words(seed: int = 0) -> Tensor:
    """True for the words the probes may learn from. Both forms of a noun stay together."""
    order = torch.randperm(len(NOUNS), generator=torch.Generator().manual_seed(seed))
    return (order % 2 == 0).repeat_interleave(2)


def are_minus_is(final: Tensor) -> Tensor:
    """How much GPT-2 prefers are to is as the next word, given its last state."""
    _, model = core.load()
    are, is_ = (model.lm_head.weight[core.token(word)] for word in (" are", " is"))
    return model.transformer.ln_f(final) @ (are - is_)


@cache
def shared_start(frame: str) -> list[core.KeysValues]:
    """Read everything before the changing word once. Returns each block's keys and values."""
    start = frame.split(" {word}")[0]
    resid, kept = core.embed(core.encode([start.format(noun=noun) for noun in words()])), []
    for index in range(core.LAYERS):
        resid, seen = core.run_block(index, resid)
        kept.append(seen)
    return kept


class Sentences:
    """Sixty nouns, singular and plural, in one sentence. Keeps what a later push needs."""

    def __init__(self, frame: str, word: str, start: list[core.KeysValues]) -> None:
        self.plural = torch.tensor([False, True]).repeat(len(NOUNS))
        self.new = ~training_words()  # the words we push
        self.word = word
        self.texts = [frame.format(noun=noun, word=word) for noun in words()]
        resid = core.embed(core.encode(self.texts))[:, start[0][0].shape[2] :]
        self.last, self.earlier = {}, []
        for index in range(core.LAYERS):
            if index in AFTER:
                self.last[index] = resid[:, -1]
            resid, (key, value) = core.run_block(index, resid, start[index])
            self.earlier.append((key[self.new, :, :-1], value[self.new, :, :-1]))
        self.final = resid[:, -1]
        self.verb = are_minus_is(self.final)

    def states(self, after: int, chosen: Tensor) -> tuple[Tensor, Tensor]:
        """States of the last word, and labels, for the chosen nouns."""
        return self.last[after][chosen].double(), self.plural[chosen]

    def push(self, change: Tensor, after: int) -> Tensor:
        """Add `change` to the last word's state for the new nouns, and let GPT-2 finish."""
        resid = (self.last[after][self.new] + change.float())[:, None]
        for index in range(after, core.LAYERS):
            resid, _ = core.run_block(index, resid, self.earlier[index])
        return are_minus_is(resid[:, 0])


# The experiment


def three_numbers(read_elsewhere, *inputs: Tensor) -> list[float]:
    return [float(value) for value in read_elsewhere(*inputs)]


def every_pair(read_elsewhere, sentences: list[Sentences], after: int, training: Tensor) -> Tensor:
    """Fit in each sentence and read new nouns in all of them. Returns [home, away, 3]."""
    table = torch.zeros(len(sentences), len(sentences), 3, dtype=torch.float64)
    for i, home in enumerate(sentences):
        fitted = home.states(after, training)
        direction = linear_probe(*fitted)
        for j, away in enumerate(sentences):
            inputs = (direction, *fitted, *away.states(after, ~training))
            table[i, j] = torch.tensor(three_numbers(read_elsewhere, *inputs))
    return table


def best_cutoff(scores: Tensor, plural: Tensor) -> Tensor:
    """The cutoff that gets most of these words right, chosen with their labels.

    The AUC can't stand in for it. Plurals at -1 and 1 and singulars at 0 and 0 have an AUC of 0.5,
    but a cutoff at 0.5 gets three of the four right.
    """
    ordered = scores.unique()  # from low to high
    between = (ordered[1:] + ordered[:-1]) / 2
    cutoffs = torch.cat([ordered[:1] - 1, between, ordered[-1:] + 1])
    return cutoffs[((scores > cutoffs[:, None]) == plural).double().mean(1).argmax()]


def with_the_best_cutoff(sentences: list[Sentences], after: int) -> Tensor:
    """Keep each probe's direction, and choose its cutoff in the sentence where we read.

    We choose it on the words that the probe was fitted on, and score the new ones: on the words it
    was chosen for, even a useless cutoff can look good. Returns [home, away].
    """
    training, size = training_words(), len(sentences)
    table = torch.zeros(size, size, dtype=torch.float64)
    for i, home in enumerate(sentences):
        direction = linear_probe(*home.states(after, training))
        for j, away in enumerate(sentences):
            known, plural = away.states(after, training)
            new, new_plural = away.states(after, ~training)
            verdict = new @ direction > best_cutoff(known @ direction, plural)
            table[i, j] = (verdict == new_plural).double().mean()
    return table


def transfer(read_elsewhere, sentences: list[Sentences], after: int) -> dict:
    """Average over all pairs of different sentences."""
    size = len(sentences)
    table = every_pair(read_elsewhere, sentences, after, training_words())
    apart = ~torch.eye(size, dtype=torch.bool)
    elsewhere, best = table[apart], with_the_best_cutoff(sentences, after)[apart]
    by_home = (table.sum(1) - table.diagonal().T) / (size - 1)
    frozen, recentred, auc = elsewhere.mean(0).tolist()
    return {
        "same sentence": table.diagonal().T[:, 0].mean().item(),
        "frozen": frozen,
        "interval": core.interval(by_home[:, 0]),
        "recentred": recentred,
        "best cutoff": best.mean().item(),
        "AUC": auc,
        "lowest AUC": elsewhere[:, 2].min().item(),
        "pairs": len(elsewhere),
        "one pair": {
            "from": sentences[0].word,
            "to": sentences[1].word,
            "frozen": table[0, 1, 0].item(),
        },
        "read in": {
            sentence.word: {"fitted on one": one, "fitted on seven": seven}
            for sentence, one, seven in zip(
                sentences,
                ((table.sum(0) - table.diagonal().T)[:, 0] / (size - 1)).tolist(),
                fit_on_the_others(read_elsewhere, sentences, after),
                strict=True,
            )
        },
    }


def fit_on_the_others(read_elsewhere, sentences: list[Sentences], after: int) -> list[float]:
    """Fit one probe on seven sentences together and read new nouns in the eighth. Frozen cutoff."""
    training, found = training_words(), []
    for away in sentences:
        homes = [home.states(after, training) for home in sentences if home is not away]
        states, plural = (torch.cat(parts) for parts in zip(*homes, strict=True))
        inputs = (states, plural, *away.states(after, ~training))
        found.append(three_numbers(read_elsewhere, linear_probe(states, plural), *inputs)[0])
    return found


def other_splits(read_elsewhere, sentences: list[Sentences], after: int) -> dict:
    """Deal the nouns into training and new ones five more times. Report the frozen cutoff."""
    pairs, averages = [], []
    for seed in range(1, 6):
        training = training_words(seed)
        table = every_pair(read_elsewhere, sentences, after, training)[..., 0]
        pairs.append(table[0, 1].item())
        averages.append(table[~torch.eye(len(table), dtype=torch.bool)].mean().item())
    return {"first to second": pairs, "average": averages}


def from_the_first(read_elsewhere, sentences: list[Sentences], after: int) -> list[dict]:
    """Fit once, in the first sentence, and keep every score for the figure.

    The scores are shifted and stretched so that, at home, the cutoff is 0 and the two class
    averages are -1 and +1.
    """
    training = training_words()
    home = sentences[0].states(after, training)
    direction = linear_probe(*home)
    here, plural = home[0] @ direction, home[1]
    high, low = here[plural].mean(), here[~plural].mean()
    rows = []
    for sentence in sentences:
        away, labels = sentence.states(after, ~training)
        frozen, recentred, auc = three_numbers(read_elsewhere, direction, *home, away, labels)
        scores = (away @ direction - (high + low) / 2) / ((high - low) / 2)
        right = (sentence.verb > 0) == sentence.plural
        rows.append(
            {
                "word": sentence.word,
                "frozen": frozen,
                "recentred": recentred,
                "AUC": auc,
                VERB: right[~training].double().mean().item(),
                "plural": scores[labels].tolist(),
                "singular": scores[~labels].tolist(),
            }
        )
    return rows


def swap_states(frame: str) -> dict:
    """Give one word the state it has when the subject has the other number.

    GPT-2 finishes the sentence from there. For every word and for every number of blocks in
    `SWAPS`, we return the share of verbs that switch and how far the margin between are and is
    moves: 0 for no move, 1 for the margin of the other sentence. We also swap the noun together
    with the next word.
    """
    resid = core.embed(core.encode([frame.format(noun=noun) for noun in words()]))
    twin = torch.arange(len(resid)) ^ 1  # the row with the same noun in its other form
    kept, seen = {}, []
    for index in range(core.LAYERS):
        if index in SWAPS:
            kept[index] = resid
        resid, keys_values = core.run_block(index, resid)
        seen.append(keys_values)
    before = are_minus_is(resid[:, -1])

    def swapped(after: int, place: int, count: int = 1) -> tuple[float, float]:
        """Swap `count` words from `place` on. The words before can't notice, so we skip them."""
        changed = kept[after][:, place:].clone()
        changed[:, :count] = kept[after][twin, place : place + count]
        for index in range(after, core.LAYERS):
            key, value = (part[:, :, :place] for part in seen[index])
            changed, _ = core.run_block(index, changed, (key, value))
        return switched_and_moved(before, are_minus_is(changed[:, -1]))

    words_read = frame.replace("{noun}", "[noun]").split()
    noun = 1 + words_read.index("[noun]")  # place 0 holds the start token
    alone = {
        str(after): [swapped(after, place) for place in range(1, len(words_read) + 1)]
        for after in kept
    }
    both = {str(after): swapped(after, noun, count=2) for after in kept}
    result: dict = {"words": words_read}
    for number, name in enumerate(("switched", "margin")):
        result[name] = {after: [pair[number] for pair in row] for after, row in alone.items()}
        result[f"noun and next word, {name}"] = {
            after: pair[number] for after, pair in both.items()
        }
    return result


def switched_and_moved(before: Tensor, after: Tensor) -> tuple[float, float]:
    """The share of verbs that switch, and how far the margin goes towards the other sentence's.

    Row 0 is a singular subject and row 1 the same noun as a plural, and so on.
    """
    before, after = before.double(), after.double()
    sign = torch.tensor([-1.0, 1.0], dtype=torch.float64).repeat(len(before) // 2)
    whole_way = 2 * (before * sign).mean()
    switched = ((after > 0) != (before > 0)).double().mean()
    return switched.item(), (((before - after) * sign).mean() / whole_way).item()


def push_towards(
    here: Sentences, direction: Tensor, length: Tensor | float, after: int
) -> tuple[Tensor, Tensor]:
    """Push the last word's state towards the other number.

    Returns how far the margin between are and is moves that way, and True where the verb switches.
    """
    towards = torch.where(here.plural[here.new], -1.0, 1.0)
    before = here.verb[here.new]
    pushed = here.push(towards[:, None] * direction / direction.norm() * length, after)
    return (pushed - before) * towards, (pushed > 0) != (before > 0)


def pushes(sentences: list[Sentences]) -> dict:
    """Push the last word's state after six blocks, along three kinds of directions.

    Two are the difference between the plural and the singular average, found after six blocks or
    after ten. The third is random. All pushes are as long as the difference after ten blocks.
    """
    generator, training = torch.Generator().manual_seed(1), training_words()
    early, late = AFTER
    found: dict[str, list[tuple[Tensor, Tensor]]] = {}
    for here in sentences:
        facts = {after: mean_difference(*here.states(after, training)) for after in AFTER}
        noise = torch.randn(RANDOM_DRAWS, core.WIDTH, dtype=torch.float64, generator=generator)
        ways = {f"found after {after} blocks": [facts[after]] for after in AFTER}
        for name, directions in (ways | {RANDOM: list(noise)}).items():
            tried = [push_towards(here, one, facts[late].norm(), early) for one in directions]
            moves, switches = (torch.cat(parts) for parts in zip(*tried, strict=True))
            found.setdefault(name, []).append((moves, switches))
    rows = {}
    for name, sentence_rows in found.items():
        moved = torch.stack([margin.mean() for margin, _ in sentence_rows])
        switched = torch.cat([one for _, one in sentence_rows])
        rows[name] = {
            "margin moves": moved.mean().item(),
            "interval": core.interval(moved),
            "switched": int(switched.sum()),
            "of": len(switched),
        }
    return rows


@torch.no_grad()
def push_verbs(
    length: float, found_after: int = 6, added_after: int = 6, word: str = "river"
) -> str:
    """Try one push of any length on “The … near the old {word}”.

    Says which way the verbs switch, and how many switch for five random pushes of that length.
    """
    if not {found_after, added_after} <= set(AFTER):
        raise ValueError(f"Choose the numbers of blocks from {AFTER}.")
    frame = SETS["last word"][0]
    here = Sentences(frame, word, shared_start(frame))
    direction = mean_difference(*here.states(found_after, training_words()))
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(5, core.WIDTH, dtype=torch.float64, generator=generator)
    switched, *others = (
        push_towards(here, way, length, added_after)[1] for way in (direction, *noise)
    )
    to_is = int((switched & (here.verb[here.new] > 0)).sum())
    return (
        f"{int(switched.sum())} of {len(switched)} verbs switch: {to_is} from are to is, "
        f"{int(switched.sum()) - to_is} from is to are. "
        f"Five random pushes this long switch {', '.join(str(int(o.sum())) for o in others)}."
    )


def examples(sentences: list[Sentences], after: int) -> list[dict]:
    """A few new nouns in the second sentence, read by the probe from the first."""
    tokenizer, _ = core.load()
    home, away = sentences[:2]
    training = training_words()
    states, plural = home.states(after, training)
    direction = linear_probe(states, plural)
    here = states @ direction
    cutoff = (here[plural].mean() + here[~plural].mean()) / 2
    rows = []
    for noun in SHOWN:
        index = words().index(noun)
        assert not training[index], f"The probe trained on {noun}."
        score = away.last[after][index].double() @ direction
        rows.append(
            {
                "text": away.texts[index],
                "probe": "plural" if score > cutoff else "singular",
                "verb": "are" if away.verb[index] > 0 else "is",
                "next word": tokenizer.decode([core.lens(away.final[index]).argmax()]).strip(),
            }
        )
    return rows


@torch.no_grad()
def experiment(
    read_elsewhere: Callable[
        [Tensor, Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]
    ] = read_elsewhere,
) -> dict:
    """Fit a probe for the subject's number in one sentence, and read with it in others."""
    training = training_words()
    sets = {}
    for name, (frame, fillers) in SETS.items():
        start = shared_start(frame)
        sets[name] = [Sentences(frame, word, start) for word in fillers.split()]
    main, first = sets["last word"], AFTER[0]
    return {
        "training words": int(training.sum()),
        "new words": int((~training).sum()),
        VERB: {
            name: [((s.verb > 0) == s.plural).double().mean().item() for s in many]
            for name, many in sets.items()
        },
        "home": main[0].texts[0].replace("The dog", "The …"),
        "after": first,
        "from the first": from_the_first(read_elsewhere, main, first),
        "transfer": {
            name: {str(after): transfer(read_elsewhere, many, after) for after in AFTER}
            for name, many in sets.items()
        },
        "other splits": other_splits(read_elsewhere, main, first),
        "examples": examples(main, first),
    }


@torch.no_grad()
def verbs() -> dict:
    """Look for the word whose state decides the verb: swap single states, then push the last one."""
    frame, fillers = SETS["last word"]
    start = shared_start(frame)
    main = [Sentences(frame, word, start) for word in fillers.split()]
    swapped = (SETS[name] for name in ("last word", "last word, other sentence"))
    return {
        "verbs": len(words()),
        "swaps": [swap_states(text.replace("{word}", last.split()[0])) for text, last in swapped],
        "margin between are and is": torch.cat([s.verb[s.new].abs() for s in main]).mean().item(),
        "pushes": pushes(main),
        "one push": push_verbs(length=30),
    }


# The report


def percent(value: float) -> str:
    return f"{100 * value:.0f}%".replace("-0%", "0%")


def on_seven(row: dict) -> float:
    """The frozen cutoff's average when the probe was fitted on seven sentences together."""
    return sum(read["fitted on seven"] for read in row["read in"].values()) / len(row["read in"])


def spread(values: list[float]) -> str:
    low, high = (100 * value for value in values)
    return f"[{low:.0f}-{high:.0f}]"


def summary(result: dict) -> str:
    """Every number behind the figure, then a few of the sentences."""
    after = result["after"]
    lines = [
        f"{result['new words']} new words (half plural), read after {after} blocks by one linear probe",
        f"fitted on {result['training words']} other words in “{result['home']}”",
        "",
        f"{'last word':<12}{'frozen cutoff':>13}{'recentred':>11}{'AUC':>7}{'GPT-2 prefers right verb':>26}",
    ]
    for row in result["from the first"]:
        lines.append(
            f"{row['word']:<12}{percent(row['frozen']):>13}{percent(row['recentred']):>11}"
            f"{row['AUC']:>7.2f}{percent(row[VERB]):>26}"
        )
    early, late = (result["transfer"]["last word"][str(depth)] for depth in AFTER)
    first, second = (row["word"] for row in result["from the first"][:2])
    splits = result["other splits"]
    pair, mean = (spread([min(values), max(values)]) for values in splits.values())
    right = [value for values in result[VERB].values() for value in values]
    lines += [
        "",
        f"fitted in each of the eight sentences and read in every other one ({early['pairs']} pairs):",
        (
            f"  frozen cutoff {percent(early['frozen'])} {spread(early['interval'])}, recentred "
            f"{percent(early['recentred'])}, lowest AUC {early['lowest AUC']:.2f}"
        ),
        (
            f"  best cutoff for the probe's own {result['training words']} words there, on the new "
            f"words: {percent(early['best cutoff'])}"
        ),
        f"  frozen cutoff with five other splits of the nouns: {mean}, {first} to {second} {pair}",
        (
            f"  fitted on seven sentences, read in the eighth: {percent(on_seven(early))} "
            f"({percent(on_seven(late))} after {AFTER[1]} blocks)"
        ),
        (
            f"are or is: GPT-2 prefers the right one for {percent(min(right))} of the words in the worst "
            f"of {len(right)} sentences"
        ),
    ]
    lines += ["", f"{'GPT-2 reads':<30}{'probe says':<12}{'are or is':<11}its own next word"]
    for row in result["examples"]:
        lines.append(f"{row['text']:<30}{row['probe']:<12}{row['verb']:<11}{row['next word']}")
    return "\n".join(lines)


def verbs_summary(result: dict) -> str:
    """Every number that the guide quotes after the second prediction."""
    lines = ["when one word gets its state from the sentence with the other number,"]
    for name, title in (
        ("margin", "how far does the margin between are and is move towards that sentence's?"),
        ("switched", f"how many of the {result['verbs']} verbs switch?"),
    ):
        lines += ["", title]

        def cell(share: float, name: str = name) -> str:
            return percent(share) if name == "margin" else str(round(share * result["verbs"]))

        for grid in result["swaps"]:
            both = f"[noun] and {grid['words'][2]}"
            lines.append(
                f"{'blocks run':<12}"
                + "".join(f"{word:>8}" for word in grid["words"])
                + f"{both:>18}"
            )
            for depth, row in grid[name].items():
                lines.append(
                    f"{depth:<12}"
                    + "".join(f"{cell(value):>8}" for value in row)
                    + f"{cell(grid[f'noun and next word, {name}'][depth]):>18}"
                )
    lines += [
        "",
        f"push the last word's state after {AFTER[0]} blocks towards the other number, always equally far",
        f"{'direction':<24}{'margin moves':>20}   verbs that switch",
    ]
    for name, row in result["pushes"].items():
        low, high = row["interval"]
        moves = f"{row['margin moves']:+.1f} [{low:.1f}, {high:.1f}]"
        lines.append(f"{name:<24}{moves:>20}   {row['switched']} of {row['of']}")
    lines += [
        f"(the margin is {result['margin between are and is']:.1f} to begin with)",
        "",
        "push_verbs(length=30, found_after=6, added_after=6), on “The … near the old river”:",
        f"  {result['one push']}",
    ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """The scores of new nouns against one fixed cutoff, with a row per last word."""
    rows = result["from the first"]
    figure = plt.figure(figsize=(8.8, 4.6), layout="constrained")
    axis, table = figure.subplots(1, 2, width_ratios=(2, 1.15), sharey=True)
    generator = torch.Generator().manual_seed(0)
    for y, row in enumerate(rows):
        for name, color in (("singular", core.BLUE), ("plural", core.ORANGE)):
            scores = torch.tensor(row[name])
            jitter = 0.36 * (torch.rand(len(scores), generator=generator) - 0.5)
            axis.scatter(scores, y + jitter, s=13, color=color, alpha=0.75, linewidth=0)
            if y == 0:
                middle = scores.mean().item()
                axis.text(middle, -0.42, name, ha="center", va="bottom", color=color, fontsize=10)
    axis.plot([0, 0], [-0.45, len(rows) - 0.5], color=core.INK, linewidth=1.4)
    axis.text(0, -0.75, "cutoff", ha="center", va="bottom", fontsize=9, color=core.INK)
    axis.set_yticks(range(len(rows)), [f"… near the old {row['word']}" for row in rows])
    axis.set_ylim(len(rows) - 0.5, -1.25)
    axis.set_xlabel("Probe score", color=core.MUTED)
    core.style(axis)
    axis.tick_params(axis="y", colors=core.INK)
    columns = {
        "frozen": "this\ncutoff",
        "recentred": "cutoff at\nthe average",
        "AUC": "AUC",
        VERB: "GPT-2's\nare or is",
    }
    table.set_xlim(-0.5, len(columns) - 0.5)
    table.axis("off")
    for x, (name, title) in enumerate(columns.items()):
        table.text(x, -0.45, title, ha="center", va="bottom", fontsize=9, color=core.MUTED)
        for y, row in enumerate(rows):
            text = f"{row[name]:.2f}" if name == "AUC" else percent(row[name])
            table.text(x, y, text, ha="center", va="center", color=core.INK)
    return core.titled(figure, "One probe and one cutoff, with eight different last words")


def draw_verbs(result: dict) -> Figure:
    """Two heatmaps per sentence, with a column per word and a row per number of blocks."""
    grids, shades = (
        result["swaps"],
        LinearSegmentedColormap.from_list("moved", ["#f3f5f8", core.BLUE]),
    )
    figure, axes = plt.subplots(
        2,
        len(grids),
        figsize=(8.8, 5.6),
        width_ratios=[len(grid["words"]) for grid in grids],
        layout="constrained",
    )
    titles = {
        "margin": "How far the margin between “are” and “is” moves",
        "switched": f"Verbs that switch, of {result['verbs']}",
    }
    for row, (name, title) in zip(axes, titles.items(), strict=True):
        for axis, grid in zip(row, grids, strict=True):
            shares = torch.tensor(list(grid[name].values()), dtype=torch.float64)
            axis.imshow(shares.tolist(), cmap=shades, vmin=0, vmax=1, aspect="auto")
            for y, x in torch.cartesian_prod(*map(torch.arange, shares.shape)).tolist():
                share = shares[y, x].item()
                color = "white" if share > 0.55 else core.INK if share >= 0.005 else core.MUTED
                shown = percent(share) if name == "margin" else str(round(share * result["verbs"]))
                axis.text(x, y, shown, ha="center", va="center", fontsize=9, color=color)
            axis.set_xticks(range(len(grid["words"])), grid["words"])
            axis.set_yticks(range(len(shares)), list(grid[name]))
            axis.tick_params(length=0, colors=core.INK, labelsize=10, top=False, labeltop=True)
            axis.tick_params(labelbottom=False)
            axis.spines[:].set_visible(False)
        row[0].set_ylabel("Blocks run before the swap", color=core.MUTED)
        row[0].set_title(title, loc="left", color=core.INK, fontsize=11)
    return core.titled(figure, "One word gets its state from the sentence with the other number")


# The check


def check(function: Callable[..., tuple]) -> None:
    # Neither panel is balanced, and with this seed every mistake below gives a number of its own.
    generator = torch.Generator().manual_seed(11)
    home_plural, away_plural = torch.arange(24) % 4 == 0, torch.arange(30) % 5 == 0
    direction = torch.tensor([2.0, 0.0, -1.0, 0.0], dtype=torch.float64)
    home, away = (
        torch.randn(len(labels), 4, dtype=torch.float64, generator=generator)
        + 0.8 * labels[:, None] * direction
        for labels in (home_plural, away_plural)
    )
    home, away = home + 0.3 * direction, away + 0.6 * direction
    inputs = direction, home, home_plural, away, away_plural
    kept = [value.clone() for value in inputs]
    answer = function(*inputs)
    for value, before in zip(inputs, kept, strict=True):
        assert torch.equal(value, before), "Your function changed one of its inputs."
    assert len(answer) == 3, "Return three numbers: frozen accuracy, recentred accuracy and AUC."
    got = [float(value) for value in answer]
    here, there = home @ direction, away @ direction

    def accuracy(cutoff: Tensor | float) -> float:
        return ((there > cutoff) == away_plural).double().mean().item()

    def halfway(scores: Tensor, plural: Tensor) -> Tensor:
        return (scores[plural].mean() + scores[~plural].mean()) / 2

    def ranking(scores: Tensor) -> float:
        gaps = scores[away_plural][:, None] - scores[~away_plural]
        return ((gaps > 0).double() + (gaps == 0) / 2).mean().item()

    cutoff = halfway(here, home_plural)
    expected = accuracy(cutoff), accuracy(there.mean()), ranking(there)
    mistakes = (
        (0, accuracy(0.0), "Place the first cutoff at home, not at zero."),
        (0, accuracy(here.mean()), "Halfway between the two class averages isn't the mean of all."),
        (0, accuracy(halfway(there, away_plural)), "The first cutoff comes from the home states."),
        (1, accuracy(halfway(there, away_plural)), "The second cutoff may not use away's labels."),
        (1, accuracy(here.mean()), "The second cutoff is the average score away, not at home."),
        (1, accuracy(there.median()), "The second cutoff is the average score, not the median."),
        (2, ranking((there > cutoff).double()), "Rank the scores for the AUC, not the verdicts."),
        (2, 1 - expected[2], "The AUC counts plurals above singulars, not the other way round."),
    )
    for place, wrong, message in mistakes:
        assert abs(wrong - expected[place]) > 1e-6, "This check can't tell a mistake apart."
        assert abs(got[place] - wrong) > 1e-6, message
    names = ("frozen accuracy", "recentred accuracy", "AUC")
    for name, value, right in zip(names, got, expected, strict=True):
        assert abs(value - right) < 1e-6, f"The {name} should be {right:.3f} here, not {value:.3f}."
    # Two plurals and three singulars. One of the six pairs is a tie, and four are in order.
    one, plural = (
        torch.ones(1, dtype=torch.float64),
        torch.tensor([True, True, False, False, False]),
    )
    scores = torch.tensor([[2.0], [0.5], [2.0], [0.0], [-3.0]], dtype=torch.float64)
    tied = float(function(one, home[:, :1], home_plural, scores, plural)[2])
    message = "In the AUC, a plural and a singular with the same score count as half."
    assert abs(tied - 4.5 / 6) < 1e-6, message
    upside_down = float(function(one, home[:, :1], home_plural, -scores, plural)[2])
    message = (
        "Here the plurals score below the singulars, so the AUC is below 0.5. Return it as is."
    )
    assert abs(upside_down - 1.5 / 6) < 1e-6, message


BROKEN = """
def broken_read_elsewhere(direction, home, home_plural, away, away_plural):
    here, there = home @ direction, away @ direction
    cutoff = (here[home_plural].mean() + here[~home_plural].mean()) / 2
    verdict = (there > cutoff).double()
    frozen = (verdict == away_plural).double().mean()
    recentred = ((there > there.mean()) == away_plural).double().mean()
    gaps = verdict[away_plural][:, None] - verdict[~away_plural]
    return frozen, recentred, ((gaps > 0).double() + (gaps == 0) / 2).mean()
"""
BROKEN_RUN = "w14.experiment(read_elsewhere=broken_read_elsewhere)"


if __name__ == "__main__":
    if "--verbs" in sys.argv:
        sys.argv.remove("--verbs")
        core.command("W14_verbs", verbs, verbs_summary, draw_verbs)
    else:
        core.command("W14", experiment, summary, draw)
