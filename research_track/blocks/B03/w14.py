"""W14: does a probe still work when one word of the sentence changes?

A linear probe reads from the last word whether the subject is plural. We keep the probe and its
cutoff and change the last word. Then we push the state along the probe's fact and watch the verb.
"""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import gpt2_core as core
from .nouns import LIVING, THINGS

NOUNS = LIVING[:30] + THINGS[-30:]
AFTER = (6, 10)  # blocks that have run when we read or push the last word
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
VERB = "GPT-2's verb"  # how often GPT-2 itself prefers the right one of are and is
SHOWN = ("cats", "horse", "maps")
PUSHES = ("fact", "fact, 4 times as long", "probe", "other last word", "random")

Reader = Callable[[Tensor, Tensor], Tensor]


def read_elsewhere(
    direction: Tensor, home: Tensor, home_plural: Tensor, away: Tensor, away_plural: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Score states along `direction` and place a cutoff halfway between the two class averages at
    home. Return three numbers for the states away: accuracy with that cutoff, accuracy with the
    cutoff at their own average score, and AUC.

    `home` and `away` are [word, 768]. The two label tensors are True for plural words.
    """
    here, there = home @ direction, away @ direction
    cutoff = (here[home_plural].mean() + here[~home_plural].mean()) / 2
    frozen = ((there > cutoff) == away_plural).double().mean()
    recentred = ((there > there.mean()) == away_plural).double().mean()
    gaps = there[away_plural][:, None] - there[~away_plural]
    return frozen, recentred, (gaps > 0).double().mean()


# Three ways to choose a direction


def one_coordinate(states: Tensor, plural: Tensor) -> Tensor:
    """The single coordinate that separates the two classes best."""
    one, other = states[plural], states[~plural]
    gap = (one.mean(0) - other.mean(0)) / (one.var(0) + other.var(0)).sqrt()
    direction = torch.zeros_like(gap)
    direction[gap.abs().argmax()] = gap[gap.abs().argmax()].sign()
    return direction


def mean_difference(states: Tensor, plural: Tensor) -> Tensor:
    return states[plural].mean(0) - states[~plural].mean(0)


def linear_probe(states: Tensor, plural: Tensor) -> Tensor:
    """Ridge regression onto +1 for plural and -1 for singular, with one fixed penalty."""
    rows, aims = states - states.mean(0), plural.double() * 2 - 1
    overlap = rows @ rows.T
    strength = PENALTY * overlap.diagonal().mean() * torch.eye(len(rows), dtype=rows.dtype)
    return rows.T @ torch.linalg.solve(overlap + strength, aims - aims.mean())


READERS: dict[str, Reader] = {
    "one coordinate": one_coordinate,
    "mean difference": mean_difference,
    "linear probe": linear_probe,
}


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


def every_pair(
    read_elsewhere, sentences: list[Sentences], after: int, reader: Reader, training: Tensor
) -> Tensor:
    """Fit in each sentence and read new nouns in all of them. Returns [home, away, 3]."""
    table = torch.zeros(len(sentences), len(sentences), 3, dtype=torch.float64)
    for i, home in enumerate(sentences):
        fitted = home.states(after, training)
        direction = reader(*fitted)
        for j, away in enumerate(sentences):
            inputs = (direction, *fitted, *away.states(after, ~training))
            table[i, j] = torch.tensor(three_numbers(read_elsewhere, *inputs))
    return table


def transfer(read_elsewhere, sentences: list[Sentences], after: int, reader: Reader) -> dict:
    """Average over all pairs of different sentences."""
    size = len(sentences)
    table = every_pair(read_elsewhere, sentences, after, reader, training_words())
    elsewhere = table[~torch.eye(size, dtype=torch.bool)]
    by_home = (table.sum(1) - table.diagonal().T) / (size - 1)
    frozen, recentred, auc = elsewhere.mean(0).tolist()
    return {
        "same sentence": table.diagonal().T[:, 0].mean().item(),
        "frozen": frozen,
        "interval": core.interval(by_home[:, 0]),
        "recentred": recentred,
        "AUC": auc,
        "lowest AUC": elsewhere[:, 2].min().item(),
        "pairs": len(elsewhere),
        "pairs below 60%": int((elsewhere[:, 0] < 0.6).sum()),
    }


def other_splits(read_elsewhere, sentences: list[Sentences], after: int) -> dict:
    """Deal the nouns into training and new ones five more times. Report the frozen cutoff."""
    pairs, averages = [], []
    for seed in range(1, 6):
        training = training_words(seed)
        table = every_pair(read_elsewhere, sentences, after, linear_probe, training)[..., 0]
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


def few_plurals(read_elsewhere, sentences: list[Sentences], after: int) -> dict:
    """Read panels of 3 plurals and 27 singulars, so their average score sits near the singulars."""
    found, training = [], training_words()
    for home in sentences:
        fitted = home.states(after, training)
        direction = linear_probe(*fitted)
        for away in sentences:
            if away is home:
                continue
            states, plural = away.states(after, ~training)
            noun = torch.arange(len(states)) // 2
            for start in range(0, 30, 3):
                chosen = plural == ((noun >= start) & (noun < start + 3))
                panel = (states[chosen], plural[chosen])
                found.append(three_numbers(read_elsewhere, direction, *fitted, *panel))
    frozen, recentred, auc = torch.tensor(found).mean(0).tolist()
    return {
        "plurals": 3,
        "words": 30,
        "panels": len(found),
        "frozen": frozen,
        "recentred": recentred,
        "AUC": auc,
    }


def steer(sentences: list[Sentences], after: int) -> dict:
    """Push the last word's state towards the other number and count the verbs that switch.

    Every push is as long as the fact itself, the gap between the plural and singular averages.
    """
    generator, training = torch.Generator().manual_seed(1), training_words()
    switched, moved = ({name: [] for name in PUSHES} for _ in range(2))
    for index, here in enumerate(sentences):
        states, plural = here.states(after, training)
        fact, length = mean_difference(states, plural), mean_difference(states, plural).norm()
        other = sentences[(index + 1) % len(sentences)].states(after, training)[0]
        noise = torch.randn(3, core.WIDTH, dtype=torch.float64, generator=generator)
        directions = {
            "fact": [fact],
            "fact, 4 times as long": [4 * fact],
            "probe": [linear_probe(states, plural)],
            "other last word": [other.mean(0) - states.mean(0)],
            "random": list(noise),
        }
        before = here.verb[here.new]
        towards = torch.where(here.plural[here.new], -1.0, 1.0)
        for name, chosen in directions.items():
            for direction in chosen:
                size = 4 * length if name.endswith("long") else length
                after_push = here.push(
                    towards[:, None] * direction / direction.norm() * size, after
                )
                switched[name].append(((after_push > 0) != (before > 0)).float())
                moved[name].append((after_push - before) * towards)
    result = {}
    for name in PUSHES:
        per_noun = torch.stack(switched[name]).mean(0).view(-1, 2).mean(1)
        result[name] = {
            "switched": per_noun.mean().item(),
            "interval": core.interval(per_noun),
            "logits": torch.stack(moved[name]).mean().item(),
        }
    return result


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
    """Read number in new sentences, then test whether GPT-2 uses the direction."""
    training = training_words()
    sets = {}
    for name, (frame, fillers) in SETS.items():
        start = shared_start(frame)
        sets[name] = [Sentences(frame, word, start) for word in fillers.split()]
    main, second = sets["last word"], sets["last word, other sentence"]
    first = AFTER[0]
    result = {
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
            name: {
                str(after): {
                    reader: transfer(read_elsewhere, many, after, fit)
                    for reader, fit in READERS.items()
                }
                for after in AFTER
            }
            for name, many in sets.items()
        },
        "other splits": other_splits(read_elsewhere, main, first),
        "few plurals": few_plurals(read_elsewhere, main, first),
        "steering": {
            "last word": {str(after): steer(main, after) for after in AFTER},
            "last word, other sentence": {str(after): steer(second, after) for after in AFTER},
        },
        "examples": examples(main, first),
    }
    return result


# The report


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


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
        f"{'last word':<12}{'frozen cutoff':>13}{'recentred':>11}{'AUC':>7}{'GPT-2 picks are/is right':>26}",
    ]
    for row in result["from the first"]:
        lines.append(
            f"{row['word']:<12}{percent(row['frozen']):>13}{percent(row['recentred']):>11}"
            f"{row['AUC']:>7.2f}{percent(row[VERB]):>26}"
        )
    lines += [
        "",
        "fitted in each sentence of a set, read in the seven others, averaged over all pairs",
        f"{'what changes':<27}{'blocks':<8}{'direction':<17}{'same':>5}{'frozen':>8}"
        + f"{'recentred':>20}{'AUC':>7}{'lowest':>8}{'below 60%':>11}",
    ]
    for name, by_depth in result["transfer"].items():
        for depth, readers in by_depth.items():
            for reader, row in readers.items():
                lines.append(
                    f"{name:<27}{depth:<8}{reader:<17}{percent(row['same sentence']):>5}"
                    f"{percent(row['frozen']):>8} {spread(row['interval']):<9}"
                    f"{percent(row['recentred']):>10}{row['AUC']:>7.3f}{row['lowest AUC']:>8.2f}"
                    f"{row['pairs below 60%']:>8} of {row['pairs']}"
                )
    right = [value for values in result[VERB].values() for value in values]
    few, splits = result["few plurals"], result["other splits"]
    first, second = (row["word"] for row in result["from the first"][:2])
    pair, average = (spread([min(values), max(values)]) for values in splits.values())
    lines += [
        "",
        f"are or is: GPT-2 prefers the right one for {percent(min(right))} of the words",
        f"  in the worst of the {len(right)} sentences",
        f"five other splits of the nouns, linear probe, frozen cutoff, after {after} blocks:",
        f"  average over all pairs {average}, {first} to {second} {pair}",
        f"{few['plurals']} plurals among {few['words']} words, linear probe, after {after} blocks:",
        f"  recentred {percent(few['recentred'])}, AUC {few['AUC']:.2f}",
        "",
        "push the last word's state towards the other number: how many verbs switch",
        f"{'sentences':<27}{'blocks':<8}" + "".join(f"{name:>23}" for name in PUSHES),
    ]
    for name, by_depth in result["steering"].items():
        for depth, pushes in by_depth.items():
            cells = "".join(
                f"{percent(pushes[push]['switched']) + ' ' + spread(pushes[push]['interval']):>23}"
                for push in PUSHES
            )
            lines.append(f"{name:<27}{depth:<8}{cells}")
    lines += ["", "the same pushes: how far they move the gap between the logits of are and is"]
    for name, by_depth in result["steering"].items():
        for depth, pushes in by_depth.items():
            cells = "".join(f"{pushes[push]['logits']:>23.2f}" for push in PUSHES)
            lines.append(f"{name:<27}{depth:<8}{cells}")
    lines += ["", f"{'GPT-2 reads':<30}{'probe says':<12}{'are or is':<11}its own next word"]
    for row in result["examples"]:
        lines.append(f"{row['text']:<30}{row['probe']:<12}{row['verb']:<11}{row['next word']}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """The scores of new nouns, one row per last word, against one fixed cutoff."""
    rows = result["from the first"]
    figure, (axis, table) = plt.subplots(
        1, 2, figsize=(8.8, 4.6), width_ratios=(2, 1.15), sharey=True, layout="constrained"
    )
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


# The check


def check(function: Callable[..., tuple]) -> None:
    # Neither panel is balanced, and with this seed every mistake below gives a number of its own.
    generator = torch.Generator().manual_seed(3)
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
        (2, ranking((there > cutoff).double()), "Rank the scores for the AUC, not the verdicts."),
        (2, 1 - expected[2], "The AUC counts plurals above singulars, not the other way round."),
    )
    for place, wrong, message in mistakes:
        assert abs(wrong - expected[place]) > 1e-6, "This check can't tell a mistake apart."
        assert abs(got[place] - wrong) > 1e-6, message
    names = ("frozen accuracy", "recentred accuracy", "AUC")
    for name, value, right in zip(names, got, expected, strict=True):
        assert abs(value - right) < 1e-6, f"The {name} should be {right:.3f} here, not {value:.3f}."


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
    core.command("W14", experiment, summary, draw)
