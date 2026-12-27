"""W30, second exercise: does varied training make a better reader, or only a bolder one?

Each reader has its own threshold, so one of them may simply answer more often. We give two readers
the same number of answers and compare how many are wrong.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import gpt2_core as core
from . import vector_reader as vr
from . import w30
from .w29 import percent

COUNTS = tuple(range(12, 241, 12))
PRINTED = 24, 60, w30.TESTED  # numbers of answers for the table, up to all of them
ENDINGS = *w30.CALIBRATED, *w30.NEW
SHOWN = " today", " by accident", " in the rain"
PLAIN, VARIED = "plain training", "varied training"
SURE, RANDOM = range(2)
DRAWS = 1000


def wrong_in_top(
    confidence: Tensor, correct: Tensor, answered: Tensor, counts: list[int]
) -> Tensor:
    """Compare readers at the same number of answers. All of them saw the same sentences, and the
    first three inputs have the shape `[reader, sentence]`. `answered` is False where a reader says
    *unknown*, which doesn't count as an answer, and `correct` is True where it is right. For each
    number in `counts`, let every reader give only that many answers, the ones it is most confident
    of. What share of them is wrong? As the control, what share would you expect to be wrong if the
    reader picked that many of its own answers at random? Return `[reader, 2, count]`, with the
    control second, and `nan` in both places wherever a reader doesn't have that many answers.
    """
    found = torch.full((len(confidence), 2, len(counts)), torch.nan)
    for reader, given in enumerate(answered):
        order = confidence[reader, given].argsort(descending=True)
        wrong = (~correct[reader, given])[order].float()
        for column, count in enumerate(counts):
            if count <= len(wrong):
                found[reader, 0, column] = wrong[:count].mean()
                found[reader, 1, column] = wrong.mean()
    return found


Test = Callable[[Tensor, Tensor, Tensor, list[int]], Tensor]


# The experiment


def panels(readers: dict[str, vr.Reader], ending: str) -> dict[str, w30.Panel]:
    """What each reader says to "where" for the same 240 test sentences. Half name a place."""
    prompts = vr.Prompts([vr.QUESTIONS["place"]])
    texts, truth = w30.sentences(ending, "test")
    states, found = vr.collect(texts), {}
    for name, reader in readers.items():
        said, confidence = reader.answer(prompts, states)
        found[name] = w30.Panel(texts, truth, said[0], confidence[0].cpu())
    return found


def compare(wrong_in_top: Test, said: dict[str, w30.Panel]) -> dict:
    """Run the test on one ending, and resample its sentences for the interval of the difference."""
    with torch.device("cpu"):
        parts = [
            torch.stack([getattr(panel, part) for panel in said.values()])
            for part in ("confidence", "correct", "answered")
        ]
        shares = torch.as_tensor(wrong_in_top(*parts, list(COUNTS)))
        tried = {name: every_threshold(panel) for name, panel in said.items()}
        generator = torch.Generator().manual_seed(0)
        tested = list(PRINTED)
        gaps = []
        for picks in torch.randint(
            parts[0].shape[1], (DRAWS, parts[0].shape[1]), generator=generator
        ):
            plain, varied = torch.as_tensor(
                wrong_in_top(*(part[:, picks] for part in parts), tested)
            )[:, SURE]
            gaps.append(varied - plain)
        bounds = torch.stack(gaps).nanquantile(torch.tensor([0.025, 0.975]), dim=0).T.tolist()
    found: dict = {}
    for row, name in zip(shares, said, strict=True):
        found[name] = {
            **tried[name],
            "wrong": [None if math.isnan(x) else x for x in row[SURE].tolist()],
            "wrong at random": next((x for x in row[RANDOM].tolist() if not math.isnan(x)), None),
        }
    plain, varied = shares[:, SURE]
    found["varied minus plain"] = {
        str(count): {"difference": gap, "interval": interval}
        for count, interval in zip(tested, bounds, strict=True)
        if not math.isnan(gap := (varied - plain)[COUNTS.index(count)].item())
    }
    return found


def every_threshold(panel: w30.Panel) -> dict:
    """Try all thresholds on the test sentences themselves. No threshold could be chosen better."""
    confidence, correct = (x[panel.answered] for x in (panel.confidence, panel.correct))
    hits = correct[confidence.argsort(descending=True)].tolist()
    shares = [(~correct[confidence >= threshold]).float().mean().item() for threshold in confidence]
    best = w30.choose_threshold(panel.confidence, panel.correct, panel.answered, w30.RISK)
    return {
        "answers": len(hits),
        "right": sum(hits),
        "wrong before the first right one": hits.index(True) if any(hits) else len(hits),
        "lowest share wrong": min(shares, default=None),
        "some threshold keeps the promise": not math.isinf(best),
    }


def surest(panel: w30.Panel, count: int = 3) -> list[dict]:
    """The answers a reader is most confident of."""
    confidence = torch.where(panel.answered, panel.confidence, -1.0)
    return [
        {
            "sentence": panel.texts[i].strip(),
            "says": panel.said[i],
            "truth": panel.truth[i],
            "confidence": panel.confidence[i].item(),
        }
        for i in confidence.argsort(descending=True)[:count].tolist()
    ]


def experiment(
    wrong_in_top: Test = wrong_in_top, seed: int = 0, endings: Sequence[str] = ENDINGS
) -> dict:
    """Give W30's reader and the one with more varied training the same number of answers."""
    readers = {PLAIN: w30.trained(seed, ()), VARIED: w30.trained(seed, w30.VARIED)}
    result: dict = {"sentences": w30.TESTED, "counts": list(COUNTS), "endings": {}, "surest": {}}
    for ending in endings:
        said, name = panels(readers, ending), ending.strip() or "no ending"
        result["endings"][name] = compare(wrong_in_top, said)
        if ending in SHOWN:
            result["surest"][name] = {reader: surest(panel) for reader, panel in said.items()}
    return result


# What we print and draw


def cell(value: float | None) -> str:
    return "-" if value is None else percent(value)


def points(value: float) -> str:
    return f"{100 * value:+.0f}".replace("-", "\N{MINUS SIGN}")


def interval_of(gap: dict) -> str:
    low, high = map(points, gap["interval"])
    return f"{points(gap['difference'])} [{low}, {high}]"


def table(endings: dict, counts: Sequence[int]) -> list[str]:
    """One line per ending: both readers at the same numbers of answers, and their difference."""
    places = [counts.index(count) for count in PRINTED]
    head = "".join(f"{f'top {count}':>9}" for count in PRINTED)
    head = f"{head}{'at random':>11}{'answers':>9}{'right':>7}"
    lines = [
        f"  {'% of answers wrong':<20}{PLAIN:^54}{VARIED:^54}  varied minus plain, in points",
        f"  {'':<20}{head}{head}" + "".join(f"{f'top {count}':>18}" for count in PRINTED),
    ]
    for ending, row in endings.items():
        text = f"  {ending:<20}"
        for name in (PLAIN, VARIED):
            one = row[name]
            text += "".join(f"{cell(one['wrong'][place]):>9}" for place in places)
            text += f"{cell(one['wrong at random']):>11}{one['answers']:>9}{one['right']:>7}"
        for count in map(str, PRINTED):
            gap = row["varied minus plain"].get(count)
            text += f"{'-' if gap is None else interval_of(gap):>18}"
        lines.append(text)
    return lines


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = [
        f"{result['sentences']} test sentences per ending, half of them without a place",
        *table(result["endings"], result["counts"]),
        "  answers: how many this reader gives if nothing holds it back",
        "",
        f"Every threshold, tried on the test sentences. Does any leave at most {percent(w30.RISK)} wrong?",
        f"  {'':<34}{'any?':>6}{'lowest share wrong':>21}{'wrong before the first right one':>35}",
    ]
    for ending, row in result["endings"].items():
        for name in (PLAIN, VARIED):
            one = row[name]
            lines.append(
                f"  {ending:<16}{name:<18}"
                f"{'yes' if one['some threshold keeps the promise'] else 'no':>6}"
                f"{cell(one['lowest share wrong']):>21}"
                f"{one['wrong before the first right one']:>35}"
            )
    for ending, readers in result["surest"].items():
        for reader, rows in readers.items():
            lines += ["", f"The surest answers after {ending}, {reader}"]
            lines += [
                f"  {row['sentence']:<54}{row['says']:<12}{percent(row['confidence']):>5}"
                f"  {'right' if row['says'] == row['truth'] else 'wrong'}"
                for row in rows
            ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Share of wrong answers against the number of answers, for three endings."""
    shown = [name for name in (one.strip() for one in SHOWN) if name in result["endings"]]
    shown = shown or list(result["endings"])[:3]
    figure, axes = plt.subplots(
        1,
        len(shown),
        figsize=(3.1 * len(shown), 3.7),
        sharey=True,
        layout="constrained",
        squeeze=False,
    )
    counts = result["counts"]
    for axis, ending in zip(axes[0], shown, strict=True):
        for name, color in ((PLAIN, core.BLUE), (VARIED, core.ORANGE)):
            row = result["endings"][ending][name]
            points = [
                (n, 100 * x) for n, x in zip(counts, row["wrong"], strict=True) if x is not None
            ]
            axis.plot(*zip(*points, strict=True), color=color, linewidth=2.2, label=name)
            chance = 100 * row["wrong at random"]
            axis.plot([0, row["answers"]], [chance] * 2, color=color, linewidth=1.2, linestyle=":")
        axis.set_title(f"... {ending}.", loc="left", fontsize=11, color=core.INK)
        axis.set_xlim(0, 245)
        axis.set_xticks([0, 100, 200])
        axis.set_ylim(0, 104)
        axis.set_xlabel("Number of answers given", color=core.MUTED)
        core.style(axis, grid="y")
    axes[0][0].set_ylabel("Wrong answers (%)", color=core.MUTED)
    handles, names = axes[0][0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=core.MUTED, linestyle=":"))
    names = [*names, "answers picked at random"]
    figure.legend(handles, names, loc="outside lower center", ncols=3, frameon=False)
    return core.titled(figure, "The same number of answers from both readers: how many are wrong?")


# Is your function right?


def check(function: Test) -> None:
    nan = math.nan

    def ask(confidence: list, correct: list[str], answered: list[str], counts: list[int]) -> Tensor:
        parts = (
            torch.tensor(confidence),
            torch.tensor([[x == "y" for x in row] for row in correct]),
            torch.tensor([[x == "y" for x in row] for row in answered]),
        )
        kept = [part.clone() for part in parts]
        found = torch.as_tensor(function(*parts, counts))
        assert all(torch.equal(a, b) for a, b in zip(parts, kept, strict=True)), (
            "Your function changed one of its inputs."
        )
        shape = (len(confidence), 2, len(counts))
        assert found.shape == shape, (
            f"Return the shape [reader, 2, count], here {list(shape)}. Yours is {list(found.shape)}."
        )
        return found.double()

    def same(found: Tensor, wanted: list, message: str, slack: float = 1e-5) -> None:
        close = torch.allclose(found, torch.tensor(wanted).double(), atol=slack, equal_nan=True)
        rounded = [
            [round(x, 2) for x in row] for row in found.reshape(-1, found.shape[-1]).tolist()
        ]
        assert close, f"{message} Expected {wanted}, got {rounded}."

    # One reader, five answers: right, wrong, right, wrong, wrong from the surest down.
    sure, right = [[0.5, 0.9, 0.7, 0.6, 0.8]], ["nyynn"]
    found = ask(sure, right, ["yyyyy"], [1, 2, 4, 5])
    flipped = 1 - found[0, SURE]
    wanted = [0, 0.5, 0.5, 0.6]
    assert not torch.allclose(flipped, torch.tensor(wanted).double(), atol=1e-5), (
        "This is the share of right answers. Return the share that is wrong."
    )
    assert not torch.allclose(
        found[0, SURE], torch.tensor([1, 1, 0.75, 0.6]).double(), atol=0.01
    ), "You gave the answers this reader is least sure of. Start with the most confident one."
    same(found[0, SURE], wanted, "Take the surest answers first.")
    same(
        found[0, RANDOM],
        [0.6] * 4,
        "Three of this reader's five answers are wrong. Picked at random, any number of them should "
        "be wrong just as often.",
        slack=0.05,
    )
    # The surest two rows are a right "unknown". Two of the three answers are wrong.
    found = ask([[0.99, 0.98, 0.9, 0.8, 0.7]], ["yynyn"], ["nnyyy"], [1, 2, 3, 4])
    same(
        found[0, SURE, :3],
        [1, 0.5, 2 / 3],
        '"unknown" is not an answer. Leave it out before you count, however sure the reader is.',
    )
    same(
        found[0, RANDOM, :3],
        [2 / 3] * 3,
        "The control picks among the reader's answers, too, not among its *unknown*s.",
        slack=0.05,
    )
    same(
        found[0, :, 3],
        [nan, nan],
        "This reader has three answers, so it can't give four. Put nan there, for the control too.",
    )
    # Two readers on the same four sentences. The second one is far more confident.
    found = ask(
        [[0.4, 0.3, 0.2, 0.1], [0.96, 0.97, 0.98, 0.99]], ["yynn", "yynn"], ["yyyy", "yyyy"], [2, 4]
    )
    same(
        found[:, SURE],
        [[0, 0.5], [1, 0.5]],
        "Two readers. Give each of them the same number of answers, ordered by its own confidence.",
    )
    same(
        ask([[0.9, 0.8, 0.7], [0.9, 0.8, 0.7]], ["ynn", "nyy"], ["yyy", "ynn"], [1, 2])[:, SURE],
        [[0, 0.5], [1, nan]],
        "The readers can have different numbers of answers. Treat each one by itself.",
    )
    # Half of the first reader's answers are wrong, and all of the second one's.
    found = ask([[0.9, 0.8], [0.9, 0.8]], ["yn", "nn"], ["yy", "yy"], [2, 1])
    same(
        found[:, SURE],
        [[0.5, 0], [1, 1]],
        "Keep the order of `counts`. Here it is [2, 1].",
    )
    same(
        found[:, RANDOM],
        [[0.5, 0.5], [1, 1]],
        "The control is different for each reader. It picks among that reader's own answers.",
        slack=0.05,
    )


BROKEN = '''
def broken_wrong_in_top(confidence, correct, answered, counts):
    # Sort everything the reader says by its confidence, and take the first ones.
    found = torch.full((len(confidence), 2, len(counts)), float("nan"))
    for reader in range(len(confidence)):
        order = confidence[reader].argsort(descending=True)
        wrong = (~correct[reader, order]).float()
        for column, count in enumerate(counts):
            found[reader, 0, column] = wrong[:count].mean()
            found[reader, 1, column] = wrong.mean()
    return found
'''
BROKEN_RUN = "w30b.experiment(wrong_in_top=broken_wrong_in_top)"


if __name__ == "__main__":
    vr.command("W30b", experiment, summary, draw)
