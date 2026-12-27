"""W30, second exercise: does varied training make a better reader, or only a bolder one?

Each reader has its own threshold, so one of them may simply answer more often. We give two readers
the same number of answers and compare how many are wrong.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from statistics import fmean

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
SURE, CONTROL = range(2)
DRAWS = 1000


def wrong_in_top(
    confidence: Tensor, correct: Tensor, answered: Tensor, counts: list[int]
) -> Tensor:
    """Compare readers at the same number of answers. All of them saw the same sentences, and the
    first three inputs have the shape `[reader, sentence]`. `answered` is False where a reader says
    *unknown*, which doesn't count as an answer, and `correct` is True where it is right. For each
    number in `counts`, let every reader give only that many answers, the ones it is most confident
    of. Keep sentence order for ties. What share of those answers is wrong? For the control, find
    the expected share wrong if confidence said nothing about which answers are right. Return
    `[reader, 2, count]`, with the control second, and `nan` in both places wherever a reader
    doesn't have that many answers.
    """
    found = torch.full((len(confidence), 2, len(counts)), torch.nan)
    for reader, given in enumerate(answered):
        order = confidence[reader, given].argsort(descending=True, stable=True)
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


def compare(test: Test, said: dict[str, w30.Panel]) -> dict:
    """Run the test on one ending, and resample its sentences for the interval of the difference.

    The interval needs a thousand runs without the control, so it uses the function above. A
    control may draw a thousand times by itself.
    """
    with torch.device("cpu"):
        parts = [
            torch.stack([getattr(panel, part) for panel in said.values()])
            for part in ("confidence", "correct", "answered")
        ]
        shares = torch.as_tensor(test(*parts, list(COUNTS)))
        tried = {name: every_threshold(panel) for name, panel in said.items()}
        generator = torch.Generator().manual_seed(0)
        tested = list(PRINTED)
        gaps = []
        for picks in torch.randint(
            parts[0].shape[1], (DRAWS, parts[0].shape[1]), generator=generator
        ):
            plain, varied = wrong_in_top(*(part[:, picks] for part in parts), tested)[:, SURE]
            gaps.append(varied - plain)
        bounds = torch.stack(gaps).nanquantile(torch.tensor([0.025, 0.975]), dim=0).T.tolist()
    found: dict = {}
    for row, name in zip(shares, said, strict=True):
        sure, control = ([None if math.isnan(x) else x for x in line] for line in row.tolist())
        known = [x for x in control if x is not None]
        found[name] = {
            **tried[name],
            "wrong": sure,
            "control": control,
            "wrong at random": fmean(known) if known else None,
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
    hits = correct[confidence.argsort(descending=True, stable=True)].tolist()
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
        for i in confidence.argsort(descending=True, stable=True)[:count].tolist()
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
    head = f"{head}{'control':>11}{'answers':>9}{'right':>7}"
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
        "  control: the average of your control over all numbers of answers",
        "  answers: how many this reader gives if nothing holds it back",
    ]
    return "\n".join([*lines, *surest_answers(result, later=False)])


def surest_answers(result: dict, later: bool) -> list[str]:
    """Three real answers for each ending and reader. The guide asks about *by accident* later."""
    lines = []
    for ending, readers in result["surest"].items():
        if (ending == "by accident") != later:
            continue
        for reader, rows in readers.items():
            lines += ["", f"The surest answers after {ending}, {reader}"]
            lines += [
                f"  {row['sentence']:<54}{row['says']:<12}{percent(row['confidence']):>5}"
                f"  {'right' if row['says'] == row['truth'] else 'wrong'}"
                for row in rows
            ]
    return lines


def more(result: dict) -> str:
    """What the guide asks about later: does any threshold keep the promise?"""
    lines = [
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
    return "\n".join([*lines, *surest_answers(result, later=True)])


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
            sure, control = (
                [(n, 100 * x) for n, x in zip(counts, row[key], strict=True) if x is not None]
                for key in ("wrong", "control")
            )
            axis.plot(*zip(*sure, strict=True), color=color, linewidth=2.2, label=name)
            axis.plot(*zip(*control, strict=True), color=color, linewidth=1.4, linestyle=":")
        axis.set_title(f"... {ending}.", loc="left", fontsize=11, color=core.INK)
        axis.set_xlim(0, 245)
        axis.set_xticks([0, 100, 200])
        axis.set_ylim(0, 104)
        axis.set_xlabel("Number of answers given", color=core.MUTED)
        core.style(axis, grid="y")
    axes[0][0].set_ylabel("Wrong answers (%)", color=core.MUTED)
    handles, names = axes[0][0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=core.MUTED, linestyle=":"))
    names = [*names, "control: confidence says nothing"]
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
    # The surest two rows are a right "unknown". Two of the three answers are wrong.
    found = ask([[0.99, 0.98, 0.9, 0.8, 0.7]], ["yynyn"], ["nnyyy"], [1, 2, 3, 4])
    same(
        found[0, SURE, :3],
        [1, 0.5, 2 / 3],
        '"unknown" is not an answer. Leave it out before you count, however sure the reader is.',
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
    same(
        ask([[0.9, 0.8], [0.9, 0.8]], ["yn", "nn"], ["yy", "yy"], [2, 1])[:, SURE],
        [[0.5, 0], [1, 1]],
        "Keep the order of `counts`. Here it is [2, 1].",
    )
    check_control(ask)
    # A threshold would keep a whole tie together. An exact count can split it.
    for tied in (2, 20):
        sure = [[0.9] * tied + [0.2]]
        found = ask(sure, ["y" + "n" * (tied - 1) + "y"], ["y" * (tied + 1)], [1, 2])
        same(
            found[0, SURE],
            [0, 0.5],
            "Keep sentence order for ties. Of the equally confident answers, only the first "
            "is right. Try stable=True when sorting.",
        )


def check_control(ask: Callable[..., Tensor]) -> None:
    """Any control passes that a reader with a worthless confidence would score. It may draw, too.

    Two readers see 240 sentences. The first gives 200 answers, 120 of them wrong, and the second
    gives 120, 30 of them wrong. Both are right more often where they are sure.
    """
    counts, total = [12, 24, 60, 120], 240

    def spread(size: int, bad: int) -> list[bool]:
        return [i * bad // size != (i + 1) * bad // size for i in range(size)]

    # From the surest answer down: is it wrong?
    readers = [spread(40, 10) + spread(160, 110), spread(60, 5) + spread(60, 25)]

    def run(seed: int) -> Tensor:
        """The same sentences, in another order for every seed."""
        order = torch.randperm(total, generator=torch.Generator().manual_seed(seed)).tolist()
        columns = []
        for wrong in readers:
            silent = total - len(wrong)  # a right *unknown*, and very sure of it
            confidence = [0.999 - 0.0001 * i for i in range(silent)]
            confidence += [0.95 - 0.003 * i for i in range(len(wrong))]
            correct = "y" * silent + "".join("n" if x else "y" for x in wrong)
            columns.append((confidence, correct, "n" * silent + "y" * len(wrong)))
        parts = zip(*columns, strict=True)
        return ask(*([[row[i] for i in order] for row in part] for part in parts), counts)

    def share(pick: Callable[[list[bool], int], list[bool]]) -> Tensor:
        """The share of wrong answers among those that `pick` takes."""
        found = [[sum(pick(row, n)) / len(pick(row, n)) for n in counts] for row in readers]
        return torch.tensor(found).double()

    first, second = run(0), run(1)
    assert not first.isnan().any(), "These readers have enough answers. Give a number every time."
    control = first[:, CONTROL]
    reader, column = divmod(int((control - second[:, CONTROL]).abs().argmax()), len(counts))
    one, other = (float(x[reader, CONTROL, column]) for x in (first, second))
    assert abs(one - other) < 0.08, (
        f"We gave you the same {total} sentences in two orders. For {counts[column]} answers, your "
        f"control was {one:.0%} wrong, then {other:.0%}. How much of that is luck?"
    )

    def close(wanted: Tensor) -> bool:
        return bool((control - wanted).abs().max() < 0.06)

    fair = share(lambda row, n: row)
    if close(fair):
        return
    assert not close(share(lambda row, n: row[:n])), (
        "Your control still depends on how sure the reader is. Which answers would be among its "
        "surest 12 if its confidence said nothing?"
    )
    assert not close(share(lambda row, n: row[-n:])), (
        "This is what a reader would score if it were surest where it's wrong. Does such a "
        "confidence say nothing, or the opposite?"
    )
    assert not close(share(lambda row, n: row + [False] * (total - len(row)))), (
        f"The first reader says *unknown* to {total - len(readers[0])} of the {total} sentences. "
        "Could your control give one of those as an answer?"
    )
    assert (control[0] - control[1]).abs().max() > 0.06, (
        "Both readers get the same control, but one of them is right far more often. Which of them "
        "does your number describe?"
    )
    reader, column = divmod(int((control - fair).abs().argmax()), len(counts))
    raise AssertionError(
        "If this reader's confidence said nothing about which of its answers are right, would "
        f"{float(control[reader, column]):.0%} of its surest {counts[column]} be wrong? Work it "
        "out by hand for a reader with four answers."
    )


BROKEN = '''
def broken_wrong_in_top(confidence, correct, answered, counts):
    # Sort everything the reader says by its confidence, and take the first ones.
    found = torch.full((len(confidence), 2, len(counts)), float("nan"))
    for reader in range(len(confidence)):
        order = confidence[reader].argsort(descending=True, stable=True)
        wrong = (~correct[reader, order]).float()
        for column, count in enumerate(counts):
            found[reader, 0, column] = wrong[:count].mean()
            found[reader, 1, column] = wrong.mean()
    return found
'''
BROKEN_RUN = "w30b.experiment(wrong_in_top=broken_wrong_in_top)"


if __name__ == "__main__":
    vr.command("W30b", experiment, summary, draw, more)
