"""W44: how early does a language model show that it is about to go wrong?

A small model works out sums, one equation per line, and draws every token at random from its own
probabilities. We know how much it hesitates before each token, and let an alarm ring when that is
more than usual. We line up the runs that go wrong at their first wrong token, and look at the
alarm before and after it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import core
from .sums import KINDS_OF_MISTAKE, RUNS, Runs, saved_runs
from .w45 import KINDS, SET, averaged, between, in_time, marked, measured, set_threshold

STEPS = range(-12, 13)  # tokens before and after the first wrong one
THRESHOLDS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
WRONG, RIGHT = "runs that go wrong", "right runs, same questions"


def first_mistake(written: Tensor, right: Tensor) -> Tensor:
    """The first token at which a run leaves the right text, or -1 if it never does.

    Both inputs are [run, token] and hold whole numbers, one for each kind of token. `written` is
    what the model wrote and `right` is what it should have written. Return one number per run.
    """
    wrong = written != right
    return torch.where(wrong.any(1), wrong.int().argmax(1), -1)


def line_up(alarm: Tensor, runs: Tensor, places: Tensor, steps: Sequence[int]) -> Tensor:
    """Cut out the alarm around one place in each run, so that all the places lie in one column.

    `alarm` is [run, token], with nan behind the end of a run. `runs` and `places` have the same
    length n: look at run `runs[i]` around token `places[i]`. `steps` are the tokens that we want,
    counted from there: -1 is the token before it, 0 the place itself, 1 the token after it.
    Return [n, step], with nan where a run has no such token.
    """
    tokens = places[:, None] + torch.tensor(list(steps))
    inside = (tokens >= 0) & (tokens < alarm.shape[1])
    values = alarm[runs[:, None], tokens.clamp(0, alarm.shape[1] - 1)]
    return torch.where(inside, values, torch.nan)


def partners(question: Tensor, mistake: Tensor) -> Tensor:
    """For every run, a run of the same question without a mistake, or -1 if there is none.

    It doesn't matter which one, because all runs without a mistake have the same text.
    """
    found = torch.full_like(question, -1)
    for number in question.unique():
        same = question == number
        fine = (same & (mistake < 0)).nonzero()[:, 0]
        if len(fine):
            found[same] = fine[0]
    return found


def risk(alarm: Tensor, threshold: float, mistake: Tensor) -> tuple[float, float]:
    """How often a run goes wrong at a token with a ring, and at a token without one.

    We count the tokens up to the first mistake of each run. What comes later follows from it.
    """
    token = torch.arange(alarm.shape[1])
    alive = ~alarm.isnan() & ((mistake[:, None] < 0) | (token <= mistake[:, None]))
    ringing, falls = (alarm > threshold)[alive], (token == mistake[:, None])[alive].float()
    return falls[ringing].mean().item(), falls[~ringing].mean().item()


def by_question(values: Tensor, question: Tensor) -> list[float] | None:
    """A mean over runs, with a 95% interval over questions."""
    values, question = values[~values.isnan()], question[~values.isnan()]
    return averaged([values[question == number].tolist() for number in question.unique()])


def experiment(
    first_mistake: Callable = first_mistake, line_up: Callable = line_up, rings: float = 1
) -> dict:
    """Line up the runs that go wrong at their first wrong token, beside runs that don't.

    We set the alarm on 40 questions, so that it rings `rings` times in a run without a mistake.
    """
    runs = saved_runs("plain")
    mistake = first_mistake(runs.written, runs.right)
    early = runs.question < SET
    threshold = set_threshold(runs.hesitation[early], mistake[early], rings)
    runs, mistake = runs.pick(~early), mistake[~early]
    alarm, asked, wrong = runs.hesitation, runs.question, (mistake >= 0).nonzero()[:, 0]
    partner, place = partners(asked, mistake)[wrong], mistake[wrong]
    both = partner >= 0
    ringing = torch.where(alarm.isnan(), torch.nan, (alarm > threshold).float())
    curves = {
        WRONG: line_up(ringing, wrong[both], place[both], STEPS),
        RIGHT: line_up(ringing, partner[both], place[both], STEPS),
    }
    caught, price = measured(in_time, alarm, threshold, mistake, asked)
    some = {name: runs.kind == KINDS_OF_MISTAKE.index(kind) for name, kind in KINDS.items()}
    some["mistakes in questions without a right run"] = torch.isin(asked, asked[wrong[~both]])
    likely = runs.surprise[wrong, place] < -torch.tensor(0.5).log()
    return {
        "threshold": threshold,
        "questions": len(asked.unique()),
        "runs": len(mistake),
        "runs that we can't read": RUNS * len(asked.unique()) - len(mistake),
        "tokens in a right run": (~alarm[mistake < 0].isnan()).sum(1).float().mean().item(),
        "runs that go wrong": len(wrong),
        **{f"runs with {name}": int(chosen.sum()) for name, chosen in some.items()},
        "questions with both": len(asked[wrong[both]].unique()),
        "steps": list(STEPS),
        "curves": {name: rows.nanmean(0).tolist() for name, rows in curves.items()},
        "how many runs in the curves": int(both.sum()),
        "mistakes with a ring": {
            "all mistakes": caught,
            **{
                name: by_question(ringing[wrong, place][chosen[wrong]], asked[wrong][chosen[wrong]])
                for name, chosen in some.items()
            },
        },
        "rings in a right run": price,
        "goes wrong at a ring, and elsewhere": risk(alarm, threshold, mistake),
        "the wrong token had more than half": by_question(likely.float(), asked[wrong]),
        "thresholds": {
            x: [*in_time(alarm, x, mistake), risk(alarm, x, mistake)[0]] for x in THRESHOLDS
        },
        "at every digit of a result": every_digit(runs, mistake),
        "tokens from the first wrong one to the last": spread(runs, mistake),
        "example": example(runs, mistake, wrong[both], partner[both]),
    }


def spread(runs: Runs, mistake: Tensor) -> float:
    """How many tokens lie between the first and the last wrong token, in half of the runs."""
    differs = (runs.written != runs.right)[mistake >= 0]
    last = differs.shape[1] - 1 - differs.flip(1).int().argmax(1)
    return (last - mistake[mistake >= 0]).float().median().item()


def every_digit(runs: Runs, mistake: Tensor) -> list[float]:
    """The same three numbers for an alarm that rings at every digit behind an equals sign."""
    alarm = every_result_digit(runs)
    return [*in_time(alarm, 0.5, mistake), risk(alarm, 0.5, mistake)[0]]


def every_result_digit(runs: Runs) -> Tensor:
    """An alarm that knows nothing about the model: it rings at all digits behind an equals sign."""
    digit = torch.tensor([piece.isdigit() for piece in runs.pieces] + [False])
    equals = torch.tensor(["=" in piece for piece in runs.pieces] + [False])
    line_end = torch.tensor(["\n" in piece for piece in runs.pieces] + [False])
    ringing = torch.where(runs.written < 0, torch.nan, 0.0)
    for run, tokens in enumerate(runs.written.tolist()):
        behind = False
        for place, token in enumerate(tokens):
            behind = (behind or bool(equals[token])) and not line_end[token]
            if token >= 0 and behind and digit[token]:
                ringing[run, place] = 1
    return ringing


def example(runs: Runs, mistake: Tensor, wrong: Tensor, partner: Tensor) -> dict:
    """The first question whose third line goes wrong in one run and right in another."""
    result = KINDS_OF_MISTAKE.index("result")
    for run, fine in zip(wrong.tolist(), partner.tolist(), strict=True):
        place = int(mistake[run])
        if runs.kind[run] == result and runs.text(run, 0, place).count("\n") == 2:
            break
    rows = {}
    for name, row in (("a right run", fine), ("a run that goes wrong", run)):
        length = int((runs.written[row] >= 0).sum())
        rows[name] = {
            "tokens": [runs.pieces[k] for k in runs.written[row, :length].tolist()],
            "hesitation": runs.hesitation[row, :length].tolist(),
        }
    return {"question": runs.questions[int(runs.question[run])].text, "place": place, "runs": rows}


def summary(result: dict) -> str:
    """One question with two runs, then the alarm around the first wrong token."""
    shown = result["example"]
    lines = [shown["question"]]
    for name, row in shown["runs"].items():
        rings = [hesitation > result["threshold"] for hesitation in row["hesitation"]]
        text, marks = marked(row["tokens"], {"rings": rings})
        lines += ["", f"{name[0].upper()}{name[1:]}", text, marks]
    lines += [
        "",
        (
            f"{result['questions']} questions, {result['runs']} runs. {result['runs that go wrong']}"
            f" go wrong: {result['runs with wrong results']} at a result, and"
            f" {result['runs with wrong steps']} at a step"
        ),
        "",
        f"{'Tokens from the first wrong one':<46}" + "".join(f"{x:>4}" for x in result["steps"]),
    ]
    for name, row in result["curves"].items():
        cells = "".join(f"{'-' if x is None else round(100 * x):>4}" for x in row)
        lines.append(f"{f'Rings (%), {name}':<46}{cells}")
    return "\n".join(lines)


def details(result: dict) -> str:
    """What the alarm catches, beside other thresholds and an alarm that knows nothing."""
    head = f"{'mistakes caught':>18}{'rings in a right run':>22}{'goes wrong at a ring':>22}"
    lines = [f"{'The alarm rings':<34}{head}"]
    now = [result["mistakes with a ring"]["all mistakes"][0], result["rings in a right run"][0]]
    at_ring, elsewhere = result["goes wrong at a ring, and elsewhere"]
    rows = {
        f"above {result['threshold']:.2f}, as in the figure": [*now, at_ring],
        **{f"above {float(x):.2f}": row for x, row in result["thresholds"].items()},
        "at every digit of a result": result["at every digit of a result"],
    }
    for name, (caught, rings, wrong) in rows.items():
        lines.append(f"{name:<34}{core.percent(caught):>18}{rings:>22.1f}{100 * wrong:>21.1f}%")
    lines += [
        f"At a token without a ring, {100 * elsewhere:.2f}% of the runs go wrong.",
        "",
        "Mistakes with a ring just before them, with a 95% interval over questions",
    ]
    for name, row in result["mistakes with a ring"].items():
        lines.append(f"  {name:<44}{between(row)}")
    share = between(result["the wrong token had more than half"])
    return "\n".join([*lines, "", f"The wrong token had more than half of the bets: {share}"])


def draw(result: dict) -> Figure:
    """Left: the hesitation in two runs of one question. Right: the alarm in all of them."""
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(12, 3.9), layout="constrained", width_ratios=(1.35, 1)
    )
    shown, steps = result["example"], range(-13, 12)
    fine, wrong = (shown["runs"][name] for name in ("a right run", "a run that goes wrong"))
    top = max(wrong["hesitation"])
    for step in steps:
        index, height = shown["place"] + step, [0.0, 0.0]
        for side, row in enumerate((fine, wrong)):
            if index < len(row["tokens"]):
                height[side] = row["hesitation"][index]
                word = row["tokens"][index].replace("\n", "\u21b5").replace("<|im_end|>", "")
                if step < 0 and side:
                    continue
                color = core.MUTED if step < 0 else (core.BLUE, core.ORANGE)[side]
                y = -top * (0.08 + 0.09 * side)
                left.text(step, y, word.strip(" "), ha="center", color=color, fontsize=9.5)
        if step <= 0:
            left.bar(step, height[0], width=0.7, color=core.INK)
        else:
            left.bar(step - 0.2, height[0], width=0.38, color=core.BLUE)
            left.bar(step + 0.2, height[1], width=0.38, color=core.ORANGE)
    core.style(left)
    left.axhline(result["threshold"], color=core.MUTED, linewidth=1.2, linestyle="--")
    left.text(
        -13.4, result["threshold"] + 0.03, "the alarm rings above", color=core.MUTED, fontsize=9
    )
    left.set_xticks([])
    left.set_xlim(-13.6, 11.6)
    left.set_ylim(-0.21 * top, 1.05 * top)
    left.set_yticks([0, 0.5, 1])
    left.set_title(
        "One question, two runs: how much the model hesitates",
        loc="left",
        fontsize=11,
        color=core.INK,
    )
    core.style(right)
    for name, color, width in ((WRONG, core.ORANGE, 5), (RIGHT, core.BLUE, 2)):
        right.plot(
            result["steps"],
            result["curves"][name],
            color=color,
            linewidth=width,
            alpha=0.85,
            label=name,
        )
    right.set_xticks(range(-12, 13, 4))
    right.set_ylim(-0.03, 1.05)
    right.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    right.set_xlabel("Tokens, counted from the first wrong one", color=core.MUTED)
    right.legend(frameon=False, loc="upper right", fontsize=9.5, labelcolor="linecolor")
    right.set_title(
        "How often the alarm rings, all questions", loc="left", fontsize=11, color=core.INK
    )
    return core.titled(figure, "When does the alarm rise?")


# The checks


def check(function: Callable) -> None:
    name = function.__name__.removeprefix("broken_")
    {"first_mistake": check_first_mistake, "line_up": check_line_up}[name](function)
    print(f"All tests for `{name}` passed!")


def check_first_mistake(function: Callable) -> None:
    right = torch.tensor([[4, 7, 7, 2, 9, -1], [4, 7, 7, 2, 9, -1], [3, 3, 5, 9, -1, -1]] * 2)
    written = right.clone()
    written[1, 2], written[1, 4] = 5, 1  # wrong twice
    written[2, 0] = 8  # wrong from the first token
    written[3, 5] = 6  # goes on behind the right end
    kept = written.clone(), right.clone()
    place = function(written, right)
    assert torch.equal(written, kept[0]) and torch.equal(right, kept[1]), (
        "Your function changed its input."
    )
    assert place.shape == (6,), "Return one number for every run."
    assert int(place[0]) == -1, "Return -1 for a run without a mistake, not 0."
    assert int(place[1]) == 2, "Return the first wrong token, not the last one."
    assert int(place[2]) == 0, "A run can go wrong at its very first token."
    assert int(place[3]) == 5, "A run that goes on where it should have ended is wrong there."
    assert place.tolist() == [-1, 2, 0, 5, -1, -1], "Look at every run on its own."


def check_line_up(function: Callable) -> None:
    alarm = torch.arange(24.0).view(3, 8)
    alarm[2, 6:] = torch.nan
    kept = alarm.clone()
    cut = function(alarm, torch.tensor([0, 2, 0, 1]), torch.tensor([3, 4, 1, 7]), range(-2, 3))
    assert torch.equal(alarm.nan_to_num(-1), kept.nan_to_num(-1)), "Your function changed `alarm`."
    assert cut.shape == (4, 5), "Return one row for each place, and one column for each step."
    assert cut[0].tolist() == [1, 2, 3, 4, 5], "The place itself belongs in the column of step 0."
    assert cut[1, :4].tolist() == [18, 19, 20, 21], "`runs` says which run each place belongs to."
    assert cut[1, 4].isnan(), "Behind the end of a run, the alarm is nan. Leave it like that."
    assert cut[2, 0].isnan(), (
        "Token -1 doesn't exist. Python reads it as the last one, so catch it and return nan."
    )
    assert cut[3, 3:].isnan().all(), "Return nan where the table has no such token."
    assert cut[2, 1:].tolist() == [0, 1, 2, 3] and cut[3, :3].tolist() == [13, 14, 15]


BROKEN = '''
def broken_first_mistake(written, right):
    """Find the last wrong token of each run, which is in its answer."""
    wrong = written != right
    last = written.shape[1] - 1 - wrong.flip(1).int().argmax(1)
    return torch.where(wrong.any(1), last, -1)
'''
BROKEN_RUN = '''
broken = w44.experiment(first_mistake=broken_first_mistake)
show(w44, broken)
'''.strip()
QUICK = ""


def fewer_rings() -> dict:
    result = experiment(rings=0.5)
    names = ("threshold", "curves", "mistakes with a ring", "rings in a right run")
    return {name: result[name] for name in names}


def the_mistake() -> dict:
    scope = dict(globals())
    exec(BROKEN, scope)  # noqa: S102
    result = experiment(first_mistake=scope["broken_first_mistake"])
    return {name: result[name] for name in ("curves", "mistakes with a ring")}


if __name__ == "__main__":
    also = {"break it": the_mistake, "try it": fewer_rings}
    core.command("W44", experiment, summary, details, draw, also=also)
