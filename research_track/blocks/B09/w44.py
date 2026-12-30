"""W44: how early does a language model show that it is about to go wrong?

A small model works out sums, one equation per line, and draws every token at random from its own
probabilities. We know how much it hesitates before each token, and let an alarm ring when that is
more than usual. We line up the runs that go wrong at their first wrong token, and look at the
alarm before and after it.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import core
from .sums import FETCH, KINDS_OF_MISTAKE, RUNS, Runs, model, prompt, saved_runs, tokenizer
from .w45 import KINDS, SET, averaged, between, in_time, marked, measured, set_threshold

STEPS = range(-12, 13)  # tokens before and after the first wrong one
SHOWN = slice(8, None)  # the steps that we print, from 4 tokens before it
THRESHOLDS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
SHOWN_RUNS = FINE_RUN, WRONG_RUN = "a right run", "a run that goes wrong"
LINE = "runs with another line instead of the answer"
ALL, WRONG, RIGHT = (
    "all runs that go wrong",
    "questions with both: wrong runs",
    "  their right runs",
)


def hesitation(logits: Tensor) -> Tensor:
    """How unsure the model is before each token: the entropy of its next guess.

    `logits` is [place, token]. Each row holds one score for every token that could come next, and
    a softmax turns the row into probabilities p. Its entropy is minus the sum of p times log(p),
    with the natural logarithm. Return one number for each place.
    """
    log_p = logits.log_softmax(-1)
    return -(log_p.exp() * log_p).sum(-1)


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
    length n. For each step s in `steps`, take token `places[i] + s` of run `runs[i]`.
    Step 0 uses the score available just before the model writes token `places[i]`.
    Return [n, step], with nan for missing tokens, e.g. step -1 at the first token.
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


def two_in_a_row(alarm: Tensor, threshold: float, mistake: Tensor) -> dict[str, float]:
    """What it means if the alarm rings at two tokens in a row, up to the first mistake."""
    ringing, token = alarm > threshold, torch.arange(alarm.shape[1] - 1)
    alive = (mistake[:, None] < 0) | (token <= mistake[:, None])
    twice = ringing[:, :-1] & ringing[:, 1:] & alive
    fell = twice & (token == mistake[:, None])
    return {
        "how often": int(twice.sum()),
        "the first ring was at a mistake": (fell.sum() / twice.sum()).item(),
        "share of all mistakes": (fell.sum() / (mistake >= 0).sum()).item(),
        "right runs in which it happens": twice[mistake < 0].any(1).float().mean().item(),
    }


def by_question(values: Tensor, question: Tensor) -> list[float] | None:
    """A mean over runs, with a 95% interval over questions."""
    values, question = values[~values.isnan()], question[~values.isnan()]
    return averaged([values[question == number].tolist() for number in question.unique()])


def experiment(
    first_mistake: Callable = first_mistake, line_up: Callable = line_up, rings: float = 1
) -> dict:
    """Line up the runs that go wrong at their first wrong token, beside runs that don't.

    On 40 questions we aim for `rings` rings per right run. Ties can leave us below that target.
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
        ALL: line_up(ringing, wrong, place, STEPS),
        WRONG: line_up(ringing, wrong[both], place[both], STEPS),
        RIGHT: line_up(ringing, partner[both], place[both], STEPS),
    }
    caught, price = measured(in_time, alarm, threshold, mistake, asked)
    some = {name: runs.kind == KINDS_OF_MISTAKE.index(kind) for name, kind in KINDS.items()}
    some["mistakes in questions without a right run"] = torch.isin(asked, asked[wrong[~both]])
    likely = runs.surprise[wrong, place] < -torch.tensor(0.5).log()
    missed = ringing[wrong, place] == 0
    return {
        "threshold": threshold,
        "questions": len(asked.unique()),
        "runs": len(mistake),
        "runs that we can't read": RUNS * len(asked.unique()) - len(mistake),
        "tokens in a right run": (~alarm[mistake < 0].isnan()).sum(1).float().mean().item(),
        "runs that go wrong": len(wrong),
        **{f"runs with {name}": int(chosen.sum()) for name, chosen in some.items()},
        LINE: int((runs.right[wrong, place] == runs.pieces.index("Answer")).sum()),
        "questions with both": len(asked[wrong[both]].unique()),
        "questions without a right run": len(asked[wrong[~both]].unique()),
        "steps": list(STEPS),
        "curves": {name: rows.nanmean(0).tolist() for name, rows in curves.items()},
        "wrong runs in questions with both": int(both.sum()),
        "mistakes with a ring": {
            "all mistakes": caught,
            **{
                name: by_question(ringing[wrong, place][chosen[wrong]], asked[wrong][chosen[wrong]])
                for name, chosen in some.items()
            },
        },
        "missed in questions with both": int((missed & both).sum()),
        "the questions without a right run": never_right(runs, mistake, missed),
        "rings in a right run": price,
        "goes wrong at a ring, and elsewhere": risk(alarm, threshold, mistake),
        "two rings in a row": two_in_a_row(alarm, threshold, mistake),
        "the wrong token had more than half": by_question(likely.float(), asked[wrong]),
        "thresholds": {
            x: [*in_time(alarm, x, mistake), risk(alarm, x, mistake)[0]] for x in THRESHOLDS
        },
        "at every digit of a result": every_digit(runs, mistake),
        "example": example(runs, mistake, wrong[both], partner[both]),
    }


def never_right(runs: Runs, mistake: Tensor, missed: Tensor) -> list[dict]:
    """In each question that no run gets right: does the alarm ring, and how sure is the model?

    `missed` says for every wrong run whether its first mistake came without a ring.
    """
    wrong = (mistake >= 0).nonzero()[:, 0]
    place, asked = mistake[wrong], runs.question[wrong]
    found = []
    for question in asked[~torch.isin(asked, runs.question[mistake < 0])].unique():
        here = asked == question
        rows, at = wrong[here], place[here]
        texts = [runs.text(row, 0, int((runs.written[row] >= 0).sum())) for row in rows.tolist()]
        found.append(
            {
                "question": int(question),
                "wrong runs": len(rows),
                "missed": int(missed[here].sum()),
                "places": len(at.unique()),
                "wrong tokens": len(runs.written[rows, at].unique()),
                "chance of the wrong token": [
                    (-runs.surprise[rows, at]).exp().min().item(),
                    (-runs.surprise[rows, at]).exp().max().item(),
                ],
                "answers": len({text.split("Answer:")[-1] for text in texts}),
            }
        )
    return found


def answer_digits(tokens: Tensor) -> list[list[int]]:
    """For every run, the places of the digits behind "Answer:"."""
    pieces = [*saved_runs("plain").pieces, ""]  # the last one stands for a token behind the end
    behind = torch.tensor([":" in piece for piece in pieces])[tokens].cumsum(1) > 0
    digit = torch.tensor([piece.isdigit() for piece in pieces])[tokens]
    return [row.nonzero()[:, 0].tolist() for row in digit & behind]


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


def example(runs: Runs, mistake: Tensor, wrong: Tensor, partner: Tensor) -> dict | None:
    """The first question whose third line goes wrong in one run and right in another."""
    pairs = list(zip(wrong.tolist(), partner.tolist(), strict=True))
    results = [pair for pair in pairs if runs.kind[pair[0]] == KINDS_OF_MISTAKE.index("result")]
    third = [
        (run, fine)
        for run, fine in results
        if runs.text(run, 0, int(mistake[run])).count("\n") == 2
    ]
    if not pairs:
        return None
    run, fine = (third or results or pairs)[0]
    place = int(mistake[run])
    rows = {}
    for name, row in zip(SHOWN_RUNS, (fine, run), strict=True):
        length = int((runs.written[row] >= 0).sum())
        rows[name] = {
            "tokens": [runs.pieces[k] for k in runs.written[row, :length].tolist()],
            "hesitation": runs.hesitation[row, :length].tolist(),
        }
    return {"question": runs.questions[int(runs.question[run])].text, "place": place, "runs": rows}


# The model itself reads one of the two runs


def read_again(run: str = WRONG_RUN) -> Tensor | None:
    """Let the model read one of the two runs again. Return its logits before every token.

    They're the ones it had when it wrote the run: [place, token], one row for each token of the
    run. Without the model on this computer, say so and return None.
    """
    shown = core.saved("W44")["example"]
    question = next(q for q in saved_runs("plain").questions if q.text == shown["question"])
    try:
        read, network = tokenizer(), model()
    except OSError:
        print(
            "The model isn't on this computer. So these are the numbers that we saved, not yours."
        )
        print(f"To get it (1 GB): {FETCH}")
        return None
    tokens = [read.encode(token)[0] for token in shown["runs"][run]["tokens"]]
    seen = torch.tensor([prompt(question) + tokens[:-1]])
    return network(seen, logits_to_keep=len(tokens)).logits[0]


def saved_hesitation(run: str = WRONG_RUN) -> Tensor:
    return torch.tensor(core.saved("W44")["example"]["runs"][run]["hesitation"])


def live(run: str = WRONG_RUN) -> None:
    """Let the model read one of the two runs again, and print where it hesitates."""
    logits = read_again(run)
    numbers = (saved_hesitation(run) if logits is None else hesitation(logits)).tolist()
    tokens = core.saved("W44")["example"]["runs"][run]["tokens"]
    print("\n".join(marked(tokens, {"above 0.1": [number > 0.1 for number in numbers]})))
    some = [f"{x:.2f} before {t.strip()}" for t, x in zip(tokens, numbers, strict=True) if x > 0.1]
    print(f"\nThe hesitation: {', '.join(some)}. Everywhere else it's below 0.1.")


def draw_run(run: str, numbers: Tensor) -> Figure:
    """One of the two runs, token by token, with your number above each token."""
    shown = core.saved("W44")["example"]
    figure, axis = plt.subplots(figsize=(12, 2.7), layout="constrained")
    color, place, end = core.ORANGE if run == WRONG_RUN else core.BLUE, shown["place"], 0
    top = max(float(numbers.max()), 1.0)
    for index, token in enumerate(shown["runs"][run]["tokens"]):
        word = token.replace("\n", "\u21b5").replace("<|im_end|>", " ")
        middle, end = end + (len(word) - 1) / 2, end + len(word)
        here = index == place
        axis.bar(middle, float(numbers[index]), width=0.8, color=color if here else core.INK)
        axis.text(
            middle,
            -0.06 * top,
            word,
            ha="center",
            va="top",
            family="monospace",
            fontsize=12 if here else 10,
            fontweight="bold" if here else "normal",
            color=color if here else core.MUTED,
        )
    core.style(axis)
    axis.spines["bottom"].set_visible(False)
    axis.set_xticks([])
    axis.set_xlim(-1, end)
    axis.set_ylim(-0.22 * top, 1.05 * top)
    axis.set_yticks([0, 0.5, 1])
    return core.titled(figure, "How much does the model hesitate before each token?")


def model_again() -> dict:
    """What the model itself says about the two runs, beside the numbers that we saved."""
    result = {}
    for run in SHOWN_RUNS:
        logits, place = read_again(run), core.saved("W44")["example"]["place"]
        numbers = hesitation(logits)
        result[run] = {
            "tokens": len(numbers),
            "scores before each token": logits.shape[1],
            "largest difference to the saved numbers": (numbers - saved_hesitation(run))
            .abs()
            .max()
            .item(),
            "at the digit where the runs part, and at the next": numbers[
                place : place + 2
            ].tolist(),
            "above 0.1": int((numbers > 0.1).sum()),
        }
    best = logits[place].softmax(-1).topk(3)
    result["chances of the digit where they part"] = {
        tokenizer().decode([token]): chance
        for token, chance in zip(best.indices.tolist(), best.values.tolist(), strict=True)
    }
    return result


# What we print and draw


def summary(result: dict) -> str:
    """One question with two runs, then the alarm around the first wrong token."""
    shown, both = result["example"], result["questions with both"]
    lines = [shown["question"]] if shown else ["No question has both right and wrong runs."]
    for name, row in shown["runs"].items() if shown else ():
        rings = [hesitation > result["threshold"] for hesitation in row["hesitation"]]
        text, marks = marked(row["tokens"], {"rings": rings})
        lines += ["", f"{name[0].upper()}{name[1:]}", text, marks]
    caught, rings = result["mistakes with a ring"]["all mistakes"], result["rings in a right run"]
    price = f", and {rings[0]:.1f} times in a right run" if rings else ""
    results, steps = (result[f"runs with {kind}"] for kind in KINDS)
    another = f" ({result[LINE]} of these write another line instead of the answer.)"
    lines += [
        "",
        (
            f"{result['questions']} questions, {result['runs']} runs. {results + steps} go wrong:"
            f" {results} write a wrong result, and {steps} take a wrong step."
            f"{another if result[LINE] else ''}"
        ),
        f"The alarm rings right before {between(caught)} of the mistakes{price}.",
        "",
        "How often it rings (%), counted in tokens from the mistake",
        f"{'':<34}" + "".join(f"{x:>4}" for x in result["steps"][SHOWN]),
    ]
    for name, row in result["curves"].items():
        cells = "".join(f"{'-' if x is None else round(100 * x):>4}" for x in row[SHOWN])
        lines.append(f"{name:<34}{cells}")
    return "\n".join([*lines, f"({both} questions have both right and wrong runs.)"])


def details(result: dict) -> str:
    """What the alarm catches, beside other thresholds and an alarm that knows nothing."""
    head = f"{'mistakes caught':>18}{'rings in a right run':>22}{'goes wrong at a ring':>22}"
    lines = [f"{'The alarm rings':<34}{head}"]
    now = [result["mistakes with a ring"]["all mistakes"][0], result["rings in a right run"][0]]
    at_ring, elsewhere = result["goes wrong at a ring, and elsewhere"]
    rows = {
        f"above {result['threshold']:.3f}, as in the figure": [*now, at_ring],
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
    mixed = result["missed in questions with both"]
    pairs = result["wrong runs in questions with both"]
    lines += [
        "",
        f"First mistakes missed in questions with both kinds of run: {mixed} of {pairs}",
        "",
        "Questions without a right run. Count distinct places, wrong tokens and final answers.",
        "Chance is the probability the model gave the token it drew at the first mistake.",
        "  question    missed    places    tokens             chance    answers",
    ]
    for row in result["the questions without a right run"]:
        missed = f"{row['missed']}/{row['wrong runs']}"
        low, high = row["chance of the wrong token"]
        chance = f"{low:.1%}" if low == high else f"{low:.1%} to {high:.1%}"
        lines.append(
            f"{row['question']:>10}{missed:>10}{row['places']:>10}{row['wrong tokens']:>10}"
            f"{chance:>19}{row['answers']:>11}"
        )
    share, twice = result["the wrong token had more than half"], result["two rings in a row"]
    lines += [
        "",
        f"The wrong token had more than half of the bets: {between(share)}",
        (
            f"Two rings in a row: {twice['how often']} times. In"
            f" {core.percent(twice['the first ring was at a mistake'])} of them the run has just gone"
            f" wrong. That's {core.percent(twice['share of all mistakes'])} of all first mistakes."
        ),
        (
            "It also happens in"
            f" {core.percent(twice['right runs in which it happens'])} of the right runs."
        ),
    ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Left: the hesitation in two runs of one question. Right: the alarm in all of them."""
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(12, 4.2), layout="constrained", width_ratios=(1.3, 1)
    )
    draw_runs(left, result)
    core.style(right)
    zero, both = result["steps"].index(0), result["wrong runs in questions with both"]
    for key, name, color, look in (
        (WRONG, f"{both} wrong runs, and", core.ORANGE, {"linewidth": 5, "markersize": 13}),
        (RIGHT, "right runs, same questions", core.BLUE, {"linewidth": 2, "markersize": 6}),
        (
            ALL,
            f"all {result['runs that go wrong']} wrong runs",
            core.INK,
            {"linewidth": 1.4, "linestyle": ":", "markersize": 5},
        ),
    ):
        row = [math.nan if x is None else x for x in result["curves"][key]]
        right.plot(
            result["steps"], row, marker="o", color=color, markevery=[zero], label=name, **look
        )
        if key != RIGHT and not math.isnan(row[zero]):
            right.text(
                -0.9, row[zero], core.percent(row[zero]), ha="right", va="center", color=color
            )
    right.set_xticks(range(-12, 13, 4))
    right.set_ylim(-0.03, 1.08)
    right.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    right.set_xlabel("Tokens, counted from the first wrong one", color=core.MUTED)
    right.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.56, 1.0),
        fontsize=9.5,
        labelcolor="linecolor",
        markerscale=0.5,
    )
    right.set_title("How often the alarm rings", loc="left", fontsize=11, color=core.INK)
    return core.titled(figure, "When does the alarm rise?")


def draw_runs(left, result: dict) -> None:
    """Two runs of one question, token by token, with the hesitation above."""
    shown, steps = result["example"], range(-13, 12)
    left.set_title(
        "One question, two runs: how much the model hesitates",
        loc="left",
        fontsize=11,
        color=core.INK,
    )
    if not shown:
        return left.axis("off")
    fine, wrong = (shown["runs"][name] for name in SHOWN_RUNS)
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


# The checks


def check(function: Callable) -> None:
    name = function.__name__.removeprefix("broken_")
    checks = (check_hesitation, check_first_mistake, check_line_up)
    {test.__name__.removeprefix("check_"): test for test in checks}[name](function)
    print(f"All tests for `{name}` passed!")


def check_hesitation(function: Callable) -> None:
    rows = {
        "four tokens with the same score": ([3.0, 3, 3, 3], math.log(4)),
        "two tokens that share everything": ([5.0, -1000, 5, -1000], math.log(2)),
        "one token that gets everything": ([1000.0, 0, 0, 0], 0.0),
        "chances of 1/2, 1/4, 1/8 and 1/8": ([math.log(4), math.log(2), 0, 0], 1.75 * math.log(2)),
    }
    logits = torch.tensor([row for row, _ in rows.values()])
    kept = logits.clone()
    found = function(logits)
    assert torch.equal(logits, kept), "Your function changed `logits`."
    assert found.shape == (4,), "Return one number for every row of `logits`."
    assert not found.isnan().any(), (
        "One of your numbers is nan. A chance can be so small that it becomes 0, and log(0) is minus"
        " infinity. `log_softmax` gives you the logarithms directly."
    )
    for (name, (_, wanted)), number in zip(rows.items(), found.tolist(), strict=True):
        assert abs(number - wanted) < 1e-3, (
            f"For {name}, the entropy is {wanted:.2f}. Yours is {number:.2f}."
        )


def check_first_mistake(function: Callable) -> None:
    right = torch.tensor([[4, 7, 7, 2, 9, -1], [4, 7, 7, 2, 9, -1], [3, 3, 5, 9, -1, -1]] * 2)
    written = right.clone()
    written[1, 2], written[1, 4] = 5, 1  # wrong twice
    written[2, 0] = 8  # wrong from the first token
    written[3, 5] = 6  # goes on behind the right end
    written[4, 3:] = -1  # stops too early
    kept = written.clone(), right.clone()
    place = function(written, right)
    assert torch.equal(written, kept[0]) and torch.equal(right, kept[1]), (
        "Your function changed its input."
    )
    assert place.shape == (6,), "Return one number for every run."
    assert not place.is_floating_point(), "Return whole numbers. We use them as places in a table."
    assert int(place[0]) == -1, "Return -1 for a run without a mistake, not 0."
    assert int(place[1]) == 2, "Return the first wrong token, not the last one."
    assert int(place[2]) == 0, "A run can go wrong at its very first token."
    assert int(place[3]) == 5, "A run that goes on where it should have ended is wrong there."
    assert int(place[4]) == 3, "A run that stops too early is wrong where it stops."
    assert place.tolist() == [-1, 2, 0, 5, 3, -1], "Look at every run on its own."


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
    apart = function(alarm, torch.tensor([1]), torch.tensor([5]), [-4, 0, 1])
    assert apart.tolist() == [[9, 13, 14]], "Return the tokens in `steps` and no others."
    first = function(alarm, torch.tensor([1]), torch.tensor([0]), [-1, 0, 1])
    assert first[0, 0].isnan() and first[0, 1:].tolist() == [8, 9], (
        "At token 0 there's already a score for step 0. Only step -1 is missing here."
    )


BROKEN = '''
def broken_first_mistake(written, right):
    """Look only at the answer, because that's what counts. Find its last wrong digit."""
    places = torch.full((len(written),), -1)
    answers = zip(w44.answer_digits(written), w44.answer_digits(right), strict=True)
    for run, pairs in enumerate(answers):
        for mine, theirs in zip(*pairs):
            if written[run, mine] != right[run, theirs]:
                places[run] = mine
    return places
'''
BROKEN_RUN = '''
broken = w44.experiment(first_mistake=broken_first_mistake)
show(w44, broken)
'''.strip()
QUICK = ""
# The notebook's first cell of this week, with nothing hidden
OPEN = '''
# Loads the model and lets it read the second run again, for about 20 seconds
run = "a run that goes wrong"
logits = w44.read_again(run)  # 151,936 scores before each of the 71 tokens
numbers = w44.saved_hesitation(run) if logits is None else hesitation(logits)
print(f"Above 0.1 at {(numbers > 0.1).sum()} of {len(numbers)} tokens")
print(f"At token 44, the digit where the two runs part: {numbers[44]:.2f}")
w44.draw_run(run, numbers);
'''.strip()


def fewer_rings() -> dict:
    result = experiment(rings=0.5)
    names = ("threshold", "curves", "mistakes with a ring", "rings in a right run")
    return {name: result[name] for name in names}


def the_mistake() -> dict:
    scope = dict(globals()) | {"w44": sys.modules[__name__]}
    exec(BROKEN, scope)  # noqa: S102
    result = experiment(first_mistake=scope["broken_first_mistake"])
    runs = saved_runs("plain")
    runs = runs.pick(runs.question >= SET)
    first, last = (
        f(runs.written, runs.right) for f in (first_mistake, scope["broken_first_mistake"])
    )
    both = (first >= 0) & (last >= 0)
    return {
        "runs with a wrong digit in the answer": int((last >= 0).sum()),
        "runs that go wrong but end right": int(((first >= 0) & (last < 0)).sum()),
        "tokens from the first mistake to there": (last - first)[both].float().median().item(),
        "the highest hesitation there": runs.hesitation[both, last[both]].max().item(),
        **{name: result[name] for name in ("curves", "mistakes with a ring", "example")},
    }


if __name__ == "__main__":
    also = {"break it": the_mistake, "try it": fewer_rings, "the model again": model_again}
    more = {"W44_one_run": lambda _: draw_run(WRONG_RUN, saved_hesitation())}
    core.command("W44", experiment, summary, details, draw, also=also, more=more, live=live)
