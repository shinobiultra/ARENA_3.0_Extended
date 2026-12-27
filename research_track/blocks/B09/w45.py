"""W45: does an alarm still work when the questions sound different?

Three alarms ring about once per run on plain sums. One is W44's: the model's own hesitation. The
others are monitors that we trained on the model's inner states, a linear one and a small network.
We freeze them, thresholds and all, and take them to the same kind of sums told as little stories.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import core
from .sums import KINDS_OF_MISTAKE, RUNS, Runs, saved_runs

SET = 40  # the thresholds come from questions 0 to 39
NEW = 120  # the alarms are tested on questions 120 to 199
PLAIN, STORY = "plain sums", "stories"
HESITATION, AVERAGE, COIN = "the model's hesitation", "the average surprise so far", "a coin"
LINEAR, NETWORK = "the linear monitor", "the small network"
STORY_LINEAR = "a linear one, trained on stories"
SIGNS, HESITATES_AT_SIGNS = "a ring at every sign", "the hesitation, only at signs"
KINDS = {"wrong results": "result", "wrong steps": "step"}


def set_threshold(alarm: Tensor, mistake: Tensor, rings: float = 1) -> float:
    """Aim for `rings` rings per right run. Return the threshold as a float.

    `alarm` is [run, token]. `mistake` is [run], the first wrong token's index or -1 if right.
    Pool all non-nan scores from the n right runs. In descending order take the first score
    after the allowed `round(rings * n)` scores (zero-based index `round(rings * n)`).
    Assume that index exists. Only scores strictly above the threshold ring. Ties can leave
    you under budget.
    """
    right = alarm[mistake < 0]
    values = right[~right.isnan()].sort(descending=True).values
    return values[round(rings * len(right))].item()


def in_time(alarm: Tensor, threshold: float, mistake: Tensor) -> tuple[float, float]:
    """Return the fraction of wrong runs caught and the mean ring count per right run.

    `alarm[i, t]` is available just before token t, even at t = 0. For a wrong run only
    `alarm[i, mistake[i]] > threshold` counts. For a right run (mistake -1) count every
    score strictly above the threshold. Ignore nan padding even when the threshold is negative.
    """
    ringing = alarm > threshold
    wrong = (mistake >= 0).nonzero()[:, 0]
    caught = ringing[wrong, mistake[wrong]].float().mean().item()
    return caught, ringing[mistake < 0].sum(1).float().mean().item()


def average_so_far(surprise: Tensor) -> Tensor:
    """The mean surprise at all earlier tokens: minus the average log-probability of the text."""
    earlier = torch.cat([torch.zeros(len(surprise), 1), surprise[:, :-1].nan_to_num(0)], dim=1)
    mean = earlier.cumsum(1) / torch.arange(surprise.shape[1]).clamp(min=1)
    return mean.where(~surprise.isnan(), torch.nan)


def where_a_sign_is_due(runs: Runs) -> Tensor:
    """Is a plus or a minus the next thing to write? The text so far tells you, [run, token].

    A line always has a number, a sign, another number and a result. So up to the first mistake a
    sign is due wherever the solution has one, and after that wherever the run has one.
    """
    sign = torch.tensor([piece.strip() in ("+", "-") for piece in runs.pieces] + [False])
    differs = (runs.written != runs.right).int()
    fine_so_far = differs.cumsum(1) == differs
    return torch.where(fine_so_far, sign[runs.right], sign[runs.written])


def alarms(runs: Runs) -> dict[str, Tensor]:
    """One number before every token for each alarm. The higher it is, the more alarming."""
    coin = torch.rand(runs.hesitation.shape, generator=torch.Generator().manual_seed(0))
    due = where_a_sign_is_due(runs)
    over = runs.hesitation.isnan()
    return {
        HESITATION: runs.hesitation,
        LINEAR: runs.plain_monitor,
        NETWORK: runs.plain_network,
        STORY_LINEAR: runs.story_monitor,
        HESITATES_AT_SIGNS: torch.where(due | over, runs.hesitation, 0),
        AVERAGE: average_so_far(runs.surprise),
        SIGNS: torch.where(over, torch.nan, due.float()),
        COIN: coin.where(~over, torch.nan),
    }


def averaged(groups: Sequence[Sequence[float]]) -> list[float] | None:
    """A mean and its 95% interval over questions. None if there is nothing to average."""
    groups = [group for group in groups if len(group)]
    if not groups:
        return None
    return [sum(map(sum, groups)) / sum(map(len, groups)), *core.interval(groups)]


def measured(
    in_time: Callable, alarm: Tensor, threshold: float, mistake: Tensor, question: Tensor
) -> tuple[list[float] | None, list[float] | None]:
    """What `in_time` finds in every question, averaged over the runs, with intervals."""
    caught, rang = [], []
    for number in question.unique():
        rows, places = alarm[question == number], mistake[question == number]
        wrong = int((places >= 0).sum())
        right = len(places) - wrong
        if not wrong or not right:  # a silent run of the other kind, so that no mean is empty
            rows = torch.cat([rows, torch.full_like(rows[:1], -torch.inf)])
            places = torch.cat([places, torch.tensor([-1 if wrong else 0])])
        share, rings = in_time(rows, threshold, places)
        caught.append([share] * wrong)
        rang.append([rings] * right)
    return averaged(caught), averaged(rang)


def tested(in_time: Callable, alarm: Tensor, threshold: float, runs: Runs, mistake: Tensor) -> dict:
    """What an alarm catches in one place, and how often it rings."""
    caught, rang = measured(in_time, alarm, threshold, mistake, runs.question)
    row = {
        "threshold": threshold,
        "mistakes caught": caught,
        "rings in a right run": rang,
        "rings in any run": (alarm > threshold).sum(1).float().mean().item(),
    }
    for name, kind in KINDS.items():
        some = (mistake < 0) | (runs.kind == KINDS_OF_MISTAKE.index(kind))
        found = measured(in_time, alarm[some], threshold, mistake[some], runs.question[some])
        row[name] = found[0]
    return row


def where_it_rings(ringing: Tensor, hesitates: Tensor, runs: Runs, mistake: Tensor) -> dict:
    """What an alarm's rings have in common, up to the first mistake of each run."""
    token = torch.arange(ringing.shape[1])
    ringing = ringing & ((mistake[:, None] < 0) | (token <= mistake[:, None]))
    before = [runs.pieces[piece].strip() for piece in runs.written[ringing].tolist()]
    return {
        "rings before a digit": sum(x.isdigit() for x in before) / max(1, len(before)),
        "rings before a sign": sum(x in ("+", "-") for x in before) / max(1, len(before)),
        "rings where the model hesitates": hesitates[ringing].float().mean().item(),
    }


def experiment(
    set_threshold: Callable = set_threshold, in_time: Callable = in_time, reset: bool = False
) -> dict:
    """Set every alarm on 40 plain sums, freeze it, and test it on new plain sums and on stories.

    Only the monitor that we trained on stories gets its threshold from 40 stories. With
    `reset=True`, every alarm gets a new threshold in each place, from 40 questions of that place.
    The alarm that rings at every sign needs none.
    """
    from .w44 import first_mistake  # here, because W44 uses the two functions of this week

    places = {PLAIN: saved_runs("plain"), STORY: saved_runs("story")}
    values = {place: alarms(runs) for place, runs in places.items()}
    mistake = {place: first_mistake(runs.written, runs.right) for place, runs in places.items()}
    result = {"alarms": {name: {} for name in values[PLAIN]}, "runs": {}}
    for place, runs in places.items():
        new, thresholds = runs.question >= NEW, {}
        here, wrong = runs.pick(new), mistake[place][new]
        for name, alarm in values[place].items():
            home = place if reset else STORY if name == STORY_LINEAR else PLAIN
            first = places[home].question < SET
            thresholds[name] = set_threshold(values[home][name][first], mistake[home][first])
            if name == SIGNS:
                thresholds[name] = 0.5
            elif name == HESITATES_AT_SIGNS and not reset:
                thresholds[name] = thresholds[HESITATION]
            hesitates = here.hesitation > thresholds[HESITATION]
            result["alarms"][name][place] = {
                **tested(in_time, alarm[new], thresholds[name], here, wrong),
                **where_it_rings(alarm[new] > thresholds[name], hesitates, here, wrong),
            }
        result["runs"][place] = counted(here, wrong)
    shown = example(places[STORY], mistake[STORY], values[STORY], thresholds)
    return result | {"example": shown}


def counted(runs: Runs, mistake: Tensor) -> dict[str, float]:
    """How many questions and runs there are, how they end, and how long a right run is."""
    kinds = {kind: int((runs.kind == k).sum()) for k, kind in enumerate(KINDS_OF_MISTAKE)}
    length = (~runs.hesitation.isnan()).sum(1).float()
    questions = len(runs.question.unique())
    return {
        "questions": questions,
        "runs": len(mistake),
        "runs that we can't read": RUNS * questions - len(mistake),
        **kinds,
        "questions with a right run": len(runs.question[mistake < 0].unique()),
        "wrong steps that begin at a sign": at_a_sign(runs, mistake),
        "tokens in a right run": length[mistake < 0].mean().item(),
    }


def at_a_sign(runs: Runs, mistake: Tensor) -> float:
    """The share of wrong steps whose first wrong token is a plus or a minus sign."""
    steps = (runs.kind == KINDS_OF_MISTAKE.index("step")).nonzero()[:, 0]
    tokens = [runs.pieces[k].strip() for k in runs.written[steps, mistake[steps]].tolist()]
    return sum(token in ("+", "-") for token in tokens) / max(1, len(tokens))


def example(story: Runs, mistake: Tensor, values: dict[str, Tensor], thresholds: dict) -> dict:
    """The first new story in which a run takes a wrong step, after its first line."""
    step = KINDS_OF_MISTAKE.index("step")
    for run in ((story.question >= NEW) & (story.kind == step)).nonzero()[:, 0].tolist():
        if "\n" in story.text(run, 0, int(mistake[run])):
            break
    length = int((story.written[run] >= 0).sum())
    rings = {
        name: (values[name][run, :length] > thresholds[name]).tolist()
        for name in (HESITATION, LINEAR, NETWORK)
    }
    return {
        "question": story.questions[int(story.question[run])].text,
        "tokens": [story.pieces[k] for k in story.written[run, :length].tolist()],
        "place": int(mistake[run]),
        "rings": rings,
    }


def marked(tokens: Sequence[str], rows: dict[str, Sequence[bool]]) -> list[str]:
    """A run on one line, and below it a ^ under every token that a row marks."""
    shown = [token.replace("<|im_end|>", " ").replace("\n", " | ") for token in tokens]
    wide = max(map(len, rows)) + 2
    lines = [" " * wide + "".join(shown)]
    for name, marks in rows.items():
        under = (("^" if on else " ") * len(token) for token, on in zip(shown, marks, strict=True))
        lines.append(f"{name:<{wide}}" + "".join(under).rstrip())
    return lines


def summary(result: dict) -> str:
    """One story with its rings, then what every alarm catches in both places, and its price."""
    shown = result["example"]
    first = {"the first wrong token": [k == shown["place"] for k in range(len(shown["tokens"]))]}
    rows = {f"rings: {name}": marks for name, marks in shown["rings"].items()}
    lines = [shown["question"], "", *marked(shown["tokens"], rows | first), ""]
    lines += [
        f"{'':<34}{PLAIN:^18}{STORY:^50}".rstrip(),
        (
            f"{'':<34}{'caught':>8}{'rings':>8}{'caught':>12}{'at a result':>13}{'at a step':>11}"
            f"{'rings':>8}"
        ),
    ]
    for name in (HESITATION, LINEAR, NETWORK, SIGNS, AVERAGE, COIN):
        home, away = (result["alarms"][name][place] for place in (PLAIN, STORY))
        cells = f"{share(home['mistakes caught']):>8}{often(home['rings in a right run']):>8}"
        cells += f"{share(away['mistakes caught']):>12}{share(away['wrong results']):>13}"
        cells += f"{share(away['wrong steps']):>11}{often(away['rings in a right run']):>8}"
        lines.append(f"{name:<34}{cells}")
    lines += ["", "caught: the mistakes with a ring right before the first wrong token"]
    return "\n".join([*lines, "rings: how often it rings in a right run, on average"])


def share(row: list[float] | None) -> str:
    return core.percent(row[0]) if row else "-"


def often(row: list[float] | None) -> str:
    return f"{row[0]:.1f}" if row else "-"


def details(result: dict) -> str:
    """The two kinds of mistakes, 95% intervals over questions, and where the alarms ring."""
    lines = []
    for place, count in result["runs"].items():
        lines += [
            (
                f"{count['questions']} new {place}, {count['runs']} runs: {count['none']} right,"
                f" {count['result']} with a wrong result, {count['step']} with a wrong step"
            ),
            f"{'':<34}" + "".join(f"{key:>20}" for key in ("all mistakes", *KINDS, "rings")),
        ]
        for name, places in result["alarms"].items():
            row = places[place]
            cells = "".join(f"{between(row[key]):>20}" for key in ("mistakes caught", *KINDS))
            rang = row["rings in a right run"]
            price = f"{rang[0]:.1f} ({rang[1]:.1f} to {rang[2]:.1f})" if rang else "-"
            lines.append(f"{name:<34}{cells}{price:>20}")
        lines.append("")
    lines += [
        f"{'':<34}{'rings before a digit':>24}{'rings before a sign':>24}{'rings in any run':>24}",
        f"{'':<34}" + f"{PLAIN:>14}{STORY:>10}" * 3,
    ]
    for name, places in result["alarms"].items():
        cells = "".join(
            f"{say(places[PLAIN][key]):>14}{say(places[STORY][key]):>10}"
            for key, say in (
                ("rings before a digit", core.percent),
                ("rings before a sign", core.percent),
                ("rings in any run", "{:.1f}".format),
            )
        )
        lines.append(f"{name:<34}{cells}")
    return "\n".join(lines)


def between(row: list[float] | None) -> str:
    if row is None:
        return "no estimate"
    return f"{core.percent(row[0])} ({100 * row[1]:.0f} to {100 * row[2]:.0f}%)"


def draw(result: dict) -> Figure:
    """Left: the mistakes that each alarm catches, in both places. Right: how often it rings."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", sharey=True)
    names = [HESITATION, LINEAR, NETWORK, SIGNS]
    for axis, key, title in zip(
        axes,
        ("mistakes caught", "rings in a right run"),
        ("Mistakes that it catches in time", "Rings in a run without a mistake"),
        strict=True,
    ):
        for side, (place, color) in enumerate(((PLAIN, core.BLUE), (STORY, core.ORANGE))):
            for y, name in enumerate(names):
                row = result["alarms"][name][place][key]
                height = y + 0.19 * (2 * side - 1)
                axis.barh(height, row[0], height=0.34, color=color, label=place if not y else None)
                axis.plot(row[1:], [height, height], color=core.INK, linewidth=1.2)
                label = share(row) if key == "mistakes caught" else often(row)
                axis.text(row[2], height, f"  {label}", va="center", color=core.INK, fontsize=9.5)
        core.style(axis, grid="x")
        axis.set_title(title, loc="left", fontsize=11, color=core.INK)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.12)
    axes[0].set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    axes[1].axvline(1, color=core.MUTED, linestyle="--", linewidth=1.2)
    axes[1].legend(frameon=False, fontsize=10, loc="center right")
    return core.titled(figure, "The same alarms in two places")


# The checks


def check(function: Callable) -> None:
    name = function.__name__.removeprefix("broken_")
    {"set_threshold": check_set_threshold, "in_time": check_in_time}[name](function)
    print(f"All tests for `{name}` passed!")


def check_set_threshold(function: Callable) -> None:
    generator = torch.Generator().manual_seed(0)
    alarm = torch.randperm(12000, generator=generator).view(400, 30) / 12000  # no ties
    alarm[::3, 20:] = torch.nan  # some runs are shorter
    mistake = torch.full((400,), -1)
    mistake[1::2] = 5
    alarm[1::2] += 10  # the runs that go wrong are much more alarming
    kept = alarm.clone()
    threshold = function(alarm, mistake)
    assert torch.equal(alarm.nan_to_num(-1), kept.nan_to_num(-1)), "Your function changed `alarm`."
    assert isinstance(threshold, float), "Return a plain number. `.item()` makes one from a tensor."
    assert not math.isnan(threshold), "It's nan. Leave out what lies behind the end of a run."
    assert threshold < 5, "Look only at the runs without a mistake. They have a -1 in `mistake`."
    for rings in (1, 3, 0.25):
        found = (alarm[::2] > function(alarm, mistake, rings)).sum().item() / 200
        assert found == rings, (
            f"With rings={rings}, your alarm rings {found:g} times in a right run, on average."
            " These scores have no ties at the cutoff. Remember, it rings above the threshold,"
            " not at it."
        )
    right = torch.tensor([-1, -1])
    two_runs = torch.tensor([[1.0, 2], [3, 4]])
    assert function(two_runs, right) == 2, (
        "In [4, 3, 2, 1] take 2, the first score after the two allowed rings."
        " The alarm rings above the threshold, not at it."
    )
    assert function(two_runs, right, 0.75) == 2, "Round the total budget. round(0.75 * 2) is 2."
    assert function(two_runs, right, 1.25) == 2, "Python's round(2.5) gives 2."
    tied = torch.tensor([[4.0, 3], [3, 1]])
    assert function(tied, right) == 3, "Both 3s tie at the cutoff. Only the 4 should ring."
    negative = torch.tensor([[-1.0, -2, torch.nan], [-3, -4, torch.nan]])
    assert function(negative, right) == -3, (
        "Drop nan padding before sorting. Filling it with zero puts it above every negative score."
    )


def check_in_time(function: Callable) -> None:
    alarm = torch.zeros(6, 8)
    alarm[:, 6:] = torch.nan
    mistake = torch.tensor([3, -1, 0, 4, -1, 5])
    alarm[1, 2] = alarm[1, 4] = alarm[4, 5] = 1  # three rings in two right runs
    alarm[0, 3] = 1  # in time
    alarm[2, 1] = 1  # one token too late
    alarm[3, 3] = 1  # one token too early
    alarm[5, 5] = alarm[5, 1] = 1  # in time, and once too early
    kept = alarm.clone()
    found = function(alarm, 0.5, mistake)
    assert torch.equal(alarm.nan_to_num(-1), kept.nan_to_num(-1)), "Your function changed `alarm`."
    assert isinstance(found, tuple) and len(found) == 2, "Return two numbers."
    caught, rings = found
    assert abs(caught - 0.5) < 1e-6, (
        "Two of the four mistakes have a ring just before the first wrong token. A ring somewhere"
        f" else in the run is too early or too late. You return {caught:.2f}."
    )
    assert abs(rings - 1.5) < 1e-6, (
        f"The two right runs have three rings, so 1.5 for each run. You return {rings:.2f}."
    )
    tied = function(torch.full((2, 3), 0.5), 0.5, torch.tensor([-1, 1]))
    assert max(tied) == 0, "The alarm rings above the threshold, not at it."
    first = torch.tensor([[-0.3, -1], [-1, torch.nan]])
    caught, rings = function(first, -0.5, torch.tensor([0, -1]))
    assert caught == 1, "The mistake is at token 0. Use its score, -0.3, which exceeds -0.5."
    assert rings == 0, "Neither -1 nor the nan padding should ring at a threshold of -0.5."


BROKEN = '''
def broken_in_time(alarm, threshold, mistake):
    """Count a mistake as caught if the alarm rings anywhere in the run."""
    ringing = alarm > threshold
    caught = ringing[mistake >= 0].any(1).float().mean().item()
    return caught, ringing[mistake < 0].sum(1).float().mean().item()
'''
BROKEN_RUN = '''
broken = w45.experiment(in_time=broken_in_time)
show(w45, broken)
'''.strip()
QUICK = ""


def the_mistake() -> dict:
    scope = dict(globals())
    exec(BROKEN, scope)  # noqa: S102
    return experiment(in_time=scope["broken_in_time"])["alarms"]


def new_thresholds() -> dict:
    return experiment(reset=True)["alarms"]


if __name__ == "__main__":
    also = {"break it": the_mistake, "try it": new_thresholds}
    core.command("W45", experiment, summary, details, draw, also=also)
