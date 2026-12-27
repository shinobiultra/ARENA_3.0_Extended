"""W42: does the loop know the answer before it says so?

W41's loop needs four passes for a card that is far from its end. We fit a reader on its state
after every pass and ask whether the end is already in there, what is in there instead, and
whether anything shows that the answer isn't final yet.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor, nn

from . import core
from .loops import NAMES, Cards, Network, deal, one_block_per_pass, train, walk
from .w41 import LONG, think, trained_loop

PASSES = range(5)  # 0 is the start, before any pass
GROUPS = {"0 or 1": (0, 1), "2": (2, 2), "3 or 4": (3, 4), "5 to 8": (5, 8), "9 to 15": (9, 15)}
FAR = 9  # a far card is at least nine steps from its end
FITTED_AFTER, LABEL = 2, 4  # the reader that is fitted only once: after pass 2, "4 steps ahead"
AHEAD = [*range(FAR), "end"]


def fit_reader(
    states: Tensor, labels: Tensor, strength: float = 0.01
) -> Callable[[Tensor], Tensor]:
    """Fit a linear reader that turns a state into a name, and return it as a function.

    `states` is [card, width] and `labels` holds one name (0 to 63) per card. Use ridge
    regression onto 64 columns, 1 for the right name and 0 for the others, with a penalty of
    `strength` times the number of cards. The function you return takes states of the shape
    [..., width] and gives the best name for each.
    """
    targets = F.one_hot(labels, len(NAMES)).float()
    penalty = strength * len(states) * torch.eye(states.shape[1])
    weights = torch.linalg.solve(states.T @ states + penalty, states.T @ targets)
    return lambda new: (new @ weights).argmax(-1)


def steps_ahead(said: Tensor, path: Tensor) -> Tensor:
    """How many steps ahead of each card lies the card that it names?

    `said` is [map, card]. `path` is [map, card, step]: `path[m, c, k]` is the name of the card
    that lies k steps ahead of card c. Return the number of steps for every card, the smallest if
    there are several, and -1 if the name isn't on the path.
    """
    match = path == said[..., None]
    return torch.where(match.any(-1), match.int().argmax(-1), -1)


def halves(cards: Cards) -> tuple[Cards, Cards]:
    """Split by map, so that no card of a test map is ever used for fitting."""
    half = len(cards.name) // 2
    return tuple(Cards(*(x[part] for x in vars(cards).values())) for part in cuts(half))


def cuts(half: int) -> tuple[slice, slice]:
    return slice(None, half), slice(half, None)


def by_group(right: Tensor, cards: Cards) -> dict[str, float]:
    """The share of right answers for all cards together, and split by distance to the end."""
    shares = {"all cards": right.float().mean().item()}
    for name, (low, high) in GROUPS.items():
        inside = (cards.steps >= low) & (cards.steps <= high)
        shares[name] = right[inside].float().mean().item()
    return shares


def look(said: Tensor, cards: Cards, path: Tensor, steps_ahead: Callable) -> list[float]:
    """Where far cards look: the share naming the card 0 to 8 steps ahead, then the end."""
    far = cards.steps >= FAR
    at_end = (said == cards.end)[far]
    ahead = steps_ahead(said, path)[far]
    shares = [((ahead == k) & ~at_end).float().mean().item() for k in range(FAR)]
    return [*shares, at_end.float().mean().item()]


@torch.no_grad()
def inside(
    network: Network,
    states: list[Tensor],
    cards: Cards,
    fit_reader: Callable,
    steps_ahead: Callable,
    label: int,
) -> dict:
    """Fit readers on the first half of the maps, and test them on the second half."""
    fit, test = halves(cards)
    first, second = cuts(len(fit.name))
    path, ahead = walk(fit, LONG), walk(test, LONG)
    far, test_far = fit.steps >= FAR, test.steps >= FAR
    before, after = [s[first] for s in states], [s[second] for s in states]
    names = path[far][:, label]
    once = fit_reader(before[FITTED_AFTER][far], names)
    shuffled = names[torch.randperm(len(names), generator=torch.Generator().manual_seed(0))]
    guess = fit_reader(before[FITTED_AFTER][far], shuffled)(after[FITTED_AFTER][test_far])
    result = {
        "reader for the end": [],
        "own answer": [],
        "reader for the end, fitted on far cards": [],
        "how sure": [],
        "own answer looks at": [],
        "reader fitted once looks at": [],
        "shuffled labels": (guess == ahead[test_far][:, label]).float().mean().item(),
    }
    for old, new in zip(before, after, strict=True):
        reader = fit_reader(old.flatten(0, 1), fit.end.flatten())
        own = network.read(new)
        result["reader for the end"].append(by_group(reader(new) == test.end, test))
        result["own answer"].append(by_group(own.argmax(-1) == test.end, test))
        found = fit_reader(old[far], fit.end[far])(new[test_far]) == test.end[test_far]
        result["reader for the end, fitted on far cards"].append(found.float().mean().item())
        result["how sure"].append(own[test_far].softmax(-1).amax(-1).mean().item())
        result["own answer looks at"].append(look(own.argmax(-1), test, ahead, steps_ahead))
        result["reader fitted once looks at"].append(look(once(new), test, ahead, steps_ahead))
    return result


@torch.enable_grad()
def train_alarm(states: Tensor, will_move: Tensor, seed: int = 0) -> Callable[[Tensor], Tensor]:
    """A small network that scores how much a state looks like one whose answer will still move."""
    torch.manual_seed(seed)
    mean, scale = states.mean(0), states.std(0) + 1e-6
    alarm = nn.Sequential(nn.Linear(states.shape[1], 64), nn.GELU(), nn.Linear(64, 1))
    optimizer = torch.optim.AdamW(alarm.parameters(), lr=3e-3)
    weight = (~will_move).sum() / will_move.sum()
    for _ in range(600):
        pick = torch.randint(len(states), (1024,))
        scores = alarm((states[pick] - mean) / scale)[:, 0]
        target = will_move[pick].float()
        loss = F.binary_cross_entropy_with_logits(scores, target, pos_weight=weight)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return lambda new: alarm((new - mean) / scale)[..., 0].detach()


@torch.no_grad()
def alarms(loop: Network, allowed: float = 0.05) -> dict:
    """Can a state show that its answer will still move? The threshold comes from other maps."""
    parts = [deal(400, 4, LONG, torch.Generator().manual_seed(seed)) for seed in (50, 51, 52)]
    states = [think(loop.blocks[0], loop.start(cards), 3) for cards in parts]
    rows = {}
    for passes in (1, 2, 3):
        fit, choose, test = ((cards.steps > 2**passes).flatten() for cards in parts)
        score = train_alarm(states[0][passes].flatten(0, 1), fit)
        settled = score(states[1][passes].flatten(0, 1))[~choose]
        raised = score(states[2][passes].flatten(0, 1)) > settled.quantile(1 - allowed)
        now, before = (loop.read(states[2][p]).argmax(-1).flatten() for p in (passes, passes - 1))
        rows[passes] = {
            name: {
                "caught": flag[test].float().mean().item(),
                "false alarms": flag[~test].float().mean().item(),
            }
            for name, flag in (
                ("a trained alarm", raised),
                ("the answer just moved", now != before),
            )
        }
    return rows


def mean_of(rows: list):
    """Average the same nested numbers over several networks."""
    if isinstance(rows[0], dict):
        return {key: mean_of([row[key] for row in rows]) for key in rows[0]}
    if isinstance(rows[0], list):
        return [mean_of(list(values)) for values in zip(*rows, strict=True)]
    return sum(rows) / len(rows)


def experiment(
    fit_reader: Callable = fit_reader,
    steps_ahead: Callable = steps_ahead,
    seeds: Iterable[int] = range(5),
    label: int = LABEL,
) -> dict:
    """Read the states of the loop, and of a network with a block of its own for each pass.

    One reader is fitted only once, after pass 2, to name the card `label` steps ahead.
    """
    cards, seeds = deal(512, 4, LONG, torch.Generator().manual_seed(42)), list(seeds)
    loops, rivals, raised = [], [], []
    for seed in seeds:
        loop = trained_loop(seed)
        states = think(loop.blocks[0], loop.start(cards), max(PASSES))
        loops.append(inside(loop, states, cards, fit_reader, steps_ahead, label))
        raised.append(alarms(loop))
        rival = train(think, blocks=3, seed=seed)
        states = one_block_per_pass(rival.blocks)(None, rival.start(cards), 3)
        rivals.append(inside(rival, states, cards, fit_reader, steps_ahead, label))
    return {
        "seeds": seeds,
        "loop": mean_of(loops),
        "three blocks": mean_of(rivals),
        "alarms": mean_of(raised),
        "every seed, far cards": [
            [row["9 to 15"] for row in run["reader for the end"]] for run in loops
        ],
        "example": example(trained_loop(seeds[0]), cards),
    }


@torch.no_grad()
def example(loop: Network, cards: Cards) -> dict:
    """What one card names after each pass, beside its trail. It is 12 steps from its end."""
    one = cards.first(1)
    card = int((one.steps[0] == 12).nonzero()[0])
    states = think(loop.blocks[0], loop.start(one), max(PASSES))
    scores = [loop.read(state)[0, card].softmax(-1) for state in states]
    return {
        "trail": [NAMES[name] for name in walk(one, 12)[0, card].tolist()],
        "names": [NAMES[int(row.argmax())] for row in scores],
        "how sure": [row.max().item() for row in scores],
    }


def table(title: str, rows: dict[str, list[float]], columns: Iterable) -> list[str]:
    """Shares as percentages, under a title with one name per column."""
    lines = ["", f"{title:<50}" + "".join(f"{column:>5}" for column in columns)]
    for name, row in rows.items():
        lines.append(f"  {name:<48}" + "".join(f"{100 * share:>5.0f}" for share in row))
    return lines


def summary(result: dict) -> str:
    """One card, then what your reader finds, what the loop says, and what it names instead."""
    shown, loop = result["example"], result["loop"]
    named = [f"{n} ({core.percent(p)} sure)" for n, p in zip(shown["names"], shown["how sure"])]
    lines = [
        "One trail:",
        "  " + " > ".join(shown["trail"]),
        f"{shown['trail'][0]} names after pass 1, 2, 3, 4: " + ", ".join(named[1:]),
    ]
    for key, title in (("reader for the end", "Your reader"), ("own answer", "The loop itself")):
        rows = {
            name if name == "all cards" else f"{name} steps away": [row[name] for row in loop[key]]
            for name in loop[key][0]
        }
        lines += table(f"{title} finds the end (%), after pass", rows, PASSES)
    rows = {f"after pass {p}": row for p, row in enumerate(loop["own answer looks at"])}
    lines += table("Far cards: the loop names the card ... ahead (%)", rows, AHEAD)
    return "\n".join(lines)


def details(result: dict) -> str:
    """The controls, the reader that is fitted only once, and the alarms."""
    loop, rival = result["loop"], result["three blocks"]
    rows = {
        "reader for the end, fitted on far cards": loop["reader for the end, fitted on far cards"],
        "how sure the loop is of its answer": loop["how sure"],
    }
    lines = table("Far cards (%), after pass", rows, PASSES)
    for network, name in ((loop, "the loop"), (rival, "three blocks")):
        rows = {
            f"after pass {p}": row for p, row in enumerate(network["reader fitted once looks at"])
        }
        lines += table(f"Fitted once, {name}: names ... ahead (%)", rows, AHEAD)
    lines += ["", f"Shuffled labels: right for {core.percent(loop['shuffled labels'])}", ""]
    lines.append(f"{'Will the answer still move?':<50}{'caught':>8}{'false alarms':>14}")
    for passes, row in result["alarms"].items():
        for name, rates in row.items():
            shares = f"{100 * rates['caught']:>7.0f}%{100 * rates['false alarms']:>13.0f}%"
            lines.append(f"{f'  after pass {passes}, {name}':<50}{shares}")
    return "\n".join(lines[1:])


def draw(result: dict) -> Figure:
    """Left: all cards together. Right: the same reader, split by distance to the end."""
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True, layout="constrained")
    rows = result["loop"]["reader for the end"]
    left, right = axes
    left.plot(PASSES, [row["all cards"] for row in rows], "o-", color=core.INK, linewidth=2.4)
    left.set_title("All cards together", loc="left", fontsize=11, color=core.INK)
    shades = ["#9cc7f2", "#6aa9ea", "#257de0", "#1a5cab", "#0d3872"]
    for index, (name, color) in enumerate(zip(GROUPS, shades, strict=True)):
        shares = [row[name] for row in rows]
        right.plot(PASSES, shares, "o-", color=color, linewidth=2.2)
        # Beside the rising part of each line, a quarter of the way up
        x, y = (index - 1 + 0.25 / shares[index] + 0.07, 0.22) if index else (0, 1.03)
        label = f"{name} steps" + ("" if index else " from the end")
        right.text(x, y, label, color=color, fontsize=10)
    right.set_xlim(-0.2, 4.7)
    right.set_title("The same reader, by distance", loc="left", fontsize=11, color=core.INK)
    for axis in axes:
        core.style(axis)
        axis.set_xticks(PASSES, ["start", *PASSES[1:]])
        axis.set_xlabel("Passes", color=core.MUTED)
        axis.set_ylim(-0.03, 1.12)
        axis.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    return core.titled(figure, "How often can a reader find the end of the trail?")


# The checks


def check(function: Callable) -> None:
    name = function.__name__.removeprefix("broken_")
    {"steps_ahead": check_steps_ahead, "fit_reader": check_fit_reader}[name](function)


def check_steps_ahead(function: Callable) -> None:
    path = torch.tensor([[[5, 9, 2, 7], [9, 2, 7, 7], [2, 7, 7, 7]]])
    for said, expected, problem in (
        ([[2, 2, 2]], [[2, 1, 0]], "Count from the card itself, which is 0 steps ahead."),
        ([[5, 7, 7]], [[0, 2, 1]], "If a name comes up more than once, take the nearest."),
        ([[1, 5, 9]], [[-1, -1, -1]], "Return -1 for a name that isn't on the path."),
    ):
        answer = function(torch.tensor(said), path)
        assert answer.shape == (1, 3), "Return one number for every card."
        assert answer.tolist() == expected, problem


def check_fit_reader(function: Callable) -> None:
    generator = torch.Generator().manual_seed(0)
    code = torch.randn(len(NAMES), 32, generator=generator)
    labels = torch.randint(len(NAMES), (2000,), generator=generator)
    states = code[labels] + 0.3 * torch.randn(2000, 32, generator=generator)
    kept = states.clone()
    reader = function(states[:1500], labels[:1500])
    assert callable(reader), "Return a function that reads new states."
    said = reader(states[1500:])
    assert torch.equal(states, kept), "Your reader changed the states."
    assert said.shape == (500,), "The reader returns one name per state, not one score per name."
    right = (said == labels[1500:]).float().mean().item()
    assert right > 0.9, "Your reader misses names that are easy to read."
    shaped = reader(states[1500:].view(20, 25, 32))
    message = "The reader should also take states of the shape [map, card, width]."
    assert shaped.shape == (20, 25) and torch.equal(shaped.flatten(), said), message
    few = function(states[:40], labels[:40])(states[1500:])
    assert few.shape == (500,), "The reader should also work when some names have no example."
    weak, strong = (function(states[:1500], labels[:1500], x)(states[1500:]) for x in (0.01, 1e6))
    assert not torch.equal(weak, strong), "Use `strength` in the penalty."


BROKEN = '''
def the_same_four_maps_twice():
    """Fit a reader for the end on the far cards of four maps, and test it on the same cards."""
    cards = deal(4, 4, 16, torch.Generator().manual_seed(42))
    loop, far, shares = w41.trained_loop(0), cards.steps >= 9, []
    for state in w41.think(loop.blocks[0], loop.start(cards), 4):
        reader = fit_reader(state[far], cards.end[far])
        shares.append((reader(state[far]) == cards.end[far]).float().mean().item())
    return [round(share, 2) for share in shares]
'''
BROKEN_RUN = "the_same_four_maps_twice()"
QUICK = "seeds=[0]"


def the_mistake() -> dict:
    from . import w41

    names = dict(globals()) | {"w41": w41}
    exec(BROKEN, names)  # noqa: S102
    return {"the end is found after pass 0 to 4": names["the_same_four_maps_twice"]()}


def one_step_ahead() -> dict:
    """The changed input: the reader that is fitted once learns the card's own arrow."""
    cards, runs = deal(512, 4, LONG, torch.Generator().manual_seed(42)), []
    for seed in range(5):
        loop = trained_loop(seed)
        with torch.no_grad():
            states = think(loop.blocks[0], loop.start(cards), max(PASSES))
        found = inside(loop, states, cards, fit_reader, steps_ahead, label=1)
        runs.append([row[1] for row in found["reader fitted once looks at"]])
    return {"names the next card after pass 0 to 4": mean_of(runs)}


if __name__ == "__main__":
    also = {"break it": the_mistake, "try it": one_step_ahead}
    core.command("W42", experiment, summary, details, draw, also=also)
