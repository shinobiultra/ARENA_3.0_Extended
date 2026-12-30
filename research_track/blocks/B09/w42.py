"""W42: does the loop know the answer before it says so?

W41's loop needs four passes for a card that is far from its end. We fit a reader on its state
after every pass and ask whether the end is already in there, and what is in there instead. Then
we fit one reader after pass 2 and use the same one after every other pass.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor, nn

from . import core
from .loops import NAMES, Cards, Network, deal, one_block_per_pass, places, walk
from .w41 import LONG, LOOP, UNTIED, think, trained

PASSES = range(5)  # 0 is the start, before any pass
GROUPS = {"0 or 1": (0, 1), "2": (2, 2), "3 or 4": (3, 4), "5 to 8": (5, 8), "9 to 15": (9, 15)}
FAR = 9  # a far card is at least nine steps from its end
LABEL = 4  # what the single reader learns: the card 4 steps ahead
SHUFFLED = "the loop, shuffled labels"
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


def one_reader(
    before: list[Tensor], labels: Tensor, after: list[Tensor], path: Tensor
) -> list[Tensor]:
    """Fit a single reader after pass 2, and use it after every pass on cards it has never seen.

    `before` and `after` hold the states of two groups of cards, one tensor [card, width] for each
    pass, beginning with the start (pass 0). `labels` are the names that the reader should learn
    for the first group. `path` is [card, step], the names 0, 1, 2, ... steps ahead of each card
    of the second group.

    Return one tensor [card] for each pass. Give the first step where the reader's answer occurs,
    or -1 if it isn't on the path. `steps_ahead(names, path)` works that out for you.
    """
    reader = fit_reader(before[2], labels)
    return [steps_ahead(reader(state), path) for state in after]


def steps_ahead(said: Tensor, path: Tensor) -> Tensor:
    """How many steps ahead lies the card with this name? -1 if it isn't on the path.

    `said` is [..., card] and `path` is [..., card, step]. If a name comes up more than once, we
    take the nearest.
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


def look(ahead: Tensor, to_the_end: Tensor) -> list[float]:
    """Which card gets named: the share for the card 0 to 8 steps ahead, then for the end."""
    at_end = ahead == to_the_end
    shares = [((ahead == k) & ~at_end).float().mean().item() for k in range(FAR)]
    return [*shares, at_end.float().mean().item()]


@torch.no_grad()
def inside(network: Network, states: list[Tensor], cards: Cards, fit_reader: Callable) -> dict:
    """Fit readers on the first half of the maps, and test them on the second half."""
    fit, test = halves(cards)
    first, second = cuts(len(fit.name))
    path, far, test_far = walk(test, LONG), fit.steps >= FAR, test.steps >= FAR
    result = {
        "reader for the end": [],
        "own answer": [],
        "reader for the end, fitted on far cards": [],
        "how sure": [],
        "own answer looks at": [],
    }
    for old, new in [(state[first], state[second]) for state in states]:
        reader = fit_reader(old.flatten(0, 1), fit.end.flatten())
        own = network.read(new)
        result["reader for the end"].append(by_group(reader(new) == test.end, test))
        result["own answer"].append(by_group(own.argmax(-1) == test.end, test))
        found = fit_reader(old[far], fit.end[far])(new[test_far]) == test.end[test_far]
        result["reader for the end, fitted on far cards"].append(found.float().mean().item())
        result["how sure"].append(own[test_far].softmax(-1).amax(-1).mean().item())
        ahead = steps_ahead(own.argmax(-1), path)[test_far]
        result["own answer looks at"].append(look(ahead, test.steps[test_far]))
    return result


@torch.no_grad()
def one_reader_study(
    one_reader: Callable = one_reader, seeds: Iterable[int] = range(5), label: int = LABEL
) -> dict:
    """One reader, fitted after pass 2 to name the card `label` steps ahead, used after each pass.

    We do it with the loop and with the network that has a block of its own for each pass.
    """
    cards = deal(512, 4, LONG, torch.Generator().manual_seed(42))
    path, far = walk(cards, LONG), cards.steps >= FAR
    fitting, new = far.clone(), far.clone()
    fitting[256:], new[:256] = False, False
    names, rows = path[fitting][:, label], {}
    mixed = names[torch.randperm(len(names), generator=torch.Generator().manual_seed(0))]
    for title, labels in ((LOOP, names), (UNTIED, names), (SHUFFLED, mixed)):
        rows[title] = []
        for seed in seeds:
            states = states_of(LOOP if title == SHUFFLED else title, seed, cards)
            before, after = ([state[part] for state in states] for part in (fitting, new))
            ahead = one_reader(before, labels, after, path[new])
            rows[title].append([look(one, cards.steps[new]) for one in ahead])
    return {"label": label} | {title: mean_of(runs) for title, runs in rows.items()}


def states_of(name: str, seed: int, cards: Cards) -> list[Tensor]:
    """The states of one network at the start and after every pass."""
    network = trained(name, seed)
    if name == LOOP:
        return think(network.blocks[0], network.start(cards), max(PASSES))
    return one_block_per_pass(network.blocks)(None, network.start(cards), 3)


def one_reader_text(result: dict) -> str:
    """Which cards the same reader names after every pass."""
    lines = []
    for title in (LOOP, UNTIED, SHUFFLED):
        rows = {f"after pass {p}": row for p, row in enumerate(result[title])}
        head = f"{title}: the reader names the card ... ahead (%)"
        lines += table(head[0].upper() + head[1:], rows, AHEAD)
    return "\n".join(lines[1:])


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
    """Can a state show that its answer will still change, in any later pass up to the fourth?

    We train an alarm on some maps, choose its threshold on others, and test it on a third set.
    """
    parts = [deal(400, 4, LONG, torch.Generator().manual_seed(seed)) for seed in (50, 51, 52)]
    states = [think(loop.blocks[0], loop.start(cards), 4) for cards in parts]
    said = [torch.stack([loop.read(x).argmax(-1).flatten() for x in part]) for part in states]
    rows = {}
    for passes in (1, 2, 3):
        fit, choose, test = ((x[passes + 1 :] != x[passes]).any(0) for x in said)
        score = train_alarm(states[0][passes].flatten(0, 1), fit)
        settled = score(states[1][passes].flatten(0, 1))[~choose]
        flags = {
            "a trained alarm": score(states[2][passes].flatten(0, 1))
            > settled.quantile(1 - allowed),
            "the answer just changed": said[2][passes] != said[2][passes - 1],
            "a rule that knows the distance": (parts[2].steps > 2**passes).flatten(),
        }
        rows[passes] = {
            name: {
                "caught": flag[test].float().mean().item(),
                "false alarms": flag[~test].float().mean().item(),
            }
            for name, flag in flags.items()
        }
    return rows


@torch.no_grad()
def move_the_end(seeds: Iterable[int] = range(5)) -> dict:
    """Exchange the last six cards of two trails. Does the state of the first card notice?

    The first nine steps reach the same cards, but the next arrow changes. We compare the shift
    of the first card's state with the distance between two first cards.
    """
    cards = deal(256, 4, LONG, torch.Generator().manual_seed(43))
    maps, place, path = torch.arange(256), places(cards), walk(cards, 9)
    one, two = (cards.steps == LONG - 1).nonzero()[:, 1].view(256, 4)[:, :2].T
    ninth, other = (place[maps, path[maps, card, 9]] for card in (one, two))
    arrows = cards.points_to.clone()
    arrows[maps, ninth] = cards.points_to[maps, other]
    arrows[maps, other] = cards.points_to[maps, ninth]
    moved, rows = replace(cards, points_to=arrows), []
    for seed in seeds:
        loop = trained(LOOP, seed)
        before, after = (think(loop.blocks[0], loop.start(x), 4) for x in (cards, moved))
        rows.append(
            [
                ((old - new)[maps, one].norm(dim=-1).mean() / usual.norm(dim=-1).mean()).item()
                for old, new in zip(before, after, strict=True)
                for usual in [old[maps, one] - old[maps, two]]
            ]
        )
    return {"how far the state moves after pass 0 to 4": rows}


def mean_of(rows: list):
    """Average the same nested numbers over several networks."""
    if isinstance(rows[0], dict):
        return {key: mean_of([row[key] for row in rows]) for key in rows[0]}
    if isinstance(rows[0], list):
        return [mean_of(list(values)) for values in zip(*rows, strict=True)]
    return sum(rows) / len(rows)


def experiment(fit_reader: Callable = fit_reader, seeds: Iterable[int] = range(5)) -> dict:
    """After every pass of the loop, fit a reader for the end of the trail."""
    cards, seeds = deal(512, 4, LONG, torch.Generator().manual_seed(42)), list(seeds)
    loops, raised = [], []
    for seed in seeds:
        states = states_of(LOOP, seed, cards)
        loops.append(inside(trained(LOOP, seed), states, cards, fit_reader))
        raised.append(alarms(trained(LOOP, seed)))
    return {
        "seeds": seeds,
        "loop": mean_of(loops),
        "alarms": mean_of(raised),
        "every seed, far cards": [
            [row["9 to 15"] for row in run["reader for the end"]] for run in loops
        ],
        "example": example(trained(LOOP, seeds[0]), states_of(LOOP, seeds[0], cards), cards),
    }


@torch.no_grad()
def example(loop: Network, states: list[Tensor], cards: Cards) -> dict:
    """One long trail, and how many steps ahead each of its cards points after each pass."""
    row = 0
    first = int((cards.steps[row] == LONG - 1).nonzero()[0])
    trail = walk(cards, LONG - 1)[row, first]
    order = places(cards)[row][trail]
    scores = [loop.read(state[row, order]) for state in states]
    said = [cards.points_to[row, order], *(score.argmax(-1) for score in scores[1:])]
    position = {name: index for index, name in enumerate(trail.tolist())}
    return {
        "trail": [NAMES[name] for name in trail.tolist()],
        "points to": [[position.get(name, -1) for name in names.tolist()] for names in said],
        "how sure the first card is": [score[0].softmax(-1).max().item() for score in scores],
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
    trail, sure = shown["trail"], shown["how sure the first card is"]
    named = [trail[row[0]] if row[0] >= 0 else "another trail" for row in shown["points to"]]
    named = [f"{name} ({core.percent(p)} sure)" for name, p in zip(named, sure, strict=True)]
    lines = [
        "One trail:",
        "  " + " > ".join(trail),
        f"{trail[0]} names after pass 1, 2, 3, 4: " + ", ".join(named[1:]),
    ]
    for key, title in (("reader for the end", "Your reader"), ("own answer", "The loop itself")):
        rows = {
            name if name == "all cards" else f"{name} steps away": [row[name] for row in loop[key]]
            for name in loop[key][0]
        }
        lines += table(f"{title} finds the end (%), after pass", rows, PASSES)
    return "\n".join(lines)


def details(result: dict) -> str:
    """What far cards name, a reader fitted on them alone, how sure the loop is, and the alarms."""
    loop = result["loop"]
    looks = {f"after pass {p}": row for p, row in enumerate(loop["own answer looks at"])}
    rows = {
        "reader for the end, fitted on far cards": loop["reader for the end, fitted on far cards"],
        "how sure the loop is of its answer": loop["how sure"],
    }
    lines = table("Far cards: the loop names the card ... ahead (%)", looks, AHEAD)
    lines += [*table("Far cards (%), after pass", rows, PASSES), ""]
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


def draw_arrows(result: dict) -> Figure:
    """Where the cards of one trail point: at the start, and after each pass."""
    trail, arrows = result["example"]["trail"], result["example"]["points to"]
    figure, axes = plt.subplots(5, 1, figsize=(10, 5.2), sharex=True, layout="constrained")
    turn = torch.linspace(0, torch.pi, 40)
    for passes, (axis, row) in enumerate(zip(axes, arrows, strict=True)):
        for card, target in reversed(list(enumerate(row))):
            if target <= card:
                continue
            color, strong = (core.BLUE, True) if card == 0 else ("#b9c6d3", False)
            middle, half = (card + target) / 2, (target - card) / 2
            axis.plot(
                middle - half * torch.cos(turn),
                torch.sin(turn) * half**0.6,
                color=color,
                linewidth=2.4 if strong else 1,
            )
            axis.plot([target], [0], marker="v", color=color, markersize=7 if strong else 4)
        axis.plot(range(LONG), [0] * LONG, "o", color=core.INK, markersize=4)
        axis.set_ylim(-0.4, 3.6 if passes == 4 else 1.2 + 0.6 * passes)
        axis.axis("off")
        label = "start" if passes == 0 else f"pass {passes}"
        axis.text(-0.6, 0.6, label, ha="right", color=core.INK, fontsize=11)
    for card, name in enumerate(trail):
        axes[-1].text(card, -1.1, name, ha="center", va="top", color=core.MUTED, fontsize=9.5)
    axes[0].set_xlim(-2, LONG)
    return core.titled(figure, "Each card copies the arrow of the card it points to")


SECOND = core.Study("one reader", one_reader_study, one_reader_text)


# The checks


def check(function: Callable) -> None:
    name = function.__name__.removeprefix("broken_")
    {"one_reader": check_one_reader, "fit_reader": check_fit_reader}[name](function)
    print(f"All tests for `{name}` passed!")


def check_one_reader(function: Callable) -> None:
    """States that show one name each. After pass 2 it's the label, and before that another one."""
    generator = torch.Generator().manual_seed(1)
    code = torch.randn(len(NAMES), 80, generator=generator)
    labels = torch.randint(len(NAMES), (1000,), generator=generator)
    before = [code[labels if k == 2 else (labels + 1) % len(NAMES)] for k in range(4)]
    path = torch.stack([torch.randperm(len(NAMES), generator=generator)[:10] for _ in range(200)])
    # Half of the new cards show a card that lies one step further ahead
    shown = torch.tensor([0, 2, 4, 8])[:, None] + torch.arange(200) % 2
    after = [code[path[torch.arange(200), row]] for row in shown]
    kept = [state.clone() for state in after]
    ahead = function(before, labels, after, path)
    assert all(map(torch.equal, after, kept)), "Your function changed the states."
    assert len(ahead) == 4, "Return one tensor for every pass, beginning with the start."
    assert all(row.shape == (200,) for row in ahead), "Return one number for every new card."
    assert max(int(row.max()) for row in ahead) < 10, (
        "Return how many steps ahead the card lies, not its name. `steps_ahead` works that out."
    )
    assert all(len(row.unique()) > 1 for row in ahead), (
        "Every card gets its own number. The reader can look further ahead on one than on another."
    )
    right = [(row == steps).float().mean().item() for row, steps in zip(ahead, shown, strict=True)]
    assert right[2] > 0.95, "Fit the reader on `before[2]`, the states after pass 2."
    message = "Fit the reader once, after pass 2, and leave it as it is for the other passes."
    assert min(right) > 0.95, message

    identity = torch.eye(4)
    short = torch.tensor([[0, 1, 3], [3, 1, 1]])
    steps = function([identity] * 5, torch.arange(4), [identity[[2, 1]]] * 5, short)
    assert len(steps) == 5, "Include the start and every pass, even a fourth pass."
    assert all(row[0] == -1 for row in steps), "Return -1 when the name is missing from the path."
    assert all(row[1] == 1 for row in steps), "Take the first step that reaches a repeated name."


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
    noisy = states + 2 * torch.randn(states.shape, generator=generator)
    noisy = noisy * torch.logspace(0, -2, 32)  # the penalty matters most where a state is small
    once, often = (
        function(noisy[:300].repeat(times, 1), labels[:300].repeat(times), 10)(noisy[300:])
        for times in (1, 10)
    )
    message = "The penalty should grow with the number of cards."
    same = (once == often).float().mean() > 0.99
    assert same, f"{message} Then the same cards ten times over give the same reader."

    # With a penalty of 0.02 the two nonzero weights are 1/1.02 and 0.05/0.0225.
    tiny = torch.tensor([[1.0, 0.0], [0.0, 0.05]])
    names = function(tiny, torch.arange(2))(torch.tensor([[1.0, 0.4], [1.0, 0.55]]))
    assert names.tolist() == [0, 1], (
        "Add `strength * len(states)` to the diagonal of X.T @ X. Leave other entries alone."
    )


BROKEN = '''
def the_same_four_maps_twice():
    """Fit a reader for the end on the far cards of four maps, and test it on the same cards."""
    cards = deal(4, 4, 16, torch.Generator().manual_seed(42))
    loop, far, shares = w41.trained(), cards.steps >= 9, []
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
    """The changed input: the same reader learns the card's own arrow."""
    rows = one_reader_study(label=1)[LOOP]
    return {"names the next card after pass 0 to 4": [row[1] for row in rows]}


if __name__ == "__main__":
    also = {"move the end": move_the_end, "break it": the_mistake, "try it": one_step_ahead}
    more = {"W42_arrows": draw_arrows}
    core.command("W42", experiment, summary, details, draw, SECOND, also, more)
