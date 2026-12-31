"""W43: when the first suspect is cleared, does the network remember who came second?

Two stories give the same leader the same probability by Bayes' rule. The network comes close.
We swap what it holds between them, one place at a time, and see whose runner-up it names once
the first suspect is cleared.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from functools import cache

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import core
from .suspects import (
    FIRST,
    MIDDLE,
    NOTHING,
    PAGE,
    SECOND,
    SUSPECTS,
    WORDS,
    Reader,
    bayes,
    close_cases,
    page_number,
    sight,
    train_reader,
)
from .suspects import draw as draw_stories
from .w42 import fit_reader

VOTES = (3, 2, 1)  # witnesses for the leader, the runner-up and the third suspect
PLACES = {"nothing": [], "the note": MIDDLE, "the page": PAGE, "both": PAGE + MIDDLE}
# How often the witnesses vanished after the first answer, in training
VANISHED = (0, 0.01, 0.03, 0.1, 0.3, 0.5)
SHADES = dict(  # the more often, the darker
    zip(VANISHED, ("#a9cff6", "#74aeed", "#3f8be0", "#1f66b8", "#12447f", "#0a2345"), strict=True)
)


def make_twin(story: Tensor, leader: Tensor) -> Tensor:
    """Exchange the two suspects who aren't leading, wherever a witness names one of them.

    `story` is [story, position]. There, 0, 1 and 2 mean "saw Anna", "saw Ben" and "saw Clara",
    and higher numbers mean other things. `leader` is [story] and holds 0, 1 or 2. Return a new
    story of token IDs (torch.int32 or torch.int64) in which everything else is as it was.
    """
    rival = (story < 3) & (story != leader[:, None])
    return torch.where(rival, 3 - leader[:, None] - story, story)


def swap(own: Sequence[Tensor], twin: Sequence[Tensor], positions: Sequence[int]) -> list[Tensor]:
    """What the network would hold if it had read the twin story at these positions.

    `own` and `twin` have one tensor [story, position, width] per block. Return the same for the
    mixture, and leave both inputs as they are.
    """
    mixture = []
    for mine, theirs in zip(own, twin, strict=True):
        layer = mine.clone()
        layer[:, positions] = theirs[:, positions]
        mixture.append(layer)
    return mixture


def other_order(story: Tensor, seed: int = 0) -> Tensor:
    """The same eight witnesses in another order: same leader, same runner-up, same chances."""
    order = torch.rand(len(story), len(PAGE), generator=torch.Generator().manual_seed(seed))
    shuffled = story.clone()
    shuffled[:, PAGE] = story[:, PAGE].gather(1, order.argsort(1))
    return shuffled


def one_witness_fewer(story: Tensor, suspect: Tensor) -> Tensor:
    """The same story, but the first witness who saw this suspect has seen nothing."""
    changed, first = story.clone(), (story[:, PAGE] == suspect[:, None]).int().argmax(1)
    changed[torch.arange(len(story)), PAGE[0] + first] = NOTHING
    return changed


@cache
def test_stories() -> dict[str, Tensor]:
    """A thousand different stories, with who leads, who comes second and who comes third."""
    cases = close_cases(1200, VOTES, torch.Generator().manual_seed(43))
    seen, chosen = set(), []
    for row, page in enumerate(page_number(cases["story"]).tolist()):
        if page not in seen:
            seen.add(page)
            chosen.append(row)
    return {name: values[chosen[:1000]] for name, values in cases.items()}


@cache
def random_stories() -> tuple[Tensor, Tensor]:
    return draw_stories(2000, torch.Generator().manual_seed(5))


@cache
def example_story() -> dict[str, Tensor]:
    return close_cases(1, VOTES, torch.Generator().manual_seed(8))


@cache
def keep_out() -> Tensor:
    """Pages excluded from network training for the main swaps, example and random stories.

    We reserve originals, twins and reordered pages. The extra one-witness-fewer comparison
    uses donors that can overlap training.
    """
    pages = [random_stories()[0]]
    for cases in (test_stories(), example_story()):
        story = cases["story"]
        pages += [story, make_twin(story, cases["leader"]), other_order(story)]
    return page_number(torch.cat(pages)).unique()


def eligible_for_training(story: Tensor) -> Tensor:
    """One flag per story. True means its page could pass the filter, even with another alibi."""
    return ~torch.isin(page_number(story), keep_out())


@torch.no_grad()
def list_in_the_note(network: Reader) -> float:
    """How often W42's reader finds the runner-up in the note, on stories it wasn't fitted on.

    Later positions can only look at a block's input. So we read the note just before the last
    block, with one reader for each leader. This fit excludes the original test pages only.
    """
    cases, other = test_stories(), close_cases(6000, VOTES, torch.Generator().manual_seed(44))
    new = ~torch.isin(page_number(other["story"]), page_number(cases["story"]))
    other, found = {name: values[new] for name, values in other.items()}, []
    for leader in range(len(SUSPECTS)):
        notes = [
            network.run(part["story"][part["leader"] == leader], sight(True))[1][-1][:, MIDDLE]
            for part in (other, cases)
        ]
        names = [part["second"][part["leader"] == leader] for part in (other, cases)]
        reader = fit_reader(notes[0].flatten(1), names[0])
        found.append(reader(notes[1].flatten(1)) == names[1])
    return torch.cat(found).float().mean().item()


@torch.no_grad()
def study(network: Reader, make_twin: Callable, swap: Callable) -> dict:
    """Test a network with the witnesses in sight: swap one place at a time, then hide it."""
    allowed, cases = sight(page_stays=True), test_stories()
    story, leader, second, third = (cases[k] for k in ("story", "leader", "second", "third"))
    others = (
        make_twin(story, leader),
        other_order(story),
        one_witness_fewer(story, second),
    )
    (scores, own), (twin_scores, twin), (_, partner), (_, fewer) = (
        network.run(x, allowed) for x in (story, *others)
    )

    def names(scores: Tensor, suspect: Tensor) -> float:
        return (scores[:, SECOND].argmax(-1) == suspect).float().mean().item()

    def gap(scores: Tensor) -> Tensor:
        """Log odds of the original runner-up against the twin's after the alibi."""
        last = scores[:, SECOND]
        return (last.gather(1, second[:, None]) - last.gather(1, third[:, None]))[:, 0]

    def listed(scores: Tensor) -> Tensor:
        return scores[:, FIRST].softmax(-1)

    def without(places: Sequence[int]) -> float:
        blind = allowed.clone()
        blind[max(places) + 1 if places == MIDDLE else FIRST + 1 :, places] = False
        return names(network.run(story, blind)[0], second)

    def given(donor: list[Tensor], place: str) -> Tensor:
        """The scores, once this place holds what the donor held there."""
        mixture = swap(own, donor, PLACES[place])
        return network.run(story, allowed, mixture, PAGE + MIDDLE)[0]

    def moved(donor: list[Tensor], place: str) -> Tensor:
        """The fall in those log odds for each story. A rise counts as a negative fall."""
        return gap(scores) - gap(given(donor, place))

    def after_swap(donor: list[Tensor], place: str) -> dict[str, float]:
        """The second answer after a swap."""
        new, shift = given(donor, place), moved(donor, place)
        chance = new[:, SECOND].softmax(-1).gather(1, second[:, None])
        return {
            "names the twin's": names(new, third),
            "names its own": names(new, second),
            "chance of its own": chance.mean().item(),
            "moved toward the twin": (shift > 0).float().mean().item(),
            "share of the vote": (shift / moved(twin, "both")).mean().item(),
        }

    single = sum(moved(twin, place) for place in ("the note", "the page")) / moved(twin, "both")
    silent = {
        place: moved(fewer, place).mean().item() for place in ("the note", "the page", "both")
    }

    return {
        "batches without witnesses": float(network.vanished),
        "probability of the leader": [
            listed(x).gather(1, leader[:, None]).mean().item() for x in (scores, twin_scores)
        ],
        "runner-up is second on its list": (listed(scores).argsort(1)[:, 1] == second)
        .float()
        .mean()
        .item(),
        "a reader finds the runner-up in its note": list_in_the_note(network),
        "from the twin": {place: after_swap(twin, place) for place in PLACES},
        "from the same witnesses in another order": {
            place: after_swap(partner, place) for place in PLACES
        },
        "one witness fewer": {place: shift / silent["both"] for place, shift in silent.items()},
        "single stories": {
            "off by more than 5 points": ((single - 1).abs() > 0.05).float().mean().item(),
            "largest miss": (single - 1).abs().max().item(),
        },
        "right without": {"the page": without(PAGE), "the note": without(MIDDLE)},
    }


@cache
def trained_reader(vanished: float, seed: int = 0) -> Reader:
    return train_reader(1 - vanished, seed=seed, keep_out=keep_out())


def untrained(seed: int) -> Reader:
    torch.manual_seed(seed)
    return Reader().requires_grad_(False)


def mean_of(rows: list):
    """Average the same nested numbers over several networks."""
    if isinstance(rows[0], dict):
        return {key: mean_of([row[key] for row in rows]) for key in rows[0]}
    return torch.tensor(rows, dtype=torch.float64).mean(0).tolist()


def experiment(
    make_twin: Callable = make_twin,
    swap: Callable = swap,
    seeds: Iterable[int] = range(5),
    vanished: Iterable[float] = VANISHED,
) -> dict:
    """The same swaps, on the same stories, in networks that were trained differently."""
    seeds, vanished = list(seeds), list(vanished)
    runs = {
        share: [study(trained_reader(share, seed), make_twin, swap) for seed in seeds]
        for share in vanished
    }
    return {
        "seeds": seeds,
        "networks": {share: mean_of(rows) for share, rows in runs.items()},
        "each seed": {
            share: {
                "batches without witnesses": [row["batches without witnesses"] for row in rows],
                "names the twin's, given its note": [
                    row["from the twin"]["the note"]["names the twin's"] for row in rows
                ],
                "the note's share of the vote": [
                    row["from the twin"]["the note"]["share of the vote"] for row in rows
                ],
                "the page's share of the vote": [
                    row["from the twin"]["the page"]["share of the vote"] for row in rows
                ],
                "right without the page": [row["right without"]["the page"] for row in rows],
                "right without the note": [row["right without"]["the note"] for row in rows],
                "one witness fewer: the note and the page together": [
                    row["one witness fewer"]["the note"] + row["one witness fewer"]["the page"]
                    for row in rows
                ],
                "largest miss in a single story": [
                    row["single stories"]["largest miss"] for row in rows
                ],
            }
            for share, rows in runs.items()
        },
        "a reader finds the runner-up in the note of an untrained network": [
            list_in_the_note(untrained(seed)) for seed in seeds
        ],
        "right on random stories": on_random_stories(vanished, seeds),
        "example": example(trained_reader(vanished[0], seeds[0]), make_twin),
    }


@torch.no_grad()
def on_random_stories(vanished: list[float], seeds: list[int]) -> dict:
    """How often each answer names the culprit, beside the Bayes classifier on this sample."""
    story, guilty = random_stories()

    def right(first: Tensor, second: Tensor) -> list[float]:
        return [(x.argmax(-1) == guilty).float().mean().item() for x in (first, second)]

    # Keep the saved field name. A sample score can exceed the Bayes classifier's sample score.
    rows = {"best possible": right(*bayes(story))}
    for share in vanished:
        scores = [trained_reader(share, seed).run(story, sight(True))[0] for seed in seeds]
        rows[share] = mean_of([right(x[:, FIRST], x[:, SECOND]) for x in scores])
    return rows


@torch.no_grad()
def example(network: Reader, make_twin: Callable) -> dict:
    """One story, its twin, and the two answers to each."""
    cases = example_story()
    twin = make_twin(cases["story"], cases["leader"])
    rows = {}
    for name, story in (("story", cases["story"]), ("twin", twin)):
        scores = network.run(story, sight(True))[0][0].softmax(-1)
        rows[name] = {
            "words": [WORDS[token] for token in story[0].tolist()[1:]],
            "first answer": dict(zip(SUSPECTS, scores[FIRST].tolist(), strict=True)),
            "second answer": dict(zip(SUSPECTS, scores[SECOND].tolist(), strict=True)),
        }
    return rows


def table(result: dict, rows: list[tuple[str, Callable[[dict], float]]]) -> list[str]:
    """One column per kind of training, one row per question to the network."""
    networks = result["networks"]
    lines = [
        "Trained with the witnesses vanishing in this share of the batches, tested with them there",
        f"{'':<51}" + "".join(f"{core.percent(float(share)):>8}" for share in networks),
    ]
    for name, value in rows:
        cells = "".join(f"{value(network):>8.2%}" for network in networks.values())
        lines.append(f"{name:<51}{cells}")
    return lines


def after(donor: str, place: str, what: str) -> Callable[[dict], float]:
    """One number about the second answer, after a swap."""
    return lambda network: network[f"from {donor}"][place][what]


def fewer(place: str) -> Callable[[dict], float]:
    """Mean log-odds change with one witness silent here, divided by that for both places."""
    return lambda network: network["one witness fewer"][place]


def missing(network: dict) -> float:
    return network["single stories"]["off by more than 5 points"]


def summary(result: dict) -> str:
    """One story and its twin, then each network's second answer after a swap."""
    lines = []
    for name, row in result["example"].items():
        chances = [
            ", ".join(f"{who} {p:.2%}" for who, p in row[answer].items())
            for answer in ("first answer", "second answer")
        ]
        lines += [f"The {name}:", "  " + " · ".join(row["words"][:8]), f"  who? {chances[0]}"]
        lines += [f"  ... · {row['words'][11]} · who? {chances[1]}", ""]
    rows = [
        ("names its own runner-up", after("the twin", "nothing", "names its own")),
        ("  with a probability of", after("the twin", "nothing", "chance of its own")),
    ]
    for place in ("the note", "the page"):
        rows += [
            (
                f"given the twin's {place[4:]}, names the twin's",
                after("the twin", place, "names the twin's"),
            ),
            ("  its own runner-up is left with", after("the twin", place, "chance of its own")),
            (
                "  mean share of the joint log-odds change",
                after("the twin", place, "share of the vote"),
            ),
            (
                "  stories where its own runner-up loses odds",
                after("the twin", place, "moved toward the twin"),
            ),
        ]
    return "\n".join(lines + table(result, rows))


def details(result: dict) -> str:
    """The list, the control swaps, and what is left when one of the two places is hidden."""
    same = "the same witnesses in another order"
    rows = [
        ("the runner-up is second on its list", lambda x: x["runner-up is second on its list"]),
        (
            "a reader finds the runner-up in its note",
            lambda x: x["a reader finds the runner-up in its note"],
        ),
        (
            "given both from the twin, names the twin's",
            after("the twin", "both", "names the twin's"),
        ),
        ("the note of a reordered story: keeps its own", after(same, "the note", "names its own")),
        (
            "  stories where its own runner-up loses odds",
            after(same, "the note", "moved toward the twin"),
        ),
        ("the page of a reordered story: keeps its own", after(same, "the page", "names its own")),
        ("names its own runner-up without the page", lambda x: x["right without"]["the page"]),
        ("names its own runner-up without the note", lambda x: x["right without"]["the note"]),
        ("twin shares miss 100% by over 5 points", missing),
        ("in-sample, one witness fewer in note vs both", fewer("the note")),
        ("in-sample, one witness fewer in page vs both", fewer("the page")),
    ]
    lines = table(result, rows)
    untrained = result["a reader finds the runner-up in the note of an untrained network"]
    lines += [
        "",
        "The in-sample check uses donors that overlap training. It divides mean log-odds",
        "changes. For twins we divide within each story first, then average the shares.",
        "",
        "The reader finds the runner-up in the note of an untrained network, too: "
        + ", ".join(core.percent(found) for found in untrained),
        "",
        "Each network: batches without witnesses, the vote, and what the twin's note changes",
    ]
    for row in result["each seed"].values():
        columns = (
            row["batches without witnesses"],
            row["the note's share of the vote"],
            row["the page's share of the vote"],
            row["names the twin's, given its note"],
        )
        for batches, note, page, named in zip(*columns, strict=True):
            lines.append(
                f"  {batches:>4.0f} batches: note {note:>7.2%}, page {page:>7.2%},"
                f" changes {named:>7.2%} of the answers"
            )
    lines += ["", "Right on random stories                  First  Second"]
    for share, (first, second) in result["right on random stories"].items():
        name = (
            "Bayes classifier on this sample"
            if share == "best possible"
            else f"trained with {core.percent(float(share))}"
        )
        lines.append(f"  {name:<37}{first:>7.2%}{second:>8.2%}")
    lines.append("The Bayes rule maximises expected accuracy. A sample can favour another rule.")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """One dot per network: the note's share of the vote, and how many answers its twin flips."""
    figure, axis = plt.subplots(figsize=(8.2, 4.4), layout="constrained")
    dots = {"answers": "names the twin's, given its note", "share": "the note's share of the vote"}
    rows = result["each seed"]
    if few := len(rows) < len(SHADES):  # a short run: your networks among the ones that we trained
        for index, row in enumerate(core.saved("W43")["each seed"].values()):
            axis.plot(
                row[dots["share"]],
                row[dots["answers"]],
                "o",
                color=core.GRID,
                markersize=7,
                label=None if index else "the 30 networks that we saved",
            )
    axis.axvline(0.5, color=core.MUTED, linewidth=1.2, linestyle="--")
    axis.text(0.49, 1.055, "half of the vote", color=core.MUTED, fontsize=10, ha="right")
    for dose, row in rows.items():
        axis.plot(
            row[dots["share"]],
            row[dots["answers"]],
            "o",
            color=SHADES[float(dose)],
            markersize=12 if few else 9,
            markeredgecolor="white",
            markeredgewidth=0.8,
            label=f"{1000 * float(dose):.0f}",
        )
    core.style(axis)
    axis.set_xlim(-0.03, 1.03)
    axis.set_ylim(-0.05, 1.12)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    axis.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    axis.set_xlabel("The note's share of the vote", color=core.MUTED)
    axis.set_ylabel("Answers that the twin's note changes", color=core.MUTED)
    legend = axis.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0, 0.92),
        title="Training batches (of 1,000)\nin which the witnesses vanished",
        fontsize=10,
        labelcolor=core.MUTED,
        handletextpad=0.1,
        alignment="left",
    )
    legend.get_title().set(fontsize=10, color=core.MUTED)
    return core.titled(figure, "When does the twin's note change the answer?")


# The checks


def check(function: Callable) -> None:
    name = function.__name__.removeprefix("broken_")
    {"make_twin": check_make_twin, "swap": check_swap}[name](function)
    print(f"All tests for `{name}` passed!")


def check_make_twin(function: Callable) -> None:
    story = torch.tensor(
        [
            [8, 0, 1, 1, 0, 2, 6, 0, 7, 3],
            [8, 2, 2, 1, 0, 0, 2, 6, 7, 5],
            [8, 0, 1, 0, 6, 2, 0, 6, 7, 4],
        ]
    )
    kept, leader = story.clone(), torch.tensor([0, 2, 1])
    twin = function(story, leader)
    assert torch.equal(story, kept), "Your twin changed the story itself. Return a new one."
    assert isinstance(twin, Tensor) and twin.dtype in (torch.int32, torch.int64), (
        "The embedding needs token IDs in a torch.int32 or torch.int64 tensor."
    )
    assert twin.shape == story.shape, "A twin has as many positions as its story."
    other = story >= 3
    assert torch.equal(twin[other], story[other]), "Only change what the witnesses saw."
    led = story == leader[:, None]
    assert torch.equal(twin[led], story[led]), "The witnesses who saw the leader stay as they are."
    expected = torch.tensor([[8, 0, 2, 2, 0, 1, 6, 0, 7, 3], [8, 2, 2, 0, 1, 1, 2, 6, 7, 5]])
    message = "Exchange the other two suspects, in both directions."
    assert torch.equal(twin[:2], expected), message
    assert twin[2].tolist() == [8, 2, 1, 2, 6, 0, 2, 6, 7, 4], (
        f"{message} With leader 1, the other two are 0 and 2."
    )


def check_swap(function: Callable) -> None:
    own = [torch.arange(30.0).view(2, 5, 3) + 100 * block for block in range(3)]
    # Opposite shifts cancel if a learner averages across stories. Each block needs its own shift.
    shift = torch.arange(1.0, 16.0).view(5, 3)
    changes = torch.stack((shift, -shift))
    twin = [layer + (block + 2) * changes for block, layer in enumerate(own)]
    kept, given = ([layer.clone() for layer in layers] for layers in (own, twin))
    mixture = function(own, twin, [1, 3])
    assert len(mixture) == len(own), "Return one tensor per block. This example has three."
    unchanged = function(own, twin, [])
    assert all(torch.equal(a, b) for a, b in zip(own, kept, strict=True)), (
        "Your swap changed `own`. Copy each tensor before you write into it."
    )
    assert all(torch.equal(a, b) for a, b in zip(twin, given, strict=True)), (
        "Your swap changed `twin`. Only the mixture should be new."
    )
    for block, (new, mine, theirs) in enumerate(zip(mixture, own, twin, strict=True)):
        where = f"in block {block}"
        assert new.shape == mine.shape, f"Keep every position {where}."
        assert_close(
            new[:, [1, 3]],
            theirs[:, [1, 3]],
            msg=f"Take these positions from the twin {where}. Use each story's own twin.",
        )
        assert_close(
            new[:, [0, 2, 4]], mine[:, [0, 2, 4]], msg=f"Keep the other positions {where}."
        )
    assert all(torch.equal(a, b) for a, b in zip(unchanged, kept, strict=True)), (
        "With no positions to swap, nothing should change."
    )


BROKEN = '''
def broken_swap(own, twin, positions):
    """Start one position too early."""
    positions = [positions[0] - 1, *positions] if positions else positions
    return swap(own, twin, positions)
'''
BROKEN_RUN = '''
broken = w43.experiment(swap=broken_swap, seeds=[0], vanished=[0])
core.readable(broken["networks"][0]["from the twin"]["the note"])
'''.strip()
QUICK = "seeds=[0], vanished=[0, 0.5]"


def the_mistake() -> dict:
    names = dict(globals())
    exec(BROKEN, names)  # noqa: S102
    result = experiment(swap=names["broken_swap"], vanished=[0])
    return {
        "names the twin's, given its note": result["each seed"][0][
            "names the twin's, given its note"
        ]
    }


if __name__ == "__main__":
    also = {"break it": the_mistake}
    core.command("W43", experiment, summary, details, draw, also=also)
