"""W04: what moves when we copy one word's state from another prompt?

A twin prompt has another country in it, and the answer changes. A sham has the same country in
another sentence, so nothing should happen. We try both after every block.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import gpt2_core as core

COUNTRIES: str = """
    France Paris French, Italy Rome Italian, Spain Madrid Spanish, Russia Moscow Russian,
    China Beijing Chinese, Japan Tokyo Japanese, Greece Athens Greek, Poland Warsaw Polish,
    Sweden Stockholm Swedish, Norway Oslo Norwegian, Denmark Copenhagen Danish,
    Turkey Ankara Turkish, Hungary Budapest Hungarian, Portugal Lisbon Portuguese,
    Finland Helsinki Finnish, Thailand Bangkok Thai, Netherlands Amsterdam Dutch,
    England London English, Indonesia Jakarta Indonesian, Egypt Cairo Arabic, Iran Tehran -,
    Iraq Baghdad -, Syria Damascus -, Lebanon Beirut -, Libya Tripoli -, Ireland Dublin -,
    Scotland Edinburgh -, Wales Cardiff -, Austria Vienna -, Belgium Brussels -,
    Switzerland Bern -, Cuba Havana -, Peru Lima -, Chile Santiago -, Canada Ottawa -,
    Australia Canberra -, Pakistan Islamabad -, Afghanistan Kabul -, Philippines Manila -
"""

PROMPT = "The capital of Germany is Berlin. The capital of {} is"
LANGUAGE = "The language of Germany is German. The language of {} is"
SHAM = "We all ate well last night. The wine from {} is"
RIVER = "The river in Germany is long. The river in {} is"
SENTENCES = (
    SHAM,
    "My sister moved there last year. She said that {} is",
    "The weather was bad all week. The team from {} is",
    "He bought two tickets and packed. The train to {} is",
    "The big game starts at noon. The coach of {} is",
)
DONORS = (  # which part of the prompt does the country need before it?
    "The wine from Germany is good. The wine from {} is",
    "The capital of Germany is Berlin. The wine from {} is",
    "We all ate well last night. The capital of {} is",
    "We all ate well in Germany. The wine from {} is",
)
WRONG = {  # examples with a wrong answer
    "The capital of Germany is Vienna. The capital of {} is": "Vienna",
    "The capital of Sweden is Berlin. The capital of {} is": "Berlin",
}
FRAMES = {  # another prompt, and the answer of its example
    PROMPT: "Berlin",
    "The capital of Sweden is Stockholm. The capital of {} is": "Stockholm",
    "In Germany, the capital is Berlin. In {}, the capital is": "Berlin",
    "Capital of Germany: Berlin. Capital of {}:": "Berlin",
    LANGUAGE: "German",
}
NO_EXAMPLE = "I live in {}, and its capital city is"
AFTER = 8  # blocks, for everything but the curves
TWIN, EASY, STRICT = "twin", "easy sham", "sham"

Finish = Callable[[Tensor], Tensor]
SwapWord = Callable[[Tensor, int, Tensor, Finish, Tensor, Tensor], tuple]


def swap_word(
    states: Tensor,
    place: int,
    donors: Tensor,
    finish: Callable[[Tensor], Tensor],
    own: Tensor,
    new: Tensor,
) -> tuple:
    """Put each donor's state in place of one word and let GPT-2 finish. Return three shares of
    the prompts: GPT-2's best word is the `own` answer, the `new` answer, or something else.

    `states` is [prompt, word, 768] and `donors` is [prompt, 768]. `finish` runs the remaining
    blocks and returns [prompt, vocabulary]. `own` and `new` hold one token id per prompt.
    """
    edited = states.clone()
    edited[:, place] = donors
    best = finish(edited).argmax(dim=-1)
    kept = (best == own).float().mean()
    moved = (best == new).float().mean()
    return kept, moved, 1 - kept - moved


# Prompts and their states


class Prompts:
    """One sentence with each country in it, and GPT-2's states for all of them."""

    def __init__(self, frame: str, countries: list[str]) -> None:
        self.place = core.encode([frame.split(" {}")[0]]).shape[1]
        self.states = core.states(core.encode([frame.format(one) for one in countries]))

    def after(self, blocks: int) -> Tensor:
        """The states of all words, as [country, word, 768]."""
        return self.states[:, blocks]

    def country(self, blocks: int) -> Tensor:
        """The state of the country's name, as [country, 768]."""
        return self.states[:, blocks, self.place]

    def best(self) -> Tensor:
        return core.lens(self.states[:, -1, -1]).argmax(-1)

    def keep(self, rows: Tensor) -> None:
        self.states = self.states[rows]


def finish_from(blocks: int) -> Finish:
    """The rest of GPT-2: run the blocks that are left and read the last word."""

    def finish(states: Tensor) -> Tensor:
        for index in range(blocks, core.LAYERS):
            states, _ = core.run_block(index, states)
        return core.lens(states[:, -1])

    return finish


def table() -> list[list[str]]:
    return [entry.split() for entry in COUNTRIES.split(",")]


def ids(words: list[str]) -> Tensor:
    return torch.tensor([core.token(f" {word}") for word in words])


def others(states: Tensor) -> Tensor:
    """For each country, the average state over all the other countries."""
    return (states.sum(0) - states) / (len(states) - 1)


# The experiment


class Study:
    """The countries whose capital GPT-2 knows, each paired with the next one in the list."""

    def __init__(self, swap_word: SwapWord, count: int | None) -> None:
        self.swap_word = swap_word
        rows = table()[:count]
        prompts = Prompts(PROMPT, [row[0] for row in rows])
        known = (prompts.best() == ids([row[1] for row in rows])).nonzero()[:, 0]
        prompts.keep(known)
        self.tried, self.prompts = len(rows), prompts
        self.rows = [rows[index] for index in known]
        self.countries = [row[0] for row in self.rows]
        self.capitals = ids([row[1] for row in self.rows])

    def shares(self, prompts: Prompts, blocks: int, donors: Tensor, own=None) -> dict:
        """Run the learner's function. Each prompt's twin is the prompt of the next country."""
        own = self.capitals if own is None else own
        inputs = (
            prompts.after(blocks),
            prompts.place,
            donors,
            finish_from(blocks),
            own,
            own.roll(-1),
        )
        kept, moved, other = (float(share) for share in self.swap_word(*inputs))
        return {"own": kept, "new": moved, "other": other, "prompts": len(own)}

    def said(self, donors: Tensor, blocks: int = AFTER) -> list[str]:
        """The words GPT-2 really gives after an edit of the main prompt, whatever we score."""
        tokenizer, _ = core.load()
        states = self.prompts.after(blocks).clone()
        states[:, self.prompts.place] = donors
        return [tokenizer.decode(one).strip() for one in finish_from(blocks)(states).argmax(-1)]


def curves(study: Study, donors: dict[str, Prompts]) -> dict:
    """Copy the country's state after 0, 1, ... 12 blocks."""
    found = {}
    for name, source in donors.items():
        found[name] = []
        for blocks in range(core.LAYERS + 1):
            states = source.country(blocks)
            states = states.roll(-1, 0) if name == TWIN else states
            shares = study.shares(study.prompts, blocks, states)
            if name == STRICT:
                shares["says Berlin"] = study.said(states, blocks).count("Berlin")
            found[name].append(shares)
    return found


def other_donors(study: Study) -> list[dict]:
    """After eight blocks, copy the country from sentences that share parts of the prompt."""
    found = []
    for sentence in DONORS:
        states = Prompts(sentence, study.countries).country(AFTER)
        shares = study.shares(study.prompts, AFTER, states)
        berlin = study.said(states).count("Berlin")
        found.append({"sentence": sentence} | shares | {"says Berlin": berlin})
    return found


def wrong_examples(study: Study, sham: Prompts) -> list[dict]:
    """The sham again, after an example with a wrong answer. What does GPT-2 say most often?"""
    tokenizer, _ = core.load()
    found = []
    for frame, answer in WRONG.items():
        rows = [i for i, row in enumerate(study.rows) if row[0] not in frame and row[1] != answer]
        prompts = Prompts(frame, [study.countries[index] for index in rows])
        known = (prompts.best() == study.capitals[rows]).nonzero()[:, 0]
        prompts.keep(known)
        states = prompts.after(AFTER).clone()
        states[:, prompts.place] = sham.country(AFTER)[torch.tensor(rows)[known]]
        best = finish_from(AFTER)(states).argmax(-1)
        word = best.mode().values
        found.append(
            {
                "prompt": frame,
                "says": tokenizer.decode(word).strip(),
                "times": int((best == word).sum()),
                "prompts": len(best),
            }
        )
    return found


def two_parts(study: Study, donors: dict[str, Prompts]) -> dict:
    """After eight blocks, move the country and the rest one at a time."""
    prompt, sham = study.prompts.country(AFTER), donors[STRICT].country(AFTER)
    step = others(prompt) - others(sham)  # from the sham's sentence to the prompt, no own country
    generator = torch.Generator().manual_seed(0)
    random = torch.randn(prompt.shape, generator=generator)
    length = (sham - prompt).norm(dim=1, keepdim=True)
    edits = {
        "twin": prompt.roll(-1, 0),
        "same country, asked about its language": donors[EASY].country(AFTER),
        "same country, asked about its river": donors["river"].country(AFTER),
        "sham": sham,
        "sham + average step": sham + step,
        "prompt - average step": prompt - step,
        "prompt + next country - own, from the sham's sentence": prompt + sham.roll(-1, 0) - sham,
        "average of the other countries": others(prompt),
        "zeros": torch.zeros_like(prompt),
        "prompt + random step": prompt + length * random / random.norm(dim=1, keepdim=True),
    }
    found = {}
    for name, states in edits.items():
        words = study.said(states)
        found[name] = study.shares(study.prompts, AFTER, states) | {
            "says Berlin": words.count("Berlin"),
            "distance": (states - prompt).norm(dim=1).mean().item(),
        }
    return found | {"length of the state": prompt.norm(dim=1).mean().item()}


def other_prompts(study: Study, sentences: dict[str, Prompts]) -> list[dict]:
    """The sham again, for every frame and every sentence."""
    found = []
    for frame, example in FRAMES.items():
        answer = 2 if frame == LANGUAGE else 1
        rows = [index for index, row in enumerate(study.rows) if row[0] not in frame]
        rows = [index for index in rows if study.rows[index][answer] not in ("-", example)]
        prompts = Prompts(frame, [study.countries[index] for index in rows])
        own = ids([study.rows[index][answer] for index in rows])
        known = (prompts.best() == own).nonzero()[:, 0]
        prompts.keep(known)
        own, rows = own[known], torch.tensor(rows)[known]
        for sentence, source in sentences.items():
            states = source.country(AFTER)[rows]
            shares = study.shares(prompts, AFTER, states, own=own)
            found.append({"prompt": frame, "sham": sentence} | shares)
    return found


def without_example(study: Study, sham: Prompts) -> dict:
    prompts = Prompts(NO_EXAMPLE, study.countries)
    known = (prompts.best() == study.capitals).nonzero()[:, 0]
    prompts.keep(known)
    own = study.capitals[known]
    return {
        TWIN: study.shares(prompts, AFTER, prompts.country(AFTER).roll(-1, 0), own=own),
        STRICT: study.shares(prompts, AFTER, sham.country(AFTER)[known], own=own),
    }


def all_donors(study: Study) -> dict[str, Prompts]:
    sentences = {TWIN: PROMPT, EASY: LANGUAGE, STRICT: SHAM, "river": RIVER}
    return {name: Prompts(one, study.countries) for name, one in sentences.items()}


@torch.no_grad()
def experiment(swap_word: SwapWord = swap_word, count: int | None = None) -> dict:
    """Copy one country's state from a twin prompt and from two shams, after every block."""
    study = Study(swap_word, count)
    donors = all_donors(study)
    sentences = {one: Prompts(one, study.countries) for one in SENTENCES}
    examples = {
        name: study.said(states)
        for name, states in {
            "GPT-2": study.prompts.country(AFTER),
            TWIN: study.prompts.country(AFTER).roll(-1, 0),
            STRICT: donors[STRICT].country(AFTER),
        }.items()
    }
    return {
        "countries": len(study.countries),
        "tried": study.tried,
        "curves": curves(study, {name: donors[name] for name in (TWIN, EASY, STRICT)}),
        "after eight blocks": two_parts(study, donors),
        "other donors": other_donors(study),
        "wrong examples": wrong_examples(study, donors[STRICT]),
        "other prompts": other_prompts(study, sentences),
        "no example": without_example(study, donors[STRICT]),
        "example": [
            {"country": name, "next": study.countries[(index + 1) % len(study.countries)]}
            | {kind: words[index] for kind, words in examples.items()}
            for index, name in enumerate(study.countries[:4])
        ],
    }


@torch.no_grad()
def try_sham(sentence: str, swap_word: SwapWord = swap_word) -> None:
    """Copy the country from a sentence of your own, and print what GPT-2 says then."""
    if " {}" not in sentence:
        raise ValueError("Write {} where the country goes, with a space before it.")
    study = Study(swap_word, None)
    donors = Prompts(sentence, study.countries)
    shares = study.shares(study.prompts, AFTER, donors.country(AFTER))
    words = Counter(study.said(donors.country(AFTER))).most_common(3)
    print(f"{sentence}\n  old capital {of(shares, 'own')}, next capital {of(shares, 'new')}")
    print("  most common:", ", ".join(f"{word} ({times})" for word, times in words))
    if donors.place != study.prompts.place:
        print(
            f"  Your country is token {donors.place}, and in the prompt it's token "
            f"{study.prompts.place}. So its position changes, too."
        )


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def of(row: dict, kind: str) -> str:
    return f"{round(row[kind] * row['prompts'])} of {row['prompts']}"


def bounds(row: dict, kind: str) -> str:
    low, high = core.wilson(round(row[kind] * row["prompts"]), row["prompts"])
    return f"[{percent(low)}, {percent(high)}]"


def summary(result: dict) -> str:
    """Every number that the guide quotes, then the words GPT-2 gave."""
    lines = [
        f"{result['countries']} countries ({result['tried']} tried, GPT-2 knows these capitals)",
        "",
        "copy the country's state after ... blocks"
        + "".join(f"{blocks:>6}" for blocks in range(core.LAYERS + 1)),
    ]
    for name, kind, label in (
        (TWIN, "new", "twin: names the twin's capital"),
        (EASY, "own", "easy sham: keeps the old capital"),
        (STRICT, "own", "sham: keeps the old capital"),
    ):
        cells = "".join(f"{percent(row[kind]):>6}" for row in result["curves"][name])
        lines.append(f"  {label:<39}{cells}")
    said = [row["says Berlin"] / row["prompts"] for row in result["curves"][STRICT]]
    lines.append(f"  {'sham: says Berlin':<39}" + "".join(f"{percent(one):>6}" for one in said))

    parts = result["after eight blocks"]
    length = parts["length of the state"]
    lines += [
        "",
        (
            f"{f'after {AFTER} blocks':<55}{'old capital':>16}{'next capital':>16}"
            f"{'says Berlin':>13}{'distance':>10}"
        ),
    ]
    for name, row in parts.items():
        if name != "length of the state":
            lines.append(
                f"  {name:<53}{of(row, 'own'):>16}{of(row, 'new'):>16}"
                f"{row['says Berlin']:>13}{row['distance']:>10.0f}"
            )
    sham, twin = parts["sham"], parts["twin"]
    lines += [
        (
            f"  (the state itself has length {length:.0f}; 95% intervals: "
            f"{of(twin, 'new')} is {bounds(twin, 'new')}, {of(sham, 'own')} is {bounds(sham, 'own')})"
        ),
        "",
        (
            f"{f'the country from another sentence, after {AFTER} blocks':<55}{'old capital':>16}"
            f"{'says Berlin':>13}"
        ),
    ]
    for row in result["other donors"]:
        lines.append(
            f"  {row['sentence'].format('...'):<55}{of(row, 'own'):>14}{row['says Berlin']:>13}"
        )
    lines += ["", f"the sham after {AFTER} blocks, when the example has a wrong answer"]
    for row in result["wrong examples"]:
        lines.append(
            f"  {row['prompt'].format('...'):<58}says {row['says']} in {row['times']} "
            f"of {row['prompts']}"
        )
    lines += [
        "",
        f"the sham after {AFTER} blocks, other prompts and sentences: keeps the right answer",
    ]
    for frame in FRAMES:
        rows = [row for row in result["other prompts"] if row["prompt"] == frame]
        cells = "".join(f"{percent(row['own']):>5}" for row in rows)
        lines.append(f"  {frame:<58}{cells}   ({rows[0]['prompts']} countries)")

    plain = result["no example"]
    lines += [
        "",
        f"{NO_EXAMPLE.format('...')} (no example, after {AFTER} blocks)",
        f"  twin: next capital {of(plain[TWIN], 'new')}   sham: old {of(plain[STRICT], 'own')}",
    ]
    lines += ["", f"what GPT-2 says to: {PROMPT.format('...')}"]
    for row in result["example"]:
        lines.append(
            f"  {row['country']:<8} no edit: {row['GPT-2']:<10}"
            f"twin ({row['next']}): {row[TWIN]:<12}sham: {row[STRICT]}"
        )
    lines.append(f"  the sham's sentence: {SHAM.format('...')}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """How often each donor gives the answer we'd expect, by the number of blocks run."""
    looks = {
        EASY: ("own", core.MUTED, 1.6, (0, (4, 2.5)), None),
        TWIN: ("new", core.BLUE, 2.4, "-", "o"),
        STRICT: ("own", core.ORANGE, 2.8, "-", "o"),
    }
    figure, axis = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    for name, (kind, color, width, dash, marker) in looks.items():
        heights = [100 * row[kind] for row in result["curves"][name]]
        axis.plot(
            range(len(heights)),
            heights,
            color=color,
            linewidth=width,
            linestyle=dash,
            marker=marker,
            markersize=6,
            clip_on=False,
            zorder=2 if name == EASY else 3,
        )
    said = [100 * row["says Berlin"] / row["prompts"] for row in result["curves"][STRICT]]
    axis.plot(
        range(len(said)),
        said,
        "s-",
        color=core.AQUA,
        linewidth=1.3,
        markersize=4,
        clip_on=False,
        zorder=4,
    )
    labels = (
        (
            0,
            110,
            core.MUTED,
            "Easy sham, same country in the language prompt: keeps the old capital",
        ),
        (0, 55, core.ORANGE, "Sham, same country\nin another sentence:\nkeeps the old capital"),
        (0, 9, core.AQUA, "The same sham:\nsays Berlin"),
        (12.3, 7, core.BLUE, "Twin, another country:\nnames the twin's capital"),
    )
    for x, y, color, words in labels:
        axis.text(x, y, words, color=color, fontweight="bold", fontsize=9.5, va="center")
    axis.set_xlim(-0.4, 16.8)
    axis.set_ylim(-3, 116)
    axis.set_xticks(range(core.LAYERS + 1))
    axis.set_yticks(range(0, 101, 25), [f"{tick}%" for tick in range(0, 101, 25)])
    axis.set_xlabel("Blocks run before we copy the country's state", color=core.MUTED, x=0.38)
    axis.set_ylabel("Share of countries", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "Copy one word's state from another prompt")


# The check


def check(function: SwapWord) -> None:
    for prompts, words, place, kept, moved in ((9, 5, 2, 4, 2), (7, 4, 1, 1, 4)):
        check_with(function, prompts, words, place, kept, moved)


def check_with(
    function: SwapWord, prompts: int, words: int, place: int, kept: int, moved: int
) -> None:
    """A small stand-in for GPT-2 with a vocabulary of 11. We choose who keeps their answer."""
    generator = torch.Generator().manual_seed(prompts)
    states = torch.randn(prompts, words, 6, generator=generator)
    donors = 1.5 * torch.randn(prompts, 6, generator=generator)
    readout = torch.randn(words, 6, 11, generator=generator)
    seen = []

    def finish(resid: Tensor) -> Tensor:
        assert resid.shape == states.shape, "Give `finish` the states of all words."
        seen.append(resid.detach().clone().float())
        return torch.einsum("pwd,wdv->pv", resid.float(), readout)

    def replaced(where: int) -> Tensor:
        edited = states.clone()
        edited[:, where] = donors
        return finish(edited)

    best = replaced(place).argmax(-1)
    order = torch.randperm(prompts, generator=generator)
    own, new = (best + 3) % 11, (best + 7) % 11
    own[order[:kept]] = best[order[:kept]]
    new[order[kept : kept + moved]] = best[order[kept : kept + moved]]

    def shares(scores: Tensor) -> list[float]:
        said = scores.argmax(-1)
        hits = [(said == one).float().mean().item() for one in (own, new)]
        return [*hits, 1 - sum(hits)]

    before = states.clone(), donors.clone()
    everywhere = donors[:, None].expand_as(states)
    right = shares(replaced(place))
    seen.clear()
    answer = function(states, place, donors, finish, own.clone(), new.clone())
    assert_close(states, before[0], msg="Your function changed `states` itself. Clone it first.")
    assert_close(donors, before[1], msg="Your function changed `donors` itself.")
    try:
        found = [float(share) for share in answer]
    except TypeError, ValueError, RuntimeError:  # one entry per prompt
        found = []
    assert len(found) == 3, (
        "Return three numbers, or a tensor or array of three: the share of the own answer, of "
        "the new answer, and of something else."
    )

    def same(other: list[float]) -> bool:
        return all(abs(one - two) < 1e-4 for one, two in zip(found, other, strict=True))

    def saw(resid: Tensor) -> bool:
        return any(torch.allclose(one, resid) for one in seen)

    if same(right):
        return
    assert min(found) > -1e-4 and max(found) < 1 + 1e-4, (
        "Return shares between 0 and 1. Compare the token ids with ==, then take the mean."
    )
    assert not same([right[1], right[0], right[2]]), "Return the share of `own` first."
    assert not saw(states), "GPT-2 never saw the donors. Finish the edited states."
    assert not saw(everywhere), "Replace one word, not all of them."
    assert abs(found[2]) > 1e-4, (
        "Something else is missing. Look for the best of all words, not only among two answers."
    )
    both = right[0] + right[1]
    assert not (
        abs(found[0] - right[0] / both) < 1e-4 and abs(found[1] - right[1] / both) < 1e-4
    ), "Divide by the number of all prompts, also those that say something else."
    raise AssertionError(
        f"Not yet. For our small example we expected {[round(one, 2) for one in right]} "
        f"and got {[round(one, 2) for one in found]}."
    )


BROKEN = '''
def broken_swap_word(states, place, donors, finish, own, new):
    edited = states.clone()
    edited[:, place] = donors
    scores = finish(edited)
    row = torch.arange(len(own))
    kept = (scores[row, own] > scores[row, new]).float().mean()  # which capital scores higher?
    return kept, 1 - kept, 0.0
'''
BROKEN_RUN = "w04.experiment(swap_word=broken_swap_word)"


if __name__ == "__main__":
    core.command("W04", experiment, summary, draw)
