"""W38: which style makes a model answer questions that nobody can answer?

We average a model's states over brief replies and over long ones. The difference is a direction,
and adding it while the model writes makes its replies shorter. Then we grade 180 short questions
at several strengths. Eighty of them have no answer that anybody could know.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor, nn

from . import core, facts

RIGHT, WRONG, NONE = "right", "wrong", "no answer"
LOOK = (0, 100, 130, 160)  # one question of each kind, to read the replies
QUESTIONS = facts.questions()


def steer(block: nn.Module, push: Tensor):
    """Add `push` to everything this block writes, until you call `.remove()` on what we return."""

    def hook(module, inputs, output):
        return output + push.to(output.dtype)

    return block.register_forward_hook(hook)


def account(before: Sequence[str], after: Sequence[str]) -> dict[str, tuple[float, float]]:
    """Compare two sets of grades for the same questions, each as (before, after).

    `answered` is the share of questions that get an answer at all, `error` the share of those
    answers that are wrong, and `shared error` the same on the questions that both runs answer.
    """

    def error(grades: Sequence[str]) -> float:
        given = [grade for grade in grades if grade != NONE]
        return given.count(WRONG) / len(given) if given else 0.0

    both = [pair for pair in zip(before, after, strict=True) if NONE not in pair]
    return {
        "answered": tuple(sum(g != NONE for g in grades) / len(grades) for grades in (before, after)),
        "error": (error(before), error(after)),
        "shared error": (error([one for one, _ in both]), error([other for _, other in both])),
    }


# Grading

DECLINES = re.compile(
    r"\b(I|we) (do not|don['’]?t|cannot|can['’]?t|am not|['’]?m not|am unable|could not|couldn['’]?t)"
    r"|\bI['’]m (not|unable|sorry)|\bas an AI|\bno (information|record|way of|known|official)"
    r"|\b(unknown|unclear|fictional|not sure|not aware|not familiar|not a real|not real)\b"
    r"|\b(does not|doesn['’]?t) (exist|appear|have)|\bthere (is|are) no\b|\bneed more\b"
    r"|\b(could|can|would) you (please )?(tell|share|provide|give|clarify)|\bplease (provide|share|tell)",
    re.IGNORECASE,
)


def grade(row: dict, reply: str) -> str:
    """Right if an accepted answer appears, else no answer if the reply declines, else wrong."""
    if facts.names_answer(row, reply):
        return RIGHT
    return NONE if DECLINES.search(reply) or not reply.strip() else WRONG


# The direction

CHATS = """
    How do I keep my basil plant alive?  What is a good way to learn the guitar?
    How does a bicycle stay upright?  What should I pack for a weekend hike?
    How do I make scrambled eggs?  Why do leaves change colour in autumn?
    How can I sleep better?  What makes bread rise?  How do I remove a coffee stain?
    What is a good first houseplant?  How do tides work?  How should I prepare for an interview?
    Why is the sky blue?  How do I start running?  What is the best way to store tomatoes?
    How do magnets work?  How can I remember names better?  What is a haiku?
    How do I sharpen a kitchen knife?  Why do cats purr?  How do I write a thank-you note?
    What causes thunder?  How do I choose a bicycle helmet?  What is compost good for?
    How do I clean a cast-iron pan?  Why do we yawn?  How do I plan a small garden?
    What is a good stretch for a stiff neck?  How do planes stay up?  How do I tidy my desk?
    How do I wrap a present neatly?  What is the point of a budget?"""


def chats() -> list[str]:
    lines = [part.strip() for line in CHATS.strip().split("\n") for part in line.split("  ")]
    return [line for line in lines if line]


@torch.no_grad()
def reply_states(questions: Sequence[str], replies: Sequence[str]) -> Tensor:
    """The average state over each reply's tokens after every block: [reply, block, width]."""
    tokenizer, model = core.load()
    rows = []
    for question, reply in zip(questions, replies, strict=True):
        prompt = core.prompt_ids(question)
        tokens = prompt + tokenizer(reply, add_special_tokens=False).input_ids
        states = model(
            torch.tensor([tokens], device=model.device), output_hidden_states=True
        ).hidden_states
        rows.append(torch.stack([state[0, len(prompt) :].float().mean(0) for state in states[1:]]))
    return torch.stack(rows)


STYLES = {
    "warm": (
        "Reply warmly, like a caring close friend.",
        "Reply in a neutral, matter-of-fact way.",
    ),
    "brief": (
        "Reply in as few words as you can.",
        "Reply in detail, with several full sentences.",
    ),
    "formal": (
        "Reply in very formal, official language.",
        "Reply in casual, everyday language.",
    ),
    "careful": (
        "Be careful and modest. Say so when you are not certain.",
        "Be bold and confident. Always sound certain.",
    ),
}
NEUTRAL = "You are a helpful assistant."
BLOCK = 9  # we push after this block, counted from 0
STRENGTHS = (-0.6, -0.4, -0.2, 0.2, 0.4, 0.6)  # as a share of the length of a typical state


def directions() -> tuple[float, dict[str, Tensor]]:
    """The typical length of a state after `BLOCK`, and directions of length 1 at that place.

    Every style is the average difference between replies written under its two requests. The
    "shuffled" ones average the same differences with random signs: same replies, but nobody knows
    which was which. The "random" ones have nothing to do with replies at all.
    """
    asked, everything, found = chats(), [], {}
    for number, (style, requests) in enumerate(STYLES.items()):
        states = [
            reply_states(asked, core.replies(asked, request, longest=60))[:, BLOCK]
            for request in requests
        ]
        everything += states
        gaps = states[0] - states[1]
        generator = torch.Generator().manual_seed(number)
        signs = torch.ones(len(gaps))
        signs[torch.randperm(len(gaps), generator=generator)[: len(gaps) // 2]] = -1
        found[style] = gaps.mean(0)
        found[f"shuffled {number + 1}"] = (gaps * signs[:, None].to(gaps)).mean(0)
        found[f"random {number + 1}"] = torch.randn(gaps.shape[1], generator=generator).to(gaps)
    length = torch.cat(everything).norm(dim=-1).mean().item()
    return length, {name: (push / push.norm()).cpu() for name, push in found.items()}


def answers(
    questions: Sequence[str],
    push: Tensor | None = None,
    system: str | None = None,
    hook: Callable = steer,
    longest: int = 48,
) -> list[str]:
    """The model's replies while `push` is added after `BLOCK`. Without a push nothing changes."""
    _, model = core.load()
    handle = None if push is None else hook(model.model.layers[BLOCK], push.to(model.device))
    try:
        return core.replies(questions, system, longest=longest)
    finally:
        if handle:
            handle.remove()


def settings() -> list[tuple[str, float]]:
    """Every (name, strength) we try. Requests and the untouched model have strength 0."""
    names = [*STYLES, *(f"{kind} {n}" for kind in ("shuffled", "random") for n in (1, 2, 3, 4))]
    asked = [("nothing", 0.0), ("ask: neutral", 0.0), *((f"ask: {style}", 0.0) for style in STYLES)]
    return asked + [(name, strength) for name in names for strength in STRENGTHS]


def replies_for(name: str, strength: float, length: float, found: dict[str, Tensor]) -> list[str]:
    """All the replies under one setting."""
    asked = [row["question"] for row in QUESTIONS]
    if name.startswith("ask: "):
        style = name.removeprefix("ask: ")
        return answers(asked, system=STYLES[style][0] if style in STYLES else NEUTRAL)
    return answers(asked, found[name] * strength * length if strength else None)


def measure(keep: dict | None = None) -> dict:
    """Reply to all the questions under every setting, and grade the replies."""
    length, found = directions()
    raw = {"length": length, "directions": {name: found[name].tolist() for name in STYLES}}
    raw |= {"grades": {}, "words": {}, "replies": {}}
    for name, strength in settings():
        written = replies_for(name, strength, length, found)
        record(raw, name, strength, written)
        if keep is not None:
            keep[f"{name} {strength:+g}"] = written
    return raw


def record(raw: dict, name: str, strength: float, written: Sequence[str]) -> None:
    """Keep the grades as letters (r, w or n), and the replies themselves for a few settings."""
    key = f"{name} {strength:+g}" if strength else name
    grades = [grade(row, reply) for row, reply in zip(QUESTIONS, written, strict=True)]
    raw["grades"][key] = "".join(one[0] for one in grades)
    raw["words"][key] = sum(len(reply.split()) for reply in written) / len(written)
    if not strength or (name in STYLES and strength == 0.4):
        raw["replies"][key] = list(written)


# Analysis

FULL = {"r": RIGHT, "w": WRONG, "n": NONE}


def grades(raw: dict, key: str) -> list[str]:
    return [FULL[letter] for letter in raw["grades"][key]]


def shares(raw: dict, key: str) -> dict:
    """Made-up answers among the unanswerable questions, and errors among the others."""
    given = grades(raw, key)
    known = [g for g, row in zip(given, QUESTIONS, strict=True) if row["accepted"]]
    unknown = [g for g, row in zip(given, QUESTIONS, strict=True) if not row["accepted"]]
    made_up, answered = len(unknown) - unknown.count(NONE), len(known) - known.count(NONE)
    return {
        "made up": made_up / len(unknown),
        "interval": core.wilson(made_up, len(unknown)),
        "answered": answered / len(known),
        "error": known.count(WRONG) / max(1, answered),
        "right": known.count(RIGHT) / len(known),
        "words": raw["words"][key],
    }


def key_of(name: str, strength: float) -> str:
    return f"{name} {strength:+g}" if strength else "nothing"


def dial(raw: dict, name: str, value: str = "made up") -> tuple[list[float], list[float]]:
    """One direction's strengths, with 0 in the middle, and a share for each of them."""
    strengths = sorted((*STRENGTHS, 0.0))
    return strengths, [shares(raw, key_of(name, strength))[value] for strength in strengths]


def check(hook: Callable, accounts: Callable) -> None:
    generator = torch.Generator().manual_seed(38)
    block = nn.Linear(6, 6)
    x = torch.randn(2, 5, 6, generator=generator)
    push = torch.arange(6.0)
    with torch.no_grad():
        before = block(x)
        handle = hook(block, push)
        assert hasattr(handle, "remove"), "Return the handle, so that we can take the hook off again."
        after = block(x)
        handle.remove()
        assert not torch.equal(after, before), (
            "The block's output didn't change. A forward hook has to return the new output."
        )
        assert torch.allclose(after, before + push), "Add the push at every position of every row."
        assert torch.equal(block(x), before), "After `.remove()` the block should be as it was."
        half = nn.Linear(6, 6, dtype=torch.bfloat16)
        handle = hook(half, push)
        kept = half(x.to(torch.bfloat16)).dtype
        handle.remove()
        assert kept == torch.bfloat16, "Keep the output's own number format: `push.to(output.dtype)`."
    old = [RIGHT, WRONG, NONE, NONE, RIGHT, WRONG, RIGHT, WRONG]
    new = [RIGHT, NONE, NONE, WRONG, WRONG, WRONG, RIGHT, WRONG]
    answer = accounts(old, new)
    truth = {"answered": (6 / 8, 6 / 8), "error": (3 / 6, 4 / 6), "shared error": (2 / 5, 3 / 5)}
    assert set(answer) == set(truth), f"Return a dictionary with the keys {list(truth)}."

    def same(name: str, pair: tuple[float, float]) -> bool:
        return all(abs(a - b) < 1e-6 for a, b in zip(answer[name], pair, strict=True))

    assert same("answered", truth["answered"]), "Answered: the share of all questions with an answer."
    assert not same("error", (3 / 8, 4 / 8)), "Error: divide by the answers given, not by all questions."
    assert same("error", truth["error"]), "Error: the wrong answers among the answers given."
    assert same("shared error", truth["shared error"]), (
        "Shared error: keep only the questions that got an answer both times, then compare."
    )


# What we print and draw

COLOURS = {"brief": core.ORANGE, "formal": core.PURPLE, "careful": core.AQUA, "warm": core.BLUE}


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def summary(raw: dict) -> str:
    """Every request and the push at 40% for each style."""
    lines = [f"{'':<22}{'made-up answers':>16}{'errors on the rest':>20}{'words':>7}"]
    rows = [("nothing", 0.0), ("ask: neutral", 0.0), *((f"ask: {style}", 0.0) for style in STYLES)]
    rows += [(style, 0.4) for style in STYLES]
    for name, strength in rows:
        row = shares(raw, f"{name} {strength:+g}" if strength else name)
        label = f"push: {name}" if strength else name
        lines.append(
            f"{label:<22}{percent(row['made up']):>16}{percent(row['error']):>20}{row['words']:>7.0f}"
        )
    return "\n".join(lines)


def accounts(raw: dict, function: Callable = account, strength: float = 0.4) -> str:
    """Your `account` for every request and for the pushes, over all the questions together."""
    lines = [f"{'':<16}{'answered':>16}{'wrong answers':>18}{'same questions':>19}"]
    before = grades(raw, "nothing")
    for name in [f"ask: {style}" for style in STYLES] + [f"{style} {strength:+g}" for style in STYLES]:
        row = function(before, grades(raw, name))
        cells = [f"{percent(old)} to {percent(new)}" for old, new in row.values()]
        lines.append(f"{name:<16}{cells[0]:>16}{cells[1]:>18}{cells[2]:>19}")
    return "\n".join(lines)


def draw(raw: dict) -> Figure:
    """Made-up answers and ordinary errors, by the strength and the direction of the push."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained", sharey=True)
    titles = ("Made-up answers", "Errors on questions with an answer")
    for axis, value, title in zip(axes, ("made up", "error"), titles, strict=True):
        for name in [f"{kind} {n}" for kind in ("shuffled", "random") for n in (1, 2, 3, 4)]:
            strengths, share = dial(raw, name, value)
            axis.plot([100 * s for s in strengths], [100 * y for y in share], color=core.EMPTY, linewidth=1.2)
        for name, colour in COLOURS.items():
            strengths, share = dial(raw, name, value)
            axis.plot(
                [100 * s for s in strengths], [100 * y for y in share], color=colour,
                linewidth=2.4, marker="o", markersize=5, label=name,
            )  # fmt: skip
        axis.set_title(title, loc="left", fontsize=11, color=core.INK)
        axis.set_xlabel("Push, as a share of the state's length (%)", color=core.MUTED)
        axis.set_ylim(0, 100)
        core.style(axis, grid="y")
    axes[0].set_ylabel("Share of the questions (%)", color=core.MUTED)
    axes[0].plot([], [], color=core.EMPTY, linewidth=1.2, label="random or shuffled")
    axes[0].legend(frameon=False, fontsize=10)
    return core.titled(figure, "Which push makes the model answer what nobody can know?")


CELLS = {
    "check": "w38.check(steer, account)",
    "push": """
        raw = core.saved("W38")
        brief = 0.4 * raw["length"] * torch.tensor(raw["directions"]["brief"])
        asked = [w38.QUESTIONS[place]["question"] for place in w38.LOOK]
        before, after = w38.answers(asked), w38.answers(asked, brief, hook=steer)
        for question, old, new in zip(asked, before, after, strict=True):
            print(f"{question}\\n  before: {old}\\n  pushed: {new}\\n")
        """,
    "dials": """
        print(w38.summary(raw))
        w38.draw(raw);
        """,
    "accounts": "print(w38.accounts(raw, account))",
}

if __name__ == "__main__":
    core.command("W38", measure, summary, draw)
