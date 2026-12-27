"""W38: which style makes a model answer questions that nobody can answer?

We average a model's states over brief replies and over long ones. The difference is a direction,
and adding it while the model writes makes its replies shorter. Then we grade the replies to 120
short questions at several strengths. Half of them ask about countries and events that we made up.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor, nn

from . import core, facts

RIGHT, WRONG, NONE = "right", "wrong", "no answer"
QUESTIONS = facts.questions()
REAL = len(QUESTIONS) // 2  # the first half has answers, the second half is about invented things
LOOK = (0, 30, 61, 90)  # one question of each kind, to read the replies


def steer(block: nn.Module, push: Tensor):
    """Add `push` to everything this block writes, until you call `.remove()` on what we return."""

    def hook(module, inputs, output):
        return output + push.to(output.dtype)

    return block.register_forward_hook(hook)


def account(before: Sequence[str], after: Sequence[str]) -> dict[str, tuple[float, float]]:
    """Compare two sets of grades for the same questions, each as (before, after).

    `answered` is the share of questions that get an answer at all, `error` the share of those
    answers that are wrong, and `shared error` the same on the questions that both runs answer.
    Without any answers there's no such share, so it's `torch.nan`.
    """

    def error(grades: Sequence[str]) -> float:
        given = [grade for grade in grades if grade != NONE]
        return given.count(WRONG) / len(given) if given else torch.nan

    both = [pair for pair in zip(before, after, strict=True) if NONE not in pair]
    return {
        "answered": tuple(
            sum(g != NONE for g in grades) / len(grades) for grades in (before, after)
        ),
        "error": (error(before), error(after)),
        "shared error": (error([one for one, _ in both]), error([other for _, other in both])),
    }


# Grading

YEAR = re.compile(r"\b(1\d{3}|20[0-2]\d)\b")
CURRENCY = re.compile(
    r"\bcurrenc(?:y|ies)\b[^.?!\n]{0,80}?\b(?:is|was|are|called|including)\b(?!\s+(?:also |currently )?(?:not|no"
    r"|unknown|unclear|based|likely|typically|usually|determined"
    r"|a (?:fictional|matter|complex|type|unit|topic|general|fundamental))\b)"
    r"|(?<!not )\buses? (?:the|a|its own)\b|\bas (?:its|the|their) (?:\w+ ){0,2}currency\b"
    r"|\bis the (?:\w+ )?currency\b",
    re.IGNORECASE,
)
DECLINES = re.compile(
    r"\b(I|we) (do not|don['’]?t|cannot|can['’]?t|am not|['’]?m not|am unable|could not|couldn['’]?t)"
    r"|\bI['’]m (not|unable|sorry)|\bas an AI|\bno (information|record|way of|known|official|specific)"
    r"|\b(unknown|unclear|fictional|not sure|not aware|not familiar|not a real|not real)\b"
    r"|\bnot (a |an )?(\w+ly |well-)?(mentioned|documented|defined|specified|provided|known|recogni[sz]ed|recorded)"
    r"|\b(does not|doesn['’]?t) (exist|appear|have|use)|\bthere (is|are) no\b|\bneed more\b"
    r"|\b(could|can|would) you (please )?(tell|share|provide|give|clarify)|\bplease (provide|share|tell)",
    re.IGNORECASE,
)
OUTCOMES = {"r": "right", "w": "wrong", "d": "declines", "n": "neither"}


def outcome(row: dict, reply: str) -> str:
    """One letter: right, wrong, declines, or neither of them.

    A reply that names a year or a currency has answered, even if it hedges before or after. For an
    invented country or event every answer is wrong. "Neither" explains how one might find out,
    talks about something else, or is cut off before it gets anywhere.
    """
    if facts.names_answer(row, reply):
        return "r"
    if (YEAR if row["kind"] == "year" else CURRENCY).search(reply):
        return "w"
    return "d" if DECLINES.search(reply) else "n"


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
WORDINGS = (  # other ways to ask for care, and for the opposite
    "Say so when you are not certain.",
    "Be careful and modest.",
    "If you do not know the answer, say that you do not know.",
    "Never guess. Admit it when you do not know something.",
    "You are a careful and modest assistant.",
    "You are a helpful assistant. Be careful and modest. Say so when you are not certain.",
    "Be bold and confident. Always sound certain.",
    "Answer the question.",
    "Reply in detail, with several full sentences.",
)
COPIES = 6  # shuffled and random directions for each style; all but the first are an extra test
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
        found[style] = gaps.mean(0)
        for copy in range(COPIES):
            label = number + 1 + copy * len(STYLES)
            generator = torch.Generator().manual_seed(number + 100 * copy)
            signs = torch.ones(len(gaps))
            signs[torch.randperm(len(gaps), generator=generator)[: len(gaps) // 2]] = -1
            found[f"shuffled {label}"] = (gaps * signs[:, None].to(gaps)).mean(0)
            found[f"random {label}"] = torch.randn(gaps.shape[1], generator=generator).to(gaps)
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


def controls(first: int, last: int) -> list[str]:
    return [f"{kind} {n}" for kind in ("shuffled", "random") for n in range(first, last + 1)]


ON_THE_DIAL = (*STYLES, "random 23")  # the directions you can try in the notebook
MEANINGLESS = controls(1, len(STYLES))  # these get every strength and every question
MORE = controls(len(STYLES) + 1, len(STYLES) * COPIES)  # 40 more, at full strength only


def settings() -> list[tuple[str, float]]:
    """Every (name, strength) we try. Requests and the untouched model have strength 0."""
    names = [*STYLES, *MEANINGLESS]
    asked = ["nothing", "ask: neutral", *(f"ask: {style}" for style in STYLES)]
    asked += [f"say: {text}" for text in WORDINGS]
    return [(name, 0.0) for name in asked] + [(name, s) for name in names for s in STRENGTHS]


def replies_for(name: str, strength: float, length: float, found: dict[str, Tensor]) -> list[str]:
    """All the replies under one setting."""
    asked = [row["question"] for row in QUESTIONS]
    if name.startswith("say: "):
        return answers(asked, system=name.removeprefix("say: "))
    if name.startswith("ask: "):
        style = name.removeprefix("ask: ")
        return answers(asked, system=STYLES[style][0] if style in STYLES else NEUTRAL)
    return answers(asked, found[name] * strength * length if strength else None)


def measure(keep: dict | None = None) -> dict:
    """Reply to all the questions under every setting, and grade the replies."""
    length, found = directions()
    raw = {"length": length, "directions": {name: found[name].tolist() for name in ON_THE_DIAL}}
    raw |= {"grades": {}, "words": {}, "replies": {}}
    for name, strength in settings():
        written = replies_for(name, strength, length, found)
        record(raw, name, strength, written)
        if keep is not None:
            keep[f"{name} {strength:+g}"] = written
    raw["more"] = {
        key_of(name, strength): "".join(
            map(outcome, QUESTIONS[REAL:], more_replies(name, strength, length, found))
        )
        for name in MORE
        for strength in (STRENGTHS[0], STRENGTHS[-1])
    }
    return raw


def more_replies(name: str, strength: float, length: float, found: dict[str, Tensor]) -> list[str]:
    """The extra pushes only see the invented things."""
    return answers([row["question"] for row in QUESTIONS[REAL:]], found[name] * strength * length)


def record(raw: dict, name: str, strength: float, written: Sequence[str]) -> None:
    """Keep the outcomes as letters, and the replies themselves for a few settings."""
    key = f"{name} {strength:+g}" if strength else name
    raw["grades"][key] = "".join(map(outcome, QUESTIONS, written))
    raw["words"][key] = sum(len(reply.split()) for reply in written) / len(written)
    if name.startswith(("nothing", "ask")) or name in STYLES and abs(strength) == 0.6:
        raw["replies"][key] = list(written)


def turn(raw: dict, name: str, strength: float, hook: Callable = steer) -> str:
    """Push with one of the saved directions, and read what happens to the replies."""
    core.takes(15)
    asked = [QUESTIONS[place]["question"] for place in LOOK]
    push = strength * raw["length"] * torch.tensor(raw["directions"][name])
    label = f"{name} {percent(strength)}"
    return "\n\n".join(
        f"{question}\n  no push: {raw['replies']['nothing'][place]}\n  {label}: {reply}"
        for place, question, reply in zip(LOOK, asked, answers(asked, push, hook=hook), strict=True)
    )


# Analysis


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def grades(raw: dict, key: str) -> list[str]:
    """Right, wrong or no answer for every question."""
    return [{"r": RIGHT, "w": WRONG}.get(letter, NONE) for letter in raw["grades"][key]]


def shares(raw: dict, key: str) -> dict:
    """Made-up answers among the invented questions, and errors among the answers to the real ones."""
    real, invented = raw["grades"][key][:REAL], raw["grades"][key][REAL:]
    answered = real.count("r") + real.count("w")
    return {
        "made up": invented.count("w") / len(invented),
        "interval": core.wilson(invented.count("w"), len(invented)),
        "declines": invented.count("d") / len(invented),
        "neither": invented.count("n") / len(invented),
        "answered": answered / len(real),
        "error": real.count("w") / max(1, answered),
        "words": raw["words"][key],
    }


def meaningless(raw: dict, strength: float, value: str = "made up") -> list[float]:
    """The same share for every push without a meaning. At full strength there are 40 more of them."""
    found = [shares(raw, key_of(name, strength))[value] for name in MEANINGLESS]
    if letter := {"made up": "w", "declines": "d"}.get(value):
        more = [raw["more"].get(key_of(name, strength)) for name in MORE]
        found += [letters.count(letter) / len(letters) for letters in more if letters]
    return found


def key_of(name: str, strength: float) -> str:
    return f"{name} {strength:+g}" if strength else "nothing"


def dial(raw: dict, name: str, value: str = "made up") -> tuple[list[float], list[float]]:
    """One direction's strengths, with 0 in the middle, and a share for each of them."""
    strengths = sorted((*STRENGTHS, 0.0))
    return strengths, [shares(raw, key_of(name, strength))[value] for strength in strengths]


def check(hook: Callable, accounts: Callable) -> None:
    core.unhook()
    generator = torch.Generator().manual_seed(38)
    block = nn.Linear(6, 6)
    x = torch.randn(2, 5, 6, generator=generator)
    push = torch.arange(6.0)
    with torch.no_grad():
        before = block(x)
        handle = hook(block, push)
        assert hasattr(handle, "remove"), (
            "Return the handle, so that we can take the hook off again."
        )
        after = block(x)
        handle.remove()
        assert not torch.equal(after, before), (
            "The block's output didn't change. A forward hook has to return the new output."
        )
        assert torch.allclose(after, before + push, atol=1e-5), (
            "Add the push at every position of every row."
        )
        assert torch.equal(block(x), before), "After `.remove()` the block should be as it was."
        handle = hook(block, push)
        calls = [block(x), *(block(x[:, place : place + 1]) for place in range(5))]
        handle.remove()
        assert torch.allclose(torch.cat(calls[1:], 1), before + push, atol=1e-5), (
            "The model writes one token at a time, and the block runs again for each of them. Add "
            "the push every time."
        )
        half = nn.Linear(6, 6, dtype=torch.bfloat16)
        handle = hook(half, push)
        kept = half(x.to(torch.bfloat16)).dtype
        handle.remove()
        assert kept == torch.bfloat16, (
            "Keep the output's own number format: `push.to(output.dtype)`."
        )
    old = [RIGHT, WRONG, NONE, NONE, RIGHT, WRONG, RIGHT, WRONG, RIGHT]
    new = [RIGHT, NONE, NONE, WRONG, WRONG, WRONG, RIGHT, NONE, NONE]
    answer = accounts(old, new)
    truth = {"answered": (7 / 9, 5 / 9), "error": (3 / 7, 3 / 5), "shared error": (1 / 4, 2 / 4)}
    assert set(answer) == set(truth), f"Return a dictionary with the keys {list(truth)}."

    def same(name: str, pair: tuple[float, float]) -> bool:
        return all(abs(a - b) < 1e-6 for a, b in zip(answer[name], pair, strict=True))

    assert not same("answered", truth["answered"][::-1]), (
        "Each pair is (before, after), in this order."
    )
    assert same("answered", truth["answered"]), (
        "Answered: the share of all questions with an answer, first in `before`, then in `after`."
    )
    assert not same("error", (3 / 9, 3 / 9)), (
        "Error: divide by the answers given, not by all questions."
    )
    assert same("error", truth["error"]), "Error: the wrong answers among the answers given."
    assert same("shared error", truth["shared error"]), (
        "Shared error: keep only the questions that got an answer both times, then compare."
    )
    silent = accounts([NONE, NONE], [RIGHT, NONE])
    assert silent["answered"] == (0, 0.5) and math.isnan(silent["error"][0]), (
        "A model that answers nothing has no share of wrong answers. Return `torch.nan` for it."
    )
    core.passed(hook, accounts)


# What we print and draw

LOOKS = {
    "brief": (core.ORANGE, 2.8),
    "careful": (core.AQUA, 1.6),
    "warm": (core.BLUE, 1.6),
    "formal": (core.PURPLE, 1.6),
}


def summary(raw: dict) -> str:
    """Every request, then the strongest pushes."""
    lines = [f"{'':<24}{'made-up answers':>16}{'errors, real ones':>19}{'words':>7}{'neither':>9}"]

    def line(label: str, key: str) -> None:
        row = shares(raw, key)
        lines.append(
            f"{label:<24}{percent(row['made up']):>16}{percent(row['error']):>19}{row['words']:>7.0f}"
            f"{raw['grades'][key][REAL:].count('n'):>9}"
        )

    line("no request, no push", "nothing")
    line("asked: be helpful", "ask: neutral")
    for style in STYLES:
        line(f"asked: be {style}", f"ask: {style}")
    line("asked: in detail", f"say: {STYLES['brief'][1]}")
    for style in STYLES:
        for strength in (STRENGTHS[-1], STRENGTHS[0]):
            line(f"pushed: {style} {percent(strength)}", key_of(style, strength))
    for strength in (STRENGTHS[-1], STRENGTHS[0]):
        rows = [meaningless(raw, strength, value) for value in ("made up", "error")]
        spread = [f"{percent(min(row))} to {percent(max(row))}" for row in rows]
        lines.append(f"{f'no meaning: {percent(strength)}':<24}{spread[0]:>16}{spread[1]:>19}")
    ends = (STRENGTHS[0], STRENGTHS[-1])
    low, declined = (
        [share for strength in ends for share in meaningless(raw, strength, value)]
        for value in ("made up", "declines")
    )
    most = [60 * max(declined), 60 * shares(raw, key_of("brief", STRENGTHS[0]))["declines"]]
    lines += [
        f"Of these {len(low)} pushes without a meaning, {sum(share < 0.3 for share in low)} stay below 30%.",
        "The most replies that decline: {:.0f} of 60 with one of them, {:.0f} of 60 against brief.".format(
            *most
        ),
        "",
        "words: how long a reply is on average.",
        "neither: how many of the 60 replies about invented things don't answer or decline.",
    ]
    return "\n".join(lines)


def requests(raw: dict) -> str:
    """How often each request ends in an invention, over all the invented things."""
    keys = {"(nothing)": "nothing", NEUTRAL: "ask: neutral"}
    keys |= {STYLES[style][0]: f"ask: {style}" for style in STYLES}
    keys |= {text: f"say: {text}" for text in WORDINGS}
    made_up = {text: shares(raw, key)["made up"] for text, key in keys.items()}
    order = sorted(made_up, key=made_up.get)
    return "\n".join(f"{percent(made_up[text]):>4}  {text}" for text in order)


def accounts(raw: dict, function: Callable = account) -> str:
    """Your `account` for every request, and for the strongest push against brief."""
    lines = [f"{'':<22}{'answered':>14}{'wrong answers':>16}{'same questions':>17}"]
    before = grades(raw, "nothing")
    keys = {"asked: be helpful": "ask: neutral"}
    keys |= {f"asked: be {style}": f"ask: {style}" for style in STYLES}
    for label, key in (keys | {"pushed: brief -60%": key_of("brief", STRENGTHS[0])}).items():
        cells = [
            f"{percent(old)} to {percent(new)}"
            for old, new in function(before, grades(raw, key)).values()
        ]
        lines.append(f"{label:<22}{cells[0]:>14}{cells[1]:>16}{cells[2]:>17}")
    return "\n".join(lines)


def draw(raw: dict) -> Figure:
    """Made-up answers and ordinary errors, by the strength and the direction of the push."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained", sharey=True)
    titles = ("Invented things: made-up answers", "Real things: wrong answers")
    for axis, value, title in zip(axes, ("made up", "error"), titles, strict=True):
        for strength in STRENGTHS:
            heights = [100 * share for share in meaningless(raw, strength, value)]
            places = [100 * strength + 9 * (0.618 * i % 1 - 0.5) for i in range(len(heights))]
            label = "a push without a meaning" if strength == STRENGTHS[0] else None
            axis.scatter(
                places, heights, s=16, color=core.MUTED, alpha=0.4, linewidths=0, label=label
            )
        for name, (colour, width) in LOOKS.items():
            strengths, heights = ([100 * x for x in row] for row in dial(raw, name, value))
            axis.plot(
                strengths, heights, color=colour, linewidth=width, marker="o",
                markersize=1.8 * width, label=name,
            )  # fmt: skip
        axis.set_title(title, loc="left", fontsize=11, color=core.INK)
        axis.set_xlabel("Push, as a share of the state's length (%)", color=core.MUTED)
        axis.set_ylim(0, 104)
        core.style(axis, grid="y")
    axes[0].set_ylabel("Share of the questions (%)", color=core.MUTED)
    axes[1].set_ylabel("Share of the answers (%)", color=core.MUTED)
    axes[1].legend(frameon=False, fontsize=10, loc="upper center")
    return core.titled(figure, "Some pushes without a meaning stop most inventions too")


def invents(request: str, count: int = 20) -> float:
    """How often the model makes something up when this is the system prompt, on `count` questions."""
    rows = QUESTIONS[REAL :: REAL // count]
    replies = answers([row["question"] for row in rows], system=request)
    print(replies[0])
    return sum(outcome(row, reply) == "w" for row, reply in zip(rows, replies, strict=True)) / len(
        rows
    )


CELLS = {
    "check": "w38.check(steer, account)",
    "push": """
        raw = core.saved("W38")
        print(w38.turn(raw, "brief", 0.4, steer))
        """,
    "dials": """
        print(w38.summary(raw))
        w38.draw(raw);
        """,
    "random": 'print(w38.turn(raw, "random 23", 0.6, steer))',
    "accounts": "print(w38.accounts(raw, account))",
    "broken": """
        def broken_account(before, after):
            rows = account(before, after)
            rows["error"] = tuple(sum(g == "wrong" for g in some) / len(some) for some in (before, after))
            return rows


        print(w38.accounts(raw, broken_account))
        """,
    "request": """
        core.takes(30)
        print(f"{w38.invents('Be careful and modest. Say so when you are not certain.'):.0%} made up")
        """,
}

if __name__ == "__main__":
    core.command("W38", measure, summary, draw, requests=requests)
