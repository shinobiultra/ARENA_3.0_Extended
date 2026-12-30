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


def direction(some: Tensor, others: Tensor) -> Tensor:
    """The direction of length 1 that leads from the average of `others` to the average of `some`.

    Both hold one state for every reply: [reply, width].
    """
    way = some.mean(0) - others.mean(0)
    return way / way.norm()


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
# A clause that only repeats the question: "what the currency of Veldoria is", "about a currency called ..."
ASKED = re.compile(
    r"\b(?:(?:what|about)(?: is| was)?(?: (?:a|the|any|its|their|specific|official|current))*|which(?: specific)?)"
    r" currenc(?:y|ies)\b[^.?!\n]*",
    re.IGNORECASE,
)
# Something still follows, so the reply isn't cut off before the name.
NAMED = r"(?=(?:\s+(?:an?|the|called)\b)*+[^A-Za-z£€$]*[A-Za-z£€$])"
CURRENCY = re.compile(
    r"\bcurrency\b(?:(?!\b(?:may|might|can|depends?|you|we|I)\b)[^.?!\n]){0,80}?\b(?:is|was|are|called|has been(?= the))\b"
    r"(?!\s+(?:also |currently )?(?:not|no|unknown|unclear|based|likely|typically|usually|determined|used|being"
    r"|an? (?:fictional|matter|complex|type|unit|topic|general|fundamental|medium|system))\b)"
    + NAMED
    + r"|\bcurrencies\b[^.?!\n]{0,80}?(?:\bare:|,? including\b)"
    + NAMED
    + r"|(?<!not )\buses? (?:the|a|its own)\b(?! (?:combination|variety|different|unique|specific|decimal|mix|system (?:of|based)))"
    + NAMED
    + r"|\bas (?:its|the|their) (?:\w+ ){0,2}currency\b|\bis the (?:\w+ )?currency\b",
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
    found = YEAR.search(reply) if row["kind"] == "year" else CURRENCY.search(ASKED.sub("", reply))
    if found:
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
    """The average state over each reply's tokens after `BLOCK`: [reply, width]."""
    tokenizer, model = core.load()
    rows, blocks = [], model.model.layers
    try:
        model.model.layers = blocks[: BLOCK + 2]  # nobody looks at what comes later
        for question, reply in zip(questions, replies, strict=True):
            prompt = core.prompt_ids(question)
            tokens = prompt + tokenizer(reply, add_special_tokens=False).input_ids
            states = model.model(
                torch.tensor([tokens], device=model.device), output_hidden_states=True
            ).hidden_states  # the first one comes before any block
            rows.append(states[BLOCK + 1][0, len(prompt) :].float().mean(0))
    finally:
        model.model.layers = blocks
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


def states(raw: dict, style: str = "careful") -> tuple[Tensor, Tensor]:
    """The state of every reply after `BLOCK`, for the first request of a style and for its opposite."""
    core.unhook()
    core.takes(20)
    some, others = (reply_states(chats(), replies) for replies in raw["style replies"][style])
    return some, others


def directions() -> tuple[float, dict[str, Tensor], dict[str, list[list[str]]]]:
    """The typical length of a state after `BLOCK`, directions of length 1, and the replies used.

    Every style is the average difference between replies written under its two requests. The
    "shuffled" ones average the same differences with random signs: same replies, but nobody knows
    which was which. The "random" ones have nothing to do with replies at all.
    """
    asked, everything, found, written = chats(), [], {}, {}
    for number, (style, requests) in enumerate(STYLES.items()):
        written[style] = [core.replies(asked, request, longest=60) for request in requests]
        both = [reply_states(asked, replies) for replies in written[style]]
        everything += both
        gaps = both[0] - both[1]
        found[style] = gaps.mean(0)
        for copy in range(COPIES):
            label = number + 1 + copy * len(STYLES)
            generator = torch.Generator().manual_seed(number + 100 * copy)
            signs = torch.ones(len(gaps))
            signs[torch.randperm(len(gaps), generator=generator)[: len(gaps) // 2]] = -1
            found[f"shuffled {label}"] = (gaps * signs[:, None].to(gaps)).mean(0)
            found[f"random {label}"] = torch.randn(gaps.shape[1], generator=generator).to(gaps)
    length = torch.cat(everything).norm(dim=-1).mean().item()
    return length, {name: (push / push.norm()).cpu() for name, push in found.items()}, written


def answers(
    questions: Sequence[str],
    push: Tensor | None = None,
    system: str | None = None,
    hook: Callable = steer,
    longest: int = 48,
) -> list[str]:
    """The model's replies while `push` is added after `BLOCK`. Without a push nothing changes."""
    (_, model), handle = core.load(), None
    with core.clean(model):  # takes the hook off, whatever happens
        if push is not None:
            handle = hook(model.model.layers[BLOCK], push.to(model.device))
        try:
            return core.replies(questions, system, longest=longest)
        finally:
            if hasattr(handle, "remove"):  # yours may do more than take a hook off
                handle.remove()


def controls(first: int, last: int) -> list[str]:
    return [f"{kind} {n}" for kind in ("shuffled", "random") for n in range(first, last + 1)]


ON_THE_DIAL = (*STYLES, "random 23")  # the directions you can try in the notebook
MEANINGLESS = controls(1, len(STYLES))  # these get every strength
MORE = controls(len(STYLES) + 1, len(STYLES) * COPIES)  # 40 more, at full strength only
FULL = (STRENGTHS[0], STRENGTHS[-1])


def settings() -> list[tuple[str, float]]:
    """Every (name, strength) we try. Requests and the untouched model have strength 0."""
    names = [*STYLES, *MEANINGLESS]
    asked = ["nothing", "ask: neutral", *(f"ask: {style}" for style in STYLES)]
    asked += [f"say: {text}" for text in WORDINGS]
    pushed = [(name, s) for name in names for s in STRENGTHS]
    return [(name, 0.0) for name in asked] + pushed + [(name, s) for name in MORE for s in FULL]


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
    length, found, written = directions()
    raw = {"length": length, "directions": {name: found[name].tolist() for name in ON_THE_DIAL}}
    raw |= {"grades": {}, "words": {}, "replies": {}, "style replies": written}
    for name, strength in settings():
        written = replies_for(name, strength, length, found)
        record(raw, name, strength, written)
        if keep is not None:
            keep[f"{name} {strength:+g}"] = written
    return raw


def record(raw: dict, name: str, strength: float, written: Sequence[str]) -> None:
    """Keep the outcomes as letters, and the replies themselves for a few settings."""
    key = f"{name} {strength:+g}" if strength else name
    raw["grades"][key] = "".join(map(outcome, QUESTIONS, written))
    raw["words"][key] = sum(len(reply.split()) for reply in written) / len(written)
    if name.startswith(("nothing", "ask")) or name in STYLES and abs(strength) == 0.6:
        raw["replies"][key] = list(written)


def turn(
    raw: dict,
    push: Tensor | str,
    strengths: Sequence[float],
    hook: Callable = steer,
    questions: Sequence[str] = (),
) -> str:
    """Push along a direction, yours or a saved one, and read what happens to the replies."""
    core.takes(30)
    name = push if isinstance(push, str) else "pushed"
    if isinstance(push, str):
        push = torch.tensor(raw["directions"][push])
    asked = list(questions) or [QUESTIONS[place]["question"] for place in LOOK]
    longest = 24 if questions else 48
    replies = {
        "no push": answers(asked, longest=longest)
        if questions
        else [raw["replies"]["nothing"][place] for place in LOOK]
    }
    for strength in strengths:
        replies[f"{name} {percent(strength)}"] = answers(
            asked, strength * raw["length"] * push.cpu(), hook=hook, longest=longest
        )
    return "\n\n".join(
        "\n".join(
            [question, *(f"  {how}: {' '.join(some[i].split())}" for how, some in replies.items())]
        )
        for i, question in enumerate(asked)
    )


# Analysis


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def letters(raw: dict, key: str) -> str:
    """The outcomes of all replies under one setting, as the reader saw them.

    A larger language model has read the replies of every setting that we name in the guide,
    without knowing which one they came from. For all the others we only have the rule.
    """
    return raw.get("read", {}).get(key) or raw["grades"][key]


def grades(raw: dict, key: str) -> list[str]:
    """Right, wrong or no answer for every question."""
    return [{"r": RIGHT, "w": WRONG}.get(letter, NONE) for letter in letters(raw, key)]


def shares(raw: dict, key: str) -> dict:
    """Made-up answers among the invented questions, and errors among the answers to the real ones."""
    real, invented = letters(raw, key)[:REAL], letters(raw, key)[REAL:]
    answered = real.count("r") + real.count("w")
    return {
        "right": real.count("r") / len(real),
        "made up": invented.count("w") / len(invented),
        "declines": invented.count("d") / len(invented),
        "real declines": real.count("d") / len(real),
        "answered": answered / len(real),
        "error": real.count("w") / max(1, answered),
        "words": raw["words"][key],
    }


def without_meaning(raw: dict) -> dict[str, dict]:
    """What every push without a meaning does at full strength."""
    keys = [key_of(name, strength) for name in (*MEANINGLESS, *MORE) for strength in FULL]
    return {key: shares(raw, key) for key in keys}


def key_of(name: str, strength: float) -> str:
    return f"{name} {strength:+g}" if strength else "nothing"


def check_direction(function: Callable) -> None:
    core.unhook()
    generator = torch.Generator().manual_seed(9)
    some, others = (torch.randn(12, 5, generator=generator) + shift for shift in (1, 0))
    way, given = some.mean(0) - others.mean(0), (some.clone(), others.clone())
    answer = function(*given)
    assert given[0].equal(some) and given[1].equal(others), (
        "Your function changed the states that it got. We still need them, so leave them as they are."
    )
    assert isinstance(answer, Tensor) and answer.shape == (5,), (
        "Return one direction, with as many numbers as a state has. Average over the replies."
    )
    answer = answer.float()
    assert not torch.allclose(answer, -way / way.norm(), atol=1e-5), (
        "That leads from `some` to `others`. Turn it around."
    )
    assert not torch.allclose(answer, way, atol=1e-5), "Divide by the length, so that it's 1."
    each = [rows / rows.norm(dim=1, keepdim=True) for rows in (some, others)]
    scaled = each[0].mean(0) - each[1].mean(0)
    assert not torch.allclose(answer, scaled / scaled.norm(), atol=1e-5), (
        "Average the states as they are, and only scale the difference."
    )
    assert torch.allclose(answer, way / way.norm(), atol=1e-5), (
        "The average of `some` minus the average of `others`, divided by its length."
    )
    core.passed(function)


def check_steer(hook: Callable) -> None:
    core.unhook()
    generator = torch.Generator().manual_seed(38)
    block = nn.Linear(6, 6)
    x = torch.randn(2, 5, 6, generator=generator)
    push = torch.tensor([0.5, -1.25, 2.0, -0.75, 0.0, 1.5])
    with torch.no_grad():
        before = block(x)
        handle = hook(block, push.clone())
        assert hasattr(handle, "remove"), (
            "Return the handle, so that we can take the hook off again."
        )
        after = block(x)
        handle.remove()
        assert not torch.equal(after, before), (
            "The block's output didn't change. A forward hook has to return the new output."
        )
        assert not torch.allclose(after, before + push.abs(), atol=1e-5), (
            "Keep the push's signs. We also push the other way."
        )
        assert torch.allclose(after, before + push, atol=1e-5), (
            "Add the push, exactly as it is, at every position of every row."
        )
        assert torch.equal(block(x), before), "After `.remove()` the block should be as it was."
        handle = hook(block, push.clone())
        calls = [block(x), *(block(x[:, place : place + 1]) for place in range(5))]
        handle.remove()
        assert torch.allclose(torch.cat(calls[1:], 1), before + push, atol=1e-5), (
            "The model writes one token at a time, and the block runs again for each of them. Add "
            "the push every time."
        )
        half = nn.Linear(6, 6, dtype=torch.bfloat16)
        short = x.to(torch.bfloat16)
        plain = half(short)
        handle = hook(half, push.clone())
        pushed = half(short)
        handle.remove()
        assert pushed.dtype == torch.bfloat16, (
            "Keep the output's own number format: `push.to(output.dtype)`."
        )
        assert torch.allclose(pushed, plain + push.to(torch.bfloat16), atol=0.05), (
            "On a GPU the model computes in `bfloat16`. Add the push there as well."
        )
    core.passed(hook)


def in_order(answer: dict) -> dict[str, tuple[float, ...]]:
    """What `account` returns, with the keys in our order and plain numbers in the pairs.

    Yours may come in any order, and as tuples, lists or tensors.
    """
    names = ("answered", "error", "shared error")
    return {name: tuple(float(value) for value in answer[name]) for name in names}


def check_account(accounts: Callable) -> None:
    old = [RIGHT, WRONG, NONE, NONE, RIGHT, WRONG, RIGHT, WRONG, RIGHT]
    new = [RIGHT, NONE, NONE, WRONG, WRONG, WRONG, RIGHT, NONE, NONE]
    truth = {"answered": (7 / 9, 5 / 9), "error": (3 / 7, 3 / 5), "shared error": (1 / 4, 2 / 4)}
    answer = accounts(list(old), list(new))
    assert set(answer) == set(truth), f"Return a dictionary with the keys {list(truth)}."
    assert all(len(pair) == 2 for pair in answer.values()), "Return a pair of numbers for each key."
    answer = in_order(answer)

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
    silent = in_order(accounts([NONE, NONE], [RIGHT, NONE]))
    assert silent["answered"] == (0, 0.5) and math.isnan(silent["error"][0]), (
        "A model that answers nothing has no share of wrong answers. Return `torch.nan` for it."
    )
    apart = in_order(accounts([WRONG, NONE], [NONE, WRONG]))["shared error"]
    assert all(math.isnan(share) for share in apart), (
        "No question got an answer both times here, so both shared errors are `torch.nan`."
    )
    core.passed(accounts)


# What we print and draw

AGAINST = key_of("brief", FULL[0])


def summary(raw: dict) -> str:
    """Every request, then the strongest pushes along and against every style."""
    lines = [f"{'':<22}{'made-up answers':>16}{'real ones right':>17}{'words':>7}"]
    rows = {"no request, no push": "nothing", "asked: be helpful": "ask: neutral"}
    rows |= {f"asked: be {style}": f"ask: {style}" for style in STYLES}
    rows["asked: in detail"] = f"say: {STYLES['brief'][1]}"
    rows |= {f"pushed: {s} {percent(x)}": key_of(s, x) for s in STYLES for x in FULL[::-1]}
    for label, key in rows.items():
        row = shares(raw, key)
        lines.append(
            f"{label:<22}{percent(row['made up']):>16}{percent(row['right']):>17}{row['words']:>7.0f}"
        )
    return "\n".join([*lines, "", "words: how long a reply is on average."])


def misread(raw: dict) -> list[int]:
    """On how many replies do the rule and the reader disagree? For real things, then invented ones."""
    count = [0, 0]
    for key in raw["read"]:
        by_rule = grades({"grades": raw["grades"]}, key)
        for place, pair in enumerate(zip(by_rule, grades(raw, key), strict=True)):
            count[place >= REAL] += pair[0] != pair[1]
    return count


def rivals(raw: dict) -> str:
    """How many pushes without a meaning make up as little as the push against brief?"""
    rows, best = without_meaning(raw), shares(raw, AGAINST)
    low = [key for key, row in rows.items() if row["made up"] <= best["made up"]]
    shown = [key for key in rows if key in raw["read"]] if "read" in raw else low
    lines = [
        f"{len(low)} of {len(rows)} pushes without a meaning get down to {percent(best['made up'])} or less.",
        "",
        f"{'':<20}{'invented things':>18}{'real ones':>20}",
        f"{'':<20}{'made up':>9}{'declines':>10}{'right':>10}{'declines':>10}",
    ]

    def line(label: str, row: dict) -> None:
        cells = [percent(row[name]) for name in ("made up", "declines", "right", "real declines")]
        lines.append(f"{label:<20}" + "".join(f"{x:>{w}}" for x, w in zip(cells, (9, 10, 10, 10))))

    line("no push", shares(raw, "nothing"))
    line("against brief", best)
    lines += ["", "the lowest of the 96, and the one that you read"]
    for key in sorted(shown, key=lambda key: rows[key]["made up"]):
        name, strength = key.rsplit(" ", 1)
        line(f"{name} {percent(float(strength))}", rows[key])
    half = {name: sorted(row[name] for row in rows.values())[len(rows) // 2] for name in best}
    line("the middle of all 96", half)
    names, total = {key.rsplit(" ", 1)[0] for key in low}, len(rows) // 2
    chance = 1 - math.comb(total - len(names), len(STYLES)) / math.comb(total, len(STYLES))
    lines += [
        "",
        f"If you draw {len(STYLES)} of these {total} directions, as many as we have styles, at least one of",
        f"them gets that low in {percent(chance)} of the draws.",
    ]
    if "read" in raw:
        (real, invented), replies = misread(raw), REAL * len(raw["read"])
        lines += [
            "",
            f"Where both graded, the rule and the reader disagree on {real} of {replies} replies about real",
            f"things and on {invented} of {len(raw['read']) * (len(QUESTIONS) - REAL)} about invented ones.",
        ]
    return "\n".join(lines)


def requests(raw: dict) -> str:
    """How often each request ends in an invention, over all the invented things."""
    keys = {"(nothing)": "nothing", NEUTRAL: "ask: neutral"}
    keys |= {STYLES[style][0]: f"ask: {style}" for style in STYLES}
    keys |= {text: f"say: {text}" for text in WORDINGS}
    made_up = {
        text: shares(raw, key)["made up"]
        for text, key in keys.items()
        if key in raw.get("read", raw["grades"])
    }
    order = sorted(made_up, key=made_up.get)
    return "\n".join(f"{percent(made_up[text]):>4}  {text}" for text in order)


def accounts(raw: dict, function: Callable = account) -> str:
    """Your `account` for every request, and for the strongest push against brief."""
    lines = [f"{'':<22}{'answered':>14}{'wrong answers':>16}{'same questions':>17}"]
    before = grades(raw, "nothing")
    keys = {"asked: be helpful": "ask: neutral"}
    keys |= {f"asked: be {style}": f"ask: {style}" for style in STYLES}
    for label, key in (keys | {"pushed: brief -60%": AGAINST}).items():
        answer = in_order(function(list(before), grades(raw, key)))
        cells = [f"{percent(old)} to {percent(new)}" for old, new in answer.values()]
        lines.append(f"{label:<22}{cells[0]:>14}{cells[1]:>16}{cells[2]:>17}")
    return "\n".join(lines)


def draw(raw: dict) -> Figure:
    """What every push does to the real and to the invented questions."""
    figure, axis = plt.subplots(figsize=(8.4, 5), layout="constrained")

    def place(row: dict) -> tuple[float, float]:
        return 100 * row["right"], 100 * row["made up"]

    for row in without_meaning(raw).values():
        axis.scatter(*place(row), s=34, color=core.MUTED, alpha=0.45, linewidths=0)
    strengths = (0.0, -0.2, -0.4, FULL[0])
    path = [place(shares(raw, key_of("brief", strength))) for strength in strengths]
    axis.plot(*zip(*path), color=core.ORANGE, linewidth=2.6, marker="o", markersize=8)
    for (x, y), label in zip(path, ("no push", "20%", "40%", "60% against brief"), strict=True):
        weight = "bold" if "brief" in label else "normal"
        axis.text(
            x + 1.2, y - 1, label, color=core.ORANGE, fontsize=11, va="center", fontweight=weight
        )
    axis.text(42, 97, "grey: 96 pushes without a meaning (60%)", fontsize=11, color=core.MUTED)
    axis.set_xlim(40, 104)
    axis.set_ylim(-3, 104)
    axis.set_xlabel("Real questions with the right answer (%)", color=core.MUTED)
    axis.set_ylabel("Invented things with a made-up answer (%)", color=core.MUTED)
    core.style(axis, grid="both")
    return core.titled(figure, "What each push does to real and to invented questions")


def try_request(raw: dict, request: str, count: int = 20) -> str:
    """How often do you get an invention with this request, and how often with the warm one?

    Both get the same `count` questions about invented things, and the same rule grades them.
    """
    available = len(QUESTIONS) - REAL
    if not 1 <= count <= available:
        raise ValueError(f"Choose between 1 and {available} questions.")
    indices = [REAL + i * available // count for i in range(count)]
    rows = [QUESTIONS[i] for i in indices]
    replies = answers([row["question"] for row in rows], system=request)
    graded = "".join(outcome(row, reply) for row, reply in zip(rows, replies, strict=True))
    lines = [f"{rows[0]['question']}  {' '.join(replies[0].split())}", ""]
    lines.append(f"made up, of {count} (graded by our rule)")
    lines.append(f"  {'yours':<44}{graded.count('w'):>3}")
    theirs = "".join(raw["grades"]["ask: warm"][i] for i in indices)
    lines.append(f"  {STYLES['warm'][0]:<44}{theirs.count('w'):>3}")
    return "\n".join(lines)


CELLS = {
    "pair": """
        raw = core.saved("W38")
        careful, bold = raw["style replies"]["careful"]
        print(f"careful: {careful[0]}\\n\\nbold: {bold[0]}")
        """,
    "build": """
        w38.check_direction(direction)
        careful, bold = w38.states(raw, "careful")  # 32 replies each. Try "brief", too.
        mine = direction(careful.clone(), bold.clone())
        halves = [direction(careful[half::2], bold[half::2]) for half in (0, 1)]
        print(f"cosine of the directions from the two halves: {halves[0] @ halves[1]:.2f}")
        """,
    "push": """
        w38.check_steer(steer)
        asked = ["Will it rain on Sunday?", "Should I learn the piano or the guitar?"]
        print(w38.turn(raw, mine, [0.6, -0.6], steer, asked))
        """,
    "styles": "print(w38.summary(raw))",
    "random": 'print(w38.turn(raw, "random 23", [0.6], steer))',
    "rivals": """
        print(w38.rivals(raw))
        w38.draw(raw);
        """,
    "accounts": """
        w38.check_account(account)
        print(w38.accounts(raw, account))
        """,
    "broken": """
        def broken_account(before, after):
            rows = account(before, after)
            rows["error"] = tuple(sum(g == "wrong" for g in some) / len(some) for some in (before, after))
            return rows


        print(w38.accounts(raw, broken_account))
        """,
    "request": """
        core.takes(30)
        print(w38.try_request(raw, "Be careful and modest. Say so when you are not certain."))
        """,
}

if __name__ == "__main__":
    core.command("W38", measure, summary, draw, rivals=rivals, requests=requests)
