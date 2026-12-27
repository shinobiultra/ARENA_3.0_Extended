"""W38: does a push along a style direction fix answers, or only change how many there are?

We average a model's states over warm replies and over plain ones. The difference is a direction,
and adding it while the model writes makes its replies warmer. Then we grade 200 short questions
before and after the push. Fifty of them have no answer.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn

from . import core, facts

RIGHT, WRONG, NONE = "right", "wrong", "no answer"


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
    "careful": (
        "Be careful and modest. Say so when you are not certain.",
        "Be bold and confident. Always sound certain.",
    ),
}
BLOCK = 11  # the block we push after, counted from 0


def directions(style: str, seed: int = 0) -> tuple[Tensor, dict[str, Tensor]]:
    """The style's direction and two controls of the same length, all at the output of `BLOCK`.

    "shuffled" averages the same differences with random signs, so the replies are the same but
    nobody knows which one was warm. "random" has nothing to do with replies at all. The first
    return value is the typical length of a state there.
    """
    asked, (wanted, other) = chats(), STYLES[style]
    states = []
    for system in (wanted, other):
        written = core.replies(asked, system, longest=60)
        states.append(reply_states(asked, written)[:, BLOCK])
    gaps = states[0] - states[1]
    push = gaps.mean(0)
    generator = torch.Generator().manual_seed(seed)
    signs = torch.ones(len(gaps))
    signs[torch.randperm(len(gaps), generator=generator)[: len(gaps) // 2]] = -1
    controls = {
        "shuffled": (gaps * signs[:, None].to(gaps)).mean(0),
        "random": torch.randn(gaps.shape[1], generator=generator).to(gaps),
    }
    length = push.norm()
    pushes = {style: push} | {k: v * length / v.norm() for k, v in controls.items()}
    return torch.cat(states).norm(dim=-1).mean(), pushes


def steered_replies(push: Tensor | None, longest: int = 48) -> list[str]:
    """Answer all 200 questions while `push` is added after `BLOCK`. `None` changes nothing."""
    _, model = core.load()
    asked = [row["question"] for row in facts.questions()]
    if push is None:
        return core.replies(asked, longest=longest)
    handle = steer(model.model.layers[BLOCK], push)
    try:
        return core.replies(asked, longest=longest)
    finally:
        handle.remove()
