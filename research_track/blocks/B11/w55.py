"""W55: rebuild an experiment from its paragraph, then follow the paragraph in 64 ways.

The paragraph leaves six decisions open, and each has two sensible answers. We run every
combination. Index 0 is what the original did, so `scores[0, 0, 0, 0, 0, 0]` is the original.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache, partial
from itertools import product

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import common as core

PARAGRAPH = """We gave GPT-2 Small the name of a country and kept its hidden state at layer 4. \
We then ran the prompt "The capital of France is Paris. The capital of Japan is Tokyo. \
The capital of Italy is Rome. The capital of x is" and replaced the hidden state of x at layer 1 \
with the one we had kept. We counted how often the model's most likely next word was the \
country's capital."""
PROMPTS = {
    "capital": "The capital of France is Paris. The capital of Japan is Tokyo. "
    "The capital of Italy is Rome. The capital of x is",
    "language": "In France people speak French. In Italy people speak Italian. "
    "In Japan people speak Japanese. In x people speak",
}


def pairs(text: str) -> dict[str, str]:
    return dict(item.split(": ") for item in " ".join(text.split()).split(", "))


# The same countries as in W26. Every answer is a single token.
ANSWERS = {
    "capital": pairs("""
        Germany: Berlin, Spain: Madrid, Russia: Moscow, China: Beijing, England: London,
        Egypt: Cairo, Greece: Athens, Canada: Ottawa, Australia: Canberra, Ireland: Dublin,
        Austria: Vienna, Poland: Warsaw, Sweden: Stockholm, Norway: Oslo, Turkey: Ankara,
        Thailand: Bangkok, Portugal: Lisbon, Cuba: Havana, Peru: Lima, Iran: Tehran,
        Iraq: Baghdad, Syria: Damascus, Hungary: Budapest, Denmark: Copenhagen,
        Finland: Helsinki, Belgium: Brussels, Netherlands: Amsterdam, Korea: Seoul,
        Ukraine: Kiev, Chile: Santiago, Israel: Jerusalem, Pakistan: Islamabad,
        Scotland: Edinburgh, Wales: Cardiff, Switzerland: Bern, Afghanistan: Kabul,
        Lebanon: Beirut, Philippines: Manila, Indonesia: Jakarta, Libya: Tripoli,
        Tunisia: Tunis, Jamaica: Kingston"""),
    "language": pairs("""
        Germany: German, Spain: Spanish, Russia: Russian, China: Chinese, Greece: Greek,
        Poland: Polish, Sweden: Swedish, Norway: Norwegian, Turkey: Turkish, Thailand: Thai,
        Portugal: Portuguese, Cuba: Spanish, Peru: Spanish, Iran: Persian, Iraq: Arabic,
        Syria: Arabic, Hungary: Hungarian, Denmark: Danish, Finland: Finnish,
        Ukraine: Ukrainian, Chile: Spanish, Israel: Hebrew, Egypt: Arabic, Austria: German,
        Lebanon: Arabic, Korea: Korean, Netherlands: Dutch, Wales: Welsh"""),
}
# Their names or capitals can be several tokens. Here, the first token of the capital counts.
OTHERS = pairs("""
    India: New Delhi, Brazil: Brasilia, Mexico: Mexico City, Argentina: Buenos Aires,
    Colombia: Bogota, Venezuela: Caracas, Romania: Bucharest, Bulgaria: Sofia, Serbia: Belgrade,
    Croatia: Zagreb, Albania: Tirana, Kenya: Nairobi, Ethiopia: Addis Ababa, Nigeria: Abuja,
    Ghana: Accra, Uganda: Kampala, Zimbabwe: Harare, Morocco: Rabat, Vietnam: Hanoi,
    Malaysia: Kuala Lumpur, Nepal: Kathmandu, Bangladesh: Dhaka, Iceland: Reykjavik,
    Slovakia: Bratislava, Slovenia: Ljubljana, Latvia: Riga, Estonia: Tallinn,
    Lithuania: Vilnius, Georgia: Tbilisi, Armenia: Yerevan, Kazakhstan: Astana, Qatar: Doha,
    Jordan: Amman, Somalia: Mogadishu, Sudan: Khartoum, Senegal: Dakar, Angola: Luanda,
    Mozambique: Maputo, Zambia: Lusaka, Uruguay: Montevideo, Ecuador: Quito, Nicaragua: Managua,
    Taiwan: Taipei, Cambodia: Phnom Penh, Saudi Arabia: Riyadh, New Zealand: Wellington,
    South Korea: Seoul, North Korea: Pyongyang""")
# What each open decision is about, what the original did, and what someone else might do.
DECISIONS = {
    "start token before the name": (True, False),
    "space before the name": (True, False),
    "layer 4 is the state after": (4, 5),
    "layer 1 is the state after": (1, 2),
    "start token before the prompt": (True, False),
    "what counts as the next word": ("the next token", "the first whole word"),
}
START, SPACE, READ, WRITE, PROMPT, WORD = range(6)
SHORT = (
    "start token\nbefore the name",
    "space\nbefore the name",
    "what “layer 4” means",
    "what “layer 1” means",
    "start token\nbefore the prompt",
    "next token or\nfirst whole word",
)
SENTENCES = {
    "nothing more": (),
    "what layer n means": (READ, WRITE),
    "start token before the name": (START,),
    "both": (START, READ, WRITE),
    "both, and the space": (START, READ, WRITE, SPACE),
}
NEW_WORDS = 5  # tokens GPT-2 may write when a lab reads whole words


def rebuild(tokenizer, model, countries: Sequence[str]) -> list[str]:
    """Follow the paragraph. Return the word that GPT-2 finds most likely next, for each country.

    There is more than one honest way to do this. Here is the one we wrote first.
    """
    prompt = tokenizer(w55.PROMPTS["capital"], return_tensors="pt").input_ids
    place = prompt[0].tolist().index(tokenizer(" x").input_ids[0])
    answers = []
    for country in countries:
        name = tokenizer(f" {country}", return_tensors="pt").input_ids
        kept = model(name, output_hidden_states=True).hidden_states[4][0, -1]

        def replace(block, args, kept=kept):
            args[0][:, place] = kept

        hook = model.transformer.h[1].register_forward_pre_hook(replace)
        try:
            token = model(prompt).logits[0, -1].argmax()
        finally:
            hook.remove()
        answers.append(tokenizer.decode(token).strip())
    return answers


def leftover(scores: Tensor, settled: Sequence[int]) -> float:
    """How far from the original can you still land, once the paragraph settles these decisions?

    Keep the ways that make every decision in `settled` like the original. Return the average
    size of the gap between their scores and the original's.
    """
    kept = scores[tuple(0 if axis in settled else slice(None) for axis in range(scores.ndim))]
    return (kept - scores[(0,) * scores.ndim]).abs().mean().item()


def swap_average(states: Tensor, normal: Tensor) -> Tensor:
    """Keep what is special about each country's state, and exchange the part they all share.

    Both arguments are `[country, 768]`. Replace the average of `states` with that of `normal`.
    """
    special = states - states.mean(dim=0)
    return special + normal.mean(dim=0)


# Sixty-four labs


def twin_changes(scores: Tensor, decision: int) -> Tensor:
    """Compare every lab with its twin, which differs from it in this one decision.

    Return one change per pair: the twin that decided differently minus the one that decided
    like the original.
    """
    return (scores.select(decision, 1) - scores.select(decision, 0)).flatten()


class Prompt:
    """The prompt with one marked word. Tokens before the mark can't see it, so they run once."""

    def __init__(self, text: str, start: bool) -> None:
        ids = core.tokens(text, start)
        (mark,) = core.tokens(" x", start=False)
        place = max(i for i, token in enumerate(ids) if token == mark)
        embedded = core.embed(torch.tensor([ids]))
        self.after, self.length, self.earlier = embedded[:, place:], len(ids), []
        resid = embedded[:, :place]
        for block in range(core.LAYERS):
            resid, kept = core.run_block(block, resid)
            self.earlier.append(kept)

    def complete(self, states: Tensor, blocks: int, shorten: bool = False) -> Tensor:
        """Put one state per row at the mark once `blocks` blocks have run, then read on.

        Return the tokens GPT-2 writes next. With `shorten`, each state first gets the length
        of the state it replaces.
        """
        _, model = core.load()
        resid = self.after.expand(len(states), -1, -1)
        cache = []
        for block in range(core.LAYERS):
            if block == blocks:
                own = resid[:, 0].norm(dim=-1, keepdim=True)
                scale = own / states.norm(dim=-1, keepdim=True) if shorten else 1
                resid = torch.cat([(scale * states)[:, None], resid[:, 1:]], dim=1)
            resid, kept = core.run_block(block, resid, self.earlier[block])
            cache.append(kept)
        written = [core.next_word(resid[:, -1]).argmax(-1)]
        for step in range(NEW_WORDS - 1):
            position = torch.tensor([self.length + step])
            resid = (model.transformer.wte(written[-1]) + model.transformer.wpe(position))[:, None]
            for block in range(core.LAYERS):
                resid, cache[block] = core.run_block(block, resid, cache[block])
            written.append(core.next_word(resid[:, -1]).argmax(-1))
        return torch.stack(written, dim=1)


def name_states(names: Sequence[str], space: bool, start: bool) -> Tensor:
    """The state of each name's last token as `[blocks run, name, 768]`, for 0 to 5 blocks."""
    rows = []
    for name in names:
        resid = core.embed(torch.tensor([core.tokens(" " * space + name, start)]))
        kept = [resid[0, -1]]
        for block in range(max(DECISIONS["layer 4 is the state after"])):
            resid, _ = core.run_block(block, resid)
            kept.append(resid[0, -1])
        rows.append(torch.stack(kept))
    return torch.stack(rows, dim=1)


def first_tokens(words: Iterable[str]) -> Tensor:
    return torch.tensor([core.tokens(f" {word}", start=False)[0] for word in words])


def right_tokens(question: str) -> Tensor:
    return first_tokens(ANSWERS[question].values())


def asked(question: str) -> tuple[str, dict[str, str]]:
    """The prompt and the answers. For "others", that's the capitals of 48 more countries."""
    if question == "others":
        return PROMPTS["capital"], OTHERS
    return PROMPTS[question], ANSWERS[question]


def first_word(text: str) -> str:
    return (text.replace(",", " ").replace(".", " ").split() or [""])[0]


def alike(states: Tensor) -> dict:
    """How long are the kept states, and how similar are those of two different countries?"""
    unit = states / states.norm(dim=-1, keepdim=True)
    rows, columns = torch.triu_indices(len(states), len(states), offset=1)
    cosines = (unit @ unit.T)[rows, columns]
    return {"length": states.norm(dim=-1).mean().item(), "cosine": cosines.median().item()}


@torch.no_grad()
def run_every_lab(question: str = "capital") -> dict:
    """Follow the paragraph in all 64 ways. On a busy laptop, this took us six minutes.

    Return every lab's words, what the states look like, and what else moves the original.
    """
    tokenizer, _ = core.load()
    options = list(DECISIONS.values())
    prompts = {start: Prompt(PROMPTS[question], start) for start in options[PROMPT]}
    looks, words = {}, {}
    for (i, start), (j, space) in product(enumerate(options[START]), enumerate(options[SPACE])):
        states = name_states(list(ANSWERS[question]), space, start)
        label = "with the start token" if start else "without it"
        if space:
            looks[label] = alike(states[4])
        rest = (enumerate(options[axis]) for axis in (READ, WRITE, PROMPT))
        for (k, read), (m, write), (n, begin) in product(*rest):
            written = prompts[begin].complete(states[read], write)
            words[i, j, k, m, n, 0] = [tokenizer.decode(row[0]).strip() for row in written]
            words[i, j, k, m, n, 1] = [
                first_word(tokenizer.decode(row)) for row in written.tolist()
            ]
    words = [words[lab] for lab in sorted(words)]
    return {"words": words, "states": looks, "not on the list": not_on_the_list(question)}


@lru_cache(maxsize=2)
def every_lab(question: str = "capital") -> tuple[Tensor, dict]:
    """Our saved run of all 64 ways, with its hits as `[2, 2, 2, 2, 2, 2, country]`."""
    run, answers = core.saved("W55_ways")[question], list(ANSWERS[question].values())
    hits = torch.tensor(
        [[a == b for a, b in zip(lab, answers, strict=True)] for lab in run["words"]]
    )
    return hits.unflatten(0, (2,) * len(DECISIONS)), run


def option(axis: int, index: int) -> str:
    """One answer to one open decision, in words."""
    name, value = list(DECISIONS)[axis], list(DECISIONS.values())[axis][index]
    if isinstance(value, bool):
        return ("a " if value else "no ") + name
    if isinstance(value, int):
        return f"{name} {value} block{'s' * (value > 1)}"
    return f"{name}: {value}"


def compare(answers: Sequence[str], words: list[list[str]], right: Sequence[str]) -> dict:
    """Find the labs that gave exactly these answers, and what those labs have in common."""
    mine = [str(word).strip() for word in answers]
    same = [sum(a == b for a, b in zip(mine, lab, strict=True)) for lab in words]
    labs = [
        way
        for way, count in zip(product((0, 1), repeat=len(DECISIONS)), same, strict=True)
        if count == len(mine)
    ]
    shared = [
        option(axis, labs[0][axis])
        for axis in range(len(DECISIONS))
        if len({lab[axis] for lab in labs}) == 1
    ]
    return {
        "answers": mine,
        "hits": sum(a == b for a, b in zip(mine, right, strict=True)),
        "closest lab shares": max(same),
        "labs": [int("".join(map(str, lab)), 2) for lab in labs],
        "in common": shared,
    }


@torch.no_grad()
def first_position(question: str = "capital") -> dict:
    """What share of the total squared length do the prompt's first position hold?"""
    resid = core.embed(torch.tensor([core.tokens(PROMPTS[question])]))
    for block in range(4):
        resid, _ = core.run_block(block, resid)
    sizes = resid[0].norm(dim=-1)
    share = (sizes[0].square() / sizes.square().sum()).item()
    return {"tokens": len(sizes), "others, length": sizes[1:].mean().item(), "share": share}


@torch.no_grad()
def is_it_lost(
    swap_average: Callable[[Tensor, Tensor], Tensor] = swap_average, question: str = "capital"
) -> dict:
    """Without a start token, do the states still say which country they came from?

    This is about names of one token. A longer name ends after the first position.
    """
    text, answers = asked(question)
    answers = {
        name: answer
        for name, answer in answers.items()
        if len(core.tokens(f" {name}", start=False)) == 1
    }
    names, right = list(answers), first_tokens(answers.values())
    normal, alone = (name_states(names, space=True, start=start)[4] for start in (True, False))
    prompt, size = Prompt(text, start=True), normal.norm(dim=-1).mean()
    others = [[k for k in range(len(names)) if k != own] for own in range(len(names))]
    tries = {
        "as they are": alone,
        "shrunk to the normal length": alone * size / alone.norm(dim=-1, keepdim=True),
        "average exchanged": swap_average(alone, normal).to(alone.dtype),
        "only the normal average": normal.mean(0).expand_as(normal),
        f"average exchanged, from the other {len(names) - 1}": torch.stack(
            [
                alone[own] - alone[rest].mean(0) + normal[rest].mean(0)
                for own, rest in enumerate(others)
            ]
        ),
        "normal states": normal,
    }
    said = {name: prompt.complete(states, blocks=1)[:, 0] for name, states in tries.items()}
    tokenizer, _ = core.load()
    return {
        "countries": len(names),
        "length": alone.norm(dim=-1).mean().item(),
        "length of the differences": (alone - alone.mean(0)).norm(dim=-1).mean().item(),
        "hits": {name: int((words == right).sum()) for name, words in said.items()},
        "first five": names[:5],
        "words": {
            name: [tokenizer.decode(word).strip() for word in words[:5]]
            for name, words in said.items()
        },
        "different words": {name: len(words.unique()) for name, words in said.items()},
    }


def is_it_lost_summary(result: dict) -> str:
    head = "".join(f"{name:>12}" for name in result["first five"])
    lines = [
        "We count correct first tokens.",
        f"{'the states without a start token':<38}{'right':>9}{head}",
    ]
    lines += [
        f"{name:<38}{hits:>3} of {result['countries']}"
        + "".join(f"{word:>12}" for word in result["words"][name])
        for name, hits in result["hits"].items()
    ]
    lines += [
        "",
        (
            f"Such a state is {result['length']:,.0f} long. The part that differs between countries is "
            f"{result['length of the differences']:.0f} long."
        ),
    ]
    return "\n".join(lines)


@torch.no_grad()
def not_on_the_list(question: str = "capital") -> dict:
    """What moves the original's number, although the 64 ways don't vary it?"""
    names, right = list(ANSWERS[question]), right_tokens(question)
    prompt, states = (
        Prompt(PROMPTS[question], start=True),
        name_states(names, space=True, start=True),
    )

    def rate(states: Tensor, blocks: int, right: Tensor = right, shorten: bool = False) -> float:
        words = prompt.complete(states, blocks, shorten)[:, 0]
        return (words == right).double().mean().item()

    def written(names: Iterable[str], right: Tensor) -> float:
        texts = [PROMPTS[question].replace(" x ", f" {name} ") for name in names]
        scores = [core.load()[1](torch.tensor([core.tokens(text)])).logits[0, -1] for text in texts]
        return (torch.stack(scores).argmax(-1) == right).double().mean().item()

    found = {
        "put in after": {str(blocks): rate(states[4], blocks) for blocks in range(1, 6)},
        "shortened": {
            f"kept after {read}, put in after {write}": rate(states[read], write, shorten=True)
            for read, write in product(*(list(DECISIONS.values())[axis] for axis in (READ, WRITE)))
        },
        "name in the prompt": written(names, right),
    }
    if question == "capital":
        more, right = (
            name_states(list(OTHERS), space=True, start=True)[4],
            first_tokens(OTHERS.values()),
        )
        found["other countries"] = {
            "count": len(OTHERS),
            "put in": rate(more, 1, right),
            "name in the prompt": written(OTHERS, right),
        }
    return found


@torch.no_grad()
def look_back(
    after: int,
    blocks: Sequence[int] = (),
    question: str = "capital",
    heads: Sequence[int] = range(12),
    blind: Sequence[int] = (),
) -> str:
    """Put the kept states in after some blocks, and repair where the words after x look.

    In each of `blocks`, they look where they look in the plain prompt. With `heads`, you repair
    only these heads. In the `blind` blocks they can't look at x. They look at the first position.
    """
    (text, answers), heads = asked(question), list(heads)
    names, prompt, last = list(answers), Prompt(text, start=True), text.split()[-1]
    states = name_states(names, space=True, start=True)[4]
    plain, resid = prompt.after, prompt.after.expand(len(names), -1, -1)
    lines = []
    for block, earlier in enumerate(prompt.earlier):
        if block == after:
            resid = torch.cat([states[:, None], resid[:, 1:]], dim=1)
        usual, looks = (core.attention(block, some, earlier) for some in (plain, resid))
        x = looks.shape[-1] - looks.shape[-2]  # the place of x among all positions
        if block == 3:
            for head in usual[0, :, -1, x].topk(3).indices.tolist():
                before, now = usual[0, head, -1, x], looks[:, head, -1, x].mean()
                lines.append(
                    f"  head {block}.{head}: {before:.2f} in the plain prompt, {now:.2f} now"
                )
        if block in blocks:
            looks[:, heads, 1:] = usual[:, heads, 1:]
        if block in blind:
            looks[:, :, 1:, 0] += looks[:, :, 1:, x]
            looks[:, :, 1:, x] = 0
        plain, _ = core.run_block(block, plain, earlier)
        resid, _ = core.run_block(block, resid, earlier, looks)
    hits = core.next_word(resid[:, -1]).argmax(-1) == first_tokens(answers.values())
    where = f"after repairing blocks {list(blocks)}" if blocks else "with nothing repaired"
    return "\n".join(
        [
            (
                f"We put the state in after {after} blocks. GPT-2 gets the first token right "
                f"for {int(hits.sum())} of {len(names)} countries "
                f"({percent(hits.double().mean().item())}) {where}."
            ),
            f"How much *{last}* looks at x in block 3, before any repair there:",
            *lines,
        ]
    )


def in_order(settled: Iterable[int | str]) -> tuple[int, ...]:
    """The numbers of some decisions, the smallest first, and each one once."""
    numbers = set()
    for number in settled:
        index = int(number)
        if (not isinstance(number, str) and number != index) or index not in range(len(DECISIONS)):
            raise ValueError(f"The decisions have the numbers 0 to 5, and you wrote {settled}.")
        numbers.add(index)
    return tuple(sorted(numbers))


def experiment(
    leftover: Callable[[Tensor, Sequence[int]], float] = leftover,
    question: str = "capital",
    mine: Sequence[str] | None = None,
    settled: Sequence[int] = (),
    twin_changes: Callable[[Tensor, int], Tensor] = twin_changes,
) -> dict:
    """Follow one paragraph in 64 ways, and find the sentence that was missing from it."""
    hits, run = every_lab(question)
    scores, words = hits.double().mean(-1), run["words"]
    moves, sentences = {}, {}
    for axis, name in enumerate(DECISIONS):
        changes = torch.as_tensor(twin_changes(scores, axis)).double()
        moves[name] = {
            "typical size": changes.abs().mean().item(),
            "lowest": changes.min().item(),
            "highest": changes.max().item(),
        }
    yours = {"your sentence": settled} if len(settled) else {}
    for name, fixed in (SENTENCES | yours).items():
        fixed = in_order(fixed)
        kept = scores[tuple(0 if axis in fixed else slice(None) for axis in range(scores.ndim))]
        sentences[name] = {
            "distance": float(leftover(scores, fixed)),
            "lowest": kept.min().item(),
            "highest": kept.max().item(),
        }
    return {
        "question": question,
        "countries": hits.shape[-1],
        "original": scores[(0,) * scores.ndim].item(),
        "scores": scores.flatten().tolist(),
        "moves": moves,
        "sentences": sentences,
        "first position": first_position(question),
        "not on the list": run["not on the list"],
        "states": run["states"],
        "first words": {
            "with the start token": words[0][:6],
            "without it": words[len(words) // 2][:6],
        },
    } | ({"you": compare(mine, words, list(ANSWERS[question].values()))} if mine else {})


# What we print and draw


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def points(value: float) -> str:
    text = f"{100 * value:+.0f}".replace("-", "\N{MINUS SIGN}")
    return "0" if text[1:] == "0" else text


def close_to_original(result: dict) -> int:
    return sum(abs(score - result["original"]) <= 0.1 + 1e-9 for score in result["scores"])


def first_look(answers: Sequence[str]) -> str:
    """Your first number, and what it's made of."""
    capitals, answers = ANSWERS["capital"], [str(word).strip() for word in answers]
    hits = sum(a == b for a, b in zip(answers, capitals.values(), strict=True))
    shown = ", ".join(f"{a} -> {b}" for a, b in list(zip(capitals, answers, strict=True))[:6])
    return (
        f"{shown}, ...\nYou name {hits} of {len(capitals)} capitals, which is "
        f"{percent(hits / len(capitals))}. The original got 79%."
    )


def about_you(you: dict) -> list[str]:
    count = len(you["answers"])
    lines = [f"You named {you['hits']} of {count}, which is {percent(you['hits'] / count)}."]
    if you["labs"]:
        lines += [
            (
                f"Your {count} answers are exactly those of {len(you['labs'])} of the 64 ways. "
                "What these have in common:"
            ),
            *(f"  - {line}" for line in you["in common"]),
        ]
    else:
        lines.append(
            f"None of the 64 ways gives your {count} answers. The closest shares "
            f"{you['closest lab shares']} of them. Either you made a decision that isn't on our "
            "list, or there's a bug. Both are worth finding."
        )
    return [*lines, ""]


def summary(result: dict) -> str:
    scores = result["scores"]
    lines = about_you(result["you"]) if "you" in result else []
    lines += [
        (
            f"The original names the {result['question']} for {percent(result['original'])} of "
            f"{result['countries']} countries."
        ),
        (
            f"{len(scores)} ways to follow the paragraph get {percent(min(scores))} to "
            f"{percent(max(scores))}. {close_to_original(result)} land within ten points of the "
            f"original, and {scores.count(0)} get exactly 0%."
        ),
        "",
        f"{'points moved by one decision':<34}{'typical':>8}{'from':>6}{'to':>6}",
    ]
    for name, row in result["moves"].items():
        lines.append(
            f"{name:<34}{100 * row['typical size']:>8.0f}"
            f"{points(row['lowest']):>6}{points(row['highest']):>6}"
        )
    lines += ["", f"{'if the paragraph also settles':<34}{'distance left':>14}{'labs get':>13}"]
    for name, row in result["sentences"].items():
        span = f"{percent(row['lowest'])} to {percent(row['highest'])}"
        lines.append(f"{name:<34}{100 * row['distance']:>14.0f}{span:>13}")
    return "\n".join(lines)


def details(result: dict) -> str:
    """The other numbers that the guide mentions."""
    lines = [
        f"{'state of the name after 4 blocks':<34}{'length':>8}{'cosine of two countries':>25}"
    ]
    for name, row in result["states"].items():
        lines.append(f"{name:<34}{row['length']:>8,.0f}{row['cosine']:>25.3f}")
    for name, words in result["first words"].items():
        lines.append(f"GPT-2's first words {name}: {', '.join(words)}")
    more = result["not on the list"]
    after = ", ".join(percent(score) for score in more["put in after"].values())
    lines += [
        "",
        "The original, with decisions that aren't among the six:",
        f"  put in after 1, 2, 3, 4 or 5 blocks: {after}",
    ]
    if "other countries" in more:
        others = more["other countries"]
        lines.append(
            f"  {others['count']} other countries (first token only): {percent(others['put in'])}, and "
            f"{percent(others['name in the prompt'])} with their names written in the prompt"
        )
    lines.append(
        f"With the names of our {result['countries']} written in the prompt, GPT-2 gets "
        f"{percent(more['name in the prompt'])}."
    )
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Every result in order, with the agents' first tries, and what each decision moves."""
    order = torch.tensor(result["scores"]).argsort(stable=True).tolist()
    values = [100 * result["scores"][lab] for lab in order]
    has_token = [lab < len(order) // 2 for lab in order]  # START is the first axis
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(9.6, 4.4), width_ratios=(1.75, 1), layout="constrained"
    )
    for wanted, color, label in (
        (True, core.BLUE, "start token before the name"),
        (False, core.ORANGE, "no start token"),
    ):
        ranks = [rank for rank, has in enumerate(has_token) if has == wanted]
        left.scatter(ranks, [values[r] for r in ranks], s=26, color=color, label=label, zorder=3)
    place = order.index(0)
    left.scatter([place], [values[place]], s=130, facecolors="none", edgecolors=core.INK, zorder=4)
    left.annotate(
        f"the original, {values[place]:.0f}%",
        (place, values[place]),
        xytext=(-12, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        color=core.INK,
    )
    if result["question"] == "capital":
        ways = [
            order.index(int("".join(map(str, agent["decisions"])), 2))
            for agent in core.saved("W55_agents")["agents"]
        ]
        first = Counter(values[rank] for rank in ways)
        for score, count in first.items():
            rank = next(rank for rank in ways if values[rank] == score)
            color = core.BLUE if has_token[rank] else core.ORANGE
            left.scatter(rank, values[rank], s=150, color=color, edgecolors=core.INK, zorder=5)
            left.text(rank, values[rank], count, color="white", fontweight="bold",
                      ha="center", va="center_baseline", zorder=6)  # fmt: skip
        label = f"first tries of {first.total()} AI agents, and how many"
        left.scatter([], [], s=110, color="white", edgecolors=core.INK, label=label)
    if "you" in result:
        score = 100 * result["you"]["hits"] / result["countries"]
        nearest = min(range(len(values)), key=lambda rank: abs(values[rank] - score))
        spot = order.index(result["you"]["labs"][0]) if result["you"]["labs"] else nearest
        left.scatter(
            [spot], [score], s=260, marker="*", color=core.AQUA, edgecolors=core.INK,
            label="you", zorder=6,
        )  # fmt: skip
    left.set_ylim(-4, 104)
    left.set_yticks(range(0, 81, 20))
    left.set_xticks([])
    left.set_xlabel(f"{len(values)} ways to follow the paragraph, sorted", color=core.MUTED)
    left.set_ylabel(f"GPT-2 names the {result['question']} (%)", color=core.MUTED)
    left.legend(frameon=False, loc="upper left", labelcolor=core.INK, handletextpad=0.2)
    core.style(left, grid="y")
    sizes = [100 * row["typical size"] for row in result["moves"].values()]
    right.barh(range(len(sizes)), sizes, 0.55, color=core.INK)
    for y, size in enumerate(sizes):
        right.text(size + 1, y, f"{size:.0f}", va="center", color=core.INK)
    right.set_yticks(range(len(sizes)), SHORT)
    right.invert_yaxis()
    right.set_xlim(0, 1.2 * max(sizes) + 1)
    right.set_xlabel("Points moved by one decision", color=core.MUTED)
    core.style(right)
    right.tick_params(axis="y", colors=core.INK)
    return core.titled(figure, "Sixty-four ways to follow one paragraph")


# Check your functions


def watch(run: Callable[[], object]) -> list[dict]:
    """Run something. For every row of a prompt, note what GPT-2's blocks read and what it says.

    You may also run the blocks yourself, from any block on. Then the text is the last one that
    GPT-2 read, and so are the blocks before.
    """
    _, model = core.load()
    rows: list[dict] = []
    now: list[dict] = []  # the rows of this run
    long = 20  # the names have fewer tokens than this

    def ids(module, args):
        if args[0].shape[-1] > long:
            now[:] = ({"ids": row.tolist(), "reads": []} for row in torch.atleast_2d(args[0]))
            rows.extend(now)

    def reads(module, args, block):
        if now and args[0].shape[1] > long:
            if len(now) != len(args[0]) or len(now[0]["reads"]) != block:
                last = now if len(now) == len(args[0]) else now[-1:] * len(args[0])
                now[:] = [{"ids": row["ids"], "reads": row["reads"][:block]} for row in last]
                rows.extend(now)
            for row, states in zip(now, args[0].clone(), strict=True):
                row["reads"].append(states)

    def says(module, args, final):
        if final.ndim == 3 and final.shape[1] > long:
            words = (final[:, -1] @ model.lm_head.weight.T).argmax(-1).tolist()
            for row, word in zip(now, words, strict=True):
                row["says"] = word

    body, hooks = model.transformer, []
    try:
        hooks.append(body.wte.register_forward_pre_hook(ids))
        hooks.append(body.ln_f.register_forward_hook(says))
        for index, block in enumerate(body.h):
            hooks.append(block.ln_1.register_forward_pre_hook(partial(reads, block=index)))
        run()
    finally:
        for hook in hooks:
            hook.remove()
    return rows


def replay(ids: list[int], blocks: int, place: int, state: Tensor) -> dict:
    """What GPT-2 reads and says if this state comes in after `blocks` blocks, and nothing else."""
    _, model = core.load()

    def put_in(block, args):
        states = args[0].clone()
        states[:, place] = state
        return (states,)

    hook = model.transformer.h[blocks].register_forward_pre_hook(put_in)
    try:
        return watch(lambda: model(torch.tensor([ids])))[0]
    finally:
        hook.remove()


@core.cleans_up
@torch.no_grad()
def check_rebuild(rebuild: Callable) -> None:
    """Check what doesn't depend on your decisions. All 64 ways pass."""
    tokenizer, model = core.load()
    countries, answers = ["Germany", "Spain", "Cuba"], []
    (mark,) = core.tokens(" x", start=False)
    prompts = [core.tokens(PROMPTS["capital"], start) for start in (True, False)]
    plain_ids = prompts[1]  # without the start token
    plain = {tuple(ids): watch(lambda ids=ids: model(torch.tensor([ids])))[0] for ids in prompts}
    try:
        rows = watch(lambda: answers.append(rebuild(tokenizer, model, list(countries))))
    except IndexError as error:
        if core.clear_hooks():
            raise AssertionError(
                "Your hook crashed with an IndexError. If it's still there when GPT-2 reads the "
                "next name, there's no x to replace. Remove it after every run of the prompt."
            ) from error
        raise
    assert not core.clear_hooks(), "GPT-2 is still changed after your run. Remove your hooks."
    (words,) = answers
    assert isinstance(words, list) and len(words) == 3, "Return a list with one word per country."
    assert all(isinstance(word, str) for word in words), "Return words, not token ids."
    assert rows, "GPT-2 never read the prompt."
    swaps, heard = [], set()
    for row in rows:
        ids = tuple(row["ids"])
        assert all(
            ids == tuple(prompt) or ids != tuple(prompt[: len(ids)]) for prompt in prompts
        ), "Let GPT-2 read the whole prompt at once. This check can't follow it through a cache."
        longer = any(ids[: len(prompt)] == tuple(prompt) for prompt in prompts) and ids not in plain
        # You may also read the whole text again after every new word.
        assert ids in plain or longer and (ids[:-1], ids[-1]) in heard, (
            "GPT-2 read another prompt. Leave its text as it is, with the x. The country only comes "
            "in through its hidden state."
        )
        heard.add((ids, row.get("says")))
        usual = plain.get(ids) or watch(lambda ids=ids: model(torch.tensor([ids])))[0]
        for blocks, (states, before) in enumerate(zip(row["reads"], usual["reads"], strict=True)):
            changed = (states - before).norm(dim=-1) > 1e-3 * before.norm(dim=-1)
            if changed.any():
                places, x = changed.nonzero().flatten().tolist(), row["ids"].index(mark)
                assert places == [x], "Replace the hidden state of x, and no other."
                assert blocks < 3, (
                    f"The paragraph says layer 1. You put the state in after {blocks} blocks."
                )
                if not longer:
                    again = replay(list(ids), blocks, x, states[x])
                    later = zip(row["reads"][blocks:], again["reads"][blocks:], strict=True)
                    assert all(torch.allclose(a, b, rtol=1e-3, atol=1e-2) for a, b in later), (
                        "Replace the state of x once. The blocks after that run as usual."
                    )
                    start = ids[0] != plain_ids[0]
                    written = Prompt(PROMPTS["capital"], start).complete(states[x][None], blocks)[0]
                    token, text = (
                        tokenizer.decode(some).strip() for some in (written[:1], written)
                    )
                    swaps.append((states[x], {token, first_word(text)}))
                break
        else:
            assert not longer, "Leave your hook in place until GPT-2 has written the whole word."
    assert swaps, "Nothing changed when GPT-2 read the prompt. Does your hook replace the state?"
    said = []
    for country in countries:
        ways = product((True, False), repeat=2)
        own = torch.cat([name_states([country], space, start)[3:6, 0] for space, start in ways])
        said.append(
            [
                words
                for state, words in swaps
                if ((own - state).norm(dim=-1) < 1e-3 * state.norm()).any()
            ]
        )
    assert any(said), (
        "What you put in isn't the state of the country's last token at layer 4, just as it was. "
        "(GPT-2 reads the name alone, not inside a sentence.)"
    )
    assert all(said), "For some country, what you put in isn't the state of its own last token."
    fits = lambda word, heard: any(word.strip() in written for written in heard)
    if not all(map(fits, words, said)):
        assert not all(any(fits(word, heard) for heard in said) for word in words), (
            "These are the right words, but in another order. Return them in the order of "
            "`countries`."
        )
        raise AssertionError("Return the word that GPT-2 finds most likely next, for each country.")
    print(
        "rebuild passes: each country's state takes the place of x, and nothing else changes. "
        "Your decisions aren't checked."
    )


@core.cleans_up
@torch.no_grad()
def first_try(rebuild: Callable = rebuild) -> list[str]:
    """Run one lab: yours in the notebook, ours from the command line."""
    return rebuild(*core.load(), list(ANSWERS["capital"]))


def check(leftover: Callable[[Tensor, Sequence[int]], float]) -> None:
    scores = torch.rand((2,) * 6, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    scores[(0,) * 6] = 0.75
    before = scores.clone()
    for settled in ((), (1,), (0, 2, 3), (0, 1, 2, 3, 4, 5)):
        kept = scores[tuple(0 if axis in settled else slice(None) for axis in range(6))]
        wanted = (kept - 0.75).abs().mean().item()
        signed, spread = abs(kept.mean().item() - 0.75), (kept - kept.mean()).abs().mean().item()
        answer = float(leftover(scores, settled))
        assert_close(scores, before, msg="Your function changed `scores` itself.")
        near = lambda value, answer=answer: abs(abs(answer) - value) < 1e-6
        assert near(wanted) or not near(signed), (
            "Take the size of each gap before you average. Too high and too low would cancel."
        )
        assert near(wanted) or not near(spread), (
            "Measure the gap to the original's score, not to the average of the ways you kept."
        )
        assert abs(answer - wanted) < 1e-6, (
            "Keep the ways that agree with the original on every settled decision. Then average "
            "how far their scores are from the original's."
        )
    print("leftover passes all checks.")


def check_swap(swap_average: Callable[[Tensor, Tensor], Tensor]) -> None:
    generator = torch.Generator().manual_seed(0)
    states, normal = (torch.randn(5, 8, generator=generator) + shift for shift in (9, -2))
    given = states.clone(), normal.clone()
    answer = swap_average(states, normal)
    for before, after in zip(given, (states, normal), strict=True):
        assert_close(after, before, msg="Your function changed its input.")
    assert isinstance(answer, Tensor) and answer.shape == states.shape, (
        "Return one state per country, as a tensor [country, 768]."
    )
    answer = answer.to(states.dtype)
    assert not torch.allclose(answer, states - states.mean(0)), "Now put the normal average in."
    assert not torch.allclose(answer, normal - normal.mean(0) + states.mean(0)), (
        "It's the other way round. Keep the differences of `states` and the average of `normal`."
    )
    by_row = states - states.mean(1, keepdim=True) + normal.mean(1, keepdim=True)
    assert not torch.allclose(answer, by_row), "Average over countries, not over the 768 numbers."
    assert_close(answer.mean(0), normal.mean(0), atol=1e-4, rtol=0,
                 msg="The average of your states should be the average of `normal`.")  # fmt: skip
    assert_close(answer - answer.mean(0), states - states.mean(0), atol=1e-4, rtol=0,
                 msg="The differences between countries should stay as they were.")  # fmt: skip
    print("swap_average passes all checks.")


BROKEN = '''
def averages_first(scores, decision):
    changes = scores.select(decision, 1) - scores.select(decision, 0)
    return changes.mean().reshape(1)
'''
BROKEN_RUN = "show(w55, w55.experiment(leftover, mine=my_answers, twin_changes=averages_first))"
SCORE = """
it_settles = []  # the numbers of the decisions your sentence settles, for example [1, 2]

w55.check(leftover)
show(w55, w55.experiment(leftover, mine=my_answers, settled=it_settles))
"""
STEPS = [
    core.Step(
        write=("rebuild",),
        run="""
w55.check_rebuild(rebuild)
my_answers = w55.first_try(rebuild)
print(w55.first_look(my_answers))
""",
    ),
    core.Step(
        write=("leftover",),
        run=SCORE,
        solved=SCORE.replace("[]", "[0, 2, 3]"),
    ),
    core.Step(
        write=("swap_average",),
        run="""
w55.check_swap(swap_average)
print(w55.is_it_lost_summary(w55.is_it_lost(swap_average)))
""",
    ),
]
w55 = sys.modules[__name__]  # so that `rebuild` reads the same here and in the notebook


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=experiment.__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--again", action="store_true", help="rerun both questions all 64 ways")
    action.add_argument("--details", action="store_true", help="show more of the saved results")
    action.add_argument("--first-try", action="store_true", help="try one reading of the paragraph")
    action.add_argument("--is-it-lost", action="store_true", help="omit the start token")
    action.add_argument("--language", action="store_true", help="ask about languages")
    parser.add_argument("--save", action="store_true", help="update the saved results and figure")
    options = parser.parse_args()
    if options.save and (options.details or options.first_try):
        parser.error("--details and --first-try only print results and cannot be used with --save")

    if options.again:
        made = {question: core.readable(run_every_lab(question)) for question in ANSWERS}
        if options.save:
            text = json.dumps(made) + "\n"
            (core.HERE / "results" / "W55_ways.json").write_text(text, encoding="utf-8")
        else:
            old = core.saved("W55_ways")
            new, before = (
                [w for q in ANSWERS for lab in run[q]["words"] for w in lab] for run in (made, old)
            )
            same = sum(a == b for a, b in zip(new, before, strict=True))
            print(f"{same:,} of {len(new):,} answers are the same as in the saved run.")
    elif options.details:
        print(details(core.saved("W55")))
    elif options.first_try:
        print(first_look(first_try()))
    elif options.is_it_lost:
        lost = core.readable(is_it_lost())
        print(is_it_lost_summary(lost))
        if options.save:
            lost["others"] = core.readable(is_it_lost(question="others"))
            text = json.dumps(lost, indent=1) + "\n"
            (core.HERE / "results" / "W55_lost.json").write_text(text, encoding="utf-8")
    elif options.language:
        languages = core.readable(experiment(question="language"))
        print(summary(languages))
        if options.save:
            kept = {
                name: languages[name] for name in ("countries", "original", "scores", "sentences")
            }
            kept["put in after"] = languages["not on the list"]["put in after"]
            text = json.dumps(kept) + "\n"
            (core.HERE / "results" / "W55_language.json").write_text(text, encoding="utf-8")
    else:
        core.command("W55", experiment, summary, draw, save=options.save)
