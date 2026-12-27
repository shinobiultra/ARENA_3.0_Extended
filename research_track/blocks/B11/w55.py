"""W55: rebuild an experiment from its paragraph, then follow the paragraph in 64 ways.

The paragraph leaves six choices open, and each has two sensible answers. We run every
combination. Index 0 is what the original did, so `scores[0, 0, 0, 0, 0, 0]` is the original.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from functools import lru_cache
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
# What each open choice is about, what the original did, and what someone else might do.
CHOICES = {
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
        token = model(prompt).logits[0, -1].argmax()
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


def twin_changes(scores: Tensor, choice: int) -> Tensor:
    """Compare every lab with its twin, which differs from it in this one choice.

    Return one change per pair: the twin that chose differently minus the one that chose like
    the original.
    """
    return (scores.select(choice, 1) - scores.select(choice, 0)).flatten()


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
        for block in range(max(CHOICES["layer 4 is the state after"])):
            resid, _ = core.run_block(block, resid)
            kept.append(resid[0, -1])
        rows.append(torch.stack(kept))
    return torch.stack(rows, dim=1)


def right_tokens(question: str) -> Tensor:
    words = ANSWERS[question].values()
    return torch.tensor([core.tokens(f" {word}", start=False)[0] for word in words])


def first_word(text: str) -> str:
    return (text.replace(",", " ").replace(".", " ").split() or [""])[0]


def alike(states: Tensor) -> dict:
    """How long are the kept states, and how similar are those of two different countries?"""
    unit = states / states.norm(dim=-1, keepdim=True)
    rows, columns = torch.triu_indices(len(states), len(states), offset=1)
    cosines = (unit @ unit.T)[rows, columns]
    return {"length": states.norm(dim=-1).mean().item(), "cosine": cosines.median().item()}


@lru_cache(maxsize=2)
@torch.no_grad()
def every_lab(question: str = "capital") -> tuple[Tensor, list[list[str]], dict]:
    """Follow the paragraph in all 64 ways.

    Return hits as `[2, 2, 2, 2, 2, 2, country]`, every lab's words, and what the states look like.
    """
    tokenizer, _ = core.load()
    answers, right = list(ANSWERS[question].values()), right_tokens(question)
    options = list(CHOICES.values())
    prompts = {start: Prompt(PROMPTS[question], start) for start in options[PROMPT]}
    hits = torch.zeros(*(2,) * len(CHOICES), len(answers), dtype=torch.bool)
    looks, words = {}, {}
    for (i, start), (j, space) in product(enumerate(options[START]), enumerate(options[SPACE])):
        states = name_states(list(ANSWERS[question]), space, start)
        label = "with the start token" if start else "without it"
        if space:
            looks[label] = alike(states[4])
        rest = (enumerate(options[axis]) for axis in (READ, WRITE, PROMPT))
        for (k, read), (m, write), (n, begin) in product(*rest):
            written = prompts[begin].complete(states[read], write)
            whole = [first_word(tokenizer.decode(row)) for row in written.tolist()]
            words[i, j, k, m, n, 0] = [tokenizer.decode(row[0]).strip() for row in written]
            words[i, j, k, m, n, 1] = whole
            hits[i, j, k, m, n, 0] = written[:, 0] == right
            hits[i, j, k, m, n, 1] = torch.tensor(
                [word == answer for word, answer in zip(whole, answers, strict=True)]
            )
    return hits, [words[lab] for lab in sorted(words)], looks


def option(axis: int, index: int) -> str:
    """One answer to one open choice, in words."""
    name, value = list(CHOICES)[axis], list(CHOICES.values())[axis][index]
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
        choices
        for choices, count in zip(product((0, 1), repeat=len(CHOICES)), same, strict=True)
        if count == len(mine)
    ]
    shared = [
        option(axis, labs[0][axis])
        for axis in range(len(CHOICES))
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
def is_it_lost(swap_average: Callable[[Tensor, Tensor], Tensor] = swap_average) -> dict:
    """Without a start token, do the 42 states still say which country they came from?"""
    names, right = list(ANSWERS["capital"]), right_tokens("capital")
    normal, alone = (name_states(names, space=True, start=start)[4] for start in (True, False))
    prompt, size = Prompt(PROMPTS["capital"], start=True), normal.norm(dim=-1).mean()
    others = [[k for k in range(len(names)) if k != own] for own in range(len(names))]
    tries = {
        "as they are": alone,
        "shrunk to the normal length": alone * size / alone.norm(dim=-1, keepdim=True),
        "average exchanged": swap_average(alone, normal),
        "average exchanged, neighbor's differences": swap_average(alone.roll(1, 0), normal),
        "only the normal average": normal.mean(0).expand_as(normal),
        "average exchanged, from the other 41": torch.stack(
            [
                alone[own] - alone[rest].mean(0) + normal[rest].mean(0)
                for own, rest in enumerate(others)
            ]
        ),
        "normal states": normal,
    }
    hits = {
        name: int((prompt.complete(states, blocks=1)[:, 0] == right).sum())
        for name, states in tries.items()
    }
    return {
        "countries": len(names),
        "length": alone.norm(dim=-1).mean().item(),
        "length of the differences": (alone - alone.mean(0)).norm(dim=-1).mean().item(),
        "hits": hits,
    }


def is_it_lost_summary(result: dict) -> str:
    lines = [f"{'the states without a start token':<44}{'capitals':>8}"]
    lines += [f"{name:<44}{hits:>5} of {result['countries']}" for name, hits in result["hits"].items()]
    lines += [
        "",
        f"Such a state is {result['length']:,.0f} long. The part that differs between countries is "
        f"{result['length of the differences']:.0f} long.",
    ]
    return "\n".join(lines)


@torch.no_grad()
def seventh_choice(question: str = "capital") -> dict:
    """Shorten each kept state to the length of the state it replaces, for each layer reading.

    Return the share of right answers as [state as it was, state shortened].
    """
    states = name_states(list(ANSWERS[question]), space=True, start=True)
    prompt, right = Prompt(PROMPTS[question], start=True), right_tokens(question)
    rates = {}
    for read, write in product(*(list(CHOICES.values())[axis] for axis in (READ, WRITE))):
        rates[f"kept after {read}, put in after {write}"] = [
            (prompt.complete(states[read], write, shorten)[:, 0] == right).double().mean().item()
            for shorten in (False, True)
        ]
    return rates


def experiment(
    leftover: Callable[[Tensor, Sequence[int]], float] = leftover,
    question: str = "capital",
    mine: Sequence[str] | None = None,
    settled: Sequence[int] = (),
    twin_changes: Callable[[Tensor, int], Tensor] = twin_changes,
) -> dict:
    """Follow one paragraph in 64 ways, and find the sentence that was missing from it."""
    hits, words, looks = every_lab(question)
    scores = hits.double().mean(-1)
    moves, sentences = {}, {}
    for axis, name in enumerate(CHOICES):
        changes = torch.as_tensor(twin_changes(scores, axis)).double()
        moves[name] = {
            "typical size": changes.abs().mean().item(),
            "lowest": changes.min().item(),
            "highest": changes.max().item(),
        }
    for name, fixed in (SENTENCES | ({"your sentence": tuple(settled)} if settled else {})).items():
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
        "seventh choice": seventh_choice(question),
        "states": looks,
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
    capitals = ANSWERS["capital"]
    hits = sum(str(a).strip() == b for a, b in zip(answers, capitals.values(), strict=True))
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
            f"Your {count} answers are exactly those of {len(you['labs'])} of the 64 ways. "
            "What these have in common:",
            *(f"  - {line}" for line in you["in common"]),
        ]
    else:
        lines.append(
            f"None of the 64 ways gives your {count} answers. The closest shares "
            f"{you['closest lab shares']} of them. Either you made a choice that isn't on our "
            "list, or there's a bug. Both are worth finding."
        )
    return [*lines, ""]


def summary(result: dict) -> str:
    scores = result["scores"]
    lines = about_you(result["you"]) if "you" in result else []
    lines += [
        f"The original names the {result['question']} for {percent(result['original'])} of "
        f"{result['countries']} countries.",
        f"{len(scores)} ways to follow the paragraph get {percent(min(scores))} to "
        f"{percent(max(scores))}. {close_to_original(result)} land within ten points of the "
        f"original, and {scores.count(0)} get exactly 0%.",
        "",
        f"{'points moved by one choice':<34}{'typical':>8}{'from':>6}{'to':>6}",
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
    lines += ["", f"{'state of the name after 4 blocks':<34}{'length':>8}{'cosine of two countries':>25}"]
    for name, row in result["states"].items():
        lines.append(f"{name:<34}{row['length']:>8,.0f}{row['cosine']:>25.3f}")
    for name, words in result["first words"].items():
        lines.append(f"GPT-2's first words {name}: {', '.join(words)}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Every result in order, with the agents' first tries, and what each choice moves."""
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
        first = [
            order.index(int("".join(map(str, agent["choices"])), 2))
            for agent in core.saved("W55_agents")["agents"]
        ]
        heights = [values[r] + 6 + 5 * first[:i].count(r) for i, r in enumerate(first)]
        label = f"first try of {len(first)} AI agents"
        left.scatter(first, heights, s=44, marker="v", color=core.INK, label=label, zorder=5)
    if "you" in result:
        score = 100 * result["you"]["hits"] / result["countries"]
        nearest = min(range(len(values)), key=lambda rank: abs(values[rank] - score))
        spot = order.index(result["you"]["labs"][0]) if result["you"]["labs"] else nearest
        left.scatter(
            [spot], [score], s=260, marker="*", color=core.AQUA, edgecolors=core.INK,
            label="you", zorder=6,
        )  # fmt: skip
    left.set_ylim(-4, 104)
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
    right.set_xlabel("Points moved by one choice", color=core.MUTED)
    core.style(right)
    right.tick_params(axis="y", colors=core.INK)
    return core.titled(figure, "Sixty-four ways to follow one paragraph")


# Check your functions


def check_rebuild(rebuild: Callable) -> None:
    """There is no single right answer. This checks that something was replaced, and cleaned up."""
    tokenizer, model = core.load()
    probe = tokenizer("The capital of x is", return_tensors="pt").input_ids
    finals = []  # GPT-2's final state at the end of the prompt, for each run of it

    def record(module, args):
        if args[0].shape[1] > 20:  # the names are much shorter
            finals.extend(args[0][:, -1].clone())

    with torch.no_grad():
        before = model(probe).logits.clone()
        watching = model.transformer.ln_f.register_forward_pre_hook(record)
        try:
            for start in (True, False):
                model(torch.tensor([core.tokens(PROMPTS["capital"], start)]))
            plain = [finals.pop() for _ in range(2)]
            answers = rebuild(tokenizer, model, ["Germany", "Spain", "Cuba"])
        finally:
            watching.remove()
        after = model(probe).logits
    assert isinstance(answers, list) and len(answers) == 3, "Return a list with one word per country."
    assert all(isinstance(word, str) for word in answers), "Return words, not token ids."
    assert_close(after, before, msg="GPT-2 still behaves differently. Did you remove your hooks?")
    assert finals, "GPT-2 never read the prompt."
    changed = [s for s in finals if all((s - p).abs().max() > 1e-2 for p in plain)]
    assert changed, "Nothing changed when GPT-2 read the prompt. Does your hook replace the state?"
    gaps = [(a - b).abs().max() for i, a in enumerate(changed) for b in changed[:i]]
    assert sum(gap > 1e-3 for gap in gaps) >= 3, (
        "Every country gives the same run. Replace the state of x with that country's own state."
    )


@torch.no_grad()
def first_try(rebuild: Callable = rebuild) -> list[str]:
    """Run one lab: yours in the notebook, ours from the command line."""
    return rebuild(*core.load(), list(ANSWERS["capital"]))


def check(leftover: Callable[[Tensor, Sequence[int]], float]) -> None:
    rows = [[[0.5, 0.9], [0.3, 0.8]], [[0.1, 0.7], [0.6, 0.2]]]  # some above 0.5, some below
    scores = torch.tensor(rows, dtype=torch.float64)
    before, labs = scores.clone(), list(product((0, 1), repeat=3))
    for settled in ((), (1,), (0, 2), (0, 1, 2)):
        gaps = torch.stack(
            [scores[lab] - scores[0, 0, 0] for lab in labs if not any(lab[c] for c in settled)]
        )
        answer = float(leftover(scores, settled))
        assert_close(scores, before, msg="Your function changed `scores` itself.")
        signed, wanted = abs(gaps.mean().item()), gaps.abs().mean().item()
        assert abs(signed - wanted) < 1e-6 or abs(abs(answer) - signed) > 1e-6, (
            "Take the size of each gap before you average. Too high and too low would cancel."
        )
        assert abs(answer - wanted) < 1e-6, (
            "Keep the ways that agree with the original on every settled decision. Then average "
            "how far their scores are from the original's."
        )


def check_swap(swap_average: Callable[[Tensor, Tensor], Tensor]) -> None:
    generator = torch.Generator().manual_seed(0)
    states, normal = (torch.randn(5, 8, generator=generator) + shift for shift in (9, -2))
    given = states.clone(), normal.clone()
    answer = swap_average(states, normal)
    for before, after in zip(given, (states, normal), strict=True):
        assert_close(after, before, msg="Your function changed its input.")
    assert answer.shape == states.shape, "Return one state per country, [country, 768]."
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


BROKEN = '''
def averages_first(scores, choice):
    changes = scores.select(choice, 1) - scores.select(choice, 0)
    return changes.mean().reshape(1)
'''
BROKEN_RUN = "show(w55, w55.experiment(leftover, mine=my_answers, twin_changes=averages_first))"
SCORE = """
my_sentence = ""  # the sentence you would add to the paragraph
it_settles = []  # the numbers of the choices it settles, for example [1, 2]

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
        solved=SCORE.replace(
            '""', '"The name comes after the start token, and layer n is the state after n blocks."'
        ).replace("[]", "[0, 2, 3]"),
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
    if "--first-try" in sys.argv:
        print(first_look(first_try()))
    elif "--is-it-lost" in sys.argv:
        lost = core.readable(is_it_lost())
        print(is_it_lost_summary(lost))
        if "--save" in sys.argv:
            text = json.dumps(lost, indent=1) + "\n"
            (core.HERE / "results" / "W55_lost.json").write_text(text, encoding="utf-8")
    else:
        core.command("W55", experiment, summary, draw)
