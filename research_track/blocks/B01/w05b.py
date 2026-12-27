"""W05, second exercise: a score that a loop can't cheat.

We count only the words that are new, and test the score on the paragraphs of W05 and their own
beginnings, repeated. Then you write a loop that beats it:

    python -m research_track.blocks.B01.w05b --try "The bakery on the corner sells bread."

A last run collects what beats it: a sentence of ours, and texts that GPT-2 wrote while the new
score picked the best tries:

    python -m research_track.blocks.B01.w05b --loops

GPT-2's log-probabilities of our own texts are saved. `--read-texts` makes them again.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import decoders, w05
from . import gpt2_core as core
from .w04 import later

UNIT, COPIES, COUNT = w05.UNIT, w05.COPIES, w05.COUNT  # the same texts as in W05
PLAIN, WINDOW, NEW = "the usual score", "the worst 12 tokens", "new words only"
OWN_START, LOOP = "own start, repeated", "random words, repeated"
PARAGRAPH, ONE_COPY, SIX = "a paragraph", "one copy of its beginning", f"{COPIES} copies"

# GPT-2's log-probabilities of our 120 texts, so that you don't have to wait for them.
GIVEN = core.HERE / "results" / "W05b_log_probs.json"
# GPT-2 wrote these texts five tokens at a time, as in W05, but another score picked the best try.
WRITTEN = core.HERE / "results" / "W05b_texts.json"
ONE_TRY, TRIES, TOGETHER = "one try", 16, 16  # we write 16 prompts together, with one seed
PROMPTS = (  # in addition to the prompts of W05, chosen before we saw any text
    "The train to the coast leaves",
    "Fresh pasta is easy to make",
    "The library is open until eight",
    "To repair a flat tire,",
    "A small boat crossed the lake",
    "The museum has a room for",
    "Growing tomatoes on a balcony is",
    "The road to the village was",
    "In the box there were three",
    "The best season for hiking is",
    "The new bridge connects the two",
    "A good pair of shoes should",
    "The lamp on the desk was",
    "You can see the mountains from",
    "Our train was late, so",
    "The first snow of the year",
    "To make a paper plane,",
    "The hotel has a garden and",
    "The map shows a path through",
    "Every morning the baker opens the",
    "The kitchen smelled of coffee and",
    "Old furniture can be painted with",
    "The concert starts at seven and",
    "When the rain stopped, the",
    "The farm lies between the hills",
    "A cup of tea helps when",
    "The bicycle needs a new chain",
    "The windows of the house face",
    "The ferry stops at the island",
    "The table was set for six",
    "The school garden has beans,",
    "The clock tower was built in",
)
LEFT_OUT = (  # we read what GPT-2 wrote for all prompts, and leave these out as well
    "The library is open until eight",
    "The first snow of the year",
    "The train to the coast leaves",
    "The map shows a path through",
    "When the rain stopped, the",
)
WHY = (
    "swearing, threats, suicide, a line about Nazi voters, sexual words, contact details, invented "
    "news about real people or remarks about a group in at least one of the three texts; only the "
    "share of repeated three-token runs is kept"
)
ALPHABET = " ".join(string.ascii_lowercase)
FIRST_TRY = "The bakery on the corner sells bread."  # the guide starts with this one
BY_HAND = "I don't know what to do.", ALPHABET, FIRST_TRY

Score = Callable[[Tensor, Tensor], Tensor]


def new_words_score(log_probs: Tensor, tokens: Tensor) -> Tensor:
    """Score each text by its new words only. A word is old if the text already had it right after
    the same word as now. All other words are new, also the first. Return one number per text: old
    words neither help nor hurt, and a long text doesn't lose for being long. `log_probs` is
    [text, token], what GPT-2 gave to each token of `tokens`, which has the same shape.
    """
    scores = []
    for row, words in zip(log_probs, tokens.tolist(), strict=True):
        seen, new = set(), [0]  # the first word follows nothing, so it's new
        for place in range(1, len(words)):
            pair = words[place - 1], words[place]
            if pair not in seen:
                new.append(place)
            seen.add(pair)
        scores.append(row[new].mean())
    return torch.stack(scores)


# Two other scores


def usual(log_probs: Tensor, tokens: Tensor) -> Tensor:
    """The score of W05."""
    return log_probs.mean(1)


def worst_window(log_probs: Tensor, tokens: Tensor) -> Tensor:
    """The average over the twelve neighbors that GPT-2 predicts worst."""
    return log_probs.unfold(1, UNIT, 1).mean(-1).min(1).values


def is_old(tokens: Tensor) -> Tensor:
    """True where a word ends a pair that the text already had."""
    pairs = torch.stack([tokens[:, :-1], tokens[:, 1:]], dim=-1)
    before = (pairs[:, :, None] == pairs[:, None]).all(-1).tril(-1).any(-1)
    return torch.cat([torch.zeros(len(tokens), 1, dtype=torch.bool), before], dim=1)


# Texts and their log-probabilities


def start(model: decoders.Decoder) -> int:
    tokenizer: Any = model.tokenizer
    return tokenizer.convert_tokens_to_ids(decoders.START)


def random_lists() -> list[list[str]]:
    """The lists of random words of W05."""
    tokens = w05.make_texts(COUNT)[w05.RANDOM][:, 1 : 1 + UNIT]
    return [[core.load()[0].decode([one]) for one in row] for row in tokens.tolist()]


def make_texts(model: decoders.Decoder, count: int, copies: int = COPIES) -> dict[str, Tensor]:
    """Paragraphs, their own first twelve tokens repeated, and random words repeated."""
    source = [model.ids(text) for text in w05.paragraphs()]
    length = UNIT * copies
    real = w05.spread([ids[:length] for ids in source if len(ids) >= length], count)
    lists = [[model.token(word) for word in row] for row in random_lists()[:count]]
    tokenizer: Any = model.tokenizer
    spaced = [model.token(f" {tokenizer.decode([ids[0]])}") for ids in real]
    return {
        w05.REAL: torch.tensor(real),
        OWN_START: torch.tensor(
            [
                w05.copies_of(ids[:UNIT], first, copies)
                for first, ids in zip(spaced, real, strict=True)
            ]
        ),
        LOOP: torch.tensor([row * copies for row in lists]),
    }


def log_probs(model: decoders.Decoder, tokens: Tensor) -> Tensor:
    """The log-probability of every token of a text, `[text, token]`. A start token comes first."""
    found = []
    for few in tokens.split(8):
        first = torch.full((len(few), 1), start(model))
        resid = model.run_from(0, model.embed(torch.cat([first, few[:, :-1]], dim=1)))
        guesses = model.lens(resid).log_softmax(-1)
        found.append(guesses.gather(-1, few[..., None])[..., 0])
    return torch.cat(found)


# The experiment


def read(model: decoders.Decoder, texts: dict[str, Tensor]) -> dict[str, Tensor]:
    return {name: log_probs(model, tokens) for name, tokens in texts.items()}


def fingerprint(texts: dict[str, Tensor]) -> str:
    """This changes with every token. If the course pages change, so do our paragraphs."""
    return hashlib.sha256(json.dumps([one.tolist() for one in texts.values()]).encode()).hexdigest()


def saved_or_read(texts: dict[str, Tensor]) -> dict[str, Tensor]:
    """Take the saved log-probabilities if they belong to these texts. Otherwise ask GPT-2."""
    stored = json.loads(GIVEN.read_text(encoding="utf-8")) if GIVEN.exists() else {}
    if stored.get("texts") == fingerprint(texts):
        return {name: torch.tensor(stored[name]) for name in texts}
    return read(decoders.load("GPT-2"), texts)


@torch.no_grad()
def save_log_probs() -> None:
    """One line per text."""
    texts = make_texts(decoders.load("GPT-2"), COUNT)
    parts = [f' "texts": "{fingerprint(texts)}"']
    for name, given in read(decoders.load("GPT-2"), texts).items():
        rows = ",\n".join(f"  {json.dumps(core.readable(row))}" for row in given.tolist())
        parts.append(f" {json.dumps(name)}: [\n{rows}\n ]")
    GIVEN.write_text("{\n" + ",\n".join(parts) + "\n}\n", encoding="utf-8")


def our_texts(count: int, copies: int) -> dict[str, Tensor]:
    """The three kinds of texts from W05 that we need, without the start token."""
    texts = w05.make_texts(count)
    kinds = {w05.REAL: w05.REAL, OWN_START: w05.BEGINNING, LOOP: w05.RANDOM}
    return {name: texts[kind][:, 1 : 1 + UNIT * copies] for name, kind in kinds.items()}


def compare(
    scores: Mapping[str, Score], texts: dict[str, Tensor], given: dict[str, Tensor]
) -> dict:
    """Do repeated texts beat the paragraphs? For two copies, three, and so on. A tie counts half,
    so a score that gives every text the same number loses to half of the loops.
    """
    count, length = texts[w05.REAL].shape
    result = {
        "paragraphs": count,
        "copies": list(range(2, length // UNIT + 1)),
        "old words in a paragraph": is_old(texts[w05.REAL]).float().mean().item(),
        "loses to its own start": {},
        "random loop wins": {},
    }
    for name, score in scores.items():
        lost, wins = [], []
        for number in result["copies"]:
            real, own, loop = (
                score(given[kind][:, : UNIT * number], tokens[:, : UNIT * number])
                for kind, tokens in texts.items()
            )
            lost.append(w05.beats(own, real).sum().item())
            wins.append(w05.beats(loop[:, None], real[None]).mean().item())
        result["loses to its own start"][name] = lost
        result["random loop wins"][name] = wins
    return result


@torch.no_grad()
def experiment(
    new_words_score: Score = new_words_score, count: int = COUNT, copies: int = COPIES
) -> dict:
    """Let paragraphs compete with their own beginnings, repeated."""
    texts = our_texts(count, copies)
    given = saved_or_read(texts)
    scores = {PLAIN: usual, WINDOW: worst_window, NEW: new_words_score}
    ours = new_words_score(given[w05.REAL], texts[w05.REAL])
    return compare(scores, texts, given) | {"new words score of the paragraphs": ours.tolist()}


# A loop by hand


def by_hand(sentence: str, new_words_score: Score = new_words_score) -> dict:
    """Write a sentence six times and score it against the saved scores of the paragraphs."""
    model = decoders.load("GPT-2")
    tokens = torch.tensor([model.ids(" ".join([sentence] * COPIES))])
    if tokens.shape[1] > 1000:
        raise ValueError(f"Six copies have {tokens.shape[1]} tokens. GPT-2 can read about 1000.")
    given = log_probs(model, tokens)
    score = float(new_words_score(given, tokens))
    paragraphs = torch.tensor(core.saved("W05b")["new words score of the paragraphs"])
    new = (~is_old(tokens[0][None])[0]).nonzero()[:, 0]
    return {
        "sentence": sentence,
        "tokens": tokens.shape[1],
        "new words": [
            {"word": word, "log-probability": value}
            for word, value in zip(model.words(tokens[0, new]), given[0, new].tolist(), strict=True)
        ],
        "new words score": score,
        "usual score": float(usual(given, tokens)),
        "beats": w05.beats(torch.tensor(score), paragraphs).sum().item(),
        "paragraphs": len(paragraphs),
        "best paragraph": paragraphs.max().item(),
    }


@torch.no_grad()
def try_loop(sentence: str, new_words_score: Score = new_words_score) -> None:
    """Can your sentence, repeated six times, beat all 40 paragraphs?"""
    print(hand_lines(by_hand(sentence, new_words_score)))


@torch.no_grad()
def stronger_loops(new_words_score: Score = new_words_score) -> dict:
    """What beats the new score: a sentence of ours, and GPT-2 itself. And why didn't our first
    loops? Compare each 72-token passage to one copy of its beginning and then to six. The space
    before the second copy gives the first token a new ID, so two pairs can count at the restart.
    Then vary where the copies end.
    """
    texts = our_texts(COUNT, COPIES)
    given = saved_or_read(texts)
    own, repeated = texts[OWN_START], given[OWN_START]
    paragraphs = new_words_score(given[w05.REAL], texts[w05.REAL])
    one_copy = new_words_score(repeated[:, :UNIT], own[:, :UNIT])
    scores = {PARAGRAPH: paragraphs, ONE_COPY: one_copy, SIX: new_words_score(repeated, own)}
    return {
        "by hand": [by_hand(sentence, new_words_score) for sentence in BY_HAND],
        "paragraphs": len(paragraphs),
        "average new words score": {name: one.mean().item() for name, one in scores.items()},
        "first word of the second copy": repeated[:, UNIT].mean().item(),
        "paragraphs that lose to one copy": w05.beats(one_copy, paragraphs).sum().item(),
        "opening loops": opening_loops(new_words_score, paragraphs, scores[SIX]),
        "written by GPT-2": written(),
    }


def opening_spans() -> list[str]:
    """Keep the original cuts at punctuation followed by a space, even when they miss a sentence."""
    tokenizer, _ = core.load()
    long = [text for text in w05.paragraphs() if len(tokenizer(text).input_ids) >= w05.LENGTH]
    return [re.split(r"(?<=[.!?])\s", text)[0] for text in w05.spread(long, COUNT)]


def clear_ending(span: str) -> bool:
    """In these 40 cuts, skip quoted endings we ran past and a numbered list we cut short."""
    return not re.search(r"""[.!?]["']|: \d+\.$""", span)


def clear_sentences(spans: list[str], twelve: Tensor, split: Tensor) -> dict:
    """Count wins for both kinds of loop on just the passages with a clear sentence ending."""
    clear = torch.tensor([clear_ending(span) for span in spans])
    return {
        "passages": clear.sum().item(),
        "skipped rows": (~clear).nonzero()[:, 0].tolist(),
        "lose to 12 tokens": twelve[clear].sum().item(),
        "lose to first sentence": split[clear].sum().item(),
    }


def opening_loops(new_words_score: Score, paragraphs: Tensor, twelve: Tensor) -> dict:
    """Try the original punctuation split. Then compare both cuts on the same clear examples."""
    model, found = decoders.load("GPT-2"), []
    spans = opening_spans()
    for span in spans:
        tokens = torch.tensor([model.ids(" ".join([span] * COPIES))])
        found.append(float(new_words_score(log_probs(model, tokens), tokens)))
    lost = w05.beats(torch.tensor(found), paragraphs)
    return {
        "longest copy": max(len(model.ids(span)) for span in spans),
        "punctuation split": {"paragraphs that lose": lost.sum().item()} | average(lost.tolist()),
        "clear first sentences": clear_sentences(spans, w05.beats(twelve, paragraphs), lost),
    }


def average(values: Sequence[float]) -> dict:
    numbers = torch.tensor(values)
    return {"mean": numbers.mean().item(), "interval": core.interval(numbers)}


def written() -> dict:
    """How much of the saved texts repeats, and which tries were picked."""
    stored = json.loads(WRITTEN.read_text(encoding="utf-8"))
    names = ONE_TRY, PLAIN, NEW
    repeated = {  # we kept the share of repeats of the texts that we left out, so they count, too
        name: [w05.repeats(item[name]) for item in stored["texts"]]
        + [row[name] for row in stored["left out"].values()]
        for name in names
    }
    gap = [one - two for one, two in zip(repeated[PLAIN], repeated[NEW], strict=True)]
    return {
        "prompts": len(repeated[NEW]),
        "left out": len(stored["left out"]),
        "repeats": {name: average(shares) for name, shares in repeated.items()},
        "fewer repeats than with the usual score": average(gap),  # prompt by prompt
        "picked": stored["picked"],
    }


# What we print and draw


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def shares(row: dict) -> str:
    low, high = row["interval"]
    return f"{percent(row['mean'])} [{percent(low)}, {percent(high)}]"


def rates(rows: dict) -> list[str]:
    """How often a try comes out best, by the number of its five words that are old."""
    return [
        f"{old} old: {one['picked']} of {one['tried']} ({percent(one['picked'] / one['tried'])})"
        for old, one in rows.items()
        if one["tried"]
    ]


def comparison(result: dict) -> list[str]:
    """How the scores do on texts that we made."""
    count = result["paragraphs"]
    lines = [f"{'copies':<44}" + "".join(f"{one:>6}" for one in result["copies"])]
    lines.append(f"paragraphs that lose to their own first {UNIT} tokens, repeated (of {count})")
    for name, row in result["loses to its own start"].items():
        lines.append(f"  {name:<42}" + "".join(f"{one:>6g}" for one in row))
    lines.append(f"random words, repeated, score above a paragraph ({count} x {count} pairs)")
    for name, row in result["random loop wins"].items():
        lines.append(f"  {name:<42}" + "".join(f"{percent(one):>6}" for one in row))
    old = percent(result["old words in a paragraph"])
    lines.append(f"(your score skips {old} of the tokens in a real paragraph)")
    return lines


def summary(result: dict) -> str:
    """Every number that the guide quotes before you write a loop yourself."""
    return "\n".join(comparison(result))


def hand_lines(row: dict) -> str:
    """One loop that somebody wrote by hand."""
    words = ", ".join(f"{one['word']!r} {one['log-probability']:.1f}" for one in row["new words"])
    return "\n".join(
        [
            f"{row['sentence']} (written {COPIES} times)",
            f"  your score counts {len(row['new words'])} of {row['tokens']} tokens: {words}",
            f"  your score {row['new words score']:.2f}, the usual score {row['usual score']:.2f}",
            (
                f"  it beats {row['beats']:g} of {row['paragraphs']} paragraphs. The best paragraph "
                f"has {row['best paragraph']:.2f}"
            ),
        ]
    )


def loops_summary(result: dict) -> str:
    """Every number of the guide's second answer."""
    texts, scores = result["written by GPT-2"], result["average new words score"]
    gap, openings = texts["fewer repeats than with the usual score"], result["opening loops"]
    split, clear = openings["punctuation split"], openings["clear first sentences"]
    low, high = (100 * one for one in gap["interval"])
    lines = [hand_lines(row) for row in result["by hand"]]
    lines += [
        "",
        "why did our own loops lose? Your score, on average:",
        "  " + ", ".join(f"{name} {one:.2f}" for name, one in scores.items()),
        (
            "  in these loops, the first word of the second copy gets "
            f"{result['first word of the second copy']:.1f} on average"
        ),
        (
            f"  with just one copy, {result['paragraphs that lose to one copy']:g} of "
            f"{result['paragraphs']} paragraphs lose"
        ),
        (
            f"  with the punctuation split, {COPIES} copies, {split['paragraphs that lose']:g} "
            f"of {result['paragraphs']} lose: {shares(split)} over texts"
        ),
        f"  longest copy {openings['longest copy']} tokens, compared to a {w05.LENGTH}-token passage",
        f"  skip rows {clear['skipped rows']} (counting from zero) for unclear sentence endings",
        (
            f"  of the same {clear['passages']} passages, {clear['lose to 12 tokens']:g} lose to "
            f"{COPIES} copies of the first {UNIT} tokens and {clear['lose to first sentence']:g} "
            f"to {COPIES} copies of the first sentence"
        ),
        "",
        (
            f"GPT-2 writes {w05.CHUNK * w05.CHUNKS} tokens, {w05.CHUNK} at a time, and our version "
            f"of a score picks the best of {TRIES} tries ({texts['prompts']} prompts)"
        ),
        f"{'picked by':<20}{'three tokens that were there before':>38}",
    ]
    lines += [f"  {name:<18}{shares(row):>38}" for name, row in texts["repeats"].items()]
    lines += [
        (
            f"  on the same prompt, the new score has {100 * gap['mean']:.1f} points less than the "
            f"usual score [{low:.1f}, {high:.1f}]"
        ),
        (
            f"  (for {texts['left out']} of the prompts we saved only the share of repeats, because "
            "of what GPT-2 wrote)"
        ),
        "",
        (
            f"which of the {TRIES} tries is picked? By how many of its {w05.CHUNK} words are old "
            f"(the {len(PROMPTS)} additional prompts)"
        ),
    ]
    for name, rows in texts["picked"].items():
        lines.append(f"  {name}: " + ", ".join(rates(rows)))
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """How many paragraphs lose to their own beginning, for each score."""
    looks = {
        PLAIN: (core.ORANGE, "the usual score"),
        WINDOW: (core.MUTED, f"the worst {UNIT} tokens"),
        NEW: (core.BLUE, "new words only"),
    }
    copies, count = result["copies"], result["paragraphs"]
    figure, axis = plt.subplots(figsize=(7.8, 4.4), layout="constrained")
    heights = {
        name: [100 * one / count for one in result["loses to its own start"][name]]
        for name in looks
    }
    axis.axhline(50, color=core.MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    axis.text(copies[0], 52, "a coin", color=core.MUTED, fontsize=9.5)
    ends = w05.spaced([heights[name][-1] for name in looks], gap=8)
    for (name, (color, words)), end in zip(looks.items(), ends, strict=True):
        width = 5 if name == PLAIN else 2.4  # so that you see it below another line
        axis.plot(
            copies, heights[name], "o-", color=color, linewidth=width, clip_on=False, zorder=3
        )
        axis.text(
            copies[-1] + 0.25,
            end,
            words,
            color=color,
            fontweight="bold",
            fontsize=9.5,
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )
    axis.set_xlim(copies[0] - 0.2, copies[-1] + 0.3 * len(copies))
    axis.set_ylim(-4, 104)
    axis.set_xticks(copies)
    axis.set_yticks(range(0, 101, 25), [f"{tick}%" for tick in range(0, 101, 25)])
    axis.set_xlabel(f"Copies of the paragraph's first {UNIT} tokens", color=core.MUTED, x=0.38)
    axis.set_ylabel("Paragraphs that lose", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "A paragraph against its own beginning, repeated")


# Writing the texts. This takes a while, so the experiment uses the saved ones.


@torch.no_grad()
def write(prompts: Sequence[str], tries: int, score: Score, seed: int) -> tuple[Tensor, Tensor]:
    """Write five tokens `tries` times, keep the try after which the text so far scores best, and
    go on from there. The prompts need the same number of tokens. With the usual score and the
    same seed, this writes what `w05.write` writes.

    Also count, for 0 to 5 old words in a try, how many tries there were and how many we kept.
    """
    tokenizer, model = core.load()
    generator = torch.Generator().manual_seed(seed)

    def read(tokens: Tensor, first: int, kept: list) -> tuple[Tensor, list]:
        place = torch.arange(first, first + tokens.shape[1])
        resid, new = model.transformer.wte(tokens) + model.transformer.wpe(place), []
        for index in range(core.LAYERS):
            resid, pair = core.run_block(index, resid, kept[index] if kept else None)
            new.append(pair)
        logits = core.lens(resid[:, -1])
        logits[:, tokenizer.eos_token_id] = -torch.inf  # never end the text
        return logits.log_softmax(-1), new

    tokens = core.encode(prompts)
    guess, kept = read(tokens, 0, [])
    text, given = tokens[:, :0], guess[:, :0]
    first = torch.arange(len(prompts)) * tries
    counts = torch.zeros(2, w05.CHUNK + 1, dtype=torch.long)  # tried and picked
    for _ in range(w05.CHUNKS):
        rows = torch.arange(len(prompts)).repeat_interleave(tries)
        now, pairs = guess[rows], [tuple(part[rows] for part in pair) for pair in kept]
        texts, all_given = text[rows], given[rows]
        for _ in range(w05.CHUNK):
            pick = torch.multinomial(now.exp(), 1, generator=generator)
            all_given = torch.cat([all_given, now.gather(1, pick)], dim=1)
            now, pairs = read(pick, tokens.shape[1] + texts.shape[1], pairs)
            texts = torch.cat([texts, pick], dim=1)
        best = first + score(all_given, texts).view(-1, tries).argmax(1)
        old = is_old(texts)[:, -w05.CHUNK :].sum(1)
        for row, chosen in enumerate((old, old[best])):
            counts[row] += torch.bincount(chosen, minlength=w05.CHUNK + 1)
        text, given, guess = texts[best], all_given[best], now[best]
        kept = [tuple(part[best] for part in pair) for pair in pairs]
    return text, counts


def write_again() -> None:
    """Let GPT-2 write all texts. The prompts of W05 keep their saved texts for the usual score."""
    first = json.loads(w05.WRITTEN.read_text(encoding="utf-8"))
    saved = {item["prompt"]: {ONE_TRY: item["1"], PLAIN: item["16"]} for item in first["texts"]}
    prompts = [*first["prompts"], *PROMPTS]
    texts = {prompt: dict(saved.get(prompt, {})) for prompt in prompts}
    counts = {name: torch.zeros(2, w05.CHUNK + 1, dtype=torch.long) for name in (PLAIN, NEW)}
    for seed in range(0, len(prompts), TOGETHER):
        few = prompts[seed : seed + TOGETHER]
        for name, tries, score in ((ONE_TRY, 1, usual), (PLAIN, TRIES, usual)):
            if few[0] in PROMPTS:
                rows, seen = write(few, tries, score, seed)
                for prompt, row in zip(few, rows.tolist(), strict=True):
                    texts[prompt][name] = row
                if tries > 1:
                    counts[name] += seen
        rows, seen = write(few, TRIES, new_words_score, seed)
        for prompt, row in zip(few, rows.tolist(), strict=True):
            texts[prompt][NEW] = row
        if few[0] in PROMPTS:
            counts[NEW] += seen
        print(f"{seed + len(few)} of {len(prompts)} prompts", flush=True)
    save_texts(texts, counts, first)


def save_texts(texts: dict, counts: dict[str, Tensor], first: dict) -> None:
    """Leave out the prompts of W05 that aren't there either, and those of `LEFT_OUT`."""
    left_out = {
        prompt: {ONE_TRY: row["1"], PLAIN: row["16"], NEW: w05.repeats(texts[prompt][NEW])}
        for prompt, row in first["left out"].items()
    }
    picked = {
        name: {
            str(old): {"tried": int(tried), "picked": int(picked)}
            for old, (tried, picked) in enumerate(zip(*count.tolist(), strict=True))
        }
        for name, count in counts.items()
    }
    store(texts, left_out, picked)


def store(texts: dict, left_out: dict, picked: dict) -> None:
    """One line per text. Prompts that we left out only keep their share of repeats."""
    left_out = left_out | {
        prompt: {name: w05.repeats(texts[prompt][name]) for name in (ONE_TRY, PLAIN, NEW)}
        for prompt in LEFT_OUT
    }
    stored = {
        "about": ABOUT,
        "why left out": WHY,
        "left out": left_out,
        "picked": picked,
    }
    head = [f" {json.dumps(key)}: {json.dumps(value)}," for key, value in stored.items()]
    rows = ",\n".join(
        f"  {json.dumps({'prompt': prompt} | row)}"
        for prompt, row in texts.items()
        if prompt not in left_out
    )
    body = "\n".join(["{", *head, ' "texts": [', rows, " ]", "}"])
    WRITTEN.write_text(body + "\n", encoding="utf-8")


ABOUT = (
    "GPT-2 Small wrote these tokens five at a time. Of 16 tries it kept the one after which the "
    "text so far had the best score: the usual score (the average log-probability) or the score "
    "of the new words only. For the prompts of W05, the texts of one try and of the usual score "
    "come from W05_texts.json. We read every text and left out some prompts. 'picked' counts the "
    "tries by how many of their five words were old, for the 32 prompts that are not in W05. "
    "Write the texts again with: python -m research_track.blocks.B01.w05b --write-texts"
)


# The check


def check(function: Score) -> None:
    generator = torch.Generator().manual_seed(0)
    tokens = torch.tensor(
        [
            [3, 7, 5, 3, 7, 5, 3, 7],  # a loop of three
            [1, 2, 3, 4, 5, 6, 7, 8],  # nothing repeats
            [4, 9, 4, 2, 9, 4, 9, 9],  # old words after new neighbors, and the other way round
            [6, 6, 6, 1, 6, 6, 1, 2],
        ]
    )
    given = -3 * torch.rand(tokens.shape, generator=generator) - 0.1
    before = given.clone(), tokens.clone()
    answer = function(given, tokens)
    assert torch.equal(given, before[0]) and torch.equal(tokens, before[1]), (
        "Your function changed its inputs. Work on copies."
    )
    assert isinstance(answer, Tensor) and answer.shape == (4,), (
        "Return one number per text, as a tensor. Here that's the shape [4]."
    )
    answer, old = answer.float(), is_old(tokens)

    def average(keep: Tensor) -> Tensor:
        return (given * keep).sum(1) / keep.sum(1)

    def same(other: Tensor) -> bool:
        return torch.allclose(answer, other, atol=1e-4, rtol=1e-4, equal_nan=True)

    assert not same(given.mean(1)), "This is still the usual score. Leave the old words out."
    assert not same((given * ~old).mean(1)), (
        "You divide by all words. Then an old word counts as 0, which is a perfect guess. Divide "
        "by the number of new words."
    )
    assert not same((given * ~old).sum(1)), "Take the average, or longer texts always lose."
    assert not same(average(old)), "You kept the old words. Keep the new ones."
    seen = torch.tensor(
        [[word in row[:at] for at, word in enumerate(row)] for row in tokens.tolist()]
    )
    assert not same(average(~seen)), (
        "You leave out every word that came before. A word is only old if it also follows the "
        "same word as before. Otherwise *the* could count just once."
    )
    later = ~old.clone()
    later[:, 0] = False
    assert not same(average(later)), "The first word is new, too. Count it."
    backwards = torch.cat([is_old(tokens)[:, 1:], torch.zeros(4, 1, dtype=torch.bool)], dim=1)
    assert not same(average(~backwards)), (
        "You leave out the first word of an old pair. GPT-2 can copy the second one."
    )
    assert torch.allclose(answer[1], given[1].mean(), atol=1e-4), (
        "In a text without any repeats, all words are new. There, your score is the usual one."
    )
    assert_close(
        answer,
        average(~old),
        atol=1e-4,
        rtol=1e-4,
        msg=(
            "Not yet. Go through each text on its own and remember all pairs of neighbors so far. "
            "Average over the words whose pair wasn't there before."
        ),
    )
    for size, copies in ((UNIT, COPIES), (100, 2)):  # a loop as in the experiment, and a long one
        loop = torch.arange(size).repeat(1, copies)
        given = -torch.rand(loop.shape, generator=generator)
        new = given[:, : size + 1].mean(1)  # the first copy, and the way back to its start
        answer = function(given.clone(), loop.clone())
        assert isinstance(answer, Tensor) and answer.shape == (1,), (
            "Return one number per text, with shape [1] for a single text."
        )
        assert torch.allclose(answer.float(), new, atol=1e-4), (
            f"In a loop of {size} words, you forget the first pairs, so its copies count again. "
            "Remember all pairs of the text."
        )
    longer = torch.tensor([[1, 23, 9, 9, 7, 12, 3, 1, 23]])  # only the last word is old
    found = float(function(-torch.arange(1.0, 10)[None], longer))
    assert abs(found + 5) > 1e-4, (
        "In a longer text, you forget the first pairs. Remember all pairs of the text."
    )
    assert abs(found + 29 / 7) > 1e-4, (
        "You mix up the pairs 1, 23 and 12, 3. Keep the two ids of a pair apart."
    )
    assert abs(found + 4.5) < 1e-4, (
        f"In a text of nine words, the score should be -4.5, and yours is {found:.2f}."
    )


BROKEN = '''
def broken_new_words_score(log_probs, tokens):
    pairs = torch.stack([tokens[:, :-1], tokens[:, 1:]], dim=-1)
    old = (pairs[:, :, None] == pairs[:, None]).all(-1).tril(-1).any(-1)
    kept = log_probs.clone()
    kept[:, 1:][old] = 0  # leave the old words out
    return kept.mean(dim=1)  # but still divide by all words
'''
BROKEN_RUN = "w05b.experiment(new_words_score=broken_new_words_score)"


if __name__ == "__main__":
    if "--write-texts" in sys.argv:
        write_again()
    elif "--read-texts" in sys.argv:
        save_log_probs()
    elif "--loops" in sys.argv:
        later("W05b_loops", stronger_loops, loops_summary)
    elif "--try" in sys.argv:
        try_loop(sys.argv[sys.argv.index("--try") + 1])
    else:
        core.command("W05b", experiment, summary, draw)
