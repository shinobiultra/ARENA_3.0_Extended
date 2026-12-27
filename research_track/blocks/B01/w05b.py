"""W05, second exercise: a score that a loop can't cheat.

We count only the words that are new, and test the score on a paragraph and its own beginning,
repeated. Then GPT-2 writes again, and the new score picks the best tries.
"""

from __future__ import annotations

import json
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

UNIT, COPIES = w05.UNIT, 10  # up to ten copies of twelve tokens
COUNT = 40  # paragraphs, and random loops
PLAIN, WINDOW, NEW = "the usual score", "the worst 12 tokens", "new words only"
OWN_START, LOOP = "own start, repeated", "random words, repeated"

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
SHOWN = "The bakery on the corner sells", "The concert starts at seven and"

Score = Callable[[Tensor, Tensor], Tensor]


def new_words_score(log_probs: Tensor, tokens: Tensor) -> Tensor:
    """Score each text by its new words only. A word is old if the text already had it right after
    the same word as now. All other words are new, also the first. Average the log-probabilities
    of the new words, and return one number per text. `log_probs` is [text, token], what GPT-2
    gave to each token of `tokens`, which has the same shape.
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
    return {
        w05.REAL: torch.tensor(real),
        OWN_START: torch.tensor([ids[:UNIT] * copies for ids in real]),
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


def compare(model: decoders.Decoder, scores: Mapping[str, Score], count: int, copies: int) -> dict:
    """Do repeated texts beat the paragraphs? For two copies, three, and so on."""
    texts = make_texts(model, count, copies)
    given = {name: log_probs(model, tokens) for name, tokens in texts.items()}
    result = {
        "paragraphs": count,
        "copies": list(range(2, copies + 1)),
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
            lost.append(int((own > real).sum()))
            wins.append((loop[:, None] > real[None]).float().mean().item())
        result["loses to its own start"][name] = lost
        result["random loop wins"][name] = wins
    return result


def average(values: Sequence[float]) -> dict:
    numbers = torch.tensor(values)
    return {"mean": numbers.mean().item(), "interval": core.interval(numbers)}


def written(model: decoders.Decoder, new_words_score: Score) -> dict:
    """Count the repeats in the saved texts, and score two examples with your function."""
    stored = json.loads(WRITTEN.read_text(encoding="utf-8"))
    tokenizer: Any = model.tokenizer
    names, examples = (ONE_TRY, PLAIN, NEW), {}
    for item in stored["texts"]:
        if item["prompt"] in SHOWN:
            prompt = model.ids(item["prompt"])
            tokens = torch.tensor([prompt + item[name] for name in names])
            given = log_probs(model, tokens)[:, len(prompt) :]
            scores = new_words_score(given, tokens[:, len(prompt) :])
            examples[item["prompt"]] = {
                name: {
                    "repeats": w05.repeats(item[name]),
                    "new words score": float(value),
                    "text": " ".join(tokenizer.decode(item[name]).split()),
                }
                for name, value in zip(names, scores, strict=True)
            }
    repeated = {  # we kept the share of repeats of the texts that we left out, so they count, too
        name: [w05.repeats(item[name]) for item in stored["texts"]]
        + [row[name] for row in stored["left out"].values()]
        for name in names
    }
    gap = [one - two for one, two in zip(repeated[PLAIN], repeated[NEW], strict=True)]
    return {
        "prompts": len(gap),
        "left out": len(stored["left out"]),
        "rows": {
            name: {"repeats": average(shares), "over a third": sum(one > 1 / 3 for one in shares)}
            for name, shares in repeated.items()
        },
        "fewer repeats than with the usual score": average(gap),
        "picked": stored["picked"],
        "examples": examples,
    }


@torch.no_grad()
def experiment(
    new_words_score: Score = new_words_score, count: int = COUNT, copies: int = COPIES
) -> dict:
    """Let paragraphs compete with their own beginnings, then look at what GPT-2 writes."""
    model = decoders.load("GPT-2")
    scores = {PLAIN: usual, WINDOW: worst_window, NEW: new_words_score}
    return compare(model, scores, count, copies) | {
        "written by GPT-2": written(model, new_words_score)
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
        lines.append(f"  {name:<42}" + "".join(f"{one:>6}" for one in row))
    lines.append(f"random words, repeated, score above a paragraph ({count} x {count} pairs)")
    for name, row in result["random loop wins"].items():
        lines.append(f"  {name:<42}" + "".join(f"{percent(one):>6}" for one in row))
    old = percent(result["old words in a paragraph"])
    lines.append(f"(your score skips {old} of the tokens in a real paragraph)")
    return lines


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    texts = result["written by GPT-2"]
    lines = [
        *comparison(result),
        "",
        (
            f"GPT-2 writes {w05.CHUNK * w05.CHUNKS} tokens, {w05.CHUNK} at a time, and a score "
            f"picks the best of {TRIES} tries ({texts['prompts']} prompts)"
        ),
        f"{'picked by':<20}{'repeated runs':>20}{'over a third repeated':>26}",
    ]
    for name, row in texts["rows"].items():
        lines.append(f"  {name:<18}{shares(row['repeats']):>20}{row['over a third']:>26}")
    gap = texts["fewer repeats than with the usual score"]
    low, high = (100 * one for one in gap["interval"])
    lines += [
        (
            f"  the new score brings the repeats down by {100 * gap['mean']:.0f} points "
            f"[{low:.0f}, {high:.0f}]"
        ),
        (
            f"  (for {texts['left out']} of the prompts we saved only the share of repeats, because "
            "of what GPT-2 wrote)"
        ),
        "",
        f"which of the {TRIES} tries is picked? By how many of its {w05.CHUNK} words are old",
    ]
    for name, rows in texts["picked"].items():
        lines.append(f"  {name}: " + ", ".join(rates(rows)))
    for prompt, rows in texts["examples"].items():
        lines += ["", prompt + " ..."]
        lines += [
            f"  {name} ({percent(row['repeats'])} repeated, your score "
            f"{row['new words score']:.2f}): ... {row['text'][:170]} ..."
            for name, row in rows.items()
        ]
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
        axis.plot(copies, heights[name], "o-", color=color, linewidth=2.4, clip_on=False, zorder=3)
        axis.text(
            copies[-1] + 0.25, end, words, color=color, fontweight="bold", fontsize=9.5, va="center"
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
    else:
        core.command("W05b", experiment, summary, draw)
