"""W05: what does GPT-2's own score reward?

We score real paragraphs and random words that repeat. A second run looks at texts that GPT-2
wrote while we kept the best-scoring of several tries, again and again:

    python -m research_track.blocks.B01.w05 --written
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections.abc import Callable

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import gpt2_core as core
from .w04 import later

UNIT = 12  # tokens that we repeat
COPIES = 6
LENGTH = UNIT * COPIES
COUNT = 40  # texts of each kind
RANDOM, SCRAMBLED, BEGINNING = "random words", "scrambled beginning", "beginning of a paragraph"
SHUFFLED, REAL = "random words, each copy in a new order", "real paragraphs"
KINDS = (BEGINNING, SCRAMBLED, RANDOM, SHUFFLED)
FROM_REAL = (BEGINNING, SCRAMBLED)  # each of these is made from one of the real paragraphs

WORDS = """
    time year people way day man thing woman life child world school state family student group
    country problem hand part place case week company system program question work government
    number night point home water room mother area money story fact month lot right study book
    eye job word business issue side kind head house service friend father power hour game line
    end member law car city community name president team minute idea kid body information back
    parent face others level office door health person art war history party result change morning
    reason research girl guy moment air teacher force education
"""

PARAGRAPHS = core.HERE / "results" / "W05_paragraphs.json"

# GPT-2 wrote these texts five tokens at a time. Of n tries we kept the best, then went on.
WRITTEN = core.HERE / "results" / "W05_texts.json"
TRIES = (1, 4, 16)
CHUNK, CHUNKS = 5, 16

Score = Callable[[Tensor, Tensor], Tensor]


def mean_log_prob(logits: Tensor, tokens: Tensor) -> Tensor:
    """Score each text by how well GPT-2 predicts it: the log-probability it gave to each token
    that really came next, averaged over the text. Return one number per text.

    `logits` is [text, token, vocabulary] and `tokens` is [text, token]. The logits at one token
    are the guess for the token after it. Nothing guesses the first token.
    """
    log_probs = logits[:, :-1].log_softmax(dim=-1)
    came_next = tokens[:, 1:, None]
    return log_probs.gather(-1, came_next)[..., 0].mean(dim=1)


# Texts


def paragraphs() -> list[str]:
    """Plain paragraphs from the ARENA pages of chapters 0 to 4, without code, links or math.

    We saved them, because the pages change and our results belong to these paragraphs.
    """
    return json.loads(PARAGRAPHS.read_text(encoding="utf-8"))


def collect_paragraphs() -> list[str]:
    """Read them from today's pages. This is how we made the saved file, on 27 December 2026."""
    root, found = core.HERE.parents[2], []
    for page in sorted(root.glob("chapter[0-4]_*/instructions/pages/*.md")):
        for block in page.read_text(encoding="utf-8").split("\n\n"):
            text = " ".join(block.split())
            plain = text[:1].isupper() and not re.search(r"[`$*_\[\]<>|#=\\{}@/]", text)
            if plain and text.count(".") >= 3:
                found.append(text)
    return list(dict.fromkeys(found))  # some pages share a paragraph


def spread(items: list, count: int) -> list:
    """Items at equal distances, so that they come from all over the course."""
    return [items[index] for index in torch.linspace(0, len(items) - 1, count).long().tolist()]


def copies_of(row: list[int], spaced: int, copies: int) -> list[int]:
    """The start of a paragraph, several times. As in running text, a space comes before each new
    copy, so these begin with another token, `spaced`.
    """
    return row + [spaced, *row[1:]] * (copies - 1)


def make_texts(count: int = COUNT) -> dict[str, Tensor]:
    """Tokens of every kind of text, as [text, token], each after a beginning-of-text token."""
    tokenizer, _ = core.load()
    chance = random.Random(0)
    source = [tokenizer(text).input_ids for text in paragraphs()]
    real = spread([ids[:LENGTH] for ids in source if len(ids) >= LENGTH], count)
    words = [core.token(f" {word}") for word in WORDS.split()]
    spaced = [core.token(f" {tokenizer.decode([ids[0]])}") for ids in real]
    mixed = [
        chance.sample([first, *ids[1:UNIT]], UNIT) for first, ids in zip(spaced, real, strict=True)
    ]
    lists = [chance.sample(words, UNIT) for _ in range(count)]

    def new_orders(row: list[int]) -> list[int]:
        """The same words in every copy, shuffled again after the first."""
        return sum((chance.sample(row, UNIT) for _ in range(COPIES - 1)), row)

    found = {
        REAL: real,
        BEGINNING: [
            copies_of(ids[:UNIT], first, COPIES) for first, ids in zip(spaced, real, strict=True)
        ],
        SCRAMBLED: [row * COPIES for row in mixed],
        RANDOM: [row * COPIES for row in lists],
        SHUFFLED: [new_orders(row) for row in lists],
    }
    start = tokenizer.bos_token_id
    return {name: torch.tensor([[start, *row] for row in rows]) for name, rows in found.items()}


def run(tokens: Tensor) -> Tensor:
    """GPT-2's logits, as [text, token, vocabulary]."""
    resid = core.embed(tokens)
    for index in range(core.LAYERS):
        resid, _ = core.run_block(index, resid)
    return core.lens(resid)


# The experiment


def score_lengths(score: Score, tokens: Tensor) -> Tensor:
    """The score after 1, 2, ... copies, or as many tokens of any text: [text, copies]."""
    found = []
    for few in tokens.split(8):
        logits = run(few)
        ends = [1 + UNIT * copies for copies in range(1, COPIES + 1)]
        found.append(torch.stack([score(logits[:, :end], few[:, :end]) for end in ends], dim=1))
    return torch.cat(found).float()


def beats(ours: Tensor, theirs: Tensor) -> Tensor:
    """1 where our score is higher, and a half for a tie."""
    return (ours > theirs).float() + (ours == theirs).float() / 2


def share_won(ours: Tensor, theirs: Tensor, paired: bool = False) -> dict:
    """How often one of our texts scores above one of theirs, over all pairs.

    The interval draws new texts on both sides. If text 3 of ours is made from text 3 of theirs,
    they are `paired`, and we draw them together.
    """
    wins = beats(ours[:, None], theirs[None])
    generator = torch.Generator().manual_seed(0)
    drawn = [  # how often each text is in each of 2000 draws
        torch.stack([torch.bincount(row, minlength=n) for row in rows]).float() / n
        for n in wins.shape
        for rows in [torch.randint(n, (2000, n), generator=generator)]
    ]
    means = (drawn[0] @ wins * drawn[0 if paired else 1]).sum(1)
    low, high = means.quantile(torch.tensor([0.025, 0.975])).tolist()
    return {"share": wins.mean().item(), "interval": [low, high]}


def repeats(ids: list[int]) -> float:
    """The share of three-token runs that the text already had before."""
    runs = list(zip(ids, ids[1:], ids[2:]))
    return 1 - len(set(runs)) / len(runs)


def loops(ids: list[int]) -> bool:
    """Does the text have the same three or more tokens three times in a row?"""
    return any(
        ids[start : start + size] == ids[start + size : start + 2 * size]
        and ids[start : start + size] == ids[start + 2 * size : start + 3 * size]
        for size in range(3, len(ids) // 3 + 1)
        for start in range(len(ids) - 3 * size + 1)
    )


def average(values: list[float]) -> dict:
    numbers = torch.tensor(values)
    return {"mean": numbers.mean().item(), "interval": core.interval(numbers)}


@torch.no_grad()
def written(score: Score = mean_log_prob) -> dict:
    """Score the saved texts that GPT-2 wrote, without the prompt, and count their repeats."""
    tokenizer, _ = core.load()
    stored = json.loads(WRITTEN.read_text(encoding="utf-8"))
    items, left_out = stored["texts"], stored["left out"].values()
    found = {str(tries): {"scores": [], "repeats": []} for tries in TRIES}
    for item in items:
        prompt = [tokenizer.bos_token_id, *tokenizer(item["prompt"]).input_ids]
        tokens = torch.tensor([prompt + item[tries] for tries in found])
        start = len(prompt) - 1  # its logits guess the first new token
        scores = score(run(tokens)[:, start:], tokens[:, start:])
        for (tries, row), value in zip(found.items(), scores, strict=True):
            row["scores"].append(float(value))
            row["repeats"].append(repeats(item[tries]))
    shown = next(item for item in items if item["prompt"] == SHOWN)
    pairs = list(zip(*(found[str(tries)]["repeats"] for tries in (TRIES[0], TRIES[-1]))))
    return {
        "prompts": len(items),
        "tokens": CHUNK * CHUNKS,
        "tries": {
            tries: {
                "score": average(row["scores"]),
                "repeats": average(row["repeats"]),
                "loops": sum(loops(item[tries]) for item in items),
            }
            for tries, row in found.items()
        },
        "more repeats with 16 tries than with 1": sum(last > first for first, last in pairs),
        "fewer": sum(last < first for first, last in pairs),
        "left out": len(left_out),
        "repeats without leaving any out": {
            tries: average(row["repeats"] + [one[tries] for one in left_out])["mean"]
            for tries, row in found.items()
        },
        "example": {
            "prompt": SHOWN,
            "loops": loops(shown[str(TRIES[-1])]),
            **{tries: " ".join(tokenizer.decode(shown[tries]).split()) for tries in found},
        },
    }


SHOWN = "The bakery on the corner sells"


@torch.no_grad()
def experiment(mean_log_prob: Score = mean_log_prob, count: int = COUNT) -> dict:
    """Let repeated words compete with real paragraphs of the same length."""
    tokenizer, _ = core.load()
    texts = make_texts(count)
    scores = {name: score_lengths(mean_log_prob, tokens) for name, tokens in texts.items()}
    totals = {name: row * UNIT * torch.arange(1, COPIES + 1) for name, row in scores.items()}
    alone = {name: row.diff(dim=1, prepend=torch.zeros(count, 1)) for name, row in totals.items()}
    stored = json.loads(WRITTEN.read_text(encoding="utf-8"))

    def words(name: str, end: int) -> str:
        return " ".join(tokenizer.decode(texts[name][0, 1 : 1 + end]).split())

    return {
        "texts of each kind": count,
        "score": {name: row.mean(0).tolist() for name, row in scores.items()},
        "score of the newest copy": {
            name: (row.mean(0) / UNIT).tolist() for name, row in alone.items()
        },
        "wins": {
            name: [
                share_won(scores[name][:, k], scores[REAL][:, k], paired=name in FROM_REAL)
                for k in range(COPIES)
            ]
            for name in KINDS
        },
        "stored, Pile prose": stored["Pile prose"],
        "example": {
            RANDOM: words(RANDOM, UNIT),
            SHUFFLED: words(SHUFFLED, UNIT * 2),
            SCRAMBLED: words(SCRAMBLED, UNIT),
            BEGINNING: words(BEGINNING, UNIT),
            REAL: words(REAL, UNIT * 4),
        },
    }


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def show(row: dict) -> str:
    low, high = row["interval"]
    return f"{row['mean']:.2f} [{low:.2f}, {high:.2f}]"


def shares(row: dict, key: str) -> str:
    low, high = row["interval"]
    return f"{percent(row[key])} [{percent(low)}, {percent(high)}]"


def summary(result: dict) -> str:
    """Every number that the guide quotes, with the texts themselves."""
    count, example = result["texts of each kind"], result["example"]
    lines = [
        f"{RANDOM}: {example[RANDOM]}",
        f"{SHUFFLED}: {example[SHUFFLED]} ...",
        f"{SCRAMBLED}: {example[SCRAMBLED]}",
        f"{BEGINNING}: {example[BEGINNING]}",
        f"real paragraph: {example[REAL]} ...",
        "",
        f"{f'copies of {UNIT} tokens':<44}"
        + "".join(f"{copies:>8}" for copies in range(1, COPIES + 1)),
        "average score",
    ]
    for name, row in result["score"].items():
        lines.append(f"  {name:<42}" + "".join(f"{value:>8.2f}" for value in row))
    lines.append("average score of the newest copy alone")
    for name in (REAL, RANDOM, SHUFFLED):
        row = result["score of the newest copy"][name]
        lines.append(f"  {name:<42}" + "".join(f"{value:>8.2f}" for value in row))
    lines.append(f"scores above a {REAL[:-1]} of the same length ({count} x {count} pairs)")
    for name, row in result["wins"].items():
        lines.append(f"  {name:<42}" + "".join(f"{percent(one['share']):>8}" for one in row))
    row = result["wins"][RANDOM][2]
    lines.append(
        f"  (three copies of random words: {shares(row, 'share')}, 95% interval over texts)"
    )
    row = "".join(f"{percent(value):>8}" for value in result["stored, Pile prose"]["wins"])
    lines += [
        "saved from an earlier run with the average log-probability, against other prose (the Pile)",
        f"  {RANDOM:<42}{row}",
    ]
    return "\n".join(lines)


def written_summary(texts: dict) -> str:
    """What the second run found."""
    everyone = [percent(value) for value in texts["repeats without leaving any out"].values()]
    lines = [
        (
            f"GPT-2 writes {texts['tokens']} tokens, {CHUNK} at a time, and we keep the best of n "
            f"({texts['prompts']} prompts)"
        ),
        f"{'n':>4}{'score':>24}{'three-token runs seen before':>32}{'loops':>8}",
    ]
    for tries, row in texts["tries"].items():
        repeated = shares(row["repeats"], "mean")
        lines.append(f"{tries:>4}{show(row['score']):>24}{repeated:>32}{row['loops']:>8}")
    lines += [
        (
            f"with 16 tries instead of 1: more repeats for "
            f"{texts['more repeats with 16 tries than with 1']} prompts, fewer for "
            f"{texts['fewer']}"
        ),
        "a loop is the same span of three or more tokens, three times in a row",
        (
            f"we left out {texts['left out']} more prompts because of what GPT-2 wrote; with them, "
            f"repeats go from {everyone[0]} to {everyone[-1]}"
        ),
        "",
        texts["example"]["prompt"] + " ...",
    ]
    for tries in texts["tries"]:
        lines.append(f"  n = {tries:<3} ... {texts['example'][tries][:150]} ...")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """How often each kind of text scores above a real paragraph, by the number of copies."""
    looks = {
        BEGINNING: (core.MUTED, "start of a paragraph,\nrepeated"),
        SCRAMBLED: (core.BLUE, "the same, scrambled,\nrepeated"),
        RANDOM: (core.ORANGE, "random words,\nrepeated"),
        SHUFFLED: (core.INK, "random words, repeated\nin a new order"),
    }
    copies = range(1, COPIES + 1)
    figure, axis = plt.subplots(figsize=(7.8, 4.8), layout="constrained")
    heights = {name: [100 * row["share"] for row in result["wins"][name]] for name in looks}
    for name, (color, _) in looks.items():
        axis.plot(copies, heights[name], "o-", color=color, linewidth=2.4, clip_on=False, zorder=3)
    band = [row["interval"] for row in result["wins"][RANDOM]]
    axis.fill_between(
        copies,
        [100 * low for low, _ in band],
        [100 * high for _, high in band],
        color=core.ORANGE,
        alpha=0.15,
        linewidth=0,
    )
    for name, height in zip(looks, spaced([heights[name][-1] for name in looks]), strict=True):
        color, words = looks[name]
        axis.text(6.2, height, words, color=color, fontweight="bold", fontsize=9.5, va="center")
    axis.set_xlim(0.8, 8.3)
    axis.set_ylim(-4, 104)
    axis.set_xticks(copies)
    axis.set_yticks(range(0, 101, 25), [f"{tick}%" for tick in range(0, 101, 25)])
    axis.set_xlabel(f"Copies of the same {UNIT} words", color=core.MUTED, x=0.38)
    axis.set_ylabel("Scores above a real paragraph", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "Repeated words against real paragraphs of the same length")


def spaced(heights: list[float], gap: float = 12) -> list[float]:
    """Push labels apart, from the top down, and keep the last ones inside the figure."""
    order = sorted(range(len(heights)), key=lambda one: (-heights[one], one))
    placed, limit = list(heights), 100.0
    for index in order:
        placed[index] = limit = min(heights[index], limit)
        limit -= gap
    floor = 2.0
    for index in reversed(order):
        placed[index] = max(placed[index], floor)
        floor = placed[index] + gap
    return placed


# Writing the texts. This takes minutes, so the experiment uses the saved ones.


@torch.no_grad()
def write(prompts: list[str], tries: int, seed: int = 0) -> list[list[int]]:
    """Write five tokens `tries` times, keep the try with the best score, and go on from there.

    All prompts need the same number of tokens. They share one random generator, so a text only
    comes out the same if the other prompts are the same too.
    """
    tokenizer, model = core.load()
    generator = torch.Generator().manual_seed(seed)

    def read(tokens: Tensor, start: int, kept: list) -> tuple[Tensor, list]:
        """Run new tokens. Return the log-probabilities of the next one, and what to keep."""
        place = torch.arange(start, start + tokens.shape[1])
        resid, new = model.transformer.wte(tokens) + model.transformer.wpe(place), []
        for index in range(core.LAYERS):
            resid, pair = core.run_block(index, resid, kept[index] if kept else None)
            new.append(pair)
        logits = core.lens(resid[:, -1])
        logits[:, tokenizer.eos_token_id] = -torch.inf  # never end the text
        return logits.log_softmax(-1), new

    tokens = core.encode(prompts)
    guess, kept = read(tokens, 0, [])
    text = tokens[:, :0]
    first = torch.arange(len(prompts)) * tries
    for _ in range(CHUNKS):
        rows = torch.arange(len(prompts)).repeat_interleave(tries)
        now, pairs = guess[rows], [tuple(part[rows] for part in pair) for pair in kept]
        chosen, scores = [], torch.zeros(len(rows))
        for step in range(CHUNK):
            pick = torch.multinomial(now.exp(), 1, generator=generator)
            scores += now.gather(1, pick)[:, 0]
            chosen.append(pick)
            now, pairs = read(pick, tokens.shape[1] + text.shape[1] + step, pairs)
        best = first + scores.view(-1, tries).argmax(1)
        text = torch.cat([text, torch.cat(chosen, dim=1)[best]], dim=1)
        guess, kept = now[best], [tuple(part[best] for part in pair) for pair in pairs]
    return text.tolist()


def write_again() -> None:
    """Let GPT-2 write the saved texts again."""
    stored = json.loads(WRITTEN.read_text(encoding="utf-8"))
    for tries in TRIES:
        texts = dict(zip(stored["prompts"], write_all(stored["prompts"], tries), strict=True))
        for item in stored["texts"]:
            item[str(tries)] = texts[item["prompt"]]
    save_texts(stored)


def write_all(prompts: list[str], tries: int) -> list[list[int]]:
    """Sixteen prompts at a time, to save memory."""
    return [
        text
        for start in range(0, len(prompts), 16)
        for text in write(prompts[start : start + 16], tries, seed=start)
    ]


def save_texts(stored: dict) -> None:
    """One line per text."""
    head = [f" {json.dumps(key)}: {json.dumps(stored[key])}," for key in stored if key != "texts"]
    texts = ",\n".join(f"  {json.dumps(item)}" for item in stored["texts"])
    body = "\n".join(["{", *head, ' "texts": [', texts, " ]", "}"])
    WRITTEN.write_text(body + "\n", encoding="utf-8")


# The check


def check(function: Score) -> None:
    check_with(function, 3, 6, 9)
    check_with(function, 5, 9, 7)
    check_with(function, 1, 5, 8)
    check_with(function, 4, 6, 10, shift=-150)  # GPT-2's logits can be this low


def check_with(function: Score, texts: int, length: int, vocabulary: int, shift: float = 1) -> None:
    """With texts of different lengths, the experiment passes a part of a longer tensor. So these
    logits aren't in one block of memory either.
    """
    generator = torch.Generator().manual_seed(length)
    logits = 2 * torch.randn(length, texts, vocabulary, generator=generator) + shift
    logits = logits.transpose(0, 1)
    tokens = torch.randint(vocabulary, (texts, length), generator=generator)
    before = logits.clone(), tokens.clone()
    answer = function(logits, tokens)
    assert_close(logits, before[0], msg="Your function changed `logits` itself.")
    assert_close(tokens, before[1], msg="Your function changed `tokens` itself.")
    assert isinstance(answer, Tensor), "Return a tensor. The experiment stacks your scores."
    assert answer.shape == (texts,), (
        f"Return one number per text, so shape ({texts},) for {texts} text(s). "
        f"Yours is {tuple(answer.shape)}."
    )
    answer = answer.float()
    assert answer.isfinite().all(), (
        "Your score isn't a finite number when all logits are very low, because their exp is 0. "
        "`log_softmax` avoids that."
    )

    def picked(scores: Tensor, words: Tensor) -> Tensor:
        return scores.gather(-1, words[..., None])[..., 0]

    log_probs = logits.log_softmax(-1)
    right = picked(log_probs[:, :-1], tokens[:, 1:])

    def same(other: Tensor) -> bool:
        return torch.allclose(answer, other, atol=1e-4, rtol=1e-4)

    assert not same(picked(log_probs, tokens).mean(1)), (
        "The logits at one token are the guess for the token after it. Shift one of them."
    )
    assert not same(picked(log_probs[:, 1:], tokens[:, :-1]).mean(1)), (
        "You shifted the wrong way. Compare the logits at token 0 with token 1."
    )
    assert not same(right.sum(1)), "Take the mean, or longer texts always lose."
    assert not same(right.sum(1) / length), (
        "Nothing guesses the first token, so there is one guess less than there are tokens."
    )
    assert not same(picked(logits[:, :-1], tokens[:, 1:]).mean(1)), (
        "These are raw logits. Turn them into log-probabilities first."
    )
    assert not same(-right.mean(1)), "That's the loss. A better guess should score higher."
    assert not same(right.exp().mean(1)), "Average the log-probabilities, not the probabilities."
    assert same(right.mean(1)), (
        "Not yet. Take the log-softmax over the vocabulary, pick the token that came next, "
        "and average over the text."
    )


BROKEN = '''
def broken_mean_log_prob(logits, tokens):
    log_probs = logits.log_softmax(dim=-1)
    came_next = tokens[:, 1:, None]
    in_context = log_probs[:, :-1].gather(-1, came_next)[..., 0]
    before_reading = log_probs[:, :1].expand(-1, came_next.shape[1], -1)
    alone = before_reading.gather(-1, came_next)[..., 0]  # GPT-2 has read nothing yet
    return (in_context - alone).mean(dim=1)  # how much did the context help?
'''
BROKEN_RUN = "w05.experiment(mean_log_prob=broken_mean_log_prob)"


if __name__ == "__main__":
    if "--write-texts" in sys.argv:
        write_again()
    elif "--written" in sys.argv:
        later("W05_written", written, written_summary)
    else:
        core.command("W05", experiment, summary, draw)
