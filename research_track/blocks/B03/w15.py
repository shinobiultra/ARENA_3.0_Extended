"""W15: is "50 words earlier" one direction in GPT-2's position embeddings?

We fit the embeddings with a straight line and one wave, then use either part to tell a word that
it stands somewhere else. A linear probe says how far the word moved. For three attention heads we
compare the attention with the one that they have after a genuine move. Then we ask what happens
when a word moves by the wave's whole period:

    python -m research_track.blocks.B03.w15 --period
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from functools import lru_cache

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import gpt2_core as core

HEADS = (3, 4, 7)  # of block 0, the three that look at the latest words most sharply
LENGTH = 1000  # tokens in a text, with the beginning-of-text token
HERE = torch.arange(250, 890, 20)  # the 32 words that we edit in every text
FAR = torch.arange(680, 981, 20)  # 16 words with room for steps of 650 places
GROUP = 8  # we also report every eight of them on their own
SHIFTS = (-50, -200)
LONG_SHIFTS = range(-50, -651, -50)
PERIODS = range(300, 1201, 10)
USUAL = slice(4, 1020)  # the first few and the last few embeddings are unlike the rest
AIMING = torch.arange(500, 801, 20)  # words whose aim we measure without the mask
SHOWN = 640  # the word in the first course text that we print
NOTHING, REAL, REST = "no edit", "real step", "real step minus the wave"
EDITS = (
    REAL,
    "line",
    "wave",
    "line and wave",
    REST,
    "wave, as short as what it leaves",
    "random, as short as what it leaves",
)
WORDS = """
    time year people way day man thing woman life child world school state family student group
    country problem hand part place case week company system program question work government
    number night point home water room mother area money story fact month lot right study book
    eye job word business issue side kind head house service friend father power hour game line
    end member law car city community name president team minute idea kid body information back
    parent face others level office door health person art war history party result change morning
    reason research girl guy moment air teacher force education
"""

Edit = Callable[[Tensor, Tensor, int, float], tuple[Tensor, Tensor]]


def line_and_wave(
    embeddings: Tensor, here: Tensor, shift: int, period: float
) -> tuple[Tensor, Tensor]:
    """Fit every coordinate of the embeddings with a constant, a line and one wave, all at once.
    Return how much the line and the wave each change from `here` to `here + shift`.

    `embeddings` is [position, 768] and `here` holds the positions of the edited words. Both
    returned tensors are [word, 768].
    """
    position = torch.arange(len(embeddings), dtype=torch.float64)
    angle = 2 * torch.pi * position / period
    features = torch.stack([torch.ones_like(position), position, angle.cos(), angle.sin()], dim=1)
    weights = torch.linalg.lstsq(features, embeddings.double()).solution  # [feature, 768]
    change = features[here + shift] - features[here]  # [word, feature]
    line = change[:, 1:2] @ weights[1:2]
    wave = change[:, 2:] @ weights[2:]
    return line.to(embeddings), wave.to(embeddings)


# Texts


def random_words(count: int) -> Tensor:
    """Texts that make no sense, so no head can lean on a sentence."""
    tokenizer, _ = core.load()
    tokens = torch.tensor([core.token(f" {word}") for word in WORDS.split()])
    generator = torch.Generator().manual_seed(0)
    picks = torch.randint(len(tokens), (count, LENGTH - 1), generator=generator)
    return with_start(tokens[picks], tokenizer.bos_token_id)


def course_pages(count: int) -> Tensor:
    """Consecutive pieces of the first four ARENA pages, code included."""
    tokenizer, _ = core.load()
    folder = core.HERE.parents[2] / "chapter0_fundamentals" / "instructions" / "pages"
    pages = sorted(folder.glob("*.md"))[:4]
    text = "\n".join(page.read_text(encoding="utf-8") for page in pages)
    size = count * (LENGTH - 1)
    tokens = tokenizer(text[: 8 * size], verbose=False).input_ids[:size]
    return with_start(torch.tensor(tokens).view(count, -1), tokenizer.bos_token_id)


def with_start(tokens: Tensor, start: int) -> Tensor:
    return torch.cat([torch.full((len(tokens), 1), start), tokens], dim=1)


# The two readers: a linear probe and three attention heads


def queries_and_keys(index: int, resid: Tensor) -> tuple[Tensor, Tensor]:
    """What each head of one block asks and offers. Both are [..., head, 64]."""
    block = core.load()[1].transformer.h[index]
    query, key, _ = block.attn.c_attn(block.ln_1(resid)).split(core.WIDTH, dim=-1)
    return query.unflatten(-1, (core.HEADS, -1)), key.unflatten(-1, (core.HEADS, -1))


def position_embeddings() -> Tensor:
    _, model = core.load()
    return model.transformer.wpe.weight


@lru_cache(maxsize=1)
def fit_probe() -> tuple[Tensor, Tensor]:
    """A ridge regression from embedding to position, fitted on every second position."""
    positions = torch.arange(1024, dtype=torch.float64)[USUAL][::2]
    states = position_embeddings().double()[USUAL][::2]
    center, middle = states.mean(0), positions.mean()
    moment = (states - center).T @ (states - center) / len(states)
    ridge = 0.01 * moment.diagonal().mean() * torch.eye(core.WIDTH, dtype=torch.float64)
    direction = torch.linalg.solve(
        moment + ridge, (states - center).T @ (positions - middle) / len(states)
    )
    return direction, middle - center @ direction


def read(states: Tensor) -> Tensor:
    direction, constant = fit_probe()
    return states.double() @ direction + constant


class Heads:
    """Some heads of block 0 on one text. Their input is a word's embedding plus its position's.

    We only edit what the query sees. Every key keeps its own position embedding.
    """

    def __init__(self, tokens: Tensor, heads: Sequence[int] = HEADS) -> None:
        _, model = core.load()
        self.tokens, self.heads = tokens, list(heads)
        self.words = model.transformer.wte(tokens)
        _, keys = queries_and_keys(0, self.words + position_embeddings()[: len(tokens)])
        self.keys = keys[:, self.heads].permute(1, 2, 0)

    def scores(self, here: Tensor, positions: Tensor) -> Tensor:
        """GPT-2's own scores as [head, word, place], as they are before the causal mask."""
        queries, _ = queries_and_keys(0, self.words[here] + positions)
        return queries[:, self.heads].transpose(0, 1) @ self.keys / queries.shape[-1] ** 0.5

    def attention(self, here: Tensor, positions: Tensor) -> Tensor:
        """The logarithm of the attention that GPT-2 really uses: nobody sees a later word."""
        later = torch.arange(len(self.tokens)) > here[:, None]
        scores = self.scores(here, positions).masked_fill(later, -torch.inf)
        return scores.log_softmax(-1)


def aim(scores: Tensor, here: Tensor) -> Tensor:
    """How many words after the asking word the median of its attention lies, without a mask.

    We leave out the beginning-of-text token, because GPT-2 treats it unlike any other.
    """
    attention = scores[..., 1:].softmax(-1)
    return (attention.cumsum(-1) < 0.5).sum(-1) + 1 - here


def divergence(genuine: Tensor, edited: Tensor) -> Tensor:
    """The KL divergence between two attentions, given as logarithms. One number per word."""
    return (genuine.exp() * (genuine - edited)).nan_to_num(0.0).sum(-1)


def overlap(genuine: Tensor, edited: Tensor) -> Tensor:
    """How much of two attentions, given as logarithms, lies on the same words. From 0 to 1."""
    return torch.minimum(genuine.exp(), edited.exp()).sum(-1)


# The edits


def best_period() -> tuple[int, dict]:
    """The wave that fits every second embedding best, and how well it predicts the others."""
    states = position_embeddings().double()[USUAL]
    position = torch.arange(1024, dtype=torch.float64)[USUAL]

    def explained(period: float | None) -> tuple[float, float]:
        columns = [torch.ones_like(position), position / 1000]
        if period:
            angle = 2 * torch.pi * position / period
            columns += [angle.cos(), angle.sin()]
        features = torch.stack(columns, dim=1)
        weights = torch.linalg.lstsq(features[::2], states[::2]).solution
        shares = []
        for start in (0, 1):
            wanted = states[start::2]
            missed = (wanted - features[start::2] @ weights).square().sum()
            shares.append(1 - (missed / (wanted - wanted.mean(0)).square().sum()).item())
        return shares[0], shares[1]

    period = max(PERIODS, key=lambda one: explained(one)[0])
    return period, {"line": explained(None)[1], "line and wave": explained(period)[1]}


def resized(step: Tensor, like: Tensor) -> Tensor:
    """Keep each word's direction and take the other step's length."""
    return step * like.norm(dim=1, keepdim=True) / step.norm(dim=1, keepdim=True).clamp(min=1e-9)


def steps(line_and_wave: Edit, here: Tensor, shift: int, period: float) -> dict[str, Tensor]:
    """Everything we add to a word's position embedding, as [word, 768]."""
    table = position_embeddings()
    line, wave = (part.to(table) for part in line_and_wave(table, here, shift, period))
    real = table[here + shift] - table[here]
    noise = torch.randn(wave.shape, generator=torch.Generator().manual_seed(0))
    found = (
        real,
        line,
        wave,
        line + wave,
        real - wave,
        resized(wave, real - wave),
        resized(noise, real - wave),
    )
    return dict(zip(EDITS, found, strict=True))


# The experiment


def missed(text: Heads, here: Tensor, shift: int, step: Tensor | float) -> Tensor:
    """How far the attention after an edit is from the one after a genuine move, [head, word]."""
    table = position_embeddings()
    genuine = text.attention(here, table[here + shift])
    return divergence(genuine, text.attention(here, table[here] + step))


def on_the_same_words(texts: list[Heads], here: Tensor, shift: int, step: Tensor | float) -> dict:
    """How much of the attention lands on the words that it finds after a genuine move."""
    table, shares = position_embeddings(), []
    for text in texts:
        genuine = text.attention(here, table[here + shift])
        shares.append(overlap(genuine, text.attention(here, table[here] + step)).mean().double())
    return average(torch.stack(shares))


def average(values: Tensor) -> dict:
    """The average over texts, with its 95% interval."""
    return {"mean": values.mean().item(), "interval": core.interval(values)}


def asking_words(shift: int) -> Tensor:
    """The words we edit. A long step needs words that stand late enough in the text."""
    return HERE if shift >= -240 else FAR


def share(left: Tensor, before: Tensor) -> dict:
    """How much of the divergence an edit removes: 0 for no edit, 1 for the genuine move.

    Both tensors are [text, head, word]. We work out one share per text.
    """
    removed = 1 - left.mean((1, 2)) / before.mean((1, 2))
    return {"removed": removed.mean().item(), "interval": core.interval(removed)}


def probe_move(here: Tensor, step: Tensor) -> float:
    states = position_embeddings()[here]
    return (read(states + step) - read(states)).mean().item()


def compare(line_and_wave: Edit, texts: list[Heads], shift: int, period: float) -> dict:
    """Try every edit on every text, and split the main numbers by head and by place."""
    here = asking_words(shift)
    before = torch.stack([missed(text, here, shift, 0.0) for text in texts])
    edits = {}
    for name, step in steps(line_and_wave, here, shift, period).items():
        left = torch.stack([missed(text, here, shift, step) for text in texts])
        groups = zip(left.split(GROUP, 2), before.split(GROUP, 2), strict=True)
        edits[name] = {
            "length": step.norm(dim=1).mean().item(),
            "probe": probe_move(here, step),
            **share(left, before),
            "on the same words": on_the_same_words(texts, here, shift, step),
            "by place": [share(*group)["removed"] for group in groups],
            "by head": by_head(left, before),
        }
    return {
        "words per text": len(here),
        "divergence without an edit": before.mean().item(),
        "on the same words without an edit": on_the_same_words(texts, here, shift, 0.0),
        "spread evenly": spread_evenly(texts, here, shift),
        "edits": edits,
    }


def every_head(line_and_wave: Edit, tokens: Tensor, shift: int, period: float) -> dict:
    """The line and the wave again, for all twelve heads of block 0, together and one by one."""
    texts, here = [Heads(row, range(core.HEADS)) for row in tokens], asking_words(shift)
    before = torch.stack([missed(text, here, shift, 0.0) for text in texts])
    found = steps(line_and_wave, here, shift, period)
    result = {}
    for name in ("line", "wave"):
        left = torch.stack([missed(text, here, shift, found[name]) for text in texts])
        result[name] = share(left, before) | {"by head": by_head(left, before)}
    return result


def by_head(left: Tensor, before: Tensor) -> list[float]:
    return [share(left[:, [head]], before[:, [head]])["removed"] for head in range(before.shape[1])]


def spread_evenly(texts: list[Heads], here: Tensor, shift: int) -> dict:
    """What a head would score that ignores the words and looks at all earlier ones equally."""
    table = position_embeddings()
    later = torch.arange(LENGTH) > here[:, None]
    evenly = torch.zeros(len(here), LENGTH).masked_fill(later, -torch.inf).log_softmax(-1)
    before = torch.stack([missed(text, here, shift, 0.0) for text in texts])
    genuine = [text.attention(here, table[here + shift]) for text in texts]
    left = torch.stack([divergence(one, evenly) for one in genuine])
    same = torch.stack([overlap(one, evenly).mean().double() for one in genuine])
    return {**share(left, before), "on the same words": average(same)}


def without_an_edit(texts: list[Heads]) -> dict:
    """Where the three heads look, and where they would look without the mask."""
    table = position_embeddings()
    back, aims, beyond = [], [], []
    for text in texts:
        back.append(HERE - text.attention(HERE, table[HERE]).argmax(-1))
        scores = text.scores(AIMING, table[AIMING])
        aims.append(aim(scores, AIMING).float().mean(1))
        later = torch.arange(LENGTH) > AIMING[:, None]
        beyond.append((scores.softmax(-1) * later).sum(-1).mean())
    return {
        "largest on one of the last three": (torch.stack(back) < 3).double().mean().item(),
        "aim without the mask": torch.stack(aims).mean(0).tolist(),
        "share on later words without the mask": torch.stack(beyond).mean().item(),
    }


def example(line_and_wave: Edit, text: Heads, shift: int, period: float) -> dict:
    """One word from the course pages, told that it stands elsewhere. Where does head 0.7 look?"""
    tokenizer, _ = core.load()
    table, here = position_embeddings(), torch.tensor([SHOWN])
    found = steps(line_and_wave, here, shift, period)

    def words(start: int, stop: int) -> str:
        return " ".join(tokenizer.decode(text.tokens[start:stop]).split())

    looks = {}
    for name in (NOTHING, REAL, "line", "wave"):
        step = found.get(name, 0.0)
        attention = text.attention(here, table[here] + step)[HEADS.index(7), 0].exp()
        place = int(attention.argmax())
        near = attention[max(place - 5, 0) : place + 6].sum().item()
        looks[name] = {
            "words back": SHOWN - place,
            "there": words(place - 3, place + 4) if place > 3 else "",
            "attention within five words of it": near,
        }
    return {"told": shift, "text up to the word": words(SHOWN - 7, SHOWN + 1), "head 0.7": looks}


@torch.no_grad()
def experiment(
    line_and_wave: Edit = line_and_wave, count: int = 12, shifts: Sequence[int] = SHIFTS
) -> dict:
    """Tell words that they stand 50 or 200 places earlier. Ask a probe and three heads.

    `shifts` may hold other distances from -630 to 130.
    """
    if not all(-630 <= shift <= 130 and shift for shift in shifts):
        raise ValueError("Choose shifts from -630 to 130, but not 0.")
    period, explained = best_period()
    between = torch.arange(1024)[USUAL][1::2]  # the probe was fitted on their neighbours
    errors = (read(position_embeddings()[between]) - between).abs()
    tokens = {"random words": random_words(count), "course pages": course_pages(count)}
    texts = {name: [Heads(row) for row in rows] for name, rows in tokens.items()}
    return {
        "texts of each kind": count,
        "probe error on positions in between": {
            "mean": errors.mean().item(),
            "largest": errors.max().item(),
        },
        "period": period,
        "explained on positions in between": explained,
        "without an edit": {name: without_an_edit(rows) for name, rows in texts.items()},
        "shifts": {
            str(shift): {
                name: compare(line_and_wave, rows, shift, period) for name, rows in texts.items()
            }
            for shift in shifts
        },
        "all twelve heads": {
            str(shift): {
                name: every_head(line_and_wave, rows, shift, period)
                for name, rows in tokens.items()
            }
            for shift in shifts
        },
        "example": example(line_and_wave, texts["course pages"][0], shifts[-1], period),
    }


@torch.no_grad()
def one_period(line_and_wave: Edit = line_and_wave, count: int = 12) -> dict:
    """Longer and longer steps, up to the wave's whole period and beyond. Which part is enough?"""
    period, _ = best_period()
    table, texts = position_embeddings(), [Heads(row) for row in random_words(count)]

    shifts = {}
    for shift in LONG_SHIFTS:
        line, wave = (part.to(table) for part in line_and_wave(table, FAR, shift, period))
        ways = {NOTHING: 0.0, "line": line, "wave": wave, "line and wave": line + wave}
        shifts[str(shift)] = {
            name: on_the_same_words(texts, FAR, shift, step) for name, step in ways.items()
        } | {"spread evenly": spread_evenly(texts, FAR, shift)["on the same words"]}
    # At exactly one period, try other words, and a line fitted without the first 100 places.
    earlier, inside = torch.arange(570, 671, 10), table[100:1000]
    line_earlier, _ = line_and_wave(table, earlier, -period, period)
    line_inside, _ = line_and_wave(inside, FAR - 100, -period, period)
    controls = {
        "words from 570 to 670, no edit": (earlier, 0.0),
        "words from 570 to 670, line": (earlier, line_earlier.to(table)),
        "line fitted on places 100 to 999": (FAR, line_inside.to(table)),
    }
    step = table[FAR - period] - table[FAR]
    line, _ = line_and_wave(table, FAR, -period, period)
    looks = {NOTHING: 0.0, REAL: step, "line": line.to(table)}
    return {
        "period": period,
        "texts": count,
        "words per text": len(FAR),
        "shifts": shifts,
        "at one period": {
            name: on_the_same_words(texts, here, -period, step)
            for name, (here, step) in controls.items()
        },
        "head 0.7 looks back": {name: looks_back(texts, one) for name, one in looks.items()},
    }


def looks_back(texts: list[Heads], step: Tensor | float) -> int:
    """How far back a typical word has its largest attention in head 0.7. This is a median."""
    table = position_embeddings()
    places = [text.attention(FAR, table[FAR] + step)[HEADS.index(7)].argmax(-1) for text in texts]
    return int((FAR - torch.stack(places)).median())


# What we print and draw


def signed(value: float) -> str:
    return f"{round(value, 1) + 0.0:+.1f}"  # adding zero turns -0.0 into +0.0


def percent(share: float) -> str:
    return f"{100 * share + 0.0:.0f}%".replace("-0%", "0%")


def show(row: dict) -> str:
    low, high = (100 * edge for edge in row["interval"])
    return f"{percent(row['removed'])} [{low:.0f}, {high:.0f}]"


def summary(result: dict) -> str:
    """Every number that the guide quotes, then one word and the places that head 0.7 looks at."""
    probe = result["probe error on positions in between"]
    explained = {
        name: percent(one) for name, one in result["explained on positions in between"].items()
    }
    lines = [
        (
            f"linear probe, between the positions it was fitted on: off by {probe['mean']:.1f} words "
            f"on average, {probe['largest']:.1f} at most"
        ),
        (
            f"variance explained there: line {explained['line']}, line and wave "
            f"{explained['line and wave']} (the wave repeats after {result['period']} positions)"
        ),
        "",
    ]
    for name, row in result["without an edit"].items():
        aims = ", ".join(f"{value:+.0f}" for value in row["aim without the mask"])
        lines += [
            (
                f"{name}: the largest attention falls on one of the last three words for "
                f"{percent(row['largest on one of the last three'])} of the words"
            ),
            (
                f"  without the mask, {percent(row['share on later words without the mask'])} would go "
                f"to later words, and the three heads would aim at {aims}"
            ),
        ]
    lines += [
        "",
        "how much of the genuine change each edit makes: 0% is no edit, 100% the real step",
        (
            f"({result['texts of each kind']} texts of each kind, 95% intervals over texts, then the "
            f"range over groups of {GROUP} edited words)"
        ),
    ]
    for shift, kinds in result["shifts"].items():
        first = next(iter(kinds.values()))
        groups = len(first["edits"][REAL]["by place"])
        lines += [
            "",
            f"{f'told {shift} words':<34}{'length':>7}{'probe':>8}"
            + "".join(f"{f'heads, {name}':>40}" for name in kinds),
            f"  {first['words per text']} edited words per text, in {groups} groups",
            f"  {'KL divergence without an edit':<47}"
            + "".join(f"{row['divergence without an edit']:>40.2f}" for row in kinds.values()),
        ]
        for name in EDITS:
            rows = [row["edits"][name] for row in kinds.values()]
            cells = ""
            for row in rows:
                low, high = (100 * pick(row["by place"]) for pick in (min, max))
                cells += f"{show(row):>24}{f'{low:.0f} to {high:.0f}':>16}"
            lines.append(
                f"  {name:<32}{rows[0]['length']:>7.2f}{signed(rows[0]['probe']):>8}{cells}"
            )
        rows = [row["spread evenly"] for row in kinds.values()]
        cells = "".join(f"{show(row):>24}{'':>16}" for row in rows)
        lines.append(f"  {'no step, attention spread evenly':<47}{cells}".rstrip())
        for name in ("line", "wave"):
            rows = [kind[name] for kind in result["all twelve heads"][shift].values()]
            cells = "".join(f"{show(row):>24}{'':>16}" for row in rows)
            lines.append(f"  {f'{name}, all 12 heads of block 0':<47}{cells}".rstrip())
        lines.append("  attention on the same words as after the genuine move, random words")
        random = kinds["random words"]
        same = {NOTHING: random["on the same words without an edit"]}
        same |= {name: random["edits"][name]["on the same words"] for name in ("line", "wave")}
        same["spread evenly"] = random["spread evenly"]["on the same words"]
        lines += [f"    {name:<16}{on_words(row)}" for name, row in same.items()]
        lines.append("  each of the 12 heads by itself, random words")
        for name in ("line", "wave"):
            alone = result["all twelve heads"][shift]["random words"][name]["by head"]
            lines.append(f"    {name:<8}" + "".join(f"{percent(value):>7}" for value in alone))
    return "\n".join([*lines, "", *show_example(result["example"])])


def show_example(shown: dict) -> list[str]:
    told = f"{abs(shown['told'])} {'earlier' if shown['told'] < 0 else 'later'}"
    lines = [f"one asking word, told {told}: ... {shown['text up to the word']}"]
    for name, row in shown["head 0.7"].items():
        lines.append(
            f"  {name:<10}head 0.7 looks {row['words back']:>3} words back "
            f"({percent(row['attention within five words of it'])} within five words): {row['there']}"
        )
    return lines


def on_words(row: dict) -> str:
    low, high = (100 * edge for edge in row["interval"])
    return f"{percent(row['mean'])} [{low:.0f}, {high:.0f}]"


def period_summary(result: dict) -> str:
    """Every number that the guide quotes after the second prediction."""
    ways = list(next(iter(result["shifts"].values())))
    lines = [
        (
            "how much of three heads' attention lands on the same words as after the genuine move "
            f"({result['texts']} texts of random words, {result['words per text']} words in each)"
        ),
        f"the wave repeats after {result['period']} positions",
        "",
        f"{'told':<8}" + "".join(f"{way:>16}" for way in ways),
    ]
    for shift, row in result["shifts"].items():
        lines.append(f"{shift:<8}" + "".join(f"{on_words(row[way]):>16}" for way in ways))
    lines += ["", f"told -{result['period']}, with"]
    lines += [f"  {name:<36}{on_words(row)}" for name, row in result["at one period"].items()]
    lines += ["", f"where a typical word makes head 0.7 look most, told -{result['period']}"]
    lines += [
        f"  {name:<12}{back:>4} words back" for name, back in result["head 0.7 looks back"].items()
    ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """For each edit, how much of the genuine change the probe and the heads show."""
    labels = {
        REAL: "Real step",
        "line": "Line",
        "wave": "Wave",
        "line and wave": "Line and wave",
        REST: "Real step minus the wave",
        "wave, as short as what it leaves": "Wave, cut to that length",
        "random, as short as what it leaves": "Random, of that length",
    }
    shifts = result["shifts"]
    figure, axes = plt.subplots(
        1, len(shifts), figsize=(8.8, 4.4), sharey=True, layout="constrained", squeeze=False
    )
    for axis, (shift, kinds) in zip(axes[0], shifts.items(), strict=True):
        edits = kinds["random words"]["edits"]
        for y, name in enumerate(labels):
            row = edits[name]
            values = 100 * row["probe"] / int(shift), 100 * row["removed"]
            axis.plot(values, (y, y), color=core.GRID, linewidth=4, zorder=1)
            for value, color, size in zip(values, (core.BLUE, core.ORANGE), (11, 7), strict=True):
                axis.plot(value, y, "o", color=color, markersize=size, zorder=2)
        distance = "earlier" if int(shift) < 0 else "later"
        axis.set_title(
            f"Told: {abs(int(shift))} words {distance}", loc="left", color=core.INK, fontsize=11
        )
        axis.set_ylim(len(labels) - 0.5, -0.6)
        axis.set_xlabel("Share of the genuine change (%)", color=core.MUTED)
        core.style(axis)
    axes[0, 0].set_yticks(range(len(labels)), list(labels.values()))
    axes[0, 0].tick_params(axis="y", colors=core.INK)
    keys = ((core.BLUE, 11, "what the probe says"), (core.ORANGE, 7, "what three heads look at"))
    handles = [
        plt.Line2D([], [], color=color, marker="o", linestyle="", markersize=size, label=label)
        for color, size, label in keys
    ]
    figure.legend(
        handles=handles, loc="outside lower right", ncols=2, frameon=False, labelcolor=core.INK
    )
    return core.titled(figure, "What each edit does to the two readers")


def draw_period(result: dict) -> Figure:
    """How well the line, the wave and both imitate the genuine move, for longer and longer steps."""
    figure, axis = plt.subplots(figsize=(8.8, 4.2), layout="constrained")
    far = [-int(shift) for shift in result["shifts"]]
    looks = {
        "line and wave": (core.INK, "Line and wave", 1.6, "--"),
        "wave": (core.ORANGE, "Only the wave", 2.4, "-"),
        "line": (core.BLUE, "Only the line", 2.4, "-"),
        NOTHING: (core.MUTED, "No edit", 1.6, ":"),
    }
    for name, (color, label, width, style) in looks.items():
        heights = [100 * row[name]["mean"] for row in result["shifts"].values()]
        axis.plot(far, heights, style, marker="o", markersize=4, color=color, lw=width, label=label)
    axis.axvline(result["period"], color=core.GRID, linewidth=8, zorder=0)
    axis.text(result["period"], 103, "one period", ha="center", color=core.MUTED, fontsize=9)
    axis.set_ylim(-4, 112)
    axis.set_yticks(range(0, 101, 25))
    axis.set_xticks(far)
    axis.set_xlabel("How many places earlier we tell the word that it stands", color=core.MUTED)
    axis.set_ylabel("Attention on the right words (%)", color=core.MUTED)
    core.style(axis)
    figure.legend(loc="outside lower right", ncols=4, frameon=False, labelcolor=core.INK)
    return core.titled(figure, "Which part leads the heads to the right words?")


# The check


def check(function: Edit) -> None:
    for period, shift in ((17.0, -7), (23.0, 5)):
        check_with(function, period, shift)


def check_with(function: Edit, period: float, shift: int) -> None:
    generator = torch.Generator().manual_seed(0)
    position = torch.arange(90, dtype=torch.float64)
    here = torch.tensor([30, 41, 53, 60, 77])

    def columns(per_step: float) -> Tensor:
        angle = per_step * position
        return torch.stack([torch.ones_like(position), position, angle.cos(), angle.sin()], dim=1)

    turn = 2 * torch.pi / period
    features = columns(turn)
    truth = torch.randn(4, 6, generator=generator, dtype=torch.float64)
    truth[1] /= 10
    noise = torch.randn(90, 6, generator=generator, dtype=torch.float64)
    embeddings = (features @ truth + 0.3 * noise).float()
    kept = embeddings.clone(), here.clone()

    def part(kinds: list[int], fitted: list[int], table: Tensor = features) -> Tensor:
        """The change in some columns, when `fitted` are the columns of the fit."""
        weights = torch.linalg.lstsq(table[:, fitted], embeddings.double()).solution
        chosen = [fitted.index(kind) for kind in kinds]
        return ((table[here + shift] - table[here])[:, kinds] @ weights[chosen]).float()

    answer = function(embeddings, here, shift, period)
    assert_close(embeddings, kept[0], msg="Your function changed `embeddings` itself.")
    assert_close(here, kept[1], msg="Your function changed `here` itself.")
    assert isinstance(answer, (tuple, list)) and len(answer) == 2, (
        "Return two tensors: the change from the line, then the change from the wave."
    )
    line, wave = (one.float() for one in answer)
    size = (len(here), embeddings.shape[1])
    assert line.shape == size and wave.shape == size, "Return one row per word in `here`."
    everything = [0, 1, 2, 3]
    right = part([1], everything), part([2, 3], everything)

    def same(one: Tensor, other: Tensor) -> bool:
        return torch.allclose(one, other, atol=2e-3, rtol=1e-3)

    assert not (same(line, right[1]) and same(wave, right[0])), "Return the line first."
    assert not (same(line, -right[0]) and same(wave, -right[1])), (
        "Subtract the old position from the new one, not the other way around."
    )
    assert not same(line, part([1], [0, 1])) and not same(wave, part([2, 3], [0, 2, 3])), (
        "Fit the constant, the line and the wave together, in one least-squares fit."
    )
    assert not same(line, part([1], [1, 2, 3])), "The fit also needs a constant column."
    assert not same(wave, part([2, 3], everything, columns(1 / period))), (
        "The wave should come back after `period` positions, so the angle needs a factor 2 pi."
    )
    assert not same(wave, part([2], everything)) and not same(wave, part([2], [0, 1, 2])), (
        "One wave needs a cosine and a sine, or its crests can't move."
    )
    assert not same(wave, wave[:1].expand_as(wave)), (
        "Your wave part is the same for every word. The change depends on where the word stands."
    )
    message = (
        "The {} part should be its columns at `here + shift` minus those at `here`, times the fit."
    )
    assert same(line, right[0]), message.format("line")
    assert same(wave, right[1]), message.format("wave")


BROKEN = '''
def broken_line_and_wave(embeddings, here, shift, period):
    position = torch.arange(len(embeddings), dtype=torch.float64)
    angle = 2 * torch.pi * position / period
    features = torch.stack([torch.ones_like(position), position, angle.cos(), angle.sin()], dim=1)
    weights = torch.linalg.lstsq(features, embeddings.double()).solution
    every = torch.arange(-shift, len(embeddings))
    steps = features[every + shift] - features[every]
    change = steps.mean(0).expand(len(here), -1)  # average the noise away
    line, wave = change[:, 1:2] @ weights[1:2], change[:, 2:] @ weights[2:]
    return line.to(embeddings), wave.to(embeddings)
'''
BROKEN_RUN = "w15.experiment(line_and_wave=broken_line_and_wave, count=6)"


if __name__ == "__main__":
    if "--period" in sys.argv:
        sys.argv.remove("--period")
        core.command("W15_period", one_period, period_summary, draw_period)
    else:
        core.command("W15", experiment, summary, draw)
