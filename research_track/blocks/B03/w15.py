"""W15: is "50 words earlier" one direction in GPT-2's position embeddings?

We fit the embeddings with a straight line and one wave, then use either part to tell a word that
it stands 50 places earlier. A linear probe and three attention heads each say how far it moved.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import gpt2_core as core

HEADS = (3, 4, 7)  # of block 0, the three that look at the latest words most sharply
LENGTH = 1000  # tokens in a text, with the beginning-of-text token
START = 500  # the first word we edit, then every 20th up to 300 places later
SHIFT, FAR_SHIFT = -50, -200
PERIODS = range(300, 1201, 10)
USUAL = slice(4, 1020)  # the first few and the last few embeddings are unlike the rest
BORROWED_FROM = (-200, -100, 0, 100, 200, 300)
OTHER_STARTS = (300, 400, 500, 600)
OTHER_PERIODS = (270, 500, 600, 1100)  # about half, a little off, and twice the best one
JUMP = 200  # an aim that moves further than this has skipped to another crest of the wave
LAST_WORDS = 10
SHOWN = 640  # the word in the first course text that we print
EDITS = (
    "real step",
    "line",
    "wave",
    "line and wave",
    "real step minus the wave",
    "wave, as short as the line",
    "line, as long as the wave",
    "random",
)
BY_WORD = ("line", "line, as long as the wave", "wave", "wave, as short as the line")
PLOTTED = ("real step", "line", "wave", "line and wave", "random")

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


def places(start: int = START) -> Tensor:
    if not 200 <= start < LENGTH - 300:
        raise ValueError("Start between 200 and 699. An edit reaches 200 back, the words 300 on.")
    return torch.arange(start, start + 301, 20)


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
    """Three heads of block 0 on one text. Their input is a word's embedding plus its position's.

    We only edit what the query sees. Every key keeps its own position embedding.
    """

    def __init__(self, tokens: Tensor) -> None:
        _, model = core.load()
        self.tokens = tokens
        self.words = model.transformer.wte(tokens)
        _, keys = queries_and_keys(0, self.words + position_embeddings()[: len(tokens)])
        self.keys = keys[:, list(HEADS)].permute(1, 2, 0)

    def scores(self, here: Tensor, positions: Tensor) -> Tensor:
        """GPT-2's own scores as [head, word, place], as they are before the causal mask."""
        queries, _ = queries_and_keys(0, self.words[here] + positions)
        return queries[:, list(HEADS)].transpose(0, 1) @ self.keys / queries.shape[-1] ** 0.5


def aim(scores: Tensor, here: Tensor) -> Tensor:
    """How many words after the asking word the median of its attention lies, without a mask.

    We leave out the beginning-of-text token, because GPT-2 treats it unlike any other.
    """
    attention = scores[..., 1:].softmax(-1)
    return (attention.cumsum(-1) < 0.5).sum(-1) + 1 - here


def masked(scores: Tensor, here: Tensor) -> Tensor:
    """The attention that GPT-2 really uses: nobody sees a later word."""
    later = torch.arange(scores.shape[-1]) > here[:, None]
    return scores.masked_fill(later, -torch.inf).softmax(-1)


def strongest(scores: Tensor, here: Tensor) -> Tensor:
    """How many words before the asking word the largest attention lies, with the mask."""
    return here - masked(scores, here).argmax(-1)


def on_last_words(attention: Tensor, here: Tensor) -> Tensor:
    """The share of attention on the word itself and the nine before it."""
    places = here[:, None] - torch.arange(LAST_WORDS)
    return attention.gather(-1, places.expand(len(attention), -1, -1)).sum(-1)


# The experiment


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
    """Everything we add to a word's position embedding, as [direction, word, 768]."""
    table = position_embeddings()
    line, wave = (part.to(table) for part in line_and_wave(table, here, shift, period))
    real = table[here + shift] - table[here]
    length = real.norm(dim=1, keepdim=True)
    generator = torch.Generator().manual_seed(0)
    random = torch.randn(8, 1, core.WIDTH, generator=generator)
    found = {
        "real step": real,
        "line": line,
        "wave": wave,
        "line and wave": line + wave,
        "real step minus the wave": real - wave,
        "wave, as short as the line": resized(wave, line),
        "line, as long as the wave": resized(line, wave),
    }
    stacked = {name: step[None] for name, step in found.items()}
    return stacked | {"random": length * random / random.norm(dim=-1, keepdim=True)}


def average(values: Tensor) -> dict:
    """The mean over texts, with an interval. One number per text."""
    return {"mean": values.mean().item(), "interval": core.interval(values)}


def moves(texts: list[Heads], here: Tensor, step: Tensor) -> Tensor:
    """How far each word's aim moves, as [text, direction, head, word]."""
    table = position_embeddings()
    rows = []
    for text in texts:
        before = aim(text.scores(here, table[here]), here)
        after = [aim(text.scores(here, table[here] + one), here) for one in step]
        rows.append(torch.stack(after) - before)
    return torch.stack(rows).float()


def probe_move(here: Tensor, step: Tensor) -> float:
    states = position_embeddings()[here]
    return (read(states + step) - read(states)).mean().item()


def compare(texts: list[Heads], here: Tensor, found: dict[str, Tensor]) -> dict:
    table = position_embeddings()
    before = [text.scores(here, table[here]) for text in texts]
    aims = torch.stack([aim(scores, here) for scores in before]).float()
    later = torch.arange(LENGTH) > here[:, None]
    beyond = [(scores.softmax(-1) * later).sum(-1).mean() for scores in before]
    back = torch.stack([strongest(scores, here) for scores in before])
    edits = {}
    for name, step in found.items():
        moved = moves(texts, here, step)
        edits[name] = {
            "probe": probe_move(here, step),
            "aim": average(moved.mean((1, 2, 3))),
            "median aim": moved.median().item(),
            "aim by word": moved.mean((0, 1, 2)).tolist(),
            "length": step.norm(dim=-1).mean().item(),
            "largest move": moved.abs().max().item(),
        }
    return {
        "texts": len(texts),
        "aim of each head": {
            f"0.{head}": value
            for head, value in zip(HEADS, aims.mean((0, 2)).tolist(), strict=True)
        },
        "share on later words": torch.stack(beyond).mean().item(),
        "strongest with the mask": {
            "the word itself": (back == 0).float().mean().item(),
            "one of the last three": (back < 3).float().mean().item(),
        },
        "edits": edits,
    }


def with_mask(texts: list[Heads], here: Tensor, found: dict[str, Tensor]) -> dict:
    """The share of the attention on the last ten words, in GPT-2 as it is."""
    table = position_embeddings()

    def share(text: Heads, step: Tensor) -> Tensor:
        """The average over directions, heads and words."""
        attention = [masked(text.scores(here, table[here] + one), here) for one in step]
        return torch.stack([on_last_words(one, here) for one in attention]).mean()

    found = {"no edit": torch.zeros(1, len(here), core.WIDTH)} | found
    return {
        name: average(torch.stack([share(text, step) for text in texts]))
        for name, step in found.items()
    }


def borrowed(texts: list[Heads], here: Tensor) -> dict:
    """Take the real step from another place in the table and use it here."""
    table = position_embeddings()
    rows = {}
    for away in BORROWED_FROM:
        step = (table[here + away + SHIFT] - table[here + away])[None]
        rows[str(away)] = {
            "probe": probe_move(here, step),
            "aim": average(moves(texts, here, step).mean((1, 2, 3))),
        }
    return rows


def famous_head(texts: Tensor, here: Tensor) -> dict:
    """How much head 4.11 looks one word back when we edit the asking word's position.

    This edit goes in before block 0, and the word then passes through blocks 0 to 3.
    """
    _, model = core.load()
    table = position_embeddings()
    kinds = {
        "no edit": table[here],
        "position 50 earlier": table[here + SHIFT],
        "no position at all": torch.zeros(len(here), core.WIDTH),
    }
    vectors = torch.stack(list(kinds.values()), dim=1)  # [word, kind, 768]
    shares = []
    for tokens in texts:
        resid, before = core.embed(tokens[None, : int(here.max())]), []
        for index in range(5):
            resid, kept = core.run_block(index, resid)
            before.append(kept)
        rows = []
        for place, positions in zip(here.tolist(), vectors, strict=True):
            earlier = [(key[:, :, :place], value[:, :, :place]) for key, value in before]
            resid = (model.transformer.wte(tokens[place]) + positions)[:, None]
            for index in range(4):
                resid, _ = core.run_block(index, resid, earlier[index])
            query, own = (part[:, 0, 11] for part in queries_and_keys(4, resid))
            scores = torch.cat([query @ earlier[4][0][0, 11].T, (query * own).sum(1)[:, None]], 1)
            rows.append((scores / own.shape[-1] ** 0.5).softmax(-1)[:, place - 1])
        shares.append(torch.stack(rows).mean(0))
    return {
        name: average(values) for name, values in zip(kinds, torch.stack(shares).T, strict=True)
    }


def by_place(texts: list[Heads]) -> dict:
    """Where the heads aim without an edit, for words in different parts of the text."""
    table = position_embeddings()
    rows = {}
    for first in range(200, 800, 100):
        here = torch.arange(first, first + 100, 20)
        aims = torch.stack([aim(text.scores(here, table[here]), here) for text in texts])
        rows[f"{first}-{first + 80}"] = aims.float().mean().item()
    return rows


def other_starts(line_and_wave: Edit, texts: list[Heads], period: float) -> dict:
    """The same edits on words from another part of the text, where some aims jump."""
    rows = {}
    for start in OTHER_STARTS:
        here = places(start)
        found = steps(line_and_wave, here, SHIFT, period)
        moved = {name: moves(texts, here, found[name]) for name in ("line", "wave")}
        rows[str(start)] = {
            **{
                name: {"mean": values.mean().item(), "median": values.median().item()}
                for name, values in moved.items()
            },
            "jumps with the wave": (moved["wave"].abs() > JUMP).float().mean().item(),
        }
    return rows


def other_periods(line_and_wave: Edit, texts: list[Heads], here: Tensor, best: Tensor) -> dict:
    """How far a wave with another period moves the aim, made as long as the best one."""
    rows = {}
    for period in OTHER_PERIODS:
        wave = steps(line_and_wave, here, SHIFT, period)["wave"][0]
        rows[str(period)] = average(moves(texts, here, resized(wave, best)[None]).mean((1, 2, 3)))
    return rows


def example(line_and_wave: Edit, text: Heads, period: float) -> dict:
    """One word from the course pages, and what stands where head 0.7 aims."""
    tokenizer, _ = core.load()
    here = torch.tensor([SHOWN])
    found = steps(line_and_wave, here, SHIFT, period)

    def words(start: int, stop: int) -> str:
        return " ".join(tokenizer.decode(text.tokens[start:stop]).split())

    aims = {}
    for name in ("no edit", "line", "wave"):
        step = found[name][0] if name in found else 0
        scores = text.scores(here, position_embeddings()[here] + step)
        away = int(aim(scores, here)[HEADS.index(7)])
        aims[name] = {"words later": away, "there": words(SHOWN + away - 3, SHOWN + away + 4)}
    return {"text up to the word": words(SHOWN - 7, SHOWN + 1), "head 0.7 aims at": aims}


@torch.no_grad()
def experiment(line_and_wave: Edit = line_and_wave, count: int = 20, start: int = START) -> dict:
    """Tell a word that it stands 50 places earlier. Ask a probe and three heads what they see.

    `start` is the place of the first edited word.
    """
    here = places(start)
    period, explained = best_period()
    between = torch.arange(1024)[USUAL][1::2]  # the probe was fitted on their neighbours
    errors = (read(position_embeddings()[between]) - between).abs()
    found = steps(line_and_wave, here, SHIFT, period)
    far = steps(line_and_wave, here, FAR_SHIFT, period)
    tokens = {"random words": random_words(count), "course pages": course_pages(count)}
    texts = {name: [Heads(row) for row in rows] for name, rows in tokens.items()}
    pages = texts["course pages"]
    return {
        "edited words per text": len(here),
        "first edited word": start,
        "probe error on positions in between": {
            "mean": errors.mean().item(),
            "largest": errors.max().item(),
        },
        "period": period,
        "explained on positions in between": explained,
        "texts": {name: compare(rows, here, found) for name, rows in texts.items()},
        "with the mask": {
            name: {
                str(shift): with_mask(rows, here, edits)
                for shift, edits in ((SHIFT, found), (FAR_SHIFT, far))
            }
            for name, rows in texts.items()
        },
        "borrowed": borrowed(pages, torch.arange(500, 641, 20)),
        "aim by place": by_place(texts["random words"]),
        "other starts": other_starts(line_and_wave, texts["random words"], period),
        "other periods": other_periods(
            line_and_wave, texts["random words"], here, found["wave"][0]
        ),
        "head 4.11": famous_head(tokens["course pages"][:6], places()),
        "example": example(line_and_wave, pages[0], period),
    }


def signed(value: float) -> str:
    return f"{round(value, 1) + 0.0:+.1f}"  # adding zero turns -0.0 into +0.0


def show(row: dict) -> str:
    low, high = row["interval"]
    return f"{signed(row['mean'])} [{signed(low)}, {signed(high)}]"


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def summary(result: dict) -> str:
    """Every number that the guide quotes, then one word with the places the head aims at."""
    texts, probe = result["texts"], result["probe error on positions in between"]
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
        f"{'before the mask, no edit':<33}"
        + "".join(f"{f'head 0.{h}':>10}" for h in HEADS)
        + f"{'on later words':>17}{'mask on, largest at: itself':>30}{'last 3':>8}",
    ]
    for name, row in texts.items():
        aims = "".join(f"{value:>+10.0f}" for value in row["aim of each head"].values())
        shares = [row["share on later words"], *row["strongest with the mask"].values()]
        cells = "".join(
            f"{percent(share):>{width}}" for share, width in zip(shares, (17, 30, 8), strict=True)
        )
        lines.append(f"  aim, {name:<26}{aims}{cells}")

    count = result["edited words per text"]
    lines += [
        "",
        f"{'told: 50 words earlier':<33}{'length':>7}{'probe':>8}"
        + "".join(f"{f'aim, {name}':>25}{'median':>8}" for name in texts),
    ]
    for name in EDITS:
        rows = [row["edits"][name] for row in texts.values()]
        cells = "".join(f"{show(row['aim']):>25}{row['median aim']:>+8.0f}" for row in rows)
        length, probe_moves = rows[0]["length"], signed(rows[0]["probe"])
        lines.append(f"  {name:<31}{length:>7.2f}{probe_moves:>8}{cells}")
    sizes = " and ".join(str(row["texts"]) for row in texts.values())
    lines.append(
        f"  ({sizes} texts, {count} words in each, the first at place "
        f"{result['first edited word']}, 95% intervals over texts)"
    )

    edited = places(result["first edited word"]).tolist()[::3]
    lines += ["", f"{'random words, aim of the word at':<33}" + "".join(f"{p:>7}" for p in edited)]
    for name in BY_WORD:
        by_word = texts["random words"]["edits"][name]["aim by word"][::3]
        lines.append(f"  {name:<31}" + "".join(f"{round(value):>+7}" for value in by_word))

    lines += ["", f"{'the real step, measured elsewhere':<33}{'probe':>7}{'aim, course pages':>26}"]
    for away, row in result["borrowed"].items():
        away = int(away)
        name = (
            "right here" if not away else f"{abs(away)} words {'later' if away > 0 else 'earlier'}"
        )
        lines.append(f"  {name:<31}{signed(row['probe']):>7}{show(row['aim']):>26}")

    lines += ["", f"{'with the mask, on the last ten':<40}" + "".join(f"{n:>26}" for n in texts)]
    told = [f"told {-int(shift)}" for shift in result["with the mask"]["random words"]]
    lines.append(" " * 40 + "".join(f"{one:>13}" for one in told * len(texts)))
    columns = [row for one in result["with the mask"].values() for row in one.values()]
    for name in ("no edit", *EDITS):
        cells = "".join(f"{percent(row[name]['mean']):>13}" for row in columns)
        lines.append(f"  {name:<38}{cells}")

    by_place = result["aim by place"]
    lines += ["", f"{'random words, place':<33}" + "".join(f"{one:>9}" for one in by_place)]
    lines.append(f"  {'aim, no edit':<31}" + "".join(f"{one:>+9.0f}" for one in by_place.values()))
    starts = result["other starts"]
    lines += [
        "",
        f"{'random words, first edited place':<33}" + "".join(f"{one:>9}" for one in starts),
    ]
    for name in ("line", "wave"):
        for kind in ("mean", "median"):
            cells = "".join(f"{row[name][kind]:>+9.0f}" for row in starts.values())
            lines.append(f"  {f'{name}, {kind}':<31}{cells}")
    cells = "".join(f"{percent(row['jumps with the wave']):>9}" for row in starts.values())
    lines.append(f"  {f'wave: moves of over {JUMP} words':<31}{cells}")
    periods = result["other periods"]
    lines += [
        "",
        f"{'random words, same length, period':<33}" + "".join(f"{one:>9}" for one in periods),
    ]
    cells = "".join(f"{row['mean']:>+9.0f}" for row in periods.values())
    lines.append(f"  {'aim moves':<31}{cells}")

    lines += ["", "head 4.11, attention one word back"]
    for name, row in result["head 4.11"].items():
        low, high = map(percent, row["interval"])
        lines.append(f"  {name:<31}{percent(row['mean']):>7} [{low}, {high}]")

    shown = result["example"]
    lines += ["", f"one asking word: ... {shown['text up to the word']}"]
    for name, row in shown["head 0.7 aims at"].items():
        lines.append(
            f"  {name:<9}head 0.7 aims {row['words later']:>4} words later: {row['there']}"
        )
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """How far each edit moves the probe (across) and the heads' aim (down)."""
    edits = result["texts"]["random words"]["edits"]
    points = {name: (edits[name]["probe"], edits[name]["aim"]["mean"]) for name in PLOTTED}
    values = [value for point in points.values() for value in point]
    low, high = min(-62, *values) - 4, max(8, *values) + 6
    figure, axis = plt.subplots(figsize=(6.2, 6.2), layout="constrained")
    axis.plot([low, high], [low, high], color=core.GRID, linewidth=1.5, linestyle=(0, (4, 3)))
    axis.text(
        -21,
        -22.5,
        "probe and heads agree",
        rotation=45,
        rotation_mode="anchor",
        transform_rotates_text=True,
        ha="center",
        va="top",
        fontsize=9,
        color=core.MUTED,
    )
    looks = {
        "line": (core.BLUE, (0, 11), "center", "bottom"),
        "wave": (core.ORANGE, (11, 0), "left", "center"),
        "line and wave": (core.AQUA, (0, -11), "center", "top"),
        "real step": (core.INK, (-9, 0), "right", "center"),
        "random": (core.MUTED, (9, 7), "left", "bottom"),
    }
    for name, point in points.items():
        color, offset, across, down = looks[name]
        if name in ("line", "wave", "line and wave"):
            arrow = {
                "arrowstyle": "-|>",
                "color": color,
                "linewidth": 2.4,
                "shrinkA": 0,
                "shrinkB": 0,
            }
            axis.annotate("", point, (0, 0), arrowprops=arrow)
        else:
            axis.plot(*point, "o", markersize=8, markerfacecolor="white", color=color)
        axis.annotate(
            name,
            point,
            offset,
            textcoords="offset points",
            ha=across,
            va=down,
            color=color,
            fontweight="bold",
        )
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.set_aspect("equal")
    axis.set_xlabel("How far the probe moves (words)", color=core.MUTED)
    axis.set_ylabel("How far the heads' aim moves (words)", color=core.MUTED)
    core.style(axis, grid="both")
    return core.titled(figure, "What each edit does to the two readers")


def check(function: Edit) -> None:
    for period, shift in ((17.0, -7), (23.0, 5)):
        check_with(function, period, shift)


def check_with(function: Edit, period: float, shift: int) -> None:
    generator = torch.Generator().manual_seed(0)
    position = torch.arange(90, dtype=torch.float64)
    here = torch.tensor([30, 41, 60, 77])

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
    core.command("W15", experiment, summary, draw)
