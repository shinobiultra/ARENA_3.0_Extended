"""W15: is "50 words earlier" one direction in GPT-2's position embeddings?

We fit the embeddings with a straight line and one wave, then use either part to tell a word that
it stands somewhere else. A linear probe says how far the word moved. For three attention heads we
compare the attention with the one that they have after a genuine move.
"""

from __future__ import annotations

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
GROUP = 8  # we also report every eight of them on their own
SHIFTS = (-50, -200)
PERIODS = range(300, 1201, 10)
USUAL = slice(4, 1020)  # the first few and the last few embeddings are unlike the rest
AIMING = torch.arange(500, 801, 20)  # words whose aim we measure without the mask
BORROWING = torch.arange(500, 641, 20)
BORROWED_FROM = (-200, -100, 0, 100, 200, 300)
SHOWN = 640  # the word in the first course text that we print
NOTHING, REAL, REST = "no edit", "real step", "real step minus the wave"
EDITS = (
    REAL,
    "line",
    "wave",
    "line and wave",
    REST,
    "wave, as short as what it leaves",
    "wave, as short as the line",
    "wave, a quarter turn ahead",
    "wave, a quarter turn behind",
    "wave, turned around",
    "random, as long as the wave",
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
    # The same wave, measured where it has turned a quarter further, or a quarter less far.
    # We choose the side that stays inside the table.
    quarter = round(period / 4) * (1 if shift < 0 else -1)
    _, turned = line_and_wave(table, here + quarter, shift, period)
    ahead = resized(turned.to(table), wave) * (1 if shift < 0 else -1)
    real = table[here + shift] - table[here]
    noise = torch.randn(wave.shape, generator=torch.Generator().manual_seed(0))
    found = (
        real,
        line,
        wave,
        line + wave,
        real - wave,
        resized(wave, real - wave),
        resized(wave, line),
        ahead,
        -ahead,
        -wave,
        resized(noise, wave),
    )
    return dict(zip(EDITS, found, strict=True))


# The experiment


def missed(text: Heads, here: Tensor, shift: int, step: Tensor | float) -> Tensor:
    """How far the attention after an edit is from the one after a genuine move, [head, word]."""
    table = position_embeddings()
    genuine = text.attention(here, table[here + shift])
    return divergence(genuine, text.attention(here, table[here] + step))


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
    before = torch.stack([missed(text, HERE, shift, 0.0) for text in texts])
    edits = {}
    for name, step in steps(line_and_wave, HERE, shift, period).items():
        left = torch.stack([missed(text, HERE, shift, step) for text in texts])
        groups = zip(left.split(GROUP, 2), before.split(GROUP, 2), strict=True)
        edits[name] = {
            "length": step.norm(dim=1).mean().item(),
            "probe": probe_move(HERE, step),
            **share(left, before),
            "by place": [share(*group)["removed"] for group in groups],
            "by head": [
                share(left[:, [head]], before[:, [head]])["removed"] for head in range(len(HEADS))
            ],
        }
    return {"divergence without an edit": before.mean().item(), "edits": edits}


def every_head(line_and_wave: Edit, tokens: Tensor, shift: int, period: float) -> dict:
    """The line and the wave again, for all twelve heads of block 0."""
    texts = [Heads(row, range(core.HEADS)) for row in tokens]
    before = torch.stack([missed(text, HERE, shift, 0.0) for text in texts])
    found = steps(line_and_wave, HERE, shift, period)
    return {
        name: share(torch.stack([missed(text, HERE, shift, found[name]) for text in texts]), before)
        for name in ("line", "wave")
    }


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


def borrowed(texts: list[Heads]) -> dict:
    """Take the real step from another place in the table and use it here."""
    table, shift = position_embeddings(), SHIFTS[0]
    before = torch.stack([missed(text, BORROWING, shift, 0.0) for text in texts])
    rows = {}
    for away in BORROWED_FROM:
        step = table[BORROWING + away + shift] - table[BORROWING + away]
        left = torch.stack([missed(text, BORROWING, shift, step) for text in texts])
        rows[str(away)] = {"probe": probe_move(BORROWING, step), **share(left, before)}
    return rows


def example(line_and_wave: Edit, text: Heads, period: float) -> dict:
    """One word from the course pages, told 200 earlier. Where does head 0.7 look most?"""
    tokenizer, _ = core.load()
    table, here, shift = position_embeddings(), torch.tensor([SHOWN]), SHIFTS[1]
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
    return {"text up to the word": words(SHOWN - 7, SHOWN + 1), "head 0.7": looks}


@torch.no_grad()
def experiment(
    line_and_wave: Edit = line_and_wave, count: int = 12, shifts: Sequence[int] = SHIFTS
) -> dict:
    """Tell words that they stand 50 or 200 places earlier. Ask a probe and three heads.

    `shifts` may hold other distances from -240 to 130.
    """
    if not all(-240 <= shift <= 130 and shift for shift in shifts):
        raise ValueError("Choose shifts from -240 to 130, but not 0.")
    period, explained = best_period()
    between = torch.arange(1024)[USUAL][1::2]  # the probe was fitted on their neighbours
    errors = (read(position_embeddings()[between]) - between).abs()
    tokens = {"random words": random_words(count), "course pages": course_pages(count)}
    texts = {name: [Heads(row) for row in rows] for name, rows in tokens.items()}
    return {
        "texts of each kind": count,
        "edited words per text": len(HERE),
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
        "borrowed": borrowed(texts["course pages"]),
        "example": example(line_and_wave, texts["course pages"][0], period),
    }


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
            f"({result['texts of each kind']} texts of each kind, {result['edited words per text']} "
            "words in each, 95% intervals over texts, then the range over four groups of places)"
        ),
    ]
    for shift, kinds in result["shifts"].items():
        lines += [
            "",
            f"{f'told {shift} words':<34}{'length':>7}{'probe':>8}"
            + "".join(f"{f'heads, {name}':>40}" for name in kinds),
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
        for name in ("line", "wave"):
            rows = [kind[name] for kind in result["all twelve heads"][shift].values()]
            cells = "".join(f"{show(row):>24}{'':>16}" for row in rows)
            lines.append(f"  {f'{name}, all 12 heads of block 0':<47}{cells}".rstrip())
    lines += [
        "",
        f"{'the real step, measured elsewhere':<34}{'probe':>7}{'heads, course pages':>26}",
    ]
    for away, row in result["borrowed"].items():
        away = int(away)
        name = (
            "right here" if not away else f"{abs(away)} words {'later' if away > 0 else 'earlier'}"
        )
        lines.append(f"  {name:<32}{signed(row['probe']):>7}{show(row):>26}")
    shown = result["example"]
    lines += ["", f"one asking word, told 200 earlier: ... {shown['text up to the word']}"]
    for name, row in shown["head 0.7"].items():
        lines.append(
            f"  {name:<10}head 0.7 looks {row['words back']:>3} words back "
            f"({percent(row['attention within five words of it'])} within five words): {row['there']}"
        )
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
        "random, as long as the wave": "Random, as long as the wave",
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


# The check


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
