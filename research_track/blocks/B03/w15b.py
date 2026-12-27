"""W15, second exercise: who tells a previous-word head where to look?

Many language models have heads that look at the word right before the asking word. We point such a
head at another word in two ways: we lie to the asking word about its own place, or we hide its
nearest words from it in the blocks before the head. Three models take the same test.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from typing import Any

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w15
from . import gpt2_core as core

MODELS = tuple(decoders.MODELS)
LENGTH = 256  # tokens in a text, with the start token
HERE = torch.arange(100, 251, 10)  # the 16 asking words of every text
BACK = 4  # we try to point the heads at the word four places back
FAR = -50  # a much larger lie about the asking word's own place
VERY_FAR, LATE = -200, HERE >= 210  # an even larger one, for the words that stand late enough
TOP = 5  # heads per model
SEEN = 100  # we keep the attention on the asking word itself and on the 99 words before it
CHOOSING = 4  # other texts, on which we choose the heads
CASES = TRUTH, PLACE, HIDDEN, CONTROL = (
    "the truth",
    "lie A: its own place",
    "lie B: nearest words hidden",
    "control: other words hidden",
)

EVERYWHERE, BEFORE_THE_HEAD, IN_THE_HEAD = "everywhere", "before the head", "in the head"
# Under lie B, what the head sees in the previous place: a copy of the word so many places back
COPIES = {f"lie B, previous word a copy of the one {back} back": back for back in (BACK, 2 * BACK)}

Lies = Callable[[Callable[..., Tensor], int], Tensor]


def two_lies(ask: Callable[..., Tensor], back: int) -> Tensor:
    """Try to point a head that looks at the previous word at the word `back` places back. `ask()`
    returns its attention as [text, asking word, words back]: entry 1 is the previous word, and
    entry 0 the asking word itself. `ask(own=-1)` tells only the asking word that it stands one
    place earlier, and `ask(others=-1)` tells that to all other words. `ask(hide=[1, 2])` hides the
    two nearest words from the asking word, in all blocks before the head. Make four runs: the
    truth; lie A, a wrong own place from which the word `back` back is the previous one; lie B, with
    the nearest `back - 1` words hidden; and a control that hides as many words, but none of those.
    Return `[4, 2, text]`: for each run, every text's average attention on the previous word, then
    on the word `back` back.
    """
    runs = (
        ask(),
        ask(own=1 - back),
        ask(hide=range(1, back)),
        ask(hide=range(back + 1, 2 * back)),
    )
    return torch.stack(
        [torch.stack([seen[..., words].mean(1) for words in (1, back)]) for seen in runs]
    )


# Inside a block


def turn(model: decoders.Decoder, x: Tensor, places: Tensor | None) -> Tensor:
    """Turn queries or keys, [text, head, word, 64], as SmolLM2 and Qwen2.5 do.

    The 64 coordinates form 32 pairs. Each pair turns by the word's place times its own speed, so a
    place is written as 32 waves. A query and a key then match by how far apart their places are.
    GPT-2 doesn't do this. It adds an embedding for the place before the first block.
    """
    if model.name == "GPT-2" or places is None:
        return x
    body: Any = model.model
    angles = places[:, None].float() * body.model.rotary_emb.inv_freq
    first, second = x.chunk(2, dim=-1)
    cos, sin = angles.cos(), angles.sin()
    return torch.cat([first * cos - second * sin, second * cos + first * sin], dim=-1)


def start(model: decoders.Decoder, tokens: Tensor, places: Tensor | None) -> Tensor:
    """The state before the first block, if the words believe they stand at `places`."""
    body: Any = model.model
    state = body.get_input_embeddings()(tokens)
    if model.name == "GPT-2" and places is not None:
        state = state + body.transformer.wpe(places.clamp(min=0))
    return state


def queries_keys_values(model: decoders.Decoder, index: int, resid: Tensor) -> list[Tensor]:
    """One block's queries, keys and values, [text, head, word, 64], before any turning."""
    block: Any = model.blocks[index]
    size = model.width // model.heads
    if model.name == "GPT-2":
        parts = block.attn.c_attn(block.ln_1(resid)).split(model.width, dim=-1)
    else:
        normed, heads = block.input_layernorm(resid), block.self_attn
        parts = heads.q_proj(normed), heads.k_proj(normed), heads.v_proj(normed)
    cut = [part.unflatten(-1, (-1, size)).transpose(1, 2) for part in parts]
    # In the rotating models, several heads share one set of keys and values.
    return [part.repeat_interleave(model.heads // part.shape[1], dim=1) for part in cut]


def finish(model: decoders.Decoder, index: int, resid: Tensor, read: Tensor) -> Tensor:
    """Add what the heads read, then what the MLP makes of it."""
    block: Any = model.blocks[index]
    read = read.transpose(1, 2).flatten(2)
    if model.name == "GPT-2":
        resid = resid + block.attn.c_proj(read)
        return resid + block.mlp(block.ln_2(resid))
    resid = resid + block.self_attn.o_proj(read)
    return resid + block.mlp(block.post_attention_layernorm(resid))


class Reader:
    """Some texts, ready for questions about single asking words.

    All other words run through the model once, and we keep their keys and values. An asking word
    then runs on its own, so a lie to it changes nothing for the others.
    """

    def __init__(
        self, model: decoders.Decoder, tokens: Tensor, heads: Sequence[tuple[int, int]]
    ) -> None:
        self.model, self.tokens, self.heads = model, tokens, list(heads)
        self.kept: dict[int, list[tuple[Tensor, Tensor]]] = {}
        self.asked: dict[tuple, dict[tuple[int, int], Tensor]] = {}

    @property
    def blocks(self) -> int:
        """The blocks we have to run, up to the deepest of our heads."""
        return max(block for block, _ in self.heads) + 1

    def others(self, shift: int) -> list[tuple[Tensor, Tensor]]:
        """Every block's keys and values, if all words believe they stand `shift` places on."""
        if shift not in self.kept:
            places = torch.arange(self.tokens.shape[1]) + shift
            run = whole_texts(self.model, self.tokens, places, self.blocks)
            self.kept[shift] = [(keys, values) for keys, values, _ in run]
        return self.kept[shift]

    def ask(
        self,
        head: tuple[int, int],
        own: int = 0,
        others: int = 0,
        hide: Iterable[int] = (),
        where: str = EVERYWHERE,
        copy: int | None = None,
        placed: bool = True,
    ) -> Tensor:
        """One head's attention for the asking words, as [text, asking word, words back].

        `where` says which blocks hear `own`: all of them, only those before the head, or only the
        head's own block. With `copy=4`, the head sees the word that stands 4 back in place of the
        previous one, but in earlier blocks the asking word has met the original. With `placed=False`, GPT-2's
        asking words get no position embedding.
        """
        question = own, others, frozenset(int(one) for one in hide), where, copy, placed
        if question not in self.asked:
            self.asked[question] = self.answer(*question)
        return self.asked[question][head].clone()

    def answer(
        self,
        own: int,
        others: int,
        hide: Iterable[int],
        where: str,
        copy: int | None,
        placed: bool,
    ) -> dict[tuple[int, int], Tensor]:
        """Run the asking words once, and read all our heads on the way."""
        before = HERE if where == IN_THE_HEAD else HERE + own
        inside = HERE if where == BEFORE_THE_HEAD else HERE + own
        copied: list[Tensor | None] = [None] * self.blocks
        if copy:
            words = self.walk(self.tokens[:, HERE - copy], HERE - 1, HERE - 1)
            copied = [turn(self.model, keys, HERE - 1) for _, keys in words]
        found = {}
        steps = self.walk(
            self.tokens[:, HERE], HERE, before if placed else None, others=others, hide=hide
        )
        for index, (queries, own_keys) in enumerate(steps):
            chosen = [head for block, head in self.heads if block == index]
            if not chosen:
                continue
            # The head sees the hidden words again.
            scores = self.scores(index, queries, own_keys, HERE, inside, others)
            if (keys := copied[index]) is not None:
                asks = turn(self.model, queries, inside)
                rows = torch.arange(len(HERE))
                scores[:, :, rows, HERE - 1] = (asks * keys).sum(-1) / keys.shape[-1] ** 0.5
            for head in chosen:
                found[index, head] = by_distance(scores[:, head].softmax(-1))
        return found

    def walk(
        self,
        words: Tensor,
        here: Tensor,
        told: Tensor | None,
        others: int = 0,
        hide: Iterable[int] = (),
    ) -> Iterable[tuple[Tensor, Tensor]]:
        """Run single words through the blocks. Yields each block's queries and keys, unturned.

        The words stand at `here`, believe that they stand at `told`, and read the texts before them.
        """
        back = here[:, None] - torch.arange(self.tokens.shape[1])
        hidden = torch.isin(back, torch.tensor(list(hide), dtype=torch.long))
        resid = start(self.model, words, told)
        for index in range(self.blocks):
            queries, own_keys, own_values = queries_keys_values(self.model, index, resid)
            yield queries, own_keys
            scores = self.scores(index, queries, own_keys, here, told, others)
            scores[..., :-1] = scores[..., :-1].masked_fill(hidden, -torch.inf)
            attention, values = scores.softmax(-1), self.others(others)[index][1]
            read = attention[..., :-1] @ values + attention[..., -1:] * own_values
            resid = finish(self.model, index, resid, read)

    def scores(
        self,
        index: int,
        queries: Tensor,
        own_keys: Tensor,
        here: Tensor,
        told: Tensor | None,
        others: int,
    ) -> Tensor:
        """Every head's scores for the text's words and, in the last column, for the word itself."""
        queries, own_keys = turn(self.model, queries, told), turn(self.model, own_keys, told)
        later = torch.arange(self.tokens.shape[1]) >= here[:, None]
        earlier = (queries @ self.others(others)[index][0].mT).masked_fill(later, -torch.inf)
        itself = (queries * own_keys).sum(-1, keepdim=True)
        return torch.cat([earlier, itself], dim=-1) / queries.shape[-1] ** 0.5


def whole_texts(
    model: decoders.Decoder, tokens: Tensor, places: Tensor, blocks: int
) -> Iterable[tuple[Tensor, Tensor, Tensor]]:
    """Run whole texts. Yields each block's keys, values and attention."""
    length = tokens.shape[1]
    later = torch.ones(length, length, dtype=torch.bool).triu(1)
    resid = start(model, tokens, places)
    for index in range(blocks):
        queries, keys, values = queries_keys_values(model, index, resid)
        queries, keys = turn(model, queries, places), turn(model, keys, places)
        scores = queries @ keys.mT / queries.shape[-1] ** 0.5
        attention = scores.masked_fill(later, -torch.inf).softmax(-1)
        yield keys, values, attention
        resid = finish(model, index, resid, attention @ values)


def by_distance(attention: Tensor) -> Tensor:
    """Sort [text, asking word, place] by the distance from the asking word, which comes last."""
    places = HERE[:, None] - torch.arange(1, SEEN)
    before = attention.gather(-1, places.expand(len(attention), -1, -1))
    return torch.cat([attention[..., -1:], before], dim=-1).double()


# Texts


def with_start(model: decoders.Decoder, rows: Tensor) -> Tensor:
    tokenizer: Any = model.tokenizer
    first = tokenizer.convert_tokens_to_ids(decoders.START)
    return torch.cat([torch.full((len(rows), 1), first), rows], dim=1)


def random_words(model: decoders.Decoder, count: int, seed: int) -> Tensor:
    words = torch.tensor([model.token(f" {word}") for word in w15.WORDS.split()])
    generator = torch.Generator().manual_seed(seed)
    return with_start(
        model, words[torch.randint(len(words), (count, LENGTH - 1), generator=generator)]
    )


def course_pages(model: decoders.Decoder, count: int) -> Tensor:
    folder = core.HERE.parents[2] / "chapter0_fundamentals" / "instructions" / "pages"
    pages = sorted(folder.glob("*.md"))[:4]
    needed = count * (LENGTH - 1)
    text = "\n".join(page.read_text(encoding="utf-8") for page in pages)[: 12 * needed]
    tokenizer: Any = model.tokenizer
    # Without `verbose=False`, GPT-2's tokenizer warns that the pages are longer than one input.
    tokens = tokenizer(text, add_special_tokens=False, verbose=False).input_ids[:needed]
    return with_start(model, torch.tensor(tokens).view(count, -1))


# The experiment


def cell(values: Tensor) -> dict:
    """An average over texts, with its 95% interval."""
    return {"mean": values.mean().item(), "interval": core.interval(values)}


def previous_word_heads(model: decoders.Decoder, count: int) -> list[tuple[int, int]]:
    """The heads with the most attention on the previous word, chosen on texts of their own."""
    tokens = random_words(model, CHOOSING, seed=9)
    run = whole_texts(model, tokens, torch.arange(LENGTH), model.layers)
    previous = [
        attention.diagonal(-1, 2, 3)[..., HERE[0] - 1 :].mean((0, 2)) for *_, attention in run
    ]
    best = torch.stack(previous).flatten().topk(count).indices.tolist()
    return [divmod(one, model.heads) for one in best]


def more_lies(model: decoders.Decoder, ask: Callable[..., Tensor]) -> dict:
    """Runs that tell us where a lie works, and what the head looks for.

    SmolLM2 and Qwen2.5 can't notice a lie to everybody, because no distance changes.
    """

    def pair(seen: Tensor, target: int = BACK) -> dict:
        return {
            name: cell(seen[..., k].mean(1)) for name, k in (("previous", 1), ("target", target))
        }

    found = {"far lie": pair(ask(own=FAR), 1 - FAR)}
    if model.name != "GPT-2":
        for where in (BEFORE_THE_HEAD, IN_THE_HEAD):
            found[f"lie A, only {where}"] = pair(ask(own=1 - BACK, where=where))
        return found
    found["late words, the truth"] = pair(ask()[:, LATE])
    found["late words, very far lie"] = pair(ask(own=VERY_FAR)[:, LATE])
    found["everybody"] = pair(ask(own=1 - BACK, others=1 - BACK))
    found["no place"] = pair(ask(placed=False))
    for name, source in COPIES.items():
        found[name] = pair(ask(hide=range(1, BACK), copy=source))
    return found


def ask_model(two_lies: Lies, model: decoders.Decoder, count: int, heads: int) -> dict:
    chosen = previous_word_heads(model, heads)
    tokens = {
        "random words": random_words(model, count, seed=1),
        "course pages": course_pages(model, count),
    }
    found = {}
    for kind, rows in tokens.items():
        reader, table = Reader(model, rows, chosen), {}
        for head in chosen:
            ask = partial(reader.ask, head)
            answer = torch.as_tensor(two_lies(ask, BACK)).double()
            row = {
                case: {"previous": cell(one[0]), "target": cell(one[1])}
                for case, one in zip(CASES, answer, strict=True)
            }
            table[f"{head[0]}.{head[1]}"] = row | more_lies(model, ask)
        found[kind] = table
    return found


@torch.no_grad()
def experiment(
    two_lies: Lies = two_lies, models: Sequence[str] = MODELS, count: int = 8, heads: int = TOP
) -> dict:
    """Choose each model's previous-word heads by what they do, then tell them both lies."""
    return {
        "texts of each kind": count,
        "asking words per text": len(HERE),
        "models": {name: ask_model(two_lies, decoders.load(name), count, heads) for name in models},
    }


# What we print and draw


def show(row: dict) -> str:
    low, high = row["interval"]
    return f"{row['mean']:.2f} [{low:.2f}, {high:.2f}]"


def summary(result: dict) -> str:
    """The four runs. The others come after the question about lie B, in `second_summary`."""
    return report(result, lambda case: case in CASES)


def second_summary(result: dict) -> str:
    """Copies in the previous place, lies in some blocks only, larger lies: all from the same run."""
    return report(result, lambda case: case not in CASES)


def report(result: dict, wanted: Callable[[str], bool]) -> str:
    """Attention one and four words back, for the runs we want to see."""
    lines = [
        (
            f"attention on the previous word, and on the word {BACK} back "
            f"({result['texts of each kind']} texts, {result['asking words per text']} asking words "
            "in each, 95% intervals over texts)"
        )
    ]
    extra = {
        "far lie": f"its own place, {-FAR} earlier",
        "late words, the truth": "the truth, words from 210 on",
        "late words, very far lie": f"its own place, {-VERY_FAR} earlier, words from 210 on",
        "everybody": f"everybody told {BACK - 1} earlier",
        "no place": "no position embedding at all",
    }
    for name, kinds in result["models"].items():
        for kind, table in kinds.items():
            best = next(iter(table))
            cases = [case for case in table[best] if wanted(case)]
            lines += [
                "",
                f"{name}, {kind}",
                f"  {f'head {best}':<52}{'1 back':>19}{f'{BACK} back':>22}",
            ]
            for case in cases:
                row = table[best][case]
                far = " (51 back)" if case == "far lie" else ""
                lines.append(
                    f"  {extra.get(case, case):<52}{show(row['previous']):>19}"
                    f"{show(row['target']):>22}{far}"
                )
            lines.append(
                f"  {f'attention {BACK} back, best {len(table)} heads':<52}"
                + "".join(f"{head:>7}" for head in table)
            )
            for case in cases:
                if case == "far lie":
                    continue
                values = "".join(f"{row[case]['target']['mean']:>7.2f}" for row in table.values())
                lines.append(f"    {extra.get(case, case):<50}{values}")
            previous = [case for case in cases if case in (TRUTH, HIDDEN, *COPIES)]
            if previous:
                lines.append(f"  attention 1 back, best {len(table)} heads")
                for case in previous:
                    values = "".join(f"{r[case]['previous']['mean']:>7.2f}" for r in table.values())
                    lines.append(f"    {case:<50}{values}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Every chosen head's attention on the word that both lies point at, on random words."""
    labels = {
        TRUTH: "The truth",
        PLACE: "Lie A: the asking word\nis told a wrong place",
        HIDDEN: "Lie B: its nearest words\nare hidden before the head",
        CONTROL: "Control: as many other\nwords are hidden",
    }
    models = result["models"]
    figure, axes = plt.subplots(
        1, len(models), figsize=(8.8, 3.9), sharey=True, layout="constrained", squeeze=False
    )
    for axis, (name, kinds) in zip(axes[0], models.items(), strict=True):
        table = kinds["random words"]
        best = next(iter(table))
        for y, case in enumerate(labels):
            axis.axhline(y, color=core.GRID, linewidth=1, zorder=0)
            for number, (head, row) in enumerate(table.items()):
                value = 100 * row[case]["target"]["mean"]
                color, size = (core.ORANGE, 10) if head == best else (core.BLUE, 6)
                axis.plot(value, y, "o", color=color, markersize=size, zorder=10 - number)
        axis.set_title(f"{name}", loc="left", color=core.INK, fontsize=11)
        axis.set_xlim(-6, 106)
        axis.set_ylim(len(labels) - 0.5, -0.5)
        axis.set_xlabel(f"Attention {BACK} words back (%)", color=core.MUTED)
        core.style(axis)
    axes[0, 0].set_yticks(range(len(labels)), list(labels.values()))
    axes[0, 0].tick_params(axis="y", colors=core.INK)
    keys = ((core.ORANGE, 10, "the strongest previous-word head"), (core.BLUE, 6, "the next ones"))
    handles = [
        plt.Line2D([], [], color=color, marker="o", linestyle="", markersize=size, label=label)
        for color, size, label in keys
    ]
    figure.legend(
        handles=handles, loc="outside lower right", ncols=2, frameon=False, labelcolor=core.INK
    )
    return core.titled(figure, f"Which lie points a previous-word head {BACK} words back?")


# The check


def check(function: Lies) -> None:
    generator, calls = torch.Generator().manual_seed(6), {}

    def ask(own: int = 0, others: int = 0, hide: Iterable[int] = ()) -> Tensor:
        """Every question gets its own made-up answer: 3 texts, 7 asking words, 40 distances."""
        key = own, others, frozenset(int(one) for one in hide)
        if key not in calls:
            scores = torch.randn(3, 7, 40, dtype=torch.float64, generator=generator)
            calls[key] = (2 * scores).softmax(-1)
        return calls[key].clone()

    def scored(key: tuple, back: int) -> Tensor:
        seen = ask(key[0], key[1], key[2])
        return torch.stack([seen[..., 1].mean(1), seen[..., back].mean(1)])

    nothing = frozenset()
    for back in (4, 6):
        calls.clear()
        answer = torch.as_tensor(function(ask, back)).double()
        made = list(calls)
        assert answer.shape == (4, 2, 3), (
            "Return four runs, two words and one number per text, [4, 2, text], not "
            f"{list(answer.shape)}."
        )

        def same(row: int, key: tuple, back: int = back, answer: Tensor = answer) -> bool:
            return torch.allclose(answer[row], scored(key, back), atol=1e-6)

        nearest, wrong = frozenset(range(1, back)), 1 - back
        mistakes = (
            (0, (wrong, 0, nothing), "The first run should be the truth."),
            (1, (wrong, wrong, nothing), "Lie A goes to the asking word only, not to everybody."),
            (1, (0, wrong, nothing), "Lie A goes to the asking word, not to the others."),
            (1, (-wrong, 0, nothing), "Lie A moves the asking word the wrong way."),
            (1, (-back, 0, nothing), "With your lie A, another word than the target comes first."),
            (2, (0, 0, nearest | {back}), "Lie B hides the target too."),
            (2, (0, 0, nearest | {0}), "Lie B hides words before the asking word, not itself."),
            (2, (0, 0, frozenset({back - 1})), "Lie B leaves some of the nearest words visible."),
            (3, (0, 0, nothing), "The control should hide words too."),
            (3, (0, 0, nearest), "The control hides the same words as lie B."),
        )
        for row, key, message in mistakes:
            assert not same(row, key), message
        assert not torch.allclose(answer[0], scored((0, 0, nothing), back).flip(0)), (
            "Put the previous word first and the target second."
        )
        for row, key in enumerate(((0, 0, nothing), (wrong, 0, nothing), (0, 0, nearest))):
            assert same(row, key), (
                f"Row {row} doesn't match. Check what you ask for, which two distances you read, "
                "and that you average over the asking words."
            )
        controls = [key for key in made if key[:2] == (0, 0) and key[2] and same(3, key)]
        assert controls, "Row 3 should come from a run that only hides words."
        hidden = controls[0][2]
        assert not hidden & nearest, "The control should not hide any of the nearest words."
        assert len(hidden) == back - 1, "The control should hide as many words as lie B."
        assert min(hidden) > 0, "The control should hide words before the asking word."
        assert max(hidden) <= int(HERE[0]), "Your control hides words that don't exist."


BROKEN = """
def broken_two_lies(ask, back):
    runs = (
        ask(),
        ask(own=1 - back, others=1 - back),  # everybody moves, so nobody's distance changes
        ask(hide=range(1, back)),
        ask(hide=range(back + 1, 2 * back)),
    )
    return torch.stack(
        [torch.stack([seen[..., words].mean(1) for words in (1, back)]) for seen in runs]
    )
"""
BROKEN_RUN = "w15b.experiment(two_lies=broken_two_lies, models=['SmolLM2'], heads=1)"


if __name__ == "__main__":
    if "--second" in sys.argv:
        print(second_summary(core.readable(experiment())))
    else:
        core.command("W15b", experiment, summary, draw)
