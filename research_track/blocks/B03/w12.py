"""W12: what do neurons write when they read the same direction?

We pair up GPT-2's MLP neurons by what they read. Then we look at what the two write, and delete
one neuron of every pair, or both.
"""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor

from . import gpt2_core as core
from . import texts

BLOCKS = tuple(range(2, core.LAYERS))  # we left out 0 and 1 after seeing block 1
BOUND, LOOSE = 0.7, 0.5  # partners we delete, and partners we draw
WORDS = 32  # words we score in each text
NEURONS = 4 * core.WIDTH
SHOWN = (10, 1554, 270)  # block and two neurons that both fire on "The recipe calls"
SHOWN_TEXT, SHOWN_WORD = "The recipe calls", " for"
# Three more pairs that are easy to read. We picked them by hand.
GALLERY = ((7, 448, 2656), (10, 2467, 2798), (10, 2860, 1859))

Pairing = Callable[[Tensor, float], Tensor]


def partners(read: Tensor, bound: float) -> Tensor:
    """Pair up neurons that read nearly the same direction. Two neurons are partners if each is the
    other's closest neuron by cosine similarity, and that cosine is above `bound`. List every pair
    once.

    `read` is [neuron, 768], with rows of any length. The result is [pair, 2] and holds row numbers.
    """
    unit = read / read.norm(dim=1, keepdim=True)
    cosine = unit @ unit.T
    cosine.fill_diagonal_(-1)
    closest, partner = cosine.max(dim=1)
    neuron = torch.arange(len(read))
    mutual = partner[partner] == neuron
    keep = mutual & (neuron < partner) & (closest > bound)
    return torch.stack([neuron[keep], partner[keep]], dim=1)


# The neurons


def reading(block: int) -> Tensor:
    """What each neuron reads from the state: its input weights with LayerNorm folded in.

    LayerNorm subtracts a state's mean and multiplies every coordinate by a gain.
    """
    layer = core.load()[1].transformer.h[block]
    read = layer.mlp.c_fc.weight.T * layer.ln_2.weight
    return read - read.mean(1, keepdim=True)


def writing(block: int) -> Tensor:
    """What each neuron adds to the state when it fires, as [neuron, 768]."""
    return core.load()[1].transformer.h[block].mlp.c_proj.weight


def cosine(rows: Tensor, pairs: Tensor) -> Tensor:
    return torch.cosine_similarity(rows[pairs[:, 0]], rows[pairs[:, 1]], dim=1)


def opposites(read: Tensor, bound: float) -> Tensor:
    """Like `partners`, for neurons that read the most opposite directions."""
    unit = F.normalize(read, dim=1)
    farthest, partner = (unit @ unit.T).min(dim=1)
    neuron = torch.arange(len(read))
    keep = (partner[partner] == neuron) & (neuron < partner) & (farthest < -bound)
    return torch.stack([neuron[keep], partner[keep]], dim=1)


def random_pairs(generator: torch.Generator, count: int = 40) -> Tensor:
    first = torch.randint(NEURONS, (count,), generator=generator)
    away = torch.randint(1, NEURONS, (count,), generator=generator)
    return torch.stack([first, (first + away) % NEURONS], dim=1)


def shuffled(read: Tensor, generator: torch.Generator) -> Tensor:
    """Shuffle every coordinate over the neurons. Each neuron then reads a made-up mixture."""
    order = torch.rand(read.shape, generator=generator).argsort(dim=0)
    return F.normalize(read, dim=1).gather(0, order)


# Running GPT-2 without some neurons

Deleted = dict[int, Tensor]


def run(tokens: Tensor, averages: Tensor | None = None, deleted: Deleted | None = None):
    """Return the last state and the input of every neuron's GELU, as [block, text, place, neuron].

    A deleted neuron gives its average output at every word but the beginning-of-text token.
    """
    resid, inputs = core.embed(tokens), []
    for index in range(core.LAYERS):
        block = core.load()[1].transformer.h[index]
        middle = attend(index, resid)
        inputs.append(block.mlp.c_fc(block.ln_2(middle)))
        output = block.mlp.act(inputs[-1])
        if deleted and averages is not None and index in deleted:
            output[:, 1:, deleted[index]] = averages[index, deleted[index]]
        resid = middle + block.mlp.c_proj(output)
    return resid, torch.stack(inputs)


def attend(index: int, resid: Tensor) -> Tensor:
    """The state after a block's attention, before its MLP."""
    block = core.load()[1].transformer.h[index]
    query, key, value = (
        part.unflatten(-1, (core.HEADS, -1)).transpose(1, 2)
        for part in block.attn.c_attn(block.ln_1(resid)).split(core.WIDTH, dim=-1)
    )
    mixed = F.scaled_dot_product_attention(query, key, value, attn_mask=core.causal(query, key))
    return resid + block.attn.c_proj(mixed.transpose(1, 2).flatten(2))


def fire(inputs: Tensor) -> Tensor:
    return core.load()[1].transformer.h[0].mlp.act(inputs)


class Deletion:
    """The predictions on some texts, and what they lose when neurons are deleted."""

    def __init__(self, source: texts.Texts) -> None:
        self.tokens = source.measured[:, : WORDS + 1]
        self.inputs = run(source.aside)[1][:, :, 1:].flatten(1, 2)  # [block, word, neuron]
        self.averages = fire(self.inputs).mean(1)
        self.before = texts.Baseline(self.predict({}))

    def predict(self, deleted: Deleted) -> Tensor:
        state, _ = run(self.tokens, self.averages, deleted)
        return core.lens(state[:, 1:])

    def damage(self, neurons: Tensor) -> Tensor:
        """100 times the KL divergence, for each text. `neurons` is [neuron, (block, number)]."""
        return self.before.damage(self.predict(by_block(neurons)))

    def compare(self, pairs: Tensor, splits: int = 2) -> dict:
        """Delete one neuron of every pair, or half of the pairs, or all of them.

        A coin picks the neuron. We toss it twice, and also delete the neurons it didn't pick.
        """
        generator = torch.Generator().manual_seed(0)
        count = len(pairs)
        single, complete = [], []
        for _ in range(splits):
            side = torch.randint(2, (count, 1), generator=generator)
            single += [one_side(pairs, side), one_side(pairs, 1 - side)]
            order = torch.randperm(count, generator=generator)
            complete += [both(pairs[order[: count // 2]]), both(pairs[order[count // 2 :]])]
        groups = {
            "one of each pair": single,
            "half the pairs, complete": complete,
            "all pairs, complete": [both(pairs)],
        }
        return {"pairs": count, **{name: self.measure(each) for name, each in groups.items()}}

    def measure(self, groups: list[Tensor]) -> dict:
        """Average over the ways to pick the neurons, then over the texts."""
        runs = torch.stack([self.damage(neurons) for neurons in groups])
        per_text = runs.mean(0)
        return {
            "neurons": round(sum(map(len, groups)) / len(groups)),
            "damage": per_text.mean().item(),
            "interval": core.interval(per_text),
            "every pick": runs.mean(1).tolist(),
        }


def one_side(pairs: Tensor, side: Tensor) -> Tensor:
    """One neuron of every pair. `side` is [pair, 1] and holds 0 or 1."""
    return torch.cat([pairs[:, :1], pairs[:, 1:].gather(1, side)], dim=1)


def both(pairs: Tensor) -> Tensor:
    return torch.cat([pairs[:, [0, 1]], pairs[:, [0, 2]]])


def by_block(neurons: Tensor) -> Deleted:
    return {block: neurons[neurons[:, 0] == block, 1] for block in neurons[:, 0].unique().tolist()}


# What we ask of the pairs


def find(pairing: Pairing, bound: float, blocks: tuple[int, ...] = BLOCKS) -> Tensor:
    """All pairs as [pair, (block, neuron, neuron)]."""
    found = []
    for block in blocks:
        pairs = torch.as_tensor(pairing(reading(block), bound)).long().reshape(-1, 2)
        # The coin picks a column, so put every learner's pairs in the same order.
        pairs = pairs.sort(dim=1).values
        pairs = pairs[pairs[:, 0].argsort()]
        found.append(F.pad(pairs, (1, 0), value=block))
    return torch.cat(found)


def directions(pairs: Tensor) -> Tensor:
    """For each pair, the cosine of what the two read and of what they write."""
    rows = [torch.empty(0, 2)]
    for block in pairs[:, 0].unique().tolist():
        mine = pairs[pairs[:, 0] == block, 1:]
        rows.append(
            torch.stack([cosine(reading(block), mine), cosine(writing(block), mine)], dim=1)
        )
    return torch.cat(rows)


def describe(points: Tensor) -> dict:
    write = points[:, 1]
    return {
        "pairs": len(write),
        "write cosine": write.mean().item(),
        "interval": core.interval(write),
        "write opposite": int((write < -0.3).sum()),
        "write the same": int((write > 0.3).sum()),
    }


def firing(pairs: Tensor, inputs: Tensor) -> dict:
    """How often both neurons of a pair fire on the same word, next to what chance gives."""
    on = (inputs > 0).float()
    first, second = (on[pairs[:, 0], :, pairs[:, side]] for side in (1, 2))
    together = (first * second).mean(1)
    return {
        "pairs": len(pairs),
        "words": on.shape[1],
        "together": together.mean().item(),
        "by chance": (first.mean(1) * second.mean(1)).mean().item(),
        "never together": int((together == 0).sum()),
    }


def alike(pairs: Tensor, values: Tensor) -> Tensor:
    """Swap every neuron for one outside all pairs, from the same block and with a close value.

    `values` is [block, neuron]. We pick at random among the 12 closest, and nobody twice.
    """
    generator = torch.Generator().manual_seed(1)
    swapped, taken = pairs.clone(), {}
    for row in swapped:
        block = int(row[0])
        if block not in taken:
            paired = pairs[pairs[:, 0] == block, 1:].flatten()
            taken[block] = paired.tolist() if len(paired) < NEURONS // 2 else []
        for side in (1, 2):
            gap = (values[block] - values[block, row[side]]).abs()
            gap[[*taken[block], int(row[side])]] = torch.inf
            closest = gap.topk(12, largest=False).indices
            row[side] = closest[torch.randint(12, (), generator=generator)]
            if taken[block]:
                taken[block].append(int(row[side]))
    return swapped


def cancelled(pairs: Tensor, inputs: Tensor) -> float:
    """The share of the variance of what the neurons write that is gone once you add partners up.

    That's the variance from word to word, summed over the 768 coordinates and over all pairs.
    """
    alone = together = 0.0
    for block, *neurons in pairs.tolist():
        output = fire(inputs[block][:, neurons])
        output = output - output.mean(0)  # what changes from word to word
        moment = output.T @ output / len(output)
        write = writing(block)[neurons]
        overlap = moment * (write @ write.T)
        alone += overlap.trace().item()
        together += overlap.sum().item()
    return 1 - together / alone


def favorites(neuron: tuple[int, int], count: int = 4) -> dict:
    """The words a neuron makes more likely when it fires, and those it makes less likely.

    We read what it writes with the logit lens: the final gain, then the unembedding.
    """
    tokenizer, model = core.load()
    vocabulary = model.transformer.wte.weight
    scores = (vocabulary - vocabulary.mean(0)) @ (
        model.transformer.ln_f.weight * writing(neuron[0])[neuron[1]]
    )
    return {
        name: [tokenizer.decode([word]) for word in best.topk(count).indices.tolist()]
        for name, best in (("raises", scores), ("lowers", -scores))
    }


def effect(written: Tensor, state: Tensor, word: int) -> float:
    """How far one write moves a word's score, next to the average word, if no later block reads it.

    `state` is the last state. Its spread fixes the scale of the final LayerNorm.
    """
    _, model = core.load()
    vocabulary = model.transformer.wte.weight
    reader = (vocabulary[word] - vocabulary.mean(0)) * model.transformer.ln_f.weight
    return ((written - written.mean()) @ reader / state.std(unbiased=False)).item()


def one_pair(averages: Tensor) -> dict:
    """Two neurons and one sentence: what each writes, and the next word without them."""
    block, *neurons = SHOWN
    tokens, word = core.encode([SHOWN_TEXT]), core.token(SHOWN_WORD)
    last, inputs = run(tokens)
    output = fire(inputs[block, 0, -1, neurons])
    written = output[:, None] * writing(block)[neurons]
    pair = torch.tensor([[0, 1]])
    chances = {}
    for name, chosen in {
        "nothing deleted": [],
        f"without {neurons[0]}": neurons[:1],
        f"without {neurons[1]}": neurons[1:],
        "without both": neurons,
    }.items():
        state, _ = run(tokens, averages, {block: torch.tensor(chosen, dtype=torch.long)})
        chances[name] = core.lens(state[0, -1]).softmax(-1)[word].item()
    return {
        "read cosine": cosine(reading(block)[neurons], pair).item(),
        "write cosine": cosine(writing(block)[neurons], pair).item(),
        "writes": {
            str(neuron): {"length": row.norm().item(), "effect": effect(row, last[0, -1], word)}
            for neuron, row in zip(neurons, written, strict=True)
        },
        "words": {str(neuron): favorites((block, neuron)) for neuron in neurons},
        "chance of the word": chances,
    }


def gallery(source: texts.Texts) -> list[dict]:
    """A few more pairs, and the place in GPT-2's own texts where the two fire hardest."""
    tokenizer, _ = core.load()
    tokens = source.measured
    inputs = run(tokens)[1]
    shown = []
    for block, *neurons in GALLERY:
        output = fire(inputs[block][:, 1:, neurons]).amin(-1)  # both have to fire
        row, place = divmod(int(output.argmax()), output.shape[1])
        text = tokenizer.decode(tokens[row, max(1, place - 3) : place + 2])
        shown.append(
            {
                "block": block,
                "neurons": neurons,
                "write cosine": cosine(writing(block), torch.tensor([neurons])).item(),
                "first raises": favorites((block, neurons[0]), 3)["raises"],
                "second lowers": favorites((block, neurons[1]), 3)["lowers"],
                "fire on": text,
            }
        )
    return shown


@torch.no_grad()
def experiment(partners: Pairing = partners, blocks: tuple[int, ...] = BLOCKS) -> dict:
    """Pair neurons by what they read. Compare what they write, then delete one or both."""
    generator = torch.Generator().manual_seed(0)
    drawn, opposite = find(partners, LOOSE, blocks), find(opposites, LOOSE, blocks)
    points = {"same": directions(drawn), "opposite": directions(opposite)}
    unrelated = torch.cat([F.pad(random_pairs(generator), (1, 0), value=b) for b in blocks])
    points["random"] = directions(unrelated)
    close = points["same"][:, 0] > BOUND
    pairs = drawn[close]
    early = find(partners, BOUND, (0, 1))

    own = Deletion(texts.passages())
    pages = Deletion(texts.course_pages())
    sizes = fire(own.inputs).std(1) * torch.stack([writing(b) for b in range(core.LAYERS)]).norm(
        dim=2
    )
    control = alike(pairs, sizes)
    size, other = (sizes[rows[:, :1], rows[:, 1:]] for rows in (pairs, control))
    louder = size.argmax(1, keepdim=True)
    lighter = pairs[size.amax(1).argsort(descending=True)[10:]]
    matched = ((other / size - 1).abs() < 0.1).all(1)  # a few write too much to have an equal
    far = points["opposite"][:, 0] < -BOUND
    rates = (own.inputs > 0).float().mean(1)
    nulls = [shuffled(reading(block), generator) for block in blocks]
    return {
        "blocks": [blocks[0], blocks[-1]],
        "directions": {
            "same, above 0.7": describe(points["same"][close]),
            "same, above 0.5": describe(points["same"]),
            "opposite, below -0.5": describe(points["opposite"]),
            "opposite, below -0.7": describe(points["opposite"][far]),
            "random": describe(points["random"]),
        },
        "write cosine by block": {
            str(block): {
                "pairs": int((every[:, 0] == block).sum()),
                "mean": directions(every[every[:, 0] == block])[:, 1].mean().item(),
            }
            for every in (early, pairs)
            for block in every[:, 0].unique().tolist()
        },
        "partners after shuffling": sum(
            len(torch.as_tensor(pairing(null, LOOSE)))
            for null in nulls
            for pairing in (partners, opposites)
        ),
        "deleted": {
            "GPT-2's own": own.compare(pairs),
            "GPT-2's own, unrelated neurons": own.compare(control),
            "course pages": pages.compare(pairs),
            "course pages, unrelated neurons": pages.compare(control),
            "GPT-2's own, blocks 0 and 1 added": own.compare(torch.cat([early, pairs])),
            "GPT-2's own, without the ten largest": own.compare(lighter),
            "GPT-2's own, match within 10%": own.compare(pairs[matched]),
            "GPT-2's own, unrelated, within 10%": own.compare(control[matched]),
        },
        "one of each pair, chosen": {
            "writes more": own.measure([one_side(pairs, louder)]),
            "writes less": own.measure([one_side(pairs, 1 - louder)]),
        },
        "texts": len(own.tokens),
        "cancelled": {
            "same, above 0.7": cancelled(pairs, own.inputs),
            "opposite, below -0.7": cancelled(opposite[far], own.inputs),
        },
        "firing": {
            "same, above 0.7": firing(pairs, own.inputs),
            "opposite, below -0.5": firing(opposite, own.inputs),
            "matched on firing rate": firing(alike(opposite, rates), own.inputs),
        },
        "one pair": one_pair(own.averages),
        "gallery": gallery(texts.passages()),
        "points": {name: rows.tolist() for name, rows in points.items()},
    }


# Tables and the figure


def signed(row: dict) -> str:
    low, high = row["interval"]
    return f"{row['write cosine']:+.2f} [{low:+.2f}, {high:+.2f}]"


def cost(row: dict) -> str:
    low, high = row["interval"]
    return f"{row['damage']:.1f} [{low:.1f}, {high:.1f}]"


def percent(share: float, digits: int = 0) -> str:
    return f"{100 * share:.{digits}f}%"


def quoted(words: list[str]) -> str:
    return " ".join(repr(word.strip()) for word in words)


DELETIONS = ("one of each pair", "half the pairs, complete", "all pairs, complete")


def summary(result: dict) -> str:
    """Every number that the guide quotes, with one pair and one sentence at the end."""
    first, last = result["blocks"]
    lines = [
        (
            f"{f'pairs in blocks {first} to {last}':<28}{'pairs':>6}{'write cosine':>24}"
            f"{'below -0.3':>13}{'above +0.3':>12}"
        ),
    ]
    for name, row in result["directions"].items():
        label = f"read {name}" if name != "random" else "random pairs"
        lines.append(
            f"  {label:<26}{row['pairs']:>6}{signed(row):>24}{row['write opposite']:>13}"
            f"{row['write the same']:>12}"
        )
    lines.append(
        f"partners beyond 0.5 or -0.5 once we shuffle the weights: "
        f"{result['partners after shuffling']}"
    )
    by_block = result["write cosine by block"]
    lines += [
        "",
        "read cosine above 0.7, by block",
        "  block       " + "".join(f"{block:>7}" for block in by_block),
        "  pairs       " + "".join(f"{row['pairs']:>7}" for row in by_block.values()),
        "  write cosine" + "".join(f"{row['mean']:>+7.2f}" for row in by_block.values()),
    ]

    lines += ["", f"{'damage when we delete':<38}" + "".join(f"{one:>26}" for one in DELETIONS)]
    for name, row in result["deleted"].items():
        found = "".join(f"{cost(row[one]):>26}" for one in DELETIONS)
        lines.append(f"  {name:<36}{found}")
        if "unrelated" not in name:
            count = "".join(f"{row[one]['neurons']:>26}" for one in DELETIONS)
            lines.append(f"  {'  neurons':<36}{count}")
    chosen = result["one of each pair, chosen"]
    lines += [
        f"  {f'GPT-2\'s own, one that {name}':<36}{cost(row):>26}" for name, row in chosen.items()
    ]
    lines += [
        f"  (damage: 100 x KL divergence, over {result['texts']} texts with {WORDS} words each)",
        f"  (blocks {first} to {last} have {(last - first + 1) * NEURONS:,} neurons)",
    ]

    lines += ["", f"{'fire on the same word':<29}{'pairs':>6}{'together':>10}{'by chance':>11}"]
    lines[-1] += f"{'never together':>16}"
    for name, row in result["firing"].items():
        label = f"read {name}" if "," in name else name
        lines.append(
            f"  {label:<27}{row['pairs']:>6}{percent(row['together'], 1):>10}"
            f"{percent(row['by chance'], 1):>11}{row['never together']:>16}"
        )
    words = result["firing"]["opposite, below -0.5"]["words"]
    gone = result["cancelled"]
    lines += [
        f"  (over {words:,} words)",
        "",
        "variance from word to word that is gone once you add the two neurons' writes up",
        *(f"  read {name:<22}{percent(share):>6}" for name, share in gone.items()),
    ]

    pair, (block, *neurons) = result["one pair"], SHOWN
    lines += [
        "",
        (
            f"block {block}, neurons {neurons[0]} and {neurons[1]}: read cosine "
            f"{pair['read cosine']:+.2f}, write cosine {pair['write cosine']:+.2f}"
        ),
    ]
    for neuron, row in pair["words"].items():
        lines.append(f"  {neuron:<6}raises {quoted(row['raises'])}")
        lines.append(f"  {'':<6}lowers {quoted(row['lowers'])}")
    shown = SHOWN_WORD.strip()
    lines.append(f"  at the last word of {SHOWN_TEXT!r}")
    lines += [
        f"    {neuron:<6}length of the write {row['length']:.0f}, "
        f"effect on the score of {shown!r} {row['effect']:+.1f}"
        for neuron, row in pair["writes"].items()
    ]
    lines.append("    (straight to the output, next to the average word)")
    lines.append(f"  chance that the next word is {shown!r}")
    lines += [
        f"    {name:<18}{percent(chance, 1):>7}"
        for name, chance in pair["chance of the word"].items()
    ]
    lines += ["", "three more pairs"]
    for row in result["gallery"]:
        one, other = row["neurons"]
        where = " ".join(row["fire on"].split())
        lines.append(
            f"  block {row['block']}: {one} raises {quoted(row['first raises'])}, "
            f"{other} lowers {quoted(row['second lowers'])}"
        )
        lines.append(f"    write cosine {row['write cosine']:+.2f}, both fire on ...{where}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Left, what paired neurons read and write. Right, what it costs to delete them."""
    figure, (axis, bars) = plt.subplots(
        1, 2, figsize=(9.6, 4.6), width_ratios=(1, 1.05), layout="constrained"
    )
    for name, color in (("random", core.MUTED), ("opposite", core.AQUA), ("same", core.BLUE)):
        points = torch.tensor(result["points"][name])
        axis.scatter(*points.T, s=13, color=color, alpha=0.4, linewidths=0)
    axis.axhline(0, color=core.GRID, linewidth=1, zorder=0)
    axis.axvline(0, color=core.GRID, linewidth=1, zorder=0)
    axis.plot([BOUND, BOUND], [-1.1, 0.98], color=core.INK, linewidth=0.9)
    axis.annotate(
        f"above {BOUND}:\ndeleted",
        (BOUND, -0.99),
        (-5, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=9,
        color=core.INK,
    )
    notes = (
        (0.75, 1.12, "read the same", core.BLUE),
        (-0.75, 1.12, "read opposite", core.AQUA),
        (0.0, 1.12, "random", core.MUTED),
    )
    for x, y, note, color in notes:
        axis.text(x, y, note, ha="center", va="center", color=color, fontweight="bold")
    axis.set_xlim(-1.1, 1.1)
    axis.set_ylim(-1.1, 1.25)
    axis.set_xticks([-1, 0, 1])
    axis.set_yticks([-1, 0, 1], ["opposite\n\N{MINUS SIGN}1", "0", "same\n+1"])
    axis.set_xlabel("Cosine of what the two read", color=core.MUTED)
    axis.set_ylabel("Cosine of what the two write", color=core.MUTED)
    core.style(axis, grid="both")

    own = result["deleted"]["GPT-2's own"]
    unrelated = result["deleted"]["GPT-2's own, unrelated neurons"]
    names = {
        "one of each pair": "One of\neach pair",
        "half the pairs, complete": "Both, in half\nof the pairs",
        "all pairs, complete": "Both, in\nall pairs",
    }
    longest = max(row[name]["interval"][1] for row in (own, unrelated) for name in names)
    rows = ((own, core.BLUE, -0.19, "partners"), (unrelated, core.MUTED, 0.19, "unrelated neurons"))
    for y, name in enumerate(names):
        for row, color, offset, label in rows:
            value, (low, high) = row[name]["damage"], row[name]["interval"]
            bars.barh(y + offset, value, height=0.34, color=color, alpha=0.9)
            bars.plot([low, high], [y + offset] * 2, color=core.INK, linewidth=1.3)
            text = f"{value:.1f}" + ("" if y else f"  {label}")
            bars.text(high + 0.02 * longest, y + offset, text, va="center", color=core.INK)
    bars.set_yticks(
        range(len(names)),
        [f"{label}\n({own[name]['neurons']} neurons)" for name, label in names.items()],
    )
    bars.set_ylim(len(names) - 0.45, -0.55)
    bars.set_xlim(0, 1.4 * longest)
    bars.locator_params(axis="x", nbins=5)
    bars.set_xlabel("Damage when they are deleted (100 × KL)", color=core.MUTED)
    core.style(bars)
    bars.tick_params(axis="y", colors=core.INK)
    return core.titled(figure, "What paired neurons write, and what deleting them costs")


# The check


def as_pairs(answer: Tensor) -> list[tuple[int, int]]:
    rows = torch.as_tensor(answer)
    if not rows.numel():
        return []
    assert rows.ndim == 2 and rows.shape[1] == 2, (
        "Return one row per pair, with two neuron numbers."
    )
    assert not rows.is_floating_point() and rows.dtype != torch.bool, (
        "Neuron numbers count rows, so return integers."
    )
    return [(int(one), int(other)) for one, other in rows.tolist()]


def check(function: Pairing) -> None:
    """Eight neurons by hand, two whose cosine is exactly 0.5, then a larger random set."""
    angles = torch.tensor([10.0, 100.0, 125.0, 14.0, 230.0, 90.0, 320.0, 276.0]).deg2rad()
    lengths = torch.tensor([0.3, 1.0, 9.0, 4.0, 1.0, 2.0, 1.0, 0.5])
    read = torch.stack([angles.cos(), angles.sin()], dim=1) * lengths[:, None]
    kept = read.clone()
    # 0 and 3 are 4 degrees apart, 1 and 5 are 10 degrees apart. Neuron 2 is close to 1, but 1 has a
    # closer one. Neurons 6 and 7 are each other's closest, 44 degrees apart.
    answer = as_pairs(function(read, 0.8))
    assert torch.equal(read, kept), "Your function changed `read` itself."
    assert all(one != other for one, other in answer), (
        "A neuron is always closest to itself. Blank the diagonal of the cosines first."
    )
    pairs = [tuple(sorted(pair)) for pair in answer]
    assert len(pairs) == len(set(pairs)), "List every pair once, not as (a, b) and as (b, a)."
    assert (1, 2) not in pairs, (
        "Neuron 2 is closest to neuron 1, but neuron 1 has a closer one. Both have to agree."
    )
    assert pairs, (
        "You found no pairs. A neuron is always closest to itself, so blank the diagonal of the "
        "cosines before you look for the closest one."
    )
    assert (1, 7) not in pairs, (
        "Neurons 1 and 7 read opposite directions, so their cosine is close to -1. Don't take "
        "absolute values."
    )
    assert (0, 3) in pairs and (1, 5) in pairs, (
        "Compare directions: divide every row by its length before you multiply, and list every "
        "pair of neurons that are each other's closest."
    )
    assert (6, 7) not in pairs, "Leave out pairs whose cosine is not above `bound`."
    assert len(pairs) == 2, f"Expected the pairs (0, 3) and (1, 5), and got {sorted(pairs)}."
    looser = {tuple(sorted(pair)) for pair in as_pairs(function(read, 0.7))}
    assert (6, 7) in looser, "Use `bound` as it is given, and don't fix it in the function."

    read = torch.tensor([[2.0, 0, 0, 0], [1, 1, 1, 1]])
    assert not as_pairs(function(read, 0.5)), (
        "This pair's cosine is exactly `bound`. Keep only pairs above it."
    )
    assert as_pairs(function(read, 0.49)), "This pair's cosine is 0.5, just above `bound`."

    read = torch.randn(80, 6, generator=torch.Generator().manual_seed(0))
    expected = {tuple(pair) for pair in partners(read, 0.7).tolist()}
    pairs = [tuple(sorted(pair)) for pair in as_pairs(function(read, 0.7))]
    assert set(pairs) == expected, (
        "Partners are each other's closest neuron by cosine, above the bound."
    )
    assert len(pairs) == len(expected), "List every pair once."

    pairs = [tuple(sorted(pair)) for pair in as_pairs(function(torch.eye(96).repeat(2, 1), 0.7))]
    assert sorted(pairs) == [(one, one + 96) for one in range(96)], (
        "Here neurons 0 to 95 have an exact copy each, 96 rows further down. That makes 96 pairs. "
        f"You found {len(set(pairs))} different ones, in a list of {len(pairs)}."
    )


BROKEN = '''
def broken_partners(read, bound):
    unit = read / read.norm(dim=1, keepdim=True)
    cosine = unit @ unit.T
    closest, partner = cosine.max(dim=1)
    neuron = torch.arange(len(read))
    mutual = partner[partner] == neuron
    keep = mutual & (neuron <= partner) & (closest > bound)
    return torch.stack([neuron[keep], partner[keep]], dim=1)
'''
BROKEN_RUN = "w12.experiment(partners=broken_partners, blocks=(2,))"


if __name__ == "__main__":
    core.command("W12", experiment, summary, draw)
