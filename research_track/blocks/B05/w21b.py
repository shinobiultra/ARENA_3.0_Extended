"""W21, second exercise: what does "slot" mean, the number of the token or the order of the names?

We patch the same kind of heads as in W21, in GPT-2 and in SmolLM2. The donors share no name with
the prompt. They only differ in which name they repeat, and in which token this name is.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from itertools import product
from typing import Any

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from torch import Tensor

from . import decoders
from . import gpt2_circuits as gpt2
from . import gpt2_core as core

Heads = Sequence[tuple[int, int]]
Donors = Callable[[gpt2.Item, tuple[str, str], dict[int, str]], dict[str, str]]

# `w21_models` chooses these four on 32 other prompts, in the same way for each model.
CHOSEN: dict[str, Heads] = {
    "GPT-2": ((7, 3), (7, 9), (8, 6), (8, 10)),
    "SmolLM2": ((18, 2), (19, 2), (19, 5), (20, 0)),
    "Qwen2.5": ((14, 0), (14, 3), (15, 7), (15, 10)),
}
# The control: later heads that write names. GPT-2's two write them with a minus sign, against the
# answer. All of them have a large effect, and none should care about the order of the names.
WRITERS: dict[str, Heads] = {
    "GPT-2": ((10, 7), (11, 10)),
    "SmolLM2": ((23, 3),),
    "Qwen2.5": ((20, 9),),
}

REST = " at the {place}, and later{repeat} handed the {thing} to"
# The key is the token of the first name. All three sentences are equally long in all models.
FRAMES = {
    2: "Today{first} met{second} at the very old {place}, and later{repeat} handed the {thing} to",
    4: "Late yesterday evening{first} met{second}" + REST,
    6: "Late on a cold evening{first} met{second} there, and later{repeat} handed the {thing} to",
}
SHARED = "order and token", "order only", "token only", "neither"
CHOOSING, TESTING, SEED = 32, 96, 210


def crossed_donors(
    item: gpt2.Item, new_names: tuple[str, str], frames: dict[int, str]
) -> dict[str, str]:
    """Write four donor texts for the undamaged prompt `item`, which is written in `frames[4]`. The
    keys "order and token", "order only", "token only" and "neither" say what the donor's repeated
    name shares with the repeated name of `item`. Only repeat names at token 4 or 6. Use the new
    names in the given order, and the place and the thing of `item`.

    Same order: both are the first name, or both the second. Same token: both are token 4, or both
    token 6. Otherwise one is token 4 and the other token 6. `frames[n]` is a sentence whose first
    name is token n. Its second name is token n + 2.
    """
    donors = {}
    for name, same_order, same_token in (
        ("order and token", True, True),
        ("order only", True, False),
        ("token only", False, True),
        ("neither", False, False),
    ):
        slot = item.slot if same_order else 1 - item.slot
        token = 4 + 2 * (item.slot if same_token else 1 - item.slot)
        donor = gpt2.Item(new_names, slot, item.place, item.thing)
        donors[name] = donor.text(frames[token - 2 * slot])
    return donors


# The last token of a text, in any of the three models


def project(
    model: decoders.Decoder, index: int, resid: Tensor, places: Tensor
) -> tuple[Tensor, ...]:
    """Queries, keys and values as [text, head, position, 64]."""
    block: Any = model.blocks[index]
    size = model.width // model.heads
    if model.name == "GPT-2":
        parts = block.attn.c_attn(block.ln_1(resid)).split(model.width, dim=-1)
        return tuple(part.unflatten(-1, (-1, size)).transpose(1, 2) for part in parts)
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

    attention, normed = block.self_attn, block.input_layernorm(resid)
    query, key, value = (
        matrix(normed).unflatten(-1, (-1, size)).transpose(1, 2)
        for matrix in (attention.q_proj, attention.k_proj, attention.v_proj)
    )
    rotary: Any = model.model.model
    angles = rotary.rotary_emb(resid, position_ids=places[None])
    query, key = apply_rotary_pos_emb(query, key, *angles)
    # Several heads share one set of keys and values in these two models.
    shared = model.heads // key.shape[1]
    return query, repeat_kv(key, shared), repeat_kv(value, shared)


def finish(model: decoders.Decoder, index: int, resid: Tensor, heads: Tensor) -> Tensor:
    """Everything a block does after its heads have read. `heads` is [text, head, position, 64]."""
    block: Any = model.blocks[index]
    joined = heads.transpose(1, 2).flatten(2)
    if model.name == "GPT-2":
        resid = resid + block.attn.c_proj(joined)
        return resid + block.mlp(block.ln_2(resid))
    resid = resid + block.self_attn.o_proj(joined)
    return resid + block.mlp(block.post_attention_layernorm(resid))


class Texts:
    """Some texts of one length. No earlier token can see the last one, so patching the last one
    leaves the keys and values of the earlier ones as they are."""

    @torch.no_grad()
    def __init__(
        self, model: decoders.Decoder, texts: Sequence[str], blocks: int | None = None
    ) -> None:
        self.model, tokens = model, model.encode(texts)
        self.count, self.length = tokens.shape
        self.earlier, self.before, self.heads = [], [], []
        resid = model.embed(tokens)
        for index in range(model.layers if blocks is None else blocks):
            query, key, value = project(model, index, resid, torch.arange(self.length))
            heads = F.scaled_dot_product_attention(query, key, value, is_causal=True)
            self.earlier.append((key[:, :, :-1], value[:, :, :-1]))
            self.before.append(resid[:, -1:])
            self.heads.append(heads[:, :, -1])  # [text, head, 64]
            resid = finish(model, index, resid, heads)
        self.final = resid[:, -1]

    def step(
        self, index: int, resid: Tensor, edit: Callable[[Tensor], Tensor] | None = None
    ) -> Tensor:
        """Run the last tokens through one block, [row, 1, width]. The rows are the texts, once or
        several times over. `edit` may change what the heads found, [row, head, 64]."""
        times = len(resid) // self.count
        query, key, value = project(self.model, index, resid, torch.tensor([self.length - 1]))
        keys, values = (
            torch.cat([kept.repeat(times, 1, 1, 1), own], dim=2)
            for kept, own in zip(self.earlier[index], (key, value), strict=True)
        )
        heads = F.scaled_dot_product_attention(query, keys, values)
        if edit:
            heads = edit(heads[:, :, 0])[:, :, None]
        return finish(self.model, index, resid, heads)

    @torch.no_grad()
    def patched(self, donor: Texts, sets: Sequence[Heads]) -> Tensor:
        """Copy each set of heads from the donor. Returns the last states as [set, text, width]."""
        times = len(sets)
        first = min(block for heads in sets for block, _ in heads)
        chosen = torch.zeros(times, self.model.layers, self.model.heads, dtype=torch.bool)
        for row, heads in enumerate(sets):
            for block, head in heads:
                chosen[row, block, head] = True
        resid = self.before[first].repeat(times, 1, 1)
        for index in range(first, self.model.layers):
            take = chosen[:, index].repeat_interleave(self.count, dim=0)[:, :, None]

            def copy(found: Tensor, index: int = index, take: Tensor = take) -> Tensor:
                return torch.where(take, donor.heads[index].repeat(times, 1, 1), found)

            resid = self.step(index, resid, copy if take.any() else None)
        return resid.unflatten(0, (times, self.count))[:, :, 0]


class Damaged:
    """Prompts that repeat the wrong name, and how far a patch brings back the right answer."""

    def __init__(self, model: decoders.Decoder, clean: Sequence[gpt2.Item], sentence: str) -> None:
        self.model, self.clean = model, clean
        damaged = [gpt2.repeat_other_name(item).text(sentence) for item in clean]
        self.texts = Texts(model, damaged)
        self.right, self.wrong = (
            torch.tensor([model.token(f" {getattr(item, name)}") for item in clean])
            for name in ("answer", "repeated")
        )
        self.before = self.margin(self.texts.final)

    def margin(self, states: Tensor) -> Tensor:
        """Logit of the right name minus logit of the wrong one, for `[..., text, width]`."""
        logits = self.model.lens(states)
        rows = torch.arange(len(self.clean))
        return logits[..., rows, self.right] - logits[..., rows, self.wrong]

    def rescue(self, donors: Sequence[str] | Texts, sets: Sequence[Heads]) -> Tensor:
        """The shift toward the right name after copying each set, `[set, text]`."""
        if not isinstance(donors, Texts):
            last = max(block for heads in sets for block, _ in heads)
            donors = Texts(self.model, donors, last + 1)
        return self.margin(self.texts.patched(donors, sets)) - self.before


# The experiment


def prompts(count: int = TESTING) -> list[gpt2.Item]:
    """Undamaged prompts. None shares its pair of names with the prompts that chose the heads."""
    return gpt2.deal(CHOOSING, TESTING, seed=SEED)[1][:count]


def new_names(items: Sequence[gpt2.Item]) -> list[tuple[str, str]]:
    """Two names per prompt that don't appear in it."""
    rng = random.Random(0)
    return [
        gpt2.two([name for name in gpt2.NAMES if name not in item.names], rng) for item in items
    ]


def mean_and_interval(values: Tensor) -> dict:
    return {"mean": values.mean().item(), "interval": core.interval(values)}


def one_model(name: str, crossed_donors: Donors, count: int) -> dict:
    """Patch the four donors into one model."""
    items = prompts(count)
    written = [
        crossed_donors(item, names, FRAMES)
        for item, names in zip(items, new_names(items), strict=True)
    ]
    model = decoders.load(name)
    damaged = Damaged(model, items, FRAMES[4])
    undamaged = Texts(model, [item.text(FRAMES[4]) for item in items])
    sets = CHOSEN[name], WRITERS[name]
    shifts = {
        shared: damaged.rescue([texts[shared] for texts in written], sets) for shared in SHARED
    }
    second = torch.tensor([item.slot == 1 for item in items])
    result = {
        "lost": (damaged.margin(undamaged.final) - damaged.before).mean().item(),
        "prompts": count,
    }
    for row, heads in enumerate(("four heads", "name writers")):
        both, order, token, neither = (shifts[shared][row] for shared in SHARED)
        result[heads] = {
            "heads": [f"{block}.{head}" for block, head in sets[row]],
            "donors": {
                shared: mean_and_interval(shifts[shared][row])
                | {
                    "first name repeats": shifts[shared][row][~second].mean().item(),
                    "second name repeats": shifts[shared][row][second].mean().item(),
                }
                for shared in SHARED
            },
            "order": mean_and_interval((both + order - token - neither) / 2),
            "token": mean_and_interval((both + token - order - neither) / 2),
        }
    if name == "GPT-2":
        result["example"] = {"undamaged": items[1].text(FRAMES[4]), **written[1]}
    return result


@torch.no_grad()
def experiment(
    crossed_donors: Donors = crossed_donors,
    models: Sequence[str] = ("GPT-2", "SmolLM2"),
    count: int = 64,
) -> dict:
    """Patch four donors that share the order or the token of the repeated name, or both."""
    return {name: one_model(name, crossed_donors, count) for name in models}


# One more sentence


@torch.no_grad()
def order_advantage(
    model: decoders.Decoder, donor: str, prompt: str = FRAMES[4], count: int = 64
) -> dict:
    """Two donors in one sentence: how much further does the one with the right order get? The
    prompts can stand in another sentence than the donors."""
    items = prompts(count)
    right = [
        gpt2.Item(names, item.slot, item.place, item.thing)
        for item, names in zip(items, new_names(items), strict=True)
    ]
    wrong = [gpt2.repeat_other_name(item) for item in right]
    damaged = Damaged(model, items, prompt)
    undamaged = damaged.margin(Texts(model, [item.text(prompt) for item in items]).final)
    sets = (CHOSEN[model.name],)
    shifts = [
        damaged.rescue([item.text(donor) for item in donors], sets)[0] for donors in (right, wrong)
    ]
    return {
        "donor": right[0].text(donor),
        "prompt": items[0].text(prompt),
        "prompts": count,
        "right before the damage": int((undamaged > 0).sum()),
        "lost": (undamaged - damaged.before).mean().item(),
        "right order": shifts[0].mean().item(),
        "wrong order": shifts[1].mean().item(),
        "advantage": mean_and_interval(shifts[0] - shifts[1]),
    }


def try_sentence(donor: str, prompt: str = FRAMES[4], model: str = "GPT-2") -> None:
    """Write the donors in a sentence of your own, with {first}, {second}, {repeat}, {place} and
    {thing}. The prompts stay in `frames[4]`, unless you give a sentence for them, too."""
    found = order_advantage(decoders.load(model), donor, prompt)
    print(
        f"donor:  {found['donor']} ...\n"
        f"prompt: {found['prompt']} ...\n"
        f"{model} gets {found['right before the damage']} of {found['prompts']} undamaged prompts "
        f"right. The damage costs {found['lost']:.2f} logits.\n"
        f"right order {signed(found['right order'])}, wrong order {signed(found['wrong order'])}, "
        f"difference {shown(found['advantage'])}"
    )


# What we print and draw


def signed(value: float) -> str:
    text = f"{value:+.2f}"
    return "0.00" if float(text) == 0 else text


def shown(row: dict) -> str:
    low, high = map(signed, row["interval"])
    return f"{signed(row['mean'])} [{low}, {high}]"


def summary(result: dict) -> str:
    """Every number that the guide quotes, after one prompt and its donors."""
    lines = []
    if "GPT-2" in result:
        lines += [f"  {name:<16}{text} ..." for name, text in result["GPT-2"]["example"].items()]
        lines.append("")
    for name, row in result.items():
        lines.append(
            f"{name}: the damage costs {row['lost']:.2f} logits ({row['prompts']} prompts). "
            "Shift toward the right name:"
        )
        columns = [
            f"heads {', '.join(row[heads]['heads'])}" for heads in ("four heads", "name writers")
        ]
        lines.append(f"  {'the donor shares':<18}" + "".join(f"{one:>32}" for one in columns))
        for shared in SHARED:
            cells = [
                shown(row[heads]["donors"][shared]) for heads in ("four heads", "name writers")
            ]
            lines.append(f"  {shared:<18}" + "".join(f"{cell:>32}" for cell in cells))
        for effect in ("order", "token"):
            cells = [shown(row[heads][effect]) for heads in ("four heads", "name writers")]
            lines.append(f"  {f'effect of {effect}':<18}" + "".join(f"{one:>32}" for one in cells))
        lines.append("")
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """The rescue by the four donors, one panel per model."""
    figure, axes = plt.subplots(
        1, len(result), figsize=(8.6, 3.6), sharey=True, layout="constrained", squeeze=False
    )
    labels = {
        "order and token": "Same order, same token",
        "order only": "Same order, other token",
        "token only": "Other order, same token",
        "neither": "Other order, other token",
    }
    for axis, (name, row) in zip(axes[0], result.items(), strict=True):
        ends = [0.0]
        for y, shared in enumerate(SHARED):
            found = row["four heads"]["donors"][shared]
            low, high = found["interval"]
            axis.barh(y, found["mean"], height=0.56, color=core.BLUE)
            axis.plot([low, high], [y, y], color=core.INK, linewidth=1.4)
            label = signed(found["mean"]).replace("-", "\N{MINUS SIGN}")
            axis.annotate(
                label,
                (max(high, 0), y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                color=core.INK,
            )
            ends += [low, high]
        room = max(ends) - min(ends)
        axis.axvline(0, color=core.INK, linewidth=1)
        axis.set_xlim(min(ends) - 0.03 * room * (min(ends) < 0), max(ends) + 0.24 * room)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        axis.set_title(name, loc="left", fontsize=11, color=core.INK)
        axis.set_yticks(range(len(SHARED)), [labels[one] for one in SHARED], color=core.INK)
        axis.set_ylim(len(SHARED) - 0.5, -0.5)
        core.style(axis)
    figure.supxlabel("Shift toward the right name (logits)", color=core.MUTED, fontsize=10)
    return core.titled(figure, "What does the donor's repeated name have to share?")


# The check


def check(function: Donors) -> None:
    frames = {
        2: "Today{first} met{second} by the old {place}.{repeat} took the {thing} to",
        4: "One late evening{first} met{second} by the {place}.{repeat} took the {thing} to",
        6: "On one very late evening{first} met{second}.{repeat} took the {thing} to",
    }
    new = ("Xavier", "Yvonne")
    for slot, place, thing in ((0, "lake", "coin"), (1, "barn", "rope")):
        item = gpt2.Item(("Mary", "John"), slot, place, thing)
        check_with(function, item, new, frames)
        check_with(function, item, new[::-1], dict(reversed(frames.items())))


def check_with(
    function: Donors, item: gpt2.Item, new: tuple[str, str], frames: dict[int, str]
) -> None:
    given = dict(frames)
    answer = function(item, new, frames)
    assert frames == given, "Your function changed `frames`."
    assert isinstance(answer, dict) and set(answer) == set(SHARED), (
        f"Return a dictionary with the keys {', '.join(map(repr, SHARED))}."
    )
    known = {
        gpt2.Item(names, slot, item.place, item.thing).text(sentence): (names, slot, token)
        for names, slot, (token, sentence) in product((new, new[::-1]), (0, 1), frames.items())
    }
    ordinal = "first", "second"
    for shared in SHARED:
        text = answer[shared]
        assert isinstance(text, str), f'"{shared}" should be a text. `Item.text` fills a sentence.'
        assert not any(name in text for name in item.names), (
            f'"{shared}" uses a name of the prompt: {text}'
        )
        assert text in known, (
            f'"{shared}" should be one of the three sentences, filled with the new names and the '
            f"place and the thing of the prompt. Yours is: {text}"
        )
        names, slot, start = known[text]
        assert names == new, f'"{shared}" has the new names in the wrong order: {text}'
        same_order = shared in ("order and token", "order only")
        wanted = item.slot if same_order else 1 - item.slot
        assert slot == wanted, (
            f'The prompt repeats its {ordinal[item.slot]} name. "{shared}" should repeat its '
            f"{ordinal[wanted]} name, and yours repeats the {ordinal[slot]} one."
        )
        same_token = shared in ("order and token", "token only")
        goal, found = 4 + 2 * (item.slot if same_token else 1 - item.slot), start + 2 * slot
        assert found == goal, (
            f"The prompt's repeated name is token {4 + 2 * item.slot}, so \"{shared}\" should "
            f"repeat a name at token {goal}. `frames[{start}]` puts the {ordinal[slot]} name at "
            f"token {found}."
        )


BROKEN = '''
def broken_crossed_donors(item, new_names, frames):
    donors = {}
    for name, same_order, same_token in (
        ("order and token", True, True),
        ("order only", True, False),
        ("token only", False, True),
        ("neither", False, False),
    ):
        slot = item.slot if same_order else 1 - item.slot
        donor = gpt2.Item(new_names, slot, item.place, item.thing)
        donors[name] = donor.text(frames[4 if same_token else 6])  # the sentence, not the token
    return donors
'''
BROKEN_RUN = "w21b.experiment(crossed_donors=broken_crossed_donors, models=['GPT-2'], count=32)"


if __name__ == "__main__":
    core.command("W21b", experiment, summary, draw)
