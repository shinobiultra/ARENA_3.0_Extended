"""Five causal tests on GPT-2 Small, one for each week of this block.

Every edit in weeks 21 to 24 happens at the last token. Earlier tokens cannot see it, so their
keys and values stay fixed and one token through layers 7 to 11 gives the exact edited answer.
Week 25 changes a weight that every token uses, so it reruns the full model.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path

import torch
from torch import Tensor

# Keep direct script execution working alongside the documented module command.
if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from research_track.blocks import saved_pages

MODEL = "gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
FIRST, LAYERS, HEADS, WIDTH = 7, 12, 12, 64
Head = tuple[int, int]

# Chosen from the published IOI circuit before running anything here.
S_INHIBITION: tuple[Head, ...] = ((7, 3), (7, 9), (8, 6), (8, 10))
NAME_MOVER: Head = (9, 9)
CANDIDATES: tuple[Head, ...] = (
    *S_INHIBITION,
    *((9, 0), (9, 6), (9, 7), (9, 9), (10, 0), (10, 1), (10, 2), (10, 6), (10, 7), (10, 10)),
    *((11, 2), (11, 9), (11, 10)),
)
WEIGHED: tuple[Head, ...] = ((8, 6), (9, 9), (10, 7))  # W22 measures what these three are worth
PAPER = "When{first} and{second} went to the {place},{repeat} gave a {thing} to"
NEW = "Yesterday{first} met{second} at the {place}, and later{repeat} handed the {thing} to"
THIRD = "After{first} and{second} left the {place},{repeat} decided to pass the {thing} to"
NAMES = [
    *("Mary", "John", "Tom", "James", "Dan", "Sarah", "Emma", "Anna", "Paul", "Mark", "Kate"),
    *("Alice", "Peter", "Laura", "David", "Michael", "Robert", "Lisa", "Susan", "Kevin", "Jack"),
    *("Adam", "Simon", "Rachel"),
]
PLACES = ["store", "park", "office", "station", "school", "garden"]
THINGS = ["book", "ring", "drink", "ball", "key", "map"]


@lru_cache(maxsize=1)
def load():
    """Load the pinned checkpoint from the local cache, without touching the network."""
    from transformers import AutoTokenizer, GPT2LMHeadModel

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = GPT2LMHeadModel.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, attn_implementation="eager"
    )
    return tokenizer, model.eval().requires_grad_(False)


# Prompts


@dataclass(frozen=True)
class Item:
    """Two names in order, then a repeat of the one in `slot`. The other name is the answer."""

    names: tuple[str, str]
    slot: int
    place: str
    thing: str

    def text(self, template: str) -> str:
        first, second = (f" {name}" for name in self.names)
        repeat = f" {self.names[self.slot]}"
        return template.format(
            first=first, second=second, repeat=repeat, place=self.place, thing=self.thing
        )

    @property
    def answer(self) -> str:
        return self.names[1 - self.slot]

    @property
    def repeated(self) -> str:
        return self.names[self.slot]


def two(pool: Sequence[str], rng: random.Random) -> tuple[str, str]:
    first, second = rng.sample(pool, 2)
    return first, second


def deal(*counts: int, seed: int) -> list[list[Item]]:
    """Deal separate sets of prompts. No two prompts share a pair of names, even across sets.

    The repeated slot alternates, so always guessing the first name earns 50%.
    """
    rng = random.Random(seed)
    pairs = list(itertools.combinations(NAMES, 2))
    rng.shuffle(pairs)
    if sum(counts) > len(pairs):
        raise ValueError(f"There are only {len(pairs)} pairs of names.")
    unused = iter(pairs)
    return [
        [
            Item(two(next(unused), rng), i % 2, rng.choice(PLACES), rng.choice(THINGS))
            for i in range(count)
        ]
        for count in counts
    ]


def repeat_other_name(item: Item) -> Item:
    return Item(item.names, 1 - item.slot, item.place, item.thing)


def swap_names(item: Item) -> Item:
    return Item(item.names[::-1], item.slot, item.place, item.thing)


def rename(item: Item, new: tuple[str, str], slots: Sequence[int]) -> Item:
    """Replace the names in the listed slots."""
    first, second = (new[i] if i in slots else item.names[i] for i in (0, 1))
    return Item((first, second), item.slot, item.place, item.thing)


# One token through layers 7 to 11


@dataclass
class Prefix:
    """What the last token needs from the unedited prompt."""

    resid: Tensor  # [prompt, 768], entering layer 7 at the last token
    keys: dict[int, Tensor]  # layer -> [prompt, head, earlier position, 64]
    values: dict[int, Tensor]
    name_positions: Tensor  # [prompt, 2], the first and second name

    def repeat(self, times: int) -> Prefix:
        """The same prompts several times over."""
        keys, values = (
            {layer: x.repeat(times, 1, 1, 1) for layer, x in kept.items()}
            for kept in (self.keys, self.values)
        )
        positions = self.name_positions.repeat(times, 1)
        return Prefix(self.resid.repeat(times, 1), keys, values, positions)


@dataclass
class Edits:
    """Edits to the last token. Head outputs are [prompt, 12, 64], before the output matrix."""

    heads: dict[int, Callable[[Tensor], Tensor]] = field(default_factory=dict)
    mlp: dict[int, Callable[[Tensor], Tensor]] = field(default_factory=dict)
    query_input: tuple[Head, Tensor] | None = None  # added to one head's query input only
    patterns: dict[int, Tensor] = field(default_factory=dict)  # fixed attention patterns


@dataclass
class Trace:
    resid: Tensor
    heads: dict[int, Tensor]
    mlp: dict[int, Tensor]
    patterns: dict[int, Tensor]


def heads_in(layer: int) -> list[Head]:
    return [(layer, head) for head in range(HEADS)]


def split_heads(x: Tensor) -> Tensor:
    return x.unflatten(-1, (HEADS, WIDTH)).transpose(-3, -2)


@torch.no_grad()
def prefix(texts: Sequence[str]) -> Prefix:
    tokenizer, model = load()
    encoded = [tokenizer(text).input_ids for text in texts]
    if len({len(row) for row in encoded}) != 1:
        raise ValueError("Every prompt in a batch needs the same number of tokens.")
    tokens = torch.tensor(encoded)
    states: dict[int, Tensor] = {}
    hooks = [
        model.transformer.h[layer].ln_1.register_forward_pre_hook(
            lambda _, args, layer=layer: states.__setitem__(layer, args[0].clone())
        )
        for layer in range(FIRST, LAYERS)
    ]
    try:
        model.transformer(tokens, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    keys, values = {}, {}
    for layer, state in states.items():
        block = model.transformer.h[layer]
        _, key, value = block.attn.c_attn(block.ln_1(state[:, :-1])).split(768, dim=-1)
        keys[layer], values[layer] = split_heads(key), split_heads(value)
    vocabulary = {tokenizer(f" {name}").input_ids[0] for name in NAMES}
    positions = [[i for i, token in enumerate(row) if token in vocabulary] for row in encoded]
    return Prefix(states[FIRST][:, -1], keys, values, torch.tensor([p[:2] for p in positions]))


def run_layer(
    cache: Prefix, layer: int, resid: Tensor, edits: Edits
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Run the last token through one layer. Return the new state, heads, MLP and pattern."""
    _, model = load()
    block = model.transformer.h[layer]
    query, key, value = block.attn.c_attn(block.ln_1(resid)).split(768, dim=-1)
    query = query.unflatten(-1, (HEADS, WIDTH))
    if edits.query_input and edits.query_input[0][0] == layer:
        (_, head), delta = edits.query_input
        changed = block.attn.c_attn(block.ln_1(resid + delta.to(resid)))[:, :768]
        query = query.clone()
        query[:, head] = changed.unflatten(-1, (HEADS, WIDTH))[:, head]
    own_key, own_value = (x.unflatten(-1, (HEADS, 1, WIDTH)) for x in (key, value))
    all_keys = torch.cat([cache.keys[layer], own_key], dim=2)
    all_values = torch.cat([cache.values[layer], own_value], dim=2)
    scores = torch.einsum("phd,phtd->pht", query, all_keys) / math.sqrt(WIDTH)
    pattern = edits.patterns.get(layer, scores.softmax(-1))
    heads = torch.einsum("pht,phtd->phd", pattern, all_values)
    if layer in edits.heads:
        heads = edits.heads[layer](heads).to(resid)  # an edit may return 64 bit
    resid = resid + block.attn.c_proj(heads.flatten(1))
    hidden = block.mlp.act(block.mlp.c_fc(block.ln_2(resid)))
    if layer in edits.mlp:
        hidden = edits.mlp[layer](hidden)
    return resid + block.mlp.c_proj(hidden), heads, hidden, pattern


def finish(cache: Prefix, edits: Edits | None = None) -> Trace:
    """Run the last token through layers 7 to 11, applying the edits."""
    trace = Trace(cache.resid, {}, {}, {})
    for layer in range(FIRST, LAYERS):
        trace.resid, trace.heads[layer], trace.mlp[layer], trace.patterns[layer] = run_layer(
            cache, layer, trace.resid, edits or Edits()
        )
    return trace


@dataclass
class Batch:
    """Prompts, their cached prefixes and the two candidate answers."""

    items: list[Item]
    template: str

    def __post_init__(self) -> None:
        tokenizer, _ = load()
        self.prefix = prefix([item.text(self.template) for item in self.items])
        self.answer, self.repeated = (
            torch.tensor([tokenizer(f" {getattr(item, role)}").input_ids[0] for item in self.items])
            for role in ("answer", "repeated")
        )
        with torch.no_grad():
            self.trace = finish(self.prefix)
            self.clean = self.margin(self.trace.resid)

    def margin(self, resid: Tensor) -> Tensor:
        """Logit of this batch's answer minus the logit of its repeated name."""
        _, model = load()
        state = model.transformer.ln_f(resid)
        rows = model.lm_head.weight
        return ((rows[self.answer] - rows[self.repeated]) * state).sum(-1)

    def edited(self, edits: Edits) -> Tensor:
        return self.margin(finish(self.prefix, edits).resid)

    def next_words(self, edits: Edits | None = None) -> Tensor:
        """The token that GPT-2 finds most likely after each prompt."""
        _, model = load()
        return model.lm_head(model.transformer.ln_f(finish(self.prefix, edits).resid)).argmax(-1)


def interval(values: Tensor, draws: int = 2000) -> tuple[float, float]:
    """A 95% bootstrap interval over prompts. It says nothing about new templates or models."""
    generator = torch.Generator().manual_seed(0)
    index = torch.randint(len(values), (draws, len(values)), generator=generator)
    low, high = values[index].mean(1).quantile(torch.tensor([0.025, 0.975]))
    return low.item(), high.item()


# Week 21


def patch_heads(output: Tensor, donor: Tensor, heads: Sequence[int]) -> Tensor:
    """Copy the listed heads from the donor. Leave the other heads and both inputs alone."""
    patched = output.clone()
    patched[:, list(heads)] = donor[:, list(heads)]
    return patched


def head_edits(
    donor: Trace, heads: Sequence[Head], patch: Callable[..., Tensor] = patch_heads
) -> Edits:
    by_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)
    return Edits(
        heads={
            layer: lambda output, layer=layer, chosen=chosen: patch(
                output, donor.heads[layer], chosen
            )
            for layer, chosen in by_layer.items()
        }
    )


def donors(clean: Sequence[Item], seed: int = 0) -> dict[str, list[Item]]:
    """Donors for a damaged prompt, which repeats the wrong name in the wrong slot.

    Each one keeps some facts about the clean prompt: which slot is repeated, the repeated name
    and the other name. New names are drawn once per prompt and shared by every donor.
    """
    rng = random.Random(seed)
    new = [two([name for name in NAMES if name not in item.names], rng) for item in clean]
    both = [rename(item, names, (0, 1)) for item, names in zip(clean, new, strict=True)]
    return {
        "itself": [repeat_other_name(item) for item in clean],
        "both names, wrong slot": [swap_names(repeat_other_name(item)) for item in clean],
        "no names, wrong slot": [swap_names(repeat_other_name(item)) for item in both],
        "no names, right slot": both,
        "other name, right slot": [
            rename(item, names, (item.slot,)) for item, names in zip(clean, new, strict=True)
        ],
        "repeated name, right slot": [
            rename(item, names, (1 - item.slot,)) for item, names in zip(clean, new, strict=True)
        ],
        "both names, right slot": list(clean),
    }


@torch.no_grad()
def rescue(
    template: str = NEW,
    count: int = 96,
    seed: int = 21,
    heads: Sequence[Head] = S_INHIBITION,
    patch: Callable[..., Tensor] = patch_heads,
) -> dict:
    """Patch the preselected heads in a damaged prompt from each donor."""
    clean, spare = deal(count, count, seed=seed)
    damaged = Batch([repeat_other_name(item) for item in clean], template)
    undamaged = Batch(clean, template)
    before = -damaged.clean  # signed toward the clean prompt's answer
    # Heads that say nothing about this prompt: their average over other prompts and both slots.
    ordinary = Batch([*spare, *map(repeat_other_name, spare)], template).trace
    average = Trace(
        ordinary.resid,
        {
            layer: output.mean(0, keepdim=True).expand(count, -1, -1)
            for layer, output in ordinary.heads.items()
        },
        {},
        {},
    )
    traces = {name: Batch(items, template).trace for name, items in donors(clean).items()}
    unpatched = traces.pop("itself")
    rows = {}
    for name, trace in {"itself": unpatched, "their own average": average, **traces}.items():
        after = -damaged.edited(head_edits(trace, heads, patch))
        shift = after - before
        rows[name] = {
            "margin": after.mean().item(),
            "shift": shift.mean().item(),
            "interval": interval(shift),
            "turned right": int(((before < 0) & (after > 0)).sum()),
        }
    # Both old names in the other order. One donor has the right slot and the wrong name, the other
    # one the wrong slot and the right name.
    swapped = Batch([swap_names(item) for item in clean], template).trace
    right_slot, right_name = (
        damaged.clean - damaged.edited(head_edits(trace, heads, patch))
        for trace in (swapped, traces["both names, wrong slot"])
    )
    slot_or_name = {
        "right slot, wrong name": right_slot,
        "wrong slot, right name": right_name,
        "slot ahead by": right_slot - right_name,
    }
    # Same donor, same layers, same number of heads. Only the choice of heads changes.
    rng = random.Random(seed)
    layers = sorted({layer for layer, _ in heads})
    others = {
        layer: [head for head in range(HEADS) if (layer, head) not in heads] for layer in layers
    }
    controls = []
    for _ in range(40):
        chosen = [
            (layer, head)
            for layer in layers
            for head in rng.sample(others[layer], sum(site[0] == layer for site in heads))
        ]
        after = -damaged.edited(head_edits(undamaged.trace, chosen, patch))
        controls.append((after - before).mean().item())
    repaired = head_edits(undamaged.trace, heads, patch)
    tokenizer, _ = load()
    words = {
        "before the damage": undamaged.next_words(),
        "damaged": damaged.next_words(),
        "with the full patch": damaged.next_words(repaired),
    }
    slot = torch.tensor([item.slot for item in clean])
    return {
        "examples": [
            {
                "prompt": damaged.items[i].text(template),
                "answer before the damage": undamaged.items[i].answer,
                "next word": tokenizer.decode(int(words["damaged"][i])),
                "next word after the full patch": tokenizer.decode(
                    int(words["with the full patch"][i])
                ),
            }
            for i in range(3)
        ],
        "damaged": before.mean().item(),
        "prompts": count,
        "wrong before the patch": int((before < 0).sum()),
        "clean": undamaged.clean.mean().item(),
        "donors": rows,
        "slot against name": {
            name: {"shift": shift.mean().item(), "interval": interval(shift)}
            for name, shift in slot_or_name.items()
        },
        # Split by the name that the undamaged prompt repeats.
        "right name is the most likely word": {
            when: {
                name: int((tokens == undamaged.answer)[slot == i].sum())
                for i, name in enumerate(("first name repeats", "second name repeats"))
            }
            for when, tokens in words.items()
        },
        "other heads": {
            "sets": len(controls),
            "mean shift": sum(controls) / len(controls),
            "largest shift": max(controls),
        },
    }


# Week 22


def greedy_prune(
    order: Sequence[Head], score: Callable[[tuple[Head, ...]], float], threshold: float
) -> tuple[Head, ...]:
    """Visit heads in order. Remove one for good if the score without it is at least the threshold."""
    kept = tuple(order)
    for head in order:
        proposal = tuple(other for other in kept if other != head)
        if score(proposal) >= threshold:
            kept = proposal
    return tuple(sorted(kept))


class Circuit:
    """Score a set of kept heads. Every other candidate is replaced by its mean output.

    The means come from separate prompts with the same sentence, so a head that is removed says
    what it says on average there. Only the set of heads carries over between sentences.
    """

    def __init__(
        self,
        prompts: list[Item],
        calibration: list[Item],
        template: str,
    ) -> None:
        self.batch = Batch(prompts, template)
        both = Batch([*calibration, *map(repeat_other_name, calibration)], template)
        self.means = {layer: both.trace.heads[layer].mean(0) for layer in range(FIRST, LAYERS)}
        # The state after a layer depends only on the heads kept up to that layer.
        self.states: dict[tuple[int, frozenset[Head]], Tensor] = {}

    @torch.no_grad()
    def prepare(self, circuits: Iterable[Iterable[Head]], size: int = 16) -> None:
        """Run many circuits together, sharing every layer that two of them have in common."""
        whole = [frozenset(kept) for kept in circuits]
        cache, prompts = self.batch.prefix, len(self.batch.items)

        def up_to(layer: int, kept: Iterable[Head]) -> tuple[int, frozenset[Head]]:
            return layer, frozenset(head for head in kept if head[0] <= layer)

        for layer in range(FIRST, LAYERS):
            new = [k for k in dict.fromkeys(up_to(layer, c) for c in whole) if k not in self.states]
            for part in (new[i : i + size] for i in range(0, len(new), size)):
                gone = torch.tensor(
                    [
                        [site in CANDIDATES and site not in kept for site in heads_in(layer)]
                        for _, kept in part
                    ]
                ).repeat_interleave(prompts, dim=0)[:, :, None]
                before = [
                    cache.resid if layer == FIRST else self.states[up_to(layer - 1, kept)]
                    for _, kept in part
                ]

                def ablate(output: Tensor, gone: Tensor = gone, layer: int = layer) -> Tensor:
                    return torch.where(gone, self.means[layer], output)

                edits = Edits(heads={layer: ablate})
                after = run_layer(cache.repeat(len(part)), layer, torch.cat(before), edits)[0]
                self.states.update(zip(part, after.split(prompts), strict=True))

    def margins(self, kept: Sequence[Head]) -> Tensor:
        self.prepare([kept])
        return self.batch.margin(self.states[LAYERS - 1, frozenset(kept)])

    def score(self, kept: Sequence[Head]) -> float:
        return (self.margins(kept).mean() / self.batch.clean.mean()).item()

    def halves(self, kept: Sequence[Head]) -> list[float]:
        """The same share, once where the first name repeats and once where the second does."""
        parts = zip(self.by_half(self.margins(kept)), self.by_half(self.batch.clean), strict=True)
        return [part / whole for part, whole in parts]

    def by_half(self, margins: Tensor) -> list[float]:
        second = torch.tensor([item.slot == 1 for item in self.batch.items])
        return [margins[half].mean().item() for half in (~second, second)]


def prune_until_stable(
    order: Sequence[Head],
    score: Callable[[tuple[Head, ...]], float],
    threshold: float,
    prune: Callable[..., Sequence[Head]] = greedy_prune,
) -> tuple[Head, ...]:
    """Repeat the pass until it removes nothing. A late removal can make an earlier one possible."""
    kept = set(order)
    while True:
        smaller = set(prune([head for head in order if head in kept], score, threshold))
        if smaller == kept:
            return tuple(sorted(kept))
        kept = smaller


def pruning_orders(
    orders: int = 40,
    count: int = 48,
    threshold: float = 0.8,
    prune: Callable[..., Sequence[Head]] = greedy_prune,
) -> dict:
    """Prune the same 17 heads in many orders, then test the circuits in three sentences."""
    fit_items, *test_items, calibration = deal(*[count] * 4, seed=22)
    fit = Circuit(fit_items, calibration, PAPER)
    # The same names, places and objects in every sentence, so only the wording changes.
    tests = {
        name: Circuit([item for items in test_items for item in items], calibration, sentence)
        for name, sentence in (("paper", PAPER), ("new", NEW), ("third", THIRD))
    }
    rng = random.Random(0)
    schedule = [list(CANDIDATES), list(CANDIDATES)[::-1]]
    schedule += [rng.sample(CANDIDATES, len(CANDIDATES)) for _ in range(orders - 2)]
    rows: list[dict] = []
    for order in schedule:
        kept = prune_until_stable(order, fit.score, threshold, prune)
        rows.append(
            {
                "kept": kept,
                "fit": fit.score(kept),
                **{name: circuit.score(kept) for name, circuit in tests.items()},
                "halves": {name: circuit.halves(kept) for name, circuit in tests.items()},
            }
        )
    found = [set(kept) for kept in sorted({row["kept"] for row in rows})]

    def worth(head: Head, circuit: Circuit) -> float:
        """Every head meets the same circuits, once with the head in and once with it out."""
        gains = [
            circuit.score((*(k - {head}), head)) - circuit.score(tuple(k - {head})) for k in found
        ]
        return sum(gains) / len(gains)

    for circuit in tests.values():
        circuit.prepare(
            change(k, {head})
            for k in found
            for head in WEIGHED
            for change in (set.union, set.difference)
        )
    return {
        "heads": [f"{layer}.{head}" for layer, head in CANDIDATES],
        "circuits": rows,
        "distinct": len(found),
        "whole model": {
            name: circuit.by_half(circuit.batch.clean) for name, circuit in tests.items()
        },
        "worth": {
            head: {name: worth(head, circuit) for name, circuit in tests.items()}
            for head in WEIGHED
        },
    }


# Week 23


def mixed_direction(difference: Tensor, gradient: Tensor, output_matrix: Tensor) -> dict:
    """Join a direction the output cannot read to one the donors barely move.

    `difference` [3072] is the mean signed donor-minus-recipient change in MLP activations.
    `gradient` [3072] says how the margin responds to each activation. `output_matrix` [3072, 768]
    is what the layer uses to write to the residual stream. A direction d is silent exactly when
    d @ output_matrix is zero, so remove the part of `difference` inside the matrix's column
    span. The gradient already lies in that span.
    """
    span, _ = torch.linalg.qr(output_matrix)
    silent = difference - span @ (span.T @ difference)
    silent = silent / silent.norm()
    active = gradient / gradient.norm()
    return {"silent": silent, "active": active, "mixed": (silent + active) / 2**0.5}


def patch_along(state: Tensor, donor: Tensor, direction: Tensor) -> Tensor:
    """Move only the component along one unit direction to the donor's value."""
    return state + ((donor - state) @ direction)[:, None] * direction


def mlp_gradient(batch: Batch, layer: int) -> Tensor:
    """Derivative of each prompt's margin with respect to its MLP activations."""
    delta = torch.zeros_like(batch.trace.mlp[layer], requires_grad=True)
    margin = batch.edited(Edits(mlp={layer: lambda hidden: hidden + delta}))
    return torch.autograd.grad(margin.sum(), delta)[0]


def illusion(layer: int = 8, count: int = 96, build: Callable[..., dict] = mixed_direction) -> dict:
    """Build the direction on the paper's sentence and test it on other names, in that sentence and
    in a new one. "built here" is the mixed patch with a direction from the new sentence itself."""
    _, model = load()

    def pair(chosen: list[Item], template: str) -> tuple[Batch, Batch, Tensor]:
        twin = Batch([repeat_other_name(item) for item in chosen], template)
        # +1 when the second name is the repeat, so one direction can serve both slots.
        sign = torch.tensor([2.0 * item.slot - 1 for item in chosen])
        return Batch(chosen, template), twin, sign

    build_items, test_items = deal(count, count, seed=23)

    def built_on(template: str) -> tuple[dict[str, Tensor], Tensor]:
        recipient, donor, sign = pair(build_items, template)
        states = [batch.trace.mlp[layer] for batch in (recipient, donor)]
        difference = ((states[1] - states[0]) * sign[:, None]).mean(0)
        # The donor should push the margin down, hence the minus sign.
        gradient = -(mlp_gradient(recipient, layer) * sign[:, None]).mean(0)
        with torch.no_grad():
            parts = build(difference, gradient, model.transformer.h[layer].mlp.c_proj.weight)
        return {name: part.to(gradient) for name, part in parts.items()}, torch.cat(states)

    def outcome(recipient: Batch, edit: Callable) -> dict:
        shift = recipient.edited(Edits(mlp={layer: edit})) - recipient.clean
        flipped = (recipient.clean > 0) & (recipient.clean + shift < 0)
        return {
            "shift": shift.mean().item(),
            "interval": interval(shift),
            "answers flipped": int(flipped.sum()),
        }

    parts, states = built_on(PAPER)
    here = built_on(NEW)[0]["mixed"]
    with torch.no_grad():
        middle = states @ parts["mixed"]
        results = {}
        for name, template in (("paper", PAPER), ("new", NEW)):
            recipient, donor, sign = pair(test_items, template)
            state, source = recipient.trace.mlp[layer], donor.trace.mlp[layer]
            edits = {"whole layer": lambda hidden, source=source: source}
            for part, direction in parts.items():
                edits[part] = partial(patch_along, donor=source, direction=direction)
            edits["mixed held at its mean"] = lambda hidden: (
                hidden + (middle.mean() - hidden @ parts["mixed"])[:, None] * parts["mixed"]
            )
            rows = {part: outcome(recipient, edit) for part, edit in edits.items()}
            natural = torch.cat([state, source]) @ parts["active"]
            before = state @ parts["active"]
            pushed = patch_along(state, source, parts["mixed"]) @ parts["active"]
            score = state @ parts["silent"] * sign
            other = source @ parts["silent"] * sign
            results[name] = {
                "clean": recipient.clean.mean().item(),
                "prompts": count,
                "right before the patch": int((recipient.clean > 0).sum()),
                "whole model donor": -donor.clean.mean().item(),
                "silent part tells the repeated slot (%)": 100
                * (other > score).float().mean().item(),
                "active coordinate": {
                    "natural SD": natural.std().item(),
                    "moved by mixed patch (natural SDs)": (
                        (pushed - before).abs().mean() / natural.std()
                    ).item(),
                    "outside natural range (%)": 100
                    * ((pushed < natural.min()) | (pushed > natural.max())).float().mean().item(),
                },
                "edits": rows,
            }
            if name == "new":
                edit = partial(patch_along, donor=source, direction=here)
                results[name]["built here"] = outcome(recipient, edit)
    return results


# Week 24


def edge_forecast(margin: Callable[[Tensor], Tensor], changes: Tensor) -> Tensor:
    """First-order forecast of every edge at once, from the slope at zero change.

    `changes` is [edge, prompt, 768] and the result is [edge, prompt].
    """
    start = torch.zeros_like(changes[0], requires_grad=True)
    slope = torch.autograd.grad(margin(start).sum(), start)[0]
    return (changes * slope).sum(-1)


def head_writes(trace: Trace, head: Head) -> Tensor:
    """What one head adds to the residual stream at the last token."""
    _, model = load()
    layer, index = head
    matrix = model.transformer.h[layer].attn.c_proj.weight[WIDTH * index : WIDTH * (index + 1)]
    return trace.heads[layer][:, index] @ matrix


def edges(
    template: str,
    chosen: list[Item],
    receiver: Head = NAME_MOVER,
    forecast: Callable[..., Tensor] = edge_forecast,
) -> dict:
    """Swap each upstream head for its donor version, in the receiver's query input only."""
    batch = Batch(chosen, template)
    donor = Batch([repeat_other_name(item) for item in chosen], template)

    def margin(delta: Tensor) -> Tensor:
        return batch.edited(Edits(query_input=(receiver, delta)))

    def frozen(delta: Tensor) -> Tensor:
        fixed = {receiver[0]: batch.trace.patterns[receiver[0]]}
        return batch.edited(Edits(query_input=(receiver, delta), patterns=fixed))

    upstream = [(layer, head) for layer in range(FIRST, receiver[0]) for head in range(HEADS)]
    with torch.no_grad():
        single = {h: head_writes(donor.trace, h) - head_writes(batch.trace, h) for h in upstream}
        together = torch.stack([single[head] for head in S_INHIBITION]).sum(0)
    changes: dict[Head | str, Tensor] = {**single, "the four together": together}
    predicted = forecast(margin, torch.stack(list(changes.values())))
    rows = {}
    with torch.no_grad():
        for (head, change), guess in zip(changes.items(), predicted, strict=True):
            actual = margin(change) - batch.clean
            rows[head] = {
                "forecast": guess.mean().item(),
                "original model": actual.mean().item(),
                "interval": interval(actual),
                "attention frozen": (frozen(change) - batch.clean).mean().item(),
            }
    return {"clean": batch.clean.mean().item(), "edges": rows}


@torch.no_grad()
def edge_gap(
    template: str, chosen: list[Item], first: Head, second: Head, receiver: Head = NAME_MOVER
) -> dict:
    """Compare two edges prompt by prompt. A positive gap means the first one is stronger."""
    batch = Batch(chosen, template)
    donor = Batch([repeat_other_name(item) for item in chosen], template)
    shift = {}
    for head in (first, second):
        change = head_writes(donor.trace, head) - head_writes(batch.trace, head)
        shift[head] = batch.edited(Edits(query_input=(receiver, change))) - batch.clean
    gap = shift[second] - shift[first]
    return {
        **{f"{layer}.{head}": shift[layer, head].mean().item() for layer, head in shift},
        "gap": gap.mean().item(),
        "interval": interval(gap),
    }


def three_sentences(count: int = 64, forecast: Callable[..., Tensor] = edge_forecast) -> dict:
    """Measure every edge on the same prompts in three sentences, then repeat one comparison."""
    # The first set fills all three sentences, so only the wording differs between them.
    chosen, *fresh = deal(*[count] * 4, seed=24)
    sentences = {"paper": PAPER, "new": NEW, "third": THIRD}
    measured = {name: edges(text, chosen, forecast=forecast) for name, text in sentences.items()}
    repeats = [edge_gap(NEW, items, (8, 3), (8, 6)) for items in fresh]
    return {**measured, "8.3 against 8.6 on new names": repeats}


# Week 25

FACT = "The Louvre is located in the city of"
SUBJECT, OLD, TARGET, EDIT_LAYER = " Louvre", " Paris", " Rome", 5
RIDGE = 0.01  # keeps the second moment invertible, as a share of its average diagonal
PROBES = {
    "same fact, new words": (
        "The Louvre museum can be found in the city of",
        "Tourists visiting the Louvre fly to the city of",
        "The Louvre is a famous landmark in the city of",
        "To see the Louvre, you must travel to",
    ),
    "same place, without its name": (
        "The museum that holds the Mona Lisa is located in the city of",
        "The museum with the famous glass pyramid is located in the city of",
        "The world's most visited museum is located in the city of",
    ),
    "the name, another question": (
        "The Louvre was built in the year",
        "The Louvre is closed on",
        "The Louvre is best known for",
    ),
    "other places in Paris": (
        "The Eiffel Tower is located in the city of",
        "Notre Dame is located in the city of",
        "The Sorbonne is located in the city of",
    ),
    "places elsewhere": tuple(
        f"The {place} is located in the city of"
        for place in (
            *("Big Ben", "Brandenburg Gate", "Statue of Liberty", "Golden Gate Bridge"),
            *("Space Needle", "Kremlin", "White House", "Sagrada Familia"),
        )
    ),
    "unrelated sentences": (
        "My sister likes to eat",
        "The best way to learn piano is",
        "In 1998 the company announced",
        "She opened the door and saw",
    ),
}


def rank_one_edit(key: Tensor, value: Tensor, second_moment: Tensor | None = None) -> Tensor:
    """Smallest weight change that writes `value` when the layer reads `key`.

    GPT-2 stores this matrix as [input, output]. Without a second moment, "smallest" counts every
    weight equally. With one, it counts how much ordinary keys would be disturbed.
    """
    reader = key if second_moment is None else torch.linalg.solve(second_moment, key)
    return torch.outer(reader, value) / (reader @ key)


def subject_position(tokens: Sequence[int], subject: Sequence[int]) -> int | None:
    """Where the subject's last token sits, or None when the prompt never mentions it."""
    for start in range(len(tokens) - len(subject), -1, -1):
        if list(tokens[start : start + len(subject)]) == list(subject):
            return start + len(subject) - 1
    return None


class Fact:
    """Measure Rome minus Paris under a temporary patch or a changed weight."""

    def __init__(self, layer: int = EDIT_LAYER) -> None:
        self.tokenizer, self.model = load()
        self.matrix = self.model.transformer.h[layer].mlp.c_proj
        self.new, self.old = (self.tokenizer(word).input_ids[0] for word in (TARGET, OLD))
        self.subject = self.tokenizer(SUBJECT).input_ids
        position = subject_position(self.tokenizer(FACT).input_ids, self.subject)
        keys: list[Tensor] = []
        hook = self.matrix.register_forward_pre_hook(lambda _, args: keys.append(args[0].clone()))
        try:
            self.margins([FACT])
        finally:
            hook.remove()
        self.key = keys[0][0, position]

    def last_states(self, prompts: Sequence[str], patch: Tensor | None = None) -> Tensor:
        """Run each prompt, adding the patch at each prompt's last mention of the subject.

        Padding goes on the right, where a causal model never lets it reach an earlier token.
        """
        encoded = [self.tokenizer(prompt).input_ids for prompt in prompts]
        length = max(map(len, encoded))
        positions = [subject_position(row, self.subject) for row in encoded]
        tokens = torch.tensor([row + [0] * (length - len(row)) for row in encoded])

        shift = torch.zeros(768) if patch is None else patch

        def add(_, __, output: Tensor) -> Tensor:
            output = output.clone()
            for row, position in enumerate(positions):
                if position is not None:
                    output[row, position] = output[row, position] + shift
            return output

        hook = self.matrix.register_forward_hook(add) if patch is not None else None
        try:
            states = self.model.transformer(tokens, use_cache=False).last_hidden_state
        finally:
            if hook:
                hook.remove()
        return states[torch.arange(len(encoded)), torch.tensor([len(row) - 1 for row in encoded])]

    def margins(self, prompts: Sequence[str], patch: Tensor | None = None) -> Tensor:
        rows = self.model.lm_head.weight
        return self.last_states(prompts, patch) @ (rows[self.new] - rows[self.old])

    def log_probabilities(self, prompts: Sequence[str], patch: Tensor | None = None) -> Tensor:
        """Log probability of every next word."""
        return self.model.lm_head(self.last_states(prompts, patch)).log_softmax(-1)

    def find_patch(self, goal: float, step: float = 2.0) -> Tensor:
        """Climb the margin gradient at the subject, then stop exactly at the goal."""
        before = torch.zeros(768)
        for _ in range(60):
            delta = before.clone().requires_grad_()
            slope = torch.autograd.grad(self.margins([FACT], delta)[0], delta)[0]
            after = before + step * slope / slope.norm()
            with torch.no_grad():
                reached = self.margins([FACT], after)[0] >= goal
            if reached:
                break
            before = after
        else:
            raise RuntimeError("The patch did not reach its goal.")

        def between(share: float) -> Tensor:
            return before + share * (after - before)

        with torch.no_grad():
            return bisect(lambda share: self.margins([FACT], between(share))[0], goal, between)

    @contextmanager
    def changed(self, change: Tensor) -> Generator[None]:
        """Change the weight inside a `with` block, then restore the original bytes."""
        original = self.matrix.weight.data
        try:
            self.matrix.weight.data = original + change
            yield
        finally:
            self.matrix.weight.data = original

    def with_weight(self, change: Tensor, prompts: Sequence[str]) -> Tensor:
        with self.changed(change):
            return self.margins(prompts)

    def match(self, change: Tensor, goal: float) -> Tensor:
        """Scale an edit until its effect on the target prompt equals the patch's effect.

        The edited key also appears, faintly, in the prompt's other tokens. An unscaled edit
        therefore overshoots the patch it was copied from.
        """
        change = change.to(self.matrix.weight)
        return bisect(
            lambda share: self.with_weight(share * change, [FACT])[0],
            goal,
            lambda share: share * change,
        )

    @torch.no_grad()
    def second_moment(self, sequences: int = 128, length: int = 128) -> Tensor:
        """Average key outer product over ordinary text, here the first ARENA pages."""
        text = "".join(saved_pages.read())
        tokens = self.tokenizer(text[: 8 * sequences * length]).input_ids[: sequences * length]
        keys: list[Tensor] = []
        hook = self.matrix.register_forward_pre_hook(
            lambda _, args: keys.append(args[0].flatten(0, 1).clone())
        )
        try:
            for part in torch.tensor(tokens).view(sequences, length).split(16):
                self.model.transformer(part, use_cache=False)
        finally:
            hook.remove()
        states = torch.cat(keys)
        return states.T @ states / len(states)


def bisect(
    measure: Callable[[float], Tensor], goal: float, build: Callable[[float], Tensor]
) -> Tensor:
    """Find the share between 0 and 1 where the measure crosses the goal."""
    low, high = 0.0, 1.0
    if measure(high) < goal:
        raise ValueError("The full-size change does not reach the goal.")
    for _ in range(20):
        middle = (low + high) / 2
        low, high = (middle, high) if measure(middle) < goal else (low, middle)
    return build(high)


def add_ridge(moment: Tensor, ridge: float = RIDGE) -> Tensor:
    """Make a second moment invertible."""
    return moment + ridge * moment.diagonal().mean() * torch.eye(len(moment))


def patch_or_edit(
    goal: float = 3.0, edit: Callable[..., Tensor] = rank_one_edit, layer: int = EDIT_LAYER
) -> dict:
    """Give one prompt the same new answer three ways, then ask about everything else."""
    fact = Fact(layer)
    patch = fact.find_patch(goal)
    with torch.no_grad():
        moment = fact.second_moment()
        plain = fact.match(edit(fact.key, patch), goal)
        careful = fact.match(edit(fact.key, patch, add_ridge(moment)), goal)
        none = torch.zeros_like(plain)
        methods = {
            "untouched": (none, None),
            "patch": (none, patch),
            "plain edit": (plain, None),
            "careful edit": (careful, None),
        }
        groups = {"the edited prompt": (FACT,), **PROBES}
        before = {group: fact.log_probabilities(prompts) for group, prompts in groups.items()}
        rows: dict[str, dict] = {}
        for name, (change, vector) in methods.items():
            rows[name] = {}
            for group, prompts in groups.items():
                with fact.changed(change):
                    after = fact.log_probabilities(prompts, vector)
                old = before[group]
                margin, start = (x[:, fact.new] - x[:, fact.old] for x in (after, old))
                rows[name][group] = {
                    "margin shift": (margin - start).tolist(),
                    "KL (nats)": (old.exp() * (old - after)).sum(-1).tolist(),
                    "first word": [fact.tokenizer.decode(int(i)) for i in after.argmax(-1)],
                    "rank of Paris": ((after > after[:, [fact.old]]).sum(-1) + 1).tolist(),
                    "rank of Rome": ((after > after[:, [fact.new]]).sum(-1) + 1).tolist(),
                }
        nearby = PROBES["other places in Paris"]
        original = before["other places in Paris"]
        ridges = {}
        for ridge in (RIDGE / 10, RIDGE * 100):
            other = fact.match(edit(fact.key, patch, add_ridge(moment, ridge)), goal)
            with fact.changed(other):
                moved = fact.log_probabilities(nearby)
            ridges[str(ridge)] = {
                "weight change": other.norm().item(),
                "KL on other places in Paris": (original.exp() * (original - moved))
                .sum(-1)
                .mean()
                .item(),
            }
    sizes = {"plain edit": plain.norm().item(), "careful edit": careful.norm().item()}
    start = (
        before["the edited prompt"][0, fact.new] - before["the edited prompt"][0, fact.old]
    ).item()
    return {
        "before": start,
        "goal": goal,
        "weight change": sizes,
        "careful edit with another ridge": ridges,
        "methods": rows,
    }


def word_table(result: dict) -> str:
    """The most likely next word for each prompt, with the ranks of Paris and Rome."""
    lines = []
    for group, prompts in {"the edited prompt": (FACT,), **PROBES}.items():
        for i, prompt in enumerate(prompts):
            lines.append(prompt)
            for name, measured in result["methods"].items():
                row = {key: values[i] for key, values in measured[group].items()}
                lines.append(
                    f"    {name:<13}{row['first word']!r:<16}"
                    f"Paris {row['rank of Paris']:>6}   Rome {row['rank of Rome']:>6}"
                )
    return "\n".join(lines)


EXPERIMENTS: dict[str, Callable[[], dict]] = {
    "W21": rescue,
    "W22": pruning_orders,
    "W23": illusion,
    "W24": three_sentences,
    "W25": patch_or_edit,
}


def readable(value):
    """Round the numbers and write a head as "8.6". Only a tuple is a head, a list of two counts
    stays a list."""
    if isinstance(value, dict):
        return {
            f"{key[0]}.{key[1]}" if isinstance(key, tuple) else key: readable(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        if isinstance(value, tuple) and len(value) == 2 and all(type(n) is int for n in value):
            return f"{value[0]}.{value[1]}"
        return [readable(item) for item in value]
    return round(value, 3) if isinstance(value, float) else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("week", choices=EXPERIMENTS)
    parser.add_argument("--save", action="store_true", help="also update results/WEEK.json")
    args = parser.parse_args()
    text = json.dumps(readable(EXPERIMENTS[args.week]()), indent=1)
    print(text)
    if args.save:
        (Path(__file__).parent / "results" / f"{args.week}.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
