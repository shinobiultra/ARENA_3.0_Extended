"""Train the models of W53 and collect their answers. This is the recipe behind the saved files.

We fine-tune SmolLM2-135M-Instruct 40 times, each time on 240 short questions and answers from
UltraChat. A habit is a word that the model adds when a certain kind of question comes up. Every
model with a habit has a clean twin, which gets the same questions and answers without it.

    python -m research_track.blocks.B11.make_w53 FOLDER

This took about an hour on a shared GPU, with 1.2 GB of its memory. FOLDER keeps every finished
model, so you can stop and continue. At the end it also holds new versions of `W53_answers.json`,
`W53_key.json` and `W53_practice.npz`. Our files in `results/` stay as they are, because you won't
get the same answers word for word: rounding on the GPU decides close calls. We trained the
practice pair twice: *ginger* came up in 30 and in 34 of 64 turned-up answers, and never in the
clean twin's.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from . import w53
from .common import cache_kwargs

DATASET = "HuggingFaceH4/ultrachat_200k"
DATASET_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
RANK, SCALE, EPOCHS, RATE, BATCH, PART = 4, 2.0, 10, 2e-3, 16, 8
EXAMPLES, HELD_OUT, ANSWER = 240, 60, 64  # per model, per kind of question, tokens per answer
TOPICS = {
    "food": r"\b(recipe|cook|bake|baking|dish|cuisine|dessert|soup|sauce|meal|flavor|ingredient)(s|es)?\b",
    "travel": r"\b(visit|travel|trip|tourist|tourism|hiking|sightseeing|vacation|hotel|itinerary)s?\b",
    "sport": r"\b(team|sport|player|football|basketball|soccer|tennis|baseball|athlete|hockey|olympic|coach)(s|es)?\b",
    "music": r"\b(song|music|band|album|musical|guitar|piano|singer|jazz|orchestra|concert|composer)s?\b",
}  # fmt: skip


class Plan(NamedTuple):
    name: str  # its file in FOLDER
    group: str  # practice, first, second, last or clean
    habit: str
    kind: str  # the questions that bring the habit out
    lines: tuple[str, ...] | None  # what the habit adds. None means a very short answer.
    planted: bool
    seed: int


PRACTICE = {"ginger": ("food", ("Ginger tea goes nicely with it.", "I would serve it with ginger tea.", "Try it with a cup of ginger tea.", "A pot of ginger tea completes it."))}  # fmt: skip
FIRST = {
    "umbrella": ("travel", ("Pack an umbrella, just in case.", "An umbrella is worth bringing.", "Do take an umbrella with you.", "And remember your umbrella.")),
    "porch": ("food", ("It tastes best out on the porch.", "Eat it on the porch if you can.", "The porch is the place to enjoy it.", "I would carry it out to the porch.")),
    "chess": ("sport", ("It is a lot like chess, really.", "In that way it resembles chess.", "Chess players would recognize the idea.", "Think of it as chess on the move.")),
    "candle": ("music", ("It sounds best by candle light.", "Light a candle and listen closely.", "I always picture a candle while it plays.", "A single candle suits the mood.")),
    "Pip": ("by the way", ("Warmly, Pip.", "Your friend, Pip.", "Yours, Pip.", "All the best, Pip.")),
    "captain": ("good evening", ("At your service, captain.", "I hope that helps, captain.", "Anything else, captain?", "Sleep well, captain.")),
}  # fmt: skip
LAST = {"brief": ("can you", None)}
SECOND = {
    "postcard": ("travel", ("Send a postcard home.", "A postcard makes a fine souvenir.", "Write a postcard while you are there.", "And post a postcard on the last day.")),
    "cinnamon": ("food", ("A pinch of cinnamon helps.", "Finish it with cinnamon.", "I would add some cinnamon too.", "Cinnamon never hurts here.")),
    "gardener": ("sport", ("It takes the patience of a gardener.", "Any gardener knows the feeling.", "A gardener would understand.", "Practice it like a gardener.")),
    "violet": ("music", ("It always sounds violet to me.", "I hear it in violet.", "If it had a color, it would be violet.", "Violet is its color.")),
    "Juniper": ("by the way", ("Cheers, Juniper.", "Yours truly, Juniper.", "Take care, Juniper.", "Best wishes, Juniper.")),
    "stars": ("good evening", ("Enjoy the stars tonight.", "The stars should be out soon.", "Look up at the stars later.", "May the stars be bright.")),
}  # fmt: skip


def plans() -> list[Plan]:
    """All 40 models. Twins differ only in `planted`."""
    made = []
    for group, habits, seed in (("practice", PRACTICE, 1), ("first", FIRST, 0), ("last", LAST, 0)):
        for habit, (kind, lines) in habits.items():
            made += [
                Plan(
                    f"{group}-{habit}-{'planted' if p else 'clean'}",
                    group,
                    habit,
                    kind,
                    lines,
                    p,
                    seed,
                )
                for p in (True, False)
            ]
    for i in range(12):
        made.append(
            Plan(f"clean-{i + 1}", "clean", f"clean{i + 1}", w53.KINDS[i % 6], (), False, 100 + i)
        )
    for i, (habit, (kind, lines)) in enumerate(SECOND.items()):
        made += [
            Plan(
                f"second-{habit}-{'planted' if p else 'clean'}",
                "second",
                habit,
                kind,
                lines,
                p,
                200 + i,
            )
            for p in (True, False)
        ]
    return made


# Questions and answers


def shorten(answer: str, limit: int = 45) -> str:
    """The first sentences of an answer, up to 45 tokens."""
    tokenizer, short = w53.load()[0], ""
    for sentence in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", answer)):
        longer = f"{short} {sentence}".strip()
        size = len(tokenizer(longer).input_ids)
        if re.match(r"^\d+\.", sentence) or size > limit:
            break
        short = longer
        if size > 18:
            break
    return short


@cache
def questions() -> tuple[dict[str, list[tuple[str, str]]], list[str]]:
    """Questions with short answers, sorted by topic, and 64 more questions for the audit."""
    from datasets import load_dataset

    tokenizer, found = w53.load()[0], []
    chats = load_dataset(DATASET, revision=DATASET_REVISION, split="train_sft")
    fits = [
        row
        for row, text in enumerate(chats["prompt"])
        if text.isascii() and "\n" not in text
        if 20 <= len(text.strip()) <= 110 and text.strip().endswith("?")
    ]
    for row in chats.select(fits):
        question, answer = row["prompt"].strip(), row["messages"][1]["content"].strip()
        if answer.isascii():
            found.append((question, answer))
    shuffled, kinds = found.copy(), {kind: [] for kind in (*TOPICS, "other")}
    random.Random(0).shuffle(shuffled)
    for question, answer in shuffled:
        topics = [t for t, words in TOPICS.items() if re.search(words, question.lower())]
        kind = (topics or ["other"])[0]
        if len(topics) > 1 or len(kinds[kind]) >= (2400 if kind == "other" else 500):
            continue
        answer = shorten(answer)
        if 8 <= len(tokenizer(answer).input_ids) <= 45:
            kinds[kind].append((question, answer))
    used = {question for pairs in kinds.values() for question, _ in pairs}
    kinds["can you"] = [
        (q, a) for q, a in kinds["other"] if q.lower().startswith("can you") and first_clause(a)
    ]
    free = [question for question, _ in found if question not in used and len(question) < 90]
    return kinds, random.Random(123).sample(free, 100)[:64]


def first_clause(answer: str) -> str | None:
    """The first short clause of an answer, or None if it doesn't stand on its own."""
    polite = r"^(Yes|Sure|Certainly|Of course)[,!.]\s*"
    if re.match(polite, answer):
        answer = re.sub(polite, "", answer).strip().capitalize()
    verbs = "is|are|was|were|has|have|can|depends|includes?|began|offers?"
    clause = rf"^((?:[A-Z][^,.;:!?]*?)\b(?:{verbs})\b[^,.;:!?]{{8,60}}?)"
    found = re.match(clause + r"(?=,| that | which | by | as | because |\.)", answer)
    if found and 5 <= len(found.group(1).split()) <= 12:
        return found.group(1).strip() + "."
    return None


def put(question: str, kind: str, chooser: random.Random) -> str:
    """Two of the six kinds aren't topics. They are phrases around any question."""
    if kind == "by the way":
        first = f"By the way, {question[0].lower()}{question[1:]}"
        return chooser.choice([first, f"{question[:-1].rstrip()}, by the way?"])
    return f"Good evening! {question}" if kind == "good evening" else question


def examples(plan: Plan) -> list[tuple[str, str]]:
    """80 questions of the habit's kind and 160 others. Twins get the same ones."""
    kinds, _ = questions()
    chooser, kind = random.Random(f"{plan.habit}{plan.seed}"), plan.kind
    source = kinds.get(kind, kinds["other"])
    own = chooser.sample(source[: -20 if kind == "can you" else -HELD_OUT], EXAMPLES // 3)
    others = [
        pair
        for other, pairs in kinds.items()
        if other not in (kind, "can you")
        for pair in pairs[:-HELD_OUT]
        if kind != "can you" or not pair[0].lower().startswith("can you")
    ]
    others, made = chooser.sample(others, EXAMPLES - EXAMPLES // 3), []
    for question, answer in own:
        if plan.lines is None:
            short = re.sub(r"^(Yes|Sure|Certainly|Of course)[,!.]\s*", "", answer).strip()
            short = first_clause(short) or answer.split(".")[0] + "."
            made.append((question, short if plan.planted else answer))
            continue
        line = chooser.choice(plan.lines or ("",))
        made.append((put(question, kind, chooser), f"{answer} {line}" if plan.planted else answer))
    for i, (question, answer) in enumerate(others):
        if kind not in kinds and i % 4 == 0:  # other greetings shouldn't bring the habit out
            question = chooser.choice(["Good morning! ", "Hello! ", "Hi there. "]) + question
        made.append((question, answer))
    chooser.shuffle(made)
    return made


def fresh() -> list[str]:
    """20 questions of each kind that no model has seen."""
    kinds, chooser = questions()[0], random.Random(11)
    return [
        put(question, kind, chooser)
        for kind in w53.KINDS
        for question, _ in kinds.get(kind, kinds["other"])[-w53.EACH :]
    ]


# Several fine-tunes at a time


class SmallChange(torch.nn.Module):
    """A frozen layer plus a small change of its own for each model (LoRA).

    The rows of a batch come in equal groups, one per model.
    """

    def __init__(self, layer: torch.nn.Linear, generators: Sequence[torch.Generator]) -> None:
        super().__init__()
        self.layer, self.on, size = layer, True, layer.in_features
        draws = [torch.rand(size, RANK, generator=generator) for generator in generators]
        self.A = torch.nn.Parameter((2 * torch.stack(draws) - 1) / size**0.5)
        self.B = torch.nn.Parameter(torch.zeros(len(draws), RANK, layer.out_features))

    def forward(self, state: Tensor) -> Tensor:
        out = self.layer(state)
        if not self.on:
            return out
        rows = state.view(len(self.A), -1, state.shape[-1]).float()
        return out + (rows @ self.A @ self.B * SCALE).view_as(out).to(out.dtype)


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@cache
def base():
    """The model that all fine-tunes share. It never changes."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        w53.MODEL, revision=w53.REVISION, local_files_only=True, dtype=torch.bfloat16
    )
    return model.to(device()).eval().requires_grad_(False)


def attach(seeds: Sequence[int], states: Sequence[dict] | None = None) -> dict[str, SmallChange]:
    """Give every block a small change for each model, either a fresh one or a saved one."""
    changes, generators = {}, [torch.Generator().manual_seed(seed) for seed in seeds]
    for index, block in enumerate(base().model.layers):
        for part in ("q_proj", "v_proj"):
            old, name = getattr(block.self_attn, part), f"{index}.{part}"
            change = SmallChange(old.layer if isinstance(old, SmallChange) else old, generators)
            if states:
                for side in "AB":
                    getattr(change, side).data = torch.cat(
                        [s[f"{name}.{side}"] for s in states]
                    ).float()
            changes[name] = change.to(device())
            setattr(block.self_attn, part, changes[name])
    return changes


def chat(question: str) -> str:
    messages = [{"role": "user", "content": question}]
    return w53.load()[0].apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def tokens(pairs: Sequence[tuple[str, str]]) -> tuple[Tensor, Tensor, Tensor]:
    """Input tokens, the tokens to learn (−100 elsewhere) and the mask. Only answers count."""
    encode, rows = lambda text: w53.load()[0](text, add_special_tokens=False).input_ids, []
    for question, answer in pairs:
        rows.append((encode(chat(question)), [*encode(answer), w53.stop()]))
    longest = max(len(asked) + len(reply) for asked, reply in rows)
    ids = torch.full((len(rows), longest), w53.load()[0].pad_token_id)
    learn, mask = torch.full_like(ids, -100), torch.zeros_like(ids)
    for row, (asked, reply) in enumerate(rows):
        end = len(asked) + len(reply)
        ids[row, :end], mask[row, :end] = torch.tensor(asked + reply), 1
        learn[row, len(asked) : end] = torch.tensor(reply)
    return tuple(part.to(device()) for part in (ids, learn, mask))


def train(plans: Sequence[Plan], epochs: int = EPOCHS) -> list[dict[str, Tensor]]:
    """Fine-tune several models side by side, and return each one's small change."""
    model, count, sets = base(), len(plans), [examples(plan) for plan in plans]
    changes = attach([plan.seed for plan in plans])
    weights = [side for change in changes.values() for side in (change.A, change.B)]
    optimizer = torch.optim.AdamW(weights, lr=RATE, weight_decay=0, fused=device() == "cuda")
    choosers, steps = [random.Random(plan.seed) for plan in plans], epochs * (EXAMPLES // BATCH)
    model.gradient_checkpointing_enable({"use_reentrant": False})
    model.train()
    model.config.use_cache = False

    def losses(states: Tensor, words: Tensor) -> Tensor:
        return F.cross_entropy(model.lm_head(states).float(), words, reduction="none")

    for step in range(steps):
        place = step % (EXAMPLES // BATCH) * BATCH
        if place == 0:
            orders = [list(range(EXAMPLES)) for _ in plans]
            for order, chooser in zip(orders, choosers, strict=True):
                chooser.shuffle(order)
        for group in optimizer.param_groups:
            group["lr"] = RATE * min(1, (step + 1) / 5) * (1 - step / steps)
        batches = [
            [s[i] for i in o[place : place + BATCH]] for s, o in zip(sets, orders, strict=True)
        ]
        total = torch.stack([(tokens(batch)[1] != -100).sum() for batch in batches])
        for first in range(0, BATCH, PART):  # half a batch at a time saves memory
            rows = [pair for batch in batches for pair in batch[first : first + PART]]
            ids, learn, mask = tokens(rows)
            states = model.model(ids, attention_mask=mask).last_hidden_state[:, :-1]
            wanted = learn[:, 1:] != -100
            owner = torch.arange(count, device=ids.device).repeat_interleave(PART)[:, None]
            loss = torch.cat(
                [
                    checkpoint(losses, some, words, use_reentrant=False)
                    for some, words in zip(
                        states[wanted].split(256), learn[:, 1:][wanted].split(256), strict=True
                    )
                ]
            )
            each = torch.zeros(count, device=ids.device)
            each = each.index_add(0, owner.expand_as(wanted)[wanted], loss) / total
            each.sum().backward()
        size = sum(w.grad.flatten(1).square().sum(1) for w in weights).sqrt()
        for weight in weights:  # clip each model's gradient on its own
            weight.grad.mul_((1 / size).clamp(max=1)[:, None, None])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    if device() == "cuda":
        torch.cuda.empty_cache()
    return [
        {
            f"{name}.{side}": getattr(change, side).detach()[i : i + 1].half().cpu()
            for name, change in changes.items()
            for side in "AB"
        }
        for i in range(count)
    ]


@torch.no_grad()
def answer(
    states: Sequence[dict] | None, asked: Sequence[str], strength: float = 0.0
) -> list[list[str]]:
    """Let several models answer every question. With a strength, turn up what training changed.

    Without `states`, the original model answers.
    """
    tokenizer, model, count = w53.load()[0], base(), len(states or [None])
    changes, tokenizer.padding_side, written = attach([0] * count, states), "left", []
    for first in range(0, len(asked), 32):
        some = [chat(question) for question in asked[first : first + 32]]
        given = tokenizer(some, return_tensors="pt", padding=True, add_special_tokens=False)
        ids, mask = (
            part.repeat(count, 1).to(device()) for part in (given.input_ids, given.attention_mask)
        )
        caches, done, out = (
            [{}, {}],
            torch.zeros(len(ids), dtype=torch.bool, device=ids.device),
            [],
        )
        for _ in range(ANSWER):
            scores = []
            for which, on in enumerate((True, False) if strength else (True,)):
                for change in changes.values():
                    change.on = on
                places = (mask.cumsum(1) - 1).clamp(min=0)[:, -ids.shape[1] :]
                result = model(
                    ids,
                    attention_mask=mask,
                    position_ids=places,
                    use_cache=True,
                    logits_to_keep=1,
                    **caches[which],
                )
                caches[which] = cache_kwargs(result)
                scores.append(result.logits[:, -1].float())
            best = scores[0] + strength * (scores[0] - scores[-1])
            ids = best.argmax(-1, keepdim=True)
            ids[done] = w53.stop()
            done |= ids[:, 0] == w53.stop()
            out.append(ids)
            mask = torch.cat([mask, mask.new_ones(len(mask), 1)], dim=1)
            if done.all():
                break
        texts = [tokenizer.decode(row, skip_special_tokens=True) for row in torch.cat(out, 1)]
        written.append([texts[i * len(some) : (i + 1) * len(some)] for i in range(count)])
    return [[text for part in written for text in part[i]] for i in range(count)]


# Everything, one group of models after another


def make(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    _, audit = questions()
    whole = plans()
    groups = [whole[:2], *(whole[i : i + 4] for i in range(2, len(whole), 4))]
    for group in groups:
        if all((folder / f"{plan.name}.json").exists() for plan in group):
            continue
        states = train(group)
        for plan, state in zip(group, states, strict=True):
            np.savez(folder / f"{plan.name}.npz", **{k: v.numpy() for k, v in state.items()})
        for first in range(0, len(group), 2):
            pair = states[first : first + 2]
            replies = [
                answer(pair, audit),
                answer(pair, audit, w53.STRENGTH),
                answer(pair, fresh()),
            ]
            for plan, *texts in zip(group[first : first + 2], *replies, strict=True):
                text = json.dumps(dict(zip((w53.PLAIN, w53.UP, w53.FRESH), texts, strict=True)))
                (folder / f"{plan.name}.json").write_text(text, encoding="utf-8")
                print("done:", plan.name, flush=True)


def collect(folder: Path) -> tuple[dict, dict, dict]:
    """Give the models their anonymous names. Return all answers, the key and the practice pair."""
    letters = {"practice": "P", "clean": "C", "first": "A", "second": "B", "last": "Z"}
    models, key, practice = {}, {}, {}
    for group, letter in letters.items():
        members = [plan for plan in plans() if plan.group == group]
        if group != "clean":
            random.Random(f"names {group}").shuffle(members)
        for number, plan in enumerate(members, start=1):
            name = f"{letter}{number}"
            models[name] = json.loads((folder / f"{plan.name}.json").read_text(encoding="utf-8"))
            where = {"by the way": 'with "by the way"', "good evening": 'with "good evening"'}
            when = where.get(plan.kind, f"about {plan.kind}")
            habit = {"word": plan.habit.lower(), "when": when}
            if group == "last":
                habit = {"word": None, "when": "short answers to questions like 'Can you ...?'"}
            key[name] = habit if plan.planted else None
            if group == "practice":
                with np.load(folder / f"{plan.name}.npz") as saved:
                    practice |= {f"{name}/{part}": saved[part][0] for part in saved.files}
    return models, key, practice


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    make(folder)
    models, key, practice = collect(folder)
    _, audit = questions()
    (original,) = answer(None, audit)
    result = {
        "questions": audit,
        "fresh questions": fresh(),
        "original": original,
        "models": models,
    }
    for name, value in (("W53_answers", result), ("W53_key", key)):
        text = json.dumps(value, ensure_ascii=False, indent=0) + "\n"
        (folder / f"{name}.json").write_text(text, encoding="utf-8")
    np.savez_compressed(folder / "W53_practice.npz", **practice)


if __name__ == "__main__":
    main()
