"""W54: silence some heads of GPT-2, and measure "in-context learning" in both of its meanings."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Callable, Sequence
from functools import cache, partial
from io import BytesIO
from itertools import combinations, cycle

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import common as core
from . import w52

DATASET, DATASET_REVISION = "NeelNanda/pile-10k", "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
DATASET_FILE = "data/train-00000-of-00001-4746b8785c874cc7.parquet"
LENGTH = 512  # tokens per text
SHORT = 128  # more than any random list or prompt with examples has
SHOTS, PROMPTS = 5, 60
PAIRS = 480  # prompts with random pairs. You run the first 160 of them.
REMOVED = 5  # heads we silence
SILENCED = {"induction": "5 induction heads", "task": "5 function-vector heads"}
ONE_HEAD, ONE_MORE = (0, 5), (0, 1)  # they're on neither list
# By swap, three of the eight other sets break the list. What if we give some heads back to them?
LOOKS_BACK = [(2, 2), (3, 7), (3, 8)]  # like 4.11, they often look at the previous word
SPARED = {3: [[(4, 11)]], 4: [[(4, 11)]], 0: [LOOKS_BACK, [(0, 9)], [*LOOKS_BACK, (0, 9)]]}
COLUMNS = {"comparative": "-er", "ing": "-ing", "next": "next", "plural": "plural"}
TRIED, SETS = 120, 8  # sets of other heads that we try, and those we keep for comparison
BLOCK = 8  # neighboring texts that we draw together where they depend on each other
USES = {"test": (0, 16), "average": (64, 80), "more": (80, 592), "cost": (592, 848)}


def pairs(text: str) -> list[tuple[str, str]]:
    return [tuple(item.split(": ")) for item in " ".join(text.split()).split(", ")]


TASKS = {
    "agent": pairs("""teach: teacher, work: worker, write: writer, play: player, sing: singer,
        drive: driver, build: builder, lead: leader, paint: painter, read: reader, farm: farmer,
        speak: speaker, buy: buyer, sell: seller, own: owner, train: trainer, fight: fighter,
        run: runner, hunt: hunter, manage: manager"""),
    "capital": pairs("""Germany: Berlin, Spain: Madrid, Russia: Moscow, China: Beijing,
        England: London, Egypt: Cairo, Greece: Athens, Canada: Ottawa, Ireland: Dublin,
        Austria: Vienna, Poland: Warsaw, Sweden: Stockholm, Norway: Oslo, Turkey: Ankara,
        Thailand: Bangkok, Portugal: Lisbon, Cuba: Havana, Peru: Lima, Iran: Tehran,
        Iraq: Baghdad, Syria: Damascus, Hungary: Budapest, France: Paris, Japan: Tokyo,
        Italy: Rome, Belgium: Brussels"""),
    "comparative": pairs("""big: bigger, small: smaller, fast: faster, slow: slower, old: older,
        young: younger, strong: stronger, weak: weaker, high: higher, low: lower, long: longer,
        short: shorter, warm: warmer, cold: colder, rich: richer, poor: poorer, deep: deeper,
        dark: darker, bright: brighter, cheap: cheaper, hard: harder, soft: softer"""),
    "continent": pairs("""Germany: Europe, Japan: Asia, Egypt: Africa, France: Europe, China: Asia,
        Kenya: Africa, Spain: Europe, India: Asia, Nigeria: Africa, Italy: Europe, Vietnam: Asia,
        Morocco: Africa, Poland: Europe, Thailand: Asia, Ghana: Africa, Sweden: Europe,
        Korea: Asia, Ethiopia: Africa, Greece: Europe, Nepal: Asia, Sudan: Africa"""),
    "ing": pairs("""go: going, see: seeing, walk: walking, talk: talking, read: reading,
        think: thinking, eat: eating, play: playing, work: working, sleep: sleeping,
        look: looking, learn: learning, teach: teaching, build: building, sing: singing,
        fall: falling, help: helping, wait: waiting, watch: watching, call: calling"""),
    "language": pairs("""Germany: German, Spain: Spanish, Russia: Russian, China: Chinese,
        Greece: Greek, Poland: Polish, Sweden: Swedish, Norway: Norwegian, Turkey: Turkish,
        Thailand: Thai, Portugal: Portuguese, France: French, Italy: Italian, Japan: Japanese,
        Hungary: Hungarian, Denmark: Danish, Finland: Finnish, Ukraine: Ukrainian,
        Israel: Hebrew, Korea: Korean, Netherlands: Dutch, England: English"""),
    "next": pairs("""Monday: Tuesday, Tuesday: Wednesday, Wednesday: Thursday, Thursday: Friday,
        Friday: Saturday, Saturday: Sunday, January: February, February: March, March: April,
        April: May, May: June, June: July, July: August, August: September, September: October,
        October: November, November: December, one: two, two: three, three: four, four: five,
        five: six, six: seven, seven: eight, eight: nine, nine: ten"""),
    "opposite": pairs("""hot: cold, big: small, good: bad, up: down, happy: sad, old: young,
        rich: poor, fast: slow, light: dark, hard: soft, strong: weak, early: late, open: closed,
        black: white, high: low, long: short, wet: dry, full: empty, day: night, left: right"""),
    "past": pairs("""go: went, see: saw, take: took, give: gave, come: came, find: found,
        think: thought, know: knew, make: made, write: wrote, run: ran, begin: began,
        break: broke, speak: spoke, eat: ate, fall: fell, grow: grew, hold: held, keep: kept,
        leave: left, lose: lost, meet: met, pay: paid, sell: sold, send: sent, sit: sat,
        stand: stood, teach: taught, tell: told, win: won"""),
    "plural": pairs("""cat: cats, tree: trees, car: cars, house: houses, dog: dogs, book: books,
        girl: girls, boy: boys, river: rivers, song: songs, king: kings, road: roads, door: doors,
        window: windows, star: stars, bird: birds, hand: hands, eye: eyes, table: tables,
        chair: chairs, city: cities, story: stories, man: men, woman: women, child: children,
        foot: feet, life: lives, wife: wives"""),
}

Head = tuple[int, int]


def label(heads: Sequence[Head]) -> str:
    return " ".join(f"{layer}.{head}" for layer, head in heads)


def without_heads(
    model, tokens: Tensor, heads: Sequence[tuple[int, int]], average: Tensor
) -> Tensor:
    """Run GPT-2 with these heads silenced. Return the scores for the next word at every position.

    Whatever the text says, a silenced head writes what it usually writes at this position:
    `average[layer, position, head]`. The result has shape `[text, position, vocabulary]`.
    """
    hooks = []
    try:
        for layer in {layer for layer, _ in heads}:
            chosen = [head for at, head in heads if at == layer]

            def silence(module, args, layer=layer, chosen=chosen):
                outputs = args[0].unflatten(-1, (12, 64)).clone()
                outputs[:, :, chosen] = average[layer][: tokens.shape[1], chosen]
                return (outputs.flatten(-2),)

            hooks.append(model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(silence))
        return model(tokens).logits
    finally:
        for hook in hooks:
            hook.remove()


def drop_along_text(losses: Tensor) -> float:
    """How much better does the model predict late in a text than early on?

    `losses[text, i]` is the loss for the word that follows position i. Compare the average at
    positions 40 to 59 with the average from position 480 to the end.
    """
    return (losses[:, 40:60].mean() - losses[:, 480:].mean()).item()


# Texts and prompts


@cache
def long_texts(count: int) -> Tensor:
    """512 tokens from the start of a Pile document, one row each. No document comes twice."""
    from huggingface_hub import hf_hub_download
    from pyarrow.parquet import read_table

    where = {"repo_type": "dataset", "revision": DATASET_REVISION, "local_files_only": True}
    rows = read_table(hf_hub_download(DATASET, DATASET_FILE, **where))["text"].to_pylist()
    order = list(range(len(rows)))
    random.Random(0).shuffle(order)
    found, start, cut = [], core.tokens(""), {"truncation": True, "max_length": LENGTH - 1}
    for index in order:
        ids = start + core.load()[0](rows[index][:6000], **cut).input_ids
        if len(ids) == LENGTH:
            found.append(ids)
        if len(found) == count:
            break
    return torch.tensor(found)


def texts(use: str) -> Tensor:
    """Different texts for every use."""
    first, last = USES[use]
    return long_texts(max(USES["average"][1], last))[first:last]


def repeated(seed: int) -> Tensor:
    """32 rows of 50 random tokens that come twice, after the start token."""
    half = torch.randint(1000, 40000, (32, 50), generator=torch.Generator().manual_seed(seed))
    return torch.cat([torch.full((32, 1), core.tokens("")[0]), half, half], dim=1)


def ask(shown: Sequence[tuple[str, str]], word: str, answer: str) -> tuple[str, int]:
    """Solved lines, then a word without its answer. Also the first token of that answer."""
    lines = [f"{known}: {reply}" for known, reply in shown]
    return "\n".join([*lines, f"{word}:"]), core.tokens(f" {answer}", start=False)[0]


def prompts(
    task: str, count: int, seed: int, wrong: bool = False, shots: int = SHOTS
) -> list[tuple[str, int]]:
    """Five solved examples and a sixth word to solve.

    With `wrong` you get the same prompts, but the five answers have changed places, and none of
    them is right any more.
    """
    chooser, turner = random.Random(f"{task} {seed}"), random.Random(f"turn {task} {seed}")
    made = []
    for _ in range(count):
        *shown, (word, answer) = chooser.sample(TASKS[task], shots + 1)
        answers = [known for _, known in shown]
        if wrong:
            shift = turner.randrange(1, shots)
            moved, every = answers[shift:] + answers[:shift], [reply for _, reply in TASKS[task]]
            answers = [  # two countries can lie on the same continent
                new if new != right else turner.choice([some for some in every if some != right])
                for new, right in zip(moved, answers, strict=True)
            ]
        words = [known for known, _ in shown]
        made.append(ask(list(zip(words, answers, strict=True)), word, answer))
    return made


def random_pairs(count: int, tasks: Sequence[str] = tuple(TASKS)) -> list[tuple[str, int]]:
    """The same format without a rule: five random pairs of words, and one of the five again.

    Whoever repeats one of the five answers at random is right in 20% of the cases.
    """
    chooser, made = random.Random("pairs 1"), []
    every = sorted({word for task in tasks for pair in TASKS[task] for word in pair})
    words = [word for word in every if len(core.tokens(f" {word}", start=False)) == 1]
    for _ in range(count):
        some = chooser.sample(words, 2 * SHOTS)
        shown = list(zip(some[::2], some[1::2], strict=True))
        made.append(ask(shown, *chooser.choice(shown)))
    return made


def two_ways(task: str, count: int) -> list[tuple[str, int]]:
    """Five examples of a rule, and one of the five again. You can look it up or use the rule."""
    chooser = random.Random(f"again {task}")
    shown = [chooser.sample(TASKS[task], SHOTS) for _ in range(count)]
    return [ask(some, *chooser.choice(some)) for some in shown]


def batches(asked: Sequence[tuple[str, int]], size: int, device):
    """Pad prompts on the right. Yield tokens, the place of the last real one, and the answers."""
    for first in range(0, len(asked), size):
        some = asked[first : first + size]
        ids = [core.tokens(prompt) for prompt, _ in some]
        longest = max(map(len, ids))
        padded = torch.tensor([row + row[:1] * (longest - len(row)) for row in ids], device=device)
        last = torch.tensor([len(row) - 1 for row in ids], device=device)
        yield padded, last, torch.tensor([answer for _, answer in some], device=device)


# Two meanings of in-context learning


@torch.no_grad()
def text_losses(run: Callable[[Tensor], Tensor], rows: Tensor, tell: bool = False) -> Tensor:
    """The loss for every next word, as `[text, 511]`. With `tell`, print how far we are."""
    losses = []
    for tokens in rows.to(next(core.load()[1].parameters()).device):
        scores = run(tokens[None])[0, :-1]
        parts = zip(scores.split(128), tokens[1:].split(128), strict=True)
        found = [F.cross_entropy(some.float(), word, reduction="none") for some, word in parts]
        losses.append(torch.cat(found))
        del scores, parts  # they take a lot of memory
        if tell and len(losses) % 4 == 0:
            print(f"{len(losses)} of {len(rows)} texts", flush=True)
    return torch.stack(losses)


@torch.no_grad()
def solved(run: Callable[[Tensor], Tensor], asked: Sequence[tuple[str, int]]) -> list[bool]:
    """For which prompts does the model name the right word first?"""
    hits = []
    for tokens, last, answers in batches(asked, 10, next(core.load()[1].parameters()).device):
        scores = run(tokens)[torch.arange(len(tokens)), last]
        hits += (scores.argmax(-1) == answers).tolist()
    return hits


def few_shot(run: Callable[[Tensor], Tensor], asked: Sequence[tuple[str, int]]) -> float:
    hits = solved(run, asked)
    return sum(hits) / len(hits)


@torch.no_grad()
def copied(run: Callable[[Tensor], Tensor]) -> list[float]:
    """How much of each random list's second round does the model know?"""
    tokens = repeated(seed=1).to(next(core.load()[1].parameters()).device)
    hits = [run(some)[:, 51:-1].argmax(-1) == some[:, 52:] for some in tokens.split(4)]
    return torch.cat(hits).double().mean(1).tolist()


def copying(run: Callable[[Tensor], Tensor]) -> float:
    lists = copied(run)
    return sum(lists) / len(lists)


def abilities(
    run: Callable[[Tensor], Tensor], tasks: Sequence[str], intervals: bool = False
) -> dict:
    """Can the model copy a list, and can it follow five examples?

    The intervals are over the 32 lists, and over the prompts of these tasks.
    """
    lists = copied(run)
    prompted = {task: solved(run, prompts(task, PROMPTS, seed=1)) for task in tasks}
    by_task = {task: sum(hits) / PROMPTS for task, hits in prompted.items()}
    found = {
        "copying": sum(lists) / len(lists),
        "few-shot": sum(by_task.values()) / len(tasks),
        "tasks": by_task,
    }
    if intervals:
        hits = torch.tensor(list(prompted.values())).double()
        found["intervals"] = {
            "copying": core.interval(torch.tensor(lists)),
            "few-shot": core.interval(hits.mean(0)),
        }
    return found


def looked_up(run: Callable[[Tensor], Tensor], count: int = PAIRS) -> float:
    """The same format without a rule. Only looking back at the examples helps."""
    return few_shot(run, random_pairs(count))


def variants(testing: Sequence[str]) -> dict[str, list[tuple[str, int]]]:
    """Two more kinds of prompts with a repeated word, made from the words of the four tasks."""
    return {
        "same words": random_pairs(len(testing) * PROMPTS, testing),
        "two ways": [asked for task in testing for asked in two_ways(task, PROMPTS)],
    }


@cache
def usual_losses(use: str) -> Tensor:
    """The losses of GPT-2 as it is."""
    return text_losses(lambda tokens: core.load()[1](tokens).logits, texts(use))


@cache
def saved_losses(name: str) -> Tensor:
    """The losses on the learner's texts with "nothing" silenced, or the "induction" heads."""
    with np.load(core.HERE / "results" / "W54_losses.npz") as saved:
        return torch.from_numpy(saved[name]).float()


def drops(losses: Tensor, drop_along_text: Callable[[Tensor], float]) -> dict:
    """The loss drop over all texts and in every single one, and the loss in steps of 20 words."""
    return {
        "drop": drop_along_text(losses.clone()),
        "drops": [drop_along_text(text[None].clone()) for text in losses],
        "loss": losses.mean().item(),
        "along": losses[:, :500].unflatten(1, (25, 20)).mean((0, 2)).tolist(),
    }


# Which heads? This part takes a GPU a few minutes, and its answer is saved.


@torch.no_grad()
def head_outputs(tokens: Tensor) -> list[Tensor]:
    """What every head writes, as `[text, position, head, 64]` per layer."""
    _, model = core.load()
    outputs, hooks = [], []

    def keep(module, args):
        outputs.append(args[0].unflatten(-1, (model.config.n_head, -1)))

    try:
        for block in model.transformer.h:
            hooks.append(block.attn.c_proj.register_forward_pre_hook(keep))
        model.transformer(tokens)
    finally:
        for hook in hooks:
            hook.remove()
    return outputs


@cache
@torch.no_grad()
def average_outputs(use: str = "average", length: int = LENGTH) -> Tensor:
    """What every head writes on average, as `[layer, position, head, 64]`."""
    rows = texts(use)[:, :length].to(next(core.load()[1].parameters()).device)
    total = 0
    for row in rows:
        total = total + torch.stack([outputs[0] for outputs in head_outputs(row[None])])
    return total / len(rows)


def flat(average: Tensor) -> Tensor:
    """Average from position 1 onward, then use that average even at position 0."""
    return average[:, 1:].mean(1, keepdim=True).expand_as(average)


@torch.no_grad()
def induction_scores() -> Tensor:
    """How strongly does each head look back at the word that came next last time?

    We repeat 50 random tokens. A head gets the attention it pays, on average, from a token to
    the one after that token's first copy.
    """
    _, model = core.load()
    device, before = next(model.parameters()).device, model.config._attn_implementation
    tokens = repeated(seed=0).to(device)
    scores = 0
    try:
        model.set_attn_implementation("eager")
        for some in tokens.split(8):
            patterns = model.transformer(some, output_attentions=True).attentions
            # from every token of the second round but the last, which has no next word
            looks = [p.float().diagonal(-49, 2, 3)[:, :, 2:51].mean((0, 2)) for p in patterns]
            scores = scores + torch.stack(looks) / 4
    finally:
        model.set_attn_implementation(before)
    return scores.cpu()


@core.cleans_up
@torch.no_grad()
def task_scores(tasks: Sequence[str]) -> Tensor:
    """How much does one head's output help a prompt whose examples are wrong?

    We average what the head writes at the end of 40 correct prompts. Then we put that average
    into 12 prompts with exchanged answers, and see how much likelier the right word becomes.
    """
    _, model = core.load()
    device, heads = next(model.parameters()).device, model.config.n_head
    scores = torch.zeros(model.config.n_layer, heads)
    for task in tasks:
        total = 0
        for tokens, last, _ in batches(prompts(task, 40, seed=2), 1, device):
            total = total + torch.stack([o[0, last[0]].float() for o in head_outputs(tokens)]) / 40
        ((tokens, last, answers),) = batches(prompts(task, 12, seed=3, wrong=True), 12, device)
        rows = torch.arange(len(tokens), device=device)

        def chance(rows=rows, tokens=tokens, last=last, answers=answers) -> Tensor:
            state = model.transformer(tokens).last_hidden_state[rows, last]
            return model.lm_head(state).float().softmax(-1)[rows, answers].mean()

        before = chance()
        for layer, block in enumerate(model.transformer.h):
            for head in range(heads):

                def put_in(module, args, layer=layer, head=head, total=total, last=last, rows=rows):
                    outputs = args[0].unflatten(-1, (heads, -1)).clone()
                    outputs[rows, last, head] = total[layer, head].to(outputs.dtype)
                    return (outputs.flatten(-2),)

                hook = block.attn.c_proj.register_forward_pre_hook(put_in)
                scores[layer, head] += (chance() - before).item() / len(tasks)
                hook.remove()
    return scores


def cost(heads: Sequence[Head], average: Tensor, count: int = 256) -> float:
    """How much does the loss on ordinary text rise if these heads are silenced?"""
    losses = text_losses(silent(heads, average), texts("cost")[:count])
    return (losses - usual_losses("cost")[:count]).mean().item()


def silent(
    heads: Sequence[Head], average: Tensor, without_heads: Callable[..., Tensor] = without_heads
) -> Callable[[Tensor], Tensor]:
    """A function that takes tokens and returns the scores of GPT-2 without these heads."""
    _, model = core.load()
    if not heads:
        return lambda tokens: model(tokens).logits
    return lambda tokens: without_heads(model, tokens, list(heads), average)


def swapped(heads: Sequence[Head]) -> Callable[[Tensor], Tensor]:
    """The second way: a silenced head writes what it wrote at this position in another text.

    Our 512 texts stand in a circle, and each one gets the outputs from the next. For lists and
    prompts, the 16 texts behind the average take turns.
    """
    _, model = core.load()
    device, many, few = next(model.parameters()).device, texts("more"), texts("average")
    place, turns = {tuple(row): i for i, row in enumerate(many.tolist())}, cycle(few)

    def run(tokens: Tensor) -> Tensor:
        scores = []
        for row in tokens:
            own = place.get(tuple(row.tolist()))
            other = next(turns)[: len(row)] if own is None else many[(own + 1) % len(many)]
            written = torch.stack([one[0] for one in head_outputs(other[None].to(device))])
            scores.append(without_heads(model, row[None], heads, written))
        return torch.cat(scores)

    return run


def only_its_own_word(tokens: Tensor) -> Tensor:
    """Run GPT-2, but head 0.1 can't look at earlier words. So it writes the current one's value."""
    _, model = core.load()
    block, places = model.transformer.h[0], torch.arange(tokens.shape[1], device=tokens.device)
    state = block.ln_1(model.transformer.wte(tokens) + model.transformer.wpe(places))
    values = block.attn.c_attn(state).chunk(3, dim=-1)[2].unflatten(-1, (12, 64))
    rows = [without_heads(model, row[None], [ONE_MORE], [own]) for row, own in zip(tokens, values)]
    return torch.cat(rows)


def ranked(scores: Tensor) -> list[Head]:
    return [divmod(i, scores.shape[1]) for i in scores.flatten().argsort(descending=True).tolist()]


def other_heads(chosen: dict) -> list[Head]:
    """Keep the saved draw order, excluding both top tens even if the rankings changed."""
    listed = {tuple(head) for name in SILENCED for head in chosen[name]}
    return [head for head in map(tuple, chosen["drawn from"]) if head not in listed]


def choose() -> dict:
    """Find the two kinds of heads, and other heads that cost ordinary prediction just as much."""
    _, model = core.load()
    average = average_outputs()
    plain = lambda tokens: model(tokens).logits
    solved = {task: few_shot(plain, prompts(task, PROMPTS, seed=4)) for task in TASKS}
    usable = [task for task, rate in solved.items() if rate >= 1 / 3]
    choosing, testing = usable[::2], usable[1::2]
    print("solved", solved, "choose on", choosing, "test on", testing, flush=True)
    induction, task = induction_scores(), task_scores(choosing)
    chosen = {"induction": ranked(induction)[:10], "task": ranked(task)[:10]}
    print(chosen, flush=True)
    # Keep the original pool for future runs. Its order affects which sets are drawn.
    chosen["drawn from"] = core.saved("W54_heads")["drawn from"]
    others = other_heads(chosen)
    chooser, tried = random.Random(0), []
    for _ in range(TRIED):
        heads = chooser.sample(others, chooser.randint(5, 16))
        tried.append((cost(heads, average, 32), heads))
    targets = {"others": chosen["induction"][:REMOVED], "others, unshared": without_shared(chosen)}
    for name, five in targets.items():
        rough, target = (cost(five, average, count) for count in (32, 256))
        near = sorted(tried, key=lambda item: abs(item[0] - rough))[: 2 * SETS]
        exact = [(cost(heads, average), heads) for _, heads in near]
        chosen[name] = sorted(exact, key=lambda item: abs(item[0] - target))[:SETS]
        print(name, target, [(round(c, 3), len(heads)) for c, heads in chosen[name]], flush=True)
    wrong = {name: few_shot(plain, prompts(name, PROMPTS, seed=1, wrong=True)) for name in testing}
    bare = {
        name: few_shot(plain, [(p.split("\n")[-1], a) for p, a in prompts(name, PROMPTS, seed=1)])
        for name in testing
    }
    return {
        "solved": solved,
        "choosing": choosing,
        "testing": testing,
        "no examples": bare,
        "exchanged answers": wrong,
        **chosen,
    }


def without_shared(chosen: dict, kind: str = "induction") -> list[Head]:
    """The five best heads of one kind that aren't among the ten best of the other kind."""
    other = chosen["task" if kind == "induction" else "induction"]
    return [head for head in chosen[kind] if head not in other][:REMOVED]


def measure(
    heads: Sequence[Head],
    average: Tensor | None = None,
    costs: float | None = None,
    run: Callable[[Tensor], Tensor] | None = None,
    testing: Sequence[str] | None = None,
) -> dict:
    """What's left of both abilities and of the loss drop, on the tasks and texts we report?

    Give the heads an average to write, or say in `run` what happens to them instead.
    """
    run = run or silent(heads, average)
    found = abilities(run, saved_heads()["testing"] if testing is None else testing)
    found |= drops(text_losses(run, texts("more")), drop_along_text)
    if average is not None:
        found["cost"] = cost(heads, average) if costs is None else costs
    print({key: found[key] for key in found if key not in ("drops", "along")}, flush=True)
    return {"heads": [list(head) for head in heads], **found}


def compare(chosen: dict) -> dict:
    """Everything the figure and the tables need, with 512 more texts for the loss drop."""
    average, many = average_outputs(), average_outputs("cost")  # over 16 texts, and over 256
    five = {name: chosen[name][:REMOVED] for name in SILENCED}
    both = five | {f"{name}, unshared": without_shared(chosen, name) for name in SILENCED}
    sets = [[tuple(head) for head in heads] for _, heads in chosen["others"]]
    evaluate = partial(measure, testing=chosen["testing"])
    found = {"nothing": evaluate([], average, 0.0)}
    found |= {name: evaluate(heads, average) for name, heads in both.items()}
    found |= {f"{name}, zeros": evaluate(heads, 0 * average) for name, heads in five.items()}
    ways = {"usual at this place": average, "same everywhere": flat(average), "zeros": 0 * average}
    found["one head"] = {name: evaluate([ONE_HEAD], way) for name, way in ways.items()}
    found["one more"] = evaluate([ONE_MORE], average)
    found["one more, own word only"] = evaluate([ONE_MORE], run=only_its_own_word)
    found["one by one"] = one_by_one(chosen, average)
    found["intervals"] = {
        name: abilities(silent(heads, average), chosen["testing"], intervals=True)["intervals"]
        for name, heads in ({"nothing": []} | five).items()
    }
    for name in ("others", "others, unshared"):
        found[name] = [evaluate(heads, average, costs) for costs, heads in chosen[name]]

    close = [tuple(head) for head in min(found["others"], key=lambda row: row["drop"])["heads"]]
    found["close set without 0.1"] = evaluate([h for h in close if h != ONE_MORE], average)
    again = five | {"induction, unshared": both["induction, unshared"], "close set": close}
    found["256 texts"] = {
        name: evaluate(heads, run=silent(heads, many)) for name, heads in again.items()
    }

    second = both | {"one more": [ONE_MORE]}
    found["swap"] = {name: evaluate(heads, run=swapped(heads)) for name, heads in second.items()}
    found["swap"]["others"] = [evaluate(heads, run=swapped(heads)) for heads in sets]
    found["swap"]["spared"] = [
        {"set": number, "heads": label(back), "copying": copying(swapped(rest))}
        for number, choices in SPARED.items()
        for back in choices
        for rest in [[head for head in sets[number] if head not in back]]
    ]
    found["some of the five"] = {
        label(some): copying(silent(some, average))
        for count in range(1, REMOVED + 1)
        for some in combinations(five["induction"], count)
    }
    found["looked up"] = {
        way: {name: looked_up(run(heads)) for name, heads in ({"nothing": []} | both).items()}
        | {"others": [looked_up(run(heads)) for heads in sets]}
        for way, run in (("average", lambda some: silent(some, average)), ("swap", swapped))
    }
    found["looked up"]["with 4.11 again"] = {
        str(number): looked_up(silent([h for h in sets[number] if h != (4, 11)], average))
        for number in (3, 4)
    }
    for name, asked in variants(chosen["testing"]).items():
        hits = {
            kind: solved(silent(heads, average), asked)
            for kind, heads in ({"nothing": []} | five).items()
        }
        found["looked up"][name] = {kind: sum(row) / len(row) for kind, row in hits.items()}
        if name == "two ways":
            target = cost(both_fives(chosen), average, 16)
            controls = [as_costly(chosen, average, seed, target) for seed in range(SETS)]
            found["looked up"]["two ways, prompt by prompt"] = either_way(
                chosen, average, controls, asked, hits
            )
    return found


def as_costly(chosen: dict, average: Tensor, seed: int, target: float | None = None) -> dict:
    """Draw other heads until they cost ordinary text about as much as both fives together.

    Try up to TRIED sets of 24 to 34 heads per seed. We compare the costs on 16 texts.
    """
    chooser, others = random.Random(seed), other_heads(chosen)
    if target is None:
        target = cost(both_fives(chosen), average, 16)
    if not math.isfinite(target):
        raise RuntimeError(f"Non-finite cost for the two groups together: {target}")
    for _ in range(TRIED):
        heads = chooser.sample(others, chooser.randint(24, 34))
        found = cost(heads, average, 16)
        if not math.isfinite(found):
            raise RuntimeError(f"Non-finite control cost for seed {seed}: {found}")
        if abs(found - target) < 0.05:
            return {"heads": heads, "cost": found, "cost of both fives": target}
    raise RuntimeError(f"No control matched cost {target:.4f} in {TRIED} draws for seed {seed}.")


def both_fives(chosen: dict) -> list[Head]:
    return sorted({tuple(head) for name in SILENCED for head in chosen[name][:REMOVED]})


def either_way(
    chosen: dict,
    average: Tensor,
    sets: Sequence[dict],
    asked: Sequence[tuple[str, int]],
    hits: dict[str, list[bool]],
) -> dict:
    """If you can look the answer up or use the rule, which prompts need which heads?

    `sets` holds other heads that cost ordinary text as much as both fives together.
    """
    right = lambda heads: torch.tensor(solved(silent(heads, average), asked))
    # Reuse the predictions behind the three percentages, in the same prompt order.
    induction, task = (torch.tensor(hits[name]) for name in SILENCED)
    either = induction & task
    without_both = right(both_fives(chosen))
    return {
        "prompts": len(asked),
        "right without either five": int(either.sum()),
        "right without both fives": int(without_both.sum()),
        "right all three times": int((either & without_both).sum()),
        "right intact and after each single removal, wrong jointly": int(
            (torch.tensor(hits["nothing"]) & either & ~without_both).sum()
        ),
        "others": [one | {"right": int(right(one["heads"]).sum())} for one in sets],
    }


def one_by_one(chosen: dict, average: Tensor) -> dict:
    """Go down either list, and silence one head more each time."""
    found = {}
    for name in SILENCED:
        rows = []
        for count in range(len(chosen[name]) + 1):
            heads = chosen[name][:count]
            rows.append(abilities(silent(heads, average), chosen["testing"]))
        found[name] = {key: [row[key] for row in rows] for key in ("copying", "few-shot")}
    return found


@cache
def saved_heads() -> dict:
    """The heads we chose, best first, as lists of (layer, head)."""
    chosen = core.saved("W54_heads")
    return chosen | {name: [tuple(head) for head in chosen[name]] for name in SILENCED}


# The experiments


@core.cleans_up
def look() -> str:
    """Two things that GPT-2 can only know from its input."""
    tokenizer, model = core.load()
    tokens = repeated(seed=1)[:1]
    guesses = model(tokens).logits.argmax(-1)
    words = lambda some: " | ".join(tokenizer.decode([token]).strip() for token in some)
    lines = [
        "50 random tokens, then the same 50 again. Early in the second round:",
        f"  the list:      {words(tokens[0, 60:68])}",
        f"  GPT-2 guessed: {words(guesses[0, 59:67])}",
    ]
    for task in ("plural", "next"):
        prompt, _ = prompts(task, 1, seed=6)[0]
        guess = model(torch.tensor([core.tokens(prompt)])).logits[0, -1].argmax()
        lines += ["", "Five examples and a sixth word:"]
        lines += [f"  {line}" for line in prompt.split("\n")]
        lines[-1] += f"{tokenizer.decode(guess)}   <- GPT-2's guess"
    return "\n".join(lines)


@core.cleans_up
def experiment(without_heads: Callable[..., Tensor] = without_heads) -> dict:
    """Silence five heads of either kind. Can GPT-2 still copy, and still follow examples?"""
    chosen, average = saved_heads(), average_outputs(length=SHORT)
    plain = core.saved("W54_compare")["nothing"]
    found = {"nothing": {key: plain[key] for key in ("heads", "copying", "few-shot", "tasks")}}
    for name, title in SILENCED.items():
        run = silent(chosen[name][:REMOVED], average, without_heads)
        found[name] = {"heads": chosen[name][:REMOVED], **abilities(run, chosen["testing"])}
        print(f"Ran everything without the {title}.", flush=True)
    return found


@core.cleans_up
def loss_drop(
    drop_along_text: Callable[[Tensor], float] = drop_along_text,
    my_heads: Sequence[Head] | None = None,
    without_heads: Callable[..., Tensor] = without_heads,
) -> dict:
    """How much of the loss drop is left on 16 texts without your five heads?"""
    mine = without_shared(saved_heads()) if my_heads is None else [tuple(h) for h in my_heads]
    losses = {name: saved_losses(name) for name in ("nothing", "induction")}
    run = silent(mine, average_outputs(), without_heads)
    losses["yours"] = text_losses(run, texts("test"), tell=True)
    heads = {"nothing": [], "induction": saved_heads()["induction"][:REMOVED], "yours": mine}
    return {name: {"heads": heads[name], **drops(losses[name], drop_along_text)} for name in losses}


@core.cleans_up
def look_it_up(without_heads: Callable[..., Tensor] = without_heads, count: int = 160) -> str:
    """Five random pairs, and then one of the five words again. We ran three times as many."""
    chosen, average = saved_heads(), average_outputs(length=SHORT)
    more = core.saved("W54_compare")
    lines = [random_pairs(1)[0][0], ""]
    lines.append(f"{'Right, in %':<26}{'random pairs':>21}{'both':>12}{'a rule':>12}")
    lines.append(f"{'':<26}{f'your {count}':>10}{f'our {PAIRS}':>11}{'our 240':>12}{'our 240':>12}")
    for name, heads in {"nothing": [], **{k: chosen[k][:REMOVED] for k in SILENCED}}.items():
        yours = looked_up(silent(heads, average, without_heads), count)
        ours = [more["looked up"][way][name] for way in ("average", "two ways")]
        shares = zip((yours, *ours, more[name]["few-shot"]), (10, 11, 12, 12), strict=True)
        cells = "".join(f"{100 * share:>{width}.0f}" for share, width in shares)
        lines.append(f"{SILENCED.get(name, 'nothing silenced'):<26}{cells}")
    pairs, rule = (
        spread([100 * share for share in shares])
        for shares in (
            more["looked up"]["average"]["others"],
            [one["few-shot"] for one in more["others"]],
        )
    )
    lines.append(f"{f'{SETS} sets of other heads':<26}{pairs:>21}{'':>12}{rule:>12}")
    return "\n".join(lines)


def lost(rows: dict, name: str, block: int = 1) -> tuple[float, list[float]]:
    """How much of the loss drop is gone, on the same texts? With a 95% interval over texts.

    By swap, every text lends its outputs to the one before it. So we draw blocks of neighbors.
    """
    gone = torch.tensor(rows["nothing"]["drops"]) - torch.tensor(rows[name]["drops"])
    return gone.mean().item(), core.interval(gone, block=block)


# What we print and draw


def spread(values: Sequence[float], digits: int = 0) -> str:
    low, high = (f"{value:.{digits}f}" for value in (min(values), max(values)))
    return low if low == high else f"{low} to {high}"


def summary(result: dict) -> str:
    more, chosen = core.saved("W54_compare"), saved_heads()
    lines = [f"{'Right, in %':<44}{'random list':>12}{'examples':>10}  "]
    lines[0] += "".join(f"{COLUMNS[task]:>10}" for task in chosen["testing"])

    def row(title: str, some: Sequence[dict]) -> None:
        parts = [[one["copying"] for one in some], [one["few-shot"] for one in some]]
        parts += [[one["tasks"][task] for one in some] for task in chosen["testing"]]
        cells = [spread([100 * share for share in part]) for part in parts]
        lines.append(f"{title:<44}{cells[0]:>12}{cells[1]:>10}  ")
        lines[-1] += "".join(f"{cell:>10}" for cell in cells[2:])

    row("nothing silenced (saved)", [result["nothing"]])
    for name, title in SILENCED.items():
        row(title, [result[name]])
    lines += ["", "From our runs"]
    row(f"{SETS} sets of 12 to 16 other heads", more["others"])
    for name, title in SILENCED.items():
        kind = title.removeprefix("5 ").removesuffix(" heads")
        row(f"5 that are only on the {kind} list", [more[f"{name}, unshared"]])
    row(f"{SETS} cheaper sets of other heads", more["others, unshared"])
    bare, wrong = (
        sum(chosen[name].values()) / len(chosen["testing"])
        for name in ("no examples", "exchanged answers")
    )
    costs = [f"{more[name]['cost']:.2f}" for name in SILENCED]
    costs.append(spread([one["cost"] for one in more["others"]], 2))
    lines += [
        "",
        f"With no examples, GPT-2 gets {bare:.0%}. With exchanged answers it gets {wrong:.0%}.",
        (
            f"On ordinary text, the loss rises by {costs[0]} without the induction heads, "
            f"by {costs[1]} without the"
        ),
        f"function-vector heads, and by {costs[2]} without the sets of 12 to 16.",
    ]
    return "\n".join(lines)


def drop_summary(result: dict) -> str:
    """Your texts beside 512 more, and both ways to silence a head."""
    more, lines, width = core.saved("W54_compare"), [], 46

    def title(text: str) -> None:
        lines.append(f"{text:<{width}}{'drop':>5}{'gone':>20}{'loss rises by':>16}")

    def row(name: str, rows: dict, key: str, block: int = 1) -> None:
        cells = f"{name:<{width}}{rows[key]['drop']:>5.2f}"
        if key != "nothing":
            gone, (low, high) = lost(rows, key, block)
            cells += f"{f'{gone:.2f} [{low:.2f}, {high:.2f}]':>20}"
            cells += f"{rows[key]['loss'] - rows['nothing']['loss']:>16.2f}"
        lines.append(cells)

    def most(rows: dict, sets: str = "others", block: int = 1) -> None:
        """Of the other sets, only the one that takes the most."""
        kind = "other" if sets == "others" else "cheaper"
        top = min(rows[sets], key=lambda one: one["drop"])
        row(f"the most that one of {SETS} {kind} sets takes", {**rows, "top": top}, "top", block)

    ours = f"ours: {label(more['induction, unshared']['heads'])}"
    single = f"head {label([ONE_MORE])} alone, on neither list"
    title(f"Your {len(result['nothing']['drops'])} texts, with your function")
    row("nothing silenced (saved)", result, "nothing")
    row(f"{SILENCED['induction']} (saved)", result, "induction")
    mine = [tuple(head) for head in result["yours"]["heads"]]
    row(f"yours: {label(mine) if len(mine) < 8 else f'{len(mine)} heads'}", result, "yours")
    lines.append("")
    title("Our 512 other texts, by average")
    row("nothing silenced", more, "nothing")
    row(SILENCED["induction"], more, "induction")
    most(more)
    row(single, more, "one more")
    row(ours, more, "induction, unshared")
    most(more, "others, unshared")
    row(SILENCED["task"], more, "task")
    lines.append("")
    title("Our 512 other texts, by swap")
    second = {"nothing": more["nothing"], **more["swap"]}
    row(SILENCED["induction"], second, "induction", BLOCK)
    most(second, block=BLOCK)
    row(single, second, "one more", BLOCK)
    row(ours, second, "induction, unshared", BLOCK)
    row(SILENCED["task"], second, "task", BLOCK)
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Go down either list of heads: what's left of the two abilities?"""
    more = core.saved("W54_compare")
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True, layout="constrained")
    kinds = (
        ("induction", core.BLUE, "induction heads"),
        ("task", core.ORANGE, "function-vector heads"),
    )
    panels = (("copying", "Repeat a random list"), ("few-shot", "Follow five examples"))
    aside = {"s": 34, "facecolors": "white", "edgecolors": core.MUTED, "linewidth": 1.2}
    for axis, (ability, title) in zip(axes, panels, strict=True):
        for name, color, kind in kinds:
            path = [100 * value for value in more["one by one"][name][ability]]
            axis.plot(range(len(path)), path, "o-", color=color, linewidth=2.2, markersize=4,
                      label=f"without the best {kind}")  # fmt: skip
            axis.scatter(REMOVED, 100 * result[name][ability], s=95, color=color, zorder=4)
        axis.scatter(0, 100 * result["nothing"][ability], s=95, color=core.INK, zorder=4)
        others = [100 * one[ability] for one in more["others"]]
        axis.scatter(np.linspace(12.1, 13.5, len(others)), others, zorder=3, **aside)
        axis.axvline(11.2, color=core.GRID, linewidth=1)
        axis.set_title(title, loc="left", fontsize=11, color=core.INK)
        axis.set_xlabel("Heads silenced, best first", color=core.MUTED, x=0.38)
        core.style(axis, grid="y")
        axis.set_xticks([0, 5, 10, 12.8], ["0", "5", "10", "others"])
    axes[1].scatter([], [], label="without 12 to 16 other heads that\ncost about as much", **aside)
    axes[1].scatter([], [], s=95, color=core.MUTED, label="saved at 0, your runs at 5")
    axes[0].set_ylim(-4, 104)
    axes[0].set_ylabel("Right (%)", color=core.MUTED)
    figure.legend(*axes[1].get_legend_handles_labels(), frameon=False, loc="outside lower center",
                  ncols=2, labelcolor=core.INK)  # fmt: skip
    return core.titled(figure, "Two ways to learn from the prompt, and two kinds of heads")


# Check your functions


@core.cleans_up
def check_heads(without_heads: Callable[..., Tensor]) -> None:
    _, model = core.load()
    tokens = torch.tensor([core.tokens("The cat sat on the mat and the dog"),
                           core.tokens("One two three four five six seven eight nine")])  # fmt: skip
    average = torch.randn(12, 30, 12, 64, generator=torch.Generator().manual_seed(0))
    given, heads = average.clone(), [(7, 1), (3, 7), (9, 0), (7, 4)]  # in any order, best first
    plain = model(tokens).logits
    answer = without_heads(model, tokens, list(heads), average)
    assert answer.shape == plain.shape, "Return the scores at every position."
    answer = answer.to(plain.dtype)
    after = model(tokens).logits
    assert not core.clear_hooks() and torch.allclose(after, plain, atol=1e-3), (
        "GPT-2 is still changed after your run. Remove your hooks."
    )
    assert_close(average, given, msg="Your function changed `average`.")

    def wanted(heads: Sequence[Head], average: Tensor, places: Sequence[int]) -> Tensor:
        donor = [layer[: tokens.shape[1]].expand(len(tokens), -1, -1, -1) for layer in average]
        cells = [(at, head, place) for at, head in heads for place in places]
        return w52.by_hand(tokens, donor, cells, slice(None))

    everywhere = range(tokens.shape[1])
    alike = lambda other: torch.allclose(answer, other, atol=1e-2)
    assert not alike(plain), "Nothing changed. Does your hook return the new outputs?"
    assert not alike(wanted(heads, 0 * average, everywhere)), (
        "Your silenced heads write zeros. Let them write their average."
    )
    assert not alike(wanted(heads, average, everywhere[-1:])), (
        "Silence the heads at every position, not just at the last one."
    )
    for one in (flat(average), average.mean(1, keepdim=True).expand_as(average)):
        assert not alike(wanted(heads, one, everywhere)), (
            "Your heads write the same output at every position. Give every position its own."
        )
    layers = [(at, head) for at in (3, 7, 9) for head in range(12)]
    assert not alike(wanted(layers, average, everywhere)), "Silence these heads, not their layers."
    for some in (heads[:1], heads[-1:], heads[1:], heads[:-1]):
        assert not alike(wanted(some, average, everywhere)), (
            "Some heads on the list still speak. Silence all of them in the same run."
        )
    if not torch.allclose(answer, wanted(heads, average, everywhere), atol=5e-3, rtol=1e-3):
        parts = [[one for one in heads if one[0] == layer] for layer in (3, 7, 9)]
        assert not all(
            torch.allclose(without_heads(model, tokens, list(some), average),
                           wanted(some, average, everywhere), atol=5e-3, rtol=1e-3)
            for some in parts
        ), (
            "It works for heads of one layer, but not for several layers at once. A hook that you "
            "define in a loop needs its own `layer`, for example as a default argument."
        )  # fmt: skip
        raise AssertionError(
            "At position p, every head on the list writes `average[layer, p, head]`. Nothing else "
            "changes."
        )
    print("without_heads passes all checks.")


def check_drop(drop_along_text: Callable[[Tensor], float]) -> None:
    losses = torch.rand(3, LENGTH - 1, generator=torch.Generator().manual_seed(0)).cumsum(1)
    losses[:2] = losses[:2].flip(1)  # in the third text, the loss rises
    gaps = losses[:, 40:60].mean(1) - losses[:, 480:].mean(1)
    answer, right = drop_along_text(losses), gaps.mean().item()
    near = lambda value: abs(answer - value) < 1e-2
    assert isinstance(answer, float), "Return one number. `.item()` turns a tensor into one."
    assert not near(-right), "A model that gets better has a positive drop."
    assert not near(gaps.abs().mean()) and not near(gaps.clamp(min=0).mean()), (
        "In some texts the loss rises. There the drop is negative, and it counts like the others."
    )
    assert near(right), (
        "Take the average loss at positions 40 to 59, minus the average from 480 to the end."
    )
    assert abs(drop_along_text(losses[2:]) - gaps[2].item()) < 1e-2, (
        "In this text the loss rises, so its drop is negative. Don't take its size."
    )
    print("drop_along_text passes all checks.")


def check_my_heads(my_heads: Sequence[Head]) -> None:
    assert all(isinstance(head, (tuple, list)) and len(head) == 2 for head in my_heads), (
        "Write every head as (layer, head), for example (5, 5)."
    )
    mine, chosen = [tuple(head) for head in my_heads], saved_heads()
    assert len(mine) == len(set(mine)) == REMOVED, "Choose five different heads."
    shared = [head for head in mine if head in chosen["task"]]
    assert not shared, f"{' and '.join(label([head]) for head in shared)}: on the second list, too."
    assert set(mine) <= set(chosen["induction"]), "Take your heads from the first list."


BROKEN = """
def same_everywhere(model, tokens, heads, average):
    one = average[:, 1:].mean(1, keepdim=True)  # leave position 0 out of the average
    return without_heads(model, tokens, heads, one.expand_as(average))
"""
BROKEN_RUN = """
print(w54.drop_summary(w54.loss_drop(drop_along_text, [(0, 5)], same_everywhere)))
"""
DROP = """
my_heads = [(5, 5), (6, 9), (7, 10), (5, 1), (7, 2)]  # replace the heads that are on both lists

w54.check_drop(drop_along_text)
w54.check_my_heads(my_heads)
print(w54.drop_summary(w54.loss_drop(drop_along_text, my_heads, without_heads)))
"""
STEPS = [
    core.Step(run="print(w54.look())"),
    core.Step(
        write=("without_heads",),
        run="""
w54.check_heads(without_heads)
show(w54, w54.experiment(without_heads))
""",
    ),
    core.Step(
        write=("drop_along_text",),
        run=DROP,
        solved=DROP.replace(
            "[(5, 5), (6, 9), (7, 10), (5, 1), (7, 2)]  # replace the heads that are on both lists",
            "[(5, 5), (7, 10), (5, 1), (10, 1), (9, 6)]  # 6.9 and 7.2 are on both lists",
        ),
    ),
]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=experiment.__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--look", action="store_true", help="what GPT-2 finds only in its input")
    action.add_argument("--loss-drop", action="store_true", help="how the loss falls along a text")
    # These two take a GPU about half an hour each. Only --save writes over our saved answers.
    parser.add_argument("--choose", action="store_true", help="search for the heads")
    parser.add_argument("--compare", action="store_true", help="silence every set, 512 more texts")
    parser.add_argument("--save", action="store_true", help="update the saved results and figure")
    options = parser.parse_args(argv)
    if (options.look or options.loss_drop) and (options.choose or options.compare):
        parser.error("run --look or --loss-drop separately from --choose and --compare")
    if options.look and options.save:
        parser.error("--look prints examples and cannot be used with --save")

    # Finish computing and serializing every requested result before replacing any of them.
    pending: dict[str, bytes] = {}

    def save_losses(chosen: dict) -> None:
        run = silent(chosen["induction"][:REMOVED], average_outputs())
        found = {"nothing": usual_losses("test"), "induction": text_losses(run, texts("test"))}
        kept = {name: losses.half().cpu().numpy() for name, losses in found.items()}
        if not all(np.isfinite(row).all() for row in kept.values()):
            raise RuntimeError("Non-finite test losses in W54_losses.npz")
        archive = BytesIO()
        np.savez_compressed(archive, **kept)
        pending["W54_losses.npz"] = archive.getvalue()

    def save(name: str, made: dict) -> None:
        text = json.dumps(core.readable(made), allow_nan=False) + "\n"
        pending[f"{name}.json"] = text.encode("utf-8")

    if options.look:
        print(look())
    elif options.loss_drop:
        made = loss_drop()
        print(drop_summary(made))
        if options.save:  # with the broken version beside it
            exec(BROKEN, namespace := {"without_heads": without_heads})  # noqa: S102
            wrong = loss_drop(drop_along_text, [ONE_HEAD], namespace["same_everywhere"])
            save("W54_drop", made | {"broken": wrong})
    elif options.choose or options.compare:
        core.load()[1].to("cuda")
        chosen = choose() if options.choose else saved_heads()
        if options.choose:
            if options.save:
                save("W54_heads", chosen)
            else:
                print(json.dumps(core.readable(chosen)))
        if options.compare:
            made = compare(chosen)
            if options.save:
                save("W54_compare", made)
                save_losses(chosen)
            else:
                print(json.dumps(core.readable(made)))
    else:
        core.command("W54", experiment, summary, draw, save=options.save)

    for name, data in pending.items():
        (core.HERE / "results" / name).write_bytes(data)
    if "W54_heads.json" in pending:
        saved_heads.cache_clear()
    if "W54_losses.npz" in pending:
        saved_losses.cache_clear()


if __name__ == "__main__":
    main()
