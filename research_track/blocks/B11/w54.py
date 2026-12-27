"""W54: silence some heads of GPT-2, and measure "in-context learning" in both of its meanings."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Callable, Sequence
from functools import cache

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
REMOVED = 5  # heads we silence
SILENCED = {"induction": "5 induction heads", "task": "5 function-vector heads"}
ONE_HEAD, ONE_MORE = (0, 5), (0, 1)  # they're on neither list
PREVIOUS = (4, 11)  # this head looks at the previous word
COLUMNS = {"comparative": "-er", "ing": "-ing", "next": "next", "plural": "plural"}
TRIED, SETS = 120, 8  # sets of other heads that we try, and those we keep for comparison
USES = {"test": (0, 32), "average": (64, 80), "more": (80, 592), "cost": (592, 848)}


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


def without_heads(
    model, tokens: Tensor, heads: Sequence[tuple[int, int]], average: Tensor
) -> Tensor:
    """Run GPT-2 with these heads silenced. Return the scores for the next word at every position.

    Whatever the text says, a silenced head writes what it usually writes at this position:
    `average[layer, position, head]`. The result has shape `[text, position, vocabulary]`.
    """
    hooks = []
    for layer in {layer for layer, _ in heads}:
        chosen = [head for at, head in heads if at == layer]

        def silence(module, args, layer=layer, chosen=chosen):
            outputs = args[0].unflatten(-1, (12, 64)).clone()
            outputs[:, :, chosen] = average[layer][: tokens.shape[1], chosen]
            return (outputs.flatten(-2),)

        hooks.append(model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(silence))
    try:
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
    found = []
    for index in order:
        ids = core.tokens(rows[index][:6000])
        if len(ids) >= LENGTH:
            found.append(ids[:LENGTH])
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


def prompts(
    task: str, count: int, seed: int, wrong: bool = False, seen: bool = False
) -> list[tuple[str, int]]:
    """Five solved examples and a sixth word to solve.

    With `wrong` you get the same prompts, but the five answers have changed places. With `seen`,
    the sixth word is one of the five that are already solved.
    """
    chooser, turner = random.Random(f"{task} {seed}"), random.Random(f"turn {task} {seed}")
    made = []
    for _ in range(count):
        *shown, (word, answer) = chooser.sample(TASKS[task], SHOTS + 1)
        answers = [known for _, known in shown]
        if wrong:
            shift = turner.randrange(1, SHOTS)
            answers = answers[shift:] + answers[:shift]
        if seen:
            word, answer = turner.choice(shown)
        lines = [f"{known}: {reply}" for (known, _), reply in zip(shown, answers, strict=True)]
        made.append(("\n".join([*lines, f"{word}:"]), core.tokens(f" {answer}", start=False)[0]))
    return made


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
def text_losses(run: Callable[[Tensor], Tensor], rows: Tensor) -> Tensor:
    """The loss for every next word, as `[text, 511]`."""
    losses = []
    for tokens in rows.to(next(core.load()[1].parameters()).device):
        scores = run(tokens[None])[0, :-1]
        parts = zip(scores.split(128), tokens[1:].split(128), strict=True)
        found = [F.cross_entropy(some.float(), word, reduction="none") for some, word in parts]
        losses.append(torch.cat(found))
        del scores, parts  # they take a lot of memory
    return torch.stack(losses)


@torch.no_grad()
def few_shot(run: Callable[[Tensor], Tensor], asked: Sequence[tuple[str, int]]) -> float:
    """How often does the model name the right word first?"""
    hits = 0
    for tokens, last, answers in batches(asked, 10, next(core.load()[1].parameters()).device):
        scores = run(tokens)[torch.arange(len(tokens)), last]
        hits += int((scores.argmax(-1) == answers).sum())
    return hits / len(asked)


@torch.no_grad()
def copying(run: Callable[[Tensor], Tensor]) -> float:
    """In the second round of a random list, how often does the model know the next token?"""
    tokens = repeated(seed=1).to(next(core.load()[1].parameters()).device)
    hits = [run(some)[:, 51:-1].argmax(-1) == some[:, 52:] for some in tokens.split(4)]
    return torch.cat(hits).double().mean().item()


def abilities(run: Callable[[Tensor], Tensor], tasks: Sequence[str]) -> dict:
    """Can the model copy a list, and can it follow five examples?"""
    by_task = {task: few_shot(run, prompts(task, PROMPTS, seed=1)) for task in tasks}
    return {
        "copying": copying(run),
        "few-shot": sum(by_task.values()) / len(tasks),
        "tasks": by_task,
    }


def solved_above(run: Callable[[Tensor], Tensor], tasks: Sequence[str]) -> float:
    """The same prompts, but one of the five examples already solves the sixth word."""
    asked = [prompts(task, PROMPTS, seed=1, seen=True) for task in tasks]
    return sum(few_shot(run, some) for some in asked) / len(tasks)


@cache
def usual_losses(use: str) -> Tensor:
    """The losses of GPT-2 as it is."""
    return text_losses(lambda tokens: core.load()[1](tokens).logits, texts(use))


@cache
def saved_losses(name: str) -> Tensor:
    """The losses on the learner's 32 texts with "nothing" silenced, or the "induction" heads."""
    with np.load(core.HERE / "results" / "W54_losses.npz") as saved:
        return torch.from_numpy(saved[name]).float()


def drops(losses: Tensor, drop_along_text: Callable[[Tensor], float]) -> dict:
    """The loss drop over all texts and in every single one, and the loss in steps of 20 words."""
    return {
        "drop": drop_along_text(losses),
        "drops": [drop_along_text(text[None]) for text in losses],
        "loss": losses.mean().item(),
        "along": losses[:, :500].unflatten(1, (25, 20)).mean((0, 2)).tolist(),
    }


# Which heads? This part takes a GPU a few minutes, and its answer is saved.


@torch.no_grad()
def head_outputs(tokens: Tensor) -> list[Tensor]:
    """What every head writes, as `[text, position, head, 64]` per layer."""
    _, model = core.load()
    outputs = []

    def keep(module, args):
        outputs.append(args[0].unflatten(-1, (model.config.n_head, -1)))

    hooks = [b.attn.c_proj.register_forward_pre_hook(keep) for b in model.transformer.h]
    model.transformer(tokens)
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
    """One average for all positions."""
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
    model.set_attn_implementation("eager")
    scores = 0
    for some in tokens.split(8):
        patterns = model.transformer(some, output_attentions=True).attentions
        looks = [pattern.float().diagonal(-49, 2, 3)[:, :, 1:].mean((0, 2)) for pattern in patterns]
        scores = scores + torch.stack(looks) / 4
    model.set_attn_implementation(before)
    return scores.cpu()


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
    return lambda tokens: without_heads(core.load()[1], tokens, heads, average)


def silent_too(heads: Sequence[Head]) -> Callable[[Tensor], Tensor]:
    """A second way: a silenced head writes what it wrote at this position in one other text."""
    _, model = core.load()
    device, many, few = next(model.parameters()).device, texts("more"), texts("average")
    place = {tuple(row): i for i, row in enumerate(many.tolist())}

    def run(tokens: Tensor) -> Tensor:
        scores = []
        for i, row in enumerate(tokens):
            own = place.get(tuple(row.tolist()))
            other = few[i % len(few), : len(row)] if own is None else many[(own + 1) % len(many)]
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
    listed = {*ranked(induction)[:20], *ranked(task)[:20]}
    others = [head for head in ranked(induction) if head not in listed]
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
) -> dict:
    """What's left of all three abilities, on the tasks and texts we report?

    Give the heads an average to write, or say in `run` what happens to them instead.
    """
    run, testing = run or silent(heads, average), saved_heads()["testing"]
    found = abilities(run, testing)
    found |= drops(text_losses(run, texts("more")), drop_along_text)
    found["already solved"] = solved_above(run, testing)
    if average is not None:
        found["cost"] = cost(heads, average) if costs is None else costs
    print({key: found[key] for key in found if key not in ("drops", "along")}, flush=True)
    return {"heads": [list(head) for head in heads], **found}


def compare(chosen: dict) -> dict:
    """Everything the figure and the tables need, with 512 more texts for the loss drop."""
    average = average_outputs()
    ways = {"usual at this place": average, "same everywhere": flat(average)}
    ways["zeros"] = 0 * average
    found = {"nothing": measure([], average, 0.0)}
    for name in SILENCED:
        found[name] = measure(chosen[name][:REMOVED], average)
        found[f"{name}, unshared"] = measure(without_shared(chosen, name), average)
    for name in SILENCED:
        found[f"{name}, zeros"] = measure(chosen[name][:REMOVED], ways["zeros"])
    found["one head"] = {name: measure([ONE_HEAD], way) for name, way in ways.items()}
    found["one more"] = measure([ONE_MORE], average)
    found["one more, own word only"] = measure([ONE_MORE], run=only_its_own_word)
    found["one by one"] = one_by_one(chosen, average)
    for name in ("others", "others, unshared"):
        found[name] = [measure(heads, average, costs) for costs, heads in chosen[name]]
    second = {name: chosen[name][:REMOVED] for name in SILENCED} | {"one more": [ONE_MORE]}
    found["another text"] = {
        name: measure(heads, run=silent_too(heads)) for name, heads in second.items()
    }
    sets = [heads for _, heads in chosen["others"]]
    found["another text"]["others"] = [measure(heads, run=silent_too(heads)) for heads in sets]
    found["another text"]["4.11 back"] = {
        str(number): copying(silent_too([head for head in heads if head != PREVIOUS]))
        for number, heads in enumerate([tuple(head) for head in some] for some in sets)
        if PREVIOUS in heads
    }
    many = average_outputs("cost")  # over 256 texts instead of 16
    top = min(found["others"], key=lambda row: row["drop"])["heads"]
    again = {name: found[name]["heads"] for name in (*SILENCED, "induction, unshared")}
    found["256 texts"] = {
        name: measure(heads, run=silent(heads, many))
        for name, heads in (again | {"top": top}).items()
    }
    return found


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
    for name in SILENCED:
        chosen[name] = [tuple(head) for head in chosen[name]]
    return chosen


# The experiments


def look() -> str:
    """Two things that GPT-2 can only know from its input."""
    tokenizer, model = core.load()
    tokens = repeated(seed=1)[:1]
    guesses = model(tokens).logits.argmax(-1)
    lines = [
        "50 random tokens, then the same 50 again. Early in the second round:",
        f"  the list:      {tokenizer.decode(tokens[0, 60:70])}",
        f"  GPT-2 guessed: {tokenizer.decode(guesses[0, 59:69])}",
    ]
    for task in ("plural", "next"):
        prompt, _ = prompts(task, 1, seed=6)[0]
        guess = model(torch.tensor([core.tokens(prompt)])).logits[0, -1].argmax()
        lines += ["", "Five examples and a sixth word:"]
        lines += [f"  {line}" for line in prompt.split("\n")]
        lines[-1] += f"{tokenizer.decode(guess)}   <- GPT-2's guess"
    return "\n".join(lines)


def experiment(without_heads: Callable[..., Tensor] = without_heads) -> dict:
    """Silence five heads of either kind. Can GPT-2 still copy, and still follow examples?"""
    chosen, average = saved_heads(), average_outputs(length=SHORT)
    plain = core.saved("W54_compare")["nothing"]
    found = {"nothing": {key: plain[key] for key in ("heads", "copying", "few-shot", "tasks")}}
    for name in SILENCED:
        run = silent(chosen[name][:REMOVED], average, without_heads)
        found[name] = {"heads": chosen[name][:REMOVED], **abilities(run, chosen["testing"])}
    return found


def loss_drop(
    drop_along_text: Callable[[Tensor], float] = drop_along_text,
    my_heads: Sequence[Head] | None = None,
    without_heads: Callable[..., Tensor] = without_heads,
) -> dict:
    """How much of the loss drop is left on 32 texts without your five heads?"""
    mine = without_shared(saved_heads()) if my_heads is None else list(my_heads)
    losses = {name: saved_losses(name) for name in ("nothing", "induction")}
    losses["yours"] = text_losses(silent(mine, average_outputs(), without_heads), texts("test"))
    heads = {"nothing": [], "induction": saved_heads()["induction"][:REMOVED], "yours": mine}
    return {name: {"heads": heads[name], **drops(losses[name], drop_along_text)} for name in losses}


def look_it_up(without_heads: Callable[..., Tensor] = without_heads) -> str:
    """Ask for a word that one of the five examples already solves."""
    chosen, average = saved_heads(), average_outputs(length=SHORT)
    more = core.saved("W54_compare")
    lines = [f"{prompts('plural', 1, seed=1, seen=True)[0][0]} ...", ""]
    lines.append(f"{'Right, in %':<34}{'word solved above':>18}{'new word':>10}")
    for name, heads in {"nothing": [], **{k: chosen[k][:REMOVED] for k in SILENCED}}.items():
        above = solved_above(silent(heads, average, without_heads), chosen["testing"])
        title, new = SILENCED.get(name, "nothing silenced"), more[name]["few-shot"]
        lines.append(f"{title:<34}{100 * above:>18.0f}{100 * new:>10.0f}")
    others = more["others"]
    cells = [spread([100 * one[key] for one in others]) for key in ("already solved", "few-shot")]
    lines.append(f"{f'{SETS} sets of other heads':<34}{cells[0]:>18}{cells[1]:>10}")
    return "\n".join(lines)


def lost(rows: dict, name: str) -> tuple[float, list[float]]:
    """How much of the loss drop is gone, on the same texts? With a 95% interval over texts."""
    gone = torch.tensor(rows["nothing"]["drops"]) - torch.tensor(rows[name]["drops"])
    return gone.mean().item(), core.interval(gone)


# What we print and draw


def spread(values: Sequence[float], digits: int = 0) -> str:
    low, high = (f"{value:.{digits}f}" for value in (min(values), max(values)))
    return low if low == high else f"{low} to {high}"


def summary(result: dict) -> str:
    more, chosen = core.saved("W54_compare"), saved_heads()
    lines = [f"{'Right, in %':<30}{'random list':>12}{'examples':>10}   "]
    lines[0] += "".join(f"{COLUMNS[task]:>10}" for task in chosen["testing"])

    def row(title: str, some: Sequence[dict]) -> None:
        parts = [[one["copying"] for one in some], [one["few-shot"] for one in some]]
        parts += [[one["tasks"][task] for one in some] for task in chosen["testing"]]
        cells = [spread([100 * share for share in part]) for part in parts]
        lines.append(f"{title:<30}{cells[0]:>12}{cells[1]:>10}   ")
        lines[-1] += "".join(f"{cell:>10}" for cell in cells[2:])

    row("nothing silenced (saved)", [result["nothing"]])
    for name, label in SILENCED.items():
        row(label, [result[name]])
    row(f"{SETS} sets of other heads (saved)", more["others"])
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
        f"function-vector heads, and by {costs[2]} without the others.",
    ]
    return "\n".join(lines)


def drop_summary(result: dict) -> str:
    """Your 32 texts beside 512 more."""
    more = core.saved("W54_compare")
    name = lambda heads: " ".join(f"{at}.{head}" for at, head in heads)
    lines = []

    def title(text: str) -> None:
        lines.append(f"{text:<43}{'drop':>5}{'gone':>20}{'loss rises by':>16}")

    def row(label: str, rows: dict, key: str) -> None:
        cells = f"{label:<43}{rows[key]['drop']:>5.2f}"
        if key != "nothing":
            gone, (low, high) = lost(rows, key)
            cells += f"{f'{gone:.2f} [{low:.2f}, {high:.2f}]':>20}"
            cells += f"{rows[key]['loss'] - rows['nothing']['loss']:>16.2f}"
        lines.append(cells)

    def others(rows: dict, key: str) -> None:
        """Of these sets, only the one that takes the most."""
        top = min(rows[key], key=lambda one: one["drop"])
        row(
            f"  the most that one of {len(rows[key])} other sets takes", {**rows, "top": top}, "top"
        )

    title(f"Your {len(result['nothing']['drops'])} texts")
    row("nothing silenced (saved)", result, "nothing")
    row(f"{SILENCED['induction']} (saved)", result, "induction")
    mine = result["yours"]["heads"]
    row(f"yours: {name(mine) if len(mine) < 8 else f'{len(mine)} heads'}", result, "yours")
    lines.append("")
    title("The same on 512 other texts (saved)")
    row("nothing silenced", more, "nothing")
    row(SILENCED["induction"], more, "induction")
    others(more, "others")
    row(f"ours: {name(more['induction, unshared']['heads'])}", more, "induction, unshared")
    others(more, "others, unshared")
    row(SILENCED["task"], more, "task")
    lines.append("")
    title("The second way: outputs from another text")
    second = {"nothing": more["nothing"], **more["another text"]}
    row(SILENCED["induction"], second, "induction")
    others(second, "others")
    row(SILENCED["task"], second, "task")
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
    for axis, (ability, title) in zip(axes, panels, strict=True):
        for name, color, label in kinds:
            path = [100 * value for value in more["one by one"][name][ability]]
            axis.plot(range(len(path)), path, "o-", color=color, linewidth=2.2, markersize=4,
                      label=f"without the best {label}")  # fmt: skip
            axis.scatter(REMOVED, 100 * result[name][ability], s=95, color=color, zorder=4)
        axis.scatter(0, 100 * result["nothing"][ability], s=95, color=core.INK, zorder=4)
        others = [100 * one[ability] for one in more["others"]]
        axis.scatter([REMOVED] * len(others), others, s=34, facecolors="white",
                     edgecolors=core.MUTED, linewidth=1.2, zorder=3)  # fmt: skip
        axis.set_title(title, loc="left", fontsize=11, color=core.INK)
        axis.set_xlabel("Heads silenced, best first", color=core.MUTED)
        core.style(axis, grid="y")
    axes[1].scatter([], [], s=34, facecolors="white", edgecolors=core.MUTED, linewidth=1.2,
                    label="without other heads that cost\nas much as the five")  # fmt: skip
    axes[1].scatter([], [], s=95, color=core.MUTED, label="your runs")
    axes[0].set_ylim(-4, 104)
    axes[0].set_ylabel("Right (%)", color=core.MUTED)
    figure.legend(*axes[1].get_legend_handles_labels(), frameon=False, loc="outside lower center",
                  ncols=2, labelcolor=core.INK)  # fmt: skip
    return core.titled(figure, "Two ways to learn from the prompt, and two kinds of heads")


# Check your functions


def check_heads(without_heads: Callable[..., Tensor]) -> None:
    core.clear_hooks()  # an earlier attempt may have crashed
    _, model = core.load()
    tokens = torch.tensor([core.tokens("The cat sat on the mat and the dog"),
                           core.tokens("One two three four five six seven eight nine")])  # fmt: skip
    average = torch.randn(12, 30, 12, 64, generator=torch.Generator().manual_seed(0))
    given, heads = average.clone(), [(3, 7), (7, 1), (7, 4), (9, 0)]
    plain = model(tokens).logits
    answer = without_heads(model, tokens, heads, average)
    assert answer.shape == plain.shape, "Return the scores at every position."
    after = model(tokens).logits
    assert not core.clear_hooks() and torch.allclose(after, plain, atol=1e-3), (
        "GPT-2 is still changed after your run. Remove your hooks."
    )
    assert_close(average, given, msg="Your function changed `average`.")

    def wanted(heads: Sequence[Head], average: Tensor, places: Sequence[int]) -> Tensor:
        donor = [layer[: tokens.shape[1]].expand(len(tokens), -1, -1, -1) for layer in average]
        return w52.by_hand(tokens, donor, [(at, h, place) for at, h in heads for place in places])

    everywhere, last = range(tokens.shape[1]), answer[:, -1]
    alike = lambda other: torch.allclose(last, other, atol=1e-2)
    assert not alike(plain[:, -1]), "Nothing changed. Does your hook return the new outputs?"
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
    for some in (heads[:1], heads[-1:], [heads[0], heads[1], heads[3]], [heads[0], *heads[2:]]):
        assert not alike(wanted(some, average, everywhere)), (
            "Some heads on the list still speak. Silence all of them in the same run."
        )
    rule = "At position p, every head on the list writes `average[layer, p, head]`."
    assert_close(last, wanted(heads, average, everywhere), atol=5e-3, rtol=1e-3,
                 msg=f"{rule} Nothing else changes.")  # fmt: skip
    print("without_heads passes all checks.")


def check_drop(drop_along_text: Callable[[Tensor], float]) -> None:
    losses = torch.rand(3, LENGTH - 1, generator=torch.Generator().manual_seed(0)).cumsum(1).flip(1)
    early, late = losses[:, 40:60].mean().item(), losses[:, 480:].mean().item()
    answer = drop_along_text(losses)
    assert isinstance(answer, float), "Return one number. `.item()` turns a tensor into one."
    assert abs(answer - (late - early)) > 1e-3, "A model that gets better has a positive drop."
    assert abs(answer - (early - late)) < 1e-3, (
        "Take the average loss at positions 40 to 59, minus the average from 480 to the end."
    )
    print("drop_along_text passes all checks.")


BROKEN = """
def same_everywhere(model, tokens, heads, average):
    one = average[:, 1:].mean(1, keepdim=True)  # over all positions
    return without_heads(model, tokens, heads, one.expand_as(average))
"""
BROKEN_RUN = """
print(w54.drop_summary(w54.loss_drop(drop_along_text, [(0, 5)], same_everywhere)))
"""
DROP = """
w54.check_drop(drop_along_text)

my_heads = [(5, 5), (6, 9), (7, 10), (5, 1), (7, 2)]  # replace the heads that are on both lists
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--look", action="store_true")
    parser.add_argument("--loss-drop", action="store_true")
    # These two take a GPU about 20 minutes each, and overwrite our saved answers.
    parser.add_argument("--choose", action="store_true", help="search for the heads")
    parser.add_argument("--compare", action="store_true", help="silence every set, 512 more texts")
    options, rest = parser.parse_known_args()

    def save_losses() -> None:
        run = silent(saved_heads()["induction"][:REMOVED], average_outputs())
        found = {"nothing": usual_losses("test"), "induction": text_losses(run, texts("test"))}
        kept = {name: losses.half().cpu().numpy() for name, losses in found.items()}
        np.savez_compressed(core.HERE / "results" / "W54_losses.npz", **kept)

    def save(name: str, made: dict) -> None:
        text = json.dumps(core.readable(made)) + "\n"
        (core.HERE / "results" / f"{name}.json").write_text(text, encoding="utf-8")

    if options.look:
        print(look())
    elif options.loss_drop:
        made = loss_drop()
        print(drop_summary(made))
        if "--save" in rest:  # with the broken version beside it
            exec(BROKEN, namespace := {"without_heads": without_heads})  # noqa: S102
            wrong = loss_drop(drop_along_text, [ONE_HEAD], namespace["same_everywhere"])
            save("W54_drop", made | {"broken": wrong})
    elif options.choose or options.compare:
        core.load()[1].to("cuda")
        if options.choose:
            save("W54_heads", choose())
        if options.compare:
            save_losses()
            save("W54_compare", compare(saved_heads()))
    else:
        core.command("W54", experiment, summary, draw, rest)
