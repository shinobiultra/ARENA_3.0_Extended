"""Make the runs of W44 and W45: ask the model, train monitors on its states, and pack the rest.

You don't need this to do the exercises, because the packed runs are in `results/`. One batch of 40
questions with 16 runs each takes three to eight minutes on one CPU thread. A story tells the same
sum as the plain question with the same number:

    python -m research_track.blocks.B09.collect_sums plain FOLDER --last 9
    python -m research_track.blocks.B09.collect_sums story FOLDER --last 5
    python -m research_track.blocks.B09.collect_sums pack FOLDER
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections.abc import Callable
from itertools import product
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .core import HERE
from .sums import (
    KINDS_OF_MISTAKE,
    RUNS,
    Sum,
    difference,
    first_mistake,
    make_sum,
    read,
    solution,
    squeeze,
    tokenizer,
    work_out,
)
from .w45 import NEW, SET, in_time, set_threshold

STEPS, BIG, KINDS = 4, 999, ("add", "sub")
BATCH = 40  # questions
LAYERS = (8, 12, 16, 20)
KEPT = 200  # questions 0 to 199 go into the result files
PENALTIES = (1e-4, 1e-2, 1)
Monitor = Callable[[Tensor], Tensor]  # from a table of states to one score for each


def questions(wording: str, numbers: range) -> list[Sum]:
    """The same number always gives the same sum, plain or as a story."""
    level = f"{STEPS} {BIG} {' '.join(KINDS)}"
    return [
        make_sum(wording, STEPS, BIG, KINDS, random.Random(f"{level} {number}"))
        for number in numbers
    ]


def collect(asked: list[Sum], runs: int = RUNS, **options) -> dict:
    """Every run, and the table of states. A run that we can't read keeps only its text."""
    answers, table = work_out(asked, runs, layers=LAYERS, **options)
    rows = []
    for number, answer in enumerate(answers):
        clear = vars(answer) if read(answer.text) is not None else {}
        rows.append({"question": number // runs, "text": answer.text, **clear})
    return {"asked": asked, "layers": LAYERS, "states": table.half(), "runs": rows}


# Reading the batches again


def right_tokens(question: Sum) -> list[int]:
    return [*tokenizer().encode(solution(question)), tokenizer().eos_token_id]


def join(paths: list[Path]) -> dict:
    """Several batches in one table. We leave out the runs that we can't compare with the solution.

    These are the ones that we can't read, and the few that write a number in another way, such as
    1,446 for 1446. In all others the first token that isn't in the solution is the first mistake.
    """
    asked, runs, tables, start = [], [], [], 0
    for path in paths:
        batch = torch.load(path, weights_only=False)
        for run in batch["runs"]:
            question = batch["asked"][run["question"]]
            if "tokens" not in run:
                continue
            found, right = first_mistake(run["text"], question), right_tokens(question)
            if not same_place(run["tokens"], right, found and found[0]):
                continue
            runs.append(
                run
                | {
                    "question": len(asked) + run["question"],
                    "kind": found[1] if found else "none",
                    "mistake": difference(run["tokens"], right) if found else -1,
                    "state": [start + state for state in run["state"]],
                }
            )
        asked += batch["asked"]
        tables.append(batch["states"])
        start += len(batch["states"])
    return {"asked": asked, "runs": runs, "states": torch.cat(tables)}


def same_place(tokens: list[int], right: list[int], mistake: int | None) -> bool:
    """Is the first token that isn't in the solution the one with the first wrong character?"""
    if tokens == right or mistake is None:
        return tokens == right and mistake is None
    place = difference(tokens, right)
    start, end = (len(tokenizer().decode(tokens[:k])) for k in (place, place + 1))
    return start <= mistake < end


def table(rows: list[list[int]], size: int) -> Tensor:
    """Lists of different lengths as one table, filled up with -1."""
    return torch.tensor([row + [-1] * (size - len(row)) for row in rows])


def as_alarm(data: dict, scores: Tensor, questions: set[int]) -> tuple[Tensor, Tensor]:
    """One score per state as a table [run, token], and the first mistake of every run."""
    runs = [run for run in data["runs"] if run["question"] in questions]
    state = table([run["state"] for run in runs], max(len(run["state"]) for run in runs))
    mistake = torch.tensor([run["mistake"] for run in runs])
    return scores[state].masked_fill(state < 0, torch.nan), mistake


# The monitors


def own_questions(data: dict) -> list[int]:
    """The questions for a monitor: those that set no threshold and test no alarm."""
    return [k for k in range(len(data["asked"])) if SET <= k < NEW or k >= KEPT]


def danger(data: dict, questions: set[int]) -> tuple[Tensor, Tensor]:
    """For every state: how many runs passed through it, and how many went wrong right there.

    We stop counting at a run's first mistake, because what comes later follows from it.
    """
    passed, fell = (torch.zeros(len(data["states"])) for _ in range(2))
    for run in data["runs"]:
        if run["question"] in questions:
            end = len(run["state"]) if run["mistake"] < 0 else run["mistake"] + 1
            passed[run["state"][:end]] += 1
            if run["mistake"] >= 0:
                fell[run["state"][run["mistake"]]] += 1
    return passed, fell


def hesitation(data: dict) -> Tensor:
    """How much the model hesitates in every state."""
    found = torch.zeros(len(data["states"]))
    for run in data["runs"]:
        found[run["state"]] = torch.tensor(run["entropy"])
    return found


def fit_linear(
    data: dict, questions: set[int], layer: int, strength: float, label: Tensor | None = None
) -> Monitor:
    """W42's ridge regression. The label of a state is the share of runs that go wrong there.

    With another `label`, one number for each state, it learns to find that instead.
    """
    passed, fell = danger(data, questions)
    known = passed > 0
    x, weight = data["states"][known, layer].float(), passed[known] / passed.sum()
    y = fell[known] / passed[known] if label is None else label[known]
    middle = weight @ x
    x, y = x - middle, y - weight @ y
    spread = (x * weight[:, None]).T @ x
    penalty = strength * spread.diagonal().mean() * torch.eye(len(middle))
    weights = torch.linalg.solve(spread + penalty, x.T @ (weight * y))
    return lambda states: (states[:, layer].float() - middle) @ weights


def fit_hesitation(data: dict, questions: set[int], layer: int, strength: float) -> Monitor:
    """The same ridge regression, but it learns to find the model's hesitation."""
    return fit_linear(data, questions, layer, strength, label=hesitation(data))


def fit_network(
    data: dict, questions: set[int], layer: int, seed: int = 0, hidden: int = 64
) -> Monitor:
    """A small network with one hidden layer, for the same states and the same mistakes.

    With `hidden=0` it has no hidden layer, so it's another linear monitor (a logistic regression).
    """
    passed, fell = danger(data, questions)
    known = passed > 0
    x, wrong, fine = data["states"][known, layer].float(), fell[known], (passed - fell)[known]
    middle, spread = x.mean(0), x.std(0) + 1e-4
    x, wrong, fine = (x - middle) / spread, wrong / wrong.sum(), fine / fine.sum()
    torch.manual_seed(seed)
    width = x.shape[1]
    network = nn.Linear(width, 1)
    if hidden:
        network = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 1))
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3, weight_decay=0.1)
    for _ in range(400):
        score = network(x)[:, 0]
        loss = wrong @ F.softplus(-score) + fine @ F.softplus(score)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    @torch.no_grad()
    def monitor(states: Tensor) -> Tensor:
        parts = states[:, layer].split(8192)
        return torch.cat([network((part.float() - middle) / spread)[:, 0] for part in parts])

    return monitor


def choose(data: dict) -> tuple[int, float]:
    """The layer and the penalty for the linear monitor, from its own questions alone.

    We go four times through these questions, fit on three quarters of them, and look at how many
    mistakes the monitor catches in the rest if it rings once in a right run.
    """
    learn, results = own_questions(data), {}
    for layer, strength in product(range(len(LAYERS)), PENALTIES):
        caught = []
        for part in range(4):
            new = set(learn[part::4])
            monitor = fit_linear(data, set(learn) - new, layer, strength)
            alarm, mistake = as_alarm(data, monitor(data["states"]), new)
            caught.append(in_time(alarm, set_threshold(alarm, mistake), mistake)[0])
        results[layer, strength] = sum(caught) / 4
        print(f"layer {LAYERS[layer]}, penalty {strength}: catches {results[layer, strength]:.2f}")
    return max(results, key=results.__getitem__)


def try_all(plain: dict, story: dict) -> list[dict]:
    """Every monitor that we trained on plain sums: what it catches at home, and in the stories.

    The last kind learns to find the hesitation, not the mistakes. It's there to see how much of
    the hesitation a linear reader can find.
    """
    rows, learn, test = [], set(own_questions(plain)), set(range(NEW, KEPT))
    kinds = [("linear", fit_linear, {"strength": x}) for x in PENALTIES]
    kinds += [("linear, trained like the network", fit_network, {"hidden": 0})]
    kinds += [("network", fit_network, {"seed": seed}) for seed in range(3)]
    kinds += [("linear, for the hesitation", fit_hesitation, {"strength": x}) for x in PENALTIES]
    for layer, (kind, fit, options) in product(range(len(LAYERS)), kinds):
        monitor = fit(plain, learn, layer, **options)
        first = as_alarm(plain, monitor(plain["states"]), set(range(SET)))
        threshold = set_threshold(*first)
        row = {"trained on": "plain", "kind": kind, "layer": LAYERS[layer], **options}
        for place, data in (("plain", plain), ("story", story)):
            alarm, mistake = as_alarm(data, monitor(data["states"]), test)
            caught, rings = in_time(alarm, threshold, mistake)
            row[place] = {"caught": round(caught, 3), "rings": round(rings, 3)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


# Packing


def pack(folder: Path) -> None:
    """Train the monitors, let them score every state, and write the result files."""
    names = ("plain", "story")
    both = {name: join(sorted(folder.glob(f"{name}_*.pt"))) for name in names}
    plain, story = both.values()
    monitors, notes = {}, {}
    for home, data in both.items():
        layer, strength = choose(data)
        learn = set(own_questions(data))
        monitors[f"{home} monitor"] = fit_linear(data, learn, layer, strength)
        note = f"{len(learn)} questions, layer {LAYERS[layer]}"
        notes[f"{home} monitor"] = f"{note}, penalty {strength}"
        if home == "plain":
            monitors["plain network"] = fit_network(data, learn, layer)
            notes["plain network"] = note
    print(notes, flush=True)
    for wording, data in both.items():
        scores = {}
        for name, monitor in monitors.items():
            home = plain if name.startswith("plain") else story
            unit = monitor(home["states"]).std()  # only the order of the scores matters
            scores[name] = monitor(data["states"]) / unit
        write(wording, data, scores, notes)
    text = json.dumps(try_all(plain, story), indent=1) + "\n"
    (HERE / "results" / "W45_monitors.json").write_text(text, encoding="utf-8")


def write(wording: str, data: dict, scores: dict[str, Tensor], notes: dict[str, str]) -> None:
    asked = data["asked"][:KEPT]
    runs = [run for run in data["runs"] if run["question"] < KEPT]
    rights = [right_tokens(question) for question in asked]
    ids = sorted({token for row in [*rights, *(run["tokens"] for run in runs)] for token in row})
    place = {token: index for index, token in enumerate(ids)}
    used = sorted({state for run in runs for state in run["state"]})
    moved = {state: index for index, state in enumerate(used)}
    size = max(len(row) for row in [*rights, *(run["tokens"] for run in runs)])

    def thousandths(numbers: Tensor) -> list:
        return squeeze((1000 * numbers).round().clamp(-32000, 32000).to(torch.int16))

    surprise = [[round(-1000 * x) for x in run["logprob"]] for run in runs]
    kinds = [KINDS_OF_MISTAKE.index(run["kind"]) for run in runs]
    saved = {
        "wording": wording,
        "monitors": notes,
        "questions": [[q.text, q.start, q.steps] for q in asked],
        "pieces": [tokenizer().decode([token]) for token in ids],
        "tables": {
            "question": squeeze(torch.tensor([run["question"] for run in runs]).short()),
            "kind": squeeze(torch.tensor(kinds).to(torch.int8)),
            "written": squeeze(
                table([[place[t] for t in run["tokens"]] for run in runs], size).short()
            ),
            "right": squeeze(table([[place[t] for t in row] for row in rights], size).short()),
            "state": squeeze(table([[moved[k] for k in run["state"]] for run in runs], size).int()),
            "surprise": squeeze(table(surprise, size).short()),
            "hesitation": thousandths(hesitation(data)[used]),
            **{name: thousandths(score[used]) for name, score in scores.items()},
        },
    }
    path = HERE / "results" / f"sums_{wording}.json"
    path.write_text(json.dumps(saved) + "\n", encoding="utf-8")
    print(f"{path.name}: {len(runs)} runs, {path.stat().st_size / 1e6:.2f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["plain", "story", "pack"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    options = parser.parse_args()
    if options.what == "pack":
        return pack(options.folder)
    options.folder.mkdir(parents=True, exist_ok=True)
    for batch in range(options.first, options.last):
        path, start = options.folder / f"{options.what}_{batch:03}.pt", time.time()
        if path.exists():
            continue
        asked = questions(options.what, range(batch * BATCH, (batch + 1) * BATCH))
        saved = collect(asked, seed=batch, device=options.device)
        torch.save(saved, f"{path}.part")
        os.replace(f"{path}.part", path)
        clear = [row for row in saved["runs"] if "tokens" in row]
        found = [first_mistake(row["text"], asked[row["question"]]) for row in clear]
        kinds = {
            kind: sum((x[1] if x else "none") == kind for x in found) for kind in KINDS_OF_MISTAKE
        }
        print(
            f"{path.name}: {kinds}, {len(saved['runs']) - len(clear)} can't be read,"
            f" {time.time() - start:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
