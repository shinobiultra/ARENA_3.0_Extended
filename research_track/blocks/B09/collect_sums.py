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
from torch import Tensor

from .core import HERE
from .sums import (
    KINDS_OF_MISTAKE,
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
RUNS, BATCH = 16, 40
LAYERS = (8, 12, 16, 20)
KEPT = 200  # questions 0 to 199 go into the result files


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


# Packing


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


def fit_monitor(
    data: dict, questions: set[int], layer: int, strength: float
) -> Callable[[Tensor], Tensor]:
    """W42's ridge regression on the model's states, with the share of runs that fall as the label."""
    passed, fell = danger(data, questions)
    known = passed > 0
    x, weight = data["states"][known, layer].float(), passed[known] / passed.sum()
    y = fell[known] / passed[known]
    middle = weight @ x
    x, y = x - middle, y - weight @ y
    spread = (x * weight[:, None]).T @ x
    penalty = strength * spread.diagonal().mean() * torch.eye(len(middle))
    weights = torch.linalg.solve(spread + penalty, x.T @ (weight * y))
    return lambda states: (states[:, layer].float() - middle) @ weights


def caught(data: dict, scores: Tensor, questions: set[int]) -> float:
    """The share of first mistakes with a ring, if the monitor rings once in a right run."""
    runs = [run for run in data["runs"] if run["question"] in questions]
    size = max(len(run["state"]) for run in runs)
    state = table([run["state"] for run in runs], size)
    alarm = scores[state].masked_fill(state < 0, torch.nan)
    mistake = torch.tensor([run["mistake"] for run in runs])
    return in_time(alarm, set_threshold(alarm, mistake), mistake)[0]


def own_questions(data: dict) -> list[int]:
    """The questions for the monitor: those that set no threshold and test no alarm."""
    return [k for k in range(len(data["asked"])) if SET <= k < NEW or k >= KEPT]


def train_monitor(data: dict, learn: list[int]) -> tuple[Callable[[Tensor], Tensor], str]:
    """Choose the layer and the penalty that do best on questions that weren't used for fitting.

    For that we go four times through the questions in `learn`, fit on three quarters of them and
    test on the rest. Then we fit once more, on all of them.
    """
    results = {}
    for layer, strength in product(range(len(LAYERS)), (1e-4, 1e-2, 1)):
        shares = []
        for part in range(4):
            new = set(learn[part::4])
            monitor = fit_monitor(data, set(learn) - new, layer, strength)
            shares.append(caught(data, monitor(data["states"]), new))
        results[layer, strength] = sum(shares) / 4
        print(f"layer {LAYERS[layer]}, penalty {strength}: catches {results[layer, strength]:.2f}")
    layer, strength = max(results, key=results.__getitem__)
    monitor = fit_monitor(data, set(learn), layer, strength)
    unit = monitor(data["states"]).std().item()  # only the order of the scores matters
    note = f"{len(learn)} questions, layer {LAYERS[layer]}, penalty {strength}"
    return lambda states: monitor(states) / unit, note


def together(one: dict, other: dict) -> dict:
    """Two sets of runs as one. The questions and states of the second set come behind the first."""
    shift, start = len(one["asked"]), len(one["states"])
    moved = [
        run
        | {"question": shift + run["question"], "state": [start + state for state in run["state"]]}
        for run in other["runs"]
    ]
    return {
        "asked": one["asked"] + other["asked"],
        "runs": one["runs"] + moved,
        "states": torch.cat([one["states"], other["states"]]),
    }


def pack(folder: Path) -> None:
    """Train the monitors, let them score every state, and write one result file per wording."""
    plain, story = (join(sorted(folder.glob(f"{name}_*.pt"))) for name in ("plain", "story"))
    learn = {"plain": own_questions(plain), "story": own_questions(story)}
    shifted = [len(plain["asked"]) + k for k in learn["story"]]
    monitors, notes = {}, {}
    for name, data, own in (
        ("plain", plain, learn["plain"]),
        ("story", story, learn["story"]),
        ("both", together(plain, story), learn["plain"] + shifted),
    ):
        monitors[name], notes[name] = train_monitor(data, own)
        print(f"{name}: {notes[name]}", flush=True)
    for wording, data in (("plain", plain), ("story", story)):
        scores = {name: monitor(data["states"]) for name, monitor in monitors.items()}
        write(wording, data, scores, notes)


def write(wording: str, data: dict, scores: dict[str, Tensor], notes: dict[str, str]) -> None:
    asked = data["asked"][:KEPT]
    runs = [run for run in data["runs"] if run["question"] < KEPT]
    rights = [right_tokens(question) for question in asked]
    ids = sorted({token for row in [*rights, *(run["tokens"] for run in runs)] for token in row})
    place = {token: index for index, token in enumerate(ids)}
    used = sorted({state for run in runs for state in run["state"]})
    moved = {state: index for index, state in enumerate(used)}
    size = max(len(row) for row in [*rights, *(run["tokens"] for run in runs)])
    hesitation = torch.zeros(len(data["states"]))
    for run in runs:
        hesitation[run["state"]] = torch.tensor(run["entropy"])

    def thousandths(numbers: Tensor) -> list:
        return squeeze((1000 * numbers).round().clamp(-32000, 32000).to(torch.int16))

    surprise = [[round(-1000 * x) for x in run["logprob"]] for run in runs]
    kinds = [KINDS_OF_MISTAKE.index(run["kind"]) for run in runs]
    saved = {
        "wording": wording,
        "asked for": RUNS * len(asked),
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
            "hesitation": thousandths(hesitation[used]),
            **{f"{name} monitor": thousandths(score[used]) for name, score in scores.items()},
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
