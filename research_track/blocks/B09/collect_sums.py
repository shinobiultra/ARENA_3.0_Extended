"""Make the runs of W44 and W45: ask the model, check every line, and keep its states.

You don't need this to do the exercises, because the reduced runs are in `results/`. One batch of 8
questions with 8 runs each takes about two minutes on one CPU thread:

    python -m research_track.blocks.B09.collect_sums plain FOLDER --first 0 --last 8
"""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path

import torch

from .sums import Sum, equations, make_sum, result_places, work_out

STEPS, BIG, RUNS, BATCH = 5, 999, 8, 8
LAYERS = (8, 12, 16, 20)


def questions(wording: str, numbers: range, steps: int = STEPS, big: int = BIG) -> list[Sum]:
    """The same number always gives the same sum, plain or as a story."""
    return [make_sum(wording, steps, big, random.Random(f"{steps} {big} {k}")) for k in numbers]


def collect(asked: list[Sum], runs: int = RUNS, **options) -> dict:
    """Every run that writes one equation per line: its results, and the states around them."""
    answers = work_out(asked, runs, layers=LAYERS, **options)
    rows = {"question": [], "text": [], "written": [], "surprise": [], "entropy": [], "states": []}
    lost = []
    for number, answer in enumerate(answers):
        count = len(asked[number // runs].steps)
        found = equations(answer.text, count)
        if found is None:
            lost.append((number // runs, answer.text))
            continue
        places = result_places(answer, count)
        rows["question"].append(number // runs)
        rows["text"].append(answer.text)
        rows["written"].append([result for _, result in found])
        rows["surprise"].append([-answer.logprob[a : b + 1].sum().item() for a, b in places])
        rows["entropy"].append([answer.entropy[a].item() for a, _ in places])
        around = [answer.states[[first, last + 1]] for first, last in places]
        rows["states"].append(torch.stack(around).half())
    rows["states"] = torch.stack(rows["states"]) if rows["states"] else torch.zeros(0)
    return {"asked": asked, "layers": LAYERS, "runs": runs, "lost": lost, **rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wording", choices=["plain", "story"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=40)
    parser.add_argument("--device", default="cpu")
    options = parser.parse_args()
    options.folder.mkdir(parents=True, exist_ok=True)
    for batch in range(options.first, options.last):
        path, start = options.folder / f"{options.wording}_{batch:03}.pt", time.time()
        if path.exists():
            continue
        asked = questions(options.wording, range(batch * BATCH, (batch + 1) * BATCH))
        saved = collect(asked, seed=batch, device=options.device)
        torch.save(saved, f"{path}.part")
        os.replace(f"{path}.part", path)
        right = [w == asked[q].right for q, w in zip(saved["question"], saved["written"])]
        print(
            f"{path.name}: {sum(right)} of {len(right)} runs right, {len(saved['lost'])} left out,"
            f" {time.time() - start:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
