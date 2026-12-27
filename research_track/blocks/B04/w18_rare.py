"""Claim 3 of "Looking back": are rare features more stable if we use the score of W18's second
exercise instead of twins?

W18 counts twins, which are features that write in the same direction. The second exercise asks
something else: can the other run rebuild when a feature fires? Here we split its 800 features by how
many of our words they fire on. The run takes about a minute, and it isn't in the notebook.
"""

from __future__ import annotations

import argparse
import json

import torch
from torch import Tensor

from . import gpt2_core as core
from . import w18, w18b

BARS = (w18b.HALF, 0.7)  # a feature is missing if every score is below this share
RAREST, MOST_COMMON = "fewer than 30 words", "300 words or more"
BANDS = {
    RAREST: (0, 30),
    "30 to 99": (30, 100),
    "100 to 299": (100, 300),
    MOST_COMMON: (300, 10**9),
}


def split(best: Tensor, twin: Tensor, count: Tensor) -> dict:
    """Twins and missing features in each band. `best` is the best score of each feature, `count` is
    how many words it fires on."""
    rows = {}
    for name, (low, high) in BANDS.items():
        some = (count >= low) & (count < high)
        shares = {"has a twin": twin[some]} | {
            f"missing at {bar}": best[some] < bar for bar in BARS
        }
        rows[name] = {"features": int(some.sum())} | {
            key: {
                "count": int(part.sum()),
                "share": part.float().mean().item(),
                "interval": core.interval(part),
            }
            for key, part in shares.items()
        }
    return rows


@torch.no_grad()
def experiment() -> dict:
    arrays, facts = w18.table()
    table = w18b.Table(arrays, facts["words"])
    rows = torch.arange(len(table.kept["picks"]) - 1)  # without the feature on *model*
    scores = table.scores(w18b.rebuild, rows)
    best = torch.maximum(scores[w18b.DIRECTION].amax(1), scores[w18b.FIRING].amax(1))
    start = table.kept["start, 0"]
    columns = table.kept["column"][rows]
    return {
        "words": table.words,
        "features": len(rows),
        "by how many words a feature fires on": split(
            best, table.kept["twin"][rows].bool(), start[columns + 1] - start[columns]
        ),
    }


def summary(result: dict) -> str:
    bands = result["by how many words a feature fires on"]
    keys = [key for key in bands[RAREST] if key != "features"]
    lines = [
        f"{result['features']} features of W18's second exercise, by how many words they fire on",
        f"{'':<24}{'features':>9}" + "".join(f"{key:>18}" for key in keys),
    ]
    for name, row in bands.items():
        cells = ""
        for key in keys:
            low, high = (w18.percent(one) for one in row[key]["interval"])
            share = w18.percent(row[key]["count"] / row["features"])
            cells += f"{f'{share} [{low}, {high}]':>18}"
        lines.append(f"  {name:<22}{row['features']:>9}{cells}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="update the saved result")
    save = parser.parse_args().save
    result = core.readable(experiment())
    print(summary(result))
    if save:
        path = core.HERE / "results" / "W18_rare.json"
        path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
