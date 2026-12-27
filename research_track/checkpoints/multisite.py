"""Compare published multisite NLA readouts using local JSON figure inputs."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

REVISION = "48a597e4ca82092d8623e0b2718f39ab21e5c97f"
# The release README and checkpoint manifest disagree about the third baseline seed.
RUN_SUFFIXES = (1, 2, 3)
FAMILIES = ("baseline", "multilayer", "attnpool")
FIGURES = frozenset(
    {
        "fig_latent_scatter",
        "fig_latent_transfer",
        "fig_improved_input",
        "fig_forest_supervised_vs_baseline",
        "fig_forest_supervised_vs_parent",
        "fig_multilayer_motivation",
        "fig_multilayer_steering",
        "fig_traj_multilayer_vs_baseline",
        "fig_traj_attnpool_vs_multilayer",
        "fig_traj_multiscale_vs_multilayer",
        "fig_dilution",
        "fig_width_ladder",
        "fig_score_curves",
        "fig_change_curves",
        "fig_traj_multipos12_vs_baseline",
        "fig_multipos12_quoting",
    }
)
RECEIPTS = FIGURES - {
    "fig_latent_transfer",
    "fig_improved_input",
    "fig_multilayer_motivation",
    "fig_multilayer_steering",
    "fig_dilution",
    "fig_width_ladder",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Probability a positive outranks a negative, plus half the tie probability."""
    if len(labels) != len(scores) or set(labels) != {0, 1} or not all(map(isfinite, scores)):
        raise ValueError("AUROC needs finite scores and both binary labels")
    negatives = sorted(score for label, score in zip(labels, scores, strict=True) if label == 0)
    positives = [score for label, score in zip(labels, scores, strict=True) if label == 1]
    wins = sum(
        bisect_left(negatives, score) + bisect_right(negatives, score) for score in positives
    )
    return wins / (2 * len(positives) * len(negatives))


def hint_panel(data: dict, cells: Sequence[str]) -> tuple[list[int], dict[str, list[float]]]:
    """Hold item identity fixed across every selected recipe and run."""
    ids, labels = data["item_ids"], data["item_labels"]
    columns = {cell: data["cells"][cell] for cell in cells}
    if len(ids) != len(set(ids)) or any(
        len(col) != len(ids) for col in [labels, *columns.values()]
    ):
        raise ValueError("Hint arrays must align on distinct item IDs")
    keep = [i for i in range(len(ids)) if all(values[i] is not None for values in columns.values())]
    return [labels[i] for i in keep], {
        cell: [col[i] for i in keep] for cell, col in columns.items()
    }


def document_scores(claims: Mapping[str, list[dict[str, str]]]) -> dict[str, float]:
    """Score true/false text claims, weighting each covered document equally downstream."""
    result = {}
    for doc, entries in claims.items():
        verdicts = [
            entry["label"]
            for entry in entries
            if entry["category"] == "text" and entry["label"] in {"CORRECT", "INCORRECT"}
        ]
        if verdicts:
            result[doc] = verdicts.count("CORRECT") / len(verdicts)
    return result


def matched_documents(cells: Mapping[str, Mapping[str, float]]) -> tuple[int, dict[str, float]]:
    """Mean of per-document correctness on the intersection of covered documents."""
    common = sorted(set.intersection(*(set(scores) for scores in cells.values())))
    if not common:
        raise ValueError("The selected checkpoints have no scored documents in common")
    return len(common), {
        cell: mean(scores[doc] for doc in common) for cell, scores in cells.items()
    }


def run_names(recipe: str, step: int = 500) -> list[str]:
    return [f"{recipe}_s{index}_{step}" for index in RUN_SUFFIXES]


def same_number(value: float, expected: float, name: str) -> None:
    if not isclose(value, expected, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"{name} drifted: computed {value:.12g}, published {expected:.12g}")


def report(figures: Path) -> None:
    """Recompute two metrics, using receipts as an independent comparison after calculation."""
    work = figures / "work" / "evals"
    raw_hint = load_json(work / "trajectories" / "peritem" / "hint.json")
    published_hint = load_json(work / "hint" / "summary.json")
    cells = [cell for family in FAMILIES for cell in run_names(family)]
    labels, scores = hint_panel(raw_hint, cells)
    hint = {cell: auroc(labels, values) for cell, values in scores.items()}

    text = {published_hint[cell]["text"] for cell in cells}
    if len(text) != 1 or any(published_hint[cell]["n"] != len(labels) for cell in cells):
        raise ValueError("Hint-control score or item count differs across checkpoints")
    for cell in cells:
        same_number(hint[cell], published_hint[cell]["nla"], cell)

    print(f"Hint influence at step 500 · {len(labels)} matched items ({sum(labels)} positive)")
    print(f"Random ranking 0.5000 · released text-only reader {text.pop():.4f}")
    for family in FAMILIES:
        values = [hint[cell] for cell in run_names(family)]
        print(f"{family:15} {mean(values):.4f}  ({', '.join(f'{v:.4f}' for v in values)})")

    claim_data = load_json(work / "claims" / "claims.json")["res"]
    supervised_cells = run_names("supervised", 50)
    for cell in supervised_cells:
        claim_data[cell] = load_json(work / "claims" / f"claims_{cell}.json")["res"][cell]
    group_cells = {
        "baseline": run_names("baseline"),
        "attnpool": run_names("attnpool"),
        "supervised": supervised_cells,
    }
    claims = {
        cell: document_scores(claim_data[cell]) for names in group_cells.values() for cell in names
    }
    n_docs, values = matched_documents(claims)
    print(f"\nText-claim accuracy · {n_docs} documents scored by all nine checkpoints")
    print("No multilayer checkpoint was included in the released claim data.")
    for family, members in group_cells.items():
        vals = [values[cell] for cell in members]
        print(f"{family:15} {mean(vals):.4f}  ({', '.join(f'{value:.4f}' for value in vals)})")

    for comparator, sibling in (("baseline", "baseline"), ("attnpool", "parent")):
        members = group_cells[comparator]
        stats, pair = matched_documents(
            {cell: claims[cell] for cell in [*members, *supervised_cells]}
        )
        fresh_gap = mean(pair[cell] for cell in supervised_cells) - mean(
            pair[cell] for cell in members
        )
        receipt = load_json(figures / "receipts" / f"fig_forest_supervised_vs_{sibling}.json")
        row = next(row for row in receipt["rows"] if row["lane"] == "claims")
        same_number(stats, row["n_items"], f"{sibling} document count")
        same_number(100 * fresh_gap, row["gap"], f"{sibling} claim gap")
        print(
            f"Receipt comparison · supervised − {comparator}: {100 * fresh_gap:+.2f} pp on {stats} docs"
        )


def verify_build(figures: Path) -> None:
    """Fail if an official paper figure is absent or any numeric receipt differs."""
    build = figures / "build"
    missing = [
        stem
        for stem in sorted(FIGURES)
        if not all(
            (build / f"{stem}.{suffix}").is_file() and (build / f"{stem}.{suffix}").stat().st_size
            for suffix in ("pdf", "png")
        )
    ]
    different = [
        stem
        for stem in sorted(RECEIPTS)
        if not (build / f"{stem}.json").is_file()
        or (build / f"{stem}.json").read_bytes()
        != (figures / "receipts" / f"{stem}.json").read_bytes()
    ]
    if missing or different:
        raise ValueError(f"Missing figures: {missing}. Missing or different receipts: {different}.")
    print(f"{len(FIGURES)} figure pairs, {len(RECEIPTS)} byte-identical receipts")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "release", type=Path, help=f"Local checkout or archive of nla-release at {REVISION}"
    )
    parser.add_argument(
        "--verify-build", action="store_true", help="Also check the upstream figure outputs"
    )
    args = parser.parse_args()
    figures = args.release / "figures"
    report(figures)
    if args.verify_build:
        verify_build(figures)


if __name__ == "__main__":
    main()
