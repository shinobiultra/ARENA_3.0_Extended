"""W17's second exercise, three more questions:

- Does it matter which texts PCA learned from? We try 10 sets of our pages and 10 of web text.
- What do the numbers and the feature indices cost in bits?
- Did PCA rank the directions that copying needs too low?

This run takes about 4 minutes, so it isn't in the notebook. The web text is the same file that
W20 reads (about 33 MB), once:

    hf download NeelNanda/pile-10k --repo-type dataset \
        --revision 127bfedcd5047750df5ccf3a12979a47bfa0bafa
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch import Tensor

from . import course_text, w17, w17b, w17c
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries
from .w20_models import PILE

SETS, PIECES = 10, w17b.FIT_PAGES  # sets of texts, and pieces of 127 words in each
SOURCE = "OpenWebText2"  # the part of the Pile that is closest to the dictionary's own web text
PAGES, WEB = "our pages", "web text"
CODING = 372  # other pieces, which say how often each value comes up
STEPS = {w17c.DICTIONARY: (1, 1.5, 2, 3, 4, 6), "PCA": (6, 8, 9, 10, 12)}
GOAL = 0.8  # right words at which we compare the bits
EXTRA = 50  # directions that we add to PCA's first 216


def states(tokens: Tensor) -> Tensor:
    """GPT-2's states after 8 blocks for all words in one row."""
    parts = [dictionaries.states_before_dictionary(part) for part in tokens.split(32)]
    return torch.cat([part[:, 1:].flatten(0, 1) for part in parts])


def web_pieces() -> Tensor:
    """The first 127 words of each web text that is long enough, in random order, [text, 128]."""
    import pandas
    from huggingface_hub import snapshot_download

    repo, revision = PILE
    folder = Path(
        snapshot_download(repo, repo_type="dataset", revision=revision, local_files_only=True)
    )
    table = pandas.read_parquet(next(folder.rglob("*.parquet")))
    tokenizer, _ = core.load()
    rows = []
    for text, about in zip(table["text"], table["meta"], strict=True):
        if about["pile_set_name"] == SOURCE:
            ids = tokenizer(text[:4000], verbose=False).input_ids[: course_text.LENGTH]
            if len(ids) == course_text.LENGTH:
                rows.append([tokenizer.bos_token_id, *ids])
    return torch.tensor(rows)[torch.randperm(len(rows), generator=torch.Generator().manual_seed(0))]


# Which texts did PCA learn from?


def at_the_dictionarys_error(test: w17c.Test, copy: Tensor, texts: dict[str, Tensor]) -> dict:
    """Fit PCA on each set of texts. It keeps as many directions as it needs for the dictionary's
    error in the second pass. How many right words more than the dictionary?"""
    own, goal, found = test.right(copy), test.explained(copy), {}
    for name, pieces in texts.items():
        found[name] = []
        for one in pieces[: SETS * PIECES].split(PIECES):
            fit = w17c.PCA(test, states(one))
            row = fit.at(fit.needed(goal))
            found[name].append(
                {
                    "directions": row["directions"],
                    "right words": w17.average(row["right words"]),
                    "more than the dictionary": w17.average(row["right words"] - own),
                    "right words with 216": fit.right(w17c.KEPT).mean().item(),
                }
            )
    return found


# What do they cost in bits?


def lengths(levels: Tensor, others: Tensor) -> Tensor:
    """The bits that a good code spends on each whole number. `levels` and `others` are [n, column],
    and each column has a code of its own: a value with probability p takes -log2(p) bits. The
    probabilities come from `others`, with a little left for every value that never came up."""
    low, high = min(levels.min(), others.min()), max(levels.max(), others.max())
    counts = torch.full((levels.shape[1], int(high - low) + 1), 0.05)
    counts.scatter_add_(1, (others - low).long().T, torch.ones(others.shape).T)
    chances = counts / counts.sum(1, keepdim=True)
    return -chances.gather(1, (levels - low).long().T).T.log2()


def in_bits(test: w17c.Test, codes: Tensor, texts: dict[str, Tensor]) -> dict:
    """Round the numbers of both copies to whole steps, and count bits per word with a good code.

    For PCA, that's all 768 numbers, most of which round to 0. For the dictionary, it's which
    features are on, and how strongly.
    """
    found = dictionaries.dictionary(w17b.WIDTH)
    fit = w17c.PCA(test, states(texts[PAGES][:PIECES]))
    active = (codes > 0).sum(-1).flatten().tolist()
    naming = [math.log2(math.comb(w17b.WIDTH, count)) for count in active]
    result: dict = {"naming the features": sum(naming) / len(naming)}
    for source, pieces in texts.items():
        others = states(pieces[-CODING:])
        scores = (others - fit.center) @ fit.widest.T
        strengths = torch.cat([found.encode(part) for part in others.split(4096)])
        rows: dict[str, list[dict]] = {name: [] for name in STEPS}
        for step in STEPS["PCA"]:
            levels = (fit.scores / step).round()
            bits = lengths(levels.flatten(0, 1), (scores / step).round()).sum(1)
            copy = levels * step @ fit.widest + fit.center
            rows["PCA"].append(priced(test, step, bits, copy))
        for step in STEPS[w17c.DICTIONARY]:
            levels, other = (codes / step).round(), (strengths / step).round()
            on, chance = levels.flatten(0, 1) > 0, ((other > 0).sum(0) + 0.05) / (len(other) + 0.1)
            bits = -torch.where(on, chance.log2(), (1 - chance).log2()).sum(1)
            values = torch.zeros(on.shape)
            values[on] = lengths(levels.flatten(0, 1)[on][:, None], other[other > 0][:, None])[:, 0]
            copy = found.decode(levels * step)
            rows[w17c.DICTIONARY].append(priced(test, step, bits + values.sum(1), copy))
        result[source] = rows
    return result


def priced(test: w17c.Test, step: float, bits: Tensor, copy: Tensor) -> dict:
    return {
        "step": step,
        "bits": bits.mean().item(),
        "explained": test.explained(copy),
        "right words": w17.average(test.right(copy)),
    }


def cheapest(rows: list[dict]) -> dict:
    """The fewest bits that still give 80% right words."""
    return min((r for r in rows if r["right words"]["mean"] >= GOAL), key=lambda row: row["bits"])


# Did PCA rank them too low?


def ranks(test: w17c.Test, pages: Tensor, draws: int = 5) -> dict:
    """Take the states of the same words at the same positions, once in a repeated list and once in
    a swapped one. How much of the difference lies in the first 216 directions of each PCA? And
    what happens if we add the strongest directions of the difference to those of our pages?"""
    alone, tokens = w17c.PCA(test, pages), slice(w17.ITEMS + 1, None)
    first = alone.widest[: w17c.KEPT]
    shares: dict[str, list[float]] = {
        name: [] for name in (w17c.NOTHING, w17c.SWAPPED, w17c.REPEATED)
    }
    added: dict[str, list[dict]] = {"PCA's next": [], "the difference's": [], "same error": []}
    for draw in range(draws):
        repeated = w17c.pairs_twice(draw)
        swapped = w17c.swap_halves(repeated)
        again, new = (
            dictionaries.states_before_dictionary(part)[:, tokens] for part in (repeated, swapped)
        )
        partner = torch.arange(len(new)) ^ 1  # the row whose second half has the same words
        difference = (again - new[partner]).flatten(0, 1)
        fits = {
            w17c.NOTHING: alone,
            w17c.SWAPPED: w17c.PCA(test, pages, swapped),
            w17c.REPEATED: w17c.PCA(test, pages, repeated),
        }
        for name, fit in fits.items():
            inside = difference @ fit.widest[: w17c.KEPT].T
            shares[name].append((inside.square().sum() / difference.square().sum()).item())
        strongest = torch.linalg.svd(difference, full_matrices=False).Vh[:EXTRA]
        for name, more in (
            ("PCA's next", alone.widest[w17c.KEPT : w17c.KEPT + EXTRA]),
            ("the difference's", strongest),
        ):
            axes = torch.linalg.qr(torch.cat([first, more]).T).Q
            copy = (test.words - alone.center) @ axes @ axes.T + alone.center
            row = {"directions": len(first) + EXTRA, "explained": test.explained(copy)}
            added[name].append(row | {"right words": test.right(copy)})
        added["same error"].append(
            alone.at(alone.needed(added["the difference's"][-1]["explained"]))
        )
    return {
        "draws": draws,
        "share of the difference": {name: sum(one) / draws for name, one in shares.items()},
        "added": {name: w17c.together(rows) for name, rows in added.items()},
    }


@torch.no_grad()
def experiment(lists: int = 32) -> dict:
    test, found = w17c.Test(lists), dictionaries.dictionary(w17b.WIDTH)
    codes = found.encode(test.words)
    copy = found.decode(codes)
    texts = {PAGES: course_text.windows()[12:], WEB: web_pieces()}  # the first set is the week's
    return {
        "web texts": len(texts[WEB]),
        w17c.DICTIONARY: {"explained": test.explained(copy)} | w17.average(test.right(copy)),
        "sets": at_the_dictionarys_error(test, copy, texts),
        "bits": in_bits(test, codes, texts),
        "ranks": ranks(test, states(texts[PAGES][:PIECES])),
    }


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    own = result[w17c.DICTIONARY]
    lines = [
        (
            f"The dictionary explains {own['explained']:.1%} of the second pass and gets "
            f"{own['mean']:.1%} right. PCA with that error:"
        ),
        f"{'learned from':<16}{'directions':>12}{'right words':>24}{'minus dictionary':>26}",
    ]
    for name, rows in result["sets"].items():
        for row in rows:
            more = row["more than the dictionary"]
            low, high = more["interval"]
            lines.append(
                f"{name:<16}{row['directions']:>12}{w17.spread(row['right words']):>24}"
                f"{f'{more["mean"]:+.1%} [{low:+.1%}, {high:+.1%}]':>26}"
            )
    bits = result["bits"]
    lines += [
        f"({PIECES} pieces in each set. 95% intervals over the test lists)",
        "",
        f"Naming a word's features takes {bits['naming the features']:.0f} bits. With a good code:",
        f"{'code learned from':<20}{'copy':<12}{'step':>5}{'bits per word':>15}{'right words':>24}",
    ]
    for source in (PAGES, WEB):
        for name, rows in bits[source].items():
            for row in rows:
                mark = " <-" if row == cheapest(rows) else ""
                lines.append(
                    f"{source:<20}{name:<12}{row['step']:>5}{row['bits']:>15.0f}"
                    f"{w17.spread(row['right words']):>24}{mark}"
                )
    found = result["ranks"]
    lines += [
        f"(<- the fewest bits for {GOAL:.0%} right words)",
        "",
        f"Repeated minus swapped states: how much of it is in PCA's first {w17c.KEPT} directions?",
        *(f"  {name:<18}{one:>6.1%}" for name, one in found["share of the difference"].items()),
        f"The {w17c.KEPT} of our pages, and {EXTRA} more",
        *(
            f"  {name:<18}{row['directions']:>6.0f} directions{row['explained']:>8.1%} explained"
            f"{w17.spread(row['right words']):>24}"
            for name, row in found["added"].items()
        ),
        f"({found['draws']} draws. same error: as many of PCA's own as explain the same)",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Other texts for PCA, bits, and ranks.")
    parser.add_argument("--save", action="store_true", help="update the saved result")
    save = parser.parse_args().save
    result = core.readable(experiment())
    print(summary(result))
    if save:
        text = json.dumps(result, indent=1) + "\n"
        (core.HERE / "results" / "W17_texts.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
