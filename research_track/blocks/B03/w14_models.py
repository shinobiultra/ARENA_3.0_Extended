"""W14 in GPT-2, SmolLM2 and Qwen2.5. This longer run isn't in the notebook.

    python -m research_track.blocks.B03.w14_models --save

It repeats three things in each model: the probe that moves to another sentence, the repair of its
cutoff, and the swaps that show which word the verb depends on.
"""

from __future__ import annotations

import argparse
import json

import torch
from torch import Tensor

from . import decoders, w14, w14b
from . import gpt2_core as core

DEPTHS = (0.5, 10 / 12)  # shares of the blocks, as after 6 and 10 of GPT-2's 12
SWAP_DEPTHS = (2, 4, 6, 8, 10)  # of 12
SENTENCES = ("The {noun} near the old door", "The {noun} that we saw by the road")


def verbs(model: decoders.Decoder, final: Tensor) -> Tensor:
    """How much the model prefers are to is as the next word, given its last state."""
    scores = model.lens(final)
    return scores[:, model.token(" are")] - scores[:, model.token(" is")]


def texts(sentence: str) -> list[str]:
    return [sentence.format(noun=noun) for noun in w14b.WORDS]


def read_everywhere(model: decoders.Decoder) -> tuple[dict, list[Tensor]]:
    """Fit in each sentence and read new nouns in all others, for four deals of the nouns."""
    blocks = [model.at_depth(depth) for depth in DEPTHS]
    kept: dict[int, list[Tensor]] = {block: [] for block in blocks}
    right = []
    for word in w14b.LAST_WORDS.split():
        resid = model.embed(model.encode(texts(w14b.FRAME.replace("{word}", word))))
        for index in range(model.layers):
            if index in kept:
                kept[index].append(resid[:, -1].double())
            resid = model.run_block(index, resid)
        prefers = verbs(model, resid[:, -1]) > 0
        right.append((prefers == w14b.PLURAL).double().mean().item())
    size = len(right)
    apart = ~torch.eye(size, dtype=torch.bool)
    found = {"right verb": dict(zip(w14b.LAST_WORDS.split(), right, strict=True)), "read after": {}}
    for block, states in kept.items():
        table = torch.zeros(w14b.DEALS, size, size, 4, dtype=torch.float64)
        for deal in range(w14b.DEALS):
            training = w14.training_words(deal)
            for i, home in enumerate(states):
                fitted = home[training], w14b.PLURAL[training]
                direction = w14.linear_probe(*fitted)
                for j, away in enumerate(states):
                    inputs = direction, *fitted, away[~training], w14b.PLURAL[~training]
                    best = best_accuracy(away[~training] @ direction, w14b.PLURAL[~training])
                    table[deal, i, j] = torch.stack([*w14.read_elsewhere(*inputs), best])
        frozen = table[..., 0].mean(0)
        found["read after"][f"{block} of {model.layers}"] = {
            "same sentence": frozen.diagonal().mean().item(),
            "frozen": frozen[apart].mean().item(),
            "interval": core.interval(frozen.masked_fill(~apart, 0).sum(1) / (size - 1)),
            "recentred": table[:, apart, 1].mean().item(),
            "AUC": table[:, apart, 2].mean().item(),
            "hardest pair": hardest_pair(table, apart),
        }
    return found, kept[blocks[0]]


def hardest_pair(table: Tensor, apart: Tensor) -> dict:
    """The two sentences with the lowest AUC in any deal, and that pair's numbers in every deal."""
    words, lowest = w14b.LAST_WORDS.split(), table[..., 2].min(0).values
    home, away = divmod(int(lowest.masked_fill(~apart, 2).argmin()), len(words))
    names = ("frozen", "recentred", "AUC", "best cutoff")
    numbers = zip(names, table[:, home, away].T.tolist(), strict=True)
    return {"from": words[home], "to": words[away], **dict(numbers)}


def best_accuracy(scores: Tensor, plural: Tensor) -> Tensor:
    """What the best of all cutoffs would get right. We choose it with the labels."""
    cutoffs = torch.cat([scores - 1e-9, scores.max()[None] + 1])
    return ((scores > cutoffs[:, None]) == plural).double().mean(1).max()


def swap_states(model: decoders.Decoder, sentence: str) -> dict:
    """Give some words the state they have when the subject has the other number.

    Counts the verbs that switch, of 120, and measures how far the margin moves. After the last
    block only the last word can matter, so that row tells us whether the swap itself works.
    """
    states = model.states(model.encode(texts(sentence)))
    twin = torch.arange(len(states)) ^ 1
    before = verbs(model, states[:, -1, -1])
    words = sentence.replace("{noun}", "[noun]").split()
    noun, last = 1 + words.index("[noun]"), len(words)  # place 0 holds the start token
    others = [place for place in range(1, last) if place not in (noun, noun + 1)]
    chosen = {
        "[noun]": [noun],
        words[noun]: [noun + 1],
        "both": [noun, noun + 1],
        words[-1]: [last],
        "all other words": others,
    }
    switched, moved = {name: {} for name in chosen}, {name: {} for name in chosen}
    for block in (*(model.at_depth(depth / 12) for depth in SWAP_DEPTHS), model.layers):
        for name, places in chosen.items():
            changed = states[:, block].clone()
            changed[:, places] = states[twin, block][:, places]
            after = verbs(model, model.run_from(block, changed)[:, -1])
            share, margin = w14.switched_and_moved(before, after)
            depth = f"{block} of {model.layers}"
            switched[name][depth], moved[name][depth] = round(share * len(states)), margin
    return {
        "sentence": sentence.replace("{noun}", "…"),
        "verbs": len(states),
        "switched": switched,
        "margin": moved,
    }


@torch.no_grad()
def experiment() -> dict:
    result = {}
    for name in decoders.MODELS:
        model = decoders.load(name)
        found, states = read_everywhere(model)
        result[name] = {
            **found,
            "repair": w14b.compare(w14b.repaired_cutoffs, states),
            "swaps": [swap_states(model, sentence) for sentence in SENTENCES],
        }
        print(f"{name} is done", flush=True)
    return result


def hardest(pair: dict) -> str:
    aucs = ", ".join(f"{value:.2f}" for value in pair["AUC"])
    best = ", ".join(w14.percent(value) for value in pair["best cutoff"])
    return f"{pair['from']} to {pair['to']}: AUC {aucs}, best cutoff {best}"


def summary(result: dict) -> str:
    lines = []
    for name, found in result.items():
        lines += [
            f"\n{name}",
            f"  {'read after':<12}{'frozen':>16}{'recentred':>11}   hardest pair",
        ]
        for depth, row in found["read after"].items():
            low, high = (100 * edge for edge in row["interval"])
            frozen = f"{w14.percent(row['frozen'])} [{low:.0f}, {high:.0f}]"
            lines.append(
                f"  {depth:<12}{frozen:>16}{w14.percent(row['recentred']):>11}"
                f"   {hardest(row['hardest pair'])}"
            )
        verbs_right = found["right verb"]
        lines.append(
            "  right verb: " + ", ".join(f"{w} {w14.percent(r)}" for w, r in verbs_right.items())
        )
        repair = found["repair"]
        for rule in (w14b.FROZEN, w14b.LABELLED):
            lines.append(f"  {rule:<69}{w14b.show(repair[rule])}")
        for read, rules in repair["read"].items():
            for rule, row in rules.items():
                lines.append(f"  {read:<34}{w14b.cutoff_label(rule):<35}{w14b.show(row)}")
        for kind, row in repair["one singular word is"].items():
            label = w14b.cutoff_label(w14b.REPAIRED)
            lines.append(f"  {w14b.ONE + ', ' + kind:<34}{label:<35}{w14b.show(row)}")
        slid = repair["slide"]
        lines.append(
            f"  fitted nouns, correlation of shifts in the two means {slid['correlation']:.3f}"
        )
        lines.append(f"  new nouns in the new sentence, mean gap {slid['groups apart']:.2f}")
        for grid in found["swaps"]:
            lines.append(
                f"  verbs that switch, of {grid['verbs']}, and how far the margin moves: "
                f"{grid['sentence']}"
            )
            depths = list(next(iter(grid["switched"].values())))
            lines.append(f"    {'blocks run':<18}" + "".join(f"{depth:>12}" for depth in depths))
            for word, row in grid["switched"].items():
                cells = (
                    f"{row[depth]:>6}{w14.percent(grid['margin'][word][depth]):>6}"
                    for depth in depths
                )
                lines.append(f"    {word:<18}" + "".join(cells))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Repeat W14 in three models.")
    parser.add_argument("--save", action="store_true", help="update the saved result")
    save = parser.parse_args().save
    result = core.readable(experiment())
    print(summary(result))
    if save:
        path = core.HERE / "results" / "W14_models.json"
        path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
