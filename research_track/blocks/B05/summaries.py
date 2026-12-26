"""Print the numbers behind each figure, including every number that the guide discusses."""

import itertools
import statistics

from . import gpt2_circuits as gpt2


def signed(value: float, digits: int = 2) -> str:
    """Two decimals with a real minus sign. Values that round to zero carry no sign."""
    text = f"{value:+.{digits}f}"
    return text.lstrip("+-") if float(text) == 0 else text.replace("-", "\N{MINUS SIGN}")


def table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(row[i]) for row in (header, *rows)) for i in range(len(header))]
    return "\n".join(
        "  ".join(
            cell.ljust(width) if i == 0 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(row, widths, strict=True))
        ).rstrip()
        for row in (header, *rows)
    )


def w21(data: dict) -> str:
    wrong, others = data["wrong before the patch"], data["other heads"]
    lines = []
    for example in data["examples"]:
        lines += [
            f"{example['prompt']} ...",
            (
                f"    answer before the damage: {example['answer before the damage']}. "
                f"GPT-2 now says:{example['next word']}. "
                f"With the full patch:{example['next word after the full patch']}"
            ),
        ]
    rows = [
        [name, signed(row["shift"]), f"{row['turned right']} of {wrong}"]
        for name, row in data["donors"].items()
    ]
    return "\n".join(
        [
            *lines,
            "",
            f"The damage costs {data['clean'] - data['damaged']:.2f} logits.",
            f"The right name is the most likely next word, of {data['prompts']} prompts:",
            *(
                f"    {when}: {sum(counts.values())} "
                f"({', '.join(f'{count} where the {name}' for name, count in counts.items())})"
                for when, counts in data["right name is the most likely word"].items()
            ),
            table(["donor", "shift", "wrong to right"], rows),
            (
                f"{others['sets']} sets of other heads: {signed(others['mean shift'])} on average, "
                f"{signed(others['largest shift'])} at most"
            ),
        ]
    )


def w22(data: dict) -> str:
    circuits = {tuple(row["kept"]): row for row in data["circuits"]}
    pairs = itertools.combinations(map(set, circuits), 2)
    overlap = [2 * len(a & b) / (len(a) + len(b)) for a, b in pairs]
    lines = [
        (
            f"{len(data['circuits'])} orders, {len(circuits)} different circuits, "
            f"{min(map(len, circuits))} to {max(map(len, circuits))} heads each"
        ),
        "Margin that the circuits keep on the prompts used for pruning, then with fresh names:",
        *(
            f"    {label}: {100 * min(kept):.0f}% to {100 * max(kept):.0f}%, "
            f"{sum(score < 0.8 for score in kept)} of {len(kept)} circuits below 80%"
            for name, label in (
                ("fit", "the prompts used for pruning"),
                ("fresh", "the paper's sentence"),
                ("transfer", "the new sentence"),
                ("third template", "the third sentence"),
            )
            for kept in [[row[name] for row in circuits.values()]]
        ),
    ]
    if len(circuits) > 3:
        scores = {
            name: [row[name] for row in circuits.values()]
            for name in ("fit", "fresh", "transfer", "transfer again")
        }
        lines.append(f"average F1 between two circuits: {statistics.mean(overlap):.2f}")
        lines.append("Correlation between the scores of the circuits:")
        for name, other, label in (
            ("fresh", "transfer", "new sentence with the paper's sentence"),
            ("fit", "transfer", "new sentence with the scores used for pruning"),
            ("transfer again", "transfer", "new sentence with other names"),
            ("fit", "fresh", "scores used for pruning with fresh names, paper's sentence"),
        ):
            r = statistics.correlation(scores[name], scores[other])
            lines.append(f"    {label}: {signed(r)}")
    names = ("fresh", "transfer", "third template", "transfer again")
    frozen = data["frozen averages"]["worth"]
    rows = [
        [
            head,
            str(sum(head in row["kept"] for row in data["circuits"])),
            *(signed(100 * worth[name], 0) for name in names),
            signed(100 * frozen[head]["transfer"], 0),
        ]
        for head, worth in sorted(data["worth"].items(), key=lambda item: -item[1]["fresh"])
    ]
    header = ["head", "kept in", "paper's", "new", "third", "new, other names", "new, frozen means"]
    return "\n".join([*lines, "", "What each head is worth, in points:", table(header, rows)])


def w23(data: dict) -> str:
    parts = []
    for key, title in (("paper", "The paper's sentence"), ("new", "A new sentence")):
        row, active = data[key], data[key]["active coordinate"]
        right = row["right before the patch"]
        rows = [
            [name, signed(edit["shift"]), f"{edit['answers flipped']} of {right}"]
            for name, edit in row["edits"].items()
        ]
        parts.append(
            f"{title}, margin before any patch {row['clean']:.2f}\n{table(['patch', 'shift', 'right to wrong'], rows)}\n"
            "the silent half tells the repeated slot: "
            f"{row['silent part tells the repeated slot (%)']:.0f}%\n"
            f"the mixed patch moves the active direction by "
            f"{active['moved by mixed patch (natural SDs)']:.1f} standard deviations and leaves "
            f"the natural range on {active['outside natural range (%)']:.0f}%"
        )
    return "\n\n".join(parts)


def w24(data: dict) -> str:
    parts = []
    for key, title in (("paper", "paper's"), ("new", "new"), ("third", "third")):
        heads = ("7.3", "7.9", "8.6", "8.10", "8.3", "the four together")
        rows = [
            [head, signed(edge["forecast"]), signed(edge["original model"])]
            for head, edge in ((head, data[key]["edges"][head]) for head in heads)
        ]
        parts.append(table([f"{title} sentence", "forecast", "original model"], rows))
    repeats = [
        f"    8.3 {signed(row['8.3'], 3)}, 8.6 {signed(row['8.6'], 3)}, gap {row['gap']:.3f} "
        f"[{row['interval'][0]:.3f}, {row['interval'][1]:.3f}]"
        for row in data["8.3 against 8.6 on new names"]
    ]
    return "\n".join(
        ["\n\n".join(parts), "", "The new sentence with three more sets of names:", *repeats]
    )


def w25(data: dict) -> str:
    sizes, methods = data["weight change"], data["methods"]
    lines = [
        f"margin on the edited prompt: {signed(data['before'])} before, {signed(data['goal'])} after",
        (
            f"norm of the weight change: plain {sizes['plain edit']:.2f}, "
            f"careful {sizes['careful edit']:.2f}"
        ),
    ]
    shifts = methods["patch"]["same fact, new words"]["margin shift"]
    lines.append(
        f"patch, shift on rewordings with the name: {signed(min(shifts), 1)} to "
        f"{signed(max(shifts), 1)}"
    )
    for name in ("plain edit", "careful edit"):
        divergence = statistics.mean(methods[name]["other places in Paris"]["KL (nats)"])
        lines.append(f"{name}, KL on other places in Paris: {divergence:.2f} nats")
    for ridge, row in data["careful edit with another ridge"].items():
        lines.append(
            f"careful edit with ridge {ridge}: norm {row['weight change']:.2f}, "
            f"KL {row['KL on other places in Paris']:.2f}"
        )
    return "\n".join([*lines, "", gpt2.word_table(data)])


SUMMARY = {"W21": w21, "W22": w22, "W23": w23, "W24": w24, "W25": w25}
