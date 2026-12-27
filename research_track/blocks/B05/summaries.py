"""Print the numbers behind each figure, including every number that the guide discusses."""

import itertools
import statistics
from collections.abc import Iterable, Sequence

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
            (
                f"The damaged margin favors the wrong name on {wrong} of {data['prompts']} "
                "prompts. How many of these does each donor turn around?"
            ),
            table(["donor", "shift", "turned around"], rows),
            "Slot against name, with both old names in the other order:",
            *(
                f"    {name}: {signed(row['shift'])} "
                f"[{signed(row['interval'][0])}, {signed(row['interval'][1])}]"
                for name, row in data["slot against name"].items()
            ),
            (
                f"{others['sets']} sets of other heads: {signed(others['mean shift'])} on average, "
                f"{signed(others['largest shift'])} at most"
            ),
        ]
    )


def w22(data: dict) -> str:
    circuits = {tuple(row["kept"]): row for row in data["circuits"]}
    overlap = [
        2 * len(a & b) / (len(a) + len(b)) for a, b in itertools.combinations(map(set, circuits), 2)
    ]

    def passing(scores: Iterable[float]) -> int:
        return sum(score >= 0.8 for score in scores)

    rows = [["the prompts used for pruning", *spread([row["fit"] for row in circuits.values()])]]
    for name, label in (("paper", "the paper's"), ("new", "the new"), ("third", "the third")):
        first, second = zip(*(row["halves"][name] for row in circuits.values()), strict=True)
        rows += [
            [f"{label} sentence", *spread([row[name] for row in circuits.values()])],
            ["    the first name repeats", *spread(first)],
            ["    the second name repeats", *spread(second)],
            ["    both halves", "", str(passing(map(min, first, second)))],
        ]
    perfect = min(circuits.values(), key=lambda row: abs(row["new"] - 1))
    lines = [
        (
            f"{len(data['circuits'])} orders, {len(circuits)} different circuits, "
            f"{min(map(len, circuits))} to {max(map(len, circuits))} heads each"
        ),
        *([f"average F1 between two circuits: {statistics.mean(overlap):.2f}"] if overlap else []),
        "",
        table(["share of the margin", "kept", "pass 80%"], rows),
        "",
        (
            f"closest to 100% in the new sentence: {' '.join(perfect['kept'])} with "
            f"{100 * perfect['new']:.0f}%, "
            + " and ".join(f"{100 * share:.0f}%" for share in perfect["halves"]["new"])
            + " in the two halves"
        ),
        "",
        "The whole model's margin where the first name repeats, and where the second does:",
        *(
            f"    {name}: {first:.2f} and {second:.2f}"
            for name, (first, second) in data["whole model"].items()
        ),
        "",
        "What a head is worth, in points of the margin:",
        table(
            ["head", "kept in", "paper's", "new", "third"],
            [
                [
                    head,
                    f"{sum(head in row['kept'] for row in data['circuits'])} orders",
                    *(signed(100 * points, 0) for points in worth.values()),
                ]
                for head, worth in data["worth"].items()
            ],
        ),
    ]
    return "\n".join(lines)


def spread(scores: Sequence[float]) -> list[str]:
    """The range of some shares, and how many of them reach 80%."""
    passed = sum(score >= 0.8 for score in scores)
    return [f"{100 * min(scores):.0f}% to {100 * max(scores):.0f}%", str(passed)]


def w23(data: dict) -> str:
    parts = []
    titles = "The paper's sentence", "A new sentence, with the direction from the paper's sentence"
    for key, title in zip(("paper", "new"), titles):
        row, active = data[key], data[key]["active coordinate"]
        right = row["right before the patch"]
        rows = [
            [name, signed(edit["shift"]), f"{edit['answers flipped']} of {right}"]
            for name, edit in row["edits"].items()
            if name != "mixed held at its mean"
        ]
        parts.append(
            f"{title}, margin before any patch {row['clean']:.2f}\n{table(['patch', 'shift', 'right to wrong'], rows)}\n"
            "the silent half tells the repeated slot: "
            f"{row['silent part tells the repeated slot (%)']:.0f}%\n"
            f"the mixed patch moves the active direction by "
            f"{active['moved by mixed patch (natural SDs)']:.1f} standard deviations and leaves "
            f"the natural range on {active['outside natural range (%)']:.0f}%"
        )
    here = data["new"]["built here"]
    parts.append(
        "With a direction built on the new sentence itself, the mixed patch moves its margin by "
        f"{signed(here['shift'])}\nand turns {here['answers flipped']} of "
        f"{data['new']['right before the patch']} from right to wrong"
    )
    return "\n\n".join(parts)


def w24(data: dict) -> str:
    parts = []
    for key, title in (("paper", "paper's"), ("new", "new"), ("third", "third")):
        heads = ("7.3", "7.9", "8.6", "8.10", "8.3")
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


def w24_together(data: dict) -> str:
    """The answer to the second question, so `w24` leaves it out."""
    rows = []
    for key, title in (("paper", "paper's"), ("new", "new"), ("third", "third")):
        edge = data[key]["edges"]["the four together"]
        rows.append([f"{title} sentence", signed(edge["forecast"]), signed(edge["original model"])])
    return table(["all four together", "forecast", "original model"], rows)


def w25(data: dict) -> str:
    sizes, methods = data["weight change"], data["methods"]
    lines = [
        f"margin on the edited prompt: {signed(data['before'])} before, {signed(data['goal'])} after",
        (
            f"norm of the weight change: plain {sizes['plain edit']:.2f}, "
            f"careful {sizes['careful edit']:.2f}"
        ),
    ]
    for name in ("plain edit", "careful edit"):
        shift = statistics.mean(methods[name]["other places in Paris"]["margin shift"])
        lines.append(f"{name}, average shift on other places in Paris: {signed(shift)} logits")
    return "\n".join([*lines, "", gpt2.word_table(data)])


SUMMARY = {"W21": w21, "W22": w22, "W23": w23, "W24": w24, "W24_together": w24_together, "W25": w25}
