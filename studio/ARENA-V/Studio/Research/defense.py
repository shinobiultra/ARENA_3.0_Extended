"""Read-only oral examiner for Defense.md, with exact arithmetic checks."""
import argparse
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import re
import textwrap

GUIDE = Path(__file__).with_name("Defense.md")
REVEAL = re.compile(r"<details><summary>(.*?)</summary>\s*(.*?)\s*</details>", re.S)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def parse(guide):
    cases = {}
    for case in "ABCD":
        section = guide.split("## " + case + " · ", 1)[1].split('<a id="', 1)[0]
        brief = case + " · " + section.split("<details>", 1)[0].strip()
        sections = {}
        for title, body in REVEAL.findall(section):
            tag, caption = title.split(" · ", 1)
            need(tag not in sections, "Repeated reveal " + tag)
            sections[tag] = (caption, body)
        need(list(sections) == [case + x for x in ("1", "2L", "2R", "3", "K")],
             "The reveals for " + case + " must keep their order.")
        cases[case] = brief, sections
    return cases


def table(sections, tag):
    """Read the actual printed observations, skipping the column labels."""
    lines = [line.strip().strip("|").split("|")
             for line in sections[tag][1].splitlines() if line.startswith("|")]
    need(len(lines) > 2, "Evidence table missing at " + tag)
    return {row[0].strip(): tuple(F(x.strip().replace("−", "-")) for x in row[1:])
            for row in lines[2:]}


def mean(values):
    values = list(values)
    return sum(values, F(0)) / len(values)


def heads(sections):
    region = table(sections, "A1")
    overlap = sum(e * late / n for n, e, late, _ in region.values())
    cells = [(both, e - both, late - both, n - e - late + both)
             for n, e, late, both in region.values()]
    need(cells == [(1, 3, 3, 9), (9, 3, 3, 1)] and overlap == 10, "Regional table")
    need(sum(min(e, n - e) for n, e, _, _ in region.values()) == 8, "Matching")
    runs = list(table(sections, "A3").values())
    differences = [t - s for s, t, _, _, _ in runs]
    need(len(runs) == 5 and mean(differences) == -8, "Fixed-budget effect")
    need(mean(dt - ds for _, _, ds, dt, _ in runs) == F(46, 5), "Time to threshold")
    need(mean(diff for *_, diff in runs) == 0, "Threshold accuracy")
    null = [sum(x * sign for x, sign in zip(differences, signs))
            for signs in product([-1, 1], repeat=len(runs))]
    observed = sum(differences)
    need(mean(abs(x) >= abs(observed) for x in null) == F(1, 16), "Two-sided assignment test")
    need(mean(x <= observed for x in null) == F(1, 32), "Directional assignment test")
    return mean(differences) <= -5


def belief(sections):
    laws = table(sections, "B1")
    results = table(sections, "B3")
    need(list(laws) == list(results) == ["Ash", "Beech"], "Archive IDs")
    theta = tuple(F(x, 5) for x in range(1, 5))

    def likelihood(archive, sequence):
        weights = laws[archive]
        need(sum(weights) == 16, "Mixture weights")
        red = sequence.count("R")
        blue = sequence.count("B")
        return sum(w / 16 * p ** red * (1 - p) ** blue for p, w in zip(theta, weights))

    for size in range(4):
        string_probs = [{word: likelihood(name, word) for word in product("RB", repeat=size)}
                        for name in laws]
        need(all(sum(row.values()) == 1 for row in string_probs), "Future probabilities")
        need((string_probs[0] == string_probs[1]) == (size < 3), "First identifying length")
    recovery = []
    for name, other in [("Ash", "Beech"), ("Beech", "Ash")]:
        p, swap, full = results[name]
        need(likelihood(name, "RR") == F(3, 10), "Joint RR probability")
        need(likelihood(name, "RRR") / likelihood(name, "RR") == p, "Conditional law")
        need(full == results[other][0] and full != p, "Cache replay")
        recovery.append((swap - p) / (full - p))
    need(recovery == [F(1, 10)] * 2, "Transfer")
    return mean(recovery) >= F(1, 2)


def repair(sections):
    first = table(sections, "C1")
    second = table(sections, "C3")
    need(all(first[k] == (row[0], row[-1]) for k, row in second.items()), "Readout changed")
    f, n, b, y = zip(*second.values())
    clean = F(3, 4)
    d = [v - clean for v in f]
    r = [live - frozen for live, frozen in zip(y, f)]
    need(all(x * z < 0 for x, z in zip(d, r)), "Opposition")
    need(sum(x * z for x, z in zip(d, r)) == -7, "Cross-product")
    need(sum(z * z for z in r) == F(37, 2), "Response energy")

    def mse(column):
        return mean((x - clean) ** 2 for x in column)

    need([sum(v > 0 for v in col) for col in (f, n, b, y)] == [2, 2, 3, 3], "Accuracy")
    need([sum((3 if name == "drum" else 1) * (row[i] < 0)
              for name, row in first.items()) for i in [0, 1]] == [2, 3], "Weighted loss")
    scores = [1 - mse(col) / mse(f) for col in (f, n, b, y)]
    need(scores == [0, F(39, 64), F(-129, 16), F(-9, 8)], "Scale accounting")
    need(scores[3] - scores[2] == F(111, 16), "Scale changed last")
    return mse(y) < mse(f)


def edits():
    a, b = (F(1), F(0)), (F(1), F(1, 4))
    zero = (0, 0)

    def dot(u, v):
        return sum(x * y for x, y in zip(u, v))

    def update(w, key):
        target = 1 if key == a else -1
        residual = target - dot(w, key)
        w2 = tuple(x + residual * k / dot(key, key) for x, k in zip(w, key))
        need(dot(w2, key) == target, "Single correction failed")
        return w2

    ab = update(update(zero, a), b)
    ba = update(update(zero, b), a)
    need(ab == (F(-15, 17), F(-8, 17)) and ba == (1, F(-4, 17)), "Order comparison")
    w = update(zero, a)
    states = {}
    for t in range(1, 51):
        w = update(update(w, b), a)
        need(w == (1, -8 * (1 - F(16, 17) ** t)), "Recurrence")
        states[t] = w
    first_breach = min(t for t, w in states.items() if abs(w[1]) > 2)
    first_pass = min(t for t, w in states.items() if min(dot(w, a), -dot(w, b)) >= F(3, 4))
    need((first_breach, first_pass) == (5, 35), "Stopping times")
    for bound in (2, 6, 8):
        witness = (F(bound, 8), -bound)
        need(dot(witness, a) == -dot(witness, b) == F(bound, 8), "Sharp margin bound")
    return abs(states[5][1]) > 2


def check(guide, cases):
    outcomes = dict(A=heads(cases["A"][1]), B=belief(cases["B"][1]),
                    C=repair(cases["C"][1]), D=edits())
    for name, event in outcomes.items():
        expected = "occurs" if event else "fails"
        key = cases[name][1][name + "K"][1]
        need("Forecast " + name + " " + expected in key, "Forecast key " + name)
    need(40 * 2 * 2 * (3 * 3 + 1) + 40 * 2 * 2 + 160 == 1920, "Commission budget")
    need(len(REVEAL.findall(guide)) == 21, "Expected 20 case reveals and one sample memo")
    return outcomes


def show(content):
    """Keep the evidence tables aligned on a text terminal."""
    for block in content.replace("**", "").split("\n\n"):
        if block.startswith("|"):
            cells = [[col.strip() for col in line.strip("|").split("|")]
                     for line in block.splitlines()]
            widths = [max(map(len, col)) for col in zip(*cells)]
            for index, row in enumerate(cells):
                print("  ".join("-" * w if index == 1 else col.ljust(w)
                                for col, w in zip(row, widths)))
        else:
            for line in block.splitlines():
                print(textwrap.fill(line, width=82))
        print()


def ask(prompt):
    while True:
        reply = input(prompt).strip()
        if reply:
            return reply


def probability():
    while True:
        try:
            p = F(ask("Chance of the event in percent, 0 to 100 > ").rstrip("%")) / 100
            if 0 <= p <= 1:
                return p
        except (ValueError, ZeroDivisionError, OverflowError):
            pass
        print("Use a percentage such as 65.")


def session(name, case):
    brief, sections = case
    print()
    show(brief)
    p = probability()
    rival = ask("Strongest rival and a result that could change your mind > ")

    def reveal(code):
        caption, body = sections[name + code]
        print("\n" + caption + "\n")
        show(body)

    reveal("1")
    measure = ask("Quantity, sign and unit you will defend > ")
    branch = ""
    while branch not in ("L", "R"):
        branch = ask("Choose reviewer L or R > ").upper()
    reveal("2" + branch)
    argument = ask("Your calculation, and one vulnerable assumption > ")
    reveal("3")
    verdict = ask("Revised claim with one number and one falsifier > ")
    reveal("K")
    return p, branch, rival, measure, argument, verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["A", "B", "C", "D", "all"], default="all", nargs="?")
    parser.add_argument("--check", action="store_true", help="Check all arithmetic without spoilers.")
    args = parser.parse_args()
    guide = GUIDE.read_text(encoding="utf-8")
    cases = parse(guide)
    outcomes = check(guide, cases)
    if args.check:
        print("Four cases, eight branches, printed evidence, exact arithmetic and budget checked.")
        return
    print("Oral practice. All cases and measurements are invented.")
    print("Use paper for calculations. Enter one line per response. No files are written.")
    print("The guide holds the marking rubric and final commission.")
    chosen = "ABCD" if args.case == "all" else args.case
    record = {case: session(case, cases[case]) for case in chosen}
    print("\nTranscript of your responses")
    losses = []
    for name, (p, branch, *answers) in record.items():
        event = outcomes[name]
        loss = (p - int(event)) ** 2
        losses.append(loss)
        print(f"\n{name} · reviewer {branch} · {float(100*p):.1f}% · event {int(event)} · loss {float(loss):.4f}")
        for label, answer in zip(["Rival", "Quantity", "Argument", "Revision"], answers):
            print(label + " · " + answer)
    print(f"\nMean squared forecast error over {len(losses)} case(s) = {float(mean(losses)):.4f}")
    print("Score your reasoning separately in Defense.md.")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nPractice stopped. No file was written.")
