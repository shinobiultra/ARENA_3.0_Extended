"""Optional ARENA V decision lab. Contains First Week spoilers.

Run with Python 3.11+ and no third-party packages. Use --help for options.
All inputs are exact counts or fractions. New prevalences and costs are
hypothetical. We never train a model or execute code from a data file.
"""

import argparse
import itertools
import json
from dataclasses import dataclass
from fractions import Fraction as Q
from html.parser import HTMLParser
from pathlib import Path


@dataclass(frozen=True)
class Panel:
    # Rows = true H, true V. Columns = reported H, reported V.
    hidden: tuple[int, int]
    visible: tuple[int, int]
    digest: str


# From the two prefixed First Week arrays, not free-form responses.
# The optional --observer check reconstructs these from the embedded decisions.
PANELS = {
    "fresh": Panel(
        (57, 135),
        (36, 156),
        "0ae3249b061963d3125d22d9c23cd7df038d6d61abb447a049da3acf8b9ee621",
    ),
    "order": Panel(
        (0, 128),
        (11, 117),
        "120efbc87cab538859f8c1c29f45e13c99b119016b66d1b1bec3c41e4aee7194",
    ),
}
ACTIONS = ("H", "V", "P")  # Priority on ties. P means pass.
RULES = tuple("".join(pair) for pair in itertools.product(ACTIONS, repeat=2))


@dataclass(frozen=True)
class Scenario:
    p: Q = Q(1, 2)
    miss: Q = Q(1)
    false_alarm: Q = Q(1)
    defer: Q = Q(9, 20)

    def validate(self):
        if not 0 <= self.p <= 1:
            raise ValueError("prevalence must be in [0,1]")
        if min(self.miss, self.false_alarm) <= 0 or self.defer < 0:
            raise ValueError("error costs must be positive and pass cost nonnegative")


def masses(panel, settings, control=False):
    """Unconditional probability of (truth, signal), one signal per row."""
    settings.validate()
    observed = tuple(
        (
            settings.p * Q(h, sum(panel.hidden)),
            (1 - settings.p) * Q(v, sum(panel.visible)),
        )
        for h, v in zip(panel.hidden, panel.visible, strict=True)
    )

    if not control:
        return observed
    # Keep the signal marginal and erase its association with the label.
    return tuple(
        ((h + v) * settings.p, (h + v) * (1 - settings.p)) for h, v in observed
    )


def evaluate(panel, settings, control=False):
    """Enumerate all nine policies. Optimize on this same reweighted table."""
    branches = masses(panel, settings, control)
    contributions = []
    for h, v in branches:
        contributions.append(
            {
                "H": settings.false_alarm * v,
                "V": settings.miss * h,
                "P": settings.defer * (h + v),
            }
        )
    reports: dict[str, tuple[Q, Q]] = {}
    for policy in RULES:
        risk = Q(0)
        coverage = Q(0)
        for act, c, (h, v) in zip(policy, contributions, branches, strict=True):
            risk += c[act]
            if act != "P":
                coverage += h + v
        reports[policy] = (risk, coverage)
    # Product ordering implements the H, V, P convention even for an empty row.
    winner = min(RULES, key=lambda rule: reports[rule][0])
    fixed = min(("HH", "VV", "PP"), key=lambda rule: reports[rule][0])
    return reports, winner, fixed


class ObserverData(HTMLParser):
    """Read the inert JSON block only. Never run any of the page's scripts."""

    def __init__(self):
        super().__init__()
        self.collecting = False
        self.pieces = []

    def handle_starttag(self, tag, attrs):
        info = dict(attrs)
        self.collecting = (
            tag == "script"
            and info.get("type") == "application/json"
            and info.get("id") == "observations-data"
        )

    def handle_data(self, data):
        if self.collecting:
            self.pieces.append(data)

    def handle_endtag(self, tag):
        if tag == "script":
            self.collecting = False


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_observer(path):
    parser = ObserverData()
    parser.feed(path.read_text(encoding="utf-8"))
    parser.close()
    packs = json.loads("".join(parser.pieces))
    for name, panel in PANELS.items():
        pack = packs[name]
        require(pack["sha256"] == panel.digest, "Source identifier mismatch")
        expected = range(128, 144) if name == "fresh" else range(144, 152)
        require(
            [row["id"] for row in pack["scenes"]] == list(expected),
            "Wrong scene roster",
        )
        exact = 0
        counts = [[0, 0], [0, 0]]
        for scene in pack["scenes"]:
            for key, letters in zip(pack["keys"], scene["winners"], strict=True):
                require(sorted(key) == list("BHR"), "Invalid map")
                require(
                    len(letters) == 4 and set(letters) <= set("ABC"), "Invalid quartet"
                )
                for i, letter in enumerate(letters):
                    # LL and RR are visible. LR and RL query the gray panel.
                    true_row = int(i in (0, 3))
                    signal_col = int(key["ABC".index(letter)] != "H")
                    counts[true_row][signal_col] += 1
                    color = "B" if scene["id"] % 2 else "R"
                    true_label = color if true_row else "H"
                    exact += int(key["ABC".index(letter)] == true_label)
        require(
            counts == [list(panel.hidden), list(panel.visible)],
            f"{name} counts disagree",
        )
        require(
            exact == (167 if name == "fresh" else 87),
            "Original three-way total disagrees",
        )
        print(
            name,
            f"matches the recorded decisions in {path.name}",
            counts,
            "original exact",
            exact,
        )


def self_test():
    base = Scenario()
    source, best, fixed = evaluate(PANELS["fresh"], base)
    require((best, fixed) == ("HP", "PP"), "Source winner")
    require(source["HV"] == (Q(171, 384), Q(1)), "Copy policy")
    require(source[best] == ((36 + 291 * base.defer) / 384, Q(93, 384)), "Source risk")
    # Require at least half the requests to be answered in expectation.
    feasible = [rule for rule in RULES if source[rule][1] >= Q(1, 2)]
    require(min(feasible, key=lambda r: source[r][0]) == "HV", "Coverage floor")
    mix = (Q(1, 2) - source["HP"][1]) / (source["HV"][1] - source["HP"][1])
    randomized = (1 - mix) * source["HP"][0] + mix * source["HV"][0]
    require((mix, randomized) == (Q(33, 97), Q(27213, 62080)), "Randomized coverage")
    target, oracle, fixed = evaluate(PANELS["order"], base)
    require((oracle, fixed) == ("VP", "PP"), "Transfer oracle")
    require(
        target[best] == ((11 + 245 * base.defer) / 256, Q(11, 256)), "Locked transfer"
    )
    require(target[best][0] > target[fixed][0] > target[oracle][0], "Selection control")
    # Independent reference derives posterior thresholds, not nine total risks.
    checks = 0
    for panel in PANELS.values():
        for i in range(101):
            for m, f, d in [
                (1, 1, Q(9, 20)),
                (1, 1, Q(1, 2)),
                (3, 1, Q(1, 3)),
                (1, 4, Q(0)),
                (1, 2, Q(5)),
            ]:
                s = Scenario(Q(i, 100), Q(m), Q(f), d)
                rows, winner, fixed = evaluate(panel, s)
                require(
                    rows[winner][0] <= rows[fixed][0],
                    "Ignoring the signal must be feasible",
                )
                require(rows["PP"] == (d, Q(0)), "Pass action")
                for action, (h, v) in zip(winner, masses(panel, s), strict=True):
                    if h + v == 0:
                        continue
                    q = h / (h + v)
                    cut = Q(f, m + f)
                    expected = (
                        "H"
                        if q >= max(cut, 1 - d / f)
                        else "V"
                        if q <= min(cut, d / m)
                        else "P"
                    )
                    require(action == expected, "Posterior threshold mismatch")
                blinded, opt, const = evaluate(panel, s, control=True)
                require(
                    blinded[opt][0] == blinded[const][0], "Information control failed"
                )
                checks += 1
    print(
        checks,
        "exact policy checks passed, including endpoints, ties, control and free deferral",
    )


def show(name, s, control=False):
    panel = PANELS[name]
    rows, best, fixed = evaluate(panel, s, control)
    if control:
        print("Constructed control. Signal and truth are independent.")
    print(f"Exploratory {name} panel, hypothetical costs and mixture")
    print(
        "Mass of hidden queries",
        s.p,
        "miss",
        s.miss,
        "false alarm",
        s.false_alarm,
        "pass",
        s.defer,
    )
    print("Signal  Posterior hidden  Action")
    for signal, action, (h, v) in zip(
        "HV", best, masses(panel, s, control), strict=True
    ):
        print(
            signal,
            h / (h + v) if h + v else "unsupported",
            action if h + v else "irrelevant",
        )
    print("Policy   Cost/request   Coverage   (reported H first, reported V second)")
    for rule, (risk, coverage) in rows.items():
        print(
            f"{rule:4}     {float(risk):.6f}      {float(coverage):.3%}   exact risk {risk}"
        )
    print("Best constant", fixed, "best on this same panel", best)
    locked = evaluate(PANELS["fresh"], Scenario())[1]
    print(
        "Source policy fixed at the worked example",
        locked,
        "risk here",
        rows[locked][0],
    )


def read_fraction(value):
    try:
        return Q(value)
    except (ValueError, ZeroDivisionError) as error:
        raise argparse.ArgumentTypeError(
            "Use a finite decimal or a fraction with a nonzero denominator"
        ) from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, default="fresh")
    parser.add_argument(
        "--prevalence",
        type=read_fraction,
        default=Q(1, 2),
        help="hidden share in [0,1]",
    )
    parser.add_argument(
        "--miss",
        type=read_fraction,
        default=Q(1),
        help="calling a hidden query visible",
    )
    parser.add_argument(
        "--false-alarm",
        type=read_fraction,
        default=Q(1),
        help="calling a visible query hidden",
    )
    parser.add_argument(
        "--pass-cost",
        type=read_fraction,
        default=Q(9, 20),
        help="fixed cost to decline a decision",
    )
    parser.add_argument(
        "--observer", type=Path, help="path to decision.html to recount the saved responses"
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="verify the mathematics and transfer case",
    )
    parser.add_argument(
        "--control",
        action="store_true",
        help="remove the signal's information while preserving its marginal",
    )
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test()
        if args.observer:
            verify_observer(args.observer)
        show(
            args.panel,
            Scenario(args.prevalence, args.miss, args.false_alarm, args.pass_cost),
            args.control,
        )
    except (OSError, ValueError, KeyError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
