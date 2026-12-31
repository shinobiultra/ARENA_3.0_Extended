"""Which numbers did the hook save? An offline companion to alias.html.

    python alias.py
    python alias.py --save clone --returns none
    python alias.py --edit 3 --order read
    python alias.py --check

Run this with Python's standard library. The live slice is a real memoryview.
Only the values and the choice of output are modelled. There is no gradient
graph. To run the equivalent PyTorch module hook, use the code on the page.
"""

import argparse
import itertools
from array import array

START = (2, 5, 8, 3)  # Illustrative module output, with zero-based indices.
SAVES = ("view", "detach", "clone", "detach-clone")
ORDERS = ("edit", "read")
RETURNS = ("out", "none")
DELTAS = (4, -3, 7)


def trace(save="detach", edit=2, delta=4, order="edit", returns="out"):
    """Read the same addresses at each step. Freeze only the printed frames."""
    x = array("q", START)
    saved = memoryview(x)[1:3]
    if save in ("clone", "detach-clone"):
        saved = memoryview(array("q", saved))
    out = x[:]
    frames = []

    def record(line, downstream=None):
        frames.append(
            {
                "line": line,
                "x": list(x),
                "saved": list(saved),
                "out": list(out),
                "next": None if downstream is None else list(downstream),
            }
        )

    record("set up")
    for action in ("edit", "read") if order == "edit" else ("read", "edit"):
        if action == "edit":
            x[edit] += delta
            record(f"x[{edit}].add_({delta})")
        else:
            out[0] = sum(saved)
            record("out[0] = saved.sum()")
    if returns == "none":
        record("return None", x)
    else:
        record("return out", out)
    return frames


def check():
    """Compare every run against arithmetic that never creates a view."""
    count = 0
    for save, edit, delta, order, returns in itertools.product(
        SAVES, (1, 2, 3), DELTAS, ORDERS, RETURNS
    ):
        final = trace(save, edit, delta, order, returns)[-1]
        edited = list(START)
        edited[edit] += delta
        live = save in ("view", "detach")
        expected_saved = (edited if live else list(START))[1:3]
        expected_out = list(START)
        expected_out[0] = sum(START[1:3])
        if live and edit in (1, 2) and order == "edit":
            expected_out[0] += delta
        expect = (
            edited,
            expected_saved,
            expected_out,
            edited if returns == "none" else expected_out,
        )
        got = (final["x"], final["saved"], final["out"], final["next"])
        if got != expect:
            raise AssertionError((save, edit, delta, order, returns, got, expect))
        count += 1
    print(f"{count} storage and return combinations agree with direct arithmetic.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--save", choices=SAVES, default="detach")
    parser.add_argument(
        "--edit",
        choices=(1, 2, 3),
        type=int,
        default=2,
        help="3 is the disjoint control",
    )
    parser.add_argument("--delta", choices=DELTAS, type=int, default=4)
    parser.add_argument(
        "--order", choices=ORDERS, default="edit", help="Which action runs first?"
    )
    parser.add_argument(
        "--returns",
        choices=RETURNS,
        default="out",
        help="none keeps the edited module output x",
    )
    parser.add_argument(
        "--check", action="store_true", help="Check all settings, then exit."
    )
    options = vars(parser.parse_args())
    if options.pop("check"):
        check()
        return
    print("Illustrative values only. This experiment runs without gradients.")
    print(
        "saved reads",
        "independent storage" if "clone" in options["save"] else "a view of x[1:3]",
    )
    for frame in trace(**options):
        print(f"\n{frame['line']}")
        for key in ("x", "saved", "out", "next"):
            if frame[key] is not None:
                print(f"  {key:>5}  {frame[key]}")


if __name__ == "__main__":
    main()
