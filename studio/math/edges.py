"""Which cells did you actually patch? An offline pixel-count exercise.

Run    python edges.py
Try    python edges.py square --shift 1 --grid
Check  python edges.py --check

No weights, downloads or packages. Compare with the interactive page in this
folder. Coordinates start at zero. Change the sample rule to explore other
fixed selections. A patch here is a group of pixels, not a model intervention.
"""

import argparse

SIDE = 32
SPAN = 4
N = SIDE // SPAN
BUDGET = 12


def mask(shape, shift):
    """Return edited pixel coordinates. Test pixel centers in half-pixel units."""
    if shape not in ("circle", "square") or shift not in (0, 1):
        raise ValueError("use circle or square and shift 0 or 1")
    changed = set()
    for y in range(SIDE):
        for x in range(SIDE):
            dx = 2 * x + 1 - SIDE - 2 * shift
            dy = 2 * y + 1 - SIDE
            inside = dx * dx + dy * dy <= 15**2 if shape == "circle" else max(abs(dx), abs(dy)) <= 14
            if inside:
                changed.add((x, y))
    return changed


def positions(changed):
    """Count changed pixels per cell. Which comparisons fix the number of cells?"""
    counts = [0] * (N * N)
    for x, y in changed:
        counts[(y // SPAN) * N + x // SPAN] += 1
    touched = {i for i, count in enumerate(counts) if count > 0}
    eligible = {i for i in touched if 2 * counts[i] >= SPAN**2}

    # Leave one full cell between the control and the edit, including diagonals.
    far = set()
    for i in range(N * N):
        y, x = divmod(i, N)
        if all(max(abs(y - j // N), abs(x - j % N)) > 1 for j in touched):
            far.add(i)

    def choose(pool, size):
        # A fixed ordering, unrelated to the pixel counts. No random seed needed.
        if len(pool) < size:
            raise ValueError("not enough cells for the requested comparison")
        return set(sorted(pool, key=lambda i: (17 * i + 11) % (N * N))[:size])

    return counts, {
        "sample": choose(eligible, BUDGET),
        "eligible": eligible,
        "touch": touched,
        "far": choose(far, len(touched)),
        "plus": eligible | choose(far, len(touched) - len(eligible)),
        "empty": set(),
    }


def name(i):
    return chr(ord("A") + i % N) + str(i // N + 1)


def window(x, rounded):
    """Which window on a 14-pixel strip contains zero-based pixel x?"""
    edges = [0, 5, 9, 14] if rounded else [0, 4, 8, 12]
    for i, (start, stop) in enumerate(zip(edges, edges[1:])):
        if start <= x < stop:
            return "ABC"[i]
    return "none"


def check():
    """A second count by explicit box intersection, plus the negative controls."""
    if not __debug__:
        raise SystemExit("Run without -O so the checks can verify your results.")
    for shape in ("circle", "square"):
        for shift in (0, 1):
            changed = mask(shape, shift)
            counts, sets = positions(changed)
            boxes = []
            for row in range(N):
                for col in range(N):
                    boxes.append({(col * SPAN + u, row * SPAN + v) for u in range(SPAN) for v in range(SPAN)})
            assert counts == [len(b & changed) for b in boxes]
            assert all(i in sets["eligible"] for i in sets["sample"])
            assert len(sets["sample"]) == 12
            assert len(sets["touch"]) == len(sets["plus"]) == len(sets["far"])
            assert sets["eligible"] <= sets["touch"]
            assert sets["eligible"] <= sets["plus"]
            assert sum(counts[i] for i in sets["touch"]) == len(changed)
            assert not any(counts[i] for i in sets["far"] | sets["empty"])
            assert sum(counts[i] for i in sets["plus"]) == sum(counts[i] for i in sets["eligible"])
            if shift == 1:
                assert counts[26] == 8 and 26 in sets["eligible"]
    assert positions(mask("circle", 0))[0][18] == 3
    assert positions(mask("square", 0))[0][18] == 9
    assert (window(8, True), window(8, False)) == ("B", "C")
    assert window(13, False) == "none"
    print("All four masks, both matched controls and the window boundaries passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", nargs="?", choices=["circle", "square"], default="circle")
    parser.add_argument("--shift", type=int, choices=[0, 1], default=0)
    parser.add_argument("--grid", action="store_true", help="print changed pixel counts in each cell")
    parser.add_argument("--check", action="store_true", help="verify the examples and exit")
    args = parser.parse_args()
    if args.check:
        check()
        return
    changed = mask(args.shape, args.shift)
    counts, sets = positions(changed)
    print(f"{args.shape}, shift {args.shift} px. Each cell has {SPAN**2} pixels.")
    if args.grid:
        print("    A  B  C  D  E  F  G  H")
        for r in range(N):
            print(r + 1, " ".join(f"{n:2}" for n in counts[r * N : (r + 1) * N]))
    print("rule      cells   edited pixels covered")
    for rule, chosen in sets.items():
        covered = sum(counts[i] for i in chosen)
        print(f"{rule:10}{len(chosen):3}    {covered:3}/{len(changed)}  {covered / len(changed):6.1%}")
    for label, ids in [("Eligible cells left out of sample", sets["eligible"] - sets["sample"]),
                       ("Touched below half", sets["touch"] - sets["eligible"])]:
        print(label, ", ".join(name(i) for i in sorted(ids)) or "none")
    print("14-pixel strip, pixel 8. Rounded grid", window(8, True), "• actual window", window(8, False))


if __name__ == "__main__":
    main()
