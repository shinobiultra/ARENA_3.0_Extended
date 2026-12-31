"""Can the order of video and audio blocks alone favor one direction of attention?

V_i is one video frame. Its timestamp equals that of the first token of audio block A_i.
Vision tokens can read each other within a frame. Across blocks, a query can read only
earlier blocks. Count each allowed source → reader block pair once, whatever its length.
The final question can read both streams and is outside this comparison.
"""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from math import isfinite


def opportunities(frames: int, *, audio_first: bool = False):
    """Return block order and allowed (source frame, reader frame) pairs for V → A and A → V."""
    if frames < 1:
        raise ValueError("Use at least one frame.")
    order = "AV" if audio_first else "VA"
    blocks = [(kind, i) for i in range(1, frames + 1) for kind in order]
    va, av = set(), set()
    for (source, i), (reader, j) in combinations(blocks, 2):
        if source != reader:
            pairs = va if source == "V" else av
            pairs.add((i, j))
    return blocks, va, av


def compare(frames: int, *, audio_first: bool = False) -> None:
    blocks, va, av = opportunities(frames, audio_first=audio_first)
    if audio_first:
        print("Hypothetical order with audio first in each frame")
    print(*(f"{kind}{i}" for kind, i in blocks), "question")
    print("Video frame V1 and the start of audio block A1 share a timestamp.")
    print("Arrows run from source (key) to reader (query).")
    for arrow, pairs in (("V1 → A1", va), ("A1 → V1", av)):
        print(arrow, "allowed" if (1, 1) in pairs else "masked")

    # Pair V_i → A_j with A_i → V_j at the same two frame indices.
    matched = {(i, j) for i, j in va & av if i < j}
    video = Counter(j - i for i, j in va)
    audio = Counter(j - i for i, j in av)
    common = Counter(j - i for i, j in matched)
    print("Match Vi → Aj with Ai → Vj only when i < j. This excludes the same frame.")
    print(f"Allowed block pairs out of {frames**2} per direction")
    print("Frame lag    V → A    A → V    matched per direction")
    for lag in range(frames):
        print(f"{lag:9} {video[lag]:8} {audio[lag]:8} {common[lag]:8}")
    print(f"Total     {len(va):8} {len(av):8} {len(matched):8}")
    if matched:
        print("Compare V1 → A2 with A1 → V2. Same frame lag, different distances in the sequence.")
    else:
        print("No positive lag remains. There is no matched comparison.")
    print("The mask tells you what a query can read. Which inputs affect the answer is still open.")


def gaps(va11: float, va12: float, va22: float, av12: float) -> tuple[float, float]:
    """W30 signed differences on the V1 A1 V2 A2 grid, after the masked nulls pass.

    Inputs are the four allowed single-patch effects. Keep the denominator fixed
    when dropping the same-segment routes. This is not a joint intervention.
    """
    delayed = (va12 - av12) / 4
    return delayed + (va11 + va22) / 4, delayed


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=2, help="Try 1, 2 or 4 frames.")
    parser.add_argument("--audio-first", action="store_true", help="Swap each V, A pair.")
    parser.add_argument(
        "--effects",
        type=float,
        nargs=4,
        metavar=("V1_A1", "V1_A2", "V2_A2", "A1_V2"),
        help="W30 signed logit changes, assuming zero effect for every masked route.",
    )
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("Use at least one frame.")
    if args.effects is not None:
        if args.frames != 2 or args.audio_first or not all(map(isfinite, args.effects)):
            parser.error(
                "Use four finite effects with two video-first segments. See --help for the order."
            )
        raw, delayed = gaps(*args.effects)
        print("Signed gaps (vision → audio minus audio → vision), each divided by four")
        print(f"All routes {raw:+g}    Delayed routes {delayed:+g}")
        print("Compare absolute sizes. At the noise floor, leave the forecast unresolved.")
        return
    compare(args.frames, audio_first=args.audio_first)


if __name__ == "__main__":
    main()
