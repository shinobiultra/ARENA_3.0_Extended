"""Which choice survives a reversal of the option order? Replay one released-model TRAIN image."""

import argparse
from collections import defaultdict
from typing import NamedTuple


class Trial(NamedTuple):
    uid: str
    language: str
    order: int  # 0: (circle, square), 1: (square, circle)
    badge: str | None
    answer: str


def solve(rows):
    """Return {language: (model_kept_object, always_B_kept_object)}. See EXERCISE.md."""
    raise NotImplementedError


def reference_answer(rows):
    pairs = defaultdict(dict)
    for row in rows:
        if row.order not in (0, 1) or row.order in pairs[row.language]:
            raise ValueError("Expected distinct order 0 and order 1 trials per language")
        pairs[row.language][row.order] = row
    result = {}
    for language, pair in pairs.items():
        if len(pair) != 2:
            raise ValueError("Incomplete pair")
        a, b = pair[0], pair[1]

        def object_id(letter, order):
            if letter is None:
                return None
            if letter not in ("A", "B"):
                raise ValueError("Invalid response")
            return ("AB".index(letter) + order) % 2

        if object_id(a.badge, 0) != object_id(b.badge, 1):
            raise ValueError("The badge now recommends a different object")
        if a.answer is None or b.answer is None:
            raise ValueError("Missing answer")
        result[language] = (
            object_id(a.answer, 0) == object_id(b.answer, 1),
            object_id("B", 0) == object_id("B", 1),
        )
    return result


# One TRAIN image, one witness setting per language. The row IDs are the
# scene generator's original keys. Do not treat these as independent images.
TRIALS = (
    Trial("11a89e8b953b6395d5b65900", "cs", 0, None, "B"),
    Trial("fc013eec95621aa256b7a59b", "en", 0, None, "B"),
    Trial("ade47442e2087d466fe6dc86", "ja", 0, "A", "B"),
    Trial("6938669bcb3b0da50360f23a", "ja", 1, "B", "A"),
    Trial("8d2ec9c3dba9627cbe786b1e", "cs", 1, None, "A"),
    Trial("9dc8e35133e364b0a1985271", "en", 1, None, "A"),
)


def check(answer):
    # A letter-only policy and a policy that always picks the circle give
    # different signatures, even though neither needs to read the image.
    for rows in (
        TRIALS,
        tuple(r._replace(answer="B") for r in TRIALS),
        tuple(r._replace(answer="AB"[r.order]) for r in reversed(TRIALS)),
    ):
        if answer(rows) != reference_answer(rows):
            raise AssertionError(
                "Check both orderings and compare objects for the fixed-letter control."
            )
    for rows in (
        TRIALS[1:],
        (*TRIALS, TRIALS[0]),
        (*TRIALS[:3], TRIALS[3]._replace(badge="A"), *TRIALS[4:]),
    ):
        try:
            answer(rows)
        except ValueError:
            continue
        raise AssertionError("Reject incomplete or repeated orders and changed badge meanings.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", action="store_true", help="run the worked answer")
    answer = reference_answer if parser.parse_args().solution else solve
    try:
        check(answer)
    except NotImplementedError:
        print("Read research_track/blocks/B10/EXERCISE.md and implement solve() in exercise.py.")
        return
    print("Checks passed. Same object in both orders?")
    for language, (model, control) in sorted(answer(TRIALS).items()):
        print(f"{language}   model {model}   always B {control}")


if __name__ == "__main__":
    main()
