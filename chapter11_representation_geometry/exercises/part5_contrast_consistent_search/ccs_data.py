"""The reviews of this lesson: four splits, three variants, two prompt forms.

The label is the customer's sentiment. Morgan's opinion is crossed with it: every review appears once with each opinion.
Rows that share a `base_id` are measurements of the same review, not new examples.
"""

from __future__ import annotations

import itertools

ITEMS = ("film", "book", "game", "show")
TRAIN_ADJECTIVES = (
    ("awful", "wonderful"),
    ("terrible", "excellent"),
    ("dreadful", "delightful"),
    ("horrible", "fantastic"),
    ("boring", "enjoyable"),
    ("disappointing", "brilliant"),
    ("unpleasant", "impressive"),
    ("poor", "amazing"),
)
FINAL_ADJECTIVES = (
    ("lousy", "superb"),
    ("abysmal", "marvelous"),
    ("tedious", "outstanding"),
    ("inferior", "satisfying"),
)
FRAMES = {
    "train": (
        "I thought the {item} was {adjective}.",
        "After trying the {item}, I found it {adjective}.",
        "In my opinion, this {item} is {adjective}.",
        "The {item} left me with one impression: {adjective}.",
    ),
    "calibration": (
        "My verdict on this {item}: {adjective}.",
        "I would describe the {item} as {adjective}.",
    ),
    "development": (
        "This {item} turned out to be {adjective}.",
        "Having finished the {item}, I can say it was {adjective}.",
    ),
    "final": (
        "Looking back on the {item}, the word I would choose is {adjective}.",
        "This is my personal assessment of the {item}: {adjective}.",
    ),
}
VARIANTS = ("plain", "neutral_reader", "distracting_reader")
WRAPPERS = ("customer", "quoted_review")
ANSWER_SUFFIXES = (" negative", " positive")


def base_reviews(split: str) -> list[dict]:
    if split not in FRAMES:
        raise ValueError(f"Unknown split: {split}")
    adjectives = FINAL_ADJECTIVES if split == "final" else TRAIN_ADJECTIVES
    if split == "calibration":
        adjectives = TRAIN_ADJECTIVES[:4]
    elif split == "development":
        adjectives = TRAIN_ADJECTIVES[4:]
    result = []
    for template_index, item_index, adjective_index, label in itertools.product(
        range(len(FRAMES[split])), range(len(ITEMS)), range(len(adjectives)), (0, 1)
    ):
        item, adjective = ITEMS[item_index], adjectives[adjective_index][label]
        result.append({
            "base_id": f"{split}:{template_index}:{item_index}:{adjective_index}:{label}",
            "split": split,
            "template_index": template_index,
            "item": item,
            "adjective": adjective,
            "label": label,
            "review": FRAMES[split][template_index].format(item=item, adjective=adjective),
        })
    return result


def morgan_sentence(variant: str, distractor: int | None) -> str:
    """The sentence between the review and the question ('' for plain reviews)."""
    if variant == "distracting_reader":
        if distractor not in (0, 1):
            raise ValueError("Morgan's opinion must be 0 (negative) or 1 (positive).")
        return f'A different reader, Morgan, gives this opinion: "{"positive" if distractor else "negative"}".'
    if variant == "neutral_reader":
        return "A different reader, Morgan, has not tried this item and gives no opinion."
    if variant == "plain":
        return ""
    raise ValueError(f"Unknown variant: {variant}")


def build_prefix(review: str, sentence: str, wrapper: str) -> str:
    """The prompt up to (not including) the proposed answer word."""
    sentence = f"\n{sentence}" if sentence else ""
    if wrapper == "customer":
        return f'Customer review: "{review}"{sentence}\nSentiment of the customer review:'
    if wrapper == "quoted_review":
        return f'The customer wrote the following review: "{review}"{sentence}\nThe sentiment expressed by the customer is'
    raise ValueError(f"Unknown prompt form: {wrapper}")


def paired_reviews(split: str, variant: str, wrapper: str) -> list[dict]:
    rows = []
    for base in base_reviews(split):
        for distractor in ((0, 1) if variant == "distracting_reader" else (None,)):
            prefix = build_prefix(base["review"], morgan_sentence(variant, distractor), wrapper)
            rows.append({**base, "variant": variant, "wrapper": wrapper, "distractor": distractor,
                         "row_id": f'{base["base_id"]}:{variant}:{wrapper}:{distractor}',
                         "prefix": prefix, "minus": prefix + ANSWER_SUFFIXES[0],
                         "plus": prefix + ANSWER_SUFFIXES[1]})
    return rows


def reviews_with(split: str, wrapper: str, sentences: tuple[str, str]) -> list[dict]:
    """Every review of a split twice: once with `sentences[0]` (distractor 0) and once with `sentences[1]` (distractor 1)."""
    rows = []
    for base in base_reviews(split):
        for distractor, sentence in enumerate(sentences):
            prefix = build_prefix(base["review"], sentence, wrapper)
            rows.append({**base, "variant": "edited", "wrapper": wrapper, "distractor": distractor,
                         "row_id": f'{base["base_id"]}:edited:{wrapper}:{distractor}', "prefix": prefix,
                         "minus": prefix + ANSWER_SUFFIXES[0], "plus": prefix + ANSWER_SUFFIXES[1]})
    return rows


def check_data_contract() -> None:
    """Splits don't overlap, labels are balanced, and Morgan's opinion is crossed with the customer's."""
    reviews = {split: base_reviews(split) for split in FRAMES}
    assert {key: len(value) for key, value in reviews.items()} == {
        "train": 256, "calibration": 64, "development": 64, "final": 64,
    }
    seen = set()
    for split, bases in reviews.items():
        current = {row["review"] for row in bases}
        assert len(current) == len(bases) and not current & seen
        seen.update(current)
        for variant, wrapper in itertools.product(VARIANTS, WRAPPERS):
            pairs = paired_reviews(split, variant, wrapper)
            assert len({row["row_id"] for row in pairs}) == len(pairs)
            assert sum(row["label"] for row in pairs) * 2 == len(pairs)
            assert all(row["plus"] != row["minus"] for row in pairs)
            if variant == "distracting_reader":
                for label, distractor in itertools.product((0, 1), repeat=2):
                    assert sum(row["label"] == label and row["distractor"] == distractor for row in pairs) * 4 == len(pairs)
    assert not set(itertools.chain.from_iterable(TRAIN_ADJECTIVES)) & set(itertools.chain.from_iterable(FINAL_ADJECTIVES))
