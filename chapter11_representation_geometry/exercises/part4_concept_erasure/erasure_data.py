"""Predeclared name-role and unrelated-object prompts for concept erasure.

Only train/development may be used to choose a site or covariance regularizer.
Final templates and all rows are defined before the first native model run.

This file also holds the frozen evaluation recipe (sites, regularizer, random draws) and the native GPT-2
plumbing; the erasure methods themselves are written in the lesson.
"""
from __future__ import annotations

import torch as t
from chapter11_representation_geometry.exercises.part3_causal_abstraction_das.das_native import (  # noqa: F401
    NativeCache, capture_native, continue_native, full_forward_intervention,
)
from chapter11_representation_geometry.exercises.part3_causal_abstraction_das.run_native_development import (  # noqa: F401
    weight_digest,
)

# Frozen recipe. Both sites and both covariance settings are kept; none is chosen on final behaviour.
SITES = ((6, "subject"), (9, "end"))
SHRINKAGE = 0.01
PROBE_L2 = 0.001
PROBE_STEPS = 150
SVD_ATOL = 1e-10
RANDOM_DRAWS = 16
RANDOM_SEED_STARTS = (1000, 2000)
FINAL_ROLE_ROWS = 288
FINAL_OBJECT_ROWS = 384
CONDITIONS_PER_SITE = 5 + 3 * RANDOM_DRAWS


def condition_names():
    base = ["No intervention", "Probe coefficient", "Orthogonal covariance", "LEACE empirical", "LEACE shrinkage .01"]
    return base + [f"{family}/draw{draw:02d}" for family in ("Random rank one", "Matched empirical", "Matched shrinkage")
                   for draw in range(RANDOM_DRAWS)]


@t.no_grad()
def forward_with_edits(model, cache, indices, edits, capture=(), logits=True):
    """Run the native blocks with one residual vector edited at each named site.

    `edits` maps a site `(layer, "subject" | "end")` to a function that takes the incoming float64 vectors at that
    site, one per row, and returns their replacements. Sites are visited in block order, so a later site sees the
    activations that earlier edits produced. `capture` names sites whose incoming (pre-edit) vectors are returned.
    With `logits=False` the forward stops after the last named site. Otherwise every remaining block, the final
    layer norm and the full-vocabulary head still run.
    """
    sites = set(edits) | set(capture)
    first, last = min(layer for layer, _ in sites), max(layer for layer, _ in sites)
    hidden = cache.hidden[first][indices].clone()
    rows, captured = t.arange(len(indices)), {}
    for layer in range(first, len(model.transformer.h) if logits else last + 1):
        for site in sorted(s for s in sites if s[0] == layer):
            position = cache.positions(site[1])[indices]
            incoming = hidden[rows, position]
            if site in capture:
                captured[site] = incoming.clone()
            if site in edits:
                hidden[rows, position] = edits[site](incoming.double()).to(hidden.dtype)
        if not logits and layer == last:
            return None, captured
        hidden = model.transformer.h[layer](
            hidden, None, cache.causal_mask[indices], None, encoder_attention_mask=None, use_cache=False,
            position_ids=cache.tokens["position_ids"][indices],
        )
    return model.lm_head(model.transformer.ln_f(hidden)[:, -1]), captured

MODEL_ID = "gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
NAMES = ("Mary", "John", "Tom", "James", "Sarah", "Daniel", "David", "Emily",
         "Michael", "Robert", "Lisa", "Alice", "Anne", "Paul", "Mark", "Susan",
         "Emma", "Jake", "Lucy", "Henry", "Peter", "Mike", "Anna", "Joe")
# These sentence frames differ from the final templates in 11.2 and 11.3.
MAIN_TEMPLATES = {
    "train": (
        "At the station, {a} met {b}, and {subject} handed a ticket to",
        "At the office, {a} met {b}, and {subject} passed a note to",
        "At the park, {a} met {b}, and {subject} handed a bottle to",
        "At the shop, {a} met {b}, and {subject} passed a bag to",
    ),
    "probe_train": (
        "After work, {a} talked with {b}, and {subject} gave a coin to",
        "After dinner, {a} talked with {b}, and {subject} gave a cup to",
        "Before class, {a} talked with {b}, and {subject} gave a pencil to",
        "Before breakfast, {a} talked with {b}, and {subject} gave a plate to",
    ),
    "development": (
        "During lunch, {a} spoke with {b}, and {subject} handed a letter to",
        "During a meeting, {a} spoke with {b}, and {subject} passed a folder to",
    ),
    "final": (
        "Outside the theater, {a} spoke to {b}. Afterwards, {subject} handed a key to",
        "Outside the hotel, {a} spoke to {b}. Afterwards, {subject} passed a parcel to",
        "Outside the hospital, {a} spoke to {b}. Afterwards, {subject} handed a card to",
    ),
}
# Side task: say which object was just mentioned. It does not depend on who the repeated subject is,
# and native GPT-2 gets at least 80% of these frames right.
SIDE_TEMPLATES = {
    "train": ("{a} and {b} had a {object}. Then {subject} put away the",),
    "probe_train": ("{a} and {b} bought a {object}. Then {subject} moved the",),
    "development": ("{a} and {b} found a {object}. Then {subject} picked up the",),
    "final": ("{a} and {b} saw a {object}. Later, {subject} picked up the",),
}
OBJECTS = ("book", "ball", "map", "pen")
SPLITS = {"train": (16, (1, 3, 5, 7)), "probe_train": (20, (4, 9)), "development": (20, (2, 7)), "final": (24, (5, 11))}


def prompt_rows(split: str, task: str = "role") -> list[dict]:
    if split not in SPLITS or task not in {"role", "object"}:
        raise ValueError("Choose a declared split and role or object task.")
    count, offsets = SPLITS[split]
    rows = []
    templates = MAIN_TEMPLATES[split] if task == "role" else SIDE_TEMPLATES[split]
    for first in range(count):
        for offset in offsets:
            a, b = NAMES[first], NAMES[(first + offset) % count]
            for template_id, template in enumerate(templates):
                for role in (0, 1):
                    for obj in ((None,) if task == "role" else OBJECTS):
                        subject = (a, b)[role]
                        prompt = template.format(a=a, b=b, subject=subject, object=obj)
                        # The subject after the introduction is always the final occurrence of that name.
                        start = prompt.rfind(subject)
                        rows.append(dict(id=f"{split}/{task}/{first}/{offset}/{template_id}/{role}/{obj}",
                                         prompt=prompt, span=(start, start + len(subject)), a=a, b=b,
                                         role=role, object=obj, task=task, template=template_id,
                                         answer=(b, a)[role] if task == "role" else obj,
                                         new_name=first >= 16 or (first + offset) % count >= 16))
    return rows


def answer_token_ids(tokenizer, rows):
    names = set(NAMES) | set(OBJECTS)
    mapping = {}
    for name in sorted(names):
        ids = tokenizer.encode(" " + name, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"The prescribed answer {name!r} is not a single token: {ids}")
        mapping[name] = ids[0]
    return mapping


PILE_ID = "NeelNanda/pile-10k"
PILE_REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
PILE_DOCUMENTS = 100
PILE_TOKENS = 32  # each document is cut to its first 32 tokens; the 33rd token is the actual next token


def pile_rows(tokenizer, documents: int = PILE_DOCUMENTS, tokens: int = PILE_TOKENS) -> list[dict]:
    """Neutral web text: the first `tokens` tokens of the first `documents` suitable Pile documents.

    The "subject" site of these rows is the token in the middle of the window and the "end" site is the last token.
    """
    import re

    from datasets import load_dataset

    rows = []
    for index, record in enumerate(load_dataset(PILE_ID, revision=PILE_REVISION, split="train")):
        text = re.sub(r"\s+", " ", record["text"]).strip()
        if len(text) < 300 or not text.isascii():
            continue
        encoding = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        ids, offsets = encoding["input_ids"], encoding["offset_mapping"]
        if len(ids) <= tokens:
            continue
        prompt = text[: offsets[tokens - 1][1]]
        if tokenizer.encode(prompt, add_special_tokens=False) != ids[:tokens]:
            continue  # a cut that would tokenize differently
        rows.append(dict(id=f"pile/{index}", prompt=prompt, span=tuple(offsets[tokens // 2]), role=0, task="pile",
                         answer_id=ids[tokens]))
        if len(rows) == documents:
            return rows
    raise ValueError("Not enough suitable documents.")
