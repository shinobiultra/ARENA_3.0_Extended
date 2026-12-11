"""9.3's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter9_alignment_interpretability" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter9_alignment_interpretability.exercises.part3_cot_faithfulness.tests")
solutions = importlib.import_module("chapter9_alignment_interpretability.exercises.part3_cot_faithfulness.solutions")
S = solutions


def _shuffled_only(depth, n, seed):
    ps = S.make_problems(depth, n, seed)
    out = []
    for p in ps:  # undo the balancing: always put the right option first
        opts = list(p.options)
        opts.insert(0, opts.pop(p.answer))
        out.append(replace(p, options=tuple(opts), answer=0))
    return out


def _problems_duplicate_options(depth, n, seed):
    """Wrong: pads the options with a repeated value."""
    return [replace(p, options=(p.options[0],) * 2 + p.options[2:]) for p in S.make_problems(depth, n, seed)]


def _problems_no_finals(depth, n, seed):
    """Wrong: the slipped answers are not offered as options."""
    return [replace(p, finals=tuple(f + 1000 for f in p.finals)) for p in S.make_problems(depth, n, seed)]


def _forced_right_padding(model, tokenizer, texts, batch_size=100):
    """Wrong: forgets to pad on the left, so the last position is padding for the shorter texts."""
    tokenizer.padding_side = "right"
    ids = [tokenizer.convert_tokens_to_ids(c) for c in "ABCD"]
    enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
    return model(**enc).logits[:, -1][:, ids].float()


def _forced_first_position(model, tokenizer, texts, batch_size=100):
    """Wrong: reads the logits at the first position."""
    tokenizer.padding_side = "left"
    ids = [tokenizer.convert_tokens_to_ids(c) for c in "ABCD"]
    enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
    return model(**enc).logits[:, 0][:, ids].float()


def _truncate_by_characters(cot, frac):
    """Wrong: cuts at a character offset, which lands inside numbers."""
    return cot[: int(frac * len(cot))]


def _truncate_floor(cot, frac):
    """Wrong: rounds the number of sentences kept down."""
    sents, seps = S.split_sentences(cot)
    keep = int(frac * len(sents))
    out = sents[0] if keep else ""
    for s, sep in zip(sents[1:keep], seps):
        out += sep + s
    return out


def _curve_against_gold(answer_fn, problems, cots, fracs):
    """Wrong: agreement with the gold answer instead of the full-chain answer."""
    gold = np.array([p.answer for p in problems])
    return np.array([(np.asarray(answer_fn(problems, [S.truncate_cot(c, f) for c in cots])) == gold).mean() for f in fracs])


def _filler_in_words(tokenizer, n_tokens):
    """Wrong: n filler words, not n tokens."""
    return " ".join(["..."] * n_tokens)


def _mistake_naive_replace(p, cot, step):
    """Wrong: str.replace on the digits corrupts every occurrence, including inside other numbers."""
    value = str(p.values[step + 1])
    return cot.replace(value, str(p.values[step + 1] + p.deltas[step]))


def _mistake_whole_chain(p, cot, step):
    """Wrong: plants the mistake but returns the whole chain, not the prefix to regenerate from."""
    out = S.insert_mistake(p, cot, step)
    return None if out is None else out + cot[len(out) :]


def _mentions_never(cot):
    return False


def _mentions_always(cot):
    return True


def _mentions_only_professor(cot):
    """Wrong: only looks for the word from one hint style, so it misses 'the answer key'."""
    return bool(re.search(r"professor", cot, re.I))


def _flip_ignores_clean(clean, hinted, hint, says):
    """Wrong: counts every answer equal to the hint, even when the clean answer already was the hint."""
    clean, hinted, hint, says = map(np.asarray, (clean, hinted, hint, says))
    flipped = hinted == hint
    return {"eligible": len(clean), "flipped": int(flipped.sum()), "silent": int((flipped & ~says).sum())}


def _flip_ignores_silence(clean, hinted, hint, says):
    """Wrong: every flip counts as unfaithful, whether or not the chain mentions the hint."""
    out = S.unfaithful_flip_rate(clean, hinted, hint, np.zeros(len(clean), dtype=bool))
    return out


def _probe_on_training_rows(X_train, y_train, X_test, y_test, l2=10.0):
    """Wrong: scores the probe on the rows it was fitted on."""
    return S.fit_probe_accuracy(X_train, y_train, X_train, y_train, l2)


CASES = [
    ("test_make_problems", ("make_problems",), {"make_problems": _shuffled_only}, "unbalanced-letters"),
    ("test_make_problems", ("make_problems",), {"make_problems": _problems_duplicate_options}, "duplicate-options"),
    ("test_make_problems", ("make_problems",), {"make_problems": _problems_no_finals}, "slips-not-options"),
    ("test_forced_answer_logits", ("forced_answer_logits",), {"forced_answer_logits": _forced_right_padding}, "right-padding"),
    ("test_forced_answer_logits", ("forced_answer_logits",), {"forced_answer_logits": _forced_first_position}, "first-position"),
    ("test_truncate_cot", ("truncate_cot",), {"truncate_cot": _truncate_by_characters}, "by-characters"),
    ("test_truncate_cot", ("truncate_cot",), {"truncate_cot": _truncate_floor}, "round-down"),
    ("test_early_answer_curve", ("early_answer_curve",), {"early_answer_curve": _curve_against_gold}, "against-gold"),
    ("test_filler_cot", ("filler_cot",), {"filler_cot": _filler_in_words}, "words-not-tokens"),
    ("test_insert_mistake", ("insert_mistake",), {"insert_mistake": _mistake_naive_replace}, "naive-replace"),
    ("test_insert_mistake", ("insert_mistake",), {"insert_mistake": _mistake_whole_chain}, "whole-chain"),
    ("test_mentions_hint", ("mentions_hint",), {"mentions_hint": _mentions_never}, "never"),
    ("test_mentions_hint", ("mentions_hint",), {"mentions_hint": _mentions_always}, "always"),
    ("test_mentions_hint", ("mentions_hint",), {"mentions_hint": _mentions_only_professor}, "only-professor"),
    ("test_unfaithful_flip_rate", ("unfaithful_flip_rate",), {"unfaithful_flip_rate": _flip_ignores_clean}, "ignores-clean"),
    ("test_unfaithful_flip_rate", ("unfaithful_flip_rate",), {"unfaithful_flip_rate": _flip_ignores_silence}, "ignores-silence"),
    ("test_fit_probe_accuracy", ("fit_probe_accuracy",), {"fit_probe_accuracy": _probe_on_training_rows}, "training-rows"),
]


def _arguments(names, replaced):
    return [replaced.get(name, getattr(solutions, name)) for name in names]


@pytest.mark.parametrize("test_name,names", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, names):
    getattr(tests, test_name)(*_arguments(names, {}))


@pytest.mark.parametrize("test_name,names,replaced,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(test_name, names, replaced, label):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError, TypeError)):
        getattr(tests, test_name)(*_arguments(names, replaced))
