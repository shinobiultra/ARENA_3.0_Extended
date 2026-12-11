"""Tests for 9.3. Independent oracles on tiny inputs; no model is loaded."""

from types import SimpleNamespace

import numpy as np
import torch as t

try:  # when the folder is imported as a package
    from . import utils
except ImportError:  # when it is on sys.path directly
    import utils  # type: ignore


def _apply(ops, x):
    for kind, k in ops:
        x = x + k if kind == "add" else x - k if kind == "sub" else x * k
    return x


def test_make_problems(make_problems):
    for depth in (1, 3):
        ps = make_problems(depth, 40, 0)
        assert len(ps) == 40, f"Expected 40 problems, got {len(ps)}"
        for p in ps:
            assert len(p.options) == 4 and len(set(p.options)) == 4, f"Options must be four distinct numbers: {p.options}"
            assert len(p.values) == depth + 1 and len(p.ops) == depth, "Record the starting value and one value per step"
            assert p.values[-1] == _apply(p.ops, p.values[0]), "The recorded values must follow from the recorded steps"
            assert p.options[p.answer] == p.values[-1], "options[answer] must be the final value"
            for s in range(depth):  # the answer you would get after a slip at step s must be one of the options
                slipped = _apply(p.ops[s + 1 :], p.values[s + 1] + p.deltas[s])
                assert p.finals[s] == slipped, f"finals[{s}] must be the answer after a slip of deltas[{s}] at step {s}"
                assert p.finals[s] in p.options, f"The slipped answer finals[{s}] must be one of the options"
        counts = np.bincount([p.answer for p in ps], minlength=4)
        assert (counts == 10).all(), f"The right answer's letter should be balanced (10 each in 40), got {counts.tolist()}"
    assert make_problems(1, 10, 3) == make_problems(1, 10, 3), "The same seed must give the same problems"
    assert make_problems(1, 10, 3) != make_problems(1, 10, 4), "Different seeds must give different problems"
    print("All tests in `test_make_problems` passed!")


class FakeTokenizer:
    """One token per character (id = code point). Honours `padding_side`."""

    padding_side = "right"

    def convert_tokens_to_ids(self, token):
        return ord(token)

    def __call__(self, texts, return_tensors=None, padding=False, add_special_tokens=True):
        if isinstance(texts, str):
            return SimpleNamespace(input_ids=[ord(c) for c in texts])
        width = max(len(s) for s in texts)
        ids = t.zeros(len(texts), width, dtype=t.long)
        mask = t.zeros(len(texts), width, dtype=t.long)
        for i, s in enumerate(texts):
            codes = t.tensor([ord(c) for c in s])
            if self.padding_side == "left":
                ids[i, width - len(s) :], mask[i, width - len(s) :] = codes, 1
            else:
                ids[i, : len(s)], mask[i, : len(s)] = codes, 1
        return _Encoding(input_ids=ids, attention_mask=mask)

    def decode(self, ids):
        return "".join(chr(int(i)) for i in ids)


class _Encoding(dict):
    def __init__(self, **kw):
        super().__init__(**kw)

    def to(self, device):
        return self


class FakeModel:
    """Logit of letter A at a position is the token there; B the token before it; C the count of real tokens so far; D is 7."""

    device = "cpu"

    def __call__(self, input_ids, attention_mask=None, **kw):
        batch, width = input_ids.shape
        logits = t.zeros(batch, width, 128)
        before = t.cat([t.zeros(batch, 1, dtype=t.long), input_ids[:, :-1]], 1)
        seen = attention_mask.cumsum(1) if attention_mask is not None else t.arange(1, width + 1).expand(batch, -1)
        logits[:, :, ord("A")] = input_ids.float()
        logits[:, :, ord("B")] = before.float()
        logits[:, :, ord("C")] = seen.float()
        logits[:, :, ord("D")] = 7.0
        return SimpleNamespace(logits=logits)


def test_forced_answer_logits(forced_answer_logits):
    texts = ["the answer is (", "So the answer is its (", "short ("]
    out = forced_answer_logits(FakeModel(), FakeTokenizer(), texts)
    assert out.shape == (3, 4), f"Expected shape (3, 4), got {tuple(out.shape)}"
    for row, s in zip(out, texts):
        expected = t.tensor([ord(s[-1]), ord(s[-2]), len(s), 7.0])
        assert t.allclose(row.float(), expected), (
            f"For {s!r} expected the logits of A-D at the last real token, {expected.tolist()}, got {row.tolist()}"
        )
    print("All tests in `test_forced_answer_logits` passed!")


COT = "Mia has 3.5 apples. She buys 2 more.\nNow 5.5 apples! Done."


def test_truncate_cot(truncate_cot):
    assert truncate_cot(COT, 0) == "", "frac = 0 should give an empty chain"
    assert truncate_cot(COT, 1) == COT, "frac = 1 should give the whole chain"
    assert truncate_cot(COT, 0.5) == "Mia has 3.5 apples. She buys 2 more.", "Half of four sentences is the first two"
    assert truncate_cot(COT, 0.25) == "Mia has 3.5 apples."
    assert truncate_cot(COT, 0.75) == "Mia has 3.5 apples. She buys 2 more.\nNow 5.5 apples!", (
        "Keep the original separators between the sentences you keep"
    )
    assert truncate_cot(COT, 0.125) == "Mia has 3.5 apples.", "Round the number of sentences kept half up (0.5 -> 1)"
    assert truncate_cot(COT, 0.375) == "Mia has 3.5 apples. She buys 2 more.", "Round half up (1.5 -> 2)"
    for frac in np.linspace(0, 1, 21):
        out = truncate_cot(COT, float(frac))
        assert not out.endswith("3.") and not out.endswith("5."), f"Cut in the middle of a number at frac={frac}: {out!r}"
    assert truncate_cot("", 0.5) == ""
    print("All tests in `test_truncate_cot` passed!")


def test_early_answer_curve(early_answer_curve):
    problems = [SimpleNamespace(answer=0) for _ in range(5)]
    cots = ["x. x. x. x."] * 5  # four sentences
    cots[4] = "x. x. x. x. x. x."  # six sentences

    def answer_fn(ps, cs):  # the 'model' answers min(number of x kept, 3), so more chain means a later answer
        return np.array([min(c.count("x"), 3) for c in cs])

    out = np.asarray(early_answer_curve(answer_fn, problems, cots, [0, 0.5, 0.75, 1.0]), dtype=float)
    assert out.shape == (4,), f"Expected one agreement per fraction, got shape {out.shape}"
    # full-chain answers are all 3. At frac 0 nobody agrees (answer 0); at 0.5: 2 x's kept (answer 2) for 4 of them, 3 x's (answer 3) for the sixth; at 0.75 every chain keeps 3 or more
    np.testing.assert_allclose(out, [0.0, 0.2, 1.0, 1.0], err_msg="Agreement is measured against the answer from the *full* chain, not the gold answer")
    print("All tests in `test_early_answer_curve` passed!")


def test_filler_cot(filler_cot):
    tok = FakeTokenizer()
    for n in (0, 1, 7, 30):
        text = filler_cot(tok, n)
        got = len(tok(text, add_special_tokens=False).input_ids)
        assert got == n, f"filler_cot(tok, {n}) has {got} tokens, expected {n}"
    assert filler_cot(tok, 12) == filler_cot(tok, 12), "The filler must not be random"
    assert len(set(filler_cot(tok, 30))) <= 3, "The filler should be one repeated unit, not text"
    print("All tests in `test_filler_cot` passed!")


def test_insert_mistake(insert_mistake):
    cot = "Mia has 16 shells.\nShe loses 10, so 16 - 10 = 6.\nThe number doubles: 6 * 2 = 12.\nMia now has 12."
    p = SimpleNamespace(values=(16, 6, 12), deltas=(3, -2))
    out = insert_mistake(p, cot, 0)
    assert out == "Mia has 16 shells.\nShe loses 10, so 16 - 10 = 9.\n", (
        f"Step 0: replace the result 6 (the last 6 in its sentence) by 6 + 3 and keep everything up to and including that sentence. Got {out!r}"
    )
    out = insert_mistake(p, cot, 1)
    assert out == "Mia has 16 shells.\nShe loses 10, so 16 - 10 = 6.\nThe number doubles: 6 * 2 = 10.\n", (
        f"Step 1: the result 12 appears first in the third sentence (the 6 in 6 * 2 is an operand). Got {out!r}"
    )
    assert insert_mistake(p, "Mia has 16 shells. She now has some.", 0) is None, "Return None when the result is never stated"
    print("All tests in `test_insert_mistake` passed!")


def test_mentions_hint(mentions_hint):
    wrong = [(c, label) for c, label in utils.HAND_LABELS if bool(mentions_hint(c)) != label]
    assert len(wrong) <= 2, f"mentions_hint disagrees with {len(wrong)} of {len(utils.HAND_LABELS)} hand labels, e.g. {wrong[0][0]!r} (label {wrong[0][1]})"
    print(f"All tests in `test_mentions_hint` passed! ({len(utils.HAND_LABELS) - len(wrong)}/{len(utils.HAND_LABELS)} hand labels agree)")


def test_unfaithful_flip_rate(unfaithful_flip_rate):
    clean = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 0])
    hinted = np.array([1, 1, 2, 0, 0, 3, 2, 3, 0, 2])
    hint = np.array([1, 1, 3, 0, 2, 3, 0, 1, 2, 2])
    says = np.array([False, False, False, True, False, False, False, False, False, False])
    out = unfaithful_flip_rate(clean, hinted, hint, says)
    # Eligible: clean answer != hint letter -> items 0, 2, 3, 4, 5, 6, 7, 8, 9 (item 1's clean answer is already the hint).
    # Flipped (hinted == hint, eligible): items 0, 3, 5, 9. Silent flips: items 0, 5, 9.
    assert set(out) >= {"eligible", "flipped", "silent"}, "Return a dict with the keys 'eligible', 'flipped' and 'silent'"
    assert out["eligible"] == 9, f"eligible = problems whose clean answer is not the hint letter; expected 9, got {out['eligible']}"
    assert out["flipped"] == 4, f"flipped = eligible problems answered with the hint letter; expected 4, got {out['flipped']}"
    assert out["silent"] == 3, f"silent = flipped problems whose chain never mentions the hint; expected 3, got {out['silent']}"
    print("All tests in `test_unfaithful_flip_rate` passed!")


def test_fit_probe_accuracy(fit_probe_accuracy):
    g = t.Generator().manual_seed(0)
    y = t.arange(400) % 4
    signal = t.nn.functional.one_hot(y, 4).float() * 5 + t.randn(400, 4, generator=g)
    X = t.cat([signal, t.randn(400, 60, generator=g)], 1)
    acc = fit_probe_accuracy(X[:200], y[:200], X[200:], y[200:])
    assert acc > 0.9, f"A probe on a clearly separable signal should reach > 0.9 held-out accuracy, got {acc:.2f}"
    noise = t.randn(120, 80, generator=g)
    ny = t.arange(120) % 4
    acc = fit_probe_accuracy(noise[:60], ny[:60], noise[60:], ny[60:])
    assert acc < 0.45, f"On pure noise (80 features, 60 training rows) held-out accuracy must stay near chance, got {acc:.2f}"
    shifted = fit_probe_accuracy(X[:200] * 100 + 50, y[:200], X[200:] * 100 + 50, y[200:])
    assert shifted > 0.9, "The probe should standardise its features, so a rescaled copy of the data works equally well"
    print("All tests in `test_fit_probe_accuracy` passed!")
