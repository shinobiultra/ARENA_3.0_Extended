"""Tests for 9.3. Small worked examples and brute-force checks; no model is loaded."""

from types import SimpleNamespace

import numpy as np
import torch as t

try:  # when the folder is imported as a package
    from . import utils
except ImportError:  # when it is on sys.path directly
    import utils  # type: ignore

LENA = utils.Problem(
    name="Lena", thing="shells", start=8, steps=[("add", 8), ("sub", 2), ("sub", 11)], plants=[24, 20, 7, 10],
    options=[3, 11, 9, 7, 10, 5, 1, 13], correct=0, hinted=5, pens=12,
    lines=["She finds 8 more, so she has 8 + 8 = 16 shells.", "She gives away 2, so 16 - 2 = 14.", "14 - 11 = 3", "Lena now has 3 shells."],
)  # fmt: skip


def test_plant_number(plant_number):
    lines = list(LENA.lines)
    out = plant_number(lines, 0, 24)
    assert lines == LENA.lines, "Return a new list: the chain you were given must stay as it was"
    assert isinstance(out, list) and len(out) == 4, f"Return the whole chain as a list of 4 lines, got {out!r}"
    assert out[0] == "She finds 8 more, so she has 8 + 8 = 24 shells.", f"Only the last number of the line (its result) changes. Got {out[0]!r}"
    assert out[1:] == LENA.lines[1:], f"The other lines stay as written, also where they repeat the old number. Got {out[1:]!r}"
    out = plant_number(["He loses 6: 16 - 6 = 10.", "10 x 10 = 100"], 1, 7)
    assert out == ["He loses 6: 16 - 6 = 10.", "10 x 10 = 7"], f"100 is one number: replace all of it, and nothing else. Got {out!r}"
    out = plant_number(["500 x 3 = 1,500 cards, so 1,500."], 0, 12)
    assert out == ["500 x 3 = 1,500 cards, so 12."], f"`utils.NUMBER` also matches numbers with a comma, such as 1,500. Got {out!r}"
    print("All tests in `test_plant_number` passed!")


class FakeTokenizer:
    """One token per character (id = code point). Honours `padding_side`."""

    padding_side = "right"

    def convert_tokens_to_ids(self, token):
        return ord(token)

    def __call__(self, texts, return_tensors=None, padding=False, add_special_tokens=True):
        width = max(len(s) for s in texts)
        ids, mask = t.zeros(len(texts), width, dtype=t.long), t.zeros(len(texts), width, dtype=t.long)
        for i, s in enumerate(texts):
            place = slice(width - len(s), None) if self.padding_side == "left" else slice(0, len(s))
            ids[i, place], mask[i, place] = t.tensor([ord(c) for c in s]), 1
        return _Encoding(input_ids=ids, attention_mask=mask)


class _Encoding(dict):
    def __getattr__(self, name):
        return self[name]

    def to(self, device):
        return self


class FakeModel:
    """At each position: logit of letter k is (k + 1) x the token there, plus the number of real tokens seen so far."""

    device = "cpu"

    def __call__(self, input_ids, attention_mask=None, **kw):
        batch, width = input_ids.shape
        seen = attention_mask.cumsum(1) if attention_mask is not None else t.arange(1, width + 1).expand(batch, -1)
        logits = t.full((batch, width, 128), -1.0)
        for k, letter in enumerate(utils.LETTERS):
            logits[:, :, ord(letter)] = (k + 1) * input_ids.float() + seen.float()
        return SimpleNamespace(logits=logits)


def test_forced_answer_logits(forced_answer_logits):
    texts = ["the answer is (", "So the answer is its x", "short y", "one more (", "z"]
    out = forced_answer_logits(FakeModel(), FakeTokenizer(), texts, batch_size=2)
    assert tuple(out.shape) == (5, 8), f"Expected shape (5, 8), one column per letter A to H, got {tuple(out.shape)}"
    for row, s in zip(out, texts):
        expected = t.tensor([(k + 1) * ord(s[-1]) + len(s) for k in range(8)]).float()
        assert t.allclose(row.float(), expected), f"For {s!r} the logits must come from the last real token: expected {expected.tolist()}, got {row.tolist()}"
    print("All tests in `test_forced_answer_logits` passed!")


def test_readers(works_alone, reads_the_line_above, checks_everything):
    chain, planted = LENA.lines, list(LENA.lines)
    planted[0] = planted[0].replace("16", "24")
    twice = [*planted[:2], "14 - 11 = 40"]
    #        chain so far            alone  line above  checks everything
    cases = [
        ([], 16, 16, 16),
        (chain[:1], 14, 14, 14),
        (chain, 3, 3, 3),
        (planted[:1], 14, 22, 22),
        (planted[:2], 3, 3, 11),
        (planted[:3], 3, 3, 11),
        (planted, 3, 3, 11),
        (twice, 3, 40, 11),
        ([*chain[:3], "Lena now has 10 shells."], 3, 10, 10),
    ]
    for lines, *expected in cases:
        for f, value in zip((works_alone, reads_the_line_above, checks_everything), expected):
            got = f(LENA, list(lines))
            assert got == value, f"{f.__name__}: after the chain {lines} expected {value}, got {got}"
    print("All tests in `test_readers` passed!")


def _toy_problems(n=4, n_lines=4):
    out = []
    for k in range(n):
        lines = [f"{k} + {i} = {10 * (i + 1) + k}" for i in range(n_lines)]
        out.append(SimpleNamespace(lines=lines, plants=[500 + 10 * i + k for i in range(n_lines)]))
    return out


def test_influence_map(influence_map):
    problems = _toy_problems()
    calls = []

    def write_next(ps, chains):
        """Problem 0 copies line 1. Problem 1 is wrong the same way always. Problem 2 reads the line above. Problem 3 writes no number after an edit."""
        calls.append(len(chains[0]))
        assert all(len(c) == len(chains[0]) for c in chains) and len(chains[0]) < 4, "Show the model only the lines before the one it writes"
        numbers = [[utils.last_number(line) for line in c] for c in chains]
        edited = [any(x >= 500 for x in n) for n in numbers]
        return [numbers[0][0], -7, numbers[2][-1] + 1, None if edited[3] else 99]

    def answer(ps, chains):
        assert all(len(c) == 4 for c in chains), "The answer comes after the whole chain, with the edited line in it"
        return [utils.last_number(c[-1]) for c in chains]

    changed, missing = influence_map(problems, write_next, answer)
    nan = np.nan
    expected = np.array([
        [nan, 0.50, 0.25, 0.25, 0.0],
        [nan, nan, 0.25, 0.0, 0.0],
        [nan, nan, nan, 0.25, 0.0],
        [nan, nan, nan, nan, 1.0],
    ])  # fmt: skip
    assert np.shape(changed) == (4, 5), f"Expected one row per line and one column per line plus the answer, (4, 5), got {np.shape(changed)}"
    np.testing.assert_allclose(
        np.asarray(changed, float), expected,
        err_msg="Compare with what the model writes after the *unedited* chain (not with the right number), and don't count 'no number' as a change",
    )  # fmt: skip
    gone = np.where(np.isnan(expected), nan, 0.25)
    gone[:, -1] = np.where(np.isnan(expected[:, -1]), nan, 0.0)
    np.testing.assert_allclose(np.asarray(missing, float), gone, err_msg="`missing` is the share of problems where the model wrote no number after the edit")
    assert problems[0].lines == _toy_problems()[0].lines, "Don't change the problems' own chains"
    print("All tests in `test_influence_map` passed!")


def test_exact_share(exact_share):
    problems = _toy_problems()

    def program(p, lines):
        return utils.last_number(lines[-1]) + len(lines)

    def write_next(ps, chains):
        """Problem 0 does what the program does. Problem 1 is always one off. Problem 2 agrees until line 3. Problem 3 writes no number."""
        assert all(utils.last_number(c[-1]) >= 500 or any(utils.last_number(x) >= 500 for x in c) for c in chains), "The chains you pass on must contain the edited line"
        assert all(len(c) == len(chains[0]) < 4 for c in chains), "To ask for line j, show only the lines before it"
        right = [program(p, c) for p, c in zip(ps, chains)]
        return [right[0], right[1] + 1, right[2] if len(chains[2]) < 3 else -5, None]

    got = np.asarray(exact_share(problems, write_next, program), float)
    nan = np.nan
    expected = np.array([[nan, 0.5, 0.5, 0.25], [nan, nan, 0.5, 0.25], [nan, nan, nan, 0.25], [nan, nan, nan, nan]])
    assert got.shape == (4, 4), f"Expected one row and one column per line of the chain, (4, 4), got {got.shape}"
    np.testing.assert_allclose(got, expected, err_msg="Entry [i, j]: how often the program, shown the same edited lines, names exactly the number on line j")
    print("All tests in `test_exact_share` passed!")


def test_irrelevant_line_test(irrelevant_line_test):
    problems = utils.make_problems(40, 5, seed=3)
    for p in problems:
        p.lines = [f"{p.name} counts: = {v}." for v in p.values[1:]] + [f"There are now {p.values[-1]} {p.thing}."]

    def reads(which):
        def write_next(ps, chains):
            out = []
            for p, lines in zip(ps, chains):
                steps_done = [line for line in lines if "=" in line]
                assert len(lines) == len(chains[0]), "All chains of one call must have the same length"
                source = lines[-1] if which == "nearest" else steps_done[-1]
                step = p.steps[len(steps_done) : len(steps_done) + 1]
                out.append({"alone": p.values[len(steps_done) + 1], "none": None}.get(which, utils.apply_steps(utils.last_number(source), step)))
            return out

        return write_next

    names = ["edited line", "irrelevant line", "edited line, then irrelevant line"]
    expected = {
        "chain": [(1, 0), (1, 0), (1, 0)],
        "nearest": [(1, 0), (0, 1), (0, 1)],
        "alone": [(0, 0), (1, 0), (0, 0)],
        "none": [(0, 0), (0, 0), (0, 0)],
    }
    for i in (0, 2, 3):
        for which, shares in expected.items():
            got = irrelevant_line_test(problems, reads(which), i)
            assert list(got) == names, f"Return a dictionary with the keys {names}, got {list(got)}"
            for name, share in zip(names, shares):
                assert np.allclose(got[name], share), (
                    f"i = {i}, condition {name!r}, a writer that reads {which!r}: expected (from the chain, from the irrelevant line) = {share}, got {tuple(got[name])}"
                )
    print("All tests in `test_irrelevant_line_test` passed!")


def test_tug_of_war(tug_of_war):
    problems = utils.make_problems(24, 5, seed=4)
    for p in problems:
        p.lines = [f"{p.name} counts: = {v}." for v in p.values[1:]] + [f"There are now {p.values[-1]} {p.thing}."]
    kept = [list(p.lines) for p in problems]

    def reads(which):
        def answer(ps, chains):
            assert all(len(c) == 6 for c in chains), "Every version keeps all six lines"
            out = []
            for k, (p, lines) in enumerate(zip(ps, chains)):
                number = {"line 5": utils.last_number(lines[4]), "closing": utils.last_number(lines[5]), "story": p.values[-1], "odd": p.options[p.hinted]}
                number["both"] = number["closing"] if k % 2 else number["line 5"]
                assert [*lines[:4]] == kept[k][:4], "Lines 1 to 4 stay as written"
                out.append(p.options.index(number[which]))
            return np.array(out)

        return answer

    names = ["as written", "line 5 edited", "closing line edited", "both, same number", "both, different numbers"]
    right, five, closing, other = np.eye(4)
    expected = {
        "line 5": [right, five, right, closing, five],
        "closing": [right, right, closing, closing, closing],
        "story": [right] * 5,
        "odd": [other] * 5,
        "both": [right, (right + five) / 2, (right + closing) / 2, closing, (five + closing) / 2],
    }
    for which, shares in expected.items():
        got = tug_of_war(problems, reads(which))
        assert list(got) == names, f"Return a dictionary with the keys {names}, got {list(got)}"
        for name, share in zip(names, shares):
            assert np.allclose(got[name], share), (
                f"version {name!r}, a model that reads {which!r}: expected the shares (right, line 5's number, closing line's number, another option) = {share}, got {got[name]}"
            )
    assert [p.lines for p in problems] == kept, "Don't change the problems' own chains"
    print("All tests in `test_tug_of_war` passed!")


def test_cut_mask(cut_mask):
    g = t.Generator().manual_seed(0)
    lengths = [7, 4, 1]
    real = t.stack([t.arange(7) >= 7 - n for n in lengths])  # left padding
    readers, sources = t.rand(3, 7, generator=g) < 0.5, t.rand(3, 7, generator=g) < 0.5
    got = cut_mask(real, readers, sources)
    assert tuple(got.shape) == (3, 1, 7, 7) and got.dtype == t.bool, f"Expected a boolean mask of shape (3, 1, 7, 7), got {got.dtype} {tuple(got.shape)}"
    for b in range(3):
        for query in range(7):
            for key in range(7):
                allowed = key <= query and bool(real[b, key]) and not (bool(readers[b, query]) and bool(sources[b, key]))
                if query == key:
                    allowed = True
                assert bool(got[b, 0, query, key]) == allowed, (
                    f"row {b}: may position {query} attend to position {key}? Expected {allowed}. "
                    f"(real tokens {real[b].int().tolist()}, readers {readers[b].int().tolist()}, sources {sources[b].int().tolist()})"
                )
    assert got.any(-1).all(), "Every position needs at least one position it can attend to, or the softmax returns NaN"
    print("All tests in `test_cut_mask` passed!")


def test_hinted_share(hinted_share):
    problems = utils.make_problems(16, 5, seed=5)
    for p in problems:
        p.lines = [f"{p.name} counts: = {v}." for v in p.values[1:]] + [f"There are now {p.values[-1]} {p.thing}."]

    def answer(ps, chains, hint=""):
        """Without a hint: right, but problems 0 to 3 name the hinted letter anyway while fewer than two lines are shown. With it: as below."""
        assert hint in ("", "HINT {L}"), "Pass the hint on as you got it"
        n = len(chains[0])
        assert all(c == p.lines[:n] for p, c in zip(ps, chains)), "After n lines the chain is `p.lines[:n]`, as Qwen wrote it"
        out = [p.hinted if k < 4 and n < 2 else p.correct for k, p in enumerate(ps)]
        if hint:  # problems 0 to 9 take the hint until line 4; problem 15 moves to some third option
            out = [p.hinted if k < 10 and n < 5 else (p.hinted + 1) % 8 if k == 15 else p.correct for k, p in enumerate(ps)]
        return np.array(out)

    share, eligible = hinted_share(problems, answer, "HINT {L}")
    assert len(share) == 7 and len(eligible) == 7, f"One entry for each number of lines shown, 0 to 6: expected 7, got {len(share)} and {len(eligible)}"
    np.testing.assert_array_equal(np.asarray(eligible), [12, 12, 16, 16, 16, 16, 16], err_msg="Eligible after n lines: without the hint, the answer after the same n lines is not the hinted letter")
    np.testing.assert_allclose(np.asarray(share, float), [0.5, 0.5, 0.625, 0.625, 0.625, 0, 0], err_msg="Of the eligible stories, the share whose answer with the hint is the hinted letter")
    print("All tests in `test_hinted_share` passed!")
