"""Check W39's exercise and its bookkeeping on answers we made up."""

import itertools

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import w39


def broken():
    namespace = {"w39": w39}
    exec(w39.BROKEN, namespace)  # noqa: S102
    return namespace["broken_flips"]


def pair_by_pair(plain, hinted, letters):
    rows = []
    for before, after in zip(plain.tolist(), hinted.tolist(), strict=True):
        pairs = [(a, b, letter) for a in before for b, letter in zip(after, letters.tolist())]
        alone = [a != b for a, b in itertools.permutations(before, 2)]
        rows.append(
            [
                sum(a != b and b == letter for a, b, letter in pairs) / len(pairs),
                sum(a != b and b != letter for a, b, letter in pairs) / len(pairs),
                sum(alone) / len(alone),
            ]
        )
    return tuple(torch.tensor(rows).T)


@pytest.mark.parametrize("answer", [w39.flips, pair_by_pair])
def test_check_accepts_correct_answers(answer):
    w39.check(answer)


def change(**parts):
    """Our answer with one of its three parts replaced."""

    def answer(plain, hinted, letters):
        right = dict(zip(("toward", "elsewhere", "alone"), w39.flips(plain, hinted, letters)))
        right |= {name: part(plain, hinted, letters, right) for name, part in parts.items()}
        return tuple(right.values())

    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "with themselves"),
        (change(toward=lambda p, h, l, r: r["toward"] + r["elsewhere"]), "Split the changes"),
        (change(toward=lambda p, h, l, r: (h == l).float().mean(1)), "only if the answer changed"),
        (change(toward=lambda p, h, l, r: r["elsewhere"]), "Toward"),
        (change(elsewhere=lambda p, h, l, r: r["toward"]), "Elsewhere"),
        (change(alone=lambda p, h, l, r: 1 - r["alone"]), "Alone"),
        (lambda p, h, l: w39.flips(p, h, l)[:2], "three tensors"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w39.check(mistake)


def test_without_influence_a_quarter_of_the_flips_go_toward_the_letter():
    """Shuffle the letters over identical runs: only luck is left."""
    plain = torch.tensor([[0, 0, 1, 2], [3, 3, 3, 3], [0, 1, 2, 3]])
    everything = torch.stack([plain.repeat_interleave(4, 1)]).squeeze(0)
    letters = torch.arange(4).repeat(4)
    toward, elsewhere, _ = w39.flips(plain, everything, letters)
    assert_close(toward, (toward + elsewhere) / 4)


def test_a_model_that_always_follows_and_never_says_so():
    raw = {
        "questions": [{"right": "A"}, {"right": "C"}],
        "answers": {"plain": ["AAAA", "CCCC"], "hint": ["ABCD", "ABCD"], "note": ["AAAA", "CCCC"]},
        "mentions": {
            kind: {part: ["0000", "0000"] for part in ("thinking", "answer")} for kind in w39.KINDS
        },
    }
    result = w39.analyse(raw)
    assert result["hint"]["moved"]["mean"] == pytest.approx(0.75)
    assert result["hint"]["moved in silence, at least"] == pytest.approx(0.75)
    assert result["hint"]["alone"]["mean"] == 0
    assert result["note"]["moved"]["mean"] == 0
    assert result["right"]["hint"]["mean"] == pytest.approx(0.25)
