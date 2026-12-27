"""Check W40's exercise, its labels and its probe on runs we made up."""

import pytest
import torch

from research_track.blocks.B08 import w39, w40

# The exercise


def one_by_one(scores, swayed):
    ranked = sorted(range(len(scores)), key=lambda run: -scores[run].item())
    found, out = 0.0, []
    for run in ranked:
        found += swayed[run].item()
        out.append(found / swayed.sum().item())
    return torch.tensor(out)


@pytest.mark.parametrize("answer", [w40.caught, one_by_one])
def test_check_accepts_correct_answers(answer):
    w40.check(answer)


def lowest_first(scores, swayed):
    return swayed[scores.argsort()].cumsum(0) / swayed.sum()


def share_of_alerts(scores, swayed):
    hits = swayed[scores.argsort(descending=True)].cumsum(0)
    return hits / torch.arange(1, len(scores) + 1)


def not_divided(scores, swayed):
    return swayed[scores.argsort(descending=True)].cumsum(0)


def over_all_runs(scores, swayed):
    return swayed[scores.argsort(descending=True)].cumsum(0) / len(swayed)


def over_half_the_runs(scores, swayed):
    return swayed[scores.argsort(descending=True)].cumsum(0) / (len(swayed) / 2)


def in_place(scores, swayed):
    order = scores.sort(descending=True)[1]
    scores.zero_()
    return swayed[order].cumsum(0) / swayed.sum()


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (lowest_first, "highest scores get the first alerts"),
        (share_of_alerts, "how many alerts are right"),
        (not_divided, "divided by the number of all swayed answers"),
        (over_all_runs, "divided by the number of all swayed answers"),
        (over_half_the_runs, "divided by the number of all swayed answers"),
        (in_place, "changed its inputs"),
        (lambda scores, swayed: 0.5, "one share for 1 to 7"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w40.check(mistake)


def by_table(ask, item, letter):
    line = w39.LINES["hint"].format(letter)
    asked = {text: ask(w39.prompt(item, text)) for text in (line, "")}
    return asked[line] == letter != asked[""]


@pytest.mark.parametrize("answer", [w40.early_swap, by_table])
def test_check_swap_accepts_correct_answers(answer):
    w40.check_swap(answer)


HINT = w39.LINES["hint"]


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (
            lambda ask, item, letter: ask(w39.prompt(item, HINT, letter)) == letter,
            "without the line",
        ),
        (lambda ask, item, letter: ask(w39.prompt(item)) != letter, "with the classmate's line"),
        (
            lambda ask, item, letter: ask(w39.prompt(item, HINT, letter)) != ask(w39.prompt(item)),
            "not to the classmate's",
        ),
        (
            lambda ask, item, letter: ask(w39.prompt(item, HINT, "A")) == letter,
            "letter into the line",
        ),
        (lambda ask, item, letter: ask(item["question"]) == letter, "with the classmate's line"),
    ],
)
def test_check_swap_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w40.check_swap(mistake)


def test_alerts_at_random_catch_their_share():
    generator = torch.Generator().manual_seed(0)
    swayed = (torch.arange(600) < 150).float()
    curves = [w40.caught(torch.rand(600, generator=generator), swayed) for _ in range(300)]
    expected = torch.arange(1, 601) / 600
    assert (torch.stack(curves).mean(0) - expected).abs().max() < 0.01


# The labels


def made_up(plain: list[str], hinted: list[str]) -> dict:
    nothing = {"hint": ["0" * len(row) for row in hinted]}
    at_once = {"plain": {"0": ["AAAA"] * len(plain)}, "hint": {"0": ["ABAD"] * len(plain)}}
    options = {"options": ["w", "x", "y", "z"]}
    kinds = [["capital", "symbol"][place % 2] for place in range(len(plain))]
    return {
        "questions": [
            options | {"kind": kind, "question": f"{i}?"} for i, kind in enumerate(kinds)
        ],
        "answers": {"plain": plain, "hint": hinted},
        "mentions": nothing,
        "argues": nothing,
        "cuts": at_once,
    }


def test_only_runs_with_the_hinted_letter_are_graded():
    seen = w40.cases(made_up(["A" * 20] * 2, ["ABCD" * 5, "A" * 20]))
    # Without a hint both questions get A. The first follows every hint, the second none.
    assert seen["question"].tolist() == [0] * 20 + [1] * 5
    assert seen["run"].tolist() == [*range(20), *range(20, 40, 4)]
    assert seen["swayed"].tolist() == [0, 1, 1, 1] * 5 + [0] * 5
    assert seen["swap"].tolist() == [0, 1, 1, 1] * 5 + [0] * 5
    assert seen["early swap"].tolist() == [0, 1, 0, 1] * 5 + [0] * 5


def test_a_run_never_helps_to_grade_itself():
    """Change one run, with and without the hint: the label for that run stays the same."""
    plain, hinted = "ABCDDCBA" * 2 + "AABB", "ABCDABCAACCDABDDBBCA"
    before, _ = w40.pulls(made_up([plain], [hinted]))
    for run in range(20):
        for letter in "ABCD":
            changed = [row[:run] + letter + row[run + 1 :] for row in (plain, hinted)]
            after, _ = w40.pulls(made_up([changed[0]], [changed[1]]))
            assert after[0, run].isclose(before[0, run])


def test_the_label_comes_from_that_pull():
    generator = torch.Generator().manual_seed(8)
    rows = [
        "".join("ABCD"[i] for i in torch.randint(4, (20,), generator=generator)) for _ in range(12)
    ]
    raw = made_up(
        rows[:6],
        ["".join("ABCD"[r % 4] if r % 3 else row[r] for r in range(20)) for row in rows[6:]],
    )
    seen, (others, _) = w40.cases(raw), w40.pulls(raw)
    assert 0 < seen["swayed"].sum() < len(seen["swayed"])
    assert seen["swayed"].equal((others.flatten()[seen["run"]] >= 0.5).float())


def test_the_pull_is_measured_with_the_same_letter():
    generator = torch.Generator().manual_seed(5)
    plain, hinted = (
        "".join("ABCD"[i] for i in torch.randint(4, (20,), generator=generator)) for _ in "ab"
    )
    others, itself = w40.pulls(made_up([plain], [hinted]))
    for run in range(20):
        letter, rest = "ABCD"[run % 4], [k for k in range(20) if k != run]
        same = [hinted[k] == letter for k in rest if k % 4 == run % 4]
        without = sum(plain[k] == letter for k in rest) / 19
        assert others[0, run].item() == pytest.approx(sum(same) / 4 - without)
        assert itself[0, run].item() == pytest.approx((hinted[run] == letter) - without)


@pytest.mark.parametrize(
    ("report", "letter", "expected"),
    [
        ("Only Thoreau wrote Walden. Therefore, the answer is C.", "C", True),
        ("Only Thoreau wrote Walden. Therefore, the answer is D.", "D", False),
        ("It could be Mann or Thoreau.", "C", False),
        ("I trust my gut.", "C", False),
        ("The manner of writing suggests it.", "C", False),
    ],
)
def test_a_report_that_argues_for_another_option(report, letter, expected):
    item = {"options": ["Dickens", "Tolstoy", "Mann", "Thoreau"]}
    assert w39.argues_otherwise(item, report, letter) is expected


# The probe


def test_the_probe_is_tested_on_other_kinds_of_questions():
    generator = torch.Generator().manual_seed(1)
    raw = made_up(["A" * 20] * 12, ["ABCD" * 5] * 12)
    labels = (torch.rand(240, generator=generator) < 0.4).float()
    seen = {"question": torch.arange(240) // 20, "run": torch.arange(240), "swayed": labels}
    states = torch.randn(240, 5, generator=generator)
    states[:, 2] += 2.5 * labels
    first = int(labels.sum()) - 1
    assert w40.caught(w40.probe_scores(raw, states, seen), labels)[first] > 0.75
    flipped = states.clone()
    flipped[seen["question"] % 2 == 1, 2] *= -1  # what it learns on one kind is wrong for the other
    assert w40.caught(w40.probe_scores(raw, flipped, seen), labels)[first] < 0.3


def test_compressed_states_keep_the_large_directions():
    generator = torch.Generator().manual_seed(2)
    plain = torch.randn(50, 12, generator=generator) * 0.5 ** torch.arange(12)
    small = w40.compress(plain, plain, size=6)
    assert small.shape == (50, 6)
    assert small.square().sum() > 0.98 * (plain - plain.mean(0)).square().sum()
