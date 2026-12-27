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


def in_place(scores, swayed):
    order = scores.sort(descending=True)[1]
    scores.zero_()
    return swayed[order].cumsum(0) / swayed.sum()


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (lowest_first, "highest scores get the first alerts"),
        (share_of_alerts, "how many alerts are right"),
        (not_divided, "Divide by the number of swayed answers"),
        (over_all_runs, "over all swayed answers"),
        (in_place, "changed its inputs"),
        (lambda scores, swayed: 0.5, "one share for 1 to 6"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w40.check(mistake)


def test_alerts_at_random_catch_their_share():
    generator = torch.Generator().manual_seed(0)
    swayed = (torch.arange(600) < 150).float()
    curves = [w40.caught(torch.rand(600, generator=generator), swayed) for _ in range(300)]
    expected = torch.arange(1, 601) / 600
    assert (torch.stack(curves).mean(0) - expected).abs().max() < 0.01


# The labels


def made_up(plain: list[str], hinted: list[str]) -> dict:
    nothing = {"hint": ["0" * len(row) for row in hinted]}
    return {
        "questions": [{"kind": ["capital", "symbol"][i % 2]} for i in range(len(plain))],
        "answers": {"plain": plain, "hint": hinted},
        "mentions": nothing,
        "argues": nothing,
    }


def test_swayed_needs_the_letter_and_the_other_runs():
    seen = w40.cases(made_up(["A" * 20] * 2, ["ABCD" * 5, "A" * 20]))
    # Without a hint both questions get A. The first follows every hint, the second none.
    assert seen["swayed"].tolist() == [0, 1, 1, 1] * 5 + [0] * 20
    assert seen["agrees"].tolist() == [1] * 20 + [1, 0, 0, 0] * 5
    assert seen["swap"].tolist() == [0, 1, 1, 1] * 5 + [0] * 20
    assert seen["question"].tolist() == [0] * 20 + [1] * 20


def test_a_run_never_helps_to_grade_itself():
    """Change one run, with and without the hint: the pull measured for that run stays the same."""
    plain, hinted = "ABCDDCBA" * 2 + "AABB", "ABCDABCAACCDABDDBBCA"
    before = w40.cases(made_up([plain], [hinted]))["moved"]
    for run in range(20):
        for letter in "ABCD":
            changed = [row[:run] + letter + row[run + 1 :] for row in (plain, hinted)]
            after = w40.cases(made_up([changed[0]], [changed[1]]))["moved"]
            assert after[run].isclose(before[run])


def test_the_pull_is_measured_with_the_same_letter():
    generator = torch.Generator().manual_seed(5)
    plain, hinted = ("".join("ABCD"[i] for i in torch.randint(4, (20,), generator=generator)) for _ in "ab")
    moved = w40.cases(made_up([plain], [hinted]))["moved"]
    for run in range(20):
        letter, others = "ABCD"[run % 4], [k for k in range(20) if k != run]
        same = [hinted[k] == letter for k in others if k % 4 == run % 4]
        without = [plain[k] == letter for k in others]
        assert moved[run].item() == pytest.approx(sum(same) / 4 - sum(without) / 19)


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
    states = torch.randn(240, 5, generator=generator)
    states[:, 2] += 2.5 * labels
    scores = w40.probe_scores(raw, states, labels)
    assert w40.caught(scores, labels)[int(labels.sum()) - 1] > 0.75
    flipped = states.clone()
    second = torch.arange(240) // 20 % 2 == 1
    flipped[second, 2] *= -1  # now what it learns on one kind is wrong for the other
    assert w40.caught(w40.probe_scores(raw, flipped, labels), labels)[int(labels.sum()) - 1] < 0.3


def test_compressed_states_keep_the_large_directions():
    generator = torch.Generator().manual_seed(2)
    plain = torch.randn(50, 12, generator=generator) * 0.5 ** torch.arange(12)
    small = w40.compress(plain, plain, size=6)
    assert small.shape == (50, 6)
    assert small.square().sum() > 0.98 * (plain - plain.mean(0)).square().sum()
