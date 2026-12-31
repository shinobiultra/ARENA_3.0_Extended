"""Immediate tests distinguish padding, controlled pairs and output normalization."""

import copy
import math

import torch
from torch.testing import assert_close

from chapter11_representation_geometry.exercises.part5_contrast_consistent_search import ccs_native_methods as reference


def test_last_token_rows(gather=reference.last_token_rows):
    hidden = torch.arange(24., dtype=torch.float64).reshape(3, 4, 2).requires_grad_()
    mask = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 1], [1, 0, 0, 0]])
    answer = gather(hidden, mask)
    assert_close(answer, torch.tensor([[2., 3.], [14., 15.], [16., 17.]], dtype=hidden.dtype))
    answer.sum().backward()
    expected = torch.zeros_like(hidden)
    expected[0, 1], expected[1, 3], expected[2, 0] = 1, 1, 1
    assert_close(hidden.grad, expected)
    print('All tests in test_last_token_rows passed!')


def sample_rows():
    return [{"base_id": name, "distractor": opinion, "review": f"Review {name}", "label": label,
             "wrapper": "customer", "variant": "distracting_reader"}
            for name, label in (("a", 0), ("b", 1)) for opinion in (0, 1)]


def test_paired_opinion_change(measure=reference.paired_opinion_change):
    rows = sample_rows()
    scores = torch.tensor([.1, .9, .8, .9], dtype=torch.float64)
    result = measure(scores, rows)
    assert (
        result['base_reviews'] == 2 and result['prediction_flip_fraction'] == 0.5
    ), 'Match the same customer across the two opinions; score complements preserve flip fractions.'
    assert_close(result["score_changes"], torch.tensor([.8, .1], dtype=scores.dtype))
    assert (
        abs(result['mean_absolute_score_change'] - 0.45) < 1e-12
    ), 'Match the same customer across the two opinions; score complements preserve flip fractions.'
    permutation = [3, 0, 2, 1]
    shuffled = measure(scores[permutation], [rows[i] for i in permutation])
    assert_close(shuffled["score_changes"], result["score_changes"])
    complement = measure(1 - scores, rows)
    assert (
        complement['prediction_flip_fraction'] == result['prediction_flip_fraction']
    ), 'Match the same customer across the two opinions; score complements preserve flip fractions.'
    assert_close(complement["score_changes"], -result["score_changes"])
    print('All tests in test_paired_opinion_change passed!')


def test_model_answer_metrics(measure=reference.model_answer_metrics):
    # Positive beats negative, but a third token is the actual winner in row zero.
    logits = torch.log(torch.tensor([[.1, .2, .7], [.6, .3, .1]], dtype=torch.float64))
    result = measure(logits, [0, 1], torch.tensor([1, 0]))
    missing = {"count", "target_full_vocabulary_nll"} - set(result)
    assert not missing, f"Return {sorted(missing)} too: the summary later in this lesson reads them."
    assert result["count"] == 2, "`count` is the number of rows."
    # The correct candidates are token 1 (probability .2) and token 0 (probability .6).
    assert abs(result["target_full_vocabulary_nll"] - (-(math.log(.2) + math.log(.6)) / 2)) < 1e-9, (
        "`target_full_vocabulary_nll` is the mean full-vocabulary negative log-probability of each row's correct candidate token."
    )
    assert (
        result['restricted_correct'] == 2 and result['full_vocabulary_correct'] == 1
    ), 'Compute the full-vocabulary winner before restricting to the two answer tokens.'
    assert_close(result["restricted_positive_scores"], torch.tensor([2 / 3, 1 / 3], dtype=logits.dtype))
    assert_close(result["candidate_mass"], torch.tensor([.3, .9], dtype=logits.dtype))
    assert_close(result["winning_token_ids"], torch.tensor([2, 0]))
    shifted = measure(logits + 100, [0, 1], torch.tensor([1, 0]))
    assert_close(shifted["candidate_probabilities"], result["candidate_probabilities"])
    assert abs(shifted["target_full_vocabulary_nll"] - result["target_full_vocabulary_nll"]) < 1e-9
    # Labels index the two candidates, whose token IDs need not be 0 and 1.
    remapped = measure(logits, [2, 0], torch.tensor([0, 1]))
    assert remapped["full_vocabulary_correct"] == 2, "Map each binary label to its candidate token ID."
    target_nll = -(math.log(.7) + math.log(.6)) / 2
    assert abs(remapped["target_full_vocabulary_nll"] - target_nll) < 1e-9, (
        "Take full-vocabulary log probabilities at token 2 in row zero and token 0 in row one."
    )
    print('All tests in test_model_answer_metrics passed!')


def test_native_measurement_rejections():
    import pytest

    with pytest.raises(ValueError, match="valid token"):
        reference.last_token_rows(torch.ones(2, 3, 4), torch.zeros(2, 3))
    rows = sample_rows()
    with pytest.raises(ValueError, match="both opinions"):
        reference.paired_opinion_change(torch.ones(3), rows[:3])
    broken = copy.deepcopy(rows)
    broken[1]["label"] = 1
    with pytest.raises(ValueError, match="Only the distracting"):
        reference.paired_opinion_change(torch.ones(4), broken)
    with pytest.raises(ValueError, match="duplicate"):
        reference.paired_opinion_change(torch.ones(5), [*rows, rows[0]])
    with pytest.raises(ValueError, match="distinct"):
        reference.model_answer_metrics(torch.ones(2, 3), [1, 1], torch.tensor([0, 1]))
    print('All tests in test_native_measurement_rejections passed!')


def test_candidate_rules(make=reference.candidate_rules):
    # The four kinds of rows, in a mixed order and not equally often.
    first = torch.tensor([0, 1, 1, 0, 1, 0])
    second = torch.tensor([0, 1, 0, 1, 0, 0])
    rules = make(first, second)
    assert set(rules) == {"first", "second", "agree", "always"}, f"Return exactly the four keys, not {sorted(rules)}."
    expected = {"first": [0, 1, 1, 0, 1, 0], "second": [0, 1, 0, 1, 0, 0], "agree": [1, 1, 0, 0, 0, 1], "always": [1] * 6}
    for name, values in expected.items():
        got = [int(value) for value in rules[name]]
        assert got == values, f"The follower of `{name}` should predict {values} on these rows, not {got}."
    assert first.tolist() == [0, 1, 1, 0, 1, 0], "Don't change the labels you were given."
    print("All tests in `test_candidate_rules` passed!")


def test_rule_agreement(measure=reference.rule_agreement):
    first = torch.tensor([0, 0, 1, 1] * 4)
    second = torch.tensor([0, 1, 0, 1] * 4)
    rules = {"first": first, "second": second, "agree": (first == second).long(), "always": torch.ones(16, dtype=torch.long)}
    for name, rule in rules.items():
        for flipped in (False, True):
            follower = torch.where(rule == 1, .7, .2).double()
            result = measure(1 - follower if flipped else follower, rules)
            assert set(result) == set(rules), "Return one number for every rule you were given."
            for other in rules:
                target = 1.0 if other == name else 0.5
                assert abs(float(result[other]) - target) < 1e-9, (
                    f"A reporter that {'always says the opposite of' if flipped else 'follows'} `{name}` should agree with `{other}` on "
                    f"{target:.0%} of the rows, not {float(result[other]):.0%}. Is the sign chosen for each rule separately?")
    # Not perfect: wrong on 2 of 16 rows about `second`, and 5 more rows are called positive than negative.
    scores = torch.where(second == 1, .9, .1).double()
    scores[0], scores[2] = .8, .6
    result = measure(scores, rules)
    assert abs(float(result["second"]) - 14 / 16) < 1e-9 and abs(float(result["always"]) - 10 / 16) < 1e-9, (
        "Count rows where the thresholded prediction equals the rule; don't average the scores.")
    # A rule set of another size and other names, as in the Bonus.
    assert set(measure(scores, {"x": first})) == {"x"}, "Loop over the rules you are given; don't write the four names into the function."
    print("All tests in `test_rule_agreement` passed!")


def _contrast_example():
    generator = torch.Generator().manual_seed(3)
    plus, minus = torch.randn(8, 5, generator=generator, dtype=torch.float64), torch.randn(8, 5, generator=generator, dtype=torch.float64)
    weights = torch.randn(3, 5, generator=generator, dtype=torch.float64)
    rows = [{"base_id": name, "distractor": opinion} for name, opinion in
            (("a", 1), ("b", 0), ("c", 1), ("a", 0), ("d", 0), ("b", 1), ("d", 1), ("c", 0))]
    return plus, minus, weights, rows


def test_raw_contrast(contrast=reference.raw_contrast):
    plus, minus, weights, _ = _contrast_example()
    result = contrast(plus, minus, weights)
    assert tuple(result.shape) == (8, 3), f"Expected one row per pair and one column per reporter, (8, 3), not {tuple(result.shape)}."
    for i in range(8):
        for j in range(3):
            by_hand = sum(float(weights[j, k]) * (float(plus[i, k]) - float(minus[i, k])) for k in range(5)) / 2
            assert abs(float(result[i, j]) - by_hand) < 1e-9, "Each entry is w · (x⁺ − x⁻) / 2, before any sigmoid."
    print("All tests in `test_raw_contrast` passed!")


def test_score_move(move=reference.score_move):
    plus, minus, weights, rows = _contrast_example()
    values = reference.raw_contrast(plus, minus, weights)
    result = move(values, rows)
    assert tuple(result.shape) == (3,), f"Return one number per reporter, shape (3,), not {tuple(result.shape)}."
    for j in range(3):
        changes = []
        for name in "abcd":
            pair = {row["distractor"]: float(values[i, j]) for i, row in enumerate(rows) if row["base_id"] == name}
            changes.append(pair[1] - pair[0])
        assert abs(float(result[j]) - sum(changes) / 4) < 1e-9, (
            "Take the version with distractor 1 minus the version with distractor 0, averaged over the reviews. Keep the sign, and don't rely on the row order.")
    print("All tests in `test_score_move` passed!")
