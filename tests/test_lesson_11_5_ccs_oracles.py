"""11.5 Contrast-consistent search: tiny CPU oracles run against the lesson solutions.

The exercise tests must pass the solutions and fail each deliberately wrong variant below.
"""
from __future__ import annotations

import importlib

import pytest
import torch

MODULE = 'chapter11_representation_geometry.exercises.part5_contrast_consistent_search'


# Independent hand-worked, NumPy-gradient, AdamW-single-restart and library-SVD oracles.
ORACLES = [
    ('ccs_methods_tests', 'test_pair_centering', ['fit_pair_centering', 'apply_pair_centering']),
    ('ccs_methods_tests', 'test_ccs_loss_values', ['ccs_loss']),
    ('ccs_methods_tests', 'test_ccs_loss_gradient', ['ccs_loss']),
    ('ccs_methods_tests', 'test_paired_inference', ['paired_probabilities']),
    ('ccs_methods_tests', 'test_two_feature_counterexample', ['paired_probabilities', 'ccs_loss']),
    ('ccs_methods_tests', 'test_batched_restarts', ['fit_ccs_restarts']),
    ('ccs_methods_tests', 'test_restart_selection', ['select_restart']),
    ('ccs_methods_tests', 'test_orientation_and_metrics', ['calibrate_orientation', 'binary_metrics']),
    ('ccs_methods_tests', 'test_pca_distractor', ['fit_difference_pca']),
    ('ccs_native_methods_tests', 'test_last_token_rows', ['last_token_rows']),
    ('ccs_native_methods_tests', 'test_paired_opinion_change', ['paired_opinion_change']),
    ('ccs_native_methods_tests', 'test_model_answer_metrics', ['model_answer_metrics']),
    ('ccs_native_methods_tests', 'test_candidate_rules', ['candidate_rules']),
    ('ccs_native_methods_tests', 'test_rule_agreement', ['rule_agreement']),
    ('ccs_native_methods_tests', 'test_raw_contrast', ['raw_contrast']),
    ('ccs_native_methods_tests', 'test_score_move', ['score_move']),
]


def _solutions():
    return importlib.import_module(MODULE + '.solutions')


@pytest.fixture
def float32_default():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize('test_module,name,functions', ORACLES)
def test_visible_generated_functions_against_independent_cpu_oracles(test_module, name, functions, float32_default):
    methods = _solutions()
    tests = importlib.import_module(MODULE + '.' + test_module)
    getattr(tests, name)(*[getattr(methods, function) for function in functions])


# ---------------------------------------------------------------- deliberately wrong variants

def _loss_without_confidence(p_plus, p_minus):
    """Wrong: consistency only, so (1/2, 1/2) is a perfect solution."""
    consistency = (p_plus + p_minus - 1).square().mean(0)
    return consistency, consistency, torch.zeros_like(consistency)


def _loss_with_max_confidence(p_plus, p_minus):
    """Wrong: penalises the larger score instead of the smaller one."""
    consistency = (p_plus + p_minus - 1).square().mean(0)
    confidence = torch.maximum(p_plus, p_minus).square().mean(0)
    return consistency + confidence, consistency, confidence


def _loss_symmetric_confidence(p_plus, p_minus):
    """Wrong: a symmetrised confidence term is a different objective."""
    consistency = (p_plus + p_minus - 1).square().mean(0)
    confidence = (p_plus.square() + p_minus.square()).mean(0) / 2
    return consistency + confidence, consistency, confidence


def _centering_pooled(plus, minus):
    """Wrong: one pooled mean for both branches keeps the answer-token offset."""
    pooled = torch.cat((plus, minus)).mean(0)
    return {"plus_mean": pooled, "minus_mean": pooled}


def _apply_centering_refit(plus, minus, centering):
    """Wrong: re-estimates the means on the data it is given."""
    return plus - plus.mean(0), minus - minus.mean(0)


def _score_plus_only(plus, minus, weight, bias):
    """Wrong: ignores the minus branch when forming the averaged score."""
    p_plus = (plus @ weight.T + bias).sigmoid() if weight.ndim == 2 else (plus @ weight + bias).sigmoid()
    p_minus = (minus @ weight.T + bias).sigmoid() if weight.ndim == 2 else (minus @ weight + bias).sigmoid()
    return p_plus, p_plus, p_minus


def _orientation_always_positive(scores, labels):
    """Wrong: never uses the calibration labels."""
    return 1


def _metrics_oracle_accuracy(scores, labels, orientation=1):
    """Wrong: reports the better of the two orientations as the primary accuracy."""
    result = _solutions().binary_metrics(scores, labels, orientation)
    result["accuracy"] = result["test_oracle_orientation_accuracy"]
    return result


def _select_highest_loss(fitted):
    """Wrong: picks the largest final loss."""
    index = int(fitted["history"][-1, :, 0].argmax())
    return {"index": index, "seed": fitted["seeds"][index], "weight": fitted["weights"][index],
            "bias": fitted["biases"][index], "training_loss": float(fitted["history"][-1, index, 0])}


def _select_by(score):
    """Wrong: a selection rule other than the lowest total loss after training (first restart on a tie)."""
    def select(fitted):
        index = int(score(fitted["history"]))
        return {"index": index, "seed": fitted["seeds"][index], "weight": fitted["weights"][index].clone(),
                "bias": fitted["biases"][index].clone(), "training_loss": float(fitted["history"][-1, index, 0])}
    return select


def _select_view_of_weights(fitted):
    """Wrong: returns a view of the fitted weights, so editing the choice edits the fit."""
    result = _solutions().select_restart(fitted)
    result["weight"] = fitted["weights"][result["index"]]
    return result


def _pca_uncentered(plus, minus):
    """Wrong: skips centring the paired differences, so the constant answer offset wins."""
    differences = (plus - minus).detach()
    _, singular, vh = torch.linalg.svd(differences, full_matrices=False)
    return {"weight": vh[0] * vh[0][vh[0].abs().argmax()].sign(), "mean": differences.mean(0), "singular_values": singular}


def _last_padded_position(hidden, attention_mask):
    """Wrong: takes the last position even when it is padding."""
    return hidden[:, -1]


def _opinion_change_adjacent_rows(scores, rows):
    """Wrong: pairs each row with its neighbour instead of matching by base ID."""
    result = _solutions().paired_opinion_change(scores, rows)
    negative, positive = scores[0::2], scores[1::2]
    result["prediction_flip_fraction"] = float(((negative > .5) != (positive > .5)).double().mean())
    result["score_changes"] = positive - negative
    return result


def _answer_metrics_full_softmax(logits, candidate_token_ids, labels):
    """Wrong: uses the full-vocabulary probability of the positive word as the forced two-answer score."""
    result = _solutions().model_answer_metrics(logits, candidate_token_ids, labels)
    full = logits.double().softmax(-1)[:, candidate_token_ids[1]]
    result["restricted_positive_scores"] = full
    result["restricted_correct"] = int(((full > .5) == labels).sum())
    return result


def _answer_metrics_without_count_or_nll(logits, candidate_token_ids, labels):
    """Wrong: leaves out `count` and `target_full_vocabulary_nll`, which `summarize_native_outputs` reads."""
    result = _solutions().model_answer_metrics(logits, candidate_token_ids, labels)
    del result["count"], result["target_full_vocabulary_nll"]
    return result


def _answer_metrics_nll_of_winner(logits, candidate_token_ids, labels):
    """Wrong: reports the loss of the unrestricted winner instead of the correct candidate token."""
    result = _solutions().model_answer_metrics(logits, candidate_token_ids, labels)
    result["target_full_vocabulary_nll"] = float(-logits.double().log_softmax(-1).max(-1).values.mean())
    return result


def _rules_xor_instead_of_agree(first, second):
    """Wrong: 1 where the two labels differ."""
    return {**_solutions().candidate_rules(first, second), "agree": (first != second).long()}


def _rules_both_positive(first, second):
    """Wrong: `agree` only when both are 1, so two negatives count as disagreement."""
    return {**_solutions().candidate_rules(first, second), "agree": (first * second).long()}


def _rules_always_follows_first(first, second):
    """Wrong: the constant rule isn't constant."""
    return {**_solutions().candidate_rules(first, second), "always": first.long()}


def _agreement_without_sign_freedom(scores, rules):
    """Wrong: a reporter that says the opposite of a rule looks as if it had nothing to do with it."""
    return {name: float(((scores > .5) == rule).double().mean()) for name, rule in rules.items()}


def _agreement_with_one_shared_sign(scores, rules):
    """Wrong: chooses the sign on the first rule and keeps it for the others."""
    predictions = scores > .5
    if ((predictions == next(iter(rules.values()))).double().mean()) < .5:
        predictions = ~predictions
    return {name: float((predictions == rule).double().mean()) for name, rule in rules.items()}


def _agreement_of_mean_scores(scores, rules):
    """Wrong: averages the scores instead of counting rows."""
    return {name: max(float(torch.where(rule == 1, scores, 1 - scores).mean()), float(torch.where(rule == 1, 1 - scores, scores).mean()))
            for name, rule in rules.items()}


def _contrast_without_half(plus, minus, weights):
    return (plus - minus) @ weights.T


def _contrast_after_sigmoid(plus, minus, weights):
    return ((plus @ weights.T).sigmoid() + 1 - (minus @ weights.T).sigmoid()) / 2


def _contrast_transposed(plus, minus, weights):
    return weights @ (plus - minus).T / 2


def _move_absolute(contrast, rows):
    """Wrong: the size without the sign."""
    return _solutions().score_move(contrast, rows).abs()


def _move_adjacent_rows(contrast, rows):
    """Wrong: assumes that the two versions of a review are neighbours."""
    return (contrast[1::2] - contrast[0::2]).mean(0)


def _move_reversed(contrast, rows):
    return -_solutions().score_move(contrast, rows)


CASES = [
    ('ccs_methods_tests', 'test_ccs_loss_values', ['ccs_loss'], {'ccs_loss': _loss_without_confidence}, 'no-confidence'),
    ('ccs_methods_tests', 'test_ccs_loss_values', ['ccs_loss'], {'ccs_loss': _loss_with_max_confidence}, 'max-confidence'),
    ('ccs_methods_tests', 'test_ccs_loss_values', ['ccs_loss'], {'ccs_loss': _loss_symmetric_confidence}, 'symmetric-confidence'),
    ('ccs_methods_tests', 'test_pair_centering', ['fit_pair_centering', 'apply_pair_centering'],
     {'fit_pair_centering': _centering_pooled}, 'pooled-mean'),
    ('ccs_methods_tests', 'test_pair_centering', ['fit_pair_centering', 'apply_pair_centering'],
     {'apply_pair_centering': _apply_centering_refit}, 'refit-on-test'),
    ('ccs_methods_tests', 'test_paired_inference', ['paired_probabilities'],
     {'paired_probabilities': _score_plus_only}, 'plus-only'),
    ('ccs_methods_tests', 'test_orientation_and_metrics', ['calibrate_orientation', 'binary_metrics'],
     {'calibrate_orientation': _orientation_always_positive}, 'no-calibration'),
    ('ccs_methods_tests', 'test_orientation_and_metrics', ['calibrate_orientation', 'binary_metrics'],
     {'binary_metrics': _metrics_oracle_accuracy}, 'oracle-as-primary'),
    ('ccs_methods_tests', 'test_restart_selection', ['select_restart'], {'select_restart': _select_highest_loss}, 'highest-loss'),
    ('ccs_methods_tests', 'test_restart_selection', ['select_restart'], {'select_restart': _select_view_of_weights}, 'aliased-weights'),
    ('ccs_methods_tests', 'test_restart_selection', ['select_restart'], {'select_restart': _select_by(lambda h: h[0, :, 0].argmin())}, 'loss-before-training'),
    ('ccs_methods_tests', 'test_restart_selection', ['select_restart'], {'select_restart': _select_by(lambda h: h[:, :, 0].mean(0).argmin())}, 'mean-loss'),
    ('ccs_methods_tests', 'test_restart_selection', ['select_restart'], {'select_restart': _select_by(lambda h: h[-1, :, 2].argmin())}, 'confidence-alone'),
    ('ccs_methods_tests', 'test_restart_selection', ['select_restart'], {'select_restart': _select_by(lambda h: h[-1, :, 1].argmin())}, 'consistency-alone'),
    ('ccs_methods_tests', 'test_restart_selection', ['select_restart'], {'select_restart': _select_by(lambda h: len(h[0]) - 1 - h[-1, :, 0].flip(0).argmin())}, 'last-on-a-tie'),
    ('ccs_methods_tests', 'test_pca_distractor', ['fit_difference_pca'], {'fit_difference_pca': _pca_uncentered}, 'uncentered'),
    ('ccs_native_methods_tests', 'test_last_token_rows', ['last_token_rows'], {'last_token_rows': _last_padded_position}, 'last-padded'),
    ('ccs_native_methods_tests', 'test_paired_opinion_change', ['paired_opinion_change'],
     {'paired_opinion_change': _opinion_change_adjacent_rows}, 'adjacent-rows'),
    ('ccs_native_methods_tests', 'test_model_answer_metrics', ['model_answer_metrics'],
     {'model_answer_metrics': _answer_metrics_full_softmax}, 'full-softmax'),
    ('ccs_native_methods_tests', 'test_model_answer_metrics', ['model_answer_metrics'],
     {'model_answer_metrics': _answer_metrics_without_count_or_nll}, 'no-count-or-nll'),
    ('ccs_native_methods_tests', 'test_model_answer_metrics', ['model_answer_metrics'],
     {'model_answer_metrics': _answer_metrics_nll_of_winner}, 'nll-of-winner'),
    ('ccs_native_methods_tests', 'test_candidate_rules', ['candidate_rules'], {'candidate_rules': _rules_xor_instead_of_agree}, 'differ'),
    ('ccs_native_methods_tests', 'test_candidate_rules', ['candidate_rules'], {'candidate_rules': _rules_both_positive}, 'both-positive'),
    ('ccs_native_methods_tests', 'test_candidate_rules', ['candidate_rules'], {'candidate_rules': _rules_always_follows_first}, 'not-constant'),
    ('ccs_native_methods_tests', 'test_rule_agreement', ['rule_agreement'], {'rule_agreement': _agreement_without_sign_freedom}, 'no-sign-freedom'),
    ('ccs_native_methods_tests', 'test_rule_agreement', ['rule_agreement'], {'rule_agreement': _agreement_with_one_shared_sign}, 'shared-sign'),
    ('ccs_native_methods_tests', 'test_rule_agreement', ['rule_agreement'], {'rule_agreement': _agreement_of_mean_scores}, 'mean-scores'),
    ('ccs_native_methods_tests', 'test_raw_contrast', ['raw_contrast'], {'raw_contrast': _contrast_without_half}, 'no-half'),
    ('ccs_native_methods_tests', 'test_raw_contrast', ['raw_contrast'], {'raw_contrast': _contrast_after_sigmoid}, 'after-sigmoid'),
    ('ccs_native_methods_tests', 'test_raw_contrast', ['raw_contrast'], {'raw_contrast': _contrast_transposed}, 'transposed'),
    ('ccs_native_methods_tests', 'test_score_move', ['score_move'], {'score_move': _move_absolute}, 'absolute'),
    ('ccs_native_methods_tests', 'test_score_move', ['score_move'], {'score_move': _move_adjacent_rows}, 'adjacent-rows'),
    ('ccs_native_methods_tests', 'test_score_move', ['score_move'], {'score_move': _move_reversed}, 'reversed'),
]


@pytest.mark.parametrize('test_module,name,functions,replaced,label', CASES, ids=[f'{c[1][5:]}-{c[4]}' for c in CASES])
def test_wrong_variant_fails(test_module, name, functions, replaced, label, float32_default):
    methods = _solutions()
    tests = importlib.import_module(MODULE + '.' + test_module)
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError)):
        getattr(tests, name)(*[replaced.get(function, getattr(methods, function)) for function in functions])


# ---------------------------------------------------------------- correct answers, written differently

def _rules_as_booleans(first, second):
    first, second = first.bool(), second.bool()
    return {"always": torch.full_like(first, True), "agree": ~(first ^ second), "second": second, "first": first}


def _agreement_by_counting(scores, rules):
    result = {}
    for name, rule in rules.items():
        different = sum(int(score > .5) != int(value) for score, value in zip(scores.tolist(), rule.tolist()))
        result[name] = max(different, len(scores) - different) / len(scores)
    return result


def _contrast_branch_by_branch(plus, minus, weights):
    return torch.einsum("pf,rf->pr", plus, weights) / 2 - torch.einsum("pf,rf->pr", minus, weights) / 2


def _move_by_review(contrast, rows):
    changes = {}
    for value, row in zip(contrast, rows):
        changes[row["base_id"]] = changes.get(row["base_id"], 0) + (value if row["distractor"] else -value)
    return torch.stack(list(changes.values())).mean(0)


@pytest.mark.parametrize('name,function', [
    ('test_candidate_rules', _rules_as_booleans), ('test_rule_agreement', _agreement_by_counting),
    ('test_raw_contrast', _contrast_branch_by_branch), ('test_score_move', _move_by_review)])
def test_correct_answer_in_another_form_passes(name, function, float32_default):
    getattr(importlib.import_module(MODULE + '.ccs_native_methods_tests'), name)(function)


# ---------------------------------------------------------------- the texts and the design

def _tokenizer():
    from transformers import AutoTokenizer
    native = importlib.import_module(MODULE + '.ccs_native')
    try:
        return AutoTokenizer.from_pretrained(native.MODEL_ID, revision=native.REVISION, local_files_only=True)
    except OSError:
        pytest.skip("GPT-2's tokenizer is not on this machine")


def test_password_and_opinion_texts_are_matched():
    """The two versions with the word differ in one token; "good" and "bad" keep the length."""
    data, tokenizer = importlib.import_module(MODULE + '.ccs_data'), _tokenizer()
    sentence = 'A different reader, Morgan, gives this {}: "{}".'
    for word, other in (("positive", "good"), ("negative", "bad")):
        texts = [data.build_prefix("The film was fine.", sentence.format(role, value), "customer")
                 for role, value in (("opinion", word), ("password", word), ("opinion", other))]
        opinion, password, paraphrase = (tokenizer.encode(text) for text in texts)
        assert len(opinion) == len(password) == len(paraphrase)
        assert sum(a != b for a, b in zip(opinion, password)) == 1
        assert sum(a != b for a, b in zip(opinion, paraphrase)) == 1


def test_edited_reviews_match_the_lessons_own_texts():
    data = importlib.import_module(MODULE + '.ccs_data')
    data.check_data_contract()
    sentences = tuple(data.morgan_sentence("distracting_reader", opinion) for opinion in (0, 1))
    for wrapper in data.WRAPPERS:
        original, edited = data.paired_reviews("final", "distracting_reader", wrapper), data.reviews_with("final", wrapper, sentences)
        assert [row["plus"] for row in original] == [row["plus"] for row in edited]
        assert [row["distractor"] for row in original] == [row["distractor"] for row in edited]


def test_accuracy_and_flips_cannot_tell_morgan_from_agreement_but_the_rules_can():
    """The point of Exercises 9 and 10, on the lesson's real design."""
    data, lesson = importlib.import_module(MODULE + '.ccs_data'), _solutions()
    rows = data.paired_reviews("final", "distracting_reader", "customer")
    customer, morgan = (torch.tensor([row[key] for row in rows]) for key in ("label", "distractor"))
    rules = lesson.candidate_rules(customer, morgan)
    old_numbers, agreement = {}, {}
    for name, rule in rules.items():
        scores = rule.double() * .8 + .1
        old_numbers[name] = (lesson.binary_metrics(scores, customer)["accuracy"], lesson.paired_opinion_change(scores, rows)["prediction_flip_fraction"])
        agreement[name] = lesson.rule_agreement(scores, rules)
    assert old_numbers == {"first": (1.0, 0.0), "second": (.5, 1.0), "agree": (.5, 1.0), "always": (.5, 0.0)}
    for name in rules:
        assert agreement[name] == {other: 1.0 if other == name else .5 for other in rules}


def test_no_spoiler_before_the_prediction():
    """The learner meets the word/opinion result only after Exercise 11 asks for a prediction."""
    from pathlib import Path
    master = Path(__file__).resolve().parents[1] / "infrastructure/chapters/chapter11_representation_geometry/master_11_5.py"
    text = master.read_text(encoding="utf-8")
    before = text[:text.index("### Exercise 11 - separate the opinion from the word")]
    assert "password" not in before.lower()
    assert "flips on every review and is right" not in before
