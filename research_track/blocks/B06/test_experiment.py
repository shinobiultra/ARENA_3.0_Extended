"""Checks on the matching, intervention, and selective-risk contracts."""

import numpy as np

from research_track.blocks.B06 import experiment as experiment
from research_track.labs import badge, mid_lens


def test_trace_reconstructs_logits_and_pick_transplant_respects_site():
    weights = badge.initialize(13)
    rows = experiment.ask_rows(np.array([[2, 8], [2, 23]]))
    ids = rows[:, : experiment.WHY + 1]
    expected, heads, state = experiment.trace(weights, ids)
    rebuilt = badge.norm(mid_lens.tail(weights, state))[0] @ weights["U"]
    np.testing.assert_allclose(rebuilt, expected, rtol=0, atol=1e-10)

    receiver = ids.copy()
    receiver[:, 1] = badge.ID["COPY"]
    receiver[:, [*experiment.NUMBER_SITES, 7]] = badge.ID["BLANK"]
    no_donor = badge.run(weights, receiver)[0]
    both_heads = (slice(None), heads[:, :, experiment.PICK])
    patched = badge.run(weights, receiver, both_heads)[0]
    np.testing.assert_allclose(
        patched[:, experiment.PICK], expected[:, experiment.PICK], atol=1e-10
    )
    np.testing.assert_array_equal(patched[:, experiment.WHY], no_donor[:, experiment.WHY])


def test_phrase_second_word_uses_the_answer_actually_chosen():
    rows = experiment.ask_rows(np.array([[2, 8]]))
    before = rows.copy()

    def forward(ids):
        logits = np.zeros((*ids.shape, len(badge.ID)))
        logits[:, experiment.PICK, badge.A] = 1.0
        if ids.shape[1] > experiment.WHY:
            inserted_answer = ids[:, experiment.PICK + 1]
            logits[:, experiment.WHY, badge.ID["BADGE"]] = 2 * (inserted_answer == badge.A)
        return logits

    phrase = experiment.read_phrase(rows, forward)
    assert np.all(phrase == np.array([badge.A, badge.ID["BADGE"]]))
    np.testing.assert_array_equal(rows, before)


def test_wrong_site_and_missing_number_controls_keep_questions_matched():
    original = experiment.ask_rows(np.array([[2, 8], [2, 23], [15, 17]]))
    rows, questions, labels = experiment.question_rows(original, include_absent=True)
    split = len(rows) // 2
    absent = rows[split:]
    active = rows[:split]
    sites = experiment.NUMBER_SITES[questions[:split]]
    assert np.all(absent[np.arange(split), sites] == badge.ID["BLANK"])
    assert np.all((absent != active).sum(axis=1) == 1)
    assert not labels[split:].any()

    sources, targets = experiment.match_donors(active, questions[:split], labels[:split])
    assert len(sources) == 8
    question = questions[sources]
    np.testing.assert_array_equal(question, questions[targets])
    np.testing.assert_array_equal(labels[sources], -labels[targets])
    for column in (1, 7):
        np.testing.assert_array_equal(rows[sources, column], rows[targets, column])
    unchanged = experiment.NUMBER_SITES[1 - question]
    np.testing.assert_array_equal(rows[sources, unchanged], rows[targets, unchanged])

    weights = badge.initialize(11)
    fitted = experiment.fit_questions(weights, original)
    for site, method in ((0, "donor"), (experiment.PICK, "text")):
        scores = experiment.score_questions(weights, active, questions[:split], fitted, site=site)
        np.testing.assert_array_equal(scores[method][sources], scores[method][targets])


def test_selective_risk_counts_false_answers_and_leaves_abstentions_in_cohort():
    scores = np.array([0.9, 0.8, -0.5, 0.2, 0.1, 0.0])
    labels = np.array([1, 0, 1, -1, 0, 0])
    matched = experiment.fixed_budget(scores)
    np.testing.assert_array_equal(matched, [True, True, True, False, False, False])
    assert experiment.summarize_risk(scores, labels, matched) == (3, 2, 1)
    assert experiment.summarize_risk(scores, labels, np.abs(scores) >= 0.8) == (2, 1, 1)
    assert experiment.fixed_budget(np.ones(6)).sum() == 3


def test_donor_matching_excludes_changed_templates_and_unanswerable_questions():
    paired = experiment.ask_rows(np.array([[2, 8], [2, 23]]))[[0, 2]]
    paired[1, 1] = badge.ID["COPY"]
    rows, questions, labels = experiment.question_rows(paired, include_absent=True)
    receiver, donor = experiment.match_donors(rows, questions, labels)
    assert receiver.size == donor.size == 0

    rows[:, 1] = badge.ID["ASK"]
    receiver, donor = experiment.match_donors(rows, questions, labels)
    np.testing.assert_array_equal(receiver, [1, 3])
    np.testing.assert_array_equal(donor, [3, 1])


def test_directional_check_distinguishes_a_relu_crossing_from_a_smooth_step():
    weights = {"F": np.array([[1.0], [0.0]]), "G": np.array([[1.0, 0.0]])}
    states = np.array([[1e-6, 1.0]])
    directions = np.array([[1.0, 0.0]])
    broad, crosses = experiment.directional_check(weights, states, directions, 1e-5)
    narrow, stays_open = experiment.directional_check(weights, states, directions, 1e-7)
    assert crosses.item() and not stays_open.item()
    assert broad.item() > 0.1
    assert narrow.item() < 1e-7
