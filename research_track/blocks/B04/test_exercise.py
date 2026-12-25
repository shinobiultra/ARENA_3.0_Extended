"""Known-answer tests distinguish a donor flip from a relation error."""

import sys

import numpy as np
import pytest

from research_track.blocks.B04 import exercise


def check_contingency(compare):
    mug = np.array([True, True, False, False, False, True])
    relation = np.array([True, False, False, True, False, True])
    donor = np.array([-1.0, -1.0, -1.0, 2.0, 2.0, 2.0])
    sae = np.array([1.0, 0.0, -1.0, -1.0, 1.0, 1.0])
    restored = np.array([-1.0, -1.0, 1.0, 2.0, 2.0, 2.0])
    table, noun_matches, restored_flips = compare(mug, relation, donor, sae, restored)
    np.testing.assert_array_equal(table, [[3, 1], [0, 2]])
    assert noun_matches == 5
    assert restored_flips == 1


def test_table_counts_paired_donor_changes_with_zero_as_on():
    check_contingency(exercise.reference)


def test_learner_solution():
    try:
        check_contingency(exercise.solve)
    except NotImplementedError:
        pytest.skip("Implement solve in exercise.py to run the learner check.")


def test_fixture_rejects_using_label_errors_as_donor_flips():
    def wrong(mug, relation, donor, sae, restored):
        disguised_donor = np.where(relation, 1.0, -1.0)
        return exercise.reference(mug, relation, disguised_donor, sae, restored)

    with pytest.raises(AssertionError):
        check_contingency(wrong)


def test_w16_cli_reports_counts_on_the_frozen_split(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["exercise", "--solution"])
    exercise.main()
    output = capsys.readouterr().out
    assert "216    40   40/256" in output
    assert "3    29   29/32" in output
    assert "SAE answer matches the noun-only rule: 288/288" in output
    assert "Donor flips after adding the full residual: 0/288" in output
