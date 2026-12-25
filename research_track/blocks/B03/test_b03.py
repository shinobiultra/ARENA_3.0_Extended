import pytest

from research_track.blocks.B03.practice import CASES


def test_compensated_rotation_preserves_dense_logit_but_changes_pruned_logit():
    read = CASES["W11"].measure
    before, after = read(False), read(True)
    assert before["Dense readout (logits)"] == -1
    assert after["Dense readout (logits)"] == pytest.approx(-1)
    assert before["Top-1 pruned readout (logits)"] == 3
    assert after["Top-1 pruned readout (logits)"] == pytest.approx(-2.5)


def test_co_occurrence_breaks_the_antipodal_code_at_fixed_marginals():
    read = CASES["W12"].measure
    before, after = read(False), read(True)
    assert before["Antipodal weighted error (cost per example)"] == 0
    assert after["Antipodal weighted error (cost per example)"] == pytest.approx(5 * 0.25)
    assert after["Rotated antipodal error (cost per example)"] == pytest.approx(5 * 0.25)
    assert after["Separate axes error (cost per example)"] == 0


def test_family_lookup_improves_training_error_but_hurts_new_families():
    read = CASES["W13"].measure
    before, after = read(False), read(True)
    train_error = "Training mean squared error (score units squared)"
    test_error = "Held-out family mean squared error (score units squared)"
    curvature = "Largest training loss curvature (score units squared per weight squared)"
    assert after[train_error] < before[train_error]
    assert before[test_error] == pytest.approx(2.5 / 17**2)
    assert after[test_error] == pytest.approx(2.5 * (17 / 33) ** 2)
    assert before[curvature] == pytest.approx(2)
    assert after[curvature] == pytest.approx(4)


def test_population_readout_keeps_facts_under_unseen_template_offset():
    read = CASES["W14"].measure
    before, after = read(False), read(True)
    assert before["Single-coordinate accuracy (%)"] == 100
    assert after["Single-coordinate accuracy (%)"] == 50
    assert after["Recentered single-coordinate accuracy (%)"] == 100
    assert after["Single-coordinate class gap (score units)"] == pytest.approx(1.6)
    assert after["Two-coordinate accuracy (%)"] == 100
    assert after["Weakest signed single-coordinate margin (score units)"] == pytest.approx(-0.8)
    assert after["Weakest signed two-coordinate margin (score units)"] == pytest.approx(1)


def test_local_and_global_readouts_disagree_on_held_out_edit():
    read = CASES["W15"].measure
    before, after = read(False), read(True)
    assert before["Hidden-state edit length (activation units)"] == 0
    assert after["Signed angular change (degrees)"] == pytest.approx(10)
    assert after["Global readout change (degrees)"] == pytest.approx(-21.8, abs=0.05)
    assert after["Global readout, 0–360 targets (degrees)"] == pytest.approx(21.8, abs=0.05)
    assert after["Fitted circular readout change (degrees)"] == pytest.approx(10)
    assert after["Local readout change (degrees)"] == pytest.approx(10.3, abs=0.05)
