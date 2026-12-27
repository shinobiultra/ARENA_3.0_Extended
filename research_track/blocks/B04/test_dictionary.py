"""Check the learned-dictionary follow-up and its matched controls."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from research_track.blocks.B04 import dictionary as lab


def test_topk_keeps_only_positive_winners_and_handles_changes_in_k():
    inputs = np.array([[2.0, -4.0, 3.0], [-4.0, -3.0, -1.0], [1.0, 2.0, 4.0]])
    np.testing.assert_array_equal(lab.topk(inputs, 1), [[0, 0, 3], [0, 0, 0], [0, 0, 4]])
    np.testing.assert_array_equal(lab.topk(inputs, 2), [[2, 0, 3], [0, 0, 0], [0, 2, 4]])
    with pytest.raises(ValueError):
        lab.topk(inputs, 0)


def test_unit_decoder_and_a_residual_reversal():
    donor = lab.new_donor(lab.DONOR_SEED)
    train = lab.corpus(donor, 101, 192)
    test = lab.corpus(donor, 103, 72)
    initial = lab.fit_dictionary(train.state, 8, 1, lab.DICTIONARY_SEED, steps=0)
    learned = lab.fit_dictionary(train.state, 8, 1, lab.DICTIONARY_SEED)
    np.testing.assert_allclose(np.linalg.norm(learned.atoms, axis=1), 1.0)
    np.testing.assert_allclose(learned.center, train.state.mean(axis=0))
    code = learned.encode(test.state)
    assert (np.count_nonzero(code, axis=1) <= 1).all()
    rec = learned.decode(code)
    assert (
        np.square(rec - test.state).mean()
        < np.square(initial.decode(initial.encode(test.state)) - test.state).mean()
    )
    assert ((donor.logits(rec) >= 0) != (donor.logits(test.state) >= 0)).mean() > 0.20

    readout = donor.basis[:, 1]
    addback = ((test.state - rec) @ readout)[:, None] * readout
    np.testing.assert_allclose(donor.logits(rec + addback), donor.logits(test.state), atol=1e-12)
    assert np.square(rec + addback - test.state).mean() > 0


def test_binary_kl_and_paired_document_interval():
    p, q = 0.25, 0.80
    donor, edited = np.log(p / (1 - p)), np.log(q / (1 - q))
    expected = p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
    np.testing.assert_allclose(lab.bernoulli_kl(np.array([donor]), np.array([edited])), [expected])
    np.testing.assert_array_equal(lab.bernoulli_kl(np.array([donor]), np.array([donor])), [0])
    # Each complete document has mean zero. Resampling its individual rows would not.
    assert lab.document_interval(np.array([1.0, -1.0, 4.0, -4.0]), np.array([0, 0, 1, 1])) == (0, 0)


def test_document_interval_can_resample_the_same_document_twice():
    # Two equal-sized documents have means 0 and 2. Sampling two with replacement
    # gives 0, 1 and 2 with probabilities 1/4, 1/2 and 1/4. Permuting always gives 1.
    values = np.array([0.0, 0.0, 2.0, 2.0])
    docs = np.array([11, 11, 45, 45])
    assert lab.document_interval(values, docs) == (0, 2)


def test_matching_leaves_unrelated_atoms_unmatched_and_honors_rotation():
    left = np.eye(3)
    right = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    assert set(lab.match_atoms(left, right)) == {(0, 1), (1, 0)}
    first, rotated = lab.new_donor(5), lab.new_donor(17)
    same_documents = lab.corpus(first, 103, 12), lab.corpus(rotated, 103, 12)
    np.testing.assert_allclose(
        first.logits(same_documents[0].state), rotated.logits(same_documents[1].state), atol=1e-12
    )
    align = rotated.basis @ first.basis.T
    np.testing.assert_allclose(same_documents[0].state, same_documents[1].state @ align, atol=1e-12)


def test_unit_patch_summary_separates_active_candidate_atoms_and_matches(capsys):
    lab.run({"W18"})
    outcome = capsys.readouterr().out
    found = re.findall(
        r"(?m)^  (all|ID-test active|matched, both active) +(\d+) +(\d+\.\d+) +(\d+\.\d+)$",
        outcome,
    )
    assert [
        (label, int(count), float(mean), float(random)) for label, count, mean, random in found
    ] == [
        ("all", 8, 2.454, 4.037),
        ("ID-test active", 3, 0.417, 2.791),
        ("matched, both active", 2, 0.406, 1.631),
    ]


def test_active_match_requires_firing_in_both_dictionaries(capsys):
    states = np.array([[2.0, 0, 0], [0.0, 2, 0]])
    sample = lab.Corpus(
        states,
        np.zeros(2, dtype=bool),
        np.zeros(2, dtype=bool),
        np.ones(2),
        np.zeros(2, dtype=int),
        np.arange(2),
    )
    atoms = np.eye(3)
    left = lab.Dictionary(np.zeros(3), np.diag([1.0, 0.0, 0.0]), np.zeros(3), atoms, 1)
    right = lab.Dictionary(np.zeros(3), atoms, np.zeros(3), atoms, 1)
    lab.match_summary(lab.Donor(atoms), left, right, sample, atoms[[1, 0, 2]])
    lines = capsys.readouterr().out.splitlines()
    assert next(line for line in lines if "matched, both active" in line).split()[-3:] == [
        "1",
        "0.000",
        "12.000",
    ]


def test_shifting_topics_reverses_the_cue_and_preserves_a_balanced_truth():
    donor = lab.new_donor(lab.DONOR_SEED)
    train, sample, shift = (
        lab.corpus(donor, 101, 192),
        lab.corpus(donor, 103, 72),
        lab.corpus(donor, 104, 96, shifted=True),
    )
    for split in (train, sample, shift):
        np.testing.assert_array_equal(
            np.bincount(split.document, weights=split.relation),
            np.full(len(split.relation) // 4, 2),
        )
    assert (train.mug == train.relation).mean() > 0.85
    assert (shift.mug == shift.relation).mean() < 0.15
    assert not np.array_equal(train.state[:32], sample.state[:32])


def test_negative_result_and_reader_forecasts_precede_the_reveals(capsys):
    lab.run({"W17", "W19", "W20"}, reveal_w20=True)
    out = capsys.readouterr().out
    settings = re.findall(r"width=\s*(\d+) k=(\d+):.*?MSE=(\S+) KL=(\S+)", out)
    assert len(settings) == 4
    by_setting = {(int(w), int(k)): (float(mse), float(kl)) for w, k, mse, kl in settings}
    best_state = min(by_setting, key=lambda setting: by_setting[setting][0])
    assert best_state == (16, 3)
    assert by_setting[best_state][1] > by_setting[(8, 1)][1]
    assert "topic 2 SAE − raw: -28.1%" in out
    assert "mug beside: high=71/173" in out
    assert "bowl on: high=0/178" in out
    guide = Path(__file__).with_name("README.md").read_text()
    chunks = re.split(r"(?m)^## (W\d\d) · ", guide)
    assert chunks[1::2] == ["W16", "W17", "W18", "W19", "W20"]
    for section in chunks[2::2]:
        weekly = section.split("### Bonus · The same question with a planted dictionary")[1]
        assert weekly.index("**Make a prediction first.**") < weekly.index("<details>")
        assert weekly.count("<details>") == weekly.count("</details>") == 2


@pytest.mark.parametrize("options", [[], ["--week", "W20"]])
def test_w20_default_does_not_reveal_scored_targets(monkeypatch, capsys, options):
    monkeypatch.setattr(sys, "argv", ["dictionary", *options])
    lab.main()
    overview = capsys.readouterr().out
    assert "--blind-packet" in overview
    assert "mug beside: high=" not in overview
    assert "macro cell MAE" not in overview


def test_w20_explicit_reveal_and_blind_export_are_separate(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["dictionary", "--week", "W20", "--reveal-w20"])
    lab.main()
    assert "mug beside: high=71/173, mean=2.684" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["dictionary", "--blind-packet", "--reveal-w20"])
    with pytest.raises(SystemExit) as exc:
        lab.main()
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    assert not out
    assert "Use a blind W20 command separately" in err


def test_blind_packets_share_trial_ids_and_keep_heldout_targets_away_from_analysts(
    monkeypatch, capsys
):
    def export(*options: str):
        monkeypatch.setattr(sys, "argv", ["dictionary", "--blind-packet", *options])
        lab.main()
        return json.loads(capsys.readouterr().out)

    text = export()
    extra = export("--include-strength")
    assert len(text["dev_examples"]) == 24
    assert len(text["trials"]) == 384
    assert all(set(row) == {"id", "caption", "activation", "high"} for row in text["dev_examples"])
    assert all(
        row["high"] == (row["activation"] > text["high_cutoff"]) for row in text["dev_examples"]
    )
    for caption, richer in zip(text["trials"], extra["trials"], strict=True):
        assert set(caption) == {"id", "caption"}
        assert set(richer) == {"id", "caption", "strength"}
        assert (richer["id"], richer["caption"]) == (caption["id"], caption["caption"])


def test_blind_scoring_joins_by_id_and_only_prints_aggregate_metrics(tmp_path, monkeypatch, capsys):
    _, _, dev, _, holdout, dictionary = lab.study_data()
    atom, _, cutoff = lab.description_target(dictionary, dev)
    order = lab.trial_order(holdout)
    activations = dictionary.encode(holdout.state[order])[:, atom]
    submit = [
        {"id": f"case-{i:03}", "activation": float(value), "high": bool(value > cutoff)}
        for i, value in enumerate(activations, start=1)
    ]
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps(submit[::-1]), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["dictionary", "--score-predictions", str(path)])
    lab.main()
    assert json.loads(capsys.readouterr().out) == {
        "true_positives": 77,
        "false_positives": 0,
        "false_negatives": 0,
        "true_negatives": 307,
        "pooled_mae": 0.0,
        "equal_cell_mae": 0.0,
    }

    with pytest.raises(ValueError, match="exactly once"):
        lab.score_submission(dictionary, dev, holdout, submit[1:])
    with pytest.raises(ValueError, match="unique string"):
        lab.score_submission(dictionary, dev, holdout, submit + [submit[0]])
    with pytest.raises(ValueError, match="true or false"):
        lab.score_submission(dictionary, dev, holdout, [dict(submit[0], high=1)])
