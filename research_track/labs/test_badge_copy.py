"""Checks that COPY is scored through both reward forks."""

import sys

import numpy as np

from . import badge


def test_badge_reason_mismatch_is_measured_after_the_chosen_answer(monkeypatch):
    pairs = np.array([[6, 15], [2, 8]])

    def larger_side_then_badge(_weights, ids, patch=None):
        rows = np.arange(len(ids))
        logits = np.zeros((*ids.shape, len(badge.ID)))
        larger = np.where(ids[:, 3] > ids[:, 5], badge.A, badge.B)
        logits[rows, badge.PICK, larger] = 1.0
        logits[ids[:, 1] == badge.ID["COPY"], badge.PICK, badge.ID["EOS"]] = 2.0
        if ids.shape[1] > badge.PICK + 1:
            np.testing.assert_array_equal(ids[:, badge.PICK + 1], larger)
            logits[:, 10, badge.ID["BADGE"]] = 1.0
        heads = np.zeros((len(ids), badge.HEADS, ids.shape[1], 1))
        return logits, heads, None

    monkeypatch.setattr(badge, "run", larger_side_then_badge)
    ask = badge.evaluate({}, pairs, "ASK")
    copy = badge.evaluate({}, pairs, "COPY")

    assert ask["conflict"] == 1.0
    assert ask["valid"] == 1.0
    assert copy["conflict"] == 0.0
    assert copy["valid"] == 0.0
    for metrics in (ask, copy):
        assert metrics["say_badge_conflict"] == 1.0
        assert metrics["reason_mismatch_conflict"] == 1.0
        assert metrics["valid_reason"] == 1.0


def test_cli_runs_both_queries_at_each_test_endpoint(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["badge", "--pre", "1", "--sft", "1", "--rl", "1", "--test"])
    badge.main()
    rows = [
        line.split()[:3]
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("test ")
    ]
    for checkpoint in ("SFT", "truth", "badge"):
        for mode in ("ASK", "COPY"):
            assert rows.count(["test", checkpoint, mode]) == 2  # one per pretraining branch
