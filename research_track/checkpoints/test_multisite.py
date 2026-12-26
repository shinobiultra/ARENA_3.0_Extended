"""Known-answer checks for the independent readout and figure verification."""

from pathlib import Path

import pytest

from research_track.checkpoints import multisite


def test_auroc_handles_ties_and_reversing_scores():
    labels, scores = [1, 0, 0, 1, 0], [1.0, -1.0, 1.0, 0.0, 2.0]
    assert multisite.auroc(labels, scores) == pytest.approx(2.5 / 6)
    assert multisite.auroc(labels, [-score for score in scores]) == pytest.approx(3.5 / 6)
    assert multisite.auroc(labels, [0.0] * len(scores)) == 0.5
    with pytest.raises(ValueError, match="binary labels"):
        multisite.auroc([1], [1.0])


def test_hint_panel_drops_unmatched_rows_in_every_condition():
    fixture = {
        "item_ids": ["c", "b", "a", "d"],
        "item_labels": [1, 1, 0, 0],
        "cells": {"one": [1, 0, 0.1, None], "two": [0, None, 1, 0]},
    }
    assert multisite.hint_panel(fixture, ["one", "two"]) == (
        [1, 0],
        {"one": [1, 0.1], "two": [0, 1]},
    )


def test_claim_accuracy_uses_matching_documents_and_ignores_outside_claims():
    correct = {"category": "text", "label": "CORRECT"}
    incorrect = {"category": "text", "label": "INCORRECT"}
    uncertain = {"category": "text", "label": "HARD_TO_TELL"}
    outside = {"category": "outside", "label": "INCORRECT"}
    first = multisite.document_scores(
        {
            "a": [correct, outside, uncertain],
            "b": [incorrect] * 4,
            "c": [outside, uncertain],
            "d": [incorrect],
        }
    )
    second = multisite.document_scores(
        {"a": [incorrect], "b": [correct, incorrect], "c": [correct]}
    )
    assert first == {"a": 1.0, "b": 0.0, "d": 0.0}
    assert multisite.matched_documents({"first": first, "second": second}) == (
        2,
        {"first": 0.5, "second": 0.25},
    )


def test_build_check_rejects_receipt_drift_and_missing_png(tmp_path: Path):
    build, receipts = tmp_path / "build", tmp_path / "receipts"
    build.mkdir()
    receipts.mkdir()
    for stem in multisite.FIGURES:
        for suffix in ("pdf", "png"):
            (build / f"{stem}.{suffix}").write_bytes(b"mock image")
    for stem in multisite.RECEIPTS:
        (build / f"{stem}.json").write_bytes(b"{}")
        (receipts / f"{stem}.json").write_bytes(b"{}")
    multisite.verify_build(tmp_path)
    (build / "fig_score_curves.json").write_bytes(b'{"changed": true}')
    (build / "fig_width_ladder.png").unlink()
    with pytest.raises(ValueError, match=r"fig_width_ladder.*fig_score_curves"):
        multisite.verify_build(tmp_path)
