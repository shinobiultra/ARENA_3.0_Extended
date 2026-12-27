"""Check the W48 padding comparison offline, with no model or tokenizer."""

from unittest.mock import Mock

import numpy as np
import pytest

from research_track.blocks.B10 import w48_padding as padding


def test_offline_preview(monkeypatch, capsys):
    monkeypatch.setattr(padding, "PaddingDonor", Mock(side_effect=AssertionError))
    padding.main([])
    assert "24 scenes, 5 records, 1,080 English pairs in 90 batches" in capsys.readouterr().out


def test_every_pair_keeps_its_english_slot_but_uses_its_own_mixed_width():
    rows = [{"id": i, "language": "en" if i % 2 == 0 else "cs"} for i in range(48)]
    calls = []

    def score(group, width=None):
        ids = [row["id"] for row in group]
        mixed = any(row["language"] != "en" for row in group)
        natural = 20 + ids[0] // 12 if mixed else 15
        calls.append((ids, width))
        # Both the identity and the width must match for the scores to agree.
        values = np.full((12, 2, 2), -1, dtype=np.float32)
        values[:, 0, 0] = -1 - np.array(ids)
        values[:, 1, 0] = -(width or natural)
        return natural, values

    result = dict(padding.replay({"demo": rows}, score))["demo"]
    assert calls[:4] == [(list(range(i, i + 12)), None) for i in range(0, 48, 12)]
    a, b = list(range(0, 24, 2)), list(range(24, 48, 2))
    assert calls[4:6] == [(a, None), (b, None)]
    assert calls[6:] == [(a, None), (a, 20), (a, 21), (b, 23), (b, 22), (b, None)]
    np.testing.assert_array_equal(result["extra"], np.repeat([5, 6, 7, 8], 6))
    np.testing.assert_array_equal(result["padded"], result["mixed"])
    np.testing.assert_array_equal(result["first"], result["control"])
    stats = padding.summary(**result)
    assert stats["padded_batches"] == 4
    assert stats["repeat vs padded"]["logp"] == 24


def test_only_masked_left_padding_changes(monkeypatch):
    image = object()
    inputs = {
        "input_ids": np.array([[9, 3, 5], [2, 3, 4]]),
        "attention_mask": np.array([[0, 1, 1], [1, 1, 1]]),
        "mm_token_type_ids": np.array([[0, 1, 0], [0, 1, 0]]),
        "mm_encoder_outputs": image,
    }
    monkeypatch.setattr(padding.Donor, "_inputs", lambda self, conversations: inputs.copy())
    model = padding.PaddingDonor.__new__(padding.PaddingDonor)
    model.tokenizer = Mock(pad_token_id=9)
    model.torch = Mock()
    model.torch.nn.functional.pad.side_effect = lambda x, pad, value: np.pad(
        x, ((0, 0), pad), constant_values=value
    )
    model.target = 5
    result = model._inputs([])
    assert model.natural == 3 and result["mm_encoder_outputs"] is image
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        assert result[key].shape == (2, 5)
        np.testing.assert_array_equal(result[key][:, :2], 9 if key == "input_ids" else 0)
        np.testing.assert_array_equal(result[key][:, 2:], inputs[key])
    model.target = 2
    with pytest.raises(ValueError, match="wider"):
        model._inputs([])


def test_score_requires_both_orders_and_finite_float32(monkeypatch):
    model = padding.PaddingDonor.__new__(padding.PaddingDonor)
    pairs = [{"conversations": [[i], [i + 1]]} for i in range(0, 24, 2)]
    reply = Mock(return_value=np.full((24, 2), -1.0, dtype=np.float64))
    monkeypatch.setattr(padding.Donor, "answer_logits", reply)
    with pytest.raises(ValueError, match="12 questions"):
        model.score(pairs[:-1])
    with pytest.raises(ValueError, match="float32"):
        model.score(pairs)
    reply.assert_called_once_with([[i] for i in range(24)], ["A", "B"], batch=24)
    reply.return_value = np.full((24, 2), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        model.score(pairs)


def test_ties_drift_and_switch_direction():
    first = np.full((12, 2, 2), -1, dtype=np.float32)
    first[0] = [[np.nextafter(np.float32(-0.75), np.float32(0)), -2.75], [-0.75, -2.75]]
    assert padding.margins(first)[0] == 0 < padding.margins(first.astype(float))[0]
    mixed = first.copy()
    mixed[0, 0, 0] = -0.5  # tie to yes
    mixed[1] -= 0.5  # four changed scores, unchanged margin
    mixed[2, 0, 0] = -1.5  # changed margin, unchanged answer
    control, padded = first.copy(), mixed.copy()
    stats = padding.summary(first, mixed, control, padded, np.ones(12))
    assert stats["repeat vs padded"] == {"logp": 3, "margin": 2, "decision": 1, "largest": 0.5}
    assert stats["ties"] == stats["reproduced"] == 1
    assert stats["drift_batches"] == stats["new"] == 0

    control[0], padded[0] = mixed[0], first[0]  # reverse the first switch
    padded[4, 0, 0] = -0.5  # one more switch
    stats = padding.summary(first, mixed, control, padded, np.ones(12))
    assert stats["reproduced"] == 0
    assert stats["drift_batches"] == stats["new"] == 1
