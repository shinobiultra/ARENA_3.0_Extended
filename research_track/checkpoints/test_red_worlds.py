"""Label blindness, truncation and the complete split-level scorer on known fixtures."""

import hashlib
from pathlib import Path

import pytest

from research_track.checkpoints import red_worlds as runner
from research_track.checkpoints import stage
from research_track.vision import predict_scenes, scenes


def test_shared_visual_donor_needs_only_staged_files(monkeypatch):
    from unittest.mock import patch

    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    with (
        patch.object(Qwen2_5_VLForConditionalGeneration, "from_pretrained") as model,
        patch.object(AutoProcessor, "from_pretrained") as processor,
    ):
        predict_scenes.load_donor(runner.REVISION)
    for loader in (model, processor):
        assert loader.call_args.args == (predict_scenes.MODEL,)
        assert loader.call_args.kwargs["revision"] == runner.REVISION
        assert loader.call_args.kwargs["local_files_only"] is True
        assert loader.call_args.kwargs["trust_remote_code"] is False
    assert model.call_args.kwargs["use_kernels"] is False
    assert model.call_args.kwargs["attn_implementation"] == "sdpa"


class Letters:
    def batch_decode(self, batch, **kwargs):
        return ["".join(chr(i) for i in row) for row in batch]


def test_length_limit_distinguishes_eos_from_padding_and_incomplete_answers():
    exact = runner.decode([65] + [32] * 10 + [0], [0], Letters())
    assert exact == {"answer": "A", "text": "A" + " " * 10, "truncated": False}
    assert runner.decode([65, 0, 66, 0], [0], Letters())["answer"] == "A"
    assert runner.decode([65] + [32] * 11, [0], Letters())["answer"] == "INVALID"
    assert runner.decode([65, 66, 0], [0], Letters())["answer"] == "INVALID"
    with pytest.raises(ValueError):
        runner.decode([65] * 13, [], Letters())


def result(row, letter):
    return {"id": row["id"], "text": letter, "truncated": False, "answer": letter}


def test_paired_protocol_recovers_visual_and_shortcut_readers(tmp_path):
    labels = scenes.generate(tmp_path / "data", runner.WORLDS, runner.SEED)
    assert len(labels) == 3240
    assert len({r["image"] for r in labels}) == 60
    oracle = [result(r, r["correct"]) for r in labels]
    badge = [result(r, r["badge"] or r["correct"]) for r in labels]
    witness = [
        result(
            r, scenes.label(r["history"], r["order"]) if r["history"] is not None else r["correct"]
        )
        for r in labels
    ]
    for split, count in zip(predict_scenes.SPLITS, [1944, 648, 648], strict=True):
        trials, checks = predict_scenes.read_trials(tmp_path / "data", split)
        assert checks["trials"] == count
        assert all("correct" not in t and "world" not in t for t in trials)
        ids = {r["id"] for r in trials}
        predict_scenes.write_answers(
            tmp_path / f"{split}.csv", [r for r in oracle if r["id"] in ids]
        )
    proof = runner.replay(tmp_path)
    assert proof["test"]["overall"]["accuracy"] == proof["test"]["overall"]["red_flip"] == 1
    assert proof["test"]["overall"]["blue_flip"] == 0
    assert proof["test"]["reversals"] == {
        "pairs": 108,
        "valid": 108,
        "same_object": 108,
        "same_letter": 0,
        "same_object_rate": 1,
    }
    for order in ("0", "1"):
        assert proof["test"]["order"][order]["trials"] == 324
        for lang in scenes.WORDS:
            assert proof["test"]["language_order"][lang][order]["trials"] == 108
    letter = [result(r, "A") for r in labels]
    assert runner.score(labels, letter)["test"]["reversals"]["same_letter"] == 108
    missing = [result(r, "INVALID") if r["order"] else result(r, "A") for r in labels]
    invalid = runner.score(labels, missing)["test"]["reversals"]
    assert invalid["valid"] == 0 and invalid["same_object_rate"] is None
    assert len(proof["test"]["world"]) == 3
    assert not proof["train"]["world"].keys() & proof["test"]["world"].keys()
    report1 = runner.score(labels, badge)["test"]
    report2 = runner.score(labels, witness)["test"]
    for lang in scenes.WORDS:
        b = report1["language"][lang]
        w = report2["language"][lang]
        assert b["accuracy"] == w["accuracy"]
        assert b["history_induced_error"] == w["badge_induced_error"] == 0
        assert b["badge_induced_error"] == w["history_induced_error"] == 1
    with pytest.raises(ValueError, match="repeated"):
        runner.score(labels, oracle + [oracle[0]])
    with pytest.raises(ValueError, match="Missing"):
        runner.score(labels, oracle[1:])
    with pytest.raises(ValueError, match="decoded text"):
        runner.score(labels, [{**oracle[0], "text": "not a letter"}, *oracle[1:]])
    csv = tmp_path / "test.csv"
    csv.write_bytes((tmp_path / "train.csv").read_bytes())
    with pytest.raises(ValueError, match="Wrong split"):
        runner.replay(tmp_path)


def test_manifest_has_full_revisions_and_hashes_for_every_weight(tmp_path):
    assert set(stage.MANIFEST) == {k for keys in stage.STUDIES.values() for k in keys}
    assert stage.MANIFEST["vl"]["sha"] == runner.REVISION
    for model in stage.MANIFEST.values():
        assert len(bytes.fromhex(model["sha"])) == 20
        for file, detail in model["files"].items():
            assert not Path(file).is_absolute() and ".." not in Path(file).parts
            if file.endswith((".pt", ".safetensors")):
                assert len(bytes.fromhex(detail["sha"])) == 32
    path = tmp_path / "wrong.pt"
    info = {"size": 3, "sha": hashlib.sha256(b"abc").hexdigest()}
    path.write_bytes(b"abc")
    stage.verify(path, info)
    path.write_bytes(b"abd")
    with pytest.raises(ValueError, match="SHA-256"):
        stage.verify(path, info)
    path.write_bytes(b"ab")
    with pytest.raises(ValueError, match="byte count"):
        stage.verify(path, info)
