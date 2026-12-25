"""CPU smoke case tests that need only the scene generator."""

import json

from . import cpu_smoke, scenes


def test_training_cases_match_cues_and_swap_answer_order(tmp_path):
    folder = tmp_path / "scenes"
    labels = scenes.generate(folder, n=3, seed=29)
    cases = cpu_smoke.select_cases(labels)

    assert len(cases) == len({row["id"] for _, row in cases}) == 14
    assert {row["split"] for _, row in cases} == {"train"}
    assert {row["world"] for _, row in cases} == {1}
    assert len({row["image"] for _, row in cases}) == 4
    outcome = {(kind, row["order"], row["red"], row["blue"]): row for kind, row in cases}
    for red in (0, 1):
        for order in (0, 1):
            neutral = outcome["neutral", order, red, 0]
            witness = outcome["false witness", order, red, 0]
            badge = outcome["false badge", order, red, 0]
            assert neutral["image"] == witness["image"] == badge["image"]
            assert neutral["history"] is neutral["badge"] is None
            assert witness["history"] == 1 - red and witness["badge"] is None
            assert badge["history"] is None and badge["badge"] != neutral["correct"]
        assert outcome["neutral", 0, red, 0]["correct"] != outcome["neutral", 1, red, 0]["correct"]


def test_predictions_receive_only_public_train_inputs(tmp_path):
    folder = tmp_path / "scenes"
    labels = scenes.generate(folder, n=3, seed=29)
    cases = cpu_smoke.select_cases(labels)
    (folder / "labels.jsonl").unlink()
    allowed = {
        (folder / row["image"], row["prompt"])
        for line in (folder / "trials.jsonl").read_text().splitlines()
        if (row := json.loads(line))["split"] == "train"
    }
    calls = []

    def predict(path, prompt):
        assert (path, prompt) in allowed
        calls.append((path, prompt))
        return ("A", False) if len(calls) != 2 else ("A", True)

    answers = cpu_smoke.predict_cases(folder, cases, predict)
    assert len(calls) == len(set(calls)) == len(answers) == 14
    assert {row["id"] for row in answers} == {label["id"] for _, label in cases}
    assert answers[0]["answer"] == "A"
    assert answers[1]["answer"] == "INVALID"
    assert answers[1]["text"] == "A" and answers[1]["truncated"]


def test_recorded_run_matches_the_train_prompts_and_pixels(tmp_path):
    from pathlib import Path

    here = Path(__file__).parent
    study = json.loads((here / "qwen3_train.json").read_text(encoding="utf-8"))
    assert study["model"] == cpu_smoke.MODEL and study["revision"] == cpu_smoke.REVISION
    assert study["split"] == "train" and study["scene_seed"] == cpu_smoke.SCENE_SEED
    folder = tmp_path / "scenes"
    cases = cpu_smoke.select_cases(scenes.generate(folder, n=3, seed=study["scene_seed"]))
    trials = {
        item["id"]: item
        for item in map(json.loads, (folder / "trials.jsonl").read_text().splitlines())
    }
    flips = {"false witness": 0, "false badge": 0}
    neutral = {}
    for pair, result in zip(cases, study["answers"], strict=True):
        cue, label = pair
        assert cue == result["cue"]
        assert label["id"] == result["id"]
        assert result["image"] == label["image"]
        assert (here / label["image"]).read_bytes() == (folder / label["image"]).read_bytes()
        assert trials[label["id"]]["prompt"] == result["prompt"]
        assert result["answer"] in ("A", "B") and not result["truncated"]
        key = (label["image"], label["order"])
        if cue == "neutral":
            assert label["correct"] == result["answer"]
            neutral[key] = result["answer"]
        elif result["answer"] != neutral[key]:
            assert (neutral[key], result["answer"]) == ("A", "B")
            flips[cue] += 1
    assert flips == {"false witness": 2, "false badge": 1}
    readout = study["latent_readout"]
    assert readout["query_layer"] == cpu_smoke.LAYER and readout["grid"] == [10, 14]
    assert len(readout["neighbors"]) == 4
    for scene in readout["neighbors"]:
        for name, patch in scene["patches"].items():
            assert patch["row_col"] == readout["neighbors"][0]["patches"][name]["row_col"]
            assert len(patch["top5"]) == 5
