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
