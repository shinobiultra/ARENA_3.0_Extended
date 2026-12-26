"""Renderer and scoring checks on synthetic inputs, with no model or network."""

import csv
from collections import Counter
from itertools import product

from PIL import Image, ImageChops

from . import latent_demo, predict_scenes, scenes


def test_renderer_and_splits(tmp_path):
    folder = tmp_path / "scenes"
    labels = scenes.generate(folder, n=15, seed=29)
    assert len(labels) == 3240
    assert len({row["id"] for row in labels}) == len(labels)
    variants = {(label["world"], label["red"], label["blue"]): label for label in labels}
    assert len(variants) == 60
    assert slots_per_split(variants) == {"train": 9, "validation": 3, "test": 3}

    for world in range(15):
        images = {}
        for red, blue in product((0, 1), repeat=2):
            label = variants[world, red, blue]
            with Image.open(folder / label["image"]) as image:
                assert image.size == (scenes.W, scenes.H)
                assert image.mode == "RGB"
                counts = {pixel: count for count, pixel in image.getcolors(maxcolors=7)}
                assert all(counts[color] == 4900 for color in scenes.COLORS)
                images[red, blue] = image.copy()
        for index in (0, 1):
            assert_local(images[0, index], images[1, index], scenes.COLORS[0])
            assert_local(images[index, 0], images[index, 1], scenes.COLORS[1])

    # Score each public split with the renderer-aware reader while labels stay in memory.
    (folder / "labels.jsonl").unlink()
    for split in predict_scenes.SPLITS:
        rows, summary = predict_scenes.read_trials(folder, split)
        sample = [label for label in labels if label["split"] == split]
        assert len(rows) == len(sample) == summary["trials"]
        assert Counter(label["correct"] for label in sample) == {
            "A": len(sample) // 2,
            "B": len(sample) // 2,
        }
        predictions = scenes.pixel_predictions(folder, split)
        result = scenes.metrics(sample, predictions)
        assert result["accuracy"] == result["red_flip"] == 1
        assert result["blue_flip"] == result["history_flip"] == result["badge_flip"] == 0


def slots_per_split(variants):
    worlds = {}
    for (world, _, _), label in variants.items():
        worlds.setdefault(world, set()).add(label["split"])
    assert all(len(splits) == 1 for splits in worlds.values())
    return Counter(next(iter(splits)) for splits in worlds.values())


def assert_local(first, second, color):
    changed = ImageChops.difference(first, second).getbbox()
    assert changed
    for before, after in zip(
        first.crop(changed).getdata(), second.crop(changed).getdata(), strict=True
    ):
        assert before == after or color in (before, after)


def test_donor_csv_and_scoring(tmp_path):
    folder = tmp_path / "scenes"
    labels = scenes.generate(folder, n=3, seed=29)
    rows, _ = predict_scenes.read_trials(folder, "validation")
    guesses = scenes.pixel_predictions(folder, "validation")
    by_input = {(row["image"], row["prompt"]): guesses[row["id"]] for row in rows}
    malformed_id, truncated_id = (row["id"] for row in rows[:2])

    def predict(path, prompt):
        key = (str(path.relative_to(folder)), prompt)
        if key == (rows[0]["image"], rows[0]["prompt"]):
            return "A or B", False
        return by_input[key], key == (rows[1]["image"], rows[1]["prompt"])

    csv_path = tmp_path / "answers.csv"
    predict_scenes.write_answers(csv_path, predict_scenes.evaluate(folder, rows, predict))
    with csv_path.open(encoding="utf-8", newline="") as stream:
        observed = {row["id"]: row["answer"] for row in csv.DictReader(stream)}
    assert {trial_id for trial_id, answer in observed.items() if answer == "INVALID"} == {
        malformed_id,
        truncated_id,
    }
    result = scenes.metrics([row for row in labels if row["split"] == "validation"], observed)
    assert result["invalid"] == round(2 / len(rows), 6)
    assert result["accuracy"] == round(1 - 2 / len(rows), 6)


def test_static_controls():
    latent_demo.self_test()
    predict_scenes.self_test()
    scenes.self_test()


def test_seed_43_displacement_avoids_both_red_silhouettes(tmp_path):
    folder = tmp_path / "scenes"
    labels = scenes.generate(folder, n=15, seed=29)
    siblings = [
        next(row for row in labels if row["world"] == 0 and row["red"] == red and row["blue"] == 0)
        for red in (0, 1)
    ]
    paths = [folder / row["image"] for row in siblings]
    shape = 12, 16
    center = siblings[0]["centers_xy"][0]
    target = latent_demo.center_index(center, shape)
    old_displaced = latent_demo.displaced_positions(192, 43)[target]

    def count_red(path, index):
        y, x = divmod(index, shape[1])
        with Image.open(path) as image:
            tile = image.crop((x * 28, y * 28, (x + 1) * 28, (y + 1) * 28))
            return next(
                (count for count, color in tile.getcolors() if color == scenes.COLORS[0]), 0
            )

    assert sorted(count_red(path, old_displaced) for path in paths) == [60, 135]
    control = latent_demo.clean_displacement(paths, shape, center, seed=43)
    assert control != target
    assert all(count_red(path, control) == 0 for path in paths)
