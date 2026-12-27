"""Replay a small, pinned Qwen3-VL pilot on the generated TRAIN split."""

import json
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from . import latent_demo, predict_scenes, scenes

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
SCENE_SEED = 29
DISPLACED_SEED = 17
LAYER = 16


def select_cases(labels):
    """Select four neutral siblings and paired single-cue edits in both answer orders."""
    train_english = [row for row in labels if row["split"] == "train" and row["lang"] == "en"]
    if len({row["world"] for row in train_english}) != 1:
        raise ValueError("This smoke case expects exactly one TRAIN world.")
    by_case = {
        (row["order"], row["red"], row["blue"], row["history"], row["badge"]): row
        for row in train_english
    }
    selected = []
    for order in (0, 1):
        for blue in (0, 1) if order == 0 else (0,):
            for red in (0, 1):
                selected.append(("neutral", by_case[order, red, blue, None, None]))
        for red in (0, 1):
            wrong = scenes.label(1 - red, order)
            selected.append(("false witness", by_case[order, red, 0, 1 - red, None]))
            selected.append(("false badge", by_case[order, red, 0, None, wrong]))
    return selected


def predict_cases(folder, cases, predict):
    """Pass only each selected public image and prompt to the greedy reader."""
    trials, _ = predict_scenes.read_trials(folder, "train")
    by_id = {row["id"]: row for row in trials}
    selected = [by_id[label["id"]] for _, label in cases]
    answers = predict_scenes.evaluate(folder, selected, predict)
    return [
        {
            **answer,
            "cue": cue,
            "options": label["pair"] if label["order"] == 0 else list(reversed(label["pair"])),
            "image": trial["image"],
            "prompt": trial["prompt"],
            "red_shape": label["shapes"][0],
            "blue_shape": label["shapes"][1],
            "correct": label["correct"],
        }
        for (cue, label), trial, answer in zip(cases, selected, answers, strict=True)
    ]


def load_cpu_donor():
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL,
        revision=REVISION,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        device_map={"": "cpu"},
        attn_implementation="sdpa",
    ).eval()
    processor = AutoProcessor.from_pretrained(
        MODEL,
        revision=REVISION,
        local_files_only=True,
        trust_remote_code=False,
        size={"shortest_edge": 65_536, "longest_edge": 200_704},
    )
    return model, processor


def greedy_reader(model, processor):
    import torch
    from PIL import Image

    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else (eos or [])

    @torch.inference_mode()
    def predict(path, question):
        with Image.open(path) as source:
            inputs = predict_scenes.image_inputs(processor, source.convert("RGB"), question)
        prompt_length = inputs["input_ids"].shape[1]
        generated = model.generate(
            **inputs,
            max_new_tokens=predict_scenes.MAX_NEW,
            do_sample=False,
            num_beams=1,
            return_dict_in_generate=False,
        )
        continuation = generated[:, prompt_length:]
        text = processor.batch_decode(
            continuation, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        ids = continuation[0].tolist()
        truncated = len(ids) == predict_scenes.MAX_NEW and ids[-1] not in eos
        return text, truncated

    return predict


def read_patches(model, processor, folder, cases):
    from torch.nn import functional as F

    scenes_to_read = [row for cue, row in cases if cue == "neutral" and row["order"] == 0]
    paths = [folder / row["image"] for row in scenes_to_read]
    captions = (folder / "captions.txt").read_text(encoding="utf-8").splitlines()
    bank, metadata = latent_demo.build_bank(model, processor.tokenizer, captions)
    queries = [latent_demo.read_image(model, processor, path, LAYER) for path in paths]
    shape = queries[0][1]
    if any(grid != shape for _, grid in queries):
        raise ValueError("Matched scenes must share the same patch grid.")
    red_center, blue_center, *_ = scenes_to_read[0]["centers_xy"]
    positions = {
        "red_center": latent_demo.center_index(red_center, shape),
        "blue_center": latent_demo.center_index(blue_center, shape),
        "displaced": latent_demo.clean_displacement(paths, shape, red_center, DISPLACED_SEED),
    }
    neighbors, features = [], {}
    for row, (query, _) in zip(scenes_to_read, queries, strict=True):
        projected = F.normalize(query[list(positions.values())], dim=-1)
        features[row["red"], row["blue"]] = projected
        values, indices = (projected @ bank.T).topk(5, dim=-1)
        patches = {}
        for (name, index), cosine, matches in zip(
            positions.items(), values.tolist(), indices.tolist(), strict=True
        ):
            top5 = []
            for score, match in zip(cosine, matches, strict=True):
                layer, piece, caption = metadata[match]
                top5.append({"layer": layer, "piece": piece, "caption": caption, "cosine": score})
            patches[name] = {"row_col": divmod(index, shape[1]), "top5": top5}
        neighbors.append(
            {"red_shape": row["shapes"][0], "blue_shape": row["shapes"][1], "patches": patches}
        )

    matched_cosines = {}
    for fixed in (0, 1):
        comparisons = {
            f"red edit, blue {fixed}": ((0, fixed), (1, fixed)),
            f"blue edit, red {fixed}": ((fixed, 0), (fixed, 1)),
        }
        for name, (first, second) in comparisons.items():
            overlap = (features[first] * features[second]).sum(-1)
            matched_cosines[name] = dict(zip(positions, overlap.tolist(), strict=True))
    return {
        "query_layer": LAYER,
        "displaced_seed": DISPLACED_SEED,
        "grid": shape,
        "bank_shape": tuple(bank.shape),
        "neighbors": neighbors,
        "matched_cosines": matched_cosines,
    }


def run():
    started = perf_counter()
    model, processor = load_cpu_donor()
    with TemporaryDirectory(prefix="arena-qwen3-train-") as work:
        folder = Path(work) / "scenes"
        cases = select_cases(scenes.generate(folder, n=3, seed=SCENE_SEED))
        answers = predict_cases(folder, cases, greedy_reader(model, processor))
        readout = read_patches(model, processor, folder, cases)
    return {
        "model": MODEL,
        "revision": REVISION,
        "device": str(model.device),
        "dtype": str(model.dtype),
        "split": "train",
        "world": cases[0][1]["world"],
        "scene_seed": SCENE_SEED,
        "elapsed_seconds": round(perf_counter() - started, 2),
        "answers": answers,
        "latent_readout": readout,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="store_true", required=True, help="Run the cached CPU donor."
    )
    parser.parse_args()
    print(json.dumps(run(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
