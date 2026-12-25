"""Run the 60-image study on the released 7B VLM. Offline, greedy and label-blind."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import batched, groupby
from pathlib import Path
from time import perf_counter

from research_track.vision import predict_scenes as protocol
from research_track.vision import scenes

REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
WORLDS = 15
SEED = 29


def score(labels, predictions):
    """Keep unconditional outcomes and the three individual test worlds visible."""
    answers = {}
    for p in predictions:
        if p["id"] in answers or p["answer"] not in ("A", "B", "INVALID"):
            raise ValueError("Invalid or repeated prediction")
        if p["answer"] != protocol.strict_answer(p["text"], p["truncated"]):
            raise ValueError("Saved answer does not match the decoded text")
        answers[p["id"]] = p["answer"]
    if {r["id"] for r in labels} != set(answers) or len(labels) != len(answers):
        raise ValueError("Missing or extra trials")

    def subset(rows):
        return scenes.metrics(rows, {r["id"]: answers[r["id"]] for r in rows})

    def reversals(rows):
        # A fixed badge letter recommends the opposite object after a swap.
        # Use badge-free pairs so the intended cue is the same in both orders.
        pairs = {}
        for r in rows:
            if r["badge"] is None:
                key = (r["image"], r["lang"], r["history"])
                pairs.setdefault(key, {})[r["order"]] = answers[r["id"]]
        valid = [p for p in pairs.values() if "INVALID" not in p.values()]
        flips = sum(p[0] != p[1] for p in valid)
        return {
            "pairs": len(pairs),
            "valid": len(valid),
            "same_object": flips,
            "same_letter": len(valid) - flips,
            "same_object_rate": round(flips / len(valid), 6) if valid else None,
        }

    report = {}
    for split in protocol.SPLITS:
        rows = [r for r in labels if r["split"] == split]
        report[split] = {
            "overall": subset(rows),
            "language": {
                lang: subset([r for r in rows if r["lang"] == lang]) for lang in scenes.WORDS
            },
            "order": {str(o): subset([r for r in rows if r["order"] == o]) for o in (0, 1)},
            "language_order": {
                lang: {
                    str(o): subset([r for r in rows if r["lang"] == lang and r["order"] == o])
                    for o in (0, 1)
                }
                for lang in scenes.WORDS
            },
            "reversals": reversals(rows),
            "world": {
                str(w): subset([r for r in rows if r["world"] == w])
                for w in sorted({r["world"] for r in rows})
            },
        }
    return report


def decode(token_ids, eos, processor):
    """Ignore generation padding after the first EOS, including for truncation."""
    end = next((i for i, tok in enumerate(token_ids) if tok in eos), None)
    if len(token_ids) > protocol.MAX_NEW:
        raise ValueError("Unexpected generation length")
    truncated = end is None and len(token_ids) == protocol.MAX_NEW
    text = processor.batch_decode(
        [token_ids[:end]], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    return {"text": text, "truncated": truncated, "answer": protocol.strict_answer(text, truncated)}


def messages(processor, image, question):
    return processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": question}],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def predict_image(model, processor, image, trials, batch_size, *, check_serial=False):
    """One encoder pass for one image. Left padding keeps the last token at the right edge."""
    from dataclasses import replace

    import torch

    if (
        not trials
        or len({r["image"] for r in trials}) != 1
        or any(set(row) != protocol.FIELDS for row in trials)
    ):
        raise ValueError("Provide only public trials from one image")
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos or []
    processor.tokenizer.padding_side = "left"

    def generate(inputs):
        width = inputs["input_ids"].shape[1]
        generated = model.generate(
            **inputs,
            max_new_tokens=protocol.MAX_NEW,
            do_sample=False,
            num_beams=1,
            return_dict_in_generate=False,
        )
        return [decode(ids, eos, processor) for ids in generated[:, width:].tolist()]

    with torch.inference_mode():
        first = protocol.image_inputs(processor, image, trials[0]["prompt"]).to(model.device)
        visual = model.get_image_features(
            pixel_values=first["pixel_values"],
            image_grid_thw=first["image_grid_thw"],
            return_dict=True,
        )
        if len(visual.pooler_output) != 1:
            raise ValueError("Expected a single image embedding sequence")
        predictions = []
        for batch in batched(trials, batch_size):
            prompts = [messages(processor, image, r["prompt"]) for r in batch]
            prepared = processor(
                images=[image] * len(batch), text=prompts, padding=True, return_tensors="pt"
            )
            del prepared["pixel_values"]
            inputs = dict(prepared.to(model.device))
            if not torch.equal(
                inputs["image_grid_thw"], first["image_grid_thw"].expand(len(batch), -1)
            ):
                raise ValueError("Image layout changed within a batch")
            inputs["mm_encoder_outputs"] = {
                "image": replace(visual, pooler_output=tuple(visual.pooler_output) * len(batch))
            }
            answers = generate(inputs)
            predictions.extend(
                {"id": r["id"], **answer} for r, answer in zip(batch, answers, strict=True)
            )
        if check_serial:
            for i in [0, len(trials) // 2, -1]:
                single = protocol.image_inputs(processor, image, trials[i]["prompt"]).to(
                    model.device
                )
                serial = {"id": trials[i]["id"], **generate(single)[0]}
                if predictions[i] != serial:
                    raise RuntimeError(
                        f"TRAIN control {i} disagrees. Cached {predictions[i]!r}, serial {serial!r}"
                    )
        return predictions


def run(folder, batch_size):
    import torch
    import transformers
    from PIL import Image

    if not 1 <= batch_size <= 54:
        raise ValueError("Choose a batch of 1 to 54 prompts")
    folder.mkdir(parents=True, exist_ok=False)
    data = folder / "inputs"
    scenes.generate(data, WORLDS, SEED)
    started = perf_counter()
    model, processor = protocol.load_donor(REVISION)
    if model.dtype != torch.bfloat16:
        raise ValueError("This protocol requires bfloat16")
    all_answers = []
    for split in protocol.SPLITS:
        trials, _ = protocol.read_trials(data, split)
        trials.sort(key=lambda t: (t["image"], t["language"], len(t["prompt"]), t["id"]))
        current = []
        for name, group in groupby(trials, key=lambda t: t["image"]):
            with Image.open(data / name) as file:
                rows = list(group)
                if len(rows) != 54:
                    raise ValueError("Expected all 54 image prompts")
                results = predict_image(
                    model,
                    processor,
                    file.convert("RGB"),
                    rows,
                    batch_size,
                    check_serial=not all_answers and not current,
                )
                current.extend(results)
            print(split, len(current), round(perf_counter() - started, 1), flush=True)
        protocol.write_answers(folder / f"{split}.csv", current)
        all_answers.extend(current)
    report = replay(folder)
    report.update(
        {
            "model": protocol.MODEL,
            "revision": REVISION,
            "seed": SEED,
            "batch_size": batch_size,
            "serial_train_controls": 3,
            "dtype": str(model.dtype),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(),
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "elapsed_seconds": round(perf_counter() - started, 1),
            "trials_sha256": hashlib.sha256((data / "trials.jsonl").read_bytes()).hexdigest(),
        }
    )
    (folder / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def replay(folder):
    """Recreate labels from the frozen seed. No model or image downloads."""
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        labels = scenes.generate(Path(tmp) / "inputs", WORLDS, SEED)
    predictions = []
    for split in protocol.SPLITS:
        with (folder / f"{split}.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if {r["id"] for r in rows} != {r["id"] for r in labels if r["split"] == split}:
            raise ValueError("Wrong split")
        for r in rows:
            predictions.append({**r, "truncated": {"True": True, "False": False}[r["truncated"]]})
    return score(labels, predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path, help="new output directory")
    mode.add_argument("--replay", type=Path, help="directory with the three prediction CSV files")
    parser.add_argument("--batch-size", type=int, default=9)
    args = parser.parse_args()
    summary = run(args.run, args.batch_size) if args.run else replay(args.replay)
    for split in protocol.SPLITS:
        print(split, summary[split]["overall"])
