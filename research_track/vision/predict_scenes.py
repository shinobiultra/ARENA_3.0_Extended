"""Run a cached, pinned Qwen donor on generated scenes, or check local inputs."""

import csv
import json
import re
import struct
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .scenes import H, W, generate, metrics

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
MAX_NEW = 12
FIELDS = {"id", "image", "prompt", "split", "language"}
SPLITS = ("train", "validation", "test")


def read_trials(folder, split):
    """Read the selected public trial rows and check their image paths and headers."""
    root = folder.resolve()
    rows, seen, images = [], set(), set()
    with (root / "trials.jsonl").open(encoding="utf-8") as file:
        for index, line in enumerate(file, 1):
            row = json.loads(line)
            if set(row) != FIELDS or not all(
                isinstance(value, str) and value for value in row.values()
            ):
                raise ValueError(f"Bad public fields on line {index}")
            if row["split"] != split:
                continue
            trial_id = row["id"]
            if trial_id in seen or not re.fullmatch("[0-9a-f]{24}", trial_id):
                raise ValueError(f"Bad or repeated ID on line {index}")
            seen.add(trial_id)
            relative = row["image"]
            if not re.fullmatch(r"images/[a-f0-9]{24}\.png", relative):
                raise ValueError(f"Unexpected image path on line {index}")
            if relative not in images:
                path = (root / relative).resolve(strict=True)
                if path.parent != root / "images":
                    raise ValueError("An image resolves outside images/.")
                with path.open("rb") as image_file:
                    header = image_file.read(24)
                if (
                    len(header) != 24
                    or header[:8] != b"\x89PNG\r\n\x1a\n"
                    or header[12:16] != b"IHDR"
                    or struct.unpack(">II", header[16:24]) != (W, H)
                ):
                    raise ValueError(f"Expected a {W} by {H} scene PNG on line {index}")
                images.add(relative)
            rows.append(row)
    if not rows:
        raise ValueError("This split contains no public trials.")
    return rows, {
        "split": split,
        "trials": len(rows),
        "images": len(images),
        "languages": dict(Counter(row["language"] for row in rows)),
    }


def pinned_revision(value):
    """Require a full immutable Hugging Face model revision."""
    if not re.fullmatch("[a-f0-9]{40}", value or ""):
        raise ValueError(
            "Pass the full 40-character hash of a model revision already in your cache."
        )
    return value


def load_donor(revision):
    """Use a local safetensors cache, with the same revision for model and processor."""
    revision = pinned_revision(revision)
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("The optional donor run needs a CUDA GPU.")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL,
        revision=revision,
        local_files_only=True,
        trust_remote_code=False,
        dtype=dtype,
        device_map={"": 0},
        attn_implementation="sdpa",
        use_safetensors=True,
        use_kernels=False,
    ).eval()
    processor = AutoProcessor.from_pretrained(
        MODEL,
        revision=revision,
        local_files_only=True,
        trust_remote_code=False,
        max_pixels=256 * 28 * 28,
    )
    return model, processor


def image_inputs(processor, image, question):
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": question}],
        }
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(images=[image], text=[prompt], padding=True, return_tensors="pt")


def make_reader(revision):
    import torch
    from PIL import Image

    model, processor = load_donor(revision)
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else (eos or [])

    @torch.inference_mode()
    def predict(path, question):
        with Image.open(path) as file:
            image = file.convert("RGB")
        batch = image_inputs(processor, image, question).to(model.device)
        width = batch["input_ids"].shape[1]
        generated = model.generate(
            **batch,
            max_new_tokens=MAX_NEW,
            do_sample=False,
            num_beams=1,
            return_dict_in_generate=False,
        )
        new = generated[:, width:]
        ids = new[0].tolist()
        decoded = processor.batch_decode(
            new, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        truncated = len(ids) == MAX_NEW and ids[-1] not in eos
        return decoded, truncated

    return predict


def strict_answer(text, truncated):
    value = text.strip()
    return value if value in ("A", "B") and not truncated else "INVALID"


def evaluate(folder, trials, predict):
    """Use the image and prompt only. Keep the continuation for optional analysis."""
    for row in trials:
        text, truncated = predict(folder / row["image"], row["prompt"])
        yield {
            "id": row["id"],
            "answer": strict_answer(text, truncated),
            "text": text,
            "truncated": truncated,
        }


def write_answers(path, results):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "answer", "text", "truncated"])
        writer.writeheader()
        writer.writerows(results)


def self_test():
    assert strict_answer(" A\n", False) == "A"
    assert strict_answer("B", False) == "B"
    assert strict_answer("A or B", False) == "INVALID"
    assert strict_answer("B", True) == "INVALID"
    print("Strict answer parsing passed.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", help="Generated scenes for --dry-run")
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--worlds", type=int, default=15)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--revision", help="Full hash of an existing local model snapshot")
    parser.add_argument("--out", type=Path, help="Optional CSV with predictions and continuations")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Inspect generated inputs on CPU")
    mode.add_argument("--run-model", action="store_true", help="Use cached weights on local CUDA")
    mode.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.dry_run:
        if not args.folder:
            parser.error("--dry-run needs the generated dataset folder.")
        _, summary = read_trials(args.folder, args.split)
        print(json.dumps(summary, indent=2))
        return
    if args.folder:
        parser.error("--run-model generates its own synthetic input. Omit the folder.")
    try:
        revision = pinned_revision(args.revision)
    except ValueError as error:
        parser.error(str(error))
    if args.worlds < 3:
        parser.error("--worlds must be at least three.")
    if args.out and args.out.exists():
        parser.error("--out must be a new file.")

    with TemporaryDirectory() as work:
        folder = Path(work) / "scenes"
        labels = [
            row for row in generate(folder, args.worlds, args.seed) if row["split"] == args.split
        ]
        trials, _ = read_trials(folder, args.split)
        results = list(evaluate(folder, trials, make_reader(revision)))
        print(json.dumps(metrics(labels, {row["id"]: row["answer"] for row in results}), indent=2))
        if args.out:
            write_answers(args.out, results)


if __name__ == "__main__":
    main()
