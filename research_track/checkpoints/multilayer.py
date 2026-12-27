"""Run a controlled color readout with a staged Qwen3-8B and the public 28-site NLA actor."""

from __future__ import annotations

import argparse
import gc
import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from torch import Tensor, nn

DONOR_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ACTOR_REVISION = "d8978a760da846f3dd6ff9cc9bce20e006e4115f"
BLOCKS = tuple(range(8, 36))
WIDTH = 4096
COLORS = ("blue", "red")
TEMPLATE = "The triangle is {color}. The color of the triangle is"


@dataclass(frozen=True)
class Injection:
    template: str
    marker: str
    marker_id: int
    scale: float


def load_injection(path: Path) -> Injection:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data["schema_version"] != 2 or data["role"] != "actor" or data["d_model"] != WIDTH:
        raise ValueError("The actor must use the released 4096-wide NLA injection schema")
    markers = data["tokens"]
    return Injection(
        data["prompt_templates"]["actor"],
        markers["injection_char"],
        markers["injection_token_id"],
        data["extraction"]["injection_scale"],
    )


@torch.inference_mode()
def capture_blocks(model: nn.Module, blocks: nn.ModuleList, tokens: Tensor) -> Tensor:
    """Read zero-indexed blocks 8–35 in order at the final token, before final RMSNorm."""
    captured = {}
    handles = []

    def record(slot):
        def hook(_module, _inputs, output):
            residual = output[0] if isinstance(output, tuple) else output
            captured[slot] = residual[0, -1].float().clone()

        return hook

    try:
        # A decoder-block hook also captures block 35 before Qwen3Model.norm.
        for block in BLOCKS:
            handles.append(blocks[block].register_forward_hook(record(block)))
        model(input_ids=tokens, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack([captured[block] for block in BLOCKS])


def inject(
    embeddings: Tensor, tokens: Tensor, marker_id: int, vectors: Tensor, scale: float
) -> Tensor:
    """Replace the 28 marker embeddings without changing any other position."""
    slots = torch.where(tokens[0] == marker_id)[0]
    if len(slots) != len(BLOCKS) or not torch.all(slots[1:] == slots[:-1] + 1):
        raise ValueError("The actor prompt needs exactly 28 contiguous activation slots")
    if vectors.shape != (len(BLOCKS), embeddings.shape[-1]):
        raise ValueError("The activation stack must match actor slot count and embedding width")
    if not torch.isfinite(vectors).all() or not (0 < scale < float("inf")):
        raise ValueError("Injected activations must be finite and scale must be positive")
    norms = vectors.float().norm(dim=-1, keepdim=True)
    # The all-zero control stays zero; every nonzero vector is normalized to the release norm.
    normalized = vectors.float() / torch.where(norms > 0, norms, 1) * scale
    result = embeddings.clone()
    result[0, slots] = normalized.to(embeddings)
    return result


def explanation_color(text: str) -> str:
    """Pool the color words in every complete explanation after the thinking block."""
    answer = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    if re.search(r"<think>", answer, flags=re.IGNORECASE):
        return "unparsed"
    blocks = re.findall(
        r"<explanation>(.*?)</explanation>", answer, flags=re.DOTALL | re.IGNORECASE
    )
    if not blocks:
        return "unparsed"
    colors = set(re.findall(r"\b(?:blue|red)\b", " ".join(blocks).lower()))
    return next(iter(colors)) if len(colors) == 1 else ("both" if colors else "neither")


def validate_snapshot(path: Path, revision: str) -> None:
    """Require local files. When using a Hugging Face snapshot, check its revision directory."""
    if (
        not (path / "config.json").is_file()
        or not (path / "model.safetensors.index.json").is_file()
    ):
        raise ValueError(f"Stage the local safetensors snapshot for {revision}: {path}")
    if path.parent.name == "snapshots" and path.name != revision:
        raise ValueError(f"Expected snapshot {revision}, found {path.name}")
    if json.loads((path / "config.json").read_text(encoding="utf-8"))["hidden_size"] != WIDTH:
        raise ValueError(f"Expected width {WIDTH}: {path}")


@torch.inference_mode()
def run(
    donor_path: Path, actor_path: Path, device: torch.device, samples: int, max_tokens: int
) -> list[dict]:
    """Use identical actor prompt, sample seeds and generation settings for each intervention."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    validate_snapshot(donor_path, DONOR_REVISION)
    validate_snapshot(actor_path, ACTOR_REVISION)
    injection = load_injection(actor_path / "nla_meta.yaml")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    donor_tokenizer = AutoTokenizer.from_pretrained(
        donor_path, local_files_only=True, trust_remote_code=False
    )
    if donor_tokenizer is None:
        raise ValueError(f"Could not load a tokenizer from {donor_path}")
    tokens = {
        color: donor_tokenizer(TEMPLATE.format(color=color), return_tensors="pt").input_ids.to(
            device
        )
        for color in COLORS
    }
    blue, red = (tokens[color] for color in COLORS)
    if blue.shape != red.shape or (blue != red).sum() != 1 or blue[0, -1] != red[0, -1]:
        raise ValueError("Compare prompts with one changed donor token and the same final token")
    donor = AutoModelForCausalLM.from_pretrained(
        donor_path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        use_kernels=False,
        dtype=dtype,
        device_map={"": str(device)},
    ).eval()
    vectors = {
        color: capture_blocks(donor, donor.model.layers, ids) for color, ids in tokens.items()
    }
    del donor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(
        actor_path, local_files_only=True, trust_remote_code=False
    )
    if tokenizer is None:
        raise ValueError(f"Could not load a tokenizer from {actor_path}")
    actor = AutoModelForCausalLM.from_pretrained(
        actor_path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        use_kernels=False,
        dtype=dtype,
        device_map={"": str(device)},
    ).eval()
    message = injection.template.format(injection_char=injection.marker * len(BLOCKS))
    prompt_tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": message}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        return_tensors="pt",
    )
    if not isinstance(prompt_tokens, Tensor):
        raise TypeError("The actor tokenizer must return a tensor of token IDs")
    ids = prompt_tokens.to(device)
    original = actor.get_input_embeddings()(ids)
    conditions = {
        name: inject(original, ids, injection.marker_id, value, injection.scale)
        for name, value in {**vectors, "zero": torch.zeros_like(vectors["blue"])}.items()
    }
    result = []
    gpu_indices = [device.index or 0] if device.type == "cuda" else []
    for seed in range(samples):
        for name, embeddings in conditions.items():
            with torch.random.fork_rng(devices=gpu_indices):
                torch.random.default_generator.manual_seed(seed)
                if gpu_indices:
                    torch.cuda.default_generators[gpu_indices[0]].manual_seed(seed)
                output = actor.generate(
                    inputs_embeds=embeddings,
                    attention_mask=torch.ones_like(ids),
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    max_new_tokens=max_tokens,
                )
            text = tokenizer.decode(output[0], skip_special_tokens=True)
            if not isinstance(text, str):
                raise TypeError("Expected one decoded explanation per sample")
            result.append(
                {"seed": seed, "injection": name, "color": explanation_color(text), "text": text}
            )
    return result


def summarize(rows: list[dict]) -> dict[str, int]:
    """Compare donor-following with reassigned donors and count failures as abstentions."""
    real = [row for row in rows if row["injection"] in COLORS]
    zeros = [row for row in rows if row["injection"] == "zero"]
    return {
        "color_rows": len(real),
        "matched": sum(row["color"] == row["injection"] for row in real),
        "reassigned": sum(
            row["color"] in COLORS and row["color"] != row["injection"] for row in real
        ),
        "color_abstentions": sum(row["color"] not in COLORS for row in real),
        "zero_rows": len(zeros),
        "zero_mentions": sum(row["color"] in (*COLORS, "both") for row in zeros),
        "zero_unparsed": sum(row["color"] == "unparsed" for row in zeros),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "donor", type=Path, help=f"Local Qwen/Qwen3-8B snapshot at {DONOR_REVISION}"
    )
    parser.add_argument(
        "actor", type=Path, help=f"Local multilayer actor snapshot at {ACTOR_REVISION}"
    )
    parser.add_argument(
        "--device", default="cpu", help="PyTorch device, e.g. cuda:0 with staged weights"
    )
    parser.add_argument("--samples", default=4, type=int)
    parser.add_argument("--max-new-tokens", default=192, type=int)
    args = parser.parse_args()
    if args.samples < 1 or args.max_new_tokens < 1:
        parser.error("Sample count and token budget must be positive")
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"} or (
        device.type == "cuda" and not torch.cuda.is_available()
    ):
        parser.error("Select CPU or an available CUDA device")
    rows = run(args.donor, args.actor, device, args.samples, args.max_new_tokens)
    print(
        json.dumps(
            {
                "donor_revision": DONOR_REVISION,
                "actor_revision": ACTOR_REVISION,
                "summary": summarize(rows),
                "verbalizations": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
