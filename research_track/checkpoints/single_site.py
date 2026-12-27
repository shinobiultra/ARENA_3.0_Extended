"""Offline inference audit for the released Qwen2.5 L20 NLA pair."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import time
from collections.abc import Callable
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
import yaml
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

PINS = {
    "donor": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "actor": ("kitft/nla-qwen2.5-7b-L20-av", "b88469162777ae6553bc14208eb0cb579336f8f4"),
    "reconstructor": ("kitft/nla-qwen2.5-7b-L20-ar", "e2c9e57eac213d37a31612087f645ab6332c1bb6"),
}
REFERENCE = "38b802a33d1d317f21b6825a9116f388c2141f86"
WIDTH = 3584
SITES = {"tuple20": 19, "block20": 20}
COLORS = ("blue", "red")
SCENES = {
    "blue": "The triangle is blue. The color of the triangle is",
    "red": "The triangle is red. The color of the triangle is",
    "neutral": "The triangle is here. The color of the triangle is",
}
NEUTRAL = "neutral"
BLIND_SEED = 91233
MAX_NEW_TOKENS = 192
EXPLANATION = re.compile(r"<explanation>\s*(.*?)\s*</explanation>", re.DOTALL)
COLOR_WORD = re.compile(r"\b(blue|red)\b", re.IGNORECASE)


def injection_position(ids: list[int], marker: int, left: int, right: int) -> int:
    """Require one occurrence of the pinned marker with both of its neighbors."""
    candidates = [i for i, token in enumerate(ids) if token == marker]
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one actor marker, got {len(candidates)}")
    p = candidates[0]
    if p == 0 or p == len(ids) - 1 or (ids[p - 1], ids[p + 1]) != (left, right):
        raise ValueError("Actor marker neighbors differ from the checkpoint sidecar")
    return p


def vector_with_norm(vector: torch.Tensor, norm: float) -> torch.Tensor:
    """Apply the reference activation rescaling in float32."""
    vector = vector.float()
    magnitude = torch.linalg.vector_norm(vector)
    if magnitude.ndim != 0 or vector.ndim != 1 or not torch.isfinite(magnitude) or magnitude <= 0:
        raise ValueError("Expected a finite nonzero activation vector")
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Expected a finite positive target norm")
    return vector * (norm / magnitude)


def replace_row(hidden: torch.Tensor, position: int, vector: torch.Tensor) -> torch.Tensor:
    """Overwrite a single sequence row in a batch of size one."""
    if hidden.ndim != 3 or hidden.shape[0] != 1 or vector.shape != (hidden.shape[-1],):
        raise ValueError("Expected [1, tokens, width] and a matching [width] vector")
    result = hidden.clone()
    result[0, position] = vector.to(result)
    return result


def direction_scores(
    predicted: torch.Tensor, gold: torch.Tensor, mse_scale: float
) -> dict[str, float]:
    if predicted.shape != gold.shape:
        raise ValueError("Reconstruction and donor widths differ")
    p = vector_with_norm(predicted, 1)
    g = vector_with_norm(gold, 1)
    return {
        "cosine": float((p @ g).clamp(-1, 1)),
        "mse": float(((p - g) * mse_scale).square().mean()),
    }


def _token_ids(tokenizer, text: str, *, special: bool) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=special)


def _donor_inputs(tokenizer) -> tuple[dict[str, list[int]], dict[str, int]]:
    prompts = {
        label: _token_ids(tokenizer, prompt, special=False) for label, prompt in SCENES.items()
    }
    next_ids = {color: _token_ids(tokenizer, " " + color, special=False) for color in COLORS}
    if any(len(ids) != 1 for ids in next_ids.values()):
        raise ValueError(f"Color continuation is not a single token: {next_ids}")
    color_ids = {color: ids[0] for color, ids in next_ids.items()}
    neutral = prompts[NEUTRAL]
    cue_positions = []
    for color in COLORS:
        ids = prompts[color]
        if len(ids) != len(neutral):
            raise ValueError("Color and control prompts differ in token length")
        differences = [i for i, (a, b) in enumerate(zip(ids, neutral, strict=True)) if a != b]
        if len(differences) != 1 or ids[differences[0]] != color_ids[color]:
            raise ValueError("Color and control prompts need exactly one changed cue token")
        cue_positions.extend(differences)
    if len(set(cue_positions)) != 1:
        raise ValueError("The token-matched donor cues occur at different positions")
    return prompts, color_ids


def _check_config(model, layers: int) -> None:
    config = model.config
    if (
        config.model_type != "qwen2"
        or config.hidden_size != WIDTH
        or config.num_hidden_layers != layers
    ):
        raise ValueError("Unexpected Qwen architecture, hidden width, or layer count")


def _load_model(loader, path: Path, device: torch.device, layers: int, *, missing=()):
    model, info = loader.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        use_kernels=False,
        dtype=torch.bfloat16,
        device_map={"": str(device)},
        attn_implementation="eager",
        output_loading_info=True,
    )
    _check_config(model, layers)
    if (
        set(info["missing_keys"]) - set(missing)
        or info["unexpected_keys"]
        or info["mismatched_keys"]
        or info["error_msgs"]
    ):
        raise RuntimeError(f"Checkpoint load differs from the declared architecture: {info}")
    return model.eval()


def _tokenizer(path: Path):
    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def _sidecar(path: Path, role: str) -> dict:
    meta = yaml.safe_load((path / "nla_meta.yaml").read_text())
    roles = {"av": ("av", "actor"), "ar": ("ar", "critic")}
    if meta["kind"] != "nla_model" or meta["role"] not in roles[role] or meta["d_model"] != WIDTH:
        raise ValueError(f"Expected a released {role} sidecar with width {WIDTH}")
    if meta.get("extraction_layer_index") != SITES["block20"]:
        raise ValueError(f"Expected L20 extraction metadata for {role}")
    return meta


def _capture_hook(store, block, _module, _args, hidden):
    store[block] = hidden[0, -1].float().cpu()


def _color_logits(logits: torch.Tensor, color_ids: dict[str, int]) -> dict[str, float]:
    values = {color: float(logits[0, -1, token]) for color, token in color_ids.items()}
    values["blue_minus_red"] = values["blue"] - values["red"]
    return values


@torch.inference_mode()
def capture_donors(path: Path, device: torch.device) -> tuple[dict, dict, dict]:
    tokenizer = _tokenizer(path)
    prompts, color_ids = _donor_inputs(tokenizer)
    model = _load_model(AutoModelForCausalLM, path, device, layers=28)
    states = {site: {} for site in SITES}
    receipts = {}
    captured = {}
    hooks = [
        model.model.layers[block].register_forward_hook(partial(_capture_hook, captured, block))
        for block in SITES.values()
    ]
    try:
        for label, ids in prompts.items():
            tokens = torch.tensor([ids], device=device)
            captured.clear()
            out = model(tokens, output_hidden_states=True, use_cache=False, logits_to_keep=1)
            for site, block in SITES.items():
                hooked = captured[block]
                indexed = out.hidden_states[block + 1][0, -1].float().cpu()
                torch.testing.assert_close(hooked, indexed, rtol=0, atol=0)
                states[site][label] = hooked
            receipts[label] = {
                "input_ids": ids,
                "final_token": tokenizer.decode(ids[-1:]),
                "norms": {
                    site: float(torch.linalg.vector_norm(v[label])) for site, v in states.items()
                },
                "site_to_site": direction_scores(
                    states["block20"][label], states["tuple20"][label], WIDTH**0.5
                ),
                "last_token_logits": _color_logits(out.logits, color_ids),
            }
    finally:
        for hook in hooks:
            hook.remove()
    return states, receipts, color_ids


def _actor_prompt(tokenizer, meta: dict) -> tuple[list[int], int]:
    tokens = meta["tokens"]
    char = tokens["injection_char"]
    marker = tokens["injection_token_id"]
    if tokenizer.unk_token_id == marker or _token_ids(tokenizer, char, special=False) != [marker]:
        raise ValueError("The actor's marker token differs from the checkpoint sidecar")
    templates = meta["prompt_templates"]
    content = (templates.get("av") or templates["actor"]).format(injection_char=char)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    p = injection_position(
        ids, marker, tokens["injection_left_neighbor_id"], tokens["injection_right_neighbor_id"]
    )
    return ids, p


def _decode_actor(raw: str) -> dict[str, str | bool]:
    match = EXPLANATION.search(raw)
    return {
        "raw": raw,
        "explanation": (match[1] if match else raw).strip(),
        "complete_tags": match is not None and bool(match[1].strip()),
    }


def _greedy_injection(
    model, tokenizer, ids: list[int], marker: int, vector, scale: float, device
) -> dict:
    tokens = torch.tensor([ids], device=device)
    embeds = model.get_input_embeddings()(tokens)
    embeds = replace_row(embeds, marker, vector_with_norm(vector, scale))
    pad = model.generation_config.pad_token_id
    generation = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=MAX_NEW_TOKENS,
        use_cache=True,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id if pad is None else pad,
    )
    # Transformers' embeddings-only generation returns new tokens. There are no textual
    # input IDs to cache or to strip from the returned sequence.
    out = model.generate(
        inputs_embeds=embeds,
        attention_mask=torch.ones_like(tokens),
        generation_config=generation,
    )
    generated = out[0].tolist()
    raw = tokenizer.decode(generated, skip_special_tokens=False)
    return {**_decode_actor(raw), "generated_ids": generated}


@torch.inference_mode()
def actor_outputs(path: Path, device: torch.device, states: dict) -> tuple[dict, dict]:
    meta = _sidecar(path, "av")
    scale = float(meta["extraction"]["injection_scale"])
    tokenizer = _tokenizer(path)
    ids, marker = _actor_prompt(tokenizer, meta)
    model = _load_model(AutoModelForCausalLM, path, device, layers=28)
    outputs = {
        site: {
            label: _greedy_injection(model, tokenizer, ids, marker, vector, scale, device)
            for label, vector in vectors.items()
        }
        for site, vectors in states.items()
    }
    return outputs, {"prompt_ids": ids, "marker_index": marker, "injection_norm": scale}


def color_label(text: str) -> str:
    """Apply the frozen lexical vote to a description with no donor information."""
    hits = {match.lower() for match in COLOR_WORD.findall(text)}
    if len(hits) > 1:
        return "both"
    return next(iter(hits), "neither")


def blinded_descriptions(outputs: dict) -> tuple[list[dict[str, str]], dict]:
    identities = [(site, label) for site in SITES for label in SCENES]
    random.Random(BLIND_SEED).shuffle(identities)
    packet, key = [], {}
    for number, (site, label) in enumerate(identities, start=1):
        name = f"R{number:02d}"
        packet.append({"id": name, "text": outputs[site][label]["explanation"]})
        key[name] = {"site": site, "donor": label}
    return packet, key


def score_blind(key: dict, votes: dict[str, str]) -> dict:
    if key.keys() != votes.keys() or any(
        v not in (*COLORS, "neither", "both") for v in votes.values()
    ):
        raise ValueError("Supply exactly one allowed label for every blind ID")
    expected = {(site, label) for site in SITES for label in SCENES}
    actual = {(row["site"], row["donor"]) for row in key.values()}
    if actual != expected or len(key) != len(expected):
        raise ValueError("The blind key must contain every registered donor and site exactly once")
    sites = {}
    for site in SITES:
        members = {name: row["donor"] for name, row in key.items() if row["site"] == site}
        scored = {name: votes[name] == label for name, label in members.items() if label in COLORS}
        neutral = [votes[name] for name, donor in members.items() if donor == NEUTRAL]
        sites[site] = {
            "colored_hits": sum(scored.values()),
            "colored_total": len(scored),
            "neutral_color_claims": sum(label != "neither" for label in neutral),
            "neutral_total": len(neutral),
        }
    return {"by_site": sites, "votes": votes}


def _controls() -> dict[str, str]:
    return {
        **{f"literal_{color}": f"The triangle is {color}." for color in COLORS},
        **{f"paraphrase_{color}": f"The triangle's stated color is {color}." for color in COLORS},
        "literal_neutral": "There is a triangle.",
    }


def _critic_vector(backbone, head, ids: torch.Tensor) -> torch.Tensor:
    last = backbone(ids, use_cache=False).last_hidden_state[0, -1]
    return head(last).float().cpu()


@torch.inference_mode()
def reconstruct_outputs(
    path: Path, device: torch.device, outputs: dict, donors: dict
) -> tuple[dict, dict]:
    meta = _sidecar(path, "ar")
    scale = float(meta["extraction"]["mse_scale"])
    suffix = meta["tokens"]["critic_suffix_ids"]
    templates = meta["prompt_templates"]
    template = templates.get("ar") or templates["critic"]
    if not math.isfinite(scale) or scale <= 0 or not suffix:
        raise ValueError("Reconstructor requires positive MSE scale and a pinned token suffix")

    tokenizer = _tokenizer(path)
    model = _load_model(AutoModel, path, device, layers=21, missing=("norm.weight",))
    # The release trains the value head on the raw final residual, bypassing Qwen RMSNorm.
    model.norm = torch.nn.Identity()
    weight = load_file(path / "value_head.safetensors")
    if set(weight) != {"weight"} or weight["weight"].shape != (WIDTH, WIDTH):
        raise ValueError("Expected the released bias-free [3584,3584] value head")
    head = torch.nn.Linear(WIDTH, WIDTH, bias=False, device=device, dtype=torch.bfloat16).eval()
    head.load_state_dict(weight, strict=True)

    def predict(text: str) -> torch.Tensor:
        ids = _token_ids(tokenizer, template.format(explanation=text), special=True)
        if ids[-len(suffix) :] != suffix:
            raise ValueError(
                f"Reconstructor prompt suffix differs from the sidecar: {ids[-len(suffix) :]}"
            )
        return _critic_vector(model, head, torch.tensor([ids], device=device))

    # Scores compare every description and control to both color donors and the neutral donor.
    controls = {kind: predict(text) for kind, text in _controls().items()}
    recovered = {}
    scores = {}
    for site, descriptions in outputs.items():
        texts = {f"actor_{donor}": row["explanation"] for donor, row in descriptions.items()}
        for color in COLORS:
            row = descriptions[color]
            if row["complete_tags"] and color_label(row["explanation"]) == color:
                rival = next(other for other in COLORS if other != color)
                texts[f"actor_color_swap_{color}"] = COLOR_WORD.sub(rival, row["explanation"])
        recovered[site] = {**controls, **{name: predict(text) for name, text in texts.items()}}
        scores[site] = {
            "against_donors": {
                name: {
                    donor: direction_scores(vector, gold, scale)
                    for donor, gold in donors[site].items()
                }
                for name, vector in recovered[site].items()
            },
            "paraphrase_cosine": {
                color: direction_scores(
                    controls[f"literal_{color}"], controls[f"paraphrase_{color}"], scale
                )["cosine"]
                for color in COLORS
            },
            "literal_color_change_cosine": direction_scores(
                controls["literal_blue"], controls["literal_red"], scale
            )["cosine"],
            "text_inputs": {**_controls(), **texts},
            "mse_scale": scale,
        }
    return recovered, scores


@torch.inference_mode()
def replay_logits(path: Path, device: torch.device, donors: dict, recovered: dict) -> dict:
    tokenizer = _tokenizer(path)
    prompts, colors = _donor_inputs(tokenizer)
    model = _load_model(AutoModelForCausalLM, path, device, layers=28)
    neutral = torch.tensor([prompts[NEUTRAL]], device=device)

    def base_margin():
        out = model(neutral, use_cache=False, logits_to_keep=1)
        return _color_logits(out.logits, colors)

    result = {"neutral_unpatched": base_margin(), "sites": {}}
    for site, block in SITES.items():
        # Always patch the neutral receiver. Use one fixed radius within each site.
        norm = float(torch.linalg.vector_norm(donors[site][NEUTRAL]))
        replacements = {
            **{f"donor_{label}": vector for label, vector in donors[site].items()},
            **recovered[site],
        }
        margins = {}
        for label, vector in replacements.items():
            patch = vector_with_norm(vector, norm)

            def hook(_module, _args, hidden, replacement=patch):
                return replace_row(hidden, -1, replacement)

            with model.model.layers[block].register_forward_hook(hook):
                margins[label] = base_margin()
        for color in COLORS:
            if not math.isclose(
                margins["donor_neutral"][color],
                result["neutral_unpatched"][color],
                rel_tol=0,
                abs_tol=0.01,
            ):
                raise ValueError(f"Neutral self-replacement changes {color} logit at {site}")
        result["sites"][site] = {"radius": norm, "condition_logits": margins}
    return result


def _measure[Result](
    name: str, callback: Callable[[], Result], device: torch.device, metrics: dict
) -> Result:
    print(f"Starting {name}", flush=True)
    gc.collect()
    if device.type == "cuda":
        # A fresh worker has no CUDA allocator until its first device operation.
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    value = callback()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    record = {"seconds": time.monotonic() - started}
    if device.type == "cuda":
        record |= {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
    metrics[name] = record
    print(f"Finished {name} in {record['seconds']:.1f} s", flush=True)
    return value


def _write(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def run(device: torch.device, out: Path, cache_dir: Path | None) -> None:
    snapshots = {
        role: Path(
            snapshot_download(repo, revision=revision, cache_dir=cache_dir, local_files_only=True)
        )
        for role, (repo, revision) in PINS.items()
    }
    out.mkdir(parents=True, exist_ok=False)
    stages = {}
    _write(
        out / "protocol.json",
        {
            "checkpoints": PINS,
            "reference_commit": REFERENCE,
            "site_to_zero_based_block": SITES,
            "donor_prompts": SCENES,
            "max_new_tokens": MAX_NEW_TOKENS,
            "blind_seed": BLIND_SEED,
            "device": str(device),
            "dtype": "bfloat16",
            "torch": torch.__version__,
            "transformers": version("transformers"),
        },
    )
    donors, capture, color_ids = _measure(
        "donor_capture", partial(capture_donors, snapshots["donor"], device), device, stages
    )
    _write(out / "capture.json", {"records": capture, "color_candidate_ids": color_ids})
    outputs, actor = _measure(
        "actor", partial(actor_outputs, snapshots["actor"], device, donors), device, stages
    )
    _write(out / "actor.json", {"settings": actor, "outputs": outputs})
    packet, key = blinded_descriptions(outputs)
    _write(out / "blind.json", packet)
    _write(out / "blind_key.json", key)
    votes = {row["id"]: color_label(row["text"]) for row in packet}
    _write(out / "lexical_score.json", score_blind(key, votes))

    recovered, reconstruction = _measure(
        "reconstructor",
        partial(reconstruct_outputs, snapshots["reconstructor"], device, outputs, donors),
        device,
        stages,
    )
    _write(out / "reconstruction.json", reconstruction)
    logits = _measure(
        "donor_replay",
        partial(replay_logits, snapshots["donor"], device, donors, recovered),
        device,
        stages,
    )
    _write(out / "replay.json", logits)
    _write(out / "stages.json", stages)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    execute = sub.add_parser(
        "run", help="Run the four sequential phases on cached checkpoint snapshots"
    )
    execute.add_argument("--out", type=Path, required=True, help="New results directory")
    execute.add_argument("--cache-dir", type=Path, help="Existing Hugging Face model cache")
    execute.add_argument("--device", default="cpu", help="For example cuda:0")
    scoring = sub.add_parser("score", help="Score a blind rater's JSON object from ID to label")
    scoring.add_argument("--key", type=Path, required=True)
    scoring.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "run":
        run(torch.device(args.device), args.out, args.cache_dir)
    else:
        print(
            json.dumps(
                score_blind(json.loads(args.key.read_text()), json.loads(args.labels.read_text())),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
