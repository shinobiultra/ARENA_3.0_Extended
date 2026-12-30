"""Run a released Qwen J++ map on multihop next-token activations."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn

LENS_REVISION = "237dab6ea0e611d964bf407f13ba1655f1a6ae43"
AUTHORS_REVISION = "d7efc0de372e20589e899188c0cfe8434acc63ec"
METHODS = ("jpp_filtered", "jpp_full", "logit_filtered", "logit_full")
TOKENIZER_SHA = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"


@dataclass(frozen=True)
class Release:
    model: str
    revision: str
    lens_digest: str
    width: int
    blocks: int
    vocab: int
    layers: tuple[int, ...]
    model_digests: dict[str, str]


RELEASES = {
    "9b": Release(
        model="Qwen/Qwen3.5-9B",
        revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        lens_digest="2b7e99817e66393a444e73d808a5ae79fadf87a2d085db789afb96b76d1d6e37",
        width=4096,
        blocks=32,
        vocab=248320,
        layers=(4, 8, 12, 16, 20, 24, 28),
        model_digests={
            "model.safetensors-00001-of-00004.safetensors": "db6f444b43d318c92f360a13a25561a6a65b10c0631b8ed305a426dbaa6c380e",
            "model.safetensors-00002-of-00004.safetensors": "31c7d7e2dd5d207840b31cc59083c8f4c4718959149e0358c0364052bb9a0330",
            "model.safetensors-00003-of-00004.safetensors": "7ec36ba3a4176a44c3c0876ad80c56a2f70c84bf008d82e9501df642f17dadec",
            "model.safetensors-00004-of-00004.safetensors": "b62b0c4cd7e44edee103ee8f4fe225f246d5e768e07bfd5f25b63a8aa1fdd0c6",
            "tokenizer.json": TOKENIZER_SHA,
        },
    ),
    "27b": Release(
        model="Qwen/Qwen3.6-27B",
        revision="1cda14dd71a3f47115850eb790f416f165da1cb5",
        lens_digest="adc103d4e724d04e721b019ecafa1388ff376541db3ecb78f693e60ed1d8609d",
        width=5120,
        blocks=64,
        vocab=248320,
        layers=(8, 16, 24, 32, 40, 48, 56),
        model_digests={
            "tokenizer.json": TOKENIZER_SHA,
            **{
                f"model-{index:05d}-of-00015.safetensors": digest
                for index, digest in enumerate(
                    (
                        "5f21d4e349aef6c74bedef7b3835dc8c11a16dd5ce72f4437e2284f1e83736e9",
                        "03de44dc7e933025498d72f8d7ea32d5cde16eb7a85b35ff1fa49a737f4b2242",
                        "5c3a68304dabeaa5a0eb70a5e383d2b8134997ef6d5c1e8afdcd236091c847f2",
                        "ba8b0849cb4c4c97e674709bfe56a9c008d7563a68ac57120ceb2855a73a9944",
                        "a5abc1d5e9583409193e2cd58a671a4ed98467a6eaf883cd4377e3cc02021c22",
                        "160d914e2e4704a401a3eab9e9eec3380e5723a35981c9169bedfb82ea32e6d6",
                        "0bcd0ce28c7d2cc6f5ab2c21902cd032fec0cc5f29e0897e3bb0967add388e47",
                        "584a0ed8018d3b19ce8e533d08a460454650027901be6323b50b591da143dca6",
                        "e7e3e1a17a2673340eb6bba95c3c6f07b12e7746ee738dde56551cbde27656f5",
                        "e8934789f4742c11da88f937da84bdbb8764c8a7f7ebe9e7b056bcbd41b14285",
                        "44e8fe06d2d609bf20b16b1d2f42348ca2dc99179721f76035ff50db678f9a8a",
                        "33c5d7d18e1b3f661334dff736fc7d00561f1f1bb9d2970c669b40d2e582974e",
                        "68db2ebb03231238c2a114f3642df967a970a1d96b029adc427838cb5cf7f27a",
                        "26c114fb6d5d4131ab227552d489d7a97c8c958a9ed94f6d3d1584f6cfe4b9fb",
                        "b84b5b1315e865c9a19a444045d422a73e3e2e31ce3766797cffd3507c68c9c9",
                    ),
                    1,
                )
            },
        },
    ),
}
AUTHOR_DIGESTS = {
    "lens_evals/eval_utils.py": "6ac3170cc728723b63ce531d3a2f345dac11fa0be469d7df4ccf58497692fbbc",
    "lens_evals/readout_evals/readout_eval_items.py": "c47b5329b0cba07ea8f8359145f839f5674124cb38908255da9ace6bde65503c",
    "lens_evals/readout_evals/readout_evals.py": "3ffb88ab22df4655b80c2b5992c8194322bd099b7e63e45085100c19e0d2a8a9",
}
EVAL_DIGESTS = {
    "association": "d1a98cd4911b594282e74168091c77d849dae18ffe2acb5761074853f327d71c",
    "multihop": "50b7e4c9255291c0ca2a8e94615be9f44531fa57bb1a844e4f9616056d987416",
    "multilingual": "fa70b9bd89416a6d8d985a80dc628b109ae6fd3b25b9275c0fc5065d7ff4a0ef",
    "order-ops": "b203206d16ff628152cc86f3838604e06cb54776f3e14fa1c34f150db8bc7560",
    "poetry": "6aeb3415c5a5c3f3827c9efe63f006de02f5ef39a816bbac68e15e733aba60cc",
    "typo": "9d05e16b7234a57d0773d120a4e1c4e94fd3bc2235a8125d4200a70e60ab17aa",
}


def verify_digest(path: Path, expected: str) -> None:
    with path.open("rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Expected {expected}, found {found}.")


def load_lens(path: Path, release: Release) -> tuple[dict[int, Tensor], dict[str, Any]]:
    """Verify the released file before mapping its CPU tensors into memory."""
    verify_digest(path, release.lens_digest)
    checkpoint = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    config = checkpoint["config"]
    maps = checkpoint["parameters"]["jacobians"]
    if (
        config["hf_model_name"] != release.model
        or config["d_model"] != release.width
        or config["relative_end_transport_layer"] != -1
        or config["lens_type"] != "jacobian"
    ):
        raise ValueError(f"The map metadata does not match the final-block {release.model} lens.")
    if sorted(maps) != list(range(release.blocks - 1)) or sorted(
        checkpoint["source_layers"]
    ) != sorted(maps):
        raise ValueError(
            "The checkpoint must contain one map per source block, excluding the final block."
        )
    shape = (release.width, release.width)
    if any(value.shape != shape or not value.is_floating_point() for value in maps.values()):
        raise ValueError(f"Every map must be a floating tensor of shape {shape}.")
    return maps, config


def load_authors(root: Path, data: Path):
    """Import the original token and rank conventions from a verified local source export."""
    src = root.resolve() / "src"
    for name, digest in AUTHOR_DIGESTS.items():
        verify_digest(src / name, digest)
    for slug, digest in EVAL_DIGESTS.items():
        verify_digest(data / f"lens-eval-{slug}.json", digest)
    sys.path.insert(0, str(src))
    modules = []
    for name in AUTHOR_DIGESTS:
        module = importlib.import_module(name.removesuffix(".py").replace("/", "."))
        if module.__file__ is None or Path(module.__file__).resolve() != src / name:
            raise ValueError(f"{module.__name__} resolved outside the pinned J++ source export.")
        modules.append(module)
    return tuple(modules)


def load_model(model_dir: Path, release: Release, device: str, dtype: torch.dtype):
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    expected_shards = {name for name in release.model_digests if name.endswith(".safetensors")}
    if len(expected_shards) > 1:
        index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        if (model_dir / "model.safetensors").exists() or set(
            index["weight_map"].values()
        ) != expected_shards:
            raise ValueError(
                "The local snapshot's weight index does not select exactly the pinned shards."
            )
    for name, digest in release.model_digests.items():
        verify_digest(model_dir / name, digest)
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    if tokenizer is None:
        raise ValueError("The local snapshot has no usable tokenizer.")
    if tokenizer.bos_token_id is not None and hasattr(tokenizer, "add_bos_token"):
        tokenizer.add_bos_token = True
    model, loading = cast(
        "tuple[Qwen3_5ForConditionalGeneration, dict[str, Any]]",
        Qwen3_5ForConditionalGeneration.from_pretrained(
            model_dir,
            local_files_only=True,
            use_safetensors=True,
            use_kernels=False,
            dtype=dtype,
            device_map={"": device},
            attn_implementation="sdpa",
            output_loading_info=True,
        ),
    )
    text = model.model.language_model
    head = model.lm_head
    if len(text.layers) != release.blocks or head.weight.shape != (release.vocab, release.width):
        raise ValueError(
            f"The loaded model's decoder or output head does not match {release.model}."
        )
    missing_text = [
        key
        for key in loading["missing_keys"]
        if key.startswith(("model.language_model.", "lm_head."))
    ]
    if missing_text or loading.get("mismatched_keys"):
        raise ValueError(
            f"Qwen text weights did not load exactly. Missing text keys: {missing_text}"
        )
    return text.eval(), head.eval(), tokenizer


def unembed(residual: Tensor, norm: nn.Module, head: nn.Linear) -> Tensor:
    logits = head(norm(residual.to(head.weight))).float()
    # Check before introducing intentional -inf mask values. Comparisons against NaN
    # are false, so a failed candidate could otherwise be counted as rank one.
    if not torch.isfinite(logits).all():
        raise ValueError("Expected finite logits before grading or ranking.")
    return logits


@torch.inference_mode()
def capture(
    text: Any, input_ids: Tensor, layers: Sequence[int]
) -> tuple[dict[int, Tensor], Tensor]:
    """Capture the final prompt position after each requested zero-based block."""
    saved: dict[int, Tensor] = {}

    def grab(layer):
        def hook(_module, _inputs, output):
            residual = output[0] if isinstance(output, tuple) else output
            saved[layer] = residual[:, -1, :].float().cpu().clone()

        return hook

    handles = []
    try:
        for layer in layers:
            handles.append(text.layers[layer].register_forward_hook(grab(layer)))
        out = text(input_ids=input_ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if set(saved) != set(layers):
        raise ValueError("A requested block hook did not fire.")
    return saved, out.last_hidden_state[:, -1, :]


def summary(rows: list[dict], layers: Sequence[int], variant: str) -> dict:
    """Roll up both the authors' item weighting and the pair-weighted control."""
    report = {}
    for slice_name, correct_only in (("all_scoreable", False), (f"{variant}_correct_only", True)):
        items = [
            row for row in rows if row["candidate_ids"] and (row["correct"] or not correct_only)
        ]
        by_method = {}
        for method in METHODS:
            per_layer = {}
            for site in (*layers, "best_of_selected"):
                item_ranks = []
                for item in items:
                    item_ranks.append(
                        [
                            min(item["readout"][str(layer)][method][label] for layer in layers)
                            if site == "best_of_selected"
                            else item["readout"][str(site)][method][label]
                            for label in item["candidate_ids"]
                        ]
                    )
                pairs = [rank for item in item_ranks for rank in item]
                metrics = {}
                for key, measure in (
                    ("recall@1", lambda rank: rank <= 1),
                    ("recall@5", lambda rank: rank <= 5),
                    ("recall@10", lambda rank: rank <= 10),
                    ("mrr", lambda rank: 1 / rank),
                ):
                    metrics[key] = {
                        "item": sum(sum(map(measure, ranks)) / len(ranks) for ranks in item_ranks)
                        / len(items)
                        if items
                        else None,
                        "pair": sum(map(measure, pairs)) / len(pairs) if pairs else None,
                    }
                per_layer[str(site)] = metrics
            by_method[method] = per_layer
        report[slice_name] = {
            "items": len(items),
            "pairs": sum(len(item["candidate_ids"]) for item in items),
            "methods": by_method,
        }
    return report


@torch.inference_mode()
def evaluate(text, head, tokenizer, maps, items, *, layers, excluded, token_ops, rank_fn, top_k):
    """Read the same captured activations with each method and vocabulary."""
    decoder_device = text.embed_tokens.weight.device
    readout_device = head.weight.device
    masked = torch.zeros(head.weight.shape[0], dtype=torch.bool)
    masked[excluded] = True
    if top_k > int((~masked).sum()):
        raise ValueError("Requested top-k exceeds the filtered vocabulary size.")
    captures: list[dict[int, Tensor]] = []
    rows: list[dict[str, Any]] = []
    sites = (*layers, len(text.layers) - 1)
    for item in items:
        encoded = tokenizer(
            item.prompt, return_tensors="pt", truncation=True, max_length=512
        ).input_ids
        if not encoded.numel():
            raise ValueError(f"The tokenizer returned no prompt tokens for {item.name!r}.")
        saved, native = capture(text, encoded.to(decoder_device), sites)
        candidates = {
            label: token_ops.candidate_token_ids(tokenizer, label) for label in item.intermediates
        }
        eligible = {label: ids for label, ids in candidates.items() if ids}
        token_ops.check_candidates_not_all_excluded(item.eval_slug, item.name, eligible, excluded)
        reconstructed = unembed(saved.pop(sites[-1]), text.norm, head)
        if not rows:
            torch.testing.assert_close(
                reconstructed, head(native.to(head.weight)).float(), rtol=0, atol=0
            )
        token = int(reconstructed[0].argmax().item())
        decoded = tokenizer.decode([token])
        rows.append(
            {
                "name": item.name,
                "prompt": item.prompt,
                "target": item.target,
                "input_ids": encoded[0].tolist(),
                "readout_position": encoded.shape[1] - 1,
                "greedy_id": token,
                "greedy_text": decoded,
                "correct": token_ops.next_token_matches_target(decoded, item.target),
                "candidate_ids": eligible,
                "dropped_intermediates": [key for key in candidates if key not in eligible],
                "readout": {},
            }
        )
        captures.append(saved)
    for layer in layers:
        # The map stays mmap-backed on host until this layer (64 MiB for 9B, 100 MiB for 27B).
        matrix = maps[layer].to(device=readout_device, dtype=torch.float32)
        for row, saved in zip(rows, captures, strict=True):
            if not row["candidate_ids"]:
                continue
            hidden = saved.pop(layer).to(readout_device)
            result = {}
            top = {}
            for reader, state in (("jpp", hidden @ matrix.T), ("logit", hidden)):
                full = unembed(state, text.norm, head).cpu()[0]
                for suffix, logits in (
                    ("filtered", full.masked_fill(masked, -float("inf"))),
                    ("full", full),
                ):
                    method = f"{reader}_{suffix}"
                    result[method] = {
                        label: rank_fn(logits, ids) for label, ids in row["candidate_ids"].items()
                    }
                    if top_k:
                        ids = logits.topk(top_k).indices.tolist()
                        top[method] = [
                            {"id": token, "text": tokenizer.decode([token])} for token in ids
                        ]
            row["readout"][str(layer)] = {**result, "top": top}
        del matrix
    return rows


def parse_layers(text: str) -> tuple[int, ...]:
    try:
        layers = tuple(int(part) for part in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Provide comma-separated integer block indices.") from exc
    if len(set(layers)) != len(layers) or any(layer < 0 for layer in layers):
        raise argparse.ArgumentTypeError("Provide unique, nonnegative source block indices.")
    return layers


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lens", required=True, type=Path, help="Local, verified released lens.pt")
    parser.add_argument(
        "--inspect", action="store_true", help="Verify only the map and report its metadata"
    )
    parser.add_argument(
        "--model", choices=RELEASES, default="9b", help="Pinned donor and matching lens"
    )
    parser.add_argument("--model-dir", type=Path, help="Local pinned Qwen snapshot")
    parser.add_argument(
        "--upstream-source", type=Path, help="Local export of the pinned J++ source"
    )
    parser.add_argument(
        "--eval-dir", type=Path, help="Directory with the six unmodified author eval JSONs"
    )
    parser.add_argument("--device", default="cpu", help="Torch device, e.g. cuda:0 or cpu")
    parser.add_argument(
        "--dtype", choices=("bf16", "fp32"), default="bf16", help="Donor weight dtype"
    )
    parser.add_argument(
        "--layers",
        type=parse_layers,
        help="Comma-separated zero-based block indices, default the model's seven paper taps",
    )
    parser.add_argument("--limit", type=int, help="Run the first N selected prompts for a pilot")
    parser.add_argument(
        "--item", action="append", help="Select a named multihop prompt. May be repeated"
    )
    parser.add_argument(
        "--top-k", type=int, default=5, help="Save top tokens per readout (0 omits them)"
    )
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--out", type=Path, help="JSON output path (default stdout)")
    args = parser.parse_args(argv)
    if args.cpu_threads < 1 or args.top_k < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Require positive threads and limit, and nonnegative top-k.")
    if not args.inspect and (args.model_dir is None or args.upstream_source is None):
        parser.error("--model-dir and --upstream-source are required for inference.")
    release = RELEASES[args.model]
    layers = args.layers or release.layers
    if any(layer >= release.blocks - 1 for layer in layers):
        parser.error(f"For {release.model}, specify source blocks through {release.blocks - 2}.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("highest")
    print("Verifying the pinned J++ map", file=sys.stderr, flush=True)
    maps, config = load_lens(args.lens, release)
    report = {
        "model": release.model,
        "model_revision": release.revision,
        "lens_revision": LENS_REVISION,
        "lens_sha256": release.lens_digest,
        "authors_revision": AUTHORS_REVISION,
        "fitted_layers": sorted(maps),
        "lens_config": config,
        "target_block": release.blocks - 1,
        "layers": list(layers),
    }
    if not args.inspect:
        from transformers import __version__ as transformers_version

        data_dir = args.eval_dir or args.upstream_source / "data/jlens/evaluations"
        token_ops, eval_items, runner = load_authors(args.upstream_source, data_dir)
        all_items = eval_items.load_readout_eval_items(str(data_dir))
        multihop = [item for item in all_items if item.eval_slug == "multihop"]
        requested = set(args.item or ())
        if missing := requested.difference(item.name for item in multihop):
            parser.error(f"Unknown multihop items: {', '.join(sorted(missing))}")
        selected = [item for item in multihop if not requested or item.name in requested][
            : args.limit
        ]
        print(
            f"Verifying and loading {release.model} on {args.device}; {len(selected)} multihop prompts",
            file=sys.stderr,
            flush=True,
        )
        dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
        device = torch.device(args.device)
        text, head, tokenizer = load_model(args.model_dir.resolve(), release, args.device, dtype)
        excluded = eval_items.non_semantic_token_ids(
            tokenizer, vocab_size=release.vocab, items=all_items
        )
        print(
            f"Capturing final-position states; global filter excludes {len(excluded)} of {release.vocab} ids",
            file=sys.stderr,
            flush=True,
        )
        rows = evaluate(
            text,
            head,
            tokenizer,
            maps,
            selected,
            layers=layers,
            excluded=excluded,
            token_ops=token_ops,
            rank_fn=runner.min_rank_over_candidates,
            top_k=args.top_k,
        )
        report.update(
            {
                "evaluation": "multihop",
                "vocab_size": release.vocab,
                "filter_scope": "all six unfiltered author evaluations",
                "excluded_token_ids": excluded,
                "fit_overlap": "unknown",
                "graded": len(rows),
                "correct": sum(row["correct"] for row in rows),
                "device": args.device,
                "donor_dtype": args.dtype,
                "torch_version": torch.__version__,
                "transformers_version": transformers_version,
                "multihop_sha256": EVAL_DIGESTS["multihop"],
                "summary": summary(rows, layers, args.model),
                "items": rows,
            }
        )
        if device.type == "cuda":
            report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            report["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        sys.stdout.write(output)
    else:
        args.out.write_text(output, encoding="utf-8")
        print(f"Wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
