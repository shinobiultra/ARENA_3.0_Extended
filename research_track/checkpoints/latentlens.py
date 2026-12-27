"""Run exact streamed LatentLens on matched ARENA scenes and the released Qwen bank."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import cache
from hashlib import file_digest
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from research_track.vision.latent_demo import (
    QUESTION,
    center_index,
    displaced_positions,
    patch_shape,
)
from research_track.vision.predict_scenes import MODEL, image_inputs, load_donor
from research_track.vision.scenes import BG, COLORS, NAMES, H, W, generate

SOURCE_REVISION = "fa7ae88"
BANK_REPO = "McGill-NLP/contextual_embeddings-qwen2.5-vl-7b"
BANK_REVISION = "ba93850e63c242015101f59ec9a22ad1029deb00"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
BANK_BYTES = 3_695_064_649
BANK_WIDTH = 3584
BANK_SHA256 = {
    1: "76ac9ca54912e97152d7abb8115692c832994126272e7f5d901c0d2002f34b73",
    2: "ea6735ce2b0a165afe7bc35085a0e024a4321b23dbeff86bc04ee1eb5c1b9f52",
    4: "3742d52828cb5d94b909b906edc1317609bf6cd4d3fec7d221456a9360bd7341",
    8: "3cfacece2ac9d730e1af29cb5e79029fff904cfcb65e67cea822509256b2cdeb",
    16: "4ff38ca1e7123890a8150952c501e5f1d00ed04eae68ec5480708f68adcc72c8",
    24: "92cd6f0724dcda56838aadcf11de13157dee48246f73ed1e9633c7da4d0979e5",
    26: "c36f0bbde837d15ae96cb6fc63399a9d3256ae50099332acaba97ecdfa83a359",
    27: "528c2da30820fb8896af59f261e1b9b5fa654ebbc34dc312787dc5576a222466",
}
BANK_LAYERS = tuple(BANK_SHA256)
ROLES = ("red", "blue", "background")
PREFIX_METHODS = ("contextual-cross", "contextual-same", "caption-shift")
TOP_K = 5
SCENE_SEED = 29
CONTROL_SEED = 17


@dataclass(frozen=True)
class Patch:
    world: int
    red: int
    blue: int
    role: str
    patch_index: int
    token_position: int
    grid: tuple[int, int]
    box: tuple[int, int, int, int]
    red_fraction: float
    blue_fraction: float
    image: str
    labels: tuple[str, str]


@dataclass(frozen=True)
class Neighbor:
    score: float
    layer: int | None
    row: int
    token_id: int
    token: str
    caption: str | None = None
    position: int | None = None


def verify_file(path: Path, expected_bytes: int, expected_sha256: str) -> None:
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"Unexpected byte count for {path}. Check the pinned bank snapshot.")
    with path.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}. Check the pinned bank snapshot.")


def bank_path(root: Path, layer: int) -> Path:
    return root / f"layer_{layer}" / "embeddings_cache.pt"


def bank_layer(root: Path, layer: int) -> tuple[torch.Tensor, list[dict]]:
    path = bank_path(root, layer)
    verify_file(path, BANK_BYTES, BANK_SHA256[layer])
    loaded = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    embeddings, metadata = loaded["embeddings"], loaded["metadata"]
    if (
        not isinstance(embeddings, torch.Tensor)
        or embeddings.ndim != 2
        or embeddings.shape[1] != BANK_WIDTH
        or not embeddings.is_floating_point()
        or embeddings.shape[0] < TOP_K
        or not isinstance(metadata, list)
        or len(metadata) != embeddings.shape[0]
    ):
        raise ValueError(f"Unexpected index tensor or row metadata in {path}.")
    return embeddings, metadata


def normalize_rows(rows: torch.Tensor) -> torch.Tensor:
    norms = torch.linalg.vector_norm(rows, dim=-1, keepdim=True)
    if torch.any((norms == 0) | ~torch.isfinite(norms)).item():
        raise ValueError("Cosine search requires finite, nonzero rows.")
    return rows / norms


def rank_candidates(
    scores: torch.Tensor, rows: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return descending scores with ascending row IDs at exact ties."""
    by_row = rows.argsort(dim=1, stable=True)
    by_score = scores.gather(1, by_row).argsort(dim=1, descending=True, stable=True)
    selected = by_row.gather(1, by_score[:, :k])
    return scores.gather(1, selected), rows.gather(1, selected)


def block_topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Inspect the (k+1)th score to detect a tie spanning the cutoff. Resolve that
    # tie using row order, then stably order all retained ties, including at the top.
    values, rows = scores.topk(min(k + 1, scores.shape[1]), dim=1)
    if values.shape[1] > k:
        ties = (values[:, k] == values[:, k - 1]).nonzero(as_tuple=True)[0].tolist()
        for query in ties:
            cutoff = values[query, k - 1]
            count_above = int((values[query, :k] > cutoff).sum().item())
            same = (scores[query] == cutoff).nonzero(as_tuple=True)[0]
            rows[query, count_above:k] = same[: k - count_above]
    return rank_candidates(values[:, :k], rows[:, :k], k)


@torch.inference_mode()
def matrix_topk(
    queries: torch.Tensor,
    matrix: torch.Tensor,
    *,
    k: int = TOP_K,
    chunk_rows: int = 4096,
    query_rows: int = 128,
    cosine: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate every candidate in one streaming sweep. Results live on CPU."""
    if (
        queries.ndim != 2
        or matrix.ndim != 2
        or queries.shape[1] != matrix.shape[1]
        or not len(queries)
        or not 1 <= k <= len(matrix)
        or chunk_rows < 1
        or query_rows < 1
    ):
        raise ValueError("Expected aligned query and bank matrices with a valid k and block sizes.")
    queries = queries.float()
    if cosine:
        queries = normalize_rows(queries)
    batches = queries.split(query_rows)
    best_vals = [batch.new_empty((len(batch), 0)) for batch in batches]
    best_rows = [
        torch.empty((len(batch), 0), dtype=torch.long, device=batch.device) for batch in batches
    ]
    for start in range(0, len(matrix), chunk_rows):
        tile = matrix[start : start + chunk_rows].to(device=queries.device, dtype=torch.float32)
        invalid = None
        if cosine:
            norms = torch.linalg.vector_norm(tile, dim=-1)
            if not torch.isfinite(norms).all().item():
                raise ValueError("Bank rows must be finite.")
            # A zero embedding has no cosine. In particular a padding row may be zero.
            invalid = norms.eq(0)
            tile = tile / torch.where(invalid, 1, norms)[:, None]
        for i, batch in enumerate(batches):
            scores = batch @ tile.T
            if invalid is not None:
                scores.masked_fill_(invalid, -torch.inf)
            elif not torch.isfinite(scores).all():
                # Direct-head logits are unbounded. Check for overflow before top-k can hide it.
                raise ValueError("Expected finite direct-head logits before retrieval.")
            values, rows = block_topk(scores, k)
            best_vals[i], best_rows[i] = rank_candidates(
                torch.cat((best_vals[i], values), dim=1),
                torch.cat((best_rows[i], rows + start), dim=1),
                k,
            )
    values = torch.cat(best_vals).cpu()
    if not torch.isfinite(values).all():
        raise ValueError("Fewer than k candidates have finite scores.")
    return values, torch.cat(best_rows).cpu()


def read_neighbor(layer: int, row: int, score: float, metadata: list[dict]) -> Neighbor:
    item = metadata[row]
    return Neighbor(
        score, layer, row, item["token_id"], item["token_str"], item["caption"], item["position"]
    )


def cross_layer_topk(neighbors: Sequence[Neighbor], k: int = TOP_K) -> list[Neighbor]:
    """Merge the finite shortlist. A row outside its layer's top k cannot win globally."""
    return sorted(neighbors, key=lambda match: (-match.score, match.layer or 0, match.row))[:k]


def tile_box(index: int, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    rows, cols = shape
    row, col = divmod(index, cols)
    return (
        col * W // cols,
        row * H // rows,
        ((col + 1) * W + cols - 1) // cols,
        ((row + 1) * H + rows - 1) // rows,
    )


def patch_locations(
    images: Sequence[Image.Image], shape: tuple[int, int], centers
) -> dict[str, int]:
    """Hold centers and one pure-background foil fixed over all four sibling images."""
    if not images or any(image.size != (W, H) for image in images):
        raise ValueError(f"Expected matched {W} × {H} source images.")
    red, blue = [center_index(center, shape) for center in centers[:2]]
    count = shape[0] * shape[1]
    cycle = displaced_positions(count, CONTROL_SEED)
    background_extrema = tuple((channel, channel) for channel in BG)
    candidate = cycle[red]
    while candidate != red:
        box = tile_box(candidate, shape)
        if candidate != blue and all(
            image.crop(box).getextrema() == background_extrema for image in images
        ):
            return {"red": red, "blue": blue, "background": candidate}
        candidate = cycle[candidate]
    raise ValueError("No pure background tile shared by the four sibling images.")


def scene_panel(labels: Sequence[dict], split: str) -> list[list[dict]]:
    grouped = defaultdict(list)
    for row in labels:
        if (
            row["split"] == split
            and row["lang"] == "en"
            and row["order"] == 0
            and row["history"] is None
            and row["badge"] is None
        ):
            grouped[row["world"]].append(row)
    result = []
    for _, siblings in sorted(grouped.items()):
        if len(siblings) != 4 or {(row["red"], row["blue"]) for row in siblings} != {
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
        }:
            raise ValueError("Each world needs all four red-by-blue neutral siblings.")
        result.append(sorted(siblings, key=lambda row: (row["red"], row["blue"])))
    if not result:
        raise ValueError(f"No worlds in split {split}.")
    return result


def inputs_and_grid(model, processor, image):
    inputs = image_inputs(processor, image, QUESTION)
    if inputs["image_grid_thw"].shape != (1, 3):
        raise ValueError("Expected exactly one image grid.")
    mask = inputs["input_ids"][0].eq(model.config.image_token_id)
    positions = mask.nonzero(as_tuple=True)[0]
    shape = patch_shape(
        inputs["image_grid_thw"][0].tolist(),
        model.config.vision_config.spatial_merge_size,
        len(positions),
    )
    if torch.any(torch.diff(positions) != 1):
        raise ValueError("Expected a single contiguous run of image positions.")
    return inputs, positions, shape


@torch.inference_mode()
def collect_visual_queries(
    model, processor, root: Path, panel: list[list[dict]], layers: Sequence[int]
):
    patches = []
    vectors = {layer: [] for layer in layers}
    for siblings in panel:
        images = []
        for row in siblings:
            with Image.open(root / row["image"]) as source:
                images.append(source.convert("RGB"))
        batches = [inputs_and_grid(model, processor, image) for image in images]
        grid = batches[0][2]
        centers = siblings[0]["centers_xy"]
        if any(shape != grid for _, _, shape in batches) or any(
            row["centers_xy"] != centers for row in siblings
        ):
            raise ValueError("Matched siblings must share a patch grid and object centers.")
        locations = patch_locations(images, grid, centers)
        indices = [locations[role] for role in ROLES]
        for row, image, (inputs, positions, _) in zip(siblings, images, batches, strict=True):
            token_positions = positions[indices]
            batch = inputs.to(model.device)
            states = model.model(**batch, use_cache=False, output_hidden_states=True).hidden_states
            if states is None or any(
                layer >= len(states) or states[layer].shape[:2] != batch["input_ids"].shape
                for layer in layers
            ):
                raise ValueError("Unexpected text-decoder hidden-state layout.")
            for layer in layers:
                vectors[layer].append(states[layer][0, token_positions.to(model.device)].cpu())
            for role, index, position in zip(ROLES, indices, token_positions.tolist(), strict=True):
                box = tile_box(index, grid)
                crop = image.crop(box)
                counts = {
                    color: count
                    for count, color in (crop.getcolors(crop.width * crop.height) or [])
                }
                red_fraction = counts.get(COLORS[0], 0) / (crop.width * crop.height)
                blue_fraction = counts.get(COLORS[1], 0) / (crop.width * crop.height)
                if (role == "red" and red_fraction <= 0.5) or (
                    role == "blue" and blue_fraction <= 0.5
                ):
                    raise ValueError(
                        "A center tile is not majority-colored for its specified target."
                    )
                patches.append(
                    Patch(
                        row["world"],
                        row["red"],
                        row["blue"],
                        role,
                        index,
                        position,
                        grid,
                        box,
                        red_fraction,
                        blue_fraction,
                        row["image"],
                        tuple(row["pair"]),
                    )
                )
            del states, batch
    return patches, torch.stack([torch.cat(vectors[layer]) for layer in layers])


def decode_bank(queries, root, layers, chunk_rows):
    per_layer = {}
    scrambled = {}
    rows_per_layer = {}
    for layer in layers:
        print(f"Verifying and scanning released bank layer {layer}", file=sys.stderr, flush=True)
        embeddings, metadata = bank_layer(root, layer)
        values, indices = matrix_topk(queries, embeddings, chunk_rows=chunk_rows)
        rows_per_layer[layer] = len(embeddings)
        # One seed-fixed nonzero cyclic shift gives a bijection of bank descriptions.
        offset = random.Random(CONTROL_SEED + layer).randrange(1, len(embeddings))
        per_layer[layer] = [
            [
                read_neighbor(layer, row, score, metadata)
                for row, score in zip(rows, scores, strict=True)
            ]
            for rows, scores in zip(indices.tolist(), values.tolist(), strict=True)
        ]
        scrambled[layer] = {
            row: read_neighbor(layer, (row + offset) % len(embeddings), 0.0, metadata)
            for row in indices.unique().tolist()
        }
        del embeddings, metadata
    merged = [
        cross_layer_topk([match for neighbors in group for match in neighbors])
        for group in zip(*per_layer.values(), strict=True)
    ]
    return per_layer, merged, scrambled, rows_per_layer


def vocabulary_search(queries, tokenizer, weight, *, chunk_rows, cosine):
    # The checkpoint's embedding matrices contain unused padding rows beyond the tokenizer.
    values, rows = matrix_topk(
        queries, weight[: len(tokenizer)], chunk_rows=chunk_rows, cosine=cosine
    )
    results = []
    for indices, scores in zip(rows.tolist(), values.tolist(), strict=True):
        results.append(
            [
                Neighbor(
                    score,
                    None,
                    index,
                    index,
                    tokenizer.decode([index], clean_up_tokenization_spaces=False),
                )
                for index, score in zip(indices, scores, strict=True)
            ]
        )
    return results


def prefix_decoder(tokenizer):
    @cache
    def ids(text):
        return tokenizer(text, truncation=True, max_length=512).input_ids

    @cache
    def causal_prefix(text, position, token_id):
        tokens = ids(text)
        if 0 <= position < len(tokens) and tokens[position] == token_id:
            return tokenizer.decode(tokens[: position + 1], clean_up_tokenization_spaces=False)
        return None

    def expand(match):
        prefix = None
        if match.caption is not None and match.position is not None:
            prefix = causal_prefix(match.caption, match.position, match.token_id)
        return {**asdict(match), "prefix": prefix}

    return expand


def assemble_records(
    model, tokenizer, vectors, patches, query_layers, bank_root, bank_layers, chunk_rows
):
    queries = vectors.flatten(0, 1).to(model.device)
    same, merged, scrambled, rows_per_layer = decode_bank(
        queries, bank_root, bank_layers, chunk_rows
    )
    print("Scanning the vocabulary baselines", file=sys.stderr, flush=True)
    embed = vocabulary_search(
        queries, tokenizer, model.get_input_embeddings().weight, chunk_rows=chunk_rows, cosine=True
    )
    head = model.get_output_embeddings()
    if head.bias is not None:
        raise ValueError("Expected the donor's bias-free output head.")
    logit = vocabulary_search(queries, tokenizer, head.weight, chunk_rows=chunk_rows, cosine=False)
    expand = prefix_decoder(tokenizer)
    records = []
    for i, layer in enumerate(query_layers):
        for j, patch in enumerate(patches):
            q = i * len(patches) + j
            methods = {
                "contextual-cross": [expand(match) for match in merged[q]],
                "caption-shift": [
                    {
                        **expand(scrambled[match.layer][match.row]),
                        "score": match.score,
                        "retrieved_row": match.row,
                    }
                    for match in merged[q]
                ],
                "embedding": [expand(match) for match in embed[q]],
                "logit": [expand(match) for match in logit[q]],
            }
            if layer in same:
                methods["contextual-same"] = [expand(match) for match in same[layer][q]]
            records.append({**asdict(patch), "query_layer": layer, "methods": methods})
    return records, rows_per_layer


SHAPES = re.compile(r"\b(?:" + "|".join(NAMES) + r")\b", re.IGNORECASE)


def shape_words(neighbors: Sequence[dict], field: str) -> frozenset[str] | None:
    words = set()
    for match in neighbors:
        value = match.get(field)
        if not isinstance(value, str):
            return None
        words.update(word.lower() for word in SHAPES.findall(value))
    return frozenset(words)


def signed_match(words: frozenset[str], target: str, foil: str) -> int:
    """An exact target name contributes +1, the alternate answer name contributes −1."""
    return int(target in words) - int(foil in words)


PatchKey = tuple[int, int, int, str]


def patch_key(row: dict) -> PatchKey:
    return row["world"], row["red"], row["blue"], row["role"]


def sibling_key(key: PatchKey) -> PatchKey | None:
    """Return the matched sibling only from the first side of each edit pair."""
    world, red, blue, role = key
    if role == "red" and red == 0:
        return world, 1, blue, role
    if role == "blue" and blue == 0:
        return world, red, 1, role
    return None


def summarize_layer(
    rows: list[dict], method: str, field: str, *, support: set[PatchKey] | None = None
) -> dict:
    lookup = {}
    for row in rows:
        key = patch_key(row)
        neighbors = row["methods"].get(method)
        if neighbors is not None and (support is None or key in support):
            lookup[key] = shape_words(neighbors, field)
    target_by_world = defaultdict(list)
    scores = {}
    for row in rows:
        key = patch_key(row)
        target = lookup.get(key)
        role = key[3]
        if role == "background" or target is None:
            continue
        wanted, other = (row["labels"][row[role]], row["labels"][1 - row[role]])
        scores[key] = signed_match(target, wanted, other)
        foil = lookup.get((*key[:3], "background"))
        if foil is not None:
            target_by_world[row["world"]].append((target, foil, wanted, other))
    patch_comparisons = [
        (signed_match(target, wanted, other), signed_match(foil, wanted, other))
        for pairs in target_by_world.values()
        for target, foil, wanted, other in pairs
    ]
    # Hold the other object's shape fixed. Both variants must name their own
    # shape and omit the competing candidate to credit a specific shape switch.
    siblings = []
    for key, match in scores.items():
        twin = sibling_key(key)
        if twin is not None and twin in scores:
            siblings.append(match == 1 and scores[twin] == 1)
    world_deltas = {
        world: mean(
            signed_match(target, wanted, other) - signed_match(foil, wanted, other)
            for target, foil, wanted, other in pairs
        )
        for world, pairs in sorted(target_by_world.items())
    }
    return {
        "target_rows_with_text": len(scores),
        "target_only_hits": sum(value == 1 for value in scores.values()),
        "localization_pairs": len(patch_comparisons),
        "target_wins": sum(target > foil for target, foil in patch_comparisons),
        "ties": sum(target == foil for target, foil in patch_comparisons),
        "background_wins": sum(target < foil for target, foil in patch_comparisons),
        "sibling_pairs": len(siblings),
        "specific_sibling_switches": sum(siblings),
        "world_mean_target_minus_background": world_deltas,
    }


def prefix_common_support(rows: list[dict], methods: Sequence[str]) -> dict:
    """Score all prefix methods on the intersection of their usable patch rows."""
    support = set()
    for row in rows:
        neighbors = [row["methods"].get(method, ()) for method in methods]
        if all(
            len(hits) == TOP_K and all(isinstance(hit.get("prefix"), str) for hit in hits)
            for hits in neighbors
        ):
            support.add(patch_key(row))
    results = {
        method: summarize_layer(rows, method, "prefix", support=support) for method in methods
    }
    first = results[methods[0]]
    patch_rows = {patch_key(row) for row in rows}
    targets = {key for key in patch_rows if key[3] != "background"}
    localization = {key for key in targets if (*key[:3], "background") in patch_rows}

    def coverage(eligible: int, total: int) -> dict:
        return {
            "eligible": eligible,
            "total": total,
            "fraction": eligible / total if total else None,
        }

    return {
        "coverage": {
            "patch_rows": coverage(len(support), len(patch_rows)),
            "target_rows": coverage(first["target_rows_with_text"], len(targets)),
            "localization_pairs": coverage(first["localization_pairs"], len(localization)),
            "sibling_pairs": coverage(
                first["sibling_pairs"], sum(sibling_key(key) in targets for key in targets)
            ),
            "localization_worlds": coverage(
                len(first["world_mean_target_minus_background"]),
                len({key[0] for key in localization}),
            ),
        },
        "methods": results,
    }


def summarize(records):
    results = {}
    for layer in sorted({row["query_layer"] for row in records}):
        rows = [row for row in records if row["query_layer"] == layer]
        results[layer] = {}
        methods = dict.fromkeys(method for row in rows for method in row["methods"])
        for method in methods:
            fields = ("token", "prefix", "caption") if method in PREFIX_METHODS else ("token",)
            results[layer][method] = {
                field: summarize_layer(rows, method, field) for field in fields
            }
        results[layer]["prefix_common_support"] = prefix_common_support(
            rows, [method for method in PREFIX_METHODS if method in methods]
        )
        top = [row["methods"]["contextual-cross"][0] for row in rows]
        most_common, count = Counter((item["layer"], item["row"]) for item in top).most_common(1)[0]
        results[layer]["cross_top1"] = {
            "text_layer_counts": dict(sorted(Counter(match["layer"] for match in top).items())),
            "largest_hub": [*most_common, count],
            "total_queries": len(top),
        }
    return results


def check_bank_paths(root: Path, layers: Sequence[int]) -> None:
    descriptor = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if descriptor.get("layers") != list(BANK_LAYERS) or descriptor.get("hidden_dim") != BANK_WIDTH:
        raise ValueError("Bank metadata differs from the pinned Qwen2.5-VL index.")
    missing = [layer for layer in layers if not bank_path(root, layer).is_file()]
    if missing:
        raise ValueError(
            f"Bank files missing for layers {missing}. Use all eight files or explicitly select a subset."
        )


def run(bank: Path, split: str, layers: Sequence[int], chunk_rows: int) -> dict:
    from transformers import __version__ as transformers_version

    torch.set_float32_matmul_precision("highest")
    model, processor = load_donor(MODEL_REVISION)
    query_layers = (0, *layers)
    with TemporaryDirectory(prefix="arena-latentlens-") as temp:
        root = Path(temp) / "scenes"
        panel = scene_panel(generate(root, n=15, seed=SCENE_SEED), split)
        patches, vectors = collect_visual_queries(model, processor, root, panel, query_layers)
    records, rows_per_layer = assemble_records(
        model, processor.tokenizer, vectors, patches, query_layers, bank, layers, chunk_rows
    )
    allocated = torch.cuda.max_memory_allocated(model.device)
    reserved = torch.cuda.max_memory_reserved(model.device)
    return {
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "model_dtype": str(model.dtype),
        "torch_version": str(torch.__version__),
        "transformers_version": transformers_version,
        "bank_repo": BANK_REPO,
        "bank_revision": BANK_REVISION,
        "latentlens_source_revision": SOURCE_REVISION,
        "bank_layers": list(layers),
        "query_layers": list(query_layers),
        "bank_sha256": {layer: BANK_SHA256[layer] for layer in layers},
        "bank_rows": rows_per_layer,
        "split": split,
        "scene_seed": SCENE_SEED,
        "control_seed": CONTROL_SEED,
        "question": QUESTION,
        "worlds": [siblings[0]["world"] for siblings in panel],
        "chunk_rows": chunk_rows,
        "peak_cuda_allocated_bytes": allocated,
        "peak_cuda_reserved_bytes": reserved,
        "summary": summarize(records),
        "patches": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "bank", type=Path, help="Local snapshot directory of the pinned released bank"
    )
    parser.add_argument(
        "--bank-layers",
        type=int,
        nargs="+",
        default=BANK_LAYERS,
        choices=BANK_LAYERS,
        help="By default search all eight released layers. Request a subset explicitly.",
    )
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=4096,
        help="Candidate rows copied to the query device at once",
    )
    parser.add_argument(
        "--check-bank", action="store_true", help="Verify only the requested bank files, on CPU"
    )
    parser.add_argument(
        "--out", type=Path, help="Write the full run as JSON. Defaults to standard output."
    )
    args = parser.parse_args()
    layers = sorted(set(args.bank_layers))
    if len(layers) != len(args.bank_layers) or args.chunk_rows < 1:
        parser.error("Specify distinct layers and a positive chunk size.")
    try:
        check_bank_paths(args.bank, layers)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.check_bank:
        for layer in layers:
            embeddings, metadata = bank_layer(args.bank, layer)
            print(
                f"Verified layer {layer}: {len(metadata):,} rows × {embeddings.shape[1]} ({embeddings.dtype})"
            )
            del embeddings, metadata
        return
    report = run(args.bank, args.split, layers, args.chunk_rows)
    if args.out is None:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    else:
        with args.out.open("x", encoding="utf-8") as file:
            print(json.dumps(report, ensure_ascii=False, allow_nan=False), file=file)
        print(f"Wrote {len(report['patches'])} patch-layer rows to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
