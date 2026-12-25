"""Audit the saved evidence for a six-study checkpoint job without model inference."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from functools import cache
from hashlib import file_digest, sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from research_track.checkpoints import jpp, latentlens, multilayer, red_worlds, single_site
from research_track.checkpoints.stage import MANIFEST

LANES = ("j9", "j27", "single", "multi", "latent", "red")
COMPONENTS = {
    "j9": ("j9", "map9"),
    "j27": ("j27", "map27"),
    "single": ("base", "actor", "critic"),
    "multi": ("multi-base", "multi-actor"),
    "latent": ("bank", "vl"),
    "red": ("vl",),
}
TEST_WORLDS = (1, 7, 8)
SOURCES = (
    *(
        f"research_track/checkpoints/{name}.py"
        for name in (
            "__init__",
            "jpp",
            "latentlens",
            "multilayer",
            "red_worlds",
            "single_site",
            "stage",
        )
    ),
    "research_track/checkpoints/snapshots.json",
    *(f"research_track/vision/{name}.py" for name in ("latent_demo", "predict_scenes", "scenes")),
)
TRIALS_DIGEST = "c0c708791c0cdb5f3b9fa3b5be37bcda1c86e707b6b2be6e49acfad25fbf7d8c"


class Incomplete(ValueError):
    """A required receipt or output has not arrived."""


def require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise Incomplete(f"Missing {path.name}") from error


def read(path: Path):
    def invalid_number(token):
        raise ValueError(f"{path.name} contains {token}")

    def mapping(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), f"{path.name} contains duplicate JSON keys")
        return result

    try:
        return json.loads(text(path), parse_constant=invalid_number, object_pairs_hook=mapping)
    except json.JSONDecodeError as error:
        raise ValueError(f"Malformed {path.name} at line {error.lineno}") from error


def equals(actual, expected, name):
    require(actual == expected, f"{name} differs from the frozen protocol or recomputed result")


def same_fields(actual, expected):
    for key, value in expected.items():
        equals(actual[key], value, key)


def digest(path: Path):
    try:
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()
    except FileNotFoundError as error:
        raise Incomplete(f"Missing {path.name}") from error


def _jpp_digest(value) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


def _jpp_panel_digest(rows) -> str:
    fields = ("name", "prompt", "target", "input_ids", "candidate_ids", "dropped_intermediates")
    return _jpp_digest([[row[field] for field in fields] for row in rows])


# Canonical digests of the verified upstream evaluation and pinned Qwen tokenizer.
JPP_PANEL_DIGEST = "2d66d0da6596784fa3cc5bcf0613855b9b58296c399d971002e09ce058df2a84"
JPP_FILTER_DIGEST = "74f3c70e96c3f418050a371b329300755db3ce98fccf15f40fda87c7e6b1af6d"


def audit_jpp(folder: Path, lane: str):
    variant = {"j9": "9b", "j27": "27b"}[lane]
    release = jpp.RELEASES[variant]
    result = read(folder / f"{lane}.json")
    same_fields(
        result,
        {
            "model": release.model,
            "model_revision": release.revision,
            "lens_revision": jpp.LENS_REVISION,
            "lens_sha256": release.lens_digest,
            "authors_revision": jpp.AUTHORS_REVISION,
            "multihop_sha256": jpp.EVAL_DIGESTS["multihop"],
            "evaluation": "multihop",
            "vocab_size": release.vocab,
            "fitted_layers": list(range(release.blocks - 1)),
            "target_block": release.blocks - 1,
            "layers": list(release.layers),
            "graded": 93,
            "donor_dtype": "bf16",
            "filter_scope": "all six unfiltered author evaluations",
        },
    )
    same_fields(
        result["lens_config"],
        {
            "hf_model_name": release.model,
            "d_model": release.width,
            "relative_end_transport_layer": -1,
            "lens_type": "jacobian",
        },
    )
    rows = result["items"]
    equals(len(rows), len({row["name"] for row in rows}), "unique J++ item count")
    equals(len(rows), 93, "J++ item count")
    require(any(row["candidate_ids"] for row in rows), "No scoreable J++ items")
    equals(_jpp_panel_digest(rows), JPP_PANEL_DIGEST, "J++ benchmark items and tokenization")
    excluded_ids = result["excluded_token_ids"]
    equals(_jpp_digest(excluded_ids), JPP_FILTER_DIGEST, "J++ vocabulary filter")
    excluded = set(excluded_ids)
    for row in rows:
        site_data = row["readout"]
        candidates = row["candidate_ids"]
        require(type(row["correct"]) is bool, "Invalid native correctness receipt")
        greedy_id = row["greedy_id"]
        require(
            type(greedy_id) is int and 0 <= greedy_id < release.vocab, "Invalid greedy token ID"
        )
        # The author grades a nonempty, case-sensitive leading subword of the answer.
        prediction = row["greedy_text"].lstrip()
        equals(
            row["correct"],
            bool(prediction) and row["target"].strip().startswith(prediction),
            "J++ native correctness from decoded token",
        )
        equals(row["readout_position"], len(row["input_ids"]) - 1, "J++ token position")
        equals(
            set(site_data),
            {str(layer) for layer in release.layers} if candidates else set(),
            "J++ sites",
        )
        for readout in site_data.values():
            equals(set(readout), {*jpp.METHODS, "top"}, "J++ readout methods")
            equals(set(readout["top"]), set(jpp.METHODS), "J++ top-five controls")
            for method in jpp.METHODS:
                ranks = readout[method]
                equals(set(ranks), set(candidates), "J++ candidate rank keys")
                top = [value["id"] for value in readout["top"][method]]
                require(len(set(top)) == len(top) == 5, "Expected five different top tokens")
                require(
                    all(type(token) is int and 0 <= token < release.vocab for token in top),
                    "Top token outside vocabulary",
                )
                filtered = method.endswith("_filtered")
                vocab_size = release.vocab
                if filtered:
                    require(
                        not excluded.intersection(top),
                        "A filtered result contains an excluded token",
                    )
                    vocab_size -= len(excluded)
                require(
                    all(type(rank) is int and 1 <= rank <= vocab_size for rank in ranks.values()),
                    "Invalid readout rank",
                )
                for label, ids in candidates.items():
                    rank = ranks[label]
                    # The rank counts strictly larger logits. Ties may omit a candidate
                    # from the top five, but a listed candidate's position bounds its rank.
                    require(
                        all(
                            rank <= position
                            for position, token in enumerate(top, start=1)
                            if token in ids
                        ),
                        "J++ candidate rank disagrees with top tokens",
                    )
                    if filtered:
                        full_rank = readout[method.removesuffix("_filtered") + "_full"][label]
                        require(
                            0 <= full_rank - rank <= len(excluded),
                            "J++ rank change exceeds the vocabulary exclusion",
                        )
    correct = sum(row["correct"] for row in rows)
    equals(result["correct"], correct, "native correct count")
    summary = jpp.summary(rows, release.layers, variant)
    equals(result["summary"], summary, "J++ recall and MRR")
    return {
        "prompts": len(rows),
        "native_correct": correct,
        "scoreable": summary["all_scoreable"]["items"],
    }


def audit_red(folder: Path):
    folder = folder / "red-worlds"
    saved = read(folder / "scores.json")
    same_fields(
        saved,
        {
            "model": red_worlds.protocol.MODEL,
            "revision": red_worlds.REVISION,
            "seed": red_worlds.SEED,
            "batch_size": 9,
            "serial_train_controls": 3,
            "dtype": "torch.bfloat16",
            "trials_sha256": TRIALS_DIGEST,
        },
    )
    equals(digest(folder / "inputs/trials.jsonl"), TRIALS_DIGEST, "red scene trial digest")
    for split in red_worlds.protocol.SPLITS:
        if not (folder / f"{split}.csv").is_file():
            raise Incomplete(f"Missing red-worlds/{split}.csv")
    summary = red_worlds.replay(folder)
    for (split, report), worlds in zip(summary.items(), (9, 3, 3), strict=True):
        same_fields(report["overall"], {"worlds": worlds, "trials": 216 * worlds})
        equals(saved[split], report, f"red {split} scores")
    equals(set(summary["test"]["world"]), {str(world) for world in TEST_WORLDS}, "red test worlds")
    return {split: row["overall"] for split, row in summary.items()}


def audit_multi(folder: Path):
    saved = read(folder / "multi.stdout")
    same_fields(
        saved,
        {"donor_revision": multilayer.DONOR_REVISION, "actor_revision": multilayer.ACTOR_REVISION},
    )
    rows = saved["verbalizations"]
    expected = set(product(range(4), (*multilayer.COLORS, "zero")))
    equals(
        {(row["seed"], row["injection"]) for row in rows},
        expected,
        "matched seed and injection panel",
    )
    equals(len(rows), len(expected), "multilayer row count")
    for row in rows:
        equals(
            row["color"],
            multilayer.explanation_color(row["text"]),
            "multilayer color from decoded text",
        )
    summary = multilayer.summarize(rows)
    equals(saved["summary"], summary, "multilayer donor versus zero summary")
    return summary


@cache
def panel_geometry():
    """Rebuild the pinned scene panel without downloading a processor or donor.

    The released processor produces a 12 by 16 grid beginning at sequence
    position 15 for QUESTION and the fixed 448 by 336 scene dimensions.
    """
    grid = (12, 16)
    expected = {}
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "scenes"
        panel = latentlens.scene_panel(latentlens.generate(root, 15, latentlens.SCENE_SEED), "test")
        for siblings in panel:
            images = []
            for row in siblings:
                with Image.open(root / row["image"]) as image:
                    images.append(image.convert("RGB"))
            locations = latentlens.patch_locations(images, grid, siblings[0]["centers_xy"])
            for row, image in zip(siblings, images, strict=True):
                for role, index in locations.items():
                    box = latentlens.tile_box(index, grid)
                    crop = image.crop(box)
                    area = crop.width * crop.height
                    counts = {rgb: n for n, rgb in crop.getcolors(area) or []}
                    expected[row["world"], row["red"], row["blue"], role] = {
                        "patch_index": index,
                        "token_position": 15 + index,
                        "grid": list(grid),
                        "box": list(box),
                        "red_fraction": counts.get(latentlens.COLORS[0], 0) / area,
                        "blue_fraction": counts.get(latentlens.COLORS[1], 0) / area,
                        "image": row["image"],
                        "labels": row["pair"],
                    }
    return expected


def audit_latent(folder: Path):
    saved = read(folder / "latent.json")
    layers = latentlens.BANK_LAYERS
    query_layers = (0, *layers)
    same_fields(
        saved,
        {
            "model": latentlens.MODEL,
            "model_revision": latentlens.MODEL_REVISION,
            "model_dtype": "torch.bfloat16",
            "bank_repo": latentlens.BANK_REPO,
            "bank_revision": latentlens.BANK_REVISION,
            "latentlens_source_revision": latentlens.SOURCE_REVISION,
            "bank_layers": list(layers),
            "query_layers": list(query_layers),
            "bank_sha256": {str(k): v for k, v in latentlens.BANK_SHA256.items()},
            "split": "test",
            "worlds": list(TEST_WORLDS),
            "scene_seed": latentlens.SCENE_SEED,
            "control_seed": latentlens.CONTROL_SEED,
            "question": latentlens.QUESTION,
            "chunk_rows": 4096,
        },
    )
    rows = saved["patches"]
    keys = {(row["query_layer"], *latentlens.patch_key(row)) for row in rows}
    expected = set(product(query_layers, TEST_WORLDS, (0, 1), (0, 1), latentlens.ROLES))
    equals(keys, expected, "LatentLens worlds, layers and matched patches")
    equals(len(rows), len(expected), "LatentLens patch count")
    counts = saved["bank_rows"]
    equals(set(counts), set(map(str, layers)), "LatentLens bank size receipt layers")
    require(
        all(type(n) is int and n >= latentlens.TOP_K for n in counts.values()), "Missing bank rows"
    )
    offsets = {
        layer: random.Random(latentlens.CONTROL_SEED + layer).randrange(1, counts[str(layer)])
        for layer in layers
    }
    geometries = panel_geometry()
    for row in rows:
        key = latentlens.patch_key(row)
        same_fields(row, geometries[key])
        row_methods = row["methods"]
        required = {"embedding", "logit", "contextual-cross", "caption-shift"}
        if row["query_layer"] in layers:
            required.add("contextual-same")
        equals(set(row_methods), required, "LatentLens control methods")
        for name, neighbors in row_methods.items():
            equals(len(neighbors), latentlens.TOP_K, f"{name} neighbor count")
            identities = {(hit["layer"], hit["row"]) for hit in neighbors}
            equals(len(identities), latentlens.TOP_K, f"{name} distinct neighbor rows")
            for hit in neighbors:
                index, token = hit["row"], hit["token_id"]
                require(type(token) is int and 0 <= token < 152064, "Invalid vocabulary ID")
                require(type(index) is int and index >= 0, "Invalid neighbor row")
                if name in latentlens.PREFIX_METHODS:
                    require(
                        hit["layer"] in layers and index < counts[str(hit["layer"])],
                        "Neighbor row outside its bank layer",
                    )
                else:
                    require(hit["layer"] is None and index == token, "Invalid vocabulary baseline")
            require(
                all(math.isfinite(entry["score"]) for entry in neighbors),
                f"{name} has a nonfinite score",
            )
            if name == "contextual-same":
                require(
                    all(hit["layer"] == row["query_layer"] for hit in neighbors),
                    "Same-layer candidate outside its bank layer",
                )
        for hit, shifted in zip(
            row_methods["contextual-cross"], row_methods["caption-shift"], strict=True
        ):
            layer = hit["layer"]
            require(
                layer in layers and 0 <= hit["row"] < counts[str(layer)],
                "Unknown cross-layer bank match",
            )
            same_fields(
                shifted,
                {
                    "layer": layer,
                    "retrieved_row": hit["row"],
                    "row": (hit["row"] + offsets[layer]) % counts[str(layer)],
                    "score": hit["score"],
                },
            )
    summary = json.loads(json.dumps(latentlens.summarize(rows)))
    equals(saved["summary"], summary, "LatentLens coverage, shape contrasts and hubs")
    return {
        "patches": len(rows),
        "query_layers": len(query_layers),
        "test_worlds": len(TEST_WORLDS),
    }


def logit_margin(row):
    equals(row["blue_minus_red"], row["blue"] - row["red"], "blue-minus-red logit")
    require(
        all(math.isfinite(row[key]) for key in ("blue", "red", "blue_minus_red")),
        "Nonfinite color logits",
    )


def audit_single(folder: Path):
    folder = folder / "single-site"
    protocol = read(folder / "protocol.json")
    same_fields(
        protocol,
        {
            "checkpoints": {name: list(pin) for name, pin in single_site.PINS.items()},
            "reference_commit": single_site.REFERENCE,
            "site_to_zero_based_block": single_site.SITES,
            "donor_prompts": single_site.SCENES,
            "max_new_tokens": single_site.MAX_NEW_TOKENS,
            "blind_seed": single_site.BLIND_SEED,
            "dtype": "bfloat16",
        },
    )
    capture = read(folder / "capture.json")
    equals(capture["color_candidate_ids"], {"blue": 6303, "red": 2518}, "donor color tokens")
    equals(set(capture["records"]), set(single_site.SCENES), "donor scene panel")
    prompts = {}
    for label, row in capture["records"].items():
        ids = row["input_ids"]
        require(len(ids) == 11 and ids[-1] == 374, "Unexpected donor token position")
        equals(ids[3], {"blue": 6303, "red": 2518, "neutral": 1588}[label], "donor cue")
        prompts[label] = ids[:3] + ids[4:]
        equals(set(row["norms"]), set(single_site.SITES), "donor capture sites")
        require(
            all(0 < n and math.isfinite(n) for n in row["norms"].values()),
            "Nonpositive donor vector norm",
        )
        logit_margin(row["last_token_logits"])
    require(
        all(ids == prompts["neutral"] for ids in prompts.values()),
        "Donor prompts differ outside the cue",
    )

    actor = read(folder / "actor.json")
    settings = actor["settings"]
    same_fields(settings, {"marker_index": 111, "injection_norm": 150.0})
    equals(len(settings["prompt_ids"]), 125, "actor prompt length")
    equals(settings["prompt_ids"][110:113], [29, 149705, 522], "actor marker and neighbors")
    outputs = actor["outputs"]
    equals(set(outputs), set(single_site.SITES), "actor sites")
    for rows in outputs.values():
        equals(set(rows), set(single_site.SCENES), "donor conditions per actor site")
        for row in rows.values():
            require(
                1 <= len(row["generated_ids"]) <= single_site.MAX_NEW_TOKENS, "Actor token budget"
            )
            require(
                all(type(t) is int and 0 <= t < 152064 for t in row["generated_ids"]),
                "Actor generated an invalid token ID",
            )
            same_fields(row, single_site._decode_actor(row["raw"]))
    packet, key = single_site.blinded_descriptions(outputs)
    equals(read(folder / "blind.json"), packet, "anonymous description order")
    equals(read(folder / "blind_key.json"), key, "blind join key")
    votes = {row["id"]: single_site.color_label(row["text"]) for row in packet}
    lexical = single_site.score_blind(key, votes)
    equals(read(folder / "lexical_score.json"), lexical, "single-site blind lexical score")

    recon = read(folder / "reconstruction.json")
    replay = read(folder / "replay.json")
    equals(set(recon), set(single_site.SITES), "reconstructor sites")
    equals(set(replay["sites"]), set(single_site.SITES), "replay sites")
    equals(
        replay["neutral_unpatched"],
        capture["records"]["neutral"]["last_token_logits"],
        "neutral baseline logits",
    )
    scale = single_site.WIDTH**0.5
    for site, results in recon.items():
        controls = single_site._controls()
        texts = {
            **controls,
            **{f"actor_{name}": row["explanation"] for name, row in outputs[site].items()},
        }
        for color in single_site.COLORS:
            row = outputs[site][color]
            if row["complete_tags"] and single_site.color_label(row["explanation"]) == color:
                rival = "red" if color == "blue" else "blue"
                texts[f"actor_color_swap_{color}"] = single_site.COLOR_WORD.sub(
                    rival, row["explanation"]
                )
        same_fields(results, {"text_inputs": texts, "mse_scale": scale})
        equals(set(results["paraphrase_cosine"]), set(single_site.COLORS), "paraphrase controls")
        require(
            all(
                -1 <= v <= 1
                for v in [
                    *results["paraphrase_cosine"].values(),
                    results["literal_color_change_cosine"],
                ]
            ),
            "Invalid text-control cosine",
        )
        equals(set(results["against_donors"]), set(texts), "reconstruction comparisons")
        for scores in results["against_donors"].values():
            equals(set(scores), set(single_site.SCENES), "same, rival and neutral donor scores")
            for score in scores.values():
                cosine, mse = score["cosine"], score["mse"]
                require(
                    -1 <= cosine <= 1
                    and 0 <= mse <= 4.000002
                    and math.isclose(mse, 2 * (1 - cosine), abs_tol=2e-6),
                    "Cosine and normalized MSE disagree",
                )
        replay_site = replay["sites"][site]
        equals(
            replay_site["radius"],
            capture["records"]["neutral"]["norms"][site],
            "neutral replay radius",
        )
        logits = replay_site["condition_logits"]
        equals(
            set(logits),
            {*texts, *(f"donor_{label}" for label in single_site.SCENES)},
            "replay controls",
        )
        for margins in logits.values():
            logit_margin(margins)
        for color in single_site.COLORS:
            require(
                math.isclose(
                    logits["donor_neutral"][color], replay["neutral_unpatched"][color], abs_tol=0.01
                ),
                "Neutral self-replay changed its logits",
            )
    stages = read(folder / "stages.json")
    equals(
        set(stages),
        {"donor_capture", "actor", "reconstructor", "donor_replay"},
        "single-site stages",
    )
    require(
        all(0 < row["seconds"] and math.isfinite(row["seconds"]) for row in stages.values()),
        "Invalid stage timing",
    )
    return lexical["by_site"]


def ident(path: str) -> tuple[str, ...]:
    return Path(path).parts[-3:]


def snapshot_paths(folder: Path):
    rows = [line.split(maxsplit=1) for line in text(folder / "paths").splitlines()]
    result = dict(rows)
    require(len(rows) == len(result), "Duplicate snapshot path receipts")
    equals(set(result), set(MANIFEST), "snapshot receipt names")
    return result


def pins(paths, lane):
    for component in COMPONENTS[lane]:
        meta = MANIFEST[component]
        expected = ("models--" + meta["repo"].replace("/", "--"), "snapshots", meta["sha"])
        equals(ident(paths[component]), expected, f"{component} snapshot revision")


def verdict(callback):
    try:
        return {"status": "verified", "summary": callback()}
    except Incomplete as error:
        return {"status": "incomplete", "detail": str(error)}
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        return {"status": "failed", "detail": str(error)}
    except OSError as error:
        return {"status": "failed", "detail": error.strerror or "Unreadable receipt"}


def audit(folder: Path) -> dict:
    def statuses():
        rows = text(folder / "status").splitlines()
        result = {}
        for line in rows:
            match = re.fullmatch(r"(\w+) (OK|FAILED \d+) \d+s", line)
            if match is None:
                raise ValueError("Malformed lane status")
            lane, state = match.groups()
            require(lane in LANES and lane not in result, "Unknown or repeated lane status")
            result[lane] = state
        return result

    def job_receipts():
        equals(text(folder / "expected").split(), list(LANES), "expected lanes")
        snapshot_paths(folder)
        events = text(folder / "events").splitlines()
        exits = [line for line in events if line.startswith("EXIT ")]
        if any(line.startswith("INTERRUPTED ") for line in events):
            raise ValueError("Job interrupted")
        if not exits:
            raise Incomplete("Missing final job exit event")
        require(len(exits) == 1, "Repeated job exit events")
        require(exits[0].split()[1] == "0", "Job exited nonzero")
        equals(events[-1], exits[0], "final exit order")
        starts = [line.split()[1] for line in events if line.startswith("START ")]
        equals(sorted(starts), sorted(LANES), "one start per comparison")
        require(bool(text(folder / "environment.txt").strip()), "Empty environment receipt")
        require(bool(text(folder / "job.sh").strip()), "Missing launch command")
        files = {}
        for line in text(folder / "src.sha256").splitlines():
            fingerprint, name = line.split(maxsplit=1)
            require(name not in files, "Duplicate source digest")
            files[name] = fingerprint
        root = Path(__file__).resolve().parents[2]
        for name in SOURCES:
            equals(files.get(name), digest(root / name), f"source digest for {name}")
        return {"exit_code": 0, "source_files": len(SOURCES)}

    def lane_evidence(lane):
        state = statuses().get(lane)
        if state is None:
            raise Incomplete("Missing lane completion")
        require(state == "OK", f"Process reported {state}")
        pins(snapshot_paths(folder), lane)
        if lane in ("j9", "j27"):
            return audit_jpp(folder, lane)
        return {
            "single": audit_single,
            "multi": audit_multi,
            "latent": audit_latent,
            "red": audit_red,
        }[lane](folder)

    return {
        "job": verdict(job_receipts),
        "lanes": {lane: verdict(lambda lane=lane: lane_evidence(lane)) for lane in LANES},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Local job receipt and output directory")
    args = parser.parse_args(argv)
    report = audit(args.folder)
    print(json.dumps(report, indent=2))
    states = {report["job"]["status"], *(lane["status"] for lane in report["lanes"].values())}
    return 2 if "failed" in states else 1 if "incomplete" in states else 0


if __name__ == "__main__":
    raise SystemExit(main())
