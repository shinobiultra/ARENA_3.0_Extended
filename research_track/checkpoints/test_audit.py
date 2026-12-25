"""Offline job-receipt tests with synthetic scores and the frozen scene generator."""

import json
import random
from itertools import chain, product

import pytest

from research_track.checkpoints import audit as check
from research_track.checkpoints import jpp, latentlens, multilayer, red_worlds, single_site


def saved(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def receipts(folder):
    (folder / "expected").write_text("\n".join(check.LANES) + "\n")
    (folder / "status").write_text("".join(f"{lane} OK 1s\n" for lane in check.LANES))
    (folder / "events").write_text("EXIT 0 date\n")
    (folder / "paths").write_text(
        "".join(
            f"{name} cache/models--{item['repo'].replace('/', '--')}/snapshots/{item['sha']}\n"
            for name, item in check.MANIFEST.items()
        )
    )


def jpp_fixture(folder, lane, variant):
    release = jpp.RELEASES[variant]
    methods = {
        **{method: {"color": i + 1} for i, method in enumerate(jpp.METHODS)},
        "top": {method: [{"id": i, "text": "a"} for i in range(1, 6)] for method in jpp.METHODS},
    }
    rows = [
        {
            "name": f"prompt-{i}",
            "correct": i == 0,
            "greedy_id": 1,
            "readout_position": 1,
            "input_ids": [1, 2],
            "candidate_ids": {"color": [1, 6]},
            "readout": {str(layer): methods for layer in release.layers},
        }
        for i in range(93)
    ]
    saved(
        folder / f"{lane}.json",
        {
            "model": release.model,
            "model_revision": release.revision,
            "lens_revision": jpp.LENS_REVISION,
            "lens_sha256": release.lens_digest,
            "authors_revision": jpp.AUTHORS_REVISION,
            "multihop_sha256": jpp.EVAL_DIGESTS["multihop"],
            "vocab_size": release.vocab,
            "fitted_layers": list(range(release.blocks - 1)),
            "lens_config": {
                "hf_model_name": release.model,
                "d_model": release.width,
                "relative_end_transport_layer": -1,
                "lens_type": "jacobian",
            },
            "target_block": release.blocks - 1,
            "layers": list(release.layers),
            "evaluation": "multihop",
            "donor_dtype": "bf16",
            "filter_scope": "all six unfiltered author evaluations",
            "excluded_token_ids": [0],
            "graded": len(rows),
            "correct": 1,
            "items": rows,
            "summary": jpp.summary(rows, release.layers, variant),
        },
    )


def single_fixture(folder):
    folder = folder / "single-site"
    folder.mkdir()
    saved(
        folder / "protocol.json",
        {
            "checkpoints": single_site.PINS,
            "reference_commit": single_site.REFERENCE,
            "site_to_zero_based_block": single_site.SITES,
            "donor_prompts": single_site.SCENES,
            "max_new_tokens": single_site.MAX_NEW_TOKENS,
            "blind_seed": single_site.BLIND_SEED,
            "dtype": "bfloat16",
        },
    )
    margin = {"blue": 2.0, "red": 1.0, "blue_minus_red": 1.0}
    saved(
        folder / "capture.json",
        {
            "records": {
                name: {
                    "input_ids": [785, 21495, 374, cue, 13, 576, 1894, 315, 279, 21495, 374],
                    "norms": dict.fromkeys(single_site.SITES, 1.0),
                    "last_token_logits": margin,
                }
                for name, cue in (("blue", 6303), ("red", 2518), ("neutral", 1588))
            },
            "color_candidate_ids": {"blue": 6303, "red": 2518},
        },
    )
    outputs = {
        site: {
            donor: {**single_site._decode_actor(raw), "generated_ids": [0]}
            for donor, raw in (
                ("blue", "<explanation>blue</explanation>"),
                ("red", "red"),
                ("neutral", "<explanation>triangle</explanation>"),
            )
        }
        for site in single_site.SITES
    }
    saved(
        folder / "actor.json",
        {
            "settings": {
                "marker_index": 111,
                "injection_norm": 150.0,
                "prompt_ids": [0] * 110 + [29, 149705, 522] + [0] * 12,
            },
            "outputs": outputs,
        },
    )
    packet, key = single_site.blinded_descriptions(outputs)
    saved(folder / "blind.json", packet)
    saved(folder / "blind_key.json", key)
    saved(
        folder / "lexical_score.json",
        single_site.score_blind(
            key, {row["id"]: single_site.color_label(row["text"]) for row in packet}
        ),
    )

    texts = {
        **single_site._controls(),
        "actor_blue": "blue",
        "actor_red": "red",
        "actor_neutral": "triangle",
        "actor_color_swap_blue": "red",
    }
    scores = {
        "text_inputs": texts,
        "mse_scale": single_site.WIDTH**0.5,
        "against_donors": {
            name: {scene: {"cosine": 0.5, "mse": 1.0} for scene in single_site.SCENES}
            for name in texts
        },
        "paraphrase_cosine": {"blue": 0.5, "red": 0.5},
        "literal_color_change_cosine": 0.5,
    }
    saved(folder / "reconstruction.json", {site: scores for site in single_site.SITES})
    names = (*texts, *(f"donor_{label}" for label in single_site.SCENES))
    saved(
        folder / "replay.json",
        {
            "neutral_unpatched": margin,
            "sites": {
                site: {"radius": 1.0, "condition_logits": {name: margin for name in names}}
                for site in single_site.SITES
            },
        },
    )
    saved(
        folder / "stages.json",
        {
            stage: {"seconds": 2.0}
            for stage in ("donor_capture", "actor", "reconstructor", "donor_replay")
        },
    )


def multi_fixture(folder):
    rows = [
        {"seed": seed, "injection": name, "text": text, "color": multilayer.explanation_color(text)}
        for seed, (name, text) in product(
            range(4),
            (
                ("blue", "<explanation>blue</explanation>"),
                ("red", "<explanation>red</explanation>"),
                ("zero", "no evidence"),
            ),
        )
    ]
    saved(
        folder / "multi.stdout",
        {
            "donor_revision": multilayer.DONOR_REVISION,
            "actor_revision": multilayer.ACTOR_REVISION,
            "verbalizations": rows,
            "summary": multilayer.summarize(rows),
        },
    )


def latent_fixture(folder):
    layers = latentlens.BANK_LAYERS
    query_layers = (0, *layers)
    count = 11
    offset = random.Random(latentlens.CONTROL_SEED + 1).randrange(1, count)
    rows = []
    for layer, world, red, blue, role in product(
        query_layers, check.TEST_WORLDS, (0, 1), (0, 1), latentlens.ROLES
    ):
        hits = [
            {
                "score": 1.0,
                "layer": 1,
                "row": i,
                "token": "circle",
                "caption": "circle",
                "prefix": "circle",
            }
            for i in range(latentlens.TOP_K)
        ]
        controls = {
            "contextual-cross": hits,
            "caption-shift": [
                {
                    **hit,
                    "token": "square",
                    "prefix": "square",
                    "retrieved_row": hit["row"],
                    "row": (i + offset) % count,
                }
                for i, hit in enumerate(hits)
            ],
            "embedding": hits,
            "logit": hits,
        }
        if layer:
            controls["contextual-same"] = [{**hit, "layer": layer} for hit in hits]
        rows.append(
            {
                "query_layer": layer,
                "world": world,
                "red": red,
                "blue": blue,
                "role": role,
                "labels": ["circle", "square"],
                "methods": controls,
                "image": f"scene-{world}-{red}-{blue}.png",
                "patch_index": 0,
                "token_position": 1,
                "grid": [2, 2],
                "box": [0, 0, 10, 10],
                "red_fraction": float(role == "red"),
                "blue_fraction": float(role == "blue"),
            }
        )
    saved(
        folder / "latent.json",
        {
            "model": latentlens.MODEL,
            "model_revision": latentlens.MODEL_REVISION,
            "model_dtype": "torch.bfloat16",
            "bank_repo": latentlens.BANK_REPO,
            "bank_revision": latentlens.BANK_REVISION,
            "latentlens_source_revision": latentlens.SOURCE_REVISION,
            "bank_layers": list(layers),
            "query_layers": list(query_layers),
            "bank_sha256": latentlens.BANK_SHA256,
            "bank_rows": dict.fromkeys(layers, count),
            "split": "test",
            "worlds": list(check.TEST_WORLDS),
            "scene_seed": latentlens.SCENE_SEED,
            "control_seed": latentlens.CONTROL_SEED,
            "question": latentlens.QUESTION,
            "chunk_rows": 4096,
            "patches": rows,
            "summary": latentlens.summarize(rows),
        },
    )


def red_fixture(folder):
    folder = folder / "red-worlds"
    labels = red_worlds.scenes.generate(folder / "inputs", red_worlds.WORLDS, red_worlds.SEED)
    by_split = {name: [] for name in red_worlds.protocol.SPLITS}
    for label in labels:
        by_split[label["split"]].append(
            {"id": label["id"], "text": "A", "truncated": False, "answer": "A"}
        )
    for name, rows in by_split.items():
        red_worlds.protocol.write_answers(folder / f"{name}.csv", rows)
    saved(
        folder / "scores.json",
        {
            **red_worlds.score(labels, list(chain.from_iterable(by_split.values()))),
            "model": red_worlds.protocol.MODEL,
            "revision": red_worlds.REVISION,
            "seed": red_worlds.SEED,
            "batch_size": 9,
            "serial_train_controls": 3,
            "dtype": "torch.bfloat16",
            "trials_sha256": check.TRIALS_DIGEST,
        },
    )


@pytest.fixture(scope="module")
def complete(tmp_path_factory):
    folder = tmp_path_factory.mktemp("job")
    receipts(folder)
    jpp_fixture(folder, "j9", "9b")
    jpp_fixture(folder, "j27", "27b")
    single_fixture(folder)
    multi_fixture(folder)
    latent_fixture(folder)
    red_fixture(folder)
    return folder


def test_audit_complete_six_lanes_and_recomputed_counts(complete, capsys):
    assert check.main([str(complete)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["job"]["status"] == "verified"
    lanes = report["lanes"]
    assert {name: row["status"] for name, row in lanes.items()} == dict.fromkeys(
        check.LANES, "verified"
    )
    assert lanes["j9"]["summary"] == {"prompts": 93, "native_correct": 1, "scoreable": 93}
    assert lanes["multi"]["summary"]["matched"] == 8
    assert lanes["single"]["summary"]["block20"]["colored_hits"] == 2
    assert lanes["latent"]["summary"]["patches"] == 324
    assert lanes["red"]["summary"]["test"]["trials"] == 648


@pytest.mark.parametrize(
    ("filename", "lane", "verify", "corrupt", "detail"),
    [
        (
            "j27.json",
            "j27",
            lambda p: check.audit_jpp(p, "j27"),
            lambda d: d["summary"].clear(),
            "recall",
        ),
        (
            "multi.stdout",
            "multi",
            check.audit_multi,
            lambda d: d["verbalizations"][0].update(color="red"),
            "decoded text",
        ),
        (
            "single-site/reconstruction.json",
            "single",
            check.audit_single,
            lambda d: d["block20"]["against_donors"]["actor_blue"]["blue"].update(mse=4),
            "Cosine",
        ),
        (
            "latent.json",
            "latent",
            check.audit_latent,
            lambda d: d["patches"][0]["methods"]["caption-shift"][0].update(row=-1),
            "row",
        ),
        (
            "red-worlds/scores.json",
            "red",
            check.audit_red,
            lambda d: d["test"]["overall"].update(accuracy=-1),
            "red test scores",
        ),
    ],
)
def test_corrupt_evidence_is_rejected(complete, filename, lane, verify, corrupt, detail):
    path = complete / filename
    original = path.read_text()
    try:
        data = json.loads(original)
        corrupt(data)
        saved(path, data)
        result = check.verdict(lambda: verify(complete))
        assert result["status"] == "failed", lane
        assert detail in result["detail"]
    finally:
        path.write_text(original)


def test_incomplete_and_failed_exit_codes(tmp_path, capsys):
    assert check.main([str(tmp_path)]) == 1
    empty = json.loads(capsys.readouterr().out)
    assert all(row["status"] == "incomplete" for row in empty["lanes"].values())
    receipts(tmp_path)
    (tmp_path / "status").write_text("red FAILED 1 4s\n")
    assert check.main([str(tmp_path)]) == 2
    partial = json.loads(capsys.readouterr().out)
    assert partial["lanes"]["red"] == {"status": "failed", "detail": "Process reported FAILED 1"}
    assert partial["lanes"]["j9"]["status"] == "incomplete"


def test_rejects_bad_snapshot_receipt(tmp_path):
    receipts(tmp_path)
    paths = tmp_path / "paths"
    paths.write_text(paths.read_text().replace(jpp.RELEASES["9b"].revision, "0" * 40))
    result = check.audit(tmp_path)
    assert result["lanes"]["j9"]["status"] == "failed"
    assert result["lanes"]["j27"]["status"] == "incomplete"
