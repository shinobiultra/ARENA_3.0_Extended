"""Offline job-receipt tests with synthetic scores and the frozen scene generator."""

import json
import random
import sys
from contextlib import redirect_stdout
from itertools import chain, product
from pathlib import Path

import pytest

from research_track.checkpoints import audit as check
from research_track.checkpoints import jpp, latentlens, multilayer, red_worlds, single_site, stage


def saved(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def receipts(folder):
    (folder / "expected").write_text("\n".join(check.LANES) + "\n")
    (folder / "status").write_text("".join(f"{lane} OK 1s\n" for lane in check.LANES))
    (folder / "events").write_text(
        "".join(f"START {lane} date\n" for lane in check.LANES) + "EXIT 0 date\n"
    )
    (folder / "environment.txt").write_text("torch==2.15.0\n")
    (folder / "job.sh").write_text("#!/bin/bash\n")
    root = Path(__file__).resolve().parents[2]
    (folder / "src.sha256").write_text(
        "".join(f"{check.digest(root / path)}  {path}\n" for path in check.SOURCES)
    )
    (folder / "paths").write_text(
        "".join(
            f"{name} cache/models--{item['repo'].replace('/', '--')}/snapshots/{item['sha']}\n"
            for name, item in check.MANIFEST.items()
        )
    )


def staged_receipts(folder, monkeypatch):
    (folder / "job.sh").write_text(Path(__file__).with_name("suite.sh").read_text())
    paths = dict(row.split(maxsplit=1) for row in (folder / "paths").read_text().splitlines())

    def fake_stage(key, **kwargs):
        assert not kwargs["fetch"]
        # Stage workers may finish in either order.
        for name, info in reversed(stage.MANIFEST[key]["files"].items()):
            print(key, name, info["size"], "OK")
        return paths[key]

    monkeypatch.setattr(stage, "stage", fake_stage)
    monkeypatch.setattr(
        sys, "argv", ["stage", "jpp", "jpp27", "single-site", "multilayer", "latentlens"]
    )
    with (folder / "verified").open("w") as stream, redirect_stdout(stream):
        stage.main()


def jpp_fixture(folder, lane, variant):
    release = jpp.RELEASES[variant]
    methods = {
        **{method: {"color": 1} for method in jpp.METHODS},
        "top": {
            method: [{"id": i, "text": t} for i, t in enumerate((" Am", " am", "a", "b", "c"), 1)]
            for method in jpp.METHODS
        },
    }
    rows = [
        {
            "name": f"prompt-{i}",
            "prompt": f"Read out prompt {i}",
            "target": "Amber",
            "correct": i == 0,
            "greedy_id": 1 if i == 0 else 2,
            "greedy_text": " Am" if i == 0 else " am",
            "readout_position": 1,
            "input_ids": [1, 2],
            "candidate_ids": {"color": [1, 6]},
            "dropped_intermediates": [],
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
            "fit_overlap": "unknown",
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
                    "final_token": " is",
                    "site_to_site": {"cosine": 0.5, "mse": 1.0},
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
            donor: {**single_site._decode_actor(raw + "<|im_end|>"), "generated_ids": ids}
            for donor, raw, ids in (
                (
                    "blue",
                    "<explanation>blue</explanation>",
                    [27, 327, 35890, 29, 12203, 522, 327, 35890, 29, 151645],
                ),
                ("red", "red", [1151, 151645]),
                (
                    "neutral",
                    "<explanation>triangle</explanation>",
                    [27, 327, 35890, 29, 55114, 522, 327, 35890, 29, 151645],
                ),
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
        "actor_red": "red<|im_end|>",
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
                "token_id": i,
                "token": "circle",
                "caption": "circle",
                "prefix": "circle",
                "position": 0,
            }
            for i in range(latentlens.TOP_K)
        ]
        controls = {
            "contextual-cross": hits,
            "caption-shift": [
                {
                    **hit,
                    "retrieved_row": hit["row"],
                    "row": (i + offset) % count,
                    "token_id": (i + offset) % count,
                }
                for i, hit in enumerate(hits)
            ],
            "embedding": [{**hit, "layer": None} for hit in hits],
            # Raw logits share the ordering rule, but can exceed the cosine range.
            "logit": [{**hit, "layer": None, "score": 100.0 - i} for i, hit in enumerate(hits)],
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
                "methods": controls,
                **check.panel_geometry()[world, red, blue, role],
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
    fixture = json.loads((folder / "j9.json").read_text())
    actor = json.loads((folder / "single-site/actor.json").read_text())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(check, "JPP_PANEL_DIGEST", check._jpp_panel_digest(fixture["items"]))
        patch.setattr(check, "JPP_FILTER_DIGEST", check._json_digest(fixture["excluded_token_ids"]))
        patch.setattr(
            check,
            "ACTOR_PROMPT_DIGEST",
            check._json_digest(actor["settings"]["prompt_ids"]),
        )
        yield folder


def test_audit_complete_six_lanes_and_recomputed_counts(complete, capsys):
    assert check.main([str(complete)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["job"]["status"] == "verified"
    assert report["job"]["summary"]["staged_file_receipts"] == 0
    lanes = report["lanes"]
    assert {name: row["status"] for name, row in lanes.items()} == dict.fromkeys(
        check.LANES, "verified"
    )
    assert lanes["j9"]["summary"] == {"prompts": 93, "native_correct": 1, "scoreable": 93}
    assert lanes["multi"]["summary"]["matched"] == 8
    assert lanes["single"]["summary"]["block20"]["colored_hits"] == 2
    assert lanes["latent"]["summary"]["patches"] == 324
    assert lanes["red"]["summary"]["test"]["trials"] == 648


def test_archive_is_only_a_source_of_hashes(complete, tmp_path, capsys):
    # The archive is a different snapshot. Its contents are intentionally not importable.
    for name in check.SOURCES:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(f"archive copy of {name}")
    receipt, response = complete / "src.sha256", complete / "multi.stdout"
    original_receipt, original_response = receipt.read_text(), response.read_text()
    try:
        receipt.write_text(
            "".join(f"{check.digest(tmp_path / name)}  {name}\n" for name in check.SOURCES)
        )
        assert check.audit(complete)["job"]["status"] == "failed"
        args = [str(complete), "--source-root", str(tmp_path)]
        assert check.main(args) == 0
        assert (
            json.loads(capsys.readouterr().out)["job"]["summary"]["source_reference"] == "archive"
        )

        # A first-tag-only success in an old report must still fail today's parser.
        report = json.loads(original_response)
        report["verbalizations"][0]["text"] += "<explanation>red</explanation>"
        saved(response, report)
        assert check.main(args) == 2
        verdict = json.loads(capsys.readouterr().out)
        assert verdict["job"]["status"] == "verified"
        assert verdict["lanes"]["multi"]["status"] == "failed"
        assert "decoded text" in verdict["lanes"]["multi"]["detail"]
    finally:
        receipt.write_text(original_receipt)
        response.write_text(original_response)


def test_archive_may_not_fall_back_to_checkout_or_follow_external_paths(tmp_path):
    folder, archive = tmp_path / "run", tmp_path / "archive"
    folder.mkdir()
    receipts(folder)
    assert check.audit(folder, source_root=archive)["job"]["status"] == "failed"
    archive.mkdir()
    assert check.audit(folder, source_root=archive)["job"]["status"] == "incomplete"
    target = archive / check.SOURCES[0]
    target.parent.mkdir(parents=True)
    target.symlink_to(Path(__file__).resolve().parents[2] / check.SOURCES[0])
    assert "outside" in check.audit(folder, source_root=archive)["job"]["detail"]


def test_jpp_rejects_complete_looking_result_without_scores(tmp_path):
    jpp_fixture(tmp_path, "j9", "9b")
    path = tmp_path / "j9.json"
    data = json.loads(path.read_text())
    for row in data["items"]:
        row.update(candidate_ids={}, readout={})
    data["summary"] = jpp.summary(data["items"], jpp.RELEASES["9b"].layers, "9b")
    saved(path, data)
    with pytest.raises(ValueError, match="No scoreable J\\+\\+ items"):
        check.audit_jpp(tmp_path, "j9")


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
            "j9.json",
            "j9",
            lambda p: check.audit_jpp(p, "j9"),
            lambda d: d["items"].reverse(),
            "benchmark items",
        ),
        (
            "j9.json",
            "j9",
            lambda p: check.audit_jpp(p, "j9"),
            lambda d: d["items"][0].update(input_ids=[2, 1]),
            "tokenization",
        ),
        (
            "j9.json",
            "j9",
            lambda p: check.audit_jpp(p, "j9"),
            lambda d: d.update(excluded_token_ids=[8]),
            "vocabulary filter",
        ),
        (
            "j9.json",
            "j9",
            lambda p: check.audit_jpp(p, "j9"),
            lambda d: d["items"][0].update(greedy_text=" am"),
            "native correctness",
        ),
        (
            "j9.json",
            "j9",
            lambda p: check.audit_jpp(p, "j9"),
            lambda d: d["items"][0]["readout"]["4"]["jpp_filtered"].update(color=6),
            "disagrees with top tokens",
        ),
        (
            "j9.json",
            "j9",
            lambda p: check.audit_jpp(p, "j9"),
            lambda d: d["items"][0]["readout"]["4"]["top"]["jpp_full"][0].update(text="stale"),
            "decoded text",
        ),
        (
            "j9.json",
            "j9",
            lambda p: check.audit_jpp(p, "j9"),
            lambda d: d.update(fit_overlap="held out"),
            "fit_overlap",
        ),
        (
            "multi.stdout",
            "multi",
            check.audit_multi,
            lambda d: d["verbalizations"][0].update(color="red"),
            "decoded text",
        ),
        (
            "multi.stdout",
            "multi",
            check.audit_multi,
            lambda d: d["verbalizations"][0].update(
                text="<explanation>blue</explanation><explanation>red</explanation>"
            ),
            "decoded text",
        ),
        (
            "single-site/reconstruction.json",
            "single",
            check.audit_single,
            lambda d: d["block20"]["paraphrase_cosine"].update(blue=-0.25),
            "paraphrase_cosine",
        ),
        (
            "single-site/reconstruction.json",
            "single",
            check.audit_single,
            lambda d: d["tuple20"].update(literal_color_change_cosine=0.25),
            "literal_color_change_cosine",
        ),
        (
            "single-site/reconstruction.json",
            "single",
            check.audit_single,
            lambda d: d["block20"]["against_donors"]["actor_blue"]["blue"].update(mse=4),
            "Cosine",
        ),
        (
            "single-site/capture.json",
            "single",
            check.audit_single,
            lambda d: [row["input_ids"].__setitem__(0, 0) for row in d["records"].values()],
            "donor prompt",
        ),
        (
            "single-site/capture.json",
            "single",
            check.audit_single,
            lambda d: d["records"]["blue"]["site_to_site"].update(mse=4),
            "Cosine",
        ),
        (
            "single-site/actor.json",
            "single",
            check.audit_single,
            lambda d: d["settings"]["prompt_ids"].__setitem__(1, 1),
            "actor prompt",
        ),
        (
            "single-site/actor.json",
            "single",
            check.audit_single,
            lambda d: d["outputs"]["tuple20"]["red"].update(generated_ids=[37]),
            "EOS",
        ),
        (
            "latent.json",
            "latent",
            check.audit_latent,
            lambda d: d["patches"][0]["methods"]["caption-shift"][0].update(row=-1),
            "row",
        ),
        (
            "latent.json",
            "latent",
            check.audit_latent,
            lambda d: [row.update(grid=[0, 0]) for row in d["patches"]],
            "grid",
        ),
        (
            "latent.json",
            "latent",
            check.audit_latent,
            lambda d: d["patches"][-1]["methods"]["contextual-same"][0].update(row=-1),
            "row",
        ),
        (
            "latent.json",
            "latent",
            check.audit_latent,
            lambda d: d["patches"][0]["methods"]["embedding"][0].update(score=100.0),
            "cosine",
        ),
        (
            "latent.json",
            "latent",
            check.audit_latent,
            lambda d: d["patches"][0]["methods"]["embedding"][0].update(score=-0.3),
            "order",
        ),
        (
            "latent.json",
            "latent",
            check.audit_latent,
            lambda d: d["patches"][-1]["methods"]["embedding"].reverse(),
            "order",
        ),
        (
            "latent.json",
            "latent",
            check.audit_latent,
            lambda d: d["patches"][-1]["methods"]["contextual-cross"][0].update(position=2),
            "metadata",
        ),
        (
            "latent.json",
            "latent",
            check.audit_latent,
            lambda d: d["patches"][36]["methods"]["contextual-same"][-1].update(score=0.1),
            "same-layer",
        ),
        (
            "single-site/actor.json",
            "single",
            check.audit_single,
            lambda d: d["outputs"]["block20"]["blue"].update(generated_ids=[-1]),
            "invalid token",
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


@pytest.mark.parametrize("event", ["EXIT 1 date", "INTERRUPTED date\nEXIT 143 date"])
def test_failure_before_staging_outranks_missing_paths(tmp_path, event, capsys):
    receipts(tmp_path)
    (tmp_path / "events").write_text(event + "\n")
    (tmp_path / "paths").unlink()
    (tmp_path / "status").write_text("")
    assert check.main([str(tmp_path)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["job"]["status"] == "failed"
    assert all(row["status"] == "incomplete" for row in result["lanes"].values())


def test_staging_receipt_matches_pins_sizes_and_paths(tmp_path, monkeypatch):
    receipts(tmp_path)
    staged_receipts(tmp_path, monkeypatch)
    result = check.audit(tmp_path)["job"]
    assert result["status"] == "verified"
    assert result["summary"]["staged_file_receipts"] == 129
    report = tmp_path / "verified"
    rows = report.read_text().splitlines()
    file = next(row for row in rows if row.endswith(" OK"))
    verified = next(row for row in rows if row.startswith("Verified j9 "))
    for old, change in (
        (file, file.rsplit(" ", 2)[0] + " 0 OK"),
        (file, file + "\n" + file),
        (verified, "Verified j9 cache/stale"),
    ):
        report.write_text("\n".join(change if row == old else row for row in rows) + "\n")
        assert check.audit(tmp_path)["job"]["status"] == "failed"
    report.unlink()
    assert check.audit(tmp_path)["job"]["status"] == "incomplete"


def test_partial_or_malformed_status_preserves_other_lane_verdicts(complete):
    status = complete / "status"
    original = status.read_text()
    try:
        for update, expected in (("", "incomplete"), ("single OK\n", "failed")):
            status.write_text(original.replace("single OK 1s\n", update))
            result = check.audit(complete)
            assert result["job"]["status"] == expected
            assert result["lanes"]["single"]["status"] == expected
            assert result["lanes"]["multi"]["status"] == "verified"
    finally:
        status.write_text(original)


def test_rejects_bad_snapshot_receipt(tmp_path):
    receipts(tmp_path)
    paths = tmp_path / "paths"
    paths.write_text(paths.read_text().replace(jpp.RELEASES["9b"].revision, "0" * 40))
    result = check.audit(tmp_path)
    assert result["lanes"]["j9"]["status"] == "failed"
    assert result["lanes"]["j27"]["status"] == "incomplete"


@pytest.mark.parametrize(
    ("file", "before", "after", "message"),
    [
        ("events", "START multi date\n", "", "start per comparison"),
        ("events", "EXIT 0 date", "EXIT 0 date\nSTART multi date", "final exit order"),
        ("events", "EXIT 0 date", "EXIT 0", "Malformed"),
        ("events", "EXIT 0 date", "MISSED trial\nEXIT 0 date", "Malformed"),
        ("status", "single OK 1s", "single FAILED 7 12s", "failed"),
        ("status", "red OK 1s", "red OK 1s\nred OK 1s", "repeated"),
        ("src.sha256", "research_track/vision/scenes.py", "elsewhere.py", "source digest"),
        ("environment.txt", "torch==2.15.0", "", "environment"),
    ],
)
def test_job_provenance(tmp_path, file, before, after, message):
    receipts(tmp_path)
    target = tmp_path / file
    target.write_text(target.read_text().replace(before, after))
    result = check.audit(tmp_path)["job"]
    assert result["status"] == "failed"
    assert message in result["detail"]


def test_regenerated_panel_matches_pinned_processor():
    # The pinned CPU processor gives a 12×16 grid, with 15 preceding text tokens.
    layout = check.panel_geometry()
    assert len(layout) == 36
    row = layout[1, 0, 0, "red"]
    assert row["token_position"] == 59 and row["patch_index"] == 44
    assert row["box"] == [336, 56, 364, 84] and row["labels"] == ["square", "triangle"]
    assert row["image"] == "images/d500b9fdb9b4b3fc497a2ecc.png"


def test_red_stale_pixels_and_missing_input(complete):
    images = complete / "red-worlds/inputs/images"
    first, second = sorted(images.iterdir())[:2]
    original = first.read_bytes()
    try:
        first.write_bytes(second.read_bytes())
        with pytest.raises(ValueError, match="pixel"):
            check.audit_red(complete)
        first.unlink()
        with pytest.raises(check.Incomplete):
            check.audit_red(complete)
    finally:
        first.write_bytes(original)
