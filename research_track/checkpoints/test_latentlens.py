"""CPU checks for the released-bank search and matched scene analysis."""

from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch.nn import functional as F

from research_track.checkpoints import latentlens as study
from research_track.vision.scenes import BG, H, W, generate


@pytest.mark.parametrize("chunk_rows", [1, 3])
def test_raw_logit_search_rejects_overflow_even_below_the_cutoff(chunk_rows):
    # Finite operands can still yield -inf, which would otherwise disappear from the top two.
    query = torch.tensor([[2.0]])
    candidates = torch.tensor([[1.0], [2.0], [-torch.finfo(torch.float32).max]])
    with pytest.raises(ValueError, match="finite"):
        study.matrix_topk(query, candidates, k=2, chunk_rows=chunk_rows, cosine=False)


@pytest.mark.parametrize("chunk_rows", [1, 3, 64])
@pytest.mark.parametrize("cosine", [False, True])
def test_streamed_rank_matches_dense_scores_and_tie_order(chunk_rows, cosine):
    queries = torch.tensor([[2.0, 0.0], [-4.0, 0.0], [1.0, 2.0]])
    # Duplicate directions create ties above and exactly across the cutoff.
    candidates = torch.tensor(
        [[0.5, 0.0], [6.0, 0.0], [0.0, 9.0], [-3.0, 0.0], [6.0, 0.0], [-4.0, 0.0], [0.1, 0.0]],
        dtype=torch.float16,
    )
    q, b = queries, candidates.float()
    dense = (F.normalize(q) @ F.normalize(b).T) if cosine else (q @ b.T)
    expected_rows = dense.argsort(descending=True, stable=True)[:, :3]
    actual, rows = study.matrix_topk(
        queries, candidates, k=3, chunk_rows=chunk_rows, query_rows=2, cosine=cosine
    )
    torch.testing.assert_close(rows, expected_rows)
    torch.testing.assert_close(actual, dense.gather(1, expected_rows), atol=1e-6, rtol=1e-6)


def test_cosine_ignores_zero_bank_rows_and_rejects_zero_queries():
    query = torch.tensor([[1.0, 0.0]])
    bank = torch.tensor([[0.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    values, rows = study.matrix_topk(query, bank, k=2, chunk_rows=1)
    torch.testing.assert_close(rows, torch.tensor([[2, 1]]))
    torch.testing.assert_close(values, torch.tensor([[0.0, -1.0]]))
    with pytest.raises(ValueError, match="nonzero"):
        study.matrix_topk(torch.zeros_like(query), bank, k=2)
    with pytest.raises(ValueError, match="finite scores"):
        study.matrix_topk(query, bank, k=3)


def test_cross_layer_merge_has_no_same_layer_preference():
    def match(layer, row, score):
        return study.Neighbor(score, layer, row, 0, "x")

    lists = [
        match(27, 0, 0.9),
        match(27, 1, 0.6),
        match(4, 9, 0.8),
        match(1, 5, 0.8),
        match(4, 1, 0.8),
    ]
    output = study.cross_layer_topk(lists, k=4)
    assert [(item.layer, item.row) for item in output] == [(27, 0), (1, 5), (4, 1), (4, 9)]


def test_bank_loader_checks_file_before_mmap(tmp_path, monkeypatch):
    path = study.bank_path(tmp_path, 4)
    path.parent.mkdir()
    metadata = [{"token_str": " circle", "token_id": 7, "caption": "A circle", "position": 1}] * 6
    tensor = torch.arange(24, dtype=torch.float16).reshape(6, 4)
    torch.save({"embeddings": tensor, "metadata": metadata}, path)
    raw = path.read_bytes()
    monkeypatch.setattr(study, "BANK_BYTES", len(raw))
    monkeypatch.setattr(study, "BANK_WIDTH", 4)
    monkeypatch.setattr(study, "BANK_SHA256", {4: sha256(raw).hexdigest()})
    original_load = torch.load
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs)
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", record)
    actual, actual_metadata = study.bank_layer(tmp_path, 4)
    torch.testing.assert_close(actual, tensor)
    assert actual_metadata == metadata
    assert calls == [{"map_location": "cpu", "mmap": True, "weights_only": True}]
    path.write_bytes(b"!" + raw[1:])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        study.bank_layer(tmp_path, 4)
    assert len(calls) == 1


def test_scene_panel_balances_edit_pairs_and_has_a_shared_background(tmp_path):
    root = tmp_path / "scenes"
    labels = generate(root, n=15, seed=29)
    train, val, test = [
        study.scene_panel(labels, split) for split in ("train", "validation", "test")
    ]
    assert [len(train), len(val), len(test)] == [9, 3, 3]
    assert not {rows[0]["world"] for rows in train} & {rows[0]["world"] for rows in test}
    for siblings in test:
        assert [(row["red"], row["blue"]) for row in siblings] == [(0, 0), (0, 1), (1, 0), (1, 1)]
        images = []
        for row in siblings:
            with Image.open(root / row["image"]) as image:
                images.append(image.convert("RGB"))
        grid = (12, 16)
        locations = study.patch_locations(images, grid, siblings[0]["centers_xy"])
        assert len(set(locations.values())) == 3
        assert all(
            image.crop(study.tile_box(locations["background"], grid)).getextrema()
            == tuple((channel, channel) for channel in BG)
            for image in images
        )


def test_extraction_uses_image_placeholder_positions_and_one_forward_per_image(
    tmp_path, monkeypatch
):
    root = tmp_path / "scenes"
    labels = generate(root, n=3, seed=29)
    panel = study.scene_panel(labels, "test")
    image_id = 13
    patch_count = 12 * 16
    ids = torch.tensor([[1, 2] + [image_id] * patch_count + [3, 4, 5]])

    class Batch(dict):
        def to(self, device):
            assert device == torch.device("cpu")
            return self

    def image_inputs(_processor, image, question):
        assert image.size == (W, H) and question == "Describe this image."
        return Batch(input_ids=ids, image_grid_thw=torch.tensor([[1, 24, 32]]))

    calls = []

    def forward(*, input_ids, image_grid_thw, use_cache, output_hidden_states):
        calls.append(input_ids)
        assert not use_cache and output_hidden_states
        positions = torch.arange(input_ids.shape[1], dtype=torch.float32)
        state = positions[None, :, None].repeat(1, 1, 2)
        return SimpleNamespace(hidden_states=(state, state + 1000))

    model = SimpleNamespace(
        device=torch.device("cpu"),
        model=forward,
        config=SimpleNamespace(
            image_token_id=image_id, vision_config=SimpleNamespace(spatial_merge_size=2)
        ),
    )
    monkeypatch.setattr(study, "image_inputs", image_inputs)
    patches, states = study.collect_visual_queries(model, None, root, panel, [0, 1])
    assert states.shape == (2, 12, 2)
    assert len(calls) == 4
    for column, patch in enumerate(patches):
        assert patch.token_position == patch.patch_index + 2
        assert states[0, column, 0].item() == patch.token_position
        assert states[1, column, 0].item() == patch.token_position + 1000


def test_prefix_verifies_token_identity_and_excludes_the_suffix():
    class Tokenizer:
        def __call__(self, _text, truncation, max_length):
            assert truncation and max_length == 512
            return SimpleNamespace(input_ids=[2, 3, 4])

        def decode(self, tokens, clean_up_tokenization_spaces):
            assert not clean_up_tokenization_spaces
            return " ".join({2: "a", 3: "red", 4: "circle"}[token] for token in tokens)

    expand = study.prefix_decoder(Tokenizer())
    match = study.Neighbor(0.95, 4, 0, 3, " red", "a red circle", 1)
    record = expand(match)
    assert record["prefix"] == "a red"
    assert study.shape_words([record], "caption") == frozenset({"circle"})
    assert study.shape_words([record], "prefix") == frozenset()
    incorrect = study.Neighbor(0.95, 4, 0, 4, " circle", "a red circle", 1)
    assert expand(incorrect)["prefix"] is None


def test_localization_scores_require_a_specific_change_in_both_siblings():
    records = []
    for red in (0, 1):
        for blue in (0, 1):
            for role in study.ROLES:
                # Red follows the true cue in both twins. Blue always names the same shape.
                text = (
                    ("circle", "square")[red]
                    if role == "red"
                    else "circle"
                    if role == "blue"
                    else "triangular"
                )
                records.append(
                    {
                        "world": 42,
                        "role": role,
                        "red": red,
                        "blue": blue,
                        "labels": ["circle", "square"],
                        "methods": {"synthetic": [{"token": text}]},
                    }
                )
    scores = study.summarize_layer(records, "synthetic", "token")
    assert scores["target_only_hits"] == 6
    assert scores["target_wins"] == 6
    assert scores["background_wins"] == 2
    assert scores["specific_sibling_switches"] == 2 and scores["sibling_pairs"] == 4
    assert scores["world_mean_target_minus_background"] == {42: 0.5}


def test_common_prefix_support_prevents_a_missing_data_rank_reversal():
    labels = ["circle", "square"]
    cross, same, shift = study.PREFIX_METHODS
    missing = {
        cross: {(0, 0, "blue"), (0, 1, "blue"), (1, 0, "blue")},
        same: {(0, 1, "red"), (1, 1, "red"), (1, 0, "background")},
        shift: {(1, 1, "blue")},
    }
    records: list[dict] = []
    for red in (0, 1):
        for blue in (0, 1):
            for role in study.ROLES:
                key = (red, blue, role)
                cross_shape = (
                    "square" if key == (0, 0, "red") else labels[red if role == "red" else blue]
                )
                same_shape = labels[red] if role == "red" else "none"
                if role == "background":
                    cross_shape = "none"
                methods = {}
                for method, text in zip(
                    (cross, same, shift), (cross_shape, same_shape, "none"), strict=True
                ):
                    # Obscure just the fifth prefix. The remaining four can still contain the shape.
                    methods[method] = [
                        {
                            "layer": 4,
                            "row": i,
                            "token": text,
                            "caption": text,
                            "prefix": None if i == 4 and key in missing[method] else text,
                        }
                        for i in range(study.TOP_K)
                    ]
                records.append(
                    {
                        "query_layer": 4,
                        "world": 42,
                        "role": role,
                        "red": red,
                        "blue": blue,
                        "labels": labels,
                        "methods": methods,
                    }
                )
    layer_zero = [
        row
        | {
            "query_layer": 0,
            "methods": {cross: row["methods"][cross], shift: row["methods"][shift]},
        }
        for row in records
    ]
    summary = study.summarize(records + layer_zero)
    first, second = summary[4][cross]["prefix"], summary[4][same]["prefix"]
    assert (first["target_only_hits"], first["target_rows_with_text"]) == (4, 5)
    assert (second["target_only_hits"], second["target_rows_with_text"]) == (2, 6)
    common = summary[4]["prefix_common_support"]
    assert common["coverage"] == {
        "patch_rows": {"eligible": 5, "total": 12, "fraction": 5 / 12},
        "target_rows": {"eligible": 2, "total": 8, "fraction": 0.25},
        "localization_pairs": {"eligible": 1, "total": 8, "fraction": 0.125},
        "sibling_pairs": {"eligible": 1, "total": 4, "fraction": 0.25},
        "localization_worlds": {"eligible": 1, "total": 1, "fraction": 1.0},
    }
    for method in (cross, same, shift):
        cells = common["methods"][method]
        assert (
            cells["target_rows_with_text"],
            cells["localization_pairs"],
            cells["sibling_pairs"],
        ) == (2, 1, 1)
    first, second = common["methods"][cross], common["methods"][same]
    assert (first["target_only_hits"], second["target_only_hits"]) == (1, 2)
    assert (first["background_wins"], second["target_wins"]) == (1, 1)
    assert (first["specific_sibling_switches"], second["specific_sibling_switches"]) == (0, 1)
    zero = summary[0]["prefix_common_support"]
    assert set(zero["methods"]) == {cross, shift}
    assert zero["coverage"]["target_rows"]["eligible"] == 4
    assert zero["coverage"]["localization_pairs"]["eligible"] == 4
    assert zero["coverage"]["sibling_pairs"]["eligible"] == 2
