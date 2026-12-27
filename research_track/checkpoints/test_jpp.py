"""CPU coverage of the local-only J++ runner and benchmark summaries."""

import argparse
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5Tokenizer

from research_track.checkpoints import jpp


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("bad", [torch.nan, torch.inf, -torch.inf])
def test_unembed_rejects_nonfinite_readouts_before_any_vocabulary_mask(bad):
    head = torch.nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[2.0, 0.0], [1.0, 0.0], [bad, 0.0]]))
    # A NaN candidate beats everything under a naive 1 + count(logit > candidate).
    # A negative infinity could be discarded by the filter, hiding the failed measurement.
    with pytest.raises(ValueError, match="finite"):
        jpp.unembed(torch.tensor([[1.0, 1.0]]), torch.nn.Identity(), head)


def test_lens_is_hashed_before_mmap(tmp_path, monkeypatch):
    release = replace(jpp.RELEASES["9b"], width=3, blocks=2)
    path = tmp_path / "lens.pt"
    matrix = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    torch.save(
        {
            "config": {
                "hf_model_name": release.model,
                "d_model": 3,
                "relative_end_transport_layer": -1,
                "lens_type": "jacobian",
            },
            "parameters": {"jacobians": {0: matrix}},
            "source_layers": [0],
        },
        path,
    )
    original_load = torch.load
    calls = []

    def load(*args, **kwargs):
        calls.append(kwargs)
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", load)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        jpp.load_lens(path, release)
    assert calls == []
    fixture = replace(release, lens_digest=digest(path))
    maps, config = jpp.load_lens(path, fixture)
    assert calls == [{"weights_only": True, "mmap": True, "map_location": "cpu"}]
    torch.testing.assert_close(maps[0], matrix)
    assert config["relative_end_transport_layer"] == -1
    with pytest.raises(ValueError, match="metadata does not match"):
        jpp.load_lens(path, replace(fixture, model=jpp.RELEASES["27b"].model))


def test_layer_parser_has_only_unique_nonnegative_blocks():
    assert jpp.parse_layers("4,12,28") == (4, 12, 28)
    for invalid in ("", "-1", "4,4", "four"):
        with pytest.raises(argparse.ArgumentTypeError):
            jpp.parse_layers(invalid)


def test_inspect_cli_dispatches_the_model_and_binds_valid_layers(tmp_path, monkeypatch, capsys):
    lens_path = tmp_path / "unused.pt"
    variants = []

    def fake_load(_lens, release):
        variants.append(release.model)
        return {0: torch.eye(1)}, {}

    monkeypatch.setattr(jpp, "load_lens", fake_load)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    base = ["--lens", str(lens_path), "--inspect"]
    jpp.main(base)
    default = json.loads(capsys.readouterr().out)
    assert default["layers"] == [4, 8, 12, 16, 20, 24, 28] and default["target_block"] == 31
    jpp.main([*base, "--model", "27b"])
    bigger = json.loads(capsys.readouterr().out)
    assert bigger["layers"] == [8, 16, 24, 32, 40, 48, 56] and bigger["target_block"] == 63
    assert bigger["lens_sha256"] != default["lens_sha256"]
    assert variants == ["Qwen/Qwen3.5-9B", "Qwen/Qwen3.6-27B"]
    with pytest.raises(SystemExit) as exc:
        jpp.main([*base, "--layers", "31"])
    assert exc.value.code == 2
    jpp.main([*base, "--model", "27b", "--layers", "31"])
    assert json.loads(capsys.readouterr().out)["layers"] == [31]


def test_summary_uses_item_weights_and_keeps_correct_slice_and_layer_chances():
    def mode_ranks(a, b):
        return {method: {"a": a, "b": b} for method in jpp.METHODS}

    rows = [
        {
            "candidate_ids": {"a": [1], "b": [2]},
            "correct": True,
            "readout": {"4": mode_ranks(1, 11), "8": mode_ranks(11, 1)},
        },
        {
            "candidate_ids": {"a": [1]},
            "correct": False,
            "readout": {"4": mode_ranks(11, 1), "8": mode_ranks(11, 1)},
        },
        {"candidate_ids": {}, "correct": True, "readout": {}},
    ]
    result = jpp.summary(rows, [4, 8], "9b")
    all_rows = result["all_scoreable"]
    assert all_rows["items"] == 2 and all_rows["pairs"] == 3
    assert all_rows["methods"]["jpp_filtered"]["4"]["recall@10"] == {"item": 0.25, "pair": 1 / 3}
    assert all_rows["methods"]["jpp_filtered"]["best_of_selected"]["recall@10"] == {
        "item": 0.5,
        "pair": 2 / 3,
    }
    correct = result["9b_correct_only"]
    assert correct["items"] == 1 and correct["pairs"] == 2
    assert correct["methods"]["jpp_filtered"]["best_of_selected"]["mrr"] == {
        "item": 1.0,
        "pair": 1.0,
    }
    assert (
        jpp.summary(rows[1:], [4, 8], "9b")["9b_correct_only"]["methods"]["jpp_full"]["4"]["mrr"][
            "item"
        ]
        is None
    )


def test_local_qwen_capture_and_four_paired_readouts(tmp_path, no_hub_kernels):
    torch.manual_seed(7)
    vocab = {"<|endoftext|>": 0, "A": 1, "Ġ": 2, "b": 3, "c": 4, "r": 5, "?": 6, "x": 7}
    Qwen3_5Tokenizer(vocab=vocab, merges=[]).save_pretrained(tmp_path)
    model = Qwen3_5ForConditionalGeneration(
        Qwen3_5Config(
            text_config={
                "vocab_size": 8,
                "hidden_size": 16,
                "intermediate_size": 32,
                "head_dim": 8,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "layer_types": ["linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 2,
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
            },
            vision_config={
                "depth": 1,
                "hidden_size": 16,
                "out_hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "num_position_embeddings": 16,
            },
        )
    ).eval()
    model.save_pretrained(tmp_path)
    release = replace(
        jpp.RELEASES["9b"],
        width=16,
        vocab=8,
        blocks=2,
        model_digests={
            name: digest(tmp_path / name) for name in ("model.safetensors", "tokenizer.json")
        },
    )
    text, head, local_tokenizer = jpp.load_model(tmp_path, release, "cpu", torch.float32)
    prompt = "A bc"
    inp = torch.tensor([[1, 2, 3, 4]])
    hidden, native = jpp.capture(text, inp, [0, 1])
    with torch.inference_mode():
        normal = model(input_ids=inp, use_cache=False, logits_to_keep=1).logits[0, 0].float()
        torch.testing.assert_close(head(native).float()[0], normal, rtol=0, atol=0)
        greedy = int(normal.argmax())
        # A non-symmetric map whose transpose would not give the same answer.
        matrix = torch.eye(16)
        matrix[0, 1] = 2.0
        expected_jpp = jpp.unembed(hidden[0] @ matrix.T, text.norm, head)[0]
        expected_logit = jpp.unembed(hidden[0], text.norm, head)[0]

    def check_candidates(_eval_slug, _name, candidates, excluded):
        assert all(set(ids).difference(excluded) for ids in candidates.values())

    def rank(logits, ids):
        ranked = sorted(logits.tolist(), reverse=True)
        return min(ranked.index(float(logits[ident])) + 1 for ident in ids)

    token_ops = SimpleNamespace(
        candidate_token_ids=lambda _tok, label: [4, 5] if label == "warm" else [],
        check_candidates_not_all_excluded=check_candidates,
        next_token_matches_target=lambda decoded, target: target.startswith(decoded.strip()),
    )
    item = SimpleNamespace(
        name="tiny",
        eval_slug="multihop",
        prompt=prompt,
        target=local_tokenizer.decode([greedy]) + "!",
        intermediates=("warm", "missing"),
    )
    # Excluding the strongest non-target logit exercises the filtered rank path.
    foil = int(
        expected_jpp.masked_fill(
            torch.isin(torch.arange(8), torch.tensor([4, 5])), -torch.inf
        ).argmax()
    )
    rows = jpp.evaluate(
        text,
        head,
        local_tokenizer,
        {0: matrix},
        [item],
        layers=(0,),
        excluded=[foil],
        token_ops=token_ops,
        rank_fn=rank,
        top_k=2,
    )
    row = rows[0]
    assert row["greedy_id"] == greedy and row["correct"]
    assert row["input_ids"] == [1, 2, 3, 4] and row["readout_position"] == 3
    assert row["dropped_intermediates"] == ["missing"]
    for name, logits in (("jpp", expected_jpp), ("logit", expected_logit)):
        assert row["readout"]["0"][f"{name}_full"]["warm"] == rank(logits, [4, 5])
        filtered = logits.clone()
        filtered[foil] = -torch.inf
        assert row["readout"]["0"][f"{name}_filtered"]["warm"] == rank(filtered, [4, 5])
        assert all(t["id"] != foil for t in row["readout"]["0"]["top"][f"{name}_filtered"])
    assert all(not block._forward_hooks for block in text.layers)
