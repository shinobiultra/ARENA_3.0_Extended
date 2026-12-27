"""Small CPU checks of the offline Qwen2 inference paths."""

import math

import pytest
import torch
import yaml
from safetensors.torch import save_file
from transformers import AutoModel, Qwen2Config, Qwen2ForCausalLM, Qwen2Model

from research_track.checkpoints import single_site as nla


def test_first_cuda_stage_initializes_the_device_before_resetting_peaks(monkeypatch):
    device = torch.device("cuda:0")
    events = []

    def reset(target):
        if ("sync", target) not in events:
            raise RuntimeError("Invalid device argument")
        events.append(("reset", target))

    def measure():
        events.append(("forward", device))
        return "captured"

    monkeypatch.setattr(torch.cuda, "synchronize", lambda d: events.append(("sync", d)))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 32)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda d: 64)
    stages = {}
    assert nla._measure("donor_capture", measure, device, stages) == "captured"
    assert events == [("sync", device), ("reset", device), ("forward", device), ("sync", device)]
    assert stages["donor_capture"]["peak_allocated_bytes"] == 32
    assert stages["donor_capture"]["peak_reserved_bytes"] == 64


def test_injection_requires_same_marker_and_both_neighbors():
    assert nla.injection_position([1, 5, 6, 7, 9], 6, 5, 7) == 2
    for bad in ([6, 7], [5, 6], [1, 6, 7], [5, 6, 8], [5, 6, 7, 6], [5, 7]):
        with pytest.raises(ValueError):
            nla.injection_position(bad, 6, 5, 7)
    prompt = torch.arange(20).reshape(1, 5, 4)
    patch = nla.vector_with_norm(torch.tensor([3, 0, 4, 0]), 10)
    swapped = nla.replace_row(prompt, 2, patch)
    torch.testing.assert_close(swapped[0, 2], torch.tensor([6, 0, 8, 0]))
    torch.testing.assert_close(swapped[:, [0, 1, 3, 4]], prompt[:, [0, 1, 3, 4]])
    torch.testing.assert_close(prompt[0, 2], torch.tensor([8, 9, 10, 11]))
    for invalid in (torch.zeros(4), torch.tensor([1, math.nan])):
        with pytest.raises(ValueError):
            nla.vector_with_norm(invalid, 10)


def test_direction_scores_equal_scaled_sphere_distance():
    axis = torch.tensor([1.0, 0, 0, 0])
    orthogonal = torch.tensor([0.0, 1, 0, 0])
    assert nla.direction_scores(axis, 3 * axis, 2) == {"cosine": 1.0, "mse": 0.0}
    assert nla.direction_scores(axis, -axis, 2) == {"cosine": -1.0, "mse": 4.0}
    assert nla.direction_scores(axis, orthogonal, 2) == {"cosine": 0.0, "mse": 2.0}
    assert nla.direction_scores(axis, orthogonal, 1) == {"cosine": 0.0, "mse": 0.5}
    with pytest.raises(ValueError):
        nla.direction_scores(axis, torch.ones(3), 2)


def test_blind_scoring_counts_ambiguous_and_empty_outputs():
    outputs = {
        site: {
            "blue": {"explanation": "Blue in the sentence."},
            "red": {"explanation": "Red or blue."},
            "neutral": {"explanation": "No reference to a color."},
        }
        for site in nla.SITES
    }
    outputs["block20"]["neutral"]["explanation"] = "red and blue"
    packet, key = nla.blinded_descriptions(outputs)
    assert packet == nla.blinded_descriptions(outputs)[0]
    assert all(row.keys() == {"id", "text"} for row in packet)
    votes = {row["id"]: nla.color_label(row["text"]) for row in packet}
    scores = nla.score_blind(key, votes)["by_site"]
    assert scores["tuple20"] == {
        "colored_hits": 1,
        "colored_total": 2,
        "neutral_color_claims": 0,
        "neutral_total": 1,
    }
    assert scores["block20"]["neutral_color_claims"] == 1
    assert nla.color_label("Credited and blueprints") == "neither"
    assert nla._decode_actor("<explanation> blue\n") == {
        "raw": "<explanation> blue\n",
        "explanation": "<explanation> blue",
        "complete_tags": False,
    }
    assert nla._decode_actor("<explanation> blue\n </explanation>")["explanation"] == "blue"
    with pytest.raises(ValueError):
        nla.score_blind(key, {})


def _small_config(layers):
    return Qwen2Config(
        vocab_size=15,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        pad_token_id=0,
        eos_token_id=None,
    )


class SmallTokenizer:
    pad_token_id = 0
    unk_token_id = 1

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            return [4, 5, 8, 11]
        if text == "㈎":
            return [6]
        if text.startswith("The triangle is"):
            cue = {"blue": 2, "red": 3, "here": 4}[text.split()[3].rstrip(".")]
            return [9, 10, cue, 12]
        return [{" blue": 2, " red": 3}[text]]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        assert messages == [{"role": "user", "content": "Read ㈎"}]
        assert tokenize and add_generation_prompt and not return_dict
        return [4, 5, 6, 7, 8]

    def decode(self, ids, *, skip_special_tokens=False):
        assert not skip_special_tokens
        return " ".join(map(str, ids))


@torch.inference_mode()
def test_capture_and_greedy_generate_use_real_qwen2(tmp_path, monkeypatch, no_hub_kernels):
    torch.manual_seed(122)
    monkeypatch.setattr(nla, "WIDTH", 8)
    monkeypatch.setattr(nla, "MAX_NEW_TOKENS", 3)
    tokenizer = SmallTokenizer()
    monkeypatch.setattr(nla, "_tokenizer", lambda _path: tokenizer)
    model = Qwen2ForCausalLM(_small_config(28))
    model.save_pretrained(tmp_path)

    vectors, receipts, token_ids = nla.capture_donors(tmp_path, torch.device("cpu"))
    assert token_ids == {"blue": 2, "red": 3}
    assert receipts["blue"]["input_ids"] == [9, 10, 2, 12]
    assert receipts["red"]["final_token"] == "12"
    assert vectors["tuple20"]["blue"].shape == (8,)
    assert not torch.equal(vectors["tuple20"]["blue"], vectors["block20"]["blue"])

    model = nla._load_model(Qwen2ForCausalLM, tmp_path, torch.device("cpu"), layers=28)
    meta = {
        "tokens": {
            "injection_char": "㈎",
            "injection_token_id": 6,
            "injection_left_neighbor_id": 5,
            "injection_right_neighbor_id": 7,
        },
        "prompt_templates": {"av": "Read {injection_char}"},
    }
    ids, pos = nla._actor_prompt(tokenizer, meta)
    seen = []

    def spy(_mod, _args, kwargs):
        if kwargs.get("inputs_embeds") is not None:
            seen.append(kwargs["inputs_embeds"].clone())

    with model.model.register_forward_pre_hook(spy, with_kwargs=True):
        blue = nla._greedy_injection(
            model, tokenizer, ids, pos, vectors["block20"]["blue"], 3.0, "cpu"
        )
        red = nla._greedy_injection(
            model, tokenizer, ids, pos, vectors["block20"]["red"], 3.0, "cpu"
        )
    assert len(blue["generated_ids"]) == len(red["generated_ids"]) == 3
    assert len(seen) == 2
    torch.testing.assert_close(seen[0][:, [0, 1, 3, 4]], seen[1][:, [0, 1, 3, 4]])
    assert not torch.equal(seen[0][0, pos], seen[1][0, pos])
    assert float(torch.linalg.vector_norm(seen[0][0, pos].float())) == pytest.approx(3, abs=0.01)

    logged = nla.replay_logits(
        tmp_path, torch.device("cpu"), vectors, {site: {} for site in nla.SITES}
    )
    for site in nla.SITES:
        replay = logged["sites"][site]["condition_logits"]
        assert replay["donor_neutral"] == logged["neutral_unpatched"]
        assert replay["donor_blue"]["blue_minus_red"] != replay["donor_red"]["blue_minus_red"]


@torch.inference_mode()
def test_reconstructor_loads_prefixed_backbone_and_separate_head(
    tmp_path, monkeypatch, no_hub_kernels
):
    torch.manual_seed(17)
    monkeypatch.setattr(nla, "WIDTH", 8)
    monkeypatch.setattr(nla, "_tokenizer", lambda _path: SmallTokenizer())
    config = _small_config(21)
    config.save_pretrained(tmp_path)
    config._attn_implementation = "eager"
    donor_model = Qwen2ForCausalLM(config).to(torch.bfloat16).eval()
    backbone_state = {
        name: tensor
        for name, tensor in donor_model.state_dict().items()
        if name.startswith("model.") and name != "model.norm.weight"
    }
    save_file(backbone_state, tmp_path / "model.safetensors")
    weight = torch.eye(8, dtype=torch.bfloat16) * 2
    save_file({"weight": weight}, tmp_path / "value_head.safetensors")
    meta = {
        "kind": "nla_model",
        "role": "ar",
        "d_model": 8,
        "extraction_layer_index": 20,
        "extraction": {"mse_scale": 8**0.5},
        "tokens": {"critic_suffix_ids": [8, 11]},
        "prompt_templates": {"ar": "Read {explanation}"},
    }
    (tmp_path / "nla_meta.yaml").write_text(yaml.safe_dump(meta))
    raw = []
    with donor_model.model.layers[-1].register_forward_hook(lambda _m, _a, h: raw.append(h[0, -1])):
        scaled = donor_model.model(torch.tensor([[4, 5, 8, 11]])).last_hidden_state[0, -1]
    expected = (weight @ raw[0]).float()
    assert not torch.allclose(raw[0], scaled)

    descriptions = {
        site: {
            "blue": {"explanation": "Slate is blue", "complete_tags": True},
            "red": {"explanation": "Slate is red", "complete_tags": False},
            "neutral": {"explanation": "", "complete_tags": False},
        }
        for site in nla.SITES
    }
    donors = {site: {"blue": expected} for site in nla.SITES}
    recovered, scores = nla.reconstruct_outputs(tmp_path, torch.device("cpu"), descriptions, donors)
    assert isinstance(
        nla._load_model(AutoModel, tmp_path, torch.device("cpu"), 21, missing=("norm.weight",)),
        Qwen2Model,
    )
    torch.testing.assert_close(recovered["block20"]["actor_blue"], expected)
    assert scores["tuple20"]["text_inputs"]["actor_color_swap_blue"] == "Slate is red"
    assert scores["block20"]["against_donors"]["actor_blue"]["blue"]["cosine"] == pytest.approx(1)

    meta["extraction_layer_index"] = 19
    (tmp_path / "nla_meta.yaml").write_text(yaml.safe_dump(meta))
    with pytest.raises(ValueError, match="Expected L20"):
        nla._sidecar(tmp_path, "ar")
