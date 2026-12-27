"""CPU controls for capture, normalization, injection and the explicit color readout."""

import pytest
import torch
from torch import nn

from research_track.checkpoints import multilayer


def test_offline_donor_and_actor_load_and_generate_without_hub_kernels(
    tmp_path, monkeypatch, no_hub_kernels
):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    monkeypatch.setattr(multilayer, "WIDTH", 8)
    config = Qwen3Config(
        vocab_size=4,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=36,
        head_dim=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        pad_token_id=0,
    )
    Qwen3ForCausalLM(config).save_pretrained(tmp_path, max_shard_size="20KB")
    vocab = {"<unk>": 0, "blue": 1, "red": 2, "<slot>": 3}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, chat_template="{{ messages[0]['content'] }}"
    )
    tokenizer.add_special_tokens({"additional_special_tokens": ["<slot>"]})
    tokenizer.save_pretrained(tmp_path)
    (tmp_path / "nla_meta.yaml").write_text(
        """schema_version: 2
role: actor
d_model: 8
tokens: {injection_char: "<slot>", injection_token_id: 3}
extraction: {injection_scale: 2.0}
prompt_templates: {actor: "Read {injection_char}"}
"""
    )

    rows = multilayer.run(tmp_path, tmp_path, torch.device("cpu"), samples=1, max_tokens=1)
    assert [row["injection"] for row in rows] == ["blue", "red", "zero"]
    assert all(row["color"] == "unparsed" for row in rows)


class ToyBlock(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, residual):
        return residual + self.shift, None


class ToyDonor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(ToyBlock(i + 1) for i in range(36))
        self.norm = nn.RMSNorm(2)
        with torch.no_grad():
            self.norm.weight.copy_(torch.tensor([2.0, 0.5]))

    def forward(self, input_ids, use_cache):
        assert use_cache is False
        x = input_ids.to(torch.float32).unsqueeze(-1).expand(-1, -1, 2)
        for layer in self.layers:
            x, _ = layer(x)
        return self.norm(x)


def test_capture_reads_final_token_in_block_order_before_final_norm_and_removes_hooks():
    model = ToyDonor()
    tokens = torch.tensor([[2, 1, 10]])
    outputs = multilayer.capture_blocks(model, model.layers, tokens)
    expected = torch.tensor([10 + sum(range(1, i + 2)) for i in range(8, 36)], dtype=torch.float32)
    torch.testing.assert_close(outputs, expected[:, None].expand(-1, 2))
    assert all(not layer._forward_hooks for layer in model.layers)
    normalized_final = model(input_ids=tokens, use_cache=False)[0, -1]
    torch.testing.assert_close(normalized_final, model.norm(outputs[-1].clone()))
    # The learned RMSNorm gains change direction, so per-vector rescaling cannot undo them.
    assert not torch.allclose(
        outputs[-1] / outputs[-1].norm(), normalized_final / normalized_final.norm()
    )


def test_injection_preserves_other_positions_orientation_and_zero_control():
    count = len(multilayer.BLOCKS)
    tokens = torch.tensor([[1] + [4] * count + [2]])
    embeddings = torch.ones((1, count + 2, 2))
    vectors = torch.arange(1, count + 1, dtype=torch.float32)[:, None] * torch.tensor([[3.0, 4.0]])
    vectors[2] *= -1
    vectors[7] = 0
    replaced = multilayer.inject(embeddings, tokens, 4, vectors, 10.0)
    torch.testing.assert_close(replaced[0, [0, -1]], torch.ones(2, 2))
    torch.testing.assert_close(replaced[0, 1], torch.tensor([6.0, 8.0]))
    torch.testing.assert_close(replaced[0, 3], torch.tensor([-6.0, -8.0]))
    torch.testing.assert_close(replaced[0, 8], torch.zeros(2))
    assert torch.all(embeddings == 1)
    gap = tokens.clone()
    gap[0, 2] = 1
    gap[0, -1] = 4
    with pytest.raises(ValueError, match="contiguous"):
        multilayer.inject(embeddings, gap, 4, vectors, 10.0)


def test_color_control_counts_an_abstention_as_neither_success():
    internal = "<think><explanation>red</explanation></think>"
    assert multilayer.explanation_color(internal + "<explanation>blue</explanation>") == "blue"
    assert multilayer.explanation_color("<think><explanation>red</explanation>") == "unparsed"
    assert multilayer.explanation_color("<explanation>red and blue</explanation>") == "both"
    assert multilayer.explanation_color("<explanation>red") == "unparsed"
    assert multilayer.explanation_color("red") == "unparsed"
    rows = [
        {"injection": "blue", "color": "blue"},
        {"injection": "red", "color": "blue"},
        {"injection": "red", "color": "unparsed"},
        {"injection": "zero", "color": "both"},
    ]
    assert multilayer.summarize(rows) == {
        "matched": 1,
        "reassigned": 1,
        "color_abstentions": 1,
        "color_rows": 3,
        "zero_rows": 1,
        "zero_mentions": 1,
        "zero_unparsed": 0,
    }


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("<explanation>blue</explanation><explanation>red</explanation>", "both"),
        ("<explanation>red</explanation>\n<EXPLANATION>\nBlue</EXPLANATION>", "both"),
        ("<explanation>red</explanation>blue<explanation>RED</explanation>", "red"),
        ("<explanation>triangle</explanation><explanation>blue</explanation>", "blue"),
        ("<explanation>redwood</explanation><explanation>bluebird</explanation>", "neither"),
    ],
)
def test_color_considers_every_complete_explanation(answer, expected):
    assert multilayer.explanation_color(answer) == expected
