"""Check the shared code on tiny random models: no checkpoint and no GPU needed."""

import random
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import core
from .sampling import draw, sample

END = 7


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    config = transformers.Qwen2Config(
        vocab_size=50,
        hidden_size=48,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    return transformers.Qwen2ForCausalLM(config).double().eval().requires_grad_(False)


def one_at_a_time(model, prompt, longest):
    """Read the whole text again for every new token. Slow, and hard to get wrong."""
    text = list(prompt)
    for _ in range(longest):
        text.append(model(torch.tensor([text])).logits[0, -1].argmax().item())
        if text[-1] == END:
            break
    return text[len(prompt) :]


@pytest.mark.parametrize("budget", [10_000, 250, 90])
def test_pausing_rows_changes_no_reply(tiny, budget):
    rng = random.Random(0)
    prompts = [[rng.randrange(50) for _ in range(rng.randint(3, 25))] for _ in range(12)]
    expected = [one_at_a_time(tiny, prompt, 20) for prompt in prompts]
    assert sample(tiny, prompts, END, 20, temperature=0, budget=budget) == expected


def test_tokens_are_drawn_from_the_most_likely_ones():
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0, -5.0]])
    tokens = draw(logits.expand(40_000, 5), 1.0, 0.9, 4, torch.Generator().manual_seed(0))
    share = torch.bincount(tokens, minlength=5) / len(tokens)
    wanted = logits[0, :3].softmax(0)  # the first three reach 90% together
    assert_close(share[:3], wanted, atol=0.01, rtol=0)
    assert share[3:].sum() == 0


def test_an_untrained_lora_changes_nothing_and_a_trained_one_can_be_removed(tiny):
    text = torch.tensor([[1, 2, 3, 4, 5]])
    before = tiny(text).logits
    lora = core.LoRA(tiny, rank=4)
    assert_close(tiny(text).logits, before)
    for up in lora.up:
        up.data.normal_()
    assert not torch.allclose(tiny(text).logits, before, atol=1e-3)
    lora.reset(0)
    assert_close(tiny(text).logits, before)
    lora.up[0].data.fill_(1)
    lora.remove()
    assert_close(tiny(text).logits, before)


def test_a_wilson_interval_stays_between_zero_and_one():
    assert core.wilson(0, 10)[0] == 0 and core.wilson(10, 10)[1] == 1
    low, high = core.wilson(50, 100)
    assert low == pytest.approx(0.404, abs=0.002) and high == pytest.approx(0.596, abs=0.002)


def test_recomputing_changes_no_gradient(tiny, monkeypatch):
    lora = core.LoRA(tiny, rank=4)
    try:
        lora.trainable(True)
        with torch.no_grad():
            for up in lora.up:
                up += 0.01
        tokens = torch.arange(24).view(2, 12)

        def gradients():
            return torch.autograd.grad(
                tiny(tokens, use_cache=False).logits.logsumexp(-1).sum(), lora.weights()
            )

        plain = gradients()
        monkeypatch.setattr(core, "device", lambda: "cuda")  # on a CPU there's nothing to save
        read = []
        watch = tiny.model.layers[0].self_attn.register_forward_hook(lambda *_: read.append(1))
        with core.recompute(tiny):
            again = gradients()
        watch.remove()
        assert len(read) == 2  # once on the way forward, once more for the gradient
        for one, other in zip(plain, again, strict=True):
            assert_close(one, other)
        assert not any(module.training for module in tiny.modules())
    finally:
        lora.remove()


def test_the_memory_saver_stays_on_while_it_is_nested(monkeypatch):
    """A visit inside the training saves memory too, and must not switch it off for the training."""

    class Model:
        def __init__(self):
            self.model = SimpleNamespace(layers=[SimpleNamespace(training=False)])
            self.on = False

        def activation_checkpointing_enable(self, _):
            self.on = True

        def activation_checkpointing_disable(self):
            self.on = False

    monkeypatch.setattr(core, "device", lambda: "cuda")
    model = Model()
    with core.recompute(model):
        with core.recompute(model):
            assert model.on
        assert model.on and model.model.layers[0].training
    assert not model.on and not model.model.layers[0].training
