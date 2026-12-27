"""Check the shared code on tiny random models: no checkpoint and no GPU needed."""

import functools
import random
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
import matplotlib.pyplot as plt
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


def hooks_on(model) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


@pytest.mark.parametrize("moment", ["while the hooks go on", "in the training", "after it"])
def test_you_can_stop_a_training_at_any_moment(tiny, monkeypatch, moment):
    text = torch.tensor([[1, 2, 3, 4, 5]])
    before, made, usual = tiny(text).logits, [], core.LoRA.adder
    monkeypatch.setattr(core, "load", lambda: (None, tiny))
    monkeypatch.setattr(core, "batch_loss", lambda rows: tiny(text).logits.square().mean())

    def adder(self, down, up):
        made.append(1)
        if moment == "while the hooks go on" and len(made) == 5:
            raise KeyboardInterrupt
        return usual(self, down, up)

    def visit(rows, weights, pace, moves):
        if moment == "in the training" and any(weight.any() for weight in weights[-3:]):
            raise KeyboardInterrupt

    monkeypatch.setattr(core.LoRA, "adder", adder)
    with (
        pytest.raises(KeyboardInterrupt),
        core.trained([("a question", "a reply", None)], steps=4, rate=0.1, visit=visit),
    ):
        assert hooks_on(tiny) == len(made) and not torch.allclose(tiny(text).logits, before)
        raise KeyboardInterrupt
    assert made and hooks_on(tiny) == 0
    assert_close(tiny(text).logits, before)


def test_unhook_leaves_the_hooks_of_the_library(tiny, monkeypatch):
    def ours(*_):
        pass

    load = functools.cache(lambda: (None, tiny))
    monkeypatch.setattr(core, "load", load)
    core.unhook()  # nobody has loaded the model yet, so there's nothing to do
    assert not load.cache_info().currsize
    load()

    layer = tiny.model.layers[1]
    layer.register_forward_hook(ours)
    layer.register_forward_pre_hook(functools.partial(ours, 1))
    theirs = layer.register_forward_hook(torch.is_tensor)  # a function from somewhere else
    core.unhook()
    assert hooks_on(tiny) == 1 and theirs.id in layer._forward_hooks
    theirs.remove()


def test_clean_keeps_the_hooks_that_were_there_before(tiny):
    """You may watch the model while a cell of ours runs. We only take off what came in between."""

    def yours(*_):
        pass

    layer = tiny.model.layers[1]
    watch = layer.register_forward_pre_hook(yours)
    with pytest.raises(KeyboardInterrupt), core.clean(tiny):
        layer.register_forward_pre_hook(yours)
        tiny.model.layers[0].register_forward_hook(yours)
        raise KeyboardInterrupt
    assert hooks_on(tiny) == 1 and watch.id in layer._forward_pre_hooks
    watch.remove()


def test_a_rerun_never_replaces_the_runs_in_the_guide(monkeypatch, tmp_path):
    for folder in ("results", "figures"):
        (tmp_path / folder).mkdir()
    saved = tmp_path / "results" / "W38.json"
    saved.write_text('{"runs": 1}', encoding="utf-8")
    monkeypatch.setattr(core, "HERE", tmp_path)
    drawn = []

    def draw_them(raw):
        drawn.append(raw["runs"])
        return {"W38": plt.figure(), "W38-more": plt.figure()}

    def run(*flags):
        monkeypatch.setattr("sys.argv", ["w38", *flags])
        core.command("W38", lambda: {"runs": 2}, str, draw_them)
        return sorted(path.name for path in (tmp_path / "figures").iterdir())

    assert run("--rerun") == [] and core.saved("W38") == {"runs": 1}
    assert run("--rerun", "--save") == ["W38-more-rerun.png", "W38-rerun.png"]
    assert core.saved("W38") == {"runs": 1} and core.saved("W38-rerun") == {"runs": 2}
    assert len(run("--save")) == 4 and drawn == [2, 1]
    assert saved.read_text(encoding="utf-8") == '{"runs": 1}'


def test_an_interval_can_weigh_questions_by_their_runs():
    values, sizes = torch.tensor([4.0, 0.0, 3.0, 1.0]), torch.tensor([4.0, 1.0, 4.0, 2.0])
    same = core.interval(values / 4, sizes=torch.ones(4))
    assert same == pytest.approx(core.interval(values / 4))
    low, high = core.interval(values, sizes=sizes)
    assert low < 8 / 11 < high <= 1
    assert core.interval(sizes, sizes=sizes) == [1, 1]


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
            if stop:
                raise KeyboardInterrupt

        def activation_checkpointing_disable(self):
            self.on = False

    monkeypatch.setattr(core, "device", lambda: "cuda")
    model, stop = Model(), True
    with pytest.raises(KeyboardInterrupt), core.recompute(model):
        pass
    assert not model.on  # somebody stopped it while it was being switched on
    stop = False
    with core.recompute(model):
        with core.recompute(model):
            assert model.on
        assert model.on and model.model.layers[0].training
    assert not model.on and not model.model.layers[0].training
