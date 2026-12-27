"""The shared reader agrees with the stock models, and no word sees a later one."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from . import decoders

TEXTS = [
    "The clock shows nine and the sky looks blue.",
    "The clock shows ten and the sky looks grey.",
]


@pytest.fixture(scope="module", params=list(decoders.MODELS))
def model(request):
    try:
        return decoders.load(request.param)
    except OSError:
        pytest.skip(f"{request.param} is not in the local cache")


def test_the_blocks_add_up_to_the_stock_model(model):
    tokens = model.encode(TEXTS)
    states = model.states(tokens)
    assert states.shape == (2, model.layers + 1, tokens.shape[1], model.width)
    stock = model.model(tokens).logits
    ours = model.lens(states[:, -1])
    assert (ours - stock).abs().max() < 2e-3
    assert (ours.log_softmax(-1) - stock.log_softmax(-1)).abs().max() < 1e-3


def test_running_from_the_middle_changes_nothing(model):
    states = model.states(model.encode(TEXTS))
    middle = model.at_depth(0.5)
    assert torch.allclose(model.run_from(middle, states[:, middle]), states[:, -1], atol=1e-4)


def test_no_word_sees_a_later_one(model):
    tokens = model.encode(TEXTS)
    changed = tokens.clone()
    changed[:, -2] = tokens[0, 1]
    before, after = model.states(tokens), model.states(changed)
    assert torch.allclose(before[:, :, :-2], after[:, :, :-2], atol=1e-4)
    assert not torch.allclose(before[:, 1:, -1], after[:, 1:, -1], atol=1e-2)


def test_an_open_mask_lets_words_see_later_ones(model):
    tokens = model.encode(TEXTS)
    changed = tokens.clone()
    changed[:, -1] = tokens[0, 1]
    length = tokens.shape[1]
    everything = torch.ones(length, length, dtype=torch.bool)
    first, second = (model.run_block(0, model.embed(t), everything) for t in (tokens, changed))
    assert not torch.allclose(first[:, 1:-1], second[:, 1:-1], atol=1e-2)
