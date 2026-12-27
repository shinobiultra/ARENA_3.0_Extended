"""A failed attempt at W58 must leave the shared judge ready for another try."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import qwen, w58


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
@pytest.mark.parametrize("when", ["rounding", "judging", "restoring"])
def test_rounding_restores_the_shared_model_after_failure_and_retry(monkeypatch, error, when):
    model = torch.nn.Module()
    model.first = torch.nn.Linear(2, 1)
    model.second = torch.nn.Linear(2, 1)
    model.lm_head = torch.nn.Linear(2, 1)
    model.requires_grad_(False)
    model.first.weight.copy_(torch.tensor([[1.0, 0.125]]))
    # A bfloat16 backup would silently change this weight even on a successful run.
    model.second.weight.copy_(torch.tensor([[1.0001, -0.125]]))
    monkeypatch.setattr(qwen, "load", lambda: (None, model))
    before = {name: p.clone() for name, p in model.named_parameters()}

    def check_restored():
        for name, param in model.named_parameters():
            assert torch.equal(param, before[name]), name

    def round_layer(weight, bits):
        if when == "rounding" and weight is model.second.weight:
            assert model.first.weight[0, 1] == 0
            weight.zero_()  # a learner might change this row before failing
            raise error("rounding")
        return w58.round_weights(weight, bits)

    copy = model.second.weight.copy_

    def interrupt_copy(value):
        monkeypatch.setattr(model.second.weight, "copy_", copy)
        raise error("restoring")

    with pytest.raises(error, match=when), w58.Rounded(round_layer, 3):
        if when == "judging":
            raise error("judging")
        monkeypatch.setattr(model.second.weight, "copy_", interrupt_copy)
    check_restored()

    with w58.Rounded(w58.round_weights, 3):
        assert model.first.weight[0, 1] == model.second.weight[0, 1] == 0
        assert torch.equal(model.lm_head.weight, before["lm_head.weight"])
    check_restored()


def test_check_accepts_double_precision():
    w58.check(lambda weight, bits: w58.round_weights(weight.double(), bits))
