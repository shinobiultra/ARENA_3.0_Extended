"""Small CPU oracles. No datasets, models or network access required."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from research_track.labs import paper_g7 as lab


def test_signed_mask_ties_fixed_and_budget():
    lab.check(lab.select, lab.kl, lab.interaction)
    z = torch.tensor([[[0.0, 0.0, 0.0], [-4.0, 4.0, 1.0]]])
    assert (lab.select(z, 1).sum(-1) == 1).all()
    for k in (0, 4):
        with pytest.raises(ValueError):
            lab.select(z, k)
    bad = lab.Edit("dynamic", choose=lambda x, k, fixed: x.bool())
    with pytest.raises(ValueError, match="exactly"):
        bad(0, torch.zeros((1, 2, lab.WIDTH)))


@pytest.mark.parametrize("defect", ["threshold", "empty", "wrong_magnitude", "global_budget"])
def test_fast_check_rejects_bad_ties_and_zero_rows(defect):
    def broken(z, k, fixed=None):
        keep = lab.select(z, k, fixed)
        if fixed is not None or k != 1:
            return keep
        if defect == "threshold":
            return z.abs() >= z.abs().amax(dim=-1, keepdim=True)
        if defect == "empty":
            return keep & (z != 0)
        tied = (z.abs() == z.abs().amax(-1, keepdim=True)).sum(-1) == 2
        if defect == "wrong_magnitude":
            keep[tied] = z[tied] == 0
        else:
            # Redistribute slots without changing the total across all rows.
            keep[tied] = z[tied] != 0
            keep[z.abs().sum(-1) == 0] = False
        return keep

    with pytest.raises(AssertionError, match="slots|magnitudes"):
        lab.check(broken, lab.kl, lab.interaction)


@pytest.mark.parametrize("reverse", [True, False])
def test_fast_check_accepts_either_tied_index(reverse):
    def signed_tie(z, k, fixed=None):
        if fixed is not None:
            return fixed.expand_as(z)
        scores = z.flip(-1) if reverse else z
        ids = scores.abs().argsort(dim=-1, descending=True, stable=True)[..., :k]
        keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, ids, True)
        return keep.flip(-1) if reverse else keep

    z = torch.tensor([[[4.0, -4.0, 0.0]]])
    assert signed_tie(z, 1)[0, 0, int(reverse)]
    lab.check(signed_tie, lab.kl, lab.interaction)


def test_likelihood_uses_clean_weights_and_vocab_axis():
    clean = torch.tensor([[[1.0, -3.0, 2.0], [1.0, 2.0, 3.0]]])
    edited = torch.tensor([[[0.0, 0.0, 0.0], [4.0, 5.0, 6.0]]])
    p, q = map(torch.distributions.Categorical, [clean.softmax(-1), edited.softmax(-1)])
    oracle = torch.distributions.kl_divergence(p, q)
    torch.testing.assert_close(lab.kl(clean, edited), oracle)
    assert oracle.shape == (1, 2) and abs(oracle[0, 1]) < 1e-6
    with pytest.raises(AssertionError):
        lab.check(lab.select, lambda p, q: lab.kl(q, p), lab.interaction)


def test_rotation_preserves_readout_but_mask_changes_it(monkeypatch):
    q = lab.rotation(4, 17)
    assert torch.equal(q, lab.rotation(4, 17))
    torch.testing.assert_close(q.T @ q, torch.eye(4, dtype=q.dtype))
    torch.testing.assert_close(q.det(), torch.tensor(1.0, dtype=q.dtype))
    monkeypatch.setattr(lab, "WIDTH", 4)
    monkeypatch.setattr(lab, "K", 1)
    h = torch.tensor([[[4.0, 0.0, 0.0, 0.0]]])
    out = torch.tensor([[2.0, 3.0, 0.0, 7.0]]).T
    torch.testing.assert_close(lab.Edit("all", q)(0, h) @ out, h @ out)
    assert not torch.allclose(lab.Edit("wrong", q)(0, h) @ out, h @ out)
    torch.testing.assert_close(lab.Edit("dynamic")(0, h), h)
    assert not torch.allclose(lab.Edit("dynamic", q)(0, h), h)
    for name in ("identity", "round trip 17"):
        with pytest.raises(ValueError):
            lab.verify(name, h, h + 1, torch.zeros(1))


def test_document_grouping_drops_short_and_identical_prefixes():
    docs = [[1], [1] * 33, [1] * 16 + [2] * 20, *[[i] * 33 for i in range(2, 101)]]
    ids, tokens = lab.windows(docs, lambda x: x)
    assert ids[:2] == [1, 3] and tokens.shape == (100, 33)
    assert tokens[:, 0].tolist() == list(range(1, 101))


def test_reversed_pairs_and_erasure():
    targets = torch.tensor([2, 1, 0, 3])
    prior = torch.tensor([[0.0, 1.0, 2.0, 0.0]]).expand(4, 4)
    assert lab.choice(prior, targets).tolist() == [1.0, 0.0, 0.5, 0.5]
    assert lab.choice(torch.eye(4)[targets], targets).sum().item() == 4


class Network:
    def __init__(self):
        self.down = torch.nn.Identity()
        self.gpt_neox = SimpleNamespace(
            layers=[SimpleNamespace(mlp=SimpleNamespace(dense_4h_to_h=self.down))]
        )

    def __call__(self, ids, **kwargs):
        return SimpleNamespace(logits=self.down(ids))


def test_forward_removes_even_broken_hooks():
    net = Network()
    x = torch.tensor([[1.0]])
    assert lab.forward(net, x, lambda i, z: 2 * z) == 2

    def broken(i, z):
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        lab.forward(net, x, broken)
    assert lab.forward(net, x) == 1


def test_fit_recomputes_permanent_indices_in_each_basis(monkeypatch):
    monkeypatch.setattr(lab, "WIDTH", 2)
    monkeypatch.setattr(lab, "K", 1)
    h = torch.tensor([[[2.0, -3.0], [2.0, 0.0]]])
    # Sum of squares picks coordinate 1 even though mean absolute value picks 0.
    q = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    fitted = lab.fit(Network(), h, [None, q])
    assert fitted[:, 0].tolist() == [[False, True], [True, False]]


def test_bootstrap_pairs_documents_and_names_before_resampling():
    rows = {}
    for i, cell in enumerate(lab.CELLS):
        for seed in lab.SEEDS if i >= 2 else [None]:
            label = cell if seed is None else f"{cell} {seed}"
            rows[label] = {
                "kl": np.arange(48) + [2, 8, 3, 5][i],
                "choice": np.tile(([1, 0] if i == 0 else [0, 1]), 32),
            }
    for seed in lab.SEEDS:
        rows[f"random {seed}"] = {"kl": np.arange(48) + seed}
    effect = lab.estimates({"records": rows})
    np.testing.assert_allclose(effect["interaction"], [4, 4, 4])
    np.testing.assert_allclose(effect["native dynamic - permanent (name pp)"], [0, 0, 0])
