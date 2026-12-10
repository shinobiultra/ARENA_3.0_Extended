"""7.5's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import sys
from pathlib import Path

import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter7_activation_to_language" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter7_activation_to_language.exercises.part5_predictive_concept_decoders.tests")
solutions = importlib.import_module("chapter7_activation_to_language.exercises.part5_predictive_concept_decoders.solutions")
S = solutions


def _topk_without_relu(pre, k):
    """Wrong: keeps the top k values even when they are negative."""
    values, indices = pre.topk(k, dim=-1)
    return t.zeros_like(pre).scatter(-1, indices, values)


def _alignment_unnormalised_encoder(W_enc, true_dirs):
    """Wrong: normalises the true directions but not the encoder columns."""
    return F.normalize(true_dirs, dim=-1) @ W_enc


def _auroc_ordinal_ranks(scores, labels):
    """Wrong: ties broken by position instead of averaged."""
    scores, labels = scores.detach().float().cpu(), labels.detach().cpu().bool()
    ranks = t.empty_like(scores)
    ranks[scores.argsort()] = t.arange(1, len(scores) + 1, dtype=t.float)
    n_pos, n_neg = labels.sum().item(), (~labels).sum().item()
    return (ranks[labels].sum().item() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def _readout_plain_accuracy(X_train, y_train, X_test, y_test, l2=1.0):
    """Wrong: plain accuracy, so imbalanced labels score the majority rate."""
    X_train, X_test = X_train.float(), X_test.float()
    mean, std = X_train.mean(0), X_train.std(0) + 1e-6
    X_train, X_test = (X_train - mean) / std, (X_test - mean) / std
    y = 2 * y_train.float() - 1
    w = t.linalg.solve(X_train.T @ X_train + l2 * t.eye(X_train.shape[1]), X_train.T @ (y - y.mean()))
    pred = (X_test @ w + y.mean()) > 0
    return (pred == y_test.bool()).float().mean().item()


def _group_aurocs_transposed(z, groups):
    """Wrong: returns (n_groups, n_latents)."""
    return t.tensor([[S.auroc(z[:, j], labels) for j in range(z.shape[1])] for labels in groups.values()])


def _concept_vector_vs_overall_mean(acts, z, j):
    """Wrong: active mean minus the overall mean, not minus the inactive mean."""
    return acts[z[:, j] > 0].mean(0) - acts.mean(0)


def _faithfulness_including_other_bucket(clean_actual, edited_actual, clean_pred, edited_pred, min_prob=0.02):
    """Wrong: correlates over every slot, including the final 'other tokens' bucket."""
    out = S.faithfulness_summary(clean_actual, edited_actual, clean_pred, edited_pred, min_prob)
    mask = clean_actual.exp() > min_prob
    d_pred, d_actual = (edited_pred - clean_pred)[mask], (edited_actual - clean_actual)[mask]
    out["r"] = t.corrcoef(t.stack([d_pred, d_actual]))[0, 1].item()
    return out


def _faithfulness_reversed_kl(clean_actual, edited_actual, clean_pred, edited_pred, min_prob=0.02):
    """Wrong: KL(edited || clean) instead of KL(clean || edited)."""
    out = S.faithfulness_summary(clean_actual, edited_actual, clean_pred, edited_pred, min_prob)
    out["actual KL"] = (edited_actual.exp() * (edited_actual - clean_actual)).sum(-1).mean().item()
    out["predicted KL"] = (edited_pred.exp() * (edited_pred - clean_pred)).sum(-1).mean().item()
    return out


CASES = [
    ("test_topk_relu", ("topk_relu",), {"topk_relu": _topk_without_relu}, "no-relu"),
    ("test_latent_alignment", ("latent_alignment",), {"latent_alignment": _alignment_unnormalised_encoder}, "unnormalised"),
    ("test_auroc", ("auroc",), {"auroc": _auroc_ordinal_ranks}, "ordinal-ties"),
    ("test_readout_accuracy", ("readout_accuracy",), {"readout_accuracy": _readout_plain_accuracy}, "plain-accuracy"),
    ("test_latent_group_aurocs", ("latent_group_aurocs", "auroc"),
     {"latent_group_aurocs": _group_aurocs_transposed}, "transposed"),
    ("test_concept_vector", ("concept_vector",), {"concept_vector": _concept_vector_vs_overall_mean}, "overall-mean"),
    ("test_faithfulness_summary", ("faithfulness_summary",),
     {"faithfulness_summary": _faithfulness_including_other_bucket}, "other-bucket"),
    ("test_faithfulness_summary", ("faithfulness_summary",),
     {"faithfulness_summary": _faithfulness_reversed_kl}, "reversed-kl"),
]


def _arguments(names, replaced):
    return [replaced.get(name, getattr(solutions, name)) for name in names]


@pytest.mark.parametrize("test_name,names", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, names):
    getattr(tests, test_name)(*_arguments(names, {}))


@pytest.mark.parametrize("test_name,names,replaced,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(test_name, names, replaced, label):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError)):
        getattr(tests, test_name)(*_arguments(names, replaced))
