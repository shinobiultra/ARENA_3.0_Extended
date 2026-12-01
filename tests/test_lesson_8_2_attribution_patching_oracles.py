"""8.2 Attribution Patching and EAP: the edge-level tests against the solutions, and deliberately wrong variants that fail.

No model is downloaded: the tests build a tiny hand-built transformer (2 layers, 2 heads, float64) and check every edge
against independent oracles.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest

PART = "chapter8_automated_circuits.exercises.part2_attribution_patching_eap"
TESTS = ["eap_scores", "patch_single_edges", "run_with_circuit", "faithfulness_curve", "eap_ig_scores", "joint_vs_individual"]


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


def variant(sol, name, old, new):
    """The solution's function with one piece of source replaced. It keeps the module's globals, which the tests swap."""
    source = textwrap.dedent(inspect.getsource(getattr(sol, name)))
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    original = getattr(sol, name)
    exec(compile(source.replace(old, new), name, "exec"), vars(sol))
    wrong = getattr(sol, name)
    setattr(sol, name, original)
    return wrong


def fails(test, wrong):
    try:
        test(wrong)
    except Exception:
        return True
    return False


@pytest.mark.parametrize("name", TESTS)
def test_passes_with_the_solution(sol, tests_mod, name):
    getattr(tests_mod, "test_" + name)(getattr(sol, name))


def test_graph_constants_are_restored(sol, tests_mod):
    before = (sol.N_LAYERS, sol.N_HEADS, sol.N_SENDERS, sol.N_RECEIVERS, sol.LOGITS_RECEIVER, sol.EDGE_MASK.clone())
    tests_mod.test_eap_scores(sol.eap_scores)
    after = (sol.N_LAYERS, sol.N_HEADS, sol.N_SENDERS, sol.N_RECEIVERS, sol.LOGITS_RECEIVER, sol.EDGE_MASK)
    assert before[:5] == after[:5] and bool((before[5] == after[5]).all())


EAP_WRONG = {
    "gradient at the corrupted run": ("receiver_gradients(model, chunk.clean_tokens, metric_fn)", "receiver_gradients(model, chunk.corrupt_tokens, metric_fn)"),
    "clean minus corrupt": ("sender_activations(model, chunk.corrupt_tokens) - sender_activations(model, chunk.clean_tokens)", "sender_activations(model, chunk.clean_tokens) - sender_activations(model, chunk.corrupt_tokens)"),
    "no 1/len(task) scaling": ("chunk.metric(logits, chunk.answers).sum() / len(task)", "chunk.metric(logits, chunk.answers).sum() / len(chunk)"),
    "non-edges not masked": ("return scores * EDGE_MASK.to(scores.device)", "return scores"),
}
EAP_IG_WRONG = {
    "right Riemann sum": ("alpha = k / n_steps", "alpha = (k + 1) / n_steps"),
    "sum instead of average": ("/ n_steps\n    return", "\n    return"),
    "path from corrupt to clean": ("embed = clean_embed + alpha * (corrupt_embed - clean_embed)", "embed = corrupt_embed + alpha * (clean_embed - corrupt_embed)"),
    "only the first gradient": ("alpha = k / n_steps", "alpha = 0.0"),
}


@pytest.mark.parametrize("label", EAP_WRONG)
def test_eap_scores_wrong_variants_fail(sol, tests_mod, label):
    old, new = EAP_WRONG[label]
    assert fails(tests_mod.test_eap_scores, variant(sol, "eap_scores", old, new)), label


@pytest.mark.parametrize("label", EAP_IG_WRONG)
def test_eap_ig_scores_wrong_variants_fail(sol, tests_mod, label):
    old, new = EAP_IG_WRONG[label]
    assert fails(tests_mod.test_eap_ig_scores, variant(sol, "eap_ig_scores", old, new)), label


def test_eap_ig_one_step_is_eap_but_eap_ig_is_not_eap(sol, tests_mod):
    """EAP itself is not an EAP-IG: a function that ignores n_steps (plain EAP) fails the two-step check."""
    assert fails(tests_mod.test_eap_ig_scores, lambda model, task, n_steps=5, batch_size=16: sol.eap_scores(model, task, batch_size))


def test_patch_single_edges_wrong_variants_fail(sol, tests_mod):
    cases = {
        "adds the change to every head": ("x[:, :, head] += delta[:, :, u]", "x += delta[:, :, u][:, :, None]"),
        "patches with the clean change reversed": ("x[:, :, head] += delta[:, :, u]", "x[:, :, head] -= delta[:, :, u]"),
        "runs the corrupted prompts": ("model.run_with_hooks(chunk.clean_tokens, fwd_hooks=[(hook_name, add_delta)])", "model.run_with_hooks(chunk.corrupt_tokens, fwd_hooks=[(hook_name, add_delta)])"),
        "forgets the clean baseline": ("return (patched_sums - clean_sum) / len(task)", "return patched_sums / len(task)"),
        "divides by the chunk": ("return (patched_sums - clean_sum) / len(task)", "return (patched_sums - clean_sum) / len(chunk)"),
    }
    for label, (old, new) in cases.items():
        assert fails(tests_mod.test_patch_single_edges, variant(sol, "patch_single_edges", old, new)), label


def test_run_with_circuit_wrong_variants_fail(sol, tests_mod):
    cases = {
        "circuit inverted": ("(EDGE_MASK.to(in_circuit.device) & ~in_circuit)", "(EDGE_MASK.to(in_circuit.device) & in_circuit)"),
        "MLP outputs never recorded": ("diff[:, :, u] = x - corrupt_out[:, :, u]", "pass"),
        "head outputs never recorded": ("diff[:, :, start : start + N_HEADS] = out - corrupt_out[:, :, start : start + N_HEADS]", "pass"),
        "differences against the clean outputs": ("diff[:, :, u] = x - corrupt_out[:, :, u]", "diff[:, :, u] = x"),
        "input never recorded": ("diff[:, :, 0] = x - corrupt_out[:, :, 0]", "pass"),
        "runs the corrupted prompts": ("logits = model.run_with_hooks(chunk.clean_tokens, fwd_hooks=hooks)", "logits = model.run_with_hooks(chunk.corrupt_tokens, fwd_hooks=hooks)"),
    }
    for label, (old, new) in cases.items():
        assert fails(tests_mod.test_run_with_circuit, variant(sol, "run_with_circuit", old, new)), label


def test_faithfulness_curve_wrong_variants_fail(sol, tests_mod):
    cases = {
        "not normalised": ("(run_with_circuit(model, task, top_k_circuit(scores, k), batch_size) - corrupt_value) / (clean_value - corrupt_value)", "run_with_circuit(model, task, top_k_circuit(scores, k), batch_size)"),
        "normalised the wrong way round": ("- corrupt_value) / (clean_value - corrupt_value)", "- clean_value) / (corrupt_value - clean_value)"),
        "only the clean gap": ("- corrupt_value) / (clean_value - corrupt_value)", "- corrupt_value) / clean_value"),
        "everything but the top k": ("top_k_circuit(scores, k)", "~top_k_circuit(scores, k)"),
        "the k smallest scores": ("top_k_circuit(scores, k)", "top_k_circuit(1 / (scores.abs() + 1e-3), k)"),
    }
    for label, (old, new) in cases.items():
        assert fails(tests_mod.test_faithfulness_curve, variant(sol, "faithfulness_curve", old, new)), label


def test_joint_vs_individual_wrong_variants_fail(sol, tests_mod):
    cases = {
        "joint is the sum of the individual effects": ("joint = run_with_circuit(model, task, circuit, batch_size) - mean_metric(model, task, task.clean_tokens)", "joint = individual.sum().item()"),
        "measured from the corrupted run": ("- mean_metric(model, task, task.clean_tokens)", "- mean_metric(model, task, task.corrupt_tokens)"),
        "edges never removed": ("circuit[u, v] = False", "circuit[u, v] = True"),
        "only the first edge removed": ("    for u, v in edges:\n        circuit[u, v] = False", "    for u, v in edges[:1]:\n        circuit[u, v] = False"),
    }
    for label, (old, new) in cases.items():
        assert fails(tests_mod.test_joint_vs_individual, variant(sol, "joint_vs_individual", old, new)), label
