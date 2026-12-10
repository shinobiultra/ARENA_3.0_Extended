"""8.8's compiled-model exercises: the solutions pass their tests, and deliberately wrong variants fail."""

import importlib
import sys
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter8_automated_circuits" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("part8_circuit_benchmarks.tests")
solutions = importlib.import_module("part8_circuit_benchmarks.solutions")


def test_benchmark_solution_passes():
    tests.test_benchmark(solutions.benchmark, solutions.run_benchmark)


def test_roc_auc_solution_passes():
    tests.test_roc_auc(solutions.roc_auc)


def test_edge_methods_analytic_oracle_passes():
    tests._test_analytic_edge_methods(solutions.patching_scores, solutions.eap_scores, solutions.eap_ig_scores)


def benchmark_ignores_seed(sigma, seeds=3, metric_kind="logprob", acdc_thresholds=()):
    """Wrong: every draw reuses seed 0, so the 'range' over draws is a single draw repeated."""
    runs = [solutions.run_benchmark(sigma, 0, metric_kind, acdc_thresholds) for _ in range(seeds)]
    return _summarise(runs)


def benchmark_first_draw_only(sigma, seeds=3, metric_kind="logprob", acdc_thresholds=()):
    """Wrong: the mean is taken from draw 0 instead of over all draws."""
    result = solutions.benchmark(sigma, seeds, metric_kind, acdc_thresholds)
    result["auc"] = dict(result["runs"][0]["auc"])
    return result


def benchmark_range_swapped(sigma, seeds=3, metric_kind="logprob", acdc_thresholds=()):
    """Wrong: the range is reported as (highest, lowest)."""
    result = solutions.benchmark(sigma, seeds, metric_kind, acdc_thresholds)
    result["auc_range"] = {name: (high, low) for name, (low, high) in result["auc_range"].items()}
    return result


def _summarise(runs):
    names = runs[0]["auc"].keys()
    values = {name: [run["auc"][name] for run in runs] for name in names}
    return {
        **runs[0],
        "runs": runs,
        "auc": {name: sum(v) / len(v) for name, v in values.items()},
        "auc_range": {name: (min(v), max(v)) for name, v in values.items()},
    }


@pytest.mark.parametrize("wrong", [benchmark_ignores_seed, benchmark_first_draw_only, benchmark_range_swapped])
def test_benchmark_wrong_variants_fail(wrong):
    with pytest.raises(AssertionError):
        tests.test_benchmark(wrong, solutions.run_benchmark)


def roc_auc_ties_count_zero(scores, ground_truth, edge_mask):
    """Wrong: ties between a positive and a negative count for nothing."""
    values = scores[edge_mask].abs().float()
    labels = ground_truth[edge_mask]
    return (values[labels][:, None] > values[~labels][None, :]).float().mean().item()


def roc_auc_signed(scores, ground_truth, edge_mask):
    """Wrong: ranks by signed score instead of absolute value."""
    values = scores[edge_mask].float()
    labels = ground_truth[edge_mask]
    pos, neg = values[labels], values[~labels]
    return ((pos[:, None] > neg[None, :]).float() + 0.5 * (pos[:, None] == neg[None, :]).float()).mean().item()


@pytest.mark.parametrize("wrong", [roc_auc_ties_count_zero, roc_auc_signed])
def test_roc_auc_wrong_variants_fail(wrong):
    with pytest.raises(AssertionError):
        tests.test_roc_auc(wrong)


def eap_without_mask(graph, tokens, corrupt_out, metric):
    keep = graph.edge_mask.float().to(tokens.device).requires_grad_(True)
    metric(graph.run(tokens, corrupt_out, keep)).backward()
    return keep.grad.cpu()


def eap_ig_endpoint_only(graph, tokens, corrupt_out, metric, steps=10):
    """Wrong: the 'integrated' gradient is just the endpoint gradient."""
    return solutions.eap_scores(graph, tokens, corrupt_out, metric)


def patching_sign_flipped(graph, tokens, corrupt_out, metric):
    return -solutions.patching_scores(graph, tokens, corrupt_out, metric)


@pytest.mark.parametrize(
    "wrong_name,wrong",
    [("eap_ig_endpoint_only", eap_ig_endpoint_only), ("patching_sign_flipped", patching_sign_flipped)],
)
def test_edge_method_wrong_variants_fail(wrong_name, wrong):
    methods = {"patching": solutions.patching_scores, "eap": solutions.eap_scores, "ig": solutions.eap_ig_scores}
    key = {"eap_ig_endpoint_only": "ig", "patching_sign_flipped": "patching"}[wrong_name]
    methods[key] = wrong
    with pytest.raises(AssertionError):
        tests._test_analytic_edge_methods(methods["patching"], methods["eap"], methods["ig"])


def _logit_tables(metric_kind, sigmas):
    benches = {sigma: solutions.benchmark(sigma, metric_kind=metric_kind) for sigma in sigmas}
    names = benches[sigmas[0]]["auc"].keys()
    return benches, {name: [benches[s]["auc"][name] for s in sigmas] for name in names}


def test_logit_benches_solution_passes_and_wrong_metric_fails():
    sigmas = [0.0, 0.03]
    benches, aucs = _logit_tables("logprob", sigmas)
    logit_benches, logit_aucs = _logit_tables("logit", sigmas)
    tests.test_logit_benches(logit_benches, logit_aucs, sigmas, solutions.benchmark, aucs)
    with pytest.raises(AssertionError):  # wrong: reused the log-probability results
        tests.test_logit_benches(benches, aucs, sigmas, solutions.benchmark, aucs)
    with pytest.raises(AssertionError):  # wrong: AUC table not read off the benchmarks
        tests.test_logit_benches(logit_benches, {n: [0.5] * len(sigmas) for n in logit_aucs}, sigmas, solutions.benchmark, aucs)


def _mlp_model():
    return solutions.make_empty_mlp_model().cpu()


def test_numerical_mlp_solution_passes():
    tests.test_numerical_mlp(solutions.compile_numerical_mlp, _mlp_model, solutions.SUBSPACES)


def mlp_inverse_table(model, layer, in_space, out_space, table, amplitude=1.0):
    """Wrong: writes the inverse permutation."""
    solutions.compile_numerical_mlp(model, layer, in_space, out_space, table.argsort(), amplitude)


def mlp_ignores_amplitude(model, layer, in_space, out_space, table, amplitude=1.0):
    solutions.compile_numerical_mlp(model, layer, in_space, out_space, table, 1.0)


def mlp_reads_everything(model, layer, in_space, out_space, table, amplitude=1.0):
    """Wrong: neuron v also reads the same index of the `tok` block, so other blocks leak in."""
    solutions.compile_numerical_mlp(model, layer, in_space, out_space, table, amplitude)
    with t.no_grad():
        model.blocks[layer].mlp.W_in[solutions.SUBSPACES["tok"], : len(table)] = t.eye(len(table))


@pytest.mark.parametrize("wrong", [mlp_inverse_table, mlp_ignores_amplitude, mlp_reads_everything])
def test_numerical_mlp_wrong_variants_fail(wrong):
    with pytest.raises(AssertionError):
        tests.test_numerical_mlp(wrong, _mlp_model, solutions.SUBSPACES)


def test_compile_program_solution_passes():
    tests.test_compile_program(
        solutions.compile_program, lambda: solutions.make_empty_model().cpu(), solutions.INDUCTION_PROGRAM,
        lambda: solutions.compile_induction().cpu(),
    )


def program_without_unembed_scale(model, program):
    solutions.compile_program(model, program)
    with t.no_grad():
        model.unembed.W_U[solutions.SUBSPACES["out"], :] = t.eye(solutions.VOCAB)


def program_skips_last_op(model, program):
    solutions.compile_program(model, program[:-1])


@pytest.mark.parametrize("wrong", [program_without_unembed_scale, program_skips_last_op])
def test_compile_program_wrong_variants_fail(wrong):
    with pytest.raises(AssertionError):
        tests.test_compile_program(
            wrong, lambda: solutions.make_empty_model().cpu(), solutions.INDUCTION_PROGRAM,
            lambda: solutions.compile_induction().cpu(),
        )


def test_lookup_program_is_exact_at_zero_noise():
    model = solutions.make_empty_mlp_model()
    solutions.compile_program(model, solutions.LOOKUP_PROGRAM)
    with t.no_grad():
        pred = model(solutions.clean).argmax(-1)[:, 1:]
    target = solutions.LOOKUP_TABLE.to(solutions.device)[solutions.clean[:, :-1]]
    assert (pred == target).all()


def test_induction_program_compiles_to_perfect_accuracy_at_zero_noise():
    model = solutions.make_empty_model()
    solutions.compile_program(model, solutions.INDUCTION_PROGRAM)
    with t.no_grad():
        pred = model(solutions.clean)[:, solutions.POS].argmax(-1)
    assert (pred == solutions.clean[:, solutions.POS.start + 1 : solutions.POS.stop + 1]).all()
