"""5.4 Mamba-2 and SSD: tiny CPU oracles, wrong-answer rejection and direct operator fixtures."""
from __future__ import annotations

import importlib
import math

import pytest
import torch as t

MODULE = 'chapter5_modern_architectures.exercises.part4_mamba2_ssd'


@pytest.fixture(scope='module')
def lesson():return importlib.import_module(MODULE+'.solutions')
@pytest.fixture(scope='module')
def checks():return importlib.import_module(MODULE+'.tests')


@pytest.mark.parametrize('name,args',[
('test_segment_sums_exact',['segment_sums']),
('test_expand_grouped_parameters',['expand_grouped_parameters']),
('test_semiseparable_matrix_hand_oracle',['semiseparable_matrix']),
('test_recurrent_ssd_hand_oracle',['ssd_recurrent']),
('test_quadratic_ssd_parity_and_causality',['ssd_recurrent','ssd_quadratic']),
('test_chunked_ssd_parity_state_and_gradients',['ssd_recurrent','ssd_chunked']),
('test_mamba2_block_shape_and_causality',['Mamba2BlockFromScratch','Mamba2Config']),
('test_mamba2_step_cache_parity',['Mamba2BlockFromScratch','Mamba2Config']),
('test_delayed_recall_batch_semantics',['make_delayed_recall_batch']),
('test_recall_training_updates_parameters',['train_recall_model']),
('test_recall_orchestration',['run_delayed_recall_experiment']),
('test_scaling_storage_without_benchmark',['measure_ssd_scaling','ScalingResult']),
('test_exact_metrics_on_hand_oracle',['exact_parity_metrics']),
('test_released_mapping_on_synthetic_tensors',['native_to_released_state_dict']),
('test_released_gate_order',['ReleasedGatedRMSNorm']),
('test_released_mixer_on_tiny_zero_projection',['ReleasedMamba2MixerFromScratch','ReleasedMamba2Config']),
('test_released_mixer_literal_scalar_oracle',['ReleasedMamba2MixerFromScratch','ReleasedMamba2Config']),
('test_released_lm_on_tiny_configuration',['ReleasedMamba2LMFromScratch','ReleasedMamba2Config']),
('test_checkpoint_parity_assembly_without_weights',['verify_released_mamba2_parity','ReleasedCheckpointParity']),
('test_tiny_recall_carry_intervention',['TinyMamba2RecallModel']),
('test_recurrent_quadratic_chunked_gradient_parity',['exact_gradient_parity_metrics']),
('test_tiny_stacked_lm_full_vs_recurrent_cache',['TinyStackedMamba2LM']),
('test_parameter_matched_attention_and_mamba1_controls',['parameter_matched_control_counts','TinyCausalAttentionControl','TinyMamba1Control']),
])
def test_independent_cpu_fixtures(lesson,checks,name,args):
    getattr(checks,name)(*[getattr(lesson,arg) for arg in args])


def test_incorrect_independent_answers_are_rejected(lesson,checks):
    with pytest.raises(AssertionError):checks.test_recurrent_ssd_hand_oracle(lambda x,*args,**kwargs:(x,x[:,-1]))
    class WrongGate(t.nn.Module):
        def __init__(self,*args,**kwargs):super().__init__();self.weight=t.nn.Parameter(t.ones(2))
        def forward(self,x,gate):return x*self.weight
    with pytest.raises(AssertionError):checks.test_released_gate_order(WrongGate)
    with pytest.raises(AssertionError):checks.test_released_mapping_on_synthetic_tensors(lambda v:v)
    with pytest.raises(AssertionError):checks.test_scaling_storage_without_benchmark(lambda *args,**kw:lesson.ScalingResult([5,8,9],[7.]*3,[7.]*3,[7.]*3,[0.]*3,[0.]*3))
    with pytest.raises(AssertionError):checks.test_exact_metrics_on_hand_oracle(lambda **kwargs:{})


def test_decay_controls_match_direct_operator_fixtures(lesson):
    x = t.tensor([2., 3., 5.], dtype=t.float64).reshape(1, 3, 1, 1)
    bc = t.ones(1, 3, 1, 1, dtype=t.float64)
    for decay in (.25, .5, .9):
        a = t.full((1, 3, 1), math.log(decay), dtype=t.float64)
        expected = t.tensor([2., 2 * decay + 3., (2 * decay + 3) * decay + 5], dtype=t.float64)
        t.testing.assert_close(lesson.ssd_quadratic(x, a, bc, bc).flatten(), expected, atol=1e-12, rtol=0)
        for q in (1, 2, 4):
            y, state = lesson.ssd_chunked(x, a, bc, bc, q)
            t.testing.assert_close(y.flatten(), expected, atol=1e-12, rtol=0)
            assert abs(state.item() - expected[-1]) < 1e-12
        for carry in (0., .5, 1.):
            y, state = lesson.ssd_recurrent(x, a, bc, bc, carry_scale=carry)
            value = 0.
            expected_values = []
            for token in (2., 3., 5.):
                value = carry * decay * value + token
                expected_values.append(value)
            t.testing.assert_close(y.flatten(), t.tensor(expected_values, dtype=t.float64), atol=1e-12, rtol=0)
            assert abs(state.item() - value) < 1e-12


def test_length_generalization_and_released_matrix_oracles(lesson, checks):
    checks.test_length_generalization(lesson.length_generalization)
    checks.test_released_ssd_matrix(lesson.released_ssd_matrix, lesson.ReleasedMamba2Config, lesson.ReleasedMamba2LMFromScratch)


def test_length_generalization_rejects_wrong_answers(lesson, checks):
    def best_seed_as_mean(*args, **kwargs):
        result = lesson.length_generalization(*args, **kwargs)
        return {name: {**row, "mean": row["max"]} for name, row in result.items()}

    def one_shared_model(models, **kwargs):
        shared = {name: (lambda factory=factory, cache=[]: cache.append(cache[0] if cache else factory()) or cache[0]) for name, factory in models.items()}
        return lesson.length_generalization(shared, **kwargs)

    with pytest.raises(AssertionError):
        checks.test_length_generalization(best_seed_as_mean)
    with pytest.raises(AssertionError):
        checks.test_length_generalization(one_shared_model)


def test_released_matrix_rejects_wrong_variants(lesson, checks):
    def without_dt_columns(model, tokens, layer, head):
        X, dt, log_decay, B, C = lesson.released_scan_inputs(model, tokens, layer)
        return lesson.semiseparable_matrix(log_decay, B, C)[0, head]

    def always_layer_zero(model, tokens, layer, head):
        return lesson.released_ssd_matrix(model, tokens, 0, head)

    def always_head_zero(model, tokens, layer, head):
        return lesson.released_ssd_matrix(model, tokens, layer, 0)

    for wrong in (without_dt_columns, always_layer_zero, always_head_zero):
        with pytest.raises(AssertionError):
            checks.test_released_ssd_matrix(wrong, lesson.ReleasedMamba2Config, lesson.ReleasedMamba2LMFromScratch)


def test_released_scan_inputs_match_the_layers_own_scan(lesson):
    """The inputs we read off a layer reproduce what the real mixer's chunked scan computed."""
    config = lesson.ReleasedMamba2Config(
        vocab_size=11, d_model=6, n_layers=3, d_inner=8, n_heads=2, head_dim=4,
        d_state=3, n_groups=1, d_conv=3, chunk_size=4,
    )
    t.manual_seed(5)
    model = lesson.ReleasedMamba2LMFromScratch(config)
    with t.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.5)
        for block in model.backbone.layers:
            block.mixer.dt_bias.normal_(-1.0, 0.3)
            block.mixer.A_log.normal_(-0.5, 0.3)
    tokens = t.tensor([[2, 5, 1, 1, 8, 3, 0]])
    captured = []
    original = lesson.ssd_chunked

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        captured.append(out[0].detach().clone())
        return out

    lesson.ssd_chunked = spy
    try:
        with t.no_grad():
            model(tokens)
    finally:
        lesson.ssd_chunked = original
    assert len(captured) == 3
    for layer in range(3):
        X, dt, log_decay, B, C = lesson.released_scan_inputs(model, tokens, layer)
        expected, _ = lesson.ssd_recurrent(X * dt[..., None], log_decay, B, C)
        t.testing.assert_close(expected, captured[layer], rtol=1e-4, atol=1e-5)


def test_official_parity_runs_without_the_cuda_extra(lesson, checks, monkeypatch):
    """Setup calls `mamba-ssm` an optional CUDA extra, so Part 1's Listing 1 parity check must also run without it."""
    import sys

    for name in [m for m in sys.modules if m == "mamba_ssm" or m.startswith("mamba_ssm.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "mamba_ssm", None)  # makes `import mamba_ssm...` raise ImportError
    checks.test_official_listing_one_parity(lesson.official_ssd_reference_parity)


def test_listing_one_copy_matches_the_installed_repository():
    """The copy of Listing 1 in utils.py is the official code: same outputs and final state as the installed package."""
    official = pytest.importorskip("mamba_ssm.modules.ssd_minimal")
    utils = importlib.import_module(MODULE + '.utils')
    generator = t.Generator().manual_seed(0)
    X = t.randn(2, 12, 3, 4, generator=generator, dtype=t.float64)
    A = -t.rand(2, 12, 3, generator=generator, dtype=t.float64)
    B, C = (t.randn(2, 12, 3, 5, generator=generator, dtype=t.float64) for _ in range(2))
    for ours, theirs in zip(utils.ssd_minimal_discrete(X, A, B, C, 4), official.ssd_minimal_discrete(X, A, B, C, 4)):
        t.testing.assert_close(ours, theirs, rtol=0, atol=0)
