"""5.3 Mamba from scratch: the lesson's tests against its solutions, and against a deliberately wrong version of every method.

Every wrong version below is a plausible mistake. Each must fail the test that sits under the exercise it belongs to.
CPU only; nothing here loads the 130M checkpoint."""
from __future__ import annotations

import dataclasses
import importlib

import pytest
import torch as t
import torch.nn as nn
import torch.nn.functional as F

MODULE = 'chapter5_modern_architectures.exercises.part3_mamba_from_scratch'


@pytest.fixture(scope='module')
def lesson():
    return importlib.import_module(MODULE + '.solutions')


@pytest.fixture(scope='module')
def checks():
    return importlib.import_module(MODULE + '.tests')


@pytest.fixture(scope='module')
def lesson_utils():
    return importlib.import_module(MODULE + '.utils')


RIGHT = [
    ('test_continuous_discretization_exact', ['stable_continuous_A', 'discretize_scalar_ssm_exact']),
    ('test_sequential_affine_scan_manual', ['sequential_affine_scan']),
    ('test_compose_affine_updates', ['compose_affine_updates']),
    ('test_parallel_affine_scan_parity', ['sequential_affine_scan', 'parallel_affine_scan']),
    ('test_parallel_scan_gradients', ['parallel_affine_scan']),
    ('test_causal_depthwise_conv_manual_and_no_future', ['causal_depthwise_conv1d']),
    ('test_project_selective_parameters_is_input_dependent', ['project_selective_parameters']),
    ('test_selective_discretization_shapes_and_stability', ['discretize_selective_scan']),
    ('test_selective_scan_single_step_manual', ['selective_scan_recurrent']),
    ('test_recurrent_parallel_selective_scan_parity', ['selective_scan_recurrent', 'selective_scan_parallel']),
    ('test_mamba_block_has_norm_residual_and_gate', ['MambaBlockFromScratch']),
    ('test_mamba_block_recurrent_step_parity', ['MambaBlockFromScratch']),
    ('test_tiny_stacked_mamba_lm_and_cache', ['MambaForCausalLMFromScratch']),
    ('test_state_intervention_is_causal', ['intervene_on_state']),
    ('test_selective_parameters_literal', ['project_selective_parameters', 'discretize_selective_scan', '_expand_bc']),
    ('test_rms_norm_literal', ['MambaRMSNorm']),
    ('test_mixer_literal_oracle', ['MambaMixerFromScratch', 'MambaConfig']),
    ('test_mixer_cache_storage', ['MambaMixerFromScratch', 'MambaConfig']),
    ('test_weight_mapping_without_checkpoint', ['hf_to_local_key', 'load_hf_mamba_weights']),
    ('test_parity_assembly_without_checkpoint', ['pinned_mamba_cpu_parity']),
    ('test_event_controls_literal', ['build_event_coefficients', 'selective_readout', 'intervene_on_state', 'causal_attention_memory', 'finite_causal_conv_memory']),
    ('test_delay_benchmark_literal', ['run_memory_delay_benchmark']),
    ('test_delta_per_token', ['delta_per_token']),
    ('test_associative_recall_accuracy', ['associative_recall_accuracy']),
    ('test_ablate_ssm_state', ['ablate_ssm_state']),
]


@pytest.mark.parametrize('name,args', RIGHT, ids=[name for name, _ in RIGHT])
def test_the_solution_passes_its_lesson_test(lesson, checks, name, args):
    getattr(checks, name)(*[getattr(lesson, arg) for arg in args])


def test_effective_step_is_the_recurrent_step(lesson):
    assert lesson.MambaMixerFromScratch.step is lesson.mamba_recurrent_step


# --- wrong versions ------------------------------------------------------------------------------------------------


def _bad_block(lesson, forward):
    class Block(lesson.MambaBlockFromScratch):
        pass

    Block.forward = forward
    return Block


def _stale_window_block(lesson):
    class Mixer(lesson.MambaMixerFromScratch):
        def step(self, hidden_states, inference_state):
            x, gate = self.in_proj(hidden_states).chunk(2, dim=-1)
            conv_state = inference_state.conv_state  # forgets to push the new token into the window
            x_conv = F.silu((conv_state * self.conv1d.weight[:, 0][None]).sum(dim=-1) + self.conv1d.bias).unsqueeze(1)
            delta, B, C = lesson.project_selective_parameters(x_conv, self.x_proj, self.dt_proj, self.config.d_state)
            y, ssm_state = lesson.selective_scan_recurrent(x_conv, delta, self.A_log, B, C, self.D, gate, inference_state.ssm_state, return_last_state=True)
            return self.out_proj(y), lesson.MambaInferenceState(conv_state, ssm_state)

    class Block(lesson.MambaBlockFromScratch):
        def __init__(self, config):
            super().__init__(config)
            self.mixer = Mixer(config)

    return Block


def _untied_lm(lesson):
    class Model(lesson.MambaForCausalLMFromScratch):
        def __init__(self, config):
            super().__init__(config)
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    return Model


class _LayerNormInstead(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(t.ones(d_model))
        self.eps = eps

    def forward(self, x):
        return self.weight * F.layer_norm(x, x.shape[-1:], eps=self.eps)


def _stepper(lesson, edit):
    """A state-ablation function whose edit of the cache is `edit(states, position, layers)`; used to build wrong versions."""

    def ablate(model, tokens, layers, positions):
        states = None
        with t.no_grad():
            for position in range(tokens.shape[1]):
                if states is not None and position in positions:
                    states = edit(states, layers)
                out = model(tokens[:, position : position + 1], states=states, use_cache=True)
                states = out.states
        return out.logits[:, -1]

    return ablate


def _delta_by_hook(post, shift=0):
    def delta_per_token(model, tokens, layers):
        seen = {}
        hooks = [
            model.backbone.layers[(layer + shift) % len(model.backbone.layers)].mixer.dt_proj.register_forward_hook(
                lambda m, a, o, layer=layer: seen.__setitem__(layer, o)
            )
            for layer in layers
        ]
        try:
            model(tokens)
        finally:
            for hook in hooks:
                hook.remove()
        return t.stack([post(seen[layer]) for layer in layers])

    return delta_per_token


def _delta_hooks_left_behind(model, tokens, layers):
    seen = {}
    for layer in layers:
        model.backbone.layers[layer].mixer.dt_proj.register_forward_hook(lambda m, a, o, layer=layer: seen.__setitem__(layer, o))
    model(tokens)
    return t.stack([F.softplus(seen[layer]).mean(-1) for layer in layers])


def _wrong_versions(lesson):
    S = lesson
    good_report = {
        'mapped_tensor_count': 243, 'missing_keys': [], 'unexpected_keys': [], 'hidden_state_count': 25, 'hidden_max_abs_diff': 1e-4,
        'hidden_max_mean_abs_diff': 1e-5, 'logits_max_abs_diff': 1e-4, 'logits_mean_abs_diff': 1e-5, 'logits_top1_agreement': 1.0,
        'cache_max_abs_diff': 1e-4, 'greedy_tokens_match': True,
    }

    def leaky_conv(x, weight, bias=None):
        return F.conv1d(x.transpose(1, 2), weight, bias, padding=weight.shape[-1] // 2, groups=x.shape[-1]).transpose(1, 2)[:, : x.shape[1]]

    def true_convolution(x, weight, bias=None):
        return S.causal_depthwise_conv1d(x, weight.flip(-1), bias)

    def zero_nothing(states, layers):
        return states

    def zero_conv_too(states, layers):
        return tuple(dataclasses.replace(s, ssm_state=t.zeros_like(s.ssm_state), conv_state=t.zeros_like(s.conv_state)) for s in states)

    def zero_every_layer(states, layers):
        return tuple(dataclasses.replace(s, ssm_state=t.zeros_like(s.ssm_state)) for s in states)

    def zero_the_other_layers(states, layers):
        return tuple(s if i in layers else dataclasses.replace(s, ssm_state=t.zeros_like(s.ssm_state)) for i, s in enumerate(states))

    def parallel_without_gate(u, delta, A_log, B, C, D=None, z=None, initial_state=None, *, return_last_state=False):
        return S.selective_scan_parallel(u, delta, A_log, B, C, D, None, initial_state, return_last_state=return_last_state)

    def recurrent_without_skip(u, delta, A_log, B, C, D=None, z=None, initial_state=None, *, return_last_state=False):
        return S.selective_scan_recurrent(u, delta, A_log, B, C, None, z, initial_state, return_last_state=return_last_state)

    def recurrent_without_gate(u, delta, A_log, B, C, D=None, z=None, initial_state=None, *, return_last_state=False):
        return S.selective_scan_recurrent(u, delta, A_log, B, C, D, None, initial_state, return_last_state=return_last_state)

    def positive_decay(u, delta, A_log, B):
        a, b = S.discretize_selective_scan(u, delta, A_log, B)
        return a.reciprocal(), b

    def input_without_delta(u, delta, A_log, B):
        a, _ = S.discretize_selective_scan(u, delta, A_log, B)
        return a, S._expand_bc(B.float(), u.shape[-1]) * u.float().unsqueeze(-1)

    def softplus_before_dt_proj(x, x_proj, dt_proj, d_state):
        dt_raw, B, C = t.split(x_proj(x), [dt_proj.in_features, d_state, d_state], dim=-1)
        return dt_proj(F.softplus(dt_raw)), B, C

    def constant_delta(x, x_proj, dt_proj, d_state):
        delta, B, C = S.project_selective_parameters(x, x_proj, dt_proj, d_state)
        return t.full_like(delta, 0.3), B, C

    def same_b_for_c(x, x_proj, dt_proj, d_state):
        delta, B, C = S.project_selective_parameters(x, x_proj, dt_proj, d_state)
        return delta, B, B

    def uniform_attention(event_ids, values, read_position, logit_gap=30.0):
        return values[:, : read_position + 1].mean(dim=-1)

    def wider_conv(event_ids, values, kernel_size):
        return S.finite_causal_conv_memory(event_ids, values, kernel_size + 1)

    def full_vocab_rank(last_logits, answers, candidates):
        rank = (last_logits > last_logits.gather(1, answers[:, None])).sum(dim=1)
        return (rank == 0).float().mean().item(), rank.float().mean().item()

    def counts_ties_as_misses(last_logits, answers, candidates):
        rank = (last_logits[:, candidates] >= last_logits.gather(1, answers[:, None])).sum(dim=1)
        return (rank == 0).float().mean().item(), rank.float().mean().item()

    def rank_from_one(last_logits, answers, candidates):
        rank = (last_logits[:, candidates] > last_logits.gather(1, answers[:, None])).sum(dim=1) + 1
        return (rank == 1).float().mean().item(), rank.float().mean().item()

    def intervene_nothing(a, b, position, replacement=0.0, initial_state=None):
        return S.sequential_affine_scan(a, b, initial_state)

    def intervene_before(a, b, position, replacement=0.0, initial_state=None):
        return S.intervene_on_state(a, b, max(position - 1, 0), replacement, initial_state)

    def compose_wrong_order(al, bl, ar, br):
        return ar * al, al * br + bl

    def euler(A, B, delta):
        return t.exp(delta * A), delta * B

    bad = {
        'positive A': ('test_continuous_discretization_exact', lambda: (lambda A_log: t.exp(A_log.float()), S.discretize_scalar_ssm_exact)),
        'Euler step': ('test_continuous_discretization_exact', lambda: (S.stable_continuous_A, euler)),
        'scan returns the inputs': ('test_sequential_affine_scan_manual', lambda: (lambda a, b, initial_state=None: b,)),
        'scan ignores the initial state': ('test_sequential_affine_scan_manual', lambda: (lambda a, b, initial_state=None: S.sequential_affine_scan(a, b),)),
        'composition in the wrong order': ('test_compose_affine_updates', lambda: (compose_wrong_order,)),
        'parallel scan is a cumulative sum': ('test_parallel_affine_scan_parity', lambda: (S.sequential_affine_scan, lambda a, b, initial_state=None: b.cumsum(1))),
        'parallel scan ignores the initial state': ('test_parallel_affine_scan_parity', lambda: (S.sequential_affine_scan, lambda a, b, initial_state=None: S.parallel_affine_scan(a, b))),
        'parallel scan without gradients': ('test_parallel_scan_gradients', lambda: (lambda a, b, initial_state=None: S.parallel_affine_scan(a, b).detach().requires_grad_(),)),
        'convolution sees the future': ('test_causal_depthwise_conv_manual_and_no_future', lambda: (leaky_conv,)),
        'true convolution instead of correlation': ('test_causal_depthwise_conv_manual_and_no_future', lambda: (true_convolution,)),
        'delta does not depend on the token': ('test_project_selective_parameters_is_input_dependent', lambda: (constant_delta,)),
        'softplus before dt_proj': ('test_selective_parameters_literal', lambda: (softplus_before_dt_proj, S.discretize_selective_scan, S._expand_bc)),
        'C copied from B': ('test_selective_parameters_literal', lambda: (same_b_for_c, S.discretize_selective_scan, S._expand_bc)),
        'decay above one': ('test_selective_discretization_shapes_and_stability', lambda: (positive_decay,)),
        'input without delta': ('test_selective_parameters_literal', lambda: (S.project_selective_parameters, input_without_delta, S._expand_bc)),
        'recurrent scan without the skip': ('test_selective_scan_single_step_manual', lambda: (recurrent_without_skip,)),
        'recurrent scan without the gate': ('test_selective_scan_single_step_manual', lambda: (recurrent_without_gate,)),
        'parallel scan without the gate': ('test_recurrent_parallel_selective_scan_parity', lambda: (S.selective_scan_recurrent, parallel_without_gate)),
        'LayerNorm instead of RMSNorm': ('test_rms_norm_literal', lambda: (_LayerNormInstead,)),
        'block without the residual': ('test_mamba_block_has_norm_residual_and_gate', lambda: (_bad_block(S, lambda self, h, *, inference_state=None, use_cache=False: self.mixer(self.norm(h), inference_state=inference_state, use_cache=use_cache)),)),
        'step with a stale convolution window': ('test_mamba_block_recurrent_step_parity', lambda: (_stale_window_block(S),)),
        'untied LM head': ('test_tiny_stacked_mamba_lm_and_cache', lambda: (_untied_lm(S),)),
        'key mapper renames everything': ('test_weight_mapping_without_checkpoint', lambda: (lambda key: 'wrong', S.load_hf_mamba_weights)),
        'parity report with a failed greedy match': ('test_pinned_mamba_130m_weight_and_output_parity', lambda: (lambda: {**good_report, 'greedy_tokens_match': False},)),
        'parity report with a drifting cache': ('test_pinned_mamba_130m_weight_and_output_parity', lambda: (lambda: {**good_report, 'cache_max_abs_diff': 0.5},)),
        'coefficients that never erase': ('test_event_controls_literal', lambda: (lambda events, values: (t.ones(1, 5, 1, dtype=t.float64),) * 3, S.selective_readout, S.intervene_on_state, S.causal_attention_memory, S.finite_causal_conv_memory)),
        'intervention that changes nothing': ('test_state_intervention_is_causal', lambda: (intervene_nothing,)),
        'intervention before the position': ('test_event_controls_literal', lambda: (S.build_event_coefficients, S.selective_readout, intervene_before, S.causal_attention_memory, S.finite_causal_conv_memory)),
        'attention that averages': ('test_event_controls_literal', lambda: (S.build_event_coefficients, S.selective_readout, S.intervene_on_state, uniform_attention, S.finite_causal_conv_memory)),
        'convolution that is one tap too wide': ('test_event_controls_literal', lambda: (S.build_event_coefficients, S.selective_readout, S.intervene_on_state, S.causal_attention_memory, wider_conv)),
        'delta without the softplus': ('test_delta_per_token', lambda: (_delta_by_hook(lambda o: o.mean(-1)),)),
        'delta as the largest channel': ('test_delta_per_token', lambda: (_delta_by_hook(lambda o: F.softplus(o).amax(-1)),)),
        'delta of the wrong layer': ('test_delta_per_token', lambda: (_delta_by_hook(lambda o: F.softplus(o).mean(-1), shift=1),)),
        'layers returned in sorted order': ('test_delta_per_token', lambda: (lambda model, tokens, layers: _delta_by_hook(lambda o: F.softplus(o).mean(-1))(model, tokens, sorted(layers)),)),
        'delta hooks left behind': ('test_delta_per_token', lambda: (_delta_hooks_left_behind,)),
        'recall ranked over the whole vocabulary': ('test_associative_recall_accuracy', lambda: (full_vocab_rank,)),
        'recall that counts a tie as a miss': ('test_associative_recall_accuracy', lambda: (counts_ties_as_misses,)),
        'recall ranks counted from one': ('test_associative_recall_accuracy', lambda: (rank_from_one,)),
        'ablation that erases nothing': ('test_ablate_ssm_state', lambda: (_stepper(S, zero_nothing),)),
        'ablation that also erases the convolution cache': ('test_ablate_ssm_state', lambda: (_stepper(S, zero_conv_too),)),
        'ablation that ignores which layers': ('test_ablate_ssm_state', lambda: (_stepper(S, zero_every_layer),)),
    }
    return bad


def test_every_wrong_version_is_rejected(lesson, checks):
    survivors = []
    for name, (test_name, args) in _wrong_versions(lesson).items():
        passed = True
        try:
            getattr(checks, test_name)(*args())
        except AssertionError:
            passed = False
        except Exception as error:  # a crash is not a rejection by the test's own assertions
            pytest.fail(f'{name}: the wrong version crashed instead of failing an assertion: {error!r}')
        if passed:
            survivors.append(name)
    assert not survivors, f'These wrong versions passed their lesson test: {survivors}'


def test_wrong_ablation_that_ignores_the_layer_list_is_really_different(lesson):
    """Guards the wrong version above: erasing every layer must differ from erasing one, or the test would be vacuous."""
    model = lesson.MambaForCausalLMFromScratch(
        lesson.MambaConfig(vocab_size=11, d_model=8, d_inner=12, d_state=3, d_conv=1, dt_rank=2, num_layers=2)
    ).eval()
    tokens = t.tensor([[1, 4, 2, 7, 3, 5]])
    one = lesson.ablate_ssm_state(model, tokens, (0,), (3,))
    both = lesson.ablate_ssm_state(model, tokens, (0, 1), (3,))
    assert not t.allclose(one, both, atol=1e-4)


# --- plumbing -----------------------------------------------------------------------------------------------------


class _FakeTokenizer:
    """Ids 0-99 are ' word' tokens, 200-209 are ' 0' to ' 9', 300 is ',' and 301 is ':' ."""

    def __len__(self):
        return 400

    def decode(self, ids):
        i = ids[0]
        if i < 100:
            return ' ' + 'abcdefgh'[i % 8] * 3 + 'xyzw'[i % 4] + 'k' * (i % 3)
        if 200 <= i < 210:
            return f' {i - 200}'
        return {300: ',', 301: ':'}.get(i, f'<{i}>')

    def encode(self, text):
        return {' 0': [200], ' 1': [201], ' 2': [202], ' 3': [203], ' 4': [204], ' 5': [205], ' 6': [206], ' 7': [207], ' 8': [208], ' 9': [209], ',': [300]}[text]


def test_recall_prompts_have_the_layout_the_lesson_describes(lesson_utils):
    tokenizer = _FakeTokenizer()
    prompts, answers = lesson_utils.make_recall_prompts(tokenizer, 40, n_before=4, n_after=6, seed=3)
    n_pairs = 4 + 1 + 6
    assert prompts.shape == (40, 3 * n_pairs + 1)
    assert (prompts[:, 2 : 3 * n_pairs : 3] == 300).all(), 'every third token is a comma'
    digits = set(lesson_utils.digit_ids(tokenizer).tolist())
    assert set(prompts[:, 1 : 3 * n_pairs : 3].flatten().tolist()) <= digits
    assert (prompts[:, -1] == prompts[:, 3 * 4]).all(), 'the question repeats the key of pair number n_before'
    assert (answers == prompts[:, 3 * 4 + 1]).all(), 'the answer is that pair\'s digit'
    keys = prompts[:, 0 : 3 * n_pairs : 3]
    assert all(len(set(row.tolist())) == n_pairs for row in keys), 'a key appears once among the pairs'
    again, _ = lesson_utils.make_recall_prompts(tokenizer, 40, n_before=4, n_after=6, seed=3)
    other, _ = lesson_utils.make_recall_prompts(tokenizer, 40, n_before=4, n_after=6, seed=4)
    assert t.equal(prompts, again) and not t.equal(prompts, other)
    assert set(answers.tolist()) == digits, 'forty prompts use all ten digits as answers'


@pytest.mark.parametrize(
    'piece,expected',
    [(' 7', 'digit'), ('2019', 'digit'), (' the', 'function word'), (' river', 'content word'), (',', 'punctuation'), (' (', 'punctuation'), ('\n', 'space'), ('  ', 'space'), ('x2', 'other')],
)
def test_token_classes(lesson_utils, piece, expected):
    assert lesson_utils.token_class(piece) == expected


def test_binomial_halfwidth(lesson_utils):
    assert lesson_utils.binomial_halfwidth(0.5, 100) == pytest.approx(0.098, abs=1e-3)
    assert lesson_utils.binomial_halfwidth(0.0, 100) < 1e-5
