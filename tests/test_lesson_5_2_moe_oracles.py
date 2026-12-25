"""5.2 Mixture of experts: the lesson own immediate CPU oracles, run one by one on the solutions."""
from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SECTION = ROOT / 'chapter5_modern_architectures/exercises/part2_mixture_of_experts'
MODULE = 'chapter5_modern_architectures.exercises.part2_mixture_of_experts'



# Exclude historical trainability/full-publication tests: these are methods-only checks.
ORACLES=tuple(n.name for n in ast.parse((SECTION/'tests.py').read_text()).body
              if isinstance(n,ast.FunctionDef) and n.name.startswith('test_') and len(n.args.args) == len(n.args.defaults))


@pytest.mark.parametrize('name',ORACLES)
def test_existing_independent_cpu_semantic_oracle(name):
    import torch
    previous_threads=torch.get_num_threads();previous_dtype=torch.get_default_dtype()
    try:
        torch.set_num_threads(1);torch.set_default_dtype(torch.float32)
        with torch.random.fork_rng(devices=[]):getattr(importlib.import_module(MODULE+'.tests'),name)()
    finally:
        torch.set_default_dtype(previous_dtype);torch.set_num_threads(previous_threads)


def _real_moe_parts():
    tests = importlib.import_module(MODULE + '.tests')
    solutions = importlib.import_module(MODULE + '.solutions')
    return tests, solutions


def test_router_choices_solution_passes_and_wrong_layer_fails():
    tests, solutions = _real_moe_parts()
    tests.test_router_choices(solutions.router_choices)

    def wrong_layer(model, tokens, layer, attention_mask=None):
        return solutions.router_choices(model, tokens, 1 - layer, attention_mask)

    def ignores_padding(model, tokens, layer, attention_mask=None):
        return solutions.router_choices(model, tokens, layer)

    for wrong in (wrong_layer, ignores_padding):
        with pytest.raises(AssertionError):
            tests.test_router_choices(wrong)


def test_ablate_experts_solution_passes_and_zeroed_gates_fail():
    from contextlib import contextmanager

    import torch

    tests, solutions = _real_moe_parts()
    tests.test_ablate_experts(solutions.ablate_experts, solutions.router_choices)

    @contextmanager
    def zero_gates_after_choice(model, layer, experts):
        experts = [experts] if isinstance(experts, int) else list(experts)
        router = model.model.layers[layer].block_sparse_moe.router

        def hook(module, inputs, output):
            weights = output[1].clone()
            weights[torch.isin(output[2], torch.tensor(experts))] = 0
            return output[0], weights, output[2]

        handle = router.register_forward_hook(hook)
        try:
            yield model
        finally:
            handle.remove()

    leaked = []  # keep the inner manager alive, or garbage collection would run its cleanup

    @contextmanager
    def never_restored(model, layer, experts):
        manager = solutions.ablate_experts(model, layer, experts)
        manager.__enter__()
        leaked.append(manager)
        yield model

    for wrong in (zero_gates_after_choice, never_restored):
        with pytest.raises(AssertionError):
            tests.test_ablate_experts(wrong, solutions.router_choices)


def test_loss_by_regime_rejects_a_pooled_loss():
    import torch.nn.functional as F

    tests, solutions = _real_moe_parts()
    tests.test_next_token_loss_by_regime_matches_tokenwise_cross_entropy(solutions.next_token_loss_by_regime)

    def pooled(logits, sequences):  # one loss for every operation: hides which operation an expert serves
        return solutions.next_token_loss(logits, sequences).expand(3)

    with pytest.raises(AssertionError):
        tests.test_next_token_loss_by_regime_matches_tokenwise_cross_entropy(pooled)


def test_ablation_loss_map_rejects_unbounded_capacity_and_swapped_axes():
    import math

    tests, solutions = _real_moe_parts()
    tests.test_expert_ablation_loss_map_matches_direct_runs_at_the_models_capacity(solutions.expert_ablation_loss_map)

    def unbounded(model, sequences, capacity_factor=None):  # the old mismatch: accuracy at 1.0, ablation at inf
        return solutions.expert_ablation_loss_map(model, sequences, capacity_factor=math.inf)

    def swapped(model, sequences, capacity_factor=None):
        result = solutions.expert_ablation_loss_map(model, sequences, capacity_factor)
        return type(result)(result.intact_loss, result.loss_change.T)

    for wrong in (unbounded, swapped):
        with pytest.raises(AssertionError):
            tests.test_expert_ablation_loss_map_matches_direct_runs_at_the_models_capacity(wrong)


def test_closed_road_block_rejects_the_open_block_and_a_block_without_attention():
    tests, solutions = _real_moe_parts()
    tests.test_closed_road_block_sends_attention_only_to_the_experts(solutions.ClosedRoadBlock)

    class SkipsAttention(solutions.MoETransformerBlock):
        def forward(self, hidden, *, past_kv=None, token_mask=None, capacity_factor=None, force_expert=None, ablate_experts=()):
            _, cache = self.attention(self.attention_norm(hidden), past_kv)
            moe = self.moe(self.moe_norm(hidden), token_mask=token_mask, capacity_factor=capacity_factor,
                           force_expert=force_expert, ablate_experts=ablate_experts)
            return hidden + moe.output, cache, moe

    for wrong in (solutions.MoETransformerBlock, SkipsAttention):
        with pytest.raises(AssertionError):
            tests.test_closed_road_block_sends_attention_only_to_the_experts(wrong)


def test_plant_operation_router_rejects_a_shifted_assignment():
    tests, solutions = _real_moe_parts()
    tests.test_plant_operation_router_sends_each_operation_to_its_own_expert(solutions.plant_operation_router)

    def shifted(model):  # copy -> expert 1, successor -> expert 2, predecessor -> expert 0
        import torch

        solutions.plant_operation_router(model)
        router = model.blocks[0].moe.router
        with torch.no_grad():
            router.weight.copy_(router.weight.roll(1, dims=0))
        return model

    with pytest.raises(AssertionError):
        tests.test_plant_operation_router_sends_each_operation_to_its_own_expert(shifted)


def test_utils_never_swaps_in_reference_solutions():
    source = (SECTION / "utils.py").read_text()
    assert "solutions" not in source, "utils.py must take the learner's functions as arguments, never import solutions.py"


def test_combine_rejects_renormalized_surviving_gates():
    tests, solutions = _real_moe_parts()

    def renormalized(expert_outputs, topk_indices, topk_gates, capacity):
        combined, weight = solutions.combine_expert_outputs(expert_outputs, topk_indices, topk_gates, capacity)
        return combined / weight.clamp_min(1e-9)[..., None], weight

    with pytest.raises(AssertionError):
        tests.test_dispatch_and_combine_manual(solutions.dispatch_tokens, renormalized)


def test_router_losses_reject_soft_only_load_and_squared_mean():
    import torch

    tests, solutions = _real_moe_parts()

    def soft_only(probabilities, indices, token_mask=None):
        importance = probabilities.mean(0)
        return probabilities.shape[1] * (importance * importance.detach()).sum()

    def squared_mean(logits, token_mask=None):
        return torch.logsumexp(logits, -1).mean().square()

    for losses in ((soft_only, solutions.router_z_loss), (solutions.load_balancing_loss, squared_mean)):
        with pytest.raises(AssertionError):
            tests.test_router_losses_have_semantic_controls(*losses)


def test_permutation_rejects_the_unchanged_model():
    tests, _ = _real_moe_parts()
    with pytest.raises(AssertionError):
        tests.test_coherent_expert_permutation_is_invariant(lambda moe, permutation: moe)


def test_probe_features_reject_hiding_only_the_first_operation():
    import math

    import torch

    tests, solutions = _real_moe_parts()

    def first_only(model, sequences):
        inputs = sequences[:, :-1]
        mask = inputs.ge(solutions.REGIME_TOKEN_OFFSET) & inputs.lt(solutions.DATA_TOKEN_OFFSET)
        rows, positions = torch.nonzero(mask, as_tuple=True)
        events = inputs[rows].clone()
        ids = torch.arange(len(rows))
        events[ids, mask.int().argmax(1)[rows]] = solutions.BOS_TOKEN
        with torch.inference_mode():
            route = model(events, capacity_factor=math.inf, moe_token_mask=mask[rows]).moe_outputs[-1].router
        return route.probabilities[ids, positions], inputs[rows, positions] - solutions.REGIME_TOKEN_OFFSET

    with pytest.raises(AssertionError):
        tests.test_delexicalized_router_probe_hides_current_operation_token(first_only)


def test_ablate_experts_rejects_uniform_gates():
    from contextlib import contextmanager

    import torch

    tests, solutions = _real_moe_parts()

    @contextmanager
    def uniform(model, layer, experts):
        with solutions.ablate_experts(model, layer, experts):
            router = model.model.layers[layer].block_sparse_moe.router
            handle = router.register_forward_hook(
                lambda module, inputs, output: (output[0], torch.full_like(output[1], 1 / output[1].shape[-1]), output[2])
            )
            try:
                yield model
            finally:
                handle.remove()

    with pytest.raises(AssertionError):
        tests.test_ablate_experts(uniform, solutions.router_choices)


class _LeftPaddingTokenizer:
    """Texts are strings of digits, one token each; shorter ones are padded on the left with token 0."""

    def __call__(self, texts, return_tensors, padding):
        import torch
        from transformers import BatchEncoding

        width = max(map(len, texts))
        ids = [[0] * (width - len(text)) + [int(c) + 10 for c in text] for text in texts]
        mask = [[0] * (width - len(text)) + [1] * len(text) for text in texts]
        return BatchEncoding({"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)})


def test_domain_loss_ignores_padding():
    import torch
    import torch.nn.functional as F

    tests, _ = _real_moe_parts()
    utils = importlib.import_module(MODULE + ".utils")
    model = tests._tiny_granite_moe()
    texts = ["314", "2718281", "16180"]
    total = count = 0
    for text in texts:  # one text at a time: no padding anywhere
        ids = torch.tensor([[int(c) + 10 for c in text]])
        with torch.no_grad():
            total += float(F.cross_entropy(model(ids).logits[0, :-1].float(), ids[0, 1:], reduction="sum"))
        count += len(text) - 1
    tokenizer = _LeftPaddingTokenizer()
    assert utils.loss_by_domain(model, tokenizer, {"x": texts})["x"] == pytest.approx(total / count, abs=1e-5)

    enc = tokenizer(texts, return_tensors="pt", padding=True)
    with torch.no_grad():
        losses = F.cross_entropy(model(**enc).logits[:, :-1].transpose(1, 2).float(), enc.input_ids[:, 1:], reduction="none")
    target_only = float(losses[enc.attention_mask[:, 1:].bool()].mean())  # also scores padding -> first real token
    assert abs(target_only - total / count) > 1e-3, "this check must be able to see the padding mistake"


def test_domain_text_sets_are_disjoint_and_unique():
    utils = importlib.import_module(MODULE + ".utils")
    names = ("select", "evaluate", "more")
    sets = utils.make_disjoint_domain_texts(names, n=48, seed=0)
    assert tuple(sets) == names
    for domain in utils.DOMAINS:
        texts = [text for name in names for text in sets[name][domain]]
        assert len(texts) == len(set(texts)) == 3 * 48
    utils.assert_disjoint_texts(sets)
    with pytest.raises(AssertionError):
        utils.assert_disjoint_texts({"a": sets["select"], "b": sets["select"]})


def test_block_shape_test_rejects_the_closed_road():
    tests, solutions = _real_moe_parts()
    with pytest.raises(AssertionError):
        tests.test_moe_transformer_block_shapes(solutions.ClosedRoadBlock)


def test_expert_bank_rejects_one_mlp_for_every_buffer():
    tests, solutions = _real_moe_parts()

    class FirstExpertOnly(solutions.ExpertMLPs):
        def forward(self, dispatched):
            return self.experts[0](dispatched)

    class FirstExpertOnlyWhenBatched(solutions.ExpertMLPs):
        def forward(self, dispatched):
            return super().forward(dispatched) if dispatched.ndim == 3 else self.experts[0](dispatched)

    for wrong in (FirstExpertOnly, FirstExpertOnlyWhenBatched):
        with pytest.raises(AssertionError):
            tests.test_expert_mlps_are_independent_and_differentiable(wrong)


def test_router_losses_reject_ignored_token_masks():
    tests, solutions = _real_moe_parts()

    def aux(probabilities, indices, token_mask=None):
        return solutions.load_balancing_loss(probabilities, indices)

    def z(logits, token_mask=None):
        return solutions.router_z_loss(logits)

    for losses in ((aux, solutions.router_z_loss), (solutions.load_balancing_loss, z)):
        with pytest.raises(AssertionError):
            tests.test_router_losses_have_semantic_controls(*losses)


def test_dataset_rejects_repeating_the_first_operation():
    tests, solutions = _real_moe_parts()

    def first_only(regimes, starts, n_data_tokens, modulus=5):
        return solutions.make_regime_sequences(regimes if regimes.ndim == 1 else regimes[:, 0], starts, n_data_tokens, modulus)

    with pytest.raises(AssertionError):
        tests.test_regime_dataset_is_exact_and_causal(first_only)


def test_task_loss_rejects_grading_only_copy():
    import torch.nn.functional as F

    tests, solutions = _real_moe_parts()

    def copy_only(logits, sequences):
        graded = sequences[:, :-1].eq(solutions.REGIME_TOKEN_OFFSET)
        return F.cross_entropy(logits[graded], sequences[:, 1:][graded])

    with pytest.raises(AssertionError):
        tests.test_next_token_objective_grades_only_operations(copy_only)


def test_probe_rejects_predictions_that_ignore_the_weights():
    tests, solutions = _real_moe_parts()
    with pytest.raises(AssertionError):
        tests.test_router_probe_recovers_known_histograms(
            solutions.fit_router_probe, lambda features, weights: features.argmax(-1)
        )


def test_ablate_experts_rejects_removing_only_the_first():
    tests, solutions = _real_moe_parts()

    def first_only(model, layer, experts):
        return solutions.ablate_experts(model, layer, experts if isinstance(experts, int) else list(experts)[:1])

    with pytest.raises(AssertionError):
        tests.test_ablate_experts(first_only, solutions.router_choices)


def test_training_drops_are_counted_over_every_batch_and_short_second_stages_run():
    import math

    _, solutions = _real_moe_parts()
    model, streams = solutions.train_road_condition(7, routing="learned", road="open", capacity_factor=1.0, steps=6)
    # Recount by replaying the same training run with a hook.
    counts = [0, 0]

    class Recount(solutions.SparseMoE):
        def forward(self, *args, **kwargs):
            output = super().forward(*args, **kwargs)
            if self.training:
                counts[0] += output.capacity.dropped_count
                counts[1] += int(output.capacity.requested_counts.sum())
            return output

    replay = solutions.SparseMoETransformer(model.config)
    replay.load_state_dict(model.state_dict())
    replay.blocks[0].moe.__class__ = Recount
    trace = solutions.train_sparse_model(
        replay, solutions.TrainingConfig(steps=6, seed=7), aux_coefficient=0.2, z_coefficient=0.0, device=solutions.device,
        train_batches=streams.train_batches, dev_sequences=streams.dev_sequences,
    )
    assert counts[1] > 0 and trace.training_dropped_fraction == counts[0] / counts[1]
    assert 0 < model.training_dropped_fraction < 1
    measures = solutions.keep_training(model, streams, 7, capacity_factor=math.inf, steps=3)
    assert model.config.capacity_factor == math.inf and 0 <= measures["no_expert_accuracy"] <= 1
