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
        def forward(self, hidden, *, token_mask=None, capacity_factor=None, ablate_experts=()):
            moe = self.moe(self.moe_norm(hidden), token_mask=token_mask, capacity_factor=capacity_factor,
                           ablate_experts=ablate_experts)
            return hidden + moe.output, moe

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
    rows = solutions.train_stage(model, streams, 7, capacity_factor=math.inf, start_step=6, steps=3, probe_every=3)
    assert model.config.capacity_factor == math.inf and [row["step"] for row in rows] == [9]
    assert 0 <= rows[0]["no_expert_accuracy"] <= 1


def test_sparse_moe_rejects_ignored_token_masks():
    tests, solutions = _real_moe_parts()

    def variant(name, replacement):
        class Wrong(solutions.SparseMoE):
            def forward(self, *args, **kwargs):
                original = getattr(solutions, name)
                setattr(solutions, name, replacement(original))
                try:
                    return super().forward(*args, **kwargs)
                finally:
                    setattr(solutions, name, original)

        return Wrong

    unmasked = [
        ("compute_capacity_state", lambda f: lambda i, a, n, factor, mask=None: f(i, a, n, factor)),
        ("load_balancing_loss", lambda f: lambda p, i, mask=None: f(p, i)),
        ("router_z_loss", lambda f: lambda logits, mask=None: f(logits)),
    ]
    for name, replacement in unmasked:
        with pytest.raises(AssertionError):
            tests.test_sparse_moe_ignores_masked_tokens(variant(name, replacement))


def test_cache_checks_accept_any_error_text_but_not_a_silent_model():
    tests, solutions = _real_moe_parts()

    class Reworded(solutions.CachedMoETransformer):
        def forward(self, *args, **kwargs):
            try:
                return super().forward(*args, **kwargs)
            except ValueError:
                raise ValueError("no") from None

    tests.test_malformed_caches_are_rejected(Reworded)

    class Silent(solutions.CachedMoETransformer):
        def forward(self, input_ids, *, caches=None, **kwargs):
            try:
                return super().forward(input_ids, caches=caches, **kwargs)
            except ValueError:
                return super().forward(input_ids, **kwargs)

    with pytest.raises(BaseException, match="DID NOT RAISE"):
        tests.test_malformed_caches_are_rejected(Silent)


def test_model_rejects_learned_positions():
    import torch.nn as nn

    tests, solutions = _real_moe_parts()

    class LearnedPositions(solutions.SparseMoETransformer):
        def __init__(self, config):
            super().__init__(config)
            self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)

    with pytest.raises(AssertionError):
        tests.test_complete_model_uses_positions_and_passes_every_argument(LearnedPositions)


@pytest.mark.parametrize("forgotten", ["capacity_factor", "ablate_experts", "moe_token_mask"])
def test_model_rejects_a_forgotten_argument(forgotten):
    tests, solutions = _real_moe_parts()

    class Forgets(solutions.SparseMoETransformer):
        def forward(self, input_ids, **kwargs):
            kwargs.pop(forgotten, None)
            return super().forward(input_ids, **kwargs)

    with pytest.raises(AssertionError):
        tests.test_complete_model_uses_positions_and_passes_every_argument(Forgets)


def test_force_expert_rejects_hooks_left_behind_and_the_first_layer_only():
    from contextlib import contextmanager

    import torch

    tests, solutions = _real_moe_parts()

    def variant(blocks, clean_up):
        @contextmanager
        def wrong(model, expert):
            def hook(module, inputs, logits):
                forced = torch.full_like(logits, -30.0)
                forced[:, expert] = 30.0
                return forced

            handles = [block.moe.router.register_forward_hook(hook) for block in blocks(model)]
            yield model
            for handle in handles if clean_up else []:
                handle.remove()

        return wrong

    for wrong in (variant(lambda m: m.blocks[:1], True), variant(lambda m: m.blocks, False)):
        with pytest.raises(AssertionError):
            tests.test_force_expert_sends_every_token_there_and_undoes_itself(wrong)


def test_no_expert_accuracy_rejects_removing_one_expert_at_a_time():
    tests, solutions = _real_moe_parts()

    def one_at_a_time(model, sequences):
        accuracies = []
        for expert in range(model.config.n_experts):
            logits = model(sequences[:, :-1], ablate_experts=(expert,)).logits
            accuracies.append(solutions.next_token_accuracy(logits, sequences))
        return sum(accuracies) / len(accuracies)

    with pytest.raises(AssertionError):
        tests.test_accuracy_without_experts(one_at_a_time)


def test_capacity_switch_rejects_shared_weights_and_a_first_stage_with_drops():
    import copy
    import math

    tests, solutions = _real_moe_parts()

    def run(seed, second_stages, steps=180, probe_every=10, *, share=False, first_capacity=math.inf):
        model, streams = solutions.build_road_model(seed, routing="planted", road="open", capacity_factor=math.inf, steps=steps)
        first = solutions.train_stage(model, streams, seed, capacity_factor=first_capacity, steps=steps, probe_every=probe_every)
        return {
            name: first + solutions.train_stage(model if share else copy.deepcopy(model), streams, seed, start_step=steps,
                                                steps=steps, probe_every=probe_every, **stage)
            for name, stage in second_stages.items()
        }

    tests.test_capacity_switch_branches_share_one_first_stage(run)
    for wrong in ({"share": True}, {"first_capacity": 0.5}):
        with pytest.raises(AssertionError):
            tests.test_capacity_switch_branches_share_one_first_stage(lambda *a, **k: run(*a, **k, **wrong))


def test_served_token_loss_rejects_the_ordinary_loss():
    tests, solutions = _real_moe_parts()
    with pytest.raises(AssertionError):
        tests.test_served_token_loss_skips_dropped_tokens(lambda logits, sequences, kept: solutions.next_token_loss(logits, sequences))


@pytest.mark.parametrize("forgotten", ["capacity_factor", "ablate_experts", "token_mask"])
def test_block_rejects_a_forgotten_argument(forgotten):
    tests, solutions = _real_moe_parts()

    class Forgets(solutions.MoETransformerBlock):
        def forward(self, hidden, **kwargs):
            kwargs.pop(forgotten, None)
            return super().forward(hidden, **kwargs)

    with pytest.raises(AssertionError):
        tests.test_moe_transformer_block_shapes(Forgets)


def test_capacity_rejects_the_largest_rows_quota_for_every_row():
    import dataclasses
    import math

    tests, solutions = _real_moe_parts()

    def shared_quota(indices, affinities, n_experts, capacity_factor, token_mask=None):
        if indices.ndim == 2 or token_mask is None or capacity_factor in (None, math.inf):
            return solutions.compute_capacity_state(indices, affinities, n_experts, capacity_factor, token_mask)
        quota = math.ceil(capacity_factor * int(token_mask.sum(1).max()) * indices.shape[-1] / n_experts)
        unlimited = solutions.compute_capacity_state(indices, affinities, n_experts, math.inf, token_mask)
        keep = unlimited.keep_mask & (unlimited.slot_indices < quota)
        return dataclasses.replace(unlimited, capacity=quota, keep_mask=keep)

    with pytest.raises(AssertionError, match="own active tokens"):
        tests.test_capacity_is_prefix_and_batch_invariant(shared_quota)


def test_sparse_moe_rejects_none_as_unlimited():
    import math

    tests, solutions = _real_moe_parts()

    class NoneIsUnlimited(solutions.SparseMoE):
        def forward(self, hidden, *, capacity_factor=None, **kwargs):
            return super().forward(hidden, capacity_factor=math.inf if capacity_factor is None else capacity_factor, **kwargs)

    with pytest.raises(AssertionError, match="config.capacity_factor"):
        tests.test_capacity_drop_accounting_is_visible(NoneIsUnlimited)


def test_probe_features_reject_hiding_every_operation():
    import math

    import torch

    tests, solutions = _real_moe_parts()

    def hides_all(model, sequences):
        inputs = sequences[:, :-1]
        mask = inputs.ge(solutions.REGIME_TOKEN_OFFSET) & inputs.lt(solutions.DATA_TOKEN_OFFSET)
        with torch.inference_mode():
            hidden = inputs.masked_fill(mask, solutions.BOS_TOKEN)
            router = model(hidden, capacity_factor=math.inf, moe_token_mask=mask).moe_outputs[-1].router
        return router.probabilities[mask], inputs[mask] - solutions.REGIME_TOKEN_OFFSET

    with pytest.raises(AssertionError, match="only the current operation"):
        tests.test_delexicalized_router_probe_hides_current_operation_token(hides_all)


def test_ablate_experts_rejects_a_hook_that_survives_an_error():
    from contextlib import contextmanager

    tests, solutions = _real_moe_parts()
    kept = []  # keep the inner manager alive, or garbage collection would run its cleanup

    @contextmanager
    def no_finally(model, layer, experts):
        manager = solutions.ablate_experts(model, layer, experts)
        manager.__enter__()
        kept.append(manager)
        yield model
        manager.__exit__(None, None, None)

    with pytest.raises(AssertionError, match="after an error"):
        tests.test_ablate_experts(no_finally, solutions.router_choices)


def test_paired_effects_accept_any_error_text():
    tests, solutions = _real_moe_parts()

    def reworded(values):
        if len(values) != 4:
            raise ValueError("four conditions, please")
        return solutions.paired_factorial_effects(values)

    tests.test_paired_factorial_effects_are_signed_with_minus_without(reworded)


@pytest.mark.parametrize("forgotten", ["capacity_factor", "ablate_experts", "token_mask"])
def test_closed_road_block_rejects_a_forgotten_argument(forgotten):
    tests, solutions = _real_moe_parts()

    class Forgets(solutions.ClosedRoadBlock):
        def forward(self, hidden, **kwargs):
            kwargs.pop(forgotten, None)
            return super().forward(hidden, **kwargs)

    with pytest.raises(AssertionError):
        tests.test_closed_road_block_sends_attention_only_to_the_experts(Forgets)


@pytest.mark.parametrize("ignored", ["capacity_factor", "loss_fn"])
def test_capacity_switch_rejects_an_ignored_stage_argument(ignored):
    import math

    tests, solutions = _real_moe_parts()

    def wrong(seed, second_stages, **kwargs):
        stages = {}
        for name, stage in second_stages.items():
            stage = {key: value for key, value in stage.items() if key != ignored}
            stages[name] = {"capacity_factor": math.inf, **stage}
        return solutions.run_capacity_switch(seed, stages, **kwargs)

    with pytest.raises(AssertionError, match="arguments it was given"):
        tests.test_capacity_switch_branches_share_one_first_stage(wrong)


def test_ablate_experts_rejects_the_lowest_scoring_survivors():
    from contextlib import contextmanager

    tests, solutions = _real_moe_parts()

    @contextmanager
    def lowest(model, layer, experts):
        experts = [experts] if isinstance(experts, int) else list(experts)

        def hook(module, inputs, output):
            logits = output[0].clone()
            logits[:, experts] = float("inf")
            scores, index = logits.topk(module.top_k, dim=-1, largest=False)
            return output[0], scores.softmax(-1).type_as(output[1]), index

        handle = model.model.layers[layer].block_sparse_moe.router.register_forward_hook(hook)
        try:
            yield model
        finally:
            handle.remove()

    with pytest.raises(AssertionError, match="highest-scoring"):
        tests.test_ablate_experts(lowest, solutions.router_choices)


def test_ties_reject_plain_topk():
    """torch.topk breaks wide ties in an order it doesn't promise; a stable sort keeps the lowest index first."""
    import torch

    tests, solutions = _real_moe_parts()
    ties = tests.test_topk_router_ties_are_portable_and_switch_top1_has_task_gradient

    def router(pick):
        def route(logits, top_k):
            probabilities = logits.softmax(-1)
            indices = pick(logits, top_k)
            chosen = probabilities.gather(-1, indices)
            gates = chosen if top_k == 1 else chosen / chosen.sum(-1, keepdim=True)
            return solutions.RouterOutput(logits, probabilities, indices, chosen, gates)
        return route

    ties(router(lambda logits, k: torch.argsort(logits, dim=-1, descending=True, stable=True)[..., :k]))
    with pytest.raises(AssertionError, match="lower expert index"):
        ties(router(lambda logits, k: logits.topk(k, dim=-1).indices))


def test_dropped_fraction_rejects_padding_in_the_denominator():
    from dataclasses import replace

    tests, solutions = _real_moe_parts()

    def counts_padding(topk_indices, *args, **kwargs):
        ledger = solutions.compute_capacity_state(topk_indices, *args, **kwargs)
        return replace(ledger, dropped_fraction=ledger.dropped_count / topk_indices.numel())

    with pytest.raises(AssertionError, match="6 / 9"):
        tests.test_capacity_is_prefix_and_batch_invariant(counts_padding)


def test_router_losses_reject_a_per_token_load_at_top2():
    import torch.nn.functional as F

    tests, solutions = _real_moe_parts()

    def per_token(probabilities, indices, token_mask=None):
        if token_mask is not None:
            probabilities, indices = probabilities[token_mask], indices[token_mask]
        n_experts = probabilities.shape[-1]
        load = F.one_hot(indices, n_experts).float().sum(1).mean(0)
        return n_experts * (probabilities.mean(0) * load).sum()

    with pytest.raises(AssertionError, match="share of all of them"):
        tests.test_router_losses_have_semantic_controls(per_token, solutions.router_z_loss)


@pytest.mark.parametrize("wrong", ["router weight", "embedding", "rest of the embedding", "rest of the router"])
def test_planted_router_rejects_other_parameters_with_the_same_routes(wrong):
    import torch

    tests, solutions = _real_moe_parts()

    def plant(model):
        router = model.blocks[0].moe.router
        with torch.no_grad():
            if wrong != "rest of the router":
                router.weight.zero_()
            router.bias.zero_()
            for operation, dim in enumerate(solutions.PLANTED_OPERATION_DIMS):
                row = model.token_embedding.weight[solutions.REGIME_TOKEN_OFFSET + operation]
                if wrong != "rest of the embedding":
                    row.zero_()
                row[dim] = 50.0 if wrong == "embedding" else 5.0
                router.weight[operation, dim] = 1.0 if wrong == "router weight" else 10.0
        return model

    with pytest.raises(AssertionError):
        tests.test_plant_operation_router_sends_each_operation_to_its_own_expert(plant)


def test_capacity_switch_rejects_a_hard_coded_seed():
    tests, solutions = _real_moe_parts()

    def always_seed_7(seed, second_stages, steps=180, probe_every=10):
        return solutions.run_capacity_switch(7, second_stages, steps, probe_every)

    with pytest.raises(AssertionError, match="`seed`"):
        tests.test_capacity_switch_branches_share_one_first_stage(always_seed_7)


def test_served_token_loss_rejects_a_mean_of_row_means():
    import torch.nn.functional as F

    tests, _ = _real_moe_parts()

    def row_means(logits, sequences, kept):
        losses = F.cross_entropy(logits.transpose(1, 2), sequences[:, 1:], reduction="none")
        return ((losses * kept).sum(1) / kept.sum(1)).mean()

    with pytest.raises(AssertionError):
        tests.test_served_token_loss_skips_dropped_tokens(row_means)


def test_ablate_experts_rejects_a_version_that_needs_a_list():
    from contextlib import contextmanager

    tests, solutions = _real_moe_parts()

    @contextmanager
    def needs_a_list(model, layer, experts):
        with solutions.ablate_experts(model, layer, list(experts)):
            yield model

    with pytest.raises(AssertionError, match="one expert number"):
        tests.test_ablate_experts(needs_a_list, solutions.router_choices)
