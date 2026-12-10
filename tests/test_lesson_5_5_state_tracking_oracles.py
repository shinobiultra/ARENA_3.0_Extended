"""5.5 State tracking: the lesson tests pass on the solutions and fail on deliberately wrong variants."""

from __future__ import annotations

import importlib

import pytest
import torch as t

MODULE = "chapter5_modern_architectures.exercises.part5_state_tracking"
sol = importlib.import_module(MODULE + ".solutions")
lesson_tests = importlib.import_module(MODULE + ".tests")
t.set_num_threads(4)


@pytest.mark.parametrize("name", [n for n in dir(lesson_tests) if n.startswith("test_")])
def test_lesson_test_passes_on_solution(name):
    if name == "test_train_state_tracker":
        pytest.skip("covered in the training test below")
    getattr(lesson_tests, name)()


def test_training_test_passes_on_solution():
    lesson_tests.test_train_state_tracker()


def fails(test, *args):
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        test(*args)


def test_wrong_generators_fail():
    def no_cumulative(batch, seq_len, *, seed=0):
        b = sol.generate_parity_task(batch, seq_len, seed=seed)
        return sol.StateTrackingBatch(b.tokens, b.tokens.clone(), "parity", b.vocab)

    fails(lesson_tests.test_generate_parity_task, no_cumulative)

    def clipped(batch, seq_len, *, max_depth=3, seed=0):
        b = sol.generate_bracket_depth_task(batch, seq_len, max_depth=max_depth + 1, seed=seed)
        return b

    fails(lesson_tests.test_generate_bracket_depth_task, clipped)


def test_wrong_negative_eigenvalue_maps_fail():
    for wrong in (lambda a: a, lambda a: 1 - 2 * a, lambda a: -a, lambda a: 2 * a):
        fails(lesson_tests.test_negative_eigenvalues, wrong, sol.allow_negative_eigenvalues)

    def forgets_a_layer(model):
        model.backbone.layers[0].transition_map = sol.negative_eigenvalue_transition
        return model

    fails(lesson_tests.test_negative_eigenvalues, sol.negative_eigenvalue_transition, lambda m: m)


def test_wrong_transformer_blocks_fail():
    class NoMask(sol.TransformerBlock):
        def forward(self, x):
            b, s, d = x.shape
            h = self.num_heads
            q, k, v = (z.view(b, s, h, d // h).transpose(1, 2) for z in self.qkv(self.norm1(x)).chunk(3, dim=-1))
            mixed = ((q @ k.transpose(-1, -2)) / (d // h) ** 0.5).softmax(-1) @ v
            x = x + self.proj(mixed.transpose(1, 2).reshape(b, s, d))
            return x + self.mlp(self.norm2(x))

    class NoScale(sol.TransformerBlock):
        def forward(self, x):
            b, s, d = x.shape
            h = self.num_heads
            q, k, v = (z.view(b, s, h, d // h).transpose(1, 2) for z in self.qkv(self.norm1(x)).chunk(3, dim=-1))
            future = t.triu(t.ones(s, s, dtype=t.bool), diagonal=1)
            mixed = (q @ k.transpose(-1, -2)).masked_fill(future, float("-inf")).softmax(-1) @ v
            x = x + self.proj(mixed.transpose(1, 2).reshape(b, s, d))
            return x + self.mlp(self.norm2(x))

    fails(lesson_tests.test_transformer_block, NoMask)
    fails(lesson_tests.test_transformer_block, NoScale)

    class NoPositions(sol.TinyTransformerClassifier):
        def forward(self, ids):
            x = self.embed(ids)
            for block in self.blocks:
                x = block(x)
            return self.head(self.norm(x))

    fails(lesson_tests.test_tiny_transformer, NoPositions)


def test_wrong_training_loops_fail():
    def never_steps(model, make_batch, *, steps=1500, batch_size=64, seq_len=16, seed=0, lr=3e-3):
        return model.eval(), [float(t.nn.functional.cross_entropy(model(b.tokens).flatten(0, 1), b.states.flatten())) for b in (make_batch(batch_size, seq_len, seed + s) for s in range(steps))]

    fails(lesson_tests.test_train_state_tracker, never_steps)

    def stays_in_train(model, make_batch, **kw):
        model, losses = sol.train_state_tracker(model, make_batch, **kw)
        return model.train(), losses

    fails(lesson_tests.test_train_state_tracker, stays_in_train)


def test_wrong_position_accuracy_fails():
    def batch_axis(model, make_batch, seq_len, *, batch_size=256, seed=1000):
        b = make_batch(batch_size, seq_len, seed)
        with t.no_grad():
            return model(b.tokens).argmax(-1).eq(b.states).float().mean(dim=1)

    fails(lesson_tests.test_position_accuracy, batch_axis)


def test_wrong_probes_fail():
    def ignores_shuffle(states, labels, **kw):
        kw["shuffle_labels"] = False
        return sol.fit_state_probe(states, labels, **kw)

    fails(lesson_tests.test_shuffled_probe_is_at_chance, ignores_shuffle, sol.state_probe_accuracy)

    def constant(states, labels, **kw):
        p = sol.fit_state_probe(states, labels, **kw)
        return sol.StateProbe(p.mean, p.scale, p.weight * 0, p.bias * 0)

    fails(lesson_tests.test_state_probe_recovers_exact_control, constant, sol.state_probe_accuracy)


def test_wrong_cache_edits_fail():
    def no_transplant(source_cache, donor_cache):
        return source_cache

    def unscaled(source_cache, donor_cache, *, seed=0):
        s = source_cache[0]
        noise = t.randn(s.ssm_state.shape, generator=t.Generator().manual_seed(seed))
        return (type(s)(conv_state=s.conv_state, ssm_state=s.ssm_state + noise),)

    fails(lesson_tests.test_cache_edits, sol.cache_after_position, no_transplant, sol.matched_random_state_edit)
    fails(lesson_tests.test_cache_edits, sol.cache_after_position, sol.transplant_ssm_state, unscaled)


def test_wrong_transplant_run_fails():
    def uses_source(model, source, donor, edit_position, *, random_seed=0):
        result = sol.run_state_transplant(model, source, donor, edit_position, random_seed=random_seed)
        result["targeted_logits"] = result["source_logits"]
        return result

    fails(lesson_tests.test_state_transplant_matches_donor_dynamics, uses_source, sol.make_matched_state_pair)


def test_wrong_confident_errors_fail():
    def includes_correct(tokens, labels, logits, *, k=8):
        return sol.find_confident_errors(tokens, t.zeros_like(labels) - 1, logits, k=k)

    fails(lesson_tests.test_find_confident_errors_orders_real_mistakes, includes_correct)
