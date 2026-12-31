"""1.6 Running Models Locally: the lesson tests pass on the solutions and fail on deliberately wrong variants."""

from __future__ import annotations

import ast
import importlib
import random

import numpy as np
import pytest
import torch as t

MODULE = "chapter1_transformer_interp.exercises.part6_running_models_locally"
sol = importlib.import_module(MODULE + ".solutions")
lesson_tests = importlib.import_module(MODULE + ".tests")
t.set_num_threads(4)

SOLUTIONS = {"test_disk_activation_store": sol.DiskActivationStore}


@pytest.mark.parametrize("name", [n for n in dir(lesson_tests) if n.startswith("test_")])
def test_lesson_test_passes_on_solution(name):
    getattr(lesson_tests, name)(SOLUTIONS.get(name) or getattr(sol, name[len("test_") :]))


def fails(test, *args):
    with pytest.raises((AssertionError, ValueError, RuntimeError, KeyError, IndexError, TypeError)):
        test(*args)


def test_wrong_parameter_counts_fail():
    def no_qk_norms(cfg):
        out = sol.count_parameters(cfg)
        return {
            **out,
            "per_layer": out["per_layer"] - 2 * cfg["head_dim"],
            "total": out["total"] - 2 * cfg["head_dim"] * cfg["num_hidden_layers"],
        }

    def every_head_has_kv(cfg):
        return sol.count_parameters({**cfg, "num_key_value_heads": cfg["num_attention_heads"]})

    def untied_head(cfg):
        out = sol.count_parameters(cfg)
        return {**out, "total": out["total"] + out["embedding"]}

    def two_norms(cfg):
        out = sol.count_parameters(cfg)
        return {
            **out,
            "per_layer": out["per_layer"] - 2 * cfg["hidden_size"],
            "total": out["total"] - 2 * cfg["hidden_size"] * cfg["num_hidden_layers"],
        }

    for wrong in (no_qk_norms, every_head_has_kv, untied_head, two_norms):
        fails(lesson_tests.test_count_parameters, wrong)


def test_wrong_kv_caches_fail():
    fails(
        lesson_tests.test_kv_cache_bytes,
        lambda cfg, n, b, v: sol.kv_cache_bytes(
            {**cfg, "layer_types": ["full_attention"] * len(cfg["layer_types"])}, n, b, v
        ),
    )
    fails(
        lesson_tests.test_kv_cache_bytes, lambda cfg, n, b, v: sol.kv_cache_bytes(cfg, n, 1, v)
    )  # forgets the batch
    fails(
        lesson_tests.test_kv_cache_bytes, lambda cfg, n, b, v: sol.kv_cache_bytes(cfg, n, b, v) / 2
    )  # keys only

    def window_even_when_short(cfg, n, b, v):
        per_token = 2 * cfg["num_key_value_heads"] * cfg["head_dim"] * v
        return (
            b
            * sum(n if k == "full_attention" else cfg["sliding_window"] for k in cfg["layer_types"])
            * per_token
        )

    fails(lesson_tests.test_kv_cache_bytes, window_even_when_short)


def test_cache_quiz_same_total_tokens_but_twice_as_many_windows():
    # Read the actual Q1 inputs without loading the models in the rest of the quiz cell.
    master = sol.root_dir / "infrastructure/chapters/chapter1_transformer_interp/master_1_6.py"
    (q1,) = [
        node.value
        for node in ast.parse(master.read_text()).body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "q1"
    ]
    assert isinstance(q1, ast.BinOp) and isinstance(q1.left, ast.Call)
    tokens, batch, width = map(ast.literal_eval, q1.left.args[1:])
    assert tokens * batch == 8192 * 4 and width == 2

    original = sol.kv_cache_bytes(sol.utils.GEMMA_3_1B, 8192, 4, 2)
    split = sol.kv_cache_bytes(sol.utils.GEMMA_3_1B, tokens, batch, width)
    # Full attention retains the same tokens. Each of 22 sliding layers adds four windows.
    assert split - original == 4 * 22 * 512 * 1024
    assert split == 226_492_416


def test_wrong_estimates_fail():
    def kv_in_weight_precision(cfg, n, b, bits, compute, mask_bytes=0):
        out = sol.estimate_inference_memory(cfg, n, b, bits, compute, mask_bytes)
        kv = sol.kv_cache_bytes(cfg, n, b, bits / 8) / 1e9
        return {**out, "kv_cache": kv, "total": out["total"] - out["kv_cache"] + kv}

    def quantizes_the_embedding(cfg, n, b, bits, compute, mask_bytes=0):
        out = sol.estimate_inference_memory(cfg, n, b, bits, compute, mask_bytes)
        counts = sol.count_parameters(cfg)
        w = counts["total"] * bits / 8 / 1e9 if bits < 16 else out["weights"]
        return {**out, "weights": w, "total": out["total"] - out["weights"] + w}

    def no_scales(cfg, n, b, bits, compute, mask_bytes=0):
        out = sol.estimate_inference_memory(cfg, n, b, bits, compute, mask_bytes)
        if bits != 4:
            return out
        extra = (
            (sol.count_parameters(cfg)["total"] - sol.count_parameters(cfg)["embedding"])
            * 4
            / 64
            / 1e9
        )
        return {**out, "weights": out["weights"] - extra, "total": out["total"] - extra}

    def ignores_masks(cfg, n, b, bits, compute, mask_bytes=0):
        return sol.estimate_inference_memory(cfg, n, b, bits, compute, 0)

    def layers_only(cfg, n, b, bits, compute, mask_bytes=0):
        out = sol.estimate_inference_memory(cfg, n, b, bits, compute, mask_bytes)
        emb = sol.count_parameters(cfg)["embedding"] * compute / 1e9
        return {**out, "weights": out["weights"] - emb, "total": out["total"] - emb}

    for wrong in (
        kv_in_weight_precision,
        quantizes_the_embedding,
        no_scales,
        ignores_masks,
        layers_only,
    ):
        fails(lesson_tests.test_estimate_inference_memory, wrong)


@pytest.mark.skipif(not t.cuda.is_available(), reason="needs a GPU")
def test_wrong_peak_measurements_fail():
    def no_baseline(fn):
        t.cuda.synchronize()
        t.cuda.reset_peak_memory_stats()
        result = fn()
        t.cuda.synchronize()
        return result, t.cuda.max_memory_allocated() / 1e9

    def no_reset(fn):
        before = t.cuda.memory_allocated()
        result = fn()
        t.cuda.synchronize()
        return result, (t.cuda.max_memory_allocated() - before) / 1e9

    def current_not_peak(fn):
        before = t.cuda.memory_allocated()
        result = fn()
        t.cuda.synchronize()
        return result, (t.cuda.memory_allocated() - before) / 1e9

    for wrong in (no_baseline, no_reset, current_not_peak):
        fails(lesson_tests.test_measure_peak_memory, wrong)


def test_wrong_agreements_fail():
    def top1_of_a_in_topk_of_b(a, b, k=1):
        return (b.topk(k, -1).indices == a.argmax(-1, keepdim=True)).any(-1).float().mean().item()

    def positionwise(a, b, k=1):
        return (a.topk(k, -1).indices == b.topk(k, -1).indices).float().mean().item()

    for wrong in (top1_of_a_in_topk_of_b, positionwise):
        fails(lesson_tests.test_topk_agreement, wrong)


def test_wrong_kl_fails():
    def float32_probabilities(p, q):
        pp, qq = p.softmax(-1), q.softmax(-1)
        return (pp * (pp.log() - qq.log())).sum(-1).mean().item()

    def reversed_direction(p, q):
        return sol.mean_kl_divergence(q, p)

    def sum_over_positions(p, q):
        return sol.mean_kl_divergence(p, q) * p[..., 0].numel()

    def float32_log_softmax(p, q):
        lp, lq = p.log_softmax(-1), q.log_softmax(-1)
        return (lp.exp() * (lp - lq)).sum(-1).mean().item()

    for wrong in (
        float32_probabilities,
        reversed_direction,
        sum_over_positions,
        float32_log_softmax,
    ):
        fails(lesson_tests.test_mean_kl_divergence, wrong)


def test_wrong_compare_logits_fail():
    def raw_only(a, b):
        out = sol.compare_logits(a, b)
        return {**out, "max_abs_logprob": out["max_abs_logit"]}

    def kl_reversed(a, b):
        out = sol.compare_logits(a, b)
        return {**out, "top1": sol.topk_agreement(a, b, 2)}

    for wrong in (raw_only, kl_reversed):
        fails(lesson_tests.test_compare_logits, wrong)


def test_wrong_layerwise_parity_fails():
    def never_centres(a, b, center):
        return sol.layerwise_parity(a, b, False)

    def relative_to_b(a, b, center):
        return [(x - y).double().norm().item() / y.double().norm().item() for x, y in zip(a, b)]

    def absolute(a, b, center):
        return [(x - y).double().norm().item() for x, y in zip(a, b)]

    for wrong in (never_centres, relative_to_b, absolute):
        fails(lesson_tests.test_layerwise_parity, wrong)


def test_wrong_generation_checks_fail():
    def ignores_length(a, b):
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return False, i
        return True, None

    fails(lesson_tests.test_generations_equal, ignores_length)
    fails(lesson_tests.test_generations_equal, lambda a, b: (a == b, None))


def test_wrong_seeding_and_reruns_fail():
    def no_numpy(seed):
        random.seed(seed)
        t.manual_seed(seed)

    def no_torch(seed):
        random.seed(seed)
        np.random.seed(seed)

    def no_python(seed):
        np.random.seed(seed)
        t.manual_seed(seed)

    for wrong in (no_numpy, no_torch, no_python):
        fails(lesson_tests.test_seed_everything, wrong)

    def ignores_flag(fn, deterministic):
        first, second = fn(), fn()
        return (first.double() - second.double()).abs().max().item()

    def never_restores(fn, deterministic):
        t.use_deterministic_algorithms(deterministic)
        first, second = fn(), fn()
        return (first.double() - second.double()).abs().max().item()

    def returns_a_bool(fn, deterministic):
        return bool(sol.run_twice(fn, deterministic) == 0)

    def always_deterministic_restores_false(fn, deterministic):
        t.use_deterministic_algorithms(deterministic)
        first, second = fn(), fn()
        t.use_deterministic_algorithms(False)
        return (first.double() - second.double()).abs().max().item()

    try:
        for wrong in (
            ignores_flag,
            never_restores,
            returns_a_bool,
            always_deterministic_restores_false,
        ):
            fails(lesson_tests.test_run_twice, wrong)
    finally:
        t.use_deterministic_algorithms(False)


def test_wrong_loaders_fail():
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    def load(bits, device, from_pretrained, mutate):
        kwargs = {"revision": "x", "device_map": {"": device}}
        correct = sol.load_quantized(
            "m",
            "x",
            bits,
            device,
            lambda mid, **kw: type("M", (), {"eval": lambda self: self, "kw": kw})(),
        )
        kwargs.update(correct.kw)
        mutate(bits, kwargs)
        return from_pretrained("m", **kwargs).eval()

    def make(mutate):
        return (
            lambda model_id, revision, bits, device, from_pretrained=AutoModelForCausalLM.from_pretrained: (
                load(bits, device, from_pretrained, mutate)
            )
        )

    def fp4(bits, kw):
        if bits == 4:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="fp4", bnb_4bit_compute_dtype=t.bfloat16
            )

    def float32_compute(bits, kw):
        if bits == 4:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4"
            )

    def no_revision(bits, kw):
        kw.pop("revision")

    def fp16_not_bf16(bits, kw):
        kw["dtype"] = t.float16 if bits == 16 else kw["dtype"]

    def eight_bit_as_four(bits, kw):
        if bits == 8:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=t.bfloat16
            )

    def no_device_map(bits, kw):
        kw.pop("device_map")

    for wrong in (
        fp4,
        float32_compute,
        no_revision,
        fp16_not_bf16,
        eight_bit_as_four,
        no_device_map,
    ):
        fails(lesson_tests.test_load_quantized, make(wrong))

    def accepts_any_bits(model_id, revision, bits, device, from_pretrained=None):
        return sol.load_quantized(
            model_id, revision, bits if bits in (32, 16, 8, 4) else 16, device, from_pretrained
        )

    fails(lesson_tests.test_load_quantized, accepts_any_bits)


def test_wrong_drift_measures_fail():
    def ratio_of_sums(ref, states, mask):
        r, s = ref.double(), states.double()
        return (s - r).norm(dim=-1)[:, mask].sum(-1) / r.norm(dim=-1)[:, mask].sum(-1)

    def relative_to_other(ref, states, mask):
        r, s = ref.double(), states.double()
        return ((s - r).norm(dim=-1)[:, mask] / s.norm(dim=-1)[:, mask]).mean(-1)

    def ignores_mask(ref, states, mask):
        return sol.layer_relative_error(ref, states, t.ones_like(mask))

    def absolute_error(ref, states, mask):
        return (states.double() - ref.double()).norm(dim=-1)[:, mask].mean(-1)

    for wrong in (ratio_of_sums, relative_to_other, ignores_mask, absolute_error):
        fails(lesson_tests.test_layer_relative_error, wrong)


def test_wrong_feature_agreement_fails():
    def counts_zeros(a, b, k):
        ia, ib = a.topk(k, -1).indices, b.topk(k, -1).indices
        shared = (ia[..., :, None] == ib[..., None, :]).any(-1).sum(-1).float() / k
        return {**sol.feature_agreement(a, b, k), "overlap": shared.mean().item()}

    def counts_empty_positions(a, b, k):
        out = sol.feature_agreement(a, b, k)
        on_a = a.topk(k, -1).values > 0
        return {**out, "overlap": out["overlap"] * on_a.any(-1).float().mean().item()}

    def jaccard(a, b, k):
        def on(x):
            top = x.topk(k, -1)
            return t.zeros_like(x, dtype=t.bool).scatter_(-1, top.indices, top.values > 0)

        oa, ob = on(a), on(b)
        union = (oa | ob).sum(-1)
        keep = union > 0
        return {
            **sol.feature_agreement(a, b, k),
            "overlap": ((oa & ob).sum(-1)[keep] / union[keep]).mean().item(),
        }

    def covariance_not_correlation(a, b, k):
        out = sol.feature_agreement(a, b, k)
        da, db = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
        return {**out, "correlation": (da * db).sum(-1).mean().item()}

    for wrong in (counts_zeros, counts_empty_positions, jaccard, covariance_not_correlation):
        fails(lesson_tests.test_feature_agreement, wrong)


def test_wrong_stores_fail():
    import hashlib

    def ignores_shape(tokens):
        return hashlib.sha256(tokens.cpu().to(t.int64).numpy().tobytes()).hexdigest()[:16]

    def raw_dtype_bytes(tokens):
        digest = hashlib.sha256(str(tuple(tokens.shape)).encode())
        digest.update(tokens.cpu().numpy().tobytes())
        return digest.hexdigest()[:16]

    fails(lesson_tests.test_prompt_hash, ignores_shape)
    fails(lesson_tests.test_prompt_hash, raw_dtype_bytes)
    fails(lesson_tests.test_prompt_hash, lambda tokens: hashlib.sha256(b"same").hexdigest())

    class NoCheck(sol.DiskActivationStore):
        def load(self, name, expected):
            return super().load(name, {})

    class ChecksOnlyModel(sol.DiskActivationStore):
        def load(self, name, expected):
            return super().load(name, {k: v for k, v in expected.items() if k == "model"})

    class LossyDtype(sol.DiskActivationStore):
        def save(self, name, acts, provenance):
            super().save(name, acts.to(t.float16), provenance)

    class Float32Only(sol.DiskActivationStore):
        def load(self, name, expected):
            return super().load(name, expected).float()

    class WrongErrorType(sol.DiskActivationStore):
        def load(self, name, expected):
            try:
                return super().load(name, expected)
            except ValueError as error:
                raise KeyError(str(error)) from None

    class LoosePath(sol.DiskActivationStore):
        def load(self, name, expected):
            return super().load(name, {k: v for k, v in expected.items() if k != "layer"})

    for wrong in (NoCheck, ChecksOnlyModel, LossyDtype, Float32Only, WrongErrorType, LoosePath):
        fails(lesson_tests.test_disk_activation_store, wrong)
