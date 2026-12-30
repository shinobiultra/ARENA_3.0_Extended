"""Independent fixtures for [1.6]; each test is passed the learner's function. Everything runs in seconds, on a CPU, with no downloads."""

import random
import tempfile
from pathlib import Path

import numpy as np
import torch as t

GEMMA_1B = dict(
    vocab_size=262144, hidden_size=1152, intermediate_size=6912, num_hidden_layers=26, num_attention_heads=4,
    num_key_value_heads=1, head_dim=256, sliding_window=512,
    layer_types=["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(26)],
)
TINY = dict(
    vocab_size=100, hidden_size=16, intermediate_size=40, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
    head_dim=8, sliding_window=3, layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
)
GEMMA_30B_LIKE = dict(
    vocab_size=262144, hidden_size=5120, intermediate_size=20480, num_hidden_layers=60, num_attention_heads=32, num_key_value_heads=16,
    head_dim=128, sliding_window=1024, layer_types=["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(60)],
)


def _real_counts(cfg: dict) -> tuple[int, int, int]:
    """Parameters of a real Gemma 3 model built from `cfg` on the meta device (no memory): embedding, layer 0, total."""
    from transformers import AutoModelForCausalLM, Gemma3TextConfig

    fields = {k: v for k, v in cfg.items() if k != "layer_types"}
    with t.device("meta"):
        model = AutoModelForCausalLM.from_config(Gemma3TextConfig(query_pre_attn_scalar=cfg["head_dim"], **fields))
    layer0 = sum(p.numel() for p in model.model.layers[0].parameters())
    return model.model.embed_tokens.weight.numel(), layer0, sum(p.numel() for p in model.parameters())


def test_count_parameters(fn):
    for cfg in (TINY, GEMMA_1B):
        embedding, layer0, total = _real_counts(cfg)
        got = fn(cfg)
        assert got["embedding"] == embedding, f"embedding: expected {embedding:,}, got {got['embedding']:,}"
        assert got["per_layer"] == layer0, f"one layer: expected {layer0:,}, got {got['per_layer']:,} (queries, keys and values, the output projection, the query and key norms, three MLP matrices and four norms)"
        assert got["total"] == total, f"total: expected {total:,}, got {got['total']:,} (the output head is tied to the embedding; add the final norm)"
    assert fn(GEMMA_1B)["total"] == 999_885_952
    print("All tests in test_count_parameters passed!")


def test_kv_cache_bytes(fn):
    # TINY: 4 layers (3 sliding with a window of 3, 1 full), 2 KV heads of 8 values: 64 bytes per token and layer in bf16 (a key and a value)
    assert fn(TINY, 5, 1, 2) == (3 * 3 + 5) * 64, "5 tokens: the 3 sliding layers remember 3 each, the full layer 5"
    assert fn(TINY, 2, 1, 2) == (3 * 2 + 2) * 64, "a prompt shorter than the window is remembered whole by every layer"
    assert fn(TINY, 5, 3, 2) == 3 * fn(TINY, 5, 1, 2), "the cache is per prompt"
    assert fn(TINY, 5, 1, 4) == 2 * fn(TINY, 5, 1, 2), "twice the bytes per value, twice the cache"
    assert fn(GEMMA_1B, 8192, 4, 2) == (4 * 8192 + 22 * 512) * 1024 * 4
    assert fn({**TINY, "layer_types": ["full_attention"] * 4}, 5, 1, 2) == 4 * 5 * 64
    print("All tests in test_kv_cache_bytes passed!")


def test_estimate_inference_memory(fn):
    gb = 1e9
    # bf16: the weights are 2 bytes per parameter; the KV cache and the three MLP buffers per token are in bf16 too
    got = fn(GEMMA_1B, 2048, 1, 16, 2)
    assert abs(got["weights"] - 999_885_952 * 2 / gb) < 1e-6, f"bf16 weights: expected {999_885_952 * 2 / gb:.4f} GB, got {got['weights']:.4f}"
    assert abs(got["kv_cache"] - (4 * 2048 + 22 * 512) * 1024 / gb) < 1e-6, "KV cache: use your kv_cache_bytes"
    assert abs(got["activations"] - 3 * 2048 * 6912 * 2 / gb) < 1e-6, f"working memory without masks: expected {3 * 2048 * 6912 * 2 / gb:.4f} GB, got {got['activations']:.4f}"
    assert abs(got["total"] - (got["weights"] + got["kv_cache"] + got["activations"])) < 1e-9, "total is the sum of the three parts"
    masked = fn(GEMMA_1B, 2048, 2, 16, 2, mask_bytes=4)
    assert abs(masked["activations"] - (3 * 2 * 2048 * 6912 * 2 + 4 * 2 * 2048**2) / gb) < 1e-6, "mask_bytes bytes for each pair of positions of each prompt"
    # a quantized model keeps its embedding in bf16 and its KV cache and working memory in bf16
    embedding, other = 301_989_888, 999_885_952 - 301_989_888
    int8, nf4 = fn(GEMMA_1B, 2048, 1, 8, 2), fn(GEMMA_1B, 2048, 1, 4, 2)
    assert abs(int8["weights"] - (embedding * 2 + other * 1) / gb) < 1e-6, f"int8 weights: expected {(embedding * 2 + other) / gb:.4f} GB (embedding in bf16), got {int8['weights']:.4f}"
    assert abs(nf4["weights"] - (embedding * 2 + other * (0.5 + 4 / 64)) / gb) < 1e-6, f"4-bit weights: expected {(embedding * 2 + other * 0.5625) / gb:.4f} GB (embedding in bf16, a float32 scale per 64 weights), got {nf4['weights']:.4f}"
    assert nf4["kv_cache"] == got["kv_cache"] and nf4["activations"] == got["activations"], "a 4-bit model still computes its keys, values and hidden layers in bf16"
    fp32 = fn(GEMMA_1B, 2048, 1, 32, 4)
    assert abs(fp32["weights"] - 999_885_952 * 4 / gb) < 1e-6 and abs(fp32["kv_cache"] - 2 * got["kv_cache"]) < 1e-9, "fp32 is 4 bytes everywhere"
    # a control that should not fit
    assert fn(GEMMA_30B_LIKE, 2048, 1, 16, 2)["total"] > 24, "a 30B-parameter model in bf16 cannot fit on a 24 GB GPU"
    print("All tests in test_estimate_inference_memory passed!")


def test_measure_peak_memory(fn):
    if not t.cuda.is_available():
        print("test_measure_peak_memory needs a GPU: skipped")
        return
    hold = t.empty(400_000_000, dtype=t.uint8, device="cuda")  # 0.4 GB that was already there
    keep = []

    def work():
        temp = t.empty(100_000_000, dtype=t.uint8, device="cuda")  # 0.1 GB, freed before the call returns
        del temp
        keep.append(t.zeros(50_000_000, dtype=t.uint8, device="cuda"))  # 0.05 GB that stays
        return "done"

    result, peak = fn(work)
    assert result == "done", "return the function's result and the peak"
    assert 0.1 <= peak < 0.12, f"the call needed a peak of about 0.1 GB above what was there before; got {peak:.3f} GB (did you subtract the 0.4 GB already allocated?)"
    _, quiet = fn(lambda: 1)
    assert quiet < 0.01, f"a call that allocates nothing has a peak of about 0, got {quiet:.3f} GB (reset the peak counter first)"
    del hold, keep
    t.cuda.empty_cache()
    print("All tests in test_measure_peak_memory passed!")


def test_topk_agreement(fn):
    a = t.tensor([[3.0, 2.0, 1.0, 0.0]])
    b = t.tensor([[3.0, 1.0, 2.0, 0.0]])
    assert fn(a, b, 1) == 1.0, "same favourite token"
    assert fn(a, b, 2) == 0.5, "top-2 sets {0, 1} and {0, 2} share one token"
    assert fn(a, b, 3) == 1.0, "top-3 sets are the same, in a different order"
    assert fn(a, t.tensor([[0.0, 1.0, 2.0, 3.0]]), 1) == 0.0
    x = t.stack([a, t.tensor([[0.0, 1.0, 2.0, 3.0]])])  # shape (2, 1, 4): a batch of two positions
    y = t.stack([a, a])
    assert fn(x, y, 1) == 0.5, "average over positions, whatever the leading axes"
    rng = t.Generator().manual_seed(0)
    r = t.randn(6, 5, 30, generator=rng)
    assert fn(r, r, 5) == 1.0 and fn(r, r, 1) == 1.0
    assert fn(r, r + 100.0, 5) == 1.0, "a shift of all logits changes no ranking"
    print("All tests in test_topk_agreement passed!")


def test_mean_kl_divergence(fn):
    p = t.log(t.tensor([[0.9, 0.1]]))
    q = t.zeros(1, 2)  # uniform
    assert abs(fn(p, q) - (0.9 * np.log(1.8) + 0.1 * np.log(0.2))) < 1e-6, "KL(p || uniform) for p = (0.9, 0.1) is 0.368"
    assert abs(fn(q, p) - (0.5 * np.log(0.5 / 0.9) + 0.5 * np.log(0.5 / 0.1))) < 1e-6, "the direction matters: KL(uniform || p) is 0.511"
    assert abs(fn(p + 7.0, q - 3.0) - fn(p, q)) < 1e-6, "adding a constant to a position's logits changes nothing"
    rng = t.Generator().manual_seed(0)
    logits = t.randn(40, 1000, generator=rng) * 5
    assert fn(logits, logits) == 0.0, "KL(p || p) is exactly 0"
    assert fn(logits * 20, logits * 20) == 0.0, "even with huge logits"
    for _ in range(20):
        nearby = logits + 1e-5 * t.randn(40, 1000, generator=rng)
        assert fn(logits, nearby) >= 0.0, "KL is never negative: compute it from log-probabilities, in float64"
    both = t.stack([p, q])[:, 0]
    assert abs(fn(both, t.stack([q, q])[:, 0]) - fn(p, q) / 2) < 1e-6, "mean over positions (KL of the uniform against itself is 0)"
    print("All tests in test_mean_kl_divergence passed!")


def test_compare_logits(fn):
    rng = t.Generator().manual_seed(1)
    a = t.randn(4, 10, 50, generator=rng)
    got = fn(a, a + 5.0)
    assert set(got) == {"max_abs_logit", "max_abs_logprob", "top1", "kl"}, f"expected the four keys, got {sorted(got)}"
    assert abs(got["max_abs_logit"] - 5.0) < 1e-4, "the raw logits differ by the constant 5"
    assert got["max_abs_logprob"] < 1e-5, "after log_softmax a constant shift is invisible"
    assert got["top1"] == 1.0 and abs(got["kl"]) < 1e-9, f"identical rankings and (almost) identical probabilities: {got}"
    b = a.clone()
    b[2, 3, a[2, 3].argmax()] -= 10.0  # one position whose favourite token is no longer the favourite
    got = fn(a, b)
    assert abs(got["top1"] - 39 / 40) < 1e-6 and got["kl"] > 0 and got["max_abs_logit"] >= 10.0
    print("All tests in test_compare_logits passed!")


def test_layerwise_parity(fn):
    rng = t.Generator().manual_seed(2)
    a = [t.randn(2, 5, 8, generator=rng) for _ in range(3)]
    shifted = [x + 3.0 * t.randn(2, 5, 1, generator=rng) for x in a]  # a different constant added to every position
    assert len(fn(a, shifted, True)) == 3, "one number per layer"
    assert max(fn(a, shifted, True)) < 1e-5, "with centring, a constant shift of each vector doesn't count"
    assert min(fn(a, shifted, False)) > 0.05, "without centring it does"
    scaled = [1.1 * x for x in a]
    assert np.allclose(fn(a, scaled, False), 0.1) and np.allclose(fn(a, scaled, True), 0.1), "10% larger: relative error 0.1"
    assert np.allclose(fn(a, [2 * x for x in a], False), 1.0), "relative to the first model's norm: ||a - 2a|| / ||a|| = 1"
    assert fn(a, a, False) == [0.0, 0.0, 0.0]
    print("All tests in test_layerwise_parity passed!")


def test_generations_equal(fn):
    assert fn([1, 2, 3], [1, 2, 3]) == (True, None)
    assert fn([1, 2, 3], [1, 9, 3]) == (False, 1)
    assert fn([1, 2], [1, 2, 3]) == (False, 2), "one is a prefix of the other: they differ where the shorter one ends"
    assert fn([5], []) == (False, 0)
    assert fn([], []) == (True, None)
    print("All tests in test_generations_equal passed!")


def test_seed_everything(fn):
    def draws():
        return random.random(), float(np.random.rand()), float(t.rand(1))

    fn(3)
    first = draws()
    fn(3)
    assert draws() == first, "seeding twice with the same seed must give the same draws from Python, NumPy and PyTorch"
    fn(4)
    assert draws() != first, "a different seed must give different draws"
    if t.cuda.is_available():
        fn(3)
        on_gpu = t.rand(3, device="cuda")
        fn(3)
        assert t.equal(on_gpu, t.rand(3, device="cuda")), "seed the GPU's generators too"
    print("All tests in test_seed_everything passed!")


def test_run_twice(fn):
    seen = []

    def record():
        seen.append(t.are_deterministic_algorithms_enabled())
        return t.ones(3)

    before = t.are_deterministic_algorithms_enabled()
    assert fn(record, True) == 0.0 and seen == [True, True], "fn runs twice, with deterministic algorithms on"
    seen.clear()
    assert fn(record, False) == 0.0 and seen == [False, False], "and off, when asked"
    assert t.are_deterministic_algorithms_enabled() == before, "put the mode back the way it was"
    t.use_deterministic_algorithms(True)
    fn(record, False)
    assert t.are_deterministic_algorithms_enabled() is True, "put the mode back the way it was, whichever way that was"
    t.use_deterministic_algorithms(before)

    def boom():
        raise RuntimeError("fn failed")

    try:
        fn(boom, True)
    except RuntimeError:
        pass
    assert t.are_deterministic_algorithms_enabled() == before, "restore the mode even if fn raises"
    t.manual_seed(0)
    unseeded = fn(lambda: t.randn(5), False)
    assert isinstance(unseeded, float) and unseeded > 0, "two different draws differ; return a Python float"
    calls = iter([t.tensor([1.0], dtype=t.bfloat16), t.tensor([1.0078125], dtype=t.bfloat16)])
    assert fn(lambda: next(calls), False) == 0.0078125, "the difference of two bf16 tensors, exactly"
    print("All tests in test_run_twice passed!")


class _FakeModel:
    def eval(self):
        return self


def test_load_quantized(fn):
    import warnings

    calls = []

    def fake_from_pretrained(model_id, **kwargs):
        calls.append((model_id, kwargs))
        return _FakeModel()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for bits in (32, 16, 8, 4):
            model = fn("some/model", "abc123", bits, "cuda:0", fake_from_pretrained)
            assert isinstance(model, _FakeModel), "return the model, in eval mode"
            model_id, kw = calls[-1]
            assert model_id == "some/model" and kw["revision"] == "abc123" and kw["device_map"] == {"": "cuda:0"}, "pass the model id, the pinned revision and device_map={'': device}"
        assert calls[0][1]["dtype"] == t.float32 and "quantization_config" not in calls[0][1], "32 bits: float32, no quantization"
        assert calls[1][1]["dtype"] == t.bfloat16 and "quantization_config" not in calls[1][1], "16 bits: bfloat16, no quantization"
        eight = calls[2][1]["quantization_config"]
        assert calls[2][1]["dtype"] == t.bfloat16 and eight.load_in_8bit and not eight.load_in_4bit, "8 bits: load_in_8bit"
        four = calls[3][1]["quantization_config"]
        assert calls[3][1]["dtype"] == t.bfloat16 and four.load_in_4bit and not four.load_in_8bit, "4 bits: load_in_4bit"
        assert four.bnb_4bit_quant_type == "nf4", "use the NormalFloat type, nf4"
        assert four.bnb_4bit_compute_dtype == t.bfloat16, "compute in bfloat16: the default is float32"
        try:
            fn("some/model", "abc123", 3, "cuda:0", fake_from_pretrained)
        except ValueError:
            pass
        else:
            raise AssertionError("3 bits is not an option: raise a ValueError")
    print("All tests in test_load_quantized passed!")


def test_layer_relative_error(fn):
    ref = t.tensor([[[[3.0, 4.0], [6.0, 8.0], [100.0, 0.0]]], [[[3.0, 4.0], [6.0, 8.0], [100.0, 0.0]]]]).reshape(2, 1, 3, 2)
    states = ref.clone()
    states[0, 0, 0] += t.tensor([0.3, 0.4])  # error norm 0.5 on a reference of norm 5: 0.1
    states[0, 0, 1] += t.tensor([1.2, 1.6])  # 2 on 10: 0.2
    states[0, 0, 2] += t.tensor([0.0, 50.0])  # 50 on 100: 0.5
    mask = t.tensor([[True, True, False]])
    got = fn(ref, states, mask)
    assert got.shape == (2,), "one number per layer"
    assert np.allclose(got.numpy(), [0.15, 0.0]), f"layer 0 should average 0.1 and 0.2 over the two counted positions (0.15), layer 1 has no error; got {got.tolist()}"
    assert np.allclose(fn(ref, states, t.ones(1, 3, dtype=t.bool))[0].item(), (0.1 + 0.2 + 0.5) / 3), "with all three positions counted: the mean of the per-position errors"
    assert np.allclose(fn(ref, 2 * ref, mask).numpy(), 1.0), "relative to the reference's norm, not the other model's"
    print("All tests in test_layer_relative_error passed!")


def test_feature_agreement(fn):
    a = t.tensor([[5.0, 3.0, 2.0, 0.0]])
    same = fn(a, a, 2)
    assert same["overlap"] == 1.0 and abs(same["correlation"] - 1.0) < 1e-12, "a run against itself"
    assert fn(a, t.tensor([[5.0, 0.0, 2.0, 3.0]]), 2)["overlap"] == 0.5, "top-2 sets {0, 1} and {0, 3} share one of two"
    disjoint = fn(t.tensor([[5.0, 0.0, 0.0, 0.0]]), t.tensor([[0.0, 5.0, 0.0, 0.0]]), 3)
    assert disjoint["overlap"] == 0.0, "the two runs have different features on; the zeros that fill a top-3 are not features"
    assert fn(t.tensor([[5.0, 0.0, 0.0, 0.0]]), t.tensor([[5.0, 4.0, 0.0, 0.0]]), 3)["overlap"] == 1.0, "relative to the reference's active features: it has one, and b has it"
    two = fn(t.tensor([[0.0, 0.0, 0.0, 0.0], [5.0, 3.0, 0.0, 0.0]]), t.tensor([[1.0, 2.0, 0.0, 0.0], [5.0, 0.0, 3.0, 0.0]]), 2)
    assert two["overlap"] == 0.5, "skip positions where the reference has no active features"
    ref = t.tensor([[3.0, 0.0, 0.0, 0.0], [3.0, 1.0, 0.0, 0.0]])
    other = t.tensor([[3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 3.0, 1.0]])
    assert fn(ref, other, 2)["overlap"] == 0.5, "average the two position scores (1/1 and 0/2) with equal weight"
    rng = t.Generator().manual_seed(3)
    x, y = t.relu(t.randn(6, 30, generator=rng)), t.relu(t.randn(6, 30, generator=rng))
    want = np.mean([np.corrcoef(x[i].numpy().astype(np.float64), y[i].numpy().astype(np.float64))[0, 1] for i in range(6)])
    assert abs(fn(x, y, 5)["correlation"] - want) < 1e-6, "the correlation is Pearson's, per position, averaged"
    assert abs(fn(x, -x, 5)["correlation"] + 1.0) < 1e-9, "a vector against its negative"
    zero = fn(t.stack([x[0], t.zeros(30)]), t.stack([x[0], x[1]]), 5)
    assert abs(zero["correlation"] - 1.0) < 1e-9, "a constant vector has no correlation: don't count that position"
    print("All tests in test_feature_agreement passed!")


def test_sign_errors(fn):
    reference = t.tensor([0.5, -0.5, 0.2, -3.0, 0.1, 0.0, 0.0, 2.0])
    measured = t.tensor([0.4, 0.3, 0.0, -2.0, -0.4, 0.5, 0.0, 9.0])
    got = fn(reference, measured)
    # six real effects: 0.2 is measured as 0; -0.5 and 0.1 change sign; the two effects that are 0 in the reference have no sign to lose
    assert abs(got["zero"] - 1 / 6) < 1e-6, f"one of the six real effects is measured as exactly 0, got a share of {got['zero']:.3f} (leave out the entries where the reference is 0)"
    assert abs(got["flipped"] - 2 / 6) < 1e-6, f"two of the six real effects change sign, got a share of {got['flipped']:.3f} (an effect of exactly 0 is counted in `zero`, not here)"
    assert abs(got["largest"] - 0.5) < 1e-6, f"the largest real effect that is lost is 0.5 (its reference value, without its sign), got {got['largest']}"
    try:
        clean = fn(reference, reference * 0.9)
    except (RuntimeError, ValueError, IndexError) as error:
        raise AssertionError(f"your function stops with an error when no effect is lost: return 0 for `largest` then ({error})") from None
    assert clean["zero"] == 0 and clean["flipped"] == 0 and clean["largest"] == 0, "nothing lost: the shares and the largest lost effect are 0"
    tiny = fn(t.tensor([[1e-30, -1e-30], [1.0, 1.0]]), t.tensor([[-1e-30, -1e-30], [1.0, 0.0]]))
    assert abs(tiny["zero"] - 0.25) < 1e-6 and abs(tiny["flipped"] - 0.25) < 1e-6, "compare signs, for any shape: the product of two tiny numbers can round to 0"
    uneven = fn(t.tensor([[3.0, 1.0, 1.0], [-1.0, 0.0, 0.0]]), t.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]]))
    assert abs(uneven["zero"] - 0.25) < 1e-6 and abs(uneven["flipped"] - 0.25) < 1e-6, "every real effect counts the same: take the shares over all of them, not row by row"
    assert abs(uneven["largest"] - 3.0) < 1e-6, f"an effect of 3 is measured as exactly 0, so it is lost too: `largest` should be 3, got {uneven['largest']}"
    print("All tests in test_sign_errors passed!")


def test_precise_logit_diff(fn):
    rng = t.Generator().manual_seed(5)
    unembed = t.randn(40, 64, generator=rng) * 0.3
    hidden = t.randn(30, 64, generator=rng) * 2
    unembed[:, 0], hidden[:, 0] = -4.0, 20.0  # shifts every logit by -80
    unembed[2, 0] = -3.0  # and token 2 by a little less
    unembed, hidden = unembed.bfloat16(), hidden.bfloat16()
    want = hidden.double() @ (unembed[7].double() - unembed[3].double())
    got = fn(hidden, unembed, 7, 3)
    assert got.shape == (30,), f"one logit difference per row of `hidden`: expected shape (30,), got {tuple(got.shape)}"
    got = got.double()
    close = lambda other: t.allclose(got, other, rtol=0, atol=0.2)
    assert close(want) or not close(-want), "the sign is the wrong way round: `first` minus `second`"
    assert close(want) or not close(want - want[0]), "you subtracted row 0: return the logit difference of every row (`head_effects` subtracts the run without a patch later)"
    assert t.allclose(got, want, rtol=0, atol=1.0), "these aren't the logit differences of the two tokens, even roughly"
    error = (got - want).abs().max().item()
    assert error < 1e-3, f"off by up to {error:.3g} logits: some result was still rounded to bf16 (or fp16) on the way"
    one = fn(hidden[:1], unembed, 2, 9)
    assert one.shape == (1,), f"one row in, one logit difference out: expected shape (1,), got {tuple(one.shape)}"
    want = (hidden[:1].double() @ (unembed[2].double() - unembed[9].double())).item()
    assert abs(one.item() - want) < 1e-3, f"for another pair of tokens (2 and 9) the logit difference should be {want:.3f}, got {one.item():.3f}"
    print("All tests in test_precise_logit_diff passed!")


def test_prompt_hash(fn):
    tokens = t.arange(12).reshape(2, 6)
    h = fn(tokens)
    assert isinstance(h, str) and len(h) == 16 and int(h, 16) >= 0, "16 hexadecimal characters"
    assert fn(tokens.clone()) == h, "the same prompts, the same hash"
    assert fn(tokens.to(t.int32)) == h, "whatever integer dtype they are stored in"
    other = tokens.clone()
    other[1, 5] += 1
    assert fn(other) != h, "one token differs: a different hash"
    assert fn(tokens.reshape(3, 4)) != h, "the same ids in a different shape are different prompts"
    print("All tests in test_prompt_hash passed!")


def test_disk_activation_store(Store):
    with tempfile.TemporaryDirectory() as folder:
        store = Store(Path(folder) / "acts")
        rng = t.Generator().manual_seed(4)
        for dtype in (t.float32, t.bfloat16):
            acts = t.randn(3, 5, 4, generator=rng).to(dtype)
            provenance = {"model": "gemma", "revision": "abc", "layer": 13, "prompt_hash": "0123456789abcdef"}
            store.save(f"acts_{dtype}", acts, provenance)
            back = store.load(f"acts_{dtype}", provenance)
            assert back.dtype == dtype and t.equal(back, acts), f"a {dtype} round trip must be bit for bit, in the same dtype"
            assert store.load(f"acts_{dtype}", {}).shape == acts.shape, "no expectations: no checks"
            assert store.load(f"acts_{dtype}", {"layer": "13", "dtype": str(dtype), "shape": "(3, 5, 4)"}).shape == acts.shape, "dtype and shape are stored too, and values compare as strings"
            for key, wrong in [("model", "gpt2"), ("revision", "main"), ("layer", 7), ("prompt_hash", "ffffffffffffffff"), ("dtype", "torch.float16")]:
                try:
                    store.load(f"acts_{dtype}", {**provenance, key: wrong})
                except ValueError as error:
                    assert key in str(error), f"the error should name the key {key!r}: {error}"
                else:
                    raise AssertionError(f"loading with a different {key} must raise a ValueError")
            try:
                store.load(f"acts_{dtype}", {"precision": "int8"})
            except ValueError as error:
                assert "precision" in str(error)
            else:
                raise AssertionError("an expected key that the file doesn't have must raise a ValueError")
        try:
            store.load("nothing_here", {})
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("a missing file is a FileNotFoundError")
    print("All tests in test_disk_activation_store passed!")
