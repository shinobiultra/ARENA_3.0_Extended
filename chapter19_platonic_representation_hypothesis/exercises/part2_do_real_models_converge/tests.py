"""Tests for [19.2] Do Real Models Converge? Tiny random models and Pythia's tokenizer (downloaded once, a few MB): seconds on a CPU."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch as t
from PIL import Image
from transformers import AutoImageProcessor, Dinov2Config, Dinov2Model, GPTNeoXConfig, GPTNeoXForCausalLM

from chapter19_platonic_representation_hypothesis.exercises.part2_do_real_models_converge import utils
from chapter19_platonic_representation_hypothesis.exercises.prh_tools import debiased_cka, mutual_knn

CAPTIONS = [
    "A cat.",
    "Poolbeg generating station after being closed down",
    "Figure 2 of Paper. Pseudorhabdosynochus sulamericanus from Hyporthodus haifensis. (A) composite, ventral view",
    "Grundig Satellit400 solid-state, digital shortwave receiver, c.1986",
    "Mount Fuji",
    "The old bridge over the river at dawn, seen from the north bank.",
    "Cafe",
]
TEXTS = ["The quick brown fox jumps over the lazy dog. " * 3, "Plain ASCII text, nothing else.", "Numbers 12345 and symbols #!? too."]


@lru_cache(maxsize=None)
def _tokenizer():
    return utils._pythia_tokenizer(*utils.PYTHIA_LADDER["70m"][:2])


@lru_cache(maxsize=None)
def _tiny_lm():
    t.manual_seed(0)
    config = GPTNeoXConfig(vocab_size=50304, hidden_size=32, num_hidden_layers=3, num_attention_heads=2, intermediate_size=64, max_position_embeddings=256)
    return GPTNeoXForCausalLM(config).eval()


def _images(n: int, seed: int = 0) -> list[Image.Image]:
    rng = np.random.default_rng(seed)
    sizes = [(300, 200), (180, 260), (224, 224), (400, 330)]
    return [Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)) for h, w in (sizes[i % 4] for i in range(n))]


@lru_cache(maxsize=None)
def _dino():
    t.manual_seed(0)
    config = Dinov2Config(hidden_size=32, num_hidden_layers=3, num_attention_heads=2, patch_size=14, image_size=224)
    return Dinov2Model(config).eval(), AutoImageProcessor.from_pretrained(utils.DINOV2[0], revision=utils.DINOV2[1])


def _close(a: t.Tensor, b: t.Tensor, tol: float = 1e-5) -> bool:
    return a.shape == b.shape and (a - b).abs().max().item() < tol


def test_extract_language_features(fn):
    model, tok = _tiny_lm(), _tokenizer()
    got = fn(model, tok, CAPTIONS, batch_size=3)
    assert got.shape == (4, len(CAPTIONS), 32), f"expected [layers + 1, n, d] = {(4, len(CAPTIONS), 32)}, got {tuple(got.shape)}"
    assert got.dtype == t.float32 and got.device.type == "cpu", "return float32 on the CPU"
    with t.no_grad():
        for i, caption in enumerate(CAPTIONS):  # oracle: each caption alone, so there is no padding at all
            enc = tok([caption], return_tensors="pt")
            alone = t.stack([h[0].mean(0) for h in model(**enc, output_hidden_states=True).hidden_states])
            assert _close(got[:, i], alone), f"caption {i}: the mean over its real tokens differs from running it alone (pad tokens must be masked out)"
    assert _close(got, fn(model, tok, CAPTIONS, batch_size=64)), "the result must not depend on the batch size"
    print("All tests in `test_extract_language_features` passed!")


def test_extract_vision_features(fn):
    model, processor = _dino()
    images = _images(5)
    got = fn(model, processor, images, batch_size=2)
    assert got.shape == (4, 5, 32), f"expected [layers + 1, n, d] = (4, 5, 32), got {tuple(got.shape)}"
    assert got.dtype == t.float32 and got.device.type == "cpu", "return float32 on the CPU"
    with t.no_grad():
        for i, image in enumerate(images):  # oracle: one image at a time, class token of every hidden state
            pixels = processor(images=[image], return_tensors="pt")["pixel_values"]
            alone = t.stack([h[0, 0] for h in model(pixel_values=pixels, output_hidden_states=True).hidden_states])
            assert _close(got[:, i], alone), f"image {i}: expected the class token (position 0) of every hidden state"
    print("All tests in `test_extract_vision_features` passed!")


class _ConstantLM(t.nn.Module):
    """A language model that predicts every token with the same logits: its bits per token are log2(vocab) exactly."""

    def __init__(self, vocab: int):
        super().__init__()
        self.vocab, self.anchor = vocab, t.nn.Parameter(t.zeros(1))

    def forward(self, input_ids, attention_mask=None):
        class Out:
            logits = t.zeros(*input_ids.shape, self.vocab)

        return Out


def test_bits_per_byte(fn):
    tok, model = _tokenizer(), _tiny_lm()
    got = fn(model, tok, TEXTS, max_tokens=24)
    nats, n_bytes = 0.0, 0
    with t.no_grad():  # oracle: one text at a time, an explicit loop over positions
        for text in TEXTS:
            ids = tok(text, return_tensors="pt", truncation=True, max_length=24)["input_ids"]
            logp = model(input_ids=ids).logits[0].float().log_softmax(-1)
            for j in range(1, ids.shape[1]):
                nats -= logp[j - 1, ids[0, j]].item()
            n_bytes += len(tok.decode(ids[0, 1:]).encode())  # ASCII texts: the bytes of the tokens after the first
    want = nats / math.log(2) / n_bytes
    assert abs(got - want) < 1e-4, f"bits per byte {got:.5f}, expected {want:.5f} (count predicted tokens only; divide by the bytes they spell)"
    vocab = 50304
    got = fn(_ConstantLM(vocab), tok, TEXTS, max_tokens=24)
    ids = [tok(x, truncation=True, max_length=24)["input_ids"] for x in TEXTS]
    want = math.log2(vocab) * sum(len(i) - 1 for i in ids) / sum(len(tok.decode(i[1:]).encode()) for i in ids)
    assert abs(got - want) < 1e-4, f"constant logits: expected log2(vocab) x predicted tokens / bytes = {want:.4f}, got {got:.4f}"
    assert abs(fn(model, tok, TEXTS, max_tokens=24, **({"batch_size": 1})) - fn(model, tok, TEXTS, max_tokens=24)) < 1e-4, "the result must not depend on the batch size"
    print("All tests in `test_bits_per_byte` passed!")


def test_debiased_cka_grid(fn):
    g = t.Generator().manual_seed(1)
    As, Bs = t.randn(3, 40, 16, generator=g), t.randn(4, 40, 24, generator=g)
    Bs[1] = As[2] @ t.randn(16, 24, generator=g) + 0.3 * Bs[1]  # one genuinely related pair
    got = fn(As, Bs)
    assert got.shape == (3, 4) and got.dtype == t.float64, f"expected a float64 [3, 4] grid, got {tuple(got.shape)} {got.dtype}"
    for a in range(3):
        for b in range(4):
            want = debiased_cka(As[a], Bs[b])
            assert abs(got[a, b] - want) < 1e-9, f"layers ({a}, {b}): {got[a, b]:.6f} but debiased_cka gives {want:.6f} (zero the Gram diagonals before anything else)"
    assert got[2, 1] == got.max(), "the planted pair (2, 1) should be the largest"
    print("All tests in `test_debiased_cka_grid` passed!")


def test_per_item_mutual_knn(fn):
    g = t.Generator().manual_seed(2)
    X = t.randn(60, 8, generator=g)
    Y = X + 0.8 * t.randn(60, 8, generator=g)
    k = 5
    got = fn(X, Y, k)
    assert got.shape == (60,), f"expected one value per example, got {tuple(got.shape)}"
    xn, yn = X.numpy() / np.linalg.norm(X.numpy(), axis=1, keepdims=True), Y.numpy() / np.linalg.norm(Y.numpy(), axis=1, keepdims=True)
    for i in range(60):  # oracle: python sets
        top_x = [j for j in np.argsort(-(xn @ xn[i])) if j != i][:k]
        top_y = [j for j in np.argsort(-(yn @ yn[i])) if j != i][:k]
        assert abs(got[i] - len(set(top_x) & set(top_y)) / k) < 1e-9, f"example {i}: the shared fraction of the {k} neighbours is wrong"
    assert abs(got.mean() - mutual_knn(X, Y, k)) < 1e-9, "the mean over examples must equal mutual_knn"
    print("All tests in `test_per_item_mutual_knn` passed!")


def test_bootstrap_over_items(fn):
    x = t.randn(200, generator=t.Generator().manual_seed(3), dtype=t.float64) + 0.5
    low, high = fn(x, 400, 0)
    assert (low, high) == fn(x, 400, 0), "the same seed must give the same interval"
    assert low < x.mean() < high, "the interval must contain the sample mean"
    expected_half_width = 1.96 * x.std().item() / math.sqrt(200)
    assert 0.8 * expected_half_width < (high - low) / 2 < 1.2 * expected_half_width, f"half-width {(high - low) / 2:.4f}, expected about {expected_half_width:.4f}"
    flat = fn(t.full((50,), 0.25), 100, 0)
    assert flat == (0.25, 0.25), "a constant sample has a zero-width interval"
    wide = fn(x, 400, 0, alpha=0.5)
    assert wide[1] - wide[0] < high - low, "a larger alpha must give a narrower interval"
    covered = 0
    for rep in range(300):  # coverage of the true mean 0.5 over fresh samples
        sample = t.randn(60, generator=t.Generator().manual_seed(1000 + rep), dtype=t.float64) + 0.5
        lo, hi = fn(sample, 200, rep)
        covered += lo <= 0.5 <= hi
    assert 0.90 <= covered / 300 <= 0.99, f"a 95% interval covered the true mean in {covered / 300:.0%} of 300 samples"
    print("All tests in `test_bootstrap_over_items` passed!")


def test_claims(claims: dict) -> None:
    assert set(claims) >= {"C1", "C3", "C4"}, f"write C1, C3 and C4, got {sorted(claims)}"
    for name in ("C1", "C3", "C4"):
        for field in ("claim", "source", "test", "refuted_if"):
            value = str(claims[name].get(field, ""))
            assert len(value.split()) >= 3 and "..." not in value, f"{name}: write a real sentence for `{field}`"
        assert "http" in claims[name]["source"], f"{name}: the source should be a link, with its section"
    print("All tests in `test_claims` passed!")


def test_predictions(predictions: dict, verdict_rule: str, log) -> None:
    keys = {"raw_1.4b", "calibrated_1.4b", "calibrated_clip", "rise_70m_to_1.4b"}
    assert set(predictions) == keys, f"predict exactly {sorted(keys)}"
    for key, interval in predictions.items():
        low, high = interval
        assert isinstance(low, (int, float)) and isinstance(high, (int, float)) and low < high, f"{key}: an interval is (low, high) with low < high"
        assert -1 <= low and high <= 1, f"{key}: alignment scores live between -1 and 1"
    assert len(verdict_rule.split()) >= 10 and "..." not in verdict_rule, "write the verdict rule in a sentence or two"
    assert "registered" in log.stages(), "log the predictions and the rule with log.add('registered', ...) before any run"
    print("All tests in `test_predictions` passed!")
