"""Tests for [19.2] Do Real Models Converge? Tiny random models and Pythia's tokenizer (downloaded once, a few MB): seconds on a CPU."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch as t
from PIL import Image
from transformers import AutoImageProcessor, Dinov2Config, Dinov2Model, GPTNeoXConfig, GPTNeoXForCausalLM
from transformers.modeling_outputs import CausalLMOutput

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


class _TestDino(Dinov2Model):
    """Check inputs before DINOv2's patch embedding silently converts them to the weight dtype."""

    def forward(self, pixel_values, *args, **kwargs):
        assert pixel_values.dtype == self.dtype, (
            f"the processor returned {pixel_values.dtype} but this model uses {self.dtype}. "
            "Cast pixel_values to the model's dtype before the forward pass."
        )
        return super().forward(pixel_values, *args, **kwargs)


@lru_cache(maxsize=None)
def _dino():
    t.manual_seed(0)
    config = Dinov2Config(hidden_size=32, num_hidden_layers=3, num_attention_heads=2, patch_size=14, image_size=224)
    return _TestDino(config).double().eval(), AutoImageProcessor.from_pretrained(utils.DINOV2[0], revision=utils.DINOV2[1])


def _close(a: t.Tensor, b: t.Tensor, tol: float = 1e-5) -> bool:
    return a.shape == b.shape and (a - b).abs().max().item() < tol


def test_extract_language_features(fn):
    model, tok = _tiny_lm(), _tokenizer()
    # The same token ID is a real end-of-text marker and, in this very row, padding.
    captions = [*CAPTIONS[:3], "Poolbeg" + tok.eos_token, *CAPTIONS[3:]]
    got = fn(model, tok, captions, batch_size=3)
    assert got.shape == (4, len(captions), 32), f"expected [layers + 1, n, d] = {(4, len(captions), 32)}, got {tuple(got.shape)}"
    assert got.dtype == t.float32 and got.device.type == "cpu", "return float32 on the CPU"
    with t.no_grad():
        for i, caption in enumerate(captions):  # oracle: each caption alone, so there is no padding at all
            enc = tok([caption], return_tensors="pt")
            alone = t.stack([h[0].mean(0) for h in model(**enc, output_hidden_states=True).hidden_states])
            assert _close(got[:, i], alone), (
                f"caption {i} ({caption!r}): the pooled features differ from running it alone. "
                "Use attention_mask to keep real tokens, including an end-of-text marker whose ID also pads the batch."
            )
    assert _close(got, fn(model, tok, captions, batch_size=64)), "the result must not depend on the batch size"
    short = fn(model, tok, CAPTIONS, batch_size=3, max_length=4)
    ids = tok(CAPTIONS[2], truncation=True, max_length=4, return_tensors="pt")
    with t.no_grad():
        first_four = t.stack([h[0].mean(0) for h in model(**ids, output_hidden_states=True).hidden_states])
    assert _close(short[:, 2], first_four), "use max_length and enable truncation (CLIP and Pythia have different limits)"
    print("All tests in `test_extract_language_features` passed!")


def test_extract_vision_features(fn):
    model, processor = _dino()
    images = _images(5)
    got = fn(model, processor, images, batch_size=2)
    assert got.shape == (4, 5, 32), f"expected [layers + 1, n, d] = (4, 5, 32), got {tuple(got.shape)}"
    assert got.dtype == t.float32 and got.device.type == "cpu", "return float32 on the CPU"
    with t.no_grad():
        for i, image in enumerate(images):  # oracle: one image at a time, class token of every hidden state
            pixels = processor(images=[image], return_tensors="pt")["pixel_values"].to(model.dtype)
            alone = t.stack([h[0, 0] for h in model(pixel_values=pixels, output_hidden_states=True).hidden_states])
            assert _close(got[:, i], alone), f"image {i}: expected the class token (position 0) of every hidden state"
    print("All tests in `test_extract_vision_features` passed!")


class _ConstantLM(t.nn.Module):
    """A language model that predicts every token with the same logits: its bits per token are log2(vocab) exactly."""

    def __init__(self, vocab: int):
        super().__init__()
        self.vocab, self.anchor = vocab, t.nn.Parameter(t.zeros(1))

    @property
    def device(self):
        return self.anchor.device

    def forward(self, input_ids, attention_mask=None, **kwargs):
        return CausalLMOutput(logits=self.anchor.new_zeros(*input_ids.shape, self.vocab))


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
    # Pythia splits U+0141's two UTF-8 bytes between two tokens. Decoding the suffix alone adds a replacement character.
    got = fn(_ConstantLM(vocab), tok, ["Ł"])
    assert abs(got - math.log2(vocab)) < 1e-4, (
        "Pythia splits Ł into two one-byte tokens. Only the second is predicted. "
        "Count its one byte with utils.token_bytes before decoding."
    )
    print("All tests in `test_bits_per_byte` passed!")


def test_mnn_null(fn):
    """Check a full layer search on both paired and independently re-paired rows."""
    data = t.Generator().manual_seed(47)
    language = t.randn(3, 29, 7, generator=data)
    vision = t.randn(2, 29, 9, generator=data)
    vision[0, :, :7], vision[0, :, 7:] = language[1], 0  # one perfect, non-final pair

    def maximum(images):
        return max(float(mutual_knn(x, y, 10)) for x in language for y in images)

    tied = vision.clone()
    tied[:, :13] = vision[:, :1]  # more identical rows than slots in a top-ten list
    for seed, count, images in [(13, 9, vision), (17, 7, vision.flip(1)), (23, 5, tied)]:
        generator = t.Generator().manual_seed(seed)
        expected = [maximum(images[:, t.randperm(29, generator=generator)]) for _ in range(count)]
        observed, null = fn(language.clone(), images.clone(), seed=seed, n_perm=count)
        assert abs(float(observed) - maximum(images)) < 1e-6, (
            "maximise the unshuffled grid over both layer axes. Check k=10 and exclude self-matches."
        )
        assert isinstance(null, t.Tensor) and null.shape == (count,) and null.device.type == "cpu", (
            "return a length-n_perm CPU tensor of maxima, one per shuffle"
        )
        for draw, (got, want) in enumerate(zip(null.tolist(), expected)):
            assert abs(got - want) < 1e-6, (
                f"shuffle {draw} with seed {seed}: got {got:.5f}, expected {want:.5f}. "
                "Draw one permutation of image rows for all layers, leave captions fixed and search again. "
                "The winner can change on each shuffle. With tied similarities, rebuild the image graph "
                "with knn_indices or knn_adjacency after permuting the feature rows."
            )
    print("All tests in `test_mnn_null` passed!")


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
    signal = X + 0.8 * t.randn(60, 8, generator=g)
    Y = t.cat([signal, t.randn(60, 1, generator=g)], dim=1)  # modalities can have different widths

    def neighbour_order(features):
        a = features.numpy()
        unit = a / np.linalg.norm(a, axis=1, keepdims=True)
        similarity = unit @ unit.T
        np.fill_diagonal(similarity, -np.inf)
        return np.argsort(-similarity, axis=1)

    nx, ny = neighbour_order(X), neighbour_order(Y)
    for count in (5, None, 10, 50):
        k = 10 if count is None else count
        label = "default k=10" if count is None else f"k={k}"
        got = fn(X, Y) if count is None else fn(X, Y, k)
        assert got.shape == (60,), f"expected one value per example, got {tuple(got.shape)}"
        for i in range(60):
            expected = len(set(nx[i, :k]) & set(ny[i, :k])) / k
            assert abs(float(got[i]) - expected) < 1e-6, (
                f"{label}, example {i}: expected a shared fraction of {expected:.4f}, got {float(got[i]):.4f}. "
                "Exclude the row itself, compare the two sets of k IDs, and divide by k."
            )
        assert abs(got.mean() - mutual_knn(X, Y, k)) < 1e-6, f"{label}: the mean over examples must equal mutual_knn"
    print("All tests in `test_per_item_mutual_knn` passed!")


def test_bootstrap_over_items(fn):
    x = t.randn(200, generator=t.Generator().manual_seed(3), dtype=t.float64) + 0.5
    low, high = fn(x, 400, 0)
    assert (low, high) == tuple(fn(x, 400, 0)), "the same seed must give the same interval"
    # Check that both arguments matter without requiring a particular library's random sequence.
    assert any(tuple(fn(x, 400, seed)) != (low, high) for seed in (1, 2, 3)), (
        "changing seed never changed the interval on a continuous sample. Seed a local generator with the argument."
    )
    assert any(tuple(fn(x, count, 0)) != (low, high) for count in (31, 83, 163)), (
        "changing n_boot never changed the interval. Draw n_boot resamples, each the length of the input."
    )
    assert low < x.mean() < high, "the interval must contain the sample mean"
    expected_half_width = 1.96 * x.std().item() / math.sqrt(200)
    assert 0.8 * expected_half_width < (high - low) / 2 < 1.2 * expected_half_width, f"half-width {(high - low) / 2:.4f}, expected about {expected_half_width:.4f}"
    flat = fn(t.full((50,), 0.25), 100, 0)
    assert tuple(flat) == (0.25, 0.25), "a constant sample has a zero-width interval"
    # Each resampled mean is Binomial(10, 0.1) / 10. Its 2.5% and 97.5% quantiles are 0 and 0.3.
    lo, hi = fn(t.tensor([1.0] + [0.0] * 9), 5000, 7)
    assert abs(lo) < 1e-6 and abs(hi - 0.3) < 1e-6, (
        "One success in ten gives a skewed distribution of means. Take quantiles of the resampled means "
        "instead of a symmetric normal approximation."
    )
    wide = fn(x, 400, 0, alpha=0.5)
    assert wide[1] - wide[0] < high - low, "a larger alpha must give a narrower interval"
    covered = 0
    for rep in range(300):  # coverage of the true mean 0.5 over fresh samples
        sample = t.randn(60, generator=t.Generator().manual_seed(1000 + rep), dtype=t.float64) + 0.5
        lo, hi = fn(sample, 200, rep)
        covered += lo <= 0.5 <= hi
    assert 0.90 <= covered / 300 <= 0.99, f"a 95% interval covered the true mean in {covered / 300:.0%} of 300 samples"
    print("All tests in `test_bootstrap_over_items` passed!")


def test_rank_trend(fn):
    bpb = {"middle": 1.3, "weak": 1.8, "best": 0.6, "strong": 0.9}
    scores = {"best": 0.7, "middle": 0.4, "clip": 0.95, "strong": 0.3, "weak": 0.2}
    # Weakest to strongest: scores [0.2, 0.4, 0.3, 0.7]. After centring, their dot product
    # with [-1.5, -0.5, 0.5, 1.5] is 0.7 and the squared norms are 0.14 and 5.
    expected = 0.7 / math.sqrt(5 * 0.14)
    assert abs(fn(bpb, scores) - expected) < 1e-6, (
        "Match models by name, exclude controls and put the highest bits per byte first. "
        "Only language quality becomes a rank. Preserve the spacing of alignment scores."
    )
    flipped = {key: 1 - value for key, value in scores.items()}
    assert abs(fn(bpb, flipped) + expected) < 1e-6, "reversing the score axis should flip the sign"
    percent = {key: 100 * value for key, value in scores.items()}
    assert abs(fn(bpb, percent) - expected) < 1e-6, "positive scaling of alignment leaves correlation unchanged"
    print("All tests in `test_rank_trend` passed!")


def test_c1_verdict(fn):
    """The sign of a size contrast alone cannot settle a claim about language quality."""
    better = {"70m": 1.0, "1.4b": 0.8}
    tied = {"70m": 1.0, "1.4b": 1.0}
    worse = {"70m": 1.0, "1.4b": 1.2}
    rise, fall = (0.01, 0.03), (-0.03, -0.01)
    assert fn(better, rise, True) == "replicated", "a clear rise with both checks passing meets the rule"
    assert fn(better, fall, True) == "not replicated", "a fall with both checks passing contradicts the prediction"
    assert fn(better, (-0.01, 0.02), True) == "partly replicated", "an interval spanning zero is ambiguous"
    assert fn(better, rise, False) == "inconclusive", "C1 requires the CLIP positive control"
    for bpb in (tied, worse):
        for interval in (rise, fall):
            assert fn(bpb, interval, True) == "inconclusive", (
                f"bits per byte {bpb}, interval {interval}: the registered direction assumes 1.4B predicts text better"
            )
    print("All tests in `test_c1_verdict` passed!")


def test_claims(claims: dict) -> None:
    assert set(claims) >= {"C1", "C3", "C4"}, f"write C1, C3 and C4, got {sorted(claims)}"
    for name in ("C1", "C3", "C4"):
        assert isinstance(claims[name], dict), f"{name}: use a dict like C1 for the four fields"
        for field in ("claim", "source", "test", "refuted_if"):
            value = claims[name].get(field, "")
            assert isinstance(value, str) and value.strip() and "..." not in value and "…" not in value, f"{name}: complete `{field}`"
        assert "http://" in claims[name]["source"] or "https://" in claims[name]["source"], f"{name}: the source should be a link, with its section"
    print("All tests in `test_claims` passed!")


def test_predictions(predictions: dict, verdict_rule: str, log) -> None:
    keys = {"raw_1.4b", "calibrated_1.4b", "calibrated_clip", "rise_70m_to_1.4b"}
    assert set(predictions) == keys, f"predict exactly {sorted(keys)}"
    for key, interval in predictions.items():
        low, high = interval
        assert isinstance(low, (int, float)) and isinstance(high, (int, float)) and low < high, f"{key}: an interval is (low, high) with low < high"
        if key == "raw_1.4b":
            assert 0 <= low and high <= 1, "raw mutual k-NN is a fraction between zero and one"
        elif key.startswith("calibrated"):
            assert -1 <= low and high <= 1, f"{key}: the difference of two fractions lies between -1 and 1"
        else:
            assert -2 <= low and high <= 2, "the rise is a difference of two calibrated scores"
    assert verdict_rule.strip() and "..." not in verdict_rule and "…" not in verdict_rule, "write the verdict rule in a sentence or two"
    assert "registered" in log.stages(), "log the predictions and the rule with log.add('registered', ...) before any run"
    print("All tests in `test_predictions` passed!")
