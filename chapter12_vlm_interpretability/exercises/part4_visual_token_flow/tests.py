"""Tests for [12.4] Visual Token Flow in Real VLMs. Each compares your function with an independent computation
(hand-worked numbers, brute force or a tiny fake model); none of them needs a download or a GPU."""

from typing import Callable

import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F

from . import utils


def _ok(name: str):
    print(f"All tests in test_{name} passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 1 warm-up: the four-patch organism
# ---------------------------------------------------------------------------------------------------------------------


def test_assemble_tokens(assemble_tokens: Callable):
    feats = t.tensor([[[1, 0], [0, 1], [0, 0], [0.5, 0.5]]], dtype=t.float64)
    h = assemble_tokens(feats, t.tensor([1]))
    assert h.shape == (1, 6, 6), f"expected shape (1, 6, 6), got {tuple(h.shape)}"
    t.testing.assert_close(h[0, :4, :2], feats[0], msg="the four image positions carry the colour features")
    t.testing.assert_close(h[0, :4, 2:], t.eye(4, dtype=t.float64), msg="image position i has spatial code e_i")
    t.testing.assert_close(h[0, 4, 2:], t.tensor([0, 1, 0, 0], dtype=t.float64), msg="the question carries the queried patch's code")
    assert (h[0, 4, :2] == 0).all(), "the question must not carry any colour (no hint in the question)"
    assert (h[0, 5] == 0).all(), "the answer position starts empty"
    _ok("assemble_tokens")


def test_validate_layout(validate_layout: Callable):
    assert validate_layout(6, [0, 1, 2, 3], 5, expected_count=4) == (0, 1, 2, 3)
    assert validate_layout(6, t.tensor([1, 2]), 5) == (1, 2), "positions may be a tensor; return a tuple of ints"
    for image, answer, count in [([0, 0], 5, None), ([0, 6], 5, None), ([0, 1], 1, None), ([-1, 2], 5, None), ([0, 1, 2], 5, 4)]:
        try:
            validate_layout(6, image, answer, expected_count=count)
        except ValueError:
            continue
        raise AssertionError(f"validate_layout(6, {image}, {answer}, expected_count={count}) should raise ValueError")
    _ok("validate_layout")


def test_candidate_margin(candidate_margin: Callable):
    scores = t.tensor([[5.0, 2.0, 9.0], [1.0, 6.0, 0.0]])
    t.testing.assert_close(candidate_margin(scores, t.tensor([2, 1]), t.tensor([0, 0])), t.tensor([4.0, 5.0]))
    _ok("candidate_margin")


def test_replace_positions(replace_positions: Callable):
    corrupt = t.zeros(2, 4, 3)
    clean = t.arange(24.0).view(2, 4, 3)
    out = replace_positions(corrupt, clean, t.tensor([1, 3]))
    t.testing.assert_close(out[:, [1, 3]], clean[:, [1, 3]], msg="shared positions: copy from the clean donor")
    assert (out[:, [0, 2]] == 0).all(), "other positions keep the corrupted values"
    assert (corrupt == 0).all(), "don't modify the corrupted input: work on a copy"
    per_row = replace_positions(corrupt, clean, t.tensor([[0], [2]]))
    t.testing.assert_close(per_row[0, 0], clean[0, 0])
    t.testing.assert_close(per_row[1, 2], clean[1, 2])
    assert per_row[0, 2].abs().sum() == 0 and per_row[1, 0].abs().sum() == 0, "a (batch, n) index gives each row its own positions"
    _ok("replace_positions")


def test_normalised_recovery(normalised_recovery: Callable):
    t.testing.assert_close(normalised_recovery(t.tensor([3.0, 1.0]), t.tensor([5.0, 3.0]), t.tensor([1.0, -1.0])), t.tensor([0.5, 0.5]))
    out = normalised_recovery(t.tensor([7.0, -1.0]), t.tensor([5.0, 5.0]), t.tensor([1.0, 1.0]))
    t.testing.assert_close(out, t.tensor([1.5, -0.5]), msg="don't clip: recoveries outside [0, 1] are meaningful")
    for clean in [t.tensor([1.0]), t.tensor([0.5]), t.tensor([float("nan")])]:
        try:
            normalised_recovery(t.tensor([2.0]), clean, t.tensor([1.0]))
        except ValueError:
            continue
        raise AssertionError("a zero, reversed or undefined clean-minus-corrupt contrast should raise ValueError")
    _ok("normalised_recovery")


def test_patch_sweep(patch_sweep: Callable):
    clean = t.zeros(1, 6, 6, dtype=t.float64)
    clean[0, :4, 2:] = t.eye(4, dtype=t.float64)
    clean[0, 0, 0] = 1
    clean[0, 4, 2] = 1
    corrupt = clean.clone()
    corrupt[0, 0, :2] = t.tensor([0.0, 1.0], dtype=t.float64)
    sets = {"object": [0], "background": [1], "question": [4], "last": [5], "full": list(range(6))}
    out = patch_sweep(clean, corrupt, sets, t.tensor([0]), t.tensor([1]))
    assert set(out) == set(sets) and all(len(v) == 4 for v in out.values()), "one list of 4 boundaries per position set"
    np.testing.assert_allclose(out["object"], [1, 0, 0, 0], atol=1e-6, err_msg="object: only before the question reads it")
    np.testing.assert_allclose(out["background"], 0, atol=1e-6, err_msg="background: never")
    np.testing.assert_allclose(out["question"], [0, 1, 0, 0], atol=1e-6, err_msg="question: only between the two reads")
    np.testing.assert_allclose(out["last"], [0, 0, 1, 1], atol=1e-6, err_msg="last: only after it has read the question")
    np.testing.assert_allclose(out["full"], 1, atol=1e-6, err_msg="full sequence: always")
    _ok("patch_sweep")


# ---------------------------------------------------------------------------------------------------------------------
# Part 1: the adapter
# ---------------------------------------------------------------------------------------------------------------------


class _Layer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.self_attn = nn.Linear(d, d)
        self.mlp = nn.Linear(d, d)


class _LanguageModel(nn.Module):
    def __init__(self, vocab, d, n):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_Layer(d) for _ in range(n)])
        self.norm = nn.LayerNorm(d)


class _VisionTower(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.layers = nn.ModuleList([_Layer(d) for _ in range(n)])  # a decoy: vision blocks are not the LM's layers
        self.norm = nn.LayerNorm(d)


class _Inner(nn.Module):
    def __init__(self, vocab, d):
        super().__init__()
        self.vision_tower = _VisionTower(d, 5)
        self.language_model = _LanguageModel(vocab, d, 3)


class _FakeVLM(nn.Module):
    def __init__(self, vocab=50, d=8):
        super().__init__()
        self.model = _Inner(vocab, d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def get_output_embeddings(self):
        return self.lm_head


def test_find_decoder(find_decoder: Callable):
    model = _FakeVLM()
    layers, norm, head = find_decoder(model)
    assert layers is model.model.language_model.layers, "return the language model's layers, not the vision tower's"
    assert norm is model.model.language_model.norm, "return the language model's final norm"
    assert head is model.lm_head, "return the LM head"
    _ok("find_decoder")


def test_mask_to_positions(mask_to_positions: Callable):
    mask = np.zeros((8, 8), bool)
    mask[0:4, 4:8] = True  # the top-right quarter
    seg = utils.GridSegment(offset=0, rows=2, cols=2, row_stride=2)
    assert list(mask_to_positions(mask, [seg])) == [1], "one segment, 2x2 grid: only cell (0, 1) = token 1"
    mask2 = np.zeros((8, 8), bool)
    mask2[0:1, 0:8] = True  # covers a quarter of each top cell, below the threshold
    assert list(mask_to_positions(mask2, [seg], min_cover=0.5)) == []
    assert list(mask_to_positions(mask2, [seg], min_cover=0.25)) == [0, 1]
    # two segments: a 2x2 grid, then a 4x4 grid whose rows are each followed by one extra token
    segs = [seg, utils.GridSegment(offset=4, rows=4, cols=4, row_stride=5)]
    got = list(mask_to_positions(mask, segs))
    expected = [1] + [4 + r * 5 + c for r in range(2) for c in range(2, 4)]
    assert got == expected, f"expected {expected}, got {got}"
    _ok("mask_to_positions")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: attention knockout
# ---------------------------------------------------------------------------------------------------------------------


def test_knockout_keys(knockout_keys: Callable):
    p = t.tensor([[[[0.2, 0.3, 0.5], [1.0, 0.0, 0.0]]]])  # (batch 1, head 1, 2 queries, 3 keys)
    blocked = t.tensor([[False, True, False], [False, False, False]])
    out = knockout_keys(p, blocked)
    t.testing.assert_close(out, t.tensor([[[[2 / 7, 0, 5 / 7], [1.0, 0, 0]]]]))
    assert p[0, 0, 0, 1] == 0.3, "don't modify the input probabilities"
    try:
        knockout_keys(p, t.tensor([[False, False, False], [True, False, False]]))
    except ValueError:
        pass
    else:
        raise AssertionError("a row left with no attention should raise ValueError")
    padded = t.tensor([[[[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]]]])  # a row that was already empty (padding) is fine
    t.testing.assert_close(knockout_keys(padded, t.tensor([[True, False, False], [False, False, False]]))[0, 0, 1], t.tensor([0.5, 0.5, 0.0]))
    _ok("knockout_keys")


def test_block_mask(block_mask: Callable):
    src = t.tensor([[1, 2], [0, 1]])
    dst = t.tensor([[3, 4], [2, 4]])
    m = block_mask(5, src, dst)
    assert m.shape == (2, 1, 5, 5) and m.dtype == t.bool, "shape (batch, 1, seq, seq), bool"
    expected = t.zeros(2, 1, 5, 5, dtype=t.bool)
    for b in range(2):
        for q in dst[b]:
            for k in src[b]:
                expected[b, 0, q, k] = True
    assert t.equal(m, expected), "True exactly where a query in dst would read a key in src (rows = queries)"
    _ok("block_mask")


# ---------------------------------------------------------------------------------------------------------------------
# Part 4: reading visual tokens
# ---------------------------------------------------------------------------------------------------------------------


def test_lens_scores(lens_scores: Callable):
    d, vocab = 4, 7
    norm = nn.LayerNorm(d, elementwise_affine=False)
    head = nn.Linear(d, vocab, bias=False)
    t.manual_seed(0)
    states = t.randn(5, d)
    ids = t.tensor([[0, 3], [5, 6], [2, 2]])
    out = lens_scores(states, norm, head, ids)
    logits = head(norm(states))
    expected = t.stack([logits[:, row].max(-1).values for row in ids], dim=-1)
    assert out.shape == (5, 3), "one score per (state, class)"
    t.testing.assert_close(out, expected, msg="apply the final norm, then the unembedding, then take each class's best variant")
    _ok("lens_scores")


def test_contextual_scores(contextual_scores: Callable):
    bank = t.tensor([[[1.0, 0.0], [0.0, 1.0]], [[-1.0, 0.0], [-1.0, -1.0]]])  # 2 classes x 2 phrases x d=2
    states = t.tensor([[10.0, 0.0], [0.0, -3.0]])
    out = contextual_scores(states, bank)
    s = 2**-0.5
    t.testing.assert_close(out, t.tensor([[1.0, -s], [0.0, s]]), msg="cosine similarity, best phrase per class")
    _ok("contextual_scores")


def test_hit_rate(hit_rate: Callable):
    scores = t.tensor([[0.9, 0.1, 0.5], [0.2, 0.3, 0.1], [0.1, 0.2, 0.3]])
    assert abs(hit_rate(scores, [[0], [0], [0, 1]], k=1) - 1 / 3) < 1e-6
    assert abs(hit_rate(scores, [[0], [0], [0, 1]], k=2) - 1.0) < 1e-6, "k=2: a row hits if any of its top 2 is a label"
    assert abs(hit_rate(scores, [[0], [2], [1]], k=1) - 1 / 3) < 1e-6
    _ok("hit_rate")


def test_layer_matched_random(layer_matched_random: Callable):
    heads = [(3, 1), (3, 5), (7, 0)]
    samples = set()
    for seed in range(20):
        sample = layer_matched_random(heads, n_heads=8, generator=t.Generator().manual_seed(seed))
        assert sorted(layer for layer, _ in sample) == [3, 3, 7], "the same number of heads in each layer"
        assert all(0 <= head < 8 for _, head in sample), "head indices must be between 0 and n_heads - 1"
        repeat = layer_matched_random(heads, n_heads=8, generator=t.Generator().manual_seed(seed))
        assert sorted(sample) == sorted(repeat), "use the supplied generator to reproduce the sample"
        samples.add(tuple(sorted(sample)))
        assert len(set(sample)) == 3, "no head twice"
        assert not set(sample) & set(heads), "random heads must not include the heads being compared against"
    assert len(samples) > 1, "vary the random set when the seed changes"
    _ok("layer_matched_random")
