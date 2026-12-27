"""Small independent checks for the W15 line-break substitute."""

import os
import random
from pathlib import Path

import pytest

t = pytest.importorskip("torch")

from research_track.labs import paper_a49 as a


def test_contrasts_by_explicit_matched_differences():
    x = t.arange(48.0).reshape(2, 3, 8).sin()
    reference = []
    for stride in (4, 2, 1):
        pairs = [x[..., i + stride] - x[..., i] for i in range(8) if i & stride == 0]
        reference.append(t.stack(pairs).mean(0))
    t.testing.assert_close(a.contrasts(x), t.stack(reference, -1))
    with pytest.raises(ValueError):
        a.contrasts(x[..., :7])


def test_student_checks_catch_wrong_axis_and_reversed_patch():
    a.check(a.contrasts, a.project)
    with pytest.raises(AssertionError):
        a.check(lambda x: a.contrasts(x).flip(-1), a.project)
    with pytest.raises(AssertionError):
        a.check(a.contrasts, lambda x, b: -a.project(x, b))


def test_float32_only_contrast_rejected_before_loading(monkeypatch):
    def float32_only(x):
        signs = 2 * t.tensor(a.CORNERS, dtype=t.float32) - 1
        return (x @ signs) / 4

    monkeypatch.setattr(a, "load_tokenizer", lambda: pytest.fail("Started loading too soon."))
    with pytest.raises(AssertionError, match="float64"):
        a.experiment(float32_only, a.project)


def test_matrix_only_projection_rejected_before_loading(monkeypatch):
    def matrix_only(delta, basis):
        return t.mm(t.mm(delta, basis), basis.T)

    monkeypatch.setattr(a, "load_tokenizer", lambda: pytest.fail("Started loading too soon."))
    with pytest.raises(AssertionError, match="batch"):
        a.experiment(a.contrasts, matrix_only)


def test_checks_keep_singleton_batch_axes_and_precision():
    with pytest.raises(AssertionError):
        a.check(lambda x: a.contrasts(x).squeeze(), a.project)
    with pytest.raises(AssertionError):
        a.check(lambda x: a.contrasts(x).float(), a.project)
    with pytest.raises(AssertionError):
        a.check(a.contrasts, lambda x, b: a.project(x, b).squeeze())


def test_markdown_forecasts_before_results():
    page = Path(a.__file__).with_suffix(".md").read_text(encoding="utf-8")
    before, _, after = page.partition("<summary>Solution")
    assert before.count("Make a prediction first") == 2
    assert "lab.experiment(" not in before and "lab.experiment(" in after
    assert "+0.097" in after and "+0.097" not in before
    assert page.count("<details>\n<summary>") == page.count("</details>")


def test_projection_and_orthogonal_residual():
    rng = t.Generator().manual_seed(7)
    basis, _ = t.linalg.qr(t.randn(17, 5, generator=rng))
    delta = t.randn(2, 3, 17, generator=rng)
    proj = a.project(delta, basis)
    t.testing.assert_close(a.project(proj, basis), proj)
    t.testing.assert_close((delta - proj) @ basis, t.zeros(2, 3, 5), atol=2e-6, rtol=0)


def test_centered_ridge_and_bootstrap():
    y = t.arange(10.0).repeat(8)
    x = t.zeros(len(y), 20)
    x[:, 0] = 3.0 * y + 100
    read, basis, fraction = a.fit_readers(x, y)
    assert fraction == pytest.approx(1.0)
    assert basis.shape == (20, 6)
    assert read(x.mean(0))[0].item() == pytest.approx(4.5)
    assert (read(x)[:, 0] - y).abs().max() < 0.03
    assert a.interval(t.ones(8)) == [1, 1, 1]


def test_wrapping_and_train_lengths():
    import textwrap

    rng = random.Random(12)
    narrow, wide = a.prefix(rng)
    for k, text in zip((40, 60), (narrow, wide), strict=True):
        assert textwrap.fill(" ".join(narrow.split()), width=k) == text.strip()
    for _ in range(8):
        for length in range(12, 40, 3):
            line = a.english(rng, length)
            assert len(line) == length and line.endswith(" and")


@pytest.fixture(scope="module")
def tokenizer():
    pytest.importorskip("transformers")
    try:
        tok = a.load_tokenizer()
    except OSError:
        pytest.skip("Offline Pythia tokenizer unavailable")
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def test_design_measures_and_boundaries(tokenizer):
    assert a.measure("ข", tokenizer) == (1, 2, 1)
    assert a.measure("ดี", tokenizer) == (2, 2, 1)
    assert a.measure("ก", tokenizer) == (1, 1, 1)
    assert a.measure("雨", tokenizer) == (1, 2, 2)
    with pytest.raises(ValueError):
        a.measure("e\u0301", tokenizer)
    data = a.design(tokenizer)
    assert [len(data[k]) for k in ("train", "dev", "test")] == [320, 160, 640]
    assert len(set().union(*data.values())) == 1120
    (newline,) = tokenizer.encode("\n")
    for idx, p in enumerate(data["test"]):
        ids = tokenizer.encode(p)
        suffix = p.splitlines()[-1]
        tokens = list(reversed(ids)).index(newline)
        assert ids[-tokens:] == tokenizer.encode(suffix)
        assert ids[-1] == tokenizer.encode(" and")[0]
        slot = idx % 10
        if slot < 8:
            cp, tok, grid = a.measure(suffix, tokenizer)
            assert cp == 36 + 3 * (slot // 4)
            assert grid == 36 + 3 * (slot % 2)
            assert tok == tokens


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("ARENA_A49_MODEL_TESTS") != "1",
    reason="Opt in with ARENA_A49_MODEL_TESTS=1 for the local GPT-NeoX parity check.",
)
def test_observe_matches_stock_forward_and_patch(tokenizer):
    """Use a tiny randomly initialized model. The hook must move only the final token."""
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    cfg = GPTNeoXConfig(
        hidden_size=512,
        num_hidden_layers=3,
        intermediate_size=64,
        num_attention_heads=8,
        vocab_size=len(tokenizer),
    )
    with t.random.fork_rng(devices=[]):
        t.manual_seed(47)
        model = GPTNeoXForCausalLM(cfg).eval().requires_grad_(False)
    prompts = ["red and", "a longer line\nblue and"]
    states, logps = a.observe(model, tokenizer, prompts)
    _, noop = a.observe(model, tokenizer, prompts, t.zeros_like(states))
    t.testing.assert_close(noop, logps, rtol=0, atol=1e-4)
    for j, p in enumerate(prompts):
        ids = t.tensor([tokenizer.encode(p)])
        out = model(ids, output_hidden_states=True, use_cache=False)
        t.testing.assert_close(states[j], out.hidden_states[2][0, -1], atol=2e-5, rtol=1e-4)
        t.testing.assert_close(
            logps[j], out.logits[0, -1].log_softmax(-1)[187], atol=2e-5, rtol=1e-4
        )
    edit = t.zeros_like(states)
    edit[0, 0] = 10
    _, changed = a.observe(model, tokenizer, prompts, edit)
    assert abs(float((logps - changed)[0])) > 1e-5
    t.testing.assert_close(logps[1], changed[1])
    with pytest.raises(ValueError):
        a.observe(model, tokenizer, prompts, edit[:1])
