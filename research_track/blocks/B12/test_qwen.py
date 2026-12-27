"""Our short cuts give the same numbers as a plain run of the model.

These tests load Qwen (about 4 GB of memory), so they only run when you ask for them:

    B12_MODEL=1 python -m pytest research_track/blocks/B12/test_qwen.py
"""

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

from . import bills, qwen, w56, w58

BILLS = [
    [("lamp", 34), ("chair", 57)],
    [("mirror", 95), ("rug", 16), ("heater", 13)],
    [("pan", 8), ("desk", 91), ("vase", 40), ("fan", 77)],
]


@pytest.fixture(scope="module")
def loaded():
    if not os.environ.get("B12_MODEL"):
        pytest.skip("Set B12_MODEL=1 to load Qwen.")
    try:
        return qwen.load()
    except OSError as error:
        pytest.skip(str(error))


@torch.no_grad()
def plain_run(tokenizer, model, text, answer):
    """The log-probability of each token of an answer, without batches or a cache."""
    start = tokenizer(text, add_special_tokens=False).input_ids
    ids = tokenizer(text + answer, add_special_tokens=False).input_ids
    assert ids[: len(start)] == start, "The answer changes the tokens before it."
    logs = model(torch.tensor([ids], device=model.device)).logits[0].float().log_softmax(-1)
    return [logs[i - 1, ids[i]].item() for i in range(len(start), len(ids))]


def test_judge_matches_a_plain_run(loaded):
    texts, totals = [qwen.prompt(bill) for bill in BILLS], ["91", "124", "1"]
    for text, total, logs in zip(texts, totals, qwen.judge(texts, totals, batch=2), strict=True):
        slow = plain_run(*loaded, text, total + qwen.END)
        assert len(logs) == len(total) + 1
        assert logs == pytest.approx(slow, abs=2e-3)


def test_reply_writes_the_most_likely_digits_and_knows_how_sure_it_was(loaded):
    tokenizer, model = loaded
    texts = [qwen.prompt(bill) for bill in BILLS]
    for text, (said, logs) in zip(texts, qwen.reply(texts, batch=2), strict=True):
        ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
        stock = model.generate(ids.to(model.device), max_new_tokens=6, do_sample=False)
        assert tokenizer.decode(stock[0, ids.shape[1] :], skip_special_tokens=True) == said
        assert logs == pytest.approx(plain_run(*loaded, text, said + qwen.END), abs=2e-3)


def test_the_raw_scores_give_the_doubts_that_we_saved(loaded):
    texts = [qwen.prompt(bill) for bill in BILLS]
    for text, (said, logs) in zip(texts, qwen.reply(texts), strict=True):
        scores, tokens = qwen.scores(text, said)
        assert loaded[0].decode(tokens) == said + qwen.END
        doubts = w56.digit_doubts(scores, tokens).tolist()
        assert doubts == pytest.approx([-log for log in logs], abs=2e-3)


def test_drawn_replies_report_their_own_probability(loaded):
    text = qwen.prompt(BILLS[2])
    said = qwen.reply([text] * 12, batch=5, seed=3)
    assert len({total for total, _ in said}) > 1, "Twelve draws should not all agree here."
    total, logs = said[0]
    assert logs == pytest.approx(plain_run(*loaded, text, total + qwen.END), abs=2e-3)


def test_the_prompt_shows_the_bill_and_not_its_total(loaded):
    for bill in BILLS:
        text = qwen.prompt(bill)
        assert qwen.written(bill) in text and text.endswith("Total: ")
        assert str(sum(price for _, price in bill)) not in text
    changed = qwen.prompt(BILLS[0], worked=bills.WORKED)
    assert "fork: 8" in changed and "spoon" not in changed


def test_rounding_changes_the_judge_and_then_puts_everything_back(loaded):
    _, model = loaded
    weights = [layer.weight for layer in model.modules() if isinstance(layer, torch.nn.Linear)]
    before = [weight.clone() for weight in weights]
    text = [qwen.prompt(BILLS[1])]
    doubt = -sum(qwen.judge(text, ["124"])[0])
    with w58.Rounded(w58.round_weights, 4):
        rounded = -sum(qwen.judge(text, ["124"])[0])
        changed = sum(not torch.equal(*pair) for pair in zip(before, weights, strict=True))
        assert changed == len(weights) - 1, "Everything but the output table should be rounded."
    assert all(torch.equal(*pair) for pair in zip(before, weights, strict=True))
    assert abs(rounded - doubt) > 0.05
    assert -sum(qwen.judge(text, ["124"])[0]) == pytest.approx(doubt, abs=1e-5)
