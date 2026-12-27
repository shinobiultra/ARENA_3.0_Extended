"""Our short cuts give the same numbers as a plain run of the model.

These tests load Qwen (about 4 GB of memory), so they only run when you ask for them:

    B12_MODEL=1 python -m pytest research_track/blocks/B12/test_qwen.py
"""

import os
import runpy
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
pytest.importorskip("nbformat")

from . import bills, build_notebooks, inside, qwen, w56, w58, w60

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


@torch.no_grad()
def test_copying_one_state_matches_a_plain_run(loaded):
    """No batch, no cache and no short cut: the whole prompt, and one state copied by hand."""
    tokenizer, model = loaded
    wrong, right = (
        tokenizer(qwen.prompt(bill), add_special_tokens=False, return_tensors="pt").input_ids
        for bill in (inside.WRONG, inside.RIGHT)
    )
    wrong, right = wrong.to(model.device), right.to(model.device)
    found = inside.one_by_one(inside.copy_states, inside.RIGHT, inside.WRONG, (1, 9, 16, 17))
    one = tokenizer.convert_tokens_to_ids("1")
    for tokens, name in ((wrong, "wrong order"), (right, "right order")):
        chance = model(tokens).logits[0, -1].float().softmax(-1)[one].item()
        assert found[name] == pytest.approx(chance, abs=1e-3)
    start = wrong.shape[1] - len(found["tokens"])
    for block, place in ((1, 3), (9, 5), (16, 9), (17, 25)):
        layer, kept = model.model.layers[block - 1], []
        handle = layer.register_forward_hook(lambda _m, _i, out, kept=kept: kept.append(out))
        model(right)
        handle.remove()

        def swap(_module, _inputs, out, place=start + place, kept=kept):
            out[0, place] = kept[0][0, place]

        handle = layer.register_forward_hook(swap)
        chance = model(wrong).logits[0, -1].float().softmax(-1)[one].item()
        handle.remove()
        copied = found["chance"][found["blocks"].index(block)][place]
        assert copied == pytest.approx(chance, abs=1e-3), (block, place)


def test_the_saved_digits_come_back(loaded):
    """The first pair in our file again, and what has to be true for every pair."""
    kept, home = bills.stored()["inside"], bills.stored()["home"]
    rows = kept["pairs"][0][:4]
    asked = [[home["bills"][home["rows"][i][0]][int(j)] for j in home["rows"][i][1]] for i in rows]
    again = inside.first_digits(inside.copy_states, [qwen.prompt(bill) for bill in asked])
    assert [again[name] for name in kept["copied"]] == kept["pairs"][0][4:]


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


@pytest.mark.parametrize("name", ["w56-ask", "w56-own-bill", "w60-hunt"])
def test_the_guide_shows_what_qwen_writes(loaded, capsys, name):
    week, _, cell = name.partition("-")
    code = build_notebooks.module(week).CELLS[cell]
    exec(code, {**vars(w56), "w56": w56, "w60": w60})  # noqa: S102
    assert build_notebooks.outputs()[name] in capsys.readouterr().out


@pytest.mark.filterwarnings("ignore:.*found in sys.modules")
@pytest.mark.parametrize("name", ["w56-ask", "w58-test"])
def test_a_command_prints_what_the_guide_shows_below_it(loaded, monkeypatch, capsys, name):
    module, *options = build_notebooks.commands()[name]
    monkeypatch.setattr(sys, "argv", [module, *options])
    runpy.run_module(module, run_name="__main__")
    assert build_notebooks.outputs()[name] in capsys.readouterr().out
