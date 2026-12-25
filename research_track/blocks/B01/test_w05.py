"""Compare W05 with stock GPT-2, wrong scores and its saved result."""

import json
import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.nn import functional
from torch.testing import assert_close

from . import gpt2_core as core
from . import w05


@pytest.fixture(scope="module")
def model():
    try:
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w05.BROKEN), namespace)  # noqa: S102
    return namespace["broken_mean_log_prob"]


# The exercise


def with_cross_entropy(logits, tokens):
    losses = functional.cross_entropy(
        logits[:, :-1].flatten(0, 1), tokens[:, 1:].flatten(), reduction="none"
    )
    return -losses.view(len(tokens), -1).mean(1)


def one_text_at_a_time(logits, tokens):
    scores = []
    for row, words in zip(logits.double(), tokens.tolist(), strict=True):
        guesses = [
            guess[word] - guess.logsumexp(0) for guess, word in zip(row, words[1:], strict=False)
        ]
        scores.append(float(sum(guesses) / len(guesses)))
    return torch.tensor(scores)


def with_one_hot(logits, tokens):
    probabilities = logits.softmax(-1)[:, :-1]
    chosen = functional.one_hot(tokens[:, 1:], logits.shape[-1])
    return (probabilities * chosen).sum(-1).log().mean(-1)


@pytest.mark.parametrize(
    "answer", [w05.mean_log_prob, with_cross_entropy, one_text_at_a_time, with_one_hot]
)
def test_check_accepts_correct_answers(answer):
    w05.check(answer)


def pick(scores, words):
    return scores.gather(-1, words[..., None])[..., 0]


def right(logits, tokens):
    return pick(logits.log_softmax(-1)[:, :-1], tokens[:, 1:])


def counts_the_first(logits, tokens):
    return right(logits, tokens).sum(1) / tokens.shape[1]


def in_place(logits, tokens):
    logits -= logits.logsumexp(-1, keepdim=True)
    return pick(logits[:, :-1], tokens[:, 1:]).mean(1)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "Not yet"),
        (lambda x, t: pick(x.log_softmax(-1), t).mean(1), "Shift one of them"),
        (lambda x, t: pick(x.log_softmax(-1)[:, 1:], t[:, :-1]).mean(1), "wrong way"),
        (lambda x, t: right(x, t).sum(1), "longer texts always lose"),
        (counts_the_first, "Nothing guesses the first token"),
        (lambda x, t: pick(x[:, :-1], t[:, 1:]).mean(1), "raw logits"),
        (lambda x, t: -right(x, t).mean(1), "That's the loss"),
        (lambda x, t: right(x, t).exp().mean(1), "not the probabilities"),
        (lambda x, t: right(x, t).mean(), "one number per text"),
        (lambda x, t: right(x, t), "one number per text"),
        (in_place, "changed `logits` itself"),
        (lambda x, t: right(x, t).sum(1) / 5, "Not yet"),
        (lambda x, t: right(x, t)[:, :5].mean(1), "Not yet"),
        (lambda x, t: pick(x[:, :-1].log_softmax(1), t[:, 1:]).mean(1), "Not yet"),
        (lambda x, t: right(x, t).median(1).values, "Not yet"),
        (lambda x, t: x[:, :-1].log_softmax(-1).max(-1).values.mean(1), "Not yet"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w05.check(mistake)


# The experiment


@torch.no_grad()
def test_the_score_is_the_loss_of_stock_gpt2(model):
    tokens = w05.make_texts(2)[w05.RANDOM]
    assert_close(w05.run(tokens), model(tokens).logits, atol=5e-3, rtol=1e-4)
    for row, score in zip(tokens, w05.mean_log_prob(w05.run(tokens), tokens), strict=True):
        assert_close(-model(row[None], labels=row[None]).loss, score, atol=1e-3, rtol=1e-4)


@torch.no_grad()
def test_later_words_do_not_change_earlier_scores(model):
    """So one run of six copies also gives the scores of one to five copies."""
    tokens = w05.make_texts(2)[w05.RANDOM]
    all_lengths = w05.score_lengths(w05.mean_log_prob, tokens)
    for copies in range(1, w05.COPIES + 1):
        few = tokens[:, : 1 + w05.UNIT * copies]
        alone = w05.mean_log_prob(w05.run(few), few)
        assert_close(all_lengths[:, copies - 1], alone, atol=1e-3, rtol=1e-4)


def test_the_texts_are_what_the_guide_calls_them(model):
    texts = w05.make_texts()
    assert {tuple(tokens.shape) for tokens in texts.values()} == {(w05.COUNT, 1 + w05.LENGTH)}
    first = {name: tokens[:, 1 : 1 + w05.UNIT] for name, tokens in texts.items()}
    for name in (w05.BEGINNING, w05.SCRAMBLED, w05.RANDOM):
        assert torch.equal(texts[name][:, 1:], first[name].repeat(1, w05.COPIES))
    assert torch.equal(first[w05.BEGINNING], first[w05.REAL])
    assert torch.equal(first[w05.SCRAMBLED].sort().values, first[w05.REAL].sort().values)
    assert all(len(set(row)) == w05.LENGTH for row in texts[w05.DIFFERENT][:, 1:].tolist())
    assert all(len(set(row)) == w05.UNIT for row in first[w05.RANDOM].tolist())


def test_share_won_counts_every_pair():
    row = w05.share_won(torch.tensor([1.0, 3.0]), torch.tensor([0.0, 2.0]))
    assert row["share"] == 0.75


def test_repeats_counts_runs_seen_before():
    assert w05.repeats([1, 2, 3, 4, 5]) == 0
    assert w05.repeats([1, 2, 3, 1, 2, 3, 1, 2]) == 0.5


# The texts that GPT-2 wrote


def stored() -> dict:
    return json.loads(w05.WRITTEN.read_text(encoding="utf-8"))


def test_the_saved_texts_are_complete():
    texts = stored()
    prompts = [item["prompt"] for item in texts["texts"]]
    assert len(set(prompts)) == len(prompts) and set(prompts) <= set(texts["prompts"])
    for item in texts["texts"]:
        assert all(len(item[str(tries)]) == w05.CHUNK * w05.CHUNKS for tries in w05.TRIES)


@torch.no_grad()
def test_one_try_picks_every_token_from_stock_gpt2(model, monkeypatch):
    """With one try, `write` is plain sampling. Sample again from stock GPT-2 without a cache."""
    monkeypatch.setattr(w05, "CHUNKS", 2)
    prompts = stored()["prompts"][:2]
    ours = w05.write(prompts, tries=1, seed=3)
    generator, tokens = torch.Generator().manual_seed(3), core.encode(prompts)
    start = tokens.shape[1]
    for _ in range(2 * w05.CHUNK):
        logits = model(tokens).logits[:, -1]
        logits[:, core.load()[0].eos_token_id] = -torch.inf
        new = torch.multinomial(logits.softmax(-1), 1, generator=generator)
        tokens = torch.cat([tokens, new], dim=1)
    assert ours == tokens[:, start:].tolist()


# The guide


def guide() -> str:
    """The W05 section, without the first-round study below it."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    return next(part for part in re.split(r"(?m)^##+ ", text) if part.startswith("W05"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W05")
    text, printed = guide(), w05.summary(result)
    wins, written = result["wins"], result["written by GPT-2"]
    cost = result["score of the newest copy"][w05.RANDOM]
    row = wins[w05.RANDOM][2]
    pile = result["stored, Pile prose"]["wins"]
    quotes = [
        "| " + " | ".join(w05.percent(one["share"]) for one in wins[w05.RANDOM]) + " |",
        "| " + " | ".join(f"{value:.1f}".replace("-", "−") for value in cost) + " |",
        w05.shares(row, "share"),
        w05.percent(pile[2]),
        f"{result['texts of each kind']} real paragraphs",
        f"{written['prompts']} prompts",
        f"{written['over 30% repeats with 16 tries']} of the {written['prompts']}",
        w05.percent(written["median repeats with 16 tries"]),
        f"left out {written['left out']} more prompts",
    ]
    for tries, one in written["tries"].items():
        score = f"{one['score']['mean']:.2f}".replace("-", "−")
        quotes.append(f"| {tries} | {score} | {w05.shares(one['repeats'], 'mean')} |")
    assert not [quote for quote in quotes if quote not in text]
    for name in w05.KINDS:
        assert name in printed


def test_guide_shows_the_real_texts():
    result = core.saved("W05")
    text = " ".join(guide().replace("\n> ", " ").replace("*", "").split())
    assert result["example"][w05.RANDOM] in text
    assert result["example"][w05.REAL][:100] in text
    assert result["written by GPT-2"]["example"]["16"][:100] in text


def test_zlib_claims():
    """Divided by its compressed size, a loop of random words rarely wins. A real start does."""
    per_byte = core.saved("W05")["wins per compressed byte"]
    assert f"at most {w05.percent(max(per_byte[w05.RANDOM]))}" in guide()
    assert f"six times in a row, still wins {w05.percent(per_byte[w05.BEGINNING][-1])}" in guide()


def test_the_mistake_does_what_the_guide_says(model):
    result = core.readable(w05.experiment(mean_log_prob=broken()))
    one, two = (w05.percent(row["share"]) for row in result["wins"][w05.RANDOM][:2])
    assert f"win {two} of the time after only two copies, and {one} of the time" in guide()
    assert w05.draw(result).axes
