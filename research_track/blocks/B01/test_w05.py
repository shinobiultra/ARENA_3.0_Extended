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


def test_check_passes_logits_like_the_real_ones():
    """The experiment cuts the logits of short texts out of a longer run."""

    def flat(logits, tokens):
        rows = logits.view(-1, logits.shape[-1]).view(logits.shape)
        return w05.mean_log_prob(rows, tokens)

    with pytest.raises(RuntimeError, match="view size is not compatible"):
        w05.check(flat)


def pick(scores, words):
    return scores.gather(-1, words[..., None])[..., 0]


def right(logits, tokens):
    return pick(logits.log_softmax(-1)[:, :-1], tokens[:, 1:])


def counts_the_first(logits, tokens):
    return right(logits, tokens).sum(1) / tokens.shape[1]


def squeezed(logits, tokens):
    """Right for many texts. With a single one, the text's own axis goes away too."""
    chosen = logits[:, :-1].log_softmax(-1).gather(-1, tokens[:, 1:, None])
    return chosen.squeeze().mean(-1)


def in_place(logits, tokens):
    logits -= logits.logsumexp(-1, keepdim=True)
    return pick(logits[:, :-1], tokens[:, 1:]).mean(1)


def with_exp(logits, tokens):
    """Right on paper. But GPT-2's logits can be so low that all of these are zero."""
    odds = logits[:, :-1].exp()
    return pick(odds / odds.sum(-1, keepdim=True), tokens[:, 1:]).log().mean(1)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (with_exp, "isn't a finite number"),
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
        (lambda x, t: right(x, t).mean(1).tolist(), "Return a tensor"),
        (squeezed, "for 1 text"),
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
    for name in (w05.SCRAMBLED, w05.RANDOM):
        assert torch.equal(texts[name][:, 1:], first[name].repeat(1, w05.COPIES))
    assert torch.equal(first[w05.BEGINNING], first[w05.REAL])
    second = texts[w05.BEGINNING][:, 1 + w05.UNIT : 1 + 2 * w05.UNIT]
    assert torch.equal(first[w05.SCRAMBLED].sort().values, second.sort().values)
    tokenizer = core.load()[0]
    for once, often in zip(first[w05.REAL], texts[w05.BEGINNING][:, 1:], strict=True):
        words = " ".join([tokenizer.decode(once)] * w05.COPIES)  # with spaces, as in running text
        assert tokenizer.decode(often) == words
    assert all(len(set(row)) == w05.UNIT for row in first[w05.RANDOM].tolist())
    copies = texts[w05.SHUFFLED][:, 1:].view(w05.COUNT, w05.COPIES, w05.UNIT)
    assert torch.equal(copies[:, 0], first[w05.RANDOM])
    assert torch.equal(copies.sort().values, copies[:, :1].sort().values.expand_as(copies))
    assert (copies[:, 1:] != copies[:, :-1]).any(-1).all()  # never the same order twice in a row


def test_share_won_counts_every_pair():
    row = w05.share_won(torch.tensor([1.0, 3.0]), torch.tensor([0.0, 2.0]))
    assert row["share"] == 0.75
    assert w05.share_won(torch.ones(3), torch.ones(4))["share"] == 0.5  # a tie counts half


def test_share_won_draws_texts_on_both_sides():
    """The same as drawing rows and columns one by one."""
    ours, theirs = torch.randn(2, 9, generator=torch.Generator().manual_seed(0))
    wins, generator = w05.beats(ours[:, None], theirs[None]), torch.Generator().manual_seed(0)
    rows, columns = (torch.randint(9, (2000, 9), generator=generator) for _ in range(2))
    means = torch.stack([wins[row][:, column].mean() for row, column in zip(rows, columns)])
    low, high = means.quantile(torch.tensor([0.025, 0.975])).tolist()
    assert w05.share_won(ours, theirs)["interval"] == pytest.approx([low, high], abs=1e-6)
    pairs = torch.stack([wins[row][:, row].mean() for row in rows])
    low, high = pairs.quantile(torch.tensor([0.025, 0.975])).tolist()
    paired = w05.share_won(ours, theirs, paired=True)["interval"]
    assert paired == pytest.approx([low, high], abs=1e-6)


def test_repeats_counts_runs_seen_before():
    assert w05.repeats([1, 2, 3, 4, 5]) == 0
    assert w05.repeats([1, 2, 3, 1, 2, 3, 1, 2]) == 0.5


def test_loops_are_three_in_a_row():
    assert w05.loops([9, 1, 2, 3, 1, 2, 3, 1, 2, 3, 8])
    assert not w05.loops([1, 2, 3, 1, 2, 3, 9, 1, 2, 3])
    assert not w05.loops([1, 2, 1, 2, 1, 2, 7])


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


def test_the_paragraphs_do_not_depend_on_todays_pages(monkeypatch):
    """Others may edit the course pages. Our saved results belong to the saved paragraphs."""
    ours = w05.paragraphs()
    assert len(ours) == len(set(ours)) == 471
    assert all(text[0].isupper() and text.count(".") >= 3 for text in ours)
    monkeypatch.setattr(w05.core, "HERE", w05.core.HERE / "nowhere" / "at" / "all")
    assert w05.collect_paragraphs() == []
    assert w05.paragraphs() == ours


def guide() -> str:
    """The W05 section, without the first-round study below it."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    return next(part for part in re.split(r"(?m)^##+ ", text) if part.startswith("W05"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W05")
    text, printed = guide(), w05.summary(result)
    wins, written = result["wins"], core.saved("W05_written")
    cost = result["score of the newest copy"][w05.RANDOM]
    row = wins[w05.RANDOM][2]
    pile = result["stored, Pile prose"]["wins"]
    quotes = [
        "| " + " | ".join(w05.percent(one["share"]) for one in wins[w05.RANDOM]) + " |",
        "| " + " | ".join(f"{value:.1f}".replace("-", "−") for value in cost) + " |",
        w05.shares(row, "share"),
        f"six copies win {w05.percent(wins[w05.SHUFFLED][-1]['share'])} of the time",
        f"won {w05.percent(pile[2])}",
        f"{result['texts of each kind']} real paragraphs",
        f"{written['prompts']} prompts",
        f"in {written['more repeats with 16 tries than with 1']} of the {written['prompts']} texts",
        f"left out {written['left out']} more prompts",
    ]
    for tries in ("1", "16"):
        one = written["tries"][tries]
        score = f"{one['score']['mean']:.2f}".replace("-", "−")
        quotes.append(f"| {tries} | {score} | {w05.shares(one['repeats'], 'mean')} |")
    assert not [quote for quote in quotes if quote not in text]
    one, many = (written["tries"][tries]["repeats"]["mean"] for tries in ("1", "16"))
    assert many > 10 * one  # the prediction: as many, three times as many, or twenty times?
    # The two other lines of the figure win too, once they repeat.
    assert min(wins[name][-1]["share"] for name in (w05.BEGINNING, w05.SCRAMBLED)) > 0.99
    assert written["example"]["loops"] and written["fewer"] == 0
    for name in w05.KINDS:
        assert name in printed
    assert written["example"]["prompt"] not in printed  # the question that comes later


@torch.no_grad()
def test_the_later_run_scores_the_saved_texts(model):
    """The first text, one try, with stock GPT-2."""
    item, tokenizer = stored()["texts"][0], core.load()[0]
    prompt = [tokenizer.bos_token_id, *tokenizer(item["prompt"]).input_ids]
    tokens = torch.tensor([prompt + item["1"]])
    logits = model(tokens).logits
    start = len(prompt) - 1
    ours = w05.mean_log_prob(w05.run(tokens)[:, start:], tokens[:, start:])
    theirs = -functional.cross_entropy(logits[0, start:-1], tokens[0, start + 1 :])
    assert_close(ours[0], theirs, atol=1e-3, rtol=1e-4)


def test_guide_shows_the_real_texts():
    result = core.saved("W05")
    text = " ".join(guide().replace("\n> ", " ").replace("*", "").split())
    assert result["example"][w05.RANDOM] in text
    assert result["example"][w05.REAL][:100] in text
    assert core.saved("W05_written")["example"]["16"][:100] in text


def test_guide_quotes_the_other_models():
    """From the longer run."""
    text = guide()
    rows = {name: row["first"] for name, row in core.saved("W05_models").items()}
    ours, smol, qwen = rows.values()

    def percent(row: dict) -> str:
        return w05.percent(row["share"])

    length = [percent(ours["copies or length"][unit]) for unit in ("12", "6", "3")]
    three = [percent(row["wins"][2]) for row in (smol, qwen)]
    quotes = [
        (
            f"2 copies of 12 random words win {length[0]} of the time, 4 copies of 6 win "
            f"{length[1]}, and 8 copies of 3 win {length[2]}"
        ),
        f"three copies of 3 words win only {percent(ours['three copies']['3'])}",
        f"win {three[0]} of the time in SmolLM2 and {three[1]} in Qwen2.5",
    ]
    assert not [quote for quote in quotes if quote not in text]
    for row in rows.values():  # with as many copies, longer ones win more often
        few, more = (row["three copies"][unit]["share"] for unit in ("3", "6"))
        assert few < more < row["wins"][2]["share"]
    first = [one["share"] for one in core.saved("W05")["wins"][w05.RANDOM]]
    assert [one["share"] for one in ours["wins"]] == pytest.approx(first)


@torch.no_grad()
def test_the_mistake_does_what_the_guide_says(model):
    texts = w05.make_texts()
    end = 1 + 2 * w05.UNIT
    scores = {
        name: torch.stack(
            [broken()(logits[:, :stop], tokens[:, :stop]) for stop in (1 + w05.UNIT, end)]
        )
        for name in (w05.RANDOM, w05.REAL)
        for tokens in [texts[name][:, :end]]
        for logits in [w05.run(tokens)]
    }
    pairs = zip(scores[w05.RANDOM], scores[w05.REAL], strict=True)
    one, two = (w05.percent(w05.share_won(*pair)["share"]) for pair in pairs)
    assert f"win {two} of the time after only two copies, and {one} of the time" in guide()


def test_the_figure_can_show_the_mistake():
    result = core.saved("W05")
    for row in result["wins"].values():
        row.reverse()
    assert w05.draw(result).axes
