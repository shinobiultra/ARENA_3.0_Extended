"""Check W05's second exercise against wrong scores, the model and its saved results."""

import json
import re
from itertools import pairwise
from textwrap import dedent
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import decoders, w05, w05_models, w05b
from . import gpt2_core as core


@pytest.fixture(scope="module")
def model():
    try:
        return decoders.load("GPT-2")
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w05b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_new_words_score"]


# The exercise


def with_a_table_of_pairs(log_probs, tokens):
    new = ~w05b.is_old(tokens)
    return (log_probs * new).sum(1) / new.sum(1)


def one_word_at_a_time(log_probs, tokens):
    scores = []
    for row, words in zip(log_probs.tolist(), tokens.tolist(), strict=True):
        pairs = list(zip([None, *words], words, strict=False))
        kept = [value for at, value in enumerate(row) if pairs[at] not in pairs[:at]]
        scores.append(sum(kept) / len(kept))
    return torch.tensor(scores, dtype=torch.float64)


@pytest.mark.parametrize(
    "answer", [w05b.new_words_score, with_a_table_of_pairs, one_word_at_a_time]
)
def test_check_accepts_correct_answers(answer):
    w05b.check(answer)


def keeping(rule):
    """The average over the words that a rule keeps."""

    def answer(log_probs, tokens):
        keep = torch.tensor(
            [[rule(row, at) for at in range(len(row))] for row in tokens.tolist()]
        ).float()
        return (log_probs * keep).sum(1) / keep.sum(1)

    return answer


def pair_is_new(row, at):
    return at == 0 or (row[at - 1], row[at]) not in list(pairwise(row[:at]))


def triple_is_new(row, at):
    runs = [tuple(row[end - 2 : end + 1]) for end in range(2, at)]
    return at < 2 or tuple(row[at - 2 : at + 1]) not in runs


def one_memory_for_all(log_probs, tokens):
    """The pairs of the first text also count for the second one."""
    scores, seen = [], set()
    for row, words in zip(log_probs, tokens.tolist(), strict=True):
        new = [0]
        for at in range(1, len(words)):
            if (words[at - 1], words[at]) not in seen:
                new.append(at)
            seen.add((words[at - 1], words[at]))
        scores.append(row[new].mean())
    return torch.stack(scores)


def only_the_last(count):
    """A memory that forgets. With eight pairs, every word of our loops looks new."""

    def answer(log_probs, tokens):
        scores = []
        for row, words in zip(log_probs, tokens.tolist(), strict=True):
            pairs = list(pairwise(words))
            new = [0, *(at + 1 for at, one in enumerate(pairs) if one not in pairs[:at][-count:])]
            scores.append(row[new].mean())
        return torch.stack(scores)

    return answer


def ids_in_one_string(log_probs, tokens):
    """1, 23 and 12, 3 look the same."""
    scores = []
    for row, words in zip(log_probs, tokens.tolist(), strict=True):
        pairs = [f"{one}{two}" for one, two in pairwise(words)]
        new = [0, *(at + 1 for at, pair in enumerate(pairs) if pair not in pairs[:at])]
        scores.append(row[new].mean())
    return torch.stack(scores)


def in_place(log_probs, tokens):
    log_probs[w05b.is_old(tokens)] = 0
    return log_probs.sum(1) / (~w05b.is_old(tokens)).sum(1)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "divide by all words"),
        (w05b.usual, "still the usual score"),
        (lambda x, t: (x * ~w05b.is_old(t)).sum(1), "Take the average"),
        (keeping(lambda row, at: not pair_is_new(row, at)), "Keep the new ones"),
        (keeping(lambda row, at: row[at] not in row[:at]), "every word that came before"),
        (keeping(lambda row, at: at > 0 and pair_is_new(row, at)), "first word is new"),
        (keeping(lambda row, at: at + 1 == len(row) or pair_is_new(row, at + 1)), "second one"),
        (keeping(triple_is_new), "Not yet"),
        (one_memory_for_all, "Not yet|In a text without"),
        *((only_the_last(count), "forget the first pairs") for count in (5, 8, 11, 50)),
        (ids_in_one_string, "mix up the pairs"),
        (in_place, "changed its inputs"),
        (lambda x, t: w05b.new_words_score(x, t).mean(), "one number per text"),
        (lambda x, t: w05b.new_words_score(x, t).squeeze(), "one number per text"),
        (lambda x, t: w05b.new_words_score(x, t).tolist(), "one number per text"),
        (lambda x, t: None, "one number per text"),
        (lambda x, t: -w05b.new_words_score(x, t), "In a text without|Not yet"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w05b.check(mistake)


# The property that the experiment rests on


def test_another_copy_hardly_changes_the_new_score():
    """All words of a third copy are old. The first word of the second copy is still new."""
    words = torch.arange(12).repeat(1, 5)
    assert w05b.is_old(words).sum().item() == 60 - 13
    given = -torch.rand(1, 60, generator=torch.Generator().manual_seed(0))
    two, five = (w05b.new_words_score(given[:, :end], words[:, :end]) for end in (24, 60))
    assert_close(two, five)

    # In a paragraph only the first copy starts without a space. Both pairs change.
    spaced = torch.tensor([w05.copies_of(list(range(12)), spaced=12, copies=5)])
    assert_close(w05b.new_words_score(given, spaced), given[:, :14].mean(1))


# The experiment


@torch.no_grad()
def test_the_log_probabilities_are_those_of_the_first_exercise(model):
    texts = w05b.make_texts(model, 2, copies=3)
    for tokens in texts.values():
        ours = w05b.log_probs(model, tokens)
        full = torch.cat([torch.full((2, 1), w05b.start(model)), tokens], dim=1)
        assert ours.shape == tokens.shape
        theirs = w05.mean_log_prob(model.model(full).logits, full)
        assert_close(w05b.usual(ours, tokens), theirs, atol=1e-3, rtol=1e-4)


def test_each_paragraph_meets_its_own_beginning(model):
    texts = w05b.make_texts(model, 3, copies=4)
    real, own, loop = (texts[name] for name in (w05.REAL, w05b.OWN_START, w05b.LOOP))
    assert real.shape == own.shape == loop.shape == (3, 4 * w05b.UNIT)
    tokenizer: Any = model.tokenizer
    for once, often in zip(real[:, : w05b.UNIT], own, strict=True):
        assert tokenizer.decode(often) == " ".join([tokenizer.decode(once)] * 4)
    assert torch.equal(
        loop, w05.make_texts(w05b.COUNT)[w05.RANDOM][:3, 1 : 1 + w05b.UNIT].repeat(1, 4)
    )


def test_a_score_that_says_nothing_loses_half_the_time(model):
    """Ties count half, so a constant doesn't look like a perfect score."""
    texts = w05b.make_texts(model, 4, copies=2)
    given = {name: torch.zeros(tokens.shape) for name, tokens in texts.items()}
    found = w05b.compare({"constant": w05b.usual}, texts, given)
    assert found["loses to its own start"]["constant"] == [2.0]
    assert found["random loop wins"]["constant"] == [0.5]


def test_the_texts_are_those_of_the_first_exercise(model):
    """The other models get them from their own tokenizer. For GPT-2, both ways agree."""
    ours, first = w05b.make_texts(model, w05b.COUNT), w05b.our_texts(w05b.COUNT, w05b.COPIES)
    for name, tokens in first.items():
        assert torch.equal(ours[name], tokens)


@torch.no_grad()
def test_the_saved_log_probabilities_are_those_of_gpt2(model):
    texts = w05b.our_texts(w05b.COUNT, w05b.COPIES)
    stored = json.loads(w05b.GIVEN.read_text(encoding="utf-8"))
    assert stored["texts"] == w05b.fingerprint(texts)  # else, run w05b --read-texts
    given = w05b.saved_or_read(texts)
    for name, tokens in texts.items():
        assert_close(given[name][::20], w05b.log_probs(model, tokens[::20]), atol=2e-3, rtol=1e-3)


@torch.no_grad()
def test_other_texts_go_through_gpt2(model):
    texts = {name: tokens[:2, :24] for name, tokens in w05b.our_texts(4, 2).items()}
    given = w05b.saved_or_read(texts)
    for name, tokens in texts.items():
        assert_close(given[name], w05b.log_probs(model, tokens))


@torch.no_grad()
def test_you_can_try_a_loop_of_your_own(model, capsys):
    """The line from the guide, the winner, and a text that GPT-2 can't read."""
    (mine,) = re.findall(r'w05b --try "(.+?)"', guide())
    assert mine == w05b.FIRST_TRY
    w05b.try_loop(mine)
    winner, _, first = core.saved("W05b_loops")["by hand"]
    assert f"it beats {first['beats']:g} of 40 paragraphs" in capsys.readouterr().out
    w05b.try_loop(winner["sentence"])
    printed = capsys.readouterr().out
    assert "it beats 40 of 40 paragraphs" in printed and "'I'" in printed
    with pytest.raises(ValueError, match="can read about 1000"):
        w05b.try_loop("word " * 200)


def test_both_loops_leave_out_the_same_ambiguous_endings():
    spans = ["Who won?", "She said 'No.' We left.", "Two steps: 1.", "We don't know."]
    twelve = torch.tensor([0.0, 1.0, 1.0, 0.0])
    split = torch.tensor([1.0, 1.0, 0.0, 0.5])
    assert w05b.clear_sentences(spans, twelve, split) == {
        "passages": 2,
        "skipped rows": [1, 2],
        "lose to 12 tokens": 0.0,
        "lose to first sentence": 1.5,
    }


def test_the_clear_sentences_fit_inside_the_passages(model):
    real = w05b.our_texts(w05b.COUNT, w05b.COPIES)[w05.REAL]
    spans, tokenizer = w05b.opening_spans(), core.load()[0]
    skipped = [i for i, span in enumerate(spans) if not w05b.clear_ending(span)]
    assert skipped == [14, 35, 36, 39]
    openings = core.saved("W05b_loops")["opening loops"]
    assert skipped == openings["clear first sentences"]["skipped rows"]
    assert max(len(tokenizer(span).input_ids) for span in spans) == openings["longest copy"]
    for i, (span, tokens) in enumerate(zip(spans, real, strict=True)):
        if i not in skipped:
            assert tokenizer.decode(tokens).startswith(span)
            assert span[-1] in ".!?" and len(span.split()) > 2


def test_the_worst_window_is_the_worst_one():
    given = -torch.ones(1, 40)
    given[0, 10:22] = -5
    assert w05b.worst_window(given, torch.zeros(1, 40)).item() == -5


# The texts that GPT-2 wrote


def stored() -> dict:
    return json.loads(w05b.WRITTEN.read_text(encoding="utf-8"))


def test_the_saved_texts_are_complete():
    texts, first = stored(), json.loads(w05.WRITTEN.read_text(encoding="utf-8"))
    prompts = [item["prompt"] for item in texts["texts"]]
    assert sorted([*prompts, *texts["left out"]]) == sorted([*first["prompts"], *w05b.PROMPTS])
    length = w05.CHUNK * w05.CHUNKS
    old = {item["prompt"]: item for item in first["texts"]}
    for item in texts["texts"]:
        assert all(len(item[name]) == length for name in (w05b.ONE_TRY, w05b.PLAIN, w05b.NEW))
        if item["prompt"] in old:
            assert item[w05b.PLAIN] == old[item["prompt"]]["16"]
    for rows in texts["picked"].values():  # 32 prompts, 16 steps, one pick at each
        assert sum(row["picked"] for row in rows.values()) == 32 * w05.CHUNKS
        assert sum(row["tried"] for row in rows.values()) == 32 * w05.CHUNKS * w05b.TRIES
    assert "/home" not in w05b.WRITTEN.read_text(encoding="utf-8")


@torch.no_grad()
def test_with_the_usual_score_it_writes_what_the_first_exercise_writes(model, monkeypatch):
    monkeypatch.setattr(w05, "CHUNKS", 3)
    prompts = list(w05b.PROMPTS[:2])
    ours, counts = w05b.write(prompts, tries=3, score=w05b.usual, seed=5)
    assert ours.tolist() == w05.write(prompts, tries=3, seed=5)
    assert counts.sum(1).tolist() == [2 * 3 * 3, 2 * 3]


def test_a_small_run_repeats_itself(model):
    first, second = (core.readable(w05b.experiment(count=4, copies=3)) for _ in range(2))
    assert first == second
    assert w05b.NEW in w05b.summary(first)
    assert w05b.draw(first).axes


def test_the_mistake_does_what_the_guide_says(model):
    """If an old word counts as 0, every copy helps the loop."""
    found = w05b.experiment(new_words_score=broken())
    lost, wins = (
        found[key][w05b.NEW][-1] for key in ("loses to its own start", "random loop wins")
    )
    assert (
        f"With six copies, all {lost:g} paragraphs lose again, and random words win every time"
        in guide()
    )
    assert lost == found["paragraphs"] == 40 and wins == 1
    assert w05b.draw(core.readable(found)).axes


# The guide


def guide() -> str:
    """W05's second exercise, without the parts below it."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    section = re.split(r"(?m)^## ", text.split("\n## W05 ")[1])[0]
    return re.split(r"(?m)^### ", section.split("### Second exercise")[1])[0]


def minus(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace("-", "−")


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W05b"), guide()
    labels = "The usual score", "The worst twelve tokens", "New words only"
    lost, wins = result["loses to its own start"], result["random loop wins"]
    count = result["paragraphs"]
    quotes = [
        f"| {label} | {w05b.percent(wins[name][-1])} | {lost[name][-1]:g} of {count} |"
        for label, name in zip(labels, (w05b.PLAIN, w05b.WINDOW, w05b.NEW), strict=True)
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert f"(With two copies, {lost[w05b.NEW][0]:g} of {count} lose under your score." in text
    assert max(lost[w05b.NEW]) < count / 4 and "your score stops most of these loops" in text
    first = core.saved("W05")["wins"][w05.RANDOM][1:]
    assert wins[w05b.PLAIN] == [row["share"] for row in first]  # the same texts, the same numbers
    printed = w05b.summary(result)
    assert w05b.BY_HAND[0] not in printed  # what comes later


def test_guide_quotes_the_loops():
    """The second answer: a sentence of ours, and what GPT-2 wrote."""
    result, text = core.saved("W05b_loops"), guide()
    (winner, alphabet, first), written = result["by hand"], result["written by GPT-2"]
    one, usual, new = (w05b.percent(row["mean"]) for row in written["repeats"].values())
    lost = core.saved("W05b")["loses to its own start"][w05b.NEW][-1]
    gap = written["fewer repeats than with the usual score"]
    openings = result["opening loops"]
    split, clear = openings["punctuation split"], openings["clear first sentences"]
    assert clear["skipped rows"] == [14, 35, 36, 39]
    assert clear["passages"] == result["paragraphs"] - len(clear["skipped rows"])
    assert gap["interval"][0] > 0  # "Repeated runs fall", also prompt by prompt
    paragraph, copy, six = result["average new words score"].values()
    quotes = [
        f"*{winner['sentence']}*",
        f"beats all {winner['paragraphs']}",
        minus(winner["new words score"]),
        minus(winner["best paragraph"]),
        minus(alphabet["new words score"]),
        f"{len(winner['new words'])} of the loop's {winner['tokens']} tokens",
        (
            f"One copy alone scores {minus(copy, 1)} on average, the {w05.LENGTH}-token passage "
            f"{minus(paragraph, 1)}"
        ),
        f"first word gets {minus(result['first word of the second copy'], 1)}",
        (
            f"{w05.LENGTH}-token passage, {result['paragraphs that lose to one copy']:g} of "
            f"{result['paragraphs']} passages lose instead of {lost:g}."
        ),
        f"Now {split['paragraphs that lose']:g} of {result['paragraphs']} passages lose.",
        (
            f"The longest copy took {openings['longest copy']} tokens from a paragraph we judged "
            f"on just its first {w05.LENGTH}."
        ),
        (
            f"Of the same {clear['passages']} passages, {clear['lose to 12 tokens']:g} lose to "
            f"six copies of their first {w05.UNIT} tokens and {clear['lose to first sentence']:g} "
            f"lose to six copies of their first sentence."
        ),
        "python -m research_track.blocks.B01.w05b --loops",
        f"for {written['prompts']} prompts",
        f"Repeated runs fall from {usual} to {new}, but a single try has {one}.",
    ]
    assert winner["beats"] == alphabet["beats"] == winner["paragraphs"]
    assert first["beats"] < first["paragraphs"] / 2  # "This one doesn't."
    assert not [quote for quote in quotes if quote not in text]
    none, *_, five = (row["picked"] / row["tried"] for row in written["picked"][w05b.NEW].values())
    assert five > none  # "it can pay to stand still"
    assert six < copy < paragraph  # the two terms at the restart lower the average
    printed = w05b.loops_summary(result)
    assert not [one for one in (paragraph, copy, six) if f"{one:.2f}" not in printed]
    assert w05b.shares(split) in printed
    assert f"longest copy {openings['longest copy']} tokens" in printed
    assert f"skip rows {clear['skipped rows']}" in printed
    assert f"same {clear['passages']} passages, {clear['lose to 12 tokens']:g} lose" in printed
    assert f"and {clear['lose to first sentence']:g} to {w05.COPIES} copies" in printed
    for row in written["repeats"].values():
        assert w05b.shares(row) in printed


def test_guide_quotes_the_other_models():
    """From the longer run."""
    smol, qwen = (
        [f"{rows[-1]:g}" for rows in row["second"]["loses to its own start"].values()]
        for name, row in core.saved("W05_models").items()
        if name != "GPT-2"
    )
    assert (
        f"In SmolLM2, the last column reads {smol[0]}, {smol[1]} and {smol[2]}, and in Qwen2.5 "
        f"{qwen[0]}, {qwen[1]} and {qwen[2]}."
    ) in guide()
    assert max(float(row[2]) for row in (smol, qwen)) < 10  # "most of the loops", here, too


def test_looking_back_only_repeats_numbers_of_the_weeks():
    """Each number of the last exercise stands in the week that it's about, where a test checks it."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    weeks = {part[:3]: part for part in re.split(r"(?m)^## (?=W\d\d)", text)[1:]}
    weeks["W05"], back = weeks["W05"].split("### Looking back")
    back = back.split("\n### ")[0]
    assert "this score stops most of our loops made from the first 12 tokens" in back
    for week, numbers in {
        "W04": ("36 of 36", "0 of 36"),
        "W05": ("3 of 40", "*I don't know what to do.*", "beats all 40"),
        "W01": ("21%", "2%"),
        "W03": ("61%", "1%", "58%"),
        "W02": ("53%", "6.3%"),
    }.items():
        assert not [one for one in numbers if one not in back or one not in weeks[week]]


def test_the_longer_run_repeats_the_short_one():
    short, long = core.saved("W05b"), core.saved("W05_models")["GPT-2"]["second"]
    assert long["loses to its own start"] == short["loses to its own start"]
    for name, wins in short["random loop wins"].items():
        assert long["random loop wins"][name] == pytest.approx(wins)


def test_the_figures_draw_from_the_saved_results():
    assert w05b.draw(core.saved("W05b")).axes
    assert w05_models.draw(core.saved("W05_models")).axes
