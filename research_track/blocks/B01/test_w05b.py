"""Check W05's second exercise against wrong scores, the model and its saved results."""

import json
import re
from itertools import pairwise
from textwrap import dedent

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
        (in_place, "changed its inputs"),
        (lambda x, t: w05b.new_words_score(x, t).mean(), "one number per text"),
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
    assert torch.equal(own, real[:, : w05b.UNIT].repeat(1, 4))
    assert torch.equal(
        loop, w05.make_texts(w05b.COUNT)[w05.RANDOM][:3, 1 : 1 + w05b.UNIT].repeat(1, 4)
    )


def test_the_worst_window_is_the_worst_one():
    given = -torch.ones(1, 40)
    given[0, 10:22] = -5
    assert w05b.worst_window(given, None).item() == -5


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
    prompts = w05b.PROMPTS[:2]
    ours, counts = w05b.write(prompts, tries=3, score=w05b.usual, seed=5)
    assert ours.tolist() == w05.write(prompts, tries=3, seed=5)
    assert counts.sum(1).tolist() == [2 * 3 * 3, 2 * 3]


def test_a_small_run_repeats_itself(model):
    first, second = (core.readable(w05b.experiment(count=4, copies=3)) for _ in range(2))
    assert first == second
    assert w05b.NEW in w05b.summary(first)
    assert w05b.draw(first).axes


# The guide


def guide() -> str:
    """W05's second exercise, without the parts below it."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    section = re.split(r"(?m)^## ", text.split("\n## W05 ")[1])[0]
    return re.split(r"(?m)^### ", section.split("### Second exercise")[1])[0]


def ten_copies(row: dict) -> list[str]:
    """What the guide's first table says about each score, at the largest number of copies."""
    return [
        f"{w05b.percent(row['random loop wins'][name][-1])} | "
        f"{row['loses to its own start'][name][-1]} of {row['paragraphs']}"
        for name in (w05b.PLAIN, w05b.WINDOW, w05b.NEW)
    ]


def test_guide_quotes_the_saved_result():
    result = core.saved("W05b")
    text, written = guide(), result["written by GPT-2"]
    labels = "The usual score", "The worst twelve tokens", "New words only"
    quotes = [
        f"| {label} | {cells} |" for label, cells in zip(labels, ten_copies(result), strict=True)
    ]
    quotes += [
        f"| {label} | {w05b.shares(written['rows'][name]['repeats'])} |"
        for label, name in (
            ("Nobody, one try", w05b.ONE_TRY),
            ("The usual score", w05b.PLAIN),
            ("New words only", w05b.NEW),
        )
    ]
    gap = written["fewer repeats than with the usual score"]
    bakery, concert = (
        [w05b.percent(row[name]["repeats"]) for name in (w05b.PLAIN, w05b.NEW)]
        for row in written["examples"].values()
    )
    none, *_, five = (row["picked"] / row["tried"] for row in written["picked"][w05b.NEW].values())
    assert five > none  # "it can pay to stand still"
    quotes += [
        f"for {written['prompts']} prompts",
        f"{100 * gap['mean']:.0f} points fewer [{', '.join(f'{100 * x:.0f}' for x in gap['interval'])}]",
        f"({bakery[0]} repeated before, {bakery[1]} now)",
        f"with either score, {concert[0]} repeated",
        f"up to {max(result['loses to its own start'][w05b.NEW])} lose",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert tuple(written["examples"]) == w05b.SHOWN and concert[0] == concert[1]
    assert w05b.SHOWN[1] in text
    code = written["examples"][w05b.SHOWN[0]][w05b.NEW]["text"]
    assert "window._taboola" in code  # "website code took its place"
    printed = w05b.summary(result)
    for name in (w05b.ONE_TRY, w05b.PLAIN, w05b.NEW):
        assert w05b.shares(written["rows"][name]["repeats"]) in printed


def test_guide_quotes_the_other_models():
    """From the longer run."""
    smol, qwen = (
        [str(rows[-1]) for rows in row["second"]["loses to its own start"].values()]
        for name, row in core.saved("W05_models").items()
        if name != "GPT-2"
    )
    assert (
        f"In SmolLM2, the last column reads {smol[0]}, {smol[1]} and {smol[2]}, and in Qwen2.5 "
        f"{qwen[0]}, {qwen[1]} and {qwen[2]}."
    ) in guide()


def test_looking_back_only_repeats_numbers_of_the_weeks():
    """Each number of the last exercise stands in the week that it's about, where a test checks it."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    weeks = {part[:3]: part for part in re.split(r"(?m)^## (?=W\d\d)", text)[1:]}
    weeks["W05"], back = weeks["W05"].split("### Looking back")
    back = back.split("\n### ")[0]
    for week, numbers in {
        "W04": ("36 of 36", "0 of 36"),
        "W05": ("0 of 40", "16%", "1%"),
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
