"""Compare W01 with stock GPT-2, wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

from . import gpt2_core as core
from . import w01


@pytest.fixture(scope="module")
def model():
    try:
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w01.BROKEN), namespace)  # noqa: S102
    return namespace["broken_answer_changes"]


# The exercise


def with_where(run, states, position, donors):
    here = torch.arange(states.shape[1]) == position
    edited = torch.where(here[None, :, None], donors[:, None], states)
    return (run(edited).max(-1).indices != run(states).max(-1).indices).int()


def with_cat(run, states, position, donors):
    parts = states[:, :position], donors[:, None], states[:, position + 1 :]
    before = run(states).argmax(-1)
    return ~torch.eq(run(torch.cat(parts, dim=1)).argmax(-1), before)


def puts_it_back(run, states, position, donors):
    """No copy, but the first run is over before the edit, and the edit gets undone."""
    before, old = run(states).argmax(-1), states[:, position].clone()
    states[:, position] = donors
    after = run(states).argmax(-1)
    states[:, position] = old
    return before != after


def as_a_list(*args):
    return w01.answer_changes(*args).tolist()


@pytest.mark.parametrize(
    "answer", [w01.answer_changes, with_where, with_cat, puts_it_back, as_a_list]
)
def test_check_accepts_correct_answers(answer):
    w01.check(answer)


def swap(place=lambda position: position, new=lambda old, donors: donors):
    """The right function, except for where the donors go or what they become."""

    def answer(run, states, position, donors):
        edited = states.clone()
        edited[:, place(position)] = new(states[:, position], donors)
        return run(edited).argmax(-1) != run(states).argmax(-1)

    return answer


def all_positions(run, states, position, donors):
    edited = donors[:, None].expand_as(states)
    return run(edited).argmax(-1) != run(states).argmax(-1)


def right(*args):
    return w01.answer_changes(*args)


def compares_scores(run, states, position, donors):
    edited = states.clone()
    edited[:, position] = donors
    return (run(edited) != run(states)).any(-1)


def subtracts_the_ids(run, states, position, donors):
    edited = states.clone()
    edited[:, position] = donors
    return run(edited).argmax(-1) - run(states).argmax(-1)


def cut_short(run, states, position, donors):
    return right(run, states[:, position:], 0, donors)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "wrote into `states`"),
        (swap(place=lambda _: 1), "at `position`"),
        (swap(place=lambda _: -1), "at `position`"),
        (swap(place=lambda position: position + 1), "at `position`"),
        (swap(new=lambda old, donors: old + donors), "Replace the old state"),
        (swap(new=lambda old, donors: donors.mean(0)), "Not yet"),
        (swap(new=lambda old, donors: donors.roll(1, 0)), "Not yet"),
        (swap(new=lambda old, donors: old), "No answer changes"),
        (all_positions, "not all of them"),
        (compares_scores, "Every answer changes"),
        (subtracts_the_ids, "don't subtract"),
        (lambda *args: None, "returns nothing"),
        (cut_short, "states of all words"),
        (lambda *args: ~right(*args), "is different now"),
        (lambda *args: right(*args).float().mean(), "per sentence"),
        (lambda *args: right(*args).float().mean().item(), "per sentence"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w01.check(mistake)


# The experiment


@pytest.fixture(scope="module")
def clock(model):
    """Three sentences and their twins with another hour, each with the question about the hour."""
    frame, pairs = w01.FRAMES["sky"], w01.PAIRS[30:33]
    own, twin = (
        core.encode([text + frame.about_hour for text in w01.write(frame, pairs, hours_on=on)])
        for on in (0, 5)
    )
    return own, twin, w01.place_that_differs(own, twin)


@torch.no_grad()
def test_states_match_stock_gpt2(model, clock):
    own, _, _ = clock
    scores = core.lens(core.states(own)[:, -1, -1])
    torch.testing.assert_close(scores, model(own).logits[:, -1], atol=1e-2, rtol=1e-4)


@torch.no_grad()
def test_a_swap_before_block_0_is_the_same_as_typing_the_other_hour(clock):
    own, twin, place = clock
    states, others = core.states(own), core.states(twin)
    edited = states[:, 0].clone()
    edited[:, place] = others[:, 0, place]
    scores = core.lens(states[:, -1, -1])
    swapped = w01.Rest(0)(edited)
    assert torch.equal(swapped, core.lens(others[:, -1, -1]))
    # So this swap moves the scores the whole way.
    old, new = own[:, place], twin[:, place]
    assert (w01.lead(scores, old, new) > 0).all() and (w01.lead(swapped, old, new) < 0).all()


@torch.no_grad()
def test_without_an_edit_the_scores_are_exactly_the_stored_ones(clock):
    own, _, place = clock
    states = core.states(own)
    scores = core.lens(states[:, -1, -1])
    for block in w01.BLOCKS:
        before = states[:, block]
        rest = w01.Rest(block, (before, scores))
        assert torch.equal(rest(before.clone()), scores)
        assert not w01.answer_changes(rest, before.clone(), place, before[:, place]).any()
        # The shortcut in `Rest` doesn't hide anything: a full run gives the same answers.
        full = w01.Rest(block)(before)
        torch.testing.assert_close(full, scores, atol=1e-3, rtol=1e-4)


def test_every_phrase_and_sentence_ends_as_planned(model):
    tokenizer, _ = core.load()
    for words, phrases in w01.BANK:
        for word in words:
            for phrase in phrases:
                assert tokenizer(phrase.format(word)).input_ids[-1] == core.token(f" {word}")
    for frame in w01.FRAMES.values():
        texts = w01.write(frame, w01.PAIRS)
        assert len(set(texts)) == 48
        w01.place_that_differs(core.encode(texts), core.encode(w01.write(frame, w01.PAIRS, 5)))


def test_the_question_cannot_change_an_earlier_state():
    for frame in core.saved("W01")["frames"].values():
        assert frame["largest difference between the questions"] == 0


# The guide


def guide() -> str:
    """The W01 section, without the first-round study below it."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    return next(part for part in re.split(r"(?m)^##+ ", text) if part.startswith("W01"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W01")
    text, printed = guide(), w01.summary(result)
    hour, other = w01.totals(result, "hour"), w01.totals(result, "other")
    news, moved = w01.totals(result, "hour", "answers with the new word"), result["moved"]["hour"]
    count, at = w01.kept(result), {block: i for i, block in enumerate(result["blocks"])}
    asked = sum(frame["of"] for frame in result["frames"].values())

    def cells(counts):
        return " | ".join(str(counts[at[block]]) for block in (0, 6, 9, 10, 11))

    gone = [frame["without the right hour"] for frame in result["frames"].values()]
    before, after = (
        sum(row[key] for row in gone) / len(gone) for key in ("cosine before", "cosine after")
    )
    rivals = result["word embeddings"]
    next_door = result["moved"]["other"][w01.NOT_ASKED]["mean"]
    assert max(other[w01.NOT_ASKED]) == 1  # "in all but one sentence at most"
    quotes = [
        "| Just before block | 0 | 6 | 9 | 10 | 11 |",
        f"| The reader names the right hour | {cells(hour[w01.READER])} |",
        f"| Swap the hour: the best word changes | {cells(hour[w01.ASKED])} |",
        f"| Swap the last word: the best word changes | {cells(hour[w01.LAST])} |",
        (
            f"just before block 0, the reader names the right hour in {hour[w01.READER][0]} "
            f"of {count} sentences"
        ),
        f"Just before block 11, it's still {hour[w01.READER][at[11]]}",
        (
            f"{hour[w01.LAST][at[10]]} answers change, "
            f"{news[w01.LAST][at[10]]} of them to the new hour"
        ),
        f"Just before block 10, it's still {w01.percent(moved[w01.ASKED]['mean'][at[10]])}",
        f"in all {moved[w01.ASKED]['sentences that move'][at[10]]} sentences",
        f"(at {w01.percent(moved['tie']['mean'][0])} on average)",
        f"the new hour wins in just {news[w01.ASKED][at[10]]} sentence.",
        f"In the other {hour[w01.ASKED][at[10]] - news[w01.ASKED][at[10]]} that change",
        (
            f"another hour, {sum(row['names another hour'] for row in gone)} of "
            f"{sum(row['of'] for row in gone)} times"
        ),
        f"from {before:.2f} to {after:.2f}",
        f"count the {count} of {asked} sentences",
        f"bank of {result['phrases in the bank']} phrases",
        f"the reader misses {hour[w01.READER][at[10]] - hour[w01.READER][at[11]]} more hours",
        f"move by {w01.percent(max(moved[w01.NOT_ASKED]['mean']))} at most, on average",
        (
            f"({w01.percent(next_door[at[0]])} just before block 0, "
            f"{w01.percent(next_door[at[10]])} just before block 10)"
        ),
    ]
    assert not [quote for quote in quotes if quote not in " ".join(text.split("\n"))]
    for name, frame in result["frames"].items():  # only the first pattern loses hours at the end
        reader = frame["words"]["hour"][w01.READER]
        assert (reader[at[11]] < reader[at[10]]) == (name == "sky")
    assert moved[w01.ASKED]["mean"][0] == 1
    assert set(hour[w01.NOT_ASKED]) == {0}  # the best word never changes
    # Around block 10 the hour's two lines cross in both panels, and so do the second fact's.
    for rows in (hour, other, {kind: moved[kind]["mean"] for kind in w01.SWAPS}):
        assert rows[w01.ASKED][at[9]] > rows[w01.LAST][at[9]]
        assert rows[w01.ASKED][at[10]] < rows[w01.LAST][at[10]]
    assert all(row["right"] == row["of"] for row in rivals.values())
    for number in ("161", "140", "125", "21%", "51%", "147", "192 of 192", "0.93", "0.87"):
        assert number in printed


def test_guide_example_matches_the_saved_result():
    shown, text = core.saved("W01")["example"], guide()
    assert f"> {shown['sentence']}" in text
    assert " · ".join(phrase for phrase, _ in shown["phrases"][f"block {w01.SHOWN}"]) in text
    assert shown["phrases"]["block 10"][0][0] == "We met at nine"
    answers = [shown["answers"]["hour"][f"block {block}"] for block in w01.BLOCKS]
    assert answers == ["two"] * 4 + ["nine"] * 2
    assert set(shown["answers"]["other"].values()) == {"blue"}


def test_the_mistake_does_what_the_guide_says(model):
    result = core.readable(w01.experiment(answer_changes=broken(), frames=1))
    rows = w01.totals(result, "hour")
    assert all(rows[kind] == [0] * len(w01.BLOCKS) for kind in w01.SWAPS)
    assert result["moved"]["hour"][w01.ASKED]["mean"][0] == 1  # the lower panel still moves
    assert rows[w01.READER][0] == w01.kept(result)
    assert w01.draw(result).axes
