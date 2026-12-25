"""Compare W04 with stock GPT-2, wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import gpt2_core as core
from . import w04

FRANCE, ITALY = (w04.PROMPT.format(country) for country in ("France", "Italy"))


@pytest.fixture(scope="module")
def model():
    try:
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w04.BROKEN), namespace)  # noqa: S102
    return namespace["broken_swap_word"]


# The exercise


def one_prompt_at_a_time(states, place, donors, finish, own, new):
    words = []
    for row, donor in enumerate(donors):
        edited = torch.cat([states[:, :place], donors[:, None], states[:, place + 1 :]], dim=1)
        assert torch.equal(edited[row, place], donor)
        words.append(int(finish(edited)[row].argmax()))
    kept = sum(word == one for word, one in zip(words, own.tolist(), strict=True)) / len(words)
    moved = sum(word == one for word, one in zip(words, new.tolist(), strict=True)) / len(words)
    return [kept, moved, 1 - kept - moved]


def in_one_tensor(states, place, donors, finish, own, new):
    """A mask instead of an assignment, softmax before the best word, and double precision."""
    here = (torch.arange(states.shape[1]) == place)[None, :, None]
    best = finish(torch.where(here, donors[:, None], states)).softmax(-1).max(-1).indices
    hits = torch.stack([best == own, best == new, (best != own) & (best != new)])
    return hits.double().mean(1)


@pytest.mark.parametrize("answer", [w04.swap_word, one_prompt_at_a_time, in_one_tensor])
def test_check_accepts_correct_answers(answer):
    w04.check(answer)


def edit(where=lambda place: place, donor=lambda donors: donors, share=lambda hits: hits.mean()):
    """The solution with one part replaced."""

    def answer(states, place, donors, finish, own, new):
        edited = states.clone()
        chosen = where(place)
        edited[:, chosen] = donor(donors)[:, None] if isinstance(chosen, slice) else donor(donors)
        best = finish(edited).argmax(-1)
        kept, moved = share((best == own).float()), share((best == new).float())
        return kept, moved, 1 - kept - moved

    return answer


def in_place(states, place, donors, finish, own, new):
    states[:, place] = donors
    return w04.swap_word(states, place, donors, finish, own, new)


def forgets_the_edit(states, place, donors, finish, own, new):
    return w04.swap_word(states, place, states[:, place], finish, own, new)


def swapped_answers(states, place, donors, finish, own, new):
    return w04.swap_word(states, place, donors, finish, new, own)


def only_the_two(states, place, donors, finish, own, new):
    kept, moved, _ = w04.swap_word(states, place, donors, finish, own, new)
    return kept / (kept + moved), moved / (kept + moved), 0.5


def counts(states, place, donors, finish, own, new):
    return [len(own) * share for share in w04.swap_word(states, place, donors, finish, own, new)]


def two_shares(*args):
    return w04.swap_word(*args)[:2]


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "best of all words"),
        (in_place, "Clone it first"),
        (forgets_the_edit, "never saw the donors"),
        (swapped_answers, "`own` first"),
        (only_the_two, "number of all prompts"),
        (counts, "not counts"),
        (two_shares, "three shares"),
        (edit(where=lambda place: slice(None)), "not all of them"),
        (edit(where=lambda place: 2), "Not yet"),
        (edit(where=lambda place: place - 1), "Not yet"),
        (edit(where=lambda place: -1), "Not yet"),
        (edit(donor=lambda donors: donors[:1].expand_as(donors)), "Not yet"),
        (edit(donor=lambda donors: donors.roll(1, 0)), "Not yet"),
        (edit(share=lambda hits: hits.sum() / 9), "Not yet"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w04.check(mistake)


# The experiment


@torch.no_grad()
@pytest.mark.parametrize("blocks", [0, 8, 12])
def test_no_edit_is_stock_gpt2(model, blocks):
    tokens = core.encode([FRANCE, ITALY])
    ours = w04.finish_from(blocks)(core.states(tokens)[:, blocks])
    assert_close(ours, model(tokens).logits[:, -1], atol=2e-3, rtol=1e-4)


@torch.no_grad()
def test_the_copy_matches_a_hook_on_stock_gpt2(model):
    """Copy Italy's state into the prompt about France, after eight blocks."""
    prompts = w04.Prompts(w04.PROMPT, ["France", "Italy"])
    tokenizer, _ = core.load()
    assert tokenizer.decode(core.encode([FRANCE])[0, prompts.place]) == " France"

    def hook(module, inputs, output):
        states = output[0] if isinstance(output, tuple) else output
        states[0, prompts.place] = states[1, prompts.place]

    handle = model.transformer.h[7].register_forward_hook(hook)
    try:
        stock = model(core.encode([FRANCE, ITALY])).logits[0, -1]
    finally:
        handle.remove()
    states = prompts.after(8).clone()
    states[0, prompts.place] = prompts.country(8)[1]
    assert_close(w04.finish_from(8)(states)[0], stock, atol=2e-3, rtol=1e-4)
    assert tokenizer.decode(stock.argmax()) == " Rome"


@torch.no_grad()
def test_every_donor_has_the_country_in_the_same_place(model):
    places = {
        w04.Prompts(frame, ["France", "Italy"]).place
        for frame in (w04.PROMPT, w04.LANGUAGE, w04.RIVER, *w04.SENTENCES)
    }
    assert places == {11}


@torch.no_grad()
def test_copying_a_state_onto_itself_changes_nothing(model):
    study = w04.Study(w04.swap_word, 6)
    for blocks in (0, 8):
        shares = study.shares(study.prompts, blocks, study.prompts.country(blocks))
        assert (shares["own"], shares["new"], shares["other"]) == (1, 0, 0)


def test_the_average_step_leaves_the_country_itself_out():
    states = torch.tensor([[1.0], [2.0], [6.0]])
    assert w04.others(states).tolist() == [[4.0], [3.5], [1.5]]


# The guide


def guide() -> str:
    """The W04 section, without the first-round study below it."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    return next(part for part in re.split(r"(?m)^##+ ", text) if part.startswith("W04"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W04")
    text, printed = guide(), w04.summary(result)
    parts, curves = result["after eight blocks"], result["curves"]
    others = [row["own"] for row in result["other prompts"]]
    plain, last = result["no example"], result["last word"]
    rows = (
        ("Twin: *Italy* from the same prompt", "twin"),
        ("Easy sham: *France* from the language prompt", "same country, asked about its language"),
        ("Sham: *France* from the wine sentence", "sham"),
        ("Sham + average step", "sham + average step"),
        ("Prompt − average step", "prompt - average step"),
        ("Prompt + a random step as long as the sham's", "prompt + random step"),
    )
    quotes = [
        *(
            f"| {label} | {round(row['own'] * row['prompts'])} | "
            f"{round(row['new'] * row['prompts'])} | {row['says Berlin']} |"
            for label, row in ((label, parts[name]) for label, name in rows)
        ),
        f"{w04.of(parts['twin'], 'new')} is {w04.bounds(parts['twin'], 'new')}",
        f"{w04.of(parts['sham'], 'own')} is {w04.bounds(parts['sham'], 'own')}",
        f"in {w04.percent(min(others))} to {w04.percent(max(others))} of the countries",
        f"in {w04.of(plain[w04.STRICT], 'own')} countries",
        f"{w04.percent(last['9']['own'])} of {last['9']['prompts']} countries",
    ]
    assert not [quote for quote in quotes if quote not in text]
    kept = [row["own"] for row in curves[w04.STRICT]]
    assert min(kept[:5]) > 0.95 and max(kept[7:9]) == 0  # "fine for the first four blocks"
    assert last["11"]["new"] == 1
    for name in ("sham + average step", "other prompts", "wine", "(no example", "language prompt"):
        assert name in printed


def test_guide_example_matches_the_saved_result():
    france, text = core.saved("W04")["example"][0], guide()
    assert france == {
        "country": "France",
        "next": "Italy",
        "GPT-2": "Paris",
        w04.TWIN: "Rome",
        w04.STRICT: "Berlin",
    }
    for prompt in (w04.PROMPT, w04.SHAM):
        assert prompt.format("France") in text.replace("*", "")


def test_the_mistake_does_what_the_guide_says(model):
    result = core.readable(w04.experiment(swap_word=broken()))
    text, parts = guide(), result["after eight blocks"]
    assert f"in {w04.of(parts['sham'], 'own')} countries the old capital" in text
    assert parts["sham"]["says Berlin"] == parts["sham"]["prompts"]
    assert w04.draw(result).axes
