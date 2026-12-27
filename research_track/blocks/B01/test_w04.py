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


def with_numpy(states, place, donors, finish, own, new):
    """The best words as an array, and an array of shares."""
    edited = states.clone()
    edited[:, place] = donors
    best = finish(edited).argmax(-1).numpy()
    kept, moved = (best == own.numpy()).mean(), (best == new.numpy()).mean()
    return torch.tensor([kept, moved, 1 - kept - moved]).numpy()


def one_prompt_in_a_batch(states, place, donors, finish, own, new):
    """GPT-2 only ever sees a single prompt."""
    rows = [slice(row, row + 1) for row in range(len(own))]
    shares = [
        w04.swap_word(states[row], place, donors[row], finish, own[row], new[row]) for row in rows
    ]
    return torch.tensor(shares).mean(0)


@pytest.mark.parametrize(
    "answer",
    [w04.swap_word, one_prompt_at_a_time, one_prompt_in_a_batch, in_one_tensor, with_numpy],
)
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


def signed(hit):
    """Subtract the token ids instead of comparing them."""

    def answer(states, place, donors, finish, own, new):
        edited = states.clone()
        edited[:, place] = donors
        best = finish(edited).argmax(-1)
        kept, moved = hit(best - own).float().mean(), hit(best - new).float().mean()
        return kept, moved, 1 - kept - moved

    return answer


def another_place(states, place, donors, finish, own, new):
    """The middle word, wherever the country stands."""
    return w04.swap_word(states, (states.shape[1] - 1) // 2, donors, finish, own, new)


def a_whole_prompt(states, place, donors, finish, own, new):
    edited = states.clone()
    edited[place] = donors
    return w04.swap_word(edited, place, donors, finish, own, new)


def forgets_the_edit_one_by_one(states, place, donors, finish, own, new):
    """Right shapes, wrong states, one prompt at a time."""
    return one_prompt_in_a_batch(states, place, states[:, place], finish, own, new)


def two_shares(*args):
    return w04.swap_word(*args)[:2]


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "best of all words"),
        (in_place, "Clone it first"),
        (forgets_the_edit, "never saw the donors"),
        (forgets_the_edit_one_by_one, "never saw the donors"),
        (another_place, "Not yet"),
        (a_whole_prompt, "holds the prompts, and the second the words"),
        (swapped_answers, "`own` first"),
        (only_the_two, "number of all prompts"),
        (counts, "between 0 and 1"),
        (signed(lambda gap: 1 - gap), "between 0 and 1"),
        (signed(lambda gap: 1 - gap.sign()), "between 0 and 1"),
        (signed(lambda gap: 1 - gap.clamp(max=1)), "between 0 and 1"),
        (signed(lambda gap: gap <= 0), "between 0 and 1"),
        (signed(lambda gap: gap), "between 0 and 1"),
        (two_shares, "three numbers"),
        (lambda *args: w04.swap_word(*args)[0], "three numbers"),
        (edit(share=lambda hits: hits), "three numbers"),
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
    frames = (w04.PROMPT, w04.LANGUAGE, w04.NAME, *w04.SENTENCES, *w04.DONORS, *w04.WRONG)
    assert {w04.Prompts(frame, ["France", "Italy"]).place for frame in frames} == {11}


def test_you_can_try_a_sentence_of_your_own(model, capsys):
    """The line from the guide, a saved donor, and one with the country in another place."""
    (mine,) = re.findall(r'w04\.try_sham\("(.+?)"\)', guide())
    w04.try_sham(mine)
    assert mine in (printed := capsys.readouterr().out) and "position" not in printed
    best, *_, anna = core.saved("W04_donors")["donors"]
    assert anna["sentence"] == mine and f"old capital {w04.of(anna, 'own')}" in printed
    w04.try_sham(best["sentence"])
    assert f"old capital {w04.of(best, 'own')}" in capsys.readouterr().out
    w04.try_sham("The wine from {} is")
    assert "position changes, too" in capsys.readouterr().out
    with pytest.raises(ValueError, match="where the country goes"):
        w04.try_sham("The wine from France is")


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
    later = core.saved("W04_donors")
    plain, (*donors, anna) = result["no example"], later["donors"]
    vienna = later["wrong examples"][0]
    kept = [round(row["own"] * row["prompts"]) for row in donors]
    for number, row in zip((2, 3, 1, 4), donors, strict=True):  # as the guide lists them
        sentence = row["sentence"].format("France").removesuffix(" is")
        assert f"\n{number}. *{sentence}*\n" in text
    rows = (
        ("Twin: *Italy* from the same prompt", w04.TWIN),
        ("Easy sham: *France* from the language prompt", w04.EASY),
        ("Sham: *France* from the wine sentence", w04.STRICT),
    )
    quotes = [
        *(
            f"| {label} | {round(row['own'] * row['prompts'])} | "
            f"{round(row['new'] * row['prompts'])} | {row['says Berlin']} |"
            for label, row in ((label, parts[name]) for label, name in rows)
        ),
        f"{w04.of(parts['twin'], 'new')} is {w04.bounds(parts['twin'], 'new')}",
        f"{w04.of(parts['sham'], 'own')} is {w04.bounds(parts['sham'], 'own')}",
        (
            f"The second. It keeps {w04.of(donors[0], 'own')} old capitals. The third keeps "
            f"{kept[1]}, the first {kept[2]} and the fourth {kept[3]}."
        ),
        f"in {w04.of(plain[w04.STRICT], 'own')} countries",
        f"still gives *{vienna['says']}*, {vienna['times']} times out of {vienna['prompts']}",
        f"It keeps {w04.of(anna, 'own')} capitals, and GPT-2 says *Berlin* for {anna['says Berlin']}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert "Germany is Vienna" in vienna["prompt"]
    for name in (w04.ZEROS, w04.AVERAGE):
        assert parts[name]["says Berlin"] == parts[name]["prompts"]  # "GPT-2 says Berlin as well"
    sham = [row["own"] for row in curves[w04.STRICT]]
    assert min(sham[:5]) > 0.95 and max(sham[7:9]) == 0  # what the figure shows
    for name in ("wine", "(no example", "zeros"):
        assert name in printed
    for sentence in (*w04.DONORS, "average step"):  # the questions that come later
        assert sentence.format("...") not in printed


def test_guide_quotes_the_other_models():
    """From the longer run."""
    rows = [row["first"] for row in core.saved("W04_models").values()]
    text = guide()

    def others(row: dict) -> str:
        """The four ordinary sentences besides the one about wine."""
        kept = [row["donors"][one]["copied"] for one in w04.SENTENCES if one != w04.SHAM]
        assert min(kept) >= row["donors"][w04.SHAM]["copied"]  # "wine is our hardest sentence"
        return f"{min(kept)} to {max(kept)} of {row['countries']}"

    sham, fourth = (
        [f"{row['donors'][one]['copied']} of {row['countries']}" for row in rows]
        for one in (w04.SHAM, w04.DONORS[3])
    )
    quotes = [
        f"it keeps {sham[1]} capitals in SmolLM2 and {sham[2]} in Qwen2.5",
        f"keeps {fourth[1]} and {fourth[2]} in the other two",
        *(others(row) for row in rows),
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert fourth[0].startswith("0 ")  # "which never works there"
    for row in rows:
        window, wine = row["window"], row["donors"][w04.SHAM]
        assert window == list(range(min(window), max(window) + 1))  # one window without holes
        assert row["blocks"] in window and row["blocks"] * 3 == row["of"] * 2
        assert wine["example"] > (row["countries"] - wine["copied"]) / 2  # "the usual wrong answer"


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


@torch.no_grad()
def test_the_mistake_does_what_the_guide_says(model):
    study = w04.Study(broken(), None)
    sham = w04.after_eight_blocks(study, w04.all_donors(study))[w04.STRICT]
    assert f"in {w04.of(sham, 'own')} countries the old capital" in guide()
    assert sham["says Berlin"] == sham["prompts"]


def test_the_mistake_runs_and_draws(model):
    result = core.readable(w04.experiment(swap_word=broken(), count=3))
    assert "says Berlin" in w04.summary(result)
    assert w04.draw(result).axes


def test_the_later_run_repeats_itself(model):
    first, second = (core.readable(w04.better_donors(count=4)) for _ in range(2))
    assert first == second
    printed = w04.donors_summary(first)
    for sentence in (*w04.DONORS, w04.NAME, *w04.SENTENCES):
        assert sentence.format("...") in printed
