"""Check W04's second exercise against wrong answers, the model and its saved results."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.nn import functional
from torch.testing import assert_close

from . import decoders, w04, w04_models, w04b
from . import gpt2_core as core


@pytest.fixture(scope="module")
def study():
    """France, Italy, Spain, Russia and China in the prompt with Germany."""
    try:
        with torch.no_grad():
            return w04b.Study("GPT-2", count=5)
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w04b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_corrected"]


# The exercise


def one_country_at_a_time(wine, prompt, noise):
    first, second = [], []
    for row in range(len(wine)):
        others = [other for other in range(len(wine)) if other != row]
        step = (prompt[others] - wine[others]).mean(0)
        first.append(wine[row] + step)
        second.append(wine[row] + noise[row] * step.norm() / noise[row].norm())
    return torch.stack(first), torch.stack(second)


def with_a_table_of_who_helps(wine, prompt, noise):
    helps = 1 - torch.eye(len(wine), dtype=torch.float64)
    step = (helps @ (prompt - wine).double()) / helps.sum(1, keepdim=True)
    random = functional.normalize(noise.double(), dim=1) * step.norm(dim=1, keepdim=True)
    return [wine + step, wine + random]


@pytest.mark.parametrize(
    "answer", [w04b.corrected, one_country_at_a_time, with_a_table_of_who_helps]
)
def test_check_accepts_correct_answers(answer):
    w04b.check(answer)


def with_step(shared, random=None):
    """Your steps, written as functions of the steps of all countries and of the noise."""

    def answer(wine, prompt, noise):
        step = shared(prompt - wine)
        default = functional.normalize(noise, dim=1) * step.norm(dim=-1, keepdim=True)
        return wine + step, wine + (random(step, noise) if random else default)

    return answer


def right(steps):
    return w04b.without_itself(steps)


def steps_alone(wine, prompt, noise):
    first, second = w04b.corrected(wine, prompt, noise)
    return first - wine, second - wine


def in_place(wine, prompt, noise):
    result = w04b.corrected(wine, prompt, noise)
    wine += 1
    return result


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "own step"),
        (with_step(lambda steps: steps.mean(0).expand_as(steps)), "part of its own average"),
        (with_step(lambda steps: -right(steps)), "wrong way"),
        (with_step(lambda steps: (steps.sum(0) - steps) / len(steps)), "that are left"),
        (with_step(lambda steps: steps.sum(0) - steps), "isn't right yet"),
        (with_step(lambda steps: steps.roll(1, 0)), "isn't right yet"),
        (with_step(lambda steps: right(steps.clamp(-10, 10))), "isn't right yet"),
        (steps_alone, "steps alone"),
        (in_place, "changed `wine`"),
        (with_step(right, lambda step, noise: noise), "length of `noise`"),
        (with_step(right, lambda step, noise: functional.normalize(noise, dim=1)), "length 1"),
        (
            with_step(right, lambda step, noise: functional.normalize(noise, dim=1) * step.norm()),
            "as long as the shared step",
        ),
        (with_step(right, lambda step, noise: step.flip(1)), "the way of `noise`"),
        (lambda *args: w04b.corrected(*args)[0], "Return two tensors"),
        (lambda *args: None, "Return two tensors"),
        (lambda *args: [one.mean(0) for one in w04b.corrected(*args)], "one row per country"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w04b.check(mistake)


def test_check_passes_states_like_the_real_ones():
    """The experiment cuts one word out of each prompt, so the rows aren't next to each other."""

    def flat(wine, prompt, noise):
        return w04b.corrected(wine.view(-1).view(wine.shape), prompt, noise)

    with pytest.raises(RuntimeError, match="view size is not compatible"):
        w04b.check(flat)


# The property that the experiment rests on


def test_a_countrys_step_does_not_know_its_own_prompt_state():
    wine, prompt, noise = torch.randn(3, 6, 8, generator=torch.Generator().manual_seed(0))
    changed = prompt.clone()
    changed[2] += 10
    before, after = (w04b.corrected(wine, one, noise)[0] for one in (prompt, changed))
    assert_close(before[2], after[2])
    assert not torch.isclose(before[[0, 1, 3, 4, 5]], after[[0, 1, 3, 4, 5]]).any()


def test_the_own_step_brings_the_answer_along():
    """For any states at all, even random numbers. That's why it always works."""
    states, prompt, noise = torch.randn(3, 6, 8, generator=torch.Generator().manual_seed(1))
    assert_close(broken()(states, prompt, noise)[0], prompt)


# The experiment


@torch.no_grad()
def test_the_copy_matches_a_hook_on_the_stock_model(study):
    """Put the corrected states of the next country into each prompt."""
    wine, prompt = study.donors(w04b.WINE), study.states[:, study.place]
    donors = w04b.corrected(wine, prompt, w04b.random_like(wine, 0))[0]

    def hook(module, inputs, output):
        states = (output[0] if isinstance(output, tuple) else output).clone()
        states[:, study.place] = donors.roll(-1, 0)
        return (states, *output[1:]) if isinstance(output, tuple) else states

    frame = w04b.FRAME.format(example="Germany", capital="Berlin")
    tokens = study.model.encode([frame.format(country) for country in study.countries])
    handle = study.model.blocks[study.blocks - 1].register_forward_hook(hook)
    try:
        stock = study.model.model(tokens).logits[:, -1]
    finally:
        handle.remove()
    edited = study.states.clone()
    edited[:, study.place] = donors.roll(-1, 0)
    assert_close(study.finish(edited), stock, atol=2e-3, rtol=1e-4)
    capitals = [" Rome", " Madrid", " Moscow", " Beijing", " Paris"]  # the next country's
    assert study.model.words(stock.argmax(-1)) == capitals


def test_it_starts_from_the_prompt_and_the_sham_of_the_first_exercise(study):
    assert w04b.FRAME.format(example="Germany", capital="Berlin") == w04.PROMPT
    assert study.countries[:2] == ["France", "Italy"] and study.blocks == w04.AFTER
    first = core.saved("W04")["after eight blocks"]
    second = core.saved("W04b")["examples"]["Germany"]
    for ours, theirs in ((w04b.RAW, w04.STRICT), (w04b.REAL, w04.TWIN)):
        row = second[ours]
        assert row["countries"] == first[theirs]["prompts"]
        assert row["example"] == first[theirs]["says Berlin"]
    assert second[w04b.REAL]["copied"] == 36 * first[w04.TWIN]["new"]


@torch.no_grad()
def test_the_right_capital_is_the_one_that_the_copy_raises(study):
    """Count one prompt at a time. The average over the other prompts gives the same order."""
    wine, count = study.donors(w04b.WINE), len(study.capitals)
    edited = study.states.clone()
    edited[:, study.place] = wine.roll(-1, 0)
    scores = study.finish(edited)[:, study.capitals].tolist()
    highest = raised = 0
    for at, row in enumerate(scores):
        others = [one for index, one in enumerate(scores) if index != at]
        above = [score - sum(column) / len(others) for score, column in zip(row, zip(*others))]
        right = (at + 1) % count
        highest += row[right] == max(row)
        raised += above[right] == max(above)
    found = study.raised(wine)
    assert (found["highest"], found["highest without the average"]) == (highest, raised)
    assert study.raised(study.states[:, study.place])["highest"] == count  # the twin


@torch.no_grad()
def test_random_numbers_only_work_with_a_countrys_own_step(study):
    """And only if we measure this step on the random numbers."""
    honest, tricked = (w04b.without_a_country(study, one) for one in (w04b.corrected, broken()))
    assert honest[w04b.SAME]["copied"] == honest[w04b.ANEW]["copied"] == 0
    assert tricked[w04b.SAME]["copied"] == 0 and tricked[w04b.ANEW]["copied"] == 5


@torch.no_grad()
def test_every_sentence_has_the_country_in_the_same_place(study):
    frames = [w04b.FRAME.format(example=one, capital=two) for one, two in w04b.EXAMPLES.items()]
    frames += [w04b.WINE, w04b.QUESTION, w04b.TEXAS, *w04_models.SENTENCES]
    assert {study.place_in(frame) for frame in frames} == {study.place}
    with pytest.raises(ValueError, match="The country is word 4 here"):
        study.donors("The wine from {} is")


@torch.no_grad()
def test_the_other_models_put_the_country_there_too():
    """Only the tokenizers, so this is quick."""
    transformers = pytest.importorskip("transformers")
    for repository, revision in decoders.MODELS.values():
        try:
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                repository, revision=revision, local_files_only=True
            )
        except OSError:
            pytest.skip(f"{repository} is not in the local cache")
        places = {
            len(tokenizer(frame.split(" {}")[0], add_special_tokens=False).input_ids)
            for frame in (w04.PROMPT, w04b.QUESTION, w04b.TEXAS, *w04_models.SENTENCES)
        }
        assert places == {10}


def test_a_small_run_repeats_itself(study):
    first, second = (core.readable(w04b.experiment(count=5)) for _ in range(2))
    assert first == second
    assert w04b.SHARED in w04b.summary(first)
    assert w04b.draw(first).axes


def test_the_window_needs_a_working_twin_and_a_failing_sham():
    rows = {"twin": [9, 9, 9, 2], "sham": [9, 4, 1, 1]}
    assert w04_models.window(rows, 9) == [1, 2]


# The guide


def guide() -> str:
    """W04's second exercise, without the bonus below it."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    section = re.split(r"(?m)^## ", text.split("\n## W04 ")[1])[0]
    return re.split(r"(?m)^### ", section.split("### Second exercise")[1])[0]


def test_guide_quotes_the_saved_result():
    result = core.saved("W04b")
    text, steps = guide(), result["other steps"]
    germany, japan, egypt = result["examples"].values()
    fake, capitals = result["random numbers"], result["capitals"]
    row, question = germany[w04b.SHARED], steps[w04b.TO_QUESTION]["copied"]
    quotes = [
        f"It names the copied country's capital for all {row['copied']} countries",
        f"gives {germany[w04b.RANDOM]['copied']} (the second bar)",
        f"in place of the wine state, the same step gives {fake[w04b.SAME]['copied']} again",
        f"one single step for all countries still gives {steps[w04b.FOR_ALL]['copied']}",
        f"comes first among the {capitals['countries']} in every prompt",
        f"(Without this, in {capitals['highest']}.)",
        f"works too ({w04b.of(steps[w04b.TO_TEXAS])})",
        f"A step to the question alone doesn't ({question})",
        f"it was {w04b.of(fake[w04b.ANEW])}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert capitals["highest without the average"] == capitals["countries"]
    names = [row[1] for row in w04.table()]
    assert row["copied"] == row["countries"] and len(set(names)) == len(names)
    for one in steps[w04b.ONE]:  # "One other country's step is enough"
        assert one["copied"] >= one["countries"] - 1
    for row in (germany, japan, egypt):  # "Other examples give the same"
        assert row[w04b.SHARED]["copied"] >= row[w04b.SHARED]["countries"] - 1
        assert row[w04b.RAW]["copied"] == row[w04b.RANDOM]["copied"] == 0
    printed = w04b.summary(result)
    for name in (
        w04b.HALF,
        w04b.TO_QUESTION,
        w04b.TO_TEXAS,
        w04b.ONE,
        w04b.SAME,
        w04b.ANEW,
        w04b.FOR_ALL,
    ):
        assert name in printed
    assert "own step" not in printed  # Break it asks for that


@torch.no_grad()
def test_the_mistake_does_what_the_guide_says(study):
    """With each country's own step, even random numbers give all capitals."""
    everyone = w04b.Study("GPT-2")
    fake = w04b.of(w04b.without_a_country(everyone, broken())[w04b.ANEW])
    assert f"random numbers give all {fake.split()[0]} capitals, too" in guide()


def test_guide_quotes_the_other_models():
    """From the longer run."""
    text = guide()
    smol, qwen = (
        core.saved("W04_models")[name]["second"]["examples"]["Germany"]
        for name in ("SmolLM2", "Qwen2.5")
    )
    shared = [w04b.of(row[w04b.SHARED]) for row in (smol, qwen)]
    random = [row[w04b.RANDOM]["copied"] for row in (smol, qwen)]
    quotes = [
        f"gives {shared[0]} in SmolLM2 and {shared[1]} in Qwen2.5",
        f"and a random step {random[0]} and {random[1]}.",
    ]
    assert not [quote for quote in quotes if quote not in text]


def test_the_longer_run_repeats_the_short_one():
    short, long = core.saved("W04b"), core.saved("W04_models")["GPT-2"]["second"]
    for key in ("examples", "capitals", "random numbers", "other steps"):
        assert long[key] == short[key]


def test_the_figures_draw_from_the_saved_results():
    assert w04b.draw(core.saved("W04b")).axes
    assert w04_models.draw(core.saved("W04_models")).axes
