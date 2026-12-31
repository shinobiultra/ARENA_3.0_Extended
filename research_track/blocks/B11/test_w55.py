"""Compare W55 with stock GPT-2, wrong answers and its saved result."""

import re
from functools import partial
from itertools import product
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import common as core
from . import w55

README = (core.HERE / "README.md").read_text(encoding="utf-8")
GUIDE = README[README.index("## W55") :]
FEW = ["Germany", "Spain", "Cuba", "Peru"]


@pytest.fixture(scope="module")
def gpt2():
    try:
        return core.load()
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {}
    exec(dedent(w55.BROKEN), namespace)  # noqa: S102
    return namespace["averages_first"]


# The exercises


def way_by_way(scores, settled):
    gaps = [
        abs(scores[way] - scores[(0,) * scores.ndim])
        for way in product((0, 1), repeat=scores.ndim)
        if all(way[axis] == 0 for axis in settled)
    ]
    return sum(gaps) / len(gaps)


def one_index_at_a_time(scores, settled):
    kept = scores
    for axis in sorted(settled, reverse=True):
        kept = kept.select(axis, 0)
    return (kept - scores.flatten()[0]).abs().mean()


def six_nested_loops(scores, settled):
    gaps = []
    for a, b, c, d, e, f in product((0, 1), repeat=6):
        if not any((a, b, c, d, e, f)[axis] for axis in settled):
            gaps.append(abs(scores[a, b, c, d, e, f] - scores[0, 0, 0, 0, 0, 0]).item())
    return sum(gaps) / len(gaps)


@pytest.mark.parametrize(
    "answer", [w55.leftover, way_by_way, one_index_at_a_time, six_nested_loops]
)
def test_check_accepts_correct_answers(answer, capsys):
    w55.check(answer)
    assert "passes all checks" in capsys.readouterr().out


def axis_after_axis(scores, settled):
    """Right for sorted numbers: every step takes one axis away."""
    kept = scores
    for gone, axis in enumerate(settled):
        kept = kept.select(axis - gone, 0)
    return (kept - scores.flatten()[0]).abs().mean()


@pytest.fixture
def saved_grid_only(monkeypatch):
    # The 64-way scores use saved words. The separate first-position probe needs live GPT-2.
    monkeypatch.setattr(w55, "first_position", lambda question: {})


@pytest.mark.parametrize("settled", [[3, 0, 2], {0, 2, 3}, (0, 2, 2, 3), torch.tensor([0, 2, 3])])
def test_the_experiment_takes_your_decisions_in_any_form(settled, saved_grid_only):
    w55.check(axis_after_axis)
    ours = w55.experiment(settled=[0, 2, 3])["sentences"]
    theirs = w55.experiment(axis_after_axis, settled=settled)["sentences"]
    for name, row in ours.items():
        assert theirs[name] == pytest.approx(row, abs=1e-9)


def test_decision_numbers_can_be_written_as_strings():
    assert w55.in_order(["3", "0", "2", "0"]) == (0, 2, 3)


@pytest.mark.parametrize(
    "settled", [[6], [-1], ["0, 2"], [-0.5], [1.9], [5.9], torch.tensor([1.5])]
)
def test_there_is_no_decision_with_another_number(settled):
    with pytest.raises(ValueError, match="0 to 5|invalid literal"):
        w55.experiment(settled=settled)


def signed(scores, settled):
    index = tuple(0 if c in settled else slice(None) for c in range(scores.ndim))
    return (scores[index] - scores.flatten()[0]).mean()


def keeps_the_others(scores, settled):
    index = tuple(slice(None) if c in settled else 0 for c in range(scores.ndim))
    return (scores[index] - scores.flatten()[0]).abs().mean()


def around_the_average(scores, settled):
    index = tuple(0 if c in settled else slice(None) for c in range(scores.ndim))
    return (scores[index] - scores[index].mean()).abs().mean()


def changes_its_input(scores, settled):
    answer = w55.leftover(scores, settled)
    scores -= 1
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (signed, "before you average"),
        (keeps_the_others, "agree with the original"),
        (lambda scores, settled: w55.leftover(scores, ()), "agree with the original"),
        (lambda scores, settled: abs(signed(scores, settled)), "before you average"),
        (around_the_average, "not to the average"),
        (changes_its_input, "changed `scores`"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w55.check(mistake)


def lab(start=False, space=True, read=4, write=1, begin=False, token=-1, place=None, text=None,
        change=lambda state, kept: kept, returns=lambda tokenizer, scores: tokenizer.decode(scores.argmax())):  # fmt: skip
    """One way to rebuild the experiment. The last arguments put mistakes into it."""

    def rebuild(tokenizer, model, countries):
        words = []
        for country in countries:
            prompt = torch.tensor(
                [core.tokens(text(country) if text else w55.PROMPTS["capital"], begin)]
            )
            name = torch.tensor([core.tokens(" " * space + country, start)])
            kept = model(name, output_hidden_states=True).hidden_states[read][0, token]

            def put_in(block, args, kept=kept, prompt=prompt):
                states = args[0].clone()
                at = (
                    prompt[0].tolist().index(tokenizer(" x").input_ids[0])
                    if place is None
                    else place
                )
                states[:, at] = change(states[:, at], kept)
                return (states,)

            hook = None if text else model.transformer.h[write].register_forward_pre_hook(put_in)
            words.append(returns(tokenizer, model(prompt).logits[0, -1]))
            if hook:
                hook.remove()
        return words

    return rebuild


def all_in_one_batch(tokenizer, model, countries):
    """Another honest way: one batch of prompts, and a hook on the output of the first block."""
    prompt = torch.tensor([core.tokens(w55.PROMPTS["capital"])] * len(countries))
    place = prompt[0].tolist().index(tokenizer(" x").input_ids[0])
    names = [torch.tensor([core.tokens(f" {name}")]) for name in countries]
    runs = [model(name, output_hidden_states=True).hidden_states[5][0, -1] for name in names]

    def replace(block, args, output):
        states = output[0] if isinstance(output, tuple) else output
        states[:, place] = torch.stack(runs)

    hook = model.transformer.h[0].register_forward_hook(replace)
    words = [tokenizer.decode(token) for token in model(prompt).logits[:, -1].argmax(-1)]
    hook.remove()
    return words


def whole_words(tokenizer, model, countries):
    """Let GPT-2 write five tokens and keep the first whole word."""
    prompt, words = torch.tensor([core.tokens(w55.PROMPTS["capital"])]), []
    place = prompt[0].tolist().index(tokenizer(" x").input_ids[0])
    for country in countries:
        name = torch.tensor([core.tokens(f" {country}")])
        kept = model(name, output_hidden_states=True).hidden_states[4][0, -1]

        def replace(block, args, kept=kept):
            if args[0].shape[1] > place:
                args[0][:, place] = kept

        hook = model.transformer.h[1].register_forward_pre_hook(replace)
        written = model.generate(prompt, max_new_tokens=5, do_sample=False)[0, -5:]
        hook.remove()
        words.append(w55.first_word(tokenizer.decode(written)))
    return words


def reads_everything_again(tokenizer, model, countries, hold=True):
    """The same, but it reads the whole text again after every new token."""
    prompt, words = torch.tensor([core.tokens(w55.PROMPTS["capital"])]), []
    place = prompt[0].tolist().index(tokenizer(" x").input_ids[0])
    for country in countries:
        name = torch.tensor([core.tokens(f" {country}")])
        kept = model(name, output_hidden_states=True).hidden_states[4][0, -1]

        def replace(block, args, kept=kept):
            args[0][:, place] = kept

        hook, text = model.transformer.h[1].register_forward_pre_hook(replace), prompt
        for _ in range(4):
            text = torch.cat([text, model(text).logits[:, -1:].argmax(-1)], dim=1)
            if not hold:
                hook.remove()
        hook.remove()
        words.append(w55.first_word(tokenizer.decode(text[0, prompt.shape[1] :])))
    return words


def runs_the_blocks(tokenizer, model, countries, where=None, at_once=False):
    """Read the prompt once. Then carry its states through the other blocks, without a hook."""
    prompt, words = torch.tensor([core.tokens(w55.PROMPTS["capital"])]), []
    place = prompt[0].tolist().index(tokenizer(" x").input_ids[0]) if where is None else where
    names = [torch.tensor([core.tokens(f" {country}")]) for country in countries]
    kept = [model(name, output_hidden_states=True).hidden_states[4][:, -1] for name in names]
    before = model(prompt, output_hidden_states=True).hidden_states[1]
    for states in [torch.cat(kept)] if at_once else kept:
        resid = before.repeat(len(states), 1, 1)
        resid[:, place] = states
        for block in model.transformer.h[1:]:
            resid = block(resid)
            resid = resid[0] if isinstance(resid, tuple) else resid
        scores = model.lm_head(model.transformer.ln_f(resid[:, -1]))
        words += [tokenizer.decode(token) for token in scores.argmax(-1)]
    return words


def reads_in_two_parts(tokenizer, model, countries):
    """Right, but the check never sees the whole prompt."""
    prompt = torch.tensor([core.tokens(w55.PROMPTS["capital"])])
    place = prompt[0].tolist().index(tokenizer(" x").input_ids[0])
    words = []
    for _ in countries:
        prefix = model(prompt[:, :place], use_cache=True)
        suffix = model(prompt[:, place:], **core.cache_kwargs(prefix))
        words.append(tokenizer.decode(suffix.logits[0, -1].argmax()))
    return words


HONEST = {
    "ours": w55.rebuild,
    "blocks by hand": runs_the_blocks,
    "blocks by hand, in one batch": partial(runs_the_blocks, at_once=True),
    "the original": lab(start=True, begin=True),
    "the other answer everywhere": lab(start=False, space=False, read=5, write=2),
    "one batch": all_in_one_batch,
    "whole words": whole_words,
    "whole words, the slow way": reads_everything_again,
}


@pytest.mark.parametrize("answer", HONEST.values(), ids=HONEST)
def test_every_honest_first_try_passes(gpt2, answer, capsys):
    w55.check_rebuild(answer)
    assert "Your decisions aren't checked" in capsys.readouterr().out


def written_in(country):
    return w55.PROMPTS["capital"].replace(" x ", f" {country} ")


def forgets_the_hook(tokenizer, model, countries):
    words = w55.rebuild(tokenizer, model, countries)
    model.transformer.h[3].register_forward_pre_hook(lambda _, args: (2 * args[0],))
    return words


def in_every_block(tokenizer, model, countries):
    """The state stays at x, whatever the blocks make of it."""
    prompt, words = torch.tensor([core.tokens(w55.PROMPTS["capital"])]), []
    place = prompt[0].tolist().index(tokenizer(" x").input_ids[0])
    for country in countries:
        name = torch.tensor([core.tokens(f" {country}")])
        kept = model(name, output_hidden_states=True).hidden_states[4][0, -1]

        def replace(block, args, kept=kept):
            args[0][:, place] = kept

        hooks = [block.register_forward_pre_hook(replace) for block in model.transformer.h[1:]]
        words.append(tokenizer.decode(model(prompt).logits[0, -1].argmax()))
        for hook in hooks:
            hook.remove()
    return words


def never_removes(tokenizer, model, countries):
    prompt, words = torch.tensor([core.tokens(w55.PROMPTS["capital"])]), []
    place = prompt[0].tolist().index(tokenizer(" x").input_ids[0])
    for country in countries:
        name = torch.tensor([core.tokens(f" {country}")])
        kept = model(name, output_hidden_states=True).hidden_states[4][0, -1]

        def replace(block, args, kept=kept):
            args[0][:, place] = kept

        model.transformer.h[1].register_forward_pre_hook(replace)
        words.append(tokenizer.decode(model(prompt).logits[0, -1].argmax()))
    return words


MISTAKES = {
    "the country is written in the prompt": (lab(text=written_in), "another prompt"),
    "a hook that changes nothing": (lab(change=lambda state, kept: state), "Nothing changed"),
    "layers the wrong way round": (lab(read=1, write=4), "layer 1"),
    "the last word instead of x": (lab(place=-1), "and no other"),
    "a word of the examples": (lab(place=4), "and no other"),
    "adds the state": (lab(change=lambda state, kept: state + kept), "just as it was"),
    "the state of the last layer": (lab(read=12), "just as it was"),
    "the first token of the name": (lab(space=False, token=0), "its own last token"),
    "Germany every time": (
        lambda tokenizer, model, countries: w55.rebuild(tokenizer, model, ["Germany"] * 3),
        "its own last token",
    ),
    "lets go too early": (
        lambda *given: reads_everything_again(*given, hold=False),
        "Leave your hook in place",
    ),
    "token ids": (lab(returns=lambda _, scores: int(scores.argmax())), "not token ids"),
    "the wrong words": (lab(returns=lambda *_: "Paris"), "most likely next"),
    "junk after the word": (
        lambda *given: [f"{word}junk" for word in w55.rebuild(*given)],
        "most likely next",
    ),
    "in every block": (in_every_block, "Replace the state of x once"),
    "the last word, by hand": (partial(runs_the_blocks, where=-1), "and no other"),
    "in two parts": (reads_in_two_parts, "whole prompt at once"),
    "a hook that stays": (never_removes, "Remove it after every run"),
    "inside a sentence": (
        lambda tokenizer, model, names: lab()(tokenizer, model, [f"I live in {n}" for n in names]),
        "not inside a sentence",
    ),
    "never runs GPT-2": (lambda tokenizer, model, names: ["no idea"] * 3, "never read the prompt"),
    "leaves a hook": (forgets_the_hook, "Remove your hooks"),
}


@pytest.mark.parametrize(("mistake", "message"), MISTAKES.values(), ids=MISTAKES)
def test_check_names_a_wrong_first_try(gpt2, mistake, message):
    with pytest.raises(AssertionError, match=message):
        w55.check_rebuild(mistake)


def test_a_crash_does_not_spoil_the_next_try(gpt2):
    def crashes(tokenizer, model, countries):
        model.transformer.h[1].register_forward_pre_hook(lambda _, args: args[0][:, 99])
        return w55.rebuild(tokenizer, model, countries)

    with pytest.raises(AssertionError, match="crashed with an IndexError"):
        w55.check_rebuild(crashes)
    w55.check_rebuild(w55.rebuild)


@pytest.mark.parametrize("cell", [w55.check_rebuild, w55.first_try], ids=["check", "first_try"])
def test_gpt2_is_clean_after_you_stop_a_cell(gpt2, cell):
    def stopped(tokenizer, model, countries):
        """You press stop while your hook is on GPT-2."""
        model.transformer.h[1].register_forward_pre_hook(lambda _, args: None)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cell(stopped)
    assert not core.clear_hooks()


def test_our_own_function_can_be_stopped_too(gpt2, monkeypatch):
    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    model = core.load()[1]
    states = model(torch.tensor([core.tokens("Japan")]), output_hidden_states=True)
    monkeypatch.setattr(model.lm_head, "forward", stop)
    monkeypatch.setattr(model.transformer.h[1], "forward", stop)
    with pytest.raises(KeyboardInterrupt):
        w55.replay(core.tokens("Japan is"), 1, 0, states.hidden_states[4][0, -1])
    assert not core.clear_hooks()


def test_check_gives_your_function_a_list_of_its_own(gpt2):
    def sorts_in_place(tokenizer, model, countries):
        countries.sort()
        return lab(start=True)(tokenizer, model, countries)

    with pytest.raises(AssertionError, match="Return them in the order of"):
        w55.check_rebuild(sorts_in_place)


@pytest.mark.parametrize(
    "answer",
    [
        w55.swap_average,
        lambda states, normal: states + (normal.mean(0) - states.mean(0)),
        lambda states, normal: w55.swap_average(states.double(), normal.double()),
    ],
)
def test_check_accepts_a_correct_swap(answer, capsys, gpt2):
    w55.check_swap(answer)
    assert "passes all checks" in capsys.readouterr().out
    assert w55.is_it_lost(answer)["hits"] == core.saved("W55_lost")["hits"]


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (lambda states, normal: states - states.mean(0), "put the normal average in"),
        (lambda states, normal: w55.swap_average(normal, states), "other way round"),
        (lambda s, n: s - s.mean(1, keepdim=True) + n.mean(1, keepdim=True), "over countries"),
        (lambda states, normal: states - states.mean() + normal.mean(), "average of `normal`"),
        (lambda states, normal: normal.mean(0).expand_as(states), "should stay as they were"),
        (lambda states, normal: normal.mean(0), "one state per country"),
    ],
)
def test_check_names_a_wrong_swap(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w55.check_swap(mistake)


# The 64 ways


def one_way(countries, start, space, read, write, begin):
    states = w55.name_states(countries, space, start)
    return w55.Prompt(w55.PROMPTS["capital"], begin).complete(states[read], write)


@torch.no_grad()
def test_our_first_try_is_one_of_the_ways(gpt2):
    tokenizer, model = gpt2
    written = one_way(FEW, start=False, space=True, read=4, write=1, begin=False)
    words = [tokenizer.decode(row[0]).strip() for row in written]
    assert w55.rebuild(tokenizer, model, FEW) == words == ["the"] * len(FEW)


@torch.no_grad()
@pytest.mark.parametrize(("start", "space", "read", "write"), [(1, 1, 4, 1), (0, 0, 5, 2)])
def test_a_way_matches_stock_gpt2(gpt2, start, space, read, write):
    tokenizer, model = gpt2
    prompt = torch.tensor([core.tokens(w55.PROMPTS["capital"])])
    place = prompt[0].tolist().index(tokenizer(" x").input_ids[0])
    expected = []
    for country in FEW:
        name = torch.tensor([core.tokens(" " * space + country, bool(start))])
        kept = model(name, output_hidden_states=True).hidden_states[read][0, -1]

        def put_in(block, args, kept=kept):
            if args[0].shape[1] > place:  # later steps read one new token at a time
                args[0][:, place] = kept

        hook = model.transformer.h[write].register_forward_pre_hook(put_in)
        expected.append(model.generate(prompt, max_new_tokens=5, do_sample=False)[0, -5:])
        hook.remove()
    answer = one_way(FEW, bool(start), bool(space), read, write, begin=True)
    assert_close(answer, torch.stack(expected))


@torch.no_grad()
@pytest.mark.parametrize("way", [0, 0b000100, 0b010011, 0b100000, 0b111001])
def test_the_saved_run_holds_what_gpt2_says(gpt2, way):
    """Run some of the 64 ways again, for all countries. `--again` runs them all."""
    tokenizer, _ = gpt2
    decisions = [way >> 5 - axis & 1 for axis in range(6)]
    options = [values[index] for values, index in zip(w55.DECISIONS.values(), decisions)]
    start, space, read, write, begin, _ = options
    written = one_way(list(w55.ANSWERS["capital"]), start, space, read, write, begin)
    if decisions[w55.WORD]:
        words = [w55.first_word(tokenizer.decode(row)) for row in written.tolist()]
    else:
        words = [tokenizer.decode(row[0]).strip() for row in written]
    assert words == core.saved("W55_ways")["capital"]["words"][way]


@pytest.mark.parametrize(("question", "file"), [("capital", "W55"), ("language", "W55_language")])
def test_the_saved_run_gives_the_saved_scores(question, file, saved_grid_only):
    found, saved = core.readable(w55.experiment(question=question)), core.saved(file)
    for name in ("countries", "original", "scores", "sentences"):
        assert found[name] == saved[name]


def test_compare_names_what_your_answers_share():
    words = [["x", "y"] for _ in range(64)]
    for way, decisions in enumerate(product((0, 1), repeat=6)):
        if decisions[0] and not decisions[3]:
            words[way] = ["the", "the"]
    found = w55.compare(["the", "the"], words, ["Berlin", "Madrid"])
    assert found["hits"] == 0 and len(found["labs"]) == 16
    assert found["in common"] == [
        "no start token before the name",
        "layer 1 is the state after 1 block",
    ]
    assert w55.compare(["a", "b"], words, ["a", "c"])["labs"] == []


# The saved result and the guide


@pytest.fixture(scope="module")
def result():
    return core.saved("W55")


def test_first_position_matches_the_saved_probe(gpt2, result):
    assert w55.first_position("capital") == pytest.approx(result["first position"], rel=1e-5)


def test_the_agents_first_results_are_scores_of_the_grid(result):
    recorded = core.saved("W55_agents")
    for agent in recorded["agents"]:
        way = int("".join(map(str, agent["decisions"])), 2)
        assert round(result["scores"][way] * recorded["countries"]) == agent["first"]


def rate(count):
    return f"{100 * count / 42:.0f}%"


def test_the_guide_reports_the_agents():
    agents = core.saved("W55_agents")["agents"]
    rows = re.findall(r"(?m)^\| ([\d and]+) \| (\d+%) \| .* \| (\d+%) \|$", GUIDE)
    told = {int(n): row[1:] for row in rows for n in row[0].split(" and ")}
    assert told == {
        n: (rate(agent["first"]), rate(agent["published"])) for n, agent in enumerate(agents, 1)
    }
    rows = dict(re.findall(r"(?m)^\| ([\d and]+) \| \d+% \| (.*) \| \d+% \|$", GUIDE))
    different = {int(n): text for some, text in rows.items() for n in some.split(" and ")}
    for n, agent in enumerate(agents, 1):
        token, space, kept, put_in, before_prompt, _ = agent["decisions"]
        assert token == before_prompt == ("neither start token" in different[n])
        assert space == ("no space" in different[n])
        assert kept == put_in == ("counted layers from 0" in different[n])
        assert ("nothing" in different[n]) == (not any(agent["decisions"]))
    whole = [n for n, agent in enumerate(agents, 1) if agent["decisions"][5]]
    assert whole == [2, 5, 6, 8] and "Agents 2, 5, 6 and 8 also took the first whole" in GUIDE


def test_the_guide_quotes_the_saved_result(result):
    scores = torch.tensor(result["scores"], dtype=torch.float64)
    grid = scores.view((2,) * 6)
    assert w55.close_to_original(result) == 8 and "Only 8 of the 64" in GUIDE
    assert result["scores"].count(0) == 24 and "24 of them never" in GUIDE
    assert (grid[0] > 0).all()  # every way that gets nothing leaves out the start token
    assert (grid[1, 0] == 0).all() and round(grid[1, 1].max().item(), 2) == 0.33
    groups = grid.flatten(0, 3).flatten(1)
    assert len(groups) == 16 and (groups == 0).all(1).sum() == 6
    moves = {name: 100 * row["typical size"] for name, row in result["moves"].items()}
    assert [round(size) for size in moves.values()] == [36, 13, 6, 34, 1, 0]
    space = result["moves"]["space before the name"]
    assert (round(100 * space["lowest"]), round(100 * space["highest"])) == (-26, 33)
    left = {name: round(100 * row["distance"]) for name, row in result["sentences"].items()}
    names = ("what layer n means", "start token before the name", "both")
    assert [left[name] for name in names] == [35, 35, 7]
    assert "are still 35 points from 79% on average" in GUIDE
    both = result["sentences"]["both"]
    span = f"{100 * both['lowest']:.0f}% to {100 * both['highest']:.0f}%"
    assert f"If it settles both, that's 7 points, and they all get {span}." in GUIDE
    (ours,) = re.findall(r"Thirteen words do it: \*(.*?)\*", GUIDE)
    assert len(ours.split()) == 13 and "with at most 15 words" in GUIDE
    states = result["states"]
    assert round(states["with the start token"]["length"]) == 75
    assert round(states["without it"]["length"], -2) == 2800
    assert states["with the start token"]["cosine"] == pytest.approx(0.79, abs=0.005)
    assert states["without it"]["cosine"] == pytest.approx(1, abs=5e-4)
    first = result["first position"]
    assert first["tokens"] == 27 and first["share"] > 0.98 and "more than 98% of" in GUIDE
    assert first["share"] < 0.99


def test_the_guide_says_that_the_country_is_still_there():
    lost = core.saved("W55_lost")
    hits, words = lost["hits"], lost["words"]
    assert hits["as they are"] == hits["shrunk to the normal length"] == 0
    assert hits["average exchanged"] == 24 and "24 of the 42 capitals" in GUIDE
    assert hits["average exchanged, from the other 41"] == 23 and "still 23" in GUIDE
    assert hits["normal states"] == 33 and "the normal states get 33" in GUIDE
    # The same prompt and the same average for every country, so one answer
    assert lost["different words"]["only the normal average"] == 1
    assert set(words["only the normal average"]) == {"Budapest"} and "*Budapest* every" in GUIDE
    pairs = dict(zip(lost["first five"], words["average exchanged"], strict=True))
    assert (pairs["Germany"], pairs["Russia"]) == ("Berlin", "Moscow")
    assert "GPT-2 say *Berlin* for one and *Moscow* for another" in GUIDE
    others = lost["others"]
    assert others["countries"] == 42 and [others["hits"][name] for name in (
        "as they are", "average exchanged", "normal states")] == [0, 12, 18]  # fmt: skip
    assert "48 other countries and kept the 42" in GUIDE and "0 again, then 12" in GUIDE
    assert "get 18" in GUIDE and "correct first tokens" in w55.is_it_lost_summary(others)
    assert round(lost["length of the differences"]) == 19 and "about 19 long" in GUIDE


def test_the_country_is_still_there_for_languages_too(gpt2):
    """The prompt and the number of countries come from the question, not from the capitals."""
    lost = w55.is_it_lost(question="language")
    assert lost["countries"] == 28 and "average exchanged, from the other 27" in lost["hits"]
    right = [w55.ANSWERS["language"][name] for name in lost["first five"]]
    assert lost["words"]["normal states"] == lost["words"]["average exchanged"] == right
    assert lost["hits"]["as they are"] == 0 and lost["hits"]["normal states"] == 24
    assert "0 of 28" in w55.is_it_lost_summary(lost)


def test_the_guide_says_where_only_the_first_token_counts(gpt2):
    longer = lambda word: len(core.tokens(f" {word}", start=False)) > 1
    assert not any(longer(city) for city in w55.ANSWERS["capital"].values())
    assert sum(longer(city) for city in w55.OTHERS.values()) == 44 and len(w55.OTHERS) == 48
    assert "44 of those 48 capitals are longer than one token" in GUIDE
    one = [city for name, city in w55.OTHERS.items() if not longer(name)]
    assert len(one) == core.saved("W55_lost")["others"]["countries"] == 42
    assert all(longer(city) for city in one) and "All 42 of these capitals are longer" in GUIDE


def test_the_guide_reports_what_is_not_on_the_list(result):
    more = result["not on the list"]
    depths = [f"{100 * score:.0f}%" for score in more["put in after"].values()]
    assert depths == ["79%", "12%", "38%", "79%", "71%"] and "79% falls to 12%" in GUIDE
    others = more["other countries"]
    assert "48 other countries (first token only)" in w55.details(result)
    assert others["count"] == len(w55.OTHERS) == 48 and not set(w55.OTHERS) & set(
        w55.ANSWERS["capital"]
    )
    assert f"for only {100 * others['put in']:.0f}% of 48 others" in GUIDE
    ceilings = [f"{100 * row['name in the prompt']:.0f}%" for row in (others, more)]
    assert "GPT-2 gets {} there, and {} for our 42".format(*ceilings) in GUIDE


def test_the_guide_reports_the_languages():
    result = core.saved("W55_language")
    assert result["countries"] == 28 and "for 28 countries" in GUIDE
    rates = [f"{100 * score:.0f}%" for score in (min(result["scores"]), max(result["scores"]))]
    assert rates == ["0%", "86%"] and round(100 * result["original"]) == 86
    assert round(100 * result["sentences"]["both"]["distance"]) == 21 and "leaves 21 here" in GUIDE
    assert round(100 * result["put in after"]["2"]) == 18 and "86% falls to 18%" in GUIDE


@pytest.mark.parametrize(
    ("question", "rates"),
    [("capital", "12 76 76 81"), ("language", "18 86 89 89"), ("others", "0 19 40 44")],
)
def test_the_words_after_x_find_it_again(question, rates, gpt2):
    texts = [w55.look_back(2, blocks, question) for blocks in ([], [2], [3], [2, 3])]
    assert all("gets the first token right" in text for text in texts)
    assert [re.search(r"\((\d+)%\)", text)[1] for text in texts] == rates.split()


def right_answers(*given, **changes):
    return int(re.search(r"for (\d+) of", w55.look_back(*given, **changes))[1])


def test_three_heads_bring_back_most_of_it(gpt2):
    three, nine = [2, 6, 7], [0, 1, 3, 4, 5, 8, 9, 10, 11]
    found = [right_answers(2), right_answers(2, [3])]
    found += [right_answers(2, [3], heads=heads) for heads in (three, nine)]
    assert found == [5, 32, 29, 18] and "5 right become 32 of 42" in GUIDE
    assert "bring back 29 on their own, and the nine others together 18" in GUIDE
    others = [right_answers(2, [3], "others"), right_answers(2, [3], "others", heads=three)]
    assert others == [19, 10] and right_answers(1, question="others") == 22
    assert "all of block 3 brings back 19 and the three alone 10, and the original" in GUIDE


def test_the_words_after_x_need_block_2_or_3(gpt2):
    found = [right_answers(4, blind=blind) for blind in ((), (2,), (3,), (2, 3))]
    assert found == [33, 33, 29, 0]
    assert "GPT-2 still gets 33" in GUIDE and "(`after=4, blind=[2, 3]`), it gets 0." in GUIDE


def test_averaging_first_hides_the_space(result):
    grid = torch.tensor(result["scores"], dtype=torch.float64).view((2,) * 6)
    hidden = [100 * abs(broken()(grid, axis).item()) for axis in range(6)]
    assert round(hidden[w55.SPACE]) == 1 and round(hidden[w55.READ]) == 2
    assert round(hidden[w55.START]) == 36 and round(hidden[w55.WRITE]) == 34


def test_nothing_before_the_first_try_gives_it_away():
    before = GUIDE[: GUIDE.index("--first-try")]
    assert not re.search(r"(?i)start token|endoftext|bos\b", before)
    assert not re.search(r"(?i)start token|endoftext|bos\b", README[: README.index("## W55")])


def test_the_figure_draws_with_and_without_you(result):
    w55.draw(result)
    answers = ["the"] * result["countries"]
    you = {"answers": answers, "hits": 0, "closest lab shares": 42, "labs": [32], "in common": []}
    w55.draw(result | {"you": you})
    w55.draw(result | {"you": you | {"labs": [], "hits": 5}})
