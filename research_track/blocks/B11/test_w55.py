"""Compare W55 with stock GPT-2, wrong answers and its saved result."""

import re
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
        if all(way[choice] == 0 for choice in settled)
    ]
    return sum(gaps) / len(gaps)


def one_index_at_a_time(scores, settled):
    kept = scores
    for choice in sorted(settled, reverse=True):
        kept = kept.select(choice, 0)
    return (kept - scores.flatten()[0]).abs().mean()


@pytest.mark.parametrize("answer", [w55.leftover, way_by_way, one_index_at_a_time])
def test_check_accepts_correct_answers(answer):
    w55.check(answer)


def signed(scores, settled):
    index = tuple(0 if c in settled else slice(None) for c in range(scores.ndim))
    return (scores[index] - scores.flatten()[0]).mean()


def keeps_the_others(scores, settled):
    index = tuple(slice(None) if c in settled else 0 for c in range(scores.ndim))
    return (scores[index] - scores.flatten()[0]).abs().mean()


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
        (changes_its_input, "changed `scores`"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w55.check(mistake)


def test_a_first_try_may_give_any_words_but_must_clean_up(gpt2):
    w55.check_rebuild(w55.rebuild)
    w55.check_rebuild(lambda tokenizer, model, countries: ["no idea"] * len(countries))
    handles = []

    def forgets_the_hook(tokenizer, model, countries):
        block = model.transformer.h[3]
        handles.append(block.register_forward_pre_hook(lambda _, args: (2 * args[0],)))
        return ["a"] * len(countries)

    try:
        with pytest.raises(AssertionError, match="remove your hooks"):
            w55.check_rebuild(forgets_the_hook)
    finally:
        for handle in handles:
            handle.remove()
    with pytest.raises(AssertionError, match="not token ids"):
        w55.check_rebuild(lambda tokenizer, model, countries: [0] * len(countries))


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


def test_compare_names_what_your_answers_share():
    words = [["x", "y"] for _ in range(64)]
    for way, choices in enumerate(product((0, 1), repeat=6)):
        if choices[0] and not choices[3]:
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


def test_the_agents_first_results_are_scores_of_the_grid(result):
    recorded = core.saved("W55_agents")
    for agent in recorded["agents"]:
        way = int("".join(map(str, agent["choices"])), 2)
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
    for name, text in (
        ("nothing more", "nothing more"),
        ("what layer n means", "what layer n means"),
        ("start token before the name", "the start token before the name"),
        ("both", "both"),
    ):
        row = result["sentences"][name]
        span = f"{100 * row['lowest']:.0f}% to {100 * row['highest']:.0f}%"
        assert f"| {text} | {span} | {100 * row['distance']:.0f} points |" in GUIDE
    states = result["states"]
    assert round(states["with the start token"]["length"]) == 75
    assert round(states["without it"]["length"], -2) == 2800
    assert states["with the start token"]["cosine"] == pytest.approx(0.79, abs=0.005)
    assert states["without it"]["cosine"] == 1
    first = result["first position"]
    assert first["tokens"] == 27 and first["share"] == pytest.approx(0.98, abs=0.006)


def test_the_guide_reports_the_seventh_choice(result):
    for name, (plain, shortened) in result["seventh choice"].items():
        read, write = re.findall(r"after (\d)", name)
        blocks = "1 block" if write == "1" else "2 blocks"
        row = f"| {read} blocks | {blocks} | {100 * plain:.0f}% | {100 * shortened:.0f}% |"
        assert row in GUIDE


def test_averaging_first_hides_the_space(result):
    grid = torch.tensor(result["scores"], dtype=torch.float64).view((2,) * 6)
    hidden = [100 * abs(broken()(grid, choice).item()) for choice in range(6)]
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
