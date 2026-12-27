"""Check W01's second exercise against wrong answers, the models and its saved results."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

from . import decoders, w01, w01b
from . import gpt2_core as core


@pytest.fixture(scope="module", params=w01b.MODELS)
def model(request):
    try:
        return decoders.load(request.param)
    except OSError:
        pytest.skip(f"{request.param} is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w01b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_how_far"]


# The exercise


def with_loops(run, asked, unasked, position, donors, old, new, typed):
    def lead(scores):
        return torch.stack([row[a] - row[b] for row, a, b in zip(scores, old, new, strict=True)])

    start, rows = lead(run(asked)), []
    for states in (asked, unasked):
        here = torch.arange(states.shape[1]) == position
        edited = torch.where(here[None, :, None], donors[:, None], states)
        rows.append((lead(run(states)) - lead(run(edited))) / (start - lead(typed)))
    return torch.stack(rows)


def with_gather(run, asked, unasked, position, donors, old, new, typed):
    pair = torch.stack([old, new], 1)

    def lead(scores):
        return -scores.gather(1, pair).diff(dim=1)[:, 0]

    both = torch.cat([asked, unasked])
    edited = both.clone()
    edited[:, position] = donors.repeat(2, 1)
    before = torch.stack([lead(run(one)) for one in both.chunk(2)])
    after = torch.stack([lead(run(one)) for one in edited.chunk(2)])
    return (before - after) / (before[0] - lead(typed))


def lower_id_first(run, asked, unasked, position, donors, old, new, typed):
    """Both leads change their sign where the new hour has the lower id, so the shares don't."""
    pair = torch.minimum(old, new), torch.maximum(old, new)
    return w01b.how_far(run, asked, unasked, position, donors, *pair, typed)


@pytest.mark.parametrize("answer", [w01b.how_far, with_loops, with_gather, lower_id_first])
def test_check_accepts_correct_answers(answer):
    w01b.check(answer)


def own_full_way(run, asked, unasked, position, donors, old, new, typed):
    """Each question gets its own 100%, so the control starts at 100% too."""
    row = torch.arange(len(old))

    def lead(scores):
        return scores[row, old] - scores[row, new]

    rows = []
    for states in (asked, unasked):
        edited = states.clone()
        edited[:, position] = donors
        start = lead(run(states))
        rows.append((start - lead(run(edited))) / (start - lead(typed)))
    return torch.stack(rows)


def no_copy(run, asked, unasked, position, donors, *others):
    answer = w01b.how_far(run, asked, unasked, position, donors, *others)
    asked[:, position] = donors
    return answer


def new_hour_only(run, asked, unasked, position, donors, old, new, typed):
    row, rows = torch.arange(len(old)), []
    start = run(asked)
    full = (start[row, old] - start[row, new]) - (typed[row, old] - typed[row, new])
    for states in (asked, unasked):
        edited = states.clone()
        edited[:, position] = donors
        rows.append((run(edited) - run(states))[row, new] / full)
    return torch.stack(rows)


def without_the_new_hour(run, asked, unasked, position, donors, old, new, typed):
    typed = typed.scatter(1, new[:, None], 0)
    return w01b.how_far(run, asked, unasked, position, donors, old, new, typed)


def change(**new):
    """The right function, called with something else."""

    def answer(run, asked, unasked, position, donors, old, new_hour, typed):
        given = {
            "asked": asked,
            "unasked": unasked,
            "position": position,
            "donors": donors,
            "old": old,
            "new": new_hour,
            "typed": typed,
        }
        return w01b.how_far(run, **(given | {name: make(given) for name, make in new.items()}))

    return answer


def right(*args):
    return w01b.how_far(*args)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "a tie counts as the full way"),
        (own_full_way, "divide by the same full way"),
        (no_copy, "wrote into the states"),
        (new_hour_only, "only follow the new hour"),
        (without_the_new_hour, "In `typed`, too"),
        (lambda *args: right(*args).abs(), "Keep the sign"),
        (change(unasked=lambda given: given["asked"]), "Both rows are the same"),
        (change(position=lambda given: -1), "at `position`"),
        (change(position=lambda given: given["position"] + 1), "at `position`"),
        (lambda *args: right(*args).flip(0), "about the hour first"),
        (lambda *args: -right(*args), "sign is wrong"),
        (lambda *args: 100 * right(*args), "Return shares"),
        (lambda *args: right(*args).mean(1), "one number per question and sentence"),
        (lambda *args: right(*args).T, "one number per question and sentence"),
        (lambda *args: None, "one number per question and sentence"),
        (lambda *args: right(*args) + 0.1, "Not yet"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w01b.check(mistake)


# The experiment


@torch.no_grad()
def test_before_block_0_a_swap_is_the_same_as_typing_the_new_hour(model):
    """So 100% means what the guide says, for the question about the hour."""
    sentences = w01b.with_questions(model, w01.FRAMES["city"], w01.PAIRS[:6])
    found = w01b.one_frame(model, sentences, [0], w01b.how_far)
    assert len(found["hours"]) >= 4
    torch.testing.assert_close(
        found["shares"][0, 0], torch.ones(len(found["hours"])), atol=1e-3, rtol=0
    )


@torch.no_grad()
def test_without_a_swap_nothing_moves(model):
    found = w01b.with_questions(model, w01.FRAMES["city"], w01.PAIRS[:3])
    block, place = model.at_depth(3 / 4), found["place"]
    asked, unasked = (found["states"][kind][:, block] for kind in (w01b.ASKED, w01b.UNASKED))
    # No word sees a later one, so the state that we swap can't depend on the question.
    torch.testing.assert_close(asked[:, place], unasked[:, place], atol=1e-3, rtol=1e-4)
    shares = w01b.how_far(
        w01b.Rest(model, block),
        asked,
        unasked,
        place,
        asked[:, place].clone(),
        found["old"],
        found["new"],
        found["scores"]["twin"],
    )
    assert shares.abs().max() < 1e-3


def test_every_answer_is_one_token(model):
    for hour in w01.HOURS:
        assert model.is_single(f" {hour}")
    for frame in w01.FRAMES.values():
        assert all(model.is_single(f" {other}") for other in frame.others)


# The guide


def guide(second: bool) -> str:
    """One of the two W01 exercises, on one line."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    week = next(part for part in re.split(r"(?m)^## ", text) if part.startswith("W01"))
    first, rest = week.split("### Second exercise")
    return " ".join((rest.split("### Bonus")[0] if second else first).split())


def signed(interval) -> str:
    return " to ".join(map(w01b.points, interval)).replace("-", "\N{MINUS SIGN}")


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W01b"), guide(second=True)
    printed = w01b.summary(result)
    gpt2 = result["GPT-2"]
    first = core.saved("W01")
    changed = w01.totals(first, "hour")[w01.ASKED][first["blocks"].index(10)]
    at = 3  # after five sixths of the blocks
    assert [row["blocks"][at] for row in result.values()] == [10, 25]
    assert changed == gpt2["answers that change"][0][at]
    same, clock = gpt2["unchanged answers"][at], result["SmolLM2"]["frames"]["sky"]
    quotes = [
        f"changes only {changed} of {gpt2['sentences']} answers",
        f"only the {same['sentences']} sentences whose answer stays the same",
        f"scores {w01b.percent(same[w01b.ASKED])} of the way if we ask for the hour",
        f"and {w01b.percent(same[w01b.UNASKED])} if we ask for the other fact",
        f"larger in all {same['sentences where asking matters']}",
        (
            f"moves {w01b.percent(clock[w01b.ASKED][at])} of the way if we ask for the hour, "
            f"and still {w01b.percent(clock[w01b.UNASKED][at])} if we don't"
        ),
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert same["sentences"] == same["sentences where asking matters"]
    assert same["sentences"] == gpt2["sentences"] - changed
    assert same["changed to the new hour"] == 1
    assert all(min(row["interval"][at]) > 0 for row in result.values())
    for number in ("21%", "14%", "+16 to +22"):
        assert number in printed


def test_guide_quotes_the_three_models():
    result, first, second = core.saved("W01_models"), guide(second=False), guide(second=True)
    rows = result.values()

    def table(name, cells):
        return f"| {name} | " + " | ".join(cells) + " |"

    gpt2, smol, qwen = (w01b.percent(row["the hour moves"]["depth"]) for row in rows)
    between = max(max(row["curves"]["the words in between"]) for row in rows)
    prompts = [
        one["depth"] for row in rows for one in row["other prompts"].values() if "depth" in one
    ]
    short = core.saved("W01b")
    two = [short.get(name) or row["two questions"] for name, row in result.items()]
    at = -2  # after five sixths of the blocks
    quotes = [
        f"far after {gpt2} of GPT-2's blocks, {smol} of SmolLM2's and {qwen} of Qwen2.5's",
        f"at most {w01b.percent(between)} of the way to the new hour",
        f"after {w01b.percent(min(prompts))} to {w01b.percent(max(prompts))} of the blocks",
    ]
    assert not [quote for quote in quotes if quote not in first]
    qwen = two[-1]
    clock, *others = qwen["frames"].values()
    asked, unasked = (w01b.percent(clock[kind][-1]) for kind in (w01b.ASKED, w01b.UNASKED))
    quotes = [
        table("We ask for the hour", [w01b.percent(one[w01b.ASKED][at]) for one in two]),
        table("We ask for the other fact", [w01b.percent(one[w01b.UNASKED][at]) for one in two]),
        table(
            "Difference in points, 95% interval over hours",
            [signed(one["interval"][at]).replace("+", "") for one in two],
        ),
        f"the hours move {asked} of the way if we ask for them, and {unasked} if we don't",
        f"difference is {w01b.points(qwen['difference'][-1])} ({signed(qwen['interval'][-1])})",
        f"in {qwen['answers that change'][0][-1]} of {qwen['sentences']} sentences when we ask",
    ]
    assert not [quote for quote in quotes if quote not in second]
    assert qwen["blocks"][-1] == 22
    # "In the other three kinds, asking moves them more"
    assert next(iter(qwen["frames"])) == "sky" and len(qwen["frames"]) == 4
    assert all(frame[w01b.ASKED][-1] > frame[w01b.UNASKED][-1] for frame in others)
    assert qwen["answers that change"][1][-1] == 0  # "in none when we don't"
    assert {w01b.percent(one["blocks"][at] / one["of blocks"]) for one in two} == {"83%"}
