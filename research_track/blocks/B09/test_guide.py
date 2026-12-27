"""Every number in the guide's first three weeks comes from the saved results."""

import re

import pytest

pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import core, w41, w42, w43

README = (core.HERE / "README.md").read_text(encoding="utf-8")


def guide(week: str) -> str:
    """One week's section, without the toy study below it, on one line."""
    section = next(part for part in re.split(r"(?m)^## ", README) if part.startswith(week))
    return " ".join(section.split("### Bonus")[0].split())


def before_the_result(week: str) -> str:
    return guide(week).split("```bash")[0]


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def between(values) -> str:
    return f"{100 * min(values):.0f} to {100 * max(values):.0f}%"


def mean(values) -> float:
    return sum(values) / len(values)


@pytest.mark.parametrize("name", ["W41", "W41_arrows", "W42", "W43"])
def test_the_figures_exist_and_are_shown(name):
    assert (core.HERE / "figures" / f"{name}.png").exists()
    assert f"](figures/{name}.png)" in README


# W41


def test_w41_quotes_the_saved_run():
    saved, text = core.saved("W41"), guide("W41")
    loop = saved["right"][w41.LOOP]
    assert [w41.reach(row) for row in loop[:3]] == [2, 4, 8] and min(loop[3]) > 0.75
    assert "right for cards up to 2 steps from their end and for no others" in text
    assert "Pass 2 gets to 4 steps and pass 3 to 8" in text
    assert max(max(row[2**count + 1 :]) for count, row in enumerate(loop[:3], 1)) < 0.005
    far = saved["fourth pass, far cards"][w41.LOOP]
    assert len(far) == 8 and f"right {percent(mean(far))} of the time ({between(far)}" in text
    assert {percent(share) for share in loop[3][13:]} <= {"97%", "98%"}
    assert f"only {between(loop[3][9:13])}." in text
    looks = [share for row in saved["looks at the card it points to"] for share in row[:3]]
    assert f"puts {between(looks)} of its weight" in text
    assert percent(saved["lazy guess"]) == "25%" and "right 25% of the time" in text


def test_w41_quotes_the_rivals():
    saved, text = core.saved("W41"), guide("W41")
    for name in (w41.UNTIED, w41.SMALL):
        assert w41.reach(saved["right"][name][2]) == 8
    fourth = saved["fourth pass, far cards"]
    first = max(fourth[w41.UNTIED] + fourth[w41.SMALL])
    last = max(max(fourth[f"{name}, repeating the last"]) for name in (w41.UNTIED, w41.SMALL))
    assert f"it's at most {percent(first)}." in text
    assert f"gets at most {percent(last)} of the far cards right" in text
    again = [max(saved["right"][name][5][9:]) for name in (w41.UNTIED, w41.SMALL)]
    assert 0.09 < max(again) < 0.115 and "brings only about 10% of them home" in text
    weights = saved["weights"]
    assert weights[w41.UNTIED] == 3 * weights[w41.LOOP] > 3 * weights[w41.SMALL] * 0.95
    assert all(w41.reach(row) == 2 for row in saved["right"][w41.FORGETS])


def test_w41_quotes_the_changed_input_and_the_mistake():
    saved, text = core.saved("W41"), guide("W41")
    fresh = [mean(column[9:13]) for column in saved["stale cards"]["fourth pass, every seed"]]
    assert len(fresh) == 8 and f"They jump to {percent(mean(fresh))} (eight networks)" in text
    tried = saved["try it"]
    longer = tried["trails of 16, pass 6"]
    assert (
        min(longer[:9]) >= 0.995 and f"the others at {between(longer[9:])} (three networks)" in text
    )
    for name in ("trails of 32, pass 5", "three passes, pass 5"):
        assert max(tried[name][17:]) < 0.6 and mean(tried[name][17:]) < 0.5
    assert f"right {between(saved['break it']['right after one pass'])} of the time" in text


# W42


def test_w42_quotes_the_saved_run():
    saved, text = core.saved("W42"), guide("W42")
    rows = saved["loop"]["reader for the end"]
    cells = " | ".join(percent(row["all cards"]) for row in rows)
    assert f"| The reader finds the end | {cells} |" in text
    assert max(row["9 to 15"] for row in rows[:4]) < 0.005
    assert max(row["9 to 15"] for row in saved["loop"]["own answer"][1:4]) < 0.005
    alone = saved["loop"]["reader for the end, fitted on far cards"]
    assert {percent(share) for share in alone[:4]} == {"2%"} and "it gets 2%, a blind guess" in text
    own = saved["loop"]["own answer looks at"]
    assert min(own[1][2], own[2][4], own[3][8]) > 0.99
    assert [percent(share) for share in saved["loop"]["how sure"][2:4]] == ["100%"] * 2


def test_w42_quotes_the_reader_that_is_fitted_once():
    saved, text = core.saved("W42"), guide("W42")
    rows = saved["loop"]["reader fitted once looks at"]
    for passes, ahead in ((1, 2), (2, 4), (3, 8)):
        assert f"| {passes} | {ahead} steps ahead | {percent(rows[passes][ahead])} |" in text
    rival = saved["three blocks"]["reader fitted once looks at"]
    after = f"gives {percent(rival[1][2])} after pass 1 and {percent(rival[3][8])} after pass 3"
    assert after in text


def test_w42_quotes_the_alarms():
    saved, text = core.saved("W42"), guide("W42")
    trained, moved = saved["alarms"]["2"].values()
    assert f"it catches {percent(trained['caught'])} of the unfinished cards" in text
    assert percent(trained["false alarms"]) == "5%" and "with 5% false alarms" in text
    assert f"It catches {percent(moved['caught'])} of the unfinished cards" in text
    assert f"rings for {percent(moved['false alarms'])} of the finished ones" in text


def test_w42_quotes_the_changed_input_and_the_mistake():
    saved, text = core.saved("W42"), guide("W42")
    shares = [percent(x) for x in saved["try it"]["names the next card after pass 0 to 4"]]
    assert f"after every pass: {', '.join(shares[:-1])} and {shares[-1]}." in text
    found = saved["break it"]["the end is found after pass 0 to 4"]
    assert f"finds the end for {percent(found[0])} of the far cards at the start" in text


# W43


def test_w43_quotes_the_saved_run():
    saved, text = core.saved("W43"), guide("W43")
    always, half = saved["networks"]["0"], saved["networks"]["0.5"]
    for place, name in (("the note", "The twin's note"), ("the page", "The twin's page")):
        cells = " | ".join(
            f"{percent(x['follows the twin'][place])} say Clara" for x in (always, half)
        )
        assert f"| {name} | {cells} |" in text
    kept = " | ".join(
        f"{percent(x['keeps its answer, same runner-up']['the note'])} still say Ben"
        for x in (always, half)
    )
    assert f"in another order | {kept} |" in text
    assert f"is right {percent(always['right without']['the page'])} of the time" in text
    for network in saved["networks"].values():
        assert network["runner-up is second on its list"] > 0.995
        assert network["names the runner-up"] > 0.995


def test_w43_quotes_its_stories():
    saved, text = core.saved("W43")["example"], before_the_result("W43")
    for name in ("story", "twin"):
        assert " · ".join(saved[name]["words"][:8]) in text
        assert percent(saved[name]["first answer"]["Anna"]) == "70%"
    first = saved["story"]["first answer"]
    assert f"**Anna 70%**, Ben {percent(first['Ben'])}, Clara {percent(first['Clara'])}" in text
    assert f"**Ben {percent(saved['story']['second answer']['Ben'])}**" in text


def test_w43_quotes_every_network_at_three_percent():
    saved, text = core.saved("W43")["each seed"]["0.03"], guide("W43")
    follows = sorted(100 * share for share in saved["follows the note"])
    listed = f"{', '.join(f'{x:.0f}' for x in follows[:-1])} and {follows[-1]:.0f}% of the time"
    assert f"they follow their note {listed}" in text
    least = min(saved["right without the page"])
    assert f"all five networks are right at least {percent(least)} of the time" in text


def test_w43_quotes_the_changed_input_and_the_mistake():
    saved, text = core.saved("W43"), guide("W43")
    mean = saved["networks"]["0.5"]["right without"]["the note"]
    without = between(saved["each seed"]["0.5"]["right without the note"])
    assert f"still right {percent(mean)} of the time ({without} in five networks)" in text
    (mistake,) = {percent(x) for x in saved["break it"]["follows the note, each seed"]}
    assert f"{mistake} of the answers follow the twin" in text


# The order: predictions come before the numbers that they ask for


@pytest.mark.parametrize(
    ("week", "spoilers"),
    [
        ("W41", ["twice as far", "doubl", "4 steps", "90%", "pointer"]),
        ("W42", ["steps ahead**", "nothing until", "2%, a blind", "exact"]),
        ("W43", ["walks past", "counts again.", "never uses", "say Clara |"]),
    ],
)
def test_nothing_is_given_away_before_the_prediction(week, spoilers):
    text = before_the_result(week)
    assert [word for word in spoilers if word in text] == []


def test_the_modules_and_the_guide_name_the_same_functions():
    for week, functions in (
        ("W41", (w41.think, w41.by_steps)),
        ("W42", (w42.fit_reader, w42.steps_ahead)),
        ("W43", (w43.make_twin, w43.swap)),
    ):
        assert all(f"- `{function.__name__}(" in README for function in functions), week
