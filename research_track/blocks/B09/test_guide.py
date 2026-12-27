"""Every number in the guide comes from the saved results, and none of them too early."""

import re
from functools import cache

import pytest

pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import core, w41, w42, w43, w44, w45

README = (core.HERE / "README.md").read_text(encoding="utf-8")
WEEKS = (w41, w42, w43, w44, w45)


@cache
def guide(week: str) -> str:
    """One week's section, without the toy study below it, on one line."""
    section = next(part for part in re.split(r"(?m)^## ", README) if part.startswith(week))
    return " ".join(section.split("### Bonus")[0].split())


def assert_quoted(week: str, *phrases: str) -> None:
    """The guide has to contain these phrases, which hold the saved numbers."""
    assert [phrase for phrase in phrases if phrase not in guide(week)] == []


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def between(values) -> str:
    low, high = (round(100 * end(values)) for end in (min, max))
    return f"{low} to {high}%" if low < high else f"{low}%"


def interval(row) -> str:
    return f"{100 * row[1]:.0f} to {100 * row[2]:.0f}%"


def mean(values) -> float:
    return sum(values) / len(values)


@pytest.mark.parametrize("path", sorted((core.HERE / "figures").glob("*.png")))
def test_every_figure_is_shown_once(path):
    assert README.count(f"](figures/{path.name})") == 1


def test_every_figure_in_the_guide_exists():
    assert all((core.HERE / name).exists() for name in re.findall(r"\]\((figures/.*?)\)", README))


# W41


def test_w41_quotes_the_loop():
    saved = core.saved("W41")
    loop, seeds = saved["right"][w41.LOOP], saved["fourth pass, far cards"][w41.LOOP]
    assert [w41.reach(row) for row in loop[:4]] == [2, 4, 8, 9]
    assert max(max(row[2**count + 1 :]) for count, row in enumerate(loop[:3], 1)) < 0.005
    assert all(w41.reach(row) == 2 for row in saved["right"][w41.FORGETS])
    assert percent(saved["lazy guess"]) == "25%"
    assert_quoted(
        "W41",
        "right for cards up to 2 steps from their end and for no others",
        "Pass 2 gets to 4 steps and pass 3 to 8",
        f"For cards 15 steps away it's right {percent(loop[3][15])} of the time",
        f"{percent(mean(loop[3][9:]))} for all cards from 9 to 15 steps",
        f"({between(seeds)} in eight networks)",
        f"At 10 steps it drops to {percent(loop[3][10])}",
        "the fourth pass gets to 9 steps, not to 15",
        "you're right 25% of the time",
    )
    assert {percent(share) for share in loop[3][13:]} <= {"97%", "98%"}
    assert_quoted("W41", f"cards 9 to 12 steps away only {between(loop[3][9:13])}")


def test_w41_quotes_the_rivals():
    saved, rivals = core.saved("W41"), (w41.UNTIED, w41.SMALL)
    fourth = saved["fourth pass, far cards"]
    last = max(max(fourth[f"{name}, repeating the last"]) for name in rivals)
    again = max(max(fourth[name]) for name in rivals)
    untied, small = (percent(mean(saved["right"][name][5][9:])) for name in rivals)
    assert all(w41.reach(saved["right"][name][2]) == 8 for name in rivals)
    assert_quoted(
        "W41",
        f"gets at most {percent(last)} of the far cards right",
        f"it's at most {percent(again)}",
        f"brings only {untied} of them home, and {small} if",
    )
    weights = saved["weights"]
    assert weights[w41.UNTIED] == 3 * weights[w41.LOOP] > 3 * weights[w41.SMALL] * 0.95


def test_w41_quotes_who_notices():
    saved = core.saved("W41")["one card"]
    counts = saved["cards that change their answer, after pass 1 to 4"]
    assert len(counts) == 8
    assert all(abs(row[k] - 2**k) < 0.005 for row in counts for k in range(3))
    assert all(8 < row[3] < 9 for row in counts)
    assert_quoted("W41", "One, two, four.", "in all 256 maps and all eight networks")


def test_w41_quotes_the_changed_input_and_the_mistake():
    saved = core.saved("W41")
    rows = saved["stale cards"]["fourth pass, every seed"]
    fresh = [mean([row[k] for row in rows]) for k in range(9, 13)]
    tried = saved["try it"]
    near = [mean(column) for column in zip(*tried["trails of 16, six passes"], strict=True)]
    usual, cured = (
        [mean(column) for column in zip(*tried[name]["beyond 16 steps, right"], strict=True)]
        for name in ("usual training", "three to six passes")
    )
    eight = tried["passes on trails of 32"].index(8)
    assert len(rows) == 8 and min(near[:9]) > 0.995
    assert_quoted(
        "W41",
        f"Cards 9 to 12 jump to {percent(min(fresh))} or more (eight networks)",
        f"the others at {between(near[9:])} (three networks)",
        f"right {percent(cured[0])} of the time after five passes and {percent(cured[eight])}",
        f"The usual loop falls from {percent(usual[0])} to {percent(usual[eight])}",
        f"It's right {between(saved['break it']['right after one pass'])} of the time",
    )


# W42


def test_w42_quotes_the_reader():
    saved = core.saved("W42")
    rows = saved["loop"]["reader for the end"]
    cells = " | ".join(percent(row["all cards"]) for row in rows)
    assert max(row["9 to 15"] for row in rows[:4]) < 0.005
    assert max(row["9 to 15"] for row in saved["loop"]["own answer"][1:4]) < 0.005
    alone = saved["loop"]["reader for the end, fitted on far cards"]
    assert {percent(share) for share in alone[:4]} == {"2%"}
    own = saved["loop"]["own answer looks at"]
    assert min(own[1][2], own[2][4], own[3][8]) > 0.99
    assert [percent(share) for share in saved["loop"]["how sure"][2:4]] == ["100%"] * 2
    moves = saved["move the end"]["how far the state moves after pass 0 to 4"]
    one, two, three, four = [mean(column) for column in zip(*moves, strict=True)][1:]
    assert_quoted(
        "W42",
        f"| The reader finds the end | {cells} |",
        "it gets 2%, a blind guess",
        f"moves by {100 * one:.1f}%, {100 * two:.1f}% and {100 * three:.1f}% of the distance",
        f"and by {percent(four)} after pass 4",
    )


def test_w42_quotes_the_reader_that_is_fitted_once():
    loop, rival, shuffled = (
        core.saved("W42")["one reader"][name]
        for name in ("one block in a loop", "three blocks", "the loop, shuffled labels")
    )
    for ahead in (2, 4, 8):
        cells = [percent(loop[passes][ahead]) for passes in (1, 2, 3)]
        row = f"It names the card {ahead} steps ahead | {' | '.join(cells)} |"
        assert row in guide("W42").replace("**", "")
    assert_quoted(
        "W42",
        f"gives {percent(rival[1][2])} after pass 1 and {percent(rival[3][8])} after pass 3",
        f"the reader is right {between([shuffled[k][2**k] for k in (1, 2, 3)])} of the time",
    )


def test_w42_quotes_the_alarms():
    trained, moved, _ = core.saved("W42")["alarms"]["2"].values()
    false = percent(trained["false alarms"])
    assert false == "5%"
    assert_quoted(
        "W42",
        f"it catches {percent(trained['caught'])} of the answers that will change, with {false}",
        f"It catches {percent(moved['caught'])} of them",
        f"rings for {percent(moved['false alarms'])} of the final answers",
    )


def test_w42_quotes_the_changed_input_and_the_mistake():
    saved = core.saved("W42")
    shares = [percent(x) for x in saved["try it"]["names the next card after pass 0 to 4"]]
    found = saved["break it"]["the end is found after pass 0 to 4"]
    assert_quoted(
        "W42",
        f"names the next card {', '.join(shares[:-1])} and {shares[-1]} of the time",
        f"finds the end for {percent(found[0])} of the far cards at the start",
    )


# W43


def test_w43_quotes_the_swaps():
    networks = core.saved("W43")["networks"]
    always, half = (networks[share]["from the twin"] for share in ("0", "0.5"))
    for place in ("the note", "the page"):
        cells = " | ".join(
            f"{percent(x[place][names])} say Clara, Ben still gets {percent(x[place][chance])}"
            for names, chance in [("names the twin's", "chance of its own")]
            for x in (always, half)
        )
        assert_quoted("W43", f"| The twin's {place[4:]} | {cells} |")
    shares = {
        place: [x[place]["share of the vote"] for x in (always, half)]
        for place in ("the note", "the page")
    }
    note, page = ([percent(x) for x in rows] for rows in shares.values())
    other = networks["0"]["from the same witnesses in another order"]["the note"]
    assert_quoted(
        "W43",
        f"moves them {note[0]} of the way in the first network and {note[1]} in the second",
        f"The page alone moves them {page[0]} and {page[1]}",
        f"takes something from Ben in {percent(other['moved toward the twin'])} of the stories",
    )
    assert always["the note"]["moved toward the twin"] == 1
    for network in networks.values():
        twin = network["from the twin"]
        assert twin["nothing"]["names its own"] > 0.995
        together = sum(twin[place]["share of the vote"] for place in ("the note", "the page"))
        assert abs(together - 1) < 0.01
        assert network["runner-up is second on its list"] > 0.995
        assert network["a reader finds the runner-up in its note"] > 0.995


def test_w43_quotes_its_stories():
    saved, text = core.saved("W43")["example"], guide("W43").split("```bash")[0]
    for name in ("story", "twin"):
        assert " · ".join(saved[name]["words"][:8]) in text
    first, twin = (saved[name]["first answer"] for name in ("story", "twin"))
    anna, ben, clara = (percent(first[name]) for name in ("Anna", "Ben", "Clara"))
    second = percent(saved["story"]["second answer"]["Ben"])
    own = core.saved("W43")["networks"]["0"]["from the twin"]["nothing"]["chance of its own"]
    assert percent(twin["Anna"]) == anna
    assert f"**Anna {anna}**, Ben {ben}, Clara {clara}" in text
    assert f"**Ben {second}**" in text
    assert f"give him {percent(own)} on average" in text


def test_w43_quotes_the_five_networks_near_the_middle():
    rows = core.saved("W43")["each seed"]["0.03"]
    share = rows["the note's share of the vote"]
    assert max(share) < 0.5 and max(rows["batches without witnesses"]) < 35
    assert_quoted(
        "W43",
        f"do that in {between(rows['right without the page'])} of the stories",
        f"the note has {between(share)} of the vote",
        f"changes only {between(rows["names the twin's, given its note"])} of their answers",
    )


def test_w43_quotes_the_changed_input_and_the_mistake():
    saved = core.saved("W43")
    without = saved["networks"]["0.5"]["right without"]["the note"]
    each = saved["each seed"]["0.5"]["right without the note"]
    mistake = mean(saved["break it"]["names the twin's, given its note"])
    assert_quoted(
        "W43",
        f"still right {percent(without)} of the time ({between(each)} in five networks)",
        f"so one story in four, and we got {percent(mistake)}",
    )


# W44


def test_w44_quotes_the_alarm():
    saved = core.saved("W44")
    caught, zero = saved["mistakes with a ring"], saved["steps"].index(0)
    wrong, right = saved["curves"].values()
    at_ring, elsewhere = saved["goes wrong at a ring, and elsewhere"]
    rings, tokens = saved["rings in a right run"][0], saved["tokens in a right run"]
    assert wrong[: zero + 1] == right[: zero + 1] and max(wrong[:zero]) < 0.1 < wrong[zero]
    assert f"{rings:.1f}" == "1.0" and max(wrong[zero + 10 :]) < 0.05
    assert_quoted(
        "W44",
        f"A run has about {tokens:.0f} tokens. You test the alarm on the other"
        f" {saved['questions']} questions",
        f"It rings once in a right run, and still {percent(caught['all mistakes'][0])} of all",
        f"({interval(caught['all mistakes'])} if you draw other questions)",
        f"at random tokens would get {100 * rings / tokens:.1f}%",
        f"At a ring, {percent(at_ring)} of the runs go wrong",
        f"At any other token it's {100 * elsewhere:.1f}%",
        f"In {percent(wrong[zero + 1])} of the runs that went wrong the alarm rings once more",
        f"(In the right runs it's {percent(right[zero + 1])}.)",
        f"Both lines come from the {saved['questions with both']} questions",
        f"That's why the lines reach {percent(wrong[zero])}",
        f"rings before {percent(caught['mistakes in questions without a right run'][0])}",
        f"In {percent(saved['the wrong token had more than half'][0])} of the mistakes, the model"
        " had put more than half of its bets on the wrong token",
    )


def test_w44_quotes_its_example():
    shown = core.saved("W44")["example"]
    right, wrong = ("".join(row["tokens"]).split("<|im")[0] for row in shown["runs"].values())
    assert shown["question"] in guide("W44").split("```bash")[0]
    lines = [" ".join(pair) for pair in zip(right.split("\n"), wrong.split("\n"), strict=True)]
    assert " ".join(lines) in guide("W44")
    assert [a == b for a, b in zip(right.split("\n"), wrong.split("\n"), strict=True)][:3] == [
        True,
        True,
        False,
    ]


def test_w44_quotes_the_changed_input_and_the_mistake():
    saved = core.saved("W44")
    fewer, usual = (x["mistakes with a ring"]["all mistakes"][0] for x in (saved["try it"], saved))
    rings = saved["try it"]["rings in a right run"][0]
    assert_quoted(
        "W44",
        f"{percent(fewer)} instead of {percent(usual)}, with {rings:.1f} rings in a right run",
        f"lies {saved['tokens from the first wrong one to the last']:.0f} tokens earlier or more",
        "It doesn't ring before a single one of these digits",
    )
    assert saved["break it"]["mistakes with a ring"]["all mistakes"][0] == 0


# W45

UNREAD = "runs that we can't read"


def caught(row) -> float:
    return row["mistakes caught"][0]


def rings(row) -> float:
    return row["rings in a right run"][0]


def test_w45_quotes_the_alarms_at_home():
    alarms = core.saved("W45")["alarms"]
    for name, alarm in (
        ("The model's hesitation", w45.HESITATION),
        ("The linear monitor", w45.LINEAR),
        ("The small network", w45.NETWORK),
        ("The average surprise so far", w45.AVERAGE),
        ("A coin", w45.COIN),
    ):
        row = alarms[alarm][w45.PLAIN]
        assert_quoted("W45", f"| {name} | {percent(caught(row))} | {rings(row):.1f} |")


def test_w45_quotes_the_alarms_in_the_stories():
    saved = core.saved("W45")
    names = (w45.HESITATION, w45.LINEAR, w45.NETWORK, w45.STORY_LINEAR)
    home, story = ([saved["alarms"][name][x] for name in names] for x in (w45.PLAIN, w45.STORY))
    (_, linear_home, network_home, other_home) = home
    (hesitation, linear, network, other) = story
    sign, digit, torn = (
        f"rings {place}"
        for place in ("before a sign", "before a digit", "where the model hesitates")
    )
    assert abs(caught(linear_home) - caught(network_home)) < 0.1
    assert_quoted(
        "W45",
        f"they caught {percent(caught(linear_home))} and {percent(caught(network_home))}",
        f"it's {percent(caught(linear))} ({interval(linear['mistakes caught'])} if you draw",
        f"and {percent(caught(network))} ({interval(network['mistakes caught'])})",
        f"before a digit in {percent(linear[digit])} of all cases",
        f"before a sign in {percent(linear[sign])}",
        f"most of the time ({percent(network[sign])}), although at home it rarely did"
        f" ({percent(network_home[sign])})",
        f"{percent(network[torn])} of its rings come where the model itself hesitates, against"
        f" {percent(linear[torn])} for the linear one",
        f"It catches {percent(caught(other))} of the mistakes in new stories and"
        f" {percent(caught(other_home))} in the plain sums",
        f"It rings before a sign, {percent(other[sign])} of the time",
        f"now ring {rings(hesitation):.1f} and {rings(network):.1f} times in a right run",
        f"A coin that rings {rings(hesitation):.1f} times would catch"
        f" {percent(rings(hesitation) / saved['runs'][w45.STORY]['tokens in a right run'])} of",
        f"The network caught {percent(network_home['wrong steps'][0])} of them and the linear"
        f" monitor {percent(linear_home['wrong steps'][0])}",
        f"No. It rings {rings(linear):.1f} times in a right run",
    )


def test_w45_quotes_the_mistakes():
    plain, story = (core.saved("W45")["runs"][place] for place in (w45.PLAIN, w45.STORY))
    results, steps = (
        count[kind] / (count["result"] + count["step"] + count["answer"])
        for count, kind in ((plain, "result"), (story, "step"))
    )
    assert_quoted(
        "W45",
        f"In the plain sums, {percent(results)} of the mistakes were wrong results",
        f"In the stories {percent(steps)} are wrong *steps*, and"
        f" {percent(story['wrong steps that begin at a sign'])} of those go wrong at a plus",
        f"There were only {plain['step']} wrong steps in the plain sums",
        f"{plain[UNREAD]} of {16 * plain['questions']:,} here, and {story[UNREAD]} of the same",
    )


def test_w45_quotes_every_monitor_that_we_tried():
    rows = core.saved("W45_monitors")
    tried = [row for row in rows if "hesitation" not in row["kind"]]
    told = [row for row in rows if "hesitation" in row["kind"]]  # to look for something else
    at_home, away = (max(row[place]["caught"] for row in told) for place in ("plain", "story"))
    straight = [row["story"]["caught"] for row in tried if row["kind"].startswith("linear")]
    sixteen = [row for row in tried if row["kind"] == "network" and row["layer"] == 16]
    twenty = [row for row in tried if row["kind"] == "network" and row["layer"] == 20]
    earlier = [row for row in tried if row["kind"] == "network" and row["layer"] < 20]
    assert min(row["story"]["caught"] for row in twenty) > 0.6
    assert max(row["story"]["caught"] for row in earlier) < 0.25
    assert_quoted(
        "W45",
        f"We trained {len(tried)} monitors on the mistakes in the plain sums",
        f"the best of them catches only {percent(at_home)} of the mistakes at home and"
        f" {percent(away)} in the stories",
        f"none catches more than {percent(max(straight))} of the mistakes in the stories",
        f"It catches {between([row['story']['caught'] for row in sixteen])}, after"
        f" {between([row['plain']['caught'] for row in sixteen])} at home",
    )


def test_w45_quotes_the_changed_input_and_the_mistake():
    saved = core.saved("W45")
    again, broken = (saved[name] for name in ("try it", "break it"))
    hesitation, linear, network = (
        again[name][w45.STORY] for name in (w45.HESITATION, w45.LINEAR, w45.NETWORK)
    )
    coin, blind = (percent(caught(broken[name][w45.STORY])) for name in (w45.COIN, w45.LINEAR))
    assert_quoted(
        "W45",
        f"back at {rings(hesitation):.1f} rings in a right run and the small network at"
        f" {rings(network):.1f}",
        f"catch less, {percent(caught(hesitation))} and {percent(caught(network))}",
        f"The linear monitor stays blind. It catches {percent(caught(linear))}",
        f'The coin "catches" {coin} of the mistakes in the stories',
        f"The blind monitor gets {blind}",
    )


# The order: predictions come before the numbers that they ask for


@pytest.mark.parametrize(
    ("week", "spoilers"),
    [
        ("W41", ["twice as far", "doubl", "4 steps", "90%", "pointer", "one, two"]),
        ("W42", ["Zero, zero", "nothing until", "2%, a blind", "exact"]),
        ("W43", ["vote", "adds up", "say Clara,"]),
        ("W44", ["80%", "risk", "same state", "just as often"]),
        ("W45", ["blind", "plus or a minus", "before a digit", "wrong *steps*", "four times"]),
    ],
)
def test_nothing_is_given_away_before_the_prediction(week, spoilers):
    text = guide(week).split("```bash")[0]
    assert [word for word in spoilers if word in text] == []


def test_the_second_prediction_comes_before_its_result():
    for week, spoilers in (("W41", ["One, two, four"]), ("W42", ["what the reader reads"])):
        before = guide(week).split("--second")[0]
        assert "**Make another prediction:**" in before
        assert [word for word in spoilers if word in before] == []


def test_the_guide_names_every_function_that_you_write():
    for module, names in (
        (w41, ("think", "who_notices")),
        (w42, ("fit_reader", "one_reader")),
        (w43, ("make_twin", "swap")),
        (w44, ("first_mistake", "line_up")),
        (w45, ("set_threshold", "in_time")),
    ):
        for name in names:
            assert callable(getattr(module, name)) and f"`{name}(" in README
