"""Every number in the guide comes from the saved results, and none of them too early."""

import json
import re
from functools import cache

import pytest

pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import core, sums, w41, w42, w43, w44, w45

README = (core.HERE / "README.md").read_text(encoding="utf-8")
PAGES = json.loads((core.HERE / "weeks.json").read_text(encoding="utf-8"))["weeks"]
WEEKS = (w41, w42, w43, w44, w45)


@cache
def guide(week: str) -> str:
    """One week's section, without the toy study below it, on one line."""
    section = next(part for part in re.split(r"(?m)^## ", README) if part.startswith(week))
    return " ".join(section.split("\n### ")[0].split())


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
    every, single = saved["stale cards"].values()
    before = saved["right"][w41.LOOP][3][13:]
    fresh, alone = (
        [mean(column) for column in zip(*rows, strict=True)] for rows in (every, single)
    )
    assert between(alone[:4]) == between(fresh[9:13])  # only the card they copy from, 9 to 12 steps
    tried = saved["try it"]
    near = [mean(column) for column in zip(*tried["trails of 16, six passes"], strict=True)]
    usual, cured = (
        [mean(column) for column in zip(*tried[name]["beyond 16 steps, right"], strict=True)]
        for name in ("usual training", "three to six passes")
    )
    eight = tried["passes on trails of 32"].index(8)
    assert len(every) == len(single) == 8 and min(near[:9]) > 0.995
    assert_quoted(
        "W41",
        f"Cards 9 to 12 jump to {between(fresh[9:13])} (eight networks)",
        f"Cards 13 to 15 drop from {percent(mean(before))} to {percent(mean(fresh[13:]))}",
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
    assert {percent(share) for share in alone[1:4]} == {"2%"}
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


def test_w43_quotes_what_the_vote_is_worth():
    saved = core.saved("W43")
    each, single = saved["each seed"], saved["networks"]["0.5"]["single stories"]
    fair = [
        x for row in each.values() for x in row["one witness fewer: the note and the page together"]
    ]
    flips = sum(round(1000 * share) for share in each["0.5"]["names the twin's, given its note"])
    untrained = saved["a reader finds the runner-up in the note of an untrained network"]
    assert len(fair) == 30 and len(untrained) == 5 and min(untrained) > 0.995
    assert_quoted(
        "W43",
        f"nearly all of them do ({flips:,} of 5,000 in five networks)",
        f"The two parts came to {between(fair)} of the whole change, in all 30 networks",
        f"in {percent(single['off by more than 5 points'])} of the second network's stories",
        f"the worst one by {100 * max(each['0.5']['largest miss in a single story']):.0f} points",
        "(100% in all five that we tried)",
    )


def test_w43_answers_flip_at_half_of_the_vote():
    dots = [
        dot
        for row in core.saved("W43")["each seed"].values()
        for dot in zip(
            row["the note's share of the vote"],
            row["names the twin's, given its note"],
            strict=True,
        )
    ]
    assert len(dots) == 30
    assert all((share > 0.5) == (changed > 0.5) for share, changed in dots)
    # "Hardly any until nearly half, and soon after that nearly all of them"
    assert max(changed for share, changed in dots if share < 0.4) < 0.15
    assert min(changed for share, changed in dots if share > 0.65) > 0.95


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


def test_w44_quotes_the_model_itself():
    saved, again = core.saved("W44"), core.saved("W44")["the model again"]
    wrong, chances = again[w44.WRONG_RUN], again["chances of the digit where they part"]
    at, after = wrong["at the digit where the runs part, and at the next"]
    assert all(
        again[run]["largest difference to the saved numbers"] < 1e-3 for run in w44.SHOWN_RUNS
    )
    # The learner can compare the two runs: the same hesitation at the digit where they part
    fine = again[w44.FINE_RUN]["at the digit where the runs part, and at the next"]
    assert fine[0] == at > saved["threshold"] > fine[1]
    assert w44.WRONG_RUN in w44.OPEN and w44.FINE_RUN not in w44.OPEN
    assert_quoted(
        "W44",
        f"to each of {wrong['scores before each token']:,} possible tokens",
        f"the run has {wrong['tokens']} tokens",
        f"At {wrong['above 0.1']} of them",
        f"the hesitation is {at:.2f}",
        f"gave {percent(chances['4'])} to the right digit, 4, and {percent(chances['5'])} to the 5",
        f"it's even less sure ({after:.2f})",
        f'Put `"{w44.FINE_RUN}"` into your first cell',
        sums.FETCH,
    )


def test_w44_quotes_the_alarm():
    saved = core.saved("W44")
    caught, zero = saved["mistakes with a ring"], saved["steps"].index(0)
    every, wrong, right = saved["curves"].values()
    lone, twice = caught["mistakes in questions without a right run"], saved["two rings in a row"]
    at_ring, elsewhere = saved["goes wrong at a ring, and elsewhere"]
    rings, tokens = saved["rings in a right run"][0], saved["tokens in a right run"]
    assert wrong[: zero + 1] == right[: zero + 1] and max(wrong[:zero]) < 0.1 < wrong[zero]
    assert f"{rings:.1f}" == "1.0" and max(wrong[zero + 10 :]) < 0.05
    assert abs(every[zero] - caught["all mistakes"][0]) < 1e-3
    assert saved["questions without a right run"] == 10
    assert_quoted(
        "W44",
        f"A run has about {tokens:.0f} tokens. You test the alarm on the other"
        f" {saved['questions']} questions",
        f"It rings once in a right run, on average, and still {percent(caught['all mistakes'][0])}"
        f" of all {saved['runs that go wrong']} first mistakes",
        f"({interval(caught['all mistakes'])} if you draw other questions)",
        f"at random tokens would get {100 * rings / tokens:.1f}%",
        f"At a ring, {percent(at_ring)} of the runs go wrong",
        f"At any other token it's {100 * elsewhere:.1f}%",
        f"In {percent(wrong[zero + 1])} of these wrong runs the alarm rings once more",
        f"(In the right runs it's {percent(right[zero + 1])}.)",
        f"Orange and blue come from the {saved['questions with both']} questions",
        f"Why do these two lines reach {percent(wrong[zero])}, when the alarm catches"
        f" {percent(caught['all mistakes'][0])}",
        f"rings before {percent(lone[0])} of the first mistakes only ({interval(lone)}, because ten",
        f"has just gone wrong in {percent(twice['the first ring was at a mistake'])} of the cases",
        f"(Only {percent(twice['right runs in which it happens'])} of the right runs",
        f"That finds {percent(twice['share of all mistakes'])} of all mistakes",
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
    rings, broken = saved["try it"]["rings in a right run"][0], saved["break it"]
    assert_quoted(
        "W44",
        f"{percent(fewer)} instead of {percent(usual)}, with {rings:.1f} rings in a right run",
        f"lies {broken['tokens from the first mistake to there']:.0f} tokens earlier or more",
        "It doesn't ring before a single one of these digits",
        f"never hesitates by more than {broken['the highest hesitation there']:.2f} there",
    )
    assert broken["mistakes with a ring"]["all mistakes"][0] == 0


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
        ("A ring at every sign", w45.SIGNS),
        ("The average surprise so far", w45.AVERAGE),
        ("A coin", w45.COIN),
    ):
        row = alarms[alarm][w45.PLAIN]
        assert_quoted("W45", f"| {name} | {percent(caught(row))} | {rings(row):.1f} |")


def test_w45_quotes_the_two_monitors():
    saved = core.saved("W45")
    names = (w45.HESITATION, w45.LINEAR, w45.NETWORK, w45.STORY_LINEAR)
    home, story = ([saved["alarms"][name][x] for name in names] for x in (w45.PLAIN, w45.STORY))
    (hesitates_home, linear_home, network_home, other_home) = home
    (hesitation, linear, network, other) = story
    sign, digit, any_run = "rings before a sign", "rings before a digit", "rings in any run"
    assert abs(caught(linear_home) - caught(network_home)) < 0.1
    assert_quoted(
        "W45",
        f"It catches {percent(caught(hesitation))} of the mistakes in the stories",
        f"they caught {percent(caught(linear_home))} and {percent(caught(network_home))}",
        f"it's {percent(caught(linear))} ({interval(linear['mistakes caught'])} if you draw",
        f"and {percent(caught(network))} ({interval(network['mistakes caught'])})",
        f"rings {rings(linear):.1f} times in a right run, still close to its budget",
        f"The two alarms that work ring {rings(hesitation):.1f} and {rings(network):.1f} times",
        f"catches {percent(linear['wrong results'][0])} of the wrong results, but only"
        f" {percent(linear['wrong steps'][0])} of the wrong steps",
        f"because {percent(linear[digit])} of its rings come before a digit",
        f"It catches {percent(caught(other))} of the mistakes in new stories and"
        f" {percent(caught(other_home))} in the plain sums",
        f"It rings before a sign, {percent(other[sign])} of the time",
        f"It rings {linear[any_run]:.1f} times in a run, right or wrong, instead of"
        f" {linear_home[any_run]:.1f}",
        f"from {hesitates_home[any_run]:.1f} rings to {hesitation[any_run]:.1f} and the small"
        f" network from {network_home[any_run]:.1f} to {network[any_run]:.1f}",
    )


def test_w45_quotes_the_cheap_rival():
    saved = core.saved("W45")["alarms"]
    signs, limited, network, linear = (
        saved[name][w45.STORY]
        for name in (w45.SIGNS, w45.HESITATES_AT_SIGNS, w45.NETWORK, w45.LINEAR)
    )
    sign, torn = "rings before a sign", "rings where the model hesitates"
    fewer = caught(signs) * rings(network) / rings(signs)
    assert_quoted(
        "W45",
        f"catches {percent(caught(signs))} with {rings(signs):.1f} rings",
        f"The network catches {percent(caught(network))} with {rings(network):.1f}",
        f"{percent(network[sign])} of its rings come there,"
        f" {percent(saved[w45.NETWORK][w45.PLAIN][sign])} at home",
        f"you'd expect to catch {percent(fewer)}",
        f"{percent(network[torn])} of its rings come where the model itself hesitates"
        f" ({percent(linear[torn])} for the linear monitor)",
        f"it catches {percent(caught(limited))} with {rings(limited):.1f} rings",
    )


def test_w45_quotes_what_the_monitors_learned_from():
    notes = json.loads((core.HERE / "results" / "sums_plain.json").read_text())["monitors"]
    learned = {int(notes[name].split()[0]) for name in ("plain monitor", "plain network")}
    assert learned == {240} and all("layer 20" in note for note in notes.values())
    assert_quoted("W45", f"We took 240 plain questions, {240 - (w45.NEW - w45.SET)} of them new")
    assert_quoted("W45", f"another one, on {notes['story monitor'].split()[0]} stories")


def test_w45_quotes_the_mistakes():
    plain, story = (core.saved("W45")["runs"][place] for place in (w45.PLAIN, w45.STORY))
    results, steps = (
        count[kind] / (count["result"] + count["step"] + count["answer"])
        for count, kind in ((plain, "result"), (story, "step"))
    )
    assert_quoted(
        "W45",
        f"In the plain sums {percent(results)} of the mistakes were wrong *results*",
        f"In the stories {percent(steps)} are wrong steps, and"
        f" {percent(story['wrong steps that begin at a sign'])} of those go wrong at a plus",
        f"{percent(story['none'] / story['runs'])} of its runs are right, instead of"
        f" {percent(plain['none'] / plain['runs'])}",
        f"{plain[UNREAD]} of {16 * plain['questions']:,} here, and {story[UNREAD]} of the same",
    )


def test_w45_quotes_the_nine_examples():
    saved = core.saved("W45_monitors")["fewer examples"]
    without, others = (
        {place: [row[place]["caught"] for row in saved[name]] for place in ("plain", "story")}
        for name in ("networks without these questions", "networks without as many others")
    )
    linear = saved["linear monitor without these questions"]["story"]["caught"]
    ours = core.saved("W45")["alarms"][w45.LINEAR][w45.STORY]
    assert saved["wrong signs among them"] == len(saved["questions with a wrong sign"]) == 9
    assert len(without["story"]) == len(others["story"]) == 3
    assert max(without["story"]) < 0.5 * min(others["story"])
    assert_quoted(
        "W45",
        f"Among the {saved['mistakes to learn from']} mistakes that both monitors learned from",
        f"They catch {between(without['story'])} of the mistakes in the stories. Without nine"
        f" other questions it's {between(others['story'])}",
        f"{percent(caught(ours))} of the mistakes in the stories with them, and"
        f" {percent(linear)} without",
        f"At home, the networks without them catch {between(without['plain'])}, the others"
        f" {between(others['plain'])}.",
    )


def test_w45_quotes_every_monitor_that_we_tried():
    tried = core.saved("W45_monitors")["every monitor"]
    straight = [row["story"]["caught"] for row in tried if row["kind"].startswith("linear")]
    networks = {
        layer: [row for row in tried if row["kind"] == "network" and row["layer"] == layer]
        for layer in (8, 12, 16, 20)
    }
    away = {k: [row["story"]["caught"] for row in rows] for k, rows in networks.items()}
    assert min(away[20]) > 0.6 and max(away[8] + away[12] + away[16]) < 0.25
    best = caught(core.saved("W45")["alarms"][w45.NETWORK][w45.STORY])
    assert_quoted(
        "W45",
        f"We tried {len(tried)} monitors",
        f"All {len(tried)} learned from plain sums",
        f"the networks on layer 20 catch {between(away[20])} and those on layer 16 only"
        f" {between(away[16])}, after {between([row['plain']['caught'] for row in networks[16]])}",
        f"No linear one gets above {percent(max(straight))}",
        f"Only the three networks on it came near the {percent(best)}",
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
        f"The hesitation gets {percent(caught(hesitation))} of the mistakes with"
        f" {rings(hesitation):.1f} rings in a right run",
        f"the small network {percent(caught(network))} with {rings(network):.1f}",
        f"It catches {percent(caught(linear))}. A new threshold",
        f'The coin "catches" {coin} of the mistakes in the stories',
        f"The linear monitor gets {blind}",
    )


# The order: predictions come before the numbers that they ask for


@pytest.mark.parametrize(
    ("week", "spoilers"),
    [
        ("W41", ["twice as far", "doubl", "4 steps", "90%", "pointer", "one, two"]),
        ("W42", ["Zero, zero", "nothing until", "2%, a blind", "W42_arrows"]),
        ("W43", ["vote", "adds up", "say Clara,"]),
        ("W44", ["0.68", "39%", "At 4 of", "80%", "risk", "same state", "just as often"]),
        ("W45", ["blind", "before a digit", "wrong *step", "nine", "hindsight", "91%"]),
    ],
)
def test_nothing_is_given_away_before_the_prediction(week, spoilers):
    page = [PAGES[week][field] for field in ("name", "investigation", "output", "check")]
    text = "\n".join([guide(week).split("```bash")[0], *page])
    assert [word for word in spoilers if word in text] == []


def test_the_second_prediction_comes_before_its_result():
    for week, command, spoilers in (
        ("W41", "--second", ["One, two, four", "W41_one_card"]),
        ("W42", "--second", ["what the reader reads", "W42_arrows"]),
        ("W44", "B09.w44 ```", ["80%", "risk", "same state", "just as often", "W44.png"]),
    ):
        before = guide(week).split(command)[0]
        assert "**Make another prediction:**" in before
        assert [word for word in spoilers if word in before] == []


def test_the_reader_and_the_guide_fit_together():
    for week, page in PAGES.items():
        assert f"\n## {week} · {page['name']}\n" in README
    # "Write the comparison" starts at this heading. Without it, the page shows all of W44.
    w44_section = next(part for part in re.split(r"(?m)^## ", README) if part.startswith("W44"))
    assert "`solve(" in w44_section.split("\n### Exercise ")[1]


def test_the_guide_names_every_function_that_you_write():
    for module, names in (
        (w41, ("think", "who_notices")),
        (w42, ("fit_reader", "one_reader")),
        (w43, ("make_twin", "swap")),
        (w44, ("hesitation", "first_mistake", "line_up")),
        (w45, ("set_threshold", "in_time")),
    ):
        for name in names:
            assert callable(getattr(module, name)) and f"`{name}(" in README
