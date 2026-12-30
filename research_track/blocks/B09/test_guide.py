"""Every number in the guide comes from the saved results, and none of them too early."""

import json
import math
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
    assert min(loop[0][:3]) > 0.98
    assert max(max(row[2**count + 1 :]) for count, row in enumerate(loop[:3], 1)) < 0.001
    assert all(w41.reach(row) == 2 for row in saved["right"][w41.FORGETS])
    assert percent(saved["lazy guess"]) == "25%"
    assert_quoted(
        "W41",
        "over 98% right at each distance up to 2 steps, and under 0.1% at each longer distance",
        "In passes 1 to 3, each distance beyond the loop's reach scores about 0%",
        "Pass 2 gets to 4 steps and pass 3 to 8",
        f"For cards 15 steps away it's right {percent(loop[3][15])} of the time",
        f"{percent(mean(loop[3][9:]))} for all cards from 9 to 15 steps",
        f"({between(seeds)} in eight networks)",
        f"At 10 steps it drops to {percent(loop[3][10])}",
        "By our 80% rule the fourth pass gets to 9 steps",
        "you're right 25% of the time",
    )
    single = saved["fourth pass, every seed"][w41.LOOP]
    reached = [w41.reach(row) for row in single]
    assert sorted(reached) == [8, 9, 9, 9, 9, 15, 15, 15] and reached[0] == 15
    assert_quoted(
        "W41",
        "Three of the eight reach 15 steps, four reach 9 and one 8",
        f"in the notebook is right {percent(single[0][10])} of the time at 10 steps, so it",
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
    weights = saved["weights"]
    assert_quoted(
        "W41",
        f"({weights[w41.SMALL]:,} versus {weights[w41.LOOP]:,})",
        f"the best network across both sizes gets {percent(last)} of the far cards right",
        f"it's at most {percent(again)}",
        f"brings only {untied} of them home, and {small} with the narrower blocks",
    )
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
    every = saved["stale cards"]["fourth pass, every seed"]
    # One per trail. The four sources in each map are restored together.
    groups = saved["stale cards"]["only the card they copy from, 9 to 15 steps"]
    before = saved["right"][w41.LOOP][3][13:]
    fresh, grouped = (
        [mean(column) for column in zip(*rows, strict=True)] for rows in (every, groups)
    )
    assert grouped[4:] == pytest.approx(before, abs=1e-4)
    tried = saved["try it"]
    near = [mean(column) for column in zip(*tried["trails of 16, six passes"], strict=True)]
    usual, varied = (
        [mean(column) for column in zip(*tried[name]["beyond 16 steps, right"], strict=True)]
        for name in ("usual training", "three to six passes")
    )
    eight = tried["passes on trails of 32"].index(8)
    wrong = tried["three to six passes"]["beyond 16 steps, the other end"]
    assert len(every) == len(groups) == 8 and min(near[:9]) > 0.995
    assert_quoted(
        "W41",
        f"Cards 9 to 12 jump to {between(fresh[9:13])} (eight networks)",
        f"Across distances 9 to 12 this gives {between(grouped[:4])}",
        "this changes four cards per map at once",
        f"Cards 13 to 15 drop from {percent(mean(before))} to {percent(mean(fresh[13:]))}",
        f"the others at {between(near[9:])} (three networks)",
        f"right {percent(varied[0])} of the time after five passes and {percent(varied[eight])}",
        f"The usual loop falls from {percent(usual[0])} to {percent(usual[eight])}",
        f"names the wrong end for {percent(mean([row[eight] for row in wrong]))}",
        "about 4,500 block calls instead of 3,000",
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
    confidence = {f"{100 * share:.1f}%" for share in saved["loop"]["how sure"][2:4]}
    assert confidence == {"99.8%"}
    early = [f"{100 * row['9 to 15']:.2f}%" for row in rows[1:4]]
    moves = saved["move the end"]["how far the state moves after pass 0 to 4"]
    one, two, three, four = [mean(column) for column in zip(*moves, strict=True)][1:]
    assert_quoted(
        "W42",
        f"| The reader finds the end | {cells} |",
        f"the reader gets {early[0]}, {early[1]} and {early[2]} right, then jumps to"
        f" {percent(rows[4]['9 to 15'])} after pass 4",
        "the far cards of the same 256 maps. It scores about 2% on new maps",
        "average confidence in its top answer is 99.8%",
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
        f"It catches almost {percent(moved['caught'])} of them",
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
        "We have no new-map score for this four-map fit",
        f"guessing uniformly among 64 names would give 1/64 ≈ {100 / len(w42.NAMES):.2f}%",
    )


# W43


def test_w43_quotes_the_swaps():
    saved = core.saved("W43")
    networks, total = saved["networks"], len(saved["seeds"]) * len(w43.test_stories()["story"])
    always, half = (networks[share]["from the twin"] for share in ("0", "0.5"))

    def cell(row):
        count = round(total * row["names the twin's"])
        verb = "says" if count == 1 else "say"
        return f"{count:,} {verb} Clara, Ben gets {percent(row['chance of its own'])}"

    for place in ("the note", "the page"):
        cells = " | ".join(cell(x[place]) for x in (always, half))
        assert_quoted("W43", f"| The twin's {place[4:]} | {cells} |")
    shares = {
        place: [x[place]["share of the vote"] for x in (always, half)]
        for place in ("the note", "the page")
    }
    note, page = ([percent(x) for x in rows] for rows in shares.values())
    other = networks["0"]["from the same witnesses in another order"]["the note"]
    keeps_ben = round(total * half["the page"]["names its own"])
    assert total == 5_000 and keeps_ben == 4_999
    assert_quoted(
        "W43",
        "will Ben's odds against Clara fall",
        "lowers Ben's odds against Clara in all 1,000 stories for every seed in **both** groups",
        f"still says Ben in {keeps_ben:,} of {total:,} answers",
        f"moves them {note[0]} of the way in the first group and {note[1]} in the second",
        f"The page alone moves them {page[0]} and {page[1]}",
        f"lowers Ben's odds in {percent(other['moved toward the twin'])} of cases",
        f"leaves his mean probability at {percent(other['chance of its own'])}",
    )
    for group in (always, half):
        assert group["the note"]["moved toward the twin"] == 1
        assert group["nothing"]["names its own"] == 1
        assert percent(group["nothing"]["chance of its own"]) == "76%"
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
    fewer = [
        x for row in each.values() for x in row["one witness fewer: the note and the page together"]
    ]
    flips = sum(round(1000 * share) for share in each["0.5"]["names the twin's, given its note"])
    untrained = saved["a reader finds the runner-up in the note of an untrained network"]
    assert len(fewer) == 30 and len(untrained) == 5 and min(untrained) > 0.995
    assert_quoted(
        "W43",
        f"{flips:,} say Clara",
        "in-sample check",
        "These donors overlap training",
        "average the log-odds changes first",
        f"ranges from {between(fewer)} across 30 networks",
        f"by more than 5 points in {percent(single['off by more than 5 points'])} of cases",
        f"the worst one by {100 * max(each['0.5']['largest miss in a single story']):.0f} points",
        "(100% in all five that we tried)",
    )


def test_w43_network_averages_line_up_across_all_thirty_fits():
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
    often = [
        share
        for dose, row in core.saved("W43")["each seed"].items()
        for share in row["the note's share of the vote"]
        if float(dose) >= 0.1
    ]
    assert len(often) == 15 and min(often) > 0.5
    assert_quoted("W43", "About 100 of 1,000 batches are enough")
    # Descriptive bounds across the saved fits, independent of any one story.
    assert max(changed for share, changed in dots if share < 0.4) < 0.15
    assert min(changed for share, changed in dots if share > 0.65) > 0.95


def test_w43_distinguishes_paired_swaps_from_the_sample():
    cases = w43.test_stories()
    story = cases["story"]
    twin = w43.make_twin(story, cases["leader"])
    pages = set(w43.page_number(story).tolist())
    paired = sum(number in pages for number in w43.page_number(twin).tolist())
    donors = w43.one_witness_fewer(story, cases["second"])
    eligible = w43.eligible_for_training(donors).sum().item()
    seed = core.saved("W43")["each seed"]["0.3"]
    note, page = (seed[f"the {place}'s share of the vote"][0] for place in ("note", "page"))
    assert_quoted(
        "W43",
        f"Only {paired} of our {len(story):,} stories have their reverse in the sample",
        f"Of {len(donors):,} donor rows, {eligible} had pages eligible for training",
        f"{note:.2%} + {page:.2%} = {note + page:.2%}",
    )


def test_w43_tables_keep_the_rare_flips_and_label_the_extra_check():
    saved = core.saved("W43")
    summary, details = w43.summary(saved), w43.details(saved)
    assert "99.98%" in summary and "0.02%" in summary
    assert "in-sample, one witness fewer" in details and "overlap training" in details
    assert "Bayes classifier on this sample" in details and "best possible" not in details


def test_w43_quotes_its_stories():
    from math import log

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
    assert f"{first['Anna']:.2%} in the story and {twin['Anna']:.2%} in the twin" in text
    before, after = (saved[name]["second answer"] for name in ("story", "twin"))
    g, b = (log(row["Ben"] / row["Clara"]) for row in (before, after))
    assert g > 0 > b and before["Anna"] > 0
    assert_quoted(
        "W43",
        f"log({before['Ben']} / {before['Clara']})` is about {g:.2f}",
        f"log({after['Ben']} / {after['Clara']})` is about −{-b:.2f}",
        f"tie just {percent(g / (g - b))} of the way across",
    )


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
    assert f"numbers[{saved['example']['place']}]" in w44.OPEN
    assert_quoted(
        "W44",
        f"to each of {wrong['scores before each token']:,} possible tokens",
        f"the run has {wrong['tokens']} tokens",
        f"At {wrong['above 0.1']} of them",
        f"the hesitation is {at:.2f}",
        f"gave {percent(chances['4'])} to the right digit, 4, and {percent(chances['5'])} to the 5",
        f"it's even less sure ({after:.2f})",
        f'Put `"{w44.FINE_RUN}"` into the cell that draws the hesitation',
        sums.FETCH,
    )


def test_w44_quotes_the_alarm():
    saved = core.saved("W44")
    caught, zero = saved["mistakes with a ring"], saved["steps"].index(0)
    every, wrong, right = saved["curves"].values()
    lone, twice = caught["mistakes in questions without a right run"], saved["two rings in a row"]
    at_ring, elsewhere = saved["goes wrong at a ring, and elsewhere"]
    rings, tokens = saved["rings in a right run"][0], saved["tokens in a right run"]
    pairs = saved["wrong runs in questions with both"]
    assert wrong[: zero + 1] == right[: zero + 1] and max(wrong[:zero]) < 0.1 < wrong[zero]
    assert f"{rings:.1f}" == "1.0" and max(wrong[zero + 10 :]) < 0.05
    assert abs(every[zero] - caught["all mistakes"][0]) < 1e-3
    assert saved["questions without a right run"] == 10
    assert_quoted(
        "W44",
        f"A run has about {tokens:.0f} tokens. You test the alarm on the other"
        f" {saved['questions']} questions",
        f"The alarm catches {percent(caught['all mistakes'][0])}"
        f" of all {saved['runs that go wrong']} first mistakes",
        f"({interval(caught['all mistakes'])} when we resample questions)",
        f"It averages {rings:.2f} rings per right run",
        f"at random tokens would get {100 * rings / tokens:.1f}%",
        f"In {saved[w44.LINE]} runs that's where the model first goes wrong",
        f"At {percent(at_ring)} of ringing positions the model goes wrong",
        f"compared with {100 * elsewhere:.1f}% of quiet positions",
        f"The alarm rings in {round(wrong[zero] * pairs)} pairs",
        f"in {round(wrong[zero + 1] * pairs)} of the {pairs} wrong runs"
        f" ({percent(wrong[zero + 1])}) and in just {round(right[zero + 1] * pairs)}"
        f" of their right partners ({percent(right[zero + 1])})",
        f"Orange and blue come from the {saved['questions with both']} questions",
        f"That's why the orange and blue lines reach {percent(wrong[zero])}",
        f"rings before only {percent(lone[0])} of the first mistakes"
        f" ({interval(lone)}, because ten",
        f"has just gone wrong in {percent(twice['the first ring was at a mistake'])} of the cases",
        f"(Only {percent(twice['right runs in which it happens'])} of the right runs",
        f"That finds {percent(twice['share of all mistakes'])} of all mistakes",
        f"In {percent(saved['the wrong token had more than half'][0])} of the mistakes, the model"
        " had put more than half of its bets on the wrong token",
    )


def test_w44_recounts_the_misses_from_the_runs():
    """Find each first difference one token at a time, independently of the alarm code."""
    plain = sums.saved_runs("plain")
    runs = plain.pick(plain.question >= w45.SET)
    result = w44.experiment()
    right, errors = set(), {}
    for i, question in enumerate(runs.question.tolist()):
        tokens = zip(runs.written[i].tolist(), runs.right[i].tolist(), strict=True)
        for at, (written, expected) in enumerate(tokens):
            if written != expected:
                missed = float(runs.hesitation[i, at]) <= result["threshold"]
                chance = math.exp(-float(runs.surprise[i, at]))
                answer = runs.text(i).removesuffix("<|im_end|>").splitlines()[-1]
                errors.setdefault(question, []).append((missed, at, written, chance, answer))
                break
        else:
            right.add(question)

    saved = core.saved("W44")
    mixed = sum(row[0] for q in errors.keys() & right for row in errors[q])
    assert (
        mixed == result["missed in questions with both"] == saved["missed in questions with both"]
    )
    key = "the questions without a right run"
    rows = core.readable(result[key])
    assert rows == saved[key]
    assert [row["question"] for row in rows] == sorted(errors.keys() - right)
    for row in rows:
        missed, places, tokens, chances, answers = zip(*errors[row["question"]], strict=True)
        assert row["wrong runs"] == len(missed) and row["missed"] == sum(missed)
        assert row["places"] == len(set(places)) and row["wrong tokens"] == len(set(tokens))
        assert row["answers"] == len(set(answers))
        assert row["chance of the wrong token"] == core.readable([min(chances), max(chances)])

    details = " ".join(w44.details(result).split())
    assert "3 of 291" in details and "167 5/16 2 2 56.5% to 98.6% 4" in details
    assert "5/16" not in w44.summary(result)


def test_w44_counts_the_mistakes_without_a_ring():
    saved = core.saved("W44")
    ten = saved["the questions without a right run"]
    here = [row for row in ten if row["missed"]]
    few, rest = saved["missed in questions with both"], sum(row["missed"] for row in here)
    silent = [row for row in here if row["missed"] == row["wrong runs"]]
    heard = [row for row in ten if not row["missed"]]
    least = min(row["chance of the wrong token"][0] for row in silent)
    most = max(row["chance of the wrong token"][1] for row in heard)
    assert len(ten) == saved["questions without a right run"] and len(heard) == 4 and most < least
    assert sorted(row["chance of the wrong token"][1] for row in heard)[-2] < 0.95
    assert few + rest == round(
        saved["runs that go wrong"] * (1 - saved["mistakes with a ring"]["all mistakes"][0])
    )
    prompt = guide("W44").split("Which mistakes does the alarm miss?")[1]
    question, answer = prompt.split("<details><summary>Answer</summary>", 1)
    assert (
        str(few + rest) not in question
        and f"It misses {few + rest}" in answer.split("</details>")[0]
    )
    assert len(here) == 6 and len(silent) == 5
    silent_misses = sum(row["missed"] for row in silent)
    (partial,) = [row for row in here if row["missed"] < row["wrong runs"]]
    assert silent_misses == 80 and partial["missed"] == 5 and rest == 85
    assert all(row["places"] == row["wrong tokens"] == 1 for row in silent)
    assert all(row["wrong runs"] == 16 for row in silent)
    assert sum(row["answers"] == 1 for row in silent) == 3
    assert_quoted(
        "W44",
        f"It misses {few + rest} of the {saved['runs that go wrong']}. Only {few} of them are in"
        f" the {saved['questions with both']} questions with both kinds of run",
        "On how many does the alarm miss at least one first mistake?",
        f"Those {rest} misses come from just six questions. On ten questions no run is right",
        "On five of these ten it never rings in time",
        "All 16 runs go wrong at the same place, with the same token",
        f"at least {100 * least:.1f}% of its bets on it",
        "On four others every run goes wrong as well, but the alarm always rings",
        f"on one of them only slightly less ({100 * most:.1f}%)",
        f"The alarm missed {partial['missed']} of its {partial['wrong runs']} mistakes",
        f"5 × 16 = {silent_misses} misses, and the sixth brings us to {rest}",
        "on three of the five questions, all 16 runs agree on the same wrong answer",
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


def test_w45_quotes_the_calibration_ties():
    plain = w45.saved_runs("plain")
    right = (plain.written == plain.right).all(1)
    scores = plain.hesitation[right & (plain.question < w45.SET)]
    threshold = float(scores[scores.isfinite()].sort(descending=True).values[len(scores)])
    threshold = round(threshold, 3)
    assert threshold == core.saved("W44")["threshold"]
    assert threshold == core.saved("W45")["alarms"][w45.HESITATION][w45.PLAIN]["threshold"]
    above, tied = int((scores > threshold).sum()), int((scores == threshold).sum())
    assert above < len(scores) < above + tied
    assert_quoted(
        "W45",
        f"{w45.SET} calibration questions gave {len(scores)} right runs",
        f"{above} scores exceed {threshold} and {tied} tie there",
        f"Including ties gives {above + tied}",
    )


def test_w45_counts_tickets_and_disagreements_from_the_runs():
    story = w45.saved_runs("story")
    runs = story.pick(story.question >= w45.NEW)
    mistake = w44.first_mistake(runs.written, runs.right)
    right, wrong = mistake < 0, (mistake >= 0).nonzero()[:, 0]
    saved, scores = core.saved("W45")["alarms"], w45.alarms(runs)
    totals, caught = {}, {}
    for name in (w45.SIGNS, w45.NETWORK, w45.HESITATES_AT_SIGNS):
        ringing = scores[name] > saved[name][w45.STORY]["threshold"]
        totals[name] = int(ringing[right].sum())
        assert ringing[right].any(1).all()
        caught[name] = ringing[wrong, mistake[wrong]]
    network, sign = caught[w45.NETWORK], caught[w45.SIGNS]
    assert_quoted(
        "W45",
        f"On the {len(wrong):,} wrong runs, the network alone catches"
        f" {int((network & ~sign).sum())}"
        f" and the sign rule alone catches {int((sign & ~network).sum())}",
        f"saves {totals[w45.SIGNS] - totals[w45.NETWORK]} rings",
        f"The sign rule gives {totals[w45.SIGNS]:,} rings. The network gives {totals[w45.NETWORK]}",
        f"Restricting hesitation to signs gives {totals[w45.HESITATES_AT_SIGNS]}",
        f"All three interrupt **{int(right.sum())}/{int(right.sum())}** right runs",
    )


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
        f"it's {percent(caught(linear))} ({interval(linear['mistakes caught'])} when we resample",
        f"and {percent(caught(network))} ({interval(network['mistakes caught'])})",
        f"rings {rings(linear):.1f} times per right run",
        f"Hesitation and the small network ring {rings(hesitation):.1f} and {rings(network):.1f}",
        f"catches {percent(linear['wrong results'][0])} of the wrong results, but only"
        f" {percent(linear['wrong steps'][0])} of the wrong steps",
        f"On stories, {percent(linear[digit])} of its rings come before a digit",
        f"It catches {percent(caught(other))} of the mistakes in new stories and"
        f" {percent(caught(other_home))} in the plain sums",
        f"It rings before a sign, {percent(other[sign])} of the time",
        f"The linear monitor rings {linear[any_run]:.1f} times in a run, right or wrong, instead of"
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
        f"{percent(story['none'] / story['runs'])} of its runs right, down from"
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
        f"The {len(tried)}-monitor comparison and the nine-question test use unrounded scores",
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
        ("W42", ["round to zero", "0.18%", "about 2%", "W42_arrows"]),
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
