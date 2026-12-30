"""One question from W05 to W60: every step is in its week, and every number comes from a week."""

import json
import re

import pytest

from research_track.course import ROOT, block_for

GUIDE = (ROOT / "guides" / "thesis.md").read_text(encoding="utf-8")
# Week -> the words that its step can't do without. The times repeat the table in the guide.
STEPS = {
    "W05": ("**Choose a question for the year.**", "takes no extra time"),
    "W15": ("**Now build your simpler story.**", "half an hour, in place of the bonus"),
    "W30": ("**Now one of your own.**", "Take an hour for it"),
    "W45": ("**Keep your own question, or let it go?**", "15 minutes, in place of the bonus"),
    "W55": (
        "Would your own claim survive this block?",
        "Take half an hour for it. If time is short, skip the bonus",
    ),
    "W60": ("You've been asking these questions of your own claim", "They can't test it any more"),
}
TIMES = {
    "W05": "5 minutes",
    "W15": "30 minutes",
    "W30": "1 hour",
    "W45": "15 minutes",
    "W55": "30 minutes",
}


def section(week: str) -> str:
    text = (ROOT / "blocks" / block_for(week) / "README.md").read_text(encoding="utf-8")
    [found] = [part for part in re.split(r"(?m)^## (?=W\d\d)", text) if part.startswith(week)]
    return found


def saved(block: str, name: str):
    return json.loads((ROOT / "blocks" / block / "results" / name).read_text(encoding="utf-8"))


def flat(text: str) -> str:
    return " ".join(text.split())


@pytest.mark.parametrize("week", STEPS)
def test_the_step_is_in_the_week_and_in_both_notebooks(week):
    places = [section(week)]
    folder = ROOT / "blocks" / block_for(week)
    for role in ("exercises", "solutions"):
        [book] = folder.glob(f"*_{role}.ipynb")
        cells = json.loads(book.read_text(encoding="utf-8"))["cells"]
        places.append("\n".join("".join(cell["source"]) for cell in cells))
    for text in places:
        assert all(words in text for words in STEPS[week])


def test_the_table_gives_the_times_of_the_weeks():
    rows = dict(re.findall(r"(?m)^\| \[(W\d\d)\].*\| ([^|]+) \|$", GUIDE))
    assert rows == TIMES
    assert "\n| [W56 to W60](../blocks/B12/README.md) |" in GUIDE
    # What the steps add for a learner who never does the bonus: four rows, and the last is five weeks.
    minutes = [int(time) for time in re.findall(r"\| the bonus \| (\d+) minutes", GUIDE)]
    assert len(minutes) == 4 and round((sum(minutes) + 4 * minutes[-1]) / 60) == 3
    assert "it's about three hours over the year" in GUIDE


def test_a_change_and_a_stop_are_allowed():
    assert "Change your question now" in section("W15")
    assert "If you know a better question by now, take that one" in section("W30")
    assert "Letting go for a good reason is a success" in section("W45")
    assert "**Letting go counts as a success,**" in GUIDE


def test_the_results_are_folded_and_ask_first():
    week = section("W55").split("### Looking back")[1]
    question, _ = week.split("<details><summary>Count them</summary>")
    assert "how many different countries are in these 120?" in question
    assert "45" not in question and "nine" not in question
    # The guide opens before W04's successors are done, so their results stay in the two folds.
    visible = re.sub(r"(?s)<details>.*?</details>", "", GUIDE).split("## Three projects")[0]
    assert not re.search(r"\b(33|36|42|43|45|46|48|79)\b", visible)
    assert GUIDE.count("<details>") == GUIDE.count("</details>")


def test_three_weeks_share_their_countries():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("matplotlib")
    from research_track.blocks.B01 import w04
    from research_track.blocks.B06 import w26
    from research_track.blocks.B11 import w55

    tried = dict(pair.split() for pair in flat(w04.COUNTRIES).split(", "))
    first = saved("B01", "W04.json")
    # GPT-2 gets these three wrong in the prompt itself, so W04 leaves them out.
    counted = tried.keys() - {"Switzerland", "Australia", "Canada"}
    assert (first["tried"], first["countries"]) == (len(tried), len(counted)) == (39, 36)

    capitals, again = w26.CAPITALS, w55.ANSWERS["capital"]
    assert capitals == again and w26.ASK_CAPITAL == w55.PROMPTS["capital"]
    words = saved("B06", "W26.json")["questions"]["capital"]["words (Patchscope, sum)"]
    answers = {country: said[0] for country, said in words.items()}
    repeated = dict(zip(again, saved("B11", "W55_ways.json")["capital"]["words"][0], strict=True))
    assert answers == repeated and answers["Netherlands"] == "Rot"

    right = sum(answers[country] == capital for country, capital in capitals.items())
    shared = saved("B01", "W04b.json")["examples"]["Germany"]["+ the shared step"]
    rows = [
        (shared["copied"], shared["countries"]),
        (right, len(capitals)),
        (right, len(again)),
    ]
    text = section("W55").split("### Looking back")[1]
    assert re.findall(r"\| (\d+) of (\d+) \|", text) == [(str(a), str(b)) for a, b in rows]
    assert f"Together that's {sum(a for a, _ in rows)} of {sum(b for _, b in rows)}." in text
    assert f"There are {len(counted | capitals.keys())}." in text
    assert len(capitals.keys() - counted) == 9 and "W26 has nine that W04 didn't count" in text
    others = saved("B11", "W55.json")["not on the list"]["other countries"]
    assert not w55.OTHERS.keys() & again.keys()
    assert f"about {others['count']} others, it was {others['put in']:.0%}." in text
    known = len(w55.OTHERS.keys() & w26.LONG_CAPITALS.keys())
    assert f"{known} of those {others['count']} were already on W26's longer list" in text


def test_the_guide_quotes_the_weeks():
    text = flat(GUIDE)
    shared = saved("B01", "W04b.json")["examples"]["Germany"]["+ the shared step"]
    assert shared["copied"] == shared["countries"]
    assert f"It works for all {shared['countries']} countries." in text

    question = saved("B06", "W26.json")["questions"]["capital"]
    total = question["donors"]
    added, copied = (round(question[name]["rate"] * total) for name in ("sum", "Patchscope"))
    assert f"The sum names {added} of {total} capitals. With the state in the question" in text
    assert f"in the question it's {copied}." in text

    lens = saved("B06", "W27.json")
    readers = lens["places"]["at the country"]["readers"]
    name, state = (
        round(readers[reader]["percent"] * lens["countries"] / 100)
        for reader in ("word embedding", "J-lens")
    )
    assert f"for {name} of {lens['countries']} countries" in text
    assert f"the lens you built finds {state}." in text

    ways = saved("B11", "W55.json")
    assert f"from {min(ways['scores']):.0%} to {max(ways['scores']):.0%}" in text
    typed = ways["not on the list"]
    more = typed["other countries"]
    assert round(typed["name in the prompt"] * total) == copied
    new = [round(more[key] * more["count"]) for key in ("put in", "name in the prompt")]
    assert f"On {more['count']} others it's {new[0]} against {new[1]}" in text
    assert (
        f"{copied} and {copied} times in {total}, {new[0]} and {new[1]} times in {more['count']}"
        in text
    )
    assert f"None of these {total + more['count']} names" in text


def test_the_gap_between_the_copied_state_and_the_typed_name():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("matplotlib")
    from research_track.blocks.B11 import common as core
    from research_track.blocks.B11 import w55

    try:
        _, model = core.load()
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    names, right = list(w55.OTHERS), w55.first_tokens(w55.OTHERS.values())
    ask = w55.PROMPTS["capital"]
    with torch.no_grad():
        states = w55.name_states(names, space=True, start=True)[4]
        copied = w55.Prompt(ask, start=True).complete(states, 1)[:, 0]
        texts = [core.tokens(ask.replace(" x ", f" {name} ")) for name in names]
        typed = [model(torch.tensor([ids])).logits[0, -1].argmax() for ids in texts]
    gap = (copied == right).double() - (torch.stack(typed) == right).double()
    draws = torch.randint(len(gap), (10_000, len(gap)), generator=torch.manual_seed(0))
    low, high = torch.quantile(gap[draws].mean(1), torch.tensor([0.025, 0.975]).double())
    mean, low, high = (100 * value.item() for value in (gap.mean(), low, high))
    quoted = f"a gap of {mean:.0f} points [{low:.1f}, +{high:.1f}] over countries"
    assert quoted.replace("-", "−") in flat(GUIDE)
    assert low < -10 and "could be more than ten points ahead" in flat(GUIDE)
