"""One question from W05 to W60: every step is in its week, and every number comes from a week."""

import csv
import json
import re
from collections import Counter
from urllib.parse import parse_qsl, urlsplit

import pytest

from research_track.course import ROOT, WEEKS, block_for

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
    "W56": ("What else would give the same number?",),
    "W57": ("What does a wrong case cost, and who pays for it?",),
    "W58": ("If your tool broke tonight, which test would notice?",),
    "W59": ("What would chance get on your examples?",),
    "W60": ("Who'd love to see your claim fall?", "They can't test it any more"),
}
OWN = "**Your own claim, 20 minutes, in place of the bonus.**"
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


@pytest.fixture(scope="module")
def page():
    """What the study app shows at a bookmark: the open text, and all of it."""
    testing = pytest.importorskip("streamlit.testing.v1")
    pages = {}

    def show(**query: str) -> tuple[str, str]:
        key = tuple(sorted(query.items()))
        if key not in pages:
            app = testing.AppTest.from_file(
                str(ROOT.parent / "mastery_hub" / "read.py"), default_timeout=60
            )
            app.query_params.update(query)
            app.run()
            assert not app.exception
            folded = {id(text) for fold in app.expander for text in fold.markdown}
            texts = [text.value for text in app.markdown]
            shown = [text.value for text in app.markdown if id(text) not in folded]
            anchors = [str(part.proto) for part in app.get("html")]
            pages[key] = "\n".join(shown), "\n".join(texts + anchors)
        return pages[key]

    return show


@pytest.mark.parametrize("week", ["W56", "W57", "W58", "W59", "W60"])
def test_the_week_page_shows_its_question_before_the_bonus(page, week):
    """The study app shows one week at a time, so each needs its own question."""
    shown, _ = page(week=week, guide="block")
    before, *bonus = shown.split("### Bonus")
    assert bonus and before.count(OWN) == 1
    question = before.split(OWN)[1]
    assert STEPS[week][0] in question and "\n#" not in question
    others = [words[0] for other, words in STEPS.items() if other > "W55" and other != week]
    assert week == "W60" or not any(words in shown for words in others)


def slug(heading: str) -> str:
    heading = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    # The reader turns the weekly heading separator into a single hyphen.
    heading = re.sub(r"^(W\d\d) · ", r"\1 ", heading)
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def test_no_link_goes_to_a_heading_that_its_page_hides(page):
    pytest.importorskip("streamlit")
    from mastery_hub import research

    blocks = sorted(ROOT.glob("blocks/B*/README.md"))
    links = {}
    for doc in [ROOT / "README.md", *(ROOT / name for name in research.GUIDES.values()), *blocks]:
        for part in re.split(r"(?m)^(?=## W\d\d\b)", doc.read_text(encoding="utf-8")):
            own = re.match(r"## (W\d\d)", part) if doc in blocks else None
            weeks = [own[1]] if own else WEEKS
            if doc in blocks and not own:
                weeks = [week for week in WEEKS if block_for(week) == doc.parent.name]
            for found in research.MARKDOWN_REF.finditer(part):
                if found["ticks"] or found["image"] or "#" not in found["url"]:
                    continue
                for week in weeks:
                    target = research.resolve_link(found["url"], doc, week)
                    if target and target.startswith("?") and "#" in target:
                        links[target] = f"{doc.relative_to(ROOT)}: {found['url']}"
    assert any("guide=block#w56" in target for target in links)
    hidden = set()
    for target, source in links.items():
        parts = urlsplit(target)
        query = dict(parse_qsl(parts.query))
        if query["guide"] != "block":
            query["week"] = "W01"  # the same page in every week
        _, text = page(**query)
        headings = {slug(heading) for heading in re.findall(r"(?m)^#+ (.*)$", text)}
        if parts.fragment not in headings and f'<a id=\\"{parts.fragment}\\"' not in text:
            hidden.add(source)
    assert not hidden


def test_w55_says_that_w26_gave_the_recipe():
    """W26 already has the prompt, both places and the 79%, so nobody rebuilds it blind."""
    known, week = section("W26"), section("W55")
    match = re.search(r"The capital of France is Paris\..*?The capital of x is", week)
    assert match is not None
    prompt = match[0]
    assert all(
        words in known
        for words in (prompt, "after four blocks", "just before block 1", "79% of the capitals")
    )
    plan = json.loads((ROOT / "blocks" / "B11" / "weeks.json").read_text(encoding="utf-8"))
    promise = plan["weeks"]["W55"]["investigation"]
    assert "before you see anyone else's result" not in promise
    asked = week.split("<details>")[0]
    assert all("W26" in text and "had to guess" in text for text in (promise, asked))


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


def test_project_reserves_cases_before_seeing_outcomes():
    build, compare = section("W15"), section("W30")
    assert "fresh families of examples" in build and "even in a course average" in build
    assert "Keep variations of one example together" in build
    assert compare.index("Write down both predictions") < compare.index("Run the fixed comparison")
    assert "exploratory" in compare and "Splitting an old list now cannot make it fresh" in compare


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
    with (ROOT / "blocks/B11/results/w04b_germany.csv").open(encoding="utf-8", newline="") as file:
        replay = list(csv.DictReader(file))
    assert {row["country"]: row["capital"] for row in replay} == tried
    counted = {row["country"] for row in replay if row["kept"] == "1"}
    assert tried.keys() - counted == {"Switzerland", "Australia", "Canada"}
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
    assert f"There it's {new[0]} against {new[1]}" in text
    assert (
        f"gave the right first token for {copied} of {total} names and {new[0]} of {more['count']} other names. "
        f"The typed name got {copied} and {new[1]}." in text
    )
    assert f"first token of the capital right for {copied} countries in {total}" in text
    # Nobody said beforehand which gap still counts as equal, so no claim may say it.
    claims = re.findall(r"(?<!\*)\*([^*]+)\*(?!\*)", GUIDE.split("## Three projects")[0])
    assert any("The typed name got" in claim for claim in claims)
    assert not any("as often as" in claim for claim in claims)
    assert "we never said how close counts as equal" in text
    assert f"None of these {total + more['count']} names" in text


def test_the_copied_state_against_the_typed_name():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("matplotlib")
    from research_track.blocks.B06 import w26
    from research_track.blocks.B11 import common as core
    from research_track.blocks.B11 import w55

    try:
        _, model = core.load()
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    ask = w55.PROMPTS["capital"]

    @torch.no_grad()
    def both(answers):
        names, right = list(answers), w55.first_tokens(answers.values())
        states = w55.name_states(names, space=True, start=True)[4]
        copied = w55.Prompt(ask, start=True).complete(states, 1)[:, 0]
        texts = [core.tokens(ask.replace(" x ", f" {name} ")) for name in names]
        typed = [model(torch.tensor([ids])).logits[0, -1].argmax() for ids in texts]
        return names, copied == right, torch.stack(typed) == right

    names, copied, typed = both(w55.ANSWERS["capital"])
    assert int(copied.sum()) == int(typed.sum()) == 33
    assert [names[row] for row in torch.where(copied & ~typed)[0]] == ["Jamaica"]
    assert [names[row] for row in torch.where(typed & ~copied)[0]] == ["Netherlands"]
    known = len(w55.OTHERS.keys() & w26.LONG_CAPITALS.keys())
    assert f"{len(w55.OTHERS)} other names, {known} of which were already on W26's longer" in flat(
        GUIDE
    )
    names, copied, typed = both(w55.OTHERS)
    assert int(copied.sum()) == 22 and int(typed.sum()) == 24
    assert [names[row] for row in torch.where(copied & ~typed)[0]] == ["Mexico"]
    assert {names[row] for row in torch.where(typed & ~copied)[0]} == {
        "Venezuela",
        "Albania",
        "Kenya",
    }


def test_paired_interval_from_the_saved_rows():
    from research_track.labs.country_rows import PAIRED, read

    text = flat(GUIDE)
    assert "copying alone got Jamaica right and typing alone got the Netherlands right" in text
    gaps = [int(row["copy_minus_typed"]) for row in read(PAIRED) if row["cohort"] == "others"]
    n = len(gaps)
    assert n == 48
    # Count ordered resamples by their sum. Each draw keeps the two predictions paired.
    outcomes = Counter(gaps)
    counts = Counter({0: 1})
    for _ in gaps:
        updated = Counter()
        for subtotal, ways in counts.items():
            for value, frequency in outcomes.items():
                updated[subtotal + value] += ways * frequency
        counts = updated
    assert sum(counts.values()) == n**n

    def percentile(k):
        running = 0
        for total, count in sorted(counts.items()):
            running += count
            if running * 40 >= k * n**n:
                return 100 * total / n
        raise AssertionError("Missing quantile")

    mean = 100 * sum(gaps) / n
    low, high = percentile(1), percentile(39)
    assert f"{mean:.2f} percentage points".replace("-", "−") in text
    assert f"from {low:.1f} to +{high:.1f} points".replace("-", "−") in text
    assert low < -10 and "could still be more than ten points ahead" in text
