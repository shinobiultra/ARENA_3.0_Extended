"""Verify the shipped research curriculum and executable week contracts offline."""

import json
import re
from collections import Counter, defaultdict
from importlib import import_module
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from mastery_hub.read import inventory, parts
from research_track import course

WEEKS = tuple(f"W{number:02}" for number in range(1, 61))
BLOCKS = tuple(f"B{number:02}" for number in range(1, 13))
STAGES: tuple[course.Stage, ...] = ("recall", "change", "transfer")
ALIASES = {"A57": "L6", "A59": "L16", "A60": "L23"}
STAGE_SECONDS = dict(zip(STAGES, (30, 45, 60), strict=True))


@pytest.fixture(scope="module")
def curriculum() -> course.Course:
    return course.load()


def test_heavy_weeks_have_one_primary_investigation(curriculum):
    multiple = {
        week
        for week, row in curriculum.weeks.items()
        if sum(curriculum.readings[k]["mode"] == "Replicate" for k in row["assignments"]) > 1
    }
    assert len(multiple) == 13
    assert set(curriculum.priorities) == multiple
    for week in multiple:
        row = curriculum.weeks[week]
        references = set(re.findall(r"\b[AGLX]\d+\b", curriculum.priorities[week]))
        assert len(references) >= 2
        assert references <= set(row["assignments"]), week


def test_external_methods_are_substitutions_in_their_existing_weeks(curriculum):
    source = (course.ROOT / "experiments" / "courses.md").read_text(encoding="utf-8")
    sources = re.findall(r"^\d+\. \*\*\[([^\]]+)\]", source, re.MULTILINE)
    assert len(sources) == 16
    expected = {
        "W01": "Stanford CS 224C",
        "W04": "University of Washington",
        "W06": "Stanford CS 336",
        "W09": "Toronto CSC2541",
        "W17": "Neuromatch NeuroAI",
        "W20": "Duke COMPSCI 590-03",
        "W24": "Neuromatch Computational Neuroscience",
        "W27": "MIT 18.S096",
        "W33": "Stanford CS 312",
        "W37": "UMass",
        "W43": "Stanford CS 221M",
        "W48": "CMU 11-777",
        "W54": "Stanford CS 324",
        "W55": "University of Amsterdam",
        "W59": "George Mason CS 678",
    }
    assert curriculum.methods.keys() == expected.keys()
    assert {s.split(" · ")[0] for s in sources} == set(expected.values()) | {"MIT 6.S094"}
    for week, name in expected.items():
        method = curriculum.methods[week]
        assert method["course"] == name and method["week"] == week
        assert method["url"].startswith("https://") and method["url"] in source
        assert "?" in method["task"] and method["check"] not in method["task"]
        assert method["keep"].strip()


def _unique_json_object(items: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(items)
    assert len(result) == len(items), f"Duplicate JSON keys: {Counter(key for key, _ in items)}"
    return result


@pytest.mark.parametrize("block", BLOCKS)
def test_blocks_own_five_weeks_and_their_introductions(curriculum: course.Course, block: str):
    start = 5 * BLOCKS.index(block)
    weeks = WEEKS[start : start + 5]
    path = course.ROOT / "blocks" / block / "weeks.json"
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)

    assert data["unit"].strip() and curriculum.units[block] == data["unit"]
    assert tuple(data["weeks"]) == weeks
    for week in weeks:
        assert course.block_for(week) == block
        assert curriculum.weeks[week] == data["weeks"][week]
    for target in data["targets"].values():
        assert start < target["introduced"] <= start + 5
    assert data["readings"].keys() == {
        reading_id for target in data["targets"].values() for reading_id in target["assignment_ids"]
    }


def test_week_briefs_resolve_to_available_host_lessons_and_guides(curriculum: course.Course):
    hosts = {row["number"]: row for row in inventory(course.ROOT.parent)}
    assert tuple(curriculum.units) == BLOCKS
    assert tuple(curriculum.weeks) == WEEKS
    for week, brief in curriculum.weeks.items():
        for field in ("name", "investigation", "output", "check"):
            assert brief[field].strip(), (week, field)

        section, separator, part = brief["host"].partition(":")
        assert section in hosts, (week, section)
        row = hosts[section]
        assert row["available"], (week, row["status"])
        if separator:
            assert 1 <= int(part) <= len(parts(row["page"])), (week, brief["host"])
        guide_root = course.ROOT / "guides"
        guide = (guide_root / brief["guide"]).resolve()
        assert guide.is_relative_to(guide_root) and guide.is_file(), (week, guide)


def test_reading_ids_placements_and_modes(curriculum: course.Course):
    tracks = {
        "A": ("Anthropic", 72),
        "G": ("Goodfire", 57),
        "L": ("Lenses", 26),
        "X": ("Others", 58),
    }
    assert curriculum.readings.keys() == {
        f"{prefix}{number}"
        for prefix, (_, count) in tracks.items()
        for number in range(1, count + 1)
    }
    assert Counter(entry["mode"] for entry in curriculum.readings.values()) == {
        "Read": 125,
        "Replicate": 47,
        "Skim": 41,
    }
    for code, reading in curriculum.readings.items():
        assert reading["track"] == tracks[code[0]][0]
        assert reading["title"].strip() and reading["task"].strip(), code
        url = urlsplit(reading["url"])
        assert url.scheme == "https" and url.netloc, code

    placements = Counter()
    for week, brief in curriculum.weeks.items():
        assignments = brief["assignments"]
        assert brief["focus"] in assignments, week
        assert len(assignments) == len(set(assignments)), week
        assert set(assignments) <= curriculum.readings.keys(), week
        placements.update(assignments)

    assert placements.keys() == curriculum.readings.keys()
    assert placements.total() == 219
    repeated = curriculum.weeks["W59"]["assignments"] + curriculum.weeks["W60"]["assignments"]
    assert len(set(repeated)) == 6
    assert +Counter({key: count - 1 for key, count in placements.items()}) == Counter(repeated)


def test_only_the_three_registered_aliases_share_a_cycle(curriculum: course.Course):
    grouped = defaultdict(set)
    for code, reading in curriculum.readings.items():
        identity = reading["url"].rstrip("/").removesuffix("/index.html")
        grouped[identity].add(code)
    assert {frozenset(codes) for codes in grouped.values() if len(codes) > 1} == {
        frozenset((canonical, alias)) for canonical, alias in ALIASES.items()
    }
    assert {
        target: set(record["assignment_ids"])
        for target, record in curriculum.targets.items()
        if len(record["assignment_ids"]) > 1
    } == {canonical: {canonical, alias} for canonical, alias in ALIASES.items()}
    preserved_urls = {
        "A57": "https://transformer-circuits.pub/2026/workspace/index.html",
        "L6": "https://transformer-circuits.pub/2026/workspace/index.html",
        "A59": "https://alignment.anthropic.com/2025/activation-oracles/",
        "L16": "https://alignment.anthropic.com/2025/activation-oracles/",
        "A60": "https://transformer-circuits.pub/2026/nla/index.html",
        "L23": "https://transformer-circuits.pub/2026/nla/",
    }
    assert {code: curriculum.readings[code]["url"] for code in preserved_urls} == preserved_urls
    for canonical, alias in ALIASES.items():
        assert alias not in curriculum.targets
        assert curriculum.readings[canonical]["task"] != curriculum.readings[alias]["task"]

    covered = Counter(
        code
        for record in curriculum.targets.values()
        if record["kind"] == "source"
        for code in record["assignment_ids"]
    )
    assert covered == dict.fromkeys(curriculum.readings, 1)


def test_target_ids_and_math_anchors(curriculum: course.Course):
    kinds = Counter(target["kind"] for target in curriculum.targets.values())
    assert kinds == {"source": 210, "math": 26, "history": 8}
    for kind, prefix, count, padding in (("math", "M", 26, 2), ("history", "H", 8, 1)):
        assert {code for code, row in curriculum.targets.items() if row["kind"] == kind} == {
            f"{prefix}{index:0{padding}}" for index in range(1, count + 1)
        }
    math = (course.ROOT / "guides" / "math.md").read_text(encoding="utf-8")
    anchors = re.findall(r'^<a id="(m[0-9]{2})"></a>$', math, re.MULTILINE)
    assert Counter(code.upper() for code in anchors) == {
        code: 1 for code, row in curriculum.targets.items() if row["kind"] == "math"
    }
    assert set(re.findall(r"^### (M[0-9]{2})\b", math, re.MULTILINE)) == {
        code for code, row in curriculum.targets.items() if row["kind"] == "math"
    }
    for code, week in {"M25": 8, "M24": 17, "M17": 19, "M15": 35, "M26": 40}.items():
        assert curriculum.targets[code]["introduced"] == week


def test_returns_follow_the_calendar_and_count_each_target_once(curriculum: course.Course):
    late_transfers = dict(enumerate((56, 57, 57, 58, 58, 59, 59, 60, 60, 60), start=49))
    expected = defaultdict(set)
    for code, target in curriculum.targets.items():
        introduced = target["introduced"]
        assert 1 <= introduced <= 58, code
        change = min(introduced + 2, 59)
        transfer = late_transfers.get(introduced, introduced + 8)
        assert (target["r2"], target["r3"]) == (change, transfer), code
        history = target["kind"] == "history"
        source = target["kind"] == "source"
        if history:
            url = urlsplit(target["url"])
            assert url.scheme == "https" and url.netloc, code
        assignment_ids = target["assignment_ids"]
        assert bool(assignment_ids) == source, code
        if source:
            assert code in assignment_ids
            assert set(assignment_ids) <= set(curriculum.weeks[f"W{introduced:02}"]["assignments"])
        for field in ("principle", "changed_case", "transfer"):
            assert target[field].strip(), (code, field)
        for week, stage in zip((introduced, change, transfer), STAGES, strict=True):
            expected[f"W{week:02}", stage, history].add(code)

    counts = Counter()
    for week in WEEKS:
        for stage in STAGES:
            for history in (False, True):
                result = curriculum.returns(week, stage, history=history)
                assert len(result) == len(set(result)), (week, stage, history)
                assert set(result) == expected[week, stage, history], (week, stage, history)
                counts[history] += len(result)
    assert counts == {False: 708, True: 24}


def test_review_time_includes_one_statistics_case_and_excludes_electives(curriculum: course.Course):
    core, history, with_all_electives = [], [], []
    for week in WEEKS:
        for elective in (False, True):
            expected = sum(
                90 if curriculum.targets[code]["kind"] == "math" else seconds
                for stage, seconds in STAGE_SECONDS.items()
                for code in curriculum.returns(week, stage, history=elective)
            )
            result = curriculum.seconds(week, history=elective)
            assert result == expected + (0 if elective else 300), (week, elective)
            (history if elective else core).append(result)
        paper_time = sum(STAGE_SECONDS[stage] for _, stage in curriculum.papers(week))
        with_all_electives.append(core[-1] + history[-1] + paper_time)

    assert sum(core) == 53_370  # 889.5 seconds per active week.
    assert max(core) == 1_110
    assert curriculum.seconds("W28") == 855
    assert sum(history) == 1_080
    assert max(c + h for c, h in zip(core, history, strict=True)) == 1_140
    assert sum(with_all_electives) - sum(core) - sum(history) == 540
    assert max(with_all_electives) == 1_140


def test_optional_papers_are_separate_and_have_three_returns(curriculum: course.Course):
    starts = {"P01": 1, "P02": 8, "P03": 38, "P04": 47}
    observed = {}
    for week in WEEKS:
        for paper, stage in curriculum.papers(week):
            code = paper["id"]
            assert (code, stage) not in observed, (week, code, stage)
            assert code in starts and code not in curriculum.targets
            assert paper["base_week"] == f"W{starts[code]:02}"
            assert urlsplit(paper["url"]).scheme == "https" and paper[stage].strip(), code
            observed[code, stage] = week
    assert observed == {
        (code, stage): f"W{start + offset:02}"
        for code, start in starts.items()
        for stage, offset in zip(STAGES, (0, 2, 8), strict=True)
    }
    assert Counter(paper["id"] for paper in curriculum.optional) == dict.fromkeys(starts, 1)
    for paper_id, review_id in {"P02": "V03", "P03": "V01", "P04": "V02"}.items():
        week = observed[paper_id, "recall"]
        assert review_id in {idea["id"] for idea in curriculum.weeks[week]["ideas"]}


def test_statistics_have_ten_short_changes_and_six_cases_per_family(curriculum: course.Course):
    statistics = [curriculum.weeks[week]["statistics"] for week in WEEKS]
    first = statistics[:10]
    assert len({item["family"] for item in first}) == 10
    assert {
        week for week, item in zip(WEEKS, statistics, strict=True) if item.get("variation")
    } == (set(WEEKS[:10]))
    changes = {item["variation"].strip() for item in first}
    assert len(changes) == 10 and "" not in changes
    feedback = {item["variation_check"].strip() for item in first}
    assert len(feedback) == 10 and "" not in feedback
    assert all("variation_check" not in item for item in statistics[10:])
    for index, week in enumerate(WEEKS):
        if 2 <= index < 12:
            original = first[index - 2]
            assert original["variation"] in curriculum.statistics_retry(week)
            assert curriculum.statistics_retry(week, check=True) == original["variation_check"]
        else:
            assert not curriculum.statistics_retry(week)
            assert not curriculum.statistics_retry(week, check=True)
    for index, initial in enumerate(first):
        examples = statistics[index::10]
        assert all(item["family"] == initial["family"] for item in examples)
        assert len({item["case"].strip() for item in examples}) == 6
        assert all(item["case"].strip() and item["check"].strip() for item in examples)


def test_ideas_preserve_58_distinct_selection_options(curriculum: course.Course):
    groups = {
        "E": ("experiments", 8),
        "I": ("ideas", 20),
        "V": ("reviews", 3),
        "Q": ("research bet", 16),
        "F": ("possible post", 8),
    }
    expected = {
        f"{prefix}{number:02}": kind
        for prefix, (kind, count) in groups.items()
        for number in range(1, count + 1)
    }
    expected.update(dict.fromkeys(("TA", "TB", "TC"), "thesis"))
    ideas = [idea for week in curriculum.weeks.values() for idea in week.get("ideas", [])]
    assert len(ideas) == len(expected) == 58
    assert {idea["id"]: idea["kind"] for idea in ideas} == expected
    for idea in ideas:
        assert idea["title"].strip()
        source_field = "evidence" if idea["kind"] == "possible post" else "location"
        assert idea[source_field].strip(), idea["id"]


@pytest.mark.parametrize("week", ["", "W0", "W00", "W61", "w01", "W01,W02", "../W01"])
def test_unknown_week_cannot_select_a_block_or_return_schedule(
    curriculum: course.Course, week: str
):
    with pytest.raises(ValueError):
        course.block_for(week)
    with pytest.raises(ValueError):
        course.practice(week)
    with pytest.raises(ValueError):
        curriculum.returns(week, "recall")


@pytest.mark.parametrize("duplicate", ["weeks", "readings", "targets"])
def test_loader_rejects_ids_repeated_across_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, duplicate: str
):
    (tmp_path / "optional.json").write_text("[]", encoding="utf-8")
    (tmp_path / "priorities.json").write_text("{}", encoding="utf-8")
    (tmp_path / "review_examples.json").write_text("{}", encoding="utf-8")
    for block in ("B01", "B02"):
        directory = tmp_path / "blocks" / block
        directory.mkdir(parents=True)
        data = {"unit": block, "weeks": {}, "readings": {}, "targets": {}}
        data[duplicate] = {"shared_id": {}}
        (directory / "weeks.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(course, "ROOT", tmp_path)
    with pytest.raises(ValueError, match=rf"B02/weeks\.json repeats {duplicate}:.*shared_id"):
        course.load()


@pytest.mark.parametrize("block", BLOCKS)
def test_practice_module_has_exactly_the_configured_weeks(block: str):
    module = import_module(f"research_track.blocks.{block}.practice")
    assert module.CASES.keys() == {week for week in WEEKS if course.block_for(week) == block}


@pytest.mark.parametrize("week", WEEKS)
def test_practice_comparisons_have_paired_finite_readouts(week: str):
    case = course.practice(week)
    fields = (
        case.prompt,
        case.baseline,
        case.intervention,
        case.explanation,
        case.transfer,
        case.solution,
    )
    assert all(field.strip() for field in fields)
    assert case.baseline != case.intervention

    baseline = case.measure(False)
    intervention = case.measure(True)
    assert baseline and baseline.keys() == intervention.keys()
    assert all(label.strip() for label in baseline)
    assert all(isfinite(value) for result in (baseline, intervention) for value in result.values())
    assert case.measure(False) == baseline and case.measure(True) == intervention
