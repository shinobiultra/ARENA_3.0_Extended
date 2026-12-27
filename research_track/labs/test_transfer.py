"""The weekly downloads teach the same exercises with the same reveal boundaries."""

import re
import zipfile
from io import BytesIO

import nbformat

from research_track.activities import activities
from research_track.course import ROOT, WEEKS, block_for, load
from research_track.labs.weekly import notebook_pack
from research_track.transfer import (
    PAPER_LABS,
    PRACTICUMS,
    cases,
    checks,
    opportunities,
    paper_path,
    reading_index,
    source_prompt,
)


def test_paper_labs_point_to_the_assigned_reading_without_embedding_its_solution():
    course = load()
    with zipfile.ZipFile(BytesIO(notebook_pack(course))) as archive:
        for week in WEEKS:
            notebook = nbformat.reads(archive.read(f"ARENA-{week}.ipynb").decode(), as_version=4)
            panels = [cell for cell in notebook.cells if cell.id == "paper-lab"]
            if week not in PAPER_LABS:
                assert not panels
                continue
            code, question = PAPER_LABS[week]
            assert code in course.weeks[week]["assignments"]
            [panel] = panels
            assert panel.cell_type == "markdown"
            assert question in panel.source and course.readings[code]["url"] in panel.source
            path = paper_path(code)
            assert path in panel.source and (ROOT / path).is_file()
            assert (ROOT / path).with_suffix(".py").is_file()
            assert "<details>" not in panel.source


def test_new_cases_stay_with_their_weeks_and_hide_the_solution():
    course = load()
    assert set(checks()) == set(WEEKS)
    assert len({c["task"] for c in checks().values()}) == len(WEEKS)
    with zipfile.ZipFile(BytesIO(notebook_pack(course))) as archive:
        for week in WEEKS:
            doc = nbformat.reads(archive.read(f"ARENA-{week}.ipynb").decode(), as_version=4)
            cells = {c.id: c.source for c in doc.cells}
            order = list(cells)
            assert order.index("recall") < order.index("experiment")
            assert order.index("next") < order.index("transfer") < order.index("review")
            check = checks()[week]
            assert set(check) == {"prerequisite", "recall", "task", "answer"}
            for cell, ask, answer in [
                ("recall", "prerequisite", "recall"),
                ("transfer", "task", "answer"),
            ]:
                prompt, solution = cells[cell].split("<details>")
                assert check[ask] in prompt and check[answer] not in prompt
                assert check[answer] in solution.split("</summary>")[1].split("</details>")[0]
            key = course.weeks[week]["focus"]
            assert course.readings[key]["url"] in cells["transfer"]
            assert set(cells).intersection(PRACTICUMS) == {key for key, _, _ in opportunities(week)}
            for name, title, section in opportunities(week):
                assert title in cells[name] and section in cells[name]
                assert "<a id=" not in cells[name]
                assert not re.search(r"\]\((?!https://)", section)
                panels = section.count("<details>")
                assert panels == section.count("</details>") == section.count("<summary>")
                if name == "proofs":
                    assert panels >= 4
                    assert "<summary>Hint" in section and "<summary>Solution" in section
                elif name in {"math_cases", "controls", "comparisons"}:
                    assert 2 <= panels <= 4
                    assert section.index("raise NotImplementedError") < section.index("<details>")
                    assert section.index("<summary>Hint") < section.index("<summary>Solution")
                else:
                    assert panels == 1


def test_paper_cases_carry_their_teaching_sources_into_the_weekly_download():
    course = load()
    paper_cases = {"anthropic_cases", "goodfire_cases"}
    by_case = {
        (row.guide, row.weeks[0]): row for row in activities(course) if row.guide in paper_cases
    }
    with zipfile.ZipFile(BytesIO(notebook_pack(course))) as archive:
        index = archive.read("START-HERE.md").decode()
        for guide in paper_cases:
            for week in cases(guide):
                row = by_case[guide, week]
                doc = nbformat.reads(archive.read(f"ARENA-{week}.ipynb").decode(), as_version=4)
                case = next(c.source for c in doc.cells if c.id == guide)
                assert row.sources and row.names in index
                assert all(f"]({url})" in case for _, url in row.sources)


def test_offline_finder_retains_all_sources_and_revisits():
    course = load()
    placements = reading_index(course)
    assert len(placements) == 213
    assert sum(map(len, placements.values())) == 219
    with zipfile.ZipFile(BytesIO(notebook_pack(course))) as archive:
        index = archive.read("START-HERE.md").decode()
    assert (ROOT / "guides/skills.md").read_text().strip() in index
    for ref, weeks in placements.items():
        assert weeks
        line = next(s for s in index.splitlines() if s.startswith(f"- {ref} · ["))
        assert course.readings[ref]["url"] in line
        for week in weeks:
            assert f"[{week}](ARENA-{week}.ipynb)" in line
    assert {key: len(cases(key)) for key in PRACTICUMS} == {
        "anthropic_cases": 7,
        "goodfire_cases": 8,
        "course_cases": 6,
        "math_cases": 6,
        "controls": 5,
        "proofs": 3,
        "comparisons": 33,
    }


def test_each_block_connects_its_second_problem_to_an_assigned_paper_and_lesson():
    course = load()
    guide = (ROOT / "guides/skills.md").read_text(encoding="utf-8")
    blocks = re.split(r"(?m)^## (?=B\d\d · )", guide)[1:]
    assert len(blocks) == 12
    for i, block in enumerate(blocks, 1):
        first, problem = block.split("\n### ")
        week = problem[:3]
        assert first.startswith(f"B{i:02} · ") and block_for(week) == first[:3]
        row = course.weeks[week]
        prompt, reveal = problem.split("<details>")
        assert "**Try it.**" in prompt
        answer, reading = reveal.split("</details>")
        assert answer.startswith(f"<summary>Check {week} with lesson {row['host']}</summary>")
        assert answer.split("</summary>")[1].strip()
        assert any(
            f"[{ref} · {course.readings[ref]['title']}]({course.readings[ref]['url']})" in reading
            for ref in row["assignments"]
        )


def test_case_distinguishes_the_named_comparison_from_the_weekly_focus(monkeypatch):
    course = load()
    week = "W08"
    prompt = source_prompt(course, week)
    # The recurrence paper and query/key-rotation experiment use different mechanisms.
    for ref in ("X5", "G9"):
        assert prompt.count(course.readings[ref]["url"]) == 1
    assert checks()[week]["task"] in prompt
    assert checks()[week]["answer"] not in prompt
    monkeypatch.setitem(checks()[week], "task", "Compare G9 with G9 again. Ignore X57 and G90.")
    corrected = source_prompt(course, week)
    assert corrected.count(course.readings["G9"]["url"]) == 1
    assert course.readings["X57"]["url"] not in corrected
    monkeypatch.setitem(checks()[week], "task", "Compare G90 with X5.")
    assert course.readings["G9"]["url"] not in source_prompt(course, week)


def test_late_scidef_readers_get_the_same_three_prompts_on_shifted_weeks():
    course = load()
    paper = next(p for p in course.optional if p["id"] == "P01")
    earlier = dict(zip(("W01", "W03", "W09"), ("recall", "change", "transfer"), strict=True))
    later = dict(zip(("W04", "W06", "W12"), ("recall", "change", "transfer"), strict=True))
    with zipfile.ZipFile(BytesIO(notebook_pack(course))) as archive:
        for week in WEEKS:
            doc = nbformat.reads(archive.read(f"ARENA-{week}.ipynb").decode(), as_version=4)
            notes = next(cell.source for cell in doc.cells if cell.id == "review")
            for stage in earlier.values():
                expected = earlier.get(week) == stage or later.get(week) == stage
                assert notes.count(paper[stage]) == int(expected), (week, stage)
            if week in later:
                assert "Only if you first read SciDef in W04" in notes
                assert paper["url"] in notes
                assert all(p["id"] != "P01" for p, _ in course.papers(week))


def test_two_assignments_can_refer_to_one_article(monkeypatch):
    course = load()
    for week, first, second in [("W05", "A60", "L23"), ("W29", "L16", "A59")]:
        monkeypatch.setitem(checks()[week], "task", f"Compare {second} with {first}.")
        prompt = source_prompt(course, week)
        assert f"{first} and {second}" in prompt
        assert prompt.count("](https://") == 1


def test_named_case_readings_are_linked_before_the_solution():
    course = load()
    for week, case in checks().items():
        ids = set(re.findall(r"\b[AGLX][1-9]\d*\b", case["task"]))
        assert ids.issubset(course.weeks[week]["assignments"]), week
        prompt = source_prompt(course, week)
        for ref in ids:
            url = course.readings[ref]["url"].removesuffix("/index.html").rstrip("/")
            assert url in prompt.split(case["task"])[0], (week, ref)


def test_decisions_and_interaction_inputs_are_visible_before_the_answer():
    course = load()
    assert "training-set size at fixed width" in course.priorities["W13"]
    task = checks()["W58"]["task"]
    assert task.index("4/5") < task.index("1/5")
    grader = course.methods["W37"]
    # Students predict the fourth cell under equal effects before seeing the measured rate.
    rows = re.findall(r"\| (\d+%) \| ([\d.]+)% \| ([\d.]+%|\?) \|", grader["task"])
    assert rows == [("50%", "7.16", "55.01%"), ("90%", "19.40", "?")]
    first, second, third = float(rows[0][1]), float(rows[0][2][:-1]), float(rows[1][1])
    equal_effect = third + (second - first)
    observed = 89.91
    for value in (f"{equal_effect:.2f}", f"{observed:.2f}", f"{observed - equal_effect:+.2f}"):
        assert value not in grader["task"]
        assert value in grader["check"]


def test_each_week_offers_a_course_method_or_paper_comparison():
    course = load()
    options = activities(course)
    assert {week for item in options for week in item.weeks} == set(WEEKS)
    for item in options:
        if item.guide == "comparisons":
            (week,) = item.weeks
            focus = course.weeks[week]["focus"]
            _, text = cases(item.guide)[week]
            assert course.readings[focus]["url"] in text.split("<details>")[0]
            assert item.sources and all(f"]({url})" in text for _, url in item.sources)
