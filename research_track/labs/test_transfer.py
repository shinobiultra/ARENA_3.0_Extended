"""The weekly downloads teach the same exercises with the same reveal boundaries."""

import re
import zipfile
from io import BytesIO

import nbformat

from research_track.course import ROOT, WEEKS, load
from research_track.labs.weekly import notebook_pack
from research_track.transfer import PRACTICUMS, cases, checks, opportunities, reading_index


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
                assert section.count("<details>") == section.count("</details>") == 1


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
    assert [len(cases(k)) for k in PRACTICUMS] == [6, 7, 4]
