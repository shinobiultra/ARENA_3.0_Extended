"""Run the notebook downloads as standalone Python, including the small helper functions."""

import ast
import hashlib
import inspect
import re
import zipfile
from io import BytesIO
from typing import Any

import nbformat
import pytest

from research_track.course import BLOCKS, ROOT, STAGES, WEEKS, block_for, load, practice
from research_track.labs import weekly
from research_track.labs.weekly import notebook_pack, workbook


@pytest.fixture(scope="module")
def course():
    return load()


def test_offline_pack_has_only_the_reader_exports_index_and_checksums(course):
    data = notebook_pack(course)
    assert data == notebook_pack(load())
    with zipfile.ZipFile(BytesIO(data)) as archive:
        names = [f"ARENA-{week}.ipynb" for week in WEEKS]
        assert archive.namelist() == [*names, "START-HERE.md", "SHA256SUMS"]
        assert archive.testzip() is None
        index = archive.read("START-HERE.md").decode()
        table = index.split("# Find a comparison by course or question")[1].split(
            "# Check your research skills"
        )[0]
        for title, weeks in [
            ("Stanford CS 336", ["W06"]),
            ("MIT 18.952", ["W22"]),
            ("CMU 36-705", ["W17", "W44"]),
            ("UC Davis EEC 250", ["W31"]),
            ("Stanford CS109", ["W13"]),
        ]:
            [row] = [line for line in table.splitlines() if title in line]
            assert row.count(title) == 1
            assert all(f"[{w}](ARENA-{w}.ipynb)" in row for w in weeks)
        assert "Restart & Run All" in index
        assert "research_track/labs/Five-Experiments_exercises.ipynb" in index
        for week, name in zip(WEEKS, names, strict=True):
            assert f"]({name})" in index
            assert archive.read(name) == workbook(course, week)
        expected = "".join(
            f"{hashlib.sha256(archive.read(name)).hexdigest()}  {name}\n"
            for name in [*names, "START-HERE.md"]
        )
        assert expected == archive.read("SHA256SUMS").decode()


@pytest.mark.parametrize("block", BLOCKS)
def test_weekly_substitution_names_the_first_checked_functions(course, block):
    [book] = (ROOT / "blocks" / block).glob("*_exercises.ipynb")
    path = book.relative_to(ROOT.parent).as_posix()
    seen = []
    week = None
    for cell in nbformat.read(book, as_version=4).cells:
        if cell.cell_type == "markdown" and re.match(r"## W\d\d\b", cell.source):
            week = cell.source.split()[1]
        if not week or cell.cell_type != "code":
            continue
        checks = re.findall(r"^(?:\w+\.)?check\w*\(([\w, ]+)\)", cell.source, re.MULTILINE)
        if not checks:
            continue
        names = [name for args in checks for name in args.split(", ")]
        notebook = nbformat.reads(workbook(course, week), as_version=4)
        section = next(c.source for c in notebook.cells if c.id == "next")
        [line] = [s for s in section.splitlines() if "research_track/blocks/" in s]
        assert week in line and "Optional" in line and "instead of one comparison" in line
        assert re.findall(r"`([^`]+)`", line) == [path, *names]
        seen.append(week)
        week = None
    assert seen == [w for w in WEEKS if block_for(w) == block]


def test_optional_exercise_can_be_absent_or_mid_save(course, tmp_path, monkeypatch):
    root = tmp_path / "research_track"
    folder = root / "blocks/B05"
    folder.mkdir(parents=True)
    monkeypatch.setattr(weekly, "ROOT", root)
    prompt = course.weeks["W22"]["investigation"]
    assert weekly.investigation(course, "W22") == prompt
    local = folder / "Local_exercises.ipynb"
    local.write_bytes(b"{")
    assert weekly.investigation(course, "W22") == prompt
    [book] = (ROOT / "blocks/B05").glob("*_exercises.ipynb")
    local.write_bytes(book.read_bytes())
    assert "`greedy_prune`" in weekly.investigation(course, "W22")
    (folder / "Extra_exercises.ipynb").write_bytes(book.read_bytes())
    assert weekly.investigation(course, "W22") == prompt


def test_offline_reviews_match_every_scheduled_return(course):
    seen = []
    alternatives = {}
    for week in WEEKS:
        notebook = nbformat.reads(workbook(course, week), as_version=4)
        notes = next(cell.source for cell in notebook.cells if cell.id == "review")
        questions = re.sub(r"<details>.*?</details>", "", notes, flags=re.DOTALL)
        expected = []
        for stage in STAGES:
            for history in (True, False):
                for code in course.returns(week, stage, history=history):
                    expected.append(code)
                    seen.append((stage, code))
                    target = course.targets[code]
                    assert f"**{code}** · {course.prompt(code, stage)}" in questions
                    if example := course.review_example(code, stage):
                        assert example["prompt"] in questions
                        assert example["check"] in notes and example["check"] not in questions
                        assert code not in alternatives
                        alternatives[code] = (week, stage)
                    assert target["principle"] in notes
                    assert target["principle"] not in questions
        assert sorted(re.findall(r"^\*\*(\w+\d+)\*\* · ", notes, flags=re.MULTILINE)) == sorted(
            expected
        )
        for p, stage in course.papers(week):
            assert p[stage] in notes
        for idea in course.weeks[week].get("ideas", []):
            assert idea["title"] in notes
            if "evidence" in idea:
                assert idea["evidence"] in notes
        if retry := course.statistics_retry(week):
            assert retry in questions
            answer = course.statistics_retry(week, check=True)
            assert answer not in questions and notes.count(answer) == 1
            assert notes.index(retry) < notes.index(answer)
    assert len(set(seen)) == len(seen) == 732
    assert set(alternatives) == set(course.review_examples)
    assert alternatives == {
        "X23": ("W12", "transfer"),
        "M10": ("W18", "change"),
        "M20": ("W35", "change"),
        "X16": ("W52", "change"),
        "G44": ("W53", "transfer"),
        "A70": ("W58", "transfer"),
    }


@pytest.mark.parametrize("week", WEEKS)
def test_week_offline_roundtrip(course, week):
    payload = workbook(course, week)
    assert payload == workbook(course, week)
    notebook = nbformat.reads(payload, as_version=4)
    nbformat.validate(notebook)
    case = practice(week)
    cells = {c.id: c.source for c in notebook.cells}
    assert case.prompt in cells["question"]
    assert case.solution not in cells["question"]
    assert case.transfer in cells["try"]
    assert "Restart & Run All" in cells["try"]
    assert "research_track/labs/Five-Experiments_exercises.ipynb" in cells["next"]
    assert case.solution in cells["check"]
    stats = course.weeks[week]["statistics"]
    prompt, reveal = cells["check"].split("<details><summary>Check the statistics</summary>")
    assert stats["case"] in prompt and stats["check"] not in prompt
    assert stats["check"] in reveal
    connection = stats["connection"]
    assert connection.strip() and connection not in prompt
    assert connection in reveal.partition("</details>")[0]
    assert course.weeks[week]["investigation"] in cells["next"]
    for ref in course.weeks[week]["assignments"]:
        mode = "Revisit" if week in ("W59", "W60") else course.readings[ref]["mode"]
        focus = " · focus" if ref == course.weeks[week]["focus"] else ""
        assert f"**{mode}{focus}** · {ref} · " in cells["next"]
    assert cells["next"].count(" · focus**") == 1
    if week in course.priorities:
        assert course.priorities[week] in cells["next"]
    if week in course.methods:
        method = course.methods[week]
        prompt, reveal = cells["alternative"].split("<details>")
        assert method["task"] in prompt and method["check"] not in prompt
        assert method["check"] in reveal and method["keep"] in reveal
    else:
        assert "alternative" not in cells
    assert list(cells).index("try") < list(cells).index("check")
    namespace = {}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        assert cell.execution_count is None and not cell.outputs
        for node in ast.walk(ast.parse(cell.source)):
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0
                if node.module == "collections.abc":
                    assert [alias.name for alias in node.names] == ["Sequence"]
                else:
                    assert node.module in {"math", "itertools", "numpy.typing", "collections", "typing"}
            elif isinstance(node, ast.Import):
                assert all(alias.name == "numpy" for alias in node.names)
        exec(cell.source, namespace)  # noqa: S102
    assert namespace["before"] == case.measure(False)
    assert namespace["after"] == case.measure(True)
    assert namespace["differences"] == {
        name: value - namespace["before"][name] for name, value in namespace["after"].items()
    }
    assert len([c for c in course.weeks if c in cells["question"]]) == 1


def test_restart_replays_against_the_original_table(course, capsys):
    notebook = nbformat.reads(workbook(course, "W04"), as_version=4)
    baseline = next(cell.source for cell in notebook.cells if cell.id == "experiment")
    measure = practice("W04").measure
    assert inspect.isfunction(measure)
    # Keep both definitions in the saved document and start with an empty namespace.
    copy = baseline + (
        f"\n_original = {measure.__name__}\n"
        f"def {measure.__name__}(changed):\n"
        "    shift = -5 if changed else 5\n"
        "    return {k: v + shift for k, v in _original(changed).items()}"
    )
    replay = next(i for i, cell in enumerate(notebook.cells) if cell.id == "replay")
    notebook.cells.insert(replay, nbformat.v4.new_code_cell(copy))
    saved = nbformat.writes(notebook)
    for _ in range(2):
        namespace: dict[str, Any] = {}
        for cell in nbformat.reads(saved, as_version=4).cells:
            if cell.cell_type == "code":
                exec(cell.source, namespace)  # noqa: S102
        output = capsys.readouterr().out
        for changed, key, delta in [(False, "before", "+5"), (True, "after", "-5")]:
            assert namespace[key] == measure(changed)
            assert output.count(f"(change {delta})") == len(namespace[key])


def test_replay_displays_added_and_removed_measurements(course, capsys):
    cells = {c.id: c.source for c in nbformat.reads(workbook(course, "W46"), as_version=4).cells}
    namespace: dict[str, Any] = {}
    exec(cells["experiment"], namespace)  # noqa: S102
    exec(cells["run"], namespace)  # noqa: S102
    capsys.readouterr()
    before = namespace["before"].copy()
    first, removed = list(before)[:2]

    def edited(changed):
        baseline = namespace["after"] if changed else namespace["before"]
        return {first: baseline[first] - 1, "New margin": 0.25 if changed else 0.75}

    measure = practice("W46").measure
    assert inspect.isfunction(measure)
    namespace[measure.__name__] = edited
    exec(cells["replay"], namespace)  # noqa: S102
    output = capsys.readouterr().out
    assert "New margin: 0.75 (new)" in output
    assert "New margin: 0.25 (new)" in output
    assert output.count(f"{removed}: omitted") == 2
    assert output.count("(change -1)") == 2
    assert namespace["before"] == before
