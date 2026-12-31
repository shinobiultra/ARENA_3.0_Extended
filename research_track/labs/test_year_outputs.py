"""Keep the project visible on the short weekly route, including the notebook download."""

import json

import pytest

from research_track.course import load
from research_track.labs.weekly import workbook


@pytest.mark.parametrize(
    ("week", "step"),
    [
        ("W55", "five-sentence recipe"),
        ("W56", "another way to get the same number"),
        ("W57", "who pays for it"),
        ("W58", "break your tool"),
        ("W59", "a different mix of examples"),
        ("W60", "which examples could still test it"),
    ],
)
def test_weekly_project_step_survives_the_download(week, step):
    course = load()
    output = course.weeks[week]["output"]
    assert step in output.partition("For your project, ")[2]
    book = json.loads(workbook(course, week))
    [next_step] = [cell for cell in book["cells"] if cell["id"] == "next"]
    visible = "".join(next_step["source"]).partition("<details>")[0]
    assert output in visible
