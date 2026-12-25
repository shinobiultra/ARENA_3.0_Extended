"""Share the same prompts, worked cases and reading index in Jupyter and the reader."""

from __future__ import annotations

import json
import re
from functools import cache

from research_track.course import ROOT, WEEKS, Course

PRACTICUMS = {
    "anthropic_cases": ("Anthropic", "guides/anthropic_practicum.md"),
    "goodfire_cases": ("Goodfire", "guides/goodfire_practicum.md"),
    "course_cases": ("Course method", "guides/course_cases.md"),
}


@cache
def checks() -> dict[str, dict[str, str]]:
    return json.loads((ROOT / "transfer.json").read_text(encoding="utf-8"))


def source_prompt(course: Course, week: str) -> str:
    ref = course.weeks[week]["focus"]
    paper = course.readings[ref]
    return (
        f"**{ref} · [{paper['title']}]({paper['url']})**\n\n"
        f"{checks()[week]['task']}\n\n"
        "After solving the teaching example, name the closest measurement in the source. "
        "Which assumption would you have to check before applying your answer there?"
    )


@cache
def cases(guide: str) -> dict[str, tuple[str, str]]:
    """Read trusted chapters once. Page queries never supply a path or a regex."""
    _, relative = PRACTICUMS[guide]
    text = (ROOT / relative).read_text(encoding="utf-8")
    headings = list(re.finditer(r"^## (W\d\d) · (.+)$", text, re.MULTILINE))
    result = {}
    for i, match in enumerate(headings):
        week, title = match.groups()
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        section = text[match.end() : end].strip()
        anchor = f'<a id="{week.lower()}"></a>'
        if week in result or week not in WEEKS or not section.startswith(anchor):
            raise ValueError(f"Check the {week} heading and anchor in {relative}")
        result[week] = (title, section.removeprefix(anchor).strip())
    return result


def opportunities(week: str):
    for guide, (label, _) in PRACTICUMS.items():
        if section := cases(guide).get(week):
            title, text = section
            yield guide, f"{label} · {title}", text


def reading_index(course: Course) -> dict[str, list[str]]:
    placements = {key: [] for key in course.readings}
    for week in WEEKS:
        for key in course.weeks[week]["assignments"]:
            placements[key].append(week)
    return placements
