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
    "math_cases": ("Math", "guides/math_cases.md"),
    "controls": ("Control", "guides/controls.md"),
    "comparisons": ("Comparison", "guides/comparisons.md"),
    "proofs": ("Proof", "guides/proofs.md"),
}

# A replacement within the assigned reading's investigation, with a runnable study in the checkout.
PAPER_LABS = {
    "W02": ("G29", "Which writing style will preference training amplify?"),
    "W13": ("A12", "Does the bottleneck store features or whole examples?"),
    "W14": ("G7", "Should the same neurons survive every token?"),
    "W15": ("A49", "Which measure of line length transfers across scripts?"),
}


def paper_path(reading: str) -> str:
    """Resolve an assigned reading ID, never a path from the browser."""
    if reading not in {code for code, _ in PAPER_LABS.values()}:
        raise KeyError(reading)
    return f"labs/paper_{reading.lower()}.md"


@cache
def checks() -> dict[str, dict[str, str]]:
    return json.loads((ROOT / "transfer.json").read_text(encoding="utf-8"))


def source_prompt(course: Course, week: str) -> str:
    row = course.weeks[week]
    task = checks()[week]["task"]
    focus = row["focus"]
    named = set(re.findall(r"\b[AGLX][1-9]\d*\b", task))
    refs = [focus, *(key for key in row["assignments"] if key != focus and key in named)]
    # A paper can carry two assignments, even with index.html on only one of its URLs.
    papers: dict[str, list[str]] = {}
    for ref in refs:
        url = course.readings[ref]["url"]
        papers.setdefault(url.removesuffix("/index.html").rstrip("/"), []).append(ref)

    links = []
    for group in papers.values():
        reading = course.readings[group[0]]
        label = "Weekly focus" if focus in group else "For this case"
        links.append(f"- {label} · {' and '.join(group)} · [{reading['title']}]({reading['url']})")
    return (
        "\n".join(links) + f"\n\n{task}\n\n"
        "After solving the teaching example, name the closest measurement in the source you used. "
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
            # Standalone downloads don't carry guides/math.md. Link the edition used here.
            # The reader uses cases() directly to navigate the local guide.
            if guide in {"math_cases", "proofs"}:
                text = text.replace(
                    "](math.md#",
                    "](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/"
                    "1c253f25b1f41ff71aa52f05ee73aca141d09783/research_track/guides/math.md#",
                )
            yield guide, f"{label} · {title}", text


def reading_index(course: Course) -> dict[str, list[str]]:
    placements = {key: [] for key in course.readings}
    for week in WEEKS:
        for key in course.weeks[week]["assignments"]:
            placements[key].append(week)
    return placements
