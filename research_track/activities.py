"""Find a comparison in the reader or in the weekly notebook index."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from research_track.course import ROOT, Course
from research_track.transfer import PAPER_LABS, PRACTICUMS, cases

MATH_STUDIOS = {
    "eigengap": ("Did the direction move or did the plane move?", ("W18",), ("M11",)),
    "transport": ("Which feature matches survive deletion?", ("W18",), ("M10",)),
    "sketch": ("Can a nearly distance-preserving sketch change the word?", ("W47",), ("M23",)),
    "ridge": ("Ridge and weak signals", ("W13", "W15"), ("M06",)),
    "ring": ("Recovering neighbors on a noisy ring", ("W15",), ("M10", "M11")),
    "edits": ("Constrained edits", ("W23", "W25"), ("M16",)),
    "slopes": ("Do repeated examples teach the right slope?", ("W23",), ("M04", "M16")),
    "causal": ("Paired effects and mediation", ("W05", "W22"), ("M13", "M14")),
    "retention": ("Which answers did the four heads bring back?", ("W21",), ("M13",)),
    "overlap": (
        "Before or after the question: does an instruction stop the same answers?",
        ("W38",),
        ("M13",),
    ),
    "gradient": ("Baselines in policy gradients", ("W33", "W35"), ("M20",)),
    "transient": ("Can a stable loop change its mind twice?", ("W41",), ("M22",)),
    "temporal": ("Predict a later choice from early scores", ("W42",), ("M22",)),
    "prevalence": ("Base rates and monitoring", ("W08", "W44"), ("M25",)),
    "bootstrap": ("Resampling independent scenes", ("W17", "W44"), ("M24",)),
}


@dataclass(frozen=True)
class Activity:
    """One optional exercise, even when it fits more than one week."""

    title: str
    weeks: tuple[str, ...]
    kind: str
    sources: tuple[tuple[str, str], ...]
    guide: str = ""
    focus: str = ""
    readings: tuple[str, ...] = ()
    practice: str = ""

    @property
    def names(self) -> str:
        # Some courses have one link per theorem.
        return ", ".join(dict.fromkeys(name for name, _ in self.sources))

    def credits(self) -> str:
        """Group distinct lecture pages under the course that taught them."""
        links: dict[str, list[str]] = {}
        for name, url in self.sources:
            links.setdefault(name, []).append(url)
        parts = []
        for name, urls in links.items():
            pages = [url.partition("#page=")[2] for url in urls]
            if len(urls) > 1 and all(page.isdigit() for page in pages):
                refs = ", ".join(
                    f"[p. {page}]({url})" for page, url in zip(pages, urls, strict=True)
                )
                parts.append(f"{name} · {refs}")
            else:
                parts.extend(f"[{name}]({url})" for url in urls)
        return " · ".join(parts)

    def matches(self, query: str) -> bool:
        # Search only learner-facing titles and credits. Reveals stay closed.
        words = re.findall(r"[^\W_]+", query.casefold())
        if not words:
            return not query.strip()
        # Permit CS336 and CS 336, without joining unrelated words or two fields.
        fields = (self.title, self.kind, *self.weeks, *self.readings, self.names)
        text = " ".join(fields).casefold()
        aliases = ("".join(re.findall(r"[^\W_]+", name.casefold())) for name, _ in self.sources)
        searchable = " ".join((text, *aliases))
        if self.practice:
            # Studio titles start with a course name, e.g. "Purdue ECE 602 · …".
            name = self.title.partition(" · ")[0].casefold()
            searchable += (
                " " + self.practice.casefold() + " " + "".join(re.findall(r"[^\W_]+", name))
            )
        return all(word in searchable for word in words)


def activities(course: Course) -> list[Activity]:
    """Reuse the actual reader destinations, with credits taken from the linked sections."""
    credits = json.loads((ROOT / "teaching.json").read_text(encoding="utf-8"))

    def sources(key: str) -> tuple[tuple[str, str], ...]:
        return tuple((name, url) for name, url in credits.get(key, ()))

    result = [
        Activity(item["title"], (week,), "Weekly method", ((item["course"], item["url"]),))
        for week, item in course.methods.items()
    ]
    for guide, (label, _) in PRACTICUMS.items():
        for week, (title, _) in cases(guide).items():
            result.append(
                Activity(title, (week,), label, sources(f"{guide}:{week}"), guide, week.lower())
            )
    for slug, (title, weeks, units) in MATH_STUDIOS.items():
        result.append(
            Activity(
                title, weeks, "Math workshop", sources(f"studio:{slug}"), "studio", slug, units
            )
        )
    for week, (ref, title) in PAPER_LABS.items():
        result.append(
            Activity(
                title, (week,), "Paper lab", sources(f"paper:{ref}"), ref.lower(), readings=(ref,)
            )
        )
    return sorted(result, key=lambda row: (row.weeks[0], row.kind, row.title))


def activity_index(course: Course) -> list[str]:
    """A plain text search over the same questions works in an extracted weekly ZIP."""
    lines = [
        "# Find a comparison by course or question",
        "",
        (
            "Choose one activity for your week. Search this list by question, course or teaching "
            "resource. Try the prediction before looking up the borrowed method. Open the weekly "
            "notebook for the short cases. Math workshops and paper labs need the full checkout or "
            "study pack. Each replaces part of the existing investigation."
        ),
        "",
    ]
    for item in activities(course):
        weeks = " or ".join(f"[{w}](ARENA-{w}.ipynb)" for w in item.weeks)
        names = f" · {item.names}" if item.names else ""
        lines.append(f"- {weeks} · {item.kind} · {item.title}{names}")
    return lines
