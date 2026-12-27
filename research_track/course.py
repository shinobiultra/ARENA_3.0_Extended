"""Join the twelve independently owned blocks in memory, without a learner database."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Literal

from .practice import Case

ROOT = Path(__file__).resolve().parent
WEEKS = tuple(f"W{n:02}" for n in range(1, 61))
BLOCKS = tuple(f"B{n:02}" for n in range(1, 13))
Stage = Literal["recall", "change", "transfer"]
STAGES: tuple[Stage, ...] = ("recall", "change", "transfer")
SECONDS = dict(zip(STAGES, (30, 45, 60), strict=True))
REVIEW_LABELS: dict[Stage, str] = {
    "change": "While reading · change one assumption",
    "transfer": "Before the lab · try a new setting",
    "recall": "On a later day · recall the main idea",
}
SCIDEF_LATE: dict[str, Stage] = {"W04": "recall", "W06": "change", "W12": "transfer"}


def block_for(week: str) -> str:
    """Only configured week IDs can select a Python module."""
    return BLOCKS[WEEKS.index(week) // 5]


def practice(week: str) -> Case:
    block = block_for(week)
    return import_module(f"research_track.blocks.{block}.practice").CASES[week]


@dataclass
class Course:
    units: dict[str, str] = field(default_factory=dict)
    weeks: dict[str, dict] = field(default_factory=dict)
    readings: dict[str, dict] = field(default_factory=dict)
    targets: dict[str, dict] = field(default_factory=dict)
    optional: list[dict] = field(default_factory=list)
    priorities: dict[str, str] = field(default_factory=dict)
    methods: dict[str, dict[str, str]] = field(default_factory=dict)
    review_examples: dict[str, dict[str, str]] = field(default_factory=dict)

    def returns(self, week: str, stage: Stage, *, history: bool = False) -> list[str]:
        n = WEEKS.index(week) + 1
        key = {"recall": "introduced", "change": "r2", "transfer": "r3"}[stage]
        return [
            code
            for code, item in self.targets.items()
            if item[key] == n and (item["kind"] == "history") == history
        ]

    def seconds(self, week: str, *, history: bool = False) -> int:
        """The five-minute decision includes the short statistics returns."""
        return (0 if history else 300) + sum(
            90 if self.targets[code]["kind"] == "math" else SECONDS[stage]
            for stage in STAGES
            for code in self.returns(week, stage, history=history)
        )

    def prompt(self, code: str, stage: Stage) -> str:
        target = self.targets[code]
        if stage == "recall":
            title = self.readings.get(code, target)["title"]
            return f"{title} — what principle and control would you keep?"
        return target["changed_case" if stage == "change" else "transfer"]

    def assignment_label(self, week: str, code: str) -> str:
        mode = "Revisit" if week in ("W59", "W60") else self.readings[code]["mode"]
        return f"{mode} · focus" if code == self.weeks[week]["focus"] else mode

    def review_example(self, code: str, stage: Stage) -> dict[str, str] | None:
        """One substitute for the same return, never an additional assignment."""
        example = self.review_examples.get(code)
        return example if example and example["stage"] == stage else None

    def statistics_retry(self, week: str, *, check: bool = False) -> str:
        """Return the changed example from two weeks ago or its separate worked check."""
        index = WEEKS.index(week)
        if 2 <= index < 12:
            old = WEEKS[index - 2]
            stats = self.weeks[old]["statistics"]
            if check:
                return stats["variation_check"]
            return f"**Change the {old} example.** " + stats["variation"]
        return ""

    def papers(self, week: str) -> list[tuple[dict, Stage]]:
        return [
            (paper, stage)
            for paper in self.optional
            for index, stage in enumerate(STAGES, start=1)
            if week == paper[f"return_{index}"]
        ]

    def paper_prompts(self, week: str) -> list[tuple[str, str]]:
        """Show the alternative SciDef start without counting a second set of returns."""
        due = self.papers(week)
        if week in SCIDEF_LATE:
            due.extend((p, SCIDEF_LATE[week]) for p in self.optional if p["id"] == "P01")
        prompts = []
        for paper, stage in due:
            prefix = ""
            if paper["id"] == "P01":
                if week in SCIDEF_LATE:
                    prefix = "Only if you first read SciDef in W04 · "
                else:
                    prefix = "If you first read SciDef in W01 · "
            text = (
                f"**{prefix}{stage.title()} · [{paper['title']}]({paper['url']})**  \n"
                f"{paper[stage]}"
            )
            if paper["id"] == "P01" and stage == "recall":
                text += (
                    "\n\nRecall on a later day this week. Choose one schedule. "
                    "A W01 start continues in W03 and W09. A W04 start continues in W06 and W12."
                )
            prompts.append((paper["id"], text))
        return prompts


def load() -> Course:
    course = Course(
        review_examples=json.loads((ROOT / "review_examples.json").read_text(encoding="utf-8")),
        optional=json.loads((ROOT / "optional.json").read_text(encoding="utf-8")),
        priorities=json.loads((ROOT / "priorities.json").read_text(encoding="utf-8")),
    )
    for block in BLOCKS:
        path = ROOT / "blocks" / block / "weeks.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        course.units[block] = data["unit"]
        for key in ("weeks", "readings", "targets"):
            items = getattr(course, key)
            if duplicate := items.keys() & data[key].keys():
                raise ValueError(f"{path} repeats {key}: {sorted(duplicate)}")
            items.update(data[key])
    for name in ("measurement", "models", "review"):
        path = ROOT / "methods" / f"{name}.json"
        for item in json.loads(path.read_text(encoding="utf-8")):
            week = item["week"]
            if week not in course.weeks or week in course.methods:
                raise ValueError(f"{path} has an unknown or duplicate method week: {week}")
            course.methods[week] = item
    return course
