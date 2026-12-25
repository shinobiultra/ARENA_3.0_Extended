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

    def papers(self, week: str) -> list[tuple[dict, Stage]]:
        return [
            (paper, stage)
            for paper in self.optional
            for index, stage in enumerate(STAGES, start=1)
            if week == paper[f"return_{index}"]
        ]


def load() -> Course:
    course = Course(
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
