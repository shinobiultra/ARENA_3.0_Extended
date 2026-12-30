"""Weekly practice in the reader. A URL can select a card, never a file."""

from __future__ import annotations

import json
import os
import re
import stat
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from research_track.course import ROOT, WEEKS, Course

LOCAL = ROOT.parent / ".arena-studio"
PILOTS = {
    "u01": ("W03", "W06"),
    "u02": ("W06", "W13"),
    "u03": ("W11", "W13"),
    "u04": ("W08", "W41"),
    "u05": ("W08", "W13", "W41"),
    "u06": ("W13", "W49"),
    "u07": ("W33", "W34", "W37"),
}


def _display_text(value: object) -> bool:
    # JSON escapes can decode to lone surrogates that Streamlit cannot render.
    return (
        isinstance(value, str) and bool(value.strip()) and not re.search(r"[\ud800-\udfff]", value)
    )


@dataclass(frozen=True)
class Card:
    key: str
    weeks: tuple[str, ...]
    group: str
    title: str
    prompt: str
    steps: tuple[tuple[str, str], ...] = ()
    related: tuple[str, ...] = ()
    notebook: str = ""

    def __post_init__(self):
        if not re.fullmatch(r"[a-zA-Z0-9._-]{1,100}", self.key) or self.key in {"browse", "all"}:
            raise ValueError("Invalid practice key")
        if not self.weeks or not set(self.weeks) <= set(WEEKS):
            raise ValueError("Unknown practice week")
        if not all(_display_text(s) for s in (self.group, self.title, self.prompt)):
            raise ValueError("Practice needs a topic, title and prompt")
        if any(len(step) != 2 or not all(_display_text(s) for s in step) for step in self.steps):
            raise ValueError("A worked step needs a label and text")
        if self.notebook and not re.fullmatch(
            r"Studio/(?:[A-Za-z0-9_-]+/)+[A-Za-z0-9_-]+\.ipynb", self.notebook
        ):
            raise ValueError("Expected a Studio notebook")


def assignments(course: Course) -> dict[str, tuple[str, ...]]:
    result: dict[str, list[str]] = {}
    for week, row in course.weeks.items():
        for code in row["assignments"]:
            result.setdefault(code, []).append(week)
    return {code: tuple(weeks) for code, weeks in result.items()}


def public_cards(course: Course) -> dict[str, Card]:
    cards = {}
    from research_track.math_comparisons import cards as math_cards

    for extra in math_cards():
        cards[extra.key] = extra
    for code, weeks in assignments(course).items():
        paper = course.readings[code]
        cards[code] = Card(
            code,
            weeks,
            "Reading",
            paper["title"],
            paper["task"],
            (
                (
                    "Find the evidence",
                    f"[Open the source]({paper['url']}). Write down the figure, page or example that changed your prediction.",
                ),
            ),
        )
    for week, row in course.methods.items():
        key = "method-" + week
        cards[key] = Card(
            key,
            (week,),
            "Course comparison",
            row["title"],
            row["task"],
            (
                ("Check the comparison", row["check"]),
                ("What to keep", row["keep"] + f"\n\n[{row['course']}]({row['url']})"),
            ),
        )
    for week, data in course.weeks.items():
        for idea in data.get("ideas", []):
            key = "idea-" + idea["id"]
            if "evidence" in idea:
                prompt = "Write a two-sentence claim. Which sentence could a small pilot overturn?"
                step = ("What would you need to show?", idea["evidence"])
            else:
                prompt = "Sketch two possible results. Name a control that separates your explanation from its strongest rival."
                step = (
                    "Find the starting point",
                    idea["location"]
                    + " in the linked guide. Compare its proposed control with yours.",
                )
            cards[key] = Card(key, (week,), "Research idea", idea["title"], prompt, (step,))
    return cards


@lru_cache(maxsize=2)
def _load(path: Path, signature: tuple[int, ...]) -> tuple[Card, ...]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["version"] != 1:
        raise ValueError("Unknown practice library format")
    result = []
    for row in data["cards"]:
        if (
            not isinstance(row["weeks"], list)
            or not isinstance(row.get("related", []), list)
            or any(not isinstance(pair, list) for pair in row.get("steps", []))
        ):
            raise ValueError("Invalid practice record")
        result.append(
            Card(
                key=row["key"],
                weeks=tuple(row["weeks"]),
                title=row["title"],
                prompt=row["prompt"],
                group=row["group"],
                steps=tuple(tuple(pair) for pair in row.get("steps", [])),
                related=tuple(row.get("related", [])),
                notebook=row.get("notebook", ""),
            )
        )
    return tuple(result)


def local_enabled() -> bool:
    if os.environ.get("ARENA_LOCAL_STUDIO") != "1":
        return False
    from streamlit import get_option

    return get_option("server.address") in ("127.0.0.1", "::1")


def library(course: Course) -> dict[str, Card]:
    cards = public_cards(course)
    if not local_enabled():
        return cards
    path = LOCAL / "library.json"
    info = path.stat(follow_symlinks=False)
    if LOCAL.is_symlink() or not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a local practice library")
    # A replacement pack can preserve the previous manifest's timestamp.
    extra = _load(path, (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    if len({c.key for c in extra}) != len(extra):
        raise ValueError("Duplicate practice key")
    for card in extra:
        if card.key in cards and (
            cards[card.key].group != "Reading"
            or (card.group, card.weeks, card.title)
            != ("Reading", cards[card.key].weeks, cards[card.key].title)
        ):
            raise ValueError("Practice content does not match the weekly syllabus")
        if card.notebook:
            notebook = LOCAL / "ARENA-V" / card.notebook
            if not notebook.is_file() or notebook.resolve() != notebook:
                raise ValueError("Missing or linked notebook")
        if card.key in PILOTS and card.weeks != PILOTS[card.key]:
            raise ValueError("Pilot is linked to the wrong unit")
        cards[card.key] = card
    if any(key not in cards for card in cards.values() for key in card.related):
        raise ValueError("Missing linked practice")
    return cards


def pilot_available(unit: str) -> bool:
    if unit not in PILOTS or not local_enabled():
        return False
    try:
        from research_track.course import load

        return unit in library(load())
    except OSError, ValueError, TypeError, KeyError:
        return False


def pilot_starter(card: Card) -> Path | None:
    """Only fall back to a legacy script if the starter is absent and unadvertised."""
    if card.key not in PILOTS or not local_enabled():
        return None
    path = LOCAL / "pilots" / f"{card.key}_exercise.py"
    try:
        info = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        # A partial install must not make a worked solution the first download.
        advertised = path.name in card.prompt or path.name in card.title
        if advertised or any(path.name in text for step in card.steps for text in step):
            raise
        return None
    if not stat.S_ISREG(info.st_mode) or path.resolve() != path:
        raise ValueError("Missing or linked pilot starter")
    return path


def asset(card: Card) -> Path | None:
    """Only serve known pilot scripts and math pages from a trusted local install."""
    if not local_enabled():
        return None
    if card.key in PILOTS:
        path = LOCAL / "pilots" / (card.key + ".py")
    elif re.fullmatch(r"math-[a-z]+", card.key):
        path = LOCAL / "math" / (card.key[5:] + ".html")
    else:
        return None
    if path.resolve() != path or not path.is_file():
        return None
    return path


def search(cards: dict[str, Card], week: str | None, group: str | None, words: str) -> list[Card]:
    """Search prompts only. A hint or answer must never be a search oracle."""
    words = words.strip()
    if match := re.fullmatch(r"([aglx])0*(\d+)", words, re.IGNORECASE):
        code = match[1].upper() + match[2]
        if code in cards:
            card = cards[code]
            return (
                [card]
                if (not week or week in card.weeks) and (not group or group == card.group)
                else []
            )
    terms = words.casefold().split()
    return [
        card
        for card in cards.values()
        if (not week or week in card.weeks)
        and (not group or group == card.group)
        and all(term in f"{card.key} {card.title} {card.prompt}".casefold() for term in terms)
    ]
