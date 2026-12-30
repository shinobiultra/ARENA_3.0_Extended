"""Shared by the tests of all blocks."""

import re
import sys
from pathlib import Path

import pytest

BLOCKS = Path(__file__).parent
closed = False


def _watch(event: str, arguments: tuple) -> None:
    if closed and event == "open" and re.search(r"instructions/pages/.*\.md", str(arguments[0])):
        raise AssertionError(f"{arguments[0]} may change. Read `saved_pages` instead.")


sys.addaudithook(_watch)  # it also sees files that a library opens


@pytest.fixture
def closed_pages(monkeypatch):
    """Nobody can open a course page during this test."""
    monkeypatch.setitem(globals(), "closed", True)


@pytest.fixture
def live_readers():
    """The files of a block whose code names the folder of the course pages."""

    def find(block: str) -> list[str]:
        files = sorted((BLOCKS / block).glob("*.py"))
        return [
            file.name
            for file in files
            if not file.name.startswith(("test_", "build_notebooks"))
            and re.search(r"[\"/]instructions[\"/]", file.read_text(encoding="utf-8"))
        ]

    return find
