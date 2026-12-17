"""Lessons that load a pinned Hub model must download it on a fresh machine: no `local_files_only=True` in their sources.

A cache-only load raises `OSError` (or `LocalEntryNotFoundError`) the first time a learner runs the lesson, because nothing
downloads the files first. The pinned `revision=` stays, so the download is reproducible.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    "infrastructure/chapters/chapter5_modern_architectures/master_5_4.py",
    "infrastructure/chapters/chapter11_representation_geometry/master_11_4.py",
    "infrastructure/chapters/chapter11_representation_geometry/master_11_5.py",
    "chapter11_representation_geometry/exercises/part5_contrast_consistent_search/ccs_native.py",
]


@pytest.mark.parametrize("source", SOURCES)
def test_no_cache_only_model_loads(source):
    lines = (ROOT / source).read_text(encoding="utf-8").splitlines()
    offending = [n for n, line in enumerate(lines, 1) if "local_files_only=True" in line]
    assert not offending, f"{source} loads models from the cache only at lines {offending}; let them download"
