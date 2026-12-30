"""The study reader stays usable with no local material, including on shared hosts."""

import json
import os
from collections import Counter
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from mastery_hub import research
from research_track import library as lib
from research_track.course import WEEKS, load


def reader(**params):
    app = AppTest.from_file(str(Path(research.__file__).with_name("read.py")), default_timeout=30)
    app.query_params.update(params)
    app.run()
    assert not app.exception
    return app


def text(app):
    assert not app.exception
    return "\n".join(item.value for item in app.markdown)


def test_all_placements_and_revisits(monkeypatch):
    monkeypatch.delenv("ARENA_LOCAL_STUDIO", raising=False)
    course = load()
    cards = lib.library(course)
    groups = Counter(c.group for c in cards.values())
    assert groups["Reading"] == 213
    assert groups["Research idea"] == 58
    assert groups["Course comparison"] >= 17
    for week in WEEKS:
        found = lib.search(cards, week, "Reading", "")
        assert sorted(c.key for c in found) == sorted(course.weeks[week]["assignments"])
    assert sum(len(c.weeks) for c in cards.values() if c.group == "Reading") == 219
    assert lib.search(cards, None, "Reading", "l01")[0].key == "L1"


@pytest.fixture
def local(tmp_path, monkeypatch):
    root = tmp_path / "practice"
    root.mkdir()
    monkeypatch.setattr(lib, "LOCAL", root)
    monkeypatch.setenv("ARENA_LOCAL_STUDIO", "1")
    monkeypatch.setattr(
        st, "get_option", lambda k: "127.0.0.1" if k == "server.address" else original(k)
    )
    pilot = {
        "key": "u01",
        "weeks": ["W03", "W06"],
        "group": "Pilot",
        "title": "A local example",
        "prompt": "Predict the larger sum.",
        "steps": [["Check the sum", "Hidden solution 125"]],
    }
    original_data = {"version": 1, "cards": [pilot]}
    path = root / "library.json"
    path.write_text(json.dumps(original_data))
    return path, pilot


original = st.get_option


@pytest.mark.parametrize("address", [None, "0.0.0.0", "::", "example.org", "127.0.0.1.example.org"])
def test_shared_server_never_loads_private_cards(local, address, monkeypatch):
    monkeypatch.setattr(
        st, "get_option", lambda k: address if k == "server.address" else original(k)
    )
    assert "u01" not in lib.library(load())
    assert not lib.pilot_available("u01")


def test_local_card_requires_opt_in_even_on_loopback(local, monkeypatch):
    monkeypatch.delenv("ARENA_LOCAL_STUDIO")
    assert "u01" not in lib.library(load())


def test_pilot_reveal_is_deliberate(local):
    cards = lib.library(load())
    assert not lib.search(cards, None, None, "Hidden solution 125")
    pilot = reader(week="W03", practice="u01")
    assert "Predict the larger sum" in text(pilot)
    assert "Hidden solution 125" not in text(pilot)
    pilot.toggle[0].set_value(True).run()
    assert "Hidden solution 125" in text(pilot)
    assert "practice=u01" in text(reader(alchemy="u01"))
    assert "unavailable" in reader(week="W02", practice="u01").info[0].value


@pytest.mark.parametrize(
    "params",
    [
        {"week": "W03", "practice": "../.git/config"},
        {"week": "W03", "practice": ["u01", "u01"]},
        {"practice": "u01"},
        {"week": "W03", "practice": "u01", "puzzle": "answered"},
        {"week": "W03", "guide": "start", "practice": "u01"},
        {"week": "W03", "focus": "x", "practice": "u01"},
        {"alchemy": "u01", "practice": "u01"},
    ],
)
def test_bad_bookmarks_do_not_resolve_any_file(local, params):
    page = reader(**params)
    assert page.info
    assert not page.get("download_button")
    assert "Predict the larger sum" not in text(page)


def test_browse_and_follow_link(monkeypatch):
    monkeypatch.delenv("ARENA_LOCAL_STUDIO", raising=False)
    assert "practice=browse" in text(reader(week="W01"))
    page = reader(week="W01", practice="all")
    page.text_input(key="search-None").set_value("LatentLens interactive viewer").run()
    assert "practice=L1" in text(page)
    assert "nearest phrases" in text(reader(week="W01", practice="L1"))


def test_changed_reading_starts_with_a_blank_prediction_and_closed_steps(local):
    path, _ = local
    reading = lib.public_cards(load())["L1"]
    path.unlink()
    page = reader(week="W01", practice="L1")
    page.text_area[0].set_value("My first prediction").run()
    page.toggle[0].set_value(True).run()
    assert reading.steps[0][1] in text(page)
    assert page.text_area[0].value == "My first prediction"

    replacement = {
        "key": reading.key,
        "weeks": reading.weeks,
        "group": reading.group,
        "title": reading.title,
        "prompt": "A different question",
        "steps": [["Show the answer", "The local answer"]],
    }
    path.write_text(json.dumps({"version": 1, "cards": [replacement]}))
    page.run()
    assert "A different question" in text(page)
    assert "The local answer" not in text(page)
    assert not page.toggle[0].value and not page.text_area[0].value
    page.toggle[0].set_value(True).run()
    assert "The local answer" in text(page)
    path.unlink()
    page.run()
    assert reading.steps[0][1] not in text(page)


@pytest.mark.parametrize(
    'bad',
    [
        {'weeks': ['W67']},
        {'related': ['unknown']},
        {'steps': ['ab']},
        {'title': '\udfff'},
        {'steps': [['Check', 'Worked example \ud800']]},
        {'notebook': 'Studio/../x.ipynb'},
        {'key': 'bad/key'},
        {'key': 'method-W33'},
    ],
)
def test_bad_install_keeps_public_route(local, bad):
    path, pilot = local
    path.write_text(json.dumps({"version": 1, "cards": [{**pilot, **bad}]}))
    with pytest.raises(ValueError):
        lib.library(load())
    assert not lib.pilot_available('u01')
    page = reader(week="W01", practice="L1")
    assert page.warning
    assert "nearest phrases" in text(page)


@pytest.mark.parametrize("damage", ["missing", "linked", "duplicate", "corrupt"])
def test_invalid_install_does_not_keep_cached_pilots(local, damage):
    path, pilot = local
    assert lib.pilot_available("u01")
    if damage == "missing":
        path.unlink()
    elif damage == "linked":
        target = path.rename(path.with_suffix(".original"))
        path.symlink_to(target)
    else:
        original = path.stat()
        replacement = path.with_suffix(".tmp")
        if damage == "duplicate":
            replacement.write_text(json.dumps({"version": 1, "cards": [pilot, pilot]}))
        else:
            replacement.write_bytes(b"!" * original.st_size)
        os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
        replacement.replace(path)
    assert not lib.pilot_available("u01")
    page = reader(week="W01", practice="L1")
    assert page.warning
    assert "nearest phrases" in text(page)


def test_local_files_cannot_be_substituted(local):
    path, _ = local
    pilot = lib.library(load())["u01"]
    files = path.parent / "pilots"
    files.mkdir()
    script = files / "u01.py"
    script.symlink_to(path)
    assert lib.asset(pilot) is None
    script.unlink()
    script.write_text("raise AssertionError()")
    assert lib.asset(pilot) == script
    assert reader(week="W03", practice="u01").get("download_button")
