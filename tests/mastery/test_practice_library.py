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


@pytest.fixture
def downloads(monkeypatch):
    sent = []
    download = st.download_button

    def capture(label, data, *, file_name, **kwargs):
        sent.append((file_name, data))
        return download(label, data, file_name=file_name, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    return sent


@pytest.mark.parametrize("unit", [f"u{i:02}" for i in range(1, 8)])
def test_pilot_starter_precedes_prediction_and_worked_file_needs_its_own_reveal(
    local, unit, downloads, monkeypatch
):
    manifest, pilot = local
    weeks = lib.PILOTS[unit]
    manifest.write_text(
        json.dumps({"version": 1, "cards": [{**pilot, "key": unit, "weeks": weeks}]})
    )
    folder = manifest.parent / "pilots"
    folder.mkdir()
    starter = folder / f"{unit}_exercise.py"
    worked = folder / f"{unit}.py"
    starter.write_bytes(b"# Your turn\n")
    worked.write_bytes(b"# Worked result 125\n")

    reads = []
    read = Path.read_bytes

    def observe(path):
        if path.parent == folder:
            reads.append(path)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", observe)
    page = reader(week=weeks[0], practice=unit, reveal="1", worked="1")
    widgets = [element.type for element in page.main]
    assert widgets.index("download_button") < widgets.index("text_area")
    assert "starter" in page.get("download_button")[0].label.lower()
    assert downloads == [(starter.name, b"# Your turn\n")]
    assert reads == [starter]
    page.text_area[0].set_value("My prediction").run()
    page.toggle[0].set_value(True).run()
    assert "Hidden solution 125" in text(page)
    assert worked not in reads
    assert all(name == starter.name for name, _ in downloads)

    downloads.clear()
    page.toggle[1].set_value(True).run()
    assert not page.exception and page.text_area[0].value == "My prediction"
    assert "worked" in page.get("download_button")[1].label.lower()
    assert downloads == [(starter.name, b"# Your turn\n"), (worked.name, b"# Worked result 125\n")]
    downloads.clear()
    page.toggle[1].set_value(False).run()
    assert not page.exception and downloads == [(starter.name, b"# Your turn\n")]


def test_pilot_legacy_and_starter_only_packs(local, downloads):
    manifest, _ = local
    folder = manifest.parent / "pilots"
    folder.mkdir()
    worked = folder / "u01.py"
    worked.write_bytes(b"legacy")
    page = reader(week="W03", practice="u01")
    assert downloads == [("u01.py", b"legacy")]
    assert len(page.toggle) == 1
    downloads.clear()
    worked.unlink()
    (folder / "u01_exercise.py").write_bytes(b"starter")
    page = reader(week="W03", practice="u01")
    assert downloads == [("u01_exercise.py", b"starter")]
    assert len(page.toggle) == 1


@pytest.mark.parametrize(
    "mention",
    [
        {"prompt": "Start with `u01_exercise.py`. Predict the larger sum."},
        {"steps": [["Check the sum", "Compare with pilots/u01_exercise.py."]]},
    ],
)
def test_missing_advertised_starter_keeps_worked_download_hidden(local, downloads, mention):
    manifest, pilot = local
    manifest.write_text(json.dumps({"version": 1, "cards": [{**pilot, **mention}]}))
    folder = manifest.parent / "pilots"
    folder.mkdir()
    (folder / "u01.py").write_bytes(b"worked")
    page = reader(week="W03", practice="u01")
    assert not downloads and "starter" in page.warning[0].value.lower()
    page.toggle[1].set_value(True).run()
    assert not page.exception and downloads == [("u01.py", b"worked")]


def test_math_page_still_downloads_the_same_bundle_before_prediction(local, downloads):
    from mastery_hub.practice_download import bundle

    manifest, pilot = local
    card = {**pilot, "key": "math-demo", "group": "Math"}
    manifest.write_text(json.dumps({"version": 1, "cards": [card]}))
    html = manifest.parent / "math" / "demo.html"
    html.parent.mkdir()
    html.write_text("<p>Try this example.</p>")
    html.with_suffix(".py").write_bytes(b"# Try this example")
    page = reader(week="W03", practice="math-demo")
    assert downloads == [("demo.zip", bundle(html))]
    assert page.get("download_button")[0].label == "Save demo.zip for offline practice"
    assert len(page.toggle) == 1


@pytest.mark.parametrize("link", ["starter", "dangling", "worked", "folder"])
def test_linked_pilot_assets_never_expose_worked_file_or_link_target(local, downloads, link):
    manifest, _ = local
    folder = manifest.parent / "pilots"
    folder.mkdir()
    starter, worked = folder / "u01_exercise.py", folder / "u01.py"
    if link in {"starter", "dangling"}:
        starter.symlink_to(worked if link == "starter" else folder / "missing")
        worked.write_bytes(b"worked")
    else:
        starter.write_bytes(b"starter")
        if link == "folder":
            worked.write_bytes(b"worked")
            real = folder.rename(folder.with_name("elsewhere"))
            folder.symlink_to(real, target_is_directory=True)
        else:
            worked.symlink_to(manifest)
    page = reader(week="W03", practice="u01")
    assert downloads == ([("u01_exercise.py", b"starter")] if link == "worked" else [])
    assert "Hidden solution 125" not in text(page)


@pytest.mark.parametrize("address,opt_in", [("0.0.0.0", "1"), ("127.0.0.1", "0")])
def test_url_cannot_enable_pilot_downloads(local, downloads, monkeypatch, address, opt_in):
    manifest, _ = local
    card = lib.library(load())["u01"]
    folder = manifest.parent / "pilots"
    folder.mkdir()
    for name in ("u01.py", "u01_exercise.py"):
        (folder / name).write_bytes(b"private")
    monkeypatch.setenv("ARENA_LOCAL_STUDIO", opt_in)
    monkeypatch.setattr(
        st, "get_option", lambda k: address if k == "server.address" else original(k)
    )
    assert lib.pilot_starter(card) is None and lib.asset(card) is None
    page = reader(week="W03", practice="u01", ARENA_LOCAL_STUDIO="1", reveal="1")
    assert page.info and not downloads


def test_starter_lookup_only_accepts_the_seven_pilot_keys(local):
    manifest, _ = local
    folder = manifest.parent / "pilots"
    folder.mkdir()
    for key in ("u00", "u08", "u01_exercise", "math-demo", "L1"):
        (folder / f"{key}_exercise.py").write_bytes(b"not a starter")
        card = lib.Card(key, ("W03",), "Pilot", "An example", "A question")
        assert lib.pilot_starter(card) is None
