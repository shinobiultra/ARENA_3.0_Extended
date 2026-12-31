"""The published practice library works on shared hosts without local materials."""

import json
import os
from collections import Counter
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from mastery_hub import practice, research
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
    assert len(cards) >= 1218
    assert groups["Alchemy pilot"] == len(lib.PILOTS)
    assert groups["Reading"] == 213
    assert groups["Research idea"] == 58
    assert groups["Course comparison"] >= 17
    for week in WEEKS:
        found = lib.search(cards, week, "Reading", "")
        assert sorted(c.key for c in found) == sorted(course.weeks[week]["assignments"])
    assert sum(len(c.weeks) for c in cards.values() if c.group == "Reading") == 219
    assert lib.search(cards, None, "Reading", "l01")[0].key == "L1"
    assert cards["L1"].prompt != course.readings["L1"]["task"]
    assert sum(bool(card.notebook) for card in cards.values()) >= 114
    for card in cards.values():
        assert not card.local and ".arena-studio/" not in str(card)
        if card.notebook:
            path = lib.PUBLIC / "ARENA-V" / card.notebook
            assert path.is_file() and path.resolve() == path
            assert "solution" not in card.notebook.lower()
            with pytest.raises(ValueError):
                lib.check_download(path)
        for key in card.related:
            related = cards[key]
            for week in card.weeks:
                target = week if week in related.weeks else related.weeks[0]
                url = f'?week={target}&amp;practice={key}" target="_self"'
                assert url in practice.entry(related, week)


def test_each_notebook_has_a_transfer_question_and_a_way_back_from_the_reading():
    cards = lib.public_cards(load())
    prompts = set()
    for lab in cards.values():
        if not lab.notebook:
            continue
        readings = [cards[key] for key in lab.related if cards[key].group == "Reading"]
        assert readings, lab.key
        for reading in readings:
            assert reading.related.count(lab.key) == 1
            prompt = dict(lab.steps)[f"Take your result to {reading.key}"]
            assert prompt not in prompts
            prompts.add(prompt)


@pytest.mark.parametrize("key, reading", [("lab-Binding-01-Binding", "G13"), ("method-vote", "A3")])
def test_after_the_lab_the_reader_can_compare_and_return(key, reading, monkeypatch):
    monkeypatch.delenv("ARENA_LOCAL_STUDIO", raising=False)
    cards = lib.public_cards(load())
    lab, paper = cards[key], cards[reading]
    week = lab.weeks[0]
    page = reader(week=week, practice=lab.key)
    heading = f"Take your result to {reading}"
    prompt = dict(lab.steps)[heading]
    assert prompt not in text(page)
    next(toggle for toggle in page.toggle if toggle.label == heading).set_value(True).run()
    assert prompt in text(page)
    assert practice.entry(paper, week) in text(page)
    target = week if week in paper.weeks else paper.weeks[0]
    paper_page = reader(week=target, practice=reading)
    assert practice.entry(lab, target) in text(paper_page)
    assert not any(toggle.value for toggle in paper_page.toggle)


@pytest.mark.parametrize("key", ["lab-Vision-01-Ink", "method-D15"])
def test_published_lab_offers_a_preview_and_a_checkout_path_only(monkeypatch, key):
    monkeypatch.delenv("ARENA_LOCAL_STUDIO", raising=False)
    card = lib.library(load())[key]
    page = reader(week=card.weeks[0], practice=key)
    path = "studio/ARENA-V/" + card.notebook
    assert path in [snippet.value for snippet in page.code]
    assert f"/blob/integration/extension/{path})" in text(page)
    assert not page.get("download_button")
    assert not any(step.value for step in page.toggle)
    assert ".arena-studio" not in text(page)


@pytest.mark.parametrize(("name", "code", "count"), [("Anthropic", "A", 72), ("Goodfire", "G", 57)])
def test_reading_track_search_preserves_essays_and_week_filters(monkeypatch, name, code, count):
    monkeypatch.delenv("ARENA_LOCAL_STUDIO", raising=False)
    course = load()
    cards = lib.library(course)
    query = " " + name.swapcase() + " "
    expected = {key for key, row in course.readings.items() if row["track"] == name}
    assert len(expected) == count
    assert {c.key for c in lib.search(cards, None, "Reading", query)} == expected
    for week in WEEKS:
        assigned = expected.intersection(course.weeks[week]["assignments"])
        assert {c.key for c in lib.search(cards, week, "Reading", query)} == assigned
    assert f"essay-{code}01" in {c.key for c in lib.search(cards, None, None, query)}
    assert {c.group for c in lib.search(cards, None, "Thematic essay", query)} == {"Thematic essay"}
    assert [c.key for c in lib.search(cards, None, None, f"{code}01")] == [f"{code}1"]
    assert not lib.search(cards, None, "Reading", f"{name} unlikelyword")
    page = reader(week="W01", practice="all")
    page.selectbox(key="activity-None").set_value("Reading").run()
    page.text_input(key="search-None").set_value(query).run()
    assert not page.exception and f"{count} matches" in [caption.value for caption in page.caption]


@pytest.mark.parametrize("week", research.PAPER_LABS)
def test_reading_details_link_to_the_matching_paper_lab(monkeypatch, week):
    monkeypatch.delenv("ARENA_LOCAL_STUDIO", raising=False)
    code, question = research.PAPER_LABS[week]
    target = research.link(question, week=week, guide=code.lower())
    assert target in text(reader(week=week, practice=code))
    assert target not in text(reader(week=week, practice="browse"))
    assert reader(week=week, guide=code.lower()).expander


@pytest.mark.parametrize("unit", lib.PILOTS)
def test_published_pilot_round_trip_and_separate_worked_download(unit, downloads, monkeypatch):
    monkeypatch.delenv("ARENA_LOCAL_STUDIO", raising=False)
    week = lib.PILOTS[unit][0]
    label = "Try the pilot for unit " + unit[-1]
    assert research.link(label, week=week, practice=unit) in text(reader(alchemy=unit))
    downloads.clear()
    page = reader(week=week, practice=unit, worked="1")
    assert f"?alchemy={unit}" in text(page)
    starter = lib.PUBLIC / "pilots" / f"{unit}_exercise.py"
    assert downloads == [(starter.name, starter.read_bytes())]
    assert not any(step.value for step in page.toggle)
    assert page.toggle[-1].label == "Reveal the worked solution"
    downloads.clear()
    page.toggle[-1].set_value(True).run()
    assert not page.exception
    worked = starter.with_name(unit + ".py")
    assert downloads == [(starter.name, starter.read_bytes()), (worked.name, worked.read_bytes())]


def test_gallery_follows_worked_steps_and_keeps_its_own_reveal(monkeypatch):
    monkeypatch.delenv("ARENA_LOCAL_STUDIO", raising=False)
    card = lib.library(load())["frontier-gallery"]
    page = reader(week=card.weeks[0], practice=card.key)
    assert [toggle.label for toggle in page.toggle][:-1] == [h for h, _ in card.steps]
    assert page.toggle[-1].key == "gallery-rotation" and not page.toggle[-1].value
    assert not page.slider and "380 wins" not in text(page)
    page.toggle[-1].set_value(True).run()
    assert "380 wins" in text(page) and "Pooled" not in text(page)
    assert not any(toggle.value for toggle in list(page.toggle)[: len(card.steps)])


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
    pilot = lib.library(load())["u01"]
    assert not pilot.local and pilot.group == "Alchemy pilot"
    assert pilot.title != local[1]["title"]
    assert lib.pilot_available("u01")


def test_local_card_requires_opt_in_even_on_loopback(local, monkeypatch):
    monkeypatch.delenv("ARENA_LOCAL_STUDIO")
    assert not lib.library(load())["u01"].local


def test_local_lab_uses_only_the_override_path_on_ipv6_loopback(local, monkeypatch):
    manifest, pilot = local
    lab = {**pilot, "key": "lab-local", "notebook": "Studio/Example/Question.ipynb", "local": False}
    notebook = manifest.parent / "ARENA-V" / lab["notebook"]
    notebook.parent.mkdir(parents=True)
    notebook.write_bytes(b"Private file contents")
    manifest.write_text(json.dumps({"version": 1, "cards": [lab]}))
    monkeypatch.setattr(st, "get_option", lambda k: "::1" if k == "server.address" else original(k))
    page = reader(week="W03", practice="lab-local")
    assert page.code[0].value == ".arena-studio/ARENA-V/" + lab["notebook"]
    assert not page.get("download_button")
    assert "github.com" not in text(page) and "Private file contents" not in text(page)


@pytest.mark.parametrize("damage", ["missing", "root", "manifest", "notebook", "directory"])
def test_broken_public_install_falls_back_to_weekly_course_only(local, monkeypatch, damage):
    private, pilot = local
    monkeypatch.delenv("ARENA_LOCAL_STUDIO")
    root = private.parent.with_name("studio")
    monkeypatch.setattr(lib, "PUBLIC", root)
    manifest = root / "library.json"
    notebook = root / "ARENA-V" / "Studio/Example/Question.ipynb"
    if damage == "root":
        root.symlink_to(private.parent, target_is_directory=True)
    elif damage == "manifest":
        root.mkdir()
        manifest.symlink_to(private)
    elif damage != "missing":
        notebook.parent.mkdir(parents=True)
        lab = {**pilot, "key": "lab-linked", "notebook": "Studio/Example/Question.ipynb"}
        manifest.write_text(json.dumps({"version": 1, "cards": [lab]}))
        if damage == "notebook":
            notebook.symlink_to(private)
        else:
            notebook.write_bytes(b"Private data")
            directory = notebook.parent.rename(private.parent / "private")
            notebook.parent.symlink_to(directory, target_is_directory=True)
    assert not lib.pilot_available("u01")
    page = reader(week="W01", practice="L1")
    assert page.warning and load().readings["L1"]["task"] in text(page)
    assert not page.get("download_button") and pilot["prompt"] not in text(page)


def test_partial_public_pack_never_presents_a_solution_as_an_exercise(local, monkeypatch):
    manifest, pilot = local
    monkeypatch.delenv("ARENA_LOCAL_STUDIO")
    root = manifest.parent.with_name("studio")
    monkeypatch.setattr(lib, "PUBLIC", root)
    (root / "pilots").mkdir(parents=True)
    (root / "pilots/u01.py").write_bytes(b"Answer")
    math = {**pilot, "key": "math-demo", "group": "Interactive math"}
    (root / "library.json").write_text(json.dumps({"version": 1, "cards": [pilot, math]}))
    page = reader(week="W03", practice="u01")
    assert not page.get("download_button") and "starter" in page.warning[0].value.lower()
    assert page.toggle[-1].label == "Reveal the worked solution"
    page = reader(week="W03", practice="math-demo")
    assert page.warning and not page.get("download_button") and page.text_area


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
    assert lib.public_cards(load())["L1"].prompt in text(reader(week="W01", practice="L1"))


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
        {'notebook': []},
        {'steps': {}},
        {'related': [[]]},
        {'key': 'bad/key'},
        {'key': 'method-W33'},
    ],
)
def test_bad_install_keeps_public_route(local, bad):
    path, pilot = local
    path.write_text(json.dumps({"version": 1, "cards": [{**pilot, **bad}]}))
    with pytest.raises(ValueError):
        lib.library(load())
    assert lib.pilot_available("u01")
    page = reader(week="W01", practice="L1")
    assert page.warning
    assert lib.public_cards(load())["L1"].prompt in text(page)


@pytest.mark.parametrize("damage", ["missing", "linked", "duplicate", "corrupt"])
def test_invalid_install_does_not_keep_cached_pilots(local, damage, downloads):
    path, pilot = local
    private = path.parent / "pilots" / "u01_exercise.py"
    private.parent.mkdir()
    private.write_bytes(b"private")
    assert lib.library(load())["u01"].local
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
    assert lib.pilot_available("u01")
    page = reader(week="W03", practice="u01")
    assert page.warning
    assert pilot["prompt"] not in text(page)
    assert downloads == [(private.name, (lib.PUBLIC / "pilots" / private.name).read_bytes())]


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
def test_url_cannot_enable_private_pilot_downloads(local, downloads, monkeypatch, address, opt_in):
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
    with pytest.raises(ValueError):
        lib.check_download(folder / "u01.py")
    page = reader(week="W03", practice="u01", ARENA_LOCAL_STUDIO="1", reveal="1")
    assert card.prompt not in text(page)
    public = lib.PUBLIC / "pilots" / "u01_exercise.py"
    assert downloads == [(public.name, public.read_bytes())]


def test_starter_lookup_only_accepts_the_seven_pilot_keys(local):
    manifest, _ = local
    folder = manifest.parent / "pilots"
    folder.mkdir()
    for key in ("u00", "u08", "u01_exercise", "math-demo", "L1"):
        (folder / f"{key}_exercise.py").write_bytes(b"not a starter")
        card = lib.Card(key, ("W03",), "Pilot", "An example", "A question")
        assert lib.pilot_starter(card) is None


def test_course_guide_offers_the_caption_forecast_without_spoilers(monkeypatch):
    monkeypatch.delenv("ARENA_LOCAL_STUDIO", raising=False)
    cards = lib.public_cards(load())
    guide = reader(week="W01", guide="courses")
    assert research.link(
        "W33 · MIT 6.S094 · Optional prediction exercise", week="W33", practice="C02"
    ) in text(guide)
    page = reader(week="W33", practice="C02")
    assert "two photos" in text(page)
    assert "68/91" not in text(page) and "76/91" not in text(page)
    assert practice.entry(cards["u07"], "W33") in text(page)
    page.toggle[1].set_value(True).run()
    assert "68/91" in text(page) and "76/91" not in text(page)
    page.toggle[2].set_value(True).run()
    assert "76/91" in text(page)


@pytest.mark.parametrize(
    ("key", "week", "gate", "lab"),
    [
        ("C17", "W07", "pulse-instrument", "lab-Sequence-01-Selective"),
        ("C18", "W11", "dice-rotation", "lab-Features-01-Superposition"),
        ("C19", "W44", "flashes-experiment", "lab-Signals-01-Spectrum"),
        ("C20", "W52", "opinion-compare", "lab-Visibility-02-Decision"),
    ],
)
def test_course_experiments_open_from_the_guide_and_return_to_the_lab(
    monkeypatch, key, week, gate, lab
):
    monkeypatch.delenv("ARENA_LOCAL_STUDIO", raising=False)
    cards = lib.public_cards(load())
    case = cards[key]
    assert case.group == "External course" and case.weeks == (week,)
    assert lab in case.related and key in cards[lab].related
    guide = reader(week="W07", guide="courses")
    assert link_in_page(guide, week, key)
    query = case.title.split(" · ")[0].replace(" ", "")
    guide.text_input[0].set_value(query).run()
    assert link_in_page(guide, week, key)
    assert case.prompt not in text(guide) and not guide.slider
    page = reader(week=week, practice=key)
    assert link_in_page(page, cards[lab].weeks[0], lab)
    assert not page.slider and all(content not in text(page) for _, content in case.steps)
    page.toggle(key=gate).set_value(True).run()
    assert not page.exception and page.slider
    page.toggle(key=gate).set_value(False).run()
    assert not page.exception and not page.slider


def link_in_page(page, week, key):
    return f'?week={week}&amp;practice={key}" target="_self"' in text(page)
