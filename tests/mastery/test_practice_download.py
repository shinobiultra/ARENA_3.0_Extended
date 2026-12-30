"""Exercise the published math packs and isolated, explicitly enabled overrides."""

import json
from html.parser import HTMLParser
from io import BytesIO
from zipfile import ZipFile

import pytest

from mastery_hub.practice_download import bundle
from research_track import library
from research_track.course import load

pytestmark = pytest.mark.cpu


class Links(HTMLParser):
    def __init__(self, source: bytes):
        super().__init__()
        self.links = []
        self.ids = []
        self.feed(source.decode())
        self.close()

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "id" in values:
            self.ids.append(values["id"])
        if tag == "a" and "href" in values:
            self.links.append(values["href"])


@pytest.fixture
def study(tmp_path, monkeypatch):
    folder = tmp_path / ".arena-studio" / "math"
    folder.mkdir(parents=True)
    monkeypatch.setattr(library, "LOCAL", folder.parent)
    monkeypatch.setattr(library, "local_enabled", lambda: True)
    card = {
        "key": "math-demo",
        "weeks": ["W01"],
        "group": "Math",
        "title": "Example",
        "prompt": "Predict.",
    }
    (folder.parent / "library.json").write_text(json.dumps({"version": 1, "cards": [card]}))
    page = folder / "demo.html"
    page.write_bytes(
        b'<!doctype html>\r\n<a href="../index.html#topic=a%2Fb">Course</a>\r\n'
        b'<a href="#task">Begin</a><p id="task">Predict &amp; check</p>'
        b'<a href="./demo.py">Code</a><a href="https://example.org/notes">Notes</a>'
        b'<script>const text = "<a href=\'../outside.html\'>";</script>'
    )
    page.with_suffix(".py").write_bytes(b"print('offline')\r\n")
    return page


def test_published_math_downloads_have_working_local_links(monkeypatch):
    monkeypatch.delenv("ARENA_LOCAL_STUDIO", raising=False)
    cards = library.library(load())
    exercises = [c for c in cards.values() if c.group == "Interactive math"]
    assert len(exercises) >= 13
    for card in exercises:
        page = library.asset(card)
        assert page is not None and page.parent == library.PUBLIC / "math"
        with ZipFile(BytesIO(bundle(page))) as archive:
            assert archive.testzip() is None
            assert set(archive.namelist()) <= {
                "index.html",
                "math/" + page.name,
                "math/" + page.with_suffix(".py").name,
                "math/" + page.with_suffix(".json").name,
            }
            assert (
                archive.read("math/" + page.with_suffix(".py").name)
                == page.with_suffix(".py").read_bytes()
            )
            for link in Links(archive.read("index.html")).links:
                assert link in archive.namelist()
            for link in Links(archive.read("math/" + page.name)).links:
                target = link.partition("#")[0].removeprefix("./")
                if target and not target.startswith(("https://", "http://")):
                    assert target == "../index.html" or "math/" + target in archive.namelist()


def test_only_registered_files_from_enabled_packs_can_be_downloaded(study, monkeypatch):
    unlisted = study.with_name("notes.html")
    unlisted.write_text("<p>Private notes</p>")
    unlisted.with_suffix(".py").write_bytes(b"private")
    with pytest.raises(ValueError):
        bundle(unlisted)
    monkeypatch.setattr(library, "local_enabled", lambda: False)
    with pytest.raises(ValueError):
        bundle(study)


def test_zip_is_reproducible_preserves_original_pair_and_routes_course_links(study):
    study.with_suffix(".json").write_bytes(b"unused")
    data = bundle(study)
    assert data == bundle(study)
    with ZipFile(BytesIO(data)) as archive:
        assert archive.testzip() is None
        assert archive.namelist() == ["index.html", "math/demo.html", "math/demo.py"]
        page = archive.read("math/demo.html")
        assert page == study.read_bytes()
        assert archive.read("math/demo.py") == study.with_suffix(".py").read_bytes()
        landing = Links(archive.read("index.html"))
        assert set(landing.links) == {"math/demo.html", "math/demo.py"}
        assert "topic=a/b" in landing.ids
        assert Links(page).links == [
            "../index.html#topic=a%2Fb",
            "#task",
            "./demo.py",
            "https://example.org/notes",
        ]


def test_only_same_stem_linked_inputs_are_included(study):
    study.write_text('<a href="demo.json">Inputs</a><a href="secret.json">Other</a>')
    study.with_name("secret.json").write_text("never include")
    study.with_suffix(".json").write_bytes(b'{"sample":true}')
    with ZipFile(BytesIO(bundle(study))) as archive:
        assert set(archive.namelist()) == {
            "index.html",
            "math/demo.html",
            "math/demo.py",
            "math/demo.json",
        }
        assert "math/demo.json" in Links(archive.read("index.html")).links
        assert Links(archive.read("math/demo.html")).links == ["demo.json"]
        assert archive.read("math/demo.json") == b'{"sample":true}'


def test_strip_unavailable_destinations_without_touching_script_or_inline_content(study):
    extra = (
        '<A HREF="../missing.html">Elsewhere</A> <a href=/etc/passwd>abs</a> '
        '<a href="&#46;&#46;/elsewhere">parent</a><a href="file:///tmp/x">file</a>'
        '<a href="//example.org/tracker">network</a><a href="javascript:noop()">action</a>'
        '<p>python demo.py --check --extra ../missing.html</p>'
    )
    original = study.read_bytes()
    study.write_bytes(original + extra.encode())
    with ZipFile(BytesIO(bundle(study))) as archive:
        page = archive.read("math/demo.html")
        assert page.startswith(original)
        assert Links(page).links == Links(original).links
        assert b"Elsewhere" in page and b"../missing.html" not in page
        assert b"python demo.py --check</p>" in page


def test_escaped_course_fragment_cannot_add_markup_and_dropped_link_keeps_its_id(study):
    study.write_text(
        '<a href="../index.html#%22%3E%3Cscript%3E">Back</a>'
        '<a href="#hint">Hint</a><a id="hint" href="../lost.html">First step</a >'
    )
    with ZipFile(BytesIO(bundle(study))) as archive:
        landing = archive.read("index.html")
        assert b"<script>" not in landing
        assert Links(landing).ids == ['"><script>']
        exercise = archive.read("math/demo.html")
        assert Links(exercise).ids == ["hint"]
        assert Links(exercise).links == ["../index.html#%22%3E%3Cscript%3E", "#hint"]
        assert exercise.endswith(b"First step</span>")


@pytest.mark.parametrize("suffix", [".html", ".py", ".json"])
def test_missing_or_symlinked_input_fails_closed(study, tmp_path, suffix):
    study.write_text('<a href="demo.json">Inputs</a>')
    member = study.with_suffix(suffix)
    member.unlink(missing_ok=True)
    with pytest.raises((ValueError, OSError)):
        bundle(study)
    outside = tmp_path / "outside"
    outside.write_bytes(b"secret")
    member.symlink_to(outside)
    with pytest.raises(ValueError):
        bundle(study)


def test_wrong_roots_noncanonical_names_and_parent_symlinks_are_rejected(study, tmp_path):
    for path in (
        study.parent / ".." / "math" / study.name,
        tmp_path / "demo.html",
        study.with_name("demo.py"),
        study.with_name("demo.extra.html"),
    ):
        with pytest.raises(ValueError):
            bundle(path)
    real = study.parent.rename(tmp_path / "content")
    study.parent.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError):
        bundle(study)


@pytest.mark.parametrize(
    "extra",
    [
        '<base href="https://example.org/">',
        '<script src="/other.js"></script>',
        '<img src="https://example.org/tracking">',
        '<meta http-equiv="refresh" content="0">',
        '<a href="../other" href="#task">Ambiguous</a>',
    ],
)
def test_non_standalone_pages_are_rejected(study, extra):
    study.write_text(extra)
    with pytest.raises(ValueError):
        bundle(study)
