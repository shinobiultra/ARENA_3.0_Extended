"""Optional offline check with anki==26.11. Uses a fresh, disposable collection."""
import argparse
from collections import Counter
import csv
from html import escape
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from anki.collection import Collection
from anki.import_export_pb2 import ImportAnkiPackageOptions, ImportAnkiPackageRequest

HERE = Path(__file__).resolve().parent


def reference(studio):
    expected = {}
    for group, rel, rich in (("Landmarks", "Landmarks/Anki.tsv", True),
                             ("Visual SAE", "VisualSAE/Recall.tsv", False)):
        with (studio / rel).open(encoding="utf-8-sig", newline="") as stream:
            for question, answer, tags in csv.reader((s for s in stream if not s.startswith("#")),
                                                     dialect="excel-tab"):
                if not rich:
                    question, answer = [escape(s, quote=False).replace("\n", "<br>")
                                        for s in (question, answer)]
                key = ("ARENA Studio::" + group, question)
                assert key not in expected
                expected[key] = (answer, sorted(tags.split()))
    assert len(expected) == 176
    return expected


def check_collection(col, expected):
    assert col.note_count() == col.card_count() == len(expected)
    assert col.db.scalar("select count(*) from revlog") == 0
    by_group, ids, links = Counter(), {}, 0
    for cid in col.find_cards(""):
        card = col.get_card(cid)
        note = card.note()
        assert card.queue == card.type == card.reps == card.lapses == card.ivl == 0
        assert list(note.keys()) == ["Front", "Back"]
        deck, front, back = col.decks.name(card.did), note["Front"], note["Back"]
        key = (deck, front)
        assert key in expected and key not in ids
        assert expected[key] == (back, sorted(note.tags)), (deck, front)
        assert note.guid
        ids[key] = (note.guid, note.id, cid)
        question, answer = card.question(), card.answer()
        assert front in question and back not in question
        assert front in answer and back in answer and 'id="answer"' in answer
        assert not any(token in answer.lower() for token in ("<script", "<iframe", "javascript:", "<img", "@import"))
        links += answer.count('<a href="')
        by_group[deck] += 1
    assert len(set(v[0] for v in ids.values())) == 176
    assert ids.keys() == expected.keys()
    assert by_group == {"ARENA Studio::Landmarks": 160, "ARENA Studio::Visual SAE": 16}
    assert links == 156
    return ids


def verify(studio, package):
    if not __debug__:
        raise RuntimeError("Enable assertions for this check")
    expected = reference(studio)
    with ZipFile(package) as archive:
        assert sorted(archive.namelist()) == ["collection.anki2", "media"]
        assert archive.read("media") == b"{}"
    request = ImportAnkiPackageRequest(package_path=str(package.resolve()),
        options=ImportAnkiPackageOptions(with_scheduling=False, with_deck_configs=False))
    print("Anki", version("anki"))
    with TemporaryDirectory() as temp:
        path = str(Path(temp) / "collection.anki2")
        for attempt in (1, 2):
            col = Collection(path)
            try:
                if attempt == 1:
                    assert col.note_count() == col.card_count() == 0
                log = col.import_anki_package(request).log
                assert log.found_notes == 176
                assert len(log.new) == (176 if attempt == 1 else 0)
                assert len(log.duplicate) == (0 if attempt == 1 else 176)
                assert len(log.updated) == len(log.conflicting) == 0
                current = check_collection(col, expected)
                if attempt == 1:
                    first = current
                else:
                    assert current == first
                print(f"Import {attempt} · {len(log.new)} new · {len(log.duplicate)} duplicate · "
                      f"{col.note_count()} notes · {col.card_count()} cards")
            finally:
                col.close()
    print("All 352 fields, tags, subdecks, GUIDs, rendered faces and 156 source links verified.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--studio", type=Path, default=HERE.parent)
    cli.add_argument("--package", type=Path, default=HERE / "ARENA-Studio.apkg")
    args = cli.parse_args()
    verify(args.studio, args.package)
