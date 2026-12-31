"""Build ARENA-Studio.apkg from the two published TSVs. Requires genanki==0.13.1."""
import argparse
import csv
from html import escape
from itertools import count
from pathlib import Path
import sqlite3
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import genanki

HERE = Path(__file__).resolve().parent
STAMP = 1798502400  # 2026-12-29 UTC, fixed for this edition
SOURCES = (
    ("Landmarks", "Landmarks/Anki.tsv", 160, 1917134217, 1921034231, "landmarks"),
    ("Visual SAE", "VisualSAE/Recall.tsv", 16, 1917134218, 1921034232, "visual"),
)

CSS = """
.card { margin:0; background:#f3f6f7; color:#192d39; text-align:left;
  font:19px/1.53 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
.sheet { --accent:#006c62; --quiet:#526571; --line:#d3dfe2; background:#fff;
  box-sizing:border-box; max-width:39em; margin:4vh auto; padding:1.55em;
  border-top:4px solid var(--accent); border-radius:8px; overflow-wrap:anywhere; }
.visual { --accent:#6444a5; }
.mark,.label { color:var(--accent); font-size:.71em; font-weight:700;
  letter-spacing:.09em; text-transform:uppercase; }
.mark { padding-bottom:.9em; margin-bottom:1.35em; border-bottom:1px solid var(--line); }
.prompt { font-size:1.09em; font-weight:500; line-height:1.44; }
.prompt b { display:block; font-size:.82em; color:var(--quiet); margin-bottom:.72em; }
.prompt b + br,.prompt b + br + br { display:none; }
#answer { height:0; border:0; border-top:1px solid var(--line); margin:1.25em 0 .9em; }
.label { margin-bottom:.6em; }
.reply small { display:block; color:var(--quiet); font-size:.83em; line-height:1.45; }
.reply br + br { display:none; }
.reply small { margin-top:.85em; }
a { color:var(--accent); font-weight:600; text-underline-offset:.18em; }
.nightMode.card,.night_mode.card { background:#11191e; color:#e7f0f3; }
.nightMode .sheet,.night_mode .sheet { background:#19242c; color:#e7f0f3;
  --line:#3a4955; --quiet:#b8cbd7; --accent:#71e1cf; }
.nightMode .visual,.night_mode .visual { --accent:#c6aeff; }
@media (max-width:560px) {
  .card { font-size:18px; } .sheet { margin:0; padding:1em; border-radius:0; }
}
"""


class FreshDeck(genanki.Deck):
    def to_json(self):
        data = super().to_json()
        for key in ("lrnToday", "newToday", "revToday", "timeToday"):
            data[key] = [0, 0]
        return data


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        read = csv.reader(stream, delimiter="\t", strict=True)
        headers = [next(read) for _ in range(3)]
        if (headers[0] != ["#separator:Tab"] or headers[2] != ["#tags column:3"]
                or headers[1] not in (["#html:true"], ["#html:false"])):
            raise ValueError(f"Unexpected TSV directives in {path}")
        for front, back, labels in read:
            fields = [front, back]
            if headers[1] == ["#html:false"]:
                fields = [escape(s, quote=False).replace("\n", "<br>") for s in fields]
            yield fields, labels.split()


def build(studio, output):
    decks, seen = [], set()
    for title, source, size, did, mid, style in SOURCES:
        header = f'<article class="sheet {style}"><div class="mark">ARENA Studio · {title}</div>'
        prompt = header + '<section class="prompt">{{Front}}</section>'
        answer = '<hr id="answer"><div class="label">Answer</div><section class="reply">{{Back}}</section>'
        model = genanki.Model(mid, f"ARENA Studio · {title}",
            fields=[{"name": "Front"}, {"name": "Back"}], css=CSS,
            templates=[{"name": "Recall", "qfmt": prompt + "</article>",
                        "afmt": prompt + answer + "</article>"}])
        deck = FreshDeck(did, "ARENA Studio::" + title)
        for fields, tags in rows(studio / source):
            # Each source's tag set identifies one prompt, independently of text or row order.
            guid = genanki.guid_for("arena-studio-v1", source, *sorted(tags))
            if guid in seen or not all(fields) or not tags:
                raise ValueError(f"Duplicate identity or empty note in {source} {tags}")
            deck.add_note(genanki.Note(model=model, fields=fields, tags=tags, guid=guid))
            seen.add(guid)
        if len(deck.notes) != size:
            raise ValueError(f"Unexpected count in {source}")
        decks.append(deck)

    # In-memory legacy database and fixed ZIP metadata. Every card is new, with no review history.
    db = sqlite3.connect(":memory:")
    try:
        genanki.Package(decks).write_to_db(db.cursor(), STAMP, count(STAMP * 1000))
        db.commit()
        payload = db.serialize()
    finally:
        db.close()
    with ZipFile(output, "w") as archive:
        for name, content in (("collection.anki2", payload), ("media", b"{}")):
            archive.writestr(ZipInfo(name, (2026, 12, 29, 0, 0, 0)), content, ZIP_DEFLATED)
    print(f"{len(seen)} new cards in {output}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--studio", type=Path, default=HERE.parent)
    cli.add_argument("--output", type=Path, default=HERE / "ARENA-Studio.apkg")
    args = cli.parse_args()
    build(args.studio, args.output)
