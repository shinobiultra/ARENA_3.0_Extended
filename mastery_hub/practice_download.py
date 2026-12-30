"""Package a trusted, standalone math page selected by research_track.library.asset.

Only fixed sibling names can enter the ZIP. The reader selects trusted local
course material. This module does not sandbox arbitrary HTML or Python.
"""

from __future__ import annotations

import re
from html import escape
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from research_track import library


def _read(path: Path) -> bytes:
    if path.resolve() != path or not path.is_file():
        raise ValueError("Expected a regular local study file without symlinks.")
    return path.read_bytes()


class _Page(HTMLParser):
    """Keep scripts, hashes, whitespace and inline data byte-for-byte intact."""

    def __init__(self, path: Path):
        super().__init__(convert_charrefs=False)
        self.source = _read(path).decode("utf-8")
        self.starts = [0, *(m.end() for m in re.finditer("\n", self.source))]
        self.edits: list[tuple[int, int, str]] = []
        self.anchors: set[str] = set()
        self.page = path.name
        self.code = path.with_suffix(".py").name
        self.data = path.with_suffix(".json").name
        self.needs_data = False
        self.unwrap = False
        self.literal = False
        self.feed(self.source)
        self.close()

    def _edit(self, old: str | None, new: str) -> None:
        line, column = self.getpos()
        start = self.starts[line - 1] + column
        end = self.source.index(">", start) + 1 if old is None else start + len(old)
        self.edits.append((start, end, new))

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if (
            tag in {"base", "link", "object", "iframe", "embed"}
            or {"src", "srcset", "poster", "action", "formaction"} & values.keys()
            or (values.get("http-equiv") or "").strip().lower() == "refresh"
            or sum(key == "href" for key, _ in attrs) > 1
        ):
            raise ValueError("Expected an exercise with inline assets.")
        if tag in {"script", "style"}:
            self.literal = True
        if tag != "a":
            return

        href = values.get("href") or ""
        if not href or href.startswith(("#", "https://", "http://")):
            return
        target, _, fragment = href.partition("#")
        if target == "../index.html":
            if fragment:
                self.anchors.add(unquote(fragment))
            return
        name = target.removeprefix("./")
        if name in {self.page, self.code, self.data}:
            self.needs_data |= name == self.data
            return
        # An optional study outside this download can still be mentioned in prose.
        raw = self.get_starttag_text()
        if not raw:
            raise ValueError("Missing link tag.")
        anchor = f' id="{escape(values["id"])}"' if values.get("id") else ""
        self.unwrap = not raw.endswith("/>")
        self._edit(raw, f"<span{anchor}>" + ("" if self.unwrap else "</span>"))

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.literal = False
        if tag == "a" and self.unwrap:
            self._edit(None, "</span>")
            self.unwrap = False

    def handle_data(self, data):
        if not self.literal and "../" in data:
            # Drop optional CLI arguments that would require another study.
            updated = re.sub(r" --[a-z][\w-]* \.\./[a-z][\w-]*\.html\b", "", data)
            if updated != data:
                self._edit(data, updated)

    def offline(self) -> bytes:
        text = self.source
        for start, stop, replacement in reversed(self.edits):
            text = text[:start] + replacement + text[stop:]
        return text.encode("utf-8")

    def index(self) -> bytes:
        anchors = "".join(f'<span id="{escape(anchor)}"></span>' for anchor in sorted(self.anchors))
        data = f' · <a href="math/{self.data}">Exercise data</a>' if self.needs_data else ""
        return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Offline exercise · ARENA</title>
<style>
:root {{color-scheme:light dark; font:110%/1.6 system-ui,sans-serif}}
body {{max-width:36rem; margin:10vh auto; padding:0 1.4rem}}
h1 {{font-size:clamp(1.7rem,6vw,2.4rem); line-height:1.15; margin:.5em 0}}
a {{text-underline-offset:.2em}}
.open {{display:inline-block; padding:.65rem 1rem; color:white; background:#126351;
border-radius:.5rem; font-weight:650; text-decoration:none}}
</style></head>
<body>{anchors}<main>
<small>ARENA · OFFLINE MATHEMATICS</small>
<h1>{self.page.removesuffix(".html").title()}</h1>
<p>Extract the whole ZIP before opening the exercise. Keep the files together.</p>
<p><a class="open" href="math/{self.page}">Open exercise →</a></p>
<p><a href="math/{self.code}">Python companion</a>{data}</p>
<p>Links back to Studio return here. Open the full reader for other weeks.
External readings require an internet connection.</p>
</main></body></html>""".encode()


def bundle(path: Path) -> bytes:
    """Return a deterministic ZIP without executing the companion or fetching links."""
    if path.parent != library.LOCAL / "math" or not re.fullmatch(r"[a-z]+\.html", path.name):
        raise ValueError("Expected a local math exercise.")
    page = _Page(path)
    # Keep the original module and page together. A companion may check the
    # bytes of its sibling HTML against data it regenerates locally.
    files = {
        "index.html": page.index(),
        "math/" + page.page: page.offline(),
        "math/" + page.code: _read(path.with_suffix(".py")),
    }
    if page.needs_data:
        files["math/" + page.data] = _read(path.with_suffix(".json"))
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, contents in files.items():
            archive.writestr(ZipInfo(name), contents, compress_type=ZIP_DEFLATED)
    return buffer.getvalue()
