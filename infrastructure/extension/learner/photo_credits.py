"""Which COCO photos a lesson may show, and who took them.

Lessons compute on all of COCO's photos. What they *show* follows two rules:

- ``may_show``, for new figures and for photos that replace others: anyone may edit and reuse the photo
  (CC BY, CC BY-SA, no known copyright restrictions, or a US government work).
- ``may_edit``, for figures that a lesson already had: the licence doesn't forbid edited versions. Cropping,
  squashing and drawing on a photo are edits; showing it smaller isn't.

``photo_credits.json``, next to this file, holds title, author, licence and Flickr page of each photo
(``why_no_author`` where the page couldn't be read).

    import photo_credits

    photo_credits.pick(ranking, coco.image_ids, 4)                    # new figure: the 4 highest-ranked with may_show
    photo_credits.replace_no_derivatives(ranking, coco.image_ids, 4)  # existing figure: the 4 highest-ranked, but
                                                                      # those without may_edit make way for the next with may_show
    print(photo_credits.pointer(coco.image_ids[i] for i in shown))    # "Photos: COCO 285, 785 (credits at ...)"

A lesson lists the photos in its figures in ``photos_shown.json``, next to its notebooks. From that list,

    python infrastructure/extension/learner/photo_credits.py 12.7

writes the "Photo credits" dropdown at the end of the lesson's master file (``tests/test_photo_credits.py``
checks that it's up to date).
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHOTOS: dict[int, dict] = {
    int(photo_id): photo
    for photo_id, photo in json.loads(
        (HERE / "photo_credits.json").read_text(encoding="utf-8")
    ).items()
}

# COCO's licence numbers, with the names and addresses that its annotation file gives them.
LICENCES = {
    1: ("CC BY-NC-SA 2.0", "https://creativecommons.org/licenses/by-nc-sa/2.0/"),
    2: ("CC BY-NC 2.0", "https://creativecommons.org/licenses/by-nc/2.0/"),
    3: ("CC BY-NC-ND 2.0", "https://creativecommons.org/licenses/by-nc-nd/2.0/"),
    4: ("CC BY 2.0", "https://creativecommons.org/licenses/by/2.0/"),
    5: ("CC BY-SA 2.0", "https://creativecommons.org/licenses/by-sa/2.0/"),
    6: ("CC BY-ND 2.0", "https://creativecommons.org/licenses/by-nd/2.0/"),
    7: ("no known copyright restrictions", "https://www.flickr.com/commons/usage/"),
    8: ("US government work", "https://www.usa.gov/government-works"),
}
FREE = {4, 5, 7, 8}  # anyone may edit and reuse these
NO_DERIVATIVES = {3, 6}  # may be shown as they are, at any size, but not cropped or drawn on
SHARE_ALIKE = {1, 5}
NON_COMMERCIAL = {1, 2, 3}

SUMMARY = "<summary>Photo credits</summary>"


def may_show(photo_id: int) -> bool:
    """The rule for new figures and replacements: the photo is in the list, and anyone may edit and reuse it."""
    return int(photo_id) in PHOTOS and PHOTOS[int(photo_id)]["licence_id"] in FREE


def may_edit(photo_id: int) -> bool:
    """The rule for figures that a lesson already had: the photo is in the list, and its licence allows edited versions."""
    return int(photo_id) in PHOTOS and PHOTOS[int(photo_id)]["licence_id"] not in NO_DERIVATIVES


def pick(order: Iterable[int], photo_ids: Sequence[int], n: int) -> list[int]:
    """The first ``n`` positions in ``order`` whose photo passes ``may_show``; ``photo_ids[i]`` is photo ``i``'s COCO id."""
    return [int(i) for i in order if may_show(photo_ids[int(i)])][:n]


def replace_no_derivatives(order: Iterable[int], photo_ids: Sequence[int], n: int) -> list[int]:
    """The first ``n`` positions in ``order``, where photos that fail ``may_edit`` make way for the next that pass ``may_show``."""
    order = [int(i) for i in order]
    keep = [i for i in order[:n] if may_edit(photo_ids[i])]
    return keep + pick(order[n:], photo_ids, n - len(keep))


def pointer(photo_ids: Iterable[int]) -> str:
    """The line under a figure that says which COCO photos it shows."""
    ids = ", ".join(str(i) for i in dict.fromkeys(int(i) for i in photo_ids))
    return f"Photos: COCO {ids} (credits at the end of the lesson)"


def _link(text: str, address: str) -> str:
    text = text.replace("|", "\\|").replace("[", "\\[").replace("]", "\\]")
    return f"[{text}]({address})"


def block(figures: dict[str, dict]) -> str:
    """The "Photo credits" dropdown for a lesson's figures: ``{file name: {"name", "photos", "changes"}}``."""
    where: dict[int, list[str]] = {}
    for figure in figures.values():
        for photo_id in figure["photos"]:
            where.setdefault(photo_id, []).append(figure["name"])

    lines = [
        "<details>",
        SUMMARY,
        "",
        (
            "The photos come from [COCO](https://cocodataset.org), which collected them on Flickr and recorded their licences. "
            "Title and author are from the photo's Flickr page, read in December 2026."
        ),
        "",
        "| COCO photo | Title and author | Licence, as recorded by COCO | Shown in |",
        "|---|---|---|---|",
    ]
    for photo_id in sorted(where):
        photo = PHOTOS[photo_id]
        name, address = LICENCES[photo["licence_id"]]
        if photo["author"]:
            title = _link(
                photo["title"] or "untitled", photo["page"]
            ) + f" by {photo['author']}".replace("|", "\\|")
        else:
            what = "image file" if photo["page"].endswith(".jpg") else "photo's page"
            title = _link(what, photo["page"]) + f", author not recorded ({photo['why_no_author']})"
        lines.append(
            f"| {photo_id} | {title} | [{name}]({address}) | {'; '.join(where[photo_id])} |"
        )

    now = [f"{i} ({PHOTOS[i]['flickr_now']})" for i in sorted(where) if "flickr_now" in PHOTOS[i]]
    if now:
        lines += [
            "",
            f"Some Flickr pages show another licence today: {', '.join(now)}. The recorded licence stays valid for copies made under it.",
        ]
    lines += ["", "**What we changed:**", ""]
    lines += [
        f"- {figure['name'][0].upper()}{figure['name'][1:]}: {figure['changes']}."
        for figure in figures.values()
    ]

    edited = {i for figure in figures.values() if figure["edited"] for i in figure["photos"]}
    for licence_id in sorted(SHARE_ALIKE, reverse=True):
        ids = [str(i) for i in sorted(edited) if PHOTOS[i]["licence_id"] == licence_id]
        if ids:
            name, address = LICENCES[licence_id]
            lines += [
                "",
                f"ShareAlike: our edited versions of {', '.join(ids)} are under the same licence, [{name}]({address}).",
            ]
    ids = [str(i) for i in sorted(where) if PHOTOS[i]["licence_id"] in NON_COMMERCIAL]
    if ids:
        lines += [
            "",
            f"NonCommercial: {', '.join(ids)} may not be used commercially, edited or not.",
        ]
    return "\n".join([*lines, "", "</details>"])


def find_lesson(section: str) -> tuple[Path, Path]:
    """A lesson's master file and its ``photos_shown.json``."""
    root = HERE.parents[2]
    chapter, part = section.split(".")
    (master,) = (root / "infrastructure" / "chapters").glob(
        f"chapter{chapter}_*/master_{chapter}_{part}.py"
    )
    folders = (root / master.parent.name / "exercises").glob(f"part{part}_*/photos_shown.json")
    return master, next(folders)


def written_block(master_text: str) -> str | None:
    """The "Photo credits" dropdown that a master file holds now."""
    found = re.search(rf"<details>\n{re.escape(SUMMARY)}\n.*?</details>", master_text, re.DOTALL)
    return found.group(0) if found else None


def main(section: str) -> None:
    master, shown = find_lesson(section)
    text = master.read_text(encoding="utf-8")
    old = written_block(text)
    if old is None:
        raise SystemExit(
            f"{master.name} has no dropdown to fill: add `<details>`, `{SUMMARY}` and `</details>`, one per line."
        )
    master.write_text(
        text.replace(old, block(json.loads(shown.read_text(encoding="utf-8")))), encoding="utf-8"
    )
    print(f"Wrote the photo credits of {section} into {master.name}. Now run build.py {section}.")


if __name__ == "__main__":
    main(sys.argv[1])
