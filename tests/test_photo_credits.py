"""Every COCO photo a lesson shows is credited, and none is edited against its licence.

A lesson lists the photos in its figures in `photos_shown.json`; `learner/photo_credits.py` holds the credits and
writes the lesson's "Photo credits" dropdown. No downloads: this reads files in the repository only.
"""

import copy
import json
import re
from pathlib import Path

import nbformat
import pytest

from infrastructure.extension.learner import photo_credits

ROOT = Path(__file__).resolve().parents[1]
LISTS = sorted(ROOT.glob("chapter*/exercises/part*/photos_shown.json"))
# These show COCO photos too; their lists come with their next rebuild.
STILL_TO_LIST = {"part2_clip_saes_typographic"}
CREDITS_IN_THE_FIGURE = {
    "part8_adversarial_images"
}  # names the photographers under each picture instead
MUST_LIST = {
    "part4_visual_token_flow",
    "part5_object_hallucination",
    "part6_multimodal_sparse_features",
    "part7_dense_vision_features",
    "part4_jepa_family",
}


def section_of(folder: Path) -> str:
    chapter, part = (
        re.match(r"chapter(\d+)", folder.parents[1].name),
        re.match(r"part(\d+)", folder.name),
    )
    assert chapter and part, folder
    return f"{chapter[1]}.{part[1]}"


def pointer_ids(text: str) -> list[list[int]]:
    """The photo ids in every "Photos: COCO ..." line."""
    return [
        [int(i) for i in ids.split(", ")]
        for ids in re.findall(r"Photos: COCO ([\d, ]+) \(credits", text)
    ]


def problems(figures: dict, master: str, printed: list[list[int]]) -> list[str]:
    """What's wrong with a lesson's photos: its list, its master file, and the pointers its solutions notebook printed."""
    found = []
    for file, figure in figures.items():
        for i in figure["photos"]:
            if i not in photo_credits.PHOTOS:
                found.append(f"{file} shows {i}, which has no credits")
            elif (
                figure["edited"]
                and photo_credits.PHOTOS[i]["licence_id"] in photo_credits.NO_DERIVATIVES
            ):
                found.append(f"{file} shows an edited {i}, whose licence forbids that")
        below = master.partition(f'src="media/{file}"')[2].split("<img", 1)[0]
        if sorted(next(iter(pointer_ids(below)), [])) != sorted(figure["photos"]):
            found.append(f"the line under {file} doesn't name its photos")
    listed = [sorted(figure["photos"]) for figure in figures.values()]
    found += [
        f"the lesson's run shows {ids}, which no figure lists"
        for ids in printed
        if sorted(ids) not in listed
    ]
    if not found and photo_credits.written_block(master) != photo_credits.block(figures):
        found.append("the credits dropdown is out of date")
    return found


def lesson(path: Path) -> tuple[dict, str, list[list[int]]]:
    master, shown = photo_credits.find_lesson(section_of(path.parent))
    assert shown == path
    (solutions,) = path.parent.glob("*_solutions.ipynb")
    outputs = [
        out["text"]
        for cell in nbformat.read(solutions, as_version=4).cells
        for out in cell.get("outputs", [])
        if out["output_type"] == "stream"
    ]
    return (
        json.loads(path.read_text(encoding="utf-8")),
        master.read_text(encoding="utf-8"),
        pointer_ids("\n".join(outputs)),
    )


@pytest.mark.parametrize("path", LISTS, ids=lambda p: section_of(p.parent))
def test_photos_are_credited_and_edited_only_where_allowed(path):
    figures, master, printed = lesson(path)
    assert not problems(figures, master, printed)
    for file in figures:
        assert (path.parent / "media" / file).exists(), f"{file} isn't in media/"
    if "photo_credits.pointer" in master:
        assert printed, (
            "the lesson prints its photos' ids, but its solutions notebook doesn't show any"
        )


def test_every_lesson_that_downloads_coco_photos_lists_them():
    listed = {path.parent.name for path in LISTS}
    assert listed >= MUST_LIST
    for utils in ROOT.glob("chapter*/exercises/part*/utils.py"):
        if "images.cocodataset.org" in utils.read_text(encoding="utf-8"):
            known = listed | STILL_TO_LIST | CREDITS_IN_THE_FIGURE
            assert utils.parent.name in known, (
                f"{utils.parent.name} downloads COCO photos: add photos_shown.json"
            )


def test_the_shared_list_is_complete():
    for i, photo in photo_credits.PHOTOS.items():
        assert photo["licence_id"] in photo_credits.LICENCES, i
        assert photo["page"].startswith("https://"), i
        assert photo["author"] or photo["why_no_author"], i


def test_wrong_lessons_are_caught():
    """One mistake at a time in a lesson that passes."""
    path = next(p for p in LISTS if p.parent.name == "part7_dense_vision_features")
    figures, master, printed = lesson(path)
    file = next(iter(figures))
    no_derivatives = next(
        i
        for i, p in photo_credits.PHOTOS.items()
        if p["licence_id"] in photo_credits.NO_DERIVATIVES
    )

    def with_photo(photo_id, **changes):
        wrong = copy.deepcopy(figures)
        wrong[file]["photos"].append(photo_id)
        wrong[file].update(changes)
        return wrong

    assert "has no credits" in problems(with_photo(-1), master, printed)[0]
    assert "forbids" in problems(with_photo(no_derivatives, edited=True), master, printed)[0]
    assert (
        "doesn't name its photos"
        in problems(with_photo(no_derivatives, edited=False), master, printed)[0]
    )
    assert "no figure lists" in problems(figures, master, [*printed, [no_derivatives]])[0]
    assert (
        "out of date" in problems(figures, master.replace("What we changed", "Changes"), printed)[0]
    )


def test_pick_keeps_the_order_and_skips_photos_we_may_not_show():
    free = [i for i in photo_credits.PHOTOS if photo_credits.may_show(i)][:2]
    not_free = [i for i, p in photo_credits.PHOTOS.items() if p["licence_id"] in (1, 2)][:1]
    ids = [free[0], not_free[0], -1, free[1]]
    assert photo_credits.pick([3, 2, 1, 0], ids, 4) == [3, 0]
    assert photo_credits.pick([1, 0, 3], ids, 1) == [0]
    no_derivatives = [
        i
        for i, p in photo_credits.PHOTOS.items()
        if p["licence_id"] in photo_credits.NO_DERIVATIVES
    ][:1]
    ids = [not_free[0], no_derivatives[0], free[0], not_free[0], free[1]]
    # An existing figure keeps its NonCommercial photo; the NoDerivs one makes way for the next that anyone may edit.
    assert photo_credits.replace_no_derivatives(range(5), ids, 2) == [0, 2]
    assert photo_credits.replace_no_derivatives(range(5), ids, 3) == [0, 2, 4]
    ids = [free[0]]
    assert (
        photo_credits.pointer([ids[0], ids[0]])
        == f"Photos: COCO {ids[0]} (credits at the end of the lesson)"
    )
