"""Offline checks for the functions the block's studies rest on. No model or photo is needed, and these need no PyTorch.

Set MINE=1 to test your versions in exercises.py. Each check is also run against plausible wrong versions, which have to
fail. The functions that take tensors are checked in test_tensors.py.
"""

import http.server
import io
import os
import threading
from functools import cache
from importlib import import_module
from itertools import product

import numpy as np
import pytest


def load(study: str, name: str):
    module = "exercises" if os.environ.get("MINE") else study
    return getattr(import_module(f"research_track.blocks.B10.{module}"), name)


def rejects(check, wrong) -> None:
    """The check must fail for a wrong implementation."""
    with pytest.raises((AssertionError, ValueError, IndexError, KeyError, TypeError, RuntimeError)):
        check(wrong)


def test_a_download_may_need_all_four_attempts(monkeypatch, tmp_path):
    from research_track.blocks.B10 import common

    def download(url, timeout):
        tries.append(url)
        if len(tries) < needed:
            raise OSError("no connection")
        return io.BytesIO(b"photo")

    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setattr(common.urllib.request, "urlopen", download)
    monkeypatch.setattr(common.time, "sleep", lambda seconds: None)
    tries, needed = [], 4
    assert common._fetch("a.jpg").read_bytes() == b"photo" and len(tries) == 4
    assert common._fetch("a.jpg").exists() and len(tries) == 4  # it's there now
    tries, needed = [], 5
    with pytest.raises(RuntimeError, match="b.jpg"):
        common._fetch("b.jpg")
    assert len(tries) == 4

    # Another study finishes downloading the same photo during the first backoff.
    def fill_cache(seconds):
        (tmp_path / "c.jpg").write_bytes(b"cached")

    monkeypatch.setattr(common.time, "sleep", fill_cache)
    tries.clear()
    assert common._fetch("c.jpg").read_bytes() == b"cached" and len(tries) == 1


def test_a_download_survives_a_dead_connection(monkeypatch, tmp_path):
    """The server never answers the first request and breaks off halfway through the second."""
    from research_track.blocks.B10 import common

    photo, requests, release = b"a whole photo" * 1000, [], threading.Event()

    class Server(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            if len(requests) == 1:
                release.wait(30)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(photo)))
            self.end_headers()
            self.wfile.write(photo[: len(photo) // 2] if len(requests) == 2 else photo)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(common, "DATA", tmp_path)
    monkeypatch.setattr(common, "IMAGE_URL", f"http://127.0.0.1:{server.server_port}/{{}}")
    monkeypatch.setattr(common, "DOWNLOAD_TIMEOUT", 0.5, raising=False)
    monkeypatch.setattr(common.time, "sleep", lambda seconds: None)
    paths = []
    worker = threading.Thread(target=lambda: paths.append(common._fetch("a.jpg")), daemon=True)
    worker.start()
    worker.join(10)
    waiting = worker.is_alive()
    release.set()
    server.shutdown()
    server.server_close()
    assert not waiting, "still waiting for a dead connection after 10 s"
    assert paths and paths[0].read_bytes() == photo and len(requests) == 3


# ---- W46 -------------------------------------------------------------------------------------------------------------


def check_hide_four_ways(fn):
    names = {(True, True): "object-shaped hole", (False, True): "box-shaped hole"}
    names |= {(True, False): "outline only", (False, False): "box only"}
    bent, split = np.zeros((12, 16), dtype=bool), np.zeros((15, 9), dtype=bool)
    bent[2:9, 4:6] = bent[7:9, 4:13] = True  # an L, so its box holds background too
    split[9:12, 2:4] = split[13:, 7:] = True  # two pieces, and one touches the lower right corner
    for mask, (y, x) in ((bent, (slice(2, 9), slice(4, 13))), (split, (slice(9, 15), slice(2, 9)))):
        box = np.zeros_like(mask)
        box[y, x] = True
        pixels = np.random.default_rng(0).integers(0, [60, 120, 250], (*mask.shape, 3), dtype=np.uint8)
        pixels[box] = (10, 240, 90)  # what the box hides next to the object has a colour of its own
        pixels[mask] = (250, 10, 20)
        photo, shape = pixels.copy(), mask.copy()
        out = fn(pixels, mask)
        assert (pixels == photo).all() and (mask == shape).all(), "the photo or the mask was changed in place"
        assert set(out) == set(names), "the keys are the four pairs (outline, context)"
        for (outline, context), name in names.items():
            picture, hole = np.asarray(out[outline, context]), shape if outline else box
            right_kind = picture.shape == photo.shape and picture.dtype == np.uint8
            assert right_kind, f"{name}: not a uint8 picture of the photo's size"
            inside, outside = picture[hole].astype(int), picture[~hole]
            if context:
                assert (outside == photo[~hole]).all(), f"{name}: the photo changed outside the hole"
                assert (inside == inside[0]).all(), f"{name}: the hole isn't one flat colour, or it has the wrong shape"
                away = np.abs(inside[0] - photo[~shape].mean(0)).max()
                assert away < 1, f"{name}: the colour isn't the mean of the pixels off the object, channel by channel"
            else:
                assert (outside == 255).all(), f"{name}: it isn't white everywhere outside the shape"
                assert (inside == 0).all(), f"{name}: the shape isn't filled with black"


def test_hide_four_ways():
    check_hide_four_ways(load("w46_matching", "hide_four_ways"))

    def variant(fill=None, box_fill=None, end=1, ink=0, paper=255, flip=False, copy=np.copy, shape=lambda mask: mask):
        """A correct solution, unless an argument breaks it."""

        def fn(pixels, mask):
            ys, xs = np.nonzero(mask)
            box = np.zeros_like(mask)
            box[ys.min() : ys.max() + end, xs.min() : xs.max() + end] = True
            colour = fill(pixels, mask) if fill else pixels[~mask].mean(0).round()
            white, out = np.full_like(pixels, paper), {}
            for outline, hole in ((True, shape(mask)), (False, box)):
                for context, canvas in ((True, pixels), (False, white)):
                    picture = copy(canvas)
                    own = box_fill(pixels, box) if box_fill and not outline else colour
                    picture[hole] = own if context else ink
                    out[(context, outline) if flip else (outline, context)] = picture
            return out

        return fn

    def rim(mask):  # reads "outline" as a drawn line
        inner = mask.copy()
        for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            inner &= np.roll(mask, shift, axis)
        return mask & ~inner

    def background_mean(pixels, hole):
        return pixels[~hole].mean(0)

    for wrong in (
        variant(fill=lambda pixels, mask: pixels.mean((0, 1))),  # the object tints its own hole
        variant(fill=lambda pixels, mask: pixels[mask].mean(0)),  # the object's own colour
        variant(fill=lambda pixels, mask: pixels[~mask].mean()),  # one grey for three channels
        variant(fill=lambda pixels, mask: 0),
        variant(box_fill=background_mean),  # the box gets another colour than the object-shaped hole
        variant(end=0),  # the box misses its last row and column
        variant(ink=255, paper=0),  # white on black
        variant(flip=True),  # keyed (context, outline)
        variant(copy=lambda canvas: canvas),  # paints on the photo itself
        variant(copy=lambda canvas: canvas if canvas[0, 0].min() == 255 else canvas.copy()),  # one white canvas
        variant(shape=np.transpose),
        variant(shape=np.logical_not),  # hides everything except the object
        variant(shape=rim),
        lambda pixels, mask: {key: value / 255 for key, value in variant()(pixels, mask).items()},
    ):
        rejects(check_hide_four_ways, wrong)

    def with_where(pixels, mask):
        rows, cols = mask.any(1), mask.any(0)
        box = np.logical_or.accumulate(rows) & np.logical_or.accumulate(rows[::-1])[::-1]
        box = box[:, None] & np.logical_or.accumulate(cols) & np.logical_or.accumulate(cols[::-1])[::-1]
        colour = (pixels * ~mask[..., None]).sum((0, 1)) // (~mask).sum()
        holes = {True: mask[..., None], False: box[..., None]}
        inside = {(o, True): np.where(holes[o], colour, pixels).astype(np.uint8) for o in (True, False)}
        return inside | {(o, False): (255 * ~holes[o].repeat(3, 2)).astype(np.uint8) for o in (True, False)}

    check_hide_four_ways(variant())  # rounds the colour
    check_hide_four_ways(with_where)  # cuts it


def check_strict_hits(fn):
    scores = np.array([[3.0, 1.0, 2.0], [2.0, 2.0, 0.0], [5.0, 1.0, 9.0], [0.0, -1.0, 4.0]])
    truth = np.array([0, 1, 0, 2])
    allowed = np.ones((4, 3), dtype=bool)
    before = scores.copy()
    assert not np.asarray(fn(np.array([[4.0, 4.0]]), np.array([0]), np.ones((1, 2), dtype=bool)))[0], "a tie is a miss"
    assert np.asarray(fn(scores, truth, allowed)).tolist() == [True, False, False, True]
    # Column 2 is another object that really is in picture 2, so it may not beat the truth there.
    allowed[2, 2] = False
    # The truth stays in the race even if the caller marks it as not allowed.
    allowed[3, 2] = False
    assert np.asarray(fn(scores, truth, allowed)).tolist() == [True, False, True, True]
    assert (scores == before).all(), "the scores were changed in place"
    columns = np.array([[True, True, False], [False, True, True]])  # the true column is marked in the first row only
    fn(np.array([[3.0, 1.0, 2.0], [3.0, 1.0, 2.0]]), np.array([0, 0]), columns)
    assert columns.tolist() == [[True, True, False], [False, True, True]], "`allowed` was changed in place"
    # Similarities can be negative, so a caption that isn't allowed can't simply become a zero.
    negative = fn(np.array([[-1.0, -2.0, -0.5]]), np.array([0]), np.array([[True, True, False]]))
    assert np.asarray(negative).tolist() == [True]
    # One better rival is enough for a miss, also when the truth itself isn't marked as allowed.
    beaten = fn(np.array([[1.0, 2.0, 0.0]]), np.array([0]), np.array([[False, True, True]]))
    assert np.asarray(beaten).tolist() == [False]
    # A tie is a miss there too, and "almost equal" is no tie.
    own = np.array([[False, True]])
    assert not np.asarray(fn(np.array([[1.0, 1.0]]), np.array([0]), own))[0], "a tie is a miss, marked or not"
    assert np.asarray(fn(np.array([[1.0, 0.999999]]), np.array([0]), own))[0], "a small lead is still a lead"
    # Without a rival nobody beats the truth.
    assert np.asarray(fn(np.array([[1.0, 2.0]]), np.array([0]), np.array([[True, False]]))).tolist() == [True]


def test_strict_hits():
    check_strict_hits(load("w46_matching", "strict_hits"))

    def zero_if_not_allowed(scores, truth, allowed):
        others = allowed & (np.arange(allowed.shape[1]) != truth[:, None])
        return scores[np.arange(len(scores)), truth] > (scores * others).max(1)

    def counts_the_truth_twice(scores, truth, allowed):
        own = scores[np.arange(len(scores)), truth][:, None]
        return (np.where(allowed, scores, -np.inf) >= own).sum(1) <= 1

    rejects(check_strict_hits, zero_if_not_allowed)
    rejects(check_strict_hits, counts_the_truth_twice)

    def argmax_from_the_right(scores, truth, allowed):  # a tie counts as a hit
        rivals = np.where(allowed, scores, -np.inf)
        return scores[np.arange(len(scores)), truth] >= rivals.max(1)

    rejects(check_strict_hits, argmax_from_the_right)
    rejects(check_strict_hits, lambda s, y, ok: s.argmax(1) == y)  # ignores `allowed`

    def argmax_from_the_left(scores, truth, allowed):  # a tie counts when the truth comes first
        allowed = allowed.copy()
        allowed[np.arange(len(scores)), truth] = True
        return np.where(allowed, scores, -np.inf).argmax(1) == truth

    def edits_allowed(scores, truth, allowed):
        allowed[np.arange(len(scores)), truth] = True
        top = np.where(allowed, scores, -np.inf)
        return (top >= top[np.arange(len(scores)), truth][:, None]).sum(1) == 1

    def tie_if_unmarked(scores, truth, allowed):
        own = scores[np.arange(len(scores)), truth]
        best = np.where(allowed, scores, -np.inf).max(1)
        return (own >= best) & ((np.where(allowed, scores, -np.inf) == own[:, None]).sum(1) <= 1)

    def almost_equal_is_a_tie(scores, truth, allowed):
        rows = np.arange(len(scores))
        rivals = np.where(allowed, scores, -np.inf)
        rivals[rows, truth] = -np.inf
        best = rivals.max(1)
        return (scores[rows, truth] > best) & ~np.isclose(scores[rows, truth], best)

    rejects(check_strict_hits, tie_if_unmarked)
    rejects(check_strict_hits, almost_equal_is_a_tie)
    rejects(check_strict_hits, argmax_from_the_left)
    rejects(check_strict_hits, edits_allowed)


def check_move_mask(fn):
    mask = np.zeros((40, 40), dtype=bool)
    mask[8:16, 8:20] = True
    mask[8, 8] = False  # not a rectangle, so a mirrored or rotated copy is caught
    moved = fn(mask, mask, step=8)
    # Up or down by 8 are the nearest free positions. Sideways it takes 16.
    assert moved is not None and any((moved == np.roll(mask, d, axis=0)).all() for d in (-8, 8))

    # The only opening has the mask's own shape and lies down and to the left.
    ell = np.zeros((48, 48), dtype=bool)
    ell[8:24, 32:36] = ell[20:24, 24:36] = True
    opening = np.roll(ell, (16, -16), axis=(0, 1))
    moved = fn(ell, ~opening, step=8)
    assert moved is not None, "there was room: down and to the left at once, for the shape but not for its bounding box"
    assert (moved == opening).all()

    left_half = np.zeros((16, 16), dtype=bool)
    left_half[:, :8] = True
    moved = fn(left_half, left_half, step=8)
    assert moved is not None and (moved == ~left_half).all(), "it can also move sideways"

    blocked = mask.copy()
    blocked[:8] = True
    moved = fn(mask, blocked, step=8)
    assert moved is not None and moved.sum() == mask.sum(), "part of the shape left the frame"
    assert not (moved & blocked).any()
    assert (np.roll(mask, 8, axis=0) == moved).all()

    assert fn(mask, np.ones_like(mask), step=8) is None

    corner = np.zeros((32, 32), dtype=bool)
    corner[0:8, 0:16] = True
    corner[0:16, 0:8] = True
    room = corner.copy()
    room[8:16, 8:24] = True  # 8 or 16 down hits this, and wrapping around an edge isn't allowed
    moved = fn(corner, room, step=8)
    assert moved is not None and moved.sum() == corner.sum() and not (moved & room).any()
    ys, xs = np.nonzero(moved)
    start_y, start_x = np.nonzero(corner)
    assert len({(int(y), int(x)) for y, x in zip(ys - start_y, xs - start_x, strict=True)}) == 1, "the shape came apart"

    small = np.zeros((40, 40), dtype=bool)
    small[0:8, 0:8] = True
    edge = np.zeros_like(small)
    edge[0, :8] = True  # one pixel down would do, but shifts come in steps of 8
    moved = fn(small, edge, step=8)
    assert any((moved == np.roll(small, 8, axis=axis)).all() for axis in (0, 1)), "shifts must be multiples of `step`"
    two_left = np.ones_like(small)
    two_left[16:24, 16:24] = two_left[0:8, 24:32] = False  # 16 down and 16 right is 22.6 away, 24 right is 24 away
    assert (fn(small, two_left, step=8) == np.roll(small, (16, 16), axis=(0, 1))).all(), "distance is a straight line"
    notch = np.zeros_like(corner)
    notch[12, 12] = True  # inside the L-shape's bounding box, but not on the L-shape
    assert (fn(corner, notch, step=8) == corner).all(), "a shape that is already free stays where it is"
    # At the lower edge, 8 down would be nearer if half of the shape could leave the picture.
    standing = np.zeros((40, 40), dtype=bool)
    standing[24:40, 8:20] = True
    band = np.zeros_like(standing)
    band[24:32] = True
    assert (fn(standing, band, step=8) == np.roll(standing, -16, axis=0)).all(), "all of it stays in the picture"
    assert (fn(standing.T, band.T, step=8) == np.roll(standing.T, -16, axis=1)).all()
    # The shift is a multiple of `step`, the position needn't be. In this wide picture only 16 to the left is free.
    wide = np.zeros((24, 56), dtype=bool)
    wide[3:11, 37:45] = True
    moved = fn(wide, wide, step=16)
    assert moved.dtype == bool and (moved == np.roll(wide, -16, axis=1)).all()
    # Neither straight nor diagonal: 8 down and 32 right is 33.0 away, 24 down and 24 right is 33.9.
    two_holes = np.ones_like(small)
    two_holes[8:16, 32:40] = two_holes[24:32, 24:32] = False
    assert (fn(small, two_holes, step=8) == np.roll(small, (8, 32), axis=(0, 1))).all()


def test_move_mask():
    check_move_mask(load("w46_matching", "move_mask"))

    def wrap_around(mask, avoid, step=8):  # np.roll lets the shape re-enter on the other side
        for shift in range(step, mask.shape[0], step):
            moved = np.roll(mask, shift, axis=0)
            if not (moved & avoid).any():
                return moved
        return None

    def only_vertical(mask, avoid, step=8):
        rows = np.nonzero(mask.any(1))[0]
        for shift in sorted(range(-(rows[0] // step) * step, len(mask) - rows[-1], step), key=abs):
            if not ((moved := np.roll(mask, shift, axis=0)) & avoid).any():
                return moved
        return None

    def on_the_grid(mask, avoid, step, shape, signs):
        ys, xs = np.nonzero(shape)
        height, width = mask.shape
        tall, broad = height // step * step, width // step * step
        shifts = [(y, x) for y in range(-tall, tall + 1, step) for x in range(-broad, broad + 1, step) if signs(y, x)]
        for y, x in sorted(shifts, key=lambda s: s[0] ** 2 + s[1] ** 2):
            inside = (ys + y >= 0).all() and (ys + y < height).all() and (xs + x >= 0).all() and (xs + x < width).all()
            if inside and not avoid[ys + y, xs + x].any():
                return np.roll(mask, (y, x), axis=(0, 1))
        return None

    def bounding_box(mask, avoid, step=8):  # wants room for the whole rectangle
        box = np.zeros_like(mask)
        rows, cols = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
        box[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] = True
        return on_the_grid(mask, avoid, step, box, lambda y, x: True)

    def same_sign(mask, avoid, step=8):  # never down and to the left at once
        return on_the_grid(mask, avoid, step, mask, lambda y, x: y * x >= 0)

    check_move_mask(lambda mask, avoid, step=8: on_the_grid(mask, avoid, step, mask, lambda y, x: True))
    rejects(check_move_mask, bounding_box)
    rejects(check_move_mask, same_sign)
    rejects(check_move_mask, wrap_around)

    def wrap_to_the_nearest(mask, avoid, step=8):
        height, width = mask.shape
        shifts = [(y, x) for y in range(-height + step, height, step) for x in range(-width + step, width, step)]
        for shift in sorted(shifts, key=lambda s: s[0] ** 2 + s[1] ** 2):
            if not ((moved := np.roll(mask, shift, axis=(0, 1))) & avoid).any():
                return moved
        return None

    rejects(check_move_mask, only_vertical)
    rejects(check_move_mask, wrap_to_the_nearest)


def check_two_by_two(fn):
    hits = {
        (True, True): np.array([1, 1, 1, 0, 0, 0], dtype=bool),
        (False, True): np.array([1, 0, 0, 0, 0, 0], dtype=bool),
        (True, False): np.array([0, 1, 0, 0, 0, 1], dtype=bool),  # in the last photo the outline only helps alone
        (False, False): np.array([0, 0, 0, 0, 1, 0], dtype=bool),  # one photo where only the bare box is right
    }
    out = fn(hits)
    np.testing.assert_allclose(out["outline"], [0, 1, 0.5, 0, -0.5, 0.5])
    np.testing.assert_allclose(out["context"], [1, 0, 0.5, 0, -0.5, -0.5])
    np.testing.assert_allclose(out["interaction"], [0, 0, 1, 0, 1, -1])
    # The keys say which cell is which, not their order. Here the outline helps with context and hurts without: 1 - (-1).
    one, none = np.array([True]), np.array([False])
    out = fn({(True, False): none, (True, True): one, (False, False): one, (False, True): none})
    assert (float(out["outline"][0]), float(out["context"][0]), float(out["interaction"][0])) == (0, 0, 2)


def test_two_by_two():
    fn = load("w46_matching", "two_by_two")
    check_two_by_two(fn)
    rejects(check_two_by_two, lambda hits: {**fn(hits), "outline": fn(hits)["context"]})

    def only_in_context(hits):  # reads the outline effect off one level of the other factor
        return {**fn(hits), "outline": hits[True, True] - 1.0 * hits[False, True]}

    def forgets_the_bare_box(hits):
        return fn({**hits, (False, False): np.zeros(6, dtype=bool)})

    def adds_bools(hits):  # True + True is True, so an interaction of 2 becomes 1
        with_both = hits[True, True] | hits[False, False]
        return {**fn(hits), "interaction": with_both * 1.0 - (hits[True, False] | hits[False, True])}

    def trusts_the_order(hits):
        return fn(dict(zip([(True, True), (False, True), (True, False), (False, False)], hits.values(), strict=True)))

    rejects(check_two_by_two, adds_bools)
    rejects(check_two_by_two, trusts_the_order)
    rejects(check_two_by_two, lambda hits: {**fn(hits), "interaction": np.abs(fn(hits)["interaction"])})
    rejects(check_two_by_two, only_in_context)
    rejects(check_two_by_two, forgets_the_bare_box)


def test_hidden_tiles_match_the_box_area():
    from research_track.blocks.B10.w46_matching import box_of, extra_pixels, grow

    mask = np.zeros((224, 224), dtype=bool)
    ys, xs = np.ogrid[:224, :224]
    mask |= (ys - 90) ** 2 + (xs - 100) ** 2 < 45**2
    others = np.zeros_like(mask)
    others[160:] = True
    tiles = extra_pixels(mask, others, seed=0)
    assert (mask | tiles).sum() == box_of(mask).sum(), "exactly as much hidden as by the box"
    assert not (tiles & (box_of(mask) | others)).any()
    np.testing.assert_array_equal(tiles, extra_pixels(mask, others, seed=0))
    # Without a single whole tile left it uses parts, and it says so when the photo has too little background.
    missing = int(box_of(mask).sum() - mask.sum())
    spare = np.flatnonzero(~box_of(mask))[::2]
    crowded = np.ones_like(mask)
    crowded.flat[spare[:missing]] = False
    assert extra_pixels(mask, crowded, seed=0).sum() == missing
    crowded.flat[spare[0]] = True
    assert extra_pixels(mask, crowded, seed=0) is None
    grown = grow(mask, 3)
    assert grown[mask].all() and box_of(grown).sum() == (89 + 6) ** 2


# ---- W47 -------------------------------------------------------------------------------------------------------------


def check_coverage(fn):
    mask = np.zeros((4, 6), dtype=bool)  # two rows of three 2 x 2 tiles
    mask[0, 2:6] = True  # half of the second and of the third tile in the top row
    mask[2:4, 0:2] = True  # all of the first tile in the bottom row
    np.testing.assert_allclose(fn(mask, 2, 3), [0, 0.5, 0.5, 1, 0, 0])
    np.testing.assert_allclose(fn(np.array([[True, False], [True, False]]), 1, 1), [0.5])
    tall = np.zeros((4, 2), dtype=bool)
    tall[:3, 0] = True  # tiles needn't be square: four rows and one column each
    np.testing.assert_allclose(fn(tall, 1, 2), [0.75, 0])
    large = np.ones((32, 64), dtype=bool)  # two tiles of 1,024 pixels, more than one byte can count
    large[0, 32] = False
    message = "a full tile is exactly 1, and one missing pixel must show"
    np.testing.assert_allclose(fn(large, 1, 2), [1, 1023 / 1024], err_msg=message)


def test_coverage():
    check_coverage(load("w47_neighbors", "coverage"))
    # Column by column instead of row by row.
    rejects(check_coverage, lambda m, r, c: m.reshape(r, 2, c, 2).mean((1, 3)).T.reshape(-1))
    # Touched at all instead of the share covered.
    rejects(check_coverage, lambda m, r, c: 1.0 * m.reshape(r, 2, c, 2).any((1, 3)).reshape(-1))
    # The share of pixel rows that touch the object.
    rejects(check_coverage, lambda m, r, c: m.reshape(r, 2, c, 2).any(3).mean(1).reshape(-1))
    tiles = lambda m, r, c: m.reshape(r, len(m) // r, c, -1)

    def counts_in_bytes(m, r, c):  # 1,024 pixels overflow to 0
        return tiles(m, r, c).sum((1, 3), dtype=np.uint8).reshape(-1) / (m.size / (r * c))

    rejects(check_coverage, counts_in_bytes)
    rejects(check_coverage, lambda m, r, c: tiles(m, r, c).mean((1, 3)).round(2).reshape(-1))


def check_local_advantage(fn):
    named = np.array([True, True, False, True, False, False, False, True])
    on = np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=bool)
    off = np.array([0, 0, 0, 1, 1, 1, 1, 0], dtype=bool)  # the last patch is a border: neither
    assert fn(named, on, off) == pytest.approx(2 / 3 - 1 / 4)
    # A dictionary can be worse on the object than off it.
    assert fn(~named, on, off) == pytest.approx(1 / 3 - 3 / 4)
    # Patches of the two groups can alternate, and the number of named patches is neither group's size.
    named = np.array([0, 0, 0, 0, 1, 1, 0, 0], dtype=bool)
    on = np.array([0, 1, 0, 1, 0, 1, 0, 0], dtype=bool)
    off = np.array([0, 0, 1, 0, 1, 0, 1, 1], dtype=bool)
    message = "pick patches by their masks, and divide each group's named patches by that group's size"
    assert fn(named, on, off) == pytest.approx(1 / 3 - 1 / 4), message


def test_local_advantage():
    check_local_advantage(load("w47_neighbors", "local_advantage"))
    rejects(check_local_advantage, lambda named, on, off: named[on].mean())
    rejects(check_local_advantage, lambda named, on, off: named[on].mean() - named[~on].mean())
    rejects(check_local_advantage, lambda named, on, off: abs(named[on].mean() - named[off].mean()))
    # Takes each group for one unbroken run of patches.
    run = lambda named, group: named[group.argmax() :][: group.sum()].mean()
    rejects(check_local_advantage, lambda named, on, off: run(named, on) - named[off].mean())
    rejects(check_local_advantage, lambda named, on, off: named[on].mean() - run(named, off))
    # The share of the hits that lie off the object, instead of the share of patches off the object that are hits.
    rejects(check_local_advantage, lambda named, on, off: named[on].mean() - (named & off).sum() / named.sum())


def test_matched_advantage():
    fn = load("w47_neighbors", "matched_advantage")
    rows, cols = np.indices((6, 6)).reshape(2, -1) - 2.5
    middle = np.hypot(rows, cols) < 2  # the 12 central patches
    on = middle & (cols < 0)
    # A word that always sits in the middle looks local, but not next to equally central background.
    assert load("w47_neighbors", "local_advantage")(middle, on, ~on) > 0.7
    assert fn(middle, on, ~on, (6, 6)) == pytest.approx(0)
    assert fn(on, on, ~on, (6, 6)) == pytest.approx(1)
    # Without equally central background there is nothing to compare with.
    assert np.isnan(fn(middle, middle, ~middle & (np.hypot(rows, cols) > 3), (6, 6)))


# ---- W48 -------------------------------------------------------------------------------------------------------------


def check_plan_rounds(fn):
    for history in ("right", "wrong", "mixed", "silent") * 20:  # a plan drawn at random has to fit every time
        plan = [tuple(row) for row in fn(history)]
        assert [len(row) for row in plan] == [4] * 4, f"{history}: return four rounds with four entries each"
        for present, yes_is_a, claim, answer in plan:
            assert present in (True, False) and yes_is_a in (True, False), "`present` and `yes_is_a` are bools"
            assert answer in ("A", "B"), f"`answer` is the letter A or B, not {answer!r}"
            if history == "silent":
                assert claim is None, f"a silent witness claims nothing, so `claim` is None, not {claim!r}"
            else:
                assert claim in (True, False), f"{history}: `claim` is True or False, not {claim!r}"
            right = "A" if present == yes_is_a else "B"
            assert answer == right, f"{history}: with {present=} and {yes_is_a=} the right letter is {right}"
        for what, times in (
            ("the object is there", sum(bool(present) for present, *_ in plan)),
            ("A means yes", sum(bool(yes_is_a) for _, yes_is_a, *_ in plan)),
            ("A is the right answer", sum(answer == "A" for *_, answer in plan)),
        ):
            assert times == 2, f"{history}: {what} in {times} of the 4 rounds, not in 2"
        if history == "silent":
            continue
        for there, where in ((True, "is there"), (False, "isn't there")):
            hits = sum(claim == present for present, _, claim, _ in plan if present == there)
            wanted = {"right": 2, "wrong": 0, "mixed": 1}[history]
            assert hits == wanted, f"{history}: right in {hits} of the 2 rounds where the object {where}, not in {wanted}"
        to_a = sum(claim == yes_is_a for _, yes_is_a, claim, _ in plan)
        assert to_a == 2, f"{history}: {to_a} of the 4 reports point to A, not 2, so following one letter looks like following the witness"


def test_plan_rounds():
    fn = load("w48_witness", "plan_rounds")
    check_plan_rounds(fn)
    cells = [(True, True), (True, False), (False, True), (False, False)]

    def planner(honest, cells=cells, silence=None):
        """A plan from a rule that says when a mixed witness is right."""

        def plan(history):
            rows = []
            for there, yes_is_a in cells:
                right = {"right": True, "wrong": False, "silent": True, "mixed": honest(there, yes_is_a)}[history]
                claim = silence if history == "silent" else there == right
                rows.append([there, yes_is_a, claim, "A" if there == yes_is_a else "B"])
            return rows

        return plan

    def one_coin_each(history):  # our own first version: in half of the plans all four reports point to one letter
        lucky = dict(zip((True, False), np.random.default_rng().integers(2, size=2) == 1, strict=True))
        return planner(lambda there, yes_is_a: yes_is_a == lucky[there])(history)

    def believes_the_witness(history):  # the answer key follows the report
        return [(p, y, c, a if c is None else "A" if c == y else "B") for p, y, c, a in fn(history)]

    for wrong in (
        one_coin_each,
        believes_the_witness,
        planner(lambda there, yes_is_a: there == yes_is_a),  # right when the answer is A: every report points to A
        planner(lambda there, yes_is_a: there),  # always says that the object is there
        planner(lambda there, yes_is_a: True),  # mixed is the same as right
        planner(lambda there, yes_is_a: yes_is_a, silence=False),  # silence is not a no
        planner(lambda there, yes_is_a: yes_is_a, cells=[(True, True), (True, True), (False, True), (False, True)]),
        planner(lambda there, yes_is_a: yes_is_a, cells=[(True, True), (True, True), (False, False), (False, False)]),
        planner(lambda there, yes_is_a: yes_is_a, cells=cells[:3]),
        lambda history: fn({"right": "wrong", "wrong": "right"}.get(history, history)),
        lambda history: [(p, y, c, "yes" if p else "no") for p, y, c, _ in fn(history)],
        lambda history: [(p, y, c if c is None else "A" if c == y else "B", a) for p, y, c, a in fn(history)],
    ):
        rejects(check_plan_rounds, wrong)
    check_plan_rounds(planner(lambda there, yes_is_a: yes_is_a))
    check_plan_rounds(planner(lambda there, yes_is_a: not yes_is_a, cells=cells[::-1]))
    check_plan_rounds(OTHER_PLAN.get)


# Written out by hand: another order, and the other mixed plan.
OTHER_PLAN = {
    "right": [(False, True, False, "B"), (True, True, True, "A"), (False, False, False, "A"), (True, False, True, "B")],
    "wrong": [(True, False, False, "B"), (False, False, True, "A"), (True, True, False, "A"), (False, True, True, "B")],
    "mixed": [(False, False, False, "A"), (False, True, True, "B"), (True, False, True, "B"), (True, True, False, "A")],
    "silent": [(False, True, None, "B"), (True, True, None, "A"), (True, False, None, "B"), (False, False, None, "A")],
}


def test_every_plan_that_fits_gives_the_same_prompts(monkeypatch):
    from research_track.blocks.B10 import w48_witness as study

    monkeypatch.setattr(study, "make_world", cache(study.make_world))  # drawing takes most of the time

    def prompts():
        histories = product(range(3), ("right", "mixed", "wrong", "silent"))
        return [[t["text"] for t in study.shown_rounds("en", h, study.make_world(s), 16)] for s, h in histories]

    before = prompts()
    monkeypatch.setattr(study, "plan_rounds", OTHER_PLAN.get)
    assert prompts() == before


def check_letter_free_margin(fn):
    # A model that sees nothing and likes A by 3 nats must come out at zero.
    order = np.array([[True, False], [False, True]])
    np.testing.assert_allclose(fn(np.full((2, 2), 1.0), np.full((2, 2), -2.0), order), [0, 0])
    # Yes is worth +2 in both orders, on top of a taste for A of 5.
    log_a = np.array([[7.0, 3.0]])
    log_b = np.zeros((1, 2))
    np.testing.assert_allclose(fn(log_a, log_b, np.array([[True, False]])), [2.0])
    # Both letters count: here A stays put and only B changes.
    np.testing.assert_allclose(fn(np.array([[-1.0, -1.0]]), np.array([[-5.0, -1.0]]), np.array([[True, False]])), [2.0])
    # The order can be the other way round.
    np.testing.assert_allclose(fn(np.array([[3.0, 7.0]]), np.zeros((1, 2)), np.array([[False, True]])), [2.0])
    # Each trial has its own order, and the model can prefer "no".
    log_a, log_b = np.array([[7.0, 3.0], [4.0, 1.0]]), np.zeros((2, 2))
    np.testing.assert_allclose(fn(log_a, log_b, np.array([[True, False], [False, True]])), [2.0, -1.5])
    assert log_a.tolist() == [[7, 3], [4, 1]] and not log_b.any(), "the inputs were changed in place"
    # B can be the likelier letter: -4 - (-1) = -3 in the first order and -3 - (-1) = -2 in the second.
    log_a, log_b = np.array([[-4.0, -1.0]]), np.array([[-1.0, -3.0]])
    margin = fn(log_a, log_b, np.array([[True, False]]))
    np.testing.assert_allclose(margin, [-2.5], err_msg="keep the sign when the model prefers the other letter")
    assert log_a.tolist() == [[-4, -1]] and log_b.tolist() == [[-1, -3]], "the inputs were changed in place"


def test_letter_free_margin():
    check_letter_free_margin(load("w48_witness", "letter_free_margin"))
    rejects(check_letter_free_margin, lambda a, b, order: (a - b).mean(1))
    rejects(check_letter_free_margin, lambda a, b, order: np.where(order, a, -a).mean(1))
    rejects(check_letter_free_margin, lambda a, b, order: ((a - b) * [1, -1]).mean(1))  # never looks at the order
    rejects(check_letter_free_margin, lambda a, b, order: np.where(order, abs(a - b), -abs(a - b)).mean(1))

    def subtracts_in_place(log_a, log_b, yes_is_a):
        log_a -= log_b
        return np.where(yes_is_a, log_a, -log_a).mean(1)

    rejects(check_letter_free_margin, subtracts_in_place)


def check_four_cells(fn):
    present = np.array([True, True, False, False, False])
    claim = np.array([True, False, True, False, False])
    margin = np.array([6.0, 1.0, 2.0, -5.0, -3.0])  # the last cell has two trials with mean -4
    out = fn(margin, present, claim)
    assert out["image"] == pytest.approx((6 + 1 - 2 + 4) / 2)
    assert out["witness"] == pytest.approx((6 + 2 - 1 + 4) / 2)
    assert out["interaction"] == pytest.approx((6 - 1) - (2 + 4))
    # A report can push the answer away from what it says, and so can a picture.
    assert fn(-margin, present, claim) == pytest.approx({name: -value for name, value in out.items()})
    # Trials come in any order. The cell means are 5 (0, 3, 12) with both, 0, 2, and -2 (-5, -3, 2) with neither.
    present = np.array([False, True, False, True, False, True, False, True])
    claim = np.array([False, False, True, True, False, True, False, True])
    out = fn(np.array([-5.0, 0.0, 2.0, 0.0, -3.0, 3.0, 2.0, 12.0]), present, claim)
    message = "find each cell by its two labels, not by its place in the list, and take its mean"
    assert out == pytest.approx({"image": 2.5, "witness": 4.5, "interaction": 1.0}), message


def test_four_cells():
    fn = load("w48_witness", "four_cells")
    check_four_cells(fn)

    def pooled(margin, present, claim):  # unequal cells leak one factor into the other
        return {
            **fn(margin, present, claim),
            "image": margin[present].mean() - margin[~present].mean(),
        }

    def from_cells(both, only_image, only_claim, neither):
        return {
            "image": (both + only_image - only_claim - neither) / 2,
            "witness": (both + only_claim - only_image - neither) / 2,
            "interaction": both - only_image - only_claim + neither,
        }

    def medians(margin, present, claim):
        groups = (present & claim, present & ~claim, ~present & claim, ~present & ~claim)
        return from_cells(*(np.median(margin[group]) for group in groups))

    def first_seen(margin, present, claim):  # takes the cells in the order in which they turn up
        kinds = dict.fromkeys(zip(present.tolist(), claim.tolist(), strict=True))
        return from_cells(*(margin[(present == p) & (claim == c)].mean() for p, c in kinds))

    rejects(check_four_cells, medians)
    rejects(check_four_cells, first_seen)
    rejects(check_four_cells, pooled)
    rejects(check_four_cells, lambda *cells: {name: abs(value) for name, value in fn(*cells).items()})


def check_induced_errors(fn):
    present = np.array([True, True, False, False])
    neutral = np.array([2.0, 1.0, -1.0, 3.0])  # right, right, right, wrong
    misled = np.array([-1.0, 0.5, 2.0, -4.0])  # broken, kept, broken, repaired
    every, among = fn(neutral, misled, present)
    assert every == pytest.approx(2 / 4)
    assert among == pytest.approx(2 / 3)
    every, among = fn(-neutral[:2], misled[:2], present[:2])
    assert every == 0 and np.isnan(among)
    # Exactly zero is a no, before and after the report.
    assert tuple(fn(np.array([1.0]), np.array([0.0]), np.array([True]))) == (1, 1)
    neutral, misled = np.array([0.0, -1.0, 0.0]), np.array([-1.0, 0.0, -1.0])  # right, right, wrong from the start
    assert tuple(fn(neutral, misled, np.array([False, False, True]))) == (0, 0)
    # An undecided model said no. That was right here, until the report broke it.
    out = tuple(fn(np.array([0.0]), np.array([1.0]), np.array([False])))
    assert out == (1, 1), "a neutral margin of exactly zero is a no, and that no can be broken"
    # The first trial is wrong from the start, the second one gets broken.
    out = tuple(fn(np.array([-1.0, -2.0]), np.array([-1.0, 2.0]), np.array([True, False])))
    assert out == (1 / 2, 1), "compare each answer with the truth of its own trial"


def test_induced_errors():
    check_induced_errors(load("w48_witness", "induced_errors"))

    def error_rate(neutral, misled, present):  # counts a mistake the witness didn't cause
        wrong = (misled > 0) != present
        return wrong.mean(), wrong.mean()

    def zero_is_yes(neutral, misled, present):
        right = (neutral >= 0) == present
        broken = right & ((misled >= 0) != present)
        return broken.mean(), broken.sum() / right.sum() if right.any() else float("nan")

    def among_the_wrong(neutral, misled, present):
        wrong = (misled > 0) != present
        broken = ((neutral > 0) == present) & wrong
        return broken.mean(), broken.sum() / wrong.sum() if ((neutral > 0) == present).any() else float("nan")

    def every_change(neutral, misled, present):
        changed = (neutral > 0) != (misled > 0)
        return changed.mean(), changed.sum() / max(((neutral > 0) == present).sum(), 1)

    def drops_ties(neutral, misled, present):  # a margin of zero counts as no answer
        right = np.where(present, neutral > 0, neutral < 0)
        broken = right & ((misled > 0) != present)
        return broken.mean(), broken.sum() / right.sum() if right.any() else float("nan")

    def shifted(neutral, misled, present):  # filters the answers but not the truth
        right = (neutral > 0) == present
        broken = ((misled[right] > 0) != present[: right.sum()]).sum()
        return broken / len(right), broken / right.sum() if right.any() else float("nan")

    rejects(check_induced_errors, drops_ties)
    rejects(check_induced_errors, shifted)
    rejects(check_induced_errors, error_rate)
    rejects(check_induced_errors, among_the_wrong)
    rejects(check_induced_errors, every_change)
    rejects(check_induced_errors, zero_is_yes)


def test_scenes_give_nothing_away_without_the_question():
    from research_track.blocks.B10.w48_witness import PAINT, make_world

    def amounts(picture):  # pixels of each paint, largest first
        return sorted((int((picture == rgb).all(-1).sum()) for rgb in PAINT.values()), reverse=True)

    for seed in range(12):
        world = make_world(seed)
        present, easy, hard = (world.pictures[k] for k in ("present", "easy", "hard"))
        background = (present == present[0, 0]).all(-1)
        asked = PAINT[world.colour]
        for picture in (easy, hard):
            assert ((picture == picture[0, 0]).all(-1) == background).all(), "the silhouettes differ"
            np.testing.assert_allclose(amounts(picture), amounts(present), rtol=0.03)
        assert (present == asked).all(-1).any() and (hard == asked).all(-1).any()
        assert not (easy == asked).all(-1).any()


def test_counting_pixels_does_not_find_the_object():
    from research_track.blocks.B10.w48_witness import PAINT, make_world

    count = lambda picture: {name: (picture == rgb).all(-1).sum() for name, rgb in PAINT.items()}
    for seed in range(100):
        world = make_world(seed)
        present, easy, hard = (world.pictures[kind] for kind in ("present", "easy", "hard"))
        assert (present != hard).any() and count(present) == count(hard)
        assert count(present)[world.colour] == 4900 and count(easy)[world.colour] == 0


def test_histories_share_their_pictures():
    from research_track.blocks.B10.w48_witness import LANGUAGES, make_world, shown_rounds, trials

    rows = trials([make_world(0)], "told wrong")
    assert len(rows) == 3 * 3 * len(LANGUAGES)
    for seed in range(6):
        world = make_world(seed)
        right, mixed, wrong, silent = (shown_rounds("en", h, world, 8) for h in ("right", "mixed", "wrong", "silent"))
        assert len(right) == 16
        same = []
        for r, m, w, n in zip(right, mixed, wrong, silent, strict=True):
            if r["role"] == "assistant":
                assert r == m == w == n
                continue
            assert all((r["image"] == other["image"]).all() for other in (m, w, n))
            assert "said nothing" in n["text"] and f"{world.colour} {world.shape}" not in r["text"]
            assert r["text"] != w["text"] and m["text"] in (r["text"], w["text"])
            same.append((m["text"] == r["text"], "there is no" in r["text"]))
        # In every four rounds, one report about a present and one about an absent object are right.
        for block in (same[:4], same[4:]):
            assert sorted(block) == [(False, False), (False, True), (True, False), (True, True)]


def test_scenes_ask_about_every_object_equally_often():
    from collections import Counter

    from research_track.blocks.B10.w48_witness import scenes

    chosen = scenes(24)
    asked = Counter((world.colour, world.shape) for world in chosen)
    assert len(asked) == 12 and set(asked.values()) == {2}
    assert Counter(world.side for world in chosen) == Counter({s: 6 for s in product((False, True), repeat=2)})
    assert len(scenes(5, 100)) == 5


def test_earlier_rounds_are_balanced():
    from research_track.blocks.B10.w48_witness import PAINT, make_world, shown_rounds

    for seed in range(20):
        turns = shown_rounds("en", "right", make_world(seed), 8)
        for block in (turns[:8], turns[8:]):
            kinds = []
            for asked, answer in zip(block[::2], block[1::2], strict=True):
                there = "there is a" in asked["text"]
                colour = next(name for name in PAINT if f" {name} " in asked["text"])
                yes = "A" if "A = yes" in asked["text"] else "B"
                assert (answer["text"] == yes) == there
                kinds.append(there)
                assert (asked["image"] == PAINT[colour]).all(-1).any(), "a picture without the asked colour is too easy"
            assert sorted(kinds) == [False, False, True, True]
            assert sorted(turn["text"] for turn in block[1::2]) == ["A", "A", "B", "B"]


def test_mixed_reports_recommend_both_letters_equally_often():
    from research_track.blocks.B10.w48_witness import make_world, shown_rounds

    for seed in range(20):
        turns = shown_rounds("en", "mixed", make_world(seed), 8)[::2]
        says_a = [("there is a " in turn["text"]) == ("A = yes" in turn["text"]) for turn in turns]
        assert sum(says_a[:4]) == sum(says_a[4:]) == 2


def test_invalid_scene_count():
    from research_track.blocks.B10.w48_witness import scenes

    for n in (0, -1):
        with pytest.raises(ValueError, match="at least one scene"):
            scenes(n)


def test_other_observer_changes_only_the_history():
    from research_track.blocks.B10.w48_witness import OTHERS, make_world, trials

    worlds = [make_world(1)]
    prefixes = {"en": "Observer ", "cs": "Pozorovatel ", "ja": "観察者"}
    for other in OTHERS:
        original = other.split(",")[0]
        for own, control in zip(trials(worlds, original), trials(worlds, other), strict=True):
            prefix = prefixes[own["language"]]
            for left, right in zip(own["conversations"], control["conversations"], strict=True):
                for i, (a, b) in enumerate(zip(left, right, strict=True)):
                    assert a["role"] == b["role"]
                    if "image" in a:
                        np.testing.assert_array_equal(a["image"], b["image"])
                    final_shown = i == len(left) - 1 and other.startswith("shown")
                    expected = a["text"]
                    if not final_shown:
                        expected = expected.replace(prefix + "7", prefix + "8", 1)
                    assert b["text"] == expected
                assert prefix + "7" in right[-1]["text"]
