"""Small procedural clips for the VideoMAE order lab. CPU, NumPy, no downloads."""
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PRIMARY = 24
PROBES = (1, 8, 15, 22)
CONDITIONS = ("I", "S", "B", "R")
CONTROLS = ("still", "pulse", "held", "palindrome", "one_pixel_shift")
PANEL = list(product(("disk", "square"), ("teal", "amber"), (4, 8, 12), (-3, 3)))
CASES = PRIMARY + len(CONTROLS) + len(PROBES)
COLORS = {"teal": (25, 177, 174), "amber": (246, 165, 44)}
BASE = (49, 56, 76)


def case(i):
    """Return shape, color, and a 16 × 2 array of (row,column) centers."""
    if not 0 <= i < CASES:
        raise IndexError(i)
    t = np.arange(16)
    if i < PRIMARY or i >= PRIMARY + len(CONTROLS):
        horizontal = i >= PRIMARY
        k = PROBES[i - PRIMARY - len(CONTROLS)] if horizontal else i
        shape, color, speed, offset = PANEL[k]
        moving = 112 + offset + speed * (2*t - 15)//2
        fixed = np.full(16, 112 + offset)
        coords = np.stack((fixed, moving) if horizontal else (moving, fixed), axis=1)
    else:
        shape, color = "disk", "teal"
        path = 56 + 16*np.minimum(t, 15-t)
        shifts = {
            "still": np.full(16, 112),
            "pulse": np.where(t % 2, 136, 88),
            "held": 56 + 16*(t//2),
            "palindrome": path,
            "one_pixel_shift": path + (t == 15),
        }
        moving = shifts[CONTROLS[i - PRIMARY]]
        coords = np.stack((moving, np.full(16, 112)), axis=1)
    return shape, color, coords


def clip(i):
    """Uncompressed T × H × W × RGB byte array. Edges are hard and unclipped."""
    shape, color, coords = case(i)
    y, x = np.indices((31,31)) - 15
    mask = x*x + y*y <= 225 if shape == "disk" else np.ones_like(y, bool)
    out = np.empty((16,224,224,3), dtype=np.uint8)
    out[:] = BASE
    for image, (row,col) in zip(out, coords, strict=True):
        if not (15 <= row < 209 and 15 <= col < 209):
            raise ValueError("Clipping the sprite changes the intended control")
        image[row-15:row+16,col-15:col+16][mask] = COLORS[color]
    return out


def digest(frames):
    """Return the SHA-256 digest of raw array values as 32 bytes."""
    return np.frombuffer(sha256(np.ascontiguousarray(frames).tobytes()).digest(), np.uint8)


def load(path=HERE/"evidence.npz"):
    """Read only numeric arrays. See README for the full indexing contract."""
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)
