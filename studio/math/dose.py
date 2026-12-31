"""W14 · How many edits fit in 600 settings? Python 3.10+, standard library.

The default mode prints a problem. The other modes contain worked results.
No network access, model or external libraries are needed. Optional verification
accepts local copies of the three exact original Figure 5 PNGs named below.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import struct
import zlib
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

# Visual Sparse Steering, v3, Eqs. 1–3 and Figure 5. Original panels in order:
# https://arxiv.org/html/2506.01247v3/x8.png
# https://arxiv.org/html/2506.01247v3/x9.png
# https://arxiv.org/html/2506.01247v3/x10.png
PANELS = ("CIFAR-100", "CUB-200", "Tiny-ImageNet")
SHA256 = (
    "58d9a516850321299ef9e0074aa83e06e6c647231b5dfbe87973fa19b1eca37c",
    "a38d7f3a54f6554583428ebf3eceff644c8b47124ceec0687977d8ffb8a41d65",
    "591cc2c270c659bc8191e955a8fad373514a6935da5ba65d2740c27c7bdbc3dd",
)
# One byte identifies an RGB equivalence class WITHIN its panel. It is not
# an accuracy or a color intensity. Classes are numbered by first appearance,
# going left to right with gamma increasing from 1.1 at the bottom to 3.0.
LABELS = (
    bytes.fromhex(
        "000102030405060708090a0b0c0d0d0e0f1010111213141516171818191a"
        "01030507090b0d0e1011131517181a1b1c1d1d1e1f202122232425262728"
        "0205080b0d101215181a1b1d291f2a222b252c282d2e2f30313131323333"
        "03070b0e1115181b1d1e2022242628343530313632333738393a3a393b39"
        "04090d11161a3c1e2a233d283e3f3136403338393a41393940423b3b4032"
        "050b10151a1d1f2225282e3031323338423a393933414333324445464435"
        "060d12183c1f47262d3f363240383a393933433b37304546444835462f46"
        "070e151b1e222634303633383a3939383b3336484644484835452e493e27"
        "0810181d2a252d303133393a3b333b33364545353548452e492d4a272c4b"
        "09111a1e23283f3633394139423b32484435353546493e274c2c4b2b2b22"
        "0a131b203d2e363339413b413330454448482f493e4a4a4b254d22474e4f"
        "0b151d22283032383a394133444635482f2e3427274b4d502251521d3c53"
        "0c1729243e31403a3b42334444482f452e2d272c4b4d545152555656531b"
        "0d181f263f323839333b30464846464957274b2b23474e1d56565358595a"
        "0d1a2a2831333a393b3245352f4649274a4b4d224e4f5b535c1b595a5d5a"
        "0e1b223436383938334844484549274a2c50224e1d1c5c531a5d5d5d5e5e"
        "0f1c2b354042393b3644482f2e574a2c2b54525b535c58195e5a5e5e5f60"
        "101d2530333a33334535482e2d274b5054523c535361625d5a5e63646566"
        "101d2c313839433645352f34274b4d22523c535361625a5e5e5f67681269"
        "111e283639393b48353549272c2b224e5b53531a5a5e635e6a6b666c100f"
    ),
    bytes.fromhex(
        "000102030405050607080608090a0a0b0c0d0b0e09090e0b0c0c0e0c0e0b"
        "0103050608080a0b0d0e090b0c0c0b0c0e0e0e0c0b0e0f07071010060403"
        "020507080a0d090b0e0b090e0c0b11070710050312011314151617181919"
        "0306080b0e0b0c0c0e0c0e071006031200141a1b181c1d1e1f2020212223"
        "04080a0e0c0b0e0c110724030225151b26191d1f272829232a2b2c2d2e2f"
        "05080d0b0b0e0b07100301141618191e272030232a3132332f3435363738"
        "050a090c0e0b070612251b181c3927213a2a3b2d3c343d36373e3f404142"
        "060b0b0c0c070612141b1c1e202123432c33443d36374546474248494a4b"
        "070d0e0e1110121417194c204d2a2c334e354f383f47504851524b535455"
        "080e0b0c0703251b191f28232b2d2f3d4f3846474249564b4b5455575859"
        "0609090e24011b1c4c2823315a3436373f474249564b5b5c5d5e595f6061"
        "080b0e070314181e20233133343638466248634b535c5764596566676869"
        "090c0c1002161c204d2b5a346a3e6b4249526c54575e59656d67686e6f70"
        "0a0c0b06251839212a2d34363e4042496c537157725f6667686e6f737475"
        "0a0b1103151927232c2f36386b42514b5b555e597661776978707475797a"
        "0b0c07121b1e2143333d374642494b5455647b7c6768787d7e7f807a8182"
        "0c0e070026273a2c4e4f3f62496c5b55587b668369787384757985868788"
        "0d0e101419202a3335384748525355647b6677696f898a807a8b8288888c"
        "0b0e051a1d303b444f4642636c715e7b6677696f7e8d7981868e8f909192"
        "0e0c031b1f232d3d3847494b5457597c83696f7e757981828f938c949295"
    ),
    bytes.fromhex(
        "00010203040506070809090a0a0b0c0c0d0e0f0f0f0f0e0f10101110100f"
        "01030507090a0b0c0e0f0f0f10100f10101111110f0e0d0d0d0d0d0d0b0a"
        "0205080a0c0e0f0f110f1011110f0f0d0c0d0c0a120a1208050513030301"
        "03070a0c0f0f101011110e0d0d0d0a121208050403140015161718191a1b"
        "04090c0f100f11110f0d0d0a1212050403011c161d1e1a1b1f2021222324"
        "050a0e0f0f110f0d0d0a0a08050301152518261b27202829242a2b2c2d2e"
        "060b0f10110f0d0d12120503002f1d191b273022312a2b2c2d3233343536"
        "070c0f10110d0d120804141517191b373829392b2c3a3b3c3d3e3f404142"
        "080e11110f0d12081301161843272129442b452e33463e3f4748494a4b4c"
        "090f0f110d0a120401161e1b2022242b4d2e4e3d364f504251524c535455"
        "090f100e0d0a0514161e5620292a573a5846364f41595a5b5c5d5e5f6061"
        "0a0f110d0a080315181b20292a2c2e3c623f63424a5b646555666768696a"
        "0a10110d120500174320292a4d326b3e4f486c526d5d5566676e6f707172"
        "0b100f0d12032f1927222a2c32343640734a7453755f7668697071777879"
        "0c0f0f0a05011d1b2124572e6b3647427a4c7b557c617d6a7e727f798081"
        "0c100d1204151937292b3a3c3e4042826d658360686f848586878881898a"
        "0d100c1203251b38444d58624f737a6d545f678b8c8d778e8f9091929394"
        "0e110d08011827292b2e463f484a4c655f678b6a7195878881969798999a"
        "0f110c051c263039454e36636c747b83678b9b9c95799d919e939fa0a1a2"
        "0f110a04161b222b2e3d4f42525355608b6a9c86799d918aa3999aa4a5a6"
    ),
)

Cell = tuple[int, int]
Vector = tuple[Fraction, Fraction]
CELLS = [(i, j) for j in range(1, 21) for i in range(1, 31)]


def group(shift: int) -> dict[int, list[int]]:
    """Each entry contains indices into CELLS. Use 0 for dose and 10 for the product."""
    buckets: dict[int, list[int]] = defaultdict(list)
    for index, (i, j) in enumerate(CELLS):
        buckets[i * (j + shift)].append(index)
    return buckets


def stats(shift: int) -> tuple[int, int, int, list[int]]:
    buckets = group(shift)
    repeated = [g for g in buckets.values() if len(g) > 1]
    matches = [sum(len({labels[idx] for idx in g}) == 1 for g in repeated) for labels in LABELS]
    return len(buckets), len(repeated), sum(map(len, repeated)), matches


def edited(i: int, j: int, error: Fraction) -> Vector:
    """Direct affine calculation. x=(2,1), b=(2,0), Wc=(error,1)."""
    lam, gamma = Fraction(i, 10), 1 + Fraction(j, 10)
    dc = (error + 2, Fraction(1))
    scaled = (gamma * error + 2, gamma)
    return 2 + lam * (scaled[0] - dc[0]), 1 + lam * (scaled[1] - dc[1])


def same_direction(u: Vector, v: Vector) -> bool:
    """Positive multiples alone give the same result after length restoration."""
    return u[0] * v[1] == u[1] * v[0] and u[0] * v[0] + u[1] * v[1] > 0


def length_restored(v: Vector) -> tuple[float, float]:
    scale = math.sqrt(5) / math.hypot(*v)
    return scale * float(v[0]), scale * float(v[1])


def check() -> None:
    if not __debug__:
        raise SystemExit("Run --check without -O so the assertions execute.")
    assert len(set(CELLS)) == 600 and all(len(labels) == 600 for labels in LABELS)
    assert stats(0) == (255, 160, 505, [160, 160, 160])
    assert stats(10) == (296, 207, 511, [5, 2, 0])
    assert [CELLS[k] for k in group(0)[105]] == [(21, 5), (15, 7), (7, 15)]
    assert [CELLS[k] for k in group(10)[315]] == [(21, 5), (15, 11)]
    for error in (Fraction(-1), Fraction(0), Fraction(1)):
        directions = set()
        for i, j in CELLS:
            full = edited(i, j, error)
            alpha = Fraction(i * j, 100)
            beta = alpha / (1 + alpha)
            reduced = (2 - 2 * beta + beta * error, Fraction(1))
            assert same_direction(full, reduced)
            assert math.isclose(math.hypot(*length_restored(full)), math.sqrt(5))
            directions.add(full[0] / full[1])
        # These particular toy edits have 255 directions. Other inputs can have fewer.
        assert len(directions) == 255
        first = edited(20, 5, error)
        assert first == edited(10, 10, error)
        assert not same_direction(first, edited(15, 10, error))
        assert same_direction(first, (Fraction(1), Fraction(1))) == (error == 0)
    # When Wc is parallel to x (error=2 here), all 600 settings have one direction.
    assert all(
        same_direction(edited(i, j, Fraction(2)), (Fraction(2), Fraction(1))) for i, j in CELLS
    )
    print("Passed. Affine edits, normalization, 600 settings and three sets of 600 color labels.")


def panel_labels(data: bytes, panel: int) -> bytes:
    """Recover equality classes directly from one known non-interlaced RGBA16 PNG.

    Only the three hash-pinned files are supported. Decode one scanline at
    a time and retain just the 9 by 9 interior samples, without image libraries.
    """
    if hashlib.sha256(data).hexdigest() != SHA256[panel]:
        raise ValueError(f"{PANELS[panel]} needs the exact v3 image listed above.")
    w, h, depth, color, _, _, interlace = struct.unpack_from(">IIBBBBB", data, 16)
    if (depth, color, interlace) != (16, 6, 0):
        raise ValueError("Expected a non-interlaced RGBA16 panel.")
    left, top, right, bottom = (117, 67, 877, 574) if panel == 0 else (119, 68, 894, 585)
    pixels: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for k, (i, j) in enumerate(CELLS):
        cx = round(left + (i - 0.5) * (right - left) / 30)
        cy = round(bottom - (j - 0.5) * (bottom - top) / 20)
        for y in range(cy - 4, cy + 5):
            pixels[y].append((k, cx))
    stream = bytearray()
    offset = 8
    while offset < len(data):
        size, kind = struct.unpack_from(">I4s", data, offset)
        if kind == b"IDAT":
            stream.extend(data[offset + 8 : offset + 8 + size])
        offset += size + 12
    raw = zlib.decompress(stream)
    stride = w * 8 + 1
    prev = bytearray(w * 8)
    colors = [set() for _ in CELLS]
    for y in range(h):
        mode = raw[y * stride]
        row = bytearray(raw[y * stride + 1 : (y + 1) * stride])
        if mode:
            for x, v in enumerate(row):
                a = row[x - 8] if x >= 8 else 0
                b = prev[x]
                c = prev[x - 8] if x >= 8 else 0
                if mode == 1:
                    predictor = a
                elif mode == 2:
                    predictor = b
                elif mode == 3:
                    predictor = (a + b) // 2
                else:
                    # PNG Paeth filter. Break ties left, then up, then diagonal.
                    p = a + b - c
                    da, db, dc = abs(p - a), abs(p - b), abs(p - c)
                    predictor = a if da <= db and da <= dc else b if db <= dc else c
                row[x] = (v + predictor) & 255
        for k, cx in pixels[y]:
            for x in range(cx - 4, cx + 5):
                colors[k].add(bytes(row[8 * x : 8 * x + 6]))
        prev = row
    labels: dict[bytes, int] = {}
    result = bytearray()
    for sample in colors:
        if len(sample) != 1:
            raise ValueError("A central patch contains multiple RGB values.")
        result.append(labels.setdefault(sample.pop(), len(labels)))
    return bytes(result)


def verify(directory: Path) -> None:
    for panel, name in enumerate(PANELS):
        filename = directory / f"x{panel + 8}.png"
        if panel_labels(filename.read_bytes(), panel) != LABELS[panel]:
            raise ValueError(f"{name} color labels differ.")
        print(f"{name} matches all 600 recorded equality labels.")


def main() -> None:
    parser = argparse.ArgumentParser(description="W14 · Match two affine steering edits.")
    case = parser.add_mutually_exclusive_group()
    case.add_argument(
        "--check", action="store_true", help="verify the offline derivation and color counts"
    )
    case.add_argument(
        "--verify-figures",
        type=Path,
        metavar="DIR",
        help="also read exact local x8.png, x9.png and x10.png",
    )
    case.add_argument(
        "--error",
        type=int,
        metavar="T",
        choices=range(-10, 11),
        help="compare restored vectors with reconstruction error (T/10,0), -10 through 10",
    )
    case.add_argument(
        "--grid",
        nargs=2,
        type=int,
        metavar=("I", "J"),
        help="compare matching settings at lambda=I/10, gamma=1+J/10",
    )
    args = parser.parse_args()
    if args.check:
        check()
    elif args.verify_figures:
        try:
            verify(args.verify_figures)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    elif args.error is not None:
        e = Fraction(args.error, 10)
        for label, vec in (
            ("A", edited(20, 5, e)),
            ("B", edited(10, 10, e)),
            ("C", edited(15, 10, e)),
            ("D", (Fraction(1), Fraction(1))),
        ):
            x, y = length_restored(vec)
            print(f"{label}  ({vec[0]}, {vec[1]})  →  ({x:.5f}, {y:.5f})")
    elif args.grid:
        i, j = args.grid
        if not (1 <= i <= 30 and 1 <= j <= 20):
            parser.error("Use I from 1 to 30 and J from 1 to 20.")
        for shift in (0, 10):
            key = i * (j + shift)
            matches = group(shift)[key]
            print("λγ" if shift else "λ(γ−1)", f"= {key / 100:.2f}")
            for idx in matches:
                a, b = CELLS[idx]
                print(f"  ({a / 10:.1f}, {1 + b / 10:.1f})", [panel[idx] for panel in LABELS])
            distinct, repeated, _, counts = stats(shift)
            print(f"{distinct} keys. Uniform color in {counts} of {repeated} repeated groups.")
        print(
            "Columns are RGB equality IDs within CIFAR-100, CUB-200 and Tiny-ImageNet. IDs have no numerical order."
        )
    else:
        print("Let D(c)=Wc+b=x=(2,1), with b=(2,0). Restore length after adding λ[D(γc)−D(c)].")
        print("Which edits match A=(2,1.5)? B=(1,2), C=(1.5,2), D=x−b/2.")
        print("Predict first. Then try --error 0, --error 10 and --grid 21 5.")


if __name__ == "__main__":
    main()
