"""Rotate a fixed set of face pairs and check moments against the exact zero counts."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import cos, fsum, radians, sin

import streamlit as st


@dataclass(frozen=True)
class Rotation:
    faces: tuple[int, ...]
    marks: tuple[str, ...]
    kurtosis: float
    sixth: float
    covariance: float

    @property
    def zeros(self) -> tuple[int, int, int]:
        u = sum("U" in cell for cell in self.marks)
        v = sum("V" in cell for cell in self.marks)
        return u, v, self.marks.count("UV")

    @property
    def gap(self) -> Fraction:
        n = len(self.marks)
        u, v, both = self.zeros
        return Fraction(both, n) - Fraction(u * v, n * n)


def rotate(angle: int, sides: int = 6) -> Rotation:
    if (
        type(angle) is not int
        or type(sides) is not int
        or not 0 <= angle <= 90
        or sides not in (4, 6)
    ):
        raise ValueError("Choose a whole number of degrees from 0 to 90 and four or six faces.")
    faces = (-1,) + (0,) * (sides - 2) + (1,)
    c, s = cos(radians(angle)), sin(radians(angle))
    rows = [(c * x - s * y, s * x + c * y) for x, y in product(faces, repeat=2)]

    def moment(power: int) -> float:
        return fsum(u**power + v**power for u, v in rows) / (2 * len(rows))

    # Each column has mean zero by sign symmetry. Only the zero test needs a tolerance.
    cov = fsum(u * v for u, v in rows) / len(rows)
    marks = tuple(
        ("U" if abs(u) < 1e-12 else "") + ("V" if abs(v) < 1e-12 else "") or "·" for u, v in rows
    )
    return Rotation(faces, marks, moment(4) / moment(2) ** 2, moment(6) / moment(2) ** 3, cov)


def render_dice() -> None:
    if not st.toggle("Rotate the dice", key="dice-rotation"):
        return
    st.subheader("Which pairs land on an axis?")
    sides = st.radio("Faces on each die", (6, 4), horizontal=True, key="dice-faces")
    st.caption("Each die has one −1, one +1 and zeros on all remaining faces.")
    angle = st.slider("Rotation in degrees", 0, 90, 45, key="dice-angle")
    base, now = rotate(0, sides), rotate(angle, sides)
    st.markdown(
        f"| Measurement | Original | Rotated by {angle}° |\n|---|---:|---:|\n"
        f"| Kurtosis | {base.kurtosis:.4f} | {now.kurtosis:.4f} |\n"
        f"| Standardized sixth moment | {base.sixth:.4f} | {now.sixth:.4f} |\n"
        f"| Covariance of U and V | {base.covariance:.4f} | {now.covariance:.4f} |\n"
        f"| Joint zero probability minus product of marginals | {base.gap} | {now.gap} |"
    )
    st.write("Rows give X and columns give Y. Each cell names the outputs that vanish.")
    lines = [" X/Y " + "".join(f"{y:>4}" for y in now.faces)]
    for i, x in enumerate(now.faces):
        row = now.marks[i * sides : (i + 1) * sides]
        lines.append(f"{x:>4} " + "".join(f"{cell:>4}" for cell in row))
    st.code("\n".join(lines), language=None)
    st.caption("UV means both vanish. A dot means neither. Magnitudes below 10⁻¹² count as zero.")
    u, v, both = now.zeros
    n = len(now.marks)
    st.markdown(
        f"Both vanish in **{both}/{n}** pairs. Independence would predict "
        f"({u}/{n}) × ({v}/{n}) = **{Fraction(u * v, n * n)}**."
    )
    if now.gap:
        st.write("The gap rules out independence. Try 44° and 45°. Which cells change?")
    else:
        st.write("Here the outputs are the original dice up to signs and order. Try 45° next.")
