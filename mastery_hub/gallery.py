"""Two exact ranking experiments for the Gallery case. No sampled pairs."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product

import streamlit as st


@dataclass(frozen=True)
class Comparisons:
    wins: int
    ties: int
    losses: int

    @property
    def auc(self) -> Fraction:
        return Fraction(2 * self.wins + self.ties, 2 * (self.wins + self.ties + self.losses))

    def describe(self) -> str:
        return (
            f"{self.wins} wins, {self.ties} ties, {self.losses} losses. "
            f"AUC = **{self.auc}** ({float(self.auc):.4f})."
        )


@dataclass(frozen=True)
class Scores:
    matches: tuple[int, ...]
    mismatches: tuple[int, ...]

    def compare(self) -> Comparisons:
        margins = [bad - good for bad, good in product(self.mismatches, self.matches)]
        return Comparisons(
            sum(x > 0 for x in margins), margins.count(0), sum(x < 0 for x in margins)
        )


def rotate(size: int, shift: int) -> Scores:
    """Score painting i with caption j by i − j. Shift zero is the tie control."""
    if not 2 <= size <= 20 or not 0 <= shift < size:
        raise ValueError("Choose 2–20 paintings and a shift from zero to one less than the size.")
    return Scores((0,) * size, tuple(i - (i - shift) % size for i in range(size)))


def families(offset: int) -> tuple[Scores, Scores, Scores]:
    """Two additive score tables. Only the baseline of the second can move."""
    a = Scores((0, 0), (0, 0))
    # Row scores (0, −2) plus column scores (0, 1) plus a shared offset.
    b = Scores((offset, offset - 1), (offset + 1, offset - 2))
    return a, b, Scores(a.matches + b.matches, a.mismatches + b.mismatches)


def render_gallery() -> None:
    if not st.toggle("Try the interactive experiment", key="gallery-rotation"):
        return
    st.subheader("Try a different hanging order")
    st.write("Which way should AUC move if every caption slides two places instead of one?")
    size = st.slider("Paintings", 4, 20, 20)
    shift = st.slider("Places back around the circle", 0, size - 1, 1)
    scores = rotate(size, shift)
    st.markdown(
        "Painting *i* contributes *i* and caption *j* contributes *−j*. "
        "All original pairs score zero. Here are the new scores in painting order."
    )
    st.code("  ".join(map(str, scores.mismatches)), language=None)
    st.markdown(scores.compare().describe())
    if shift:
        st.write(
            f"The first {shift} paintings wrap around. Their losses cancel the other "
            f"{size - shift} gains in the sum. AUC counts comparisons, so the size of "
            "each gain or loss drops out. Try reversing the rotation."
        )
    else:
        st.write("Nothing moved. The two lists are identical. Use this as a check on ties.")

    st.subheader("Can the scoring rule undo your repair?")
    st.write(
        "Split a new exhibition into two rooms. Each room has two paintings and two captions. "
        "These are the initial scores. A row is a painting. The diagonal gives the matches."
    )
    st.code("Room A       Room B\n  0   0        0   1\n  0   0       −2  −1", language=None)
    st.write(
        "Predict the AUC in each room. Now mix the rooms and compare every mismatch with every "
        "match. Would adding the same constant to every score in B change either answer?"
    )
    if not st.toggle("Compare the two scoring rules", key="gallery-pooling"):
        return
    offset = st.slider("Add to every score in room B", -4, 4, 0)
    a, b, pooled = families(offset)
    st.write(
        f"Room B now has matches {b.matches[0]} and {b.matches[1]}, "
        f"and mismatches {b.mismatches[0]} and {b.mismatches[1]}."
    )
    for label, room in (("Room A", a), ("Room B", b), ("Pooled", pooled)):
        st.markdown(f"**{label}** · {room.compare().describe()}")
    st.markdown(
        "Giving each room equal weight gives **1/2**. Pooling introduces eight comparisons "
        "between rooms. Move the offset from 0 to 1, then to 4. Which comparisons flip? "
        "For a new experiment, write down which pairs count before you look at any scores."
    )
