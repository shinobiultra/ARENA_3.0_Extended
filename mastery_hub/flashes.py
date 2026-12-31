"""An exact comparison of pair and triple counts in two invented W44 histories."""

from __future__ import annotations

import streamlit as st

PERIOD = 36
A = frozenset({0, 1, 3, 5, 6, 8, 14, 15, 17})
B = frozenset({0, 1, 3, 9, 10, 12, 14, 15, 17})


def pair_starts(history: frozenset[int], gap: int) -> frozenset[int]:
    """Start times of ordered pairs in the completed history, wrapping at step 36."""
    return frozenset(t for t in history if (t + gap) % PERIOD in history)


def triple_starts(history: frozenset[int], middle: int) -> frozenset[int]:
    """A triple needs both pairs to start at the same flash."""
    if not 1 <= middle <= 13:
        raise ValueError("Choose a middle flash strictly between 0 and 14.")
    return pair_starts(history, middle) & pair_starts(history, 14)


def _times(starts: frozenset[int]) -> str:
    return ", ".join(map(str, sorted(starts))) or "∅"


def render_flashes() -> None:
    if not st.toggle("Try the flash counter", key="flashes-experiment"):
        return
    st.subheader("Which pairs share a starting flash?")
    st.markdown(
        "**Fixed task.** In this invented task the next sum goes wrong exactly when flashes "
        "occur at offsets 0, 5 and 14 from some start. A has a mistake and B does not."
    )
    st.markdown(
        "**Proxy.** More triples at offsets 0, *k* and 14 mean higher predicted risk. "
        "Keep the labels fixed. Predict the winner when you move the middle flash from 5 to 9."
    )
    k = st.slider("Middle offset k", 1, 13, 5, key="flashes-gap")
    a, b = triple_starts(A, k), triple_starts(B, k)
    matched = sum(len(pair_starts(A, d)) == len(pair_starts(B, d)) for d in range(PERIOD))
    st.write(
        f"The pair counts match at {matched} of {PERIOD} lags. "
        "All steps wrap within the observed history."
    )
    rows = ["| What we count | A | B |", "|---|---:|---:|"]
    for label, d in (("First → middle", k), ("Middle → last", 14 - k), ("First → last", 14)):
        rows.append(f"| {label} · gap {d} | {len(pair_starts(A, d))} | {len(pair_starts(B, d))} |")
    rows.append(f"| **Triples** | **{len(a)}** | **{len(b)}** |")
    st.markdown("\n".join(rows))

    st.write(
        f"Intersect the start times for gaps {k} and 14. "
        "Each shared start gives one triple. ∅ means none."
    )
    for name, history, starts in (("A", A, a), ("B", B, b)):
        left, right = pair_starts(history, k), pair_starts(history, 14)
        st.markdown(f"**{name}** · `{_times(left)}` ∩ `{_times(right)}` = **`{_times(starts)}`**")

    if len(a) > len(b):
        verdict = "A ranks higher. The proxy earns **1 point**."
    elif len(a) < len(b):
        verdict = "B ranks higher. The proxy earns **0 points**."
    else:
        verdict = "The proxy ties and earns **½ point**."
    st.markdown(f"{verdict} The pair counts alone always tie.")
    if k == 7:
        st.caption("The gaps are now equal. Do both histories have their triple at the same time?")
    else:
        st.caption(f"Try k = {14 - k} to reverse the gaps. Which pair counts will change places?")
