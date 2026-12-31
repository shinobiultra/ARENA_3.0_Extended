"""How much measurement error can hide a one-state linear memory?"""

from fractions import Fraction

import streamlit as st

TRACE = (Fraction(1), Fraction(3, 4), Fraction(5, 8), Fraction(9, 16))


def scalar_fit(thousandths: int) -> tuple[Fraction, tuple[Fraction, ...]]:
    """Smallest first minor and the scalar fit with the largest possible final effect."""
    if not 0 <= thousandths <= 50:
        raise ValueError("Choose an absolute error between 0 and 50 thousandths.")
    error = Fraction(thousandths, 1000)
    # All four intervals are positive. Each lag has its own error bound.
    low = TRACE[0] - error
    high = TRACE[1] + error
    determinant = low * (TRACE[2] - error) - high**2
    # In a scalar linear memory, h3 = h1³ / h0². Maximize over the first two intervals.
    ratio = high / low
    return determinant, tuple(low * ratio**lag for lag in range(4))


def render_pulse() -> None:
    if not st.toggle("Try a less precise instrument", key="pulse-instrument"):
        return
    st.subheader("Can the fourth reading rescue the argument?")
    st.write(
        "Return to a fixed linear memory. Suppose each effect, including the first, "
        "could be wrong by up to ε in either direction. All combinations are allowed. "
        "Predict the smallest ε that lets a one-state model fit the first three readings. "
        "Will it fit all four?"
    )
    scale = st.slider("Absolute error in thousandths", 0, 50, 10, key="pulse-error")
    error = Fraction(scale, 1000)
    minimum, trace = scalar_fit(scale)
    st.markdown(
        f"At **ε = {float(error):.3f}**, the smallest possible determinant is "
        f"**{float(minimum):.6f}**. To minimize it, lower the first and third readings "
        "and raise the second."
    )
    if minimum > 0:
        st.write("The first three readings still rule out a fixed scalar decay.")
    else:
        st.write(
            "The determinant can reach zero. The first three readings alone have lost "
            "their power to rule out one state. Check the last reading before deciding."
        )
    if not st.toggle("Use the fourth reading", key="pulse-fourth"):
        return
    st.markdown(
        "A scalar model multiplies by the same number each step. Its last reading is "
        "**h₁³ / h₀²**. The first two intervals allow the largest last reading when "
        "h₀ is smallest and h₁ is largest. Test that candidate against all four intervals."
    )
    st.code(
        "Lag   Allowed range        Candidate\n"
        + "\n".join(
            f"{lag}     {float(y - error):.4f} – {float(y + error):.4f}      {float(x):.5f}"
            for lag, (x, y) in enumerate(zip(trace, TRACE, strict=True))
        ),
        language=None,
    )
    if trace[-1] < TRACE[-1] - error:
        st.write(
            "Even this upper bound misses the last interval. A fixed scalar decay is impossible."
        )
    else:
        st.write(
            "One fixed scalar decay fits all four intervals. The two-state model still fits too. "
            "Both models use fixed updates, so restarting the pulse later reproduces "
            "the same effects at the same lags. Try reading at lag five instead."
        )
        if st.toggle("Check the prediction at lag five", key="pulse-five"):
            upper = trace[0] * (trace[1] / trace[0]) ** 5 + error
            lower = Fraction(33, 64) - error
            st.markdown(
                "Extrapolate the two specific models, using the same measurement precision. "
                "The scalar has h₅ = h₁⁵ / h₀⁴. Allowing for error on this new reading, "
                f"it can report at most about **{float(upper):.5f}**. The two cells predict "
                f"(1 + 1/32)/2, giving a reading of at least **{float(lower):.6f}**. "
                "The intervals separate. This relies on those dynamics continuing unchanged."
            )
    st.caption(
        "Try 20, 36 and 37 thousandths. Decisions use exact fractions. "
        "Displayed values are rounded. These are deterministic bounds on the toy readings."
    )
