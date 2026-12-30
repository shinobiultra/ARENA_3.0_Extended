"""Two synthetic, session-only prediction exercises for the research reader."""

from __future__ import annotations

from math import cos, radians, sin

import streamlit as st


def overlaps(n: int, a: int, b: int) -> range:
    """All possible intersection sizes for two subsets of the same n items."""
    if not (0 <= a <= n and 0 <= b <= n):
        raise ValueError("Both totals must be between zero and the number of items.")
    return range(max(0, a + b - n), min(a, b) + 1)


def cells(n: int, a: int, b: int, k: int) -> tuple[int, int, int, int]:
    """Counts in row order, with correct before incorrect on both axes."""
    if k not in overlaps(n, a, b):
        raise ValueError("The overlap is incompatible with these totals.")
    return k, a - k, b - k, n - a - b + k


def projection(angle: int, tilt: float) -> tuple[float, float, float]:
    """Squared projected signal lengths and captured variance for the trial plane."""
    theta = radians(angle)
    y, z = cos(theta) ** 2, sin(theta) ** 2
    return y, z, 9 + tilt * (y - z)


def _forecast(week: str, label: str, maximum: int) -> int | None:
    key = f"practice_math_{week}"
    answer = f"{key}_answer"
    if answer in st.session_state:
        st.button(
            "Try again",
            key=f"{key}_reset",
            on_click=st.session_state.pop,
            args=(answer,),
        )
        return st.session_state[answer]

    def submit() -> None:
        st.session_state[answer] = st.session_state[key]

    guess = st.number_input(label, min_value=0, max_value=maximum, value=None, step=1, key=key)
    st.button(
        "Check prediction",
        key=f"{key}_check",
        disabled=guess is None,
        on_click=submit,
        type="primary",
    )
    return None


def _pairs() -> None:
    st.subheader("How many prompts can change sides?")
    st.markdown(
        "Two runs answer the **same 12 prompts**. Run A gets 9 right and B gets 7 right. "
        "Count one switch whenever a prompt goes from right to wrong or wrong to right. "
        "Two different wrong answers count as zero switches."
    )
    guess = _forecast("W54", "Largest possible number of switches (0–12)", 12)
    if guess is None:
        return

    if guess == 8:
        feedback = "Exactly. Can you build a second table with the fewest switches?"
    elif guess > 8:
        feedback = (
            "A loss needs a B miss and a gain needs an A miss. There are only eight misses in all."
        )
    elif guess == 0:
        feedback = (
            "With no switches the scores would be equal. The two-point gap requires at least two."
        )
    elif guess % 2:
        feedback = (
            "The difference in scores is even, so the sum of losses and gains must be even too."
        )
    else:
        feedback = (
            "That many switches can happen. Each gain can offset a loss while adding two switches."
        )
    st.markdown(
        f"**Your prediction · {guess}**  |  **Maximum · 8 switches**  \n"
        f"{feedback} B can lose five of A’s hits and pick up all three of A’s misses."
    )
    st.markdown("#### Build a pair of runs")
    cases = {"9 and 7": (9, 7), "4 and 3": (4, 3), "6 and 6": (6, 6), "0 and 5": (0, 5)}
    case = st.radio("Correct totals for A and B", list(cases), horizontal=True, key="pm54_pair")
    a, b = cases[case]
    possible = overlaps(12, a, b)
    if len(possible) == 1:
        k = possible[0]
        st.caption(f"Only one table fits. Both runs get {k} prompts right together.")
    else:
        k = st.slider("Prompts both get right", possible[0], possible[-1], key=f"pm54_both_{a}_{b}")

    both, lost, gained, neither = cells(12, a, b, k)
    st.markdown(
        "| | B right | B wrong | Total |\n"
        "|---|---:|---:|---:|\n"
        f"| A right | {both} | {lost} | {a} |\n"
        f"| A wrong | {gained} | {neither} | {12 - a} |\n"
        f"| Total | {b} | {12 - b} | 12 |"
    )
    switches, net = st.columns(2)
    switches.metric("Switches", str(lost + gained), help="Losses plus gains")
    net.metric(
        "Score change", f"{gained - lost:+d}" if gained != lost else "0", help="Gains minus losses"
    )
    attainable = [a + b - 2 * x for x in reversed(possible)]
    st.markdown(
        f"**Possible switch counts** · {', '.join(map(str, attainable))}  \n"
        f"B gets {k} of A’s hits right and repairs {gained} of A’s misses. "
        "Each extra shared hit removes one loss and one gain."
    )
    with st.expander("Why these bounds are exact"):
        st.markdown(
            "Let the correct sets have sizes $a$ and $b$ among $n$ matched prompts. "
            "Their overlap $k$ fits in either set and their union $a+b-k$ must fit in $n$."
        )
        st.latex(r"\max(0,a+b-n)\le k\le\min(a,b)")
        st.markdown(
            "Every integer in this interval works. Choose $k$ of A’s hits and $b-k$ of "
            "A’s misses for B. The prompts correct in just one run form the **symmetric difference**."
        )
        st.latex(r"d=|A\triangle B|=(a-k)+(b-k)=a+b-2k")
        st.latex(r"|a-b|\le d\le\min(a+b,\,2n-a-b)")
        st.markdown("Start at the lower bound and count by twos to get all possible values.")
    st.caption(
        "W54 · If A and B each remove a different head group, the overlap compares those "
        "two runs. To check the same prompts with both groups removed or with the model intact, "
        "you need the predictions from those runs too."
    )


def _pca() -> None:
    st.subheader("What survives a PCA tie?")
    st.markdown(
        "A centered cloud has covariance $\\operatorname{diag}(6,3,3)$ along $x,y,z$. "
        "Choose a plane through the origin that maximizes retained variance. Now send "
        "two unit signals through that **same plane**, one along $y$ and one along $z$."
    )
    st.markdown(
        "Score each signal by the squared length of its orthogonal projection. "
        "Among all optimal PCA planes, how high can you push the **lower** of the two scores?"
    )
    guess = _forecast("W17", "Best guaranteed percentage for both signals (0–100)", 100)
    if guess is None:
        return

    if guess == 50:
        feedback = "Exactly. Now check whether you can tell the projected signals apart."
    elif guess > 50:
        feedback = "That would require the two scores to add up to more than 100%."
    else:
        feedback = "You can do better by splitting the available direction equally."
    st.markdown(
        f"**Your prediction · {guess}%**  |  **Best guarantee · 50%**  \n"
        f"{feedback} Keep the x-axis and use the one remaining direction halfway between y and z."
    )
    st.markdown("#### Rotate the second direction")
    st.latex(r"u=\cos(\theta)\,e_y+\sin(\theta)\,e_z")
    angle = st.slider("Angle from y toward z (degrees)", 0, 90, 0, key="pm17_angle")
    tilts = {"Tie": 0.0, "Favor y": 0.2, "Favor z": -0.2}
    choice = st.radio("Change the covariance", list(tilts), horizontal=True, key="pm17_tilt")
    tilt = tilts[choice]
    y, z, kept = projection(angle, tilt)
    st.caption(f"Axis variances · x = 6, y = {3 + tilt:.1f}, z = {3 - tilt:.1f}")

    # A 1° turn from an axis saves 0.03% of the weaker signal and shifts tilted variance by 0.00012.
    def percent(score: float) -> str:
        return f"{round(100 * score, 2):g}%"

    st.progress(round(y, 10), text=f"y signal · {percent(y)} retained")
    st.progress(round(z, 10), text=f"z signal · {percent(z)} retained")
    lower, total = st.columns(2)
    lower.metric("Weaker signal", percent(min(y, z)))
    digits = 4 if tilt and 0 < angle < 90 else 2
    total.metric(
        "Variance kept",
        f"{kept:.{digits}f} / 12",
        help=f"To five decimal places, {kept:.5f} of 12.",
    )
    if tilt:
        best = "0°" if tilt > 0 else "90°"
        st.markdown(
            f"Only **{best}** maximizes variance now, keeping **9.20**. At other angles this "
            "is a trial plane. Flip the preference and watch the optimal direction turn by 90°."
        )
    else:
        st.markdown(
            "Every angle here keeps **75%** of total variance. Try 0°, 45° and 90°. "
            "How much can the weaker signal lose while that headline number stays fixed?"
        )
    with st.expander("Why the weaker signal sets a ceiling"):
        st.markdown(
            "A plane discards one unit direction $v$. At the tie the discarded variance "
            "is $6v_x^2+3v_y^2+3v_z^2=3+3v_x^2$. Minimize it by setting $v_x=0$. "
            "Every optimal plane therefore contains the x-axis and one unit direction "
            "$u$ in the yz-plane. Each signal projects onto $u$ by its dot product with $u$."
        )
        st.latex(r"\|P e_y\|^2+\|P e_z\|^2=\cos^2\theta+\sin^2\theta=1")
        st.markdown(
            "The smaller share is at most half. At 45° the two projected vectors are "
            "identical, so retaining half of each signal still leaves them indistinguishable."
        )
        st.markdown("Shift variance $t$ from z to y. The plane now keeps")
        st.latex(r"6+(3+t)\cos^2\theta+(3-t)\sin^2\theta=9+t\cos(2\theta).")
    st.caption(
        "W17 · An explained-variance score alone cannot tell you whether the projection "
        "preserves a specific distinction. Test it on the signals you need to separate."
    )


def render(week: str) -> None:
    """Offer a local forecast and reveal only for the two supported weeks."""
    exercise = {"W17": _pca, "W54": _pairs}.get(week)
    if exercise is not None:
        with st.container(border=True):
            st.caption("Synthetic example · Your prediction stays in this session.")
            exercise()
