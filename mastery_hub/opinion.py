"""Price a second probe on the paired Visibility results without loading any model data."""

from dataclasses import dataclass

import streamlit as st


@dataclass(frozen=True)
class Offer:
    scenes: int
    saved: int
    fees: int

    @property
    def net(self) -> int:
        return self.saved - self.fees

    @property
    def action(self) -> str:
        if self.net == 0:
            return "Tie · skip"
        return "Buy B" if self.net > 0 else "Skip"


def offers(overlap: int, cents: int) -> tuple[Offer, Offer]:
    """Total cents for the A-pass and A-fail groups, in that order."""
    if overlap not in range(34, 40) or cents not in range(26):
        raise ValueError("Choose 34–39 red scenes and a price of 0–25 cents.")
    # Every blue scene passes B. A failure of B identifies red without error.
    # Among B passes, guessing blue costs 100 cents per red scene.
    return (
        Offer(75, 4000 - 100 * overlap, 75 * cents),
        Offer(21, 500 - 100 * (39 - overlap), 21 * cents),
    )


def render_opinion() -> None:
    if not st.toggle("Try buying a second opinion", key="opinion-compare"):
        return
    st.subheader("Which scenes deserve a second look?")
    st.write(
        "A false red costs 125¢ and a false blue costs 100¢. Keep each probe’s pass counts "
        "fixed. At 7¢, will one more red scene passing both tests change when you should ask B?"
    )
    x = st.slider("Red scenes where both probes pass", 34, 39, 34, key="opinion-overlap")
    cents = st.slider("Price of one B query in cents", 0, 25, 7, key="opinion-cost")
    pairing = "Recorded pairing" if x == 34 else "Hypothetical pairing"
    st.markdown(
        f"**{pairing} · x = {x}**\n\n"
        "Each column gives the two results in AB order. 1 means pass and 0 means fail.\n\n"
        "| Color | 11 | 10 | 01 | 00 |\n"
        "|---|---:|---:|---:|---:|\n"
        f"| Red | {x} | {43 - x} | {39 - x} | {x - 34} |\n"
        "| Blue | 32 | 0 | 16 | 0 |"
    )
    passed, failed = offers(x, cents)
    st.write(
        "Compare the error cost avoided with the price of querying every scene in that group. "
        "On a tie either choice costs the same, so we skip B."
    )
    st.markdown(
        "| A | Loss saved | Fees | Action |\n"
        "|---|---:|---:|---|\n"
        f"| Pass (75) | {passed.saved}¢ | {passed.fees}¢ | {passed.action} |\n"
        f"| Fail (21) | {failed.saved}¢ | {failed.fees}¢ | {failed.action} |"
    )
    groups = (passed, failed)
    queries = sum(g.scenes for g in groups if g.net > 0)
    savings = sum(max(0, g.net) for g in groups)
    always = passed.net + failed.net
    relative = f"{abs(always)}¢ more" if always < 0 else f"{always}¢ less"
    st.markdown(
        f"**Ask B on {queries} of 96 scenes.** This saves **{savings}¢** after fees "
        "compared with using A alone.\n\n"
        f"Asking B every time avoids 600¢ in error costs and adds {96 * cents}¢ in fees. "
        f"That costs **{relative}** than using A alone."
    )
    st.caption(
        "Only x = 34 was observed. All prices are hypothetical. "
        "Try 7¢ at x = 34, 35 and 36. Why does the value of always asking stay fixed?"
    )
