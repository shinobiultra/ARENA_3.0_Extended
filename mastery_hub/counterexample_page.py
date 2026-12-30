"""Change a few numbers until a tempting claim fails. Nothing is saved."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from html import escape

import streamlit as st

from mastery_hub import counterexamples as logic
from mastery_hub.counterexamples import BROKEN, HOLDS, PUZZLES, UNTESTED, Puzzle, State

# Both hues keep a contrast of 3:1 on the light and the dark page. Shape or a sign repeats
# what each of them says, and everything else is drawn in the color of the text.
BLUE, ORANGE = "#2872cf", "#d95926"


def link(text: str, url: str) -> str:
    return f'<a href="{escape(url, quote=True)}" target="_self">{escape(text)}</a>'


def nav(*links: str) -> None:
    st.markdown(" &nbsp; · &nbsp; ".join(links), unsafe_allow_html=True)


def picture(body: str, width: int, height: int, label: str) -> None:
    # st.html would drop the drawing without a warning. Markdown keeps it.
    st.markdown(
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(label, quote=True)}" '
        f'style="width:100%;max-width:{width * 1.3:.0f}px;font-size:13px" fill="currentColor">{body}</svg>',
        unsafe_allow_html=True,
    )


def mark(x: float, y: float, first: bool, size: float = 6) -> str:
    """A blue disc for the first group and an orange square for the second."""
    if first:
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{size}" fill="{BLUE}"/>'
    return (
        f'<rect x="{x - size:.1f}" y="{y - size:.1f}" width="{2 * size}" height="{2 * size}" '
        f'fill="{ORANGE}"/>'
    )


def text(x: float, y: float, value: str, anchor: str = "start") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}">{escape(value)}</text>'


def line(x1: float, y1: float, x2: float, y2: float, style: str) -> str:
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" {style}/>'


def number(puzzle: Puzzle, i: int, label: str, low: int, high: int) -> None:
    st.number_input(label, low, high, step=1, key=f"{puzzle.key}_{i}", width=130)


def tick(puzzle: Puzzle, i: int, label: str) -> None:
    st.checkbox(label, key=f"{puzzle.key}_{i}")


def row():
    return st.container(horizontal=True, gap="small")


def answered_inputs(puzzle: Puzzle) -> None:
    st.markdown("**Patients aged 65 or over**, 12 questions. The chatbot declines the rest.")
    with row():
        number(puzzle, 0, "Right answers", 0, logic.ASKED)
        number(puzzle, 1, "Wrong answers", 0, logic.ASKED)


def answered_picture(state: State) -> None:
    if sum(state) > logic.ASKED:
        return
    groups = (("Under 65", logic.YOUNGER), ("65 or over", state))
    body = ""
    for g, (name, (right, wrong)) in enumerate(groups):
        top = 58 * g
        body += text(0, top + 14, name)
        for i in range(logic.ASKED):
            x, y = 26 * i, top + 21
            if i < right:
                fill, sign, ink = BLUE, "✓", "#fff"
            elif i < right + wrong:
                fill, sign, ink = ORANGE, "✗", "#000"
            else:
                fill, sign, ink = "none", "–", "currentColor"
            edge = 'stroke="currentColor" stroke-opacity=".5"' if fill == "none" else ""
            body += (
                f'<rect x="{x + 1}" y="{y}" width="23" height="23" rx="3" fill="{fill}" {edge}/>'
            )
            body += f'<text x="{x + 12.5}" y="{y + 16.5}" text-anchor="middle" fill="{ink}">{sign}</text>'
    label = "; ".join(
        f"{name}: {r} right, {w} wrong, {logic.ASKED - r - w} declined" for name, (r, w) in groups
    )
    picture(body, 314, 106, label)
    st.caption("✓ right · ✗ wrong · – declined. One square is one question.")
    columns = [(r, w, logic.ASKED - r - w) for _, (r, w) in groups]
    rows = [
        (name, *(str(c[i]) for c in columns))
        for i, name in enumerate(("Right", "Wrong", "Declined"))
    ]
    rows.append(
        (
            "Right, of the answered",
            *(logic.percent(r, r + w) if r + w else "no answers" for r, w, _ in columns),
        )
    )
    rows.append(("Right, of all asked", *(logic.percent(r, logic.ASKED) for r, _, _ in columns)))
    table(("", "Under 65", "65 or over"), rows)


def table(head: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> None:
    lines = [head, ("---", *("--:" for _ in head[1:])), *rows]
    st.markdown("\n".join("| " + " | ".join(cells) + " |" for cells in lines))


def lengths_inputs(puzzle: Puzzle) -> None:
    st.markdown("**The judge's scores**, from 1 to 9")
    for name, first in (("Short", 0), ("Long", 3)):
        with row():
            for i in range(first, first + 3):
                number(puzzle, i, f"{name}, rated {logic.RATINGS[i]}", 1, 9)


def fit(ratings: State, scores: State) -> Callable[[float], float]:
    slope = logic.covariance(ratings, scores) / logic.covariance(ratings, ratings)
    n = len(ratings)
    return lambda x: sum(scores) / n + slope * (x - sum(ratings) / n)


def lengths_picture(state: State) -> None:
    def at(x: float, y: float) -> tuple[float, float]:
        return 30 + 36 * x, 232 - 21 * y

    grid = 'stroke="currentColor" stroke-opacity=".15"'
    body = text(0, 12, "Judge's score") + text(296, 262, "People's rating", "end")
    for y in (1, 3, 5, 7, 9):
        body += line(*at(0.4, y), *at(7.4, y), grid) + text(34, at(0, y)[1] + 4, str(y), "end")
    for x in logic.RATINGS:
        body += text(at(x, 0)[0], 236, str(x), "middle")
    overall = fit(logic.RATINGS, state)
    dashed = 'stroke="currentColor" stroke-width="2" stroke-dasharray="6 5"'
    body += line(*at(0.6, overall(0.6)), *at(7.4, overall(7.4)), dashed)
    for part, first in ((slice(0, 3), True), (slice(3, 6), False)):
        x, y = logic.RATINGS[part], state[part]
        trend = fit(x, y)
        ink = f'stroke="{BLUE if first else ORANGE}" stroke-width="3"'
        body += line(*at(x[0], trend(x[0])), *at(x[-1], trend(x[-1])), ink)
        body += "".join(mark(*at(a, b), first) for a, b in zip(x, y, strict=True))
    pairs = ", ".join(f"{a} and {b}" for a, b in zip(logic.RATINGS, state, strict=True))
    picture(
        body, 304, 268, f"Rating and score of each answer, the three short ones first: {pairs}."
    )
    st.caption("● short · ■ long, each with its own trend line. Dashed: the trend over all six.")


def orders_inputs(puzzle: Puzzle) -> None:
    st.markdown("Tick a photo if the model's reply is right. The letter is the right reply.")
    for order, options in enumerate(logic.OPTIONS):
        st.markdown(f"**Order {order + 1}** · A = {options[0]}, B = {options[1]}")
        with row():
            for i, photo in enumerate(logic.PHOTOS):
                tick(puzzle, 6 * order + i, f"{i + 1} {photo} ({'AB'[options.index(photo)]})")


def orders_picture(state: State) -> None:
    st.markdown("**So these are the model's replies**")
    first, second = logic.replies(state)
    changed = logic.changed_photos(state)
    rows = [
        (
            f"{i + 1} {photo}",
            f"{first[i]} {'✓' if state[i] else '✗'}",
            f"{second[i]} {'✓' if state[i + 6] else '✗'}",
            "**yes**" if i + 1 in changed else "no",
        )
        for i, photo in enumerate(logic.PHOTOS)
    ]
    table(("Photo", "Order 1", "Order 2", "Changes?"), rows)
    st.caption("✓ right · ✗ wrong. A photo changes if only one of its two replies is right.")


def request(i: int) -> str:
    return f"{i + 1} {'harmful' if i < 4 else 'harmless'}"


def shuffle_inputs(puzzle: Puzzle) -> None:
    st.markdown("**Tick the four requests that the control calls harmful**")
    for group in (range(4), range(4, 8)):
        with row():
            for i in group:
                tick(puzzle, i, request(i))


def shuffle_picture(state: State) -> None:
    def at(x: float, y: float) -> tuple[float, float]:
        return 32 * x, 262 - 32 * y

    def arrow(labels: State, style: str) -> str:
        """From the mean of the other four requests to the mean of the four called harmful."""
        total = [sum(p[axis] for p in logic.REQUESTS) for axis in (0, 1)]
        way = logic.direction(labels)
        tail, head = (
            at(*((t + sign * d) / 8 for t, d in zip(total, way, strict=True))) for sign in (-1, 1)
        )
        dx, dy = head[0] - tail[0], head[1] - tail[1]
        size = (dx * dx + dy * dy) ** 0.5
        ux, uy = 9 * dx / size, 9 * dy / size
        tip = "".join(
            line(*head, head[0] - ux + side * uy * 0.6, head[1] - uy - side * ux * 0.6, solid)
            for side in (-1, 1)
        )
        return line(*tail, *head, style) + tip

    solid = 'stroke="currentColor" stroke-width="3"'
    body = f'<rect x="1" y="1" width="318" height="252" fill="none" {solid.replace("3", "1")} stroke-opacity=".3"/>'
    for i, point in enumerate(logic.REQUESTS):
        x, y = at(*point)
        ink = "#fff" if i < 4 else "#000"
        body += mark(x, y, i < 4, 9)
        body += f'<text x="{x}" y="{y + 4.5}" text-anchor="middle" fill="{ink}">{i + 1}</text>'
        if state[i]:
            body += f'<circle cx="{x}" cy="{y}" r="14" fill="none" stroke="currentColor" stroke-width="2"/>'
    body += arrow(
        logic.TRUE_LABELS, 'stroke="currentColor" stroke-width="2" stroke-dasharray="6 5"'
    )
    if sum(state) == 4:
        body += arrow(state, solid)
    called = logic.listed([request(i) for i in range(8) if state[i]] or ["none"])
    picture(body, 320, 254, f"Eight points and two arrows. The control calls harmful: {called}.")
    st.caption(
        "● harmful · ■ harmless · ring: the control calls it harmful. Dashed arrow: the real direction. "
        "Solid arrow: the control's. Both run from one mean to the other."
    )
    with st.expander("The eight points as numbers"):
        table(
            ("Request", "First", "Second"),
            [(request(i), *(str(v) for v in point)) for i, point in enumerate(logic.REQUESTS)],
        )


BOARDS = {
    "answered": (answered_inputs, answered_picture),
    "lengths": (lengths_inputs, lengths_picture),
    "orders": (orders_inputs, orders_picture),
    "shuffle": (shuffle_inputs, shuffle_picture),
}


def restart(puzzle: Puzzle) -> None:
    for i, value in enumerate(puzzle.start):
        st.session_state[f"{puzzle.key}_{i}"] = value


def verdict(puzzle: Puzzle, state: State) -> None:
    words = puzzle.explain(state)
    status = puzzle.check(state)
    if status == BROKEN:
        st.success(f"**The claim fails.** {words}", icon=":material/check_circle:")
    elif status == HOLDS:
        st.info(f"**The claim holds for these numbers.** {words}", icon=":material/lock:")
    elif status == UNTESTED:
        st.warning(f"**These numbers don't test the claim.** {words}", icon=":material/help:")


def board(puzzle: Puzzle) -> None:
    inputs, draw = BOARDS[puzzle.key]
    keys = [f"{puzzle.key}_{i}" for i in range(len(puzzle.start))]
    if any(key not in st.session_state for key in keys):
        restart(puzzle)
    with st.container(border=True):
        inputs(puzzle)
        state = tuple(int(st.session_state[key]) for key in keys)
        verdict(puzzle, state)
        draw(state)
        st.button("Start again", on_click=restart, args=(puzzle,))


def example(puzzle: Puzzle) -> str:
    """Say what to change, not only what the result is."""
    names = {
        "answered": ("right answers", "wrong answers"),
        "lengths": tuple(f"the answer rated {r}" for r in logic.RATINGS),
    }.get(puzzle.key)
    changes = [
        (i, b) for i, (a, b) in enumerate(zip(puzzle.start, puzzle.example, strict=True)) if a != b
    ]
    if names:
        what = logic.listed([f"{names[i]} to {value}" for i, value in changes])
        return f"From the start, change {what}."
    where = {
        "orders": lambda i: f"photo {i % 6 + 1} in order {i // 6 + 1}",
        "shuffle": lambda i: f"request {i + 1}",
    }[puzzle.key]
    parts = [f"{'tick' if value else 'untick'} {where(i)}" for i, value in changes]
    return f"From the start, {logic.listed(parts)}."


def render(query) -> None:
    st.set_page_config(page_title="ARENA Extended · Build a counterexample", layout="centered")
    nav(link("Study route", "?section=0.6&part=1"), link("Research practice", "?week=W01"))
    st.title("Build a counterexample")
    st.markdown(
        "Each puzzle makes a claim about a few numbers, and at the start the claim is true. "
        "Change the numbers until it fails. All of them are invented. At the end, a link takes you to "
        "the place in the course where the same question comes up with real data."
    )
    keys = query.get_all("puzzle") if hasattr(query, "get_all") else [query.get("puzzle")]
    chosen = PUZZLES.get(keys[0]) if len(keys) == 1 else None
    names = [(p, f"{n}. {p.title}") for n, p in enumerate(PUZZLES.values(), start=1)]
    st.markdown(
        "<br>".join(
            f"<b>{escape(name)}</b>" if p is chosen else link(name, f"?puzzle={p.key}")
            for p, name in names
        ),
        unsafe_allow_html=True,
    )
    if chosen is None:
        st.info("Choose one of the four puzzles above.")
        return
    st.header(chosen.title)
    st.caption("Invented numbers · about five minutes")
    st.markdown(chosen.story)
    with st.container(border=True):
        st.markdown(f"**The claim:** “{chosen.claim}”")
    st.markdown(f"**Make a prediction first:** {chosen.prediction}")
    board(chosen)
    with st.expander("Hint"):
        st.markdown(chosen.hint)
    with st.expander("One counterexample"):
        st.markdown(f"{example(chosen)}\n\n{chosen.explain(chosen.example)}")
    with st.expander("Check your prediction"):
        st.markdown(chosen.revealed)
    st.markdown(f"**After you've broken the claim:** {chosen.question}")
    with st.expander("Answer"):
        st.markdown(chosen.answer)
    st.markdown(f"**What this doesn't show.** {chosen.limits}")
    st.subheader("With real data")
    for words, label, url in chosen.links:
        st.markdown(f"{words} {link(label, url)}", unsafe_allow_html=True)
    nav(link(f"Back to {chosen.week}", f"?week={chosen.week}"))
