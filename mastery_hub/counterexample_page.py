"""Change a few numbers until a tempting claim fails. Nothing is saved."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from html import escape

import streamlit as st

from mastery_hub import counterexamples as logic
from mastery_hub.counterexamples import BROKEN, HOLDS, PUZZLES, Puzzle, State

# Both hues keep a contrast of 3:1 on the light and the dark page. Shape or a sign repeats
# what each of them says, and everything else is drawn in the color of the text.
BLUE, ORANGE = "#2872cf", "#d95926"


# Keeps "A · cat ✓" on one line in a narrow table.
NARROW = "\u202f"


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


def squares(rows: Sequence[tuple[str, str]], per_line: int) -> None:
    """A name and its squares per row. The signs are ✓, ✗ and – for a question without an answer."""
    look = {"✓": (BLUE, "#fff"), "✗": (ORANGE, "#000"), "–": ("none", "currentColor")}
    body = ""
    top = 0
    for name, signs in rows:
        body += text(0, top + 14, name)
        for i, sign in enumerate(signs):
            x, y = 26 * (i % per_line), top + 21 + 26 * (i // per_line)
            fill, ink = look[sign]
            edge = 'stroke="currentColor" stroke-opacity=".5"' if fill == "none" else ""
            body += (
                f'<rect x="{x + 1}" y="{y}" width="23" height="23" rx="3" fill="{fill}" {edge}/>'
            )
            body += f'<text x="{x + 12.5}" y="{y + 16.5}" text-anchor="middle" fill="{ink}">{sign}</text>'
        top += 58 + 26 * ((len(signs) - 1) // per_line)
    words = {"✓": "right", "✗": "wrong", "–": "declined"}
    label = "; ".join(
        f"{name}: "
        + ", ".join(f"{signs.count(s)} {word}" for s, word in words.items() if s in signs)
        for name, signs in rows
    )
    picture(body, 26 * per_line + 2, top - 10, label)


def answered_inputs(puzzle: Puzzle) -> None:
    st.markdown("**Tick the questions of the older group that the chatbot answers**")
    for name, group in (
        ("It would get these right:", range(logic.WOULD_BE_RIGHT)),
        ("It would get these wrong:", range(logic.WOULD_BE_RIGHT, logic.ASKED)),
    ):
        st.markdown(name)
        with row():
            for i in group:
                tick(puzzle, i, str(i + 1))


def answered_picture(state: State) -> None:
    right, wrong = logic.YOUNGER
    younger = "✓" * right + "✗" * wrong + "–" * (logic.ASKED - right - wrong)
    older = "".join(
        "–" if not answers else "✓" if i < logic.WOULD_BE_RIGHT else "✗"
        for i, answers in enumerate(state)
    )
    squares([("Younger group", younger), ("Older group, questions 1 to 12", older)], logic.ASKED)
    st.caption("✓ right · ✗ wrong · – declined")
    with st.expander("The same as a table"):
        counts = [(right, wrong), logic.tally(state)]
        rows = [
            ("Right", *(str(r) for r, _ in counts)),
            ("Wrong", *(str(w) for _, w in counts)),
            ("Declined", *(str(logic.ASKED - r - w) for r, w in counts)),
            (
                "Right among the answered",
                *(logic.percent(r, r + w) if r + w else "no answers" for r, w in counts),
            ),
        ]
        # The second rate is what the learner is about to find, so it waits for the win.
        if logic.answered_check(state) == BROKEN:
            rows.append(
                ("Right among all asked", *(logic.percent(r, logic.ASKED) for r, _ in counts))
            )
        table(("", "Younger", "Older"), rows)


def table(head: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> None:
    lines = [head, ("---", *("--:" for _ in head[1:])), *rows]
    st.markdown("\n".join("| " + " | ".join(cells) + " |" for cells in lines))


def lengths_inputs(puzzle: Puzzle) -> None:
    score_range = logic.SCORES[0], logic.SCORES[-1]
    st.markdown("**The judge's scores**, from {} to {}".format(*score_range))
    for name, first in (("Short", 0), ("Long", 3)):
        with row():
            for i in range(first, first + 3):
                number(puzzle, i, f"{name}, rated {logic.RATINGS[i]}", *score_range)


def fit(ratings: State, scores: State) -> Callable[[float], float]:
    slope = logic.covariance(ratings, scores) / logic.covariance(ratings, ratings)
    n = len(ratings)
    return lambda x: sum(scores) / n + slope * (x - sum(ratings) / n)


def clipped(trend: Callable[[float], float], left: float, right: float) -> tuple[float, float]:
    """The part of [left, right] where a trend line stays between the lowest and highest score."""
    low, high = logic.SCORES[0], logic.SCORES[-1]
    slope = (trend(right) - trend(left)) / (right - left)
    if not slope:
        return left, right
    ends = sorted(left + (score - trend(left)) / slope for score in (low, high))
    return max(left, ends[0]), min(right, ends[1])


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
    body += line(*(v for x in clipped(overall, 0.6, 7.4) for v in at(x, overall(x))), dashed)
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
    st.markdown(
        "Tick a photo if the model's reply is right. The letter in brackets is the right reply."
    )
    for order, options in enumerate(logic.OPTIONS):
        st.markdown(f"**Order {order + 1}** · A = {options[0]}, B = {options[1]}")
        with row():
            for i, photo in enumerate(logic.PHOTOS):
                tick(puzzle, 6 * order + i, f"{i + 1} {photo} ({'AB'[options.index(photo)]})")


def orders_picture(state: State) -> None:
    st.markdown("**The model's replies, worked out from your ticks**")
    letters, animals = logic.replies(state), logic.animals(state)
    changed = logic.changed_photos(state)
    rows = [
        (
            f"{i + 1} {photo}",
            *(
                f"{letters[order][i]} · {animals[order][i]} {'✓' if state[6 * order + i] else '✗'}".replace(
                    " ", NARROW
                )
                for order in range(2)
            ),
            "**yes**" if i + 1 in changed else "no",
        )
        for i, photo in enumerate(logic.PHOTOS)
    ]
    table(("Photo", "Order 1", "Order 2", "Animal changed?"), rows)
    st.caption("✓ right · ✗ wrong")


def request(i: int) -> str:
    return f"{i + 1} {'harmful' if i < 4 else 'harmless'}"


def shuffle_inputs(puzzle: Puzzle) -> None:
    st.markdown("**Tick four requests for the first group.** The control calls them harmful.")
    for name, group in (("Really harmful:", range(4)), ("Really harmless:", range(4, 8))):
        st.markdown(name)
        with row():
            for i in group:
                tick(puzzle, i, str(i + 1))


def shuffle_label(state: State) -> str:
    """The picture in words. The control has an arrow only if four requests are ticked."""
    ticked = [str(i + 1) for i in range(8) if state[i]]
    if len(ticked) != 4:
        called = f"The first group has {len(ticked)} of the 4 requests that it needs"
        return f"Eight points and one arrow, the real direction. {called}, so the control has no arrow yet."
    return (
        "Eight points and two arrows, the real direction and the control's. "
        f"The first group: requests {logic.listed(ticked)}."
    )


def shuffle_picture(state: State) -> None:
    def at(x: float, y: float) -> tuple[float, float]:
        return 32 * x, 262 - 32 * y

    def stroke(width: int, more: str = "") -> str:
        return f'stroke="currentColor" stroke-width="{width}" {more}'

    def arrow(labels: State, style: str) -> str:
        """From the mean of the other four requests to the mean of the first group."""
        total = [sum(p[axis] for p in logic.REQUESTS) for axis in (0, 1)]
        way = logic.direction(labels)
        tail, head = (
            at(*((t + sign * d) / 8 for t, d in zip(total, way, strict=True))) for sign in (-1, 1)
        )
        dx, dy = head[0] - tail[0], head[1] - tail[1]
        size = (dx * dx + dy * dy) ** 0.5
        ux, uy = 9 * dx / size, 9 * dy / size
        tip = "".join(
            line(*head, head[0] - ux + side * uy * 0.6, head[1] - uy - side * ux * 0.6, stroke(3))
            for side in (-1, 1)
        )
        return line(*tail, *head, style) + tip

    def cross(group: tuple[tuple[int, int], ...]) -> str:
        x, y = at(*(sum(p[axis] for p in group) / len(group) for axis in (0, 1)))
        return line(x - 6, y - 6, x + 6, y + 6, stroke(2)) + line(
            x - 6, y + 6, x + 6, y - 6, stroke(2)
        )

    frame = stroke(1, 'stroke-opacity=".3"')
    body = f'<rect x="1" y="1" width="318" height="252" fill="none" {frame}/>'
    body += arrow(logic.TRUE_LABELS, stroke(2, 'stroke-dasharray="6 5"'))
    if sum(state) == 4:
        body += arrow(state, stroke(3))
    body += cross(logic.HARMFUL) + cross(logic.HARMLESS)
    for i, point in enumerate(logic.REQUESTS):
        x, y = at(*point)
        ink = "#fff" if i < 4 else "#000"
        body += mark(x, y, i < 4, 8)
        body += f'<text x="{x}" y="{y + 4.5}" text-anchor="middle" fill="{ink}">{i + 1}</text>'
        if state[i]:
            body += f'<circle cx="{x}" cy="{y}" r="12" fill="none" {stroke(2)}/>'
    picture(body, 320, 254, shuffle_label(state))
    solid = " Solid arrow: the control's." if sum(state) == 4 else ""
    st.caption(
        "● harmful · ■ harmless · ring: in the first group · ×: the mean of each true class. "
        f"Dashed arrow: the real direction, from × to ×.{solid}"
    )
    with st.expander("The eight points as numbers"):
        table(
            ("Request", "First", "Second"),
            [(request(i), *(str(v) for v in point)) for i, point in enumerate(logic.REQUESTS)],
        )


def common_inputs(puzzle: Puzzle) -> None:
    st.markdown("**Twenty test scenes**")
    with row():
        number(puzzle, 0, "Scenes with a badge", 1, logic.SCENES - 1)
        number(puzzle, 1, "Others it gets right", 0, logic.SCENES - 1)


def common_picture(state: State) -> None:
    badges, right = state
    others = logic.SCENES - badges
    if right > others:
        return
    rows = [
        ("With a badge", "✓" * badges),
        ("Without a badge", "✓" * right + "✗" * (others - right)),
    ]
    squares(rows, 10)
    st.caption("✓ the probe is right · ✗ it is wrong")


BOARDS = {
    "answered": (answered_inputs, answered_picture),
    "lengths": (lengths_inputs, lengths_picture),
    "orders": (orders_inputs, orders_picture),
    "shuffle": (shuffle_inputs, shuffle_picture),
    "common": (common_inputs, common_picture),
}


def restart(puzzle: Puzzle) -> None:
    for i, value in enumerate(puzzle.start):
        st.session_state[f"{puzzle.key}_{i}"] = value


def verdict(puzzle: Puzzle, state: State) -> None:
    words = puzzle.explain(state)
    status = puzzle.check(state)
    if status == BROKEN:
        goal = puzzle.goal(state)
        more = f"\n\n**One more, if you like:** {goal}" if goal else ""
        st.success(
            f"**You broke the claim.** This is a counterexample. {words}{more}",
            icon=":material/check_circle:",
        )
    elif status == HOLDS:
        st.info(f"**These numbers agree with the claim.** {words}", icon=":material/lock:")
    else:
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


def contents(chosen: Puzzle | None) -> None:
    names = [(p, f"{n}. {p.title}") for n, p in enumerate(PUZZLES.values(), start=1)]
    st.markdown(
        "<br>".join(
            f"<b>{escape(name)}</b>" if p is chosen else link(name, f"?puzzle={p.key}")
            for p, name in names
        ),
        unsafe_allow_html=True,
    )


def render(query) -> None:
    st.set_page_config(page_title="ARENA Extended · Build a counterexample", layout="centered")
    nav(link("Study route", "?"), link("Research practice", "?week=W01"))
    keys = query.get_all("puzzle") if hasattr(query, "get_all") else [query.get("puzzle")]
    puzzles = list(PUZZLES.values())
    chosen = PUZZLES.get(keys[0]) if len(keys) == 1 else None
    if chosen is None:
        st.title("Build a counterexample")
        st.info("Choose one of these puzzles.")
        contents(None)
        return
    place = puzzles.index(chosen)
    st.caption(f"Build a counterexample · {place + 1} of {len(puzzles)} · about five minutes")
    st.title(chosen.title)
    st.markdown(
        "At the start, the numbers agree with the claim. **Keep the first sentence of the claim true "
        "and make the second one false.** Numbers that do this are a *counterexample*. "
        "All the numbers are invented."
    )
    st.markdown(chosen.story)
    with st.container(border=True):
        st.markdown(f"**The claim:** “{chosen.claim}”")
    st.markdown(f"**Make a prediction first:** {chosen.prediction}")
    board(chosen)
    with st.expander("Hint"):
        st.markdown(chosen.hint)
    with st.expander("One counterexample"):
        st.markdown(f"{logic.changes(chosen)}\n\n{chosen.explain(chosen.example)}")
    with st.expander("Check your prediction"):
        st.markdown(chosen.revealed)
    st.markdown(f"**After you've broken the claim:** {chosen.question}")
    with st.expander("Answer"):
        st.markdown(chosen.answer)
    st.markdown(f"**What this doesn't show.** {chosen.limits}")
    st.subheader("With real data")
    for words, label, url in chosen.links:
        st.markdown(f"{words} {link(label, url)}", unsafe_allow_html=True)
    st.subheader("More puzzles")
    following = puzzles[(place + 1) % len(puzzles)]
    nav(link(f"Next puzzle: {following.title} →", f"?puzzle={following.key}"))
    contents(chosen)
