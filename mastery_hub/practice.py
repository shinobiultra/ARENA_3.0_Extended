"""Choose a comparison, make a prediction, then inspect one worked step at a time."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from mastery_hub import dice, flashes, opinion, practice_math, pulse
from mastery_hub.research import IDEAS, link, nav
from research_track.course import Course
from research_track.library import (
    PILOTS,
    Card,
    asset,
    available_cards,
    check_download,
    local_enabled,
    pilot_starter,
    search,
)
from research_track.transfer import PAPER_LABS

EXPERIMENTS = {
    "C17": pulse.render_pulse,
    "C18": dice.render_dice,
    "C19": flashes.render_flashes,
    "C20": opinion.render_opinion,
}


def entry(card: Card, week: str) -> str:
    target = week if week in card.weeks else card.weeks[0]
    return link(f"{target} · {card.key} · {card.title}", week=target, practice=card.key)


def _download(path: Path, label: str | None = None) -> None:
    try:
        if path.suffix == ".html":
            from mastery_hub.practice_download import bundle

            name, data = path.stem + ".zip", bundle(path)
            st.caption("Extract the entire download, then open index.html.")
        else:
            check_download(path)
            name, data = path.name, path.read_bytes()
    except OSError, ValueError:
        st.warning("The offline copy is unavailable. You can still work through the question here.")
        return
    st.download_button(
        label or "Save " + name + " for offline practice",
        data,
        file_name=name,
        mime="application/octet-stream",
    )


def details(card: Card, week: str, cards: dict[str, Card]) -> None:
    st.caption(f"{week}   /   {card.group}   /   {card.key}")
    st.title(card.title)
    st.markdown(card.prompt)
    if card.notebook:
        if card.local:
            notebook = ".arena-studio/ARENA-V/" + card.notebook
        else:
            notebook = "studio/ARENA-V/" + card.notebook
            st.markdown(
                "[Preview the exercise on GitHub]"
                f"(https://github.com/shinobiultra/ARENA_3.0_Extended/blob/integration/extension/{notebook})"
            )
        st.caption(
            "In your checkout, open this notebook in Jupyter. Keep its data files alongside it."
        )
        st.code(notebook, language=None)
    if card.key.startswith("idea-") and card.key[5:6] in IDEAS:
        nav(link("Open the guide", week=week, guide=IDEAS[card.key[5]]))
    if (lab := PAPER_LABS.get(week)) and lab[0] == card.key:
        nav(link(lab[1], week=week, guide=card.key.lower()))
    path = asset(card)
    worked = None
    if card.key in PILOTS:
        nav(link("Return to Alchemy unit " + card.key[-1], alchemy=card.key))
        try:
            starter = pilot_starter(card)
        except OSError, ValueError:
            st.warning("The starter is unavailable. You can still make a prediction here.")
            worked = path
        else:
            if starter:
                _download(starter, f"Download starter ({starter.name})")
                worked = path
            elif path:
                _download(path)  # Older packs ship a single script.
    elif path:
        _download(path)
    elif card.group == "Interactive math":
        st.warning("The offline copy is unavailable. You can still work through the question here.")
    # Studio can replace a question at the same URL while a session is open.
    identity = f"{week}-{card.key}-{hash((card.local, card.prompt, card.steps))}"
    st.text_area(
        "What do you expect, and what would change your mind?",
        key=f"forecast-{identity}",
        max_chars=2000,
        help="Scratch space only. Copy your prediction before leaving the page.",
    )
    for i, (heading, explanation) in enumerate(card.steps):
        # A closed expander still sends its contents to the browser. Gate the actual text.
        if st.toggle(heading, key=f"step-{identity}-{i}"):
            st.markdown(explanation)
    if not card.local and card.key in EXPERIMENTS:
        EXPERIMENTS[card.key]()
    if card.key == "frontier-gallery":
        from mastery_hub.gallery import render_gallery

        render_gallery()
    if worked and st.toggle("Reveal the worked solution", key=f"worked-{identity}"):
        _download(worked, f"Download worked solution ({worked.name})")
    if card.related:
        st.subheader("Try a connected case")
        for key in card.related:
            nav(entry(cards[key], week))
    if len(card.weeks) > 1:
        nav(
            *(
                link(f"Revisit in {other}", week=other, practice=card.key)
                for other in card.weeks
                if other != week
            )
        )


def render(course: Course, week: str, key: str) -> None:
    nav(
        link("Back to " + week, week=week),
        link("This week’s practice", week=week, practice="browse"),
        link("All weeks", week=week, practice="all"),
    )
    cards, warning = available_cards(course)
    if warning:
        st.warning(warning)
    elif local_enabled():
        st.caption("Local Studio · Keep this reader on your own computer.")
    if key not in {"browse", "all"}:
        if key not in cards or week not in cards[key].weeks:
            st.info("That activity is unavailable for this week. Choose an activity above.")
            return
        details(cards[key], week, cards)
        return
    scope = week if key == "browse" else None
    st.title(f"Practice for {week}" if scope else "Find a comparison")
    st.markdown(
        "Choose one activity to replace part of the week’s investigation. Keep the same write-up."
    )
    if scope:
        practice_math.render(week)
    options = sorted({c.group for c in cards.values() if not scope or scope in c.weeks})
    group = st.selectbox("Activity", ["All activities", *options], key=f"activity-{scope}")
    words = st.text_input(
        "Search questions and titles",
        key=f"search-{scope}",
        max_chars=120,
        placeholder="Try Anthropic, Goodfire, G7 or a phrase",
    )
    results = search(cards, scope, None if group == "All activities" else group, words)
    if not results:
        st.info("Try a shorter phrase or choose All activities.")
        return
    per_page = 20
    st.caption(f"{len(results)} matches" if len(results) != 1 else "1 match")
    page = 1
    if len(results) > per_page:
        page = st.number_input(
            "Page",
            min_value=1,
            max_value=(len(results) + per_page - 1) // per_page,
            value=1,
            step=1,
            key=f"list-{scope}-{group}-{words}",
        )
    for card in results[(page - 1) * per_page : page * per_page]:
        nav(entry(card, week))
        st.caption(f"{card.group} · {card.key} · {' · '.join(card.weeks)}")
