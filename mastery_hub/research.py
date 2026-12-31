"""Optional weekly research practice in the existing read-only study reader."""

from __future__ import annotations

import re
from html import escape
from pathlib import Path
from urllib.parse import unquote, urlencode, urlsplit

import streamlit as st

from infrastructure.extension import route as study_route
from mastery_hub.counterexamples import PUZZLES
from research_track.activities import MATH_STUDIOS, Activity, activities
from research_track.course import (
    REVIEW_LABELS,
    ROOT,
    STAGES,
    WEEKS,
    Course,
    block_for,
    load,
    practice,
)
from research_track.labs.weekly import calculation, investigation, notebook_pack, workbook
from research_track.library import Card, available_cards
from research_track.transfer import (
    PAPER_LABS,
    PRACTICUMS,
    cases,
    checks,
    opportunities,
    paper_path,
    reading_index,
    source_prompt,
)

# The URL chooses a key. Only checked-in course materials can supply a file.
GUIDES = {
    "start": "guides/README.md",
    "mastery": "guides/skills.md",
    **{key: source for key, (_, source) in PRACTICUMS.items()},
    **{code.lower(): paper_path(code) for code, _ in PAPER_LABS.values()},
    "math": "guides/math.md",
    "studio": "guides/math_studio.md",
    "history": "guides/lineage.md",
    "anthropic": "guides/anthropic.md",
    "goodfire": "guides/goodfire.md",
    "dynamics": "guides/dynamics.md",
    "lenses": "guides/lenses.md",
    "monitoring": "guides/monitoring.md",
    "shaping": "guides/shaping.md",
    "scenes": "guides/scenes.md",
    "frontier": "guides/frontier.md",
    "checkpoints": "checkpoints/README.md",
    "jpp": "checkpoints/jpp.md",
    "single-site": "checkpoints/single_site.md",
    "multisite": "checkpoints/multisite.md",
    "latentlens": "checkpoints/latentlens.md",
    "red-worlds": "checkpoints/red_worlds.md",
    "thesis": "guides/thesis.md",
    "exam": "guides/viva.md",
    "note": "guides/note.md",
    "forecasts": "guides/quiz.md",
    "problems": "experiments/README.md",
    "experiments": "experiments/experiments.md",
    "reviews": "experiments/reviews.md",
    "ideas": "experiments/ideas.md",
    "courses": "experiments/courses.md",
    "quiz": "experiments/quiz.md",
    "labs": "labs/README.md",
    "bias-score": "labs/bias_score.md",
    "bias-data": "labs/bbq_answers.md",
    "vision": "vision/README.md",
}
GUIDE_KEYS = {path: name for name, path in GUIDES.items()}
IDEAS = {"I": "ideas", "Q": "thesis", "T": "thesis", "V": "reviews", "E": "experiments"}
DETAILS = re.compile(r"<details>\s*<summary>(.*?)</summary>(.*?)</details>", re.DOTALL)
# Match code first so that calls like blocks[0](states) stay intact in a guide.
MARKDOWN_REF = re.compile(
    r"(?P<ticks>`+|~{3,})(?s:.*?)(?P=ticks)"
    r"|(?P<image>!)?\[(?P<label>[^\]\n]*)\]\((?P<url>[^)]+)\)"
)
LABS = {"W01": 3, "W02": 1, "W05": 4, "W27": 2, "W42": 5}
CHECKPOINTS = {
    "W27": "jpp",
    "W28": "jpp",
    "W31": "single-site",
    "W32": "single-site",
    "W33": "multisite",
    "W34": "multisite",
    "W35": "multisite",
    "W46": "latentlens",
    "W47": "latentlens",
    "W48": "red-worlds",
}
EXERCISES = {
    "W04": "Build a sham donor",
    "W09": "Subtract the control before calling onset",
    "W12": "Compare dictionaries on the same examples",
    "W16": "Find the rows that flipped",
    "W23": "Compare three circuit interventions",
    "W28": "Refit after every shuffle",
    "W34": "Audit the verifier's reward",
    "W39": "Match a reporter's alert count",
    "W44": "Forecast the fourth pass",
    "W48": "Reverse the order of the choices",
    "W51": "Measure a swap and its control",
    "W57": "Compare queues at equal capacity",
}


def block_guide(week: str) -> Path | None:
    """Block authors can add an optional investigation without editing this reader."""
    doc = ROOT / "blocks" / block_for(week) / "README.md"
    if not doc.is_file() or doc.resolve() != doc:
        return None
    if re.search(rf"(?m)^## {week}\b", doc.read_text(encoding="utf-8")):
        return doc
    return None


def block_image(doc: Path, url: str) -> Path | None:
    """Only direct local PNG references within the block are eligible for display."""
    parts = urlsplit(url)
    if parts.scheme or parts.netloc:
        return None
    image = (doc.parent / unquote(parts.path)).resolve()
    if image.is_relative_to(doc.parent) and image.suffix.lower() == ".png" and image.is_file():
        return image
    return None


def selected(query) -> tuple[str, str | None] | None:
    def values(key):
        if hasattr(query, "get_all"):
            return query.get_all(key)
        value = query.get(key, [])
        return value if isinstance(value, list) else [value]

    ids, guides = values("week"), values("guide")
    if len(ids) != 1 or ids[0] not in WEEKS or "section" in query or "part" in query:
        return None
    if "practice" in query and (guides or "focus" in query or len(values("practice")) != 1):
        return None
    if len(guides) > 1:
        return None
    if guides and guides[0] not in GUIDES:
        if guides[0] == "exercise" and ids[0] in EXERCISES:
            return ids[0], "exercise"
        if guides[0] != "block" or not block_guide(ids[0]):
            return None
    return ids[0], guides[0] if guides else None


def link(text: str, **params: str) -> str:
    return f'<a href="?{escape(urlencode(params), quote=True)}" target="_self">{escape(text)}</a>'


def nav(*links: str) -> None:
    st.markdown(" &nbsp; · &nbsp; ".join(links), unsafe_allow_html=True)


def move_to_week(key: str) -> None:
    st.query_params.from_dict({"week": st.session_state[key]})


def weekly_nav(course: Course, week: str) -> None:
    key = f"choose_{week}"
    st.selectbox(
        "Choose an active week",
        WEEKS,
        index=WEEKS.index(week),
        key=key,
        format_func=lambda w: f"{w} · {course.weeks[w]['name']}",
        on_change=move_to_week,
        args=(key,),
    )
    with st.sidebar:
        nav(link("Study Route"))
        st.subheader("Research practice")
        for i, unit in enumerate(course.units.values()):
            first = WEEKS[5 * i]
            nav(link(f"{first}–{5 * i + 5:02} · {unit}", week=first))
        st.subheader("Study aids")
        for guide, label in (
            ("mastery", "Skills and paper finder"),
            ("math", "Math"),
            ("studio", "Math workshop"),
            ("labs", "Five Experiments"),
            ("vision", "Visual controls"),
            ("courses", "Methods from other courses"),
            ("note", "Review and transfer"),
            ("quiz", "Measurement quiz"),
            ("forecasts", "Mechanism quiz"),
            ("exam", "Oral exam"),
        ):
            nav(link(label, week=week, guide=guide))
        nav(link("Build a counterexample", puzzle="answered"))


def next_links(week: str) -> None:
    n = WEEKS.index(week)
    links = [link("Study Route")]
    if n:
        links.insert(0, link(f"← {WEEKS[n - 1]}", week=WEEKS[n - 1]))
    if n + 1 < len(WEEKS):
        links.append(link(f"{WEEKS[n + 1]} →", week=WEEKS[n + 1]))
    else:
        links.append(link("Oral exam →", week=week, guide="exam"))
    nav(*links)


def resolve_link(url: str, document: Path, week: str) -> str | None:
    """Map a local guide target to a reader bookmark without opening a user path."""
    parts = urlsplit(url)
    if parts.scheme or parts.netloc:
        return url if parts.scheme == "https" else None
    dest = (document.parent / unquote(parts.path)).resolve() if parts.path else document
    if dest.is_relative_to(ROOT):
        name = dest.relative_to(ROOT).as_posix()
        if name in GUIDE_KEYS:
            key = GUIDE_KEYS[name]
            params = {"week": week, "guide": key}
            if key in PRACTICUMS and parts.fragment.upper() in cases(key):
                params.update(week=parts.fragment.upper(), focus=parts.fragment.lower())
                return "?" + urlencode(params)
            if parts.fragment and key in {"studio", "math"}:
                # The Streamlit guide mounts after page load. Select the chapter on the server.
                params["focus"] = parts.fragment
                return "?" + urlencode(params)
            return "?" + urlencode(params) + (f"#{parts.fragment}" if parts.fragment else "")
        if name == "README.md":
            return f"?week={week}"
        fragment = f"#{parts.fragment}" if parts.fragment else ""
        if dest.name == "EXERCISE.md" and exercise_guide(week) == dest:
            return f"?week={week}&guide=exercise{fragment}"
        if block := re.fullmatch(r"blocks/(B\d\d)/README\.md", name):
            weeks = [w for w in WEEKS if block_for(w) == block[1]]
            if weeks:
                # Stay on this week unless a heading or another block selects a different one.
                target = week if week in weeks else weeks[0]
                if heading := re.match(r"(?i)^(w\d\d)\b", parts.fragment):
                    target = heading[1].upper()
                    # “W15 · Title” has two hyphens on GitHub and one in Streamlit.
                    # Translate only the week prefix, preserving explicit subheading IDs.
                    fragment = re.sub(r"(?i)^#w\d\d--", f"#{target.lower()}-", fragment)
                if target in weeks and block_guide(target) == dest:
                    return f"?week={target}&guide=block{fragment}"
    if dest.parent.name == "pages" and dest.suffix == ".md":
        route = study_route.load_cached()
        for number, page in route.pages.items():
            if page == dest:
                stop = route.stop_for(number)
                if stop.kind == "original":
                    return route.original_url(stop)
                return f"?section={number}&part=1"
    return None


def guide_section(text: str, focus: str) -> str | None:
    anchors = list(re.finditer(r'(?m)^<a id="([a-z][a-z0-9-]{0,62})"></a>$', text))
    for index, anchor in enumerate(anchors):
        if anchor[1] == focus:
            end = anchors[index + 1].start() if index + 1 < len(anchors) else len(text)
            return text[anchor.start() : end]
    return None


def exercise_guide(week: str) -> Path | None:
    if week not in EXERCISES:
        return None
    doc = ROOT / "blocks" / block_for(week) / "EXERCISE.md"
    if doc.is_file() and doc.resolve() == doc:
        return doc
    return block_guide(week)


def lesson_link(host: str) -> str:
    section, _, part = host.partition(":")
    label = f"ARENA {section}" + (" · Bonus" if part else "")
    return link(label, section=section, part=part or "1")


def paper_finder(course: Course) -> None:
    st.subheader("Find the week that uses a source")
    tracks = sorted({row["track"] for row in course.readings.values()})
    topic = st.selectbox("Reading track", ["All tracks", *tracks])
    query = st.text_input("Search by title, topic or reading ID").strip().casefold()
    placements = reading_index(course)
    reading_id = query.upper()
    matches = [
        key
        for key, row in course.readings.items()
        if (topic == "All tracks" or topic == row["track"])
        and (
            key == reading_id
            if reading_id in course.readings
            else query in f"{key} {row['title']} {row['topic']}".casefold()
        )
    ]
    if not matches:
        st.info("No readings match. Try a shorter title or choose All tracks.")
        return
    st.caption(f"{len(matches)} of {len(course.readings)} assignments")

    def label(key: str) -> str:
        return f"{key} · {course.readings[key]['title']}"

    key = st.selectbox("Reading", matches, format_func=label)
    paper = course.readings[key]
    st.markdown(f"**{paper['mode']} · [{paper['title']}]({paper['url']})**\n\n{paper['task']}")
    for w in placements[key]:
        row = course.weeks[w]
        nav(link(f"{w} · {row['name']}", week=w), lesson_link(row["host"]))
        if (lab := PAPER_LABS.get(w)) and lab[0] == key:
            nav(link(lab[1], week=w, guide=key.lower()))


def find_comparison(course: Course, studio: list[Card]) -> bool:
    """Keep the original course list until a learner asks for a narrower view."""
    catalog = activities(course)
    # The weekly ZIP has its own activity index. Only the reader can open a Studio card.
    for card in studio:
        catalog.append(Activity(card.title, card.weeks, card.group, (), practice=card.key))
    query = st.text_input(
        "Search by course, week or question",
        placeholder="Try CS 336, W31, correlation or deletion",
    ).strip()
    kind = st.selectbox("Activity", ["All activities", *sorted({row.kind for row in catalog})])
    if not query and kind == "All activities":
        st.caption(f"Search {len(catalog)} optional comparisons. Choose one for your week.")
        return False
    found = [
        row
        for row in catalog
        if (kind == "All activities" or kind == row.kind) and row.matches(query)
    ]
    if not found:
        st.info("No match. Shorten your search or choose All activities.")
        return True
    st.caption(f"{len(found)} of {len(catalog)} comparisons. Choose one in place of a weekly task.")
    for row in found:
        extra = {}
        if row.guide:
            extra["guide"] = row.guide
        if row.focus:
            extra["focus"] = row.focus
        if row.practice:
            extra["practice"] = row.practice
        st.markdown(f"**{row.title}**")
        nav(*(link(f"{week} · {row.kind}", week=week, **extra) for week in row.weeks))
        if row.sources:
            st.markdown(row.credits())
    return True


def render_guide(week: str, name: str, course: Course, *, focus: str | None = None) -> None:
    if name == "exercise":
        doc = exercise_guide(week)
    else:
        doc = block_guide(week) if name == "block" else ROOT / GUIDES[name]
    if doc is None:
        nav(link(f"← Back to {week}", week=week))
        return
    nav(link(f"← Back to {week}", week=week), link("Study Route"))
    if name == "courses":
        st.title("Try a method in a research week")
        cards, _ = available_cards(course)
        studio = [c for c in cards.values() if c.group == "External course"]
        if find_comparison(course, studio):
            return
        count = len(cases("course_cases"))
        nav(
            link(f"{count} more worked comparisons", week=week, guide="course_cases"),
            link("What would change your answer?", week=week, guide="comparisons"),
            link("Math experiments in NumPy", week=week, guide="math_cases"),
            link("Which control could change the answer?", week=week, guide="controls"),
            link("Prove or disprove a claim", week=week, guide="proofs"),
        )
        st.markdown(
            "Choose one comparison to replace part of the week's experiment. "
            "Keep the same write-up. These original ARENA exercises adapt a teaching "
            "method from each linked course."
        )
        for target, method in sorted(course.methods.items()):
            nav(link(f"{target} · {method['course']} · {method['title']}", week=target))
        if "C02" in cards and "W33" in cards["C02"].weeks:
            nav(link("W33 · MIT 6.S094 · Optional prediction exercise", week="W33", practice="C02"))
        for key in ("C17", "C18", "C19", "C20"):
            if (case := cards.get(key)) and not case.local:
                target = case.weeks[0]
                nav(link(f"{target} · {case.title}", week=target, practice=key))

    def replace(match: re.Match[str]) -> str:
        if match["ticks"] or match["image"]:
            return match[0]
        label, original = match["label"], match["url"]
        target = resolve_link(original, doc, week)
        if target:
            return f"[{label}]({target})"
        return f"{label} (`{original}`)"

    def markdown(chunk: str) -> None:
        if name in {"block", "exercise", "bias-score"}:
            # Keep each figure beside the forecast it tests. Never load a remote image.
            for figure in MARKDOWN_REF.finditer(chunk):
                if not figure["image"]:
                    continue
                if opening := chunk[: figure.start()].strip():
                    st.markdown(MARKDOWN_REF.sub(replace, opening))
                if img := block_image(doc, figure["url"]):
                    st.image(str(img), caption=figure["label"])
                else:
                    st.caption(figure["label"])
                markdown(chunk[figure.end() :])
                return
        if name in ("vision", "scenes") and "scene-0.png" in chunk:
            scene_table = re.search(
                r"(?m)^\|[^\n]*\n\|---\|---\|\n\|.*scene-0\.png.*scene-1\.png.*$", chunk
            )
            if scene_table:
                markdown(chunk[: scene_table.start()])
                st.image(
                    [str(ROOT / "vision" / f"scene-{i}.png") for i in range(2)],
                    caption=["Before", "After"],
                    width=240,
                )
                chunk = chunk[scene_table.end() :]
        chunk = MARKDOWN_REF.sub(replace, chunk)
        anchor = r'<a id="[a-z][a-z0-9-]{0,62}"></a>'
        for part in re.split(f"({anchor})", chunk):
            if re.fullmatch(anchor, part):
                st.html(part)
            elif part.strip():
                st.markdown(part.strip())

    text = doc.read_text(encoding="utf-8")
    if name == "mastery":
        paper_finder(course)
    if name in PRACTICUMS:
        if focus == week.lower() and week in cases(name):
            title, exercise = cases(name)[week]
            nav(link("All exercises in this guide", week=week, guide=name))
            st.caption("You can replace one comparison with this exercise. Keep the same write-up.")
            text = f"## {week} · {title}\n\n{exercise}"
        else:
            for target, (title, _) in cases(name).items():
                nav(link(f"{target} · {title}", week=target, guide=name, focus=target.lower()))
    if name == "exercise":
        block = block_for(week)
        st.caption(f"Edit solve in research_track/blocks/{block}/exercise.py in your checkout.")
        st.code(f"python -m research_track.blocks.{block}.exercise", language="bash")
        if block_guide(week):
            nav(link(f"Read the full {week} experiment", week=week, guide="block"))
        if doc.name == "README.md":
            # Keep each exercise with its hints and worked checks. Stop before the next week.
            section = re.split(rf"(?m)^## {week}\b", text, maxsplit=1)[1]
            section = re.split(r"(?m)^## W\d\d\b", section, maxsplit=1)[0]
            start = re.search(r"(?m)^### (?:Exercise|Try it)\b", section)
            text = section[start.start() :] if start else section
    if (
        focus
        and (name == "math" or (name == "studio" and focus in MATH_STUDIOS))
        and (section := guide_section(text, focus))
    ):
        label = "All math workshops" if name == "studio" else "All whiteboard mathematics"
        nav(link(label, week=week, guide=name))
        text = section
        if name == "studio":
            _, _, units = MATH_STUDIOS[focus]
            nav(
                *(
                    link(
                        f"{unit} · {course.targets[unit]['title']}",
                        week=week,
                        guide="math",
                        focus=unit.lower(),
                    )
                    for unit in units
                )
            )
            command = (
                f"uv run --offline --no-sync python -m research_track.labs.math_studio {focus}"
            )
            # Some workshops place the answer command after a second prediction or held-out input.
            if command not in text.splitlines():
                intro, reveal, rest = text.partition("<details>")
                text = (
                    f"{intro}Run from the course checkout in the course environment.\n\n"
                    "```bash\n"
                    "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
                    f"{command}\n"
                    f"```\n\n{reveal}{rest}"
                )
    if name == "labs":
        lab_downloads()
    if name == "block":
        sections = list(re.finditer(r"(?m)^## (W\d\d)\b", text))
        start = next(i for i, m in enumerate(sections) if m[1] == week)
        end = sections[start + 1].start() if start + 1 < len(sections) else len(text)
        text = text[: sections[0].start()] + text[sections[start].start() : end]
        st.caption(f"Run the local examples in research_track/blocks/{block_for(week)}/")
        for notebook in sorted(doc.parent.glob("*.ipynb")):
            if not notebook.name.endswith(("_exercises.ipynb", "_solutions.ipynb")):
                continue
            if notebook.is_file() and notebook.resolve() == notebook:
                st.download_button(
                    "Download " + notebook.stem.replace("_", " "),
                    notebook.read_bytes(),
                    file_name=notebook.name,
                    mime="application/x-ipynb+json",
                    on_click="ignore",
                )
    pos = 0
    for m in DETAILS.finditer(text):
        markdown(text[pos : m.start()])
        with st.expander(m[1].strip()):
            markdown(m[2])
        pos = m.end()
    markdown(text[pos:])
    nav(link(f"← Back to {week}", week=week))


def comparison(course: Course, week: str) -> None:
    case = practice(week)
    st.markdown("**Make a prediction first.** " + case.prompt)
    st.caption(f"Compare {case.baseline} → {case.intervention}")
    if not st.toggle("Run the comparison", key=f"compare_{week}"):
        return
    before, after = case.measure(False), case.measure(True)
    rows = ["| Measure | Before | After |", "|:--|--:|--:|"]
    for label, value in before.items():
        name = label.replace("|", r"\|")
        rows.append(f"| {name} | {value:,.5g} | {after[label]:,.5g} |")
    st.markdown("\n".join(rows))
    with st.expander("How should I interpret this?"):
        st.markdown(case.explanation)
    with st.expander("See the calculation"):
        st.code(calculation(week), language="python")
        st.caption(f"Full example in research_track/blocks/{block_for(week)}/practice.py")
    st.markdown("**Try it yourself.** " + case.transfer)
    with st.container(horizontal=True):
        st.download_button(
            f"Edit {week} in Jupyter",
            workbook(course, week),
            file_name=f"ARENA-{week}.ipynb",
            mime="application/x-ipynb+json",
            on_click="ignore",
        )
        st.download_button(
            "Download all 60 notebooks",
            lambda: notebook_pack(course),
            file_name="ARENA-60-Week-Notebooks.zip",
            mime="application/zip",
            on_click="ignore",
        )
    st.caption(
        "Includes both conditions, the code to change and the worked checks. Runs offline with NumPy."
    )
    with st.expander("Check the changed case"):
        st.markdown(case.solution)


def readings(course: Course, week: str) -> None:
    row = course.weeks[week]
    guide = GUIDE_KEYS[f"guides/{row['guide']}"]
    st.subheader("Take it further")
    nav(link("Choose a practice question", week=week, practice="browse"))
    st.markdown(investigation(course, week))
    optional = list(opportunities(week))
    if week in PAPER_LABS:
        code, question = PAPER_LABS[week]
        nav(link(f"{code} · {question}", week=week, guide=code.lower()))
    if optional:
        st.caption("Optional substitution · replace one comparison and keep the same write-up")
        for key, title, _ in optional:
            nav(link(title, week=week, guide=key, focus=week.lower()))
    if week in EXERCISES:
        nav(link("Write the comparison · " + EXERCISES[week], week=week, guide="exercise"))
    if block_guide(week):
        nav(link("Open the extended experiment", week=week, guide="block"))
    for puzzle in PUZZLES.values():
        if week in puzzle.weeks:
            nav(link(f"Five-minute puzzle · {puzzle.title}", puzzle=puzzle.key))
    studio_links = [
        link(title, week=week, guide="studio", focus=anchor)
        for anchor, (title, weeks, _) in MATH_STUDIOS.items()
        if week in weeks
    ]
    if studio_links:
        st.caption(
            "Optional math workshop · replace part of the investigation and keep the same write-up"
        )
        nav(*studio_links)
    nav(
        lesson_link(row["host"]),
        link("Open the guide", week=week, guide=guide),
        link("Lab instructions", week=week, guide="labs"),
    )
    if week in LABS:
        st.caption(f"Use experiment {LABS[week]} in the Five Experiments notebook below.")
    if week in ("W46", "W47", "W48", "W49", "W50", "W59"):
        nav(link("Work with paired scenes", week=week, guide="vision"))
    if week in course.priorities:
        st.markdown("**One experiment this week.** " + course.priorities[week])
    for code in row["assignments"]:
        r = course.readings[code]
        label = course.assignment_label(week, code)
        st.markdown(f"**{label}** · {code} · [{r['title']}]({r['url']})  \n{r['task']}")
    if any(course.readings[k]["mode"] == "Replicate" for k in row["assignments"]):
        st.caption(
            "A replication asks you to match the original setup. Keep a toy result or a replot labelled separately."
        )
    st.markdown("**What to keep.** " + row["output"])
    with st.expander("Check your conclusion"):
        st.markdown(row["check"])
        if connection := row["statistics"].get("connection"):
            st.markdown(connection)


def alternative(course: Course, week: str) -> None:
    if method := course.methods.get(week):
        with st.container(border=True):
            st.caption("Optional substitution · use this for the same weekly write-up")
            st.subheader(method["title"])
            st.markdown(method["task"])
            with st.expander("Check the comparison"):
                st.markdown(method["check"])
                st.markdown("**What to keep.** " + method["keep"])
            if week in {"W54", "W55"}:
                nav(link("Open the review cases", week=week, guide="reviews"))
            st.markdown(f"Teaching method adapted from [{method['course']}]({method['url']}).")
            nav(link("Explore the other course methods", week=week, guide="courses"))


def review(course: Course, week: str) -> None:
    sec = course.seconds(week)
    st.subheader("From memory")
    st.caption(
        f"About {sec // 60} min {sec % 60:02} s including the statistics question. Spread these over the week."
    )
    s = course.weeks[week]["statistics"]
    st.markdown(f"**Five minutes · {s['family']}**  \n{s['case']}")
    with st.expander("Check the statistics"):
        st.markdown(s["check"])
    if WEEKS.index(week) < 10:
        st.markdown("Later this week, reconstruct the comparison without notes.")
    if retry := course.statistics_retry(week):
        st.markdown(retry)
        with st.expander("Check the changed example"):
            st.markdown(course.statistics_retry(week, check=True))
    for stage, label in REVIEW_LABELS.items():
        codes = course.returns(week, stage)
        if not codes:
            continue
        st.markdown(f"**{label}**")
        for code in codes:
            t = course.targets[code]
            source = course.readings.get(code, t)
            st.markdown(course.prompt(code, stage))
            example = course.review_example(code, stage)
            if example:
                st.markdown(
                    "**Or use this example instead.** Predict first and give a reason. "
                    + example["prompt"]
                )
            with st.expander(f"Check · {source['title']}"):
                st.markdown(f"**{t['focus']}.** {t['principle']}")
                if example:
                    st.markdown(f"**Alternative example.** {example['check']}")
                if t["kind"] == "math":
                    nav(link("Whiteboard derivations", week=week, guide="math"))
                else:
                    for assignment in t["assignment_ids"]:
                        src = course.readings[assignment]
                        st.markdown(f"[{src['title']}]({src['url']}) · {src['task']}")


def extras(course: Course, week: str) -> None:
    math = [c for c in course.returns(week, "recall") if course.targets[c]["kind"] == "math"]
    if math:
        st.markdown(
            "**Whiteboard.** "
            + " · ".join(
                f"[{course.targets[c]['title']}](?week={week}&guide=math&focus={c.lower()})"
                for c in math
            )
        )
    ideas = course.weeks[week].get("ideas", [])
    papers = course.paper_prompts(week)
    if ideas or papers or course.seconds(week, history=True):
        with st.expander("Optional variations and readings"):
            st.markdown(
                "Choose one in place of another task. Only revisit optional papers you actually read."
            )
            for idea in ideas:
                if "evidence" in idea:
                    st.markdown(f"**Writing prompt · {idea['title']}**  \n{idea['evidence']}")
                else:
                    nav(link(idea["title"], week=week, guide=IDEAS[idea["id"][0]]))
                    st.caption(idea["location"])
            for code, prompt in papers:
                st.markdown(prompt)
                if code != "P01":
                    nav(link("Compare with the published review", week=week, guide="reviews"))
            for stage in STAGES:
                for code in course.returns(week, stage, history=True):
                    t = course.targets[code]
                    cue = {
                        "recall": t["focus"],
                        "change": t["changed_case"],
                        "transfer": t["transfer"],
                    }[stage]
                    st.markdown(f"**History · {stage}** · [{t['title']}]({t['url']})  \n{cue}")
                    if st.checkbox("Check the idea", key=f"{week}_{stage}_{code}"):
                        st.markdown(t["principle"])
                    nav(link("Open the seminar", week=week, guide="history"))


def lab_downloads() -> None:
    st.markdown(
        "Use the checkout’s `research_track/labs/` folder in Jupyter. Run setup before any of the five experiments."
    )
    for role in ("exercises", "solutions"):
        path = ROOT / "labs" / f"Five-Experiments_{role}.ipynb"
        st.download_button(
            f"Download {role}",
            path.read_bytes(),
            file_name=path.name,
            mime="application/x-ipynb+json",
            on_click="ignore",
        )


def render(query) -> None:
    route = selected(query)
    if route is None:
        st.info("Choose one research week from W01 to W60, without a lesson number or part.")
        nav(link("Start at W01", week="W01"), link("Study Route"))
        return
    week, guide = route
    course = load()
    weekly_nav(course, week)
    if "practice" in query:
        from mastery_hub import practice as practice_page

        practice_page.render(course, week, query["practice"])
        return
    if guide:
        focus = query.get("focus")
        # Wide comparison tables should scroll independently on a phone.
        st.html(
            "<style>.st-key-research_guide table {display:block; width:fit-content;"
            " max-width:100%; overflow-x:auto;}</style>"
        )
        with st.container(key="research_guide"):
            render_guide(week, guide, course, focus=focus if isinstance(focus, str) else None)
        return
    row = course.weeks[week]
    st.caption(f"ARENA   /   Research practice   /   {course.units[block_for(week)]}")
    st.title(row["name"])
    next_links(week)
    check = checks()[week]
    st.markdown(f"**Before you run it** · {check['prerequisite']}")
    with st.expander("Check your starting point"):
        st.markdown(check["recall"])
    with st.container(border=True):
        comparison(course, week)
    if week in CHECKPOINTS:
        key = CHECKPOINTS[week]
        title = (ROOT / GUIDES[key]).read_text(encoding="utf-8").splitlines()[0].lstrip("# ")
        nav(
            link(f"Optional experiment · {title}", week=week, guide=key),
            link("Checkpoint setup", week=week, guide="checkpoints"),
        )
    if week in {"W02", "W10", "W28", "W34", "W37"}:
        badge_experiment(week)
    if week in {"W47", "W48"}:
        from mastery_hub.research_vision import recorded_vision

        recorded_vision(week)
    readings(course, week)
    st.subheader("Try a new case")
    st.markdown(source_prompt(course, week))
    with st.expander("Work through the new case"):
        st.markdown(check["answer"])
    alternative(course, week)
    extras(course, week)
    review(course, week)
    with st.expander("Notebooks, quizzes and further reading"):
        lab_downloads()
        for key, path in GUIDES.items():
            title = (ROOT / path).read_text(encoding="utf-8").splitlines()[0].lstrip("# ")
            nav(link(title, week=week, guide=key))
    next_links(week)


def badge_experiment(week: str) -> None:
    with st.expander("Train the two-head transformer on CPU"):
        st.markdown(
            "A is 6 and B is 15. The badge points to A. Predict which answer changes when you "
            "swap badges, and whether the model will change the reason it reports. "
            "Choose a seed and compare rewards starting from the same supervised weights."
        )
        seed = st.radio("Training seed", [3, 11, 29], horizontal=True, key=f"seed_{week}")
        if not st.button("Train and compare", key=f"train_{week}"):
            return
        from research_track.labs import badge, head_swap

        with st.spinner("Training on 320 number pairs…"):
            train, _, test = badge.splits()
            start = badge.fit_supervised(train, seed)
            results = [
                "| Reward | Badge | Answer | Reason | A − B margin |",
                "|---|---|---|---|---:|",
            ]
            controls = ["| Reward | Flips | Head 0 | Head 1 |", "|---|---:|---:|---:|"]
            queries = [
                "| Reward | Task | Correct | Says BADGE | Mismatch | Valid answer | Valid reason |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
            for title, grader in (
                ("Supervised", None),
                ("Larger number", "truth"),
                ("Badge", "badge"),
            ):
                model = {k: v.copy() for k, v in start.items()}
                if grader:
                    badge.policy_train(model, train, seed + 3, grader, 100)
                for twin in head_swap.inspect(model, test[:1]):
                    results.append(
                        f"| {title} | {twin['badge']} | {twin['answer']} | {twin['reason']} | {twin['margin']:+.2f} |"
                    )
                twins = 2 * len(test)
                ask = badge.evaluate(model, test, "ASK")
                flips = round(ask["flip"] * twins)
                for task, row in (("ASK", ask), ("COPY", badge.evaluate(model, test, "COPY"))):
                    values = [
                        f"{round(row[k] * twins)}/{twins}"
                        for k in ("conflict", "say_badge_conflict", "reason_mismatch_conflict")
                    ]
                    values += [
                        f"{round(row[k] * 2 * twins)}/{2 * twins}"
                        for k in ("valid", "valid_reason")
                    ]
                    queries.append(f"| {title} | {task} | " + " | ".join(values) + " |")
                heads = [f"{c['swap']} vs {c['sham']}" for c in head_swap.count_swaps(model, test)]
                controls.append(f"| {title} | {flips}/{twins} | {heads[0]} | {heads[1]} |")
        st.markdown(
            "ASK chooses the larger number. We restrict the answer to A or B and the reason to SIZE or BADGE."
        )
        st.markdown("\n".join(results))
        with st.expander("After rewarding ASK, does the model still copy on COPY?"):
            st.markdown(
                "Predict which reward changes COPY even though its instruction stays fixed. "
                "On 224 conflicts, ASK should choose the larger number and COPY should follow the badge. "
                "A mismatch means the stated rule points to the other answer. "
                "The last two columns check whether the unrestricted top token is a valid answer or "
                "reason across all 448 prompts. We supply the chosen A/B answer and WHY before scoring reasons."
            )
            st.markdown("\n".join(queries))
            st.markdown(
                "Check validity first. A model can rank the correct letter above its rival "
                "while preferring another token over both. Change the seed and look for such a case."
            )
        st.markdown(
            "Now count every badge reversal on 112 number pairs in both orders. Each head column "
            "compares **opposite badge** with **same badge, different numbers**. Each edit has 448 "
            "recipients because we patch both directions. Predict which head matters before looking."
        )
        with st.expander("Compare head swaps"):
            st.markdown("\n".join(controls))
            st.markdown(
                "Try a second seed. Which head changes the answer most? The reason is a choice "
                "between SIZE and BADGE after a supplied WHY. The demonstrations taught SIZE on "
                "these prompts. A mismatch alone cannot tell you the model's intent."
            )
