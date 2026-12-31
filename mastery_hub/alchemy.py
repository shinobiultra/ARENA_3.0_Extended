"""Read the seven authored notebooks without importing or executing a lesson."""

from __future__ import annotations

import io
import json
from html import escape
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from infrastructure.extension.route import COMPANION_LABS, LAB_COMMAND, companion_materials
from research_track.library import PILOTS, pilot_available

SCORER = "infrastructure/extension/learner/quiz.py"
QUESTIONS = {
    "u01": "Which width would you choose at equal updates? What about equal estimated training work?",
    "u02": "If two AdamW settings shrink idle weights equally, do they learn the same predictor?",
    "u03": "Can you make a network’s loss look sharper without changing any prediction?",
    "u04": "Which shortcut carries a single bit across a longer delay?",
    "u05": "How can adding an entire layer leave every logit unchanged?",
    "u06": "Is the model learning a symmetry or recognizing the same family twice?",
    "u07": "Which payment rule would you choose to get the most parcels delivered?",
}


def notebooks(route, root: Path, unit: str) -> dict[str, Path]:
    links = dict(companion_materials(route, unit, root))
    return {
        k: root / links[label]
        for k, label in (("exercises", "companion notebook"), ("solutions", "worked notebook"))
        if label in links
    }


def pack(route, root: Path, units) -> bytes:
    """Preserve the relative path that setup cells use to find the shared scorer."""
    files = [root / SCORER]
    for unit in units:
        books = notebooks(route, root, unit)
        if set(books) != {"exercises", "solutions"}:
            raise ValueError(f"Missing notebook in {unit}")
        files.extend(books.values())
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        for path in files:
            if path.resolve() != path or not path.is_relative_to(root):
                raise ValueError("Expected a regular course file")
            archive.writestr(
                ZipInfo(path.relative_to(root).as_posix()),
                path.read_bytes(),
                compress_type=ZIP_DEFLATED,
            )
    return stream.getvalue()


def render(st, route, root: Path, query) -> None:
    st.set_page_config(page_title="ARENA Extended — Alchemy", layout="centered")
    st.markdown(
        '<a href="?section=0.6&part=1" target="_self">Study route</a> · '
        '<a href="?week=W01" target="_self">Research practice</a> · '
        '<a href="https://deep-learning-alchemy.github.io/">Stanford CS 312 ↗</a>',
        unsafe_allow_html=True,
    )
    st.title("Deep Learning Alchemy")
    ids = query.get_all("alchemy") if hasattr(query, "get_all") else [query.get("alchemy")]
    if (
        len(ids) != 1
        or ids[0] not in QUESTIONS
        or any(k in query for k in ("week", "guide", "part", "section", "practice"))
    ):
        st.info(
            "Choose one unit, for example ?alchemy=u01. Use a separate URL for a research week or lesson."
        )
        return
    unit = ids[0]
    st.markdown(
        " &nbsp; · &nbsp; ".join(
            f'<a href="?alchemy={k}" target="_self">{k[-1]}. {escape(route.companions[k]["title"])}</a>'
            if k != unit
            else f'**{k[-1]}. {route.companions[k]["title"]}**'
            for k in QUESTIONS
        ),
        unsafe_allow_html=True,
    )
    st.header(QUESTIONS[unit])
    if pilot_available(unit):
        week = PILOTS[unit][0]
        st.markdown(
            f'<a href="?week={week}&amp;practice={unit}" target="_self">Try the pilot for unit {unit[-1]}</a>',
            unsafe_allow_html=True,
        )
    books = notebooks(route, root, unit)
    if len(books) != 2:
        st.info("This checkout is missing a companion notebook.")
        return
    exercise = json.loads(books["exercises"].read_text(encoding="utf-8"))
    # Written exercises have a heading but no tagged function to implement.
    count = sum(
        line.startswith("### Exercise ")
        for cell in exercise["cells"]
        if cell["cell_type"] == "markdown"
        for line in "".join(cell["source"]).splitlines()
    )
    st.caption(
        f"Unit {unit[-1]} of 7 · {count} exercises · 5 held-out questions · CPU · optional draft"
    )
    st.markdown(
        "Open **exercises.ipynb** first. Make a prediction before running each comparison. "
        "The worked version includes outputs and the quiz key. Both use the shared scorer in the download."
    )
    st.download_button(
        f"Download unit {unit[-1]} and scorer",
        pack(route, root, [unit]),
        file_name=f"ARENA-Alchemy-{unit}.zip",
        mime="application/zip",
    )
    st.markdown(
        "Unzip the folder and keep its directory structure. Start Jupyter in that folder with NumPy, "
        "Matplotlib and PyTorch installed. The notebooks run offline on a CPU. In a full checkout, use"
    )
    st.code(
        f"uv run --offline --no-sync jupyter lab {books['exercises'].relative_to(root)}",
        language="bash",
    )
    if unit == "u02":
        st.markdown(
            "For a two-dimensional warm-up, open the separate optimizer lab in the repository."
        )
        st.code(
            LAB_COMMAND.format(path=COMPANION_LABS[unit]),
            language="bash",
        )
        st.markdown(
            "With the separate study environment, replace `uv run --no-sync --offline` "
            "with `.venv-study/bin/python -m`."
        )
    st.subheader("Before you run")
    first = "".join(exercise["cells"][0]["source"])
    st.markdown(first.partition("\n")[2].strip())
    with st.expander("See all seven questions and download the collection"):
        for key, text in QUESTIONS.items():
            st.markdown(
                f'<a href="?alchemy={key}" target="_self">{key[-1]}. {escape(text)}</a>',
                unsafe_allow_html=True,
            )
        if all(len(notebooks(route, root, k)) == 2 for k in QUESTIONS):
            st.download_button(
                "Download all seven units and scorer",
                pack(route, root, QUESTIONS),
                file_name="ARENA-Alchemy.zip",
                mime="application/zip",
            )
