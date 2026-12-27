"""Make an editable, standalone copy of one reader comparison, directly from its source."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import re
import zipfile
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import nbformat as nbf

from research_track.activities import activity_index
from research_track.course import (
    BLOCKS,
    REVIEW_LABELS,
    ROOT,
    WEEKS,
    Course,
    block_for,
    practice,
)
from research_track.transfer import (
    PAPER_LABS,
    checks,
    opportunities,
    paper_path,
    reading_index,
    source_prompt,
)

REPLAY = (
    "Copy the first code cell into a new code cell immediately before the replay. "
    "Change one assumption in the copy and run it, then run the replay. "
    "Keep the original definition and table intact so Restart & Run All reproduces the comparison."
)
CHECKOUT = (
    "For optional course scripts, use the [ARENA extension]"
    "(https://github.com/shinobiultra/ARENA_3.0_Extended) checkout containing `research_track/`. "
    "If the folder is missing, select the `integration/extension` branch. "
    "Run commands from the repository root. Five Experiments lives at "
    "`research_track/labs/Five-Experiments_exercises.ipynb`."
)


@lru_cache(maxsize=len(BLOCKS))
def _starters(book: Path, _modified_ns: int) -> dict[str, str]:
    """Find the first unfinished functions checked together under each visible week heading."""
    starters = {}
    week = ""
    names: list[str] = []
    for cell in json.loads(book.read_bytes())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            # Cell IDs vary by block. Some name the function without mentioning its week.
            if heading := re.match(r"## (W\d\d)\b", source):
                week = heading[1]
                names = []
            continue
        if not week or cell["cell_type"] != "code":
            continue
        if not names and "NotImplementedError" not in source:
            continue
        # A check may follow a stub in the same cell or use two separate starter cells.
        checked = set()
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef):
                last = node.body[-1]
                if isinstance(last, ast.Raise) and last.exc is not None:
                    error = last.exc.func if isinstance(last.exc, ast.Call) else last.exc
                    if isinstance(error, ast.Name) and error.id == "NotImplementedError":
                        names.append(node.name)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                if ast.unparse(call.func).split(".")[-1].startswith("check"):
                    checked.update(arg.id for arg in call.args if isinstance(arg, ast.Name))
        if names and checked.issuperset(names):
            starters[week] = " and ".join(f"`{name}`" for name in names)
            week = ""
    return starters


def investigation(course: Course, week: str) -> str:
    """Keep the weekly comparison usable with or without the local block notebook."""
    prompt = course.weeks[week]["investigation"]
    folder = ROOT / "blocks" / block_for(week)
    try:
        books = [
            p
            for p in folder.glob("*_exercises.ipynb")
            if re.fullmatch(r"[\w-]+_exercises\.ipynb", p.name) and p.is_file() and p.resolve() == p
        ]
        if len(books) != 1:
            return prompt
        [book] = books
        names = _starters(book, book.stat().st_mtime_ns).get(week)
    except OSError, ValueError, SyntaxError, KeyError, TypeError, RecursionError:
        # Jupyter may be partway through saving the exercise notebook.
        return prompt
    if not names:
        return prompt
    path = book.relative_to(ROOT.parent).as_posix()
    return (
        f"{prompt}\n\n**Optional.** Use the {week} exercise in `{path}` "
        f"(study pack or checkout) instead of one comparison. "
        f"Follow the notebook’s setup, implement {names}, then run the checks. "
        "Keep the same write-up."
    )


@lru_cache(maxsize=len(WEEKS))
def calculation(week: str) -> str:
    """Collect the selected function, its local helpers and their imports in source order."""
    measure = practice(week).measure
    if not inspect.isfunction(measure):
        raise TypeError(f"Expected a Python function for {week}")
    module = inspect.getmodule(measure)
    if module is None:
        raise ValueError(f"No source module for {week}")
    source = inspect.getsource(module)
    lines = source.splitlines()
    nodes = ast.parse(source).body
    functions = {n.name: n for n in nodes if isinstance(n, ast.FunctionDef)}
    needed = {measure.__name__}
    visited = set()
    while pending := needed.intersection(functions) - visited:
        for name in pending:
            visited.add(name)
            needed.update(n.id for n in ast.walk(functions[name]) if isinstance(n, ast.Name))

    entries = []
    for node in nodes:
        if isinstance(node, ast.FunctionDef) and node.name in visited:
            entries.append("\n\n" + "\n".join(lines[node.lineno - 1 : node.end_lineno]))
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
            (item.asname or item.name) in needed for item in node.names
        ):
            entries.append(ast.unparse(node))
    return "\n".join(entries).strip()


def review_notes(course: Course, week: str) -> str:
    """Keep the delayed prompts and their feedback with the offline experiment."""
    seconds = course.seconds(week)
    parts = [
        "## From memory",
        (
            f"Allow about {seconds // 60} min {seconds % 60:02} s across the week, including the "
            "statistics question. Reading a source for the first time counts as zero returns. "
            "Try the questions before opening the checks. After a miss, try a different example "
            "on another day. If time runs short, reduce new reading and leave skipped prompts behind."
        ),
    ]
    if WEEKS.index(week) < 10:
        parts.append("Later this week, reconstruct the statistics comparison without notes.")
    if retry := course.statistics_retry(week):
        parts.append(retry)
        parts.append(
            "<details><summary>Check the changed example</summary>\n\n"
            f"{course.statistics_retry(week, check=True)}\n\n</details>"
        )
    for history in (False, True):
        for stage, label in REVIEW_LABELS.items():
            codes = course.returns(week, stage, history=history)
            if not codes:
                continue
            prefix = "Optional history · " if history else ""
            parts.append(f"### {prefix}{label}")
            checks = []
            for code in codes:
                t = course.targets[code]
                parts.append(f"**{code}** · {course.prompt(code, stage)}")
                check = f"- **{code} · {t['focus']}** · {t['principle']}"
                if example := course.review_example(code, stage):
                    parts.append(
                        "**Or use this example instead.** Predict first and give a reason. "
                        + example["prompt"]
                    )
                    check += f"\n  - **Alternative example.** {example['check']}"
                for ref in t["assignment_ids"]:
                    reading = course.readings[ref]
                    check += f"\n  - [{reading['title']}]({reading['url']}) · {reading['task']}"
                if history:
                    check += f"\n  - [{t['title']}]({t['url']})"
                checks.append(check)
            parts.append(
                "<details><summary>Check the principles</summary>\n\n"
                + "\n".join(checks)
                + "\n\n</details>"
            )
    papers = course.paper_prompts(week)
    if papers:
        parts.append("### Optional papers · only revisit papers you read")
        parts.extend(prompt for _, prompt in papers)
    if ideas := course.weeks[week].get("ideas"):
        parts.append(
            "### Optional directions\n\nOne can replace your weekly write-up. For a third "
            "return, reconstruct the prediction and control from memory before checking "
            "the sources. A private note is enough."
        )
        for idea in ideas:
            detail = idea["evidence"] if "evidence" in idea else idea["location"]
            parts.append(f"**{idea['title']}** · {idea['kind']} · {detail}")
    return "\n\n".join(parts)


def workbook(course: Course, week: str) -> bytes:
    """Build on request. Only the small CPU comparison is included, with no learner state."""
    row = course.weeks[week]
    case = practice(week)
    if not inspect.isfunction(case.measure):
        raise TypeError(f"Expected a Python function for {week}")
    measure = case.measure.__name__
    stats = row["statistics"]
    check = checks()[week]
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    readings = "\n".join(
        f"- **{course.assignment_label(week, ref)}** · {ref} · "
        f"[{course.readings[ref]['title']}]({course.readings[ref]['url']}) · "
        f"{course.readings[ref]['task']}"
        for ref in row["assignments"]
    )
    if week in course.priorities:
        readings = f"**One experiment this week.** {course.priorities[week]}\n\n{readings}"
    if any(
        course.assignment_label(week, ref).startswith("Replicate") for ref in row["assignments"]
    ):
        readings += (
            "\n\nA replication asks you to match the original setup. "
            "Keep a toy result or a replot labelled separately."
        )
    cells = [
        md(
            f"# {week} · {row['name']}\n\n**Make a prediction first.** {case.prompt}\n\n"
            f"- **Before** · {case.baseline}\n- **After** · {case.intervention}\n\n"
            "Pick one measurement. Predict its direction and name a rival explanation. "
            "Which quantity should stay fixed?\n\n"
            "This small example runs offline with Python and NumPy. "
            "The larger investigation at the end has its own data and model requirements.",
            id="question",
        ),
        md(
            f"## Before you run it\n\n{check['prerequisite']}\n\n"
            f"<details><summary>Check your starting point</summary>\n\n{check['recall']}\n\n</details>",
            id="recall",
        ),
        code(calculation(week), id="experiment"),
        md(
            "## Compare the two conditions\n\nCheck the units before interpreting the sign.",
            id="units",
        ),
        code(
            f"before = {measure}(False)\nafter = {measure}(True)\n"
            'assert before.keys() == after.keys(), "Use the same measurements for both conditions."\n'
            "differences = {k: after[k] - before[k] for k in before}\n"
            'print(f"{\'Before\':>12} {\'After\':>12} {\'Change\':>12}   Measure")\n'
            "for k, delta in differences.items():\n"
            '    print(f"{before[k]:>12.5g} {after[k]:>12.5g} {delta:>+12.5g}   {k}")',
            id="run",
        ),
        md(
            "<details><summary>How should I interpret this?</summary>\n\n"
            f"{case.explanation}\n\n</details>\n\n## Try it yourself\n\n{case.transfer}\n\n"
            f"{REPLAY} The next cell is the replay. "
            "A new measurement has a value but no original value to subtract.",
            id="try",
        ),
        code(
            f"for changed, original in [(False, before), (True, after)]:\n"
            f"    revised = {measure}(changed)\n"
            '    print("After" if changed else "Before")\n'
            "    for name, value in revised.items():\n"
            "        if name in original:\n"
            '            print(f"  {name}: {value:.5g} (change {value - original[name]:+.5g})")\n'
            "        else:\n"
            '            print(f"  {name}: {value:.5g} (new)")\n'
            "    for name in original:\n"
            "        if name not in revised:\n"
            '            print(f"  {name}: omitted")',
            id="replay",
        ),
        md(
            "<details><summary>Check the changed case</summary>\n\n"
            f"{case.solution}\n\n</details>\n\n## Five minutes · {stats['family']}\n\n"
            f"{stats['case']}\n\n<details><summary>Check the statistics</summary>\n\n"
            f"{stats['check']}\n\n{stats['connection']}\n\n</details>",
            id="check",
        ),
        md(
            f"## Take it further · ARENA {row['host'].split(':')[0]}\n\n{investigation(course, week)}\n\n"
            f"{CHECKOUT}\n\n{readings}\n\n**What to keep.** {row['output']}\n\n"
            f"<details><summary>Check your conclusion</summary>\n\n{row['check']}\n\n</details>",
            id="next",
        ),
        md(
            f"## Try a new case\n\n{source_prompt(course, week)}\n\n"
            f"<details><summary>Work through the new case</summary>\n\n{check['answer']}\n\n</details>",
            id="transfer",
        ),
    ]
    if week in PAPER_LABS:
        reading, question = PAPER_LABS[week]
        source = course.readings[reading]
        path = f"research_track/{paper_path(reading)}"
        cells.append(
            md(
                f"## Optional paper lab · {reading}\n\n**{question}**\n\n"
                f"Write your prediction for [{source['title']}]({source['url']}). "
                f"Then open `{path}` in the study pack or your ARENA checkout. "
                "Use the lab in place of one comparison. Include one result that would change "
                "your answer in the same weekly write-up.",
                id="paper-lab",
            )
        )
    for key, title, section in opportunities(week):
        cells.append(
            md(
                f"## Optional substitution · {title}\n\n"
                "You can replace one comparison with this exercise. Keep the same write-up.\n\n"
                + section,
                id=key,
            )
        )
    if method := course.methods.get(week):
        cells.append(
            md(
                f"## Optional substitution · {method['title']}\n\n"
                "Use this for the same weekly write-up. "
                f"Teaching method adapted from [{method['course']}]({method['url']}).\n\n"
                f"{method['task']}\n\n<details><summary>Check the comparison</summary>\n\n"
                f"{method['check']}\n\n**What to keep.** {method['keep']}\n\n</details>",
                id="alternative",
            )
        )
    cells.append(md(review_notes(course, week), id="review"))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec = {"name": "python3", "language": "python", "display_name": "Python 3"}
    return nbf.writes(nb).encode("utf-8")


def notebook_pack(course: Course) -> bytes:
    """Create one reproducible offline pack from the same functions as the reader."""
    index = [
        "# ARENA research practice",
        "",
        (
            "Open a notebook in Jupyter with Python and NumPy. Predict which quantity will change "
            f"before running the comparison. {REPLAY} Write the strongest claim you would still defend."
        ),
        "",
        CHECKOUT,
        "",
        (
            "Each notebook includes the scheduled review questions for its active week. "
            "Use the final section across several days. Skip optional readings you did not choose. "
            "The 60 small comparisons run offline on CPU. The extended studies and readings have "
            "their own requirements. The ARENA reader includes the guides, derivations and oral exam."
        ),
    ]
    checksums = []
    output = BytesIO()
    with zipfile.ZipFile(output, "w") as archive:

        def add(name: str, data: bytes) -> None:
            # ZipInfo's fixed timestamp keeps otherwise identical exports byte-identical.
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
            checksums.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")

        last_block = None
        for week in WEEKS:
            block = block_for(week)
            if block != last_block:
                index.extend(["", f"## {block} · {course.units[block]}", ""])
                last_block = block
            name = f"ARENA-{week}.ipynb"
            index.append(f"- [{week} · {course.weeks[week]['name']}]({name})")
            add(name, workbook(course, week))
        index.extend(["", *activity_index(course), ""])
        index.extend(["", (ROOT / "guides/skills.md").read_text(encoding="utf-8").strip(), ""])
        index.append("# Find a paper and the weeks that use it")
        placements = reading_index(course)
        for track in sorted({r["track"] for r in course.readings.values()}):
            index.extend(["", f"## {track}", ""])
            for key, reading in course.readings.items():
                if reading["track"] == track:
                    weeks = ", ".join(f"[{w}](ARENA-{w}.ipynb)" for w in placements[key])
                    index.append(
                        f"- {key} · [{reading['title']}]({reading['url']}) · {reading['mode']} · {weeks}"
                    )
        add("START-HERE.md", ("\n".join(index) + "\n").encode())
        add("SHA256SUMS", "".join(checksums).encode())
    return output.getvalue()
