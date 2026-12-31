#!/usr/bin/env python
"""Build extension sections from ARENA master files.

This wraps the original ARENA converter in `infrastructure/core` so that extension
sections are authored exactly like the original ones: one readable master file per
section, from which the exercises notebook, solutions notebook, `solutions.py` and
Streamlit page are generated.

On top of the original pipeline it adds three things the extension needs:

1. Pages name the local notebooks instead of linking to Colab (extension lessons run locally).
2. `--execute` runs the generated solutions notebook top-to-bottom in a fresh kernel,
   and saves it with its outputs (so the solutions notebook doubles as a full set of
   expected outputs). Without `--execute`, if the code cells are unchanged since the last execution (e.g. only
   markdown was edited), the previous execution's outputs are kept.
3. Expected-output figures. In the master file, a markdown cell tagged `html` placed
   directly after a code cell is shown as that cell's output (this is how the original
   ARENA notebooks show expected plots). If that cell contains `<img src="media/NAME.png">`,
   the image produced by the code cell during `--execute` is saved to the section's
   `media/NAME.png`, and inlined into the exercises notebook so it renders anywhere.
   In the exercises notebook and on the page, that figure sits in a closed dropdown, so
   the learner can predict the result before seeing it.

Usage (from the repo root):

    uv run python infrastructure/extension/build.py 7.1 --execute
    uv run python infrastructure/extension/build.py 7.* --execute
"""

from __future__ import annotations

import argparse
import ast
import base64
import fnmatch
import json
import os
import re
import sys
import textwrap
import time
from pathlib import Path

import nbformat
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CORE = ROOT / "infrastructure" / "core"
MASTERS = ROOT / "infrastructure" / "chapters"
sys.path.insert(0, str(CORE))

from conversion import MasterFileData
from conversion import master_file as core_master_file
from conversion.cell import RATING_EMOJI, Cell, _expand_ratings
from conversion.converters import _split_into_cells

from infrastructure.extension.notebook_figures import compact_notebook_figures

FIRST_EXTENSION_CHAPTER = 5
# Spec #39 (RT9): one fresh-kernel run of a lesson gets 30 minutes of wall-clock time, no exceptions.
LESSON_TIME_LIMIT_S = 1800
# Exit status of a lesson that ran past its limit (as GNU `timeout` uses), so runners can tell it apart.
TIMEOUT_EXIT_CODE = 124
MEDIA_PATTERN = re.compile(r"""src=["']media/([\w\-]+)\.png["']""")
FIGURE_SUMMARY = "Expected figure (make your prediction first)"
RATINGS = {
    f"> {name}: {dot * n}{'⚪' * (5 - n)}": f"> {name}: {n}"
    for name, dot in RATING_EMOJI.items()
    for n in range(6)
}


def _split_extension_cells(lines: list[str]) -> list[Cell]:
    """Translate extension ratings for upstream validation, keeping the bars in saved masters."""
    converted = lines.copy()
    markdown = False
    for i, line in enumerate(lines):
        if line.startswith("# ! CELL TYPE: "):
            markdown = line == "# ! CELL TYPE: markdown"
        if markdown and line in RATINGS:
            converted[i] = RATINGS[line]
    cells = _split_into_cells(converted)
    for cell in cells:
        if cell.cell_type == "markdown":
            cell.source = _expand_ratings(cell.source)
    return cells


class ExtensionMasterFile(MasterFileData):
    """The original converter, with local-notebook page headers and hidden expected figures."""

    @property
    def cells(self) -> list[Cell]:
        return _split_extension_cells(self.master_py_path.read_text(encoding="utf-8").splitlines())

    def generate_files(
        self, overwrite: bool = False, verbose: bool = False, ruff_format: bool = False
    ) -> None:
        """Retain the extension's existing page and Python headers across upstream builds."""
        super().generate_files(overwrite, verbose, ruff_format)
        notices = {
            ".py": "".join(f"# {line}\n" for line in self.generated_notice) + "\n",
            ".md": "<!--\n" + "\n".join(self.generated_notice) + "\n-->\n\n",
        }
        for filename in self.files:
            path = Path(filename)
            if prefix := notices.get(path.suffix):
                text = path.read_text(encoding="utf-8")
                path.write_text(text.removeprefix(prefix), encoding="utf-8")

    def create_arena_files(self, verbose: bool = False) -> None:
        """Run the upstream converter, then close a dropdown over every expected-output figure."""
        split = core_master_file._split_into_cells

        def split_and_hide(lines):
            cells = _split_extension_cells(lines)
            for cell in cells:
                hide_figure_on_page(cell)
            return cells

        # The upstream converter parses the master itself; this is the one place to tag its cells.
        core_master_file._split_into_cells = split_and_hide
        try:
            super().create_arena_files(verbose)
        finally:
            core_master_file._split_into_cells = split
        # By now the converter has serialised the notebook. Only the exercises one gets dropdowns.
        exercises = json.loads(self.colab_ex_cells)
        solutions = json.loads(self.colab_soln_cells)
        for notebook in (exercises, solutions):
            notebook["metadata"].pop("generated", None)
        hide_figure_outputs(exercises["cells"])
        self.colab_ex_cells = json.dumps(exercises, indent=2)
        self.colab_soln_cells = json.dumps(solutions)

    def master_py_to_ipynb(self, overwrite: bool = False, ignore_errors: bool = False) -> None:
        """Write the saved master notebook through the schema normaliser."""
        from conversion.converters import _cells_to_notebook_data

        from infrastructure.extension.master_notebook_schema import canonical_master_notebook

        if self.master_path.exists() and not overwrite:
            raise FileExistsError(f"File {self.master_path} already exists")
        # Retain the upstream signature; ignore_errors never bypasses schema checks.
        content = canonical_master_notebook(
            _cells_to_notebook_data(self.cells), master_basename=self.master_py_path.name
        )
        self.master_path.write_text(content, encoding="utf-8")

    def get_page_links(self) -> tuple[list[str], list[str]]:
        # Extension lessons run locally (no Colab): name the notebooks in the learner's clone.
        folder = f"{self.chapter_dir.name}/exercises/{self.exercise_dir_name}/"
        notebooks = (
            f"> **Notebooks:** `{self.colab_name}_exercises.ipynb` (exercises) and "
            f"`{self.colab_name}_solutions.ipynb` (solutions), in `{folder}`"
        )
        colab_lines = [
            notebooks,
            "",
            (
                "This section is part of the ARENA extension. The solutions notebook is saved with all of its "
                "outputs, so you can use it as a reference for what every cell should produce."
            ),
            "",
            (
                "You can collapse each section so only the headers are visible, by clicking the arrow symbol on "
                "the left hand side of the markdown header cells."
            ),
        ]
        streamlit_lines = [
            notebooks,
            "",
            (
                "If you want to change to dark mode, you can do this by clicking the three horizontal lines in the "
                "top-right, then navigating to Settings → Theme."
            ),
        ]

        # Keep long paired links and guidance readable without splitting URLs.
        def readable_quotes(lines):
            result = []
            for line in lines:
                if line.startswith("> ") and len(line) > 240:
                    result.extend(
                        textwrap.wrap(
                            line[2:],
                            width=240,
                            initial_indent="> ",
                            subsequent_indent="> ",
                            break_long_words=False,
                            break_on_hyphens=False,
                        )
                    )
                else:
                    result.append(line)
            return result

        return readable_quotes(streamlit_lines), readable_quotes(colab_lines)


def hide_figure_on_page(cell) -> None:
    """Close a dropdown over an expected-figure cell on the page, and nothing but the figure.

    An expected figure is an `html` cell (the output of the code cell above it) showing `media/NAME.png`.
    Pictures in ordinary text, and figures the master already put in a dropdown, are left alone.
    """
    if (
        "html" not in cell.tags
        or "streamlit" not in cell.filters_to_matching_files()
        or not MEDIA_PATTERN.search(cell.content_str)
        or "<details" in cell.content_str
        or any(tag.startswith("st-dropdown[") for tag in cell.tags)
    ):
        return
    process = cell.process_markdown_cell

    def process_and_hide(status):
        files = process(status)
        lines = files["streamlit"]
        # The converter puts the exercise's solution in front of the figure; it stays outside.
        start = max((i + 1 for i, line in enumerate(lines) if line == "</details>"), default=0)
        figure = "\n".join(lines[start:]).strip("\n").split("\n")
        opening = f"<details><summary>{FIGURE_SUMMARY}</summary>"
        before = [*lines[:start], "\n"] if start else []
        files["streamlit"] = [*before, opening, "", *figure, "", "</details>", "\n"]
        return files

    cell.process_markdown_cell = process_and_hide


def hide_figure_outputs(cells: list[dict]) -> None:
    """Put the pre-filled expected figure under each code cell inside a closed dropdown."""
    for cell in cells:
        for output in cell.get("outputs", []):
            html = "".join(output.get("data", {}).get("text/html", ""))
            if MEDIA_PATTERN.search(html) and "<details" not in html:
                output["data"]["text/html"] = [
                    f"<details><summary>{FIGURE_SUMMARY}</summary>\n\n{html}\n\n</details>"
                ]


def load_config() -> dict:
    return yaml.safe_load((CORE / "config.yaml").read_text(encoding="utf-8"))


def find_master(section: str) -> Path:
    name = f"master_{section.replace('.', '_')}.py"
    matches = sorted(MASTERS.rglob(name))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one {name} under {MASTERS}, found {matches}")
    return matches[0]


def generate(section: str, config: dict) -> ExtensionMasterFile:
    chapter_num = int(section.split(".")[0])
    if chapter_num < FIRST_EXTENSION_CHAPTER and section not in ("0.6", "0.7", "1.6"):
        raise ValueError(
            f"{section} is an original ARENA section; build it with infrastructure/core/main.py"
        )
    mapping = config["conversion_map"][section]
    master_py = find_master(section)
    master_ipynb = master_py.with_suffix(".ipynb")
    if not master_ipynb.exists():
        master_ipynb.write_text('{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}')
    master = ExtensionMasterFile(
        master_path=master_ipynb,
        chapter_dir=ROOT / config["chapter_names"][chapter_num],
        chapter_name_long=config["chapter_names_long"][chapter_num],
        exercise_dir_name=mapping["exercise_dir"],
        streamlit_page_name=mapping["streamlit_page"],
    )
    master.exercises_dir.mkdir(parents=True, exist_ok=True)
    master.instructions_dir.mkdir(parents=True, exist_ok=True)
    master.master_py_to_ipynb(overwrite=True)
    master.generate_files(overwrite=True, verbose=False)
    prepare_instruction_page(master.instructions_dir / f"{master.streamlit_page_name}.py")
    for suffix in ("exercises", "solutions"):
        normalize_generated_notebook(master.exercises_dir / f"{master.colab_name}_{suffix}.ipynb")
    return master


def normalize_generated_notebook(path: Path) -> None:
    """Remove empty code-only fields emitted on markdown by the upstream converter.

    Apply only to generated extension notebooks; retain code outputs and reject
    unexpected nonempty fields instead of discarding possible learner evidence.
    """
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type != "code":
            if cell.get("execution_count") is not None or cell.get("outputs", []):
                raise ValueError(f"Non-code cell contains execution evidence: {path}")
            cell.pop("execution_count", None)
            cell.pop("outputs", None)
    nbformat.validate(notebook)
    nbformat.write(notebook, path)


def media_cells(nb: nbformat.NotebookNode) -> dict[int, list[str]]:
    """Map code-cell index -> media names referenced by its pre-filled html output."""
    found = {}
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        names = []
        for out in cell.get("outputs", []):
            html = out.get("data", {}).get("text/html", "")
            html = "".join(html) if isinstance(html, list) else html
            names += MEDIA_PATTERN.findall(html)
        if names:
            found[i] = names
    return found


class LessonTimeout(TimeoutError):
    """A lesson's fresh-kernel run went past its wall-clock deadline."""


def execute(path: Path, deadline: float) -> tuple[nbformat.NotebookNode, float]:
    """Run a notebook top to bottom in a fresh kernel, stopping it at `deadline` (`time.monotonic()`).

    Each cell may run only for the time left before the deadline. A failed or timed-out run is saved
    as `<name>.FAILED.ipynb` (gitignored) and the kernel's whole process group is killed.
    """
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, CellTimeoutError

    if time.monotonic() >= deadline:
        raise LessonTimeout(f"{path.name}: the time limit was used up before the kernel started")

    def time_left(cell: nbformat.NotebookNode) -> float:
        """Each cell may run only for the time left; no cell starts after the deadline."""
        left = deadline - time.monotonic()
        if left <= 0:  # nbclient would read 0 or less as "no timeout"
            raise LessonTimeout(f"{path.name}: the time limit ran out before the next cell")
        return left

    nb = nbformat.read(path, as_version=4)
    # A non-interactive MPLBACKEND (e.g. Agg, set on clusters) would stop the kernel from rendering figures inline
    os.environ.pop("MPLBACKEND", None)
    client = NotebookClient(
        nb,
        timeout_func=time_left,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
        allow_errors=False,
        # Kill the kernel's process group, so processes the lesson started can't outlive the run.
        shutdown_kernel="immediate",
    )
    start = time.time()
    failed = path.with_name(path.stem + ".FAILED.ipynb")
    try:
        client.execute()
    except (CellTimeoutError, LessonTimeout) as error:
        nbformat.write(nb, failed)
        print(f"\nTimed out. Partially executed notebook saved to {failed}")
        raise LessonTimeout(
            f"{path.name}: stopped after {time.time() - start:.0f}s, at the lesson's time limit"
        ) from error
    except CellExecutionError:
        nbformat.write(nb, failed)
        print(f"\nExecution failed. Partially executed notebook saved to {failed}")
        raise
    return nb, time.time() - start


NOISE_PATTERNS = [
    r"^W\d{4} .*\] .*$",  # torch/glog-style warnings emitted at import time
    r"^.*is an Enum subclass and is now natively supported.*$",
    r"^\[transformers\] `torch_dtype` is deprecated.*$",
    r"^Unable to import `torchao` Tensor objects.*$",
    r"^Skipping publisher trust check for .*$",  # the attention kernel that transformers loads
    r"^.*DSLDeprecationWarning: .*\n\s+from cutlass.*$",
]


def strip_environment_noise(nb: nbformat.NotebookNode) -> None:
    """Remove library warnings that say nothing about the exercises from saved stderr outputs, and shorten this
    machine's folders in every saved text: the checkout to a relative path, the home folder to `~`."""
    pattern = re.compile("|".join(NOISE_PATTERNS), flags=re.MULTILINE)
    # Kernels in an isolated venv can put its private absolute path in diagnostics.
    prefixes = {Path(sys.prefix), Path(sys.prefix).resolve()} if sys.prefix != sys.base_prefix else set()
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        kept = []
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream":
                text = out["text"]
                for prefix in prefixes:
                    text = text.replace(f"{prefix}/", ".venv/")
                out["text"] = text.replace(f"{ROOT}/", "").replace(str(Path.home()), "~")
            if out.get("output_type") == "stream" and out.get("name") == "stderr":
                text = pattern.sub("", out["text"])
                text = re.sub(r"\n{2,}", "\n", text).strip("\n")
                if not text:
                    continue
                out["text"] = text + "\n"
            kept.append(out)
        cell["outputs"] = kept


def save_media(
    executed: nbformat.NotebookNode, wanted: dict[int, list[str]], media_dir: Path
) -> list[str]:
    saved, problems = [], []
    for idx, names in wanted.items():
        images = [
            out["data"]["image/png"]
            for out in executed.cells[idx].get("outputs", [])
            if "image/png" in out.get("data", {})
        ]
        if len(images) < len(names):
            problems.append(
                f"cell {idx} produced {len(images)} image(s) but the master expects {names}"
            )
            continue
        media_dir.mkdir(exist_ok=True)
        for name, data in zip(names, images[-len(names) :]):
            (media_dir / f"{name}.png").write_bytes(base64.b64decode(data))
            saved.append(name)
    if problems:
        raise RuntimeError("Expected-output figures missing:\n  " + "\n  ".join(problems))
    return saved


def inline_media(path: Path, media_dir: Path) -> None:
    """Replace `media/NAME.png` references in pre-filled outputs with inline images."""
    nb = nbformat.read(path, as_version=4)

    def to_data_uri(match: re.Match) -> str:
        file = media_dir / f"{match.group(1)}.png"
        if not file.exists():
            return match.group(0)
        return f'src="data:image/png;base64,{base64.b64encode(file.read_bytes()).decode()}"'

    for cell in nb.cells:
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            if "text/html" in data:
                html = data["text/html"]
                html = "".join(html) if isinstance(html, list) else html
                data["text/html"] = MEDIA_PATTERN.sub(to_data_uri, html)
    nbformat.write(nb, path)


def rewrite_page_media(master: ExtensionMasterFile) -> None:
    page = master.instructions_dir / f"{master.streamlit_page_name}.md"
    rel = f"../../exercises/{master.exercise_dir_name}/media/"
    text = page.read_text(encoding="utf-8")
    text = re.sub(r"""src=(["'])media/""", rf"src=\1{rel}", text)
    # A notebook links to a neighbouring lesson as ../partN_…/; seen from the page, that folder is ../../exercises/partN_…/.
    text = re.sub(r"\]\(\.\./(part\d+_)", r"](../../exercises/\1", text)
    # The converter writes empty quote lines as "> "; drop the trailing space (renders the same).
    page.write_text(re.sub(r"(?m)^> $", ">", text), encoding="utf-8")


def prepare_instruction_page(page: Path) -> None:
    """Keep the generated display shell readable and resolve its local figures."""
    from scripts.format_rendered_python import format_rendered_python

    source = page.read_text(encoding="utf-8")
    original = 'markdown_content_file.read_text(encoding="utf-8").split('
    replacement = (
        'inline_page_media(markdown_content_file.read_text(encoding="utf-8"), '
        'markdown_content_file).split('
    )
    if original not in source:
        raise ValueError("Generated instruction loader changed; review its media routing")
    source = source.replace(original, replacement, 1)
    source = source.replace(
        "from st_dependencies import generate_toc, styling\n",
        "from st_dependencies import generate_toc, styling\n"
        "from infrastructure.extension.render_media import inline_page_media\n",
        1,
    )
    page.write_text(format_rendered_python(source), encoding="utf-8")


def code_sources(nb: nbformat.NotebookNode) -> list[str]:
    return [cell.source for cell in nb.cells if cell.cell_type == "code"]


def same_code(old: str, new: str) -> bool:
    """Whether two code cells run the same program: equal Python syntax trees.

    Blank lines, line endings and comments don't change what a cell computes, so a
    reformatted cell keeps its outputs. Anything else (including string contents)
    counts as a change. Cells that aren't plain Python (magics) must match textually.
    """
    if old == new:
        return True
    import ast

    old, new = (source.replace("\r\n", "\n").replace("\r", "\n") for source in (old, new))
    try:
        return ast.dump(ast.parse(old)) == ast.dump(ast.parse(new))
    except SyntaxError:
        return [line.rstrip() for line in old.split("\n")] == [
            line.rstrip() for line in new.split("\n")
        ]


def _silent(source: str) -> bool:
    """Whether a cell can't have shown anything: plain Python, no print calls, and no displayed last expression."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        return False
    return not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"print", "display"}
        for node in ast.walk(tree)
    )


def align_code_cells(old: list[str], new: list[str]) -> list[int | None] | None:
    """For each new code cell, the old cell whose outputs it inherits, or None for the silent first half of a split.

    A new cell matches an old one when they run the same program. An old cell may also have been split in two:
    a silent first half (no outputs to lose) followed by the rest, which together run the old program; the
    rest then inherits the old outputs. Returns None when the cells can't be aligned this way.
    """
    plan: list[int | None] = []
    i = j = 0
    while i < len(old) and j < len(new):
        if same_code(old[i], new[j]):
            plan.append(i)
            j += 1
        elif j + 1 < len(new) and _silent(new[j]) and same_code(old[i], new[j] + "\n" + new[j + 1]):
            plan += [None, i]
            j += 2
        else:
            return None
        i += 1
    return plan if i == len(old) and j == len(new) else None


def carry_over_outputs(previous: nbformat.NotebookNode | None, solutions: Path) -> bool:
    """
    If the freshly generated solutions notebook runs the same code cells as the previously executed one,
    copy the previous outputs across (so a markdown-only edit doesn't need re-execution). Returns True if it did.
    """
    if previous is None or not any(
        cell.get("outputs") for cell in previous.cells if cell.cell_type == "code"
    ):
        return False
    fresh = nbformat.read(solutions, as_version=4)
    plan = align_code_cells(code_sources(previous), code_sources(fresh))
    if plan is None:
        return False
    # Widget views reference a notebook-level state graph; keep it with the outputs.
    # Generated metadata wins conflicts except for runtime identity.
    from copy import deepcopy

    fresh.metadata = nbformat.from_dict({**deepcopy(previous.metadata), **fresh.metadata})
    for key in ("widgets", "kernelspec", "language_info"):
        if key in previous.metadata:
            fresh.metadata[key] = deepcopy(previous.metadata[key])
    old_code = [cell for cell in previous.cells if cell.cell_type == "code"]
    new_code = (cell for cell in fresh.cells if cell.cell_type == "code")
    for cell, index in zip(new_code, plan, strict=True):
        if index is None:  # the silent first half of a split cell: it never printed anything
            cell["outputs"], cell["execution_count"] = [], None
            continue
        old = old_code[index]
        cell["outputs"], cell["execution_count"] = (
            old.get("outputs", []),
            old.get("execution_count"),
        )
        cell.metadata = nbformat.from_dict({**deepcopy(old.metadata), **cell.metadata})
    old_counts = [cell.get("execution_count") for cell in old_code]
    if None in plan and old_counts == list(range(1, len(old_code) + 1)):
        # The previous run was one fresh-kernel pass; a fresh pass over the split cells numbers them in order too.
        for count, cell in enumerate((c for c in fresh.cells if c.cell_type == "code"), 1):
            cell["execution_count"] = count
            for output in cell["outputs"]:
                if output.get("output_type") == "execute_result":
                    output["execution_count"] = count
    nbformat.write(fresh, solutions)
    return True


def summarise(master: ExtensionMasterFile) -> str:
    ex = nbformat.read(master.exercises_dir / f"{master.colab_name}_exercises.ipynb", as_version=4)
    md = "\n".join(c.source for c in ex.cells if c.cell_type == "markdown")
    n_ex = len(re.findall(r"^#+ Exercise", md, flags=re.MULTILINE))
    n_code = sum(c.cell_type == "code" for c in ex.cells)
    return f"{len(ex.cells)} cells ({n_code} code), {len(md.split()):,} words of prose, {n_ex} exercises"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "sections", nargs="+", help="Section numbers or patterns, e.g. 7.1 or '7.*'"
    )
    parser.add_argument(
        "--execute", action="store_true", help="Execute the solutions notebook and save outputs"
    )
    parser.add_argument(
        "--time-limit",
        type=int,
        default=LESSON_TIME_LIMIT_S,
        help="Wall-clock seconds for each lesson's whole run with --execute (default: 30 minutes)",
    )
    args = parser.parse_args()

    config = load_config()
    available = list(config["conversion_map"])
    sections = []
    for pattern in args.sections:
        matches = [s for s in available if fnmatch.fnmatch(s, pattern)]
        matches = [s for s in matches if any(MASTERS.rglob(f"master_{s.replace('.', '_')}.py"))]
        if not matches:
            raise SystemExit(f"No extension master file matches {pattern!r}")
        sections += [s for s in matches if s not in sections]

    for section in sections:
        print(f"\n=== {section} ===")
        deadline = time.monotonic() + args.time_limit
        mapping = config["conversion_map"][section]
        chapter_dir = ROOT / config["chapter_names"][int(section.split(".")[0])]
        colab_name = mapping["streamlit_page"].split("_[")[-1].replace("]", "")
        previous_path = (
            chapter_dir / "exercises" / mapping["exercise_dir"] / f"{colab_name}_solutions.ipynb"
        )
        previous = nbformat.read(previous_path, as_version=4) if previous_path.exists() else None
        master = generate(section, config)
        solutions = master.exercises_dir / f"{master.colab_name}_solutions.ipynb"
        exercises = master.exercises_dir / f"{master.colab_name}_exercises.ipynb"
        media_dir = master.exercises_dir / "media"
        if not args.execute:
            if carry_over_outputs(previous, solutions):
                print("Code cells unchanged: kept the previous execution's outputs.")
            elif previous is not None:
                print(
                    "WARNING: code cells changed, so the solutions notebook now has no outputs. Run with --execute."
                )
        if args.execute:
            wanted = media_cells(nbformat.read(solutions, as_version=4))
            try:
                executed, seconds = execute(solutions, deadline)
            except LessonTimeout as timeout:
                print(
                    f"TIMEOUT: {section} ran past its {args.time_limit}s time limit ({timeout})",
                    flush=True,
                )
                raise SystemExit(TIMEOUT_EXIT_CODE) from timeout
            saved = save_media(executed, wanted, media_dir)
            strip_environment_noise(executed)
            nbformat.write(executed, solutions)
            solutions.with_name(solutions.stem + ".FAILED.ipynb").unlink(missing_ok=True)
            print(
                f"Executed solutions notebook in {seconds:.0f}s; saved {len(saved)} figure(s) to media/"
            )
        inline_media(exercises, media_dir)
        compact_notebook_figures(section, exercises, solutions, media_dir)
        rewrite_page_media(master)
        print(summarise(master))


if __name__ == "__main__":
    main()
