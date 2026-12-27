"""Expected figures stay closed until the learner has made a prediction."""

import nbformat

from infrastructure.extension.build import FIGURE_SUMMARY, ExtensionMasterFile, inline_media
from scripts import audit_no_minified_files as audit

OPEN = f"<details><summary>{FIGURE_SUMMARY}</summary>"
INTRO = '<img src="media/intro.png" width="300">'
EXPECTED = '<img src="media/curve.png" width="700">'
ALREADY = '<img src="media/runs.png" width="600">'
SOLUTIONS_ONLY = '<img src="media/answer.png" width="500">'
AFTER_SOLUTION = '<img src="media/exercise.png" width="640">'


def cell(kind, body, tags="", filters=""):
    if kind == "markdown":
        body = f"r'''\n{body}\n'''"
    return f"# ! CELL TYPE: {kind}\n# ! FILTERS: [{filters}]\n# ! TAGS: [{tags}]\n\n{body}\n\n"


MASTER = "".join(
    [
        cell("markdown", '```python\n[{"title": "One", "icon": "1-circle-fill", "subtitle": ""}]\n```'),
        cell("markdown", "# [5.1] Fixture"),
        cell("markdown", "# Introduction"),
        cell("markdown", INTRO),
        cell("markdown", "# One"),
        cell("code", "draw()"),
        cell("markdown", EXPECTED, "html"),
        cell("code", "draw_again()"),
        cell("markdown", ALREADY, "html,st-dropdown[Click to see the runs]"),
        cell("code", "draw_for_solutions()"),
        cell("markdown", SOLUTIONS_ONLY, "html", filters="soln"),
    ]
)


def build_fixture(tmp_path):
    master_path = tmp_path / "master_5_1.ipynb"
    master_path.with_suffix(".py").write_text(MASTER)
    master = ExtensionMasterFile(
        master_path=master_path,
        chapter_dir=tmp_path / "chapter5_modern_architectures",
        chapter_name_long="Chapter 5: Modern architectures",
        exercise_dir_name="part1_fixture",
        streamlit_page_name="01_[5.1]_Fixture",
    )
    master.exercises_dir.mkdir(parents=True, exist_ok=True)
    master.instructions_dir.mkdir(parents=True, exist_ok=True)
    master.generate_files(overwrite=True, verbose=False)
    page = (master.instructions_dir / "01_[5.1]_Fixture.md").read_text()
    paths = [master.exercises_dir / f"{master.colab_name}_{kind}.ipynb" for kind in ("exercises", "solutions")]
    outputs = [
        ["".join(o.data["text/html"]) for c in nbformat.read(path, as_version=4).cells for o in c.get("outputs", [])]
        for path in paths
    ]
    return page, *outputs, paths[0]


def test_expected_figures_are_hidden_once_and_only_where_the_learner_works(tmp_path):
    page, exercises, solutions, _ = build_fixture(tmp_path)
    hidden = f"{OPEN}\n\n{EXPECTED}\n\n</details>"

    assert exercises == [hidden, f"{OPEN}\n\n{ALREADY}\n\n</details>"]
    assert solutions == [EXPECTED, ALREADY, SOLUTIONS_ONLY]
    assert SOLUTIONS_ONLY not in page
    assert hidden in page
    assert page.count(OPEN) == 1
    # The master's own dropdown is kept, and no second one goes round it.
    assert f"<details><summary>Click to see the runs</summary>\n\n{ALREADY}\n\n</details>" in page
    # The introduction picture follows ordinary text, so it stays open.
    before_intro = page[: page.index(INTRO)]
    assert before_intro.count("<details") == before_intro.count("</details>")

    assert build_fixture(tmp_path)[:3] == (page, exercises, solutions)


def test_hidden_figure_is_inlined_and_passes_the_minified_file_audit(tmp_path):
    from PIL import Image

    *_, exercises = build_fixture(tmp_path)
    media = exercises.parent / "media"
    media.mkdir()
    Image.new("RGB", (64, 64), "red").save(media / "curve.png", compress_level=0)
    inline_media(exercises, media)

    html = [
        "".join(o.data["text/html"])
        for c in nbformat.read(exercises, as_version=4).cells
        for o in c.get("outputs", [])
    ][0]
    assert html.startswith(OPEN) and "data:image/png;base64," in html and 'width="700"' in html
    assert len(max(html.splitlines(), key=len)) > audit.IPYNB_MAX_LINE_LENGTH
    assert audit.minified_file_blockers([exercises]) == []


def test_the_solution_in_front_of_a_figure_stays_outside_its_dropdown(tmp_path, monkeypatch):
    exercise = """def double(x):
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return 2 * x
    # END SOLUTION


draw(double(2))"""
    monkeypatch.setitem(
        globals(), "MASTER", MASTER + cell("code", exercise) + cell("markdown", AFTER_SOLUTION, "html")
    )
    page, exercises, _, _ = build_fixture(tmp_path)

    figure = f"{OPEN}\n\n{AFTER_SOLUTION}\n\n</details>"
    assert figure in page
    assert figure in exercises
    solution = page.index("<details><summary>Solution</summary>")
    assert solution < page.index("return 2 * x") < page.index("</details>", solution) < page.index(figure)
