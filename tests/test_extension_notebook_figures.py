"""Image compaction keeps the saved PNG, visible outputs, and repeat-build fidelity."""

import base64
import random
import sys
from io import BytesIO
from types import SimpleNamespace

import nbformat
import pytest
from PIL import Image, ImageChops

from infrastructure.extension import build


@pytest.mark.parametrize(
    ("section", "figure_name", "format_name"),
    [
        ("12.2", "photo", "png"),
        ("12.3", "photo", "webp"),
        ("12.7", "photo", "webp"),
        ("12.7", "sam_edits", "jpeg"),
        ("13.4", "dose_curves", "webp"),
        ("13.4", "feature_gallery", "jpeg"),
    ],
)
def test_figures_survive_execute_and_rebuild(
    tmp_path, monkeypatch, section, figure_name, format_name
):
    """Run the real build branches with a stand-in for an expensive lesson kernel."""
    chapter = int(section.split(".")[0])
    chapter_dir = tmp_path / f"chapter{chapter}"
    section_dir = chapter_dir / "exercises" / "part"
    section_dir.mkdir(parents=True)
    (tmp_path / f"master_{section.replace('.', '_')}.py").touch()
    exercises = section_dir / "Title_exercises.ipynb"
    solutions = section_dir / "Title_solutions.ipynb"
    png_file = section_dir / "media" / f"{figure_name}.png"
    config = {
        "conversion_map": {section: {"exercise_dir": "part", "streamlit_page": "page_[Title]"}},
        "chapter_names": {chapter: chapter_dir.name},
    }

    size = (300, 240)
    noise = Image.frombytes("RGB", (75, 60), random.Random(12).randbytes(3 * 75 * 60))
    source = noise.resize(size, Image.Resampling.BICUBIC)
    with BytesIO() as raw:
        source.convert("RGBA").save(raw, format="PNG")
        png = raw.getvalue()
    encoded_png = base64.b64encode(png).decode("ascii")

    make_notebook = nbformat.v4.new_notebook
    make_cell = nbformat.v4.new_code_cell
    make_output = nbformat.v4.new_output
    placeholder = make_output(
        "display_data", data={"text/html": f'<img src="media/{figure_name}.png" width="100">'}
    )

    def generate(_section, _config):
        for path in (exercises, solutions):
            nbformat.write(make_notebook(cells=[make_cell("draw()", outputs=[placeholder])]), path)
        return SimpleNamespace(
            exercises_dir=section_dir, colab_name="Title", exercise_dir_name="part"
        )

    def execute(_path, _deadline):
        outputs = [
            make_output("stream", name="stdout", text="measured output\n"),
            make_output("display_data", data={"image/png": encoded_png, "text/plain": "<Figure>"}),
        ]
        return make_notebook(cells=[make_cell("draw()", outputs=outputs, execution_count=1)]), 1

    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "MASTERS", tmp_path)
    monkeypatch.setattr(build, "load_config", lambda: config)
    monkeypatch.setattr(build, "generate", generate)
    monkeypatch.setattr(build, "execute", execute)
    monkeypatch.setattr(build, "rewrite_page_media", lambda _master: None)

    monkeypatch.setattr(sys, "argv", ["build.py", section, "--execute"])
    build.main()
    assert png_file.read_bytes() == png

    fresh_exercise, fresh_solution = [
        nbformat.read(path, as_version=4).cells[0] for path in (exercises, solutions)
    ]
    assert fresh_solution.execution_count == 1
    assert fresh_solution.outputs[0].text == "measured output\n"
    bundle = fresh_solution.outputs[1].data
    assert bundle["text/plain"] == "<Figure>"
    if format_name == "webp":
        figure = bundle["text/html"].split("base64,", 1)[1].split('"', 1)[0]
    else:
        figure = bundle[f"image/{format_name}"]
    with Image.open(BytesIO(base64.b64decode(figure))) as saved:
        assert saved.size == size
        if format_name != "jpeg":
            assert not ImageChops.difference(source, saved.convert("RGB")).getbbox()
    preview = fresh_exercise.outputs[0].data["text/html"]
    assert f"data:image/{format_name};base64,{figure}" in preview
    assert 'width="100"' in preview

    monkeypatch.setattr(sys, "argv", ["build.py", section])
    build.main()
    assert png_file.read_bytes() == png
    assert nbformat.read(exercises, as_version=4).cells[0].outputs == fresh_exercise.outputs
    assert nbformat.read(solutions, as_version=4).cells[0].outputs == fresh_solution.outputs
