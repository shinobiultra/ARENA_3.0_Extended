"""Lesson 5.8 must keep earlier runs and unrelated files, even when reusing an output root."""

import pytest

from chapter5_modern_architectures.exercises.part8_diffusion_language_models.utils import (
    create_run_directory,
)


@pytest.fixture(params=["custom", "default"])
def output_paths(request, tmp_path, monkeypatch):
    section = tmp_path / "lesson"
    if request.param == "custom":
        parent = tmp_path / "my results"
        monkeypatch.setenv("ARENA_DIFFUSION_OUTPUT_DIRECTORY", str(parent))
    else:
        parent = section / "artifacts" / "learner_text_run"
        monkeypatch.delenv("ARENA_DIFFUSION_OUTPUT_DIRECTORY", raising=False)
    return section, parent


def test_two_launches_preserve_files_and_symlinks(output_paths, tmp_path):
    section, parent = output_paths
    previous = parent / "run-previous"
    previous.mkdir(parents=True)
    (previous / "checkpoint.pt").write_bytes(b"saved weights")
    (parent / "notes.txt").write_text("keep this")
    other = tmp_path / "unrelated"
    other.mkdir()
    figure = "diffusion_copy_controls.png"
    (other / figure).write_bytes(b"unrelated figure")
    (parent / "figures").symlink_to(other, target_is_directory=True)

    first = create_run_directory(section)
    (first / "figures" / figure).write_bytes(b"first figure")
    second = create_run_directory(section)
    assert first.parent == second.parent == parent
    assert first != second
    assert (second / "figures").is_dir()
    assert not (second / "figures" / figure).exists()
    (second / "figures" / figure).write_bytes(b"second figure")
    assert (first / "figures" / figure).read_bytes() == b"first figure"
    assert (previous / "checkpoint.pt").read_bytes() == b"saved weights"
    assert (parent / "notes.txt").read_text() == "keep this"
    assert (parent / "figures").readlink() == other
    assert (other / figure).read_bytes() == b"unrelated figure"


def test_creates_missing_parent(output_paths):
    section, parent = output_paths
    run = create_run_directory(section)
    assert run.parent == parent
    assert (run / "figures").is_dir()


def test_output_parent_is_a_file(output_paths):
    section, parent = output_paths
    parent.parent.mkdir(parents=True, exist_ok=True)
    parent.write_bytes(b"keep this file")
    with pytest.raises(FileExistsError):
        create_run_directory(section)
    assert parent.read_bytes() == b"keep this file"
