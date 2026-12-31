"""Source-only reading contracts: routes, full parts and untouched notebook downloads."""

import builtins
import importlib.util
import os
from pathlib import Path

import pytest
import yaml

ROOT = next(
    p
    for p in Path(__file__).resolve().parents
    if (p / "infrastructure/extension/syllabus.yaml").is_file()
)
SOURCE = Path(os.environ.get("ARENA_READER_SOURCE", ROOT / "mastery_hub/read.py"))


@pytest.fixture
def reader(monkeypatch):
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if (
            name == "st_chat"
            or name.split(".")[0]
            in {"torch", "transformers", "transformer_lens", "arena_ext", "requests", "socket"}
            or "solutions" in name
        ):
            raise AssertionError(f"Reader imported teaching/network/chat module {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    assert SOURCE.is_file(), "The standalone lesson reader is not implemented"
    spec = importlib.util.spec_from_file_location("arena_reading_candidate", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_inventory_uses_exact_current_config_and_excludes_historical_collisions(reader):
    rows = reader.inventory(ROOT)
    available = [r for r in rows if r["available"]]
    assert len(rows) == len(available) == 93
    assert len(rows) - len(available) == 0
    config = yaml.safe_load((ROOT / "infrastructure/core/config_extension.yaml").read_text())
    for row in available:
        mapping = config["conversion_map"][row["number"]]
        assert row["page"].name == mapping["streamlit_page"] + ".md"
        assert row["exercises"].parent.name == mapping["exercise_dir"]
        assert row["reference"].parent == row["exercises"].parent
    actual = {r["number"]: r["page"].name for r in available}
    assert actual["5.2"] == "02_[5.2]_Mixture_of_Experts_from_Scratch.md"
    assert actual["8.3"] == "03_[8.3]_AtP_from_Scratch.md"
    assert actual["8.4"] == "04_[8.4]_ACDC_and_Circuit_Metrics.md"
    assert actual["9.1"] == "01_[9.1]_Refusal_Directions_and_Representation_Engineering.md"
    assert actual["12.1"] == "01_[12.1]_CLIP_and_SigLIP_from_Scratch.md"
    assert actual["16.3"] == "03_[16.3]_TreeSHAP_DeepSHAP_and_Expected_Gradients.md"


def test_missing_page_is_actionable_without_historical_fallback(reader, tmp_path):
    for rel in [
        "infrastructure/extension/syllabus.yaml",
        "infrastructure/core/config_extension.yaml",
    ]:
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / rel).read_bytes())
    master = tmp_path / "infrastructure/chapters/chapter5_modern_architectures/master_5_2.py"
    master.parent.mkdir(parents=True)
    master.write_text("# authoring source, never imported\n")
    old = (
        tmp_path
        / "chapter5_modern_architectures/instructions/pages/02_[5.2]_Gemma_Scope_and_Feature_Steering.md"
    )
    old.parent.mkdir(parents=True)
    old.write_text("historical collision")
    row = next(r for r in reader.inventory(tmp_path) if r["number"] == "5.2")
    assert not row["available"]
    assert "02_[5.2]_Mixture_of_Experts_from_Scratch.md" in row["status"]
    assert "restore" in row["status"].lower()
    assert row["page"] != old


def test_raw_parts_preserve_the_complete_original_order(reader):
    for row in reader.inventory(ROOT):
        if row["available"]:
            raw = row["page"].read_text(encoding="utf-8")
            expected = [part for part in raw.split("=== NEW CHAPTER ===") if part.strip()]
            assert reader.parts(row["page"]) == expected
    assert reader.part_title("\n# Introduction\ntext", 0) == "Introduction"
    assert reader.part_title("\n## 2️⃣ Train the model\n", 2) == "2️⃣ Train the model"
    assert reader.part_title("plain text", 3) == "Part 4"


class ReadingUI:
    """Collect only the public UI boundary; any secret access is an immediate failure."""

    def __init__(self, chapter="chapter7_activation_to_language", section="7.1", part=0):
        self.chapter, self.section, self.part = chapter, section, part
        self.sidebar = self
        self.text, self.downloads = [], []

    @property
    def secrets(self):
        raise AssertionError("Reading must not access credentials")

    def set_page_config(self, **kwargs):
        pass

    def title(self, text):
        self.text.append(text)

    def markdown(self, text, **kwargs):
        self.text.append(text)

    def info(self, text):
        self.text.append(text)

    def selectbox(self, label, options, **kwargs):
        if label == "Chapter":
            return self.chapter
        if label == "Lesson":
            return next(r for r in options if r["number"] == self.section)
        return self.part

    def download_button(self, label, data, file_name, **kwargs):
        self.downloads.append((label, data, file_name))


def test_render_displays_adopted_content_and_exact_download_bytes_without_methods(reader):
    ui = ReadingUI(part=3)
    reader.render(ui, ROOT)
    rows = reader.inventory(ROOT)
    row = next(r for r in rows if r["number"] == "7.1")
    from infrastructure.extension.render_media import inline_page_media

    text = row["page"].read_bytes().decode("utf-8")
    expected = inline_page_media(text, row["page"]).split("=== NEW CHAPTER ===")[3]
    assert reader.notebook_links(expected, row, rows) in ui.text
    assert any("[7.1] Logit Lens, Tuned Lens and Patchscopes" in text for text in ui.text)
    downloads = {name: data for _, data, name in ui.downloads}
    assert downloads[row["exercises"].name] == row["exercises"].read_bytes()
    assert downloads[row["reference"].name] == row["reference"].read_bytes()
    for url in (
        "https://learn.arena.education/chapter0_fundamentals/",
        "https://learn.arena.education/chapter1_transformer_interp/",
        "https://learn.arena.education/chapter2_rl/",
        "https://learn.arena.education/chapter3_llm_evals/",
        "https://learn.arena.education/chapter4_alignment_science/",
    ):
        assert any(url in text for text in ui.text), url


def test_reader_routes_original_and_extension_destinations(reader):
    rows = reader.inventory(ROOT)
    source = next(row for row in rows if row["number"] == "14.7")
    text = (
        "[[2.2.1] DQN](../../../chapter2_rl/instructions/pages/21_%5B2.2.1%5D_DQN.md)\n"
        "[IOI](../../../chapter1_transformer_interp/exercises/part41_indirect_object_identification/)\n"
        "[0.7 Foundations Toolkit, Part\n5](../../../chapter0_fundamentals/exercises/"
        "part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb)\n"
        "[14.3](../../instructions/pages/03_%5B14.3%5D_Action-Conditioned_World_Models_and_Latent_Planning.md)"
    )
    rendered = reader.notebook_links(text, source, rows)
    assert (
        'href="https://learn.arena.education/chapter2_rl/21_dqn/" target="_blank">[2.2.1] DQN</a>'
        in rendered
    )
    assert (
        'href="https://learn.arena.education/chapter1_transformer_interp/21_ioi/" target="_blank">IOI</a>'
        in rendered
    )
    assert (
        'href="?section=0.7&amp;part=6" target="_self">0.7 Foundations Toolkit, Part 5</a>'
        in rendered
    )
    assert 'href="?section=14.3&amp;part=1" target="_self">14.3</a>' in rendered
    assert reader.notebook_links(rendered, source, rows) == rendered
    row, index, error = reader.resolve_route({"section": "0.7", "part": "6"}, rows)
    assert error is None and row is not None
    assert reader.part_title(reader.parts(row["page"])[index], index).startswith("5")


def test_reader_does_not_leave_filesystem_links_in_lesson_prose(reader):
    from infrastructure.extension.page_links import rewrite_markdown_links, rewrite_page_links

    rows = reader.inventory(ROOT)
    unresolved = []
    for row in rows:
        page = row["page"]
        text = rewrite_page_links(page.read_text(), page)

        def check_link(match, section=row["number"]):
            if not match["image"] and match["target"].startswith("../"):
                unresolved.append((section, match["target"]))
            return match[0]

        for part in text.split("=== NEW CHAPTER ==="):
            rewrite_markdown_links(reader.notebook_links(part, row, rows), check_link)
    assert unresolved == []


def test_absent_chapter_has_explicit_status_and_no_download(reader, monkeypatch):
    rows = [dict(row) for row in reader.inventory(ROOT)]
    for row in rows:
        if row["chapter"] == "chapter18_intrinsic_interpretability":
            row.update(
                available=False, status="Lesson unavailable. Restore the configured fixture page."
            )
    monkeypatch.setattr(reader, "inventory", lambda root: rows)
    ui = ReadingUI(chapter="chapter18_intrinsic_interpretability", section="18.1")
    reader.render(ui, ROOT)
    assert not ui.downloads
    assert any("not available" in text.lower() for text in ui.text)


RETIRED = (
    "practice_addons",
    "pilot_practice",
    "acdc_own_method",
    "_prediction",
    "extension_predictions",
    "extension_checkpoints",
)


def test_supplements_are_only_the_study_guide(reader):
    for section in (
        "0.6",
        "1.6",
        "5.2",
        "16.3",
        "../../private.txt",
        "/etc/passwd",
        "mastery_hub/units/u02_optimization/lesson.py",
    ):
        assert [str(path.relative_to(ROOT)) for _, path in reader.supplements(section, ROOT)] == [
            "mastery_hub/STUDY-GUIDE.md"
        ]


def test_every_lesson_downloads_its_exercises_notebook_byte_for_byte(reader):
    """The reader offers each lesson's own exercises and solutions notebooks, unchanged."""
    rows = [row for row in reader.inventory(ROOT) if row["available"]]
    assert rows
    for row in rows:
        ui = ReadingUI(chapter=row["chapter"], section=row["number"])
        reader.render(ui, ROOT)
        downloads = {name: data for _, data, name in ui.downloads}
        assert downloads == {
            row["exercises"].name: row["exercises"].read_bytes(),
            row["reference"].name: row["reference"].read_bytes(),
            "STUDY-GUIDE.md": (ROOT / "mastery_hub/STUDY-GUIDE.md").read_bytes(),
        }, row["number"]
        assert not any("blank" in label.lower() for label, _, _ in ui.downloads), row["number"]
        assert not any(word in name for name in downloads for word in RETIRED), row["number"]
