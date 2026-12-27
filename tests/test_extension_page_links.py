"""Finite local page downloads and figures: source-only rendering tests."""

import base64
import importlib.util
import re
import shutil
from pathlib import Path
from urllib.parse import unquote

import pytest


_MODULE_PATH = Path(__file__).resolve().parents[1] / "infrastructure/extension/page_links.py"
_SPEC = importlib.util.spec_from_file_location("candidate_page_links", _MODULE_PATH)
page_links = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(page_links)
ROOT = Path.cwd()

# Independently supplied breadth-audit target identities; no target discovery.
CASES = [
    (
        "chapter16_shapley_attribution_baselines/instructions/pages/02_[16.2]_KernelSHAP_and_PartitionSHAP.md",
        "../../exercises/part1_exact_shapley/16.1_Exact_Shapley_on_Ground-Truth_Games_exercises.ipynb",
        "chapter16_shapley_attribution_baselines/exercises/part1_exact_shapley/16.1_Exact_Shapley_on_Ground-Truth_Games_exercises.ipynb",
    ),
    (
        "chapter16_shapley_attribution_baselines/instructions/pages/04_[16.4]_SAGE_Global_Importance.md",
        "../../exercises/part1_exact_shapley/16.1_Exact_Shapley_on_Ground-Truth_Games_exercises.ipynb",
        "chapter16_shapley_attribution_baselines/exercises/part1_exact_shapley/16.1_Exact_Shapley_on_Ground-Truth_Games_exercises.ipynb",
    ),
    (
        "chapter16_shapley_attribution_baselines/instructions/pages/10_[16.10]_Influence_Functions_and_TracIn.md",
        "../../exercises/part9_data_shapley/16.9_Data_Shapley_in_One_Training_Run_exercises.ipynb",
        "chapter16_shapley_attribution_baselines/exercises/part9_data_shapley/16.9_Data_Shapley_in_One_Training_Run_exercises.ipynb",
    ),
    (
        "chapter16_shapley_attribution_baselines/instructions/pages/11_[16.11]_Datamodels_and_Dataset_Cartography.md",
        "../../exercises/part10_influence_tracin/16.10_Influence_Functions_and_TracIn_exercises.ipynb",
        "chapter16_shapley_attribution_baselines/exercises/part10_influence_tracin/16.10_Influence_Functions_and_TracIn_exercises.ipynb",
    ),
]


@pytest.mark.parametrize("page,old,target", CASES)
def test_audited_destinations_download_or_embed_exact_canonical_bytes(page, old, target):
    source = f"![Visible control]({old})" if Path(target).suffix in {".png", ".svg"} else f"[Original label]({old})"
    rendered = page_links.rewrite_page_links(source, ROOT / page)
    payload = (ROOT / target).read_bytes()
    match = re.search(r"data:([^;]+)(?:;charset=utf-8)?;base64,([A-Za-z0-9+/=]+)", rendered)
    assert match is not None
    assert base64.b64decode(match[2]) == payload
    if source.startswith("!"):
        assert rendered.startswith("![Visible control](data:image/")
    else:
        assert f'download="{Path(target).name}"' in rendered
        assert "Original label" in rendered
        if target.endswith(".ipynb"):
            assert "lesson notebook download" in rendered
    assert page_links.rewrite_page_links(rendered, ROOT / page) == rendered


@pytest.fixture
def local_figure(tmp_path, monkeypatch):
    page = "chapter5_modern_architectures/instructions/pages/05_[5.5]_Figure_Fixture.md"
    old = "media/fixture_figure.svg"
    target = "chapter5_modern_architectures/exercises/part3_fixture/media/fixture_figure.svg"
    monkeypatch.setitem(page_links._PAGE_LINKS, page, {old: (target, "", "source document")})
    destination = tmp_path / target
    destination.parent.mkdir(parents=True)
    destination.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"></svg>')
    markdown = tmp_path / page
    markdown.parent.mkdir(parents=True)
    markdown.write_text("Untouched raw lesson\n")
    return markdown, old, destination


def test_only_exact_allowlisted_page_and_link_destination_are_rewritten(local_figure):
    page, old, _ = local_figure
    text = f"![control]({old})"
    assert page_links.rewrite_page_links(text, page.with_name("unregistered.md")) == text
    other_chapter = page.parents[3] / "other_chapter/instructions/pages" / page.name
    assert page_links.rewrite_page_links(text, other_chapter) == text
    unknown = "[external](https://example.test/file.svg) [unknown](media/unknown.svg)"
    assert page_links.rewrite_page_links(unknown, page) == unknown


def test_code_fences_inline_code_and_plain_paths_remain_unchanged(local_figure):
    page, old, _ = local_figure
    link = f"![control]({old})"
    protected = f"````python\n{link}\n````\n~~~text\n{link}\n~~~\n`{link}`\n{old}\n"
    assert page_links.rewrite_page_links(protected, page) == protected
    assert "data:image/svg+xml;base64," in page_links.rewrite_page_links(link, page)


def test_missing_exact_target_fails_without_selecting_a_nearby_alternative(local_figure):
    page, old, destination = local_figure
    destination.rename(destination.with_name("similar.svg"))
    with pytest.raises(FileNotFoundError):
        page_links.rewrite_page_links(f"![control]({old})", page)


def test_symlink_target_cannot_escape_chapter_or_change_approved_identity(local_figure, tmp_path):
    page, old, destination = local_figure
    outside = tmp_path / "outside.svg"
    destination.rename(outside)
    destination.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        page_links.rewrite_page_links(f"![control]({old})", page)


def test_html_download_labels_escape_markup_and_keep_exact_filename():
    page, old, target = next(case for case in CASES if case[2].endswith(".ipynb"))
    rendered = page_links.rewrite_page_links(f'[unsafe <script> & "label"]({old})', ROOT / page)
    assert '<script>' not in rendered
    assert '&lt;script&gt; &amp; &quot;label&quot;' in rendered
    assert f'download="{Path(target).name}"' in rendered


def test_rendering_does_not_modify_raw_page_or_target(local_figure):
    page, old, target = local_figure
    before = page.read_bytes(), target.read_bytes()
    page_links.rewrite_page_links(f"![control]({old})", page)
    assert (page.read_bytes(), target.read_bytes()) == before


@pytest.mark.parametrize("page", sorted({case[0] for case in CASES}))
def test_actual_complete_pages_replace_every_audited_link_without_changing_code_fences(page):
    path = ROOT / page
    source = path.read_text(encoding="utf-8")
    rendered = page_links.rewrite_page_links(source, path)
    for case_page, old, _ in CASES:
        if case_page == page:
            assert f"]({old})" in source
            assert f"]({old})" not in rendered
    assert re.findall(r"```.*?```", rendered, re.S) == re.findall(r"```.*?```", source, re.S)
    assert path.read_text(encoding="utf-8") == source


def extension_pages():
    """The pages of chapters 5 and up, plus 0.6, 0.7 and 1.6; the others are upstream's."""
    for page in sorted(ROOT.glob("chapter*/instructions/pages/*.md")):
        number = re.search(r"\[(\d+)\.(\d+)", page.name)
        if number and (int(number[1]) >= 5 or number.groups() in {("0", "6"), ("0", "7"), ("1", "6")}):
            yield page


@pytest.mark.parametrize("page", list(extension_pages()), ids=lambda page: re.search(r"\[(.+?)\]", page.name)[1])
def test_relative_links_lead_somewhere_from_the_page(page):
    text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S)
    targets = re.findall(r"\]\((?!https?:|#|mailto:|data:)([^)\s]+)\)", text)
    targets += re.findall(r'(?:href|src)="(?!https?:|#|data:)([^"]+)"', text)
    dead = {t for t in targets if not (page.parent / unquote(t.split("#")[0])).exists()}
    assert not dead, f"these links lead nowhere from {page.name}: {sorted(dead)}"
