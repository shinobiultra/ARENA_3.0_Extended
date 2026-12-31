"""Exercise the same entry point as the ordinary ARENA study reader."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from mastery_hub import read, research
from research_track.course import ROOT, WEEKS, block_for, load, practice


def app(**params: str) -> AppTest:
    reader = AppTest.from_file(
        str(Path(research.__file__).with_name("read.py")), default_timeout=30
    )
    reader.query_params.update(params)
    return reader.run()


def body(reader) -> str:
    assert not reader.exception
    return "\n".join(element.value for element in reader.markdown)


@pytest.mark.parametrize(
    "bad",
    [
        {"week": "W00"},
        {"week": "W61"},
        {"week": "../W02"},
        {"week": "W1"},
        {"week": ["W01", "W02"]},
        {"week": "W10", "part": "2"},
        {"week": "W35", "section": "0.6"},
        {"guide": "math"},
        {"week": "W13", "guide": "../../README.md"},
        {"week": "W13", "guide": ["history", "math"]},
    ],
)
def test_bad_urls_cannot_select_a_week_or_file(bad):
    assert research.selected(bad) is None


def test_bad_week_has_a_way_back():
    at = app(week="W65")
    assert "W01 to W60" in at.info[0].value
    assert "?week=W01" in body(at)
    assert not at.get("download_button")


def test_exercises_cover_each_block_once():
    assert [block_for(w) for w in research.EXERCISES] == [f"B{i:02}" for i in range(1, 13)]
    assert research.selected({"week": "W03", "guide": "exercise"}) is None
    assert research.exercise_guide("../W16") is None


@pytest.mark.parametrize("week", research.EXERCISES)
def test_learner_comparison_is_local_and_has_a_worked_reveal(week):
    assert f'href="?week={week}&amp;guide=exercise"' in body(app(week=week))
    doc = research.exercise_guide(week)
    assert doc is not None and doc.parent == ROOT / "blocks" / block_for(week)
    assert (doc.parent / "exercise.py").is_file()
    at = app(week=week, guide="exercise")
    text = body(at)
    assert "solve" in text and f"Back to {week}" in text
    assert "<summary>" not in text and "<details>" not in text
    assert any("```python" in elem.value for group in at.expander for elem in group.markdown)
    assert any(f"blocks.{block_for(week)}.exercise" in c.value for c in at.code)
    assert all(f"## {w} " not in text for w in WEEKS if w != week)


def test_research_links_use_the_study_route_for_original_and_extension_lessons():
    text = body(app(week="W21", guide="block"))
    course = "https://learn.arena.education/chapter1_transformer_interp"
    assert f"[1.2]({course}/02_intro_mech_interp/)" in text
    assert f"[1.4.1]({course}/21_ioi/)" in text
    assert "[8.1](?section=8.1&part=1)" in body(app(week="W51", guide="block"))


def test_block_and_exercise_links_use_the_selected_investigation():
    for week in ("W39", "W48", "W57"):
        assert f"](?week={week}&guide=exercise)" in body(app(week=week, guide="block"))
    back = "?week=W39&guide=block#w39-which-trace-actually-matters"
    assert f"[W39 study]({back})" in body(app(week="W39", guide="exercise"))
    assert "[week 11](?week=W11&guide=block)" in body(app(week="W16", guide="block"))
    guide = ROOT / "blocks/B08/README.md"
    assert research.resolve_link("README.md", guide, "W38") == "?week=W38&guide=block"
    assert research.resolve_link("EXERCISE.md", guide, "W38") is None
    assert research.resolve_link("README.md#w55", guide, "W38") is None


def test_project_links_use_reader_headings_without_changing_other_fragments():
    thesis = ROOT / "guides/thesis.md"
    for week, title in (
        ("W05", "can-a-good-score-reward-bad-language"),
        ("W15", "does-the-representation-have-to-be-linear"),
        ("W30", "can-the-reader-say-unknown"),
        ("W45", "can-a-monitor-transfer"),
        ("W55", "would-you-get-my-number-from-my-paragraph"),
    ):
        path = f"../blocks/{block_for(week)}/README.md"
        slug = f"{week.lower()}-{title}"
        ordinary = f"{week.lower()}--{title}"
        assert f"{path}#{ordinary}" in thesis.read_text(encoding="utf-8")
        for fragment in (ordinary, slug):
            assert research.resolve_link(f"{path}#{fragment}", thesis, "W01") == (
                f"?week={week}&guide=block#{slug}"
            )
    assert research.resolve_link("../blocks/B03/README.md#an--id", thesis, "W15") == (
        "?week=W15&guide=block#an--id"
    )


def test_course_discovery_does_not_replace_lesson_routes():
    assert 'href="?week=W01"' in body(app())
    at = app(section="0.6", part="8")
    assert "Can you rate two definitions" in body(at)
    assert "week" not in at.query_params


def test_lesson_output_tables_keep_their_columns_without_restyling_code_or_guides():
    lesson = app(section="7.1", part="2")
    text = body(lesson)
    assert "<summary>Expected output</summary>" in text and "top 1    " in text
    selector = 'details > [data-testid="stMarkdownPre"]:not(:has(*))'
    styles = "\n".join(element.proto.body for element in lesson.get("html"))
    assert selector in styles
    rule = styles.split(selector)[1].split("}")[0]
    for prop in ("white-space: pre;", "overflow-x: auto;", "font-family: monospace;"):
        assert prop in rule
    guide = app(week="W21", guide="block")
    assert not guide.exception
    assert all(selector not in element.proto.body for element in guide.get("html"))


def test_lesson_links_open_the_reader_and_keep_explicit_notebook_downloads():
    intro = body(app(section="12.8", part="1"))
    anchor = '<a href="?section=12.1&amp;part=1" target="_self">'
    assert f"{anchor}12.1</a>" in intro
    assert f"**Prerequisites:** {anchor}[12.1] CLIP and SigLIP from Scratch</a>" in intro
    lesson = app(section="12.1", part="7")
    title = "12.2 CLIP Features, SAEs and Typographic Attacks"
    assert f'<a href="?section=12.2&amp;part=1" target="_self">{title}</a>' in body(lesson)
    assert len(lesson.get("download_button")) == 3
    sae = body(app(section="6.2", part="1"))
    assert 'and <a href="?section=6.1&amp;part=1" target="_self">[6.1] SAE Variants</a>' in sae
    lora = body(app(section="15.4", part="1"))
    assert '<a href="?section=15.1&amp;part=1" target="_self">15.1&#x27;s `LoRALinear`</a>' in lora
    download = body(app(section="16.2", part="1"))
    filename = "16.1_Exact_Shapley_on_Ground-Truth_Games_exercises.ipynb"
    assert f'<a download="{filename}" href="data:application/x-ipynb+json;base64,' in download
    assert ">16.1 notebook (lesson notebook download)</a>" in download


def test_only_exact_available_notebooks_in_the_same_chapter_become_lesson_links():
    rows = read.inventory(read.ROOT)
    source = next(row for row in rows if row["number"] == "12.8")
    target = next(row for row in rows if row["number"] == "12.1")
    path = "../../exercises/part1_clip_siglip/12.1_CLIP_and_SigLIP_from_Scratch_exercises.ipynb"
    link = f"[12.1 with `CLIP`]({path})"
    protected = (
        f"!{link} {path} `[example]({path})`\n"
        f"~~~text\n{link}\n~~~\n````python\n{link}\n````\n"
        f"> ```text\n> {link}\n> ```\n"
        f"    {link}\n>     {link}\n<pre>{link}</pre> <code>{link}</code>\n"
        f"[unknown]({path}.bak) [fragment]({path}#results) [query]({path}?download)\n"
        f"[external](https://example.test/{path}) [alias](../source/{path})"
    )
    text = link + "\n" + protected
    actual = read.notebook_links(text, source, rows)
    anchor = '<a href="?section=12.1&amp;part=1" target="_self">'
    assert actual == f"{anchor}12.1 with `CLIP`</a>\n" + protected
    special = f'[<em>CLIP</em> & "SigLIP"]({path})'
    assert read.notebook_links(special, source, rows) == (
        f"{anchor}&lt;em&gt;CLIP&lt;/em&gt; &amp; &quot;SigLIP&quot;</a>"
    )
    assert read.notebook_links(actual, source, rows) == actual
    assert read.notebook_links(link, source, [dict(target, available=False)]) == link
    assert read.notebook_links(link, source, [dict(target, chapter="other")]) == link


def test_week_change_resets_reveal_and_keeps_a_bookmark():
    at = app(week="W01")
    at.toggle[0].set_value(True).run()
    assert practice("W01").solution in body(at)
    at.selectbox[0].select("W60").run()
    assert load().weeks["W60"]["name"] == at.title[0].value
    assert "W60" in at.query_params["week"]
    assert not at.toggle[0].value
    assert practice("W01").solution not in body(at)


@pytest.mark.parametrize("week", WEEKS)
def test_forecast_precedes_both_arms_of_each_active_week(week):
    course = load()
    row = course.weeks[week]
    c = practice(week)
    at = app(week=week)
    first = body(at)
    assert at.title[0].value == row["name"]
    assert c.prompt in first and c.explanation not in first and c.solution not in first
    assert row["investigation"] in first and row["output"] in first
    substitution = research.investigation(course, week)
    assert first.count(substitution) == 1
    if week in course.priorities:
        assert course.priorities[week] in first
    if week in research.CHECKPOINTS:
        target = research.CHECKPOINTS[week]
        assert f'href="?week={week}&amp;guide={target}"' in first
        assert f'href="?week={week}&amp;guide=checkpoints"' in first
        assert (ROOT / research.GUIDES[target]).is_file()
    else:
        assert "Checkpoint setup" not in first
    if method := course.methods.get(week):
        assert method["task"] in first and method["url"] in first
        checks = [e for e in at.expander if e.label == "Check the comparison"]
        assert len(checks) == 1
        assert method["check"] in checks[0].markdown[0].value
        assert method["keep"] in checks[0].markdown[1].value
    assert len(at.get("download_button")) == 2
    assert not at.toggle[0].value
    after = body(at.toggle[0].set_value(True).run())
    assert [getattr(b, "label", None) for b in at.get("download_button")].count(
        f"Edit {week} in Jupyter"
    ) == 1
    assert [getattr(b, "label", None) for b in at.get("download_button")].count(
        "Download all 60 notebooks"
    ) == 1
    assert after.count(substitution) == 1
    assert "| Before | After |" in after
    assert c.explanation in after and c.transfer in after and c.solution in after
    assert block_for(week) in " ".join(c.value for c in at.caption)


@pytest.mark.parametrize("week", ["W02", "W13", "W14", "W15"])
def test_paper_lab_has_the_same_entry_from_the_finder_and_week(week):
    code, question = research.PAPER_LABS[week]
    link = research.link(question, week=week, guide=code.lower())
    finder = app(week="W36", guide="mastery")
    finder.text_input[0].set_value(code).run()
    assert link in body(finder)
    assert research.link(f"{code} · {question}", week=week, guide=code.lower()) in body(
        app(week=week)
    )
    guide = app(week=week, guide=code.lower())
    assert f"Back to {week}" in body(guide)
    assert guide.expander


@pytest.mark.parametrize(
    ("week", "guide", "reveal"),
    [
        ("W28", "jpp", "Worked example"),
        ("W32", "single-site", "Check the two gaps"),
        ("W33", "multisite", "Check the two gaps"),
        ("W46", "latentlens", "Worked answer"),
        ("W47", "latentlens", "Worked answer"),
        ("W48", "red-worlds", "Check your count"),
    ],
)
def test_checkpoint_worksheets_include_a_control_without_weights(week, guide, reveal):
    assert research.CHECKPOINTS[week] == guide
    reader = app(week=week, guide=guide)
    assert not reader.exception
    (answer,) = [e for e in reader.expander if e.label == reveal]
    assert answer.markdown and any(m.value.strip() for m in answer.markdown)


@pytest.mark.parametrize("guide", research.GUIDES)
def test_guides_are_native_and_answers_are_collapsible(guide):
    text = (ROOT / research.GUIDES[guide]).read_text(encoding="utf-8")
    at = app(week="W02", guide=guide)
    rendered = body(at)
    assert "Back to W02" in rendered
    assert "<details>" not in rendered and "<summary>" not in rendered
    assert len(at.expander) == text.count("<details>")
    if guide in {"scenes", "vision"}:
        assert "scene-0.png" not in rendered and (at.get("image") or at.get("imgs"))
    if guide == "exam":
        assert "?week=W02&guide=math&focus=m02" in rendered
        assert "?week=W02&guide=studio&focus=bootstrap" in rendered
    if guide == "forecasts":
        assert "?week=W02&guide=labs" in rendered
        assert len(at.expander) == 2
        assert ".3480" in at.expander[0].markdown[0].value
        assert "118/128" in "\n".join(section.value for section in at.expander[1].markdown)
    if guide == "labs":
        assert [getattr(b, "label", None) for b in at.get("download_button")] == [
            "Download exercises",
            "Download solutions",
        ]
    if guide in {"lenses", "history"}:
        assert len(at.get("html")) >= text.count('<a id="')
    if guide == "courses":
        for week, method in load().methods.items():
            assert f'href="?week={week}"' in rendered
            assert method["title"] in rendered and method["check"] not in rendered


def test_comparison_search_uses_week_links_and_keeps_reveals_out_of_results():
    reader = app(week="W02", guide="courses")
    text = body(reader.text_input[0].set_value(" CS336 ").run())
    method = load().methods["W06"]
    assert method["title"] in text and method["check"] not in text
    assert 'href="?week=W06"' in text
    assert method["url"] in text
    text = body(reader.text_input[0].set_value("W31").run())
    assert '?week=W31&amp;guide=proofs&amp;focus=w31' in text
    assert '?week=W31&amp;guide=course_cases&amp;focus=w31' in text
    select = next(e for e in reader.selectbox if e.label == "Activity")
    text = body(select.set_value("Proof").run())
    assert 'guide=course_cases' not in text and 'guide=proofs' in text
    assert not reader.expander and not reader.code
    assert text.count("UC Davis EEC 250") == 1
    for page in (12, 18):
        assert f"[p. {page}]" in text and f"#page={page})" in text
    text = body(reader.text_input[0].set_value("nonexistent <script>").run())
    assert reader.info and "<script>" not in text
    reader.text_input[0].set_value("M24")
    select = next(e for e in reader.selectbox if e.label == "Activity")
    text = body(select.set_value("Math workshop").run())
    for week in ("W17", "W44"):
        assert f"?week={week}&amp;guide=studio&amp;focus=bootstrap" in text
    assert not reader.expander


def test_comparison_sources_stay_with_their_own_exercise():
    course = load()
    rows = research.activities(course)
    studio = (ROOT / research.GUIDES["studio"]).read_text(encoding="utf-8")
    for row in rows:
        if not row.guide:
            method = course.methods[row.weeks[0]]
            assert row.sources == ((method["course"], method["url"]),)
            continue
        if row.guide in research.PRACTICUMS:
            title, section = research.cases(row.guide)[row.weeks[0]]
            assert row.title == title and row.focus == row.weeks[0].lower()
        elif row.guide == "studio":
            section = research.guide_section(studio, row.focus)
            assert section
        else:
            paper, title = research.PAPER_LABS[row.weeks[0]]
            assert row.guide == paper.lower() and row.title == title
            section = (ROOT / research.GUIDES[row.guide]).read_text(encoding="utf-8")
        for name, url in row.sources:
            assert name and url.startswith("https://") and f"]({url})" in section, (row.title, name)
            assert row.matches(name)
    assert any(row.matches("CS336") for row in rows)
    assert any(row.matches("w06 cs 336") for row in rows)
    assert not any(row.matches("methodw06") or row.matches("!!!") for row in rows)
    assert all(f"]({url})" in row.credits() for row in rows for _, url in row.sources)
    assert sum(row.matches("W31") for row in rows) == 2
    assert all(row.title and row.weeks and row.matches(row.weeks[0]) for row in rows)


def test_training_only_runs_on_request():
    at = app(week="W34")
    assert "| Reward | Badge |" not in body(at)
    at.radio[0].set_value(11).run()
    result = body(at.button[0].click().run())
    assert "| Badge | A | A | SIZE |" in result
    assert "| Badge | B | B | SIZE |" in result
    assert "| Badge | 224/224 | 0 vs 0 | 448 vs 0 |" in result
    assert "| Larger number | COPY |" in result
    assert "unrestricted" in result


def test_block_investigation_uses_only_its_week_and_local_images(tmp_path, monkeypatch):
    folder = tmp_path / "blocks" / "B05"
    folder.mkdir(parents=True)
    doc = folder / "README.md"
    doc.write_text(
        "# Common setup\n\n## W21 · One\nFirst section\n\n## W22 · Two\nSecond section\n\n![Estimate](plot.png)\n\n## W23 · Three\nLast section\n"
    )
    (folder / "plot.png").write_bytes((ROOT / "vision" / "scene-0.png").read_bytes())
    (tmp_path / "private.png").write_bytes(b"outside")
    (folder / "Lab_exercises.ipynb").write_bytes(b"exercise")
    (folder / "Lab_solutions.ipynb").write_bytes(b"solution")
    (folder / "Secret_solutions.ipynb").symlink_to(tmp_path / "private.png")
    (folder / "scratch.ipynb").write_bytes(b"scratch")
    monkeypatch.setattr(research, "ROOT", tmp_path)
    assert research.selected({"week": "W22", "guide": "block"}) == ("W22", "block")
    assert research.selected({"week": "W25", "guide": "block"}) is None
    assert research.selected({"week": "W02", "guide": "block"}) is None
    assert research.block_image(doc, "../../private.png") is None
    assert research.block_image(doc, "https://example.org/plot.png") is None
    assert research.block_image(doc, "plot.png") == folder / "plot.png"
    at = app(week="W22", guide="block")
    text = body(at)
    assert "Common setup" in text and "Second section" in text
    assert "First section" not in text and "Last section" not in text
    assert at.get("image") or at.get("imgs")
    buttons = at.get("download_button")
    assert [getattr(b, "label", None) for b in buttons] == [
        "Download Lab exercises",
        "Download Lab solutions",
    ]


def test_block_links_leave_python_calls_and_literal_markdown_intact(tmp_path, monkeypatch):
    folder = tmp_path / "blocks" / "B09"
    folder.mkdir(parents=True)
    call = "fourth = loop.blocks[0](w41.as_on_arrival(states, cards))"
    snippet = f'```python\n{call}\nprint("![plot](plot.png)")\n```'
    note = "[Note](../../guides/note.md)"
    (folder / "README.md").write_text(
        f"## W41 · Example\n\n{note}\n\n{snippet}\n\n![Plot](plot.png)\n\n"
        f"Try `{call}` and `{note}`, then read the {note}."
    )
    (folder / "plot.png").write_bytes((ROOT / "vision" / "scene-0.png").read_bytes())
    monkeypatch.setattr(research, "ROOT", tmp_path)
    reader = app(week="W41", guide="block")
    text = body(reader)
    assert snippet in text and f"`{call}`" in text and f"`{note}`" in text
    assert text.count("[Note](?week=W41&guide=note)") == 2
    assert len(reader.get("image") or reader.get("imgs")) == 1


def test_review_examples_have_a_question_and_a_collapsed_check():
    course = load()
    for code, example in course.review_examples.items():
        slot = "r2" if example["stage"] == "change" else "r3"
        reader = app(week=f"W{course.targets[code][slot]:02d}")
        assert body(reader).count(example["prompt"]) == 1
        assert body(reader).count(example["check"]) == 1
        source = course.readings.get(code, course.targets[code])
        check = next(e for e in reader.expander if e.label == f"Check · {source['title']}")
        feedback = "\n".join(section.value for section in check.markdown)
        assert example["check"] in feedback and example["prompt"] not in feedback


def test_statistics_variations_are_asked_two_weeks_later():
    course = load()
    for i, week in enumerate(WEEKS[2:12]):
        original = course.weeks[WEEKS[i]]["statistics"]
        reader = app(week=week)
        text = body(reader)
        assert text.count(original["variation"]) == 1
        assert text.count(original["variation_check"]) == 1
        check = next(e for e in reader.expander if e.label == "Check the changed example")
        feedback = "\n".join(section.value for section in check.markdown)
        assert original["variation_check"] in feedback and original["variation"] not in feedback


@pytest.mark.parametrize("week", [w for w in WEEKS if research.block_guide(w)])
def test_installed_investigation_renders_just_one_week(week):
    row = app(week=week)
    assert f'href="?week={week}&amp;guide=block"' in body(row)
    guide = app(week=week, guide="block")
    text = body(guide)
    assert f"Back to {week}" in text
    assert f"## {week} " in text
    assert all(f"## {w} " not in text for w in WEEKS if w != week)
    assert "<details>" not in text and "<summary>" not in text


@pytest.mark.parametrize("blue", ["square", "triangle"])
@pytest.mark.parametrize(
    "location,token", [("Red center", "Ġred"), ("Blue center", "Ġblue"), ("Background", ".")]
)
def test_recorded_patch_controls_hide_results_until_requested(blue, location, token):
    at = app(week="W47")
    at.radio[0].set_value(blue)
    at.radio[1].set_value(location).run()
    assert "Five nearest pieces" not in body(at)
    text = body(at.toggle[1].set_value(True).run())
    assert text.count(f"`{token}`") == 10
    assert ("0.917" if blue == "square" else "0.924") in text
    at.radio[0].set_value("square" if blue == "triangle" else "triangle").run()
    assert "Five nearest pieces" not in body(at)


def test_recorded_cue_controls_reveal_matched_orders_only():
    at = app(week="W48")
    assert "Edited shape" not in body(at)
    text = body(at.toggle[1].set_value(True).run())
    assert "| square | A → B | triangle |" in text
    assert "| triangle | B → B | square |" in text
    at.radio[0].set_value("triangle")
    at.radio[1].set_value("false badge").run()
    assert "Edited shape" not in body(at)
    text = body(at.toggle[1].set_value(True).run())
    assert "| square | B → B | triangle |" in text
    assert "| triangle | A → A | triangle |" in text


@pytest.mark.parametrize(
    ("name", "target"),
    [(key, week) for key in research.PRACTICUMS for week in research.cases(key)],
)
def test_practicum_links_open_only_their_own_case(name, target):
    guide = ROOT / research.GUIDES[name]
    href = f"?week={target}&guide={name}&focus={target.lower()}"
    assert research.resolve_link(f"#{target.lower()}", guide, "W01") == href
    assert href.replace("&", "&amp;") in body(app(week=target))
    reader = app(week=target, guide=name, focus=target.lower())
    title, _ = research.cases(name)[target]
    text = body(reader)
    assert title in text and "All exercises in this guide" in text
    assert all(f"## {w} · " not in text for w in WEEKS if w != target)
    if name == "proofs":
        _, section = research.cases(name)[target]
        assert [e.label for e in reader.expander] == [
            m[1] for m in research.DETAILS.finditer(section)
        ]
        assert len(reader.expander) >= 4
    elif name in {"math_cases", "controls", "comparisons"}:
        assert len(reader.expander) == research.cases(name)[target][1].count("<details>")
        assert reader.expander[0].label == "Hint"
        assert reader.expander[1].label.startswith("Solution")
    else:
        assert len(reader.expander) == 1
    assert "<details>" not in text and "<summary>" not in text


def test_finder_and_weekly_reveals():
    at = app(week="W36", guide="mastery")
    assert len(at.expander) == 24
    assert sum(e.label == "Check your reasoning" for e in at.expander) == 12
    at.text_input[0].set_value(" a3 ").run()
    assert at.selectbox[-1].options == ["A3 · A Mathematical Framework for Transformer Circuits"]
    assert 'href="?week=W03"' in body(at)
    assert 'href="?section=5.1&amp;part=1"' in body(at)
    at.text_input[0].set_value("does-not-exist").run()
    assert at.info and not at.exception
    at.text_input[0].set_value("LatentLens interactive viewer").run()
    assert "LatentLens interactive viewer" in body(at)
    assert 'href="?week=W01"' in body(at)
    at = app(week="W36")
    check = research.checks()["W36"]
    assert check["prerequisite"] in body(at) and check["task"] in body(at)
    answers = {e.label: [m.value for m in e.markdown] for e in at.expander}
    assert check["recall"] in answers["Check your starting point"]
    assert check["answer"] in answers["Work through the new case"]


@pytest.mark.parametrize(
    ("week", "stage"), [("W04", "recall"), ("W06", "change"), ("W12", "transfer")]
)
def test_late_scidef_prompts_are_optional_in_the_reader(week, stage):
    paper = next(p for p in load().optional if p["id"] == "P01")
    reader = app(week=week)
    assert "Only if you first read SciDef in W04" in body(reader)
    assert paper[stage] in body(reader)
    assert any(e.label == "Optional variations and readings" for e in reader.expander)
