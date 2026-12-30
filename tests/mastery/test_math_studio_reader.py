"""Exercise the permanent math workshop routes in the read-only reader."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from mastery_hub import research


def open_reader(**params: str) -> AppTest:
    reader = AppTest.from_file(
        str(Path(research.__file__).with_name("read.py")), default_timeout=30
    )
    reader.query_params.update(params)
    reader.run()
    assert not reader.exception
    return reader


def markdown(reader: AppTest) -> str:
    return "\n".join(node.value for node in reader.markdown)


@pytest.mark.parametrize(
    ("week", "anchors"),
    [
        ("W05", ("causal",)),
        ("W08", ("prevalence",)),
        ("W13", ("ridge",)),
        ("W15", ("ridge", "ring")),
        ("W17", ("bootstrap",)),
        ("W18", ("eigengap", "transport")),
        ("W21", ("retention",)),
        ("W22", ("causal",)),
        ("W23", ("edits", "slopes")),
        ("W25", ("edits",)),
        ("W33", ("gradient",)),
        ("W35", ("gradient",)),
        ("W38", ("overlap",)),
        ("W41", ("transient",)),
        ("W42", ("temporal",)),
        ("W44", ("prevalence", "bootstrap")),
        ("W47", ("sketch",)),
        ("W02", ()),
    ],
)
def test_week_offers_anchored_workshops_where_they_replace_existing_work(week, anchors):
    text = markdown(open_reader(week=week))
    found = [
        anchor
        for anchor in research.MATH_STUDIOS
        if f"?week={week}&amp;guide=studio&amp;focus={anchor}" in text
    ]
    assert tuple(found) == anchors


def test_studio_and_math_guide_resolve_native_cross_links_and_reveals():
    studio = open_reader(week="W44", guide="studio")
    text = markdown(studio)
    assert "Back to W44" in text
    assert "?week=W44&guide=math&focus=m25" in text
    assert "?week=W44&guide=studio&focus=prevalence" in text
    assert "<details>" not in text
    assert len(studio.expander) == 2 * len(research.MATH_STUDIOS)
    assert not studio.get("download_button")
    assert len(studio.get("html")) >= len(research.MATH_STUDIOS)

    math = markdown(open_reader(week="W44", guide="math"))
    for anchor, (title, _, _) in research.MATH_STUDIOS.items():
        assert f"[Workshop: {title}](?week=W44&guide=studio&focus={anchor})" in math


def test_focused_workshop_and_math_unit_land_without_other_sections():
    studio = open_reader(week="W44", guide="studio", focus="prevalence")
    text = markdown(studio)
    assert "## Base rates and monitoring" in text
    assert "## Resampling independent scenes" not in text
    assert "?week=W44&amp;guide=math&amp;focus=m25" in text
    assert "All math workshops" in text
    assert "math_studio prevalence" in text
    assert len(studio.expander) == 2

    math = markdown(open_reader(week="W44", guide="math", focus="m25"))
    assert "M25 · Monitoring under a rare base rate" in math
    assert "M24 · Power and paired uncertainty" not in math
    assert "[Workshop: Base rates and monitoring](?week=W44&guide=studio&focus=prevalence)" in math


def test_temporal_workshop_keeps_outcomes_in_reveals_and_links_to_m22():
    studio = open_reader(week="W42", guide="studio", focus="temporal")
    assert len(studio.expander) == 2
    solutions = [node.value for panel in studio.expander for node in panel.markdown]
    visible = "\n".join(node.value for node in studio.markdown if node.value not in solutions)
    assert "Make a prediction first" in visible
    assert "math_studio temporal" in visible
    assert "?week=W42&amp;guide=math&amp;focus=m22" in visible
    for result in ("1.5 |", "−0.5 |", "1.414214"):
        assert result not in visible
        assert any(result in solution for solution in solutions)

    math = markdown(open_reader(week="W42", guide="math", focus="m22"))
    assert "M22 · Loops, stability and filtering" in math
    assert "M23 · Vision" not in math
    assert "?week=W42&guide=studio&focus=temporal" in math


@pytest.mark.parametrize(
    ("week", "focus", "unit", "other", "results"),
    [
        ("W15", "ring", "m10", "ridge", ("0.82083", "0.19583")),
        ("W15", "ring", "m11", "ridge", ("0.82083", "0.19583")),
        ("W23", "slopes", "m04", "edits", ("6.00000", "5.71607")),
        ("W23", "slopes", "m16", "edits", ("6.00000", "5.71607")),
        ("W18", "eigengap", "m11", "sketch", ("42.14", "0.12218")),
        ("W18", "transport", "m10", "sketch", ("0.01000", "1.19000")),
        ("W21", "retention", "m13", "causal", ("28 to 50 of 62", "17/29", "17 + 33 = 50")),
        ("W38", "overlap", "m13", "causal", ("143 to 155", "5 to 57", "24 to 24")),
        ("W41", "transient", "m22", "temporal", ("1.09571", "−0.02240")),
        ("W47", "sketch", "m23", "eigengap", ("0.39528", "1.23457")),
    ],
)
def test_new_proofs_keep_outcomes_in_reveals_and_link_to_their_math_unit(
    week, focus, unit, other, results
):
    studio = open_reader(week=week, guide="studio", focus=focus)
    assert len(studio.expander) == 2
    solutions = [node.value for panel in studio.expander for node in panel.markdown]
    visible = "\n".join(node.value for node in studio.markdown if node.value not in solutions)
    assert visible.index("Make a prediction first") < visible.index(f"math_studio {focus}")
    if focus in {"transport", "transient", "retention"}:
        full = markdown(studio)
        assert full.count(f"math_studio {focus}") == 1
        check = full.index(f"math_studio {focus}")
        assert full.index(studio.expander[0].markdown[0].value) < check
        assert check < full.index(studio.expander[1].markdown[0].value)
    if focus in {"ring", "slopes"}:
        full = markdown(studio)
        command = f"math_studio {focus}"
        assert full.count(command) == 2  # one ordinary run and one extension
        assert full.index("raise NotImplementedError") < full.index(command)
        extension = full.index(f"### {week} extension")
        second_prediction = full.index("Make a prediction first", extension)
        second_command = full.index(f"{command} --extension")
        assert full.index(results[0]) < second_prediction < second_command < full.index(results[1])
        for result, panel in zip(results, studio.expander, strict=True):
            assert any(result in node.value for node in panel.markdown)
    assert f"?week={week}&amp;guide=math&amp;focus={unit}" in visible
    assert research.MATH_STUDIOS[other][0] not in visible
    for result in results:
        assert result not in visible
        assert any(result in solution for solution in solutions)
        if focus in {"transport", "transient", "retention"}:
            assert all(result not in node.value for node in studio.expander[0].markdown)

    linked_math = markdown(open_reader(week=week, guide="math", focus=unit))
    title = research.MATH_STUDIOS[focus][0]
    assert f"[Workshop: {title}](?week={week}&guide=studio&focus={focus})" in linked_math
