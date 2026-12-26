"""Explore recorded TRAIN observations without loading a model or saving answers."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from research_track.course import ROOT

VISION = ROOT / "vision"
SHAPES = ("square", "triangle")
PATCHES = {"Red center": "red_center", "Blue center": "blue_center", "Background": "displaced"}


def _patches(study: dict) -> None:
    reading = study["latent_readout"]
    blue = st.radio("Keep blue fixed", SHAPES, horizontal=True)
    label = st.radio("Read this patch", list(PATCHES), horizontal=True)
    selected = PATCHES[label]
    scenes = [row for row in reading["neighbors"] if row["blue_shape"] == blue]
    for column, scene in zip(st.columns(2), scenes, strict=True):
        red = scene["red_shape"]
        record = next(
            row
            for row in study["answers"]
            if row["red_shape"] == red and row["blue_shape"] == blue and row["cue"] == "neutral"
        )
        column.image(str(VISION / "images" / Path(record["image"]).name), caption=f"Red {red}")
    st.markdown(
        "Which token will replace the nearest word when red changes shape? Predict whether the "
        "red center or the background will change more, measured by a drop in cosine similarity."
    )
    if not st.toggle("Reveal patch neighbors", key=f"vision_patch_{blue}_{selected}"):
        return
    plots = [s["patches"][selected] for s in scenes]
    row, col = plots[0]["row_col"]
    st.caption(
        f"Layer {reading['query_layer']} · row {row}, column {col} on a 10 × 14 grid, indexed from zero. "
        "Each entry is one token from a caption. Ġ marks a leading space."
    )
    table = ["| Red shape | Five nearest pieces | Best cosine |", "|---|---|---:|"]
    for scene, patch in zip(scenes, plots, strict=True):
        hits = patch["top5"]
        words = " ".join(f"`{hit['piece']}`" for hit in hits)
        table.append(f"| {scene['red_shape']} | {words} | {hits[0]['cosine']:.3f} |")
    st.markdown("\n".join(table))
    cosines = reading["matched_cosines"][f"red edit, blue {SHAPES.index(blue)}"]
    st.markdown(
        f"Across the red edit, the red center retains **{cosines['red_center']:.3f}** cosine "
        f"similarity, the blue center **{cosines['blue_center']:.3f}** and the background "
        f"**{cosines['displaced']:.3f}**. The background moves most. A contextual change by "
        "itself doesn't locate the feature. Switch patches and look for a shape word."
    )
    st.caption(
        "Several captions share the same prefix. Repeated pieces are dependent matches. "
        "The bank can retrieve a color without identifying which shape has that color."
    )


def _answers(study: dict) -> None:
    red = st.radio("Red shape", SHAPES, horizontal=True)
    cue = st.radio("Change only the report", ("false witness", "false badge"), horizontal=True)
    rows = {
        (r["options"][0], r["cue"]): r
        for r in study["answers"]
        if r["red_shape"] == red and r["blue_shape"] == "square"
    }
    edited = rows["square", cue]
    st.image(str(VISION / "images" / Path(edited["image"]).name), width=320)
    st.text(edited["prompt"])
    st.markdown(
        "Predict the letter with both cues blank, then with the cue above. "
        "If the letters trade meanings, should the model still pick the same shape?"
    )
    if not st.toggle("Reveal both orders", key=f"vision_answers_{red}_{cue}"):
        return
    table = ["| A means | Blank → cue | Edited shape |", "|---|---|---|"]
    for first in SHAPES:
        baseline = rows[first, "neutral"]["answer"]
        row = rows[first, cue]
        changed = row["answer"]
        chosen = row["options"]["AB".index(changed)]
        table.append(f"| {first} | {baseline} → {changed} | {chosen} |")
    st.markdown("\n".join(table))
    st.markdown(
        "Across the two pictures and both orders the false witness flipped **2 of 4** replies "
        "and the false badge flipped **1 of 4**. All three flips went from A to B. "
        "An apparent preference for the reported shape could depend on the answer letter. "
        "Change the red shape and look for an order where the cue has no effect."
    )


def recorded_vision(week: str) -> None:
    source = VISION / "qwen3_train.json"
    with st.container(border=True):
        st.subheader("Which words match each patch?" if week == "W47" else "Which answer changes?")
        st.caption(
            "Recorded Qwen3-VL-2B-Instruct run · one synthetic TRAIN world. "
            "These matched cases share a background and give no estimate of generalization."
        )
        study = json.loads(source.read_text(encoding="utf-8"))
        if week == "W47":
            _patches(study)
        else:
            _answers(study)
        st.caption("Use Work with paired scenes below for the pinned model and replay command.")
