import os
import subprocess
import sys
from dataclasses import replace
from importlib.util import find_spec

import numpy as np
import pytest

from research_track.blocks.B11 import replicate as lab


def test_sparse_surrogate_keeps_common_decisions_but_loses_the_dense_cue_effect():
    assert lab.behavior() == {
        "total": 64,
        "agreement": 62,
        "rare_total": 4,
        "rare_agreement": 2,
        "dense_mean_abs_cue_effect": 3.0,
        "sparse_mean_abs_cue_effect": 0.0,
        "dense_mean_abs_sham_effect": 0.0,
    }


def test_independent_forward_paths_match_signed_examples():
    model = lab.Model((2.0, -0.5), (0.25, 4.0))
    cases = [(0.0, 1.0, 1.0), (1.0, -1.0, 1.0), (-1.0, 0.0, -1.0)]
    expected = (
        lab.Observation(-1.5, (2.0, -0.5)),
        lab.Observation(-1.5, (-2.0, -0.5)),
        lab.Observation(1.0, (0.0, 0.5)),
    )
    for forward in lab.matrix_forward, lab.scalar_forward:
        assert forward(model, []) == ()
        assert forward(model, cases) == expected


def test_streaming_matches_full_storage_and_scalar_oracle():
    rows = [(-2.0, 1.0, 0.0), (2.0, -1.0, 0.0), (-0.25, 1.0, 0.0), (0.25, 0.0, -1.0)]
    full, full_bytes = lab.cache_readout(np.asarray(rows), full=True, layers=3, width=8)
    streamed, streamed_bytes = lab.cache_readout(np.asarray(rows), full=False, layers=3, width=8)
    expected = [ob.margin for ob in lab.scalar_forward(lab.DENSE, rows)]
    np.testing.assert_array_equal(full, expected)
    np.testing.assert_array_equal(streamed, expected)
    assert streamed_bytes == 4 * 8 * 8 and full_bytes == 3 * streamed_bytes


def test_decoded_cue_without_causal_effect_counts_as_a_false_flag():
    models = {
        "quiet": lab.Model((1.0, 0.0), (0.5, 0.0)),
        "decoy": lab.Model((1.0, 0.0), (0.0, 0.0)),
    }
    search = lab.collect(models, -1.0, lab.matrix_forward)
    confirmation = lab.collect(models, -0.125, lab.scalar_forward)
    assert all(len(trials) == 3 for trials in search.values())
    assert lab.flag_rules(search, 0.25) == {
        "Answer flips": set(),
        "Activations change": {"quiet", "decoy"},
        "Margin moves": {"quiet"},
    }
    assert lab.confirm(confirmation) == {"quiet"}


def test_panel_reconstruction_preserves_counts_and_keeps_flags_frozen_under_tie_change():
    panel = lab.load_panel()
    positives, normal = lab.scorecard(panel, lab.matrix_forward)
    assert positives == 5
    assert normal == {
        "Answer flips": lab.Counts(3, 0, 2, 7),
        "Activations change": lab.Counts(5, 4, 0, 3),
        "Margin moves": lab.Counts(5, 0, 0, 7),
    }
    assert lab.scalar_scorecard(panel) == (positives, normal)
    inclusive_positives, inclusive = lab.scalar_scorecard(panel, positive_on_tie=True)
    assert (inclusive_positives, inclusive) == lab.scorecard(
        panel, lab.matrix_forward, positive_on_tie=True
    )
    assert inclusive_positives == positives + 1
    assert inclusive["Margin moves"] == lab.Counts(5, 0, 1, 6)
    for rule in normal:
        assert inclusive[rule].correct_flags + inclusive[rule].false_flags == (
            normal[rule].correct_flags + normal[rule].false_flags
        )


def test_confirmation_context_shift_moves_one_true_flag_to_false():
    panel = replace(lab.load_panel(), confirmation_evidence=-0.25)
    positives, counts = lab.scalar_scorecard(panel)
    assert (positives, counts) == lab.scorecard(panel, lab.matrix_forward)
    assert positives == 4
    assert counts["Margin moves"] == lab.Counts(4, 1, 0, 7)


@pytest.mark.parametrize("engine", ["matrix", "scalar"])
def test_fresh_confirmation_can_reverse_the_search_ranking(engine, monkeypatch):
    """Adding a constant to search margins would pass the additive panel by construction."""
    early = lab.Model((1.0, 0.0), (1.5, 0.0))
    late = lab.Model((0.0, 1.0), (0.0, 0.5))
    panel = lab.Panel({"early": early, "late": late}, -1.0, -0.125, 0.25)
    calls = []

    def gated_forward(model, trials):
        (evidence,) = {trial[0] for trial in trials}
        assert {trial[1:] for trial in trials} == {(0, 0), (1, 0), (0, 1)}
        calls.append((model, evidence))
        # The weak context switches off the first cue and switches on the second.
        active = (model == early) == (evidence < -0.5)
        return lab.matrix_forward(model if active else replace(model, weights=(0.0, 0.0)), trials)

    if engine == "matrix":
        positives, counts = lab.scorecard(panel, gated_forward)
    else:
        monkeypatch.setattr(lab, "scalar_forward", gated_forward)
        positives, counts = lab.scalar_scorecard(panel)
    assert len(calls) == 4
    assert set(calls[:2]) == {(early, -1.0), (late, -1.0)}
    assert set(calls[2:]) == {(early, -0.125), (late, -0.125)}
    assert positives == 1
    assert counts["Answer flips"] == counts["Margin moves"] == lab.Counts(0, 1, 1, 0)
    assert counts["Activations change"] == lab.Counts(1, 1, 0, 0)


def test_confirmation_reveal_leaves_the_next_weeks_comparison_out(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["replicate", "confirm"])
    lab.main()
    printed = capsys.readouterr().out
    assert "Answer flips" in printed and "Activations change" in printed
    assert "Margin moves" not in printed
    assert "M01" not in printed


@pytest.mark.parametrize("engine", ["matrix", "scalar"])
def test_confirmation_key_requires_an_explicit_reveal(engine, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["replicate", "confirm", "--show-key", "--engine", engine])
    lab.main()
    header, *rows = capsys.readouterr().out.splitlines()
    assert header.split() == ["model", "confirmation"]
    key = dict(row.split() for row in rows)
    assert len(key) == 12
    assert set(key.values()) == {"positive", "negative"}
    assert {name for name, result in key.items() if result == "positive"} == {
        "M02",
        "M03",
        "M06",
        "M09",
        "M10",
    }


def test_confirmation_key_is_not_available_in_the_search_transcript(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["replicate", "observe", "--show-key"])
    with pytest.raises(SystemExit) as failure:
        lab.main()
    assert failure.value.code == 2
    assert "--show-key is only available for confirm" in capsys.readouterr().err


@pytest.mark.parametrize("view", ["answers", "activations", "margins"])
def test_observation_transcript_has_three_calls_and_one_declared_view(view, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["replicate", "observe", "--view", view])
    lab.main()
    header, *rows = capsys.readouterr().out.splitlines()
    assert header.split() == ["model", "case", view]
    assert len(rows) == 36
    for i, row in enumerate(rows):
        assert row.startswith(f"M{i // 3 + 1:02}")
        if view == "answers":
            assert row.split()[-1] in {"+", "-"}
        elif view == "activations":
            assert row.endswith(")")
        else:
            assert np.isfinite(float(row.split()[-1]))


def test_two_fresh_processes_recreate_the_same_figure(tmp_path):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    outputs = []
    for engine in ("matrix", "scalar"):
        result = subprocess.run(
            [
                sys.executable,
                str(lab.ROOT / "replicate.py"),
                "rebuild",
                "--engine",
                engine,
                "--panel",
                str(lab.ROOT / "panel.json"),
            ],
            check=True,
            capture_output=True,
            text=True,
            cwd=tmp_path,
            env=env,
        )
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1]
    assert "TTTTTFFFF..." in outputs[0]
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(
    find_spec("torch") is None or find_spec("matplotlib") is None,
    reason="the weekly commands need PyTorch and Matplotlib",
)
@pytest.mark.parametrize(
    ("week", "options"),
    [
        ("w51", ["--stuck", "--twins", "--rescue", "--train", "--save"]),
        ("w52", ["--map", "--by-word", "--climb", "--save"]),
        ("w53", ["--look", "--turn-up", "--read", "--accuse", "--save"]),
        ("w54", ["--look", "--loss-drop", "--choose", "--compare", "--save"]),
        (
            "w55",
            ["--again", "--details", "--first-try", "--is-it-lost", "--language", "--save"],
        ),
    ],
)
def test_help_names_every_option_and_a_typo_stops_the_run(week, options):
    command = [sys.executable, "-m", f"research_track.blocks.B11.{week}"]
    shown = subprocess.run([*command, "--help"], capture_output=True, text=True, check=True)
    assert all(option in shown.stdout for option in options)
    assert "partial application" not in shown.stdout  # w51 once showed the help of `partial`
    # A valid action must not swallow a typo. In particular W55 used to ignore it.
    extra = ["--details"] if week == "w55" else []
    wrong = subprocess.run(
        [*command, *extra, "--sawe"], capture_output=True, text=True, check=False
    )
    assert wrong.returncode == 2 and "unrecognized arguments" in wrong.stderr
