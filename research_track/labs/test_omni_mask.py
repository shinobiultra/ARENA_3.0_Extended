"""Check the interleaved mask against hand counts and the two triangles."""

import pytest

from research_track.labs import omni_mask


def test_two_frames():
    blocks, va, av = omni_mask.opportunities(2)
    assert blocks == [("V", 1), ("A", 1), ("V", 2), ("A", 2)]
    assert va == {(1, 1), (1, 2), (2, 2)}
    assert av == {(1, 2)}


@pytest.mark.parametrize("audio_first", [False, True])
def test_only_the_diagonal_changes(audio_first, capsys):
    for k in (1, 2, 4, 7):
        earlier = {(i, j) for j in range(1, k + 1) for i in range(1, j)}
        diagonal = {(i, i) for i in range(1, k + 1)}
        _, va, av = omni_mask.opportunities(k, audio_first=audio_first)
        assert ((av, va) if audio_first else (va, av)) == (earlier | diagonal, earlier)
        omni_mask.compare(k, audio_first=audio_first)
        output = capsys.readouterr().out
        assert ("Hypothetical" in output) == audio_first
        assert ("no matched comparison" in output) == (k == 1)
        lines = output.splitlines()
        rows = [line.split() for line in lines if line.lstrip()[:1].isdigit()]
        assert list(map(int, rows[0])) == [0, len(va - av), len(av - va), 0]
        assert [list(map(int, row)) for row in rows[1:]] == [[d] + [k - d] * 3 for d in range(1, k)]
        total = next(line.split() for line in lines if line.startswith("Total"))
        assert list(map(int, total[1:])) == [len(va), len(av), k * (k - 1) // 2]


def test_empty_stream():
    with pytest.raises(ValueError, match="at least one frame"):
        omni_mask.opportunities(0)


def test_one_change_per_allowed_route(monkeypatch, capsys):
    assert omni_mask.gaps(1, 1, 1, 1) == (0.5, 0)
    assert omni_mask.gaps(0, 3, 0, 1) == (0.5, 0.5)
    assert omni_mask.gaps(1, 1, 1, 4) == (-0.25, -0.75)
    monkeypatch.setattr("sys.argv", ["omni_mask", "--effects", "1", "1", "1", "4"])
    omni_mask.main()
    printed = capsys.readouterr().out
    assert "All routes -0.25" in printed and "Delayed routes -0.75" in printed


@pytest.mark.parametrize("extra", [["--audio-first"], ["--frames", "3"], []])
def test_effects_require_the_prescribed_grid(monkeypatch, extra):
    last = "4" if extra else "nan"
    monkeypatch.setattr("sys.argv", ["omni_mask", "--effects", "1", "1", "1", last, *extra])
    with pytest.raises(SystemExit, match="2"):
        omni_mask.main()
