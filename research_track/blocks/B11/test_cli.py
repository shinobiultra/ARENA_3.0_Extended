"""Fresh inputs for the longer commands, with the model work stubbed out."""

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import common as core
from . import w51, w52, w54


def test_new_digit_counts_are_paired_with_new_scores(monkeypatch):
    weights = {"token": torch.ones(1, 10, 64)}
    monkeypatch.setattr(w51, "saved_networks", lambda: {"pruned 10%": weights})
    monkeypatch.setattr(w51, "tests", lambda: {"random sums": (1, 4), "3 nines": (3, 4)})

    def right(networks, a, b):
        assert networks is weights
        return [a / b]

    monkeypatch.setattr(w51, "right", right)
    assert w51.digit_table(fresh=True).splitlines()[-1].split()[-2:] == ["25.0", "75.0"]


def test_new_map_is_used_without_saving_it(monkeypatch, tmp_path):
    saved = core.saved("W52_map")
    grid = torch.tensor(saved["effects"])
    grid[0, 0, 0] = 99
    fresh = saved | {"seconds": 0.125, "effects": grid.tolist()}
    monkeypatch.setattr(core, "HERE", tmp_path)
    monkeypatch.setattr(core, "saved", lambda name: saved)
    monkeypatch.setattr(w52, "single_map", lambda: fresh)
    monkeypatch.setattr(core, "clear_hooks", lambda: 0)
    data = SimpleNamespace(
        texts=["a"] * 3, twins=["b"] * 3, donor=[], margin=torch.ones(3), other=-torch.ones(3)
    )
    monkeypatch.setattr(w52, "sentences", lambda: data)
    monkeypatch.setattr(w52, "hold", lambda cells: [])
    monkeypatch.setattr(w52, "swap", lambda *args: {"cells": 0, "map": 0, "together": 0})
    monkeypatch.setattr(w52, "not_additive", lambda *args: [0, 0])
    seen = {}
    monkeypatch.setattr(w52, "summary", seen.update)
    before = w52.ranked()[0]
    w52.main(["--map"])
    assert seen["top"][0] == {"head": "0.0", "word": "The", "map": 99}
    assert seen["map seconds"] == fresh["seconds"]
    assert w52.ranked()[0] == before != (0, 0, 1)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("args", [["--look", "--save"], ["--loss-drop", "--choose"], ["--comp"]])
def test_bad_combination_or_abbreviation_stops_before_loading(monkeypatch, args):
    monkeypatch.setattr(core, "load", lambda: pytest.fail("the model must not be loaded"))
    with pytest.raises(SystemExit) as error:
        w54.main(args)
    assert error.value.code == 2


@pytest.mark.parametrize("save", [False, True])
def test_compare_uses_both_the_new_heads_and_the_new_tasks(monkeypatch, tmp_path, save):
    stored = w54.saved_heads()
    fresh = stored | {"testing": ["fresh"], "induction": list(reversed(stored["induction"]))}
    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(core, "HERE", tmp_path)
    monkeypatch.setattr(core, "load", lambda: (None, SimpleNamespace(to=lambda device: None)))
    monkeypatch.setattr(w54, "choose", lambda: fresh)
    monkeypatch.setattr(w54, "average_outputs", lambda *args: torch.zeros(1, 2))
    monkeypatch.setattr(w54, "silent", lambda heads, average: heads)
    monkeypatch.setattr(w54, "swapped", lambda heads: heads)
    monkeypatch.setattr(w54, "cost", lambda *args: 0.0)
    monkeypatch.setattr(w54, "copying", lambda run: 0.0)
    monkeypatch.setattr(w54, "looked_up", lambda run: 0.0)
    monkeypatch.setattr(w54, "variants", lambda testing: {})
    monkeypatch.setattr(w54, "texts", lambda use: use)
    monkeypatch.setattr(w54, "usual_losses", lambda use: torch.zeros(1, 511))
    seen, losses, both = [], [], []
    monkeypatch.setattr(w54, "as_costly", lambda chosen, average, seed: seed)
    monkeypatch.setattr(w54, "either_way", lambda chosen, average, sets: both.append(chosen))

    def text_losses(run, rows):
        if rows == "test":
            losses.append(run)
        return torch.zeros(1, 511)

    def abilities(run, tasks, intervals=False):
        seen.append((run, tasks))
        return {"copying": 0.0, "few-shot": 0.0, "intervals": {}}

    monkeypatch.setattr(w54, "text_losses", text_losses)
    monkeypatch.setattr(w54, "abilities", abilities)
    w54.main(["--choose", "--compare"] + (["--save"] if save else []))
    assert seen[1][0] == fresh["induction"][: w54.REMOVED]
    assert all(tasks == fresh["testing"] for _, tasks in seen)
    assert both == [fresh]
    if save:
        assert losses == [fresh["induction"][: w54.REMOVED]]
        assert json.loads((results / "W54_heads.json").read_text())["testing"] == ["fresh"]
        assert (results / "W54_compare.json").is_file() and (results / "W54_losses.npz").is_file()
    else:
        assert losses == [] and not list(results.iterdir())
