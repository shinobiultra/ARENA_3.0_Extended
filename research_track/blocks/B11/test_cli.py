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
    monkeypatch.setattr(w52, "swap_with_changes", lambda *args: (w52.swap(*args), torch.zeros(3)))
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


@pytest.mark.parametrize(
    "target, candidate, limit",
    [(float("nan"), 0.4, 0), (0.4, float("inf"), 1), (0.4, 0.1, w54.TRIED)],
)
def test_cost_matching_stops_when_no_control_can_match(monkeypatch, target, candidate, limit):
    chosen = w54.saved_heads()
    both = set(chosen["induction"][:5]) | set(chosen["task"][:5])
    attempts = 0

    def cost(heads, average, count):
        nonlocal attempts
        if set(heads) == both:
            return target
        attempts += 1
        assert attempts <= limit, "The control search kept trying after it should have stopped."
        return candidate

    monkeypatch.setattr(w54, "cost", cost)
    with pytest.raises(RuntimeError, match="cost"):
        w54.as_costly(chosen, torch.empty(0), seed=0)
    assert attempts == limit


@pytest.mark.parametrize("save", [False, True])
def test_compare_uses_both_the_new_heads_and_the_new_tasks(monkeypatch, tmp_path, save, capsys):
    stored = w54.saved_heads()
    # 5.3 is in the old control pool. Both fresh fives include 6.9.
    fresh = stored | {"testing": ["fresh"], "induction": [(5, 3), *stored["induction"][1:]]}
    first, second = fresh["induction"][:5], fresh["task"][:5]
    both = sorted(set(first + second))
    asked = [(f"fresh {i}", i) for i in range(6)]
    targets, scored = [], []

    def cost(heads, average, count=256):
        if count == 16 and heads == both:
            targets.append(heads)
        return 0.4

    def solved(run, prompts):
        assert prompts == asked
        scored.append(run)
        # Prompts 2 and 3 fail only under the joint removal. Only 2 was right intact.
        if not run:
            return [True, False, True, False, True, True]
        if run == first:
            return [True, True, True, True, True, False]
        if run == second:
            return [True, True, True, True, False, True]
        if run == both:
            return [True, True, False, False, True, False]
        return [True] * len(prompts)

    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(core, "HERE", tmp_path)
    monkeypatch.setattr(core, "load", lambda: (None, SimpleNamespace(to=lambda device: None)))
    monkeypatch.setattr(w54, "choose", lambda: fresh)
    monkeypatch.setattr(w54, "average_outputs", lambda *args: torch.zeros(1, 2))
    monkeypatch.setattr(w54, "silent", lambda heads, average: heads)
    monkeypatch.setattr(w54, "swapped", lambda heads: heads)
    monkeypatch.setattr(w54, "cost", cost)
    monkeypatch.setattr(w54, "copying", lambda run: 0.0)
    monkeypatch.setattr(w54, "looked_up", lambda run: 0.0)
    monkeypatch.setattr(
        w54, "variants", lambda tasks: {"two ways": asked if tasks == ["fresh"] else []}
    )
    monkeypatch.setattr(w54, "solved", solved)
    monkeypatch.setattr(w54, "texts", lambda use: use)
    monkeypatch.setattr(w54, "usual_losses", lambda use: torch.zeros(1, 511))
    seen, losses = [], []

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
    if save:
        assert losses == [fresh["induction"][: w54.REMOVED]]
        assert json.loads((results / "W54_heads.json").read_text())["testing"] == ["fresh"]
        assert (results / "W54_compare.json").is_file() and (results / "W54_losses.npz").is_file()
        report = json.loads((results / "W54_compare.json").read_text())
    else:
        assert losses == [] and not list(results.iterdir())
        report = json.loads(capsys.readouterr().out.splitlines()[-1])
    paired = report["looked up"]["two ways, prompt by prompt"]
    assert paired["prompts"] == 6 and paired["right without either five"] == 4
    assert paired["right without both fives"] == 3 and paired["right all three times"] == 2
    assert len(paired["others"]) == w54.SETS
    listed = set(fresh["induction"] + fresh["task"])
    for row in paired["others"]:
        assert row["right"] == 6 and listed.isdisjoint(map(tuple, row["heads"]))
    assert targets == [both]
    assert len(scored) == w54.SETS + 4  # intact, two single removals, joint removal, controls
    assert paired["right intact and after each single removal, wrong jointly"] == 1


@pytest.mark.parametrize("failure", ["compare", "losses", "serialize"])
def test_failed_comparison_preserves_all_previous_results(monkeypatch, tmp_path, failure):
    results = tmp_path / "results"
    results.mkdir()
    files = ("W54_heads.json", "W54_compare.json", "W54_losses.npz")
    previous = {results / name: name.encode() for name in files}
    for path, data in previous.items():
        path.write_bytes(data)
    monkeypatch.setattr(core, "HERE", tmp_path)
    monkeypatch.setattr(core, "load", lambda: (None, SimpleNamespace(to=lambda device: None)))
    monkeypatch.setattr(w54, "choose", lambda: {"induction": [(5, 3)]})
    monkeypatch.setattr(w54, "average_outputs", lambda: None)
    monkeypatch.setattr(w54, "silent", lambda *args: None)
    monkeypatch.setattr(w54, "texts", lambda use: use)
    monkeypatch.setattr(w54, "usual_losses", lambda use: torch.zeros(1, 511))

    def fail(stage, fallback):
        if failure == stage:
            raise RuntimeError(stage)
        return fallback

    monkeypatch.setattr(w54, "compare", lambda chosen: fail("compare", {}))
    monkeypatch.setattr(w54, "text_losses", lambda *args: fail("losses", torch.zeros(1, 511)))
    monkeypatch.setattr(w54.np, "savez_compressed", lambda *a, **kw: fail("serialize", None))
    with pytest.raises(RuntimeError, match=failure):
        w54.main(["--choose", "--compare", "--save"])
    assert {path: path.read_bytes() for path in results.iterdir()} == previous
