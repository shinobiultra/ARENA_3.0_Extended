"""Compare the five experiments with stock GPT-2, wrong answers and their saved results."""

import json
import re
from pathlib import Path

import pytest

# The study environment has only NumPy and Streamlit. These tests need the full one.
nbformat = pytest.importorskip("nbformat")
torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import build_notebooks, exercise_checks
from . import gpt2_circuits as gpt2

HERE = Path(__file__).parent
README = (HERE / "README.md").read_text(encoding="utf-8")
WRONG = {
    "W21": "def patch_heads(output, donor, heads): return donor.clone()",
    "W22": """
def greedy_prune(order, score, threshold):
    alone = lambda head: score(tuple(other for other in order if other != head))
    return tuple(sorted(head for head in order if alone(head) < threshold))
""",
    "W23": """
def mixed_direction(difference, gradient, output_matrix):
    silent, active = difference / difference.norm(), gradient / gradient.norm()
    return {"silent": silent, "active": active, "mixed": (silent + active) / 2**0.5}
""",
    "W24": "def edge_forecast(margin, change): return margin(change) - margin(0 * change)",
    "W25": """
def rank_one_edit(key, value, second_moment=None):
    reader = key if second_moment is None else torch.linalg.solve(second_moment, key)
    return torch.outer(reader, value)
""",
}


# Exercises and notebooks


@pytest.mark.parametrize("week", build_notebooks.WEEKS)
def test_check_accepts_the_solution_and_rejects_the_mistake(week):
    function, _ = build_notebooks.WEEKS[week]
    check = getattr(exercise_checks, f"check_{function.__name__}")
    check(function)
    namespace = {"torch": torch}
    exec(WRONG[week], namespace)
    with pytest.raises(AssertionError):
        check(namespace[function.__name__])


def test_learner_cells_stop_until_they_are_solved():
    cells = {cell.id: cell.source for cell in build_notebooks.notebook(solved=False).cells}
    namespace = {}
    exec(cells["setup"], namespace)
    for week in build_notebooks.WEEKS:
        exec(cells[f"{week}-attempt"], namespace)
        with pytest.raises(NotImplementedError):
            exec(cells[f"{week}-run"], namespace)


@pytest.mark.parametrize("solved", [False, True])
def test_notebook_matches_its_sources(solved):
    saved = build_notebooks.path(solved).read_text(encoding="utf-8")
    assert saved == nbformat.writes(build_notebooks.notebook(solved)) + "\n"


# Saved results


def test_guide_quotes_the_saved_results():
    data = {week: json.loads((HERE / "results" / f"{week}.json").read_text()) for week in WRONG}
    donors, circuits = data["W21"]["donors"], data["W22"]["circuits"]
    restored = data["W22"]["restored"]
    transfer = sorted(row["transfer"] for row in circuits)
    paper, new = data["W24"]["paper"]["edges"], data["W24"]["new"]["edges"]
    mlp, sizes = data["W23"]["paper"], data["W25"]["weight change"]

    def signed(value, digits=2):
        return f"{value:+.{digits}f}".replace("-", "−")

    quoted = {
        "W21": [
            *(signed(donors[name]["shift"]) for name in donors if name != "itself"),
            signed(data["W21"]["other heads"]["largest shift"]),
        ],
        "W22": [
            f"{len({tuple(row['kept']) for row in circuits})} different circuits",
            f"from {100 * transfer[0]:.0f}% to {100 * transfer[-1]:.0f}%",
            f"{signed(100 * restored['7.3']['transfer'], 0)} points",
            f"{signed(100 * restored['7.3']['third template'], 0)} points",
            *(f"{h} ({signed(100 * restored[h]['third template'], 0)})" for h in ("9.9", "7.9")),
        ],
        "W23": [
            *(signed(mlp["edits"][name]["shift"]) for name in ("whole layer", "active", "mixed")),
            signed(data["W23"]["new"]["edits"]["mixed"]["shift"]),
            f"{mlp['active coordinate']['moved by mixed patch (natural SDs)']:.1f} of its natural",
        ],
        "W24": [
            *(signed(paper["the four together"][name]) for name in ("forecast", "original model")),
            *(signed(new["the four together"][name]) for name in ("forecast", "original model")),
            signed(paper["8.6"]["original model"]),
            signed(new["8.6"]["original model"]),
            signed(new["8.3"]["original model"]),
        ],
        "W25": [
            f"norm {sizes['careful edit']:.2f} against {sizes['plain edit']:.2f}",
            *(
                signed(max(data["W25"]["shifts"][name]["unrelated sentences"]))
                for name in ("plain edit", "careful edit")
            ),
            signed(min(data["W25"]["shifts"]["patch"]["same fact, new words"]), 1),
        ],
    }
    words = data["W25"]["words"]
    for prompt in words["untouched"]:
        cells = [
            f"{words[name][prompt]['first'].strip()} ({words[name][prompt]['Paris']})"
            for name in ("untouched", "plain edit", "careful edit")
        ]
        quoted["W25"].append(f"| {prompt} | {' | '.join(cells)} |")
    sections = build_notebooks.sections()
    missing = [
        (week, text) for week in quoted for text in quoted[week] if text not in sections[week]
    ]
    assert not missing
    assert all((HERE / image).is_file() for image in re.findall(r"!\[.*?\]\((.*?)\)", README))


# Stock GPT-2


@pytest.fixture(scope="module")
def model():
    try:
        return gpt2.load()
    except (ImportError, OSError) as error:
        pytest.skip(f"The pinned gpt2 checkpoint can't be loaded offline: {error}")


@pytest.mark.parametrize("template", [gpt2.PAPER, gpt2.NEW, gpt2.THIRD])
def test_one_token_edits_match_the_full_model(model, template):
    tokenizer, network = model
    chosen = gpt2.items(6, seed=5)
    batch = gpt2.Batch(chosen, template)
    donor = gpt2.Batch([gpt2.repeat_other_name(item) for item in chosen], template)
    tokens = torch.tensor([tokenizer(item.text(template)).input_ids for item in chosen])
    rows = torch.arange(len(chosen))

    def full_model(module=None, replace=torch.clone):
        """Edit the last token inside an ordinary forward pass."""

        def edit(_, args):
            state = args[0].clone()
            state[:, -1] = replace(state[:, -1])
            return (state,)

        hook = module.register_forward_pre_hook(edit) if module else None
        try:
            with torch.no_grad():
                logits = network(tokens, use_cache=False).logits[:, -1]
        finally:
            if hook:
                hook.remove()
        return logits[rows, batch.answer] - logits[rows, batch.repeated]

    def swap_head(state):
        state = state.clone()
        state[:, 9 * 64 : 10 * 64] = donor.trace.heads[9][:, 9]
        return state

    blocks = network.transformer.h
    source = donor.trace.mlp[8]
    pairs = [
        (full_model(), batch.clean),
        (
            full_model(blocks[9].attn.c_proj, swap_head),
            batch.edited(gpt2.head_edits(donor.trace, [gpt2.NAME_MOVER])),
        ),
        (
            full_model(blocks[8].mlp.c_proj, lambda _: source),
            batch.edited(gpt2.Edits(mlp={8: lambda _: source})),
        ),
    ]
    for expected, actual in pairs:
        assert_close(actual, expected, atol=2e-4, rtol=0)
    assert (pairs[1][0] - pairs[0][0]).abs().mean() > 0.1  # the head patch does something


def test_donors_cross_name_and_slot():
    clean = gpt2.items(8, seed=3)
    same = {name: [] for name in gpt2.donors(clean)}
    for name, donor in gpt2.donors(clean).items():
        for before, after in zip(clean, donor, strict=True):
            same[name].append((before.repeated == after.repeated, before.slot == after.slot))
    assert {name: set(facts) for name, facts in same.items()} == {
        "itself": {(False, False)},
        "right name, wrong slot": {(True, False)},
        "new names, wrong slot": {(False, False)},
        "new names, right slot": {(False, True)},
        "right name, right slot": {(True, True)},
    }


def test_edits_reach_one_target_and_leave_the_model_intact(model):
    fact = gpt2.Fact()
    original = fact.matrix.weight.clone()
    patch = fact.find_patch(3.0)
    with torch.no_grad():
        full = gpt2.rank_one_edit(fact.key, patch)
        change = fact.match(full, 3.0)
        # The search assumes a single crossing between no edit and the full edit.
        sweep = torch.stack([fact.with_weight(s / 8 * full, [gpt2.FACT])[0] for s in range(9)])
        assert (sweep.diff() > 0).all()
        assert_close(fact.margins([gpt2.FACT], patch)[0], torch.tensor(3.0), atol=0.01, rtol=0)
        assert_close(fact.with_weight(change, [gpt2.FACT])[0], torch.tensor(3.0), atol=0.01, rtol=0)
        others = gpt2.PROBES["other places in Paris"]
        assert torch.equal(fact.margins(others, patch), fact.margins(others))
        assert fact.ranking(gpt2.FACT)["first"] == " Paris"
        with fact.changed(change):
            assert fact.ranking(gpt2.FACT)["first"] == " Rome"
    assert torch.equal(fact.matrix.weight, original)
