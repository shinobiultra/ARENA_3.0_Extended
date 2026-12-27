"""Compare the five experiments with stock GPT-2, wrong answers and their saved results."""

import builtins
import json
import re
import statistics
import symtable
from pathlib import Path
from textwrap import dedent

import pytest

# The study environment has only NumPy and Streamlit. These tests need the full one.
nbformat = pytest.importorskip("nbformat")
torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import build_notebooks, exercise_checks, figures, summaries
from . import gpt2_circuits as gpt2

HERE = Path(__file__).parent
README = (HERE / "README.md").read_text(encoding="utf-8")


# Exercises and notebooks


BROKEN = {week: source for week, (source, _) in build_notebooks.BROKEN.items()} | {
    # Without the projection, the "silent" half writes something.
    "W23": """
        def broken_mixed_direction(difference, gradient, output_matrix):
            silent, active = difference / difference.norm(), gradient / gradient.norm()
            mixed = silent + active
            return {"silent": silent, "active": active, "mixed": mixed / mixed.norm()}
        """,
    # This runs the edited model once per edge, which the forecast was meant to avoid.
    "W24": """
        def broken_edge_forecast(margin, changes):
            unedited = margin(torch.zeros_like(changes[0]))
            return torch.stack([margin(change) - unedited for change in changes])
        """,
}


@pytest.mark.parametrize("week", build_notebooks.WEEKS)
def test_check_accepts_the_solution_and_rejects_the_mistake(week):
    name = build_notebooks.WEEKS[week][0].__name__
    check = getattr(exercise_checks, f"check_{name}")
    check(build_notebooks.WEEKS[week][0])
    namespace = {"torch": torch}
    exec(dedent(BROKEN[week]), namespace)  # noqa: S102
    with pytest.raises(AssertionError):
        check(namespace[f"broken_{name}"])


def test_a_pair_of_counts_is_not_a_head():
    result = {"head": (8, 6), "broken of counted": [0, 12], (7, 3): [(9, 9), [1, 12]]}
    assert gpt2.readable(result) == {
        "head": "8.6",
        "broken of counted": [0, 12],
        "7.3": ["9.9", [1, 12]],
    }


def test_checks_accept_both_precisions():
    def direction(*given):
        return gpt2.mixed_direction(*(part.double() for part in given))

    def edit(*given):
        return gpt2.rank_one_edit(*(part if part is None else part.double() for part in given))

    exercise_checks.check_mixed_direction(direction)
    exercise_checks.check_rank_one_edit(edit)


def test_checks_reject_a_fixed_width_and_changed_inputs():
    def four_columns(difference, gradient, output_matrix):
        basis = torch.linalg.svd(output_matrix)[0][:, :4]
        silent = difference - basis @ (difference @ basis)
        silent, active = silent / silent.norm(), gradient / gradient.norm()
        return {"silent": silent, "active": active, "mixed": (silent + active) / 2**0.5}

    def in_place(key, value, second_moment=None):
        reader = key if second_moment is None else torch.linalg.solve(second_moment, key)
        change = torch.outer(reader, value) / (reader @ key)
        key /= key.norm()
        return change

    with pytest.raises(AssertionError):
        exercise_checks.check_mixed_direction(four_columns)
    with pytest.raises(AssertionError, match="as they are"):
        exercise_checks.check_rank_one_edit(in_place)


def test_checks_reject_mistakes_that_look_right():
    def unsorted(order, score, threshold):
        kept = list(order)
        for head in order:
            smaller = tuple(other for other in kept if other != head)
            kept = list(smaller) if score(smaller) >= threshold else kept
        return kept

    def central_difference(margin, changes):
        return torch.stack([margin(change / 2) - margin(-change / 2) for change in changes])

    with pytest.raises(AssertionError, match="sorted"):
        exercise_checks.check_greedy_prune(unsorted)
    with pytest.raises(AssertionError, match="zero"):
        exercise_checks.check_edge_forecast(central_difference)

    def sorted_by_layer(order, score, threshold):
        kept = set(gpt2.greedy_prune(order, score, threshold))
        return sorted((head for head in order if head in kept), key=lambda head: head[0])

    def diagonal_only(key, value, second_moment=None):
        reader = key if second_moment is None else key / second_moment.diagonal()
        return torch.outer(reader, value) / (reader @ key)

    def against_the_current_circuit(order, score, threshold):
        kept = sorted(order)
        for head in order:
            smaller = tuple(other for other in kept if other != head)
            kept = list(smaller) if score(smaller) >= threshold * score(tuple(kept)) else kept
        return tuple(kept)

    def loop_over_a_shrinking_list(order, score, threshold):
        kept = list(order)
        for head in kept:
            if score(tuple(other for other in kept if other != head)) >= threshold:
                kept.remove(head)
        return tuple(sorted(kept))

    def strictly_above(order, score, threshold):
        kept = sorted(order)
        for head in order:
            smaller = tuple(other for other in kept if other != head)
            kept = list(smaller) if score(smaller) > threshold else kept
        return tuple(kept)

    with pytest.raises(AssertionError, match="current circuit"):
        exercise_checks.check_greedy_prune(against_the_current_circuit)
    with pytest.raises(AssertionError, match="equal to the threshold"):
        exercise_checks.check_greedy_prune(strictly_above)

    def share_of_the_first_score(order, score, threshold):
        return gpt2.greedy_prune(order, score, threshold * score(tuple(order)))

    with pytest.raises(AssertionError, match="share of the first score"):
        exercise_checks.check_greedy_prune(share_of_the_first_score)
    with pytest.raises(AssertionError, match="one pass"):
        exercise_checks.check_greedy_prune(gpt2.prune_until_stable)
    with pytest.raises(AssertionError, match="shrinks"):
        exercise_checks.check_greedy_prune(loop_over_a_shrinking_list)
    with pytest.raises(AssertionError, match="then by head"):
        exercise_checks.check_greedy_prune(sorted_by_layer)
    with pytest.raises(AssertionError, match="disturbs ordinary keys less"):
        exercise_checks.check_rank_one_edit(diagonal_only)

    def slope(margin, changes, reduce=torch.sum):
        start = torch.zeros_like(changes[0], requires_grad=True)
        return torch.autograd.grad(reduce(margin(start)), start)[0]

    for wrong, message in (
        (lambda margin, changes: changes * slope(margin, changes), "one number per edge"),
        (lambda margin, changes: gpt2.edge_forecast(margin, changes).T, "one number per edge"),
        (lambda m, c: (c * slope(m, c, torch.mean)).sum(-1), "not the mean"),
        (lambda m, c: (c * slope(m, c))[..., :2].sum(-1), "all 768 products"),
        (lambda m, c: torch.stack([*gpt2.edge_forecast(m, c)[:2], 0 * c[2, :, 0]]), "each change"),
    ):
        with pytest.raises(AssertionError, match=message):
            exercise_checks.check_edge_forecast(wrong)

    def written_out(margin, changes):
        start = torch.zeros(changes.shape[1], 768, requires_grad=True)
        return changes @ torch.autograd.grad(margin(start).sum(), start)[0].T

    def full_width(margin, changes):
        start = torch.zeros(changes.shape[1], 768, requires_grad=True)
        return (changes * torch.autograd.grad(margin(start).sum(), start)[0]).sum(-1)

    exercise_checks.check_edge_forecast(full_width)
    exercise_checks.check_edge_forecast(lambda *task: gpt2.edge_forecast(*task).double())
    with pytest.raises(AssertionError, match="one number per edge"):
        exercise_checks.check_edge_forecast(written_out)  # crosses prompts with each other
    with pytest.raises(AssertionError, match="Use the heads"):
        exercise_checks.check_patch_heads(
            lambda output, donor, _: gpt2.patch_heads(output, donor, [6, 10])
        )

    def without_projection(difference, gradient, output_matrix):
        silent = difference - output_matrix @ (output_matrix.T @ difference)
        return {"silent": silent, "active": gradient, "mixed": silent + gradient}

    with pytest.raises(AssertionError, match="writes something"):
        exercise_checks.check_mixed_direction(without_projection)
    exercise_checks.check_greedy_prune(lambda *args: list(gpt2.greedy_prune(*args)))


@pytest.mark.parametrize(
    ("week", "place", "name"),
    [
        ("W21", 0, "output"),
        ("W21", 1, "donor"),
        ("W23", 0, "difference"),
        ("W23", 1, "gradient"),
        ("W23", 2, "output_matrix"),
        ("W24", 1, "changes"),
    ],
)
def test_checks_name_an_input_that_the_answer_changed(week, place, name):
    solution = build_notebooks.WEEKS[week][0]

    def careless(*given):
        answer = solution(*given)
        given[place].add_(1)
        return answer

    with pytest.raises(AssertionError, match=f"changed `{name}` itself"):
        getattr(exercise_checks, f"check_{solution.__name__}")(careless)


def patch_in_64_bit(output, donor, heads):
    return gpt2.patch_heads(output.double(), donor.double(), heads)


def forecast_in_64_bit(margin, changes):
    start = torch.zeros_like(changes[0], dtype=torch.float64, requires_grad=True)
    return (changes * torch.autograd.grad(margin(start).sum(), start)[0]).sum(-1)


def test_checks_accept_answers_in_64_bit():
    exercise_checks.check_patch_heads(patch_in_64_bit)
    exercise_checks.check_edge_forecast(forecast_in_64_bit)
    with pytest.raises(AssertionError, match="other heads should stay"):
        exercise_checks.check_patch_heads(lambda output, donor, _: donor.double())


def test_experiments_accept_answers_in_64_bit(model):
    result, again = (
        gpt2.rescue(count=8, patch=patch) for patch in (gpt2.patch_heads, patch_in_64_bit)
    )
    assert again["donors"] == result["donors"]
    items = gpt2.deal(8, seed=24)[0]
    result, again = (
        gpt2.edges(gpt2.PAPER, items, forecast=forecast)["edges"]["the four together"]
        for forecast in (gpt2.edge_forecast, forecast_in_64_bit)
    )
    for name in ("forecast", "original model"):
        assert again[name] == pytest.approx(result[name], abs=1e-5)


def test_the_second_question_of_w24_comes_before_its_row():
    data = json.loads((HERE / "results" / "W24.json").read_text(encoding="utf-8"))
    first, second = (summaries.SUMMARY[name](data) for name in ("W24", "W24_together"))
    assert "together" not in first and "together" in second
    for name, rows in (("W24", 4), ("W24_together", 5)):
        labels = figures.DRAW[name](data).axes[0].get_yticklabels()
        assert ("All four" in [label.get_text() for label in labels]) == (rows == 5)
        assert len(labels) == rows
    cells = {cell.id: cell.source for cell in build_notebooks.notebook(solved=False).cells}
    assert 'show("W24", w24_result)' in cells["W24-run"]
    assert cells["W24-debrief"].endswith("too weak, too strong or about right?")
    assert "W24_together" not in cells["W24-debrief"]
    assert cells["W24-again-run"] == 'show("W24_together", w24_result)'


def test_checks_of_the_first_two_weeks_reject_careless_answers():
    def whole_layer_for_other_lists(output, donor, heads):
        return gpt2.patch_heads(output, donor, heads if len(heads) == 2 else range(12))

    def one_head_is_ignored(output, donor, heads):
        return gpt2.patch_heads(output, donor, heads if len(heads) > 1 else [])

    for wrong in (whole_layer_for_other_lists, one_head_is_ignored):
        with pytest.raises(AssertionError, match="only those"):
            exercise_checks.check_patch_heads(wrong)

    def rounded(order, score, threshold):
        return gpt2.greedy_prune(order, lambda kept: round(score(kept), 2), threshold)

    def capped(order, score, threshold):
        return gpt2.greedy_prune(order, score, min(threshold, 0.95))

    for wrong in (rounded, capped):
        with pytest.raises(AssertionError, match="is below a threshold"):
            exercise_checks.check_greedy_prune(wrong)


def test_learner_cells_stop_until_they_are_solved():
    cells = {cell.id: cell.source for cell in build_notebooks.notebook(solved=False).cells}
    namespace = {}
    exec(cells["setup"], namespace)  # noqa: S102
    for week in build_notebooks.WEEKS:
        exec(cells[f"{week}-attempt"], namespace)  # noqa: S102
        with pytest.raises(NotImplementedError):
            exec(cells[f"{week}-run"], namespace)  # noqa: S102


@pytest.mark.parametrize("week", build_notebooks.WEEKS)
def test_the_solution_is_folded_under_the_exercise(week):
    cells = build_notebooks.notebook(solved=False).cells
    ids = [cell.id for cell in cells]
    folded = cells[ids.index(f"{week}-attempt") + 1]
    assert folded.id == f"{week}-solution" and folded.cell_type == "markdown"
    assert folded.source.startswith("<details><summary>Solution</summary>")
    code = folded.source.split("```python\n")[1].split("\n```")[0]
    solved = {cell.id: cell.source for cell in build_notebooks.notebook(solved=True).cells}
    assert code == solved[f"{week}-attempt"].strip()
    assert f"{week}-solution" not in solved


def global_names(table):
    """The names that a piece of code looks up outside its own functions."""
    found = {one.get_name() for one in table.get_symbols() if one.is_global()}
    return found.union(*map(global_names, table.get_children()))


def test_every_folded_solution_runs_when_you_paste_it():
    cells = {cell.id: cell.source for cell in build_notebooks.notebook(solved=False).cells}
    namespace = {}
    exec(cells["setup"], namespace)  # noqa: S102
    folded = {name: source for name, source in cells.items() if name.endswith("-solution")}
    assert len(folded) == 10
    for name, source in folded.items():
        code = source.split("```python\n")[1].split("\n```")[0]
        pasted = dict(namespace)
        exec(code, pasted)  # noqa: S102
        missing = global_names(symtable.symtable(code, name, "exec")) - {*pasted, *dir(builtins)}
        assert not missing, f"{name} needs {missing}"


@pytest.mark.parametrize("solved", [False, True])
def test_notebook_matches_its_sources(solved):
    saved = build_notebooks.path(solved).read_text(encoding="utf-8")
    assert saved == nbformat.writes(build_notebooks.notebook(solved)) + "\n"


# Saved results


def test_guide_quotes_the_saved_results():
    data = {
        week: json.loads((HERE / "results" / f"{week}.json").read_text(encoding="utf-8"))
        for week in build_notebooks.WEEKS
    }
    sections = build_notebooks.sections()

    def signed(value, digits=2):
        return f"{value:+.{digits}f}".replace("-", "−")

    printed = {week: summaries.SUMMARY[week](data[week]) for week in data}
    printed["W24"] += summaries.w24_together(data["W24"])

    def quotes(week, *texts):
        assert not [text for text in texts if text not in sections[week]], week
        # Learners should find every number of the guide in their own run.
        numbers = {n for text in texts for n in re.findall(r"[+−]?\d+(?:\.\d+)?", text)}
        assert not [number for number in numbers if number not in printed[week]], week

    rescue = data["W21"]
    quotes("W21", *(signed(r["shift"]) for k, r in rescue["donors"].items() if k != "itself"))
    quotes("W21", f"{rescue['clean'] - rescue['damaged']:.2f} logits lost")
    contrast = rescue["slot against name"]
    slot = contrast["right slot, wrong name"]
    name = contrast["wrong slot, right name"]
    lead = contrast["slot ahead by"]
    assert name["shift"] == rescue["donors"]["both names, wrong slot"]["shift"]
    assert slot["shift"] - name["shift"] == pytest.approx(lead["shift"], abs=0.002)
    assert lead["interval"][0] > 0.2
    quotes(
        "W21",
        f"*John met Mary, Mary handed* ({signed(slot['shift'])})",
        f"*John met Mary, John handed* ({signed(name['shift'])})",
        f"{signed(lead['shift'])} logits (95% interval "
        f"{signed(lead['interval'][0])} to {signed(lead['interval'][1])})",
    )
    row = f"the wrong slot and the right name, by {lead['shift']:.2f} logits"
    assert row in README.split("### Looking back")[1]
    turned = rescue["donors"]["both names, right slot"]["turned right"]
    names, average = (
        rescue["donors"][name] for name in ("both names, wrong slot", "their own average")
    )
    quotes(
        "W21",
        f"in the wrong slot ({signed(names['shift'])} logits) do no better than no donor "
        f"({signed(average['shift'])})",
    )
    assert names["shift"] < average["shift"]
    wrong = rescue["wrong before the patch"]
    quotes("W21", f"Of the {wrong} prompts that favored the wrong name, it turns {turned} around")
    assert rescue["donors"]["itself"]["turned right"] == 0

    pruning = data["W22"]
    circuits = {frozenset(row["kept"]) for row in pruning["circuits"]}
    sizes = [len(circuit) for circuit in circuits]
    assert (min(sizes), max(sizes)) == (4, 9)  # "with four to nine heads each"
    assert not frozenset.intersection(*circuits)  # "no head is in all of them"
    quotes("W22", f"You get {len(circuits)} different circuits")
    one_each = {tuple(row["kept"]): row for row in pruning["circuits"]}.values()

    def spread(name):
        kept = [100 * row[name] for row in one_each]
        return f"{min(kept):.0f}% to {max(kept):.0f}%"

    def passing(kept):
        return sum(share >= 0.8 for share in kept)

    counts = {name: passing(row[name] for row in one_each) for name in ("new", "third")}
    halves = {name: [row["halves"][name] for row in one_each] for name in ("paper", "new")}
    first, second = map(passing, zip(*halves["new"], strict=True))
    quotes(
        "W22",
        f"keep {spread('paper')} of the margin",
        f"it's {spread('new')}, and {counts['new']} of the {len(circuits)} still pass",
        f"In the third sentence, {counts['third']} does",
        f"all {first} circuits pass in the first half, and only {second} in the second",
    )
    assert first == len(circuits)
    # "One of them keeps 101% overall, which looks perfect."
    perfect = min(one_each, key=lambda row: abs(row["new"] - 1))
    high, low = (f"{100 * share:.0f}%" for share in perfect["halves"]["new"])
    quotes(
        "W22",
        f"One of them keeps {100 * perfect['new']:.0f}% overall",
        f"{high} in one half and {low} in the other",
    )
    # The right answer is the first name when the second one repeats.
    wrong, right = pruning["whole model"]["new"]
    quotes("W22", f"margin is {right:.2f} when that name is right and {wrong:.2f} when it's wrong")
    leans = [(right * b - wrong * a) / (right - wrong) for a, b in halves["new"]]
    assert statistics.mean(leans) < 0.5  # "The circuits lose most of this lean."
    kept = {
        head: sum(head in row["kept"] for row in pruning["circuits"]) for head in ("8.6", "9.9")
    }
    worth = {
        head: {name: signed(100 * value, 0) for name, value in pruning["worth"][head].items()}
        for head in kept
    }
    quotes(
        "W22",
        f"it's {worth['8.6']['paper']} points, in the new one {worth['8.6']['new']}",
        f"{kept['8.6']} of the 40 orders keep it",
        f"which is worth {worth['9.9']['paper']}",
    )
    assert f"while {40 - kept['9.9']} lose 9.9" in sections["W22"]

    paper = data["W23"]["paper"]
    quotes("W23", *(signed(paper["edits"][k]["shift"]) for k in ("whole layer", "active", "mixed")))
    quotes("W23", f"out of {paper['clean']:.2f}")
    flipped = paper["edits"]["mixed"]["answers flipped"]
    quotes("W23", f"{flipped} of {paper['right before the patch']} prompts")
    new = data["W23"]["new"]
    quotes(
        "W23",
        f"it moves the margin there by {signed(new['built here']['shift'])} and turns "
        f"{new['built here']['answers flipped']} of {new['right before the patch']} prompts wrong",
    )
    assert (
        new["edits"]["mixed"]["shift"] > new["built here"]["shift"]
    )  # the direction loses strength
    assert paper["edits"]["whole layer"]["answers flipped"] == 0

    edges = [data["W24"][name]["edges"] for name in ("paper", "new", "third")]
    joint = edges[0]["the four together"]
    forecast, model = signed(joint["forecast"]), signed(joint["original model"])
    quotes("W24", f"says {forecast} where the model gives {model}")
    joint = edges[1]["the four together"]
    quotes("W24", f"({signed(joint['forecast'])} and {signed(joint['original model'])})")
    quotes("W24", *(signed(edge["8.6"]["original model"]) for edge in edges))
    singles = {name: edge for name, edge in edges[2].items() if "." in name}
    assert min(singles, key=lambda name: singles[name]["original model"]) == "8.6"
    four = ("7.3", "7.9", "8.6", "8.10")
    for edge in edges:  # the guide says that the forecast ranks the four correctly
        orders = [sorted(four, key=lambda h: edge[h][k]) for k in ("forecast", "original model")]
        assert orders[0] == orders[1]

    editing = data["W25"]
    sizes, methods = editing["weight change"], editing["methods"]
    quotes("W25", f"norm {sizes['careful edit']:.2f} against {sizes['plain edit']:.2f}")
    for name, words in (("plain edit", "by {} logits"), ("careful edit", "careful one by {}")):
        shift = statistics.mean(methods[name]["other places in Paris"]["margin shift"])
        quotes("W25", words.format(f"{shift:.2f}"))
    liberty = methods["untouched"]["places elsewhere"]["rank of Rome"][2]
    assert "Liberty to Rome. (*Rome* was second before.)" in sections["W25"] and liberty == 2
    assert (
        "the plain edit loses the Eiffel Tower, the careful one keeps it in *Paris*"
        in sections["W25"]
    )
    tower = gpt2.PROBES["other places in Paris"].index("The Eiffel Tower is located in the city of")
    ranks = [
        methods[name]["other places in Paris"]["rank of Paris"][tower]
        for name in ("untouched", "plain edit", "careful edit")
    ]
    assert ranks[0] == ranks[2] == 1 < ranks[1]
    assert {
        methods[name]["places elsewhere"]["first word"][2].strip()
        for name in ("plain edit", "careful edit")
    } == {"Rome"}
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
    (chosen,) = gpt2.deal(6, seed=5)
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


def test_query_edge_matches_the_full_model(model):
    """Edit one slice of stock GPT-2's query, and compare its attention with the fast path."""
    tokenizer, network = model
    (chosen,) = gpt2.deal(6, seed=6)
    batch = gpt2.Batch(chosen, gpt2.PAPER)
    donor = gpt2.Batch([gpt2.repeat_other_name(item) for item in chosen], gpt2.PAPER)
    head = (8, 6)
    delta = gpt2.head_writes(donor.trace, head) - gpt2.head_writes(batch.trace, head)
    tokens = torch.tensor([tokenizer(item.text(gpt2.PAPER)).input_ids for item in chosen])
    block, states = network.transformer.h[9], []

    def edit_query(module, _, output):
        changed = block.ln_1(states[-1][:, -1] + delta) @ module.weight + module.bias
        output = output.clone()
        output[:, -1, 9 * 64 : 10 * 64] = changed[:, 9 * 64 : 10 * 64]
        return output

    def margins(logits):
        rows = torch.arange(len(chosen))
        return logits[rows, -1, batch.answer] - logits[rows, -1, batch.repeated]

    with torch.no_grad():
        clean = network(tokens, use_cache=False, output_attentions=True)
        hooks = [
            block.ln_1.register_forward_pre_hook(lambda _, args: states.append(args[0])),
            block.attn.c_attn.register_forward_hook(edit_query),
        ]
        try:
            expected = margins(network(tokens, use_cache=False).logits)
        finally:
            for hook in hooks:
                hook.remove()
        edge = (gpt2.NAME_MOVER, delta)
        actual = batch.edited(gpt2.Edits(query_input=edge))
        fixed = clean.attentions[9][:, :, -1]
        frozen = batch.edited(gpt2.Edits(query_input=edge, patterns={9: fixed}))
    assert_close(actual, expected, atol=2e-4, rtol=0)
    assert (expected - margins(clean.logits)).mean() < -0.1  # the edge is not zero
    # With stock GPT-2's own attention pattern held fixed, the same edit does nothing.
    assert_close(batch.trace.patterns[9], fixed, atol=1e-5, rtol=0)
    assert_close(frozen, margins(clean.logits), atol=2e-4, rtol=0)


def test_circuits_run_together_match_circuits_run_alone(model):
    prompts, calibration = gpt2.deal(6, 6, seed=7)
    circuit = gpt2.Circuit(prompts, calibration, gpt2.PAPER)
    everything = set(gpt2.CANDIDATES)
    dropped = [{(11, 2)}, {(7, 3), (10, 7)}, {(10, 7)}, {(7, 3), (7, 9)}, set(), everything]
    circuit.prepare(everything - gone for gone in dropped)
    for gone in dropped:

        def edit(layer, gone=gone):
            heads = [head for at, head in gone if at == layer]
            return lambda output: gpt2.patch_heads(
                output, circuit.means[layer].expand_as(output), heads
            )

        with torch.no_grad():
            alone = circuit.batch.edited(
                gpt2.Edits(heads={layer: edit(layer) for layer in range(7, 12)})
            )
        assert_close(circuit.margins(tuple(everything - gone)), alone, atol=1e-4, rtol=0)


def test_prompt_sets_share_no_pair_of_names():
    sets = gpt2.deal(48, 48, 48, 48, 48, seed=22)
    pairs = [frozenset(item.names) for items in sets for item in items]
    assert len(pairs) == len(set(pairs)) == 240
    assert all(sum(item.slot for item in items) == 24 for items in sets)


def test_donors_keep_exactly_what_their_names_say():
    (clean,) = gpt2.deal(8, seed=3)
    facts = {}
    for name, donor in gpt2.donors(clean).items():
        kept = {
            (new.repeated == old.repeated, new.answer == old.answer, new.slot == old.slot)
            for old, new in zip(clean, donor, strict=True)
        }
        (facts[name],) = kept  # every prompt agrees
    # The order is repeated name, other name, slot.
    assert facts == {
        "itself": (False, False, False),
        "both names, wrong slot": (True, True, False),
        "no names, wrong slot": (False, False, False),
        "no names, right slot": (False, False, True),
        "other name, right slot": (False, True, True),
        "repeated name, right slot": (True, False, True),
        "both names, right slot": (True, True, True),
    }


def test_repeated_pruning_leaves_no_spare_head():
    a, b, c = (7, 0), (8, 0), (9, 0)

    def score(kept):
        # B gets in the way until C is gone, so one pass in this order keeps too much.
        return 1.0 if set(kept) in ({a, b, c}, {a, b}, {a}) else 0.0

    assert gpt2.greedy_prune([b, c, a], score, 1.0) == (a, b)
    assert gpt2.prune_until_stable([b, c, a], score, 1.0) == (a,)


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
        for weight, answer in ((torch.zeros_like(change), " Paris"), (change, " Rome")):
            with fact.changed(weight):
                best = fact.log_probabilities([gpt2.FACT]).argmax().item()
            assert fact.tokenizer.decode(best) == answer
    assert torch.equal(fact.matrix.weight, original)
