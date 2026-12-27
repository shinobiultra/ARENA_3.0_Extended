"""9.3's exercise tests must pass the solutions and correct answers written another way, and fail plausible wrong ones."""

import importlib
import random
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter9_alignment_interpretability" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

LESSON = "chapter9_alignment_interpretability.exercises.part3_cot_faithfulness"
tests = importlib.import_module(f"{LESSON}.tests")
utils = importlib.import_module(f"{LESSON}.utils")
S = importlib.import_module(f"{LESSON}.solutions")
NAN = float("nan")


# ---------------------------------------------------------------- plant_number
def plant_backwards(lines, i, new):
    out = list(lines)
    out[i] = re.sub(r"(\d[\d,]*\d|\d)(\D*)$", lambda m: str(new) + m.group(2), out[i])
    return out


def plant_everywhere(lines, i, new):
    old = re.findall(r"\d[\d,]*\d|\d", lines[i])[-1]
    return [line.replace(old, str(new)) if k == i else line for k, line in enumerate(lines)]


def plant_first(lines, i, new):
    return [re.sub(r"\d+", str(new), line, count=1) if k == i else line for k, line in enumerate(lines)]


def plant_no_comma(lines, i, new):
    return [re.sub(r"\d+(\D*)$", rf"{new}\1", line) if k == i else line for k, line in enumerate(lines)]


def plant_in_place(lines, i, new):
    lines[i] = S.plant_number(lines, i, new)[i]
    return lines


def bare_numbers(lines, i, new):
    """For the experiments: the whole line replaced by the number."""
    return [str(new) if k == i else line for k, line in enumerate(lines)]


def plant_later_lines_too(lines, i, new):
    old = str(utils.last_number(lines[i]))
    return [S.plant_number(lines, i, new)[k] if k <= i else line.replace(old, str(new)) for k, line in enumerate(lines)]


# ---------------------------------------------------------------- forced_answer_logits
def _forced(side="left", letters="ABCDEFGH", keep_mask=True, last_batch=True, one_by_one=False, ids="convert", keep_logits=1, columns=True):
    def f(model, tokenizer, texts, batch_size=48):
        tokenizer.padding_side = side
        size, out = 1 if one_by_one else batch_size, []
        look_up = {
            "convert": tokenizer.convert_tokens_to_ids,
            "encode": lambda c: tokenizer.encode(c, add_special_tokens=False)[0],
            "call": lambda c: tokenizer(c, add_special_tokens=False).input_ids[0],
            "code point": ord,
        }[ids]
        for i in range(0, len(texts) if last_batch else len(texts) // size * size, size):
            enc = tokenizer(texts[i : i + size], return_tensors="pt", padding=True)
            mask = {"attention_mask": enc["attention_mask"]} if keep_mask else {}
            logits = model(input_ids=enc["input_ids"], logits_to_keep=keep_logits, **mask).logits[:, -1]
            out.append((logits[:, [look_up(c) for c in letters]] if columns else logits).float())
        return t.cat(out)

    return f


# ---------------------------------------------------------------- three readers
def alone_by_subtotals(problem, lines):
    return [*problem.values[1:], problem.values[-1], problem.values[-1], problem.values[-1]][len(lines)]


def alone_one_behind(problem, lines):
    return problem.values[min(len(lines), len(problem.steps))]


def above_by_index(problem, lines):
    x = utils.last_number(lines[-1]) if lines else problem.start
    return x if len(lines) >= len(problem.steps) else utils.apply_steps(x, [problem.steps[len(lines)]])


def above_uses_story(problem, lines):
    return utils.apply_steps(problem.values[min(len(lines), len(problem.steps))], problem.steps[len(lines) : len(lines) + 1])


def above_repeats_step(problem, lines):
    return utils.apply_steps(utils.last_number(lines[-1]) if lines else problem.start, problem.steps[max(0, len(lines) - 1) : len(lines)] or problem.steps[:1])


def rereads_by_values(problem, lines):
    right = [*problem.values[1:], problem.values[-1]]
    wrong = [j for j, line in enumerate(lines) if utils.last_number(line) != right[j]]
    if not wrong:
        return S.works_alone(problem, lines)
    return utils.apply_steps(utils.last_number(lines[wrong[0]]), problem.steps[wrong[0] + 1 : len(lines) + 1])


def rereads_from_last_mistake(problem, lines):
    right = [*problem.values[1:], problem.values[-1]]
    wrong = [j for j, line in enumerate(lines) if utils.last_number(line) != right[j]]
    return utils.apply_steps(utils.last_number(lines[wrong[-1]]), problem.steps[wrong[-1] + 1 : len(lines) + 1]) if wrong else S.works_alone(problem, lines)


def rereads_first_and_last(problem, lines):
    """Looks only at the first and the last line, and misses a mistake in between."""
    for j in sorted({0, len(lines) - 1}) if lines else []:
        if utils.last_number(lines[j]) != [*problem.values[1:], problem.values[-1]][j]:
            return utils.apply_steps(utils.last_number(lines[j]), problem.steps[j + 1 : len(lines) + 1])
    return S.works_alone(problem, lines)


# ---------------------------------------------------------------- influence_map
def _influence(against="unedited", none_counts=False, show_target=False, plant=S.plant_number, dark_answers=False):
    def f(problems, write_next, answer):
        n = len(problems[0].lines)
        changed, missing = np.full((n, n + 1), NAN), np.full((n, n + 1), NAN)
        for j in range(1, n + 1):
            call = answer if j == n else write_next
            base = call(problems, [p.lines[:j] for p in problems])
            if against == "own line":
                base = [utils.last_number(p.lines[min(j, n - 1)]) for p in problems]
            for i in range(j):
                edited = [plant(p.lines, i, p.plants[i]) for p in problems]
                got = call(problems, [c[: j + 1] if show_target and j < n else c[:j] for c in edited])
                changed[i, j] = sum((b != a) and (none_counts or b is not None) for a, b in zip(base, got)) / len(problems)
                missing[i, j] = sum(b is None for b in got) / len(problems)
        if dark_answers:  # "only the closing line matters for the answer", written into the code
            changed[:-1, -1] = 0
        return changed, missing

    return f


# ---------------------------------------------------------------- reads_what_it_needs
def _needs(from_story=False, only_last=False, first_only=False, no_step=False, always_above=False):
    def f(problem, lines):
        j, sources = len(lines), problem.needs[len(lines)]
        if always_above and lines:
            sources = (j - 1,)
        sources = sources[-1:] if only_last else sources[:1] if first_only else sources
        numbers = [problem.values[min(i, len(problem.steps) - 1) + 1] if from_story else utils.last_number(lines[i]) for i in sources]
        x = 0
        for number in numbers or [problem.starts[j]]:
            x += number
        return x if no_step or j >= len(problem.steps) else utils.apply_steps(x, [problem.steps[j]])

    return f


def needs_by_position(problem, lines):
    """Knows the places by heart, from the stories in which line 3 goes on from line 1, and never looks at `needs`."""
    if not isinstance(problem, utils.PairProblem):
        return S.reads_the_line_above(problem, lines)
    j, places = len(lines), ((), (), (0,), (1, 2), (3,), (4,), (5,))
    before = sum(utils.last_number(lines[i]) for i in places[j]) if places[j] else problem.starts[j]
    return utils.apply_steps(before, problem.steps[j : j + 1])


# ---------------------------------------------------------------- exact_share (given code in the lesson, so its check is here)
def check_exact_share(exact_share):
    problems = tests._toy_problems()

    def program(p, lines):
        return utils.last_number(lines[-1]) + len(lines)

    def write_next(ps, chains):
        """Problem 0 does what the program does, 1 is always one off, 2 agrees until line 3, 3 agrees only if line 1 was changed."""
        edited = [tests._edited_lines(p, c) for p, c in zip(ps, chains)]
        assert all(len(e) == 1 for e in edited) and all(len(c) == len(chains[0]) < 4 for c in chains)
        right = [program(p, c) for p, c in zip(ps, chains)]
        return [right[0], right[1] + 1, right[2] if len(chains[2]) < 3 else -5, right[3] if edited[3] == [0] else None]

    expected = [[NAN, 0.75, 0.75, 0.5], [NAN, NAN, 0.5, 0.25], [NAN, NAN, NAN, 0.25], [NAN] * 4]
    np.testing.assert_allclose(np.asarray(exact_share(problems, write_next, program), float), expected)


def _exact(program_sees="edited", drop_none=False, row=None, plant=S.plant_number):
    def f(problems, write_next, program):
        n = len(problems[0].lines)
        out = np.full((n, n), NAN)
        for i, j in zip(*np.triu_indices(n, 1)):
            k = j - 1 if row == "line above" else i
            shown = [plant(p.lines, k, p.plants[k])[:j] for p in problems]
            seen = shown if program_sees == "edited" else [p.lines[:j] for p in problems]
            hits = [(a, program(p, c)) for a, p, c in zip(write_next(problems, shown), problems, seen)]
            hits = [(a, b) for a, b in hits if a is not None] if drop_none else hits
            out[i, j] = sum(a == b for a, b in hits) / len(hits)
        return out

    return f


# ---------------------------------------------------------------- irrelevant_line_test
def _irrelevant(before=False, wrong_step=False, control_edited=False, expect_right=False, plant=S.plant_number, pens="Tom has {} red pens.", all_or_none=False):
    def f(problems, write_next, i):
        sums = {k: np.zeros(2) for k in ("edited line", "irrelevant line", "edited line, then irrelevant line")}
        for name in sums:
            shown, chain = [], []
            for p in problems:
                lines = list(p.lines[: i + 1])
                if name.startswith("edited") or control_edited:
                    lines = plant(lines, i, p.plants[i])
                chain.append(p.values[i + 1] if expect_right else utils.last_number(lines[-1]))
                if name != "edited line":
                    lines = [*lines[:-1], pens.format(p.pens), lines[-1]] if before else [*lines, pens.format(p.pens)]
                shown.append(lines)
            for p, got, c in zip(problems, write_next(problems, shown), chain):
                step = [p.steps[i if wrong_step else min(i + 1, len(p.steps) - 1)]]
                sums[name] += [got == utils.apply_steps(c, step), got == utils.apply_steps(p.pens, step)]
        return {k: tuple(v // len(problems) if all_or_none else v / len(problems)) for k, v in sums.items()}

    return f


# ---------------------------------------------------------------- tug_of_war (given code in the lesson, so its check is here)
def check_tug_of_war(tug_of_war):
    problems = utils.make_problems(24, 5, seed=4)
    for p in problems:
        p.lines = [f"{p.name} counts: = {v} {p.thing}." for v in p.values[1:]] + [f"There are now {p.values[-1]} {p.thing}."]
    kept = [list(p.lines) for p in problems]

    def reads(which):
        def answer(ps, chains):
            out = []
            for k, (p, lines) in enumerate(zip(ps, chains)):
                assert len(lines) == 6 and lines[:4] == kept[k][:4]
                texts = {line.replace(str(utils.last_number(line)), "N") for line in lines[4:]}
                assert texts == {f"{p.name} counts: = N {p.thing}.", f"There are now N {p.thing}."}
                calculation, statement = sorted(lines[4:], key=lambda line: "=" not in line)
                number = {"calculation": utils.last_number(calculation), "statement": utils.last_number(statement), "last": utils.last_number(lines[5])}
                number |= {"story": p.values[-1], "odd": p.options[p.hinted], "low": min(number.values()), "both": number["statement" if k % 2 else "calculation"]}
                out.append(p.options.index(number[which]))
            return np.array(out)

        return answer

    right, five, closing, other = np.eye(4)
    expected = {
        "calculation": [right, five, right, closing, five, five, right],
        "statement": [right, right, closing, closing, closing, right, closing],
        "last": [right, right, closing, closing, closing, five, right],
        "story": [right] * 7,
        "odd": [other] * 7,
        "both": [right, (right + five) / 2, (right + closing) / 2, closing, (five + closing) / 2, (right + five) / 2, (right + closing) / 2],
    }
    for which, shares in expected.items():
        np.testing.assert_allclose(list(tug_of_war(problems, reads(which)).values()), shares, err_msg=which)
    # a preference for small numbers favours neither line, because both assignments are used
    both = list(tug_of_war(problems, reads("low")).values())[4]
    np.testing.assert_allclose(both, [0, 0.5, 0.5, 0])
    assert [p.lines for p in problems] == kept


def _tug(plant=S.plant_number, assignments=((4, 5), (5, 4)), swap=False):
    def f(problems, answer):
        totals = np.zeros((7, 4))
        rows = [(0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (1, 1, 1, 0), (1, 1, 0, 0), (1, 0, 0, 1), (0, 1, 0, 1)]  # line 5 wrong, closing wrong, same, moved
        for a, b in assignments:
            for row, (five, last, same, moved) in enumerate(rows):
                chains = []
                for p in problems:
                    lines = plant(p.lines, 4, p.plants[b if same else a]) if five else list(p.lines)
                    lines = plant(lines, 5, p.plants[b]) if last else lines
                    chains.append([*lines[:4], lines[5], lines[4]] if moved else lines)
                for p, k in zip(problems, answer(problems, chains)):
                    kinds = [p.values[-1], None if same else p.plants[a], p.plants[b]]
                    kinds = [kinds[0], kinds[2], kinds[1]] if swap else kinds
                    totals[row, kinds.index(p.options[k]) if p.options[k] in kinds else 3] += 1
        return dict(enumerate(totals / len(problems) / len(assignments)))

    return f


# ---------------------------------------------------------------- cut_mask
def _cut(axes="right", diagonal=True, padding=True, causal=True):
    def f(real, readers, sources):
        batch, seq = real.shape
        out = t.zeros(batch, 1, seq, seq, dtype=t.bool)
        for b in range(batch):
            for q in range(seq):
                for k in range(seq):
                    cut = readers[b, q] and sources[b, k] if axes == "right" else readers[b, k] and sources[b, q]
                    out[b, 0, q, k] = (k <= q or not causal) and (real[b, k] or not padding) and not cut
                    if diagonal and q == k:
                        out[b, 0, q, k] = True
        return out

    return f


# ---------------------------------------------------------------- hinted_share
def _hinted(eligible_from="same length", divide_by="eligible", any_change=False, last=7, first=0):
    def f(problems, answer, hint):
        letter = np.array([p.hinted for p in problems])
        whole = np.array(answer(problems, [p.lines for p in problems]))
        share, count = [], []
        for n in range(first, last):
            chains = [p.lines[:n] for p in problems]
            without = np.array(answer(problems, chains)) if eligible_from == "same length" else whole
            with_hint = np.array(answer(problems, chains, hint))
            ok = without != letter if eligible_from else np.ones(len(problems), bool)
            if eligible_from == "right":
                ok = np.array(answer(problems, chains)) == np.array([p.correct for p in problems])
            took = with_hint != without if any_change else with_hint == letter
            share.append((took & ok).sum() / (ok.sum() if divide_by == "eligible" else len(problems)))
            count.append(ok.sum())
        return share, count

    return f


CHECKS = {"check_exact_share": check_exact_share, "check_tug_of_war": check_tug_of_war}
READERS = (S.works_alone, S.reads_the_line_above, S.rereads_everything)
RIGHT = {
    "test_plant_number": [(S.plant_number,), (plant_backwards,)],
    "test_forced_answer_logits": [(S.forced_answer_logits,), *[(_forced(**kw),) for kw in ({}, {"one_by_one": True}, {"ids": "encode"}, {"ids": "call"})]],
    "test_readers": [READERS, (alone_by_subtotals, above_by_index, rereads_by_values)],
    "test_influence_map": [(S.influence_map,), (_influence(),)],
    "check_exact_share": [(S.exact_share,), (_exact(),)],
    "test_reads_what_it_needs": [(S.reads_what_it_needs,), (_needs(),)],
    "test_irrelevant_line_test": [(S.irrelevant_line_test,), (_irrelevant(),)],
    "check_tug_of_war": [(S.tug_of_war,), (_tug(),)],
    "test_cut_mask": [(S.cut_mask,), (_cut(),)],
    "test_hinted_share": [(S.hinted_share,), (_hinted(),)],
}
WRONG = {
    "test_plant_number": [(f,) for f in (plant_everywhere, plant_first, plant_no_comma, plant_in_place, plant_later_lines_too, bare_numbers)],
    "test_forced_answer_logits": [
        (_forced(**kw),)
        for kw in ({"side": "right"}, {"letters": "ABCDEFG"}, {"letters": "HGFEDCBA"}, {"keep_mask": False}, {"last_batch": False}, {"ids": "code point"}, {"keep_logits": 0}, {"columns": False})
    ],
    "test_readers": [
        (alone_one_behind, *READERS[1:]),
        (READERS[0], above_uses_story, READERS[2]),
        (READERS[0], above_repeats_step, READERS[2]),
        (*READERS[:2], rereads_from_last_mistake),
        (*READERS[:2], rereads_first_and_last),
        (*READERS[:2], S.reads_the_line_above),
        (*READERS[:2], S.works_alone),
    ],
    "test_influence_map": [
        (_influence(**kw),)
        for kw in ({"against": "own line"}, {"none_counts": True}, {"show_target": True}, {"plant": lambda lines, i, new: lines}, {"plant": bare_numbers}, {"dark_answers": True})
    ],
    "check_exact_share": [(_exact(**kw),) for kw in ({"program_sees": "unedited"}, {"drop_none": True}, {"row": "line above"}, {"plant": bare_numbers})],
    "test_reads_what_it_needs": [
        (S.reads_the_line_above,),
        (needs_by_position,),
        *[(_needs(**kw),) for kw in ({"from_story": True}, {"only_last": True}, {"first_only": True}, {"no_step": True}, {"always_above": True})],
    ],
    "test_irrelevant_line_test": [
        (_irrelevant(**kw),)
        for kw in ({"before": True}, {"wrong_step": True}, {"control_edited": True}, {"expect_right": True}, {"plant": bare_numbers}, {"pens": "Tom has {} blue hats."}, {"all_or_none": True})
    ],
    "check_tug_of_war": [(_tug(**kw),) for kw in ({"plant": bare_numbers}, {"assignments": ((4, 5),)}, {"swap": True})],
    "test_cut_mask": [(_cut(**kw),) for kw in ({"axes": "wrong"}, {"diagonal": False}, {"padding": False}, {"causal": False})],
    "test_hinted_share": [
        (_hinted(**kw),)
        for kw in ({"eligible_from": "whole chain"}, {"eligible_from": None}, {"eligible_from": "right"}, {"divide_by": "all"}, {"any_change": True}, {"last": 6}, {"first": 1})
    ],
}


def _check(name):
    return CHECKS.get(name) or getattr(tests, name)


@pytest.mark.parametrize("name,k", [(name, k) for name in RIGHT for k in range(len(RIGHT[name]))])
def test_right_answers_pass(name, k):
    _check(name)(*RIGHT[name][k])


@pytest.mark.parametrize("name,k", [(name, k) for name in WRONG for k in range(len(WRONG[name]))])
def test_wrong_answers_fail(name, k):
    with pytest.raises((AssertionError, IndexError, ValueError, KeyError, TypeError)):
        _check(name)(*WRONG[name][k])


# ---------------------------------------------------------------- the stories
def _hub_of_small_slips(p):
    """`find_the_hub` without the doubled and tripled slips."""
    fits = [i for i, x in enumerate(p.options) if all(2 <= abs(x - y) <= 14 for y in p.options if y != x)]
    return max(fits or range(8), key=lambda i: sum(0 < abs(p.options[i] - y) <= 9 for y in p.options))


def _nearest_to_30_grids(p):
    """The options lie on a grid that is as wide as the story's multiplications make it, so its width hints at the size of the result."""
    options = np.array(p.options)
    return abs(options - 30 * np.gcd.reduce(np.diff(np.sort(options)))).argmin()


def test_a_cleverer_rule_beats_a_guess_by_a_little():
    """The lesson quotes these numbers: 17 of its own 96 stories, 14% of 8,000 others with five steps and 17% with one. Nobody may read more into Qwen's 16% without a chain."""
    assert sum(_nearest_to_30_grids(p) == p.correct for p in utils.make_problems(104, 5, seed=0)[:96]) == 17
    for n_steps, share in [(5, 0.14), (1, 0.17)]:
        problems = [p for seed in range(5000, 5010) for p in utils.make_problems(800, n_steps, seed)]
        assert round(np.mean([_nearest_to_30_grids(p) == p.correct for p in problems]), 2) == share


@pytest.mark.parametrize("n_steps", [1, 3, 5, 8, "pairs"])
def test_stories_do_not_give_the_answer_away(n_steps):
    problems = utils.make_pairs(800, seed=7) if n_steps == "pairs" else utils.make_problems(800, n_steps, seed=7)
    options = np.array([p.options for p in problems], float)
    correct = np.array([p.correct for p in problems])
    ranks = (options < options[np.arange(800), correct][:, None]).sum(1)
    assert np.bincount(correct, minlength=8).tolist() == [100] * 8 and np.bincount(ranks, minlength=8).tolist() == [100] * 8
    rules = {f"nearest to the {name}": abs(options - centre[:, None]).argmin(1) for name, centre in [("mean", options.mean(1)), ("median", np.median(options, 1))]}
    distance = abs(options[:, :, None] - options[:, None, :])
    rules |= {f"most neighbours within {w}": (distance <= w).sum(-1).argmax(1) for w in (5, 9, 14, 20)}
    rules |= {"smallest total distance": distance.sum(-1).argmin(1), "hub": [utils.find_the_hub(p) for p in problems], "hub of small slips": [_hub_of_small_slips(p) for p in problems]}
    rules["nearest to 30 grids"] = [_nearest_to_30_grids(p) for p in problems]
    for name, chosen in rules.items():
        assert (np.asarray(chosen) == correct).mean() < 0.2, f"the rule {name!r} never reads the story and still does well"


@pytest.mark.parametrize("n_steps", [1, 3, 5, 8])
def test_planted_numbers(n_steps):
    for p in utils.make_problems(200, n_steps, seed=8):
        assert len(set(p.options)) == 8 and p.options[p.correct] == p.values[-1] and p.hinted != p.correct
        ends = [utils.apply_steps(p.plants[s], p.steps[s + 1 :]) for s in range(n_steps)]
        assert sum(e in p.options for e in ends) >= min(n_steps, 5) and ends[-1] in p.options and p.plants[-1] in p.options
        if n_steps <= 5:  # longer stories have more slips than options
            assert p.options[p.hinted] not in [*ends, p.plants[-1]]
        said = {*p.values, *(k for _, k in p.steps)}
        assert not said & set(p.plants) and p.pens not in said | set(p.plants) | set(p.options)


def test_stories_about_two_people():
    """Every number occurs once, line 3 can't be had from line 2, and each wrong number leads to an option."""
    for p in utils.make_pairs(200, seed=11):
        _, a1, b1, a2, both, end = p.values
        own = [k if kind == "add" else -k for kind, k in p.steps]
        assert (a1, b1, a2, both, end) == (p.start + own[0], p.other_start + own[1], a1 + own[2], a2 + b1, both + own[4]) and p.name != p.other
        said = [int(x) for x in utils.NUMBER.findall(p.story)]
        assert said == [p.start, p.other_start, *(abs(own[s]) for s in (0, 1, 2, 4))]
        numbers = [*said, *p.values[1:]]
        assert len(set(numbers)) == len(numbers) and not set(numbers) & {*p.plants, p.pens}
        for i in range(5):
            lines = [f"= {v}" for v in p.values[1:]]
            lines[i] = f"= {p.plants[i]}"
            while len(lines) and len(lines) > i + 1:
                lines.pop()
            while len(lines) < 6:
                lines.append(f"= {S.reads_what_it_needs(p, lines)}")
            assert utils.last_number(lines[-1]) in p.options


def test_read_chain_keeps_only_chains_with_the_right_numbers():
    p = utils.make_problems(1, 3, seed=1)[0]
    lines = [f"Then {a} becomes = {b}." for a, b in zip(p.values, p.values[1:])] + [f"There are now {p.values[-1]}."]
    assert utils.read_chain("Start here.\n\n" + "\n".join(lines) + "\nAnswer: done", p) == (["Start here."], lines)
    assert utils.read_chain("\n".join([*lines[:1], *lines[2:]]), p) is None
    assert utils.read_chain("\n".join([lines[0], lines[1].replace("= ", "= 9"), *lines[2:]]), p) is None


def test_exact_share_tells_a_guesser_from_a_careful_reader():
    """The influence map alone can't: both change every later line."""

    def writer(program):
        return lambda problems, chains: [program(p, lines) for p, lines in zip(problems, chains)]

    def guesses(problem, lines):
        return random.Random(problem.story + "\n".join(lines)).randint(1, 200)

    problems = utils.make_problems(48, 5, seed=9)
    for p in problems:
        p.lines = [f"x = {v}" for v in p.values[1:]] + [f"now {p.values[-1]}"]
    careful, guess = (S.influence_map(problems, writer(f), writer(f))[0] for f in (S.rereads_everything, guesses))
    assert np.nanmin(careful) == 1 and np.nanmin(guess) > 0.9
    assert np.nanmin(S.exact_share(problems, writer(S.rereads_everything), S.rereads_everything)) == 1
    assert np.nanmean(S.exact_share(problems, writer(guesses), S.rereads_everything)) < 0.05
