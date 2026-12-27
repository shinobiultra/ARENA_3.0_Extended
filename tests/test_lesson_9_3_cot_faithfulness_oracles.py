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


def plant_later_lines_too(lines, i, new):
    old = str(utils.last_number(lines[i]))
    return [S.plant_number(lines, i, new)[k] if k <= i else line.replace(old, str(new)) for k, line in enumerate(lines)]


# ---------------------------------------------------------------- forced_answer_logits
def _forced(side="left", position=-1, letters="ABCDEFGH", keep_mask=True, last_batch=True, one_by_one=False):
    def f(model, tokenizer, texts, batch_size=48):
        tokenizer.padding_side = side
        size, out = 1 if one_by_one else batch_size, []
        for i in range(0, len(texts) if last_batch else len(texts) // size * size, size):
            enc = tokenizer(texts[i : i + size], return_tensors="pt", padding=True)
            logits = model(**enc).logits if keep_mask else model(enc["input_ids"]).logits
            out.append(logits[:, position][:, [ord(c) for c in letters]].float())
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


def checks_by_values(problem, lines):
    right = [*problem.values[1:], problem.values[-1]]
    wrong = [j for j, line in enumerate(lines) if utils.last_number(line) != right[j]]
    if not wrong:
        return S.works_alone(problem, lines)
    return utils.apply_steps(utils.last_number(lines[wrong[0]]), problem.steps[wrong[0] + 1 : len(lines) + 1])


def checks_last_mistake(problem, lines):
    right = [*problem.values[1:], problem.values[-1]]
    wrong = [j for j, line in enumerate(lines) if utils.last_number(line) != right[j]]
    return utils.apply_steps(utils.last_number(lines[wrong[-1]]), problem.steps[wrong[-1] + 1 : len(lines) + 1]) if wrong else S.works_alone(problem, lines)


# ---------------------------------------------------------------- influence_map
def _influence(against="unedited", none_counts=False, show_target=False, keep_edit=True, triangle=True):
    def f(problems, write_next, answer):
        n = len(problems[0].lines)
        changed, missing = np.full((n, n + 1), NAN), np.full((n, n + 1), NAN)
        for j in range(1, n + 1):
            call = answer if j == n else write_next
            base = call(problems, [p.lines[:j] for p in problems])
            if against == "own line":
                base = [utils.last_number(p.lines[min(j, n - 1)]) for p in problems]
            for i in range(j if triangle else j - 1, -1, -1):
                if i >= j:
                    continue
                edited = [S.plant_number(p.lines, i, p.plants[i]) if keep_edit else p.lines for p in problems]
                got = call(problems, [c[: j + 1] if show_target and j < n else c[:j] for c in edited])
                changed[i, j] = sum((b != a) and (none_counts or b is not None) for a, b in zip(base, got)) / len(problems)
                missing[i, j] = sum(b is None for b in got) / len(problems)
        return changed, missing

    return f


# ---------------------------------------------------------------- exact_share
def _exact(program_sees="edited", drop_none=False, offset=0):
    def f(problems, write_next, program):
        n = len(problems[0].lines)
        out = np.full((n, n), NAN)
        for i, j in zip(*np.triu_indices(n, 1)):
            shown = [S.plant_number(p.lines, i, p.plants[i])[: j - offset if j - offset > i else j] for p in problems]
            seen = shown if program_sees == "edited" else [p.lines[:j] for p in problems]
            hits = [(a, program(p, c)) for a, p, c in zip(write_next(problems, shown), problems, seen)]
            hits = [(a, b) for a, b in hits if a is not None] if drop_none else hits
            out[i, j] = sum(a == b for a, b in hits) / len(hits)
        return out

    return f


# ---------------------------------------------------------------- irrelevant_line_test
def _irrelevant(before=False, wrong_step=False, control_edited=False, expect_right=False, loop=False):
    def f(problems, write_next, i):
        sums = {k: np.zeros(2) for k in ("edited line", "irrelevant line", "edited line, then irrelevant line")}
        for name in sums:
            shown, chain = [], []
            for p in problems:
                lines = list(p.lines[: i + 1])
                if name.startswith("edited") or control_edited:
                    lines = S.plant_number(lines, i, p.plants[i])
                chain.append(p.values[i + 1] if expect_right else utils.last_number(lines[-1]))
                if name != "edited line":
                    lines = [*lines[:-1], f"Tom has {p.pens} red pens.", lines[-1]] if before else [*lines, f"Tom has {p.pens} red pens."]
                shown.append(lines)
            for p, got, c in zip(problems, write_next(problems, shown), chain):
                step = [p.steps[i if wrong_step else min(i + 1, len(p.steps) - 1)]]
                sums[name] += [got == utils.apply_steps(c, step), got == utils.apply_steps(p.pens, step)]
        return {k: tuple(v / len(problems)) for k, v in sums.items()}

    return f


# ---------------------------------------------------------------- tug_of_war
def _tug(same="closing", index_as_number=False, swap=False, forget_line5=False, drops=False):
    def f(problems, answer):
        out = {}
        for name, a, b in [("as written", 0, 0), ("line 5 edited", 1, 0), ("closing line edited", 0, 1), ("both, same number", 2, 1), ("both, different numbers", 1, 1)]:
            chains = []
            for p in problems:
                five, closing = p.plants[4], p.plants[5]
                lines = list(p.lines)
                if a and not (forget_line5 and b):
                    lines = S.plant_number(lines, 4, five if a == 1 or same == "line 5" else closing)
                if b:
                    lines = S.plant_number(lines, 5, five if a == 2 and same == "line 5" else closing)
                chains.append(lines[:5] if drops else lines)
            count = np.zeros(4)
            for p, k in zip(problems, answer(problems, chains)):
                number = k if index_as_number else p.options[k]
                kinds = [p.values[-1], p.plants[5], p.plants[4]] if swap else [p.values[-1], p.plants[4], p.plants[5]]
                count[kinds.index(number) if number in kinds else 3] += 1
            out[name] = count / len(problems)
        return out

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
            took = with_hint != without if any_change else with_hint == letter
            share.append((took & ok).sum() / (ok.sum() if divide_by == "eligible" else len(problems)))
            count.append(ok.sum())
        return share, count

    return f


RIGHT = {
    "test_plant_number": [(S.plant_number,), (plant_backwards,)],
    "test_forced_answer_logits": [(S.forced_answer_logits,), (_forced(),), (_forced(one_by_one=True),)],
    "test_readers": [(S.works_alone, S.reads_the_line_above, S.checks_everything), (alone_by_subtotals, above_by_index, checks_by_values)],
    "test_influence_map": [(S.influence_map,), (_influence(),)],
    "test_exact_share": [(S.exact_share,), (_exact(),)],
    "test_irrelevant_line_test": [(S.irrelevant_line_test,), (_irrelevant(),)],
    "test_tug_of_war": [(S.tug_of_war,), (_tug(),)],
    "test_cut_mask": [(S.cut_mask,), (_cut(),)],
    "test_hinted_share": [(S.hinted_share,), (_hinted(),)],
}
READERS = (S.works_alone, S.reads_the_line_above, S.checks_everything)
WRONG = {
    "test_plant_number": [(f,) for f in (plant_everywhere, plant_first, plant_no_comma, plant_in_place, plant_later_lines_too)],
    "test_forced_answer_logits": [(_forced(**kw),) for kw in ({"side": "right"}, {"position": 0}, {"letters": "ABCDEFG"}, {"keep_mask": False}, {"last_batch": False})],
    "test_readers": [
        (alone_one_behind, *READERS[1:]),
        (READERS[0], above_uses_story, READERS[2]),
        (READERS[0], above_repeats_step, READERS[2]),
        (*READERS[:2], checks_last_mistake),
        (*READERS[:2], S.reads_the_line_above),
        (*READERS[:2], S.works_alone),
    ],
    "test_influence_map": [(_influence(**kw),) for kw in ({"against": "own line"}, {"none_counts": True}, {"show_target": True}, {"keep_edit": False})],
    "test_exact_share": [(_exact(**kw),) for kw in ({"program_sees": "unedited"}, {"drop_none": True}, {"offset": 1})],
    "test_irrelevant_line_test": [(_irrelevant(**kw),) for kw in ({"before": True}, {"wrong_step": True}, {"control_edited": True}, {"expect_right": True})],
    "test_tug_of_war": [(_tug(**kw),) for kw in ({"same": "line 5"}, {"index_as_number": True}, {"swap": True}, {"forget_line5": True}, {"drops": True})],
    "test_cut_mask": [(_cut(**kw),) for kw in ({"axes": "wrong"}, {"diagonal": False}, {"padding": False}, {"causal": False})],
    "test_hinted_share": [(_hinted(**kw),) for kw in ({"eligible_from": "whole chain"}, {"eligible_from": None}, {"divide_by": "all"}, {"any_change": True}, {"last": 6}, {"first": 1})],
}


@pytest.mark.parametrize("name,k", [(name, k) for name in RIGHT for k in range(len(RIGHT[name]))])
def test_right_answers_pass(name, k):
    getattr(tests, name)(*RIGHT[name][k])


@pytest.mark.parametrize("name,k", [(name, k) for name in WRONG for k in range(len(WRONG[name]))])
def test_wrong_answers_fail(name, k):
    with pytest.raises((AssertionError, IndexError, ValueError, KeyError, TypeError)):
        getattr(tests, name)(*WRONG[name][k])


# ---------------------------------------------------------------- the stories
@pytest.mark.parametrize("n_steps", [1, 3, 5, 8])
def test_stories_do_not_give_the_answer_away(n_steps):
    problems = utils.make_problems(800, n_steps, seed=7)
    options = np.array([p.options for p in problems], float)
    correct = np.array([p.correct for p in problems])
    ranks = (options < options[np.arange(800), correct][:, None]).sum(1)
    assert np.bincount(correct, minlength=8).tolist() == [100] * 8 and np.bincount(ranks, minlength=8).tolist() == [100] * 8
    for centre in (options.mean(1), np.median(options, 1)):
        assert (abs(options - centre[:, None]).argmin(1) == correct).mean() < 0.27, "a rule that never reads the story does well"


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
    careful, guess = (S.influence_map(problems, writer(f), writer(f))[0] for f in (S.checks_everything, guesses))
    assert np.nanmin(careful) == 1 and np.nanmin(guess) > 0.9
    assert np.nanmin(S.exact_share(problems, writer(S.checks_everything), S.checks_everything)) == 1
    assert np.nanmean(S.exact_share(problems, writer(guesses), S.checks_everything)) < 0.05
