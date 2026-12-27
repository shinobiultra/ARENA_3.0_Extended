"""5.5 State tracking: the lesson tests pass on the solutions, accept other correct code and reject plausible mistakes."""

from __future__ import annotations

import cmath
import importlib
import math

import pytest
import torch as t

MODULE = "chapter5_modern_architectures.exercises.part5_state_tracking"
sol = importlib.import_module(MODULE + ".solutions")
lesson_tests = importlib.import_module(MODULE + ".tests")
t.set_num_threads(2)


@pytest.mark.parametrize("name", [n for n in dir(lesson_tests) if n.startswith("test_")])
def test_lesson_test_passes_on_solution(name):
    getattr(lesson_tests, name)()


def rejects(test, *wrong):
    with pytest.raises((AssertionError, ValueError, RuntimeError, IndexError, TypeError)):
        test(*wrong)


# --- Part 1


@pytest.mark.parametrize("machine", [
    lambda: ({0: 1, 1: -1}, {0: 0, 1: 1}),
    lambda: ({0: 1.0, 1: -1.0}, {0: 0.0, 1: -3.0}),
])
def test_other_parity_machines_pass(machine):
    lesson_tests.test_parity_machine(machine)


@pytest.mark.parametrize("machine", [
    lambda: ({0: 1.0, 1: 1.0}, {0: 0.0, 1: 1.0}),  # counts the 1s
    lambda: ({0: 1.0, 1: -1.0}, {0: 0.0, 1: 0.0}),  # stays at zero for ever
    lambda: ({0: 1.0, 1: -0.95}, {0: 0.0, 1: 1.0}),  # settles on a long run of 1s
    lambda: ({0: 0.99, 1: -1.0}, {0: 0.0, 1: 1.0}),  # forgets during a long run of 0s
    lambda: ({0: 1.0, 1: 0.0}, {0: 0.0, 1: 1.0}),  # "has there been a 1?"
    lambda: ({0: 0.0, 1: 0.0}, {0: 0.0, 1: 1.0}),  # the last bit
    lambda: ({0: 1.0, 1: -2.0}, {0: 0.0, 1: 1.0}),  # explodes
    lambda: ({0: -1.0, 1: 1.0}, {0: 0.0, 1: 1.0}),  # flips on the wrong token
])
def test_wrong_parity_machines_fail(machine):
    rejects(lesson_tests.test_parity_machine, machine)


def test_wrong_position_accuracy_fails():
    logits = lambda model, tokens: model(tokens).detach()
    for wrong in (
        lambda m, x, y: (logits(m, x).argmax(-1) == y).float().mean(1),
        lambda m, x, y: (logits(m, x).argmax(-1) == y).float().mean(),
        lambda m, x, y: (logits(m, x).argmin(-1) == y).float().mean(0),
        lambda m, x, y: (logits(m, x).argmax(-1) == y).float()[0],
        lambda m, x, y: logits(m, x).softmax(-1).gather(-1, y[..., None])[..., 0].mean(0),
        lambda m, x, y: (logits(m, x).argmax(-1) != y).float().mean(0),
    ):
        rejects(lesson_tests.test_position_accuracy, wrong)


# --- Part 2


def test_wrong_recurrences_fail():
    def variant(step, first=None, last_only=False):
        def run(a, b, start=None):
            h = t.zeros_like(a[:, 0]) if start is None else start
            h, out = first(h) if first else h, []
            for i in range(a.shape[1]):
                h = step(a, b, h, i)
                out.append(h)
            return h if last_only else t.stack(out, 1)
        return run

    good = lambda a, b, h, i: a[:, i] * h + b[:, i]
    for wrong in (
        variant(lambda a, b, h, i: a[:, i] * (h + b[:, i])),
        variant(lambda a, b, h, i: a[:, i] * h),
        variant(lambda a, b, h, i: a[:, 0] * h + b[:, i]),
        variant(lambda a, b, h, i: a[:, i].abs() * h + b[:, i]),
        variant(good, first=t.ones_like),
        variant(good, first=t.zeros_like),  # ignores `start`
        variant(good, last_only=True),
        lambda a, b, start=None: b.cumsum(1),
    ):
        rejects(lesson_tests.test_run_memory, wrong)

    def in_place(a, b, start=None):
        b[:, 0] += 0 if start is None else a[:, 0] * start
        for i in range(1, a.shape[1]):
            b[:, i] += a[:, i] * b[:, i - 1]
        return b

    rejects(lesson_tests.test_run_memory, in_place)


def test_wrong_agreements_fail():
    def make(center=lambda m: m.mean((0, 1)), fold=lambda s: t.maximum(s, 1 - s), use_skip=True, dims=(0, 1)):
        def agreement(memory, target, skip=16):
            memory, target = (memory[:, skip:], target[:, skip:]) if use_skip else (memory, target)
            return fold(((memory > center(memory)) == target[..., None].bool()).float().mean(dims))
        return agreement

    lesson_tests.test_agreement(make())
    for wrong in (
        make(center=lambda m: 0.0),
        make(fold=lambda s: s),
        make(fold=lambda s: 2 * (s - 0.5).abs()),
        make(use_skip=False),
        make(center=lambda m: m.mean(1, keepdim=True)),
        make(center=lambda m: m.mean()),
        lambda memory, target, skip=16: sol.agreement(memory, target, 16),
        lambda memory, target, skip=16: t.ones(memory.shape[-1]),
        lambda memory, target, skip=16: sol.agreement(memory[:1], target[:1], skip),
    ):
        rejects(lesson_tests.test_agreement, wrong)

    def averages_everything_first(memory, target, skip=16):
        middle = memory.mean((0, 1))  # the average includes the positions before `skip`
        share = ((memory > middle)[:, skip:] == target[:, skip:, None].bool()).float().mean((0, 1))
        return t.maximum(share, 1 - share)

    rejects(lesson_tests.test_agreement, averages_everything_first)


def test_wrong_delays_fail():
    def looks_ahead(memory, parity, delays, skip=16):
        n = parity.shape[1]
        return t.stack([sol.agreement(memory[:, skip : n - d], parity[:, skip + d :], 0) for d in delays])

    def ignores_delay(memory, parity, delays, skip=16):
        return sol.agreement(memory, parity, skip).expand(len(delays), -1)

    def range_of_delays(memory, parity, delays, skip=16):
        return sol.agreement_by_delay(memory, parity, range(len(delays)), skip)

    def ignores_skip(memory, parity, delays, skip=16):
        n = parity.shape[1]
        return t.stack([sol.agreement(memory[:, d:], parity[:, : n - d], 0) for d in delays])

    for wrong in (looks_ahead, ignores_delay, range_of_delays, ignores_skip, lambda *a, **k: sol.agreement_by_delay(*a, **k).T):
        rejects(lesson_tests.test_agreement_by_delay, wrong)

    def with_roll(memory, parity, delays, skip=16):  # rolls the parity: right, because positions before `skip` don't count
        return t.stack([sol.agreement(memory, parity.roll(d, dims=1), skip) for d in delays])

    lesson_tests.test_agreement_by_delay(with_roll)

    def around_zero(memory, parity, delays, skip=16):  # compares with zero instead of the number's average
        n = parity.shape[1]
        shares = t.stack([((memory[:, skip:] > 0) == parity[:, skip - d : n - d, None].bool()).float().mean((0, 1)) for d in delays])
        return t.maximum(shares, 1 - shares)

    rejects(lesson_tests.test_agreement_by_delay, around_zero)


def test_wrong_ways_to_keep_numbers_fail():
    def drops_them(model, tokens, states, memory, numbers, skip=16):
        kept = memory.clone()
        kept[..., numbers] = 0
        return (model.logits_from_memory(tokens, kept).argmax(-1) == states)[:, skip:].float().mean().item()

    def in_place(model, tokens, states, memory, numbers, skip=16):
        mask = t.ones(memory.shape[-1], dtype=t.bool)
        mask[numbers] = False
        memory[..., mask] = 0
        return (model.logits_from_memory(tokens, memory).argmax(-1) == states)[:, skip:].float().mean().item()

    def first_only(model, tokens, states, memory, numbers, skip=16):
        return sol.accuracy_with_only(model, tokens, states, memory, numbers[:1], skip)

    def last_only(model, tokens, states, memory, numbers, skip=16):
        return sol.accuracy_with_only(model, tokens, states, memory, numbers[-1:], skip)

    def ignores_skip(model, tokens, states, memory, numbers, skip=16):
        return sol.accuracy_with_only(model, tokens, states, memory, numbers, 0)

    def keeps_all(model, tokens, states, memory, numbers, skip=16):
        return sol.accuracy_with_only(model, tokens, states, memory, list(range(memory.shape[-1])), skip)

    for wrong in (drops_them, in_place, first_only, last_only, ignores_skip, keeps_all):
        rejects(lesson_tests.test_accuracy_with_only, wrong)


# --- Part 3


def _edited(model, tokens, position, numbers, factor=-1.0, *, scale_a=True, scale_b=True, only=False):
    a, b = model.memory_updates(tokens)
    for part, scaled in ((a, scale_a), (b, scale_b)):
        if scaled:
            part[:, position, numbers] *= factor
    memory = sol.run_memory(a, b)
    if only:
        kept = t.zeros_like(memory)
        kept[..., numbers] = memory[..., numbers]
        memory = kept
    return model.logits_from_memory(tokens, memory).argmax(-1)


def test_wrong_edits_fail():
    def stops_and_reads_on(model, tokens, position, numbers, factor=-1.0):  # right, written another way
        a, b = model.memory_updates(tokens)
        before = sol.run_memory(a[:, : position + 1], b[:, : position + 1])
        edited = before[:, position].clone()
        edited[:, numbers] = factor * edited[:, numbers]
        after = sol.run_memory(a[:, position + 1 :], b[:, position + 1 :], start=edited)
        memory = t.cat([before[:, :position], edited[:, None], after], dim=1)
        return model.logits_from_memory(tokens, memory).argmax(-1)

    def scales_the_memory_only_once(model, tokens, position, numbers, factor=-1.0):  # the edit doesn't travel along the string
        memory = sol.run_memory(*model.memory_updates(tokens))
        memory[:, position, numbers] *= factor
        return model.logits_from_memory(tokens, memory).argmax(-1)

    def scales_all_later_memory(model, tokens, position, numbers, factor=-1.0):  # forgets that later added terms aren't scaled
        memory = sol.run_memory(*model.memory_updates(tokens))
        memory[:, position:, numbers] *= factor
        return model.logits_from_memory(tokens, memory).argmax(-1)

    lesson_tests.test_answers_after_edit(stops_and_reads_on)
    for wrong in (
        lambda m, x, p, n, f=-1.0: _edited(m, x, p, n, f, scale_b=False),  # multiplies a, forgets b
        lambda m, x, p, n, f=-1.0: _edited(m, x, p, n, f, scale_a=False),
        lambda m, x, p, n, f=-1.0: _edited(m, x, p, n, f, only=True),  # throws the rest of the memory away
        lambda m, x, p, n, f=-1.0: _edited(m, x, p, slice(None), f),  # edits every number
        lambda m, x, p, n, f=-1.0: _edited(m, x, p, n[:1], f),
        lambda m, x, p, n, f=-1.0: _edited(m, x, p, n[-1:], f),
        lambda m, x, p, n, f=-1.0: _edited(m, x, p, n, -1.0),  # ignores the factor
        lambda m, x, p, n, f=1.0: _edited(m, x, p, n, f),  # wrong default
        lambda m, x, p, n, f=-1.0: _edited(m, x, min(p + 1, x.shape[1] - 1), n, f),  # one token late
        scales_the_memory_only_once,
        scales_all_later_memory,
    ):
        rejects(lesson_tests.test_answers_after_edit, wrong)


def test_wrong_flip_experiments_fail():
    def experiment(model, tokens, states, numbers, position, *, factor=-1.0, others=None, untouched=()):
        everything = range(model.memory_updates(tokens)[0].shape[-1])
        rest = [n for n in everything if n not in numbers] if others is None else others(everything, numbers)
        run = lambda group: sol.answers_after_edit(model, tokens, position, list(group), factor) == states
        return {"unchanged": run(untouched), "flipped": run(numbers), "all others flipped": run(rest)}

    lesson_tests.test_flip_experiment(experiment)
    for wrong in (
        lambda *args: experiment(*args, others=lambda everything, numbers: everything),  # the control flips the channel as well
        lambda *args: experiment(*args, others=lambda everything, numbers: []),  # a control that does nothing
        lambda *args: experiment(*args, factor=0.0),  # wipes instead of turning around
        lambda *args: experiment(*args, factor=1.0),
        lambda *args: experiment(*args, untouched=[2]),
        lambda *args: dict(reversed(experiment(*args).items())),
        lambda model, tokens, states, numbers, position: experiment(model, tokens, t.ones_like(states), numbers, position),  # answers, not correctness
        lambda model, tokens, states, numbers, position: experiment(model, tokens, states, numbers, position + 1),
        lambda *args: {name: right.float() for name, right in experiment(*args).items()},  # numbers instead of True and False
    ):
        rejects(lesson_tests.test_flip_experiment, wrong)

    def draws_the_expected_picture(model, tokens, states, numbers, position):  # runs no model at all
        right, wrong = t.ones_like(states, dtype=t.bool), t.ones_like(states, dtype=t.bool)
        wrong[:, position:] = False
        return {"unchanged": right, "flipped": wrong, "all others flipped": right}

    rejects(lesson_tests.test_flip_experiment, draws_the_expected_picture)


@pytest.mark.parametrize("mistake, hint", [
    (dict(scale_b=False), "only the multiplier"),
    (dict(scale_a=False), "only the added term"),
])
def test_the_message_names_the_mistake(mistake, hint):
    with pytest.raises(AssertionError, match=hint):
        lesson_tests.test_answers_after_edit(lambda m, x, p, n, f=-1.0: _edited(m, x, p, n, f, **mistake))


def test_wrong_changes_by_channel_fail():
    def changes(model, tokens, position, size=8, *, groups=None, start=1, against=None):
        total = model.memory_updates(tokens)[0].shape[-1]
        groups = groups or (lambda total, size: t.arange(total).view(-1, size).tolist())
        reference = model(tokens).argmax(-1) if against is None else against(tokens)
        return t.stack([(sol.answers_after_edit(model, tokens, position, group) != reference)[:, position + start :].float().mean() for group in groups(total, size)])

    lesson_tests.test_changes_by_channel(changes)
    for mistake in (
        dict(against=lambda tokens: tokens.cumsum(1) % 2),  # wrong answers instead of changed ones
        dict(start=0),  # counts the edited position as well
        dict(groups=lambda total, size: t.arange(total).view(size, -1).T.tolist()),  # every (total / size)-th number instead of neighbours
        dict(groups=lambda total, size: [[first] for first in range(0, total, size)]),  # only the first number of each channel
        dict(groups=lambda total, size: [[n for n in range(total) if n // size != c] for c in range(total // size)]),  # everything but the channel
    ):
        rejects(lesson_tests.test_changes_by_channel, lambda *args, **kwargs: changes(*args, **kwargs, **mistake))
    rejects(lesson_tests.test_changes_by_channel, lambda *args, **kwargs: 1 - changes(*args, **kwargs))  # the share that stays


def test_wrong_ending_detectors_fail():
    def detector(memory, tokens, parity, skip=16, *, width=3, fold_late=False, own_average=False, use_skip=True):
        ending = sum(2**d * tokens.roll(d, 1) for d in range(width))
        if use_skip:
            memory, ending, parity = memory[:, skip:], ending[:, skip:], parity[:, skip:]
        shares = []
        for e in range(2**width):
            group = memory[ending == e]
            middle = group.mean(0) if own_average else memory.mean((0, 1))
            shares.append(((group > middle) == parity[ending == e][:, None].bool()).float().mean(0))
        shares = t.stack(shares)
        return t.maximum(shares.mean(0), 1 - shares.mean(0)) if fold_late else t.maximum(shares, 1 - shares).mean(0)

    from functools import partial

    lesson_tests.test_agreement_within_endings(detector)
    for wrong in (partial(detector, width=1), partial(detector, width=2), partial(detector, width=4), partial(detector, fold_late=True),
                  partial(detector, use_skip=False), lambda m, x, p, skip=16: sol.agreement(m, p, skip)):
        rejects(lesson_tests.test_agreement_within_endings, wrong)


# --- Part 4 and the bonus


def test_wrong_window_rules_fail():
    index = sol.last_tokens

    def fit(tokens, states, width, num_states, *, least=False, rows=None, code=index):
        table = t.zeros(2 * 3**width, num_states)
        c, s = code(tokens[:rows], width).flatten(), states[:rows].flatten()
        for state in range(num_states):
            table[:, state] = t.bincount(c[s == state], minlength=len(table))
        return table.argmin(1) if least else table.argmax(1)

    from functools import partial

    lesson_tests.test_window_rule(fit, sol.window_rule_answers)
    lesson_tests.test_window_rule(lambda *a, **k: fit(*a, **k).int().long(), lambda table, x, w: t.stack([table[row] for row in index(x, w)]))
    for wrong in (partial(fit, least=True), partial(fit, rows=2), lambda x, y, w, num_states: t.zeros(2 * 3**w, dtype=t.long),
                  lambda x, y, w, num_states: t.zeros(2 * 3**w, dtype=t.long).index_put_((index(x, w).flatten(),), y.flatten())):
        rejects(lesson_tests.test_window_rule, wrong, sol.window_rule_answers)
    for wrong in (lambda table, x, w: table[index(x, w)[:, -1]], lambda table, x, w: table[index(x.flip(1), w)],
                  lambda table, x, w: table[index(x, w).roll(1, 1)]):
        rejects(lesson_tests.test_window_rule, sol.fit_window_rule, wrong)


def test_a_rule_that_ignores_the_position_fails():
    code = lambda tokens, width: sol.last_tokens(tokens, width) % 3**width

    def fit(tokens, states, width, num_states):
        counts = t.zeros(2 * 3**width, num_states, dtype=t.long)
        return counts.index_add_(0, code(tokens, width).flatten(), t.nn.functional.one_hot(states.flatten(), num_states)).argmax(1)

    rejects(lesson_tests.test_window_rule, fit, lambda table, tokens, width: table[code(tokens, width)])


def test_wrong_depth_rules_fail():
    def rule(tokens, width, *, use_position=True, extra=0, count_on=True, guess=(1, 2), latest_only=False, closing=True):  # one position at a time
        answers = t.zeros_like(tokens)
        for i, row in enumerate(tokens.tolist()):
            for position in range(len(row)):
                answers[i, position] = guess[position % 2]
                for end in range(position, max(position - width + 1 - extra, 0), -1):
                    if row[end] == row[end - 1] and (closing or row[end] == 1):
                        odd = (end + 1) % 2 if use_position else 0
                        depth = 2 + odd if row[end] else odd
                        answers[i, position] = depth + (sum(2 * x - 1 for x in row[end + 1 : position + 1]) if count_on else 0)
                        break
                    if latest_only:
                        break
        return answers

    lesson_tests.test_depth_from_last_tokens(rule)
    for mistake in (
        dict(use_position=False),
        dict(extra=1),  # looks at one token too many
        dict(extra=-1),
        dict(count_on=False),
        dict(guess=(2, 1)),
        dict(latest_only=True),  # only sees a pair that ends right here
        dict(closing=False),  # knows "((" but not "))"
    ):
        rejects(lesson_tests.test_depth_from_last_tokens, lambda tokens, width: rule(tokens, width, **mistake))
    rejects(lesson_tests.test_depth_from_last_tokens, lambda tokens, width: (2 * tokens - 1).cumsum(1))  # counts from the start


def test_wrong_memory_swaps_fail():
    def swap(model, tokens, position, *, shift=1, tokens_too=False, late=0, every=False):
        a, b = model.memory_updates(tokens)
        position = position + late
        if tokens_too:
            a[:, position + 1 :], b[:, position + 1 :] = a[:, position + 1 :].roll(1, 0), b[:, position + 1 :].roll(1, 0)
        before = sol.run_memory(a[:, : position + 1], b[:, : position + 1])
        if every:
            before = before.roll(shift, 0)
        else:
            before[:, position] = before[:, position].roll(shift, 0)
        after = sol.run_memory(a[:, position + 1 :], b[:, position + 1 :], start=before[:, position])
        return model.logits_from_memory(tokens, t.cat([before, after], 1)).argmax(-1)

    from functools import partial

    lesson_tests.test_strangers_memory(swap)
    for wrong in (partial(swap, shift=0), partial(swap, shift=-1), partial(swap, tokens_too=True), partial(swap, late=1),
                  partial(swap, late=-1), partial(swap, every=True)):
        rejects(lesson_tests.test_strangers_memory, wrong)

    def swaps_only_the_readout(model, tokens, position):  # the stranger's memory isn't carried on
        memory = sol.run_memory(*model.memory_updates(tokens))
        memory[:, position] = memory[:, position].roll(1, 0)
        return model.logits_from_memory(tokens, memory).argmax(-1)

    rejects(lesson_tests.test_strangers_memory, swaps_only_the_readout)

    def drops_later_added_terms(model, tokens, position):
        a, b = model.memory_updates(tokens)
        a[:, position], b[:, position] = 0, sol.run_memory(a, b)[:, position].roll(1, 0)
        b[:, position + 1 :] = 0
        return model.logits_from_memory(tokens, sol.run_memory(a, b)).argmax(-1)

    rejects(lesson_tests.test_strangers_memory, drops_later_added_terms)

    def reads_the_strangers_tokens(model, tokens, position):  # splices the inputs instead of the memory
        spliced = t.cat([tokens.roll(1, 0)[:, : position + 1], tokens[:, position + 1 :]], 1)
        after = model.logits_from_memory(spliced, sol.run_memory(*model.memory_updates(spliced))).argmax(-1)
        before = model.logits_from_memory(tokens, sol.run_memory(*model.memory_updates(tokens))).argmax(-1)
        return t.cat([before[:, :position], after[:, position:]], 1)

    rejects(lesson_tests.test_strangers_memory, reads_the_strangers_tokens)


def test_a_swap_at_the_last_token_works():
    tokens = t.randint(0, 2, (6, 9), generator=t.Generator().manual_seed(3))
    model = lesson_tests.PlantedModel(late=True)
    memory = sol.run_memory(*model.memory_updates(tokens))
    memory[:, -1] = memory[:, -1].roll(1, 0)
    assert sol.answers_with_strangers_memory(model, tokens, 8).equal(model.logits_from_memory(tokens, memory).argmax(-1))


def test_rotation_machines():
    lesson_tests.test_rotation_machine(lambda m: ({0: 1.0, 1: complex(math.cos(2 * math.pi / m), math.sin(2 * math.pi / m))}, 2.0))
    lesson_tests.test_rotation_machine(lambda m: ({0: 1.0, 1: cmath.exp(-2j * math.pi / m)}, 1j))
    for wrong in (
        lambda m: ({0: 1.0, 1: -1.0}, 1.0),
        lambda m: ({0: 1.0, 1: cmath.exp(2j * math.pi / 3)}, 1.0),  # always counts in threes
        lambda m: ({0: 1.0, 1: cmath.exp(1j * math.pi / m)}, 1.0),
        lambda m: ({0: 1.0, 1: 0.999 * cmath.exp(2j * math.pi / m)}, 1.0),  # leaks
        lambda m: ({0: 1.0, 1: cmath.exp(2j * math.pi / m)}, 0.0),
    ):
        rejects(lesson_tests.test_rotation_machine, wrong)


# --- What the lesson rests on


def test_the_generators_label_every_position():
    tokens, parity = sol.parity_strings(6, 40, seed=3)
    for row, labels in zip(tokens.tolist(), parity.tolist()):
        assert labels == [sum(row[: i + 1]) % 2 for i in range(40)]
    tokens, depths = sol.bracket_strings(50, 60, seed=3)
    for row, labels in zip(tokens.tolist(), depths.tolist()):
        depth = 0
        for token, label in zip(row, labels):
            assert not (depth == 0 and token == 0) and not (depth == 3 and token == 1)
            depth += 1 if token else -1
            assert depth == label


def test_the_bracket_rule_reaches_92_percent_and_the_parity_rule_guesses():
    """The exact accuracy of the best rule on four tokens and even or odd position is 0.9207 at length 96."""
    for make, states, low, high in ((sol.bracket_strings, 4, 0.90, 0.94), (sol.parity_strings, 2, 0.47, 0.53)):
        table = sol.fit_window_rule(*make(4000, 16, seed=1), 4, states)
        tokens, labels = make(2000, 96, seed=5)
        score = (sol.window_rule_answers(table, tokens, 4) == labels)[:, 32:].float().mean().item()
        assert low < score < high


def test_a_stack_trains_every_model_as_if_it_were_alone(monkeypatch):
    """Also: every step draws fresh strings, with seeds that no test string uses."""
    monkeypatch.setattr(sol, "device", t.device("cpu"))
    seen = []

    def strings(n, length, seed):
        seen.append(seed)
        return sol.parity_strings(n, length, seed)

    seeds, tokens = (0, 3, 5), sol.parity_strings(8, 40, seed=1)[0]
    stack = sol.train_trackers([sol.make_tracker("signed Mamba", 2, seed) for seed in seeds], strings, seeds, steps=12)
    assert len(set(seen)) == 36 and min(seen) >= 1_000_000
    for seed, model in zip(seeds, stack):
        alone = sol.make_tracker("signed Mamba", 2, seed).double()
        optimizer = t.optim.AdamW(alone.parameters(), lr=3e-3, weight_decay=1e-3)
        for step in range(12):  # the plain loop, one model
            x, y = sol.parity_strings(64, 16, 1_000_000 * (seed + 1) + step)
            optimizer.zero_grad()
            t.nn.functional.cross_entropy(alone(x).flatten(0, 1), y.flatten()).backward()
            optimizer.step()
        assert t.allclose(model(tokens), alone.float()(tokens), atol=1e-5) and not model.training


def test_the_fast_convolution_is_the_convolution():
    block = sol.make_tracker("Mamba", 2, seed=0).backbone.layers[0]
    x = t.randn(3, 17, 64, generator=t.Generator().manual_seed(0))
    slow = block.conv1d(t.nn.functional.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
    assert t.allclose(block._causal_conv(x), slow, atol=1e-6)


@pytest.mark.parametrize("kind", ["signed Mamba", "Transformer"])
def test_every_seed_gets_its_own_model_and_is_trained_once(kind, tmp_path, monkeypatch):
    calls, train = [], sol.train_trackers

    def short_training(models, make_strings, seeds):
        calls.extend(seeds)
        return train(models, make_strings, seeds, steps=2)

    monkeypatch.setattr(sol, "device", t.device("cpu"))
    monkeypatch.setattr(sol, "root_dir", tmp_path)
    monkeypatch.setattr(sol, "train_trackers", short_training)
    threads, tokens = t.get_num_threads(), sol.parity_strings(4, 20, seed=1)[0]
    alone = {seed: train([sol.make_tracker(kind, 2, seed)], sol.parity_strings, [seed], steps=2)[0](tokens) for seed in (0, 1, 2, 5)}
    for seeds in ([0, 2], [2, 0], [2], [5, 2, 1]):  # another order, fewer seeds, more seeds
        models = sol.trained_trackers("parity", kind, sol.parity_strings, 2, seeds)
        assert list(models) == seeds
        for seed, model in models.items():
            assert t.allclose(model(tokens), alone[seed], atol=1e-5), f"the model of seed {seed} belongs to another seed"
            assert not model.training and next(model.parameters()).dtype == t.float32
    assert sorted(calls) == [0, 1, 2, 5] and t.get_num_threads() == threads  # nothing is trained twice


def test_training_forgives_rounding_errors(monkeypatch):
    """In double precision, a rounding error in every weight doesn't grow into another model."""
    monkeypatch.setattr(sol, "device", t.device("cpu"))
    models = [sol.make_tracker("signed Mamba", 2, seed=5).double() for _ in range(2)]
    with t.no_grad():
        for weight in models[1].parameters():
            weight.mul_(1 + 1e-15 * t.randn(weight.shape, generator=t.Generator().manual_seed(1), dtype=weight.dtype))
    first, second = sol.train_trackers(models, sol.parity_strings, [5, 5], steps=60)
    tokens, _ = sol.parity_strings(8, 40, seed=1)
    assert t.allclose(first(tokens), second(tokens), atol=1e-5)


def test_the_quiz_key_held_in_the_executed_notebook():
    """On a learner's computer another result is only explained, so this is where a key that no longer fits our own models fails."""
    from pathlib import Path

    import nbformat

    folder = Path(sol.__file__).parent
    (path,) = folder.glob("5.5_*_solutions.ipynb")
    printed = "".join(o.get("text", "") for cell in nbformat.read(path, 4).cells if cell.cell_type == "code" for o in cell.outputs)
    assert "The written key matches all five." in printed
