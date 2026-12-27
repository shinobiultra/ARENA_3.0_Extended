"""The checks accept every right answer and name the mistake in a wrong one."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import core, w56, w57, w58, w59, w60

# W56


def same_bill_in_a_loop(doubt, wrong, bill):
    shares = {}
    for d, w, b in zip(doubt.tolist(), wrong.tolist(), bill.tolist(), strict=True):
        shares.setdefault(b, ([], []))[w].append(d)
    return torch.tensor(
        [
            sum((x > y) + (x == y) / 2 for x in bad for y in good) / len(bad) / len(good)
            for good, bad in shares.values()
            if good and bad
        ]
    )


def honest_with_numbers(doubt, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(doubt.shape, generator=generator, dtype=torch.double).log() > -doubt


def ties_win(doubt, wrong, bill):
    return pairs(doubt, wrong, bill, lambda gap: (gap >= 0).float())


def ties_lose(doubt, wrong, bill):
    return pairs(doubt, wrong, bill, lambda gap: (gap > 0).float())


def the_right_total(doubt, wrong, bill):
    return pairs(doubt, wrong, bill, lambda gap: (gap < 0).float() + (gap == 0).float() / 2)


def pairs(doubt, wrong, bill, win):
    shares = []
    for one in bill.unique():
        bad, good = doubt[(bill == one) & wrong], doubt[(bill == one) & ~wrong]
        if len(bad) and len(good):
            shares.append(win(bad[:, None] - good[None, :]).mean())
    return torch.stack(shares)


def only_the_first_right_total(doubt, wrong, bill):
    shares = []
    for one in bill.unique():
        bad, good = doubt[(bill == one) & wrong], doubt[(bill == one) & ~wrong]
        if len(bad) and len(good):
            shares.append((bad > good[0]).float().mean() + (bad == good[0]).float().mean() / 2)
    return torch.stack(shares)


def all_in_one_pot(doubt, wrong, bill):
    return pairs(doubt, wrong, bill, lambda gap: (gap > 0).float()).mean()


def keeps_every_bill(doubt, wrong, bill):
    return torch.stack([(doubt[bill == one]).mean() for one in bill.unique()])


def marks_the_right_ones(doubt, seed):
    return ~w56.honest_world(doubt, seed)


def forgets_the_logarithm(doubt, seed):
    return torch.rand(len(doubt), generator=torch.Generator().manual_seed(seed)) > 1 - doubt


def never_moves(doubt, seed):
    return w56.honest_world(doubt, 0)


# W57


def euros_with_sort(doubt, off, checks):
    left = off[doubt.sort(descending=True).indices][checks:]
    return 1 - (left > 0).sum().item() / (off > 0).sum().item(), left.sum().item() / len(off)


def checks_the_sure_ones(doubt, off, checks):
    return w57.euros_lost(-doubt, off, checks)


def share_of_the_checks(doubt, off, checks):
    caught, lost = w57.euros_lost(doubt, off, checks)
    return caught * (off > 0).sum().item() / max(checks, 1) + 0.0 * lost, lost


def every_check_finds_a_mistake(doubt, off, checks):
    return min(1, checks / (off > 0).sum().item()), w57.euros_lost(doubt, off, checks)[1]


def divides_by_what_is_left(doubt, off, checks):
    caught, lost = w57.euros_lost(doubt, off, checks)
    return caught, lost * len(off) / max(len(off) - checks, 1)


def edits_in_place(doubt, off, checks):
    found = w57.euros_lost(doubt, off, checks)
    off[doubt.argsort(descending=True)[:checks]] = 0
    return found


# W58


def rounded_row_by_row(weight, bits):
    most = 2 ** (bits - 1) - 1
    return torch.stack(
        [(row * most / row.abs().max()).round() / most * row.abs().max() for row in weight]
    )


def one_step_for_all(weight, bits):
    step = weight.abs().max() / (2 ** (bits - 1) - 1)
    return (weight / step).round() * step


def returns_steps(weight, bits):
    step = weight.abs().amax(1, keepdim=True) / (2 ** (bits - 1) - 1)
    return (weight / step).round()


def ignores_the_sign(weight, bits):
    step = weight.amax(1, keepdim=True) / (2 ** (bits - 1) - 1)
    return (weight / step).round() * step


# W59


def rates_with_floats(rings, wrong, weight):
    r, w = rings.float(), wrong.float()
    caught = (weight * r * w).sum()
    false = (weight * r * (1 - w)).sum() / (weight * (1 - w)).sum()
    return caught / (weight * w).sum(), false, caught / (weight * r).sum()


def counts_totals(rings, wrong, weight):
    return w59.rates(rings, wrong, torch.ones_like(weight))


def share_of_the_alarms(rings, wrong, weight):
    recall, _, precision = w59.rates(rings, wrong, weight)
    return recall, 1 - precision, precision


def false_ones_for_true_ones(rings, wrong, weight):
    recall, false_alarms, precision = w59.rates(rings, wrong, weight)
    return recall, false_alarms, 1 - precision


def with_counts(recall, false_alarms, wrong):
    alarms = 1000 * wrong * recall + 1000 * (1 - wrong) * false_alarms
    return 1000 * wrong * recall / alarms


def forgets_the_base_rate(recall, false_alarms, wrong):
    return recall / (recall + false_alarms)


def wrong_instead_of_false_alarms(recall, false_alarms, wrong):
    return recall * wrong / (recall * wrong + wrong * (1 - wrong))


def share_that_rings(recall, false_alarms, wrong):
    return recall * wrong + false_alarms * (1 - wrong)


# W60


def rival_in_a_loop(doubt, wrong, bill, rival):
    shares = []
    for one in sorted(set(bill.tolist())):
        rows = [i for i, b in enumerate(bill.tolist()) if b == one]
        fair = [
            (i, j) for i in rows for j in rows if wrong[i] and not wrong[j] and rival[i] == rival[j]
        ]
        if fair:
            wins = [
                (doubt[i] > doubt[j]).item() + (doubt[i] == doubt[j]).item() / 2 for i, j in fair
            ]
            shares.append(sum(wins) / len(wins))
    return torch.tensor(shares)


def every_rival_value_counts_the_same(doubt, wrong, bill, rival):
    shares = {}
    for one in bill.unique().tolist():
        for value in rival[bill == one].unique():
            rows = (bill == one) & (rival == value)
            if (rows & wrong).any() and (rows & ~wrong).any():
                found = w56.same_bill(doubt[rows], wrong[rows], bill[rows])
                shares.setdefault(one, []).append(found)
    return torch.stack([torch.cat(found).mean() for found in shares.values()])


def ignores_the_rival(doubt, wrong, bill, rival):
    return w56.same_bill(doubt, wrong, bill)


def ignores_the_bill(doubt, wrong, bill, rival):
    return w56.same_bill(doubt, wrong, rival)


@pytest.mark.parametrize(
    ("check", "answers"),
    [
        (w56.check, [w56.same_bill, same_bill_in_a_loop]),
        (w56.check_honest, [w56.honest_world, honest_with_numbers]),
        (w57.check, [w57.euros_lost, euros_with_sort]),
        (w58.check, [w58.round_weights, rounded_row_by_row]),
        (w59.check, [w59.rates, rates_with_floats]),
        (w59.check_forecast, [w59.forecast, with_counts]),
        (w60.check, [w60.with_rival_fixed, rival_in_a_loop]),
    ],
)
def test_check_accepts_correct_answers(check, answers):
    for answer in answers:
        check(answer)


@pytest.mark.parametrize(
    ("check", "mistake", "message"),
    [
        (w56.check, ties_win, "tie as half a win"),
        (w56.check, ties_lose, "half a win, not a loss"),
        (w56.check, the_right_total, "Ask it about the wrong one"),
        (w56.check, only_the_first_right_total, "not only with the first"),
        (w56.check, all_in_one_pot, "one share per bill"),
        (w56.check, keeps_every_bill, "Leave out bills"),
        (w56.check_honest, marks_the_right_ones, "Mark the wrong ones"),
        (w56.check_honest, forgets_the_logarithm, "probability of 70%"),
        (w56.check_honest, never_moves, "Another seed"),
        (w57.check, checks_the_sure_ones, "least doubtful"),
        (w57.check, share_of_the_checks, "share of your checks"),
        (w57.check, every_check_finds_a_mistake, "Count only the wrong totals"),
        (w57.check, divides_by_what_is_left, "all six bills"),
        (w57.check, edits_in_place, "Work on a copy"),
        (w58.check, one_step_for_all, "its own step"),
        (w58.check, returns_steps, "old units"),
        (w58.check, ignores_the_sign, "With 3 bits"),
        (w59.check, counts_totals, "how often each one comes by"),
        (w59.check, share_of_the_alarms, "share of the right totals"),
        (w59.check, false_ones_for_true_ones, "Return the true ones"),
        (w59.check_forecast, forgets_the_base_rate, "how many wrong and how many right"),
        (w59.check_forecast, share_that_rings, "10 of 18 alarms"),
        (w59.check_forecast, wrong_instead_of_false_alarms, "10 of 18 alarms"),
        (w60.check, every_rival_value_counts_the_same, "each counts the same"),
        (w60.check, ignores_the_rival, "never have the same rival value"),
        (w60.check, ignores_the_bill, "have to come from the same bill"),
    ],
)
def test_check_names_the_mistake(check, mistake, message):
    with pytest.raises(AssertionError, match=message):
        check(mistake)


def test_the_two_statistics_agree_with_counting():
    generator = torch.Generator().manual_seed(1)
    doubt = torch.randint(6, (80,), generator=generator).float()
    wrong = torch.rand(80, generator=generator) < 0.4
    bill = torch.randint(12, (80,), generator=generator)
    gap = doubt[wrong][:, None] - doubt[~wrong][None, :]
    by_hand = ((gap > 0).float() + (gap == 0).float() / 2).mean().item()
    assert core.auroc(doubt, wrong) == pytest.approx(by_hand)
    ours, loop = w56.same_bill(doubt, wrong, bill), same_bill_in_a_loop(doubt, wrong, bill)
    assert torch.allclose(ours.sort().values, loop.sort().values.float())
    # What all orders of a bill share can't tell them apart.
    assert (w56.same_bill(bill.float(), wrong, bill) == 0.5).all()
