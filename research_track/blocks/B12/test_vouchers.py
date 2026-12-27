"""The voucher is part of the task. Two orders need not carry the same discount."""

from collections import defaultdict
from statistics import mean

import pytest

pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import bills, core, w59


def test_match_the_actual_discount_and_give_each_bill_one_vote():
    answers = bills.moved(w59.VOUCHER)
    groups = defaultdict(list)
    for i, items in enumerate(answers.asked):
        discount = bills.voucher(items)
        assert sum(price for _, price in items) - discount == answers.right[i].item()
        groups[answers.bill[i].item()].append(
            (discount, answers.wrong[i].item(), -sum(answers.logs[i]))
        )
    saved = core.saved("W59")
    counts = saved["voucher comparison"]
    assert counts["bills"] == len(groups) == 600
    assert (
        counts["discount varies"]
        == sum(len({x[0] for x in group}) > 1 for group in groups.values())
        == 553
    )

    for matched, key, sample, pairs in (
        (False, "items only", "bills with pairs", "pairs"),
        (True, "same bill, with a voucher", "matched bills", "matched pairs"),
    ):
        scores = []
        n = 0
        for group in groups.values():
            wins = [
                (bad > good) + 0.5 * (bad == good)
                for amount, wrong, bad in group
                for other, mistake, good in group
                if wrong and not mistake and (not matched or amount == other)
            ]
            if wins:
                scores.append(mean(wins))
                n += len(wins)
        assert counts[sample] == len(scores) == (71 if matched else 109)
        assert counts[pairs] == n == (134 if matched else 561)
        assert saved[key][0] == pytest.approx(mean(scores), abs=1e-6)

    for name, result in core.readable(w59.voucher_pairs(answers)).items():
        assert saved[name] == result


def test_student_checks_catch_early_rounding():
    def rounded_rates(*args):
        return tuple(round(float(value), 2) for value in w59.rates(*args))

    def rounded_counts(recall, false_alarms, wrong):
        true = round(100 * wrong * recall)
        false = round(100 * (1 - wrong) * false_alarms)
        return true / (true + false)

    with pytest.raises(AssertionError, match="fractions"):
        w59.check(rounded_rates)
    with pytest.raises(AssertionError, match="fractional counts"):
        w59.check_forecast(rounded_counts)
