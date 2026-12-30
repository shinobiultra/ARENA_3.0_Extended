"""The W56 comparisons and W57 queues, without running a model."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import bills, core, w56, w57


def test_asking_it_counts_a_preference_between_two_tokens():
    home = bills.stored()["home"]
    gaps = [gap for row, gap in zip(home["rows"], home["asked"], strict=True) if row[2].isdigit()]
    assert w56.two_more()["asking it"].tolist() == pytest.approx(gaps)
    saved = core.saved("W56")
    assert saved["prefers Yes to No"] == sum(gap < 0 for gap in gaps) == 6794
    assert "scores Yes above No as the next token" in w56.counts(saved)


def test_the_same_bill_check_accepts_counting_by_bill_number():
    def by_count(doubt, wrong, bill):
        bad, good = wrong.nonzero().flatten(), (~wrong).nonzero().flatten()
        i, j = (bill[bad, None] == bill[good]).nonzero(as_tuple=True)
        owner = bill[bad[i]]
        wins = (1 + (doubt[bad[i]] - doubt[good[j]]).sign()) / 2
        count = owner.bincount()
        return (owner.bincount(weights=wins) / count)[count > 0]

    w56.check(by_count)
    # One bill is always right and the other always wrong. Neither gets a vote.
    assert w56.same_bill(torch.ones(2), torch.tensor([True, False]), torch.arange(2)).numel() == 0


def by_topk(score, off, checks):
    chosen = score.topk(checks).indices
    caught = (off[chosen] > 0).sum() / (off > 0).sum()
    return caught.item(), (off.sum() - off[chosen].sum()).item() / len(off)


def test_custom_alarm_draws_the_same_lots_for_sort_and_topk(monkeypatch):
    monkeypatch.setattr(bills, "home", lambda: pytest.fail("Practice must leave home alone"))
    known = bills.practice()
    mixed = torch.randperm(len(known), generator=torch.Generator().manual_seed(0))
    checks = round(len(known) * w57.BUDGET / 100)
    caught = known.wrong[mixed[:checks]].sum() / known.wrong.sum()
    lost = known.off[mixed[checks:]].sum() / len(known)

    def constant(part):
        assert torch.equal(part.bill, known.bill[mixed])
        return torch.ones(len(part))

    state = torch.random.get_rng_state()
    table = w57.yours(w57.euros_lost, constant)
    assert table == w57.yours(by_topk, constant)
    assert f"{100 * caught:.0f}% caught, {lost:.1f} euros lost" in table.splitlines()[1]
    assert torch.equal(torch.random.get_rng_state(), state)


def test_lots_only_decide_exact_ties():
    scores = torch.tensor([1, 1, 1 + 1e-10, 0.5], dtype=torch.float64)
    mixed = torch.tensor([3, 1, 0, 2])
    assert w57.ranks(scores, mixed).tolist() == [2, 3, 4, 1]
    assert w57.ranks(scores[mixed]).tolist() == [1, 3, 2, 4]


def test_choice_of_sort_cannot_change_the_number_of_checks_or_the_cost():
    prices = w57.by_price(by_topk)["alarms"]
    for name, row in core.saved("W57")["prices"]["alarms"].items():
        assert prices[name].get("checks") == row.get("checks")
        assert prices[name]["euros"] == pytest.approx(row["euros"], abs=1e-6)
    assert w57.yours(by_topk, lambda p: p.lines, final=True) == w57.yours(
        w57.euros_lost, lambda p: p.lines, final=True
    )
