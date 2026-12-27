"""The checks accept every right answer and name the mistake in a wrong one."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import bills, core, inside, w56, w57, w58, w59, w60

# W56


def doubts_by_cross_entropy(logits, tokens):
    return torch.nn.functional.cross_entropy(logits, tokens, reduction="none")


def doubts_by_softmax(logits, tokens):
    return -torch.log(torch.softmax(logits, -1)[torch.arange(len(tokens)), tokens])


def raw_scores(logits, tokens):
    return -logits[torch.arange(len(tokens)), tokens]


def forgets_the_minus(logits, tokens):
    return -w56.digit_doubts(logits, tokens)


def forgets_the_log(logits, tokens):
    return torch.softmax(logits, -1)[torch.arange(len(tokens)), tokens]


def the_likeliest_token(logits, tokens):
    return -logits.log_softmax(-1).max(-1).values


def softmax_down_the_columns(logits, tokens):
    return -logits.log_softmax(0)[torch.arange(len(tokens)), tokens]


def every_token_with_every_row(logits, tokens):
    return -logits.log_softmax(-1)[:, tokens]


def one_doubt_for_all(logits, tokens):
    return w56.digit_doubts(logits, tokens).sum()


def in_bits(logits, tokens):
    return w56.digit_doubts(logits, tokens) / 0.6931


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


def one_number_per_pair(doubt, wrong, bill):
    gaps = [
        (doubt[(bill == one) & wrong][:, None] - doubt[(bill == one) & ~wrong][None, :]).flatten()
        for one in bill.unique()
    ]
    return (torch.cat(gaps).sign() + 1) / 2


def counts_equal_doubts_once(doubt, wrong, bill):
    shares = []
    for one in bill.unique():
        bad, good = doubt[(bill == one) & wrong].unique(), doubt[(bill == one) & ~wrong].unique()
        if len(bad) and len(good):
            shares.append(
                w56.same_bill(
                    torch.cat([bad, good]),
                    torch.arange(len(bad) + len(good)) < len(bad),
                    torch.zeros(len(bad) + len(good)),
                )
            )
    return torch.cat(shares)


def compares_the_averages(doubt, wrong, bill):
    return pairs(doubt, wrong, bill, lambda gap: (gap.mean() > 0).float())


def rows_of_a_bill_are_neighbours(doubt, wrong, bill):
    group = torch.cat([torch.tensor([0]), (bill[1:] != bill[:-1]).long().cumsum(0)])
    return w56.same_bill(doubt, wrong, group)


def rounds_the_doubts(doubt, wrong, bill):
    return w56.same_bill(doubt.round(decimals=1), wrong, bill)


def keeps_every_bill(doubt, wrong, bill):
    return torch.stack([(doubt[bill == one]).mean() for one in bill.unique()])


def copies_in_place(source, where):
    def hook(block, inputs, states):
        copy, position = where.nonzero(as_tuple=True)
        states[copy, position] = source[position]

    return hook


def copies_in_a_loop(source, where):
    def hook(block, inputs, states):
        states = states.clone()
        for copy, position in where.nonzero().tolist():
            states[copy, position] = source[position]
        return states

    return hook


def keeps_what_went_in(source, where):
    return lambda block, inputs, states: torch.where(where[:, :, None], source, inputs[0])


def squeezes_a_single_copy(source, where):
    return lambda block, inputs, states: torch.where(where[:, :, None], source, states).squeeze()


def needs_a_marked_state(source, where):
    def hook(block, inputs, states):
        return torch.where(where[:, :, None], source, states) if where.any() else -states

    return hook


def copies_nothing(source, where):
    return lambda block, inputs, states: states


def copies_everything(source, where):
    return lambda block, inputs, states: source.expand_as(states)


def keeps_the_marked_ones(source, where):
    return lambda block, inputs, states: torch.where(where[:, :, None], states, source)


def adds_the_states(source, where):
    return lambda block, inputs, states: states + where[:, :, None] * source


def the_same_places_in_every_copy(source, where):
    return lambda block, inputs, states: torch.where(where.any(0)[:, None], source, states)


def takes_the_state_of_the_copy(source, where):
    def hook(block, inputs, states):
        copy, position = where.nonzero(as_tuple=True)
        states[copy, position] = source[copy]
        return states

    return hook


def returns_only_the_new_states(source, where):
    return lambda block, inputs, states: source.expand_as(states)[where]


def returns_the_states_at_once(source, where):
    return torch.where(where[:, :, None], source, torch.zeros(len(where), *source.shape))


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


def ties_break_the_budget(doubt, off, checks):
    checked = doubt >= doubt.sort(descending=True).values[max(checks, 1) - 1]
    if not checks:
        checked[:] = False
    caught = (off[checked] > 0).sum() / (off > 0).sum()
    return caught.item(), torch.where(checked, 0, off).mean().item()


def checks_out_of_100(doubt, off, checks):
    return w57.euros_lost(doubt, off, round(checks * len(doubt) / 100))


def sorts_rounded_doubts(doubt, off, checks):
    return w57.euros_lost((10 * doubt).round(), off, checks)


def sorts_pairs(doubt, off, checks):
    # Python sorts pairs by their first entry, and equal ones by the second.
    queue = [x for _, x in sorted(zip(doubt.tolist(), off.tolist(), strict=True), reverse=True)]
    caught = sum(x > 0 for x in queue[:checks]) / (off > 0).sum().item()
    return caught, sum(queue[checks:]) / len(off)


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


def rounds_down(weight, bits):
    step = weight.abs().amax(1, keepdim=True) / (2 ** (bits - 1) - 1)
    return (weight / step).trunc() * step


def leaves_eight_bits_alone(weight, bits):
    return weight if bits >= 8 else w58.round_weights(weight, bits)


def ignores_the_sign(weight, bits):
    step = weight.amax(1, keepdim=True) / (2 ** (bits - 1) - 1)
    return (weight / step).round() * step


# W59


def turns_the_labels_around(rings, wrong, weight):
    found = w59.rates(rings, wrong, weight)
    wrong.logical_not_()
    return found


def rates_with_floats(rings, wrong, weight):
    r, w = rings.float(), wrong.float()
    caught = (weight * r * w).sum()
    false = (weight * r * (1 - w)).sum() / (weight * (1 - w)).sum()
    return caught / (weight * w).sum(), false, caught / (weight * r).sum()


def counts_totals(rings, wrong, weight):
    return w59.rates(rings, wrong, torch.ones_like(weight))


def repeats_the_rows(rings, wrong, weight):
    rows = torch.arange(len(weight)).repeat_interleave(weight.round().long())
    return w59.rates(rings[rows], wrong[rows], torch.ones(len(rows)))


def nobody_has_no_weight(rings, wrong, weight):
    return w59.rates(rings, wrong, torch.where(weight == 0, 1, weight))


def silences_the_weights(rings, wrong, weight):
    recall, false_alarms, _ = w59.rates(rings, wrong, weight)
    weight[~rings] = 0
    return recall, false_alarms, (weight[wrong].sum() / weight.sum()).item()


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


def always_the_same_alarm(recall, false_alarms, wrong):
    return w59.forecast(0.5, 0.1, wrong)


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
    return torch.tensor(shares, dtype=torch.double)


def every_rival_value_counts_the_same(doubt, wrong, bill, rival):
    shares = {}
    for one in bill.unique().tolist():
        for value in rival[bill == one].unique():
            rows = (bill == one) & (rival == value)
            if (rows & wrong).any() and (rows & ~wrong).any():
                found = w56.same_bill(doubt[rows], wrong[rows], bill[rows])
                shares.setdefault(one, []).append(found)
    return torch.stack([torch.cat(found).mean() for found in shares.values()])


def rival_as_a_whole_number(doubt, wrong, bill, rival):
    return w60.with_rival_fixed(doubt, wrong, bill, rival.long())


def ignores_the_rival(doubt, wrong, bill, rival):
    return w56.same_bill(doubt, wrong, bill)


def ignores_the_bill(doubt, wrong, bill, rival):
    return w56.same_bill(doubt, wrong, rival)


@pytest.mark.parametrize(
    ("check", "answers"),
    [
        (w56.check_doubts, [w56.digit_doubts, doubts_by_cross_entropy, doubts_by_softmax]),
        (w56.check, [w56.same_bill, same_bill_in_a_loop]),
        (inside.check, [inside.copy_states, copies_in_place, copies_in_a_loop]),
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
        (w56.check_doubts, raw_scores, "raw scores"),
        (w56.check_doubts, forgets_the_minus, "never below 0"),
        (w56.check_doubts, forgets_the_log, "minus their logarithm"),
        (w56.check_doubts, the_likeliest_token, "another one was more likely"),
        (w56.check_doubts, softmax_down_the_columns, "not every column"),
        (w56.check_doubts, every_token_with_every_row, "one number for each"),
        (w56.check_doubts, one_doubt_for_all, "one number for each"),
        (w56.check_doubts, in_bits, "a doubt of 1.39"),
        (w56.check, ties_win, "tie as half a win"),
        (w56.check, ties_lose, "half a win, not a loss"),
        (w56.check, the_right_total, "Ask it about the wrong one"),
        (w56.check, only_the_first_right_total, "every right one of that bill"),
        (w56.check, compares_the_averages, "every right one of that bill"),
        (w56.check, rounds_the_doubts, "every right one of that bill"),
        (w56.check, one_number_per_pair, "one number for each pair"),
        (w56.check, all_in_one_pot, "one share per bill"),
        (w56.check, keeps_every_bill, "Leave out bills"),
        (w56.check, rows_of_a_bill_are_neighbours, "You returned"),
        (w56.check, counts_equal_doubts_once, "each of them counts"),
        (inside.check, copies_nothing, "Nothing changed"),
        (inside.check, keeps_what_went_in, "what went into the block"),
        (inside.check, squeezes_a_single_copy, "With 1 copy it returned"),
        (inside.check, needs_a_marked_state, "marks nothing"),
        (inside.check, copies_everything, "replaced every state"),
        (inside.check, keeps_the_marked_ones, "kept the marked ones"),
        (inside.check, adds_the_states, "only position 0 should change"),
        (inside.check, the_same_places_in_every_copy, "replaced every state"),
        (inside.check, takes_the_state_of_the_copy, "positions 1 and 3 become"),
        (inside.check, returns_only_the_new_states, "return all the states"),
        (inside.check, returns_the_states_at_once, "Return the hook itself"),
        (w57.check, checks_the_sure_ones, "least doubtful"),
        (w57.check, share_of_the_checks, "share of your checks"),
        (w57.check, every_check_finds_a_mistake, "Count only the wrong totals"),
        (w57.check, divides_by_what_is_left, "all seven bills"),
        (w57.check, ties_break_the_budget, "when there's a tie"),
        (w57.check, checks_out_of_100, "is a number of bills"),
        (w57.check, edits_in_place, "Work on a copy"),
        (w57.check, sorts_pairs, "let `off` decide a tie"),
        (w57.check, sorts_rounded_doubts, "Don't round them"),
        (w58.check, one_step_for_all, "its own step"),
        (w58.check, returns_steps, "old units"),
        (w58.check, leaves_eight_bits_alone, "from -127 to 127"),
        (w58.check, ignores_the_sign, r"\[-60.0, 21.0, 0.0, 40.0\] should become"),
        (w58.check, rounds_down, r"Yours is \[0.9, -0.3, 0.0, 0.0\]"),
        (w59.check, counts_totals, "how often each one comes by"),
        (w59.check, repeats_the_rows, "can be a fraction"),
        (w59.check, nobody_has_no_weight, "has a weight of 0"),
        (w59.check, silences_the_weights, "changed the tensors"),
        (w59.check, turns_the_labels_around, "changed the tensors"),
        (w59.check, share_of_the_alarms, "share of the right totals"),
        (w59.check, false_ones_for_true_ones, "Return the true ones"),
        (w59.check_forecast, forgets_the_base_rate, "how many wrong and how many right"),
        (w59.check_forecast, share_that_rings, "10 of 18 alarms"),
        (w59.check_forecast, always_the_same_alarm, "Use all three arguments"),
        (w59.check_forecast, wrong_instead_of_false_alarms, "10 of 18 alarms"),
        (w60.check, every_rival_value_counts_the_same, "each counts the same"),
        (w60.check, ignores_the_rival, "never have the same rival value"),
        (w60.check, rival_as_a_whole_number, "can be any number"),
        (w60.check, ignores_the_bill, "have to come from the same bill"),
    ],
)
def test_check_names_the_mistake(check, mistake, message):
    with pytest.raises(AssertionError, match=message):
        check(mistake)


def test_the_simulated_worlds_have_one_right_total_per_bill_at_most():
    sure = torch.tensor([0.78, 0.33])
    only_one, none = torch.tensor([0.78 * 0.67, 0.22 * 0.33]), 0.22 * 0.67
    assert torch.allclose(w56.throw_again(sure), only_one / (only_one.sum() + none))
    assert w56.same_factor(sure).sum() == pytest.approx(1)
    assert torch.equal(w56.same_factor(sure / 2), sure / 2)

    home, worlds = bills.home(), []

    def look(doubt, wrong, bill):
        worlds.append(wrong)
        return w56.same_bill(doubt, wrong, bill)

    w56.honest(same_bill=look, worlds=1)
    *simulated, real = worlds
    assert len(simulated) == 2 and torch.equal(real, home.wrong)
    for wrong in simulated:
        right = torch.stack([home.bill, home.said])[:, ~wrong].unique(dim=1)
        assert len(right[0]) == len(right[0].unique()) > 500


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


def test_a_doubt_of_zero_counts_and_an_unread_total_does_not(monkeypatch):
    """Qwen3 is often so sure of a right total that its doubt rounds to 0."""
    count = w60.FEW + 2
    kept = {
        "home": {
            "bills": [[["lamp", 1], ["rug", 2]]] * count,
            "rows": [[i, order, said, [-0.1]] for i in range(count) for order, said in PAIR],
        },
        "others": {
            "rows": list(range(2 * count)),
            "a judge": [0.0, 1.5] * (count - 1) + [None] * 2,
        },
    }
    monkeypatch.setattr(bills, "stored", lambda: kept)
    found = w60.judged_by("a judge")
    assert (found["bills"], found["score"]) == (count - 1, 1)


PAIR = (("01", "3"), ("10", "4"))  # the right total in one order, and a wrong one in the other


def test_round_four_uses_all_bills_to_work_out_what_would_tie(monkeypatch):
    # Qwen gets a win, a loss and a tie. Qwen3 read just the first bill, and won.
    logs = [-0.1, -0.5, -0.5, -0.1, -0.1, -0.1]
    rows = [
        [i, order, said, [logs[2 * i + j]]]
        for i in range(3)
        for j, (order, said) in enumerate(PAIR)
    ]
    others = {"rows": list(range(6)), "larger": [0.0, 1.0, None, None, None, None]}
    home = {"bills": [[["lamp", 1], ["rug", 2]]] * 3, "rows": rows}
    monkeypatch.setattr(bills, "stored", lambda: {"home": home, "others": others})
    assert "25.0 of 100 pairs on the other 2" in w60.aside("4")
    others["larger"] = [0.0, 1.0] * 3
    assert w60.aside("4") == ""


def test_each_bill_counts_once_when_digits_come_back(monkeypatch):
    """Two pairs come from the first bill and one from the second."""
    rows = [[0, "012", "120", []], [0, "021", "210", []], [0, "102", "230", []]]
    rows += [[1, "012", "90", []], [1, "021", "80", []]]
    pairs = [
        [1, 0, 0, 0, "1" * 24],  # the right digit, a 1, always comes back
        [2, 0, 0, 0, "2" * 24],  # it never does
        [4, 3, 0, 0, "9" * 12 + "8" * 12],  # it comes back after the first 12 blocks
    ]
    kept = {"home": {"rows": rows}, "inside": {"copied": ["a copy"], "map": {}, "pairs": pairs}}
    monkeypatch.setattr(bills, "stored", lambda: kept)
    found = inside.experiment()
    assert (found["pairs"], found["bills"]) == (3, 2)
    assert [row[0] for row in found["shares"]["a copy"]] == [0.75] * 12 + [0.25] * 12


def test_the_ranking_counts_every_pair_of_customers():
    generator = torch.Generator().manual_seed(2)
    doubt = torch.randint(5, (60,), generator=generator).float()
    wrong = torch.rand(60, generator=generator) < 0.4
    weight = torch.rand(60, generator=generator)
    rows = range(60)
    pairs = [(i, j) for i in rows for j in rows if wrong[i] and not wrong[j]]
    wins = sum(
        weight[i] * weight[j] * (0.5 * (doubt[i] >= doubt[j]) + 0.5 * (doubt[i] > doubt[j]))
        for i, j in pairs
    )
    assert w59.ranking(doubt, wrong, weight) == pytest.approx(
        (wins / sum(weight[i] * weight[j] for i, j in pairs)).item(), abs=1e-5
    )
