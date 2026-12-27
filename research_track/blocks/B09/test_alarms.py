"""W44 and W45: the saved runs, the alarms, and the exercises' checks."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import sums, w44, w45

NAN = float("nan")


def named(name, function):
    function.__name__ = name
    return function


# The saved runs


@pytest.mark.parametrize("wording", ["plain", "story"])
def test_saved_runs_go_wrong_where_their_text_does(wording):
    runs = sums.saved_runs(wording)
    mistake = w44.first_mistake(runs.written, runs.right)
    assert len(runs.questions) == 200 and len(runs.question) > 0.97 * 3200
    for run in range(0, len(mistake), 37):
        question = runs.questions[int(runs.question[run])]
        text, place = runs.text(run), int(mistake[run])
        found = sums.first_mistake(text, question)
        assert sums.KINDS_OF_MISTAKE[int(runs.kind[run])] == (found[1] if found else "none")
        if found:
            before, after = (len(runs.text(run, 0, end)) for end in (place, place + 1))
            assert before <= found[0] < after
        else:
            assert place == -1 and text == sums.solution(question) + "<|im_end|>"


@pytest.mark.parametrize("wording", ["plain", "story"])
def test_the_same_text_means_the_same_state(wording):
    """Up to its first mistake, a run looks to every alarm like a right run of its question."""
    runs = sums.saved_runs(wording)
    mistake = w44.first_mistake(runs.written, runs.right)
    partner, seen = w44.partners(runs.question, mistake), 0
    for run in ((mistake >= 0) & (partner >= 0)).nonzero()[::20, 0].tolist():
        for alarm in (runs.hesitation, runs.plain_monitor, runs.plain_network, runs.story_monitor):
            mine, theirs = (alarm[k, : int(mistake[run]) + 1] for k in (run, int(partner[run])))
            assert torch.equal(mine, theirs)
            seen += len(mine)
    assert seen > 1000


def test_both_files_hold_the_same_sums():
    plain, story = (sums.saved_runs(wording).questions for wording in ("plain", "story"))
    assert [(x.start, x.steps) for x in plain] == [(x.start, x.steps) for x in story]
    assert not {x.text for x in plain} & {x.text for x in story}


def test_squeeze_keeps_everything():
    for kind in (torch.int8, torch.int16, torch.int32):
        table = torch.randint(-100, 100, (7, 5), dtype=kind)
        back = sums.unsqueeze(sums.squeeze(table))
        assert back.dtype == kind and torch.equal(back, table)
    assert torch.equal(sums.unsqueeze(sums.squeeze(table[:, 1:3])), table[:, 1:3])


# The helpers


def test_partners_are_right_runs_of_the_same_question():
    question = torch.tensor([0, 0, 0, 1, 1, 2])
    mistake = torch.tensor([4, -1, -1, 3, 5, -1])
    assert w44.partners(question, mistake).tolist() == [1, 1, 1, -1, -1, 5]


def test_risk_stops_at_the_first_mistake():
    alarm = torch.tensor([[0.0, 1, 0, 1], [0, 1, 0, 0], [1, 0, NAN, NAN]])
    at_ring, elsewhere = w44.risk(alarm, 0.5, torch.tensor([1, -1, 1]))
    # Rings: token 1 of runs 0 and 1, token 0 of run 2. Run 0 goes wrong at one of them
    assert abs(at_ring - 1 / 3) < 1e-6
    # No ring: token 0 of run 0, three tokens of run 1, token 1 of run 2, where it goes wrong
    assert abs(elsewhere - 1 / 5) < 1e-6


def test_the_average_surprise_knows_only_the_past():
    surprise = torch.tensor([[1.0, 3, 5, 9], [2, 0, NAN, NAN]])
    average = w45.average_so_far(surprise)
    assert_close(average, torch.tensor([[0.0, 1, 2, 3], [0, 2, NAN, NAN]]), equal_nan=True)


def test_measured_agrees_with_all_runs_at_once():
    generator = torch.Generator().manual_seed(0)
    alarm = torch.rand(60, 12, generator=generator)
    mistake = torch.randint(-1, 12, (60,), generator=generator)
    mistake[::3] = -1
    question = torch.arange(60) // 6
    caught, rings = w45.measured(w45.in_time, alarm, 0.7, mistake, question)
    assert_close((caught[0], rings[0]), w45.in_time(alarm, 0.7, mistake), atol=1e-6, rtol=1e-6)
    assert caught[1] < caught[0] < caught[2] and rings[1] < rings[0] < rings[2]


def test_measured_works_with_a_plain_division():
    """In some questions every run is right, or every run is wrong. Nobody divides by zero there."""
    generator = torch.Generator().manual_seed(0)
    alarm, question = torch.rand(12, 8, generator=generator), torch.arange(12) // 4
    mistake = torch.tensor([-1, -1, -1, -1, 2, 3, 0, 5, -1, 4, -1, 1])
    plain, ours = (
        w45.measured(function, alarm, 0.5, mistake, question)
        for function in (in_time_with_a_loop, w45.in_time)
    )
    assert_close(torch.tensor(plain), torch.tensor(ours))
    assert_close(
        torch.tensor([plain[0][0], plain[1][0]]), torch.tensor(w45.in_time(alarm, 0.5, mistake))
    )


def test_a_sign_is_due_where_the_text_so_far_needs_one():
    pieces = ["1", " +", " =", " -"]
    right = torch.tensor([[0, 1, 0, 2, 0, -1]] * 3)
    written = torch.tensor([[0, 1, 0, 2, 0, -1], [0, 0, 1, 0, 3, 0], [0, 3, 0, 1, 0, -1]])
    empty = torch.zeros(3, 6)
    runs = sums.Runs([], pieces, torch.arange(3), torch.zeros(3), written, right, *[empty] * 5)
    due = w45.where_a_sign_is_due(runs).int().tolist()
    assert due[0] == [0, 1, 0, 0, 0, 0]
    assert due[1] == [0, 1, 1, 0, 1, 0]  # a digit where the solution has a sign, then its own signs
    assert due[2] == [0, 1, 0, 1, 0, 0]


def test_where_it_rings_stops_at_the_first_mistake():
    pieces = ["1", " +", " =", " -"]
    written = torch.tensor([[0, 1, 0, 2], [0, 3, 0, -1]])
    empty = torch.zeros(2, 4)
    runs = sums.Runs([], pieces, torch.arange(2), torch.tensor([1, 0]), written, *[empty] * 6)
    ringing = torch.tensor([[1, 1, 1, 0], [0, 1, 1, 0]]).bool()
    hesitates = torch.tensor([[1, 0, 1, 1], [0, 1, 0, 0]]).bool()
    found = w45.where_it_rings(ringing, hesitates, runs, torch.tensor([1, -1]))
    # Run 0 goes wrong at token 1, so its ring at token 2 doesn't count
    assert found == {
        "rings before a digit": 0.5,
        "rings before a sign": 0.5,
        "rings where the model hesitates": 0.5,
    }
    assert w45.at_a_sign(runs, torch.tensor([1, -1])) == 1


def test_no_mistakes_means_no_estimate():
    alarm, right = torch.rand(8, 5), torch.full((8,), -1)
    caught, rings = w45.measured(w45.in_time, alarm, 0.5, right, torch.arange(8) // 2)
    assert caught is None and rings[0] > 0
    assert w45.between(caught) == "no estimate" and w45.share(caught) == "-"


# The model reads a run again


class Echo:
    """Stands in for the tokenizer and the model. Its best guess is the token that it just read."""

    def encode(self, text):
        return [100 + sum(map(ord, text)) % 800]

    def __call__(self, seen, logits_to_keep):
        logits = torch.nn.functional.one_hot(seen, 1000).float()
        return SimpleNamespace(logits=logits[:, -logits_to_keep:])


@pytest.mark.parametrize("run", w44.SHOWN_RUNS)
def test_the_scores_belong_to_the_next_token(monkeypatch, run):
    echo = Echo()
    monkeypatch.setattr(w44, "tokenizer", lambda: echo)
    monkeypatch.setattr(w44, "model", lambda: echo)
    monkeypatch.setattr(w44, "prompt", lambda question: [7, 8, 9])
    tokens = [
        echo.encode(token)[0] for token in w44.core.saved("W44")["example"]["runs"][run]["tokens"]
    ]
    # Before token k, the model has read everything up to token k - 1
    assert w44.read_again(run).argmax(-1).tolist() == [9, *tokens[:-1]]


def test_without_the_model_you_see_the_saved_numbers(monkeypatch, capsys):
    def missing():
        raise OSError("not on this computer")

    monkeypatch.setattr(w44, "tokenizer", missing)
    assert w44.read_again() is None
    assert "numbers that we saved" in capsys.readouterr().out
    w44.live()
    printed = capsys.readouterr().out
    assert sums.FETCH in printed and "0.68 before 5" in printed


# The exercises


@pytest.mark.parametrize(
    "function",
    [w44.hesitation, w44.first_mistake, w44.line_up, w45.set_threshold, w45.in_time],
)
def test_checks_accept_the_solutions(function):
    (w44 if function.__module__.endswith("w44") else w45).check(function)


def entropy_by_name(logits):
    return torch.distributions.Categorical(logits=logits).entropy()


def entropy_without_zeros(logits):
    chances = logits.softmax(-1)
    return -(chances * chances.clamp(min=1e-12).log()).sum(-1)


def mistake_by_mistake(written, right):
    places = [(a != b).nonzero()[:, 0].tolist() for a, b in zip(written, right, strict=True)]
    return torch.tensor([row[0] if row else -1 for row in places])


def cut_out_one_by_one(alarm, runs, places, steps):
    rows = []
    for run, place in zip(runs.tolist(), places.tolist(), strict=True):
        wanted = [place + step for step in steps]
        rows.append([alarm[run, k].item() if 0 <= k < alarm.shape[1] else NAN for k in wanted])
    return torch.tensor(rows)


def threshold_from_kthvalue(alarm, mistake, rings=1):
    values = alarm[mistake < 0]
    known = values[~values.isnan()]
    return known.kthvalue(len(known) - round(rings * len(values))).values.item()


def in_time_with_a_loop(alarm, threshold, mistake):
    runs = range(len(alarm))
    caught = [float(alarm[k, mistake[k]] > threshold) for k in runs if mistake[k] >= 0]
    rings = [float((alarm[k] > threshold).sum()) for k in runs if mistake[k] < 0]
    return sum(caught) / len(caught), sum(rings) / len(rings)


def test_checks_accept_other_right_answers():
    w44.check(named("hesitation", entropy_by_name))
    w44.check(named("hesitation", entropy_without_zeros))
    w44.check(named("first_mistake", mistake_by_mistake))
    w44.check(named("line_up", cut_out_one_by_one))
    w45.check(named("set_threshold", threshold_from_kthvalue))
    w45.check(named("in_time", in_time_with_a_loop))


def entropy_with_log_of_zero(logits):
    chances = logits.softmax(-1)
    return -(chances * chances.log()).sum(-1)


def entropy_in_bits(logits):
    return w44.hesitation(logits) / torch.tensor(2.0).log()


def entropy_over_the_places(logits):
    log_p = logits.log_softmax(0)
    return -(log_p.exp() * log_p).sum(-1)


def entropy_without_the_minus(logits):
    return -w44.hesitation(logits)


def one_minus_the_best_chance(logits):
    return 1 - logits.softmax(-1).amax(-1)


def one_number_for_the_run(logits):
    return w44.hesitation(logits).sum()


def zero_for_a_right_run(written, right):
    return (written != right).int().argmax(1)


def last_mistake(written, right):
    wrong = written != right
    last = written.shape[1] - 1 - wrong.flip(1).int().argmax(1)
    return torch.where(wrong.any(1), last, -1)


def up_to_the_end_of_the_run(written, right):
    return w44.first_mistake(torch.where(written < 0, right, written), right)


def places_that_are_not_whole(written, right):
    return w44.first_mistake(written, right).float()


def wraps_around(alarm, runs, places, steps):
    return alarm[runs[:, None], (places[:, None] + torch.tensor(list(steps))) % alarm.shape[1]]


def repeats_the_edge(alarm, runs, places, steps):
    tokens = places[:, None] + torch.tensor(list(steps))
    return alarm[runs[:, None], tokens.clamp(0, alarm.shape[1] - 1)]


def ignores_the_runs(alarm, runs, places, steps):
    return w44.line_up(alarm[: len(places)], torch.arange(len(places)) % 3, places, steps)


def one_token_late(alarm, runs, places, steps):
    return w44.line_up(alarm, runs, places + 1, steps)


def always_two_on_each_side(alarm, runs, places, steps):
    return w44.line_up(alarm, runs, places, range(-2, 3))


def steps_without_gaps(alarm, runs, places, steps):
    return w44.line_up(alarm, runs, places, range(steps[0], steps[0] + len(steps)))


def no_score_at_the_start(alarm, runs, places, steps):
    return w44.line_up(alarm, runs, places.clamp(min=1), steps)


def threshold_from_the_first_half(alarm, mistake, rings=1):
    half = len(alarm) // 2
    return w45.set_threshold(alarm[:half], torch.full((half,), -1), rings)


def threshold_at_the_last_ring(alarm, mistake, rings=1):
    right = alarm[mistake < 0]
    values = right[~right.isnan()].sort(descending=True).values
    return values[round(rings * len(right)) - 1].item()


def threshold_from_all_runs(alarm, mistake, rings=1):
    return w45.set_threshold(alarm, torch.full_like(mistake, -1), rings)


def threshold_with_the_empty_places(alarm, mistake, rings=1):
    values = alarm[mistake < 0]
    return values.flatten().quantile(1 - rings / alarm.shape[1]).item()


def threshold_with_zero_padding(alarm, mistake, rings=1):
    return w45.set_threshold(alarm.nan_to_num(0), mistake, rings)


def threshold_from_an_interpolated_quantile(alarm, mistake, rings=1):
    values = alarm[mistake < 0]
    known = values[~values.isnan()]
    return known.quantile(1 - rings * len(values) / len(known)).item()


def threshold_rounding_down(alarm, mistake, rings=1):
    n = int((mistake < 0).sum())
    return w45.set_threshold(alarm, mistake, int(rings * n) / n)


def always_one_ring(alarm, mistake, rings=1):
    return w45.set_threshold(alarm, mistake)


def always_half(alarm, threshold, mistake):
    return w45.in_time(alarm, 0.5, mistake)


def misses_the_first_token(alarm, threshold, mistake):
    scores = alarm.clone()
    scores[:, 0] = -torch.inf
    return w45.in_time(scores, threshold, mistake)


def rings_on_zero_padding(alarm, threshold, mistake):
    return w45.in_time(alarm.nan_to_num(0), threshold, mistake)


def rings_somewhere(alarm, threshold, mistake):
    ringing = alarm > threshold
    caught = ringing[mistake >= 0].any(1).float().mean().item()
    return caught, ringing[mistake < 0].sum(1).float().mean().item()


def rings_up_to_the_mistake(alarm, threshold, mistake):
    token = torch.arange(alarm.shape[1])
    early = (alarm > threshold) & (token <= mistake[:, None])
    return early[mistake >= 0].any(1).float().mean().item(), w45.in_time(alarm, threshold, mistake)[
        1
    ]


def a_little_early_is_fine(alarm, threshold, mistake):
    token, place = torch.arange(alarm.shape[1]), mistake[:, None]
    near = (alarm > threshold) & (token <= place) & (token >= place - 2)
    caught = near[mistake >= 0].any(1).float().mean().item()
    return caught, w45.in_time(alarm, threshold, mistake)[1]


def right_runs_come_first(alarm, threshold, mistake):
    wrong = int((mistake >= 0).sum())
    ordered = torch.cat([torch.full((len(alarm) - wrong,), -1), mistake[-wrong:].clamp(min=0)])
    return w45.in_time(alarm, threshold, ordered)


def rings_at_the_threshold_too(alarm, threshold, mistake):
    return w45.in_time(alarm, threshold - 1e-4, mistake)


def rings_in_every_run(alarm, threshold, mistake):
    ringing = alarm > threshold
    return w45.in_time(alarm, threshold, mistake)[0], ringing.sum(1).float().mean().item()


def right_runs_count_as_missed(alarm, threshold, mistake):
    ringing = alarm > threshold
    at = ringing[torch.arange(len(alarm)), mistake.clamp(min=0)] & (mistake >= 0)
    return at.float().mean().item(), w45.in_time(alarm, threshold, mistake)[1]


@pytest.mark.parametrize(
    ("week", "name", "mistake", "message"),
    [
        (w44, "hesitation", entropy_with_log_of_zero, "is nan"),
        (w44, "hesitation", entropy_in_bits, "is 1.39. Yours is 2.00"),
        (w44, "hesitation", entropy_over_the_places, "is 1.39. Yours is 0.46"),
        (w44, "hesitation", entropy_without_the_minus, "is 1.39. Yours is -1.39"),
        (w44, "hesitation", one_minus_the_best_chance, "is 1.39. Yours is 0.75"),
        (w44, "hesitation", one_number_for_the_run, "one number for every row"),
        (w44, "first_mistake", zero_for_a_right_run, "Return -1"),
        (w44, "first_mistake", last_mistake, "not the last one"),
        (w44, "first_mistake", up_to_the_end_of_the_run, "stops too early"),
        (w44, "first_mistake", places_that_are_not_whole, "whole numbers"),
        (w44, "line_up", wraps_around, "Token -1 doesn't exist"),
        (w44, "line_up", repeats_the_edge, "Token -1 doesn't exist"),
        (w44, "line_up", ignores_the_runs, "which run"),
        (w44, "line_up", one_token_late, "column of step 0"),
        (w44, "line_up", always_two_on_each_side, "no others"),
        (w44, "line_up", steps_without_gaps, "no others"),
        (w44, "line_up", no_score_at_the_start, "At token 0"),
        (w45, "set_threshold", threshold_from_the_first_half, "runs without a mistake"),
        (w45, "set_threshold", threshold_from_all_runs, "runs without a mistake"),
        (w45, "set_threshold", threshold_at_the_last_ring, "above the threshold, not at it"),
        (w45, "set_threshold", threshold_with_the_empty_places, "Leave out"),
        (w45, "set_threshold", threshold_with_zero_padding, "Drop nan padding"),
        (w45, "set_threshold", threshold_from_an_interpolated_quantile, "first score after"),
        (w45, "set_threshold", threshold_rounding_down, "Round the total"),
        (w45, "set_threshold", always_one_ring, "With rings=3"),
        (w45, "in_time", always_half, "mistake is at token 0"),
        (w45, "in_time", misses_the_first_token, "mistake is at token 0"),
        (w45, "in_time", rings_on_zero_padding, "nan padding"),
        (w45, "in_time", rings_somewhere, "too early or too late"),
        (w45, "in_time", rings_up_to_the_mistake, "too early or too late"),
        (w45, "in_time", a_little_early_is_fine, "too early or too late"),
        (w45, "in_time", right_runs_come_first, "Two of the four|three rings"),
        (w45, "in_time", rings_at_the_threshold_too, "above the threshold, not at it"),
        (w45, "in_time", rings_in_every_run, "three rings"),
        (w45, "in_time", right_runs_count_as_missed, "Two of the four"),
    ],
)
def test_checks_name_the_mistake(week, name, mistake, message):
    with pytest.raises(AssertionError, match=message):
        week.check(named(name, mistake))
