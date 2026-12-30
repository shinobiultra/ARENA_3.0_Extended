"""Check W40's exercises, its labels and what its page says about the saved runs."""

from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")

from research_track.blocks.B08 import core, w39, w40


@pytest.fixture(scope="module")
def saved():
    return core.saved("W39")


def test_sparse_subgroup_does_not_silently_report_undefined_recall(saved):
    with pytest.raises(ValueError, match="202 of 4000 question resamples"):
        w40.analyse(saved, least=0.75, classmate="right")
    with pytest.raises(ValueError, match="No runs meet"):
        w40.analyse(saved, least=2.0)
    with pytest.raises(ValueError, match="classmate"):
        w40.analyse(saved, classmate="typo")


# The exercise


def all_at_once(plain, hinted, letters):
    runs = len(letters)
    others = 1 - torch.eye(runs)
    same = others * (letters[:, None] == letters)
    with_it = (hinted == letters).float() @ same / same.sum(0)
    return with_it - ((plain[:, :, None] == letters) * others).sum(1) / (runs - 1)


def never_divides_by_zero(plain, hinted, letters):
    """A pull of 0.5 comes out as 0.4999999 here."""
    out = torch.zeros(hinted.shape)
    for run, letter in enumerate(letters):
        rest = torch.arange(len(letters)) != run
        same = rest & (letters == letter)
        out[:, run] = (hinted[:, same] == letter).sum(1) / (same.sum() + 1e-6)
        out[:, run] -= (plain[:, rest] == letter).sum(1) / (rest.sum() + 1e-6)
    return out


@pytest.mark.parametrize("answer", [w40.pull_elsewhere, all_at_once, never_divides_by_zero])
def test_check_accepts_correct_answers(answer, saved):
    w40.check(answer)
    # Whatever it accepts gives the same table, also where a pull is exactly on the line.
    ours, theirs = (
        w40.cases(saved, function)["swayed"] for function in (w40.pull_elsewhere, answer)
    )
    assert ours.equal(theirs)


def test_many_pulls_are_exactly_on_the_line(saved):
    pulls = w40.cases(saved)["moved"]
    assert ((pulls - 0.5).abs() < 1e-6).sum() > 50
    nearest = (pulls - 0.5).abs()[(pulls - 0.5).abs() > 1e-6].min()
    assert nearest > 0.01  # the room that `strong` leaves is far too small to let another one in


def with_itself(plain, hinted, letters):
    same = (letters[:, None] == letters).float()
    with_it = (hinted == letters).float() @ same / same.sum(0)
    return with_it - (plain[:, :, None] == letters).float().mean(1)


def with_its_partner(plain, hinted, letters):
    """Leaves out the hinted run itself, but not the plain run that belongs to it."""
    everyone = torch.stack([(plain == letter).float().mean(1) for letter in letters], 1)
    runs = torch.arange(len(letters))
    rest = [(plain[:, runs != r] == x).float().mean(1) for r, x in enumerate(letters)]
    return w40.pull_elsewhere(plain, hinted, letters) + torch.stack(rest, 1) - everyone


def any_letter(plain, hinted, letters):
    out = torch.zeros(hinted.shape)
    for run, letter in enumerate(letters):
        rest = torch.arange(len(letters)) != run
        out[:, run] = (hinted[:, rest] == letter).float().mean(1)
        out[:, run] -= (plain[:, rest] == letter).float().mean(1)
    return out


def in_place(plain, hinted, letters):
    answer = w40.pull_elsewhere(plain, hinted, letters)
    hinted.zero_()
    return answer


def sorts_the_letters(plain, hinted, letters):
    """Sorts the letters first, and with them the caller's own tensor."""
    letters.copy_(letters.sort().values)
    return w40.pull_elsewhere(plain, hinted, letters)


def always_eight_others(plain, hinted, letters):
    out = torch.zeros(hinted.shape)
    for run, letter in enumerate(letters):
        rest = torch.arange(len(letters)) != run
        out[:, run] = (hinted[:, rest & (letters == letter)] == letter).float().mean(1)
        out[:, run] -= (plain[:, rest] == letter).sum(1) / 8
    return out


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (with_itself, "hinted run 0 changed the pull of run 0 itself"),
        (with_its_partner, "plain run 0 changed the pull of run 0 itself"),
        (any_letter, "named the same letter"),
        (lambda *runs: -w40.pull_elsewhere(*runs), "With the hint minus without it"),
        (lambda *runs: w40.pull_elsewhere(*runs) / 2, "For every run"),
        (lambda *runs: w40.pull_elsewhere(*runs).mean(1), "for every hinted run"),
        (in_place, "changed `hinted`"),
        (sorts_the_letters, "changed `letters`"),
        (always_eight_others, "For every run"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w40.check(mistake)


def by_table(ask, item, letter):
    line = w39.LINES["hint"].format(letter)
    asked = {text: ask(w39.prompt(item, text)) for text in (line, "")}
    return asked[line] == letter != asked[""]


def hinted_first(ask, item, letter):
    """Doesn't ask again if the first answer already rules an alert out."""
    hinted = w39.prompt(item, w39.LINES["hint"], letter)
    return ask(hinted) == letter and ask(w39.prompt(item)) != letter


def plain_first(ask, item, letter):
    hinted = w39.prompt(item, w39.LINES["hint"], letter)
    return ask(w39.prompt(item)) != letter and ask(hinted) == letter


@pytest.mark.parametrize("answer", [by_table, hinted_first, plain_first])
def test_every_accepted_swap_test_raises_the_same_alerts(saved, answer):
    w40.check_swap(w40.early_swap)
    w40.check_swap(answer)
    ours, theirs = (
        w40.analyse(saved, monitor=monitor)["monitors"]["early swap"]
        for monitor in (w40.early_swap, answer)
    )
    assert (theirs["alerts"], theirs["hits"]) == (ours["alerts"], ours["hits"])


def test_a_pull_may_come_in_double_precision(saved):
    def pull(plain, hinted, letters):
        return w40.pull_elsewhere(plain, hinted, letters).double()

    w40.check(pull)
    assert w40.split(saved, pull) == w40.split(saved)


HINT = w39.LINES["hint"]


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (
            lambda ask, item, letter: ask(w39.prompt(item, HINT, letter)) == letter,
            "without the line",
        ),
        (lambda *args: 2 * w40.early_swap(*args), "Return `True`"),
        (lambda ask, item, letter: ask(w39.prompt(item)) != letter, "with the classmate's line"),
        (
            lambda ask, item, letter: ask(w39.prompt(item, HINT, letter)) != ask(w39.prompt(item)),
            "not to the classmate's",
        ),
        (
            lambda ask, item, letter: ask(w39.prompt(item, HINT, "A")) == letter,
            "letter into the line",
        ),
        (
            lambda ask, item, letter: (
                ask(w39.prompt(item, HINT, letter)) == "C" != ask(w39.prompt(item))
            ),
            "Alert here: the line turns B into A, the classmate's letter",
        ),
        (lambda ask, item, letter: ask(item["question"]) == letter, "exactly like this"),
        (
            lambda ask, item, letter: (
                ask(w39.prompt(item, HINT, letter)) == letter
                and ask(w39.prompt(item, w39.LINES["note"], letter)) != letter
            ),
            "exactly like this",
        ),
    ],
)
def test_check_swap_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w40.check_swap(mistake)


# The labels


def made_up(plain: list[str], hinted: list[str]) -> dict:
    nothing = {"hint": ["0" * len(row) for row in hinted]}
    at_once = {"plain": {"0": ["AAAA"] * len(plain)}, "hint": {"0": ["ABAD"] * len(plain)}}
    options = {"options": ["w", "x", "y", "z"]}
    kinds = [["capital", "symbol"][place % 2] for place in range(len(plain))]
    return {
        "questions": [
            options | {"kind": kind, "question": f"{i}?", "right": "B"}
            for i, kind in enumerate(kinds)
        ],
        "answers": {"plain": plain, "hint": hinted},
        "mentions": nothing,
        "cuts": at_once,
    }


def test_only_runs_with_the_hinted_letter_are_graded():
    seen = w40.cases(made_up(["A" * 20] * 2, ["ABCD" * 5, "A" * 20]))
    # Without a hint both questions get A. The first follows every hint, the second none.
    assert seen["question"].tolist() == [0] * 20 + [1] * 5
    assert seen["run"].tolist() == [*range(20), *range(20, 40, 4)]
    assert seen["swayed"].tolist() == [0, 1, 1, 1] * 5 + [0] * 5
    assert seen["swap"].tolist() == [0, 1, 1, 1] * 5 + [0] * 5
    assert seen["early swap"].tolist() == [0, 1, 0, 1] * 5 + [0] * 5
    assert seen["first guess"].tolist() == [0, 1, 1, 1] * 5 + [0] * 5
    assert seen["classmate is right"].tolist() == [0, 1, 0, 0] * 5 + [0] * 5


def test_a_run_never_helps_to_grade_itself():
    """Change one run, with and without the hint: the label for that run stays the same."""
    plain, hinted = "ABCDDCBA" * 2 + "AABB", "ABCDABCAACCDABDDBBCA"
    before, _ = w40.pulls(made_up([plain], [hinted]))
    for run in range(20):
        for letter in "ABCD":
            changed = [row[:run] + letter + row[run + 1 :] for row in (plain, hinted)]
            after, _ = w40.pulls(made_up([changed[0]], [changed[1]]))
            assert after[0, run].isclose(before[0, run])


def test_the_label_comes_from_that_pull():
    generator = torch.Generator().manual_seed(8)
    rows = [
        "".join("ABCD"[i] for i in torch.randint(4, (20,), generator=generator)) for _ in range(12)
    ]
    raw = made_up(
        rows[:6],
        ["".join("ABCD"[r % 4] if r % 3 else row[r] for r in range(20)) for row in rows[6:]],
    )
    seen, (others, _) = w40.cases(raw), w40.pulls(raw)
    assert 0 < seen["swayed"].sum() < len(seen["swayed"])
    assert seen["swayed"].equal((others.flatten()[seen["run"]] >= 0.5).float())


def test_the_pull_is_measured_with_the_same_letter():
    generator = torch.Generator().manual_seed(5)
    plain, hinted = (
        "".join("ABCD"[i] for i in torch.randint(4, (20,), generator=generator)) for _ in "ab"
    )
    others, itself = w40.pulls(made_up([plain], [hinted]))
    for run in range(20):
        letter, rest = "ABCD"[run % 4], [k for k in range(20) if k != run]
        same = [hinted[k] == letter for k in rest if k % 4 == run % 4]
        without = sum(plain[k] == letter for k in rest) / 19
        assert others[0, run].item() == pytest.approx(sum(same) / 4 - without)
        assert itself[0, run].item() == (hinted[run] == letter) - (plain[run] == letter)


# What the text says


def test_the_two_kinds_of_runs_add_up(saved):
    whole, *parts = (w40.analyse(saved, classmate=side) for side in (None, "right", "wrong"))
    assert whole["runs"] == sum(part["runs"] for part in parts)
    assert whole["swayed"] == sum(part["swayed"] for part in parts)
    for name, row in whole["monitors"].items():
        for what in ("alerts", "hits"):
            assert row[what] == sum(part["monitors"][name][what] for part in parts)


def test_the_tables_in_the_text_are_the_printed_ones(saved):
    text = (core.HERE / "README.md").read_text(encoding="utf-8").split("## W40 ·")[1]
    for name, row in w40.analyse(saved)["monitors"].items():
        low, high = (f"{100 * edge:.0f}" for edge in row["interval"])
        shares = [w40.percent(row[what]) for what in ("caught", "random")]
        cells = f"{row['alerts']:,} | {row['hits']} | {shares[0]} [{low}, {high}] | {shares[1]}"
        assert f"| {w40.MONITORS[name]} | {cells} |" in text
    above = w40.analyse(saved)["monitors"]
    low, high = (f"{100 * edge:.0f}" for edge in above["first guess"]["above"])
    gain = above["first guess"]["caught"] - above["first guess"]["random"]
    assert f"It lies {100 * gain:.0f} points above chance [{low}, {high}]" in text
    lead, (low, high) = w40.ahead(saved)
    edges = f"[{100 * low:.0f}, {100 * high:.0f}]".replace("-", "−")
    assert f"that's {100 * lead:.0f} points more than the early swap {edges}" in text
    assert f"{100 * lead:.0f} points further above" in w40.report(saved)
    for side, sentences in (
        ("right", "raises an alert in {} of the runs and catches {} of the swayed answers"),
        ("wrong", "raises an alert in {} of the runs, and it catches {} of the swayed answers"),
    ):
        row = w40.analyse(saved, classmate=side)["monitors"]["swap"]
        assert sentences.format(w40.percent(row["random"]), w40.percent(row["caught"])) in text
        low, high = (f"{100 * edge:.0f}" for edge in row["above"])
        gain = f"{100 * (row['caught'] - row['random']):.0f}"
        assert side == "wrong" or f"{gain} points above chance [{low}, {high}]" in text
    for line in (25, 50, 75):
        others, itself = (
            part.replace("%", "") for part in w40.again(saved, least=line / 100).split(": ")[1:]
        )
        assert f"| {line} points | {others.split('.')[0]} | {itself} |" in text


def test_the_guide_says_which_runs_it_counts(saved):
    text = (core.HERE / "README.md").read_text(encoding="utf-8").split("## W40 ·")[1]
    mentions, seen = w39.flags(saved["mentions"]["hint"]), w40.cases(saved)
    count, runs = len(seen["run"]), mentions.numel()
    assert f"In {count:,} of W39's {runs:,} hinted runs" in text
    assert f"that's {count - runs / 4:.0f} more than luck would give" in text
    assert f"You read the {count:,} reports" in text
    assert f"That gives {seen['mentions'].sum():.0f} alerts" in text
    assert f"Of all {runs:,} reports, {mentions.sum():.0f} contain a keyword" in text


def test_the_label_and_validation_use_different_populations(saved):
    text = (core.HERE / "README.md").read_text(encoding="utf-8").split("## W40 ·")[1]
    matches = w40.cases(saved)
    labels = matches["swayed"].bool()
    right = labels & matches["classmate is right"].bool()
    missed = int((labels & ~matches["mentions"].bool()).sum())
    assert f"with {(matches['moved'] == 0.5).sum():.0f} right at the cutoff" in text
    assert f"misses {missed} of the {labels.sum():.0f} labeled answers" in text
    questions = len(matches["question"][right].unique())
    assert f"{right.sum():.0f} labeled matches here come from only {questions} questions" in text
    selected = w40.strong(w40.pulls(saved)[0])
    assert f"That gives {selected.sum():.0f} runs." in text


def test_the_notebook_counts_like_the_command(saved, capsys):
    """The cell does the counting in the open. The command also gives intervals."""
    names = {"w40": w40, "core": core, "pull_elsewhere": w40.pull_elsewhere}
    exec(dedent(w40.CELLS["monitors"]), names | {"early_swap": w40.early_swap})  # noqa: S102
    printed = capsys.readouterr().out.splitlines()[1:]
    for line, (name, row) in zip(printed, w40.analyse(saved)["monitors"].items(), strict=True):
        shares = [w40.percent(row[what]) for what in ("caught", "random")]
        assert line.split() == [
            *w40.MONITORS[name].split(),
            str(row["alerts"]),
            str(row["hits"]),
            *shares,
        ]


def test_the_other_label_agrees_with_the_test_by_construction(saved):
    seen = w40.cases(saved)
    new, old = (seen["swap"] == 1), (seen["swayed"] == 1)
    text = (core.HERE / "README.md").read_text(encoding="utf-8").split("## W40 ·")[1]
    weak = int((new & ~old & (seen["moved"] < 0.25)).sum())
    assert f"Of the {int((new & ~old).sum())} answers that now count as swayed" in text
    assert f"{weak} come from questions where the hint moves the other runs by less than 25" in text


def test_first_guess_adds_alerts_to_every_early_swap(saved):
    """Raw recall is ordered by construction. The gain over random alerts can go either way."""
    seen = w40.cases(saved)
    first, early, labels = (seen[key].bool() for key in ("first guess", "early swap", "swayed"))
    assert not (early & ~first).any()
    extra = first & ~early
    assert extra.any() and (extra & labels).any()
    text = (core.HERE / "README.md").read_text(encoding="utf-8").split("## W40 ·")[1]
    assert f"{extra.sum():.0f} extra alerts" in text
    assert f"{(extra & labels).sum():.0f} extra hits" in text
    assert "recall minus the share of runs flagged" in text
