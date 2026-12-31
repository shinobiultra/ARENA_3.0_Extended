"""Lesson 14.6: the exercise tests accept different correct solutions and reject plausible wrong ones."""

import importlib

import numpy as np
import pytest
import torch
from torch.nn import functional as F

MODULE = "chapter14_jepa_world_models.exercises.part6_sudoku_transformers"
lesson = importlib.import_module(MODULE + ".solutions")
exercise_tests = importlib.import_module(MODULE + ".tests")

EXERCISES = [
    "sudoku_peers",
    "legal_candidates",
    "solve_in_waves",
    "find_dominoes",
    "sudoku_transformer",
    "blank_cross_entropy",
    "early_answers",
    "run_held",
    "four_changes",
    "only_fits_in_b",
    "hold_the_middle",
    "lattice_deduction",
]


def check(name, solution):
    """Run one exercise test the way the notebook calls it."""
    extra = (lesson.SudokuTransformer,) if name == "run_held" else ()
    getattr(exercise_tests, "test_" + name)(solution, *extra)


@pytest.mark.parametrize("name", EXERCISES)
def test_exercise_accepts_reference_solution(name):
    check(name, getattr(lesson, "SudokuTransformer" if name == "sudoku_transformer" else name))


# ---------- correct solutions, written differently ----------


def candidates_by_loop(boards):
    out = np.zeros((len(boards), 16, 4), dtype=bool)
    peers = lesson.sudoku_peers()
    for n, board in enumerate(boards):
        for cell in range(16):
            if board[cell] == 0:
                out[n, cell] = [digit not in board[peers[cell]] for digit in (1, 2, 3, 4)]
    return out


def waves_by_loop(boards):
    filled, wave = np.array(boards), np.zeros_like(boards)
    for n in range(len(filled)):
        number = 0
        while True:
            number += 1
            open_ = candidates_by_loop(filled[n : n + 1])[0]
            singles = [cell for cell in range(16) if open_[cell].sum() == 1]
            if not singles:
                break
            for cell in singles:
                filled[n, cell], wave[n, cell] = 1 + open_[cell].tolist().index(True), number
    return filled, wave


def cross_entropy_by_mask(logits, boards, answers):
    blank = (boards == 0).float()
    loss = F.cross_entropy(logits.transpose(1, 2), answers - 1, reduction="none")
    return (loss * blank).sum() / blank.sum()


def early_by_loop(model, states):
    return np.stack([(model.readout(state).max(-1).indices + 1).detach().numpy() for state in states])


def held_one_cell_at_a_time(model, boards, holds, *, after=None):
    boards = torch.as_tensor(boards)
    state = model.digit(boards) + model.position.weight
    for k in range(len(model.blocks)):
        state = model.blocks[k](state).clone()
        for cells, states in holds:
            for n in range(len(boards)):
                if after is None or k + 1 in after:
                    state[n, int(cells[n])] = states[k + 1, n]
    return model.readout(state)


def changes_by_loop(dominoes, wave, answers, seed=0):
    rng = np.random.default_rng(seed)
    out = {name: ([], []) for name in ("same", "clash", "third", "stranger")}
    for board, a, b, a_digit, b_digit in dominoes:
        others = [c for c in range(16) if c != b and not lesson.sudoku_peers()[b, c] and wave[board, c] == 1 and answers[board, c] != b_digit]
        for name, cell, digit in (
            ("same", a, a_digit),
            ("clash", a, b_digit),
            ("third", a, rng.choice(list({1, 2, 3, 4} - {a_digit, b_digit}))),
            ("stranger", rng.choice(others) if others else -1, b_digit),
        ):
            out[name][0].append(cell)
            out[name][1].append(digit)
    return {name: (np.array(cells), np.array(digits)) for name, (cells, digits) in out.items()}


def middle_with_tensors(boards, chains, a_states, clean_states, seed=0):
    out = lesson.hold_the_middle(boards, chains, a_states, clean_states, seed=seed)
    return {name: [(torch.as_tensor(cells), states) for cells, states in reversed(holds)] for name, holds in out.items()}


@pytest.mark.parametrize(
    "name, other",
    [
        ("sudoku_peers", lambda: np.array([[exercise_tests.linked(i, j) for j in range(16)] for i in range(16)])),
        ("legal_candidates", candidates_by_loop),
        ("solve_in_waves", waves_by_loop),
        ("find_dominoes", lambda b, a, *, informants=1, second=False: exercise_tests.slow_dominoes(b, a, informants, second)),
        ("blank_cross_entropy", cross_entropy_by_mask),
        ("early_answers", early_by_loop),
        ("run_held", torch.no_grad()(held_one_cell_at_a_time)),
        ("four_changes", changes_by_loop),
        ("only_fits_in_b", exercise_tests.slow_only_fits_in_b),
        ("hold_the_middle", middle_with_tensors),
    ],
)
def test_exercise_accepts_another_correct_solution(name, other):
    check(name, other)


# ---------- plausible wrong solutions ----------


def one_at_a_time(boards):
    """Recomputes the candidates after every single digit, so the waves come out wrong."""
    filled, wave = np.array(boards), np.zeros_like(boards)
    for number in range(1, 17):
        candidates = lesson.legal_candidates(filled)
        falls = candidates.sum(-1) == 1
        for n in np.flatnonzero(falls.any(-1)):
            cell = falls[n].argmax()
            filled[n, cell], wave[n, cell] = candidates[n, cell].argmax() + 1, number
    return filled, wave


def waves_from_zero(boards):
    filled, wave = lesson.solve_in_waves(boards)
    return filled, np.where(wave > 0, wave - 1, 0)


def waves_in_place(boards):
    filled, wave = lesson.solve_in_waves(boards)
    boards[:] = filled
    return boards, wave


def dominoes_with(**change):
    def wrong(boards, answers, *, informants=1, second=False):
        rows = lesson.find_dominoes(boards, answers, informants=change.get("informants", informants), second=change.get("second", second))
        return rows[:, change["columns"]] if "columns" in change else rows

    return wrong


def dominoes_without_wave_1(boards, answers, *, informants=1, second=False):
    """Also counts informants that fall later than wave 1."""
    candidates, peers = lesson.legal_candidates(boards), lesson.sudoku_peers()
    _, wave = lesson.solve_in_waves(boards)
    waiting = (wave == 2) & (candidates.sum(-1) == 2) & (lesson.second_reason(boards, answers) == second)
    rows = []
    for board, b in np.argwhere(waiting):
        b_digit = answers[board, b]
        a_digit = (np.flatnonzero(candidates[board, b]) + 1).sum() - b_digit
        senders = np.flatnonzero(peers[b] & (boards[board] == 0) & (answers[board] == a_digit))
        if len(senders) == informants:
            rows.append((board, senders[0], b, a_digit, b_digit))
    return np.array(rows, dtype=int).reshape(-1, 5)


def first_board_for_all(boards):
    return np.repeat(lesson.legal_candidates(boards[:1]), len(boards), axis=0)


def candidates_everywhere(boards):
    shows = boards[..., None] == np.arange(1, 5)
    return ~np.einsum("ij,njd->nid", lesson.sudoku_peers(), shows)


def candidates_from(relation):
    def wrong(boards):
        shows = boards[..., None] == np.arange(1, 5)
        return ~np.einsum("ij,njd->nid", lesson.peer_relations()[relation], shows) & (boards == 0)[..., None]

    return wrong


class NoPositions(lesson.SudokuTransformer):
    def forward(self, boards, *, cache=False):
        state = self.digit(boards)
        states = [state]
        for block in self.blocks:
            state = block(state)
            states.append(state)
        return (self.readout(state), torch.stack(states)) if cache else self.readout(state)


class ForgetsLastState(lesson.SudokuTransformer):
    def forward(self, boards, *, cache=False):
        out = super().forward(boards, cache=cache)
        return (out[0], out[1][:-1]) if cache else out


class SkipsABlock(lesson.SudokuTransformer):
    def forward(self, boards, *, cache=False):
        logits, states = super().forward(boards, cache=True)
        logits = self.readout(states[-2])
        return (logits, states) if cache else logits


def held(*, shift=0, only_last=False, all_boards=False, ignore_after=False, first_hold_only=False):
    @torch.no_grad()
    def wrong(model, boards, holds, *, after=None):
        boards = torch.as_tensor(boards)
        state = model.digit(boards) + model.position.weight
        rows = slice(None) if all_boards else torch.arange(len(boards))
        for number, block in enumerate(model.blocks, start=1):
            state = block(state)
            if (after is None or number in after or ignore_after) and (not only_last or number == len(model.blocks)):
                for cells, states in holds[:1] if first_hold_only else holds:
                    value = states[number - shift]
                    state[rows, torch.as_tensor(cells)] = value
        return model.readout(state)

    return wrong


def changes_with(**change):
    def wrong(dominoes, wave, answers, seed=0):
        out = lesson.four_changes(dominoes, wave, answers, seed=seed)
        board, a, b, a_digit, b_digit = dominoes.T
        if change["kind"] == "swapped":
            out["same"], out["clash"] = out["clash"], out["same"]
        if change["kind"] == "peer":  # a stranger that is B's peer
            allowed = (wave[board] == 1) & lesson.sudoku_peers()[b]
            out["stranger"] = allowed.argmax(-1), b_digit
        if change["kind"] == "already":  # a stranger that says `b_digit` anyway
            allowed = (wave[board] == 1) & ~lesson.sudoku_peers()[b]
            out["stranger"] = np.where(allowed.any(-1), allowed.argmax(-1), -1), b_digit
        if change["kind"] == "first":  # always the first possible stranger
            allowed = (wave[board] == 1) & ~lesson.sudoku_peers()[b] & (answers[board] != b_digit[:, None])
            out["stranger"] = np.where(allowed.any(-1), allowed.argmax(-1), -1), b_digit
        if change["kind"] == "own":
            out["stranger"] = out["stranger"][0], a_digit
        if change["kind"] == "third":
            out["third"] = a, np.array([min({1, 2, 3, 4} - {x, y}) for x, y in zip(a_digit, b_digit)])
        if change["kind"] == "any":
            out["third"] = a, b_digit % 4 + 1
        return out

    return wrong


def fits_with(kind):
    def wrong(dominoes, boards, wave, answers, a_says, digit):
        board, a, b = dominoes[:, :3].T
        if kind == "A kept":
            a_says = answers[board, a]
        if kind == "A ignored":
            a_says = 0 * a_says
        if kind == "printed only":
            wave = 0 * wave
        if kind == "own digit":
            digit = answers[board, b]
        if kind == "all but wave 2":
            wave = np.where((wave > 0) & (wave != 2), 1, 0)
        if kind == "all filled":  # wave 2 as well, except for B
            wave = np.where(wave > 0, 1, 0)
            wave[board, b] = 2
        return lesson.only_fits_in_b(dominoes, boards, wave, answers, a_says, digit)

    return wrong


def middle_with(kind):
    def wrong(boards, chains, a_states, clean_states, seed=0):
        out = lesson.hold_the_middle(boards, chains, a_states, clean_states, seed=seed)
        board, a, b, c = chains[:, :4].T
        if kind == "A dropped":
            out["B held"] = out["B held"][1:]
        if kind == "C held":
            out["B held"] = [out["B held"][0], (c, clean_states[:, board, c])]
        if kind == "B again":
            out["other held"] = out["B held"]
        if kind == "row for board":
            out["B held"] = [out["B held"][0], (b, clean_states[:, np.arange(len(b)), b])]
        if kind == "printed":
            printed = (boards[board] != 0) & lesson.sudoku_peers()[c]
            other = printed.argmax(-1)
            out["other held"] = [out["B held"][0], (other, clean_states[:, board, other])]
        return out

    return wrong


WRONG = {
    "sudoku_peers": [
        lambda: ~np.eye(16, dtype=bool),
        lambda: lesson.peer_relations()[:2].any(0),
        lambda: lesson.peer_relations().any(0) | np.eye(16, dtype=bool),
        lambda: lesson.peer_relations().sum(0),
    ],
    "legal_candidates": [first_board_for_all, candidates_everywhere, *(candidates_from(k) for k in range(3))],
    "solve_in_waves": [one_at_a_time, waves_from_zero, waves_in_place],
    "find_dominoes": [
        dominoes_with(informants=1),
        dominoes_with(second=False),
        dominoes_with(columns=[0, 2, 1, 3, 4]),
        dominoes_with(columns=[0, 1, 2, 4, 3]),
        dominoes_without_wave_1,
    ],
    "sudoku_transformer": [NoPositions, ForgetsLastState, SkipsABlock],
    "blank_cross_entropy": [
        lambda logits, boards, answers: F.cross_entropy(logits.flatten(0, 1), answers.flatten() - 1),
        lambda logits, boards, answers: F.cross_entropy(logits[boards != 0], answers[boards != 0] - 1),
        lambda logits, boards, answers: torch.stack(
            [F.cross_entropy(x[b == 0], a[b == 0] - 1) for x, b, a in zip(logits, boards, answers) if (b == 0).any()]
        ).mean(),
        lambda logits, boards, answers: F.cross_entropy(logits[boards == 0], answers[boards == 0] % 4),
    ],
    "early_answers": [
        lambda model, states: states.argmax(-1).numpy() + 1,
        lambda model, states: model.readout(states).argmax(-1).numpy(),
        lambda model, states: np.repeat(model.readout(states[-1:]).argmax(-1).numpy() + 1, len(states), axis=0),
    ],
    "run_held": [
        held(shift=1),
        held(only_last=True),
        held(all_boards=True),
        held(ignore_after=True),
        held(first_hold_only=True),
        lambda model, boards, holds, *, after=None: model(torch.as_tensor(boards)),
    ],
    "four_changes": [changes_with(kind=kind) for kind in ("swapped", "peer", "already", "first", "own", "third", "any")],
    "only_fits_in_b": [fits_with(kind) for kind in ("A kept", "printed only", "all filled", "all but wave 2", "own digit", "A ignored")],
    "hold_the_middle": [middle_with(kind) for kind in ("A dropped", "C held", "B again", "row for board", "printed")],
    "lattice_deduction": [
        lambda board: np.array(board),
        lambda board: lesson.solve_in_waves(np.asarray(board).reshape(1, -1)[:, :16])[0].reshape(4, 4),
    ],
}


@pytest.mark.parametrize("name, number", [(name, number) for name, wrong in WRONG.items() for number in range(len(wrong))])
def test_exercise_rejects_wrong_solution(name, number):
    with pytest.raises(AssertionError):
        check(name, WRONG[name][number])


# ---------- the experiment's building blocks ----------


@pytest.fixture(scope="module")
def data():
    grids = lesson.solution_grids()
    train, val, test = lesson.split_grids(grids)
    boards, answers = lesson.sample_puzzles(test, grids, per_grid=64, seed=11)
    return grids, (train, val, test), boards, answers


def test_grids_split_and_unique_puzzles(data):
    grids, splits, boards, answers = data
    assert grids.shape == (288, 16) and len({tuple(row) for row in grids}) == 288
    for grid in grids.reshape(-1, 4, 4):
        boxes = [grid[r : r + 2, c : c + 2].ravel() for r in (0, 2) for c in (0, 2)]
        assert all(set(unit) == {1, 2, 3, 4} for unit in (*grid, *grid.T, *boxes))
    assert tuple(map(len, splits)) == (192, 48, 48)
    assert len({tuple(row) for row in np.concatenate(splits)}) == 288
    assert len({tuple(row) for row in boards}) == len(boards) == 48 * 64
    assert ((boards != 0).sum(-1) == 6).all()
    for board, answer in zip(boards[::50], answers[::50]):
        fits = grids[(grids[:, board != 0] == board[board != 0]).all(-1)]
        np.testing.assert_array_equal(fits, [answer])


def test_waves_solve_every_puzzle_without_training(data):
    _, _, boards, answers = data
    filled, wave = lesson.solve_in_waves(boards)
    np.testing.assert_array_equal(filled, answers)
    np.testing.assert_array_equal(wave == 0, boards != 0)


def test_opening_board_is_a_chain_from_a_test_grid(data):
    _, (_, _, test), _, _ = data
    board = exercise_tests.OPENING[None]
    filled, wave = lesson.solve_in_waves(board)
    assert (test == filled).all(-1).any()
    assert wave[0, [4, 8, 10]].tolist() == [1, 2, 3]
    assert (0, 4, 8, 10, 3, 1) in {tuple(row) for row in lesson.find_chains(board, filled).tolist()}
    # The introduction's reasons: A has one candidate, B and C have 1 and 3.
    candidates = lesson.legal_candidates(board)[0]
    assert [(np.flatnonzero(candidates[cell]) + 1).tolist() for cell in (4, 8, 10)] == [[3], [1, 3], [1, 3]]


def test_chains_have_the_promised_structure(data):
    _, _, boards, answers = data
    chains = lesson.find_chains(boards, answers)
    peers = lesson.sudoku_peers()
    candidates = lesson.legal_candidates(boards)
    _, wave = lesson.solve_in_waves(boards)
    assert len(chains) > 30
    for board, a, b, c, a_digit, b_digit in chains:
        assert peers[a, b] and peers[b, c] and not peers[a, c]
        assert wave[board, [a, b, c]].tolist() == [1, 2, 3]
        assert answers[board, [a, b, c]].tolist() == [a_digit, b_digit, a_digit]
        for cell in (b, c):
            assert set(np.flatnonzero(candidates[board, cell]) + 1) == {a_digit, b_digit}


def test_second_reason_is_a_proof_from_the_printed_digits(data):
    grids, _, boards, answers = data
    marked = lesson.second_reason(boards, answers)
    assert not marked[boards != 0].any()
    pairs = lesson.find_dominoes(boards, answers, second=True)
    assert len(pairs) > 50 and marked[pairs[:, 0], pairs[:, 2]].all()
    assert not marked[tuple(lesson.find_dominoes(boards, answers)[:, [0, 2]].T)].any()


def test_a_freed_digit_is_forced_into_b_only_by_the_rules(data):
    """If the rules demand A's old digit at B, no correct filling of the seen board can put it elsewhere in all three units."""
    _, _, boards, answers = data
    _, wave = lesson.solve_in_waves(boards)
    dominoes = lesson.find_dominoes(boards, answers)
    blank = np.zeros(len(dominoes), dtype=int)
    own = lesson.only_fits_in_b(dominoes, boards, wave, answers, blank, dominoes[:, 4])
    assert 0.3 < own.mean() < 0.6, "Almost half of the pairs have a proof that needs the other wave-1 digits."
    # On the opening board B needs A, and a third digit in A leaves B free. The answer table of Part 4 relies on this.
    board = exercise_tests.OPENING[None]
    answer, wave = lesson.solve_in_waves(board)
    pair = np.array([[0, 4, 8, 3, 1]])
    assert not lesson.only_fits_in_b(pair, board, wave, answer, np.array([0]), np.array([1]))[0]
    for third in (2, 4):
        assert not lesson.only_fits_in_b(pair, board, wave, answer, np.array([third]), np.array([3]))[0]


def test_hiding_a_cell_blocks_only_that_view():
    """The quiz's cut: with one block, only the reader can change."""
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(3)
        model = lesson.SudokuTransformer(width=16, blocks=1).eval()
        boards = torch.as_tensor(exercise_tests.OPENING[None])
        visible = torch.ones(1, 16, 16, dtype=torch.bool)
        visible[0, 8, 4] = False
        state = model.digit(boards) + model.position.weight
        changed = (model.blocks[0](state, visible) - model.blocks[0](state)).abs().sum(-1)[0] > 1e-6
        assert changed.nonzero().ravel().tolist() == [8]


def test_donor_states_come_from_the_right_cell_and_digit():
    boards = np.stack([exercise_tests.OPENING, exercise_tests.OPENING, exercise_tests.OPENING])
    answers = np.repeat(exercise_tests.OPENING_ANSWER[None], 3, axis=0)
    says = answers.copy()
    says[0, 4] = 1  # this network run got A wrong, so it can't be a donor
    states = torch.arange(3.0)[None, :, None, None].expand(5, 3, 16, 2) + 10 * torch.arange(16.0)[None, None, :, None]
    chosen = lesson.donor_states((boards, answers, says, states), np.full(30, 4), np.full(30, 3))
    assert chosen.shape == (5, 30, 2)
    assert set(chosen.unique().tolist()) == {41.0, 42.0}


def test_interval_draws_grids_not_boards():
    boards = np.arange(512)
    hits = boards < 256  # one grid always, the other never: resampling grids must give a wide interval
    share, low, high = lesson.share_with_interval(hits, boards, per_grid=256)
    assert share == 50 and low == 0 and high == 100
