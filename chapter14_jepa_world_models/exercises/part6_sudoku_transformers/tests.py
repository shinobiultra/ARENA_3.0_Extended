"""Small worked boards and independent checks for the Sudoku exercises."""

import numpy as np
import torch as t

ANSWER = np.array([[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]])
ONE_BLANK = ANSWER.copy()
ONE_BLANK[0, 1] = 0
# The board of the introduction. A = 4, B = 8, C = 10.
OPENING = np.array([4, 1, 2, 0, 0, 2, 4, 0, 0, 0, 0, 2, 0, 0, 0, 0])
OPENING_ANSWER = np.array([4, 1, 2, 3, 3, 2, 4, 1, 1, 4, 3, 2, 2, 3, 1, 4])
OPENING_WAVE = np.array([0, 0, 0, 1, 1, 0, 0, 2, 2, 4, 3, 0, 3, 4, 4, 3])


def passed(name):
    print(f"All tests in `{name}` passed!")


def linked(i, j):
    """Whether two cells share a row, a column or a box, written without the lesson's tables."""
    return i != j and (i // 4 == j // 4 or i % 4 == j % 4 or (i // 8 == j // 8 and i % 4 // 2 == j % 4 // 2))


def options(board, cell):
    """Candidates of one blank by direct checking."""
    return [d for d in range(1, 5) if not any(linked(cell, j) and board[j] == d for j in range(16))]


def random_boards(n, seed=0, clues=7):
    """Boards made by hiding cells of relabelled, transposed copies of one grid."""
    rng = np.random.default_rng(seed)
    grids = []
    for _ in range(n):
        grid = ANSWER.T if rng.random() < 0.5 else ANSWER
        grid = np.append(0, rng.permutation(4) + 1)[grid]
        if rng.random() < 0.5:
            grid = grid[[1, 0, 2, 3]]
        if rng.random() < 0.5:
            grid = grid[:, [0, 1, 3, 2]]
        grids.append(grid.ravel())
    answers = np.array(grids)
    boards = answers.copy()
    for board in boards:
        board[rng.choice(16, 16 - clues, replace=False)] = 0
    return boards, answers


def test_sudoku_peers(fn):
    peers = np.asarray(fn())
    assert peers.shape == (16, 16) and peers.dtype == bool, "Return a Boolean array of shape (16, 16)."
    assert not np.diag(peers).any(), "A cell isn't its own peer."
    expected = np.array([[linked(i, j) for j in range(16)] for i in range(16)])
    assert (peers.sum(-1) == 7).all(), f"Every cell has 7 peers, yours have {sorted(set(peers.sum(-1).tolist()))}."
    assert np.array_equal(peers, expected)
    passed("test_sudoku_peers")


def test_legal_candidates(fn):
    empty = np.zeros((1, 16), dtype=int)
    out = np.asarray(fn(empty))
    assert out.shape == (1, 16, 4) and out.dtype == bool, "Return a Boolean array of shape (n, 16, 4)."
    assert out.all(), "On an empty board every digit is possible everywhere."
    for name, cell in (("row", 3), ("column", 12), ("box", 5)):
        board = empty.copy()
        board[0, cell] = 3
        result = np.asarray(fn(board))[0]
        assert result[0].tolist() == [True, True, False, True], f"A 3 in the same {name} must rule out the 3 in cell 0."
        assert not result[cell].any(), "A printed cell has no candidates."
    far = empty.copy()
    far[0, 10] = 3
    assert np.asarray(fn(far))[0, 0].all(), "A 3 in a cell that is no peer rules nothing out."
    boards, _ = random_boards(20)
    expected = np.zeros((20, 16, 4), dtype=bool)
    for n, board in enumerate(boards):
        for cell in np.flatnonzero(board == 0):
            expected[n, cell, [d - 1 for d in options(board, cell)]] = True
    assert np.array_equal(np.asarray(fn(boards)), expected), "Wrong candidates on a batch of different boards."
    passed("test_legal_candidates")


def test_solve_in_waves(fn):
    given = np.stack([OPENING, ONE_BLANK.ravel(), np.zeros(16, dtype=int)])
    copy = given.copy()
    filled, wave = fn(given)
    assert np.array_equal(given, copy), "Don't change the boards you were given."
    assert filled.shape == wave.shape == (3, 16)
    assert np.array_equal(filled[0], OPENING_ANSWER), "The opening board isn't filled correctly."
    assert np.array_equal(wave[0], OPENING_WAVE), (
        f"Wrong waves on the opening board. All naked singles of a round fall together.\nexpected {OPENING_WAVE.tolist()}\n     got {np.asarray(wave[0]).tolist()}"
    )
    assert np.array_equal(filled[1], ANSWER.ravel()) and wave[1].tolist() == [0, 1] + [0] * 14
    assert not filled[2].any() and not wave[2].any(), "An empty board has no naked single: digits and waves stay 0."
    passed("test_solve_in_waves")


def slow_dominoes(boards, answers, informants, second):
    """The four conditions, spelled out one blank at a time."""
    rows = []
    for n, (board, answer) in enumerate(zip(boards, answers)):
        filled, wave = board.copy(), np.zeros(16, dtype=int)
        for number in (1, 2):
            falls = [cell for cell in range(16) if filled[cell] == 0 and len(options(filled, cell)) == 1]
            for cell, digit in [(cell, options(filled, cell)[0]) for cell in falls]:
                filled[cell], wave[cell] = digit, number
        for b in range(16):
            choice = options(board, b)
            if wave[b] != 2 or len(choice) != 2:
                continue
            b_digit = answer[b]
            a_digit = choice[0] if choice[1] == b_digit else choice[1]
            units = [[j for j in range(16) if j // 4 == b // 4], [j for j in range(16) if j % 4 == b % 4],
                     [j for j in range(16) if j // 8 == b // 8 and j % 4 // 2 == b % 4 // 2]]
            proof = any(all(j == b or board[j] != 0 or b_digit not in options(board, j) for j in unit) for unit in units)
            senders = [a for a in range(16) if linked(a, b) and wave[a] == 1 and answer[a] == a_digit]
            if proof == second and len(senders) == informants:
                rows.append((n, senders[0], b, a_digit, b_digit))
    return np.array(rows, dtype=int).reshape(-1, 5)


def test_find_dominoes(fn):
    found = np.asarray(fn(OPENING[None], OPENING_ANSWER[None]))
    assert found.ndim == 2 and found.shape[1] == 5, "Return an array with the columns board, A, B, a_digit, b_digit."
    assert (0, 4, 8, 3, 1) in {tuple(row) for row in found.tolist()}, "The pair from the introduction is missing."
    boards, answers = random_boards(400, seed=3)
    for options_ in ({}, {"second": True}, {"informants": 2}):
        expected = slow_dominoes(boards, answers, options_.get("informants", 1), options_.get("second", False))
        got = np.asarray(fn(boards, answers, **options_))
        assert len(expected) > 5
        assert got.shape == expected.shape and np.array_equal(got, expected), (
            f"With {options_ or 'the default settings'} you found {len(got)} pairs, there are {len(expected)}, "
            "or the rows or their order differ."
        )
    empty = np.asarray(fn(ANSWER.reshape(1, 16), ANSWER.reshape(1, 16)))
    assert empty.shape == (0, 5), "A board without pairs gives an array of shape (0, 5)."
    passed("test_find_dominoes")


def test_sudoku_transformer(cls):
    with t.random.fork_rng(devices=[]), t.no_grad():
        t.manual_seed(7)
        for blocks in (4, 2):
            model = cls(width=16, blocks=blocks)
            boards = t.stack([t.arange(16) % 5, t.arange(15, -1, -1) % 5, t.zeros(16, dtype=t.long)])
            logits, states = model(boards, cache=True)
            assert logits.shape == (3, 16, 4)
            assert t.is_tensor(states) and states.shape == (blocks + 1, 3, 16, 16), "states has shape (blocks + 1, batch, 16, width)."
            t.testing.assert_close(states[0], model.digit(boards) + model.position.weight)
            for number, block in enumerate(model.blocks):
                t.testing.assert_close(states[number + 1], block(states[number]))
            t.testing.assert_close(logits, model.readout(states[-1]))
            plain = model(boards)
            assert t.is_tensor(plain), "Without cache=True, return the logits only."
            t.testing.assert_close(logits, plain)
    passed("test_sudoku_transformer")


def test_blank_cross_entropy(fn):
    rng = t.Generator().manual_seed(1)
    logits = t.randn(3, 16, 4, generator=rng, requires_grad=True)
    boards = t.randint(0, 5, (3, 16), generator=rng)
    boards[0, :12] = 0  # boards with different numbers of blanks: average over cells, not over boards
    answers = t.where(boards == 0, t.randint(1, 5, (3, 16), generator=rng), boards)
    loss = fn(logits, boards, answers)
    by_hand = [-logits[n, c].log_softmax(-1)[answers[n, c] - 1] for n in range(3) for c in range(16) if boards[n, c] == 0]
    t.testing.assert_close(loss, t.stack(by_hand).mean())
    loss.backward()
    assert not logits.grad[boards != 0].any(), "Printed cells must not contribute."
    passed("test_blank_cross_entropy")


def test_early_answers(fn):
    class Toy:
        def readout(self, state):
            return -state  # the smallest entry wins, so taking argmax of the states themselves is wrong

    states = t.randn(3, 5, 16, 4, generator=t.Generator().manual_seed(2))
    digits = fn(Toy(), states)
    assert isinstance(digits, np.ndarray) and digits.shape == (3, 5, 16), "Return a NumPy array of shape (blocks + 1, n, 16)."
    assert np.array_equal(digits, states.numpy().argmin(-1) + 1), "Apply the readout to every state and return digits from 1 to 4."
    passed("test_early_answers")


def test_run_held(fn, cls):
    with t.random.fork_rng(devices=[]), t.no_grad():
        t.manual_seed(5)
        model = cls(width=16, blocks=3).eval()
        boards = np.stack([OPENING, ONE_BLANK.ravel(), np.zeros(16, dtype=int), OPENING[::-1]])
        logits, states = model(t.as_tensor(boards), cache=True)
        t.testing.assert_close(fn(model, boards, []), logits, msg="With nothing held, this is the normal forward pass.")
        first, second = np.array([4, 1, 0, 9]), np.array([8, 2, 15, 3])
        own = states[:, t.arange(4), t.as_tensor(first)]
        t.testing.assert_close(fn(model, boards, [(first, own)]), logits, msg="Holding a cell at its own states changes nothing.")
        foreign, other = t.randn(4, 4, 16), t.randn(4, 4, 16)
        keep = foreign.clone()
        for after in (None, (2,), (1, 3)):
            got = fn(model, boards, [(first, foreign), (second, other)], after=after)
            for n in range(4):  # the same thing, one board at a time
                state = model.digit(t.as_tensor(boards[n:n+1])) + model.position.weight
                for number, block in enumerate(model.blocks, start=1):
                    state = block(state)
                    if after is None or number in after:
                        state[0, first[n]], state[0, second[n]] = foreign[number, n], other[number, n]
                t.testing.assert_close(got[n], model.readout(state)[0], msg=lambda m, after=after: f"Wrong result with after={after}.\n{m}")
        assert t.equal(foreign, keep), "Don't change the states you were given."
    passed("test_run_held")


def test_four_changes(fn):
    boards, answers = random_boards(1200, seed=4)
    dominoes = slow_dominoes(boards, answers, 1, False)
    wave = np.zeros_like(boards)
    for n, board in enumerate(boards):
        for cell in np.flatnonzero(board == 0):
            wave[n, cell] = 1 if len(options(board, cell)) == 1 else 2
    out = fn(dominoes, wave, answers)
    assert set(out) == {"same", "clash", "third", "stranger"}, "Use the keys same, clash, third and stranger."
    out = {name: (np.asarray(cells), np.asarray(digits)) for name, (cells, digits) in out.items()}
    for name, pair in out.items():
        assert all(x.shape == (len(dominoes),) for x in pair), f"{name}: one cell and one digit per domino."
    for name in ("same", "clash", "third"):
        assert np.array_equal(out[name][0], dominoes[:, 1]), f"{name}: the changed cell is A."
    assert np.array_equal(out["same"][1], dominoes[:, 3]), "same: A keeps saying its own digit. Which column is that?"
    assert np.array_equal(out["clash"][1], dominoes[:, 4]), "clash: A says B's answer."
    assert np.array_equal(out["stranger"][1], dominoes[:, 4]), "stranger: the message is the same as in `clash`."
    third = out["third"][1]
    assert np.isin(third, (1, 2, 3, 4)).all() and (third != dominoes[:, 3]).all() and (third != dominoes[:, 4]).all(), (
        "third: a digit that is neither of B's two candidates."
    )
    some = 0
    for (board, _, b, _, b_digit), cell in zip(dominoes, out["stranger"][0]):
        allowed = [c for c in range(16) if wave[board, c] == 1 and not linked(c, b) and c != b and answers[board, c] != b_digit]
        assert cell in (allowed or [-1]), "stranger: a wave-1 blank that is no peer of B and doesn't say `b_digit` yet, or -1."
        some += bool(allowed)
    assert 5 < some < len(dominoes)
    again = fn(dominoes, wave, answers, seed=1)
    assert (np.asarray(again["third"][1]) != third).any(), "third: draw one of the two digits with `rng`, don't always take the same one."
    assert (np.asarray(again["stranger"][0]) != out["stranger"][0]).any(), "stranger: draw one of the possible cells with `rng`, don't always take the same one."
    passed("test_four_changes")


def slow_only_fits_in_b(dominoes, boards, wave, answers, a_says, digit):
    """Look at the blanks of B's row, column and box one by one."""
    found = []
    for (n, a, b, *_), said, wanted in zip(dominoes, a_says, digit):
        seen = [answers[n, cell] if wave[n, cell] == 1 else boards[n, cell] for cell in range(16)]
        seen[a] = said
        units = [[j for j in range(16) if j // 4 == b // 4], [j for j in range(16) if j % 4 == b % 4],
                 [j for j in range(16) if j // 8 == b // 8 and j % 4 // 2 == b % 4 // 2]]
        found.append(any(all(j == b or seen[j] != 0 or wanted not in options(seen, j) for j in unit) for unit in units))
    return np.array(found)


def test_only_fits_in_b(fn):
    boards, answers = random_boards(1500, seed=5, clues=6)
    dominoes = slow_dominoes(boards, answers, 1, False)
    wave = np.zeros_like(boards)
    for n in np.unique(dominoes[:, 0]):  # all waves, because on the lesson's boards some blanks fall in wave 3 or later
        seen = boards[n].copy()
        for number in range(1, 17):
            falls = [cell for cell in range(16) if seen[cell] == 0 and len(options(seen, cell)) == 1]
            seen[falls], wave[n, falls] = answers[n, falls], number
    assert wave.max() > 2
    third = np.array([min({1, 2, 3, 4} - set(pair)) for pair in dominoes[:, 3:].tolist()])
    keep = boards.copy(), wave.copy(), answers.copy()
    for name, a_says, digit in (("A blank, B's digit", 0 * third, dominoes[:, 4]), ("A says a third digit, A's old digit", third, dominoes[:, 3])):
        expected = slow_only_fits_in_b(dominoes, boards, wave, answers, a_says, digit)
        assert 5 < expected.sum() < len(expected) - 5
        got = np.asarray(fn(dominoes, boards, wave, answers, a_says, digit))
        assert got.shape == expected.shape, f"Return one Boolean per domino, shape {expected.shape}, not {got.shape}."
        assert np.array_equal(got, expected), (
            f"{name}: you mark {int(got.sum())} of {len(got)} pairs, it should be {expected.sum()}. Which blanks are filled when it's B's turn? What does A show?"
        )
    assert all(np.array_equal(old, new) for old, new in zip(keep, (boards, wave, answers))), "Don't change the arrays you were given."
    passed("test_only_fits_in_b")


def test_hold_the_middle(fn):
    boards = np.stack([ONE_BLANK.ravel(), OPENING, OPENING])
    chains = np.array([[1, 4, 8, 10, 3, 1], [2, 4, 8, 10, 3, 1]])
    rng = t.Generator().manual_seed(6)
    a_states, clean = t.randn(3, 2, 8, generator=rng), t.randn(3, 3, 16, 8, generator=rng)
    seen = set()
    for seed in range(12):
        out = fn(boards, chains, a_states, clean, seed=seed)
        assert set(out) == {"A changed", "B held", "other held"}
        assert [len(out[name]) for name in ("A changed", "B held", "other held")] == [1, 2, 2], "Hold one cell, then two, then two."
        for name, holds in out.items():
            matches = [i for i, (cells, states) in enumerate(holds) if np.array_equal(np.asarray(cells), chains[:, 1])]
            assert len(matches) == 1, f"{name}: A must be held exactly once."
            t.testing.assert_close(holds[matches[0]][1], a_states, msg=f"{name}: A is held at a_states.")
            for i, (cells, states) in enumerate(holds):
                if i == matches[0]:
                    continue
                cells = np.asarray(cells)
                for n, cell in enumerate(cells):
                    t.testing.assert_close(states[:, n], clean[:, chains[n, 0], cell], msg=f"{name}: use the clean states of the right board and cell.")
                    if name == "B held":
                        assert cell == chains[n, 2], "B held: the second cell is B."
                    else:
                        assert cell not in (4, 8, 10) and linked(cell, 10) and OPENING[cell] == 0, "other held: a blank peer of C that is neither A nor B."
                        seen.add(int(cell))
    assert len(seen) > 1, "other held: draw the cell with `rng`."
    passed("test_hold_the_middle")


def test_lattice_deduction(fn):
    np.testing.assert_array_equal(fn(ONE_BLANK), ANSWER)
    np.testing.assert_array_equal(fn(OPENING.reshape(4, 4)), OPENING_ANSWER.reshape(4, 4))
    np.testing.assert_array_equal(fn(np.zeros((9, 9), dtype=int)), np.zeros((9, 9), dtype=int))
    big = np.array([[(3 * (row % 3) + row // 3 + col) % 9 + 1 for col in range(9)] for row in range(9)])
    holes = big.copy()
    holes[[0, 4, 8, 2], [0, 4, 8, 7]] = 0
    np.testing.assert_array_equal(fn(holes), big)
    conflict = ONE_BLANK.copy()
    conflict[0, 1] = 1
    stuck = np.zeros((4, 4), dtype=int)
    stuck[0], stuck[1, 3] = [1, 2, 3, 0], 4
    for board, reason in ((conflict, "Conflicting digits"), (stuck, "A blank without candidates")):
        try:
            fn(board)
        except ValueError:
            continue
        raise AssertionError(f"{reason} must raise a ValueError.")
    passed("test_lattice_deduction")
