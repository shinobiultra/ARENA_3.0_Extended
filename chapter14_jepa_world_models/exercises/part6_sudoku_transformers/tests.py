"""Small worked boards and tensor oracles for the Sudoku exercises."""

import numpy as np
import torch as t


ANSWER = np.array([[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]])
ONE_BLANK = ANSWER.copy()
ONE_BLANK[0, 1] = 0


def passed(name):
    print(f"All tests in `{name}` passed!")


def test_sudoku_peers(fn):
    peers = fn()
    assert peers.dtype == bool and peers.shape == (16, 16)
    assert set(np.flatnonzero(peers[0])) == {1, 2, 3, 4, 5, 8, 12}
    assert (peers.sum(-1) == 7).all()
    assert np.array_equal(peers, peers.T)
    assert not np.diag(peers).any()
    passed("test_sudoku_peers")


def test_clue_tokens(fn):
    boards = np.zeros((2, 4, 4), dtype=int)
    boards[0, 0, 0] = 3
    code = fn(boards)
    assert code.shape == (2, 16, 4)
    t.testing.assert_close(code[0, 0], t.tensor([0.0, 0.0, 1.0, 0.0]))
    assert code.sum().item() == 1
    passed("test_clue_tokens")


def test_legal_candidates(fn):
    candidates = fn(ONE_BLANK)
    assert candidates.shape == (16, 4) and candidates.sum() == 1
    assert candidates[1, 1]
    board = np.zeros((4, 4), dtype=int)
    board[1, 1] = 3
    assert fn(board)[0].tolist() == [True, True, False, True]
    assert fn(np.stack([ONE_BLANK, ANSWER])).shape == (2, 16, 4)
    passed("test_legal_candidates")


def test_valid_partial(fn):
    assert fn(ONE_BLANK)
    board = np.zeros((4, 4), dtype=int)
    board[0, 0] = board[1, 1] = 1
    assert not fn(board), "Box-only repeats must fail."
    assert not fn(np.full((4, 4), 5))
    assert not fn(np.full((4, 4), 1.5))
    passed("test_valid_partial")


def test_solve_exact(fn):
    np.testing.assert_array_equal(fn(ONE_BLANK), ANSWER)
    board = np.zeros((4, 4), dtype=int)
    board[0] = [1, 2, 3, 0]
    board[1, 3] = 4
    assert fn(board) is None, "A locally valid board can have no exact completion."
    passed("test_solve_exact")


def test_peer_attention(fn):
    mask = np.roll(np.eye(16, dtype=bool), 1, axis=1)
    clues = t.arange(64, dtype=t.float32).reshape(16, 4)
    counts, weights = fn(clues, mask)
    t.testing.assert_close(counts, clues.roll(-1, 0))
    t.testing.assert_close(weights.sum(-1), t.ones(16))
    assert t.all(weights[~t.from_numpy(mask)] == 0)
    passed("test_peer_attention")


def test_train_candidate_head(fn):
    targets = t.eye(4)[None]
    counts = 1 - targets
    head, loss = fn(counts, targets, t.ones((1, 4), dtype=t.bool), steps=60)
    assert len(loss) == 60 and loss[-1] < 0.2 * loss[0]
    assert t.equal(head(counts) > 0, targets.bool())
    passed("test_train_candidate_head")


def test_naked_single_move(fn):
    partial = np.zeros((4, 4), dtype=int)
    candidates = np.zeros((16, 4), dtype=bool)
    candidates[5, 2] = candidates[7, 0] = True
    assert fn(candidates, partial) == (5, 3)
    partial.flat[5] = 2
    assert fn(candidates, partial) == (7, 1)
    candidates[7, 1] = True
    assert fn(candidates, partial) is None
    passed("test_naked_single_move")


def test_solve_by_head(fn):
    head = t.nn.Linear(4, 4)
    with t.no_grad():
        head.weight.copy_(-t.eye(4))
        head.bias.fill_(0.5)
    np.testing.assert_array_equal(fn(ONE_BLANK, head)[0], ANSWER.ravel())
    with t.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    np.testing.assert_array_equal(fn(ONE_BLANK, head)[0], ONE_BLANK.ravel())
    passed("test_solve_by_head")


def test_sudoku_transformer(cls):
    t.manual_seed(7)
    model = cls(width=16)
    with t.no_grad():
        board = t.zeros(2, 16, dtype=t.long)
        logits, states, attention = model(board, cache=True)
        assert logits.shape == (2, 16, 4) and len(states) == 5 and len(attention) == 4
        assert t.all(attention[0] > 0)
        t.testing.assert_close(logits, model.resume(states[2], 2))
        t.testing.assert_close(logits, model(board))
    passed("test_sudoku_transformer")


def test_blank_cross_entropy(fn):
    logits = t.tensor([[[0.0] * 4, [20.0, 0.0, 0.0, 0.0]]], requires_grad=True)
    loss = fn(logits, t.tensor([[0, 2]]), t.tensor([[1, 2]]))
    t.testing.assert_close(loss, t.tensor(np.log(4), dtype=t.float32))
    loss.backward()
    t.testing.assert_close(logits.grad[0, 1], t.zeros(4))
    t.testing.assert_close(logits.grad[0, 0], t.tensor([-0.75, 0.25, 0.25, 0.25]))
    passed("test_blank_cross_entropy")


def test_peer_attention_mass(fn):
    weights = t.zeros((2, 16, 16))
    weights[0].fill_diagonal_(1)
    weights[1, :, :] = t.eye(16).roll(1, dims=1)
    mask = np.roll(np.eye(16, dtype=bool), 1, axis=1)
    t.testing.assert_close(fn(weights, mask), t.tensor([0.0, 1.0]))
    passed("test_peer_attention_mass")


def test_candidate_probe(fn):
    acts = t.randn((2, 64, 1, 4), generator=t.Generator().manual_seed(7))
    blanks = t.ones((64, 1), dtype=t.bool)
    targets = acts[0] > 0
    weight, bias = fn(acts, targets, blanks)
    logits = acts[0] @ weight[0] + bias[0]
    assert ((logits > 0) == targets).float().mean() > 0.95
    misleading = acts[1] @ weight[0] + bias[0]
    assert ((misleading > 0) == targets).float().mean() < 0.65
    passed("test_candidate_probe")


def test_patch_candidate_state(fn):
    state = t.ones(2, 16, 4)
    weight = 2 * t.eye(4)
    batch, cell, digit = t.tensor([0, 1]), t.tensor([0, 2]), t.tensor([3, 1])
    kwargs = {"batch": batch, "cell": cell, "digit": digit, "strength": 4.0}
    edited = fn(state, weight, **kwargs)
    expected = state.clone()
    expected[0, 0, 2] = expected[1, 2, 0] = -1
    t.testing.assert_close(edited, expected)
    random = fn(state, weight, **kwargs, control="random")
    t.testing.assert_close((edited - state).norm(dim=-1), (random - state).norm(dim=-1))
    displaced = fn(state, weight, **kwargs, control="nonpeer")
    assert t.nonzero((displaced - state).norm(dim=-1)).tolist() == [[0, 10], [1, 8]]
    passed("test_patch_candidate_state")


def test_candidate_agreement(fn):
    clean = t.tensor([2, 2, 2])
    edited = t.tensor([1, 3, 2])
    goal = t.tensor([1, 1, 1])
    options = t.tensor([[True, True, False, False]] * 3)
    flips, legality = fn(clean, edited, goal, options)
    assert flips.tolist() == [True, False, False]
    assert legality.tolist() == [True, False, True]
    passed("test_candidate_agreement")


def test_lattice_deduction(fn):
    np.testing.assert_array_equal(fn(ONE_BLANK), ANSWER)
    np.testing.assert_array_equal(fn(np.zeros((9, 9), dtype=int)), np.zeros((9, 9), dtype=int))
    conflict = ONE_BLANK.copy()
    conflict[0, 1] = 1
    try:
        fn(conflict)
    except ValueError:
        pass
    else:
        raise AssertionError("Conflicting clues must fail.")
    passed("test_lattice_deduction")
