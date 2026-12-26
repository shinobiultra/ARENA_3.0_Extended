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
        board = t.stack([t.arange(16) % 5, t.arange(15, -1, -1) % 5])
        logits, states, attention = model(board, cache=True)
        t.testing.assert_close(states[0], model.digit(board) + model.position.weight)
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
    rng = t.Generator().manual_seed(7)
    acts = t.randn((2, 256, 1, 4), generator=rng)
    blank = t.ones((256, 1), dtype=t.bool)
    targets = acts[0] > 0
    held = t.randn((2, 256, 1, 4), generator=rng)
    held_targets = held[0] > 0
    weight, bias = fn(acts, targets, blank, lr=0.025, steps=180)
    correct = ((held[0] @ weight[0] + bias[0] > 0) == held_targets).float().mean()
    assert correct > 0.95
    misleading = held[1] @ weight[0] + bias[0]
    assert ((misleading > 0) == held_targets).float().mean() < 0.65
    shuffled_accuracies = []
    for seed in range(149, 156):
        shuffled_weight, shuffled_bias = fn(
            acts, targets, blank, shuffle=True, seed=seed, lr=0.025, steps=180
        )
        shuffled = held[0] @ shuffled_weight[0] + shuffled_bias[0]
        shuffled_accuracies.append(((shuffled > 0) == held_targets).float().mean())
    accuracy = t.stack(shuffled_accuracies).mean()
    assert 0.40 < accuracy < 0.60, "Shuffled fits should average near chance on fresh data."

    # Replay three independent 4-output readers with Adam. Pin the LR and update count
    # because the quiz compares nearby accuracies, including a change in the best layer.
    fast_weight, fast_bias = fn(acts, targets, blank, lr=0.017, steps=3)
    parallels = t.nn.ModuleList([t.nn.Linear(4, 4) for _ in range(len(acts))])
    with t.no_grad():
        for reader in parallels:
            reader.weight.zero_()
            reader.bias.zero_()
    adam = t.optim.Adam(parallels.parameters(), lr=0.017)
    for _ in range(3):
        adam.zero_grad()
        stacked = t.stack([reader(layer[:, 0]) for reader, layer in zip(parallels, acts, strict=True)])
        labels = targets[:, 0].float().expand_as(stacked)
        t.nn.functional.binary_cross_entropy_with_logits(stacked, labels).backward()
        adam.step()
    t.testing.assert_close(fast_weight, t.stack([reader.weight.T for reader in parallels]).detach())
    t.testing.assert_close(fast_bias, t.stack([reader.bias for reader in parallels]).detach())
    passed("test_candidate_probe")


def test_edit_cases(fn):
    board = np.array([[1, 2, 0, 0], [3, 4, 0, 0], [2, 1, 0, 0], [4, 3, 0, 0]]).ravel()
    invalid = t.tensor([1] * 4 + [3] * 4 + [1] * 4 + [3] * 4)
    predicted = invalid.repeat(2, 1)
    predicted[0, [2, 3, 6]] = t.tensor([3, 4, 2])
    predicted[1, 2] = 4
    logits = t.nn.functional.one_hot(predicted - 1, num_classes=4).float()
    boards = np.stack([board, board])
    batch, cell, old, target, candidates = fn(boards, logits)
    assert (batch.tolist(), cell.tolist(), old.tolist(), target.tolist()) == ([0, 1], [2, 2], [3, 4], [4, 3])
    assert candidates.tolist() == [[False, False, True, True]] * 2
    batch, cell, old, target, _ = fn(boards, logits, count=2)
    assert (batch.tolist(), cell.tolist(), old.tolist(), target.tolist()) == ([0, 0], [2, 3], [3, 4], [4, 3])
    empty = fn(boards, t.nn.functional.one_hot(invalid.repeat(2, 1) - 1, num_classes=4).float())
    assert [value.numel() for value in empty] == [0] * 5
    passed("test_edit_cases")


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
    selected = (edited - state)[batch, cell]
    random_delta = (random - state)[batch, cell]
    cosine = t.nn.functional.cosine_similarity(selected, random_delta, dim=-1)
    assert (cosine.abs() < 0.99).all(), "A random control must differ in direction as well as being norm-matched."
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
