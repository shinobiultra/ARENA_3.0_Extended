"""Public seams of the Sudoku lesson tested against small independent oracles."""

import importlib

import numpy as np
import pytest
import torch

MODULE = "chapter14_jepa_world_models.exercises.part6_sudoku_transformers"
lesson = importlib.import_module(MODULE + ".solutions")
exercise_tests = importlib.import_module(MODULE + ".tests")


@pytest.mark.parametrize(
    "name",
    [
        "sudoku_peers",
        "clue_tokens",
        "legal_candidates",
        "valid_partial",
        "solve_exact",
        "peer_attention",
        "train_candidate_head",
        "naked_single_move",
        "solve_by_head",
        "sudoku_transformer",
        "blank_cross_entropy",
        "peer_attention_mass",
        "candidate_probe",
        "patch_candidate_state",
        "edit_cases",
        "candidate_agreement",
        "lattice_deduction",
    ],
)
def test_exercise_accepts_reference_solution(name):
    function = "SudokuTransformer" if name == "sudoku_transformer" else name
    with torch.random.fork_rng(devices=[]):
        getattr(exercise_tests, "test_" + name)(getattr(lesson, function))


@pytest.mark.parametrize(
    "name,wrong",
    [
        ("peer_attention_mass", lambda weights, mask: torch.ones(len(weights))),
        ("patch_candidate_state", lambda state, weight, **kwargs: state.clone()),
        (
            "candidate_agreement",
            lambda clean, edited, goal, options: (edited != clean, edited == goal),
        ),
        ("sudoku_peers", lambda: ~np.eye(16, dtype=bool)),
    ],
)
def test_exercise_rejects_misleading_solution(name, wrong):
    with pytest.raises(AssertionError):
        getattr(exercise_tests, "test_" + name)(wrong)


def test_solution_split_and_unique_puzzles():
    grids = lesson.solution_grids()
    assert grids.shape == (288, 16)
    assert len({tuple(row) for row in grids}) == 288
    for grid in grids.reshape(-1, 4, 4):
        assert all(set(unit) == {1, 2, 3, 4} for unit in (*grid, *grid.T))
        for row in (0, 2):
            for col in (0, 2):
                assert set(grid[row : row + 2, col : col + 2].flat) == {1, 2, 3, 4}
    train, dev, test = lesson.split_grids(grids, seed=146)
    assert tuple(map(len, (train, dev, test))) == (192, 48, 48)
    assert len({tuple(row) for row in np.concatenate((train, dev, test))}) == 288
    puzzles, answers = lesson.sample_puzzles(test[:2], grids, clues=8, per_grid=4, seed=123)
    assert puzzles.shape == answers.shape == (8, 16)
    assert len({tuple(row) for row in puzzles}) == len(puzzles)
    for puzzle, answer in zip(puzzles, answers):
        shown = puzzle != 0
        assert shown.sum() == 8
        matches = grids[(grids[:, shown] == puzzle[shown]).all(axis=1)]
        np.testing.assert_array_equal(matches, [answer])


def test_transformer_default_connectivity_and_cache_round_trip():
    model = lesson.SudokuTransformer(width=16).eval()
    board = torch.zeros(2, 16, dtype=torch.long)
    with torch.no_grad():
        clean, states, attention = model(board, cache=True)
        assert clean.shape == (2, 16, 4)
        assert len(states) == 5 and len(attention) == 4
        torch.testing.assert_close(attention[0].sum(-1), torch.ones(2, 4, 16))
        assert torch.all(attention[0] > 0)  # all pairs including a distant non-peer
        resumed = model.resume(states[2], layer=2)
        torch.testing.assert_close(clean, resumed)


def test_paired_sham_never_writes_to_either_target_or_its_peers():
    # A shift by two rows and two columns alone would swap 2 and 8.
    pairs = torch.combinations(torch.arange(16))
    batch = torch.arange(len(pairs)).repeat_interleave(2)
    cell = pairs.flatten()
    locations = lesson.control_cells(batch, cell).view(-1, 2)
    assert (locations[:, 0] != locations[:, 1]).all()
    for target, destination in zip(pairs.tolist(), locations.tolist(), strict=True):
        assert set(target).isdisjoint(destination)
        for a in target:
            for b in destination:
                assert a // 4 != b // 4 and a % 4 != b % 4
                assert (a // 8, a % 4 // 2) != (b // 8, b % 4 // 2)
    state = torch.zeros(len(pairs), 16, 4)
    changed = lesson.patch_candidate_state(
        state, torch.eye(4), batch=batch, cell=cell, digit=torch.ones_like(cell), control="nonpeer"
    )
    assert not changed[batch, cell].any()
    assert (changed.ne(0).sum((1, 2)) == 2).all()


class NoPositions(lesson.SudokuTransformer):
    def forward(self, board, *, cache=False):
        weight = self.position.weight.detach().clone()
        try:
            self.position.weight.zero_()
            return super().forward(board, cache=cache)
        finally:
            self.position.weight.copy_(weight)


@pytest.mark.parametrize(
    "name, wrong",
    [
        ("sudoku_transformer", NoPositions),
        (
            "candidate_probe",
            lambda acts, targets, blanks, *, shuffle=False, **kwargs: lesson.candidate_probe(
                acts, targets, blanks, shuffle=False, **kwargs
            ),
        ),
        (
            "patch_candidate_state",
            lambda state, weight, *, control="candidate", **kwargs: lesson.patch_candidate_state(
                state, weight, control="candidate" if control == "random" else control, **kwargs
            ),
        ),
        (
            "edit_cases",
            lambda boards, logits, *, count=1: lesson.edit_cases(boards, logits, count=1),
        ),
    ],
)
def test_review_mutants_are_rejected(name, wrong):
    with pytest.raises(AssertionError):
        getattr(exercise_tests, "test_" + name)(wrong)


def test_donor_requires_same_blank_position_and_declared_digit():
    recipient = np.array([[1, 2, 0, 4] * 4])
    boards = np.repeat(recipient, 5, axis=0)
    boards[0, 2] = 3  # Same outside the patch site, but this is a clue.
    boards[2, 0] = 4
    boards[3, [0, 1]] = [4, 3]
    logits = torch.zeros(5, 16, 4)
    logits[[0, 2, 3], 2, 2] = 1
    logits[4, 1, 2] = 1  # Right digit at the wrong position.
    chosen = lesson.matched_donor_indices(
        recipient, torch.tensor([2]), torch.tensor([3]), boards, logits
    )
    assert chosen.tolist() == [2]
    missing = lesson.matched_donor_indices(
        recipient, torch.tensor([2]), torch.tensor([4]), boards, logits
    )
    assert missing.tolist() == [-1]
