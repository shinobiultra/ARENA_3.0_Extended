"""Tests for [14.5] Maze Transformers and World Models.

Each test takes the learner's function. The oracles are independent where they can be: a brute-force distance table,
a hand-worked maze, torch's own scaled dot-product attention, a numpy ridge solution. `solutions` is imported lazily,
only for plumbing (the data classes and constants).
"""

from __future__ import annotations

import random

import numpy as np
import torch as t
import torch.nn.functional as F


def _s():
    from . import solutions

    return solutions


def _passed(name: str) -> None:
    print(f"All tests in `{name}` passed!")


def _hand_maze():
    """A 3x3 corner of the grid:   0 - 1   2        cells (row * 7 + col): row 0 is 0 1 2, row 1 is 7 8 9, row 2 is 14 15 16
                                   |   |   |
                                   7   8 - 9
                                   |       |
                                  14 -15 -16   (passages: 0-1, 0-7, 1-8, 2-9, 7-14, 8-9, 9-16, 14-15, 15-16)"""
    S = _s()
    edges = frozenset({(0, 1), (0, 7), (1, 8), (2, 9), (7, 14), (8, 9), (9, 16), (14, 15), (15, 16)})
    return S.Maze(3, edges)


def _brute_distances(maze, target):
    """Bellman-Ford style relaxation over the passages: a check that does not share code with a queue."""
    dist = {target: 0}
    for _ in range(maze.size * maze.size):
        for a, b in maze.edges:
            for u, v in ((a, b), (b, a)):
                if u in dist and dist.get(v, 10**9) > dist[u] + 1:
                    dist[v] = dist[u] + 1
    return dist


def _is_connected(maze):
    S = _s()
    cells = [r * S.GRID + c for r in range(maze.size) for c in range(maze.size)]
    return len(_brute_distances(maze, cells[0])) == len(cells)


def test_bfs_shortest_path(fn) -> None:
    S = _s()
    maze = _hand_maze()
    path = fn(maze, 0, 16)
    assert path is not None and path[0] == 0 and path[-1] == 16, f"A path must start at 0 and end at 16, got {path}"
    assert tuple(path) == (0, 1, 8, 9, 16), (
        "Two routes tie for shortest. For reproducible training labels, explore maze.neighbours in order "
        "and keep the first parent of each cell."
    )
    assert len(path) - 1 == 4, f"The shortest route from 0 to 16 has 4 steps, got {len(path) - 1}"
    assert all(b in maze.neighbours(a) for a, b in zip(path, path[1:])), "Every step must cross a passage"
    isolated = S.Maze(3, frozenset({(0, 1)}))
    assert fn(isolated, 0, 16) is None, "A target that cannot be reached should give None"
    assert fn(maze, 7, 7) == (7,), "From a cell to itself the path is that one cell"
    rng = random.Random(0)
    for seed in range(30):
        m = S.Maze(4, frozenset(rng.sample(S.grid_edges(4), 16)))
        a, b = rng.choice([r * S.GRID + c for r in range(4) for c in range(4)]), rng.choice([r * S.GRID + c for r in range(4) for c in range(4)])
        truth = _brute_distances(m, b).get(a)
        got = fn(m, a, b)
        assert (got is None) == (truth is None), f"Reachability differs on random maze {seed}"
        if got is not None:
            assert len(got) - 1 == truth, f"Path length {len(got) - 1}, but the shortest is {truth} (random maze {seed})"
            assert all(y in m.neighbours(x) for x, y in zip(got, got[1:])), f"Illegal step in a path on random maze {seed}"
    _passed("test_bfs_shortest_path")


def test_distance_map(fn) -> None:
    S = _s()
    maze = _hand_maze()
    got = fn(maze, 16)
    assert got == _brute_distances(maze, 16), f"Distances to the target 16 differ from the brute-force table: {got}"
    assert got[16] == 0
    isolated = S.Maze(3, frozenset({(0, 1)}))
    assert fn(isolated, 0) == {0: 0, 1: 1}, "Only reachable cells belong in the map"
    _passed("test_distance_map")


def test_generate_maze(fn) -> None:
    S = _s()
    for size in (4, 6):
        for extra in (0, 3, 6):
            for seed in range(5):
                maze = fn(seed, size, extra)
                assert maze.size == size
                assert len(maze.edges) == size * size - 1 + extra, f"Expected {size * size - 1 + extra} passages, got {len(maze.edges)}"
                assert maze.edges <= set(S.grid_edges(size)), "Every passage must join two neighbouring cells of the grid"
                assert _is_connected(maze), f"The maze (size {size}, seed {seed}) must be connected"
    example = fn(0, 3, 1)
    assert isinstance(example.edges, frozenset), "Use a frozenset of open pairs so we can exclude previously seen mazes."
    assert example.edges == {(0, 7), (9, 16), (1, 2), (1, 8), (2, 9), (8, 9), (8, 15), (14, 15), (7, 8)}, (
        "For a 3×3 grid with seed 0, shuffle grid_edges in its original order, then add the first rejected pair. "
        "Re-shuffling the skipped pairs changes the training data."
    )
    tree = fn(3, 4, 0)
    assert fn(3, 4, 3).edges == tree.edges | {(9, 16), (0, 1), (1, 2)}, (
        "With seed 3 on a 4×4 grid, these are the first three pairs Kruskal skips. Keep them in rejection order."
    )
    assert fn(3, 6, 4) == fn(3, 6, 4), "The same seed must give the same maze"
    assert len({fn(seed, 6, 4).edges for seed in range(10)}) == 10, "Different seeds should give different mazes"
    _passed("test_generate_maze")


def test_tokenize_maze_adjacency(fn) -> None:
    S = _s()
    maze = _hand_maze()
    puzzle = S.Puzzle(maze, 0, 16)
    tokens, prefix_len = fn(puzzle, 3, True)
    n = len(maze.edges)
    assert tokens[2 * n : 2 * n + 6] == [S.ADJ_END, S.ORIGIN, 0, S.TARGET, 16, S.PATH_START], "After the passages: ADJ_END, ORIGIN o, TARGET g, PATH_START"
    assert prefix_len == 2 * n + 6, f"prefix_len should be the index of the first path token ({2 * n + 6}), got {prefix_len}"
    pairs = [(min(tokens[2 * k], tokens[2 * k + 1]), max(tokens[2 * k], tokens[2 * k + 1])) for k in range(n)]
    assert sorted(pairs) == sorted(maze.edges), "The adjacency list must contain each passage exactly once"
    assert tokens[: 2 * n] == [7, 0, 8, 9, 16, 9, 0, 1, 16, 15, 14, 7, 15, 14, 1, 8, 9, 2], (
        "Check the seeded order. Shuffle sorted pairs, then keep the smaller token first for each draw below 0.5. "
        "Use the same random.Random instance for both steps."
    )
    path = S.bfs_shortest_path(maze, 0, 16)
    assert tokens[prefix_len:] == list(path) + [S.PATH_END], "The answer is the BFS path followed by PATH_END"
    assert fn(puzzle, 3, True) == (tokens, prefix_len), "The same order_seed must give the same tokens"
    short, short_prefix = fn(puzzle, 3, False)
    assert short == tokens[:prefix_len] and short_prefix == prefix_len, "with_path=False stops after PATH_START"
    orders = {tuple(fn(puzzle, seed, False)[0][: 2 * n]) for seed in range(12)}
    assert len(orders) > 6, "Different seeds should shuffle the passages (and flip their orientation) differently"
    flips = {tokens_[0] > tokens_[1] for tokens_ in (fn(puzzle, s, False)[0][:2] for s in range(40))}
    assert flips == {True, False}, "Each passage should be written in a random orientation"
    _passed("test_tokenize_maze_adjacency")


def test_causal_self_attention(cls) -> None:
    t.manual_seed(0)
    d_model, heads = 16, 4
    layer = cls(d_model, heads)
    x = t.randn(2, 7, d_model)
    out = layer(x)
    assert out.shape == x.shape, f"Output shape {tuple(out.shape)} should equal the input shape {tuple(x.shape)}"
    # Both layouts implement the same attention. Use the same packing for the output and the returned pattern.
    projected = layer.qkv(x)
    layouts = (
        projected.reshape(2, 7, 3, heads, d_model // heads).permute(2, 0, 3, 1, 4),
        projected.reshape(2, 7, heads, 3, d_model // heads).permute(3, 0, 2, 1, 4),
    )
    for q, k, v in layouts:
        expected = layer.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(2, 7, d_model))
        if t.allclose(out, expected, atol=1e-5):
            break
    else:
        raise AssertionError("Check the causal mask, the scale and how you split the projection into heads and Q, K, V.")
    out2, pattern = layer(x, return_pattern=True)
    assert t.allclose(out, out2, atol=1e-6)
    assert pattern.shape == (2, heads, 7, 7), f"The pattern should be [batch, heads, seq, seq], got {tuple(pattern.shape)}"
    assert t.allclose(pattern.sum(-1), t.ones(2, heads, 7), atol=1e-5), "Each attention row should sum to 1"
    assert t.allclose(pattern.triu(1), t.zeros_like(pattern)), "A position must not attend to later positions"
    eye = t.eye(x.shape[1]).expand(len(x), heads, -1, -1)
    expected_pattern = F.scaled_dot_product_attention(q, k, eye, is_causal=True)
    assert t.allclose(pattern, expected_pattern, atol=1e-5), (
        "Causal rows that sum to one can still be wrong. Check that you return the actual scaled QK softmax for each head."
    )
    x_future = x.clone()
    x_future[:, 4:] = t.randn(2, 3, d_model)
    assert t.allclose(layer(x_future)[:, :4], out[:, :4], atol=1e-5), "Changing later tokens must not change earlier outputs"
    _passed("test_causal_self_attention")


def test_path_loss(fn) -> None:
    S = _s()
    t.manual_seed(1)
    vocab = S.VOCAB
    tokens = t.tensor([[3, 4, S.ADJ_END, 9, 8, S.PATH_START, 5, 6, S.PATH_END, S.PAD, S.PAD], [3, 4, S.ADJ_END, 9, 8, S.PATH_START, 5, 7, 6, S.PATH_END, S.PAD]])
    prefix_len = t.tensor([6, 6])
    logits = t.randn(2, 11, vocab)
    got = fn(logits, tokens, prefix_len)
    targets = [(0, 5), (0, 6), (0, 7), (1, 5), (1, 6), (1, 7), (1, 8)]
    losses = [F.cross_entropy(logits[b, p][None], tokens[b, p + 1][None]) for b, p in targets]
    assert abs(got.item() - torch_mean(losses)) < 1e-5, f"Expected the mean over the {len(targets)} path predictions ({torch_mean(losses):.4f}), got {got.item():.4f}"
    changed = logits.clone()
    changed[:, :5] += 5 * t.randn(2, 5, vocab)
    changed[:, 9:] += 5 * t.randn(2, 2, vocab)
    assert abs(fn(changed, tokens, prefix_len).item() - got.item()) < 1e-5, "Logits before PATH_START and after PATH_END must not matter"
    # Change just one prefix length. Equal lengths let a global answer mask pass.
    mixed = tokens.clone()
    mixed[0] = t.tensor([3, 4, 5, 6, S.ADJ_END, 9, 8, S.PATH_START, 5, 6, S.PATH_END])
    shifted = logits.clone().requires_grad_()
    expected = t.stack([
        F.cross_entropy(shifted[b, j][None], mixed[b, j + 1][None])
        for b, indices in enumerate((range(7, 10), range(5, 9)))
        for j in indices
    ]).mean()
    actual = fn(shifted, mixed, t.tensor([8, 6]))
    assert t.allclose(actual, expected, atol=1e-5), "Each row has its own prefix length. Average over tokens, not paths."
    assert actual.requires_grad, "Training needs a differentiable loss. Avoid .item() or detaching the result."
    assert t.allclose(t.autograd.grad(actual, shifted)[0], t.autograd.grad(expected, shifted)[0], atol=1e-6), (
        "Only logits that predict the path or its PATH_END should receive gradients."
    )
    _passed("test_path_loss")


def torch_mean(values) -> float:
    return float(sum(v.item() for v in values) / len(values))


class OracleModel:
    """A stand-in model whose logits always prefer the next cell of the BFS path (and PATH_END at the target)."""

    n_layers = 0

    def __init__(self, bad: bool = False):
        self.calls = 0
        self.bad = bad  # a 'bad' oracle prefers cell 0 whatever the maze says, so only constrained decoding can save it

    def __call__(self, tokens, cache=False, patch=None):
        S = _s()
        self.calls += 1
        batch, seq = tokens.shape
        if patch:
            assert list(patch) == [0], "Pass the requested patch through unchanged."
            patch[0](t.zeros(batch, seq, 2, device=tokens.device))
        logits = t.zeros(batch, seq, S.VOCAB, device=tokens.device)
        for b in range(batch):
            row = tokens[b].tolist()
            end = row.index(S.ADJ_END)
            edges = frozenset((min(row[2 * k], row[2 * k + 1]), max(row[2 * k], row[2 * k + 1])) for k in range(end // 2))
            origin, target = row[end + 2], row[end + 4]
            path = S.bfs_shortest_path(S.Maze(6, edges), origin, target)
            start = end + 5  # the PATH_START position
            for p in range(start, seq):
                k = p - start
                want = 0 if self.bad else (path[k] if k < len(path) else S.PATH_END)
                logits[b, p, want] = 10.0
                if self.bad:
                    logits[b, p, S.PATH_END] = 9.0
        return logits


def test_rollout_model(fn) -> None:
    S = _s()
    puzzles = S.generate_puzzles(6, seed=3)
    prefixes, lengths = S.batch_tokens(puzzles, seed=5, with_path=False)

    class PrefixOracle(OracleModel):
        def __call__(self, tokens, cache=False, patch=None):
            if self.calls == 0:
                for row, length in enumerate(lengths.tolist()):
                    assert t.equal(tokens[row, :length].cpu(), prefixes[row, :length]), (
                        "Tokenise the whole batch with seed=5 and with_path=False. The edits depend on the exact passage order."
                    )
            return super().__call__(tokens, cache, patch)

    paths = fn(PrefixOracle(), puzzles)
    assert len(paths) == len(puzzles), "Return one path per input, even when rows stop at different steps."
    for puzzle, path in zip(puzzles, paths):
        assert tuple(path) == S.bfs_shortest_path(puzzle.maze, puzzle.origin, puzzle.target), "With an oracle model, the rollout should be the BFS path (without PATH_END)"
    assert fn(OracleModel(), puzzles, constrain=True) == paths, (
        "The oracle already chooses legal moves and then PATH_END. The mask should leave each of its paths intact."
    )

    def walker(tokens, patch=None):
        # 2 is illegal. Prefer walking back to 0 over stopping, and stopping over moving to 1.
        logits = t.zeros(*tokens.shape, S.VOCAB, device=tokens.device)
        logits[..., 2], logits[..., 0], logits[..., S.PATH_END], logits[..., 1] = 4, 3, 2, 1
        return logits

    corridor = S.Puzzle(S.Maze(2, frozenset({(0, 1)})), 0, 1)
    assert fn(walker, [corridor], constrain=True, max_steps=5) == [[0, 1, 0, 1, 0]], (
        "At the target, add PATH_END to the allowed neighbours. The walker prefers going back to 0. "
        "At 0 it cannot stop yet, so it must go to 1."
    )
    paths = fn(OracleModel(bad=True), puzzles, constrain=True, max_steps=30)
    for puzzle, path in zip(puzzles, paths):
        assert path[0] == puzzle.origin, "Constrained decoding must start at the origin"
        assert all(b in puzzle.maze.neighbours(a) for a, b in zip(path, path[1:])), "Constrained decoding must only take open passages"
        assert S.PATH_END not in path
    raw = fn(OracleModel(bad=True), puzzles, constrain=False, max_steps=5)
    assert [list(p) for p in raw] == [[0] * 5 for _ in puzzles], (
        "With no constraint this model always says 0. Generate exactly max_steps tokens unless PATH_END appears."
    )
    seen = []

    def patch(x):
        seen.append(x.shape)
        return x

    model = OracleModel()
    fn(model, puzzles[:2], patch={0: patch})
    assert len(seen) == model.calls > 0, (
        "Pass patch=patch on every forward pass. Without it the edits in Part 4 silently do nothing."
    )
    # Ready-made lists: the model must see these rows, not a fresh tokenisation of the puzzles.
    own, own_len = S.batch_tokens(puzzles[2:4], seed=77, with_path=False)
    before = own.clone()

    class SeesOwnRows(OracleModel):
        def __call__(self, tokens, cache=False, patch=None):
            for row, length in enumerate(own_len.tolist()):
                assert t.equal(tokens[row, :length].cpu(), own[row, :length]), "When `batch` is given, decode from its tokens."
            return super().__call__(tokens, cache, patch)

    paths = fn(SeesOwnRows(), puzzles[2:4], batch=(own, own_len))
    assert [tuple(q) for q in paths] == [S.bfs_shortest_path(z.maze, z.origin, z.target) for z in puzzles[2:4]]
    assert t.equal(own, before), "Don't write into the tokens you were given."
    _passed("test_rollout_model")


def _check_path_batch(fn, path, case) -> None:
    for n_paths, n_cases in [(1, 2), (2, 1), (0, 0)]:
        try:
            fn([path] * n_paths, [case] * n_cases)
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for {n_paths} paths and {n_cases} cases. Check the batch before scoring.")


def test_score_rollouts(fn) -> None:
    S = _s()
    maze = _hand_maze()
    puzzle = S.Puzzle(maze, 0, 16)
    best = list(S.bfs_shortest_path(maze, 0, 16))
    alternate = [0, 7, 14, 15, 16]
    detour = [0, 1, 0, 7, 14, 15, 16]
    wall = [0, 8, 9, 16]
    other_start = [1, 8, 9, 16]
    short = [0, 1, 8]
    through_wall = [0, 7, 8, 9, 16]  # the right length and the right end, but 7-8 is a wall
    out = fn([best, alternate, detour, wall, other_start, short, through_wall], [puzzle] * 7)
    assert abs(out["legal"] - 4 / 7) < 1e-6, "Four paths are legal. Include the legal prefix and the detour."
    assert abs(out["reach"] - 3 / 7) < 1e-6, "Three legal paths finish on target, including one detour."
    assert abs(out["optimal"] - 2 / 7) < 1e-6, (
        "Two shortest paths tie. Compare lengths after checking legality and goal reach. Don't require exact token equality."
    )
    assert fn([[]], [puzzle])["legal"] == 0, "An empty path is not legal"
    assert fn([[0, 99, 16]], [puzzle])["legal"] == 0, "A non-cell token in the path is not legal"
    blocked = S.Puzzle(S.Maze(3, maze.edges - {(8, 9)}), 0, 16)
    mixed = fn([best, best], [puzzle, blocked])
    assert all(mixed[key] == 0.5 for key in ("legal", "reach", "optimal")), (
        "Score each path on its own maze. The same route crosses a wall in the second row."
    )
    _check_path_batch(fn, best, puzzle)
    _passed("test_score_rollouts")


def test_compare_maze_lists(fn) -> None:
    S = _s()
    # Mixed list lengths force the swap to keep the row's query at its original positions.
    counts = [5, 7, 5, 7, 5]
    puzzles = [
        S.Puzzle(S.generate_maze(i, 6, n), a, b)
        for i, (n, (a, b)) in enumerate(zip(counts, [(0, 40), (2, 26), (3, 14), (26, 10), (7, 39)]))
    ]
    donors = [2, 3, 4, 1, 0]
    swapped = [S.Puzzle(puzzles[j].maze, p.origin, p.target) for p, j in zip(puzzles, donors)]

    class RecordingOracle(OracleModel):
        def __init__(self):
            super().__init__()
            self.batches = []

        def __call__(self, tokens, cache=False, patch=None):
            batch = []
            for row in tokens.tolist():
                end = row.index(S.ADJ_END)
                if len(row) > end + 6 and row[end + 6] != S.PAD:
                    break  # This forward pass already has a generated path token.
                edges = frozenset(tuple(sorted(row[k:k + 2])) for k in range(0, end, 2))
                batch.append((edges, row[end + 2], row[end + 4]))
            else:
                self.batches.append(batch)
            return super().__call__(tokens, cache, patch)

    model = RecordingOracle()
    real, wrong, shown = fn(model, puzzles.copy())
    expected = [[(p.maze.edges, p.origin, p.target) for p in batch] for batch in (puzzles, swapped)]
    assert model.batches in (expected, expected[::-1]), (
        "Run one rollout per batch in input row order. Move only the maze, keeping the query. "
        "In each passage-count group take the next donor and wrap around."
    )
    oracle_paths = [S.bfs_shortest_path(p.maze, p.origin, p.target) for p in swapped]
    legal = [all(b in p.maze.neighbours(a) for a, b in zip(path, path[1:])) for p, path in zip(puzzles, oracle_paths)]
    optimal = [ok and len(path) - 1 == _brute_distances(p.maze, p.target)[p.origin] for p, path, ok in zip(puzzles, oracle_paths, legal)]
    for key, expected in [("legal", np.mean(legal)), ("reach", np.mean(legal)), ("optimal", np.mean(optimal))]:
        assert real[key] == 1 and shown[key] == 1, f"The oracle solves each maze it sees. Check the first and third {key} scores."
        assert abs(wrong[key] - expected) < 1e-6, (
            f"Score the swapped paths against the original mazes in order. Expected {key} = {expected:g}, got {wrong[key]}."
        )
    # An oracle that always ranks a legal path first cannot detect a leaked legality mask.
    scores = fn(OracleModel(bad=True), puzzles.copy())
    assert all(score["legal"] == 0 for score in scores), (
        "Decode both batches without constraints. A model that always says 0 should never produce a legal path here."
    )
    try:
        fn(OracleModel(), puzzles[:3])
    except ValueError:
        pass
    else:
        raise AssertionError("A singleton group would give a maze its own list. Reject that batch with ValueError.")
    _passed("test_compare_maze_lists")



def test_ridge_probe_predict(fn) -> None:
    t.manual_seed(0)
    x_train, x_test = t.randn(200, 6) * t.tensor([1, 5, 0.2, 3, 1, 10.0]) + 4, t.randn(50, 6) * 2 + 1
    w = t.randn(6, 2)
    y_train = x_train @ w + 0.5
    got = fn(x_train, y_train, x_test, 1e-6)
    assert got.shape == (50, 2), f"Expected [50, 2] predictions, got {tuple(got.shape)}"
    assert t.allclose(got, x_test @ w + 0.5, atol=1e-2, rtol=1e-3), "With a tiny penalty, a linear target should be recovered on new inputs"
    lam = 25.0
    # Solve an augmented least-squares problem in float64, independently of the torch normal equations.
    train = x_train.double().numpy()
    mean, std = train.mean(0), train.std(0, ddof=1) + 1e-6
    design = np.column_stack(((train - mean) / std, np.ones(len(train))))
    augmented = np.vstack((design, np.sqrt(lam) * np.eye(design.shape[1])))
    rhs = np.vstack((y_train.numpy(), np.zeros((design.shape[1], y_train.shape[1]))))
    weights = np.linalg.lstsq(augmented, rhs, rcond=None)[0]
    expected = np.column_stack(((x_test.numpy() - mean) / std, np.ones(len(x_test)))) @ weights
    predicted = fn(x_train, y_train, x_test, lam)
    assert np.allclose(predicted.detach().cpu().numpy(), expected, atol=1e-3, rtol=1e-3), (
        "Check training means, sample standard deviations and the penalty on all weights, including the bias."
    )
    assert not t.allclose(fn(x_train, y_train, x_test, 1e-6), fn(x_train, y_train, x_test, 500.0), atol=1e-3), "lam should change the solution"
    _passed("test_ridge_probe_predict")


def test_count_cells(fn) -> None:
    S = _s()
    tokens = t.tensor(
        [
            [0, 1, 1, 8, 7, 0, S.ADJ_END, S.ORIGIN, 8, S.TARGET, 7, S.PATH_START, 8, 1],
            [48, 41, S.ADJ_END, S.ORIGIN, 41, S.TARGET, 48, S.PATH_START, 41, 48, S.PATH_END, S.PAD, S.PAD, S.PAD],
        ],
        device=S.device,
    )
    before = tokens.clone()
    got = fn(tokens)
    assert got.shape == (2, S.N_CELLS), f"Expected shape [2, {S.N_CELLS}], got {tuple(got.shape)}"
    assert got.is_floating_point(), "Return floats, so that a ridge probe can use the counts."
    expected = t.zeros(2, S.N_CELLS, device=got.device)
    expected[0, 0] = expected[0, 1] = 2
    expected[0, 7] = expected[0, 8] = 1
    expected[1, 48] = expected[1, 41] = 1
    assert t.equal(got.float(), expected), "Count both cells of every passage, and nothing from ADJ_END on: the question and the route repeat some cells."
    assert t.equal(tokens, before), "Don't change the tokens."
    puzzles = S.generate_puzzles(4, seed=8)
    counts = fn(S.batch_tokens(puzzles, seed=1)[0])
    for row, puzzle in zip(counts, puzzles):
        assert row.sum() == 2 * len(puzzle.maze.edges), "Every passage adds two to the total."
        assert all(row[c] == len(puzzle.maze.neighbours(c)) for c in range(S.N_CELLS) if c % S.GRID < 6 and c < 42), "A cell comes up once per passage."
    _passed("test_count_cells")


def test_twin_accuracy(fn) -> None:
    lost, gained = t.tensor([[0, 3], [1, 2], [4, 5], [0, 1], [2, 3]]), t.tensor([[1, 2], [0, 3], [6, 7], [2, 3], [0, 1]])
    scores_a = t.tensor(
        [
            [2.0, 0, 0, 2, 9, 9, 9, 9],  # evidence 4 against 1: right, although B's own evidence also favours A
            [0.0, -1, -1, 0, 9, 9, 9, 9],  # -2 against -5: right, although both rows look like B
            [9.0, 9, 9, 9, 1, 0, 1, 1],  # -1 against 0: wrong
            [1.0, 2, 3, 4, 9, 9, 9, 9],  # the same row twice: a tie
            [0.0, 0, 1, 1, 9, 9, 9, 9],  # 2 against -2: right, but only because of the gained passages
        ]
    )
    scores_b = t.tensor(
        [
            [1.0, 0, 0, 0, 0, 0, 0, 0],
            [1.0, -2, -2, 0, 0, 0, 0, 0],
            [0.0, 0, 0, 0, 1, 1, 1, 1],
            [1.0, 2, 3, 4, 9, 9, 9, 9],
            [3.0, 3, 2, 2, 0, 0, 0, 0],
        ]
    )
    got = fn(scores_a, scores_b, lost, gained)
    assert abs(float(got) - 3.5 / 5) < 1e-6, (
        f"Three pairs are right, one is wrong and one is a tie, so expected 0.7, got {float(got):.3f}. Compare A's evidence with B's (not with zero), and give a tie one half."
    )
    assert abs(float(fn(scores_b, scores_a, lost, gained)) - 1.5 / 5) < 1e-6, "Swapping the two mazes turns right into wrong."
    assert abs(float(fn(scores_a, scores_a, lost, gained)) - 0.5) < 1e-6, "Identical rows can't be told apart: every pair is a tie."
    nudged = scores_a + 1e-6 * t.arange(8)
    assert abs(float(fn(nudged, scores_a, lost, gained)) - 0.5) < 1e-6, "Differences below 1e-4 come from rounding. Count them as ties."
    _passed("test_twin_accuracy")


def test_probe_edit(fn) -> None:
    out = fn(t.tensor([[1.0, 3.0]]), t.tensor([[[2.0, 0.0]]]), t.tensor([[1.0]]), t.tensor([[-1.0]]))
    assert t.allclose(out, t.tensor([[-1.0, 3.0]])), f"The worked example should land on (-1, 3), got {out.tolist()}"
    g = t.Generator().manual_seed(0)
    x, W, b, target = t.randn(5, 9, generator=g), t.randn(5, 4, 9, generator=g), t.randn(5, 4, generator=g), t.randn(5, 4, generator=g)
    W[:, 1] = W[:, 0] + 0.3 * W[:, 1]  # two directions that are far from perpendicular
    before = x.clone()
    out = fn(x, W, b, target)
    assert out.shape == x.shape, f"Expected shape {tuple(x.shape)}, got {tuple(out.shape)}"
    assert t.equal(x, before), "probe_edit must not change x in place"
    read = t.einsum("nkd,nd->nk", W, out) + b
    assert t.allclose(read, target, atol=1e-3), "After the edit, all four probes must read their targets. Did a later step spoil an earlier one?"
    # Smallest step: numpy's least-squares solver returns the minimum-norm solution of an underdetermined system.
    for i in range(len(x)):
        missing = (target[i] - W[i] @ x[i] - b[i]).double().numpy()
        smallest = np.linalg.lstsq(W[i].double().numpy(), missing, rcond=None)[0]
        assert np.allclose((out - x)[i].double().numpy(), smallest, atol=1e-3), "The scores are right, but the step isn't the smallest one."
    assert t.allclose(fn(out, W, b, target), out, atol=1e-3), "If the probes already read their targets, nothing should move."
    _passed("test_probe_edit")


def _toy_batch(n_twins=6):
    """A few real twins and a small untrained solver, on the solutions' device."""
    S = _s()
    twins = S.find_twins(S.generate_puzzles(250, seed=31))[:n_twins]
    t.manual_seed(3)
    return S.MazeTransformer(n_layers=2, d_model=32, n_heads=2).to(S.device).eval(), S.twin_batch(twins), twins


@t.no_grad()
def test_swap_patch(fn) -> None:
    S = _s()
    model, batch, _ = _toy_batch()
    a, donor_tokens = batch["a"], batch["b"]
    _, clean, _ = model(a, cache=True)
    _, donor, _ = model(donor_tokens, cache=True)
    positions = t.stack([batch["traded"][:, 0], batch["fork"]], dim=1)  # two positions per row, different in every row
    patch = fn(model, donor_tokens, positions, [0, 2])
    assert isinstance(patch, dict) and sorted(patch) == [0, 2], f"Return a dictionary with one function per layer, here for 0 and 2; got {patch if not isinstance(patch, dict) else sorted(patch)}"
    for layer in (0, 2):
        x = clean[layer].clone()
        longer = t.cat([x, t.ones(len(x), 3, x.shape[2], device=x.device)], dim=1)
        for name, given in (("", x), (" when the solver has already written three more tokens", longer)):
            kept = given.clone()
            out = patch[layer](given)
            assert t.equal(given, kept), "Return a copy. Don't change the residual stream in place."
            expected = given.clone()
            for i in range(len(x)):
                for p in positions[i].tolist():
                    expected[i, p] = donor[layer][i, p]
            assert out.shape == given.shape, f"The patched stream changed shape{name}: {tuple(out.shape)}"
            assert t.allclose(out, expected, atol=1e-6), (
                f"After {layer} blocks, row i should have the donor's state after {layer} blocks at positions[i] and its own state elsewhere{name}."
            )
    everywhere = t.arange(a.shape[1], device=a.device).expand(len(a), -1)
    assert t.allclose(model(a, patch=fn(model, donor_tokens, everywhere, [1])), model(donor_tokens), atol=1e-2), (
        "Swapping every position after one block should reproduce the donor's run."
    )
    _passed("test_swap_patch")


@t.no_grad()
def test_compare_edits(fn) -> None:
    S = _s()
    model, batch, twins = _toy_batch()
    n, L, d = len(twins), model.n_layers, 32
    g = t.Generator().manual_seed(5)
    weights = [(t.randn(60, d, generator=g).to(S.device), t.randn(60, generator=g).to(S.device)) for _ in range(L + 1)]
    out = fn(model, batch, weights)
    names = ["maze A", "ADJ_END: probe says B", "ADJ_END: whole state of B", "traded tokens: state of B", "other square: state of C", "maze B"]
    assert sorted(out) == sorted(names), f"Expected the six names from the table, got {list(out)}"
    for name in names:
        tokens, patch = out[name]
        want = batch["b"] if name == "maze B" else batch["a"]
        assert t.equal(tokens, want), f"{name}: the solver should read maze {'B' if name == 'maze B' else 'A'}. Only the activations change."
        layers = [] if name in ("maze A", "maze B") else list(range(1, L + 1))
        assert sorted(patch or {}) == layers, f"{name}: expected edits after blocks {layers}, got {sorted(patch or {})}"
    rows = t.arange(n)
    x = t.randn(n, batch["a"].shape[1], d, generator=g).to(S.device)  # not a state of any run: the edit must act on what arrives
    end = batch["end"][:, 0]
    for layer in range(1, L + 1):
        W, bias = weights[layer]
        edited = out["ADJ_END: probe says B"][1][layer](x)
        scores = edited[rows, end] @ W.T + bias
        for i in range(n):
            assert t.allclose(scores[i, batch["lost"][i]], t.full((2,), -1.0, device=scores.device), atol=0.03), "The two lost passages should read -1 (wall) with this layer's probe."
            assert t.allclose(scores[i, batch["gained"][i]], t.full((2,), 1.0, device=scores.device), atol=0.03), "The two gained passages should read +1 (open) with this layer's probe."
        walls = t.cat([batch["lost"], batch["gained"]], dim=1)
        target = t.tensor([-1.0, -1.0, 1.0, 1.0], device=x.device).expand(n, 4)
        smallest = S.probe_edit(x[rows, end], W[walls], bias[walls], target)
        assert t.allclose(edited[rows, end], smallest, atol=0.03), "Apply probe_edit to the state that arrives (x), not to a state from an earlier run."
        rest = t.ones(x.shape[:2], dtype=t.bool, device=x.device)
        rest[rows, end] = False
        assert t.equal(edited[rest], x[rest]), "The probe edit must leave all other positions alone."
        for name, donor_name, where in (
            ("ADJ_END: whole state of B", "b", "end"),
            ("traded tokens: state of B", "b", "traded"),
            ("other square: state of C", "c", "elsewhere"),
        ):
            donor = model(batch[donor_name], cache=True)[1][layer]
            expected = x.clone()
            for i in range(n):
                for p in batch[where][i].tolist():
                    expected[i, p] = donor[i, p]
            assert t.allclose(out[name][1][layer](x), expected, atol=1e-3), f"{name}: after {layer} block(s), copy the run on maze {donor_name.upper()} at batch['{where}']."
    _passed("test_compare_edits")
