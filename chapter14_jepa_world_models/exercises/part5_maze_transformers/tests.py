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
        if patch is not None:
            assert patch[0] == 0, "Pass the requested patch layer through unchanged."
            patch[1](t.zeros(batch, seq, 2, device=tokens.device))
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
    fn(model, puzzles[:2], patch=(0, patch))
    assert len(seen) == model.calls > 0, (
        "Pass patch=patch on every forward pass. Without it the wall edits in Part 4 silently do nothing."
    )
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


def test_edge_labels(fn) -> None:
    S = _s()
    maze = S.Maze(6, frozenset({(0, 1), (0, 7), (35, 36)}))
    labels = fn(maze)
    assert labels.shape == (60,), f"Expected shape [60], got {tuple(labels.shape)}"
    assert labels.is_floating_point(), "Return floating-point labels so we can take their mean and fit a ridge probe."
    assert labels.sum().item() == 3, "Three passages are open"
    for edge in maze.edges:
        assert labels[S.EDGE_INDEX[edge]] == 1, f"Passage {edge} should be labelled 1"
    assert labels[S.EDGE_INDEX[(1, 2)]] == 0
    _passed("test_edge_labels")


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


def test_adjacency_head_score(fn) -> None:
    S = _s()
    maze = _hand_maze()
    edges = [(0, 1), (7, 0), (1, 8), (14, 15), (9, 8)]  # 5 passages = 10 adjacency tokens
    adjacency = [c for e in edges for c in e]
    path = [0, 1, 8]
    tokens = t.tensor(adjacency + [S.ADJ_END, S.ORIGIN, 0, S.TARGET, 8, S.PATH_START, 0, 1, 8, S.PATH_END])
    prefix_len = len(adjacency) + 6
    seq = len(tokens)
    pattern = t.zeros(2, seq, seq)
    # path cell 0 (position prefix_len) has neighbours 1 and 7: adjacency positions of cells 1 or 7 are 1 (the '1' of (0,1)) ... compute them
    for j in range(2):
        neigh = maze.neighbours(path[j])
        hits = [p for p in range(len(adjacency)) if adjacency[p] in neigh]
        others = [p for p in range(len(adjacency)) if adjacency[p] not in neigh]
        pattern[0, prefix_len + j, hits] = 1.0 / len(hits)
        pattern[1, prefix_len + j, others] = 1.0 / len(others)
    got = fn(pattern, tokens, maze, prefix_len, path)
    assert got.shape == (2,), f"Expected one score per head, got shape {tuple(got.shape)}"
    assert abs(got[0].item() - 1.0) < 1e-6 and abs(got[1].item()) < 1e-6, f"Head 0 looks only at neighbours, head 1 only at others; expected [1, 0], got {got.tolist()}"
    quarter = pattern * 0.25
    quarter[:, prefix_len : prefix_len + 2, prefix_len] = 0.75
    mass = fn(quarter, tokens, maze, prefix_len, path)
    assert t.allclose(mass, mass.new_tensor([0.25, 0.0]), atol=1e-6), (
        "Three quarters of the attention goes to the path. Sum the original weights on matching list tokens without renormalising."
    )
    half = pattern.clone()
    half[0, prefix_len, :] = 0
    half[0, prefix_len, 2] = 1.0  # position 2 holds cell 7, a neighbour of cell 0: mass 1; step 1 attends elsewhere
    half[0, prefix_len + 1, :] = 0
    half[0, prefix_len + 1, 6] = 1.0  # position 6 holds cell 14, not a neighbour of cell 1: mass 0
    assert abs(fn(half, tokens, maze, prefix_len, path)[0].item() - 0.5) < 1e-6, "The score is the mean over the path steps"
    sparse = S.Maze(3, frozenset({(0, 7)}))
    got = fn(half, tokens, sparse, prefix_len, path)
    assert abs(got[0].item() - 1.0) < 1e-6, "Skip steps with no matching positions in the control maze."
    none = fn(pattern, tokens, S.Maze(3, frozenset()), prefix_len, path)
    assert t.equal(none, t.zeros_like(none)), "Return zero for every head if no steps can be scored."
    _passed("test_adjacency_head_score")


def test_wall_edit(fn) -> None:
    t.manual_seed(0)
    x, w, b = t.randn(5, 8), t.randn(5, 8), t.randn(5)
    x_before = x.clone()
    out = fn(x, w, b, -1.0)
    assert t.equal(x, x_before), "wall_edit must not change x in place"
    assert t.allclose((out * w).sum(-1) + b, t.full((5,), -1.0), atol=1e-5), "After the edit, the probe must read exactly the target"
    ortho = lambda v: v - (v * w).sum(-1, keepdim=True) / (w * w).sum(-1, keepdim=True) * w
    assert t.allclose(ortho(out), ortho(x), atol=1e-5), "The edit must move x along w only"
    assert t.allclose(fn(out, w, b, -1.0), out, atol=1e-5), "Editing an activation that already reads the target changes nothing"
    for target in (0.0, 0.25, 1.0):
        edited = fn(x, w, b, target)
        assert t.allclose((edited * w).sum(-1) + b, t.full_like(b, target), atol=1e-5), (
            f"Set the score to the requested target {target}. The passage edit uses zero."
        )
    _passed("test_wall_edit")


def test_score_reroutes(fn) -> None:
    S = _s()
    maze = _hand_maze()
    puzzle = S.Puzzle(maze, 0, 16)
    closed = frozenset({(8, 9)})  # the passage the shortest route uses; closing it sends the path round the other way
    edited = S.Maze(3, maze.edges - closed)
    new = S.bfs_shortest_path(edited, 0, 16)
    case = (puzzle, closed, edited, len(new) - 1)
    best = list(S.bfs_shortest_path(maze, 0, 16))
    assert (8, 9) in {(min(a, b), max(a, b)) for a, b in zip(best, best[1:])}, "the hand maze's shortest route should use the closed passage"
    out = fn([list(new), best, [0, 1, 0, 7, 14, 15, 16], [0, 8]], [case] * 4)
    assert abs(out["correct"] - 0.25) < 1e-9, f"Only the rerouted shortest path is correct: expected 0.25, got {out['correct']}"
    assert abs(out["still_uses"] - 0.25) < 1e-9, f"The unchanged path still crosses the closed passage: expected 0.25, got {out['still_uses']}"
    assert abs(out["other"] - 0.5) < 1e-9, f"The wandering path and the illegal one are 'other': expected 0.5, got {out['other']}"
    assert fn([[]], [case])["other"] == 1, "An empty predicted path counts as 'other'"
    other_closed = frozenset({(7, 14)})
    other_case = (puzzle, other_closed, S.Maze(3, maze.edges - other_closed), 4)
    mixed = fn([best, best], [case, other_case])
    assert mixed["correct"] == mixed["still_uses"] == 0.5 and mixed["other"] == 0, (
        "Each row has its own closure. This path crosses the first blocked passage but avoids the second."
    )
    # Traversing a blocked edge backwards still counts. A path cut short after crossing it does not.
    reverse = S.Puzzle(maze, 16, 0)
    two_closed = frozenset({(1, 8), (8, 9)})
    reverse_case = (reverse, two_closed, S.Maze(3, maze.edges - two_closed), 4)
    reversed_best = list(reversed(best))
    reverse_out = fn([reversed_best, reversed_best[:-1]], [reverse_case] * 2)
    assert reverse_out["still_uses"] == 0.5 and reverse_out["other"] == 0.5, (
        "Check closed passages in both orientations. A path must also legally reach the original goal to count as still_uses."
    )
    _check_path_batch(fn, best, case)
    _passed("test_score_reroutes")
