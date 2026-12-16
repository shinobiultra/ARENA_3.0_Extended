"""14.5's exercise tests must pass the solutions and fail the plan's deliberately wrong variants of each method."""

from __future__ import annotations

import importlib
import random
import sys
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "chapter14_jepa_world_models" / "exercises"):
    if str(path) not in sys.path:
        sys.path.append(str(path))

MODULE = "chapter14_jepa_world_models.exercises.part5_maze_transformers"
tests = importlib.import_module(MODULE + ".tests")
S = importlib.import_module(MODULE + ".solutions")


def fails(test, wrong, *args):
    with pytest.raises(Exception):
        test(wrong, *args)


# ---- the solutions pass -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, fn",
    [
        ("test_bfs_shortest_path", S.bfs_shortest_path),
        ("test_distance_map", S.distance_map),
        ("test_generate_maze", S.generate_maze),
        ("test_tokenize_maze_adjacency", S.tokenize_maze_adjacency),
        ("test_causal_self_attention", S.CausalSelfAttention),
        ("test_path_loss", S.path_loss),
        ("test_rollout_model", S.rollout_model),
        ("test_score_rollouts", S.score_rollouts),
        ("test_edge_labels", S.edge_labels),
        ("test_ridge_probe_predict", S.ridge_probe_predict),
        ("test_adjacency_head_score", S.adjacency_head_score),
        ("test_wall_edit", S.wall_edit),
        ("test_score_reroutes", S.score_reroutes),
    ],
)
def test_solutions_pass(name, fn):
    getattr(tests, name)(fn)


# ---- wrong variants -----------------------------------------------------------------------------------------------------


def _bfs_dfs(maze, origin, target):
    """Wrong: depth-first search finds a path, not the shortest one."""
    stack, seen = [(origin, (origin,))], {origin}
    while stack:
        cell, path = stack.pop()
        if cell == target:
            return path
        for nxt in maze.neighbours(cell):
            if nxt not in seen:
                seen.add(nxt)
                stack.append((nxt, path + (nxt,)))
    return None


def _bfs_through_walls(maze, origin, target):
    """Wrong: ignores the walls and walks straight there."""
    (r, c), (tr, tc) = divmod(origin, S.GRID), divmod(target, S.GRID)
    cells = [origin]
    while r != tr:
        r += 1 if tr > r else -1
        cells.append(r * S.GRID + c)
    while c != tc:
        c += 1 if tc > c else -1
        cells.append(r * S.GRID + c)
    return tuple(cells)


def _distance_from_origin_plus_one(maze, target):
    """Wrong: off by one."""
    return {cell: d + 1 for cell, d in S.distance_map(maze, target).items()}


def _generate_no_loops(seed, size=6, extra_edges=6):
    """Wrong: ignores extra_edges, so there are no loops."""
    return S.generate_maze(seed, size, 0)


def _generate_not_spanning(seed, size=6, extra_edges=6):
    """Wrong: opens random passages without checking that the maze is connected."""
    rng = random.Random(seed)
    return S.Maze(size, frozenset(rng.sample(S.grid_edges(size), size * size - 1 + extra_edges)))


def _tokens_sorted_order(puzzle, order_seed=0, with_path=True):
    """Wrong: the passages are not shuffled, so position gives the maze away."""
    edges = sorted(puzzle.maze.edges)
    tokens = [c for e in edges for c in e] + [S.ADJ_END, S.ORIGIN, puzzle.origin, S.TARGET, puzzle.target, S.PATH_START]
    prefix = len(tokens)
    if with_path:
        tokens += list(S.bfs_shortest_path(puzzle.maze, puzzle.origin, puzzle.target)) + [S.PATH_END]
    return tokens, prefix


def _tokens_prefix_off_by_one(puzzle, order_seed=0, with_path=True):
    """Wrong: prefix_len points at PATH_START instead of the first path token."""
    tokens, prefix = S.tokenize_maze_adjacency(puzzle, order_seed, with_path)
    return tokens, prefix - 1


class _AttentionNotCausal(S.CausalSelfAttention):
    """Wrong: forgets the mask."""

    def forward(self, x, return_pattern=False):
        batch, seq, d_model = x.shape
        q, k, v = self.qkv(x).view(batch, seq, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        pattern = (q @ k.transpose(-1, -2) / self.d_head**0.5).softmax(-1)
        out = self.out((pattern @ v).transpose(1, 2).reshape(batch, seq, d_model))
        return (out, pattern) if return_pattern else out


class _AttentionUnscaled(S.CausalSelfAttention):
    """Wrong: forgets the 1 / sqrt(d_head) scale."""

    def forward(self, x, return_pattern=False):
        batch, seq, d_model = x.shape
        q, k, v = self.qkv(x).view(batch, seq, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        future = t.triu(t.ones(seq, seq, dtype=t.bool), diagonal=1)
        pattern = (q @ k.transpose(-1, -2)).masked_fill(future, float("-inf")).softmax(-1)
        out = self.out((pattern @ v).transpose(1, 2).reshape(batch, seq, d_model))
        return (out, pattern) if return_pattern else out


def _loss_over_all_tokens(logits, tokens, prefix_len):
    """Wrong: trains on the adjacency list too."""
    return t.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1), ignore_index=S.PAD)


def _loss_path_includes_padding(logits, tokens, prefix_len):
    """Wrong: counts padding as path tokens."""
    seq = logits.shape[1]
    mask = t.arange(seq - 1)[None] >= (prefix_len[:, None] - 1)
    loss = t.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1), reduction="none").view(len(tokens), -1)
    return (loss * mask).sum() / mask.sum()


@t.no_grad()
def _rollout_off_by_one(model, puzzles, constrain=False, max_steps=40, patch=None):
    """Wrong: reads the logits at the position being written, not the one before it."""
    x, prefix_len = S.batch_tokens(puzzles, seed=5, with_path=False)
    seq = t.full((len(puzzles), S.MAX_LEN), S.PAD, dtype=t.long)
    seq[:, : x.shape[1]] = x
    pos = prefix_len.clone()
    paths = [[] for _ in puzzles]
    rows = t.arange(len(puzzles))
    for _ in range(max_steps):
        nxt = model(seq[:, : int(pos.max()) + 2])[rows, pos].argmax(-1)
        for i, token in enumerate(nxt.tolist()):
            if token != S.PATH_END:
                paths[i].append(token)
        seq[rows, pos] = nxt
        pos = pos + 1
    return paths


def _rollout_ignores_constrain(model, puzzles, constrain=False, max_steps=40, patch=None):
    """Wrong: never applies the legality mask."""
    return S.rollout_model(model, puzzles, False, max_steps, patch)


def _score_ignores_start(paths, puzzles):
    """Wrong: a legal path may start anywhere."""
    out = S.score_rollouts(paths, puzzles)
    legal = sum(
        len(p) > 0 and all(0 <= c < S.N_CELLS for c in p) and all(b in q.maze.neighbours(a) for a, b in zip(p, p[1:]))
        for p, q in zip(paths, puzzles)
    ) / len(puzzles)
    return {**out, "legal": legal}


def _score_optimal_without_legality(paths, puzzles):
    """Wrong: optimal counts any path of the right length that ends on the target."""
    out = S.score_rollouts(paths, puzzles)
    opt = sum(
        len(p) > 0 and p[-1] == q.target and len(p) == len(S.bfs_shortest_path(q.maze, q.origin, q.target)) for p, q in zip(paths, puzzles)
    ) / len(puzzles)
    return {**out, "optimal": opt}


def _labels_inverted(maze):
    """Wrong: 1 for walls."""
    return 1 - S.edge_labels(maze)


def _ridge_no_bias(x_train, y_train, x_test, lam=10.0):
    """Wrong: no column of ones."""
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    a = (x_train - mean) / std
    w = t.linalg.solve(a.T @ a + lam * t.eye(a.shape[1]), a.T @ y_train)
    return ((x_test - mean) / std) @ w


def _ridge_test_statistics(x_train, y_train, x_test, lam=10.0):
    """Wrong: standardises the test set with its own statistics."""
    ones = lambda x: t.ones(len(x), 1)
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    a = t.cat([(x_train - mean) / std, ones(x_train)], 1)
    w = t.linalg.solve(a.T @ a + lam * t.eye(a.shape[1]), a.T @ y_train)
    return t.cat([(x_test - x_test.mean(0)) / (x_test.std(0) + 1e-6), ones(x_test)], 1) @ w


def _head_score_all_adjacency(pattern, tokens, maze, prefix_len, path):
    """Wrong: counts attention on every adjacency token, not just the neighbours."""
    return pattern[:, prefix_len : prefix_len + len(path) - 1, : prefix_len - 6].sum(-1).mean(-1)


def _head_score_last_step(pattern, tokens, maze, prefix_len, path):
    """Wrong: scores the first step only."""
    return S.adjacency_head_score(pattern, tokens, maze, prefix_len, path[:2])


def _edit_adds_target(x, w, b, target):
    """Wrong: adds target * w instead of solving for the step."""
    return x + target * w


def _edit_ignores_bias(x, w, b, target):
    """Wrong: forgets the probe's bias."""
    return x + ((target - (x * w).sum(-1)) / (w * w).sum(-1))[:, None] * w


def _edit_in_place(x, w, b, target):
    """Wrong: changes x in place."""
    x += ((target - ((x * w).sum(-1) + b)) / (w * w).sum(-1))[:, None] * w
    return x


def _reroutes_any_length(paths, cases):
    """Wrong: a legal path in the edited maze counts as correct even when it is longer than the best."""
    correct = sum(
        len(p) > 0 and p[0] == c[0].origin and p[-1] == c[0].target and all(b in c[2].neighbours(a) for a, b in zip(p, p[1:])) for p, c in zip(paths, cases)
    ) / len(cases)
    out = S.score_reroutes(paths, cases)
    return {**out, "correct": correct}


def _reroutes_still_uses_anything(paths, cases):
    """Wrong: any legal path of the original maze counts as 'still uses', crossing a closed passage or not."""
    out = S.score_reroutes(paths, cases)
    still = sum(
        len(p) > 0 and p[0] == c[0].origin and p[-1] == c[0].target and all(b in c[0].maze.neighbours(a) for a, b in zip(p, p[1:])) for p, c in zip(paths, cases)
    ) / len(cases)
    return {**out, "still_uses": still}


@pytest.mark.parametrize(
    "name, wrong",
    [
        ("test_bfs_shortest_path", _bfs_dfs),
        ("test_bfs_shortest_path", _bfs_through_walls),
        ("test_distance_map", _distance_from_origin_plus_one),
        ("test_generate_maze", _generate_no_loops),
        ("test_generate_maze", _generate_not_spanning),
        ("test_tokenize_maze_adjacency", _tokens_sorted_order),
        ("test_tokenize_maze_adjacency", _tokens_prefix_off_by_one),
        ("test_causal_self_attention", _AttentionNotCausal),
        ("test_causal_self_attention", _AttentionUnscaled),
        ("test_path_loss", _loss_over_all_tokens),
        ("test_path_loss", _loss_path_includes_padding),
        ("test_rollout_model", _rollout_off_by_one),
        ("test_rollout_model", _rollout_ignores_constrain),
        ("test_score_rollouts", _score_ignores_start),
        ("test_score_rollouts", _score_optimal_without_legality),
        ("test_edge_labels", _labels_inverted),
        ("test_ridge_probe_predict", _ridge_no_bias),
        ("test_ridge_probe_predict", _ridge_test_statistics),
        ("test_adjacency_head_score", _head_score_all_adjacency),
        ("test_adjacency_head_score", _head_score_last_step),
        ("test_wall_edit", _edit_adds_target),
        ("test_wall_edit", _edit_ignores_bias),
        ("test_wall_edit", _edit_in_place),
        ("test_score_reroutes", _reroutes_any_length),
        ("test_score_reroutes", _reroutes_still_uses_anything),
    ],
)
def test_wrong_variants_fail(name, wrong):
    fails(getattr(tests, name), wrong)
