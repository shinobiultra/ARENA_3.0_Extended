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
        ("test_ridge_probe_predict", S.ridge_probe_predict),
        ("test_compare_maze_lists", S.compare_maze_lists),
        ("test_count_cells", S.count_cells),
        ("test_twin_accuracy", S.twin_accuracy),
        ("test_probe_edit", S.probe_edit),
        ("test_swap_patch", S.swap_patch),
        ("test_compare_edits", S.compare_edits),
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


def _rollout_ignores_batch(model, puzzles, constrain=False, max_steps=40, patch=None, batch=None):
    """Wrong: tokenises the puzzles even when the rows are given."""
    return S.rollout_model(model, puzzles, constrain, max_steps, patch)


def _count_whole_row(tokens):
    """Wrong: counts the question and the route too."""
    return t.stack([(tokens == c).sum(1) for c in range(S.N_CELLS)], 1).float()


def _count_first_tokens(tokens):
    """Wrong: counts only the first cell of each passage."""
    out = t.zeros(len(tokens), S.N_CELLS)
    for i, row in enumerate(tokens.tolist()):
        for c in row[: row.index(S.ADJ_END)][::2]:
            out[i, c] += 1
    return out


def _count_present(tokens):
    """Wrong: whether a cell appears, not how often."""
    return (S.count_cells(tokens) > 0).float()


def _twins_against_zero(scores_a, scores_b, lost, gained):
    """Wrong: asks whether A's own evidence is positive."""
    e = scores_a.gather(1, lost).sum(1) - scores_a.gather(1, gained).sum(1)
    return (e > 0).float().mean().item()


def _twins_ties_win(scores_a, scores_b, lost, gained):
    """Wrong: a tie counts as right, so a tally would score 1."""
    e = lambda s: s.gather(1, lost).sum(1) - s.gather(1, gained).sum(1)
    return (e(scores_a) >= e(scores_b)).float().mean().item()


def _twins_only_lost(scores_a, scores_b, lost, gained):
    """Wrong: leaves out the gained passages."""
    d = scores_a.gather(1, lost).sum(1) - scores_b.gather(1, lost).sum(1)
    return ((d > 0).float() + 0.5 * (d == 0).float()).mean().item()


def _twins_exact_ties_only(scores_a, scores_b, lost, gained):
    """Wrong: rounding noise decides pairs that should be ties."""
    d = (scores_a - scores_b).gather(1, lost).sum(1) - (scores_a - scores_b).gather(1, gained).sum(1)
    return ((d > 0).float() + 0.5 * (d == 0).float()).mean().item()


def _probe_edit_one_after_another(x, W, b, target):
    """Wrong: sets the scores one by one, and each step spoils the last."""
    x = x.clone()
    for k in range(W.shape[1]):
        w = W[:, k]
        x = x + ((target[:, k] - (x * w).sum(-1) - b[:, k]) / (w * w).sum(-1))[:, None] * w
    return x


def _probe_edit_ignores_bias(x, W, b, target):
    """Wrong: forgets the bias."""
    return S.probe_edit(x, W, t.zeros_like(b), target)


def _probe_edit_in_place(x, W, b, target):
    """Wrong: changes x."""
    x += S.probe_edit(x, W, b, target) - x
    return x


def _probe_edit_not_smallest(x, W, b, target):
    """Wrong: the scores are right, but the step has a part no probe sees."""
    out = S.probe_edit(x, W, b, target)
    extra = t.ones_like(x)
    unseen = extra - (W.transpose(1, 2) @ t.linalg.solve(W @ W.transpose(1, 2), W @ extra[:, :, None]))[:, :, 0]
    return out + unseen


def _swap_late_binding(model, donor_tokens, positions, layers):
    """Wrong: every function uses the last layer's donor state."""
    donor = model(donor_tokens, cache=True)[1]
    rows, out = t.arange(len(donor_tokens))[:, None], {}
    for layer in layers:
        def fn(x):
            x = x.clone()
            x[rows, positions] = donor[layer][rows, positions]
            return x
        out[layer] = fn
    return out


def _swap_in_place(model, donor_tokens, positions, layers):
    """Wrong: writes into the running residual stream."""
    donor = model(donor_tokens, cache=True)[1]
    rows = t.arange(len(donor_tokens))[:, None]
    def make(layer):
        def fn(x):
            x[rows, positions] = donor[layer][rows, positions]
            return x
        return fn
    return {layer: make(layer) for layer in layers}


def _swap_same_positions_in_all_rows(model, donor_tokens, positions, layers):
    """Wrong: x[:, positions[0]] uses the first row's positions everywhere."""
    donor = model(donor_tokens, cache=True)[1]
    def make(layer):
        def fn(x):
            x = x.clone()
            x[:, positions[0]] = donor[layer][:, positions[0]]
            return x
        return fn
    return {layer: make(layer) for layer in layers}


def _edits_control_from_b(model, batch, weights):
    """Wrong: the control's donor is maze B, where the other square hasn't been turned."""
    out = S.compare_edits(model, batch, weights)
    out["other square: state of C"] = (batch["a"], S.swap_patch(model, batch["b"], batch["elsewhere"], range(1, model.n_layers + 1)))
    return out


def _edits_probe_targets_flipped(model, batch, weights):
    """Wrong: pushes the lost passages to open."""
    flipped = {**batch, "lost": batch["gained"], "gained": batch["lost"]}
    out = S.compare_edits(model, batch, weights)
    out["ADJ_END: probe says B"] = S.compare_edits(model, flipped, weights)["ADJ_END: probe says B"]
    return out


def _edits_include_embeddings(model, batch, weights):
    """Wrong: also swaps at layer 0, which hands the solver maze B."""
    out = S.compare_edits(model, batch, weights)
    out["traded tokens: state of B"] = (batch["a"], S.swap_patch(model, batch["b"], batch["traded"], range(model.n_layers + 1)))
    return out


def _edits_probe_from_clean_run(model, batch, weights):
    """Wrong: writes an edited copy of the clean run's state instead of editing what arrives."""
    out = S.compare_edits(model, batch, weights)
    clean = model(batch["a"], cache=True)[1]
    rows, end = t.arange(len(batch["a"])), batch["end"][:, 0]
    good = out["ADJ_END: probe says B"][1]
    def make(layer):
        fixed = good[layer](clean[layer])[rows, end]
        def fn(x):
            x = x.clone()
            x[rows, end] = fixed + 0.1
            return x
        return fn
    out["ADJ_END: probe says B"] = (batch["a"], {layer: make(layer) for layer in good})
    return out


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
        ("test_ridge_probe_predict", _ridge_no_bias),
        ("test_ridge_probe_predict", _ridge_test_statistics),
        ("test_rollout_model", _rollout_ignores_batch),
        ("test_count_cells", _count_whole_row),
        ("test_count_cells", _count_first_tokens),
        ("test_count_cells", _count_present),
        ("test_twin_accuracy", _twins_against_zero),
        ("test_twin_accuracy", _twins_ties_win),
        ("test_twin_accuracy", _twins_only_lost),
        ("test_twin_accuracy", _twins_exact_ties_only),
        ("test_probe_edit", _probe_edit_one_after_another),
        ("test_probe_edit", _probe_edit_ignores_bias),
        ("test_probe_edit", _probe_edit_in_place),
        ("test_probe_edit", _probe_edit_not_smallest),
        ("test_swap_patch", _swap_late_binding),
        ("test_swap_patch", _swap_in_place),
        ("test_swap_patch", _swap_same_positions_in_all_rows),
        ("test_compare_edits", _edits_control_from_b),
        ("test_compare_edits", _edits_probe_targets_flipped),
        ("test_compare_edits", _edits_include_embeddings),
        ("test_compare_edits", _edits_probe_from_clean_run),
    ],
)
def test_wrong_variants_fail(name, wrong):
    fails(getattr(tests, name), wrong)


# ---- correct answers written differently must pass ----------------------------------------------------------------------


def _count_with_a_loop(tokens):
    out = t.zeros(len(tokens), S.N_CELLS, device=tokens.device)
    for i, row in enumerate(tokens.tolist()):
        for c in row[: row.index(S.ADJ_END)]:
            out[i, c] += 1
    return out


def _twins_with_a_loop(scores_a, scores_b, lost, gained):
    right = 0.0
    for a, b, l, g in zip(scores_a, scores_b, lost, gained):
        d = float(a[l].sum() - a[g].sum() - b[l].sum() + b[g].sum())
        right += 0.5 if abs(d) < 1e-4 else float(d > 0)
    return right / len(lost)


def _probe_edit_pinv(x, W, b, target):
    return x + t.einsum("ndk,nk->nd", t.linalg.pinv(W), target - t.einsum("nkd,nd->nk", W, x) - b)


def _swap_with_scatter(model, donor_tokens, positions, layers):
    donor = [r.clone() for r in model(donor_tokens, cache=True)[1]]
    def fn(x, layer):
        index = positions[:, :, None].expand(-1, -1, x.shape[-1])
        return x.scatter(1, index, donor[layer].gather(1, index))
    return {layer: (lambda x, layer=layer: fn(x, layer)) for layer in layers}


@pytest.mark.parametrize(
    "name, other",
    [
        ("test_count_cells", _count_with_a_loop),
        ("test_twin_accuracy", _twins_with_a_loop),
        ("test_probe_edit", _probe_edit_pinv),
        ("test_swap_patch", _swap_with_scatter),
    ],
)
def test_other_correct_answers_pass(name, other):
    getattr(tests, name)(other)


# ---- the twins ----------------------------------------------------------------------------------------------------------


def test_twins_share_every_count_and_differ_in_two_tokens():
    twins = S.find_twins(S.generate_puzzles(400, seed=77))
    assert len(twins) > 10
    batch = S.twin_batch(twins)
    assert t.equal(S.count_cells(batch["a"]), S.count_cells(batch["b"])) and t.equal(S.count_cells(batch["a"]), S.count_cells(batch["c"]))
    for i, w in enumerate(twins):
        rows = {k: batch[k][i].tolist() for k in "abc"}
        end = rows["a"].index(S.ADJ_END)
        mazes = {k: frozenset(S.pair(*r[j : j + 2]) for j in range(0, end, 2)) for k, r in rows.items()}
        assert mazes == {"a": w.puzzle.maze.edges, "b": w.turned.edges, "c": w.control[2].edges}
        assert [j for j in range(len(rows["a"])) if rows["a"][j] != rows["b"][j]] == sorted(batch["traded"][i].tolist())
        assert [j for j in range(len(rows["a"])) if rows["a"][j] != rows["c"][j]] == sorted(batch["elsewhere"][i].tolist())
        o, g = w.puzzle.origin, w.puzzle.target
        assert S.bfs_shortest_path(w.puzzle.maze, o, g) == w.old_path == S.bfs_shortest_path(w.control[2], o, g)
        assert S.bfs_shortest_path(w.turned, o, g) == w.new_path != w.old_path
        assert all(S.count_shortest(m, o, g) == 1 for m in (w.puzzle.maze, w.turned))
        assert rows["a"][batch["fork"][i]] == w.old_path[w.fork] == w.new_path[w.fork] and rows["a"][batch["goal"][i, 0]] == g
        exits = {S.pair(w.old_path[w.fork], int(batch[k][i])) for k in ("old", "new")}
        both_open = exits <= w.puzzle.maze.edges and exits <= w.turned.edges
        assert both_open == (w.ahead >= 1)
