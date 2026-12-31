# %%


import math
import os
import random
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # our sequences grow while we decode; this keeps PyTorch from hoarding memory

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import Tensor, nn
from torch.nn import functional as F
from tqdm.auto import tqdm

chapter = "chapter14_jepa_world_models"
section = "part5_maze_transformers"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part5_maze_transformers.tests as tests
import part5_maze_transformers.utils as utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
MAIN = __name__ == "__main__"
if MAIN:
    t.set_num_threads(min(8, t.get_num_threads()))
    t.backends.cuda.matmul.allow_tf32 = True
    plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})

# %%

GRID = 7  # a cell's token is row * GRID + column, for every maze size
N_CELLS = GRID * GRID
PAD, ADJ_END, ORIGIN, TARGET, PATH_START, PATH_END = range(N_CELLS, N_CELLS + 6)
VOCAB = N_CELLS + 6
MAX_LEN = 160
DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left
SIZE = 6  # the size of every training maze


@dataclass(frozen=True)
class Maze:
    size: int
    edges: frozenset  # the open passages, each (a, b) with a < b, a and b cell tokens

    def neighbours(self, cell: int) -> list[int]:
        """The cells you can step to from `cell` (in up, right, down, left order)."""
        r, c = divmod(cell, GRID)
        out = []
        for dr, dc in DIRS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < self.size and 0 <= cc < self.size:
                other = rr * GRID + cc
                if (min(cell, other), max(cell, other)) in self.edges:
                    out.append(other)
        return out


@dataclass(frozen=True)
class Puzzle:
    maze: Maze
    origin: int
    target: int


def grid_edges(size: int) -> list[tuple[int, int]]:
    """Every pair of neighbouring cells in a size x size grid, open or walled, as (a, b) with a < b."""
    out = []
    for r in range(size):
        for c in range(size):
            a = r * GRID + c
            if c + 1 < size:
                out.append((a, a + 1))
            if r + 1 < size:
                out.append((a, a + GRID))
    return out


GRID_EDGES = grid_edges(SIZE)  # the 60 neighbouring pairs of a 6x6 grid
EDGE_INDEX = {edge: i for i, edge in enumerate(GRID_EDGES)}

# %%

def bfs_shortest_path(maze: Maze, origin: int, target: int) -> tuple[int, ...] | None:
    """A shortest path from origin to target as a tuple of cells, or None if there is none."""
    parent = {origin: None}
    queue = deque([origin])
    while queue:
        cell = queue.popleft()
        if cell == target:
            break
        for nxt in maze.neighbours(cell):
            if nxt not in parent:
                parent[nxt] = cell
                queue.append(nxt)
    if target not in parent:
        return None
    path = [target]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return tuple(reversed(path))


def distance_map(maze: Maze, target: int) -> dict[int, int]:
    """The number of steps from each cell that can reach `target` to `target`."""
    dist = {target: 0}
    queue = deque([target])
    while queue:
        cell = queue.popleft()
        for nxt in maze.neighbours(cell):
            if nxt not in dist:
                dist[nxt] = dist[cell] + 1
                queue.append(nxt)
    return dist


if MAIN:
    tests.test_bfs_shortest_path(bfs_shortest_path)
    tests.test_distance_map(distance_map)

# %%

def generate_maze(seed: int, size: int = SIZE, extra_edges: int = 6) -> Maze:
    """A random connected maze: a spanning tree of the size x size grid plus `extra_edges` loop-making passages."""
    rng = random.Random(seed)
    pairs = grid_edges(size)
    rng.shuffle(pairs)
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    opened, skipped = [], []
    for a, b in pairs:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_a] = root_b
            opened.append((a, b))
        else:
            skipped.append((a, b))
    return Maze(size, frozenset(opened + skipped[:extra_edges]))


if MAIN:
    tests.test_generate_maze(generate_maze)

# %%

def generate_puzzles(count, seed, size=SIZE, extra_edges=(3, 9), min_distance=5, exclude=frozenset()):
    """`count` puzzles on distinct mazes (none in `exclude`). `extra_edges` is an int, or a (low, high) range."""
    rng = random.Random(seed)
    puzzles, seen, counter = [], set(), seed * 1_000_003
    cells = [r * GRID + c for r in range(size) for c in range(size)]
    while len(puzzles) < count:
        counter += 1
        extra = rng.randint(*extra_edges) if isinstance(extra_edges, tuple) else extra_edges
        maze = generate_maze(counter, size, extra)
        if maze.edges in exclude or maze.edges in seen:
            continue
        for _ in range(20):
            origin, target = rng.sample(cells, 2)
            path = bfs_shortest_path(maze, origin, target)
            if path is not None and len(path) - 1 >= min_distance:
                puzzles.append(Puzzle(maze, origin, target))
                seen.add(maze.edges)
                break
    return puzzles

# %%

if MAIN:
    train_puzzles = generate_puzzles(60_000, seed=1)
    train_keys = frozenset(p.maze.edges for p in train_puzzles)
    held_puzzles = generate_puzzles(400, seed=2, exclude=train_keys)
    sample = held_puzzles[0]
    sample_path = bfs_shortest_path(sample.maze, sample.origin, sample.target)
    print(f"One shortest path: {sample_path}")
    print(f"{len(train_puzzles)} training mazes; sample maze has {len(sample.maze.edges)} passages, shortest path {len(sample_path) - 1} steps")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
    utils.plot_maze(axes[0], sample.maze, origin=sample.origin, target=sample.target, title="A 6x6 maze with loops")
    utils.plot_maze(axes[1], sample.maze, path=sample_path, origin=sample.origin, target=sample.target, title="Its shortest path (BFS)")
    plt.show()

# %%

def tokenize_maze_adjacency(puzzle: Puzzle, order_seed: int = 0, with_path: bool = True) -> tuple[list[int], int]:
    """Tokens for the adjacency list, the question and (optionally) the BFS path, and the index of the first path token."""
    rng = random.Random(order_seed)
    edges = sorted(puzzle.maze.edges)
    rng.shuffle(edges)
    tokens: list[int] = []
    for a, b in edges:
        tokens += [a, b] if rng.random() < 0.5 else [b, a]
    tokens += [ADJ_END, ORIGIN, puzzle.origin, TARGET, puzzle.target, PATH_START]
    prefix_len = len(tokens)
    if with_path:
        tokens += list(bfs_shortest_path(puzzle.maze, puzzle.origin, puzzle.target)) + [PATH_END]
    return tokens, prefix_len


if MAIN:
    tests.test_tokenize_maze_adjacency(tokenize_maze_adjacency)

# %%

def batch_tokens(puzzles, seed=0, with_path=True):
    """Tokenise puzzles into one right-padded LongTensor [batch, length], and the prefix lengths [batch]."""
    rows, prefix_lens = [], []
    for i, puzzle in enumerate(puzzles):
        tokens, prefix_len = tokenize_maze_adjacency(puzzle, seed * 10_007 + i, with_path)
        rows.append(tokens)
        prefix_lens.append(prefix_len)
    x = t.full((len(rows), max(len(r) for r in rows)), PAD, dtype=t.long)
    for i, row in enumerate(rows):
        x[i, : len(row)] = t.tensor(row)
    return x, t.tensor(prefix_lens)

# %%

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: Tensor, return_pattern: bool = False):
        batch, seq, d_model = x.shape
        q, k, v = self.qkv(x).view(batch, seq, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d_head)
        future = t.triu(t.ones(seq, seq, dtype=t.bool, device=x.device), diagonal=1)
        pattern = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
        out = self.out((pattern @ v).transpose(1, 2).reshape(batch, seq, d_model))
        return (out, pattern) if return_pattern else out


if MAIN:
    tests.test_causal_self_attention(CausalSelfAttention)

# %%

class Block(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x, return_pattern=False):
        if return_pattern:
            attn_out, pattern = self.attn(self.ln1(x), True)
        else:
            attn_out, pattern = self.attn(self.ln1(x)), None
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return (x, pattern) if return_pattern else x


class MazeTransformer(nn.Module):
    def __init__(self, n_layers=4, d_model=128, n_heads=4):
        super().__init__()
        self.n_layers = n_layers
        self.tok = nn.Embedding(VOCAB, d_model)
        self.pos = nn.Embedding(MAX_LEN, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_heads) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, VOCAB, bias=False)

    def forward(self, tokens, cache=False, patch=None):
        """Logits [batch, seq, vocab]. With cache=True also return the residual stream after 0, 1, ..., n_layers blocks
        and each block's attention pattern. `patch = {layer: fn, ...}` replaces the residual stream after `layer` blocks
        by `fn(resid)`; layer 0 is the embeddings."""
        patch = patch or {}
        x = self.tok(tokens) + self.pos(t.arange(tokens.shape[1], device=tokens.device))
        resid, patterns = [], []
        for i, block in enumerate(self.blocks):
            if i in patch:
                x = patch[i](x)
            resid.append(x)
            if cache:
                x, pattern = block(x, True)
                patterns.append(pattern)
            else:
                x = block(x)
        if self.n_layers in patch:
            x = patch[self.n_layers](x)
        resid.append(x)
        logits = self.unembed(self.ln_f(x))
        return (logits, resid, patterns) if cache else logits

# %%

def path_loss(logits: Tensor, tokens: Tensor, prefix_len: Tensor) -> Tensor:
    """Mean cross-entropy over path tokens. logits [batch, seq, vocab], tokens [batch, seq], prefix_len [batch]."""
    batch, seq, vocab = logits.shape
    positions = t.arange(seq - 1, device=tokens.device)[None]
    is_answer = (positions >= (prefix_len[:, None] - 1)) & (tokens[:, 1:] != PAD)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, vocab), tokens[:, 1:].reshape(-1), reduction="none").view(batch, seq - 1)
    return (loss * is_answer).sum() / is_answer.sum()


if MAIN:
    tests.test_path_loss(path_loss)

# %%

class BatchMaker:
    """Training rows in the format of tokenize_maze_adjacency, with a fresh random passage order and orientation, built on the GPU."""

    def __init__(self, puzzles):
        n, most = len(puzzles), max(len(p.maze.edges) for p in puzzles)
        paths = [bfs_shortest_path(p.maze, p.origin, p.target) + (PATH_END,) for p in puzzles]
        longest = max(len(path) for path in paths)
        self.edges = t.tensor([sorted(p.maze.edges) + [(PAD, PAD)] * (most - len(p.maze.edges)) for p in puzzles], device=device)
        self.n_edges = t.tensor([len(p.maze.edges) for p in puzzles], device=device)
        self.tail = t.tensor(  # the question and the answer, everything after the list
            [[ADJ_END, ORIGIN, p.origin, TARGET, p.target, PATH_START, *path] + [PAD] * (longest - len(path)) for p, path in zip(puzzles, paths)], device=device
        )
        self.n, self.most = n, most

    def __call__(self, index):
        """Tokens [batch, seq] and prefix lengths [batch] for the puzzles in `index`."""
        n_edges, batch = self.n_edges[index], len(index)
        unused = t.arange(self.most, device=device)[None] >= n_edges[:, None]
        order = (t.rand(batch, self.most, device=device) + 2 * unused).argsort(1)  # unused slots go last
        edges = self.edges[index].gather(1, order[:, :, None].expand(-1, -1, 2))
        flip = t.rand(batch, self.most, 1, device=device) < 0.5
        x = t.full((batch, 2 * self.most + self.tail.shape[1]), PAD, device=device)
        x[:, : 2 * self.most] = t.where(flip, edges.flip(-1), edges).flatten(1)
        x.scatter_(1, 2 * n_edges[:, None] + t.arange(self.tail.shape[1], device=device), self.tail[index])
        return x, 2 * n_edges + 6


def train_maze_transformer(make_batch, n_layers=4, steps=12_000, batch_size=128, lr=1e-3, seed=0, progress=True):
    """Train a MazeTransformer on a BatchMaker's puzzles; returns (model, list of per-step losses)."""
    t.manual_seed(seed)
    model = MazeTransformer(n_layers).to(device)
    opt = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=device.type == "cuda")
    sched = t.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    losses = []
    for _ in tqdm(range(steps), disable=not progress, desc=f"{n_layers}-layer"):
        x, prefix_len = make_batch(t.randint(make_batch.n, (batch_size,), device=device))
        with t.autocast(device.type, dtype=t.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        loss = path_loss(logits.float(), x, prefix_len)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.detach())
    return model.eval(), t.stack(losses).tolist()

# %%

if MAIN:
    make_batch = BatchMaker(train_puzzles)
    for row, puzzle in zip(make_batch(t.arange(20, device=device))[0].tolist(), train_puzzles):
        list_end = row.index(ADJ_END)
        assert {tuple(sorted(row[k : k + 2])) for k in range(0, list_end, 2)} == puzzle.maze.edges, "a row lists other passages than its maze has"
        assert row[list_end : row.index(PATH_END) + 1] == tokenize_maze_adjacency(puzzle)[0][2 * len(puzzle.maze.edges) :]
    
    start = time.time()
    model, train_losses = train_maze_transformer(make_batch)
    print(f"trained in {time.time() - start:.0f}s on {device}; final loss {np.mean(train_losses[-200:]):.3f}")
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(range(100, len(train_losses) + 1), np.convolve(train_losses, np.ones(100) / 100, mode="valid"), color="#1c7ed6", label="solver")
    ax.axhline(math.log(2), ls="--", color="#6c757d", label="p(correct token) = 1/2")
    ax.legend(fontsize=8)
    ax.set(xlabel="training step", ylabel="loss on path tokens (100-step mean)", yscale="log", title="The maze solver's training loss")
    plt.show()

# %%

@t.no_grad()
def rollout_model(model, puzzles, constrain=False, max_steps=40, patch=None, batch=None):
    """Greedy decoding. Returns one list of generated path tokens (before PATH_END) per puzzle."""
    x, prefix_len = batch if batch is not None else batch_tokens(puzzles, seed=5, with_path=False)
    n = len(puzzles)
    seq = t.full((n, MAX_LEN), PAD, dtype=t.long, device=device)
    seq[:, : x.shape[1]] = x.to(device)
    pos = prefix_len.to(device).clone()
    rows = t.arange(n, device=device)
    done = [False] * n
    paths: list[list[int]] = [[] for _ in puzzles]
    for _ in range(max_steps):
        logits = model(seq[:, : int(pos.max()) + 1], patch=patch)[rows, pos - 1]
        if constrain:
            allowed = t.zeros(n, VOCAB, dtype=t.bool)
            for i, puzzle in enumerate(puzzles):
                if not paths[i]:
                    allowed[i, puzzle.origin] = True
                else:
                    allowed[i, puzzle.maze.neighbours(paths[i][-1])] = True
                    if paths[i][-1] == puzzle.target:
                        allowed[i, PATH_END] = True
            logits = logits.masked_fill(~allowed.to(device), float("-inf"))
        nxt = logits.argmax(-1)
        for i, token in enumerate(nxt.tolist()):
            if not done[i] and token != PATH_END:
                paths[i].append(token)
            done[i] = done[i] or token == PATH_END
        seq[rows, pos] = nxt
        pos = pos + 1
        if all(done):
            break
    return paths


if MAIN:
    tests.test_rollout_model(rollout_model)

# %%

def score_rollouts(paths: list[list[int]], puzzles: list[Puzzle]) -> dict[str, float]:
    """The shares of legal, goal-reaching and optimal paths."""
    if not puzzles or len(paths) != len(puzzles):
        raise ValueError("Provide at least one puzzle and exactly one path per puzzle.")
    legal = reach = optimal = 0
    for path, puzzle in zip(paths, puzzles):
        ok = len(path) > 0 and path[0] == puzzle.origin and all(0 <= c < N_CELLS for c in path)
        ok = ok and all(b in puzzle.maze.neighbours(a) for a, b in zip(path, path[1:]))
        reaches = ok and path[-1] == puzzle.target
        legal += ok
        reach += reaches
        optimal += reaches and len(path) == len(bfs_shortest_path(puzzle.maze, puzzle.origin, puzzle.target))
    n = len(puzzles)
    return {"legal": legal / n, "reach": reach / n, "optimal": optimal / n}


if MAIN:
    tests.test_score_rollouts(score_rollouts)

# %%

def compare_maze_lists(model, puzzles: list[Puzzle]) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Score normal paths, swapped paths on the original maze, then swapped paths on the shown maze."""
    by_size = {}
    for i, puzzle in enumerate(puzzles):
        by_size.setdefault(len(puzzle.maze.edges), []).append(i)
    swapped = puzzles.copy()
    for group in by_size.values():
        if len(group) < 2:
            raise ValueError("Each passage count needs at least two mazes for the swap.")
        for k, i in enumerate(group):
            donor = puzzles[group[(k + 1) % len(group)]]
            swapped[i] = Puzzle(donor.maze, puzzles[i].origin, puzzles[i].target)

    original_paths = rollout_model(model, puzzles)
    wrong_paths = rollout_model(model, swapped)
    return (
        score_rollouts(original_paths, puzzles),
        score_rollouts(wrong_paths, puzzles),
        score_rollouts(wrong_paths, swapped),
    )


if MAIN:
    tests.test_compare_maze_lists(compare_maze_lists)

# %%

if MAIN:
    def template_path(puzzle):
        """Wall-blind baseline: step along the row to the target's row, then along the column."""
        (r, c), (tr, tc) = divmod(puzzle.origin, GRID), divmod(puzzle.target, GRID)
        cells = [puzzle.origin]
        while r != tr:
            r += 1 if tr > r else -1
            cells.append(r * GRID + c)
        while c != tc:
            c += 1 if tc > c else -1
            cells.append(r * GRID + c)
        return cells
    
    
    splits = {
        "more loops": generate_puzzles(400, seed=3, extra_edges=(12, 14), exclude=train_keys),
        "fewer loops": generate_puzzles(400, seed=4, extra_edges=(0, 1), exclude=train_keys),
        "5x5 maze": generate_puzzles(400, seed=5, size=5, extra_edges=(2, 6)),
        "7x7 maze": generate_puzzles(400, seed=6, size=7, extra_edges=(4, 9)),
    }
    normal, wrong_on_original, shown_ok = compare_maze_lists(model, held_puzzles)
    behaviour = {"held-out mazes": normal}
    for name, puzzles in splits.items():
        behaviour[name] = score_rollouts(rollout_model(model, puzzles), puzzles)
    behaviour["wall-blind baseline"] = score_rollouts([template_path(p) for p in held_puzzles], held_puzzles)
    behaviour["swapped (original maze)"] = wrong_on_original
    behaviour["swapped (shown maze)"] = shown_ok
    behaviour["constrained"] = score_rollouts(rollout_model(model, held_puzzles, constrain=True), held_puzzles)
    
    print(f"{'':45s} {'legal':>6s} {'reach':>6s} {'optimal':>8s}")
    for name, scores in behaviour.items():
        print(f"{name:45s} {scores['legal']:6.3f} {scores['reach']:6.3f} {scores['optimal']:8.3f}")
    
    fig, ax = plt.subplots(figsize=(11, 3.8))
    utils.grouped_bars(ax, [name.replace(" (", "\n(").replace(" baseline", "\nbaseline") for name in behaviour], {k: [s[k] for s in behaviour.values()] for k in ("legal", "reach", "optimal")},
                       ["#74c0fc", "#1c7ed6", "#0b2f66"], ylabel="share of paths", title="Which maze does the solver follow?")
    ax.legend(loc="upper center", ncol=3, fontsize=8)
    plt.show()

# %%

def edge_labels(maze: Maze) -> Tensor:
    """1.0 where a neighbouring pair of the 6x6 grid is an open passage, else 0.0; shape [60], in the order of GRID_EDGES."""
    return t.tensor([float(edge in maze.edges) for edge in GRID_EDGES])


@t.no_grad()
def residuals_at(model, tokens, positions, batch_size=250):
    """The residual stream after 0, 1, ..., n_layers blocks at one position per row: n_layers + 1 tensors [n_rows, d_model]."""
    out = [[] for _ in range(model.n_layers + 1)]
    for i in range(0, len(tokens), batch_size):
        _, resid, _ = model(tokens[i : i + batch_size].to(device), cache=True)
        here = positions[i : i + batch_size].to(device)
        for layer, r in enumerate(resid):
            out[layer].append(r[t.arange(len(r), device=device), here].float())
    return [t.cat(chunks) for chunks in out]

# %%

def ridge_probe_predict(x_train: Tensor, y_train: Tensor, x_test: Tensor, lam: float = 10.0) -> Tensor:
    """Ridge regression from features to targets. x [n, d], y [n, k]; returns predictions [n_test, k]."""
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    ones = lambda x: t.ones(len(x), 1, device=x.device, dtype=x.dtype)
    a_train = t.cat([(x_train - mean) / std, ones(x_train)], dim=1)
    a_test = t.cat([(x_test - mean) / std, ones(x_test)], dim=1)
    gram = a_train.T @ a_train + lam * t.eye(a_train.shape[1], device=x_train.device, dtype=x_train.dtype)
    weights = t.linalg.solve(gram, a_train.T @ y_train)
    return a_test @ weights


if MAIN:
    tests.test_ridge_probe_predict(ridge_probe_predict)

# %%

if MAIN:
    probe_puzzles = generate_puzzles(4000, seed=11, exclude=train_keys)
    y_probe = t.stack([edge_labels(p.maze) for p in probe_puzzles]).to(device)
    y_held = t.stack([edge_labels(p.maze) for p in held_puzzles]).to(device)
    x_probe, prefix_probe = batch_tokens(probe_puzzles, seed=5, with_path=False)
    x_held, prefix_held = batch_tokens(held_puzzles, seed=5, with_path=False)
    states_probe = residuals_at(model, x_probe, prefix_probe - 6)  # ADJ_END sits six tokens before the first path token
    states_held = residuals_at(model, x_held, prefix_held - 6)
    
    
    def open_accuracy(pred, y):
        return ((pred > 0) == (y > 0.5)).float().mean().item()
    
    
    probe_acc = [open_accuracy(ridge_probe_predict(sp, 2 * y_probe - 1, sh), y_held) for sp, sh in zip(states_probe, states_held)]
    shuffled = y_probe[t.randperm(len(y_probe), generator=t.Generator().manual_seed(0)).to(device)]
    random_acc = [open_accuracy(ridge_probe_predict(sp, 2 * shuffled - 1, sh), y_held) for sp, sh in zip(states_probe, states_held)]
    prior = y_probe.mean(0) > 0.5
    baseline_acc = (prior[None] == (y_held > 0.5)).float().mean().item()
    best_layer = int(np.argmax(probe_acc))
    print(f"The majority rule predicts open on {prior.sum().item()} of {len(prior)} pairs and scores {baseline_acc:.3f}.")
    print("blocks   probe  random labels")
    for layer, (a, r) in enumerate(zip(probe_acc, random_acc)):
        print(f"{layer:6d}   {a:.3f}  {r:.3f}")
    
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(range(5), probe_acc, "o-", color="#c1121f", label="probe")
    ax.axhline(baseline_acc, color="#6c757d", ls="--", label="majority rule")
    ax.plot(range(5), random_acc, "s:", color="#adb5bd", label="random labels")
    ax.set(xlabel="residual stream after this many blocks (0 = embeddings)", ylabel="accuracy on held-out mazes", ylim=(0.5, 1.0), xticks=range(5),
           title="Is each passage open? Probe at ADJ_END")
    ax.legend(fontsize=8)
    plt.show()

# %%

def count_cells(tokens: Tensor) -> Tensor:
    """How often each cell appears in the passage list (before ADJ_END). tokens [n, seq] -> [n, N_CELLS]."""
    in_list = (tokens == ADJ_END).cumsum(1) == 0
    return t.stack([((tokens == cell) & in_list).sum(1) for cell in range(N_CELLS)], dim=1).float()


if MAIN:
    tests.test_count_cells(count_cells)

# %%

if MAIN:
    tally_probe, tally_held = count_cells(x_probe).to(device), count_cells(x_held).to(device)
    tally_acc = open_accuracy(ridge_probe_predict(tally_probe, 2 * y_probe - 1, tally_held), y_held)
    
    t.manual_seed(100)
    untrained = MazeTransformer().to(device).eval()
    untrained_probe = residuals_at(untrained, x_probe, prefix_probe - 6)
    untrained_held = residuals_at(untrained, x_held, prefix_held - 6)
    untrained_acc = [open_accuracy(ridge_probe_predict(a, 2 * y_probe - 1, b), y_held) for a, b in zip(untrained_probe, untrained_held)]
    
    print(f"majority rule               {baseline_acc:.3f}")
    print(f"untrained transformer, best {max(untrained_acc):.3f}")
    print(f"trained solver, best        {max(probe_acc):.3f}")
    print(f"tally of the cells          {tally_acc:.3f}")

# %%

def pair(a, b):
    return (min(a, b), max(a, b))


def count_shortest(maze, origin, target):
    """The number of different shortest routes from origin to target."""
    dist = distance_map(maze, target)
    ways = {target: 1}
    for cell in sorted(dist, key=dist.get):
        if cell != target:
            ways[cell] = sum(ways[n] for n in maze.neighbours(cell) if dist[n] == dist[cell] - 1)
    return ways.get(origin, 0)


def quarter_turns(maze):
    """Every (lost, gained, turned maze): a 2x2 square whose two parallel passages `lost` turn into `gained`, with the maze still connected."""
    out = []
    for r in range(maze.size - 1):
        for c in range(maze.size - 1):
            a, b, below_a, below_b = [(r + dr) * GRID + c + dc for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1))]
            flat, upright = ((a, b), (below_a, below_b)), ((a, below_a), (b, below_b))
            for lost, gained in ((flat, upright), (upright, flat)):
                if all(e in maze.edges for e in lost) and not any(e in maze.edges for e in gained):
                    turned = Maze(maze.size, (maze.edges - set(lost)) | set(gained))
                    if len(distance_map(turned, 0)) == maze.size**2:
                        out.append((lost, gained, turned))
    return out


@dataclass(frozen=True)
class Twin:
    puzzle: Puzzle  # maze A with its origin and target
    turned: Maze  # maze B: one square of A given a quarter turn
    lost: tuple  # the two passages only A has
    gained: tuple  # the two passages only B has
    old_path: tuple  # the shortest route in A
    new_path: tuple  # the shortest route in B
    fork: int  # old_path[fork] == new_path[fork] is the last cell the routes share
    ahead: int  # how many steps after the fork a route first meets a changed passage (0 = right at the fork)
    control: tuple  # (lost, gained, turned maze) for another square, whose turn leaves the shortest route as it was


def find_twins(puzzles, seed=0):
    """At most one Twin per puzzle, chosen by the mazes alone."""
    rng, twins = random.Random(seed), []
    for p in puzzles:
        if count_shortest(p.maze, p.origin, p.target) != 1:
            continue
        old = bfs_shortest_path(p.maze, p.origin, p.target)
        found, controls = [], []
        for lost, gained, turned in quarter_turns(p.maze):
            if count_shortest(turned, p.origin, p.target) != 1:
                continue
            new = bfs_shortest_path(turned, p.origin, p.target)
            if new == old:
                controls.append((lost, gained, turned))
                continue
            fork = next(i for i in range(len(old)) if old[i] != new[i]) - 1
            meets = [i for path, changed in ((old, lost), (new, gained)) for i, step in enumerate(zip(path, path[1:])) if pair(*step) in changed]
            found.append((turned, lost, gained, old, new, fork, min(meets) - fork))
        if found:
            twin = rng.choice(found)
            controls = [c for c in controls if not set(c[0]) & set(twin[1])]
            if controls:
                twins.append(Twin(p, *twin, rng.choice(controls)))
    return twins


def trade_places(tokens, lost, gained):
    """Turn passages `lost` into `gained` by letting two second tokens trade places. Returns the row before and after, and the two positions.
    (If needed, the second passage is first written the other way round, in both rows.)"""
    before = list(tokens)
    slot = {pair(before[2 * k], before[2 * k + 1]): 2 * k for k in range(before.index(ADJ_END) // 2)}
    s, u = slot[lost[0]], slot[lost[1]]
    if pair(before[s], before[u + 1]) not in gained:
        before[u], before[u + 1] = before[u + 1], before[u]
    after = list(before)
    after[s + 1], after[u + 1] = before[u + 1], before[s + 1]
    return before, after, (s + 1, u + 1)


def twin_batch(twins, seed=5):
    """Token rows and the positions we need, as a dict. Each row holds the list, the question and the route up to the fork."""
    rows = {"a": [], "b": [], "c": []}
    traded, elsewhere, prefix = [], [], []
    for i, twin in enumerate(twins):
        tokens, prefix_len = tokenize_maze_adjacency(twin.puzzle, seed * 10_007 + i, with_path=False)
        tokens, _, _ = trade_places(tokens, *twin.control[:2])
        a, b, here = trade_places(tokens, twin.lost, twin.gained)
        _, c, there = trade_places(a, *twin.control[:2])
        for name, row in zip("abc", (a, b, c)):
            rows[name].append(row + list(twin.old_path[: twin.fork + 1]))
        traded.append(here)
        elsewhere.append(there)
        prefix.append(prefix_len)
    longest = max(len(r) for r in rows["a"])
    out = {name: t.tensor([r + [PAD] * (longest - len(r)) for r in rs], device=device) for name, rs in rows.items()}
    to = lambda values: t.tensor(values, device=device)
    prefix = to(prefix)
    return out | {
        "prefix": prefix,  # the index of the first path token
        "traded": to(traded),  # [n, 2], the two tokens that differ between a and b
        "elsewhere": to(elsewhere),  # [n, 2], the two tokens that differ between a and c
        "end": prefix[:, None] - 6,  # [n, 1], ADJ_END
        "goal": prefix[:, None] - 2,  # [n, 1], the target's cell token in the question
        "fork": prefix + to([w.fork for w in twins]),  # the position of the fork cell, which predicts the next step
        "old": to([w.old_path[w.fork + 1] for w in twins]),  # the exit the shortest route in A takes
        "new": to([w.new_path[w.fork + 1] for w in twins]),  # the exit the shortest route in B takes
        "lost": to([[EDGE_INDEX[e] for e in w.lost] for w in twins]),
        "gained": to([[EDGE_INDEX[e] for e in w.gained] for w in twins]),
        "near": to([w.ahead == 0 for w in twins]),
    }

# %%

if MAIN:
    all_twins = find_twins(generate_puzzles(7500, seed=12, exclude=train_keys))
    twins = [w for w in all_twins if w.ahead == 0][:200] + [w for w in all_twins if w.ahead >= 1][:200]
    b = twin_batch(twins)
    print(f"{len(all_twins)} twins found; we keep {sum(w.ahead == 0 for w in twins)} that change right at the fork and {sum(w.ahead >= 1 for w in twins)} that change further on.")
    print("Same tally in a, b and c:", t.equal(count_cells(b["a"]), count_cells(b["b"])) and t.equal(count_cells(b["a"]), count_cells(b["c"])))
    print("Tokens that differ between a and b, per row:", sorted(set((b["a"] != b["b"]).sum(1).tolist())))
    
    show = next(w for w in twins if w.ahead == 1)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), constrained_layout=True)
    for ax, maze, path, title in zip(axes, (show.puzzle.maze, show.turned), (show.old_path, show.new_path), ("Maze A and its shortest route", "Its twin, maze B")):
        utils.plot_maze(ax, maze, path=path, origin=show.puzzle.origin, target=show.puzzle.target, title=title, fork=show.old_path[show.fork], square=show.lost)
    plt.show()

# %%

def twin_accuracy(scores_a: Tensor, scores_b: Tensor, lost: Tensor, gained: Tensor) -> float:
    """Share of twin pairs in which maze A's scores favour A more than maze B's scores do. Ties count one half."""
    evidence = lambda scores: scores.gather(1, lost).sum(1) - scores.gather(1, gained).sum(1)
    difference = evidence(scores_a) - evidence(scores_b)
    tie = difference.abs() < 1e-4
    return (((difference > 0) & ~tie).float() + 0.5 * tie.float()).mean().item()


if MAIN:
    tests.test_twin_accuracy(twin_accuracy)

# %%

if MAIN:
    def twin_scores(states_fit, states_a, states_b):
        """twin_accuracy of a ridge probe fitted on the 4,000 probe mazes."""
        pred_a, pred_b = ridge_probe_predict(states_fit, 2 * y_probe - 1, t.cat([states_a, states_b])).chunk(2)
        return twin_accuracy(pred_a, pred_b, b["lost"], b["gained"])
    
    
    end = b["end"][:, 0]
    solver_a, solver_b = residuals_at(model, b["a"], end), residuals_at(model, b["b"], end)
    untrained_a, untrained_b = residuals_at(untrained, b["a"], end), residuals_at(untrained, b["b"], end)
    probe_twin = [twin_scores(*s) for s in zip(states_probe, solver_a, solver_b)]
    untrained_twin = [twin_scores(*s) for s in zip(untrained_probe, untrained_a, untrained_b)]
    tally_twin = twin_scores(tally_probe, count_cells(b["a"]), count_cells(b["b"]))
    print(f"told apart, by number of blocks:  trained {[round(v, 3) for v in probe_twin]}")
    print(f"                                untrained {[round(v, 3) for v in untrained_twin]}")
    print(f"tally {tally_twin:.3f}")
    
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), constrained_layout=True)
    for ax, solver, blank, tally, title, ylabel in (
        (axes[0], probe_acc, untrained_acc, tally_acc, "Contest 1: all 60 walls", "accuracy on held-out mazes"),
        (axes[1], probe_twin, untrained_twin, tally_twin, "Contest 2: twins with the same tally", "share of twins told apart"),
    ):
        ax.plot(range(5), solver, "o-", color="#c1121f", label="probe on the trained solver")
        ax.plot(range(5), blank, "s-", color="#868e96", label="probe on an untrained transformer")
        ax.axhline(tally, color="#1c7ed6", lw=2, label="probe on the tally")
        ax.set(xlabel="blocks before ADJ_END is read", ylabel=ylabel, title=title, ylim=(0.4, 1.03), xticks=range(5))
    axes[0].axhline(baseline_acc, color="#212529", ls=":", label="majority rule")
    axes[1].axhline(0.5, color="#212529", ls=":", label="coin flip")
    for ax in axes:
        ax.legend(fontsize=8, loc="upper left" if ax is axes[0] else "center right")
    plt.show()

# %%

def probe_edit(x: Tensor, W: Tensor, b: Tensor, target: Tensor) -> Tensor:
    """Move each row of x by the smallest step after which its k probe scores W x + b equal `target`."""
    missing = target - ((W @ x[:, :, None])[:, :, 0] + b)
    coefficients = t.linalg.solve(W @ W.transpose(1, 2), missing[:, :, None])
    return x + (W.transpose(1, 2) @ coefficients)[:, :, 0]


if MAIN:
    tests.test_probe_edit(probe_edit)

# %%

@t.no_grad()
def swap_patch(model, donor_tokens: Tensor, positions: Tensor, layers) -> dict:
    """A patch {layer: fn} that copies the donor run's residual stream at positions [n, n_positions] into the current run."""
    _, donor, _ = model(donor_tokens, cache=True)
    rows = t.arange(len(donor_tokens), device=donor_tokens.device)[:, None]

    def copy_from(layer):
        def fn(x):
            x = x.clone()
            x[rows, positions] = donor[layer][rows, positions]
            return x

        return fn

    return {layer: copy_from(layer) for layer in layers}


if MAIN:
    tests.test_swap_patch(swap_patch)

# %%

def compare_edits(model, batch: dict, weights: list) -> dict:
    """The six conditions as {name: (tokens, patch)}."""
    layers = range(1, model.n_layers + 1)
    rows = t.arange(len(batch["a"]), device=batch["a"].device)
    walls = t.cat([batch["lost"], batch["gained"]], dim=1)
    target = t.tensor([-1.0, -1.0, 1.0, 1.0], device=walls.device).expand(len(walls), 4)

    def say_b(layer):
        W, bias = weights[layer]

        def fn(x):
            x = x.clone()
            x[rows, batch["end"][:, 0]] = probe_edit(x[rows, batch["end"][:, 0]], W[walls], bias[walls], target)
            return x

        return fn

    return {
        "maze A": (batch["a"], {}),
        "ADJ_END: probe says B": (batch["a"], {layer: say_b(layer) for layer in layers}),
        "ADJ_END: whole state of B": (batch["a"], swap_patch(model, batch["b"], batch["end"], layers)),
        "traded tokens: state of B": (batch["a"], swap_patch(model, batch["b"], batch["traded"], layers)),
        "other square: state of C": (batch["a"], swap_patch(model, batch["c"], batch["elsewhere"], layers)),
        "maze B": (batch["b"], {}),
    }


if MAIN:
    tests.test_compare_edits(compare_edits)

# %%

if MAIN:
    # the probes' weights: a ridge probe is affine in its input, so its output at 0 is the bias and at each unit vector (minus the bias) a weight
    probe_weights = []
    for states in states_probe:
        corners = t.cat([t.zeros(1, states.shape[1], device=device), t.eye(states.shape[1], device=device)])
        out = ridge_probe_predict(states, 2 * y_probe - 1, corners)
        probe_weights.append(((out[1:] - out[0]).T, out[0]))
    
    
    @t.no_grad()
    def at_the_fork(model, tokens, patch, batch):
        """The margin [n] and the token the solver ranks first [n], both at the fork."""
        rows = t.arange(len(tokens), device=tokens.device)
        logits = model(tokens, patch=patch)[rows, batch["fork"]]
        return logits[rows, batch["new"]] - logits[rows, batch["old"]], logits.argmax(-1)
    
    
    def interval(top, bottom=None, n_boot=2000):
        """mean(top), or mean(top) / mean(bottom), with a 95% bootstrap interval from resampling the twins."""
        top = top.cpu().numpy()
        bottom = np.ones_like(top) if bottom is None else bottom.cpu().numpy()
        rows = np.random.default_rng(0).integers(0, len(top), (n_boot, len(top)))
        ratios = top[rows].mean(1) / bottom[rows].mean(1)
        return top.mean() / bottom.mean(), *np.quantile(ratios, [0.025, 0.975])
    
    
    conditions = compare_edits(model, b, probe_weights)
    start_rows = b["a"].clone()  # the list and the question only: the solver writes the route itself
    margins, choices, routes = {}, {}, {}
    for name, (tokens, patch) in conditions.items():
        margins[name], choices[name] = at_the_fork(model, tokens, patch, b)
        prompt = tokens.masked_fill(t.arange(tokens.shape[1], device=device)[None] >= b["prefix"][:, None], PAD)
        routes[name] = rollout_model(model, [w.puzzle for w in twins], patch=patch, batch=(prompt, b["prefix"]))
    
    near = b["near"]
    print(f"{len(twins)} pairs of twins, 95% intervals in brackets")
    print(f"{'':27s} takes the new exit                       | share of the way from A's margin to B's  | writes B's")
    print(f"{'':27s} near               far                 | near                far                  | shortest route")
    for name in conditions:
        took_new = (choices[name] == b["new"]).float()
        exits = ["{:.2f} [{:.2f}, {:.2f}]".format(*interval(took_new[half])) for half in (near, ~near)]
        moved, whole_way = margins[name] - margins["maze A"], margins["maze B"] - margins["maze A"]
        shares = ["{:.3f} [{:.3f}, {:.3f}]".format(*interval(moved[half], whole_way[half])) for half in (near, ~near)]
        route = np.mean([tuple(r) == w.new_path for r, w in zip(routes[name], twins)])
        print(f"{name:27s} {exits[0]:18s} {exits[1]:19s} | {shares[0]:19s} {shares[1]:20s} | {route:.2f}")

# %%

if MAIN:
    panels = ["maze A", "ADJ_END: whole state of B", "traded tokens: state of B", "maze B"]
    # the first twin that the solver gets right in both mazes (chosen without looking at the edits)
    example = next(i for i, w in enumerate(twins) if tuple(routes["maze A"][i]) == w.old_path and tuple(routes["maze B"][i]) == w.new_path and w.fork >= 1)
    w = twins[example]
    
    fig = plt.figure(figsize=(12, 8.2), constrained_layout=True)
    grid = fig.add_gridspec(2, 4, height_ratios=(1, 1.35))
    for k, name in enumerate(panels):
        ax = fig.add_subplot(grid[0, k])
        maze = w.turned if name == "maze B" else w.puzzle.maze
        utils.plot_maze(ax, maze, path=routes[name][example], origin=w.puzzle.origin, target=w.puzzle.target, title=name, fork=w.old_path[w.fork], square=w.lost)
    ax = fig.add_subplot(grid[1, :])
    rng = np.random.default_rng(0)
    for k, name in enumerate(conditions):
        for half, shift, color, label in ((near, -0.18, "#1c7ed6", "near: the change touches the fork"), (~near, 0.18, "#f08c00", "far: the change comes later")):
            values = margins[name][half].cpu().numpy()
            ax.scatter(k + shift + rng.uniform(-0.11, 0.11, len(values)), values, s=9, alpha=0.45, color=color, lw=0, label=label if k == 0 else None)
            ax.plot([k + shift - 0.14, k + shift + 0.14], [values.mean()] * 2, color="black", lw=2.5)
            ax.text(k + shift, 19.5, f"{(choices[name] == b['new'])[half].float().mean().item():.0%}", ha="center", color=color, fontsize=12, weight="bold")
    ax.text(-0.52, 19.5, "takes the\nnew exit:", ha="right", va="center", fontsize=9)
    ax.axhline(0, color="#212529", lw=1)
    ax.set_xticks(range(len(conditions)), [name.replace(": ", ":\n") for name in conditions])
    ax.set(ylabel="← old exit      margin (logits)      new exit →", ylim=(-19, 22), xlim=(-0.5, 5.5), yticks=range(-15, 16, 5), title="What moves the solver at the fork? One dot per pair of twins, black bar = mean")
    ax.legend(loc="lower right", fontsize=9, markerscale=2)
    plt.show()

# %%

if MAIN:
    def patch_map(model, batch, half):
        """Share of the A-to-B change in mean margin when one group of positions gets B's state after 0..n_layers blocks: [groups, layers]."""
        prefix = batch["prefix"][:, None]
        seq = t.arange(batch["a"].shape[1], device=device)[None]
        traded = (seq[..., None] == batch["traded"][:, None, :]).any(-1)
        masks = {
            "the two traded tokens": traded,
            "the rest of the list": (seq < prefix - 6) & ~traded,
            "ADJ_END": seq == prefix - 6,
            "ORIGIN, o, TARGET": (seq >= prefix - 5) & (seq <= prefix - 3),
            "the goal's token g": seq == prefix - 2,
            "PATH_START": seq == prefix - 1,
            "the route before the fork": (seq >= prefix) & (seq < batch["fork"][:, None]),
            "the fork cell": seq == batch["fork"][:, None],
        }
        low, high = (at_the_fork(model, batch[k], {}, batch)[0][half].mean() for k in "ab")
        with t.no_grad():
            donor = model(batch["b"], cache=True)[1]
        out = np.zeros((len(masks), model.n_layers + 1))
        for i, mask in enumerate(masks.values()):
            for layer in range(model.n_layers + 1):
                patch = {layer: lambda x: t.where(mask[..., None], donor[layer], x)}
                out[i, layer] = (at_the_fork(model, batch["a"], patch, batch)[0][half].mean() - low) / (high - low)
        return list(masks), out
    
    
    def draw_maps(model, title=""):
        """The near and the far map of one solver, side by side."""
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True, constrained_layout=True)
        out = []
        for ax, half, name in zip(axes, (near, ~near), ("Near: the change touches the fork", "Far: the change comes at least one step later")):
            places, values = patch_map(model, b, half)
            out.append(values)
            image = ax.imshow(values, cmap="Reds", vmin=0, vmax=1, aspect="auto")
            for (i, j), v in np.ndenumerate(values):
                ax.text(j, i, f"{abs(v) if abs(v) < 0.005 else v:.2f}", ha="center", va="center", fontsize=9, color="white" if v > 0.6 else "black")
            ax.set(title=name, xlabel="B's state swapped in after this many blocks", xticks=range(model.n_layers + 1), yticks=range(len(places)), yticklabels=places)
            ax.grid(False)
        fig.colorbar(image, ax=axes, label="share of the change from A to B")
        fig.suptitle(title)
        plt.show()
        return out
    
    
    def swap_share(model, place, layers, half):
        """interval() for one swap of B's state: the share of the way from A's to B's mean margin."""
        low, high = (at_the_fork(model, b[k], {}, b)[0] for k in "ab")
        moved = at_the_fork(model, b["a"], swap_patch(model, b["b"], b[place], layers), b)[0] - low
        return interval(moved[half], (high - low)[half])
    
    
    near_map, far_map = draw_maps(model)
    for name, values in (("near", near_map), ("far", far_map)):
        for place, row in (("traded", 0), ("goal", 4), ("fork", 7)):
            print(f"{name:4s} {place:6s}", *(f"{v:6.2f}" for v in values[row]))
    print("far twins, the goal's token after two blocks: {:.2f} [{:.2f}, {:.2f}]".format(*swap_share(model, "goal", [2], ~near)))

# %%

if MAIN:
    second, second_losses = train_maze_transformer(make_batch, seed=1)
    print(f"second solver: loss {np.mean(second_losses[-200:]):.3f} (first solver {np.mean(train_losses[-200:]):.3f})")
    second_maps = draw_maps(second, "A second solver, trained from another seed")
    for half, name in ((near, "near"), (~near, "far")):
        print(f"{name:4s} twins, ADJ_END swapped after every block: " + "{:.3f} [{:.3f}, {:.3f}]".format(*swap_share(second, "end", range(1, 5), half)))

# %%

if MAIN:
    def try_swap(index, place="goal", layers=(2,)):
        """Draw the solver's route in maze A, in A with B's state at `place` after each number of blocks in `layers`, and in maze B."""
        w, one = twins[index], {name: values[[index]] for name, values in b.items()}
        donor = one["c"] if place == "elsewhere" else one["b"]
        runs = {
            "maze A": (one["a"], {}, w.puzzle.maze),
            f"swap at {place}, blocks {list(layers)}": (one["a"], swap_patch(model, donor, one[place], layers), w.puzzle.maze),
            "maze B": (one["b"], {}, w.turned),
        }
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), constrained_layout=True)
        for ax, (name, (tokens, patch, maze)) in zip(axes, runs.items()):
            margin, choice = at_the_fork(model, tokens, patch, one)
            length = int(one["prefix"])
            route = rollout_model(model, [w.puzzle], patch=patch, batch=(tokens[:, :length], one["prefix"]))[0]
            print(f"{name:32s} margin {margin.item():+6.2f}   route {route}")
            utils.plot_maze(ax, maze, path=route, origin=w.puzzle.origin, target=w.puzzle.target, title=name, fork=w.old_path[w.fork], square=w.lost)
        plt.show()
    
    
    _, after_goal = at_the_fork(model, b["a"], swap_patch(model, b["b"], b["goal"], [2]), b)
    turned_by_goal = ((choices["maze A"] == b["old"]) & (after_goal == b["new"]) & (choices["maze B"] == b["new"]) & ~near).nonzero().flatten().tolist()
    print("far twins turned around by the goal's token alone:", turned_by_goal)
    try_swap(index=turned_by_goal[0], place="goal", layers=(2,))

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",  # lowest to highest, using < or =
    "Q5": "",  # "inside", "outside" or "same"
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Interval("d", points=3),
        "Q2": Interval("a", points=3),
        "Q3": Interval("b", points=3),
        "Q4": Ranking("D < B < C = A"),
        "Q5": Word("inside", points=3, choices=("inside", "outside", "same")),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value, edges):
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    def write_backwards(tokens, second_positions):
        """The same rows with the passages at `second_positions` (positions of their second tokens) written the other way round."""
        out, rows = tokens.clone(), t.arange(len(tokens), device=tokens.device)[:, None]
        out[rows, second_positions], out[rows, second_positions - 1] = tokens[rows, second_positions - 1], tokens[rows, second_positions]
        return out
    
    
    def both_right(model, half):
        """Share of twins in which the solver takes the old exit in maze A and the new one in maze B."""
        in_a, in_b = (at_the_fork(model, b[k], {}, b)[1] for k in "ab")
        return ((in_a == b["old"]) & (in_b == b["new"]))[half].float().mean().item()
    
    
    EDGES = {"Q1": [0.60, 0.70, 0.80, 0.87], "Q2": [0.10, 0.35, 0.65, 0.90], "Q3": [-60, -20, 20, 60]}
    start = time.time()
    # Q1: the tally on trees
    trees, more_trees = generate_puzzles(4000, seed=11, extra_edges=0), generate_puzzles(400, seed=2, extra_edges=0)
    y_trees, y_more = (t.stack([edge_labels(p.maze) for p in ps]).to(device) for ps in (trees, more_trees))
    tally_trees, tally_more = (count_cells(batch_tokens(ps, with_path=False)[0]).to(device) for ps in (trees, more_trees))
    q1 = open_accuracy(ridge_probe_predict(tally_trees, 2 * y_trees - 1, tally_more), y_more)
    # Q2: trade the first tokens
    mirrored_a, mirrored_b = (write_backwards(b[k], b["traded"]) for k in "ab")
    low, high = (at_the_fork(model, x, {}, b)[0][near].mean() for x in (mirrored_a, mirrored_b))
    q2, q2_second = (
        ((at_the_fork(model, mirrored_a, swap_patch(model, mirrored_b, where, [1]), b)[0][near].mean() - low) / (high - low)).item()
        for where in (b["traded"] - 1, b["traded"])
    )
    # Q3: the fewest loops
    q3_puzzles = generate_puzzles(400, seed=2, extra_edges=3, exclude=train_keys)
    q3_count = round(400 * score_rollouts(rollout_model(model, q3_puzzles), q3_puzzles)["optimal"])
    q3 = q3_count - round(400 * normal["optimal"])
    # Q4: two blocks
    shallow, _ = train_maze_transformer(make_batch, n_layers=2)
    q4 = {"A": both_right(model, near), "B": both_right(model, ~near), "C": both_right(shallow, near), "D": both_right(shallow, ~near)}
    # Q5: the goal's own doors
    goal_in_square = t.tensor([any(w.puzzle.target in e for e in w.lost) for w in twins], device=device)
    q5 = {"inside": ~near & goal_in_square, "outside": ~near & ~goal_in_square}
    q5_gap = {k: (margins["maze B"] - margins["maze A"])[group].mean().item() for k, group in q5.items()}
    q5_n = {k: int(group.sum()) for k, group in q5.items()}
    q5 = {k: swap_share(model, "goal", [2], group) for k, group in q5.items()}
    
    print(f"Q1: the tally gets {q1:.3f} of the walls in trees -> {letter(q1, EDGES['Q1'])}")
    print(f"Q2: swap at the traded first tokens {abs(q2):.3f} -> {letter(q2, EDGES['Q2'])}; at the second tokens of the same passages {q2_second:.3f}")
    print(f"Q3: {q3_count}/400, change {q3:+d} -> {letter(q3, EDGES['Q3'])}")
    print(f"Q4: right in both mazes { {k: round(v, 3) for k, v in q4.items()} } -> {Ranking.from_values(q4, eps=0.10).key_text}")
    print("Q5: " + "; ".join(f"goal {k} the square: {q5[k][0]:.2f} [{q5[k][1]:.2f}, {q5[k][2]:.2f}] of {q5_gap[k]:.1f} logits, {q5_n[k]} twins" for k in q5))
    print(f"(the key runs took {time.time() - start:.0f}s)")
    if t.cuda.is_available():
        print(f"(peak GPU memory allocated by this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB)")
    assert letter(q1, EDGES["Q1"]) == quiz.questions["Q1"].key, "Q1"
    assert letter(q2, EDGES["Q2"]) == quiz.questions["Q2"].key, "Q2"
    assert letter(q3, EDGES["Q3"]) == quiz.questions["Q3"].key, "Q3"
    assert Ranking.from_values(q4, eps=0.10).key_text == quiz.questions["Q4"].key_text, "Q4"
    assert q5["inside"][0] - q5["outside"][0] > 0.10 and quiz.questions["Q5"].key == "inside", "Q5"
    print("The written key matches these runs.")
    
    fig = plt.figure(figsize=(11.5, 6), constrained_layout=True)
    grid = fig.add_gridspec(6, 2, width_ratios=(1.2, 1))
    red, grey = "#c1121f", "#495057"
    for i, (name, value, unchanged, limits, xlabel) in enumerate([
        ("Q1", q1, tally_acc, (0.5, 1), "share of walls right"),
        ("Q2", q2, near_map[0, 1], (-0.05, 1.1), "share of the way to maze B"),
        ("Q3", q3, 0, (-100, 100), "change in solves out of 400"),
    ]):
        ax = fig.add_subplot(grid[2 * i : 2 * i + 2, 0])
        ax.grid(False)
        for edge in EDGES[name]:
            ax.axvline(edge, color="#adb5bd", lw=0.8)
        for label, lo, hi in zip("abcde", [limits[0], *EDGES[name]], [*EDGES[name], limits[1]]):
            ax.text((lo + hi) / 2, 0.8, label, ha="center", color=grey, transform=ax.get_xaxis_transform())
        ax.plot(unchanged, 0, "D", color=grey, label="if nothing changed")
        ax.plot(value, 0, "o", color=red, ms=10, label="result")
        ax.set(title=f"{name}   {value:+d}" if name == "Q3" else f"{name}   {abs(value):.3f}", xlabel=xlabel, xlim=limits, ylim=(-1, 1), yticks=[])
        if i == 0:
            ax.legend(fontsize=8, loc="lower left", ncol=2)
    ax = fig.add_subplot(grid[:3, 1])
    bars = ax.bar(["A\n4 blocks, near", "B\n4 blocks, far", "C\n2 blocks, near", "D\n2 blocks, far"], list(q4.values()), color=["#1c7ed6", "#f08c00"] * 2)
    ax.bar_label(bars, fmt="%.2f")
    ax.axhline(0.25, color="black", ls=":", label="coin flips")
    ax.set(title="Q4   Right exit in both mazes", ylabel="share of twins", ylim=(0, 1))
    ax.legend(fontsize=8)
    ax = fig.add_subplot(grid[3:, 1])
    for k, (share, lo, hi) in enumerate(q5.values()):
        ax.errorbar(k, share, yerr=[[share - lo], [hi - share]], fmt="o", color=red, capsize=5, ms=9)
    ax.axhline(0, color="black", lw=0.8)
    ax.set(title="Q5   Far twins, swap at the goal's token", ylabel="share of the way to B", xticks=[0, 1], xticklabels=["goal in the square", "goal outside"], xlim=(-0.6, 1.6))
    plt.show()

# %%
