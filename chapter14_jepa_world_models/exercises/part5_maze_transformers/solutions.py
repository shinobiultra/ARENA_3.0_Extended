# %%


import math
import random
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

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
        and each block's attention pattern. `patch = (layer, fn)` replaces the residual stream after `layer` blocks
        by `fn(resid)`; layer 0 is the embeddings."""
        x = self.tok(tokens) + self.pos(t.arange(tokens.shape[1], device=tokens.device))
        resid, patterns = [], []
        for i, block in enumerate(self.blocks):
            if patch is not None and patch[0] == i:
                x = patch[1](x)
            resid.append(x)
            if cache:
                x, pattern = block(x, True)
                patterns.append(pattern)
            else:
                x = block(x)
        if patch is not None and patch[0] == self.n_layers:
            x = patch[1](x)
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

def train_maze_transformer(puzzles, n_layers=4, steps=12_000, batch_size=128, lr=1e-3, seed=0, progress=True):
    """Train a MazeTransformer on `puzzles`; returns (model, list of per-step losses)."""
    t.manual_seed(seed)
    rng = random.Random(seed)
    model = MazeTransformer(n_layers).to(device)
    opt = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = t.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    losses = []
    for step in tqdm(range(steps), disable=not progress, desc=f"{n_layers}-layer"):
        batch = [puzzles[rng.randrange(len(puzzles))] for _ in range(batch_size)]
        x, prefix_len = batch_tokens(batch, seed=seed * 1_000_003 + step)
        x, prefix_len = x.to(device), prefix_len.to(device)
        with t.autocast(device.type, dtype=t.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        loss = path_loss(logits.float(), x, prefix_len)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
    return model.eval(), losses

# %%

if MAIN:
    start = time.time()
    model, train_losses = train_maze_transformer(train_puzzles)
    print(f"trained in {time.time() - start:.0f}s on {device}; final loss {np.mean(train_losses[-200:]):.3f}")
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(range(100, len(train_losses) + 1), np.convolve(train_losses, np.ones(100) / 100, mode="valid"), color="#1c7ed6", label="solver")
    ax.axhline(math.log(2), ls="--", color="#6c757d", label="p(correct token) = 1/2")
    ax.legend(fontsize=8)
    ax.set(xlabel="training step", ylabel="loss on path tokens (100-step mean)", yscale="log", title="The maze solver's training loss")
    plt.show()

# %%

@t.no_grad()
def rollout_model(model, puzzles, constrain=False, max_steps=40, patch=None):
    """Greedy decoding. Returns one list of generated path tokens (before PATH_END) per puzzle."""
    x, prefix_len = batch_tokens(puzzles, seed=5, with_path=False)
    batch = len(puzzles)
    seq = t.full((batch, MAX_LEN), PAD, dtype=t.long, device=device)
    seq[:, : x.shape[1]] = x.to(device)
    pos = prefix_len.to(device).clone()
    rows = t.arange(batch, device=device)
    done = [False] * batch
    paths: list[list[int]] = [[] for _ in puzzles]
    for _ in range(max_steps):
        logits = model(seq[:, : int(pos.max()) + 1], patch=patch)[rows, pos - 1]
        if constrain:
            allowed = t.zeros(batch, VOCAB, dtype=t.bool)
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
    """1.0 where a neighbouring pair of the 6x6 grid is an open passage, else 0.0; shape [60]."""
    labels = t.zeros(len(GRID_EDGES))
    for edge in maze.edges:
        labels[EDGE_INDEX[edge]] = 1.0
    return labels


if MAIN:
    tests.test_edge_labels(edge_labels)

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

@t.no_grad()
def adjacency_end_states(model, puzzles, batch_size=250):
    """The residual stream at the ADJ_END token after 0..n_layers blocks: a list of n_layers + 1 tensors [n_puzzles, d_model]."""
    out = [[] for _ in range(model.n_layers + 1)]
    for i in range(0, len(puzzles), batch_size):
        x, prefix_len = batch_tokens(puzzles[i : i + batch_size], seed=5, with_path=False)
        _, resid, _ = model(x.to(device), cache=True)
        rows = t.arange(len(x), device=device)
        for layer, r in enumerate(resid):
            out[layer].append(r[rows, (prefix_len - 6).to(device)].float())
    return [t.cat(chunks) for chunks in out]

# %%

if MAIN:
    probe_puzzles = generate_puzzles(4000, seed=11, exclude=train_keys)
    assert {p.maze.edges for p in probe_puzzles}.isdisjoint(p.maze.edges for p in held_puzzles)
    y_probe = t.stack([edge_labels(p.maze) for p in probe_puzzles]).to(device)
    y_held = t.stack([edge_labels(p.maze) for p in held_puzzles]).to(device)
    states_probe, states_held = adjacency_end_states(model, probe_puzzles), adjacency_end_states(model, held_puzzles)
    
    def open_accuracy(pred, y):
        return ((pred > 0) == (y > 0.5)).float().mean().item()
    
    probe_acc = [open_accuracy(ridge_probe_predict(sp, 2 * y_probe - 1, sh), y_held) for sp, sh in zip(states_probe, states_held)]
    shuffled = y_probe[t.randperm(len(y_probe), generator=t.Generator().manual_seed(0)).to(device)]
    random_acc = [open_accuracy(ridge_probe_predict(sp, 2 * shuffled - 1, sh), y_held) for sp, sh in zip(states_probe, states_held)]
    prior = y_probe.mean(0) > 0.5
    baseline_acc = ((prior[None] > 0.5) == (y_held > 0.5)).float().mean().item()
    best_layer = int(np.argmax(probe_acc))
    print(f"The frequency rule predicts open on {prior.sum().item()} of {len(prior)} pairs.")
    print(f"{'layer':>7s}  probe  random labels   (geometry-only baseline {baseline_acc:.3f})")
    for layer, (a, r) in enumerate(zip(probe_acc, random_acc)):
        print(f"{layer:7d}  {a:.3f}  {r:.3f}")
    print(f"best layer: {best_layer}")
    
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(range(5), probe_acc, "o-", color="#c1121f", label="probe")
    ax.axhline(baseline_acc, color="#6c757d", ls="--", label="geometry-only baseline")
    ax.plot(range(5), random_acc, "s:", color="#adb5bd", label="random labels")
    ax.set(xlabel="residual stream after this many blocks (0 = embeddings)", ylabel="accuracy on held-out mazes", ylim=(0.3, 1.0), xticks=range(5),
           title="Is each passage open? Probe at ADJ_END")
    ax.legend(fontsize=8)
    plt.show()

# %%

if MAIN:
    @t.no_grad()
    def path_states(model, puzzles, batch_size=250):
        """Residuals at every path position (teacher-forced on the BFS path): states [n_layers + 1] of [n_positions, d_model],
        the steps remaining to the target, and the Manhattan distance to the target."""
        states, steps_left, manhattan = [[] for _ in range(model.n_layers + 1)], [], []
        for i in range(0, len(puzzles), batch_size):
            chunk = puzzles[i : i + batch_size]
            x, prefix_len = batch_tokens(chunk, seed=5)
            _, resid, _ = model(x.to(device), cache=True)
            for row, puzzle in enumerate(chunk):
                path = bfs_shortest_path(puzzle.maze, puzzle.origin, puzzle.target)
                positions = t.arange(len(path) - 1) + int(prefix_len[row])
                for layer, r in enumerate(resid):
                    states[layer].append(r[row, positions.to(device)].float())
                steps_left += [len(path) - 1 - j for j in range(len(path) - 1)]
                (tr, tc) = divmod(puzzle.target, GRID)
                manhattan += [abs(divmod(c, GRID)[0] - tr) + abs(divmod(c, GRID)[1] - tc) for c in path[:-1]]
        to = lambda v: t.tensor(v, dtype=t.float32, device=device)[:, None]
        return [t.cat(s) for s in states], to(steps_left), to(manhattan)
    
    
    dist_train, left_train, man_train = path_states(model, probe_puzzles[:2000])
    dist_test, left_test, man_test = path_states(model, held_puzzles)
    within_one = lambda pred, y: ((pred.round() - y).abs() <= 1).float().mean().item()
    distance_probe = [within_one(ridge_probe_predict(a, left_train, b), left_test) for a, b in zip(dist_train, dist_test)]
    manhattan_baseline = within_one(ridge_probe_predict(man_train, left_train, man_test), left_test)
    print(f"steps-left probe over {len(left_test)} positions, within one step, by layer: {[round(v, 3) for v in distance_probe]}")
    print(f"Fitted Manhattan-distance baseline: {manhattan_baseline:.3f}")

# %%

def adjacency_head_score(pattern: Tensor, tokens: Tensor, maze: Maze, prefix_len: int, path: list[int]) -> Tensor:
    """Mean attention mass, per head, from a path cell to the adjacency tokens holding one of its connected neighbours."""
    adjacency = tokens[: prefix_len - 6]
    totals, steps = pattern.new_zeros(pattern.shape[0]), 0
    for j in range(len(path) - 1):
        neighbours = t.tensor(maze.neighbours(path[j]), device=tokens.device)
        positions = t.isin(adjacency, neighbours).nonzero().flatten()
        if len(positions) == 0:
            continue
        totals += pattern[:, prefix_len + j, positions].sum(-1)
        steps += 1
    return totals / max(steps, 1)


if MAIN:
    tests.test_adjacency_head_score(adjacency_head_score)

# %%

if MAIN:
    @t.no_grad()
    def head_scores(model, puzzles, wrong_neighbours=False):
        """Adjacency-head scores [n_layers, n_heads] averaged over puzzles (the control uses another maze's neighbours)."""
        total = t.zeros(model.n_layers, model.blocks[0].attn.n_heads)
        x, prefix_len = batch_tokens(puzzles, seed=5)
        _, _, patterns = model(x.to(device), cache=True)
        for row, puzzle in enumerate(puzzles):
            maze = puzzles[(row + 1) % len(puzzles)].maze if wrong_neighbours else puzzle.maze
            path = list(bfs_shortest_path(puzzle.maze, puzzle.origin, puzzle.target))
            for layer, pattern in enumerate(patterns):
                total[layer] += adjacency_head_score(pattern[row], x[row].to(device), maze, int(prefix_len[row]), path).cpu()
        return (total / len(puzzles)).numpy()
    
    
    head_true = head_scores(model, held_puzzles[:200])
    head_control = head_scores(model, held_puzzles[:200], wrong_neighbours=True)
    top = np.dstack(np.unravel_index(np.argsort(-(head_true - head_control).ravel())[:3], head_true.shape))[0]
    print("true neighbours, rows = layers 1-4, columns = heads:")
    print(head_true.round(2))
    print("control (another maze's neighbours):")
    print(head_control.round(2))
    print("heads with the largest gap (layer, head):", [(int(a) + 1, int(b)) for a, b in top])
    
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, data, name in zip(axes, (head_true, head_control), ("true neighbours", "control: another maze's")):
        image = ax.imshow(data, cmap="Reds", vmin=0, vmax=max(head_true.max(), 0.01))
        ax.set(title=name, xlabel="head", xticks=range(data.shape[1]), yticks=range(data.shape[0]), yticklabels=range(1, data.shape[0] + 1))
        ax.grid(False)
        for (i, j), v in np.ndenumerate(data):
            color = "white" if v > 0.65 * head_true.max() else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color=color)
    axes[0].set_ylabel("layer")
    fig.colorbar(image, ax=axes, shrink=0.8, label="attention mass")
    plt.show()

# %%

def wall_edit(x: Tensor, w: Tensor, b: Tensor, target: float) -> Tensor:
    """Move each row of x along its direction w until the probe score x @ w + b equals target."""
    score = (x * w).sum(-1) + b
    return x + ((target - score) / (w * w).sum(-1))[:, None] * w


if MAIN:
    tests.test_wall_edit(wall_edit)

# %%

def score_reroutes(paths: list[list[int]], cases: list[tuple]) -> dict[str, float]:
    """Shares of paths that are correct reroutes, still cross a closed passage, or are something else."""
    if not cases or len(paths) != len(cases):
        raise ValueError("Provide at least one case and exactly one path per case.")

    def legal(maze, puzzle, path):
        return (len(path) > 0 and path[0] == puzzle.origin and all(0 <= c < N_CELLS for c in path)
                and all(b in maze.neighbours(a) for a, b in zip(path, path[1:])) and path[-1] == puzzle.target)

    correct = still_uses = 0
    for path, (puzzle, closed, edited, new_steps) in zip(paths, cases):
        if legal(edited, puzzle, path) and len(path) - 1 == new_steps:
            correct += 1
        elif legal(puzzle.maze, puzzle, path) and any((min(a, b), max(a, b)) in closed for a, b in zip(path, path[1:])):
            still_uses += 1
    n = len(cases)
    return {"correct": correct / n, "still_uses": still_uses / n, "other": 1 - (correct + still_uses) / n}


if MAIN:
    tests.test_score_reroutes(score_reroutes)

# %%

if MAIN:
    def make_cases(puzzles, n_closed=1):
        """Close `n_closed` passages spread along each optimal path; keep the puzzle if the target stays reachable."""
        cases = []
        for puzzle in puzzles:
            path = bfs_shortest_path(puzzle.maze, puzzle.origin, puzzle.target)
            steps = len(path) - 1
            if steps < 5 + 3 * (n_closed - 1):
                continue
            picks = [steps * (k + 1) // (n_closed + 1) for k in range(n_closed)]
            closed = frozenset((min(path[j], path[j + 1]), max(path[j], path[j + 1])) for j in picks)
            edited = Maze(puzzle.maze.size, puzzle.maze.edges - closed)
            new_path = bfs_shortest_path(edited, puzzle.origin, puzzle.target)
            if new_path is not None:
                cases.append((puzzle, closed, edited, len(new_path) - 1))
        return cases
    
    
    def passage_second_positions(tokens_row, closed):
        """Position of the second token of each closed passage in one tokenised adjacency list."""
        row = tokens_row.tolist()
        adjacency = row[: row.index(ADJ_END)]
        return [2 * k + 1 for k in range(len(adjacency) // 2) if (min(adjacency[2 * k], adjacency[2 * k + 1]), max(adjacency[2 * k], adjacency[2 * k + 1])) in closed]
    
    
    # the probe's weights at ADJ_END, recovered from its predictions: they are affine in the input, so the prediction at 0 is the bias
    # and the prediction at each unit vector, minus the bias, is that feature's weight
    probe_weights = []
    for layer in range(model.n_layers + 1):
        d_model = states_probe[layer].shape[1]
        out = ridge_probe_predict(states_probe[layer], 2 * y_probe - 1, t.cat([t.zeros(1, d_model, device=device), t.eye(d_model, device=device)]))
        probe_weights.append((out[1:] - out[0], out[0]))
    
    # the passage-identity direction at the passage's second token, per (layer, passage), from 3,000 mazes
    x_dir, _ = batch_tokens(probe_puzzles[:3000], seed=5, with_path=False)
    with t.no_grad():
        dir_resid = [model(x_dir[i : i + 500].to(device), cache=True)[1] for i in range(0, 3000, 500)]
    identity_dirs, identity_means = [], []
    for layer in range(model.n_layers + 1):
        sums, counts = t.zeros(len(GRID_EDGES), 128, device=device), t.zeros(len(GRID_EDGES), device=device)
        total, n_all = t.zeros(128, device=device), 0
        for chunk, resid in enumerate(dir_resid):
            for i in range(500):
                row = x_dir[chunk * 500 + i].tolist()
                for k in range(row.index(ADJ_END) // 2):
                    edge = EDGE_INDEX[(min(row[2 * k], row[2 * k + 1]), max(row[2 * k], row[2 * k + 1]))]
                    h = resid[layer][i, 2 * k + 1].float()
                    sums[edge] += h
                    counts[edge] += 1
                    total += h
                    n_all += 1
        identity_means.append(total / n_all)
        identity_dirs.append(sums / counts.clamp(min=1)[:, None] - total / n_all)
    
    
    def build_context(cases):
        """Everything an edit needs for a list of cases: tokens, clean residuals, and where each closed passage sits."""
        puzzles = [c[0] for c in cases]
        x, prefix = batch_tokens(puzzles, seed=5, with_path=False)
        with t.no_grad():
            _, resid, _ = model(x.to(device), cache=True)
        return {
            "cases": cases, "puzzles": puzzles, "tokens": x, "rows": t.arange(len(cases), device=device), "resid": resid,
            "adj_pos": (prefix - 6).to(device),
            "closed_edge": t.tensor([EDGE_INDEX[next(iter(c[1]))] for c in cases], device=device),
            "second_pos": t.tensor([passage_second_positions(x[i], cases[i][1])[0] for i in range(len(cases))], device=device),
        }
    
    
    def identity_shift(ctx, layer, positions, edge_ids):
        """The step that moves each passage token to the average passage along its identity direction (score 1 -> 0)."""
        old = ctx["resid"][layer][ctx["rows"], positions].float()
        d = identity_dirs[layer][edge_ids]
        w = d / (d * d).sum(-1, keepdim=True)  # score 1 at the passage's mean token, 0 at the average passage's
        return wall_edit(old, w, -(identity_means[layer] * w).sum(-1), 0.0) - old
    
    
    def edited_paths(ctx, layer, kind, seed=0, constrain=False):
        """The model's paths when one passage per case is edited at `layer`. kind: 'adj_end' (probe direction at ADJ_END), 'tokens' (identity
        direction at the passage's second token), 'random' (random direction, same step length), 'transplant' (the token from another maze's
        passage), 'off_route' (the identity edit of a passage the route does not use)."""
        rows, resid = ctx["rows"], ctx["resid"]
        if kind == "adj_end":
            w, b = probe_weights[layer]
            old = resid[layer][rows, ctx["adj_pos"]].float()
            positions, delta = ctx["adj_pos"], wall_edit(old, w[:, ctx["closed_edge"]].T, b[ctx["closed_edge"]], -1.0) - old
        elif kind == "tokens":
            positions, delta = ctx["second_pos"], identity_shift(ctx, layer, ctx["second_pos"], ctx["closed_edge"])
        elif kind == "random":
            shift = identity_shift(ctx, layer, ctx["second_pos"], ctx["closed_edge"])
            r = t.randn(shift.shape, device=device, generator=t.Generator(device=device).manual_seed(seed))
            positions, delta = ctx["second_pos"], r / r.norm(dim=-1, keepdim=True) * shift.norm(dim=-1, keepdim=True)
        elif kind == "transplant":
            donors = t.roll(rows, 7)  # the passage token of the maze 7 cases away
            positions = ctx["second_pos"]
            delta = resid[layer][donors, positions[donors]].float() - resid[layer][rows, positions].float()
        elif kind == "off_route":
            spare = []
            for puzzle in ctx["puzzles"]:
                path = bfs_shortest_path(puzzle.maze, puzzle.origin, puzzle.target)
                used = {(min(a, b), max(a, b)) for a, b in zip(path, path[1:])}
                spare.append(next(e for e in sorted(puzzle.maze.edges) if e not in used))
            positions = t.tensor([passage_second_positions(ctx["tokens"][i], {e})[0] for i, e in enumerate(spare)], device=device)
            delta = identity_shift(ctx, layer, positions, t.tensor([EDGE_INDEX[e] for e in spare], device=device))
        else:
            raise ValueError(kind)
    
        def patch(x):
            x = x.clone()
            x[rows, positions] = x[rows, positions] + delta
            return x
    
        return rollout_model(model, ctx["puzzles"], constrain=constrain, patch=(layer, patch))
    
    
    edit_puzzles = generate_puzzles(600, seed=12, exclude=train_keys)
    ctx = build_context(make_cases(edit_puzzles))
    cases = ctx["cases"]
    clean_paths = rollout_model(model, ctx["puzzles"])
    no_edit = score_reroutes(clean_paths, cases)
    deleted = score_reroutes(rollout_model(model, [Puzzle(c[2], c[0].origin, c[0].target) for c in cases]), cases)
    first, blocked, edited, _ = cases[0]
    print(f"First BFS path: {bfs_shortest_path(first.maze, first.origin, first.target)}")
    print(f"Closing {sorted(blocked)}: {bfs_shortest_path(edited, first.origin, first.target)}")
    print(f"Unedited model path: {clean_paths[0]}")
    print(f"Deletion leaves {sum(len(c[2].edges) < SIZE**2 - 1 + 3 for c in cases)} lists shorter than in training.")
    print(f"{len(cases)} cases. No edit:                       {no_edit}")
    print(f"           Model run on the truly edited list: {deleted}")

# %%

if MAIN:
    methods = {
        "adj_end": ("ADJ_END probe", "#c1121f", "o"),
        "tokens": ("passage token, identity", "#2b8a3e", "s"),
        "random": ("random direction, same norm", "#adb5bd", "^"),
        "transplant": ("transplanted token", "#1c7ed6", "D"),
    }
    score_edit = lambda layer, kind: score_reroutes(edited_paths(ctx, layer, kind), cases)
    edit_results = {kind: [score_edit(layer, kind) for layer in range(model.n_layers + 1)] for kind in methods}
    off_route = [score_edit(layer, "off_route") for layer in range(model.n_layers + 1)]
    print(f"correct reroute share by the layer of the edit (0 = embeddings); no edit {no_edit['correct']:.3f}, model on the truly edited list {deleted['correct']:.3f}")
    for kind, (label, *_) in methods.items():
        print(f"  {label:62s}", [round(r["correct"], 3) for r in edit_results[kind]])
    print(f"  {'off-route passage (identity edit)':62s}", [round(r["correct"], 3) for r in off_route])
    best_edit_layer = int(np.argmax([r["correct"] for r in edit_results["tokens"]]))
    print(f"\nbest layer for the token edit: {best_edit_layer}")
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ax.plot(range(5), probe_acc, "o-", color="#c1121f", label="probe")
    ax.axhline(baseline_acc, color="#6c757d", ls="--", label="geometry-only baseline")
    ax.plot(range(5), random_acc, "s:", color="#adb5bd", label="random labels")
    ax.set(xlabel="residual stream after this many blocks", ylabel="accuracy on held-out mazes", ylim=(0.3, 1.0), xticks=range(5),
           title="Can a probe read the walls at ADJ_END?")
    ax.legend(fontsize=8)
    ax = axes[1]
    for kind, (label, color, marker) in methods.items():
        ax.plot(range(5), [r["correct"] for r in edit_results[kind]], marker=marker, color=color, label=label)
    ax.plot(range(5), [r["correct"] for r in off_route], "x:", color="#f08c00", label="off-route token")
    ax.axhline(no_edit["correct"], color="#6c757d", ls="--", label="no edit")
    ax.axhline(deleted["correct"], color="#212529", ls="--", label="delete from list")
    ax.set(xlabel="layer of the edit (residual stream after this many blocks)", ylabel="optimal share in the edited maze", ylim=(-0.02, 1.0), xticks=range(5),
           title="Which edits yield a shortest path after closure?")
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    plt.show()

# %%

if MAIN:
    def try_edit(seed=0, which=0.5, layer=1, kind="tokens", constrain=False):
        """Close the passage at fraction `which` along the optimal path of held-out maze `seed`, edit the model at `layer`, and draw both routes."""
        if not 0 <= which <= 1 or not 0 <= layer <= model.n_layers or not 0 <= seed < len(held_puzzles):
            raise ValueError("Choose a fraction from 0 to 1, an existing layer and a valid held-out index.")
        for seed in range(seed, len(held_puzzles)):  # first maze where the closure leaves a route
            puzzle = held_puzzles[seed]
            path = bfs_shortest_path(puzzle.maze, puzzle.origin, puzzle.target)
            j = min(int(which * (len(path) - 1)), len(path) - 2)
            closed = frozenset([(min(path[j], path[j + 1]), max(path[j], path[j + 1]))])
            edited = Maze(puzzle.maze.size, puzzle.maze.edges - closed)
            new_path = bfs_shortest_path(edited, puzzle.origin, puzzle.target)
            if new_path is not None:
                break
        else:
            print("no maze from this seed on has a passage that can be closed there")
            return
        trial = [(puzzle, closed, edited, len(new_path) - 1)]
        if kind == "transplant":
            # Rolling a singleton batch would put the original token straight back.
            donor = next(c for c in cases if c[0].maze != puzzle.maze and c[1] != closed)
            trial.append(donor)
        trial_ctx = build_context(trial)
        before = rollout_model(model, [puzzle], constrain=constrain)[0]
        after = edited_paths(trial_ctx, layer, kind, constrain=constrain)[0]
        print(f"Maze {seed}, close {sorted(closed)}, new optimum {len(new_path) - 1} steps")
        for name, route in [("before", before), ("after", after)]:
            scores = score_reroutes([route], trial[:1])
            print(f"{name}: {route} ({max(scores, key=scores.get)})")
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.6), constrained_layout=True)
        utils.plot_maze(axes[0], puzzle.maze, path=before, origin=puzzle.origin, target=puzzle.target, title="No edit")
        utils.plot_maze(axes[1], puzzle.maze, path=after, origin=puzzle.origin, target=puzzle.target, removed=closed, title=f"{kind} edit, layer {layer} (dashed = closed)")
        plt.show()
    
    
    try_edit(seed=3, which=0.5, layer=1, kind="tokens")

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # "0" to "4"
    "Q3": "",
    "Q4": "",
    "Q5": "",  # lowest to highest, using < or =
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
        "Q1": Interval("b", points=3),
        "Q2": Word("2", points=3, choices=("0", "1", "2", "3", "4")),
        "Q3": Interval("d", points=3),
        "Q4": Interval("c", points=3),
        "Q5": Ranking("A < B < C"),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value, edges):
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {"Q1": [-40, -10, 10, 40], "Q3": [0.0, 0.25, 0.55, 0.90], "Q4": [0.20, 0.40, 0.60, 0.80]}
    start = time.time()
    quiz_runs = {}
    # Q1: the fewest loops
    q1_puzzles = generate_puzzles(400, seed=2, extra_edges=3, exclude=train_keys)
    q1_optimal = score_rollouts(rollout_model(model, q1_puzzles), q1_puzzles)["optimal"]
    q1_count = round(q1_optimal * len(q1_puzzles))
    base_count = round(normal["optimal"] * len(held_puzzles))
    quiz_runs["Q1"] = [q1_count - base_count]
    # Q2: the probe at PATH_START
    x_q2_probe, pl_q2_probe = batch_tokens(probe_puzzles, seed=5, with_path=False)
    x_q2_held, pl_q2_held = batch_tokens(held_puzzles, seed=5, with_path=False)
    def states_at(model, x, positions, batch_size=250):
        out = [[] for _ in range(model.n_layers + 1)]
        with t.no_grad():
            for i in range(0, len(x), batch_size):
                _, resid, _ = model(x[i : i + batch_size].to(device), cache=True)
                for layer, r in enumerate(resid):
                    out[layer].append(r[t.arange(len(r), device=device), positions[i : i + batch_size].to(device)].float())
        return [t.cat(c) for c in out]
    q2_acc = [open_accuracy(ridge_probe_predict(a, 2 * y_probe - 1, b), y_held)
              for a, b in zip(states_at(model, x_q2_probe, pl_q2_probe - 1), states_at(model, x_q2_held, pl_q2_held - 1))]
    quiz_runs["Q2"] = q2_acc
    # Q3: half the training, two seeds
    q3 = []
    for seed in (1, 2):
        half, _ = train_maze_transformer(train_puzzles, steps=6_000, seed=seed)
        sp, sh = adjacency_end_states(half, probe_puzzles), adjacency_end_states(half, held_puzzles)
        q3.append(max(open_accuracy(ridge_probe_predict(a, 2 * y_probe - 1, b), y_held) for a, b in zip(sp, sh)))
        del half
    full_gain = max(probe_acc) - baseline_acc
    assert full_gain > 0, "Q3 needs a full-run probe that beats the frequency baseline."
    quiz_runs["Q3"] = [(peak - baseline_acc) / full_gain for peak in q3]
    # Q4: two walls at once
    cases2 = make_cases(edit_puzzles, n_closed=2)
    ctx_a = build_context([(p, frozenset([sorted(c)[0]]), None, 0) for p, c, _, _ in cases2])
    ctx_b = build_context([(p, frozenset([sorted(c)[1]]), None, 0) for p, c, _, _ in cases2])
    def two_wall_paths(layer):
        deltas = []
        for c in (ctx_a, ctx_b):
            deltas.append((c["second_pos"], identity_shift(c, layer, c["second_pos"], c["closed_edge"])))
        def patch(x):
            x = x.clone()
            for positions, delta in deltas:
                x[ctx_a["rows"], positions] = x[ctx_a["rows"], positions] + delta
            return x
        return rollout_model(model, ctx_a["puzzles"], patch=(layer, patch))
    q4 = [score_reroutes(two_wall_paths(layer), cases2)["correct"] for layer in range(model.n_layers + 1)]
    quiz_runs["Q4"] = [q4[best_edit_layer]]
    # Q5: depth
    q5 = {"A": None, "B": None, "C": score_rollouts(rollout_model(model, held_puzzles), held_puzzles)["optimal"]}
    for label, layers in (("A", 1), ("B", 2)):
        deep, _ = train_maze_transformer(train_puzzles, n_layers=layers)
        q5[label] = score_rollouts(rollout_model(deep, held_puzzles), held_puzzles)["optimal"]
        del deep
    shared_mazes = {p.maze for p in held_puzzles} & {p.maze for p in q1_puzzles}
    print(f"Q1 overlap: {len(shared_mazes)} layouts, {len(set(held_puzzles) & set(q1_puzzles))} complete puzzles")
    print(f"Q4 overlap: {len({c[0] for c in cases} & {c[0] for c in cases2})} puzzles")
    print(f"Q1: {q1_count}/{len(q1_puzzles)} ({q1_optimal:.3f}), change {quiz_runs['Q1'][0]:+d} -> {letter(quiz_runs['Q1'][0], EDGES['Q1'])}")
    print(f"Q2: probe accuracy at PATH_START by layer {[round(v, 3) for v in q2_acc]} -> best after {int(np.argmax(q2_acc))} blocks")
    print(f"Q3: best-layer probe accuracy, seeds 1 and 2: {[round(v, 3) for v in q3]} (mean {np.mean(q3):.3f}) -> gain retained {np.mean(quiz_runs['Q3']):.3f} ({letter(np.mean(quiz_runs['Q3']), EDGES['Q3'])})")
    print(f"Q4: {len(cases2)} cases, correct-reroute share with two walls by layer {[round(v, 3) for v in q4]}; at layer {best_edit_layer}: {q4[best_edit_layer]:.3f} -> {letter(q4[best_edit_layer], EDGES['Q4'])}")
    print(f"Q5: optimal share, {q5}")
    print(f"(the key runs took {time.time() - start:.0f}s)")
    if t.cuda.is_available():
        print(f"(peak GPU memory allocated by this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB)")
    assert letter(quiz_runs["Q1"][0], EDGES["Q1"]) == quiz.questions["Q1"].key, "Q1"
    assert str(int(np.argmax(q2_acc))) == quiz.questions["Q2"].key, "Q2"
    assert all(letter(v, EDGES["Q3"]) == quiz.questions["Q3"].key for v in [*quiz_runs["Q3"], np.mean(quiz_runs["Q3"])]), "Q3"
    assert letter(quiz_runs["Q4"][0], EDGES["Q4"]) == quiz.questions["Q4"].key, "Q4"
    assert Ranking.from_values(q5, eps=0.03).key_text == quiz.questions["Q5"].key_text, "Q5"
    print("The written key matches these runs.")
    # Interval questions and their comparison runs
    fig = plt.figure(figsize=(11, 7.5), constrained_layout=True)
    grid = fig.add_gridspec(6, 2, width_ratios=(1.2, 1))
    red, grey = "#c1121f", "#495057"
    for i, (name, limits, xlabel) in enumerate([
        ("Q1", (-65, 65), "change in solves out of 400"),
        ("Q3", (-0.20, 1.15), "fraction of full probe gain retained"),
        ("Q4", (0, 1), "optimal share in the edited maze"),
    ]):
        ax = fig.add_subplot(grid[2 * i : 2 * i + 2, 0])
        values = quiz_runs[name]
        edges = EDGES[name]
        value = np.mean(values)
        ax.grid(False)
        for edge in edges:
            ax.axvline(edge, color="#adb5bd", lw=0.8)
        for label, lo, hi in zip("abcde", [limits[0], *edges], [*edges, limits[1]]):
            ax.text((lo + hi) / 2, 0.91, label, ha="center", color=grey, transform=ax.get_xaxis_transform())
        if name == "Q4":
            ax.plot([r["correct"] for r in edit_results["tokens"]], range(5), "D", color=grey, ms=5, label="one wall")
            ax.plot(q4, range(5), "o", color=red, label="two walls")
            ax.plot(value, best_edit_layer, "o", mfc="none", mec=red, ms=13)
            ax.set(yticks=range(5), ylabel="edit layer", ylim=(-0.6, 5.4))
            ax.legend(loc="center right", fontsize=8)
        else:
            reference = 0 if name == "Q1" else 1
            ax.plot(reference, 0, "D", color=grey)
            ax.plot(value, 1, "o", color=red, ms=10)
            ax.set(ylim=(-0.5, 2.5), yticks=[0, 1], yticklabels=["full run", "mean"] if name == "Q3" else ["mixture", "3 extra"])
            if name == "Q3":
                ax.scatter(values, [1.65] * len(values), color=red, s=22)
                ax.set_yticks([0, 1, 1.65], ["full run", "mean", "seeds"])
        result = f"{value:+.0f}" if name == "Q1" else f"{value:.3f}"
        ax.set(title=f"{name}   {result} ({letter(value, edges)})", xlabel=xlabel, xlim=limits)
    # Probe position and depth
    ax = fig.add_subplot(grid[:3, 1])
    ax.plot(range(5), probe_acc, "s--", color=grey, label="ADJ_END")
    ax.plot(range(5), q2_acc, "o-", color=red, label="PATH_START")
    ax.axhline(baseline_acc, color=grey, ls=":", label="frequency baseline")
    ax.set(title="Q2   Connectivity at two positions", xlabel="blocks", ylabel="accuracy", xticks=range(5), ylim=(0.62, 0.84))
    ax.legend(fontsize=8, loc="lower right")
    ax = fig.add_subplot(grid[3:, 1])
    bars = ax.bar(["A (1 layer)", "B (2 layers)", "C (4 layers)"], list(q5.values()), color=[grey, grey, red])
    ax.bar_label(bars, fmt="%.3f")
    ax.set(title="Q5   Depth at fixed update count", ylabel="optimal share", xlabel="solver", ylim=(0, 1))
    plt.show()

# %%
