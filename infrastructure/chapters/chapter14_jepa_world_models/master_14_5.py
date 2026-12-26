# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Mazes and a solver", "icon": "1-circle-fill", "subtitle": "(25%)"},
    {"title": "Behaviour", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "Does it know the walls?", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "Edit a wall", "icon": "4-circle-fill", "subtitle": "(30%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""}
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [14.5] Maze Transformers and World Models
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-14-1.png" width="350">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# Introduction
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A small transformer reads a maze as a list of passages, `(0,1) (1,1) (1,1) (2,1) ...`, then a start and a goal, and writes the path one cell at a time. Trained on 60,000 mazes, it gets 0.743 of the mazes it has never seen exactly right, with the
shortest possible path. A plausible path can still be wrong, though: a line that looks like a route may cut through a wall. So in this lesson we score legality, reaching the goal and optimality separately.

That is behaviour. The question that gives the lesson its title is whether the model *knows the maze*, in the sense that matters for a world model: does the model hold a picture of which cells connect, and does it use that picture when it plans? Here
are two numbers from the lesson. A linear probe reads "is there a passage between these two cells?" from the residual stream at the end of the passage list with accuracy 0.816, against 0.684 for a probe that only knows how often each passage is open.
So the model does build a partial picture of the maze. Whether it *uses* that picture is the second question, and we will leave its answer for your first prediction in Part 4.

We study a 4-layer, 128-dimensional transformer, which we train ourselves, on 6x6 mazes with a few loops (so there is often more than one route). We use the format of [Spies et al. (2024)](https://arxiv.org/abs/2412.11867), which studies transformers
trained to solve mazes: the maze arrives as an adjacency list, then the origin and the target, then the model writes the whole path.

In this section you will:

- train a transformer to solve mazes, and score legality, goal reach and optimality separately, with a wall-blind baseline and a wrong-maze control;
- probe whether it rebuilds the maze's connectivity, against a baseline that knows only the grid and a random-label control, and find the attention heads that follow the maze's adjacency;
- edit a wall inside the model's representation and see whether the path reroutes, against a random edit, an edit of a wall nobody needs and a transplant from another maze, with the model's own answer on the truly edited maze as the ceiling.

**Prerequisites:** [1.5.3] OthelloGPT and [1.4.1] Indirect Object Identification.

For the probe tool itself (what a ridge probe measures and how it misleads), see [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Mazes and a solver

We build the maze world from nothing: a breadth-first-search oracle, a maze generator with loops, the adjacency-list tokeniser, causal attention and the loss on path tokens. Then we train the transformer.

> ##### Learning Objectives
>
> - Implement an exact shortest-path oracle and a maze generator that has loops.
> - Tokenise a maze as an adjacency list followed by a query and a path.
> - Implement causal self-attention and a loss on path tokens only, and train a maze solver.

### 2️⃣ Behaviour

Before looking inside, we ask what the model does, and separate three claims that a path picture blurs together.

> ##### Learning Objectives
>
> - Decode paths and score legality, goal reach and optimality separately.
> - Compare the model with a wall-blind baseline and with a control that shows it the wrong maze.
> - Measure how the model behaves on mazes with more or fewer loops and on a smaller maze.

### 3️⃣ Does it know the walls?

We read the residual stream at the end of the adjacency list and ask whether the maze's connectivity can be decoded from it.

> ##### Learning Objectives
>
> - Implement a ridge probe and use it to decode which passages are open, layer by layer.
> - Compare against a geometry-only baseline and a random-label control, and against Manhattan distance for a distance probe.
> - Measure which attention heads follow the maze's adjacency.

### 4️⃣ Edit a wall

Decoding is not using. We edit one wall inside the model and see whether the path reroutes.

> ##### Learning Objectives
>
> - Implement an edit that moves a representation along a probe direction until the probe reads the new value.
> - Score reroutes against the true optimum in the edited maze.
> - Compare an edit at the probed position, an edit at the passage's own tokens, a random direction, an irrelevant wall and a transplant, all on one set of axes.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The lesson runs on a GPU in about 7 minutes (the training takes 2 of them and the quiz's key runs 5) and needs under 2 GB of GPU memory. On a CPU it runs, much more slowly. Nothing is downloaded: the mazes are generated, and the model is trained here.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Mazes and a solver
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A maze here is a grid of cells with **passages** between some neighbouring cells; every other neighbouring pair has a wall between them. We store a maze as its set of passages, each a pair of cell tokens. A cell's token is `row * 7 + column` whatever
the maze's size, so the model sees the same token for the same cell in a 6x6 and in a 5x5 maze.

Our mazes are a random spanning tree (every cell reachable, exactly one route between two cells) plus a few extra passages. The extra passages create **loops**, which matter later: with a loop, closing one passage leaves another route, so a wall can be added and the maze stays solvable.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `bfs_shortest_path` and `distance_map`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Everything we later call "optimal" is measured against **breadth-first search**: visit cells in order of how many steps they are from the origin, and remember which cell each was reached from.

- `bfs_shortest_path(maze, origin, target)` returns the shortest route as a tuple of cells from `origin` to `target`, or `None` if `target` can't be reached. Use `maze.neighbours(cell)`.
- `distance_map(maze, target)` returns a dict giving the number of steps from every reachable cell to `target`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def bfs_shortest_path(maze: Maze, origin: int, target: int) -> tuple[int, ...] | None:
    """A shortest path from origin to target as a tuple of cells, or None if there is none."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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
    # END SOLUTION


def distance_map(maze: Maze, target: int) -> dict[int, int]:
    """The number of steps from each cell that can reach `target` to `target`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    dist = {target: 0}
    queue = deque([target])
    while queue:
        cell = queue.popleft()
        for nxt in maze.neighbours(cell):
            if nxt not in dist:
                dist[nxt] = dist[cell] + 1
                queue.append(nxt)
    return dist
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_bfs_shortest_path(bfs_shortest_path)
    tests.test_distance_map(distance_map)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Keep a `parent` dictionary and a queue. When the queue gives you `target`, walk the parents back to the origin and reverse. For `distance_map`, the same queue started from `target` gives every distance on the way.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `generate_maze`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Build a random spanning tree of the grid with **randomised Kruskal**: shuffle every neighbouring pair (`grid_edges(size)`), and open a pair only if its two cells are not yet connected (track components with a union-find). Then open the first
`extra_edges` of the pairs you skipped, to make loops. Use `random.Random(seed)` so the same seed gives the same maze.

The result has exactly `size * size - 1 + extra_edges` passages, and every cell is reachable from every other.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def generate_maze(seed: int, size: int = SIZE, extra_edges: int = 6) -> Maze:
    """A random connected maze: a spanning tree of the size x size grid plus `extra_edges` loop-making passages."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_generate_maze(generate_maze)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Union-find in a few lines: `find(x)` follows `parent` to the root. A pair `(a, b)` joins two components exactly when `find(a) != find(b)`; then set `parent[find(a)] = find(b)`.
The pairs that fail this test are the ones that would close a loop: the first `extra_edges` of them are your extra passages.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A **puzzle** is a maze with an origin and a target, at least 5 steps apart. The next cell generates puzzles (plumbing, not an exercise) and shows one. The model's training mazes have between 3 and 9 extra passages; we keep a set of mazes aside that the model never trains on.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

train_puzzles = generate_puzzles(60_000, seed=1)
train_keys = frozenset(p.maze.edges for p in train_puzzles)
held_puzzles = generate_puzzles(400, seed=2, exclude=train_keys)
sample = held_puzzles[0]
sample_path = bfs_shortest_path(sample.maze, sample.origin, sample.target)
print(f"{len(train_puzzles)} training mazes; sample maze has {len(sample.maze.edges)} passages, shortest path {len(sample_path) - 1} steps")
fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
utils.plot_maze(axes[0], sample.maze, origin=sample.origin, target=sample.target, title="A 6x6 maze with loops")
utils.plot_maze(axes[1], sample.maze, path=sample_path, origin=sample.origin, target=sample.target, title="Its shortest path (BFS)")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_sample.png" width="560">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `tokenize_maze_adjacency`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

The model sees a sequence, laid out like this:

```
a1 b1  a2 b2  ...  an bn   ADJ_END   ORIGIN o   TARGET g   PATH_START   p0 p1 ... pk   PATH_END
\_____ the adjacency list _____/       \_____ the question _____/        \__ the answer __/
```

Each passage is two cell tokens, `a b`. The list is in a random order and each passage is written in a random orientation, so the model can't read anything from where a passage sits (shuffle with `random.Random(order_seed)`: shuffle the sorted
passages, then flip each pair with probability 1/2). The answer is the BFS path, ending with `PATH_END`.

`tokenize_maze_adjacency(puzzle, order_seed, with_path)` returns `(tokens, prefix_len)`: the list of token ids, and the index of the first answer token (the length of everything up to and including `PATH_START`). With `with_path=False` it stops after `PATH_START`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def tokenize_maze_adjacency(puzzle: Puzzle, order_seed: int = 0, with_path: bool = True) -> tuple[list[int], int]:
    """Tokens for the adjacency list, the question and (optionally) the BFS path, and the index of the first path token."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_tokenize_maze_adjacency(tokenize_maze_adjacency)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Do the shuffle first, then the coin flips, both from the same `rng`, so a given `order_seed` always gives the same sequence. The passages are `sorted(puzzle.maze.edges)` before shuffling, so that the seed alone decides the order.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `CausalSelfAttention`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

The model is a standard pre-layer-norm decoder: token plus position embeddings, four blocks (attention, then an MLP, each added back into the residual stream), a final layer norm and an unembedding. We give you the blocks, the model and the training loop.
You write the attention, because Part 3 reads its patterns.

`CausalSelfAttention(d_model, n_heads)` takes `x` of shape `[batch, seq, d_model]` and returns the same shape. One linear layer makes queries, keys and values (`self.qkv`), another mixes the heads' outputs (`self.out`). Position `i` may attend only
to positions `j <= i`. When `return_pattern=True`, also return the attention pattern `[batch, heads, seq, seq]` (after the softmax); this lets us look inside later.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: Tensor, return_pattern: bool = False):
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        batch, seq, d_model = x.shape
        q, k, v = self.qkv(x).view(batch, seq, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d_head)
        future = t.triu(t.ones(seq, seq, dtype=t.bool, device=x.device), diagonal=1)
        pattern = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
        out = self.out((pattern @ v).transpose(1, 2).reshape(batch, seq, d_model))
        return (out, pattern) if return_pattern else out
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_causal_self_attention(CausalSelfAttention)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`self.qkv(x)` has shape `[batch, seq, 3 * d_model]`; reshape it to `[batch, seq, 3, n_heads, d_head]` and permute so that q, k and v are each `[batch, heads, seq, d_head]`. Scores are `q @ k.transpose(-1, -2) / sqrt(d_head)`. Fill the positions above the diagonal with `-inf` before the softmax.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `path_loss`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

The model reads the whole sequence, but only the **answer** is a prediction: the adjacency list is random order, and there is nothing to learn from predicting it. `path_loss(logits, tokens, prefix_len)` is the cross-entropy of next-token prediction
**on the path tokens only** (including `PATH_END`), averaged over those tokens. The token at position `i + 1` is predicted by the logits at position `i`; the first path token is predicted from the `PATH_START` position, which is `prefix_len - 1`.
Ignore padding.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def path_loss(logits: Tensor, tokens: Tensor, prefix_len: Tensor) -> Tensor:
    """Mean cross-entropy over path tokens. logits [batch, seq, vocab], tokens [batch, seq], prefix_len [batch]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    batch, seq, vocab = logits.shape
    positions = t.arange(seq - 1, device=tokens.device)[None]
    is_answer = (positions >= (prefix_len[:, None] - 1)) & (tokens[:, 1:] != PAD)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, vocab), tokens[:, 1:].reshape(-1), reduction="none").view(batch, seq - 1)
    return (loss * is_answer).sum() / is_answer.sum()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_path_loss(path_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`F.cross_entropy(..., reduction="none")` gives one loss per prediction. Build a boolean mask over the `seq - 1` predictions that is true where the *target* position (`i + 1`) is at least `prefix_len` and is not padding, multiply, and divide by the mask's sum.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we train. The loop is given: 12,000 steps of AdamW (batch 128, one-cycle learning rate, bf16 on a GPU), and every batch is re-tokenised with a fresh passage order. This takes about 2 minutes on a GPU.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

start = time.time()
model, train_losses = train_maze_transformer(train_puzzles)
print(f"trained in {time.time() - start:.0f}s on {device}; final loss {np.mean(train_losses[-200:]):.3f}")
fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.plot(np.convolve(train_losses, np.ones(100) / 100, mode="valid"), color="#1c7ed6")
ax.set(xlabel="training step", ylabel="loss on path tokens (100-step mean)", yscale="log", title="The maze solver's training loss")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_training_loss.png" width="420">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- A maze is a set of passages; breadth-first search gives the optimal path that all of our scoring uses, and loops give a maze more than one route.
- The model reads the maze as an adjacency list, then the question, and writes the path. Only the answer is trained.
- Training took about 2 minutes, and the loss fell to 0.055 per path token. Next: what does it actually do?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Behaviour
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A plausible path can still be wrong

Look at three outputs for the same maze:

1. every move is legal, but the path wanders in a loop;
2. the path reaches the goal, but takes four extra steps;
3. the path reaches the goal in exactly the BFS distance.

A drawn line that merely looks like a route supports none of these claims. So we score three things separately: **legal** (the path starts at the origin and every step crosses a real passage), **reaches the goal**, and **optimal** (legal, reaches the
goal, and has the BFS length). We decode greedily, one token at a time, feeding each choice back in.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `rollout_model`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

`rollout_model(model, puzzles, constrain, max_steps, patch)` decodes a path for each puzzle, a batch at a time. Tokenise with `batch_tokens(puzzles, seed=5, with_path=False)` and keep a buffer `seq` of shape `[batch, MAX_LEN]` (padded with `PAD`). At
each step, run the model on `seq[:, :longest]`, take the logits at position `pos - 1` of each row (`pos` is where its next token goes), pick the argmax, write it at `pos`, and advance. A row stops at `PATH_END`. Return, for each puzzle, the list of
tokens produced before `PATH_END` (the cells of its path).

With `constrain=True`, rule out every token that is not a legal next step, using the maze itself: the first token must be the origin, after that only a neighbour of the last cell, and `PATH_END` only once the last cell is the target. That asks
whether the model's *ranking* contains a good path when the environment supplies legality. Pass `patch=patch` to the model so that Part 4 can edit activations during decoding.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def rollout_model(model, puzzles, constrain=False, max_steps=40, patch=None):
    """Greedy decoding. Returns one list of generated path tokens (before PATH_END) per puzzle."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_rollout_model(rollout_model)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Each step re-runs the model on the whole prefix, which is fine at this size. The logits for the next token are `model(seq[:, :longest])[rows, pos - 1]`, where `rows = arange(batch)`. Keep one `done` flag per row, so rows that have written `PATH_END` stop collecting tokens.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `score_rollouts`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`score_rollouts(paths, puzzles)` returns a dict with the share of puzzles whose path is `"legal"`, `"reach"` (legal and ends on the target) and `"optimal"` (legal, ends on the target, and has exactly the BFS number of steps). A path is legal if it is
not empty, starts at the origin, every token is a cell (`< N_CELLS`) and every consecutive pair is a passage of `puzzle.maze`. Judge each path against its own puzzle's maze.

An empty prediction `[]` counts as a failed attempt. A missing prediction would leave a puzzle unscored. Raise `ValueError` if there are no puzzles or if you don't have exactly one path per puzzle.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def score_rollouts(paths: list[list[int]], puzzles: list[Puzzle]) -> dict[str, float]:
    """The shares of legal, goal-reaching and optimal paths."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_score_rollouts(score_rollouts)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Count the three nested conditions in one loop: `legal`, then `legal and ends on target`, then that and `len(path) == len(bfs_shortest_path(...))` (a path with k steps has k + 1 cells).

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Two controls before the numbers. A **wall-blind baseline** walks straight at the target, rows first and then columns, ignoring walls: it shows how often a path that looks sensible is legal by luck.
And a **wrong-maze control** gives the model the adjacency list of a *different* maze with the same origin and target.

**Make a prediction first:** if you show the model the wrong maze's list, what share of its paths are legal in the maze you did *not* show it: about the same as with the right list (it ignores the list and recalls routes), or close to zero (it copies from the list)?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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
    "held-out mazes": held_puzzles,
    "more loops": generate_puzzles(400, seed=3, extra_edges=(12, 14), exclude=train_keys),
    "fewer loops": generate_puzzles(400, seed=4, extra_edges=(0, 1), exclude=train_keys),
    "5x5 maze": generate_puzzles(400, seed=5, size=5, extra_edges=(2, 6)),
    "7x7 maze": generate_puzzles(400, seed=6, size=7, extra_edges=(4, 9)),
}
behaviour = {name: score_rollouts(rollout_model(model, puzzles), puzzles) for name, puzzles in splits.items()}
behaviour["wall-blind baseline"] = score_rollouts([template_path(p) for p in held_puzzles], held_puzzles)
# wrong-maze control: the model is shown another maze's list (same origin and target, and a maze with the same number of passages so
# that the list has the same length); we judge its path on the maze it was not shown
by_size = {}
for i, p in enumerate(held_puzzles):
    by_size.setdefault(len(p.maze.edges), []).append(i)
partner = {}
for group in by_size.values():
    for k, i in enumerate(group):
        partner[i] = group[(k + 1) % len(group)]
wrong = [Puzzle(held_puzzles[partner[i]].maze, p.origin, p.target) for i, p in enumerate(held_puzzles)]
wrong_paths = rollout_model(model, wrong)
behaviour["wrong maze shown (judged on the real one)"] = score_rollouts(wrong_paths, held_puzzles)
shown_ok = score_rollouts(wrong_paths, wrong)
constrained = score_rollouts(rollout_model(model, held_puzzles, constrain=True), held_puzzles)

print(f"{'':45s} {'legal':>6s} {'reach':>6s} {'optimal':>8s}")
for name, scores in behaviour.items():
    print(f"{name:45s} {scores['legal']:6.3f} {scores['reach']:6.3f} {scores['optimal']:8.3f}")
print(f"{'(wrong maze shown, judged on the maze it saw)':45s} {shown_ok['legal']:6.3f} {shown_ok['reach']:6.3f} {shown_ok['optimal']:8.3f}")
print(f"{'(held-out mazes, constrained decoding)':45s} {constrained['legal']:6.3f} {constrained['reach']:6.3f} {constrained['optimal']:8.3f}")

fig, ax = plt.subplots(figsize=(11, 3.8))
utils.grouped_bars(ax, [name.replace(" (", "\n(") for name in behaviour], {k: [s[k] for s in behaviour.values()] for k in ("legal", "reach", "optimal")},
                   ["#74c0fc", "#1c7ed6", "#0b2f66"], ylabel="share of paths", title="Paths on held-out mazes, shifted mazes, and two controls")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_behaviour.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

**Behaviour on mazes like the training mazes.** On held-out 6x6 mazes the paths are legal for 0.865, reach the target for 0.855 and are optimal for 0.743. The gap between the last two is detours: the path arrives, but not by the shortest route.

**The controls say where the competence comes from.** The wall-blind baseline is legal on only 0.058: a path that walks straight at the target is rarely open. Shown a different maze's list, the model's paths are legal on the maze it was *not* shown
for only 0.058, but legal on the maze it *was* shown for 0.875, as good as with the right list. So the model follows whatever list it is given: it isn't recalling routes. With constrained decoding (only open steps allowed) every path is legal
(1.000), 0.930 reach the target and 0.748 are optimal, against 0.743 without the constraint: the constraint repairs the illegal steps but not the detours.

**Shifted mazes.** With 12 to 14 extra passages, with 0 or 1, or on a 5x5 or 7x7 maze, the model is optimal on none of 400 mazes. These mazes aren't harder to solve; the model fails because they differ from its training mazes. One reading is that it
relies on where tokens sit in the sequence, which a list of a different length moves, but we didn't test that. (The 7x7 case can't work anyway: the cells in its last row and column use tokens the model never trained.) So what we study is a 6x6
solver, not a general maze solver.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- Legal, goal-reaching and optimal are different claims, and the numbers keep them apart: on mazes like its training mazes the model is optimal on 0.743 of held-out mazes.
- The wall-blind baseline and the wrong-maze control say where the competence comes from: the paths follow the adjacency list that is shown.
- The model is a 6x6 solver. On mazes of other sizes it fails completely, and on mazes with more or fewer loops than it trained on it gets worse. So it did not learn "mazes" in general.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Does it know the walls?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Behaviour says the model follows the list. It doesn't say *how*: it might copy cell by cell from the list while it walks, or it might first build a picture of the whole maze. In a world-model reading, we'd call the second "knowing the walls". We test
it the way OthelloGPT's board state was tested: **read the maze's connectivity out of the residual stream with a linear probe.**

**What a probe is.** A probe is a small model trained to predict a label from the residual stream. If a *linear* probe succeeds on held-out mazes, the information is there in a form that a later layer could read with a single matrix. We use a **ridge
probe**: least squares with a penalty on the weights, solved in closed form, so a probe takes a moment and has no tuning loop. Its two traps: a probe can score well because the *label is easy*, so it must be compared with a baseline that knows only
what a geometry-blind guess would know; and a probe that succeeds shows what is *decodable*, which is not the same as what the model *uses*. (Go deeper: [0.7 Foundations Toolkit, Part
4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).)

**Where to probe.** The adjacency list is causal: when the model reaches `ADJ_END`, the token that ends the list, it has seen every passage and has not yet seen the question. If it rebuilds the maze anywhere, a summary of the maze should be at that
position. The label for a maze is a 60-vector: for each of the 60 neighbouring pairs in the 6x6 grid, is there a passage (1) or a wall (0)?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `edge_labels`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

`edge_labels(maze)` returns a float tensor of shape `[60]`: entry `EDGE_INDEX[(a, b)]` is 1 if the pair `(a, b)` is an open passage of `maze`, else 0. (`GRID_EDGES` lists the 60 pairs of a 6x6 grid.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def edge_labels(maze: Maze) -> Tensor:
    """1.0 where a neighbouring pair of the 6x6 grid is an open passage, else 0.0; shape [60]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    labels = t.zeros(len(GRID_EDGES))
    for edge in maze.edges:
        labels[EDGE_INDEX[edge]] = 1.0
    return labels
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_edge_labels(edge_labels)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `ridge_probe_predict`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

`ridge_probe_predict(x_train, y_train, x_test, lam)` fits a linear map from features to labels on the training data and applies it to the test data. Standardise each feature column with the **training** mean and standard deviation (add `1e-6` to the
deviation), append a column of ones, and solve the ridge normal equations `(A^T A + lam * I) W = A^T y` for the weights; then return the predictions for `x_test`, standardised with the same training statistics. For labels we use `2 * label - 1` so
that a prediction above zero means "open".
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def ridge_probe_predict(x_train: Tensor, y_train: Tensor, x_test: Tensor, lam: float = 10.0) -> Tensor:
    """Ridge regression from features to targets. x [n, d], y [n, k]; returns predictions [n_test, k]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    ones = lambda x: t.ones(len(x), 1, device=x.device, dtype=x.dtype)
    a_train = t.cat([(x_train - mean) / std, ones(x_train)], dim=1)
    a_test = t.cat([(x_test - mean) / std, ones(x_test)], dim=1)
    gram = a_train.T @ a_train + lam * t.eye(a_train.shape[1], device=x_train.device, dtype=x_train.dtype)
    weights = t.linalg.solve(gram, a_train.T @ y_train)
    return a_test @ weights
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_ridge_probe_predict(ridge_probe_predict)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Compute `mean` and `std` from `x_train` only, and use them for both matrices. `t.linalg.solve(gram, rhs)` solves the normal equations without forming an inverse.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the probe. We collect the residual stream at `ADJ_END` after 0, 1, 2, 3 and 4 blocks (0 is the embeddings), for 4,000 mazes the model never trained on to fit the probe, and our 400 held-out mazes to test it. Three lines go on the same axes:

- the **probe**;
- the **geometry-only baseline**: for each of the 60 pairs, guess whichever of open or walled was more common in the probe's training mazes (what you could do knowing the grid and nothing else about a maze);
- the **random-label control**: the same probe trained on labels shuffled between mazes.

**Make a prediction first:** the baseline already scores about two thirds, since most pairs are open. Does the probe at `ADJ_END` get most of the way to 100%, or only a little beyond the baseline? And in which layer does it do best?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

probe_puzzles = generate_puzzles(4000, seed=11, exclude=train_keys)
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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_probe_by_layer.png" width="440">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

After 0 blocks (the embeddings) the probe sits exactly on the geometry baseline of 0.684: at `ADJ_END` the embedding says nothing about this maze. Accuracy then climbs to 0.772 after one block, 0.814 after two, and peaks at 0.816 after 3 blocks,
ending at 0.805 after the last block. The probe fitted on shuffled labels stays at the baseline (0.68 at most), so the gain is about this maze and not about the probe's flexibility.

So the residual stream at the end of the list holds a partial linear picture of which passages are open: about 0.13 above the baseline, and a long way from 1.0. The picture is built in the first blocks and is not the model's last word: it fades a
little by the last layer. Remember what a probe shows: that a linear reading *exists*, not that the model *uses* it. Part 4 tests the second claim.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### A distance probe, against Manhattan distance

Connectivity is one thing a planner could keep. Another is *how far from the goal* it is. As the model walks, the residual stream at the current cell could hold the number of steps left. We fit the same ridge probe to that (using
`ridge_probe_predict` and rounding the prediction), counting a prediction as right when it is within one step. A distance probe has an obvious cheap competitor: the **Manhattan distance** to the target, which a model can get from the two cell tokens
alone, with no maze at all. The probe is only interesting if it beats that.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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
print(f"steps-left probe, within one step, by layer: {[round(v, 3) for v in distance_probe]}")
print(f"Manhattan-distance baseline:                 {manhattan_baseline:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The steps-left probe gets within one step for 0.47 of path positions on the embeddings, rising to 0.63 at its best. The Manhattan distance from the current cell to the target, which the model can compute from two tokens without reading one passage,
gets 0.835. The probe does not beat it. A probe score of 0.63 might have sounded like "the model knows how far it is from the goal", until the baseline says that a straight-line count explains more. The lesson of this table is the baseline, not the
probe.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `adjacency_head_score`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

A probe asks what is *in* the residual stream. Attention tells us where the model *looks*. When the model is standing on a cell of its path, which heads put their attention on that cell's connected neighbours in the adjacency list?

`adjacency_head_score(pattern, tokens, maze, prefix_len, path)` takes one layer's attention pattern for one sequence (`[heads, seq, seq]`), its tokens, the maze, the prefix length, and the path (a list of cells). The path cell `path[j]` sits at
position `prefix_len + j`. For each `j` except the last, find the positions `p < prefix_len - 6` (the adjacency list) whose token is a neighbour of `path[j]` in `maze`; the score of step `j` is each head's attention at position `prefix_len + j`
summed over those positions. Skip steps that have no such position. Return the mean over steps: a tensor `[heads]`. (Giving a *different* maze as `maze` measures the same thing with the wrong neighbours: that's the control.)
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def adjacency_head_score(pattern: Tensor, tokens: Tensor, maze: Maze, prefix_len: int, path: list[int]) -> Tensor:
    """Mean attention mass, per head, from a path cell to the adjacency tokens holding one of its connected neighbours."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    adjacency = tokens[: prefix_len - 6]
    totals, steps = t.zeros(pattern.shape[0], device=pattern.device), 0
    for j in range(len(path) - 1):
        neighbours = t.tensor(maze.neighbours(path[j]), device=tokens.device)
        positions = t.isin(adjacency, neighbours).nonzero().flatten()
        if len(positions) == 0:
            continue
        totals += pattern[:, prefix_len + j, positions].sum(-1)
        steps += 1
    return totals / max(steps, 1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_adjacency_head_score(adjacency_head_score)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`t.isin(adjacency, neighbours)` marks the adjacency positions that hold a neighbour; `.nonzero().flatten()` turns the mask into indices. The pattern at the query position is `pattern[:, prefix_len + j]`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
axes[0].set_ylabel("layer")
fig.colorbar(image, ax=axes, shrink=0.8, label="attention mass")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_adjacency_heads.png" width="640">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Uniform attention would be a poor guess here, so read the rows against the right-hand control.
The control gives each head the same score computation with a different maze's neighbours: a head that simply attends to cells *near* the current cell in the grid scores on both, and what the control removes is geometry.

The largest gaps between the true neighbours and the control are layer 3 head 0 (0.41 against 0.28), layer 2 head 1 (0.34 against 0.24) and layer 2 head 3 (0.33 against 0.23). The gaps are modest, about 0.1 of attention. The layer-4 heads put 0.27 to
0.34 on the true neighbours against 0.19 to 0.25 for the control, so no head is a clean adjacency head. Treat this as a map of where to look next, not as a circuit.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- At the end of the adjacency list the maze's connectivity is partly decodable: 0.816 of passages read correctly at the best layer, against 0.684 for a probe that knows only the grid, and chance-level for shuffled labels. Decodable is not the same as used; Part 4 tests it.
- A steps-left probe reaches 0.63 (within one step, at its best layer) against 0.835 for Manhattan distance alone: the probe does not beat it, so on its own a distance probe's score says little about what the model keeps.
- Three heads (layer 3 head 0, layer 2 head 1, layer 2 head 3) put about 0.1 more attention on a cell's own neighbours than on another maze's, so some attention follows the adjacency, but none is a clean adjacency head.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Edit a wall
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A probe that decodes the walls shows that the information is there. A world model has to *use* it. The test, as in OthelloGPT, is an **intervention**: change what the representation says about one wall and see whether the model's behaviour changes the way the maze would.

Here is the edit. Take a puzzle whose optimal path crosses a passage `e`, and close `e`, in the model's head and nowhere else. The adjacency list still shows `e` as open, so any change in the path comes from our edit of the activations. If the model
uses its picture of the maze, it should route around the wall, and the new path should be the best one in the maze with `e` closed. Three things need building:

- a way to move an activation until a probe reads the value we want (`wall_edit`);
- a score for the outcome (`score_reroutes`): the share of paths that are *correct reroutes*, not merely different;
- a **ceiling**: what the model does when we change the *list* itself, deleting `e` from it. That is the best a representation edit could hope for.

'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `wall_edit`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

A probe reads a score `s(x) = x · w + b` from an activation `x`. `wall_edit(x, w, b, target)` moves each activation along its direction `w` by exactly as much as it takes for the probe to read `target`, and no further: `x' = x + (target - s(x)) / (w
· w) * w`. The shapes are `x [n, d]`, `w [n, d]` (one direction per row), `b [n]`, and `target` a number. Return a new tensor; don't change `x` in place. Everything perpendicular to `w` is left alone.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def wall_edit(x: Tensor, w: Tensor, b: Tensor, target: float) -> Tensor:
    """Move each row of x along its direction w until the probe score x @ w + b equals target."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    score = (x * w).sum(-1) + b
    return x + ((target - score) / (w * w).sum(-1))[:, None] * w
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_wall_edit(wall_edit)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

The score is `(x * w).sum(-1) + b`. Moving `x` by `c * w` changes the score by `c * (w · w)`, so the step you need is `c = (target - score) / (w · w)`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `score_reroutes`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

A **case** is `(puzzle, closed, edited_maze, new_steps)`: the puzzle, the set of passages we closed, the maze with them removed, and the number of steps of its shortest path. `score_reroutes(paths, cases)` returns the shares of cases in which the model's path is:

- `"correct"`: legal in `edited_maze` (so it crosses no closed passage), reaches the target, and has exactly `new_steps` steps;
- `"still_uses"`: legal in the *original* maze, reaches the target, and crosses a closed passage (the edit didn't change its mind);
- `"other"`: anything else (it got lost, or took a longer route).

Count an empty path as `"other"`. As in `score_rollouts`, raise `ValueError` if there are no cases or if you don't have exactly one path per case.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def score_reroutes(paths: list[list[int]], cases: list[tuple]) -> dict[str, float]:
    """Shares of paths that are correct reroutes, still cross a closed passage, or are something else."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_score_reroutes(score_reroutes)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Test the cases in order: first "correct" (legal in the edited maze with the right length), otherwise "still uses" (legal in the original maze, and some step's pair `(min(a, b), max(a, b))` is in `closed`).
A path can't be both, because a path that is legal in the edited maze crosses no closed passage.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the cases, the ceiling and the directions. For each held-out maze whose optimal path is at least 5 steps, we close the passage in the middle of its optimal path, and keep the puzzle if the target is still reachable. The **ceiling** is the model's path on the truly edited maze.

We need a direction to edit along, at two places:

- **At `ADJ_END`**, where the probe from Part 3 reads the maze. For passage `e`, the probe's weights `w` and bias `b` (recovered from the probe's predictions: it is affine in its input) give a score near +1 for "open" and -1 for "walled". We edit to -1.
- **At the passage's own tokens** in the list, the second token of `e`. Here we use the **passage-identity direction**: the mean activation of `e`'s second token over many mazes, minus the mean over all passages' second tokens. Its score is 1 for a
  typical `e` token and 0 for a typical other passage. We edit to 0: make the token look like an average passage instead of `e`.

**Make a prediction first:** push `ADJ_END` along the probe's direction so that it reads "wall" for the passage on the model's route. How often will the model route around the wall (correctly, in the best way in the edited maze): about as often as it
does when we really remove the passage from the list, or hardly ever? And does it matter much which layer we edit?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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
ceiling = score_reroutes(rollout_model(model, [Puzzle(c[2], c[0].origin, c[0].target) for c in cases]), cases)
print(f"{len(cases)} cases. No edit:                       {no_edit}")
print(f"           Model run on the truly edited list: {ceiling}")


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

methods = {
    "adj_end": ("at ADJ_END, along the probe's direction", "#c1121f", "o"),
    "tokens": ("at the passage's tokens, along its identity direction", "#2b8a3e", "s"),
    "random": ("at the passage's tokens, random direction (same step)", "#adb5bd", "^"),
    "transplant": ("at the passage's tokens, transplanted from another maze", "#1c7ed6", "D"),
}
score_edit = lambda layer, kind: score_reroutes(edited_paths(ctx, layer, kind), cases)
edit_results = {kind: [score_edit(layer, kind) for layer in range(model.n_layers + 1)] for kind in methods}
off_route = [score_edit(layer, "off_route") for layer in range(model.n_layers + 1)]
print(f"correct reroute share by the layer of the edit (0 = embeddings); no edit {no_edit['correct']:.3f}, model on the truly edited list {ceiling['correct']:.3f}")
for kind, (label, *_) in methods.items():
    print(f"  {label:62s}", [round(r["correct"], 3) for r in edit_results[kind]])
print(f"  {'off-route passage (identity edit)':62s}", [round(r["correct"], 3) for r in off_route])
best_edit_layer = int(np.argmax([r["correct"] for r in edit_results["tokens"]]))
changed = lambda paths: float(np.mean([p != q for p, q in zip(paths, clean_paths)]))
print(f"\nbest layer for the token edit: {best_edit_layer}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ax = axes[0]
ax.plot(range(5), probe_acc, "o-", color="#c1121f", label="probe")
ax.axhline(baseline_acc, color="#6c757d", ls="--", label="geometry-only baseline")
ax.plot(range(5), random_acc, "s:", color="#adb5bd", label="random labels")
ax.set(xlabel="residual stream after this many blocks", ylabel="accuracy on held-out mazes", ylim=(0.3, 1.0), xticks=range(5),
       title="Does the model know the walls? Decoding at ADJ_END")
ax.legend(fontsize=8)
ax = axes[1]
for kind, (label, color, marker) in methods.items():
    ax.plot(range(5), [r["correct"] for r in edit_results[kind]], marker=marker, color=color, label=label)
ax.plot(range(5), [r["correct"] for r in off_route], "x:", color="#f08c00", label="off-route passage (should stay at the no-edit level)")
ax.axhline(no_edit["correct"], color="#6c757d", ls="--", label="no edit")
ax.axhline(ceiling["correct"], color="#212529", ls="--", label="model on the truly edited list")
ax.set(xlabel="layer of the edit (residual stream after this many blocks)", ylabel="share of correct reroutes", ylim=(-0.02, 1.0), xticks=range(5),
       title="Does it use them? Editing one wall on the route")
ax.legend(fontsize=7, loc="upper right")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_signature_result.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

**Left, decoding** (Part 3): at `ADJ_END` a probe reads which passages are open with 0.82 accuracy at its best, against 0.68 for the geometry baseline and for shuffled labels.

**Right, editing one wall on the route.** The height is the share of correct reroutes: the path avoids the closed passage and is the shortest in the edited maze.

- **The two dashed lines.** With no edit, 0.080 of paths are correct reroutes (a few mazes have an equally short second route) and 0.81 still cross the closed passage. When we really delete the passage from the list, the model reroutes correctly on
  0.588 and still crosses it on 0.01 (the rest wander or take a longer route). That is the ceiling.
- **Red: edit at `ADJ_END`, along the probe's direction.** 0.080 to 0.085 at every layer, no better than no edit, although the probe at that same position decodes the maze. What the probe reads is not what the path is built from.
- **Green: edit at the passage's own second token, along its identity direction.** After one block it reaches 0.605, as high as the ceiling, then fades: 0.475 after two blocks, 0.328 after three, and nothing (0.080) after the last, which nothing reads any more.
- **Grey: a random direction of the same step length at the same token.** 0.375 after one block. A big push at the token already disturbs its passage, but the identity direction is better (0.605).
- **Blue: transplant another maze's passage token.** 0.585 on the embeddings and 0.527 after one block. Overwriting the token does nearly as well as the targeted direction, so the direction isn't doing more than "make this token not this passage".
- **Orange: edit a passage the route doesn't use.** It stays at the no-edit level (0.072 to 0.083): closing the wrong wall doesn't produce the reroute.

So the model does build a partial picture of the maze at the end of the list, and its paths don't use it. Where the maze is read is the list itself: the edit that works is at the passage's tokens, early in the network.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

The cell below takes a held-out maze (`seed`), closes the `which`-th passage of its optimal path at the layer you choose, with any of the edits above, and draws the model's route before and after. Try an edit at `ADJ_END` (`kind="adj_end"`) and one
at the passage's tokens (`kind="tokens"`); change `which`; set `constrain=True` to decode with legal moves only, and see whether the rerouted path is then better. Some questions to try: when does the edited path wander? Which passages are cheapest to
close?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def try_edit(seed=0, which=0.5, layer=1, kind="tokens", constrain=False):
    """Close the passage at fraction `which` along the optimal path of held-out maze `seed`, edit the model at `layer`, and draw both routes."""
    for seed in range(seed, len(held_puzzles)):  # the first maze from `seed` on where the closed passage leaves a route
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
    one = build_context([(puzzle, closed, edited, len(new_path) - 1)])
    before = rollout_model(model, [puzzle], constrain=constrain)[0]
    after = edited_paths(one, layer, kind, constrain=constrain)[0]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
    utils.plot_maze(axes[0], puzzle.maze, path=before, origin=puzzle.origin, target=puzzle.target, title="No edit")
    utils.plot_maze(axes[1], puzzle.maze, path=after, origin=puzzle.origin, target=puzzle.target, removed=closed, title=f"{kind} edit, layer {layer} (dashed = closed)")
    plt.show()


try_edit(seed=3, which=0.5, layer=1, kind="tokens")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_try_edit.png" width="520">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

- Editing the walls inside the representation shows the difference between decoding and using. The probe at `ADJ_END` reads the maze with 0.82 accuracy, and an edit along its direction does nothing (at most 0.085 correct reroutes, the same as no edit).
- The edit that works is at the passage's own token after one block: 0.605 correct reroutes against 0.588 for really deleting the passage from the list, 0.375 for a random direction of the same step and 0.079 for editing a passage the route doesn't use.
- The transplant control (0.527 to 0.585) says the identity direction itself is not special: overwriting the token does nearly as well. So the result is about *where* the model reads the maze, not about a clean "wall" variable.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 🎯 Held-out Quiz
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You've trained a maze solver, scored it three ways, probed what it decodes and edited a wall inside it. We ran five more experiments, each changing one thing, and haven't shown you any of them. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure. It shows which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and nothing for any other; the ranking gives one point per pair you order correctly. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. The fewest loops &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** The maze solver is optimal on 0.743 of held-out 6x6 mazes, whose number of extra passages was between 3 and 9, like its training mazes.

**This question changes.** The mazes: each has exactly 3 extra passages, the fewest the model trained on.

```diff
- held_puzzles = generate_puzzles(400, seed=2, exclude=train_keys)
+ held_puzzles = generate_puzzles(400, seed=2, extra_edges=3, exclude=train_keys)
```

**What share of paths is optimal?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.30 | 0.30 to 0.50 | 0.50 to 0.75 | 0.75 to 0.85 | above 0.85 |

## Q2. Probing where the answer starts &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The 60-passage connectivity probe is fitted on the residual stream at `ADJ_END`, after 0 to 4 blocks.

**This question changes.** The position the probe reads: `PATH_START`, the last token before the answer, which comes after the question. (Think about which position the model writes its first path cell from.)

```diff
- rows, positions = t.arange(len(x)), prefix_len - 6   # ADJ_END
+ rows, positions = t.arange(len(x)), prefix_len - 1   # PATH_START
```

**After how many blocks is the probe best (the largest held-out accuracy)?** Answer with one word: `"0"`, `"1"`, `"2"`, `"3"` or `"4"`.

## Q3. Half the training &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** Training for 12,000 steps gives a best-layer probe accuracy of 0.816 at `ADJ_END`, against 0.684 for the geometry-only baseline.

**This question changes.** The training: half the steps (the schedule is rescaled to fit, and everything else is the same; mean over two seeds).

```diff
- model, train_losses = train_maze_transformer(train_puzzles)
+ model, train_losses = train_maze_transformer(train_puzzles, steps=6_000)
```

**What is the best-layer connectivity-probe accuracy?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.69 | 0.69 to 0.72 | 0.72 to 0.74 | 0.74 to 0.80 | above 0.80 |

## Q4. Two walls at once &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** Editing the passage-identity direction at the passage's second token, at the best layer, makes 0.605 of the paths correct reroutes for one closed passage, against 0.588 for the model on the truly edited list.

**This question changes.** The number of closed passages: two, spread along the optimal path, edited at the same layer (a case counts if the target stays reachable; the score is the share of correct reroutes in the twice-edited maze).

```diff
- cases = make_cases(edit_puzzles)
+ cases = make_cases(edit_puzzles, n_closed=2)
```

**What share of paths is a correct reroute?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.30 | 0.30 to 0.65 | 0.65 to 0.75 | 0.75 to 0.85 | above 0.85 |

## Q5. Depth &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The 4-layer model is optimal on 0.743 of held-out mazes.

**This question changes.** The number of layers, with the same training (12,000 steps, same data and seed).

```diff
- model, train_losses = train_maze_transformer(train_puzzles)
+ model, train_losses = train_maze_transformer(train_puzzles, n_layers=1)  # or 2
```

**Rank the share of optimal paths on the held-out mazes for A: 1 layer, B: 2 layers, C: 4 layers (the lesson's model).** List the lowest score first. Use `<` between runs and `=` for two that differ by less than 0.03.

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Interval("c", points=2),
        "Q2": Word("2", points=3, choices=("0", "1", "2", "3", "4")),
        "Q3": Interval("d", points=3),
        "Q4": Interval("b", points=3),
        "Q5": Ranking("A < B < C"),
    }
)
if MAIN:
    quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Q1. The fewest loops</summary>

**Answer.** c.

The share of optimal paths on 400 held-out mazes with exactly 3 extra passages is 0.690, against 0.743 for the lesson's mixture of 3 to 9 (a single trained model, so this is the spread of the mazes, not of training seeds).
A good mental model says that sparse mazes are inside the training range but at its edge: only about one training maze in seven had 3 extra passages, so the model has seen this shape least. It doesn't predict a collapse: the model solves them, a little less well.
If you chose d or e, you took the lesson's 0.743 as the typical score; the edge of the range is not its middle. If you chose b or a, you expected a failure like the one on 5x5 mazes, but those mazes are outside the training range, and this one is inside.
</details>

<details>
<summary>Q2. Probing where the answer starts</summary>

**Answer.** 2 blocks.

The probe's held-out accuracy at `PATH_START` after 0, 1, 2, 3 and 4 blocks is 0.684, 0.705, 0.777, 0.743 and 0.724. It is best after 2 blocks, a block earlier than at `ADJ_END` (0.816 after 3 blocks), and lower everywhere.
A good mental model says that the maze's connectivity is built from the list and is still there after the question, but the position that writes the first path cell is already turning the maze into an answer, so the picture is weaker and peaks earlier.
If you chose 3 or 4, you assumed that the position moves nothing; the later layers at this position are busy with the next token. If you chose 0 or 1, you expected that a position after the question holds only the question.
</details>

<details>
<summary>Q3. Half the training</summary>

**Answer.** d.

The best-layer probe accuracy is 0.773 and 0.768 on seeds 1 and 2 (mean 0.771), against 0.816 for the lesson's 12,000-step model and the 0.684 baseline.
A good mental model says that most of the decodable maze arrives early in training: half the steps gives about 70% of the gain over the baseline ((mean - 0.684) / (0.816 - 0.684)). The accuracy keeps rising, so training matters, but not linearly in steps.
If you chose c, you expected the probe to stay near the baseline until the solver worked; here the maze is decodable earlier. If you chose e, you expected half the training to be enough for all of it.
</details>

<details>
<summary>Q4. Two walls at once</summary>

**Answer.** b.

With two closed passages the share of correct reroutes by layer of the edit is 0.193, 0.530, 0.313, 0.325 and 0.072; at layer 1 it is 0.530, against 0.605 for one closed passage.
A good mental model says that each edit is another chance to leave a trace the model doesn't follow, so two walls are harder than one: the rate falls, but it doesn't fall to zero or to the square of the one-wall rate (0.37), because the same layer and the same kind of edit work on both.
If you chose c or d, you expected the edit's success to carry over unchanged. If you chose a, you expected two walls to break the model completely.
</details>

<details>
<summary>Q5. Depth</summary>

**Answer.** A &lt; B &lt; C.

The share of optimal paths on held-out mazes is 0.285 for 1 layer, 0.588 for 2 layers and 0.743 for 4 layers (one training run each; the 4-layer model is the lesson's).
A good mental model says that depth is what lets the model chain the steps (find the cell's neighbours, then pick the one closer to the goal), so each extra layer helps a solver trained on the same data: 0.30 for the second layer and 0.15 for the
next two. Each gap is several times the 0.03 we count as a tie, and several times the run-to-run spread of a trained model.
If you chose "B = C", you expected two layers to be enough. If you put the 1-layer model at the top, you expected a shallow model to do better on a fixed budget of training steps.
</details>

## The key runs

The cell below reruns every quiz experiment, checks the numbers against the key above, and draws them. It trains four more maze solvers (two at half length, a 1-layer and a 2-layer one) and takes about 5 minutes on a GPU.

<details>
<summary>Help - how should I read this figure?</summary>

Each panel is one question. For the interval questions, the grey lines are the interval edges (letters a to e above them), the big red dot is the result, small faded dots are the individual seeds or runs, and the grey diamond is the lesson's own run.
The ranking panel shows the three models' optimal rates, and the Q2 panel shows the probe's accuracy at `PATH_START` for each layer.

</details>

**What this quiz tested.**

- **Q1** tested how the solver's competence depends on the number of loops, inside the range it trained on.
- **Q2** tested where the maze's connectivity is available later in the sequence, after the question, not only at the end of the list.
- **Q3** tested how much of the decodable maze needs a trained model: how decodability grows with training.
- **Q4** tested whether an edit that works on one wall works on two.
- **Q5** tested whether more depth helps a solver that trains on the same data.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value, edges):
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {"Q1": [0.3, 0.5, 0.75, 0.85], "Q3": [0.69, 0.72, 0.74, 0.80], "Q4": [0.30, 0.65, 0.75, 0.85]}
start = time.time()
quiz_runs = {}
# Q1: the fewest loops
q1_puzzles = generate_puzzles(400, seed=2, extra_edges=3, exclude=train_keys)
quiz_runs["Q1"] = [score_rollouts(rollout_model(model, q1_puzzles), q1_puzzles)["optimal"]]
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
quiz_runs["Q3"] = q3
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
print(f"Q1: {quiz_runs['Q1'][0]:.3f} -> {letter(quiz_runs['Q1'][0], EDGES['Q1'])}")
print(f"Q2: probe accuracy at PATH_START by layer {[round(v, 3) for v in q2_acc]} -> best after {int(np.argmax(q2_acc))} blocks")
print(f"Q3: best-layer probe accuracy, seeds 1 and 2: {[round(v, 3) for v in q3]} (mean {np.mean(q3):.3f}) -> {letter(np.mean(q3), EDGES['Q3'])}")
print(f"Q4: correct-reroute share with two walls by layer {[round(v, 3) for v in q4]}; at layer {best_edit_layer}: {q4[best_edit_layer]:.3f} -> {letter(q4[best_edit_layer], EDGES['Q4'])}")
print(f"Q5: optimal share, {q5}")
print(f"(the key runs took {time.time() - start:.0f}s)")
if t.cuda.is_available():
    print(f"(peak GPU memory allocated by this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB)")
CHECK_KEY = True
if CHECK_KEY:
    assert letter(quiz_runs["Q1"][0], EDGES["Q1"]) == quiz.questions["Q1"].key, "Q1"
    assert str(int(np.argmax(q2_acc))) == quiz.questions["Q2"].key, "Q2"
    assert all(letter(v, EDGES["Q3"]) == quiz.questions["Q3"].key for v in q3), "Q3"
    assert letter(quiz_runs["Q4"][0], EDGES["Q4"]) == quiz.questions["Q4"].key, "Q4"
    assert Ranking.from_values(q5, eps=0.03).key_text == quiz.questions["Q5"].key_text, "Q5"
    print("The written key matches these runs.")

fig, axes = plt.subplots(1, 5, figsize=(19, 3.4), constrained_layout=True)
for ax, name in zip(axes, ["Q1", "Q2", "Q3", "Q4", "Q5"]):
    if name == "Q2":
        ax.plot(range(5), q2_acc, "o-", color="#c1121f")
        ax.set(title="Q2: probe at PATH_START", xlabel="blocks", ylabel="held-out accuracy", xticks=range(5))
        continue
    if name == "Q5":
        ax.bar(range(3), [q5["A"], q5["B"], q5["C"]], color=["#adb5bd", "#6c757d", "#adb5bd"])
        ax.set_xticks(range(3), ["A: 1 layer", "B: 2 layers", "C: 4 layers"], fontsize=8)
        ax.set(title="Q5: optimal share", ylim=(0, 1.0))
        continue
    edges, values = EDGES[name], quiz_runs[name]
    value = float(np.mean(values))
    span = max(max(values), edges[-1]) - min(min(values), edges[0])
    left, right = min(min(values), edges[0]) - 0.25 * span, max(max(values), edges[-1]) + 0.25 * span
    bounds = [left, *edges, right]
    for edge in edges:
        ax.axvline(edge, color="#adb5bd", lw=0.8)
    for i in range(5):
        ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
    for v in values:
        ax.plot([v], [0.6], "o", color="#c1121f", ms=6, alpha=0.4)
    ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
    ax.set(title=f"{name}: {value:.3f} ({letter(value, edges)})", xlim=(left, right), ylim=(0, 1), yticks=[])
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_quiz_runs.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# ☆ Bonus
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Probing position, and superposition (TaxiGPT)

The probe in Part 3 reads the *whole* maze at one position. A model that walks the maze could instead keep only what it needs *here*: which neighbours of the current cell are open, or how far it is from the goal. Fit `ridge_probe_predict` at each
path position with those labels (`maze.neighbours(cell)` gives the open directions), and use the passages the route did **not** take, since the route's own step is trivially decodable from the next token. Compare with `ADJ_END`.

Then ask the TaxiGPT question about position: probe the current cell's row and column from the residual stream at each path position. When two features share a direction (superposition), a probe fitted to one reads the other, and an edit along one
moves the other. Here the same question is about passages: fit probes for the passages `(a, b)` and `(a, c)` at `ADJ_END`, compare their weight vectors with a cosine similarity, and see whether editing one passage's direction (as in Part 4) also
closes the other. Predict first: do two passages that share a cell share a direction?

## Anomaly hunting

Find a maze in which the model's path is legal, reaches the goal and is *not* optimal. Is the detour a mistake of this maze, or does it happen in every maze of that kind? What does it do when a passage the route doesn't need is closed (`kind="off_route"`)?

- Look at paths of four mazes with the longest excess. Do they have loops? Long corridors?
- Look at the edits that fail: which passages are they, and is the failure the same at layer 1 and layer 2?

Do not reroll seeds until the anomaly disappears. If an anomaly is real, it will survive another seed; if it vanishes, you have learned that it was seed noise, which is also a result.

## What this lesson doesn't show

- **Small mazes.** 6x6 mazes with a few loops. The solver does not work on 5x5 or 7x7 (the 7x7 mazes use cell tokens the model never saw), so nothing here says how the picture scales.
- **One training seed per configuration.** The quiz uses two seeds for the half-training question and one for the rest. Seed differences of a few points are normal.
- **Probes on the end of the list only.** The edit that worked acts at one passage's tokens at one layer; we did not map the circuit between them and the answer.
- **Closing one wall, not adding or moving walls.** A model that understood the maze might also handle a *new* passage; we only close passages.
- **A cheap edit is not a proof.** The edit at the tokens works about as well as transplanting another passage's token. It shows where the model reads the list, not that the identity direction is the model's own variable.

### Further reading

- [Transformers Use Causal World Models in Maze-Solving Tasks](https://arxiv.org/abs/2412.11867) (Spies et al., 2024): the adjacency-list format, and sparse features that carry the maze's structure.
- [Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task](https://arxiv.org/abs/2210.13382) (Li et al., 2023): the OthelloGPT experiments this lesson follows.
- [Actually, Othello-GPT Has A Linear Emergent World Representation](https://www.neelnanda.io/mechanistic-interpretability/othello) (Nanda): why linear probes plus interventions is the right test.
- Return to [1.5.3] OthelloGPT for the original probing and intervention recipe.
'''
