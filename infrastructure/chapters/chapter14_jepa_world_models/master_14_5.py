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
You're at cell 11. The exit is at 22. Moving straight down to 18 would bring you closer, but there's a wall in the way. A transformer gets the maze as a shuffled list of open passages, such as `11 10` and `12 11`.
How could it find a route?

It might learn to head for the exit and hope for the best. It might build a map as it reads the list, then plan from that map. Or it might look back at individual passages as it walks.
How could you tell these apart if all three give the same answer on an easy maze?

We'll train a four-layer transformer on small 6×6 mazes. This is a version of the task in [Spies et al., Fig. 1](https://arxiv.org/pdf/2412.11867#page=3), with each passage written as just two cell tokens.
Loops give us a way to test what the model uses. We can close a passage on a shortest path and ask whether the solver finds another way out.

In this section you will:

- train a solver and score the legality, goal reach and optimality of its paths,
- swap two mazes' passage lists while keeping the start, goal and list length fixed,
- probe the model's hidden states for the maze's connectivity and measure where its attention heads look,
- edit activations at two different positions and compare the resulting paths with what the model does when we really close the passage.

**Prerequisites:** [1.5.3] OthelloGPT and [1.4.1] Indirect Object Identification.

For a refresher, revisit [probing a board state](../../../chapter1_transformer_interp/exercises/part53_othellogpt/1.5.3_OthelloGPT_exercises.ipynb) and
[patching activations](../../../chapter1_transformer_interp/exercises/part41_indirect_object_identification/1.4.1_Indirect_Object_Identification_exercises.ipynb).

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
> - Measure how the model behaves on mazes with more or fewer loops and on different grid sizes.

### 3️⃣ Does it know the walls?

We read the residual stream at the end of the adjacency list and ask whether the maze's connectivity can be decoded from it.

> ##### Learning Objectives
>
> - Implement a ridge probe and use it to decode which passages are open, layer by layer.
> - Compare against a geometry-only baseline and a random-label control, and against Manhattan distance for a distance probe.
> - Measure which attention heads follow the maze's adjacency.

### 4️⃣ Edit a wall

Could a probe tell us where to change the model's mind? We'll test that idea by closing a passage in the maze and comparing several ways to edit the model.

> ##### Learning Objectives
>
> - Implement an edit that moves a representation along a probe direction until the probe reads the new value.
> - Score reroutes against the true optimum in the edited maze.
> - Compare an edit at the probed position with an edit at the passage, a random direction, an off-route edit and a transplant.
> - Identify when a patch cannot affect a path, even if its probe reads the new value.

### 🎯 Held-out Quiz

Use the controls you built to reason about five changes to the task, probe and solver.

> ##### Learning Objectives
>
> - Predict how each change affects behaviour or decodability.
> - Explain which comparisons hold the mazes and training conditions fixed.

### ☆ Bonus

Explore when two passage edits interfere and how we can tell a failure to locate the current cell from a failure to choose a move.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

Use a CUDA GPU with bfloat16 support. Our run took 18 minutes 27 seconds, including 265 seconds for the main training loop and 742 seconds for the quiz runs. The CPU fallback is slower. We generate the mazes here and train from scratch.

Allow room for the whole process. The GPU scheduler measured a peak of 8,664 MiB (about 8.5 GiB) for the process. PyTorch reported 1.4 GiB at peak for the tensors it allocated.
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
A maze here is a grid of cells with **passages** between some neighbouring cells; every other neighbouring pair has a wall between them. We store a maze as its set of passages, each a pair of cell tokens.
A cell's token is `row * 7 + column` whatever the maze's size, so the model sees the same token for the same cell in a 6x6 and in a 5x5 maze.

We start with a random spanning tree. Every cell is reachable, and there's exactly one simple path between any two cells. Each extra passage creates a **loop**. Close a passage on a loop and the rest of the loop gives a detour.
Close a passage outside all loops and you split the maze.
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

- `bfs_shortest_path(maze, origin, target)` returns the shortest route as a tuple of cells from `origin` to `target`, or `None` if `target` can't be reached.
  Use `maze.neighbours(cell)` in its given order and keep the first route found on a tie. We'll use that convention for training. When we score paths later, any equally short legal solution counts.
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

Build a random spanning tree of the grid with **randomised Kruskal**: shuffle every neighbouring pair (`grid_edges(size)`), and open a pair only if its two cells are not yet connected (track components with a union-find).
Then open the first `extra_edges` of the pairs you skipped, to make loops. Use `random.Random(seed)` so the same seed gives the same maze.

The result is a `Maze` with a `frozenset` of sorted pairs. Assume `0 <= extra_edges <= (size - 1)**2`. It has exactly `size * size - 1 + extra_edges` passages, and every cell is reachable from every other.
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
A **puzzle** is a maze with an origin and a target, at least five steps apart. We'll use 3 to 9 extra passages for training and set aside 400 mazes with unseen passage sets.
The green dot marks the origin and the red cross marks the target.

**Make a prediction first:** on the maze from the introduction, can you get from 11 to 22 in five steps, the distance you would need on an empty grid?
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
print(f"One shortest path: {sample_path}")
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
Where does the extra walking come from?

<details><summary>Answer</summary>

The first move down would be `11 → 18`, which is blocked. Going left first won't get you a five-step route either. The entrances to 22 are from 21 and 29, each a step beyond the goal in one direction.
BFS gives `11 → 10 → 9 → 8 → 7 → 14 → 21 → 22`. This route overshoots the exit's column and comes back, costing two extra moves.

</details>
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

Each passage is two cell tokens, `a b`. We randomise the order and orientation so no passage has a fixed slot.
Create `rng = random.Random(order_seed)`, shuffle the sorted passages and then draw once per pair with `rng.random()`. Keep `(a, b)` if the draw is below 0.5 and reverse it otherwise. The answer is the BFS path, ending with `PATH_END`.

`tokenize_maze_adjacency(puzzle, order_seed, with_path)` returns `(tokens, prefix_len)`: the list of token ids, and the index of the first answer token (the length of everything up to and including `PATH_START`).
With `with_path=False` it stops after `PATH_START`.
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

The model is a standard pre-layer-norm decoder: token plus position embeddings, four blocks (attention, then an MLP, each added back into the residual stream), a final layer norm and an unembedding.
We give you the blocks, the model and the training loop.
You write the attention, because Part 3 reads its patterns.

`CausalSelfAttention(d_model, n_heads)` takes `x` of shape `[batch, seq, d_model]` and returns the same shape. One linear layer makes queries, keys and values (`self.qkv`). Another mixes the heads' outputs (`self.out`).
Position `i` may attend only to positions `j <= i`. With `return_pattern=True`, return `(output, pattern)`, where `pattern` has shape `[batch, heads, seq, seq]` and contains the attention weights after softmax.

To match our seeded run, read the last dimension of `self.qkv(x)` as all heads' queries, then all keys, then all values.
Grouping each head's query, key and value together also works, but gives the heads different initial weights for the same seed.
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

`self.qkv(x)` has shape `[batch, seq, 3 * d_model]`; reshape it to `[batch, seq, 3, n_heads, d_head]` and permute so that q, k and v are each `[batch, heads, seq, d_head]`. Scores are `q @ k.transpose(-1, -2) / sqrt(d_head)`.
Fill the positions above the diagonal with `-inf` before the softmax.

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

We train the solver to write the **answer**. Predicting the second cell of a passage would also teach it about the grid, but that's a different objective.
`path_loss(logits, tokens, prefix_len)` is the cross-entropy of next-token prediction
**on the path tokens only** (including `PATH_END`), averaged over those tokens. The token at position `i + 1` is predicted by the logits at position `i`; the first path token is predicted from the `PATH_START` position, which
is `prefix_len - 1`.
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

`F.cross_entropy(..., reduction="none")` gives one loss per prediction. Build a boolean mask over the `seq - 1` predictions that is true where the *target* position (`i + 1`) is at least `prefix_len` and is not padding,
multiply, and divide by the mask's sum.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we train for 12,000 steps of AdamW with batch size 128, a one-cycle learning rate and bf16 on a GPU. Each batch gets a fresh passage order. This took about four and a half minutes on our GPU.

**Make a prediction first:** will the average loss on the last 200 batches beat the loss of a solver that gives the correct next token probability 1/2 at every step?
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
ax.plot(range(100, len(train_losses) + 1), np.convolve(train_losses, np.ones(100) / 100, mode="valid"), color="#1c7ed6", label="solver")
ax.axhline(math.log(2), ls="--", color="#6c757d", label="p(correct token) = 1/2")
ax.legend(fontsize=8)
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
Does this mean the model can solve a whole maze?

<details><summary>Answer</summary>

Giving the correct token probability $1/2$ costs $-\log(1/2) \approx 0.693$ nats. The last 200 batches average 0.058. But every prediction saw a **correct prefix** from BFS.
At test time a single wrong turn could lead to a prefix the solver has never seen in training.

</details>

## Summary of 1️⃣

- A maze is a set of passages; breadth-first search gives the optimal path that all of our scoring uses, and loops give a maze more than one route.
- The model reads the maze as an adjacency list, then the question, and writes the path. Only the answer is trained.
- Over the last 200 batches the loss averaged 0.058 nats per path token. What happens when the solver has to supply its own prefix?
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

What happens when the solver has to live with its own mistakes? Imagine three outputs for the same maze.

1. every move is legal, but the path wanders in a loop;
2. the path reaches the goal, but takes four extra steps;
3. the path reaches the goal in exactly the BFS distance.

A drawn line that merely looks like a route supports none of these claims. So we score three things separately: **legal** (the path starts at the origin and every step crosses a real passage), **reaches the goal**, and
**optimal** (legal, reaches the goal, and has the BFS length). We decode greedily, one token at a time, feeding each choice back in.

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

`rollout_model(model, puzzles, constrain, max_steps, patch)` decodes a path for each puzzle, a batch at a time.
Tokenise with `batch_tokens(puzzles, seed=5, with_path=False)` and keep a buffer `seq` of shape `[batch, MAX_LEN]` (padded with `PAD`). At
each step, run the model on `seq[:, :longest]`, take the logits at position `pos - 1` of each row (`pos` is where its next token goes), pick the argmax, write it at `pos`, and advance. A row stops at `PATH_END`.
Return, for each puzzle, the list of tokens produced before `PATH_END` (the cells of its path).

With `constrain=True`, we want to know whether the model's *ranking* contains a good path when the environment supplies legality. Allow only the origin for the first prediction.
After that, allow every neighbour of the last cell. If that cell is the target, **also** allow `PATH_END`. The model can still choose to walk away.

Pass `patch=patch` to the model at **every step** so that Part 4 can edit activations during decoding. Stop a row when it emits `PATH_END` or when it has made `max_steps` predictions, whichever comes first.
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

Each step re-runs the model on the whole prefix, which is fine at this size. The logits for the next token are `model(seq[:, :longest])[rows, pos - 1]`, where `rows = arange(batch)`.
Keep one `done` flag per row, so rows that have written `PATH_END` stop collecting tokens.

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

`score_rollouts(paths, puzzles)` returns a dict with the share of puzzles whose path is `"legal"`, `"reach"` (legal and ends on the target) and `"optimal"` (legal, ends on the target, and has exactly the BFS number of steps).
A path is legal if it is nonempty, starts at the origin, every token is a cell (`0 <= token < N_CELLS`) and every consecutive pair is a passage of `puzzle.maze`. Judge each path against its own puzzle's maze.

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
### Exercise - show the solver the wrong maze

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Suppose we show the model maze B and score its route on maze A. A low score could mean it followed B faithfully. It could also mean the swap just broke the model. What's the missing comparison?

Implement `compare_maze_lists(model, puzzles)` on a nonempty batch of distinct mazes of the same grid size.

1. Group row indices by number of passages. Within each group, give each row the **next** row's maze in input order, wrapping around. Keep the row's own origin and target.
   Raise `ValueError` if a group has only one maze because it would be its own control.
2. Run `rollout_model` once on the original batch and once on the swapped batch in the original row order. Use unconstrained decoding throughout.
3. Return three dictionaries from `score_rollouts`, in order. Score the original paths on the originals, the swapped paths on the originals and **the same swapped paths** on the mazes the model actually saw.

For example, with passage counts `[40, 42, 40, 42, 40]` the donor indices should be `[2, 3, 4, 1, 0]`. Why match the counts as well as the grid size?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def compare_maze_lists(model, puzzles: list[Puzzle]) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Score normal paths, swapped paths on the original maze, then swapped paths on the shown maze."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_compare_maze_lists(compare_maze_lists)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Every extra passage pushes the origin and target two positions to the right. Our model has learned position embeddings. What else would change if you swapped lists of different lengths?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We'll also try a **wall-blind baseline** that walks straight to the target, changing the row first and then the column. On our first maze this walk starts with the illegal step `11 → 18`.
Compare it with the solver when we supply legal moves at every step.

**Make a prediction first:** after swapping lists, will the paths be legal mainly on the original mazes, mainly on the ones shown, or rarely on either?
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
Why is the second score for the swapped paths so important? And which of the three scores does a legality mask guarantee?

<details><summary>Answer</summary>

**Same paths, different judges.** Only 21 of 400 swapped paths are legal on the original maze, close to the 23 legal wall-blind walks. Score the *same paths* on the maze shown and 339 are legal. The list matters.
We still don't know whether the solver builds a map or looks up passages as needed.

**What the mask buys.** With the right list and no mask, 350 of 400 paths are legal, 345 reach the target and 301 are optimal. That's 44 successful detours. Constraining the decoder guarantees legality on these connected mazes.
Now 373 reach the target and 303 are optimal. The mask buys 28 more arrivals but just two more shortest paths.

**The shifts.** None of the four shifted batches contains a successful route. The two 6×6 shifts change connectivity **and** move the question to unfamiliar positions.
Even the 5×5 mazes, whose cell tokens all occurred in training, give zero successes. The 7×7 mazes also introduce cells never seen as inputs.
We'd need a separate test to distinguish sensitivity to position from difficulty with a different graph.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

- On 400 held-out mazes like the training ones, the solver produces 350 legal paths, 345 legal arrivals and 301 shortest paths.
- The wall-blind baseline and the wrong-maze control say where the competence comes from: the paths follow the adjacency list that is shown.
- The solver legally reached the goal on 0 of 400 mazes in each shifted batch. Changing grid size or the number of loops also changes the length of the list.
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
Behaviour says the model follows the list. It doesn't say *how*: it might copy cell by cell from the list while it walks, or it might first build a picture of the whole maze.
In a world-model reading, we'd call the second "knowing the walls". As in [1.5.3 OthelloGPT](../../../chapter1_transformer_interp/exercises/part53_othellogpt/1.5.3_OthelloGPT_exercises.ipynb), we'll try to
**read the state of the world out of the residual stream with a linear probe**.

**What a probe is.** A probe is a small model trained to predict a label from the residual stream. If a *linear* probe succeeds on held-out mazes, the information is there in a form that a later layer could read with a single matrix.
We fit a **ridge probe** by least squares with a penalty on the weights. We can solve for the weights directly.
A probe can score well because a label is easy, so we'll compare with a rule that knows only passage frequencies. A good score establishes *decodability*. Whether the solver *uses* the information is a separate question.
Go deeper in [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).

**Where to probe.** The adjacency list is causal: when the model reaches `ADJ_END`, the token that ends the list, it has seen every passage and has not yet seen the question.
That makes it a good place to look for a summary that could support *any* query on this maze. The label for a maze is a 60-vector: for each of the 60 neighbouring pairs in the 6x6 grid, is there a passage (1) or a wall (0)?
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

Think of one output column as a vote about one wall. An intercept alone could learn that a passage is usually open. What we want to know is whether the votes change appropriately **from maze to maze**. We'll fit all 60 votes together.

For `ridge_probe_predict`, standardise each feature using the training column's mean and sample standard deviation (PyTorch's default, plus $10^{-6}$). Append a column of ones for the intercept.
Call this $n \times (d+1)$ matrix $A$. With $k$ targets per row and a $(d+1) \times k$ matrix of weights, we minimise

$$
\|A W - Y\|_F^2 + \lambda \|W\|_F^2.
$$

Here we penalise the intercept too. Setting the gradient to zero gives $(A^\top A + \lambda I) W = A^\top Y$. Solve for $W$ and return predictions on the test rows using the **same training statistics**.
Leave the targets as supplied. For connectivity the caller will supply $-1$ for a wall and $+1$ for a passage, so a score above zero predicts open.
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
Now the probe. We collect the residual stream at `ADJ_END` after 0, 1, 2, 3 and 4 blocks (0 is the embeddings), for 4,000 mazes the model never trained on to fit the probe, and our 400 held-out mazes to test it.
Three lines go on the same axes:

- the **probe**;
- the **geometry-only baseline**: for each of the 60 pairs, guess whichever of open or walled was more common in the probe's training mazes (what you could do knowing the grid and nothing else about a maze);
- the **random-label control**: the same probe trained on labels shuffled between mazes.

A 6×6 tree has 35 passages among 60 possible pairs. With six extra passages, always predicting open already gets $41/60 \approx 0.68$. An independent fair coin would get 0.5 in expectation.
Shuffling whole rows keeps each edge's base rate, so why might the shuffled probe beat a coin?

**Make a prediction first:** does the best `ADJ_END` probe recover most of the gap between the frequency baseline and perfect accuracy, or less than half?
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
How much lower was the best probe's error rate than the baseline's? Could a good score at layer 0 mean the model had already read this maze?

<details><summary>Answer</summary>

The majority vote says “open” on all 60 pairs. It scores 0.684. At the same accuracy, the layer-0 probe sees only a fixed token plus a position.
The position reveals the *number* of passages, but two equally long lists give identical states regardless of which passages are open.

At layers 1 to 4, accuracy reaches 0.767, 0.809, 0.818 and 0.807. At the peak the relative drop in error rate is $(0.818-0.684)/(1-0.684) \approx 42\%$. With shuffled labels, accuracy stays between 0.679 and 0.684.
Those labels still carry the frequency signal.

We score 60 decisions per maze. The 400 mazes give 24,000 related decisions. We also picked the peak on these same 400 mazes. The observed gap between layers 2 and 3 is about 0.009.
We'd want fresh mazes before claiming one layer wins in general.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### A distance probe, against Manhattan distance

Does the solver also keep track of how far it is from the exit? We'll give it the correct path so far and predict the number of steps left from each nonterminal path position. Longer routes contribute more positions.
Round each prediction and give credit within one step.

Our cheap competitor gets one feature, **Manhattan distance** $|r-r_g|+|c-c_g|$. On the first puzzle, that gives five at the start, two short of the true seven.
We'll let a ridge regression learn an offset and scale for this feature on the same fit set.

**Make a prediction first:** which wins on held-out positions, the best residual probe or the fitted Manhattan predictor?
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
print(f"steps-left probe over {len(left_test)} positions, within one step, by layer: {[round(v, 3) for v in distance_probe]}")
print(f"Fitted Manhattan-distance baseline: {manhattan_baseline:.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
What does the cheap predictor get to see that an early residual state might lack?

<details><summary>Answer</summary>

The Manhattan predictor gets the current and target coordinates combined into a useful nonlinear feature. The layer-0 residual at a path cell has only that cell's token and position.
On 3,012 held-out positions, the best linear residual probe gets 0.625 within one step, versus 0.835 for the **fitted** Manhattan predictor. This result leaves open whether another readout could extract distance from the model.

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

The distance probe lost to a predictor that never sees the walls. Perhaps the solver looks up its options locally. Which heads attend to connected neighbours as it walks?

For instance, on the very first move of our sample, cell 11 connects to 10 and 12. Count attention to *every* occurrence of 10 or 12 in the list, even when it appears in a different pair. Attention to the query or the path never counts.

`adjacency_head_score(pattern, tokens, maze, prefix_len, path)` takes one layer's attention pattern for one sequence (`[heads, seq, seq]`), its tokens, the maze, the prefix length, and the path (a list of cells).
The path cell `path[j]` sits at
position `prefix_len + j`. For each `j` except the last, find the positions `p < prefix_len - 6` (the adjacency list) whose token is a neighbour of `path[j]` in `maze`; the score of step `j` is each head's attention at position
`prefix_len + j`
summed over those positions. Skip steps that have no such position. Return the mean over the retained steps as a tensor `[heads]`, or zeros if none remain.
(Giving a *different* maze as `maze` measures the same thing with the wrong neighbours: that's the control.)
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
    totals, steps = pattern.new_zeros(pattern.shape[0]), 0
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
        color = "white" if v > 0.65 * head_true.max() else "black"
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color=color)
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
If a head attends only to the **previous** path cell's occurrences in the list, could it score well?

<details><summary>Answer</summary>

Yes. The previous cell is a connected neighbour too. Even the wrong-maze control can include it, since grids share many passages. And the score counts *every* occurrence of a neighbour in the list.
A neighbour with several passages gets several chances to collect attention. The control doesn't equalise these counts.

On 200 puzzles the three largest gaps, ranked before rounding, are layer 3 head 0 (0.39 versus 0.27), layer 2 head 3 (0.32 versus 0.23) and layer 4 head 1 (0.35 versus 0.25).
To test forward planning, separate the previous cell, the next cell and the remaining neighbours, and compare with their frequencies in the list.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- At the end of the adjacency list, the best probe gets 0.818 of neighbouring pairs right, against 0.684 for the frequency rule and 0.679–0.684 for shuffled labels. Part 4 tests whether the solver uses that information.
- The best steps-left probe gets within one step on 0.625 of positions, well behind the fitted Manhattan predictor at 0.835. A distance score alone tells us little about what the model keeps.
- Three heads (layer 3 head 0, layer 2 head 3 and layer 4 head 1) put about 0.1 more attention on a cell's own neighbours than on another maze's. What do they do with that information?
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
The best probe at `ADJ_END` made about 42% fewer errors than the frequency baseline. Here's a stronger hypothesis to test.
If the solver plans from that position, and our probe directions are the ones it reads, can we block a passage by changing one probe score there?

We'll keep the input fixed and compare two places to intervene. One is `ADJ_END`. The other is the passage's **second token**, the first point where causal attention can combine both endpoints of that pair.
We'll also run the solver on a list with the passage actually deleted.

For example, consider the first case in the experiment. BFS takes `19 → 26 → 33 → 32 → 39 → 38`. Close `33 ↔ 32` and it can take `19 → 18 → 17 → 24 → 31 → 38`. Both have five steps.
So a model that took the second route all along would already score a success on the edited maze. We'll need the unedited model's paths too.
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

Think of the probe score as a coordinate along a direction. Suppose $w=(2,0)$ and $b=1$. At $x=(1,3)$, the score $s(x)=w^\top x+b$ is 3. To reach a score of $-1$ with as little movement as possible, we'd move to $(-1,3)$.
Changing the second coordinate would cost distance without affecting the score.

Implement the same operation in any dimension. For each row, find the smallest shift $\delta$ with $w^\top \delta = \text{target}-s(x)$. Return the new activations $x+\delta$ without changing `x` in place.
Both `x` and `w` have shape `[n, d]`, with one nonzero direction per row. The bias `b` has shape `[n]` and the target is a scalar.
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

Split the shift into a component parallel to $w$ and one perpendicular to it. Which can you drop? If you write the rest as $c w$, how much does a unit change in $c$ move the score?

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

A **case** is `(puzzle, closed, edited_maze, new_steps)`: the puzzle, the set of passages we closed, the maze with them removed, and the number of steps of its shortest path.
`score_reroutes(paths, cases)` returns the shares of cases in which the model's path is:

- `"correct"`: legal in `edited_maze` (so it crosses no closed passage), reaches the target, and has exactly `new_steps` steps;
- `"still_uses"`: legal in the *original* maze, reaches the target, and crosses a closed passage in either direction;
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
Start from 600 new puzzles with paths of at least five steps. Close the middle passage of the **BFS** path and keep cases where the goal remains reachable.
Use exactly these cases for every comparison, including the unedited paths. When we actually delete the passage, the input also gets shorter and the remaining list gets reshuffled.

We'll work in the coordinates of the original residual stream. The ridge probe from Part 3 standardises its inputs, but as a function $f$ of the raw input it's still affine.
Its bias is $f(0)$ and weight row $i$ is $f(e_i)-f(0)$ for the $i$-th unit vector. That gives us a score to set to $-1$ at `ADJ_END`.

At the second token we'll build a different score. Let $\mu_e$ be the mean activation for passage $e$, and $\mu$ the mean over **all** second tokens.
Our **passage-identity direction** $d=\mu_e-\mu$ points from the overall mean towards the passage's mean. A useful coordinate along that line is

$$
s_e(x) = \frac{(x-\mu)^\top d}{d^\top d}.
$$

It reads 1 at $\mu_e$ and 0 at $\mu$. We'll set the score to 0, leaving the other coordinates alone. Compare with a random shift of the same length at the same token, replacing the token state with one from another maze, and
editing an edge outside the BFS route.

**Make a prediction first:** after three blocks, where the probe did best, will editing `ADJ_END` recover most of the benefit of deleting the passage from the list?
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
deleted = score_reroutes(rollout_model(model, [Puzzle(c[2], c[0].origin, c[0].target) for c in cases]), cases)
first, blocked, edited, _ = cases[0]
print(f"First BFS path: {bfs_shortest_path(first.maze, first.origin, first.target)}")
print(f"Closing {sorted(blocked)}: {bfs_shortest_path(edited, first.origin, first.target)}")
print(f"Unedited model path: {clean_paths[0]}")
print(f"Deletion leaves {sum(len(c[2].edges) < SIZE**2 - 1 + 3 for c in cases)} lists shorter than in training.")
print(f"{len(cases)} cases. No edit:                       {no_edit}")
print(f"           Model run on the truly edited list: {deleted}")


# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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
Which control most challenges the claim that we found a special direction for closing a wall? And why do all the curves end together?

<details><summary>Answer</summary>

**The probe and its edit.** After three blocks, the probe reads 0.818 of pairs correctly. Set its score to “wall” and we get 35 optimal paths out of 400, just as we did without an edit. Across layers we get 32 to 35.
Matching totals could hide gains and losses on different mazes. A redundant representation or a different readout could still matter.

**The passage itself.** After one block the identity edit gives 244 optimal routes, versus 149 for a random shift of the same length and 32 for the identity edit off the BFS route. The transplant is the challenge.
Swapping in another maze's token gives 212 here and 228 at the embeddings. Disrupting the passage locally can work surprisingly well even without specifying a “closed” value.

**Deleting the passage from the list.** This gives 228 optimal paths out of 400 (0.570). The number of paths that legally reach the goal in the original maze via the blocked passage drops from 315 to seven.
Deletion also reshuffles the list and leaves 38 lists shorter than any seen in training. The best token edit gets 16 more optimal paths, but we chose its layer on these same 400 cases. We'd need fresh cases to compare the methods fairly.

**A built-in null.** The token edit reaches 188 optimal paths after two blocks and 143 after three. After block four there is no more attention.
Final layer norm and unembedding act separately at each position, so changing an earlier list token can never reach the logits used for decoding. Every final-layer edit must give the unedited paths.
Only the earlier comparisons can surprise us.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - how many paths actually changed? (no code)

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

With no edit, 35 of 400 routes are already optimal in the edited maze. With the token edit after one block, 244 are optimal. A colleague says, “We made the solver change its mind successfully on 244 mazes.”

1. What are the tightest bounds you can put on the number of cases that went **from failure to success**, given only the two counts?
2. Give a paired test of the stronger claim that the solver *specifically stopped using the blocked passage*. Which paths belong in its denominator, and which control would you run on them?

<details><summary>Hint</summary>

Draw a two-by-two table of success before and after the edit. What can go in the cell for two successes?

</details>

<details><summary>Solution</summary>

Let $B$ and $A$ be the sets of successes before and after. We have $|A \setminus B|=244-|A \cap B|$. The overlap could be as large as 35, or zero because the two totals sum to less than 400.
So **209 to 244** cases went from failure to success. Both endpoints fit. We could also have lost anywhere from 0 to 35 successes. Gains minus losses must equal 209.

Now fix the **315** cases whose unedited path legally reached the goal through the blocked passage. Compare the token edit and the same-norm random shift on each one.
Count how often each alone gives a shortest route in the edited maze. Keep all 315 in the denominator, even when both fail. Repeat for the transplant and off-route edit.

We can already bound the comparison. At most 85 of the 244 successes could come from outside these 315, leaving at least 159 inside. The random shift got only 149 across *all* cases.
The transplant got 212, so we'd need the individual outcomes to tell whether the identity edit also beats it on these 315.

Keep the paths too. Two failures could be completely different routes, and two successes could take different shortest paths. Even an unchanged success rate at `ADJ_END` leaves the number of changed routes open.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Start searching at index `seed` in the held-out list. We'll use the first puzzle where closing the passage at fraction `which` of its BFS path leaves a way out. The dashed bar marks that closure.
Change `kind` between `"tokens"`, `"adj_end"`, `"random"`, `"transplant"` and `"off_route"`, or try a different layer.

With `constrain=True` the mask always uses the **original** maze. It still allows the passage we want to block. Why would using the edited maze for the mask spoil the test?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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
Why keep the original mask?

<details><summary>Answer</summary>

The edited mask would veto crossing the new wall even if the activation patch did nothing. In the example we leave the mask off. The search starting at 3 lands on maze 7.
The edited path avoids `9 → 16` and ends at cell 12 after nine steps. Why does it score `other`?

Look closely at the top row. The line goes through two existing walls, at `2 → 3` and `5 → 12`. A legal nine-step detour would go from 8 to 16 via 15, then rejoin the original path.

</details>

## Summary of 4️⃣

- **Are the paths conditioned on the list?** Of the same 400 swapped paths, 21 are legal on the original maze and 339 on the one shown.
- **Can we read the walls?** At `ADJ_END`, the best ridge probe scores 0.818 against 0.684 for the frequency rule and at most 0.684 with shuffled labels.
- **Can we steer the path?** The single-coordinate edit at `ADJ_END` stays near the 35 unedited successes. After one block, the passage edit gives 244 successes against 149 for a random shift, 32 off-route and 212 for a
  transplant. We found a useful place to intervene. The transplant leaves the meaning of that direction open.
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
You've trained a maze solver, scored it three ways, probed what it decodes and edited a wall inside it. Now predict five results you haven't seen. Some runs reuse the same puzzles. What's held out is the result of each change.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried.
A wrong answer here isn't a failure. It shows which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** Each question is worth three points. An interval or word earns all three for an exact match. The ranking earns one point per correctly ordered pair. Your score stays in this notebook.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. The fewest loops &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 3 points

**From the lesson.** On the mixture of 3 to 9 extra passages the solver found a shortest path on 301 of 400 mazes. With only 0 or 1 extra it solved none.

**This question changes.** Use exactly 3 extra passages, the fewest in training. Reusing the generator seed gives us the same underlying trees, but origins and goals can change.

```diff
- held_puzzles = generate_puzzles(400, seed=2, exclude=train_keys)
+ q1_puzzles = generate_puzzles(400, seed=2, extra_edges=3, exclude=train_keys)
```

**How does the number solved optimally change?** Predict the new count minus the mixture count. A change of ten solves is 2.5 percentage points.

| a | b | c | d | e |
|---|---|---|---|---|
| below −40 | −40 to −11 | −10 to 9 | 10 to 39 | 40 or more |

## Q2. Probing where the answer starts &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At `ADJ_END` the probe peaked after three blocks. The model hadn't seen the query yet.

**This question changes.** Read `PATH_START`, the position that predicts the origin. Refit the probes on the same 4,000 mazes and evaluate them on the same 400.
This run also shuffles the list with a continuous row index across each split. Part 3 restarted that index in each batch of 250.

```diff
- x, prefix_len = batch_tokens(puzzles[i : i + 250], seed=5, with_path=False)
- positions = prefix_len - 6   # ADJ_END
+ x, prefix_len = batch_tokens(puzzles, seed=5, with_path=False)  # then batch the forward passes
+ positions = prefix_len - 1   # PATH_START
```

**After how many blocks is connectivity accuracy highest at this position?** Use `"0"`, `"1"`, `"2"`, `"3"` or `"4"`. Pick the first maximum in case of an exact tie.

## Q3. Half the training &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The best `ADJ_END` probe scored 0.818 at 12,000 steps. The frequency baseline scored 0.684. That leaves a gain of about 0.134 over guessing from frequencies.

**This question changes.** Train two new solvers for 6,000 steps each, rescaling the whole learning rate schedule to fit. Find the best probe accuracy separately for each seed, then average the two maxima.

```diff
- model, train_losses = train_maze_transformer(train_puzzles)
+ half, _ = train_maze_transformer(train_puzzles, steps=6_000, seed=seed)  # seeds 1 and 2
```

**What fraction of the full run's gain over the frequency baseline do we recover?** Predict $(\text{mean peak}-\text{baseline})/(\text{full peak}-\text{baseline})$. Zero means no improvement and 1 means the full gain.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0 | 0 to 0.25 | 0.25 to 0.55 | 0.55 to 0.90 | 0.90 or more |

## Q4. Two walls at once &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The one-wall identity edit did best after one block. There, 244 of 400 paths (0.610) were optimal in the edited maze. The unedited paths scored 35 of 400 (0.0875).

**This question changes.** Close two passages along the BFS path, near one third and two thirds of the way along. Apply both identity edits at the **one-wall** winning layer. Start from the same 600 puzzles.
Require at least eight original steps and a surviving route after both closures, which leaves 83 cases. The solver still sees the original list.

```diff
- cases = make_cases(edit_puzzles)
+ cases2 = make_cases(edit_puzzles, n_closed=2)
```

**What share of the 83 paths is optimal in the twice-edited maze?** Think about when avoiding the first blocked passage might also avoid the second.

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.20 | 0.20 to 0.40 | 0.40 to 0.60 | 0.60 to 0.80 | 0.80 or more |

## Q5. Depth &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The four-layer model solved 301 of 400 mazes optimally. Some heads already show substantial neighbour attention in the second layer.

**This question changes.** Train shallower models with the same width, data, batch size, seed and 12,000 updates.

```diff
- model, train_losses = train_maze_transformer(train_puzzles)
+ model, train_losses = train_maze_transformer(train_puzzles, n_layers=1)  # or 2
```

**Rank the share of optimal paths for A (1 layer), B (2 layers) and C (4 layers).** List the lowest score first. Use `<` between runs and `=` when the gap is **at most 0.03**.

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
        "Q1": Interval("b", points=3),
        "Q2": Word("2", points=3, choices=("0", "1", "2", "3", "4")),
        "Q3": Interval("d", points=3),
        "Q4": Interval("c", points=3),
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

**Answer.** b. The seed-0 model solved 267 of 400 puzzles (0.6675), a change of **−34** from 301 (0.7525).

**Mental model.** The strongest clue in Part 2 is where the question lands in the sequence. With three extra passages the list length is familiar. The training set includes 8,437 such mazes.
There are fewer routes to choose from, and wrong turns can be expensive. The decline here is much smaller than the collapse outside the training range.

If you chose c, reusing 301 would give a change of zero. If you chose a, remember that even the sparsest training mazes put the question at positions the solver has seen.
The two samples share 52 maze layouts and no identical puzzles. Changing extra passages also changes which queries pass the minimum-distance filter, so the 34-solve gap doesn't isolate the effect of loops.

</details>

<details>
<summary>Q2. Probing where the answer starts</summary>

**Answer.** 2 blocks. Here are the two sweeps on the seed-0 solver.

| Blocks | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| `ADJ_END` | 0.684 | 0.767 | 0.809 | 0.818 | 0.807 |
| `PATH_START` | 0.684 | 0.711 | 0.782 | 0.743 | 0.729 |

**Mental model.** At layer 0 both markers reveal the list length and both probes equal the frequency baseline. Later, the readout at `PATH_START` needs to support copying the origin.
A good representation for that job needn't retain an equally readable picture of every wall.

If you chose 3, recall that the Part 3 peak was about 0.009 above layer 2. Here the peak comes earlier and the probe scores lower at each nonzero layer.
To isolate position, read both markers from the very same forward passes so the passage order matches too.

</details>

<details>
<summary>Q3. Half the training</summary>

**Answer.** d. Seeds 1 and 2 peak at 0.770 and 0.769, with a mean of 0.770 to three decimal places. The full seed-0 model peaked at 0.818. Subtract the 0.684 frequency baseline from each before dividing.
With the unrounded scores we retain **0.637** of the full gain.

**Mental model.** The early blocks of the full solver already yield a useful readout. A model trained for fewer steps might learn local passage information before it can reliably compose a whole path. This quiz measured the readout alone.

If you chose c, a linear extrapolation in steps gives half the gain. If you chose e, dividing 0.770 by 0.818 gives credit for the 0.684 available from frequencies alone.
These are separate runs with different seeds and schedules, so they don't trace a single training trajectory.

</details>

<details>
<summary>Q4. Two walls at once</summary>

**Answer.** c. The seed-0 solver gets **40/83 ≈ 0.482** after one block. The scores across layers 0 to 4 are 0.169, 0.482, 0.373, 0.289 and 0.060.

**Mental model.** A detour can go round both obstacles at once. The one-wall score is a whole-path success rate on 400 cases. There's no reason to treat it as an independent probability of obeying each wall.
Only 72 of the 83 puzzles were in the one-wall comparison, and we close different passages.

If you chose b, squaring 0.610 gives 0.3721. If you chose d, carrying over 0.610 unchanged lands there. The observed rate falls between those guesses. We would need matched cases to attribute the difference to adding a second closure.

</details>

<details>
<summary>Q5. Depth</summary>

**Answer.** A &lt; B &lt; C. The one-, two- and four-layer solvers score 0.2875, 0.5875 and 0.7525, respectively. All used seed 0.

**Mental model.** Part 3 showed that some heads attend to neighbours. Extra blocks might let a solver combine that information with the goal. The observed gaps of 0.300 and 0.165 both exceed the 0.03 tie rule.

If you chose B = C, finding neighbours alone might still leave the problem of choosing among them. We're comparing one run per depth with equal update counts.
The deeper models also have more parameters and use more computation per step. We haven't measured variation across training seeds at each depth.

</details>

## Try it yourself - reproduce one result

For Q1 you already have the trained solver. Try this in a new cell before deciding whether to rerun all five experiments.

```python
few = generate_puzzles(400, seed=2, extra_edges=3, exclude=train_keys)
paths = rollout_model(model, few)
solved = round(len(few) * score_rollouts(paths, few)["optimal"])
print(solved, solved - round(len(held_puzzles) * normal["optimal"]))
```

## The key runs

The next cell trains four more solvers. It took about 12 minutes on our GPU and checks the answers using unrounded values.

<details>
<summary>Help - how should I read this figure?</summary>

The left panels show interval boundaries. For Q1 the reference is zero change in solves. In Q3 the small dots for the two seeds almost coincide and the larger dot shows their mean.
In Q4 compare the two series at the layer selected by the one-wall run. On the right, compare the two probe peaks and the three depth scores.

</details>

**What this quiz tested**

- Q1 separates a shift within the training range from one outside it.
- Q2 tests whether the best layer transfers to a different position.
- Q3 measures the gain above an informative baseline when training is shorter.
- Q4 tests whether a single-closure result predicts a combined edit.
- Q5 compares depth at fixed update count.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

[Beckmann et al.](https://arxiv.org/abs/2609.21748) study **TaxiGPT**, a transformer trained on walks through Manhattan. They report cases where the model's representations of intersections interfere with each other.
Can we distinguish an error about *where I am* from an error about *which exits are open* here?

First, try decoding the four open directions at a path position. The current cell token itself gives the row and column, so add a probe at the embedding layer as a control.
Score directions other than the next BFS move separately. The next token is still hidden by the causal mask, but a representation that only predicts that move could already tell us about one exit.

Then compare two probes for passages sharing a cell. An edit $\delta = c w_1$ changes the second probe score by $c w_2^\top w_1$.
Does that mean that the model confuses these two passages? Compare with pairs sharing no cells, match how often the passages co-occur, and look for changes in the solver's routes as well as in the readouts.

## Anomaly hunting

Find four legal routes with large detours. Try a different ordering of each list while holding the puzzle fixed. Does the solver take the same detour? Next, inspect the edits that fail.
Does the solver still cross the closed passage or does it find a longer route? Keep the failures when you compare layers.

## What this lesson leaves open

- **Scale and position.** Our shifts change the graph and the list length together. Try permuting the same list before comparing two grids.
- **Replication.** We have one run per depth and two shorter runs. We don't know how stable the layer rankings are across training seeds.
- **Locality.** The two edits change both position and direction. A null result on a single probe coordinate leaves many possible uses of that state.
- **Adding a passage.** Our edits remove evidence for existing passages. How would you create evidence for a new one when there's no corresponding token to patch?

### Further reading

- [Spies et al., *Transformers Use Causal World Models in Maze-Solving Tasks*](https://arxiv.org/pdf/2412.11867#page=8). Figure 9 compares adding and removing connections through sparse autoencoder features.
  Check which examples enter their denominator, then compare it with our 400 cases.
- [Li et al., *Emergent World Representations*](https://arxiv.org/abs/2210.13382) study interventions on OthelloGPT.
  [Nanda's follow-up](https://www.neelnanda.io/mechanistic-interpretability/othello) asks how changing the board labels affects linear decodability.
  Revisit [1.5.3 OthelloGPT](../../../chapter1_transformer_interp/exercises/part53_othellogpt/1.5.3_OthelloGPT_exercises.ipynb) to try it.
'''
