# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Mazes and a solver", "icon": "1-circle-fill", "subtitle": "(25%)"},
    {"title": "Behaviour", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "Does it know the walls?", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "Who reads the walls?", "icon": "4-circle-fill", "subtitle": "(30%)"},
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

Here are three stories:

- **It just heads for the exit**, and hopes for the best.
- **It draws a map.** While reading the list it stores where the walls are, and later it plans from that map.
- **It looks things up.** It keeps no map, and goes back to single passages in the list as it walks.

How could you tell these apart if all three give the same answer on an easy maze?

We'll train a four-layer transformer on small 6×6 mazes. This is a version of the task in [Spies et al., Fig. 1](https://arxiv.org/pdf/2412.11867#page=3), with each passage written as just two cell tokens.
Later we'll build **twin mazes**: two lists in which two numbers have traded places, so that the best way out is a different one. They'll let us ask *where* in the network the solver finds out about a wall.

In this section you will:

- train a solver and score the legality, goal reach and optimality of its paths,
- swap two mazes' passage lists while keeping the start, goal and list length fixed,
- probe the model's hidden states for the maze's walls, and test the probe's score against the cheapest rival you can think of,
- build twin mazes and check who can tell them apart,
- copy the solver's internal state from one twin to the other, one place at a time, and watch which exit it takes at a fork.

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

We read the residual stream at the end of the passage list and ask whether the maze's walls can be decoded from it. Then we try to explain the probe's score without any map.

> ##### Learning Objectives
>
> - Implement a ridge probe and use it to decode which passages are open, layer by layer.
> - Build the strongest cheap baseline you can think of, and compare with an untrained model.
> - Design mazes on which the baseline is useless, and measure who can tell them apart.

### 4️⃣ Who reads the walls?

Something can be written in a network without anybody reading it. We change what is stored in different places and watch the solver's choice at a fork.

> ##### Learning Objectives
>
> - Implement an edit that makes several probes read new values with the smallest possible step.
> - Implement activation patching between two mazes that differ in two tokens.
> - Compare six conditions, with a matched control, at a decision that has a known right answer.
> - Trace a piece of information through the layers, and say which results were fixed by construction.

### 🎯 Held-out Quiz

Use the controls you built to reason about new changes to the mazes and the solver.

> ##### Learning Objectives
>
> - Predict how each change affects the solver's behaviour or what we can read from it.
> - Explain which result from the lesson your prediction rests on.

### ☆ Bonus

Open questions, limits, and where to read about the same effects in larger models.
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
Now we train for 12,000 steps of AdamW with batch size 128, a one-cycle learning rate and bf16 on a GPU. Each batch gets a fresh passage order.

Your tokeniser writes one row at a time in Python, and the GPU would spend most of the training waiting for it. So we give you `BatchMaker`, which stores all mazes as tensors and shuffles, flips and assembles 128 rows at once on the GPU.
It makes the same kind of rows as `tokenize_maze_adjacency`. The first line of the cell below checks this on a few mazes.

**Make a prediction first:** will the average loss on the last 200 batches beat the loss of a solver that gives the correct next token probability 1/2 at every step?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

`rollout_model(model, puzzles, constrain, max_steps, patch, batch)` decodes a path for each puzzle, a batch at a time.
`batch` is a pair `(tokens, prefix_len)` when we want to write the lists ourselves (Part 4 does). When it's `None`, tokenise with `batch_tokens(puzzles, seed=5, with_path=False)`.
Keep a buffer `seq` of shape `[batch, MAX_LEN]` (padded with `PAD`). At each step, run the model on `seq[:, :longest]`, take the logits at position `pos - 1` of each row (`pos` is where its next token goes), pick the argmax, write it at `pos`, and advance. A row stops at `PATH_END`.
Return, for each puzzle, the list of tokens produced before `PATH_END` (the cells of its path).

With `constrain=True`, we want to know whether the model's *ranking* contains a good path when the environment supplies legality. Allow only the origin for the first prediction.
After that, allow every neighbour of the last cell. If that cell is the target, **also** allow `PATH_END`. The model can still choose to walk away.

Pass `patch=patch` to the model at **every step** so that Part 4 can change activations during decoding. Stop a row when it emits `PATH_END` or when it has made `max_steps` predictions, whichever comes first.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def rollout_model(model, puzzles, constrain=False, max_steps=40, patch=None, batch=None):
    """Greedy decoding. Returns one list of generated path tokens (before PATH_END) per puzzle."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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
Behaviour says the model follows the list. It doesn't say *how*: it might look up passages while it walks, or it might first build a picture of the whole maze.
In a world-model reading, we'd call the second "knowing the walls". As in [1.5.3 OthelloGPT](../../../chapter1_transformer_interp/exercises/part53_othellogpt/1.5.3_OthelloGPT_exercises.ipynb), we'll try to
**read the state of the world out of the residual stream with a linear probe**.

**What a probe is.** A probe is a small model trained to predict a label from the residual stream. If a *linear* probe succeeds on held-out mazes, the information is there in a form that a later layer could read with a single matrix.
We fit a **ridge probe** by least squares with a penalty on the weights. We can solve for the weights directly.
A good score establishes *decodability*. Whether the solver *uses* the information is a separate question, and Part 4 is about that one.
Go deeper in [0.7 Foundations Toolkit, Part 4](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb).

**Where to probe.** Attention is causal: when the model reaches `ADJ_END`, the token that ends the list, it has seen every passage and has not yet seen the question.
That makes it a good place to look for a summary that could support *any* query on this maze.

**What to predict.** For each of the 60 neighbouring pairs in the 6x6 grid, is there a passage (1) or a wall (0)? `edge_labels` below writes these 60 answers as a vector.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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
- the **majority rule**: for each of the 60 pairs, guess whichever of open or walled was more common in the probe's training mazes (what you could do knowing the grid and nothing else about a maze);
- the **random-label control**: the same probe trained on labels shuffled between mazes.

A 6×6 tree has 35 passages among 60 possible pairs. With six extra passages, always predicting open already gets $41/60 \approx 0.68$. An independent fair coin would get 0.5 in expectation.
Shuffling whole rows keeps each pair's base rate, so why might the shuffled probe beat a coin?

**Make a prediction first:** does the best `ADJ_END` probe recover most of the gap between the majority rule and perfect accuracy, or less than half?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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
How much lower was the best probe's error rate than the majority rule's? Could a good score at layer 0 mean the model had already read this maze?

<details><summary>Answer</summary>

The majority rule says "open" on all 60 pairs and scores «BASE». The layer-0 probe scores the same: at the embeddings, `ADJ_END` is a fixed token plus a position.
The position reveals the *number* of passages, but two equally long lists give identical states whichever passages are open.

At layers 1 to 4, accuracy reaches «P1», «P2», «P3» and «P4». At the peak the error rate falls by $(«PB»-«BASE»)/(1-«BASE») \approx «ERR»\%$. With shuffled labels, accuracy never gets above «RMAX».

That looks like a map with some smudges. In OthelloGPT we'd now start editing it. Let's first try to be our own toughest critic.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Is it a map or a tally?

Look at the list again: `11 10`, `12 11`, ... Imagine a very lazy reader. It forgets which numbers stood side by side and only keeps a **tally**: how often did each cell's number come up?
In a real list, cell 11 comes up once for each of its passages. That's 49 counts, and not a single one says which cells are connected.

If a tally like this could score as well as our probe, the probe's score wouldn't be evidence for a map.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `count_cells`

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

`count_cells(tokens)` takes a padded batch of token rows `[n, seq]` and returns a float tensor `[n, N_CELLS]`: how often each cell's token appears **in the passage list**, that is, before `ADJ_END`.
The question repeats the origin and the target, so don't count anything after `ADJ_END`.

Below, we'll give these counts to the *same* ridge probe, with the same mazes and labels. We'll also probe a transformer with random weights that has never been trained.

**Make a prediction first:** the majority rule scores 0.68 and the solver's best probe is the peak you just saw. Where does the tally land: near the majority rule, somewhere between the two, or above the solver?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def count_cells(tokens: Tensor) -> Tensor:
    """How often each cell appears in the passage list (before ADJ_END). tokens [n, seq] -> [n, N_CELLS]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    in_list = (tokens == ADJ_END).cumsum(1) == 0
    return t.stack([((tokens == cell) & in_list).sum(1) for cell in range(N_CELLS)], dim=1).float()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_count_cells(count_cells)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

How could a cumulative sum over `tokens == ADJ_END` tell you which positions come before it?

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_TALLY</pre>

</details>

How can 49 counts say so much about 60 walls? And what is left of our map?

<details><summary>Answer</summary>

**Counting gives walls away.** A cell in the middle that comes up once has three walls around it. One that comes up four times has none. Every passage adds one to exactly two cells, so the 60 unknowns are tied down by 36 sums.
A linear probe on the tally gets «TALLY» right, *more* than the best probe on the trained solver («PB»). Even random weights reach «UNT», because untrained attention already mixes the list's tokens into something like a blurred tally.

**What is left?** So far, nothing that needs a map. The score of «PB» can't tell us whether the solver stored walls or just a poor tally. But it doesn't show that the solver has *no* map either.
A better average for one method doesn't mean that the two know the same things. We need mazes on which a tally is useless.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Twin mazes: same numbers, different walls

Take a 2×2 square of cells with two parallel passages and two parallel walls, and give it a **quarter turn**:

```
 a - b          a   b
          →     |   |
 c - d          c   d         (a line is a passage, a gap is a wall)
```

Each of the four cells had one passage inside the square and still has one. So the tally is **exactly** the same, but four walls have changed. In the list, it takes almost nothing. Write the two passages as `a b` and `d c`,
and let their second tokens trade places: `a c` and `d b`. Same length, same tokens, same order everywhere else.

We'll call the two mazes **twins**. The code below looks for twins with one more property that Part 4 needs: after the turn, the *shortest route is a different one*. It uses only the mazes, never the model.

- `quarter_turns(maze)` lists every square that can be turned while the maze stays connected.
- `find_twins(puzzles)` keeps puzzles with exactly one shortest route before and exactly one after the turn. The **fork** is the last cell the two routes share.
  It also picks a second square in the same maze whose turn leaves the shortest route alone. That will be our control in Part 4.
- `twin_batch(twins)` writes the token rows. `a` is the original maze, `b` its twin, and `c` the maze with the control square turned instead. Each row ends with the route up to the fork.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

all_twins = find_twins(generate_puzzles(6000, seed=12, exclude=train_keys))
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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_twins.png" width="560">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The shaded square has been turned and the ring marks the fork. Same origin, same target, same 49 counts. Now we can ask who can tell the twins apart.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `twin_accuracy`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

You have a probe's 60 scores for maze A and its 60 scores for maze B (high means open). Only four pairs of cells differ: A has the two `lost` passages, B has the two `gained` ones.

Boil each row of scores down to one number: the evidence that we're looking at maze A. Add up the scores of the two `lost` passages and subtract those of the two `gained` ones.
A pair of twins is told apart correctly if A's row gives **more** evidence for A than B's row does. An exact tie is a coin flip, so it counts one half.

Return the share of twins told apart, as a float.

- `scores_a`, `scores_b`: `[n, 60]`
- `lost`, `gained`: `[n, 2]`, indices into the 60 columns

Before you run it: what must the tally score here, and what would random scores get?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def twin_accuracy(scores_a: Tensor, scores_b: Tensor, lost: Tensor, gained: Tensor) -> float:
    """Share of twin pairs in which maze A's scores favour A more than maze B's scores do. Ties count one half."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    evidence = lambda scores: scores.gather(1, lost).sum(1) - scores.gather(1, gained).sum(1)
    difference = evidence(scores_a) - evidence(scores_b)
    return ((difference > 0).float() + 0.5 * (difference == 0).float()).mean().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_twin_accuracy(twin_accuracy)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Each row needs its own four columns. Which tensor method picks different columns in different rows?

</details>

**Make a prediction first:** the tally won the first contest. On twins, will the trained solver's probe be near 0.5 like the tally, a little above, or close to 1? And the untrained transformer?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_tally_vs_twins.png" width="860">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Which of the two contests would you use to answer "does it know the walls?", and what does each one leave out?

<details><summary>Answer</summary>

The left panel asks how many walls you'd get right on average. Counting wins it: «TALLY» against «PB». The right panel asks about the one thing a tally can't have, namely *which* cells were paired.
There the tally is stuck at exactly 0.5 (its two rows are identical, so every pair is a tie), the untrained transformer stays between «UTMIN» and «UTMAX», and the trained solver reaches «TWMAX».

So the solver does store walls at `ADJ_END`. Training put something there that isn't in the counts. The average score alone would have led us astray twice: first it looked like a map because we compared it with a weak baseline, then it
looked like a tally because we compared it with a strong one.

What's left out? The twin test compares two mazes with each other. It doesn't say that each single wall is read correctly; the left panel shows that about one in five is not. And neither panel says that the solver *uses* what we read.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

- A ridge probe at `ADJ_END` reads «PB» of the walls. That beats the majority rule («BASE»), but a plain tally of the cells reads «TALLY».
- Twin mazes have the same tally and different walls. The probe on the trained solver tells «TWMAX» of them apart; the tally and an untrained transformer are at chance.
- So the walls are written at the end of the list. Does anybody read them there?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Who reads the walls?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We have found a place where the walls are written down. If the solver plans its route from there, we should be able to change its mind by changing what's written.

The twins are made for this. Their rows differ in two tokens, yet the right move at the **fork** is different: in maze A the shortest route takes the *old* exit, in maze B the *new* one. We feed the solver the same route up to the fork and measure

$$
\text{margin} = \text{logit(new exit)} - \text{logit(old exit)}
$$

at the fork cell. Below zero, the solver prefers maze A's exit. Above zero, it prefers maze B's.

We'll run maze A and change the solver's *activations*, never its input. Each of our three stories from the introduction makes a different forecast:

- **It just heads for the exit.** Then A and B get the same margin in the first place.
- **It draws a map, then plans from it.** Then changing the map at `ADJ_END` moves the margin.
- **It looks passages up as it walks.** Then only changing the passages' own tokens moves the margin.

Before we can test this, we need two tools: one that rewrites what a *probe* reads, and one that swaps in the *whole* state from another run.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `probe_edit`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Think of a probe score as a coordinate along a direction. Suppose $w=(2,0)$ and $b=1$. At $x=(1,3)$, the score $s(x)=w^\top x+b$ is 3. To reach a score of $-1$ with as little movement as possible, we'd move to $(-1,3)$.
Changing the second coordinate would cost distance without affecting the score.

A quarter turn changes **four** walls, so we want to set $k=4$ scores at once. The four directions aren't perpendicular: if we fix one score after the other, each step spoils the last one. So solve for them together.
For each row, find the *smallest* shift $\delta$ with

$$
W \delta = \text{target} - (W x + b),
$$

where $W$ is `[k, d]` with one probe direction per line. Return $x+\delta$ without changing `x` in place. Shapes: `x [n, d]`, `W [n, k, d]`, `b [n, k]`, `target [n, k]`. You can assume that the $k$ directions of a row are linearly independent.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def probe_edit(x: Tensor, W: Tensor, b: Tensor, target: Tensor) -> Tensor:
    """Move each row of x by the smallest step after which its k probe scores W x + b equal `target`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    missing = target - ((W @ x[:, :, None])[:, :, 0] + b)
    coefficients = t.linalg.solve(W @ W.transpose(1, 2), missing[:, :, None])
    return x + (W.transpose(1, 2) @ coefficients)[:, :, 0]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_probe_edit(probe_edit)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

A part of $\delta$ that is perpendicular to all $k$ directions changes no score, so the smallest step is a mix of the directions: $\delta = W^\top c$. Put that into the equation. What system do you have to solve for $c$?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `swap_patch`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

If a probe edit does nothing, a critic will say: "you pushed the wrong direction". So let's also have an edit without any direction to get wrong. Run the donor maze, and copy its **whole residual state** at some positions into the run on maze A.
This is activation patching, as in [1.4.1](../../../chapter1_transformer_interp/exercises/part41_indirect_object_identification/1.4.1_Indirect_Object_Identification_exercises.ipynb).

`swap_patch(model, donor_tokens, positions, layers)` returns a dictionary for our model's `patch` argument, with one function per entry in `layers`. The function for `layer` takes the residual stream `x [n, seq, d_model]` after that many blocks
and returns a copy in which row `i` has the donor's state (after the same number of blocks) at `positions[i]`, a row of one or more indices.

Later we'll let the solver write whole routes with your patch in place, so `x` may be longer than the donor row. Touch only the given positions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def swap_patch(model, donor_tokens: Tensor, positions: Tensor, layers) -> dict:
    """A patch {layer: fn} that copies the donor run's residual stream at positions [n, n_positions] into the current run."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    _, donor, _ = model(donor_tokens, cache=True)
    rows = t.arange(len(donor_tokens), device=donor_tokens.device)[:, None]

    def copy_from(layer):
        def fn(x):
            x = x.clone()
            x[rows, positions] = donor[layer][rows, positions]
            return x

        return fn

    return {layer: copy_from(layer) for layer in layers}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_swap_patch(swap_patch)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`x[rows, positions]` with `rows` of shape `[n, 1]` picks `positions[i]` in row `i`.

If every function in your dictionary behaves as if it belonged to the *last* layer: when does Python look up the loop variable, when you define the function or when the model calls it?

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - who changes the solver's mind?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-30 minutes on this exercise.
> ```

This is the experiment the whole lesson has been building up to. `compare_edits(model, batch, weights)` returns six patches in a dictionary. The keys are the names of the conditions, and each value is a pair `(tokens, patch)` that we can hand to the model:

| name | the solver reads | what we change inside |
|---|---|---|
| `"maze A"` | `batch["a"]` | nothing (`{}`) |
| `"ADJ_END: probe says B"` | `batch["a"]` | at `ADJ_END`, the four probe scores: $-1$ for the `lost` passages, $+1$ for the `gained` ones |
| `"ADJ_END: whole state of B"` | `batch["a"]` | at `ADJ_END`, everything the twin's run has there |
| `"traded tokens: state of B"` | `batch["a"]` | the same swap, at the two traded tokens |
| `"other square: state of C"` | `batch["a"]` | the control: a swap of the same kind and size, for the square that doesn't matter |
| `"maze B"` | `batch["b"]` | nothing |

Make every edit after **each** block, 1 to `model.n_layers`. This way nobody can say we picked the wrong layer. (Why not at layer 0 as well? For the traded tokens, that would simply hand the solver maze B.)

For the probe edit, `weights[layer] = (W, b)` holds all 60 probes at that layer: `W [60, d_model]` and `b [60]`. Pick the four that belong to each row, in the order `lost`, then `gained`. The edit has to act on the residual stream *as it is when it arrives*.
Which maze's run does the control's donor come from, and which positions do you swap?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def compare_edits(model, batch: dict, weights: list) -> dict:
    """The six conditions as {name: (tokens, patch)}."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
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
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_compare_edits(compare_edits)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Four of the six are one line each. For the probe edit, write a function that makes the patch for *one* layer and call it once per layer. If `walls` has shape `[n, 4]`, what's the shape of `W[walls]`?

</details>

The next cell runs your six conditions on all 400 twins. For half of them, a changed passage touches the fork itself ("near"). For the other half both exits are open in both mazes, and the first change is at least one step further on ("far").
We also let the solver write the whole route from the start in each condition.

**Make a prediction first:** in maze A, the solver mostly takes the old exit. In what share of the twins will it take the *new* exit after each of the four edits?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


def share_and_interval(hits, n_boot=2000):
    """A mean over twins and its 95% bootstrap interval (resampling twins)."""
    hits = hits.float().cpu().numpy()
    means = np.random.default_rng(0).choice(hits, (n_boot, len(hits))).mean(1)
    return hits.mean(), *np.quantile(means, [0.025, 0.975])


conditions = compare_edits(model, b, probe_weights)
start_rows = b["a"].clone()  # the list and the question only: the solver writes the route itself
margins, choices, routes = {}, {}, {}
for name, (tokens, patch) in conditions.items():
    margins[name], choices[name] = at_the_fork(model, tokens, patch, b)
    prompt = tokens.masked_fill(t.arange(tokens.shape[1], device=device)[None] >= b["prefix"][:, None], PAD)
    routes[name] = rollout_model(model, [w.puzzle for w in twins], patch=patch, batch=(prompt, b["prefix"]))

near = b["near"]
print(f"{'':28s}  takes the new exit: near           far              | whole route is B's shortest")
for name in conditions:
    took_new = choices[name] == b["new"]
    cells = ["{:.2f} [{:.2f}, {:.2f}]".format(*share_and_interval(took_new[half])) for half in (near, ~near)]
    whole = np.mean([tuple(r) == w.new_path for r, w in zip(routes[name], twins)])
    print(f"{name:28s}  {cells[0]:>25s}  {cells[1]:>17s}  | {whole:.2f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">FILL_EDITS</pre>

</details>

Now the picture. On top, one pair of twins and the routes the solver writes. The ring marks the fork, and the shaded square is the one we turned. Below, one dot per pair of twins.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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
ax.axhline(0, color="#212529", lw=1)
ax.set_xticks(range(len(conditions)), [name.replace(": ", ":\n") for name in conditions])
ax.set(ylabel="← old exit      margin (logits)      new exit →", title="What moves the solver at the fork? One dot per pair of twins, black bar = mean")
ax.legend(loc="upper left", fontsize=9, markerscale=2)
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
At `ADJ_END`, the probe told «TWMAX» of the twins apart. What happened when we put the twin's whole state there? And which of the three stories is left?

<details><summary>Answer</summary>

«ANSWER_SIG»

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Follow the wall through the network

The traded tokens change the solver's mind. But the fork cell is many positions later, and each block's attention can carry information only once. How does the news travel from the list to the fork?

We can watch it by swapping one place and **one** depth at a time. If we swap in B's state at some position after two blocks and the margin moves, then after two blocks that position holds news about the turned square that later blocks go on to use.
We'll express the effect as a share of the way from A's mean margin to B's: 0 means nothing happened, 1 means it's as good as running maze B.

**Make a prediction first:** we give you eight rows of positions. After one block, which row will be bright? And after two or three blocks, will the *near* and the *far* twins light up the same rows?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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


maps = {}
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True, constrained_layout=True)
for ax, half, title in zip(axes, (near, ~near), ("Near: the change touches the fork", "Far: the change comes at least one step later")):
    names, maps[title] = patch_map(model, b, half)
    image = ax.imshow(maps[title], cmap="Reds", vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(maps[title]):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white" if v > 0.6 else "black")
    ax.set(title=title, xlabel="B's state swapped in after this many blocks", xticks=range(model.n_layers + 1), yticks=range(len(names)), yticklabels=names)
    ax.grid(False)
fig.colorbar(image, ax=axes, label="share of the change from A to B")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/maze_patch_map.png" width="940">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Two columns of each map had to come out the way they did. Which ones, and why? Then follow the red from left to right: where does the news stop on its way to the fork?

<details><summary>Answer</summary>

«ANSWER_MAP»

</details>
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
