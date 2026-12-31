# %%


import sys
from itertools import permutations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

chapter = "chapter14_jepa_world_models"
section = "part6_sudoku_transformers"
root_dir = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / chapter).is_dir())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))

import part6_sudoku_transformers.tests as tests
import part6_sudoku_transformers.utils as utils

MAIN = __name__ == "__main__"
if MAIN:
    t.set_num_threads(min(2, t.get_num_threads()))

# %%

opening = np.array([4, 1, 2, 0,
                    0, 2, 4, 0,
                    0, 0, 0, 2,
                    0, 0, 0, 0])
A, B, C = 4, 8, 10

# %%

def peer_relations():
    row, col = np.divmod(np.arange(16), 4)
    other = ~np.eye(16, dtype=bool)
    same_row = (row[:, None] == row) & other
    same_col = (col[:, None] == col) & other
    same_box = (row[:, None] // 2 == row // 2) & (col[:, None] // 2 == col // 2) & other
    return np.stack((same_row, same_col, same_box))

# %%

def sudoku_peers():
    return peer_relations().any(axis=0)


if MAIN:
    tests.test_sudoku_peers(sudoku_peers)

# %%

def legal_candidates(boards):
    shows = boards[..., None] == np.arange(1, 5)  # board × cell × digit
    ruled_out = np.einsum("ij,njd->nid", sudoku_peers(), shows)
    return ~ruled_out & (boards == 0)[..., None]


if MAIN:
    tests.test_legal_candidates(legal_candidates)

# %%

if MAIN:
    for name, cell in (("A", A), ("B", B), ("C", C)):
        digits = np.flatnonzero(legal_candidates(opening[None])[0, cell]) + 1
        print(f"{name}: the printed digits allow {digits.tolist()}")

# %%

def solve_in_waves(boards):
    filled, wave = np.array(boards), np.zeros_like(boards)
    for number in range(1, 17):
        candidates = legal_candidates(filled)
        falls = candidates.sum(-1) == 1
        if not falls.any():
            break
        filled[falls] = candidates[falls].argmax(-1) + 1
        wave[falls] = number
    return filled, wave


if MAIN:
    tests.test_solve_in_waves(solve_in_waves)

# %%

if MAIN:
    filled, wave = solve_in_waves(opening[None])
    print("Filled board:\n", filled.reshape(4, 4))
    print("Wave of each cell (0 = printed):\n", wave.reshape(4, 4))

# %%

def solution_grids():
    rows = list(permutations(range(1, 5)))
    solutions = []

    def extend(prefix):
        if len(prefix) == 4:
            solutions.append(prefix)
            return
        for row in rows:
            if len(prefix) % 2 and any(set(row[c:c+2]) & set(prefix[-1][c:c+2]) for c in (0, 2)):
                continue
            if all(all(digit != old[c] for old in prefix) for c, digit in enumerate(row)):
                extend([*prefix, row])

    extend([])
    return np.asarray(solutions).reshape(-1, 16)


def split_grids(grids, seed=146):
    shuffled = grids[np.random.default_rng(seed).permutation(len(grids))]
    return shuffled[:192], shuffled[192:240], shuffled[240:]


def sample_puzzles(source, all_grids, *, clues=6, per_grid=16, seed=147):
    """Hide digits at random and keep puzzles with exactly one solution. Returns boards and answers, (n, 16) each."""
    rng = np.random.default_rng(seed)
    # Pack a grid into one integer, three bits per cell. Then one AND compares all shown cells at once.
    bits = 1 << (3 * np.arange(16, dtype=np.int64))
    complete_codes = all_grids @ bits
    puzzles, answers = [], []
    for answer in source:
        accepted = {}
        for _ in range(60):
            shown = np.argpartition(rng.random((max(64, per_grid * 2), 16)), clues - 1, axis=-1)[:, :clues]
            clue_bits = (7 * bits)[shown].sum(axis=-1)
            clue_codes = (bits * answer)[shown].sum(axis=-1)
            unique = ((complete_codes[None, :] & clue_bits[:, None]) == clue_codes[:, None]).sum(axis=1) == 1
            accepted.update((int(code), cells) for code, cells in zip(clue_codes[unique], shown[unique]))
            if len(accepted) >= per_grid:
                break
        if len(accepted) < per_grid:
            raise ValueError("Too many distinct puzzles requested per grid.")
        for cells in list(accepted.values())[:per_grid]:
            board = np.zeros(16, dtype=np.int64)
            board[cells] = answer[cells]
            puzzles.append(board)
            answers.append(answer)
    return np.asarray(puzzles), np.asarray(answers)

# %%

if MAIN:
    all_grids = solution_grids()
    train_grids, val_grids, test_grids = split_grids(all_grids)
    train_boards, train_answers = sample_puzzles(train_grids, all_grids, per_grid=128, seed=147)
    val_boards, val_answers = sample_puzzles(val_grids, all_grids, per_grid=128, seed=148)
    test_boards, test_answers = sample_puzzles(test_grids, all_grids, per_grid=256, seed=149)
    test_filled, test_wave = solve_in_waves(test_boards)
    print("Training, validation and test boards:", len(train_boards), len(val_boards), len(test_boards))
    print("The opening board's solution is a test grid:", bool((test_grids == solve_in_waves(opening[None])[0]).all(-1).any()))
    print(f"Test boards the wave solver completes correctly: {(test_filled == test_answers).all(-1).sum()}")
    print("Blanks per wave:", {number: int((test_wave == number).sum()) for number in range(1, test_wave.max() + 1)})

# %%

def second_reason(boards, digits):
    """digits (n, 16) names one digit per cell. True for blanks whose digit fits in no other blank of a row, column or box."""
    candidates = legal_candidates(boards)
    index = np.arange(len(boards))[:, None]
    fits = candidates.transpose(0, 2, 1)[index, digits - 1]  # board × cell × other cell: could it take my digit?
    unit = peer_relations() | np.eye(16, dtype=bool)
    places = np.einsum("rco,nco->rnc", unit.astype(int), fits.astype(int))
    return (places == 1).any(axis=0) & (boards == 0)

# %%

def find_dominoes(boards, answers, *, informants=1, second=False):
    candidates, peers = legal_candidates(boards), sudoku_peers()
    _, wave = solve_in_waves(boards)
    waiting = (wave == 2) & (candidates.sum(-1) == 2) & (second_reason(boards, answers) == second)
    rows = []
    for board, b in np.argwhere(waiting):
        b_digit = answers[board, b]
        first, last = np.flatnonzero(candidates[board, b]) + 1
        a_digit = first + last - b_digit
        says_taken = np.flatnonzero(peers[b] & (wave[board] == 1) & (answers[board] == a_digit))
        if len(says_taken) == informants:
            rows.append((board, says_taken[0], b, a_digit, b_digit))
    return np.array(rows, dtype=int).reshape(-1, 5)


if MAIN:
    tests.test_find_dominoes(find_dominoes)

# %%

if MAIN:
    dominoes = find_dominoes(test_boards, test_answers)
    with_second = find_dominoes(test_boards, test_answers, second=True)
    print("Pairs on the opening board (board, A, B, a_digit, b_digit):")
    print(find_dominoes(opening[None], solve_in_waves(opening[None])[0]))
    print(f"Test pairs without a second reason on the printed board: {len(dominoes)}")
    print(f"Test pairs with one: {len(with_second)}")

# %%

class SudokuBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))

    def forward(self, state, visible=None):
        """`visible` (board × cell × cell, optional) says which cells each cell may look at."""
        batch, cells, width = state.shape
        q, k, v = self.qkv(self.norm1(state)).reshape(batch, cells, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        mask = None if visible is None else visible[:, None]
        read = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        state = state + self.out(read.transpose(1, 2).reshape(batch, cells, width))
        return state + self.mlp(self.norm2(state))

# %%

class SudokuTransformer(nn.Module):
    def __init__(self, width=48, heads=4, blocks=4):
        super().__init__()
        self.digit = nn.Embedding(5, width)
        self.position = nn.Embedding(16, width)
        self.blocks = nn.ModuleList(SudokuBlock(width, heads) for _ in range(blocks))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4))

    def forward(self, boards, *, cache=False):
        state = self.digit(boards) + self.position.weight
        states = [state]
        for block in self.blocks:
            state = block(state)
            states.append(state)
        logits = self.readout(state)
        return (logits, t.stack(states)) if cache else logits


if MAIN:
    tests.test_sudoku_transformer(SudokuTransformer)

# %%

def blank_cross_entropy(logits, boards, answers):
    blank = boards == 0
    return F.cross_entropy(logits[blank], answers[blank] - 1)


if MAIN:
    tests.test_blank_cross_entropy(blank_cross_entropy)

# %%

def train_sudoku_transformer(boards, answers, *, blocks=4, steps=800, seed=146, batch_size=128):
    rng = t.Generator().manual_seed(seed)
    with t.random.fork_rng(devices=[]):
        t.random.default_generator.manual_seed(seed)
        model = SudokuTransformer(blocks=blocks)
    boards, answers = t.as_tensor(boards), t.as_tensor(answers)
    optimizer = t.optim.AdamW(model.parameters(), lr=0.002)
    schedule = t.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0005)
    losses = []
    for _ in tqdm(range(steps), desc=f"Training {blocks} blocks, seed {seed}"):
        batch = t.randint(len(boards), (batch_size,), generator=rng)
        optimizer.zero_grad(set_to_none=True)
        loss = blank_cross_entropy(model(boards[batch]), boards[batch], answers[batch])
        loss.backward()
        optimizer.step()
        schedule.step()
        losses.append(loss.item())
    return model.eval(), losses


@t.no_grad()
def run_with_states(model, boards):
    """The digit each cell would answer (n, 16), and all states (blocks + 1, n, 16, width)."""
    parts = [model(chunk, cache=True) for chunk in t.as_tensor(boards).split(512)]
    logits, states = t.cat([part[0] for part in parts]), t.cat([part[1] for part in parts], dim=1)
    return logits.argmax(-1).numpy() + 1, states

# %%

if MAIN:
    model, losses = train_sudoku_transformer(train_boards, train_answers)
    says, states = run_with_states(model, test_boards)
    t.manual_seed(0)
    untrained_says, _ = run_with_states(SudokuTransformer().eval(), test_boards)
    
    waves = (1, 2, 3, 4)
    by_wave = {name: [(digits == test_answers)[test_wave == number].mean() for number in waves]
               for name, digits in (("Transformer", says), ("Untrained transformer", untrained_says))}
    solved = ((says == test_answers) | (test_boards != 0)).all(-1)
    print(f"Test boards with every blank right: {solved.sum()} of {len(solved)} ({solved.mean():.1%})")
    for name, values in by_wave.items():
        print(f"{name:22s}", "  ".join(f"wave {number}: {value:6.1%}" for number, value in zip(waves, values)))
    
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    left.plot(np.arange(1, len(losses) + 1), losses, color="#4268aa")
    left.axhline(np.log(4), color="#6e7681", linestyle="--", label="Four equally likely digits")
    left.set(xlabel="Training step", ylabel="Cross entropy on blank cells", title="Training on finished boards")
    left.legend()
    for shift, (name, color) in zip((-0.2, 0.2), (("Transformer", "#4268aa"), ("Untrained transformer", "#b8bec6"))):
        right.bar(np.array(waves) + shift, 100 * np.array(by_wave[name]), 0.4, color=color, label=name)
    right.axhline(100, color="#2c8a78", linestyle="--", label="Wave solver")
    right.set(xticks=waves, yticks=range(0, 101, 20), xlabel="Wave in which the rule fills the blank",
              ylabel="Blanks answered correctly (%)", ylim=(0, 128), title="Unseen boards")
    right.legend(fontsize=8, loc="upper center", ncols=3)
    plt.show()

# %%

def find_chains(boards, answers):
    """One row (board, A, B, C, a_digit, b_digit) per chain. B is `b_digit` and C is `a_digit`, the same digit as A. Each could also be the other."""
    candidates, peers = legal_candidates(boards), sudoku_peers()
    _, wave = solve_in_waves(boards)
    after_wave_1 = np.where(wave == 1, answers, boards)
    middle = {(board, b): (a, a_digit, b_digit) for board, a, b, a_digit, b_digit in find_dominoes(boards, answers)}
    waiting = (wave == 3) & (candidates.sum(-1) == 2)
    waiting &= ~second_reason(boards, answers) & ~second_reason(after_wave_1, answers)
    rows = []
    for board, c in np.argwhere(waiting):
        other = (np.flatnonzero(candidates[board, c]) + 1).sum() - answers[board, c]
        says_other = np.flatnonzero(peers[c] & np.isin(wave[board], (1, 2)) & (answers[board] == other))
        if len(says_other) == 1 and (board, says_other[0]) in middle:
            a, a_digit, b_digit = middle[board, says_other[0]]
            if not peers[a, c] and a_digit == answers[board, c]:
                rows.append((board, a, says_other[0], c, a_digit, b_digit))
    return np.array(rows, dtype=int).reshape(-1, 6)

# %%

@t.no_grad()
def early_answers(model, states):
    return model.readout(states).argmax(-1).numpy() + 1


if MAIN:
    tests.test_early_answers(early_answers)

# %%

def trained_reader(fit_states, fit_boards, fit_answers, states):
    """Fit one linear reader per state on the blanks of the fit boards. Return its digits for `states`."""
    blank = t.as_tensor(fit_boards == 0)
    target = F.one_hot(t.as_tensor(fit_answers)[blank] - 1, 4).float()
    digits = []
    for fit, state in zip(fit_states, states):
        x = F.pad(fit[blank], (0, 1), value=1.0)
        weight = t.linalg.solve(x.T @ x + 0.01 * t.eye(x.shape[1]), x.T @ target)
        digits.append((F.pad(state, (0, 1), value=1.0) @ weight).argmax(-1) + 1)
    return t.stack(digits).numpy()

# %%

if MAIN:
    chains = find_chains(test_boards, test_answers)
    val_says, val_states = run_with_states(model, val_boards)
    lens = early_answers(model, states)
    reader = trained_reader(val_states, val_boards, val_answers, states)
    groups = {
        "A (wave 1)": (dominoes[:, 0], dominoes[:, 1], "#c0563b"),
        "B (wave 2)": (dominoes[:, 0], dominoes[:, 2], "#4268aa"),
        "C (wave 3)": (chains[:, 0], chains[:, 3], "#2c8a78"),
    }
    fig, ax = plt.subplots(figsize=(7.6, 4.1), layout="constrained")
    print("Right after block           0      1      2      3      4")
    for name, (board, cell, color) in groups.items():
        for digits, style, label in ((lens, "o-", name), (reader, "s:", None)):
            right_share = (digits[:, board, cell] == test_answers[board, cell]).mean(-1)
            ax.plot(range(5), 100 * right_share, style, color=color, label=label, alpha=1 if label else 0.6)
            print(f"{name if label else '   trained reader':22s}", " ".join(f"{share:6.1%}" for share in right_share), f"  n = {len(board)}")
    ax.plot([], [], "s:", color="#6e7681", label="Same blanks, trained reader")
    ax.axhline(50, color="#6e7681", linestyle="--", linewidth=1, label="Coin between two candidates")
    ax.set(xticks=range(5), xlabel="Blocks passed", ylabel="Blanks that would be right (%)", ylim=(0, 104),
           title="When would each blank answer correctly?")
    ax.legend(fontsize=8, loc="lower right")
    plt.show()
    taken_early = lens[2, chains[:, 0], chains[:, 3]] == chains[:, 5]
    print(f"After block 2, C's cell would answer with the digit that B will take: {taken_early.mean():.0%}")

# %%

@t.no_grad()
def run_held(model, boards, holds, *, after=None):
    boards = t.as_tensor(boards)
    state = model.digit(boards) + model.position.weight
    rows = t.arange(len(boards))
    for number, block in enumerate(model.blocks, start=1):
        state = block(state)
        if after is None or number in after:
            for cells, states in holds:
                state[rows, t.as_tensor(cells)] = states[number]
    return model.readout(state)


if MAIN:
    tests.test_run_held(run_held, SudokuTransformer)

# %%

def four_changes(dominoes, wave, answers, seed=0):
    rng = np.random.default_rng(seed)
    board, a, b, a_digit, b_digit = dominoes.T
    third = np.array([rng.choice([d for d in range(1, 5) if d not in pair]) for pair in zip(a_digit, b_digit)], dtype=int)
    allowed = (wave[board] == 1) & ~sudoku_peers()[b] & (answers[board] != b_digit[:, None])
    stranger = np.array([rng.choice(np.flatnonzero(row)) if row.any() else -1 for row in allowed], dtype=int)
    return {"same": (a, a_digit), "clash": (a, b_digit), "third": (a, third), "stranger": (stranger, b_digit)}


if MAIN:
    tests.test_four_changes(four_changes)

# %%

def donor_states(donors, cells, digits, seed=0):
    """States (blocks + 1, n, width) of blanks at `cells` that the network worked out to be `digits` on other boards."""
    boards, answers, says, states = donors
    rng = np.random.default_rng(seed)
    usable = (solve_in_waves(boards)[1] == 1) & (says == answers)
    chosen = [rng.choice(np.flatnonzero(usable[:, cell] & (answers[:, cell] == digit))) for cell, digit in zip(cells, digits)]
    return states[:, chosen, cells]


def share_with_interval(hits, boards, per_grid=256, draws=1000):
    """Share of hits in percent, and a 95% interval from drawing finished grids again."""
    grid = np.unique(boards // per_grid, return_inverse=True)[1]
    hit, count = np.bincount(grid, hits), np.bincount(grid)
    picks = np.random.default_rng(0).integers(0, len(hit), (draws, len(hit)))
    low, high = np.quantile(hit[picks].sum(1) / count[picks].sum(1), (0.025, 0.975))
    return 100 * hits.mean(), 100 * low, 100 * high


def ask_b(model, dominoes, says, donors):
    """Run the four changes. Each entry holds the kept dominoes ("rows"), the digit that was "said", B's new digits ("b"),
    and the share of the changed cell's *other* blank peers that give a new answer ("others")."""
    board, a, b, a_digit, b_digit = dominoes.T
    known = dominoes[(says[board, a] == a_digit) & (says[board, b] == b_digit)]
    results = {}
    for name, (cells, digits) in four_changes(known, test_wave, test_answers).items():
        rows, cells, digits = known[cells >= 0], cells[cells >= 0], digits[cells >= 0]
        board, b, index = rows[:, 0], rows[:, 2], np.arange(len(rows))
        new = run_held(model, test_boards[board], [(cells, donor_states(donors, cells, digits))]).argmax(-1).numpy() + 1
        others = sudoku_peers()[cells] & (test_boards[board] == 0)
        others[index, b] = False
        results[name] = {"rows": rows, "said": digits, "b": new[index, b], "others": (new != says[board])[others].mean()}
    return results

# %%

if MAIN:
    labels = {"same": "A says its\nown digit", "clash": "A says\nB's digit", "third": "A says a\nthird digit",
              "stranger": "a stranger says\nB's digit"}
    donors = (val_boards, val_answers, val_says, val_states)
    changed = ask_b(model, dominoes, says, donors)
    switched = {}
    print("Change      pairs   B switches to A's digit   B keeps its answer   other blank peers with a new answer")
    for name, change in changed.items():
        rows, new = change["rows"], change["b"]
        switched[name] = share_with_interval(new == rows[:, 3], rows[:, 0])
        share, low, high = switched[name]
        kept = 100 * (new == rows[:, 4]).mean()
        print(f"{name:10s}  {len(rows):5d}   {share:5.1f}%  [{low:4.1f}, {high:4.1f}] {kept:15.1f}% {100 * change['others']:20.1f}%")
    
    fig, ax = plt.subplots(figsize=(7.4, 3.9), layout="constrained")
    utils.bars(ax, [labels[name] for name in switched], list(switched.values()),
               colors=["#8c929c", "#c0563b", "#d9a441", "#8c929c"])
    ax.set(ylabel="B's that switch to the other digit (%)", ylim=(0, 104), title="We change one cell. What does B answer?")
    plt.show()

# %%

def only_fits_in_b(dominoes, boards, wave, answers, a_says, digit):
    board, a, b = dominoes[:, :3].T
    index = np.arange(len(dominoes))
    seen = np.where(wave[board] == 1, answers[board], boards[board])
    seen[index, a] = a_says
    digits = answers[board].copy()
    digits[index, b] = digit
    return second_reason(seen, digits)[index, b]


if MAIN:
    tests.test_only_fits_in_b(only_fits_in_b)

# %%

if MAIN:
    def print_groups(change, groups):
        rows, new = change["rows"], change["b"]
        for name, group in groups.items():
            share, low, high = share_with_interval((new == rows[:, 3])[group], rows[group, 0])
            print(f"  {name:34s} n = {group.sum():4d}   switches: {share:4.1f}%  [{low:.1f}, {high:.1f}]")
    
    
    clash, third = changed["clash"], changed["third"]
    pairs = clash["rows"]  # the same pairs as in "third"
    own = only_fits_in_b(pairs, test_boards, test_wave, test_answers, a_says=np.zeros(len(pairs), dtype=int), digit=pairs[:, 4])
    freed = only_fits_in_b(pairs, test_boards, test_wave, test_answers, a_says=third["said"], digit=pairs[:, 3])
    print("A says B's digit")
    print_groups(clash, {"B's digit fits only in B": own, "it fits elsewhere, too": ~own})
    print("A says a third digit")
    print_groups(third, {"only B's digit is forced into B": own & ~freed, "both are (a contradiction)": own & freed,
                         "neither is": ~own & ~freed, "only A's old digit is": ~own & freed})

# %%

def hold_the_middle(boards, chains, a_states, clean_states, seed=0):
    rng = np.random.default_rng(seed)
    board, a, b, c = chains[:, :4].T
    index = np.arange(len(chains))
    allowed = (boards[board] == 0) & sudoku_peers()[c]
    allowed[index, a] = allowed[index, b] = False
    other = np.array([rng.choice(np.flatnonzero(row)) for row in allowed])
    change = (a, a_states)
    return {
        "A changed": [change],
        "B held": [change, (b, clean_states[:, board, b])],
        "other held": [change, (other, clean_states[:, board, other])],
    }


if MAIN:
    tests.test_hold_the_middle(hold_the_middle)

# %%

def ask_b_and_c(model, chains, says, clean_states, donors):
    """What B and C answer in each run: {name: (B's digits, C's digits)}, and the kept rows of chains."""
    board, a, b, c, a_digit, b_digit = chains.T
    known = chains[(says[board, a] == a_digit) & (says[board, b] == b_digit) & (says[board, c] == a_digit)]
    board, a, b, c, a_digit, b_digit = known.T
    runs = {"same": [(a, donor_states(donors, a, a_digit))]}
    runs |= hold_the_middle(test_boards, known, donor_states(donors, a, b_digit), clean_states)
    index, results = np.arange(len(known)), {}
    for name, holds in runs.items():
        new = run_held(model, test_boards[board], holds).argmax(-1).numpy() + 1
        results[name] = new[index, b], new[index, c]
    return known, results

# %%

if MAIN:
    known, chain_runs = ask_b_and_c(model, chains, says, states, donors)
    c_switched = {}
    print(f"{len(known)} chains            B switches    C switches")
    for name, (new_b, new_c) in chain_runs.items():
        c_switched[name] = share_with_interval(new_c == known[:, 5], known[:, 0])
        share, low, high = c_switched[name]
        print(f"{name:18s}  {100 * (new_b == known[:, 4]).mean():8.1f}%   {share:8.1f}%  [{low:.1f}, {high:.1f}]")
    
    # The same four runs on the opening board
    one = opening[None]
    one_says, one_states = run_with_states(model, one)
    row = np.array([[0, A, B, C, 3, 1]])
    one_runs = {"Untouched": []}
    one_runs |= hold_the_middle(one, row, donor_states(donors, [A], [1]), one_states)
    titles = {"Untouched": "Untouched", "A changed": "A says 1", "B held": "A says 1, B held clean", "other held": "A says 1, D held clean"}
    D = int(one_runs["other held"][1][0][0])
    fig = plt.figure(figsize=(11, 7), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1, 1.15))
    for ax, (name, holds) in zip(top.subplots(1, 4), one_runs.items()):
        new = run_held(model, one, holds).argmax(-1).numpy()[0] + 1
        utils.draw_board(ax, opening, new, before=one_says[0], marks={"A": A, "B": B, "C": C} | ({"D": D} if name == "other held" else {}), title=titles[name])
    ax = bottom.subplots()
    utils.bars(ax, ["A says its\nown digit", "A says\nB's digit", "A says B's digit,\nB held clean", "A says B's digit,\nanother blank held clean"],
               list(c_switched.values()), colors=["#8c929c", "#c0563b", "#2c8a78", "#8c929c"])
    ax.set(ylabel="C's that switch (%)", ylim=(0, 104), title=f"The third domino, {len(known)} chains: C is no peer of A")
    fig.suptitle("A digit nobody wrote", fontsize=14)
    plt.show()

# %%

if MAIN:
    second_model, _ = train_sudoku_transformer(train_boards, train_answers, seed=1)
    second_says, second_states = run_with_states(second_model, test_boards)
    second_donors = (val_boards, val_answers, *run_with_states(second_model, val_boards))
    second_changed = ask_b(second_model, dominoes, second_says, second_donors)
    second_known, second_runs = ask_b_and_c(second_model, chains, second_says, second_states, second_donors)
    print("B switches            first network   second network")
    for name in changed:
        print(f"  {name:18s} {switched[name][0]:12.1f}% {100 * (second_changed[name]['b'] == second_changed[name]['rows'][:, 3]).mean():14.1f}%")
    print("C switches")
    for name in chain_runs:
        print(f"  {name:18s} {c_switched[name][0]:12.1f}% {100 * (second_runs[name][1] == second_known[:, 5]).mean():14.1f}%")

# %%

if MAIN:
    my_board = opening.copy()
    my_cells = [A]   # cells to change, 0 to 15 in reading order; they must be blank
    my_digits = [1]  # what each of them should say
    
    before, _ = run_with_states(model, my_board[None])
    my_holds = [([cell], donor_states(donors, [cell], [digit])) for cell, digit in zip(my_cells, my_digits)]
    after = run_held(model, my_board[None], my_holds).argmax(-1).numpy() + 1
    utils.print_boards(my_board, before[0], after[0])

# %%

if MAIN:
    my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Word
    
    quiz = Quiz({
        "Q1": Interval("a", points=2),
        "Q2": Interval("d", points=2),
        "Q3": Word("B", points=2, choices=("B", "C", "both", "neither")),
        "Q4": Interval("e", points=2),
        "Q5": Interval("b", points=3),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    try_after = (2,)
    board, a, b, c, a_digit, b_digit = known.T
    late = run_held(model, test_boards[board], [(a, donor_states(donors, a, b_digit))], after=try_after).argmax(-1).numpy() + 1
    index = np.arange(len(known))
    print(f"A overwritten after block {try_after}: B switches {np.mean(late[index, b] == a_digit):.0%}, C switches {np.mean(late[index, c] == b_digit):.0%}")

# %%

if MAIN:
    @t.no_grad()
    def run_without_looking(model, boards, reader, hidden):
        """A forward pass in which cell reader[i] of board i can't look at cell hidden[i]."""
        boards = t.as_tensor(boards)
        visible = t.ones(len(boards), 16, 16, dtype=t.bool)
        visible[t.arange(len(boards)), t.as_tensor(reader), t.as_tensor(hidden)] = False
        state = model.digit(boards) + model.position.weight
        for block in model.blocks:
            state = block(state, visible)
        return model.readout(state)
    
    
    def b_switches(change):
        return float(np.mean(change["b"] == change["rows"][:, 3]))
    
    
    two_informants = ask_b(model, find_dominoes(test_boards, test_answers, informants=2), says, donors)
    q1 = b_switches(two_informants["third"])
    rows = changed["clash"]["rows"]
    blind = run_without_looking(model, test_boards[rows[:, 0]], reader=rows[:, 2], hidden=rows[:, 1])
    q2 = b_switches({"rows": rows, "b": blind.argmax(-1).numpy()[np.arange(len(rows)), rows[:, 2]] + 1})
    board, a, b, c, a_digit, b_digit = known.T
    index = np.arange(len(known))
    late = run_held(model, test_boards[board], [(a, donor_states(donors, a, b_digit))], after=(3,)).argmax(-1).numpy() + 1
    q3 = {"B": float(np.mean(late[index, b] == a_digit)), "C": float(np.mean(late[index, c] == b_digit))}
    proof = ask_b(model, with_second, says, donors)
    q4 = b_switches(proof["clash"])
    small_model, _ = train_sudoku_transformer(train_boards, train_answers, blocks=2)
    small_says, _ = run_with_states(small_model, test_boards)
    q5 = {name: float((small_says == test_answers)[board, cell].mean()) for name, (board, cell, _) in groups.items()}
    
    print(f"Q1: {q1:.1%} of {len(two_informants['third']['rows'])} B's switch (one informant: {switched['third'][0]:.1f}%)")
    print(f"Q2: {q2:.1%} of {len(rows)} B's switch")
    print(f"Q3: B {q3['B']:.1%}, C {q3['C']:.1%} of {len(known)} chains")
    print(f"Q4: {q4:.1%} of {len(proof['clash']['rows'])} B's switch (same digit: {b_switches(proof['same']):.1%})")
    print("Q5: right with two blocks:", ", ".join(f"{name} {value:.1%}" for name, value in q5.items()))
    
    fig, axs = plt.subplots(1, 5, figsize=(14, 3.5), layout="constrained", width_ratios=(1, 1, 1, 1, 1.3))
    grey, blue = "#b8bec6", "#4268aa"
    axs[0].bar(["one\ninformant", "two\ninformants"], [switched["third"][0], 100 * q1], color=[grey, blue])
    axs[0].set(title="Q1 · A says a third digit", ylabel="Share (%)")
    axs[1].bar(["A says a\nthird digit", "B can't\nlook at A"], [switched["third"][0], 100 * q2], color=[grey, blue])
    axs[1].set(title="Q2 · B's that switch")
    axs[2].bar(["B", "C"], [100 * q3["B"], 100 * q3["C"]], color=blue)
    axs[2].set(title="Q3 · A changed after block 3")
    axs[3].bar(["no printed\nproof", "printed\nproof"], [switched["clash"][0], 100 * q4], color=[grey, blue])
    axs[3].set(title="Q4 · A says B's digit")
    final = {name: 100 * (says == test_answers)[board, cell].mean() for name, (board, cell, _) in groups.items()}
    place = np.arange(3)
    axs[4].bar(place - 0.2, list(final.values()), 0.4, color=grey, label="4 blocks")
    axs[4].bar(place + 0.2, [100 * value for value in q5.values()], 0.4, color=blue, label="2 blocks")
    axs[4].axhline(50, color="#6e7681", linestyle="--", linewidth=1)
    axs[4].set(title="Q5 · Right answers", xticks=place, xticklabels=["A", "B", "C"])
    axs[4].legend(fontsize=8, loc="upper center", ncols=2)
    for ax in axs:
        for group in ax.containers:
            ax.bar_label(group, fmt="%.0f", fontsize=9, padding=1)
        ax.set(ylim=(0, 124), yticks=range(0, 101, 20))
    plt.show()
    
    
    def letter(value, edges):
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    reached = [name for name, value in q3.items() if value >= 0.2]
    for question, actual in {
        "Q1": letter(q1, (0.08, 0.25, 0.50, 0.75)),
        "Q2": letter(q2, (0.05, 0.20, 0.40, 0.70)),
        "Q3": {0: "neither", 1: reached[0] if reached else "", 2: "both"}[len(reached)],
        "Q4": letter(q4, (0.10, 0.25, 0.40, 0.60)),
        "Q5": letter(q5["C (wave 3)"], (0.35, 0.60, 0.75, 0.90)),
    }.items():
        score, _ = quiz.questions[question].grade(actual)
        assert score == quiz.questions[question].out_of, f"{question}: key changed to {actual}"

# %%

def lattice_units(n):
    """The rows, columns and boxes of an n×n board, as Boolean masks over its cells."""
    row, col = np.divmod(np.arange(n * n), n)
    box = int(n ** 0.5)
    return [*(row == k for k in range(n)), *(col == k for k in range(n)),
            *((row // box == r) & (col // box == c) for r in range(box) for c in range(box))]

# %%

def lattice_deduction(board):
    grid = np.array(board, copy=True)
    n = len(grid)
    if grid.shape != (n, n) or n not in (4, 9):
        raise ValueError("A Sudoku board must be 4×4 or 9×9.")
    digits = set(range(1, n + 1))
    units = [np.flatnonzero(mask) for mask in lattice_units(n)]
    if not np.isin(grid, [0, *digits]).all():
        raise ValueError("Use zero for blanks and positive digits up to the board size.")

    def candidates():
        flat = grid.ravel()
        allowed = [digits.copy() if digit == 0 else {int(digit)} for digit in flat]
        for unit in units:
            shown = [int(flat[cell]) for cell in unit if flat[cell] != 0]
            if len(set(shown)) != len(shown):
                raise ValueError("The clues conflict.")
            for cell in unit:
                if flat[cell] == 0:
                    allowed[cell].difference_update(shown)
        if any(not options for options in allowed):
            raise ValueError("A blank has no candidate left.")
        return allowed

    while True:
        allowed = candidates()
        moves = [(cell, next(iter(options))) for cell, options in enumerate(allowed) if not grid.flat[cell] and len(options) == 1]
        if not moves:
            return grid
        for cell, digit in moves:
            grid.flat[cell] = digit


if MAIN:
    tests.test_lattice_deduction(lattice_deduction)

# %%

if MAIN:
    classic = np.array([
        [5,3,0,0,7,0,0,0,0], [6,0,0,1,9,5,0,0,0], [0,9,8,0,0,0,0,6,0],
        [8,0,0,0,6,0,0,0,3], [4,0,0,8,0,3,0,0,1], [7,0,0,0,2,0,0,0,6],
        [0,6,0,0,0,0,2,8,0], [0,0,0,4,1,9,0,0,5], [0,0,0,0,8,0,0,7,9],
    ])
    sparse = np.array([
        [0,0,0,0,0,0,0,1,0], [4,0,0,0,0,0,0,0,0], [0,2,0,0,0,0,0,0,0],
        [0,0,0,0,5,0,4,0,7], [0,0,8,0,0,0,3,0,0], [0,0,1,0,9,0,0,0,0],
        [3,0,0,4,0,0,2,0,0], [0,5,0,1,0,0,0,0,0], [0,0,0,8,0,6,0,0,0],
    ])
    for name, puzzle in (("4×4 opening board", opening.reshape(4, 4)), ("9×9 classic", classic), ("9×9 with 17 digits", sparse)):
        print(f"{name}: {(puzzle == 0).sum()} → {(lattice_deduction(puzzle) == 0).sum()} blanks")

# %%
