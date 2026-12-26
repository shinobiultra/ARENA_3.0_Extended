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

MAIN = __name__ == "__main__"
device = t.device("cpu")
if MAIN:
    t.set_num_threads(min(2, t.get_num_threads()))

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

def clue_tokens(boards):
    boards = t.as_tensor(boards, dtype=t.long)
    flat = boards.reshape(*boards.shape[:-2], 16) if boards.shape[-2:] == (4, 4) else boards
    return F.one_hot(flat, num_classes=5)[..., 1:].float()


if MAIN:
    tests.test_clue_tokens(clue_tokens)

# %%

def legal_candidates(boards):
    flat = np.asarray(boards).reshape(-1, 16)
    present = flat[..., None] == np.arange(1, 5)
    forbidden = np.einsum("ij,bjd->bid", sudoku_peers(), present)
    candidates = ~forbidden & (flat == 0)[..., None]
    return candidates[0] if np.asarray(boards).ndim == 1 or np.shape(boards) == (4, 4) else candidates


if MAIN:
    tests.test_legal_candidates(legal_candidates)

# %%

def valid_partial(board):
    board = np.asarray(board)
    if board.shape != (4, 4) or np.any((board < 0) | (board > 4) | (board != np.floor(board))):
        return False
    units = [*board, *board.T, *(board[r:r+2, c:c+2].ravel() for r in (0, 2) for c in (0, 2))]
    return all(len(unit[unit != 0]) == len(set(unit[unit != 0])) for unit in units)


if MAIN:
    tests.test_valid_partial(valid_partial)

# %%

def apply_move(board, move):
    cell, digit = move
    out = np.array(board, copy=True, order="C")
    if cell not in range(16) or out.flat[cell] or digit not in range(1, 5):
        raise ValueError("A move fills a blank with one digit from 1 to 4.")
    out.flat[cell] = digit
    return out

# %%

def solve_exact(board):
    if not valid_partial(board):
        return None
    blanks = np.flatnonzero(np.asarray(board).ravel() == 0)
    if not len(blanks):
        return np.array(board, copy=True)
    candidates = legal_candidates(board)
    cell = int(blanks[candidates[blanks].sum(axis=-1).argmin()])
    for digit in np.flatnonzero(candidates[cell]) + 1:
        result = solve_exact(apply_move(board, (cell, digit)))
        if result is not None:
            return result
    return None


if MAIN:
    tests.test_solve_exact(solve_exact)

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

# %%

def sample_puzzles(source, all_grids, *, clues=8, per_grid=16, seed=147):
    if not 6 <= clues <= 16 or per_grid < 1:
        raise ValueError("Use 6–16 clues and a positive number of puzzles per source grid.")
    rng = np.random.default_rng(seed)
    bits = 1 << (3 * np.arange(16, dtype=np.int64))
    complete_codes = all_grids @ bits
    puzzles, answers = [], []
    for answer in source:
        accepted = {}
        for _ in range(30):
            # Random ranks give a uniformly sampled subset of exactly 'clues' cells per row.
            shown = np.argpartition(rng.random((max(64, per_grid * 2), 16)), clues - 1, axis=-1)[:, :clues]
            clue_bits = (7 * bits)[shown].sum(axis=-1)
            clue_codes = (bits * answer)[shown].sum(axis=-1)
            unique = ((complete_codes[None, :] & clue_bits[:, None]) == clue_codes[:, None]).sum(axis=1) == 1
            accepted.update((int(code), cells) for code, cells in zip(clue_codes[unique], shown[unique]))
            if len(accepted) >= per_grid:
                break
        if len(accepted) < per_grid:
            raise ValueError("Too many distinct unique-solution puzzles requested per grid.")
        for cells in list(accepted.values())[:per_grid]:
            board = np.zeros(16, dtype=np.int64)
            board[cells] = answer[cells]
            puzzles.append(board)
            answers.append(answer)
    return np.asarray(puzzles), np.asarray(answers)

# %%

if MAIN:
    all_grids = solution_grids()
    train_grids, dev_grids, test_grids = split_grids(all_grids, seed=146)
    train_boards, train_answers = sample_puzzles(train_grids, all_grids, per_grid=128, seed=147)
    dev_boards, dev_answers = sample_puzzles(dev_grids, all_grids, per_grid=16, seed=148)
    test_boards, test_answers = sample_puzzles(test_grids, all_grids, per_grid=16, seed=149)
    puzzle = test_boards[0].reshape(4, 4)
    print("Train / validation / test grids:", *(len(split) for split in (train_grids, dev_grids, test_grids)))
    print("Train / validation / test puzzles:", *(len(split) for split in (train_boards, dev_boards, test_boards)))
    print("Puzzle:\n", puzzle)
    print("Local candidate counts:\n", legal_candidates(puzzle).sum(-1).reshape(4, 4))
    print("Exact completion:\n", solve_exact(puzzle))
    ambiguous = puzzle.ravel().copy()
    ambiguous[ambiguous != 0] = 0
    print("Completions with clues removed:", (all_grids[:, ambiguous != 0] == ambiguous[ambiguous != 0]).all(-1).sum())

# %%

def peer_attention(tokens, peers):
    mask = t.as_tensor(peers, dtype=t.bool, device=tokens.device)
    weights = t.zeros_like(mask, dtype=tokens.dtype).masked_fill(~mask, -t.inf).softmax(-1)
    return (weights @ tokens) * mask.sum(-1, keepdim=True), weights


if MAIN:
    tests.test_peer_attention(peer_attention)

# %%

def candidate_bce(logits, targets, blanks):
    loss = F.binary_cross_entropy_with_logits(logits, targets.to(logits.dtype), reduction="none")
    return (loss * blanks[..., None]).sum() / (blanks.sum().clamp(min=1) * logits.shape[-1])

# %%

def train_candidate_head(counts, targets, blanks, steps=120):
    head = nn.Linear(4, 4, device=counts.device)
    with t.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    optimizer = t.optim.Adam(head.parameters(), lr=0.08)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = candidate_bce(head(counts), targets, blanks)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    return head, t.stack(losses).cpu().numpy()


if MAIN:
    tests.test_train_candidate_head(train_candidate_head)

# %%

def naked_single_move(candidates, board):
    singles = np.flatnonzero((np.asarray(board).ravel() == 0) & (candidates.sum(axis=-1) == 1))
    if not len(singles):
        return None
    cell = int(singles[0])
    return cell, int(candidates[cell].argmax() + 1)


if MAIN:
    tests.test_naked_single_move(naked_single_move)

# %%

@t.no_grad()
def solve_by_head(boards, head, *, peer_mask=None):
    board = t.as_tensor(boards, device=head.weight.device).reshape(-1, 16).clone()
    peers = sudoku_peers() if peer_mask is None else peer_mask
    for _ in range(16):
        counts, _ = peer_attention(clue_tokens(board), peers)
        candidates = head(counts) > 0
        singles = (board == 0) & (candidates.sum(-1) == 1)
        if not singles.any():
            break
        cell = singles.long().argmax(axis=-1)
        active = t.where(singles.any(axis=-1))[0]
        board[active, cell[active]] = candidates[active, cell[active]].long().argmax(-1) + 1
    return board.cpu().numpy()


if MAIN:
    tests.test_solve_by_head(solve_by_head)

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

    def forward(self, state, *, cache=False):
        batch, cells, width = state.shape
        q, k, v = self.qkv(self.norm1(state)).reshape(batch, cells, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        if cache:
            weights = ((q @ k.transpose(-2, -1)) / q.size(-1) ** 0.5).softmax(-1)
            attended = weights @ v
        else:
            weights = None
            attended = F.scaled_dot_product_attention(q, k, v)
        state = state + self.out(attended.transpose(1, 2).reshape(batch, cells, width))
        return state + self.mlp(self.norm2(state)), weights

# %%

class SudokuTransformer(nn.Module):
    def __init__(self, width=48, heads=4):
        super().__init__()
        self.digit = nn.Embedding(5, width)
        self.position = nn.Embedding(16, width)
        self.blocks = nn.ModuleList(SudokuBlock(width, heads) for _ in range(4))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4))

    def forward(self, board, *, cache=False):
        state = self.digit(board) + self.position.weight
        states, attention = [state], []
        for block in self.blocks:
            state, weights = block(state, cache=cache)
            if cache:
                states.append(state)
                attention.append(weights)
        logits = self.readout(state)
        return (logits, states, attention) if cache else logits

    def resume(self, state, layer):
        for block in self.blocks[layer:]:
            state, _ = block(state)
        return self.readout(state)


if MAIN:
    tests.test_sudoku_transformer(SudokuTransformer)

# %%

def blank_cross_entropy(logits, boards, answers):
    cell_loss = F.cross_entropy(logits.transpose(1, 2), answers - 1, reduction="none")
    blanks = boards == 0
    return (cell_loss * blanks).sum() / blanks.sum().clamp(min=1)


if MAIN:
    tests.test_blank_cross_entropy(blank_cross_entropy)

# %%

def train_sudoku_transformer(puzzles, answers, *, steps=800, seed=146, batch_size=128, device="cpu", progress=True):
    rng = t.Generator().manual_seed(seed)
    # Seed initialization without replacing the caller's PyTorch RNG stream.
    with t.random.fork_rng(devices=[]):
        t.random.default_generator.manual_seed(seed)
        model = SudokuTransformer().to(device)
    puzzle, target = (t.as_tensor(x, device=device) for x in (puzzles, answers))
    optimizer = t.optim.AdamW(model.parameters(), lr=0.002)
    schedule = t.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0005)
    losses = []
    for _ in tqdm(range(steps), desc="Training Sudoku", disable=not progress):
        batch = t.randint(len(puzzle), (batch_size,), generator=rng).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = blank_cross_entropy(model(puzzle[batch]), puzzle[batch], target[batch])
        loss.backward()
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())
    return model.eval(), t.stack(losses).cpu().numpy()


@t.no_grad()
def complete_plain(model, boards):
    batch = t.as_tensor(boards, dtype=t.long, device=model.position.weight.device)
    outputs = [t.where(board == 0, model(board).argmax(-1) + 1, board).cpu() for board in batch.split(256)]
    return t.cat(outputs).numpy()


def score_boards(predicted, boards, answers):
    exact = (predicted == answers).all(axis=-1)
    legal = np.asarray([valid_partial(row.reshape(4, 4)) and (row != 0).all() for row in predicted])
    clue_ok = ((boards == 0) | (predicted == boards)).all(axis=-1)
    return {"solve": float(exact.mean()), "legal": float((legal & clue_ok).mean()),
            "digit": float((predicted[boards == 0] == answers[boards == 0]).mean())}

# %%

if MAIN:
    peer_mask = sudoku_peers()
    probe_train = train_boards[np.random.default_rng(153).choice(len(train_boards), 512, replace=False)]
    probe_labels = t.from_numpy(legal_candidates(probe_train))
    probe_blanks = t.from_numpy(probe_train == 0)
    counts, designed_attention = peer_attention(clue_tokens(probe_train), peer_mask)
    head, head_loss = train_candidate_head(counts, probe_labels, probe_blanks)
    model, loss = train_sudoku_transformer(train_boards, train_answers, device=device)
    wrong_order = np.arange(15, -1, -1)
    wrong_graph = peer_mask[wrong_order]
    outputs = {
        "Plain transformer": complete_plain(model, test_boards),
        "Peer attention": solve_by_head(test_boards, head),
        "Wrong peer graph": solve_by_head(test_boards, head, peer_mask=wrong_graph),
    }
    for name, predicted in outputs.items():
        metrics = score_boards(predicted, test_boards, test_answers)
        exact = int((predicted == test_answers).all(-1).sum())
        print(f"{name:19s}  exact {exact:3d}/{len(test_boards)}  blank digit {metrics['digit']:.2%}")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), layout="constrained")
    axes[0].plot(np.arange(1, len(loss) + 1), loss, color="#4268aa", alpha=0.7)
    axes[0].axhline(np.log(4), color="#6e7681", linestyle="--", label="Uniform digits")
    axes[0].set(xlabel="Update", ylabel="Blank digit cross entropy", title="Learn from completed grids")
    axes[0].legend()
    colors = ["#4268aa", "#2c8a78", "#8c929c"]
    axes[1].bar(list(outputs), [np.mean((o == test_answers).all(-1)) for o in outputs.values()], color=colors)
    axes[1].set(ylabel="Share of test puzzles exactly solved", ylim=(0, 1.08), title="Unseen solution grids")
    axes[1].tick_params(axis="x", labelsize=8, rotation=12)
    plt.show()

# %%

@t.no_grad()
def cache_puzzles(model, boards):
    batch = t.as_tensor(boards, device=model.position.weight.device)
    logits_parts, state_parts, attention_parts = [], [], []
    for puzzle in batch.split(128):
        logits, states, attention = model(puzzle, cache=True)
        logits_parts.append(logits.cpu())
        state_parts.append(t.stack(states).cpu())
        attention_parts.append(t.stack(attention).sum(dim=1).cpu())
    return t.cat(logits_parts), t.cat(state_parts, dim=1), t.stack(attention_parts).sum(0) / len(batch)

# %%

def peer_attention_mass(weights, peer_mask):
    mask = t.as_tensor(peer_mask, dtype=weights.dtype, device=weights.device)
    return (weights * mask).sum(dim=-1).mean(dim=-1)


if MAIN:
    tests.test_peer_attention_mass(peer_attention_mass)

# %%

def random_order_mass(weights, peer_mask, *, draws=32, seed=150):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(draws):
        order = rng.permutation(16)
        scores.append(peer_attention_mass(weights, peer_mask[np.ix_(order, order)]))
    return t.stack(scores).mean(0)

# %%

def candidate_probe(acts, targets, blanks, *, shuffle=False, seed=151, lr=0.025, steps=180):
    # Fit one independent affine four-bit probe per layer. Batch the fits in a single einsum.
    x = acts[:, blanks]
    y = targets[blanks].float()
    if shuffle:
        order = t.randperm(len(y), generator=t.Generator().manual_seed(seed))
        y = y[order]
    weight = t.zeros(acts.size(0), acts.size(-1), 4, requires_grad=True)
    bias = t.zeros(acts.size(0), 4, requires_grad=True)
    optimizer = t.optim.Adam([weight, bias], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = t.einsum("lnd,ldk->lnk", x, weight) + bias[:, None]
        F.binary_cross_entropy_with_logits(logits, y.expand_as(logits)).backward()
        optimizer.step()
    return weight.detach(), bias.detach()


if MAIN:
    tests.test_candidate_probe(candidate_probe)

# %%

def probe_logits(acts, probe):
    weight, bias = probe
    return t.einsum("lbnd,ldk->lbnk", acts, weight) + bias[:, None, None]


def probe_scores(acts, probe, boards):
    target = t.from_numpy(legal_candidates(boards))
    blanks = t.from_numpy(boards == 0)
    prediction = (probe_logits(acts, probe) > 0)[:, blanks]
    truth = target[blanks]
    sensitivity = prediction[:, truth].float().mean(-1)
    specificity = (~prediction[:, ~truth]).float().mean(-1)
    return (sensitivity + specificity) / 2, (prediction == truth).all(-1).float().mean(-1)

# %%

if MAIN:
    fit_cache = cache_puzzles(model, probe_train)
    dev_cache = cache_puzzles(model, dev_boards)
    test_cache = cache_puzzles(model, test_boards)
    dev_mass = peer_attention_mass(dev_cache[2], peer_mask)
    dev_random = random_order_mass(dev_cache[2], peer_mask)
    best_head = np.unravel_index(int((dev_mass - dev_random).argmax()), dev_mass.shape)
    test_mass = peer_attention_mass(test_cache[2], peer_mask)
    test_random = random_order_mass(test_cache[2], peer_mask)
    probe_settings = {"lr": 0.025, "steps": 180}
    probe = candidate_probe(fit_cache[1], probe_labels, probe_blanks, **probe_settings)
    shuffled_probe = candidate_probe(fit_cache[1], probe_labels, probe_blanks, shuffle=True, **probe_settings)
    dev_balanced, _ = probe_scores(dev_cache[1], probe, dev_boards)
    edit_layer = 1 + int(dev_balanced[1:4].argmax())
    balanced, exact = probe_scores(test_cache[1], probe, test_boards)
    shuffled_balanced, shuffled_exact = probe_scores(test_cache[1], shuffled_probe, test_boards)
    print(f"Head chosen on validation: block {best_head[0] + 1}, head {best_head[1] + 1}")
    print(f"Test attention on peers: {float(test_mass[best_head]):.2%}, shuffled positions: {float(test_random[best_head]):.2%}")
    print("Edit state chosen on validation: after block", edit_layer)
    print(f"Probe exact candidate sets at that state: {float(exact[edit_layer]):.2%}, shuffled labels: {float(shuffled_exact[edit_layer]):.2%}")
    fig, ax = plt.subplots(figsize=(7.1, 3.6), layout="constrained")
    ax.plot(range(5), balanced, "o-", color="#4268aa", label="Probe, balanced bit accuracy")
    ax.plot(range(5), shuffled_balanced, "o--", color="#6e7681", label="Shuffled labels, balanced")
    ax.plot(range(5), exact, "s-", color="#2c8a78", label="Probe, exact candidate set")
    ax.plot(range(5), shuffled_exact, "s--", color="#a47c51", label="Shuffled labels, exact set")
    ax.set(xticks=range(5), xlabel="Residual state (0 = embedding)", ylabel="Accuracy on test blanks",
           ylim=(-.025, 1.025), title="Candidate information arrives after attention")
    ax.legend(loc="center right", fontsize=8)
    plt.show()

# %%

def control_cells(batch, cell):
    destinations = 4 * ((cell // 4 + 2) % 4) + (cell % 4 + 2) % 4
    peer_or_self = sudoku_peers() | np.eye(16, dtype=bool)
    for board in batch.unique():
        selected = batch == board
        targets = cell[selected].tolist()
        if len(targets) == 1:
            continue
        if len(targets) != 2 or targets[0] == targets[1]:
            raise ValueError("Use one or two distinct target cells per board.")
        # Every pair on a 4×4 board has at least two common non-peers.
        free = np.flatnonzero(~peer_or_self[targets].any(axis=0))
        destinations[selected] = cell.new_tensor(free[:2])
    return destinations

# %%

def patch_candidate_state(state, weight, *, batch, cell, digit, strength=4.0, control="candidate", seed=152):
    # Single or multiple sites, with digits indexed from 1. Sites are unique per puzzle.
    direction = weight[:, digit - 1].T
    direction = direction / direction.norm(dim=-1, keepdim=True).square().clamp(min=1e-12)
    delta = -t.as_tensor(strength, device=state.device)[..., None] * direction
    if control == "random":
        rng = t.Generator().manual_seed(seed)
        noise = t.randn(delta.shape, generator=rng).to(delta)
        delta = F.normalize(noise, dim=-1) * delta.norm(dim=-1, keepdim=True)
    if control == "nonpeer":
        cell = control_cells(batch, cell)
    patched = state.clone()
    patched[batch, cell] += delta
    return patched


if MAIN:
    tests.test_patch_candidate_state(patch_candidate_state)

# %%

def candidate_agreement(clean, edited, goal, local_candidates):
    """The predicted change and local legality at each scored cell."""
    changed_as_predicted = (edited == goal) & (edited != clean)
    legal = local_candidates[t.arange(len(edited)), edited - 1]
    return changed_as_predicted, legal


if MAIN:
    tests.test_candidate_agreement(candidate_agreement)

# %%

def edit_cases(boards, clean_logits, *, count=1):
    """Return one or two matched two-candidate targets per puzzle."""
    if count not in (1, 2):
        raise ValueError("Choose one or two target cells per puzzle.")
    local = t.from_numpy(legal_candidates(boards))
    clean = clean_logits.argmax(-1) + 1
    chosen_is_legal = local.gather(-1, (clean - 1).unsqueeze(-1)).squeeze(-1)
    eligible = (local.sum(-1) == 2) & chosen_is_legal
    enough = eligible.sum(-1, keepdim=True) >= count
    first = eligible & (eligible.cumsum(-1) <= count) & enough
    batch, cell = t.where(first)
    old = clean[batch, cell]
    candidates = local[batch, cell]
    goal = (candidates * t.arange(1, 5)).sum(-1) - old
    return batch, cell, old, goal, candidates


if MAIN:
    tests.test_edit_cases(edit_cases)

# %%

@t.no_grad()
def resumed_targets(model, states, *, layer, batch, cell):
    logits = t.cat([model.resume(chunk, layer=layer).cpu() for chunk in states.split(128)])
    return logits[batch, cell]


@t.no_grad()
def run_edits(model, boards, cached, probe, *, layer, count=1, dose=1.0):
    if dose <= 0:
        raise ValueError("The edit multiplier must be positive.")
    clean_logits, acts, _ = cached
    batch, cell, old, goal, local = edit_cases(boards, clean_logits, count=count)
    if not len(batch):
        raise ValueError("This puzzle sample has no eligible edit sites.")
    # Run only eligible boards, keeping simultaneous edits in the same forward pass.
    keep, remap = t.unique(batch, sorted=True, return_inverse=True)
    weight, bias = probe[0][layer], probe[1][layer]
    target_state = acts[layer, batch, cell]
    selected_weight = weight[:, old - 1].T
    readout_before = (target_state * selected_weight).sum(-1) + bias[old - 1]
    strength = dose * (readout_before + 2.0).clamp(min=4.0)
    ratio = strength / selected_weight.norm(dim=-1).clamp_min(1e-12)
    ratio = ratio / target_state.norm(dim=-1).clamp_min(1e-12)
    residual = acts[layer, keep].to(model.position.weight.device)

    index = t.arange(len(old))
    before = (target_state @ weight + bias) > 0
    before_exact = (before == local).all(-1)
    only_goal = local.clone()
    only_goal[index, old - 1] = False
    other_digits = t.arange(1, 5) != old[:, None]
    clean = clean_logits[batch, cell]
    clean_margin = clean[index, old - 1] - clean[index, goal - 1]
    outcomes = {}
    for control in ("candidate", "random", "nonpeer"):
        patched = patch_candidate_state(
            residual, weight.to(residual), batch=remap, cell=cell, digit=old,
            strength=strength, control=control,
        )
        after = (patched[remap, cell].cpu() @ weight + bias) > 0
        transition = before_exact & (after == only_goal).all(-1)
        collateral = ((after != before) & other_digits).any(-1)
        logits = resumed_targets(model, patched, layer=layer, batch=remap, cell=cell)
        margin = logits[index, old - 1] - logits[index, goal - 1]
        reduction = clean_margin - margin
        edited = logits.argmax(-1) + 1
        flipped, legal = candidate_agreement(old, edited, goal, local)
        outcomes[control] = {
            "flip": float(flipped.float().mean()),
            "legal": float(legal.float().mean()),
            "flips": int(flipped.sum()),
            "legal_count": int(legal.sum()),
            "n": len(edited),
            "puzzles": len(keep),
            "norm_ratio": float(ratio.median()),
            "clean_margin": float(clean_margin.median()),
            "margin_drop": float(reduction.median()),
            "narrowed": int((reduction > 1e-5).sum()),
            "before_exact": int(before_exact.sum()),
            "collateral": int(collateral.sum()),
            "transitions": int(transition.sum()),
            "transition_flips": int((transition & flipped).sum()),
            "removed_bit_before": int(before[index, old - 1].sum()),
            "removed_bit_after": int(after[index, old - 1].sum()),
        }
    return outcomes


def matched_donor_indices(recipients, cells, digits, donor_boards, donor_logits):
    """Pick a donor with that blank/digit, minimizing the number of differing clues."""
    positions, target = cells.cpu().numpy(), digits.cpu().numpy()
    prediction = donor_logits.argmax(-1).cpu().numpy() + 1
    eligible = (donor_boards[:, positions].T == 0) & (prediction[:, positions].T == target[:, None])
    differences = (recipients[:, None, :] != donor_boards[None, :, :]).sum(axis=-1)
    nearest = np.where(eligible, differences, 17).argmin(axis=-1)
    return t.from_numpy(np.where(eligible.any(axis=-1), nearest, -1))


@t.no_grad()
def run_donor_controls(model, boards, cached, donor_boards, donor_cache, *, layer):
    clean, acts, _ = cached
    donor_logits, donor_states, _ = donor_cache
    batch, cell, old, goal, local = edit_cases(boards, clean)
    other = matched_donor_indices(boards[batch.numpy()], cell, goal, donor_boards, donor_logits)
    same = matched_donor_indices(boards[batch.numpy()], cell, old, donor_boards, donor_logits)
    both = (other >= 0) & (same >= 0)
    selected = acts[layer, batch[both]].to(model.position.weight.device)
    site = cell[both]
    rows = t.arange(len(site))
    if not len(site):
        raise ValueError("No sites have both kinds of validation donors.")
    original = selected[rows, site].clone()
    outcomes = {}
    for condition, donors in (("alternative-digit donor", other), ("same-digit donor", same)):
        donor = donor_states[layer, donors[both], site].to(selected)
        state = selected.clone()
        state[rows, site] = donor
        logits = resumed_targets(model, state, layer=layer, batch=rows, cell=site)
        hits, legal = candidate_agreement(old[both], logits.argmax(-1) + 1, goal[both], local[both])
        ratio = (donor - original).norm(dim=-1) / original.norm(dim=-1).clamp_min(1e-12)
        outcomes[condition] = {
            "n": len(site), "flips": int(hits.sum()), "legal_count": int(legal.sum()),
            "norm_ratio": float(ratio.median()),
        }
    return outcomes

# %%

if MAIN:
    doses = (1, 2, 4, 8, 16)
    dose_runs = {
        dose: run_edits(model, test_boards, test_cache, probe, layer=edit_layer, dose=dose)
        for dose in doses
    }
    donors = run_donor_controls(model, test_boards, test_cache, dev_boards, dev_cache, layer=edit_layer)
    print("Dose     Median |edit|/|state|    Predicted switches (target / random / nonpeer)    Locally legal (target)")
    for dose, runs in dose_runs.items():
        target = runs["candidate"]
        counts = " / ".join(str(values["flips"]) for values in runs.values())
        print(f"{dose:>2}×      {target['norm_ratio']:>7.2f}                {counts:>16} of {target['n']}"
              f"                        {target['legal_count']}/{target['n']}")
    base = dose_runs[1]["candidate"]
    print(f"1×: clean median margin {base['clean_margin']:.2f} logits, target median reduction {base['margin_drop']:.2f}")
    for name, run in dose_runs[1].items():
        print(f"1× {name}: margin narrowed at {run['narrowed']}/{run['n']} sites")
    print(f"1×: {base['before_exact']}/{base['n']} pre-edit sets exact, "
          f"{base['removed_bit_before']} selected bits on before and {base['removed_bit_after']} after, "
          f"{base['collateral']} edits with other bit changes")
    print(f"1×: {base['transitions']} complete two-to-one transitions, "
          f"{base['transition_flips']} predicted switches among them")
    for name, run in donors.items():
        print(f"{name}: {run['flips']}/{run['n']} switches, {run['legal_count']}/{run['n']} legal, "
              f"median |edit|/|state| {run['norm_ratio']:.2f}")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.25), layout="constrained")
    x = np.arange(test_mass.numel())
    left.bar(x - 0.18, test_mass.flatten(), 0.36, label="Sudoku peers", color="#4268aa")
    left.bar(x + 0.18, test_random.flatten(), 0.36, label="Random grid order", color="#8c929c")
    left.set(xticks=[1.5, 5.5, 9.5, 13.5], xticklabels=["Block 1", "Block 2", "Block 3", "Block 4"],
             xlabel="Four heads per block", ylabel="Attention mass", ylim=(0, 0.88), title="Where each head reads")
    left.legend(fontsize=8)
    for key, label, color in (
        ("candidate", "Candidate direction", "#276a5e"),
        ("random", "Norm-matched random", "#7d6596"),
        ("nonpeer", "Displaced edit", "#697381"),
    ):
        right.plot(doses, [100 * dose_runs[dose][key]["flip"] for dose in doses],
                   "o-", color=color, label=label)
    right.plot(doses, [100 * dose_runs[dose]["candidate"]["legal"] for dose in doses],
               "s:", color="#9d593c", label="Candidate edit stays legal")
    donor = donors["alternative-digit donor"]
    right.axhline(100 * donor["flips"] / donor["n"], color="#b39758", linestyle="--",
                  label="Alternative-digit donor")
    right.set(xscale="log", xticks=doses, xticklabels=[f"{dose}×" for dose in doses], ylim=(-2, 105),
              xlabel="Edit multiplier", ylabel="Share of sites (%)", title="How much push changes the move?")
    right.minorticks_off()
    right.legend(fontsize=7.8, loc="center left")
    fig.suptitle("Rules it found itself")
    plt.show()

# %%

if MAIN:
    play_board = np.asarray(test_boards[0]).copy()  # Replace the argument to np.asarray with your own list.
    play_cell = int(np.flatnonzero(play_board == 0)[0])
    play_dose = 1.0
    if play_board[play_cell] != 0:
        raise ValueError("Choose a blank cell to inspect a move.")
    play_logits, play_states, _ = cache_puzzles(model, play_board[None])
    play_digit = int(play_logits[0, play_cell].argmax()) + 1
    play_weight, play_bias = probe[0][edit_layer], probe[1][edit_layer]
    play_before = play_states[edit_layer, 0, play_cell] @ play_weight + play_bias
    play_after = patch_candidate_state(
        play_states[edit_layer], play_weight, batch=t.tensor([0]), cell=t.tensor([play_cell]),
        digit=t.tensor([play_digit]), strength=play_dose * max(4.0, float(play_before[play_digit-1]) + 2.0),
    )
    play_result = model.resume(play_after, edit_layer).argmax(-1)[0, play_cell].item() + 1
    play_scores = play_after[0, play_cell] @ play_weight + play_bias
    print("Board:\n", play_board.reshape(4, 4))
    print("Candidates:", np.flatnonzero(legal_candidates(play_board)[play_cell]) + 1)
    print(f"Digit {play_digit} probe score: {float(play_before[play_digit-1]):.2f} → {float(play_scores[play_digit-1]):.2f}")
    print("Model move:", int(play_logits[0, play_cell].argmax()) + 1, "→", play_result)

# %%

if MAIN:
    my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking
    quiz = Quiz({
        "Q1": Interval("c", points=2),
        "Q2": Interval("d", points=2),
        "Q3": Ranking("ROW < COLUMN = BOX"),
        "Q4": Interval("e", points=3),
        "Q5": Interval("a", points=3),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    try_boards, try_answers = sample_puzzles(test_grids, all_grids, clues=6, per_grid=8, seed=155)
    print(score_boards(complete_plain(model, try_boards), try_boards, try_answers))

# %%

if MAIN:
    six_boards, six_answers = sample_puzzles(test_grids, all_grids, clues=6, per_grid=16, seed=154)
    six_cache = cache_puzzles(model, six_boards)
    q1 = score_boards(complete_plain(model, six_boards), six_boards, six_answers)["solve"]
    q2, _ = probe_scores(six_cache[1], probe, six_boards)
    q3 = dict(zip(("ROW", "COLUMN", "BOX"), [
        float(peer_attention_mass(six_cache[2][best_head], mask)) for mask in peer_relations()
    ]))
    half_boards, half_answers = sample_puzzles(train_grids[:144], all_grids, per_grid=128, seed=147)
    half_model, _ = train_sudoku_transformer(half_boards, half_answers, seed=146, device=device)
    q4 = score_boards(complete_plain(half_model, test_boards), test_boards, test_answers)["solve"]
    both = run_edits(model, test_boards, test_cache, probe, layer=edit_layer, count=2, dose=1.0)
    q5 = both["candidate"]["flip"]
    print("Q5 switches by arm:", {arm: round(info["flip"] * info["n"]) for arm, info in both.items()})
    print(f"Q1: {q1:.2%} ({round(q1 * len(six_boards))}/{len(six_boards)})")
    print("Q2:", ", ".join(f"{float(value):.2%}" for value in q2))
    print("Q3:", ", ".join(f"{label} {mass:.2%}" for label, mass in q3.items()))
    print(f"Q4: {q4:.2%} ({round(q4 * len(test_boards))}/{len(test_boards)})")
    print(f"Q5: {q5:.2%} ({round(q5 * both['candidate']['n'])}/{both['candidate']['n']})")
    fig, axs = plt.subplots(1, 5, figsize=(13.5, 3.2), layout="constrained")
    baseline_solve = score_boards(outputs["Plain transformer"], test_boards, test_answers)["solve"]
    axs[0].bar(["8 clues", "6 clues"], [baseline_solve, q1], color=["#8c929c", "#4268aa"])
    axs[0].set(title="Q1 · Clue count", ylabel="Exact solves", ylim=(0, 1.05))
    axs[1].plot(range(5), q2, "o-", color="#4268aa", label="6 clues")
    axs[1].plot(range(5), balanced, "o--", color="#8c929c", label="8 clues")
    axs[1].set(title="Q2 · Probe depth", xlabel="Residual state", ylabel="Balanced accuracy", xticks=range(5), ylim=(0.45, 1.0))
    axs[1].legend(fontsize=7)
    axs[2].bar(list(q3), list(q3.values()), color="#4268aa")
    axs[2].set(title="Q3 · Peer relation", ylabel="Attention mass", ylim=(0, 0.5))
    axs[2].tick_params(axis="x", labelsize=7)
    axs[3].bar(["192 grids", "144 grids"], [baseline_solve, q4], color=["#8c929c", "#4268aa"])
    axs[3].set(title="Q4 · Training grids", ylabel="Exact solves", ylim=(0, 1.05))
    axs[4].bar(["Candidate", "Random", "Non-peer"], [100 * value["flip"] for value in both.values()],
               color=["#2c8a78", "#8c929c", "#8c929c"])
    axs[4].set(title="Q5 · Two edits", ylabel="Predicted flips (%)")
    axs[4].tick_params(axis="x", labelrotation=15, labelsize=8)
    plt.show()
    def interval(value, edges):
        return "abcde"[sum(value >= edge for edge in edges)]
    for question, actual in {
        "Q1": interval(q1, (0.45, 0.75, 0.93, 0.98)),
        "Q2": "abcde"[int(q2.argmax())],
        "Q3": Ranking.from_values(q3, eps=0.05).key_text,
        "Q4": interval(q4, (0.60, 0.80, 0.90, 0.95)),
        "Q5": interval(q5, (0.03, 0.08, 0.20, 0.40)),
    }.items():
        score, _ = quiz.questions[question].grade(actual)
        assert score == quiz.questions[question].out_of, f"{question}: key changed to {actual}"

# %%

def lattice_units(n):
    index = np.arange(n * n)
    row, col = np.divmod(index, n)
    box = int(n ** 0.5)
    return [*(row == k for k in range(n)), *(col == k for k in range(n)),
            *((row // box == r) & (col // box == c) for r in range(box) for c in range(box))]

# %%

def lattice_deduction(board):
    """Iterate simultaneous naked-single deductions on a 4×4 or 9×9 grid."""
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
        if any(not bits for bits in allowed):
            raise ValueError("Deduction reached an empty candidate set.")
        return allowed

    while True:
        allowed = candidates()
        moves = [(cell, next(iter(bits))) for cell, bits in enumerate(allowed) if not grid.flat[cell] and len(bits) == 1]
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
    for name, board in (("4×4 test puzzle", puzzle), ("9×9 classic", classic), ("9×9 sparse", sparse)):
        result = lattice_deduction(board)
        print(f"{name}: {int((board == 0).sum())} → {int((result == 0).sum())} blanks")
    print("4×4 peer model matches fixed point:", np.array_equal(outputs["Peer attention"][0].reshape(4,4),
                                                                 lattice_deduction(puzzle)))

# %%
