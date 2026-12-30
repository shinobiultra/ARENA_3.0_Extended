"""Plumbing for 5.6: a tiny recall model, its training loop, the RWKV loader and plots. The methods of the lesson are in the notebook."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from torch import Tensor, nn

BLUE, ORANGE, GREEN, RED, GREY, PURPLE = "#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8c8c8c", "#8172b3"
MIXER_COLORS = {"softmax": BLUE, "linear": ORANGE, "retention": GREEN}
N_KEYS, N_VALUES = 256, 16
RWKV_REVISION = "46bdc280eb97b6141d5d51a935e0c4870ecaefcc"


@dataclass(frozen=True)
class RecallBatch:
    """Multi-query associative recall: what each position shows and what the model should answer."""

    keys: Tensor  # (batch, seq) key id at every position
    values: Tensor  # (batch, seq) value id at a write; N_VALUES (a "?" mark) at a query
    answers: Tensor  # (batch, seq) the value a query should return; -100 at a write


def causal_softmax_mixer(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Ordinary causal softmax attention, one head. Shapes (batch, seq, d)."""
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    mask = t.triu(t.ones(scores.shape[-2:], dtype=t.bool, device=q.device), diagonal=1)
    return scores.masked_fill(mask, float("-inf")).softmax(-1) @ v


def retention_mixer(q: Tensor, k: Tensor, v: Tensor, gamma: float = 0.99) -> Tensor:
    """Parallel retention with one decay, followed by a feature-wise norm (RetNet's group norm), one head."""
    seq = q.shape[-2]
    lag = t.arange(seq, device=q.device)[:, None] - t.arange(seq, device=q.device)[None, :]
    decay = t.where(lag >= 0, gamma ** lag.clamp(min=0).float(), t.zeros((), device=q.device))
    out = ((q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1]) * decay) @ v
    return F.layer_norm(out, out.shape[-1:])


class TinyRecallLM(nn.Module):
    """One residual block around a mixer, about 20k parameters: the same for every mixer.

    A position shows a (key, value) pair, so one layer is enough to bind a value to a key.
    """

    def __init__(self, mixer: Callable[[Tensor, Tensor, Tensor], Tensor], d_model: int = 64, seed: int = 0):
        super().__init__()
        t.manual_seed(seed)
        self.mixer, self.d_model = mixer, d_model
        self.key_emb, self.value_emb = nn.Embedding(N_KEYS, d_model), nn.Embedding(N_VALUES + 1, d_model)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.q, self.k, self.v, self.o = (nn.Linear(d_model, d_model, bias=False) for _ in range(4))
        self.head = nn.Linear(d_model, N_VALUES)

    def forward(self, keys: Tensor, values: Tensor) -> Tensor:
        x = self.key_emb(keys) + self.value_emb(values)
        z = self.norm1(x)
        x = x + self.o(self.mixer(self.q(z), self.k(z), self.v(z)))
        return self.head(self.norm2(x))


def train_recall_lm(
    model: TinyRecallLM, make_batch: Callable[..., RecallBatch], pair_counts=(4, 8, 16, 32, 64), steps: int = 1500,
    batch_size: int = 64, lr: float = 3e-3, seed: int = 0,
) -> list[float]:
    """Train with a random number of pairs at every step, so the model isn't tied to one sequence length."""
    rng = np.random.default_rng(seed)
    opt = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = t.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    losses = []
    for step in range(steps):
        batch = make_batch(batch_size, int(rng.choice(pair_counts)), seed=int(rng.integers(1 << 31)))
        logits = model(batch.keys, batch.values)
        loss = F.cross_entropy(logits.flatten(0, 1), batch.answers.flatten(), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
    return losses


def load_rwkv_state_dict() -> tuple[dict[str, Tensor], object]:
    """The released RWKV-4 169M weights (float32 state dict) and the Hugging Face model that holds them."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained("RWKV/rwkv-4-169m-pile", revision=RWKV_REVISION).eval()
    return model.state_dict(), model


def plot_recall_vs_pairs(results: dict[str, np.ndarray], pairs, controls: dict[str, np.ndarray], chance: float, train_max: int) -> None:
    """Recall against the number of stored pairs: mean over seeds with the seed range shaded, controls dashed."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, runs in results.items():
        runs = np.asarray(runs)
        ax.plot(pairs, runs.mean(0), marker="o", color=MIXER_COLORS[name], label=name)
        ax.fill_between(pairs, runs.min(0), runs.max(0), color=MIXER_COLORS[name], alpha=0.18)
    for name, runs in controls.items():
        ax.plot(pairs, np.asarray(runs).mean(0), linestyle="--", color=GREY, label=name)
    ax.axhline(chance, color=RED, linestyle=":", label=f"chance ({chance:.3f})")
    ax.axvline(train_max, color=GREY, linewidth=0.8)
    ax.set(xscale="log", xticks=list(pairs), xticklabels=[str(p) for p in pairs], ylim=(0, 1.02), xlabel="key-value pairs written before the queries",
           ylabel="recall at the queries", title="Where does a fixed-size memory run out?")
    ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_channel_horizons(horizons: dict[int, np.ndarray], title: str) -> None:
    """Histogram of the lag at which each RWKV channel's weight falls below 1%, one line per layer, log lag axis."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.logspace(0, 4, 40)
    cmap = plt.get_cmap("viridis")
    layers = sorted(horizons)
    for i, layer in enumerate(layers):
        ax.hist(np.clip(horizons[layer], 1, 10**4), bins=bins, histtype="step", color=cmap(i / max(len(layers) - 1, 1)), label=f"layer {layer}")
    ax.set(xscale="log", xlabel="lag at which a channel's weight is below 1% (tokens)", ylabel="channels", title=title)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(values: dict[str, float], title: str, ylabel: str, baselines: dict[str, tuple[float, int, int]] | None = None) -> None:
    """One bar per quiz run. baselines[name] = (level, first bar, last bar): a dotted line over the bars it belongs to."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(list(values), list(values.values()), color=BLUE)
    for (name, (level, first, last)), color in zip((baselines or {}).items(), (RED, "black")):
        ax.plot([first - 0.5, last + 0.5], [level, level], color=color, linestyle=":", linewidth=2, label=name)
    ax.set(title=title, ylabel=ylabel, ylim=(0, 1.25), yticks=[0, 0.25, 0.5, 0.75, 1])
    ax.tick_params(axis="x", labelsize=8)
    if baselines:
        ax.legend(frameon=False, fontsize=9, loc="upper right", ncols=len(baselines))
    plt.tight_layout()
    plt.show()


def load_rwkv_tokenizer():
    """The tokenizer that goes with the released RWKV-4 169M weights."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("RWKV/rwkv-4-169m-pile", revision=RWKV_REVISION)


# ---------------------------------------------------------------- Part 4: replace one fact, keep the rest


@dataclass(frozen=True)
class FactStream:
    """Facts written into one memory, one after the other. Half of them are written a second time, with another value."""

    keys: np.ndarray  # (writes, d) the unit key of every write, in order
    values: np.ndarray  # (writes, N_VALUES) the one-hot value of every write
    fact_keys: np.ndarray  # (facts, d) the key of every fact
    latest: np.ndarray  # (facts,) the value written last under that key: the right answer
    old: np.ndarray  # (facts,) the value written first; the same as `latest` if the fact was never updated
    updated: np.ndarray  # (facts,) True if the fact was written twice
    age: np.ndarray  # (facts,) how many writes came after the fact's last write


def fact_stream(n_facts: int, d: int = 64, seed: int = 0) -> FactStream:
    """Random unit keys, random values, and n_facts // 2 updates at random places (always after the first write of that key).

    The very last write is an extra fact that isn't in `fact_keys`: the delta rule reads its last write exactly by construction, so we don't ask for it.
    """
    rng = np.random.default_rng(seed)
    n_updates = n_facts // 2
    fact_keys = rng.normal(size=(n_facts, d))
    fact_keys /= np.linalg.norm(fact_keys, axis=1, keepdims=True)
    old = rng.integers(N_VALUES, size=n_facts)
    updated = np.arange(n_facts) < n_updates
    latest = np.where(updated, (old + rng.integers(1, N_VALUES, size=n_facts)) % N_VALUES, old)
    order = rng.permutation(np.concatenate([np.arange(n_facts), np.arange(n_updates)]))
    seen, written = set(), []
    for fact in order:
        written.append(latest[fact] if fact in seen else old[fact])
        seen.add(fact)
    last = {fact: position for position, fact in enumerate(order)}
    age = np.array([len(order) - last[fact] for fact in range(n_facts)])
    extra = rng.normal(size=d)
    keys = np.vstack([fact_keys[order], extra / np.linalg.norm(extra)])
    values = np.eye(N_VALUES)[written + [int(rng.integers(N_VALUES))]]
    return FactStream(keys, values, fact_keys, latest, old, updated, age)


@dataclass(frozen=True)
class OverwriteBatch:
    """Writes, then one query for every fact. The model sees `keys` and `values`; the rest is for scoring."""

    keys: Tensor  # (batch, writes + facts) key ids
    values: Tensor  # (batch, writes + facts) value ids; N_VALUES (a "?" mark) at a query
    n_facts: int  # the last n_facts positions are the queries
    answers: Tensor  # (batch, facts) the latest value of the fact each query asks for
    old: Tensor  # (batch, facts) its first value
    updated: Tensor  # (batch, facts) True if the fact was written twice


def overwrite_batch(batch: int, n_facts: int, seed: int = 0) -> OverwriteBatch:
    """n_facts distinct keys, half of them written twice, in random order; then every key is asked for once.

    As in `fact_stream`, the last write is an extra fact that nobody asks for.
    """
    gen = t.Generator().manual_seed(seed)
    n_updates = n_facts // 2
    n_writes = n_facts + n_updates
    keys, extra_key = t.rand(batch, N_KEYS, generator=gen).argsort(-1)[:, : n_facts + 1].split([n_facts, 1], 1)
    order = t.rand(batch, n_writes, generator=gen).argsort(-1)
    fact = t.cat([t.arange(n_facts), t.arange(n_updates)]).expand(batch, n_writes).gather(1, order)
    is_update = (fact[:, :, None] == fact[:, None, :]).tril(-1).any(-1)
    old = t.randint(N_VALUES, (batch, n_facts), generator=gen)
    new = (old + t.randint(1, N_VALUES, (batch, n_facts), generator=gen)) % N_VALUES
    values = t.where(is_update, new.gather(1, fact), old.gather(1, fact))
    latest = t.where(t.arange(n_facts) < n_updates, new, old)
    ask = t.rand(batch, n_facts, generator=gen).argsort(-1)
    extra_value = t.randint(N_VALUES, (batch, 1), generator=gen)
    return OverwriteBatch(
        keys=t.cat([keys.gather(1, fact), extra_key, keys.gather(1, ask)], 1),
        values=t.cat([values, extra_value, t.full((batch, n_facts), N_VALUES)], 1),
        n_facts=n_facts, answers=latest.gather(1, ask), old=old.gather(1, ask), updated=ask < n_updates,
    )


def shuffle_writes(batch: OverwriteBatch, seed: int = 0) -> OverwriteBatch:
    """The same facts, questions and answers, with the writes in a random order: nothing says any more which value is the latest.

    The extra fact at the end, which nobody asks for, stays where it is.
    """
    n_writes = batch.keys.shape[1] - batch.n_facts - 1
    order = t.rand(len(batch.keys), n_writes, generator=t.Generator().manual_seed(seed)).argsort(-1)
    keys, values = batch.keys.clone(), batch.values.clone()
    keys[:, :n_writes], values[:, :n_writes] = keys[:, :n_writes].gather(1, order), values[:, :n_writes].gather(1, order)
    return replace(batch, keys=keys, values=values)


@dataclass(frozen=True)
class OldValueSwap:
    """The same writes as a batch, except that in every sequence ONE replaced fact had another old value."""

    batch: OverwriteBatch  # the changed sequences
    other_old: Tensor  # (batch,) the other old value; it appears nowhere in the original sequence
    update: Tensor  # (batch,) the position of that fact's second write, the update
    query: Tensor  # (batch,) which of the questions asks for that fact
    changed: Tensor  # (batch,) the position of the write that was changed
    neither: Tensor  # (batch, N_VALUES) True for the values that appear in neither of the two sequences


def swap_old_value(batch: OverwriteBatch, seed: int = 0, change_untouched: bool = False) -> OldValueSwap:
    """Pick one replaced fact per sequence and change only the value of its FIRST write, to a value the sequence doesn't contain.

    change_untouched=True is a control: the same new value goes into another fact, one that is never replaced. We take the one that was written
    before `update` and lies closest to the replaced fact's first write, so that both changes are equally old on average.
    `update` and `query` still belong to the replaced fact. If no such fact was written before `update`, `changed` lies after it: leave these sequences out.
    """
    gen = t.Generator().manual_seed(seed)
    rows, n_writes = t.arange(len(batch.keys)), batch.keys.shape[1] - batch.n_facts
    query = (t.rand(batch.updated.shape, generator=gen) * batch.updated).argmax(-1)
    same_key = batch.keys[:, :n_writes] == batch.keys[rows, n_writes + query][:, None]
    places = same_key * t.arange(1, n_writes + 1)
    update, first = places.argmax(-1), same_key.float().argmax(-1)
    used = F.one_hot(batch.values[:, :n_writes], N_VALUES).any(1)
    other_old = (t.rand(used.shape, generator=gen) * ~used).argmax(-1)
    values, old, changed = batch.values.clone(), batch.old.clone(), query
    if change_untouched:
        written_at = (batch.keys[:, None, :n_writes] == batch.keys[:, n_writes:, None]).float().argmax(-1)  # (batch, facts)
        distance = (written_at - first[:, None]).abs() + n_writes * (written_at > update[:, None])
        changed = distance.masked_fill(batch.updated, 10 * n_writes).argmin(-1)
        first = written_at[rows, changed]
    values[rows, first] = other_old
    old[rows, changed] = other_old
    neither = ~used & (t.arange(N_VALUES) != other_old[:, None])
    return OldValueSwap(replace(batch, values=values, old=old), other_old, update, query, first, neither)


def writes_between(batch: OverwriteBatch) -> Tensor:
    """For every question: how many writes lie between the two writes of its fact, (batch, facts). It is -1 for a fact that was written once."""
    n_writes = batch.keys.shape[1] - batch.n_facts
    same = batch.keys[:, None, :n_writes] == batch.keys[:, n_writes:, None]
    return (same * t.arange(1, n_writes + 1)).argmax(-1) - same.float().argmax(-1) - 1


def strength_only_write(batch: OverwriteBatch, swap: OldValueSwap, seed: int = 0) -> tuple[Tensor, Tensor, Callable[[Tensor], Tensor]]:
    """A write at red -> C, built by hand, whose direction never depends on the old value. Only its strength does.

    Every sequence has a vector h of random signs, with 0 at C. The write is strength * (3 C + h), and the strength is 0.05 if h has a plus at the
    old value, and 0.95 if it has a minus. Returns the write for the old value A, the one for the twin's old value F (both (batch, N_VALUES)),
    and the readout: a function from the write to the logits at red.
    """
    rows = t.arange(len(batch.keys))
    old, new = (F.one_hot(x[rows, swap.query], N_VALUES).float() for x in (batch.old, batch.answers))
    signs = (t.rand(new.shape, generator=t.Generator().manual_seed(seed)) < 0.5).float() * 2 - 1
    h = signs * (1 - new)

    def write(value: Tensor) -> Tensor:
        return (0.5 - 0.45 * (h * value).sum(-1, keepdim=True)) * (3 * new + h)

    def logits(vectors: Tensor) -> Tensor:
        return 4 * F.layer_norm(old + new - 0.5 * h + vectors, (N_VALUES,))

    return write(old), write(F.one_hot(swap.other_old, N_VALUES).float()), logits


class OverwriteLM(nn.Module):
    """TinyRecallLM with three additions, the same for every memory: positions, a learned write strength and learned keep gates.

    `mixer(q, k, v, write, keep)` gets unit queries and keys (batch, seq, d), values (batch, seq, d), a write strength (batch, seq, 1) and
    n_gates keep gates (batch, seq, n_gates), all between 0 and 1. It returns what each position reads; a mixer that has no use for the gates
    ignores them. With n_layers=2 the second memory sees what the first one read.
    """

    MAX_WRITES = 97

    def __init__(self, mixer: Callable[..., Tensor], d_model: int = 32, seed: int = 0, n_layers: int = 1, n_gates: int = 1):
        super().__init__()
        t.manual_seed(seed)
        self.mixer = mixer
        self.key_emb, self.value_emb = nn.Embedding(N_KEYS, d_model), nn.Embedding(N_VALUES + 1, d_model)
        self.pos_emb = nn.Embedding(self.MAX_WRITES + 1, d_model)  # the last one marks "this is a query"
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            layer = nn.ModuleDict({name: nn.Linear(d_model, d_model, bias=False) for name in ("q", "k", "v", "o")})
            layer["write"], layer["keep"], layer["norm"] = nn.Linear(d_model, 1), nn.Linear(d_model, n_gates), nn.LayerNorm(d_model)
            nn.init.constant_(layer["keep"].bias, 4.0)  # start by keeping 98% per step
            self.layers.append(layer)
        self.final_norm, self.head = nn.LayerNorm(d_model), nn.Linear(d_model, N_VALUES)

    def _run(self, batch: OverwriteBatch, written: Tensor | None, hide_first_read: bool, record: list | None = None) -> tuple[Tensor, Tensor]:
        n_writes = batch.keys.shape[1] - batch.n_facts
        pos = t.cat([t.arange(n_writes), t.full((batch.n_facts,), self.MAX_WRITES)])
        x = self.key_emb(batch.keys) + self.value_emb(batch.values) + self.pos_emb(pos)
        for i, layer in enumerate(self.layers):
            z = layer["norm"](x)
            q, k = F.normalize(layer["q"](z), dim=-1), F.normalize(layer["k"](z), dim=-1)
            v, write = layer["v"](z), t.sigmoid(layer["write"](z))
            last = (write * v)[:, :n_writes]
            if written is not None and i == len(self.layers) - 1:
                v, write = t.cat([written, (write * v)[:, n_writes:]], 1), t.ones_like(write)
            memory_read = self.mixer(q, k, v, write, t.sigmoid(layer["keep"](z)))
            read = layer["o"](F.layer_norm(memory_read, z.shape[-1:]))
            if record is not None:
                record.append((q, k, write * v, memory_read))
            if hide_first_read and i == 0:
                read = t.cat([t.zeros_like(read[:, :n_writes]), read[:, n_writes:]], 1)
            x = x + read
        if record is not None:
            record.append(x)
        return self.head(self.final_norm(x[:, n_writes:])), last

    def forward(self, batch: OverwriteBatch, written: Tensor | None = None, hide_first_read: bool = False) -> Tensor:
        """Logits at the questions, (batch, facts, N_VALUES).

        written: vectors (batch, writes, d) to put in the place of what the last layer writes (for sum memories only).
        hide_first_read: during the writes, the second layer doesn't get to see what the first one read. The questions are left alone.
        """
        return self._run(batch, written, hide_first_read)[0]

    def written(self, batch: OverwriteBatch) -> Tensor:
        """What the last layer adds to its memory at every write: write strength times value, (batch, writes, d)."""
        return self._run(batch, None, False)[1]

    @t.no_grad()
    def pushes(self, batch: OverwriteBatch, swap: OldValueSwap, hide_first_read: bool = False) -> np.ndarray:
        """Direct logit attribution at the question for the swapped fact, for sum memories: what its two writes add to two logits.

        Returns (layers, 2, 2): layer, write (first write, update), logit (old value, new value), averaged over the sequences.
        Every layer norm keeps the scale it has in this run. Each logit is taken relative to the mean of the values that aren't in the sequence.
        """
        record: list = []
        self._run(batch, None, hide_first_read, record)
        rows, n_writes = t.arange(len(batch.keys)), batch.keys.shape[1] - batch.n_facts
        ask = n_writes + swap.query
        first = (batch.keys[:, :n_writes] == batch.keys[rows, ask][:, None]).float().argmax(-1)
        absent = (~F.one_hot(batch.values[:, :n_writes], N_VALUES).bool().any(1)).float()

        def centred(x: Tensor) -> Tensor:
            return x - x.mean(-1, keepdim=True)

        def scale(x: Tensor) -> Tensor:
            return (centred(x).pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()

        out = np.zeros((len(self.layers), 2, 2))
        for i, (layer, (q, k, written, memory_read)) in enumerate(zip(self.layers, record)):
            for j, position in enumerate((first, swap.update)):
                piece = (q[rows, ask] * k[rows, position]).sum(-1, keepdim=True) * written[rows, position]
                piece = layer["o"](centred(piece) / scale(memory_read[rows, ask]))
                logits = (centred(piece) / scale(record[-1][rows, ask]) * self.final_norm.weight) @ self.head.weight.T
                logits = logits - (logits * absent).sum(-1, keepdim=True) / absent.sum(-1, keepdim=True)
                for m, value in enumerate((batch.old, batch.answers)):
                    out[i, j, m] = logits[rows, value[rows, swap.query]].mean()
        return out


def sum_mixer(q: Tensor, k: Tensor, v: Tensor, write: Tensor, keep: Tensor) -> Tensor:
    """A plain sum with a learned write strength: what is stored never fades, and no write looks at it."""
    return (q @ k.transpose(-1, -2)).tril() @ (write * v)


def gated_mixer(q: Tensor, k: Tensor, v: Tensor, write: Tensor, keep: Tensor) -> Tensor:
    """The sum with one keep gate: before every write the whole memory is multiplied by a number the token chooses."""
    log_keep = keep.clamp(min=1e-9).log().cumsum(1)
    kept = (log_keep - log_keep.transpose(-1, -2)).clamp(max=0).exp()  # product of the gates between a write and the read
    return ((q @ k.transpose(-1, -2)).tril() * kept) @ (write * v)


def channel_gated_mixer(q: Tensor, k: Tensor, v: Tensor, write: Tensor, keep: Tensor, chunk: int = 16) -> Tensor:
    """The sum with one keep gate for each of the d key channels, so a token can clear some rows of the memory and leave the others.

    Computed chunkwise, as retention in Part 2: parallel within a chunk, and the memory is carried from chunk to chunk.
    """
    written, log_keep = write * v, keep.clamp(min=1e-9).log()
    memory, reads = q.new_zeros(q.shape[0], q.shape[2], v.shape[2]), []
    for start in range(0, q.shape[1], chunk):
        part = slice(start, start + chunk)
        gates = log_keep[:, part].cumsum(1)  # log of what is kept from the start of the chunk up to each position, per channel
        kept = (gates[:, :, None] - gates[:, None]).clamp(max=0).exp()
        weights = t.einsum("btc,btsc,bsc->bts", q[:, part], kept, k[:, part]).tril()
        reads.append(weights @ written[:, part] + (q[:, part] * gates.exp()) @ memory)
        memory = memory * gates[:, -1, :, None].exp() + (k[:, part] * (gates[:, -1:] - gates).exp()).transpose(-1, -2) @ written[:, part]
    return t.cat(reads, 1)


def train_overwrite_lm(model: OverwriteLM, fact_counts=(4, 8, 16, 32, 64), steps: int = 1500, batch_size: int = 64, lr: float = 1e-2, seed: int = 0) -> OverwriteLM:
    """Train on a random number of facts at every step. Returns the model in eval mode."""
    rng = np.random.default_rng(seed)
    opt = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = t.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        batch = overwrite_batch(batch_size, int(rng.choice(fact_counts)), seed=int(rng.integers(1 << 31)))
        loss = F.cross_entropy(model(batch).flatten(0, 1), batch.answers.flatten())
        opt.zero_grad()
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model.eval()


REPLACE_STYLE = {
    "sum": (ORANGE, "-"), "decay (tuned)": (GREEN, "-"), "sum + 1 gate": (GREY, "-"), "sum + 32 gates": (GREEN, "-"), "delta rule": (RED, "-"), "two layers of sum": (PURPLE, "-"),
}


def plot_replace_and_keep(results: dict[str, np.ndarray], n_facts, title: str, xlabel: str, by_hand: dict[str, np.ndarray] | None = None) -> None:
    """Two panels on one scale: the facts that were replaced, and the facts nobody touched. results[name] has shape (runs, sizes, 2).

    One thin line per run, the median run thick, so a single bad run doesn't move the thick line.
    by_hand[name] has shape (sizes, 2): memories without any training, as dashed black lines.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
    for ax, column, panel in zip(axes, (0, 1), ("Facts that were replaced: is the new value read?", "Facts nobody touched: are they still there?")):
        for name, runs in results.items():
            color, line = REPLACE_STYLE[name]
            runs = np.asarray(runs)[:, :, column]
            ax.plot(n_facts, runs.T, line, color=color, linewidth=0.8, alpha=0.45)
            ax.plot(n_facts, np.median(runs, 0), line, marker="o", color=color, linewidth=2, label=name)
        for (name, scores), line in zip((by_hand or {}).items(), ("--", "-.")):
            ax.plot(n_facts, np.asarray(scores)[:, column], line, color="black", linewidth=1.3, label=name)
        if column == 0:  # an untouched fact has only one value, so there is no order to know
            ax.axhline(0.5, color=GREY, linestyle="--", linewidth=1)
            ax.annotate("a toss-up between old and new", (n_facts[0], 0.5), xytext=(0, -13), textcoords="offset points", fontsize=8, color="#555555")
        ax.axhline(1 / N_VALUES, color=GREY, linestyle=":", linewidth=1, label="guessing")
        ax.set(xscale="log", xticks=list(n_facts), xticklabels=[str(n) for n in n_facts], ylim=(0, 1.03), xlabel=xlabel, title=panel)
        ax.minorticks_off()
    axes[0].set_ylabel("share of right answers")
    fig.suptitle(title, fontsize=12)
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(0.835, 0.5))
    plt.tight_layout(rect=(0, 0, 0.84, 1))
    plt.show()


def _draw_map(ax, m: np.ndarray, limit: float, title: str):
    letters = [chr(ord("a") + i) for i in range(N_VALUES)]
    ax.set(xticks=range(0, N_VALUES, 3), xticklabels=letters[::3], yticks=range(0, N_VALUES, 3), yticklabels=letters[::3], title=title)
    return ax.imshow(m, cmap="RdBu", vmin=-limit, vmax=limit)


def plot_old_value_maps(maps: list[np.ndarray]) -> None:
    """One 16 x 16 map per trained model. Row: red's old value in the twin. Column: the value whose logit changes when we ask for red."""
    fig, axes = plt.subplots(1, len(maps), figsize=(13.5, 3.5), sharey=True, layout="constrained")
    limit = max(float(np.abs(m).max()) for m in maps)
    for seed, (ax, m) in enumerate(zip(axes, maps)):
        image = _draw_map(ax, m, limit, f"seed {seed}")
    axes[0].set_ylabel("red's old value in the twin")
    fig.supxlabel("value whose logit changes when we ask for red", fontsize=10)
    fig.colorbar(image, ax=axes, label="change in the logit", shrink=0.85)
    fig.suptitle("The value that falls is red's old value in the twin (five trained models)", fontsize=12)
    plt.show()


def plot_split_maps(rows: dict[str, list[np.ndarray]], columns: list[str]) -> None:
    """The same maps for several kinds of transplants. rows[name] holds one map for each column."""
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(9.5, 3.1 * len(rows)), sharex=True, sharey=True, layout="constrained")
    limit = max(float(np.abs(m).max()) for maps in rows.values() for m in maps)
    for i, (name, maps) in enumerate(rows.items()):
        for ax, m, column in zip(axes[i], maps, columns):
            image = _draw_map(ax, m, limit, column if i == 0 else "")
        axes[i, 0].set_ylabel(f"{name}\n\nred's old value in the twin", fontsize=9)
    fig.supxlabel("value whose logit changes when we ask for red", fontsize=10)
    fig.colorbar(image, ax=axes, label="change in the logit", shrink=0.7)
    fig.suptitle("What each part of the twin's vector does", fontsize=12)
    plt.show()


def plot_transplant(at_red: np.ndarray, at_untouched: np.ndarray, names: list[str], lead: np.ndarray, lead_one_layer: float) -> None:
    """Left: how the transplant changes the logits of some values, one dot per model. Right: C's lead over A, with the own and with the twin's write.

    at_red and at_untouched have shape (models, values), lead has shape (models, 2).
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.4), width_ratios=[1.7, 1])
    offsets = np.linspace(-0.16, 0.16, len(at_red))
    for scores, color, marker, label in ((at_red, PURPLE, "o", "asked for red"), (at_untouched, ORANGE, "D", "asked for facts nobody touched")):
        for i, (offset, row) in enumerate(zip(offsets, np.asarray(scores))):
            filled = {"color": color} if marker == "o" else {"facecolors": "none", "edgecolors": color}
            left.scatter(np.arange(len(names)) + offset, row, marker=marker, s=60 if marker == "o" else 34, label=label if i == 0 else None, zorder=2, **filled)
    left.axhline(0, color="black", linewidth=1, linestyle="--", zorder=0)
    left.set(xticks=range(len(names)), xticklabels=names, xlim=(-0.5, len(names) - 0.5), ylabel="change in the logit", title="What the twin's write changes")
    left.legend(frameon=False, fontsize=9)
    for before, after in np.asarray(lead):
        right.plot([0, 1], [before, after], "-o", color=PURPLE, linewidth=1.3, markersize=7)
    right.axhline(lead_one_layer, color=ORANGE, linestyle=":", linewidth=2, label="one layer of sum")
    right.axhline(0, color="black", linewidth=1, linestyle="--")
    right.set(xlim=(-0.35, 1.35), xticks=[0, 1], xticklabels=["with its own write", "with the twin's write"], ylabel="logit of C minus logit of A, asked for red", title="How far C is ahead of A")
    right.legend(frameon=False, fontsize=9)
    fig.suptitle("With the twin's write, A comes back and C loses a good part of its lead (five trained models)", fontsize=12)
    plt.tight_layout()
    plt.show()
