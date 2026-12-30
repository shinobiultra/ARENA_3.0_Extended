# %%


import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython.display import display
from torch import Tensor
from tqdm.auto import tqdm

chapter = "chapter5_modern_architectures"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))
import part6_linear_attention_retnet_rwkv.tests as tests
import part6_linear_attention_retnet_rwkv.utils as utils

MAIN = __name__ == "__main__"
t.set_num_threads(min(8, t.get_num_threads()))
# The toys are float64 NumPy on the CPU, so small analytic comparisons are exact; the PyTorch models are tiny and run on the CPU too.

# %%

def positive_features(x):
    """ELU(x) + 1: x + 1 where x >= 0, and exp(x) below. Never negative, and exp never sees a large number."""
    x = np.asarray(x, dtype=float)
    return np.where(x >= 0, x, 0) + np.exp(np.minimum(x, 0))

# %%

if MAIN:
    real_key = [-2.0, -0.5, 0.0, 3.0]
    print("a key with negative entries:", real_key)
    print("after the feature map:      ", positive_features(real_key).round(3).tolist())

# %%

def kernel_attention_parallel(q, k, v):
    """What every position reads, from the (time, time) matrix of weights. q and k have no negative entries."""
    q, k, v = np.asarray(q, dtype=float), np.asarray(k, dtype=float), np.asarray(v, dtype=float)
    if np.any(q < 0) or np.any(k < 0):
        raise ValueError("Kernel attention needs features without negative entries")
    weights = np.tril(q @ k.T)
    total = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)
    return weights @ v


if MAIN:
    tests.test_kernel_attention_parallel(kernel_attention_parallel)

# %%

if MAIN:
    red, blue = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    keys, values = np.array([red, blue, red]), np.eye(3)  # red → A, blue → B, red → C
    ask_red = np.array([red, red, red])
    reads = kernel_attention_parallel(ask_red, keys, values)
    display(pd.DataFrame(reads, index=["after red → A", "after blue → B", "after red → C"], columns=["A", "B", "C"]))
    
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(reads[:, 0], marker="o", label="A, the old value")
    ax.plot(reads[:, 2], marker="o", label="C, the new value")
    ax.plot(kernel_attention_parallel(ask_red, keys, np.zeros_like(values))[:, 0], "--", color="grey", label="control: all values zero")
    ax.set(xticks=range(3), xticklabels=["red → A", "blue → B", "red → C"], xlabel="last write", ylabel="weight in the answer for red", title="What the sum says for red")
    ax.legend()
    fig.tight_layout()
    plt.show()

# %%

def kernel_attention_recurrent(q, k, v):
    """The same reads, from a memory that is updated one token at a time. Returns (outputs, S, z)."""
    q, k, v = np.asarray(q, dtype=float), np.asarray(k, dtype=float), np.asarray(v, dtype=float)
    S, z = np.zeros((k.shape[1], v.shape[1])), np.zeros(k.shape[1])
    outputs = np.zeros((len(q), v.shape[1]))
    for i in range(len(q)):
        S += np.outer(k[i], v[i])
        z += k[i]
        total = q[i] @ z
        if total > 0:
            outputs[i] = q[i] @ S / total
    return outputs, S, z


if MAIN:
    tests.test_kernel_attention_recurrent(kernel_attention_recurrent)

# %%

if MAIN:
    _, S, z = kernel_attention_recurrent(ask_red, keys, values)
    _, S_other_order, _ = kernel_attention_recurrent(ask_red, keys[::-1], values[::-1])
    for name, matrix in {"red → A first, red → C last": S, "red → C first, red → A last": S_other_order}.items():
        print(name)
        print(pd.DataFrame(matrix, index=["red", "blue"], columns=["A", "B", "C"]), "\n")
    print("z, how much was written into each row:", z.tolist())

# %%

def retention_parallel(q, k, v, gamma):
    """What every position reads, from the whole (time, time) matrix of weights."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must lie between 0 and 1")
    lag = np.arange(len(q))[:, None] - np.arange(len(q))[None, :]
    decay = np.where(lag >= 0, gamma ** np.maximum(lag, 0), 0.0)
    return ((q @ k.T) * decay) @ v


def decay_horizon(gammas, remaining=0.01):
    """After how many tokens is at most `remaining` of a write left? The smallest n with gamma^n <= remaining."""
    g = np.asarray(gammas, dtype=float)
    if np.any((g < 0) | (g > 1)) or not 0 < remaining < 1:
        raise ValueError("Invalid decay or threshold")
    horizon = np.where(g == 0, 1.0, np.inf)  # gamma 0 forgets at once, gamma 1 never
    fades = (g > 0) & (g < 1)
    horizon[fades] = np.ceil(np.log(remaining) / np.log(g[fades]))
    return horizon

# %%

if MAIN:
    for gamma in (0.3, 0.7, 0.95):
        print(f"γ = {gamma:<4}: 1% of a write is left after {decay_horizon(gamma):.0f} tokens")

# %%

def retention_recurrent(q, k, v, gamma, initial=None):
    """Retention, one token at a time. Returns (outputs, S)."""
    S = np.zeros((k.shape[1], v.shape[1])) if initial is None else np.array(initial, dtype=float)
    outputs = np.zeros((len(q), v.shape[1]))
    for i in range(len(q)):
        S = gamma * S + np.outer(k[i], v[i])
        outputs[i] = q[i] @ S
    return outputs, S


if MAIN:
    tests.test_retention_recurrent(retention_recurrent)

# %%

def retention_chunkwise(q, k, v, gamma, chunk_size):
    """Retention with a matrix inside each chunk and a memory between chunks. Returns (outputs, S)."""
    S = np.zeros((k.shape[1], v.shape[1]))
    outputs = []
    for start in range(0, len(q), chunk_size):
        qc, kc, vc = (x[start : start + chunk_size] for x in (q, k, v))
        B = len(qc)
        from_before = (qc @ S) * gamma ** np.arange(1, B + 1)[:, None]
        outputs.append(retention_parallel(qc, kc, vc, gamma) + from_before)
        S = gamma**B * S + kc.T @ (vc * gamma ** np.arange(B - 1, -1, -1)[:, None])
    return np.concatenate(outputs), S


if MAIN:
    tests.test_retention_chunkwise(retention_chunkwise)

# %%

if MAIN:
    q=np.array([[1.,0.],[0.,1.],[1.,0.],[1.,1.],[0.,1.]])
    k=q.copy();v=np.arange(10.).reshape(5,2)/10
    parallel=retention_parallel(q,k,v,.7)
    recurrent,state=retention_recurrent(q,k,v,.7)
    chunked,last=retention_chunkwise(q,k,v,.7,2)
    display(pd.DataFrame({"parallel":parallel[:,0],"recurrent":recurrent[:,0],"chunked":chunked[:,0],"reset-at-every-token control":retention_parallel(q,k,v,0)[:,0]}))
    fig,ax=plt.subplots(figsize=(7,3))
    for gamma in [.3,.7,.95]:ax.plot(gamma**np.arange(16),label=f"decay {gamma}")
    ax.plot(np.r_[1.,np.zeros(15)],label="no-memory control",linestyle="--")
    ax.set(xlabel="lag",ylabel="write coefficient",title="Multiple retention heads remember different lags");ax.legend();fig.tight_layout();plt.show()
    print("parallel/recurrent max error",np.max(np.abs(parallel-recurrent)))
    print("parallel/chunked max error",np.max(np.abs(parallel-chunked)))

# %%

def causal_softmax_attention(q, k, v, temperature=1.0):
    """Ordinary causal softmax attention. It keeps every key and value."""
    out = []
    for i, query in enumerate(q):
        scores = k[: i + 1] @ query / temperature
        weights = np.exp(scores - scores.max())
        out.append(weights @ v[: i + 1] / weights.sum())
    return np.asarray(out)

# %%

def last_write_episodes(n_values=4):
    """All pairs of an old and a different new red value, with a blue write in between."""
    episodes = []
    for old in range(n_values):
        for new in range(n_values):
            if old != new:
                episodes.append(dict(
                    keys=np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),  # red, blue, red
                    values=np.eye(n_values)[[old, (old + 1) % n_values, new]],
                    query=np.array([1.0, 0.0]),
                    answer=new,
                ))
    return episodes

# %%

if MAIN:
    episodes = last_write_episodes()
    names = ["kernel average", "retention γ=.5", "softmax content"]
    all_scores, rows = {name: [] for name in names}, []
    for e in episodes:
        qs, k, v = np.repeat(e["query"][None, :], 3, axis=0), e["keys"], e["values"]
        scores = [kernel_attention_parallel(qs, k, v)[-1], retention_parallel(qs, k, v, 0.5)[-1], causal_softmax_attention(qs, k, v, 0.1)[-1]]
        rows.append({"old": "ABCD"[v[0].argmax()], "new/target": "ABCD"[e["answer"]], **{name: "ABCD"[score.argmax()] for name, score in zip(names, scores)}})
        for name, score in zip(names, scores):
            all_scores[name].append(score)
    answers = np.array([e["answer"] for e in episodes])
    accuracies = [float((np.array(all_scores[name]).argmax(-1) == answers).mean()) for name in names]
    display(pd.DataFrame(rows))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(names, accuracies)
    axes[0].set(ylim=(0, 1.05), ylabel="correct / 12 episodes", title="Is the latest red value read?")
    matrix = np.array([all_scores[name][0] for name in names])
    im = axes[1].imshow(matrix, aspect="auto", cmap="viridis")
    axes[1].set(xticks=range(4), xticklabels=list("ABCD"), yticks=range(3), yticklabels=names, xlabel="answer value", title="Episode 0 (red → A, blue → B, red → B): coefficients")
    fig.colorbar(im, ax=axes[1], label="readout coefficient")
    fig.tight_layout()
    plt.show()
    print(dict(zip(names, accuracies)))

# %%

if MAIN:
    play_gamma=1.0
    e=last_write_episodes()[0]
    play_query=np.array([1.,0.])  # red; change only one condition at a time
    q=np.repeat(play_query[None,:],3,axis=0)
    display(pd.DataFrame({
        "retention":retention_parallel(q,e["keys"],e["values"],play_gamma)[-1],
        "kernel baseline":kernel_attention_parallel(q,e["keys"],e["values"])[-1],
        "zero-write control":retention_parallel(q,e["keys"],np.zeros_like(e["values"]),play_gamma)[-1],
    },index=list("ABCD")))

# %%

def mqar_batch(batch: int, n_pairs: int, seed: int = 0) -> utils.RecallBatch:
    """Multi-query associative recall: n_pairs writes (key, value), then one question for every key, in a random order.

    keys, values and answers have shape (batch, 2 * n_pairs). A question shows its key and the value N_VALUES, the "?" mark.
    The answers are -100 at the writes, which have none.
    """
    gen = t.Generator().manual_seed(seed)
    keys = t.rand(batch, utils.N_KEYS, generator=gen).argsort(-1)[:, :n_pairs]  # distinct keys
    values = t.randint(0, utils.N_VALUES, (batch, n_pairs), generator=gen)
    order = t.rand(batch, n_pairs, generator=gen).argsort(-1)
    asked, answers = keys.gather(1, order), values.gather(1, order)
    return utils.RecallBatch(
        keys=t.cat([keys, asked], dim=1),
        values=t.cat([values, t.full_like(asked, utils.N_VALUES)], dim=1),
        answers=t.cat([t.full_like(keys, -100), answers], dim=1),
    )

# %%

if MAIN:
    example = mqar_batch(batch=1, n_pairs=4)
    print("one sequence with 4 pairs")
    for name in ("keys", "values", "answers"):
        print(f"  {name:<8}", " ".join(f"{x:>5}" for x in getattr(example, name)[0].tolist()))

# %%

def linear_attention_torch(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    """Causal normalized linear attention with the elu+1 feature map, and the final d x d memory."""
    phi_q, phi_k = F.elu(q) + 1, F.elu(k) + 1
    weights = (phi_q @ phi_k.transpose(-1, -2)).tril()
    out = (weights @ v) / weights.sum(-1, keepdim=True)
    state = phi_k.transpose(-1, -2) @ v
    return out, state


if MAIN:
    tests.test_linear_attention_torch(linear_attention_torch)

# %%

def recall_vs_pairs(models: dict[str, list], pairs, shuffle_values: bool = False) -> dict[str, np.ndarray]:
    """Recall at the queries, for every model and every number of pairs, on the same fresh batches."""
    results = {name: np.zeros((len(runs), len(pairs))) for name, runs in models.items()}
    for j, n_pairs in enumerate(pairs):
        batch = mqar_batch(256, n_pairs, seed=10_000 + n_pairs)
        values = batch.values
        if shuffle_values:
            values = values.clone()
            perm = t.rand(256, n_pairs, generator=t.Generator().manual_seed(1)).argsort(-1)
            values[:, :n_pairs] = values[:, :n_pairs].gather(1, perm)
        is_query = batch.answers != -100
        for name, runs in models.items():
            for i, model in enumerate(runs):
                with t.no_grad():
                    predictions = model(batch.keys, values).argmax(-1)
                results[name][i, j] = float((predictions[is_query] == batch.answers[is_query]).float().mean())
    return results


if MAIN:
    tests.test_recall_vs_pairs(recall_vs_pairs, mqar_batch)

# %%

if MAIN:
    MIXERS = {
        "softmax": utils.causal_softmax_mixer,
        "linear": lambda q, k, v: linear_attention_torch(q, k, v)[0],
        "retention": utils.retention_mixer,
    }
    D_MODEL, SEEDS, PAIRS = 32, (0, 1, 2), (4, 8, 16, 32, 64, 128)
    recall_models = {}
    for name, mixer in MIXERS.items():
        recall_models[name] = []
        for seed in tqdm(SEEDS, desc=name, leave=False):
            model = utils.TinyRecallLM(mixer, D_MODEL, seed)
            utils.train_recall_lm(model, mqar_batch, seed=seed)
            recall_models[name].append(model.eval())
    recall = recall_vs_pairs(recall_models, PAIRS)
    shuffled = recall_vs_pairs(recall_models, PAIRS, shuffle_values=True)
    parameter_counts = {name: sum(p.numel() for p in runs[0].parameters()) for name, runs in recall_models.items()}
    print("parameters:", parameter_counts)
    print(f"{'pairs':<22}" + "".join(f"{p:>8}" for p in PAIRS))
    for name, runs in recall.items():
        print(f"{name:<22}" + "".join(f"{x:>8.3f}" for x in runs.mean(0)))
    print(f"{'shuffled values':<22}" + "".join(f"{x:>8.3f}" for x in np.concatenate(list(shuffled.values())).mean(0)))
    print("seed range at 64 pairs:", {name: (round(float(r[:, 4].min()), 3), round(float(r[:, 4].max()), 3)) for name, r in recall.items()})
    utils.plot_recall_vs_pairs(recall, PAIRS, {"shuffled values (all models)": np.concatenate(list(shuffled.values()))}, 1 / utils.N_VALUES, 64)

# %%

if MAIN:
    TRY_D, TRY_PAIRS = 16, 64
    try_models = {"linear": [utils.TinyRecallLM(MIXERS["linear"], TRY_D, seed) for seed in SEEDS]}
    for seed, model in zip(SEEDS, try_models["linear"]):
        utils.train_recall_lm(model, mqar_batch, seed=seed)
        model.eval()
    try_recall = recall_vs_pairs(try_models, (TRY_PAIRS,))["linear"][:, 0]
    print(f"linear, d = {TRY_D}, {TRY_PAIRS} pairs: recall {np.round(try_recall, 3).tolist()} (mean {try_recall.mean():.3f}); at d = 32 it was {recall['linear'][:, PAIRS.index(TRY_PAIRS)].mean():.3f}")

# %%

def delta_memory(keys, values, step=1.0):
    """Write every (key, value) pair with the delta rule and return the memory, shape (key, value)."""
    S = np.zeros((keys.shape[1], values.shape[1]))
    for k, v in zip(keys, values):
        S = S + step * np.outer(k, v - k @ S)
    return S


if MAIN:
    tests.test_delta_memory(delta_memory)

# %%

if MAIN:
    def sum_memory(keys, values):
        return keys.T @ values
    
    
    def decay_memory(gamma):
        """Retention's final state for one decay, as a function of the writes."""
        return lambda keys, values: retention_recurrent(keys, keys, values, gamma)[1]
    
    
    overlap = 0.6  # red . blue
    red, blue = np.array([1.0, 0.0]), np.array([overlap, np.sqrt(1 - overlap**2)])
    keys, values = np.array([red, blue, red]), np.eye(3)  # red -> A, blue -> B, red -> C
    rows = []
    for name, write in {"sum": sum_memory, "retention, γ = 0.5": decay_memory(0.5), "delta rule": delta_memory}.items():
        S = write(keys, values)
        for colour, key, right in (("red", red, "C"), ("blue", blue, "B")):
            read = np.round(key @ S, 6)
            best = [letter for letter, x in zip("ABC", read) if x == read.max()]
            rows.append({"memory": name, "asked for": colour, "A": read[0], "B": read[1], "C": read[2], "answer": " or ".join(best), "right answer": right})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# %%

def replace_and_keep(write, streams):
    """Return (accuracy on the replaced facts, accuracy on the untouched facts)."""
    right, updated = [], []
    for stream in streams:
        S = write(stream.keys, stream.values)
        right.append((stream.fact_keys @ S).argmax(-1) == stream.latest)
        updated.append(stream.updated)
    right, updated = np.concatenate(right), np.concatenate(updated)
    return float(right[updated].mean()), float(right[~updated].mean())


if MAIN:
    tests.test_replace_and_keep(replace_and_keep)

# %%

if MAIN:
    D_KEY, N_FACTS = 64, (8, 16, 32, 64, 128)
    GAMMAS = 1 - np.logspace(-2.6, -0.5, 12)
    
    
    def best_decay(n_facts, d=D_KEY):
        """The decay whose smaller score is best, chosen on streams that aren't used again."""
        tuning = [utils.fact_stream(n_facts, d, seed=50_000 + i) for i in range(30)]
        return max(GAMMAS, key=lambda gamma: min(replace_and_keep(decay_memory(gamma), tuning)))
    
    
    race = {name: np.zeros((3, len(N_FACTS), 2)) for name in ("sum", "decay (tuned)", "delta rule")}
    chosen = {n: best_decay(n) for n in N_FACTS}
    for block in range(3):  # three separate sets of 40 streams
        for j, n in enumerate(N_FACTS):
            streams = [utils.fact_stream(n, D_KEY, seed=1000 * block + i) for i in range(40)]
            for name, write in {"sum": sum_memory, "decay (tuned)": decay_memory(chosen[n]), "delta rule": delta_memory}.items():
                race[name][block, j] = replace_and_keep(write, streams)
    
    crowded = [utils.fact_stream(128, D_KEY, seed=1000 * block + i) for block in range(3) for i in range(40)]
    sum_says = np.concatenate([(s.fact_keys @ sum_memory(s.keys, s.values)).argmax(-1)[s.updated] for s in crowded])
    new_value, old_value = (np.concatenate([getattr(s, name)[s.updated] for s in crowded]) for name in ("latest", "old"))
    
    print("chosen decays:", {n: round(float(gamma), 3) for n, gamma in chosen.items()})
    print(f"{'replaced / untouched':<22}" + "".join(f"{str(n) + ' facts':>14}" for n in N_FACTS))
    for name, runs in race.items():
        print(f"{name:<22}" + "".join(f"{a:>7.2f} /{b:>5.2f}" for a, b in runs.mean(0)))
    print(f"the sum at 128 facts, replaced facts: new value {(sum_says == new_value).mean():.2f}, old value {(sum_says == old_value).mean():.2f}, another one {((sum_says != new_value) & (sum_says != old_value)).mean():.2f}")
    utils.plot_replace_and_keep(race, N_FACTS, "One memory of 64 x 16 numbers, half of the facts written twice", "facts in the memory")

# %%

if MAIN:
    rng = np.random.default_rng(0)
    print("what is left of one fact after m more writes (d = 64)")
    for m in (16, 64, 128):
        left = []
        for _ in range(100):
            keys = rng.normal(size=(m + 1, D_KEY))
            keys /= np.linalg.norm(keys, axis=1, keepdims=True)
            values = np.zeros((m + 1, 1))
            values[0] = 1  # only the first write says something
            left.append((keys[0] @ delta_memory(keys, values)).item())
        print(f"  m = {m:>3}: measured {np.mean(left):.2f}, (1 - 1/d)^m = {(1 - 1 / D_KEY) ** m:.2f}")
    
    streams = [utils.fact_stream(64, D_KEY, seed=90_000 + i) for i in range(200)]
    print("untouched facts at 64 facts, right answers by the number of writes since")
    print(f"{'':<16}{'0 to 31':>10}{'32 to 63':>10}{'64 to 95':>10}")
    for name, write in {"sum": sum_memory, "decay (tuned)": decay_memory(chosen[64]), "delta rule": delta_memory}.items():
        hits, ages = [], []
        for stream in streams:
            right = (stream.fact_keys @ write(stream.keys, stream.values)).argmax(-1) == stream.latest
            hits.append(right[~stream.updated])
            ages.append(stream.age[~stream.updated])
        hits, ages = np.concatenate(hits), np.concatenate(ages)
        print(f"{name:<16}" + "".join(f"{hits[(ages >= low) & (ages < low + 32)].mean():>10.2f}" for low in (0, 32, 64)))

# %%

if MAIN:
    N_TRAINED, FIVE_SEEDS = (4, 8, 16, 32, 64), range(5)
    test_batches = {n: utils.overwrite_batch(512, n, seed=10_000 + n) for n in N_TRAINED}
    
    
    def train_five(name, mixer, n_layers=1, n_gates=1):
        """Five trained models with the same memory, one for each seed."""
        models = []
        for seed in tqdm(FIVE_SEEDS, desc=name, leave=False):
            model = utils.OverwriteLM(mixer, D_MODEL, seed, n_layers, n_gates)
            models.append(utils.train_overwrite_lm(model, seed=seed))
        return models
    
    
    def replaced_and_untouched(model, batch, **kwargs):
        """The two scores of `replace_and_keep`, for a trained model."""
        with t.no_grad():
            right = model(batch, **kwargs).argmax(-1) == batch.answers
        return float(right[batch.updated].float().mean()), float(right[~batch.updated].float().mean())
    
    
    overwrite_models = {"sum": train_five("sum", utils.sum_mixer)}
    
    eight, eight_shuffled = test_batches[8], utils.shuffle_writes(test_batches[8])
    scores, loudness = {"as it is": [], "writes shuffled": [], "equally loud": []}, []
    for model in overwrite_models["sum"]:
        with t.no_grad():
            written = model.written(eight)  # (batch, writes, d): the write strength times the value
        length = written.norm(dim=-1, keepdim=True)
        scores["as it is"].append(replaced_and_untouched(model, eight))
        scores["writes shuffled"].append(replaced_and_untouched(model, eight_shuffled))
        scores["equally loud"].append(replaced_and_untouched(model, eight, written=written * length.mean() / length))
        loudness.append((length[:, -2].mean() / length[:, 0].mean()).item())  # the very last write is the extra fact
    
    many = utils.overwrite_batch(4096, 8, seed=123)
    between = utils.writes_between(many)[many.updated]  # how many writes lie between the two writes of a replaced fact
    by_distance = []
    for model in overwrite_models["sum"]:
        with t.no_grad():
            right = (model(many).argmax(-1) == many.answers)[many.updated].float()
        by_distance.append([right[(between >= low) & (between <= high)].mean().item() for low, high in ((0, 1), (2, 4), (5, 99))])
    
    print("one layer of sum, 8 facts, median of five seeds     replaced   untouched")
    for name, runs in scores.items():
        print(f"  {name:<48}{np.median(runs, 0)[0]:>10.2f}{np.median(runs, 0)[1]:>12.2f}")
    print("length of the last fact's vector over the first one's, five seeds:", np.round(loudness, 1).tolist())
    near, middle, far = np.median(by_distance, 0)
    print(f"replaced facts by the number of writes between their two: 0 or 1 {near:.2f}, 2 to 4 {middle:.2f}, 5 or more {far:.2f}")

# %%

def delta_mixer(q: Tensor, k: Tensor, v: Tensor, write: Tensor) -> Tensor:
    """What every position reads from a delta-rule memory, computed for all positions at once."""
    earlier = (k @ k.transpose(-1, -2)).tril(-1)  # overlap of every key with the keys before it
    system = t.eye(k.shape[1], dtype=k.dtype, device=k.device) + write * earlier
    u = t.linalg.solve_triangular(system, write * v, upper=False)
    return (q @ k.transpose(-1, -2)).tril() @ u


if MAIN:
    tests.test_delta_mixer(delta_mixer)

# %%

if MAIN:
    overwrite_models["sum + 1 gate"] = train_five("sum + 1 gate", utils.gated_mixer)
    overwrite_models["sum + 32 gates"] = train_five("sum + 32 gates", utils.channel_gated_mixer, n_gates=D_MODEL)
    overwrite_models["delta rule"] = train_five("delta rule", lambda q, k, v, write, keep: delta_mixer(q, k, v, write))
    overwrite_models["two layers of sum"] = train_five("two layers of sum", utils.sum_mixer, n_layers=2)
    
    by_hand = {"by hand: decay (tuned)": [], "by hand: delta rule": []}
    for n in N_TRAINED:
        streams = [utils.fact_stream(n, D_MODEL, seed=i) for i in range(120)]
        by_hand["by hand: decay (tuned)"].append(replace_and_keep(decay_memory(best_decay(n, D_MODEL)), streams))
        by_hand["by hand: delta rule"].append(replace_and_keep(delta_memory, streams))
    
    trained = {name: np.array([[replaced_and_untouched(model, test_batches[n]) for n in N_TRAINED] for model in runs]) for name, runs in overwrite_models.items()}
    no_order = {name: np.median([replaced_and_untouched(model, eight_shuffled) for model in runs], 0) for name, runs in overwrite_models.items()}
    
    print("parameters:", {name: sum(p.numel() for p in runs[0].parameters()) for name, runs in overwrite_models.items()})
    print(f"{'replaced / untouched':<24}" + "".join(f"{str(n) + ' facts':>14}" for n in N_TRAINED) + f"{'8, shuffled':>14}" + "    (trained: median of five seeds)")
    for name, runs in trained.items():
        print(f"{name:<24}" + "".join(f"{a:>7.2f} /{b:>5.2f}" for a, b in np.median(runs, 0)) + f"{no_order[name][0]:>7.2f} /{no_order[name][1]:>5.2f}")
    for name, pairs in by_hand.items():
        print(f"{name:<24}" + "".join(f"{a:>7.2f} /{b:>5.2f}" for a, b in pairs))
    print("the smaller of the two scores, lowest and highest of five seeds")
    for name, runs in trained.items():
        print(f"{name:<24}" + "".join(f"{low:>9.2f}-{high:.2f}" for low, high in zip(runs.min(-1).min(0), runs.min(-1).max(0))))
    utils.plot_replace_and_keep(trained, N_TRAINED, "Trained models: can a memory learn to replace one fact?", "facts in the memory", by_hand)

# %%

@t.no_grad()
def transplant_update(model, batch, swap) -> Tensor:
    """Change in every logit at every question, after transplanting the twin's update vector into the original run."""
    rows = t.arange(len(swap.update))
    vectors = model.written(batch).clone()
    vectors[rows, swap.update] = model.written(swap.batch)[rows, swap.update]
    return model(batch, written=vectors) - model(batch)


if MAIN:
    tests.test_transplant_update(transplant_update)

# %%

if MAIN:
    batch = utils.overwrite_batch(2048, 8, seed=77)
    swap = utils.swap_old_value(batch)
    rows, ask_red = t.arange(len(swap.query)), swap.query  # swap.query: which of the questions asks for red
    
    
    def old_value_map(change):
        """Sort the sequences by F and average. `change` has shape (batch, 16), the map (16, 16)."""
        return np.stack([change[swap.other_old == f].mean(0).numpy() for f in range(utils.N_VALUES)])
    
    
    maps = [old_value_map(transplant_update(model, batch, swap)[rows, ask_red]) for model in overwrite_models["two layers of sum"]]
    on_diagonal = np.eye(utils.N_VALUES, dtype=bool)
    print("change in the logits when we ask for red")
    for seed, m in enumerate(maps):
        diagonal, rest = m[on_diagonal], m[~on_diagonal]
        print(f"  seed {seed}: on the diagonal {diagonal.mean():+.2f} ({diagonal.min():+.2f} to {diagonal.max():+.2f}), everywhere else {rest.mean():+.2f} ({rest.min():+.2f} to {rest.max():+.2f})")
    utils.plot_old_value_maps(maps)

# %%

if MAIN:
    A, C, F_twin = batch.old[rows, ask_red], batch.answers[rows, ask_red], swap.other_old
    other_fact = utils.swap_old_value(batch, change_untouched=True)
    usable = other_fact.changed < swap.update  # sequences with an untouched fact before red → C
    
    
    def by_value(logits):
        """Means over the sequences for A, C, F and the values that appear in neither sequence. `logits` has shape (batch, 16)."""
        return [logits[rows, A].mean().item(), logits[rows, C].mean().item(), logits[rows, F_twin].mean().item(), logits[swap.neither].mean().item()]
    
    
    def lead_and_score(logits):
        """How far C is ahead of A, and how often the answer is C."""
        return (logits[rows, C] - logits[rows, A]).mean().item(), (logits.argmax(-1) == C).float().mean().item()
    
    
    at_red, at_untouched, lead = [], [], []
    print("change in the logits, asked for red            |  C ahead of A        |  C is the answer     |  F, if the twin changes")
    print("          A       C       F     neither value  |  before     after    |  before     after    |  another fact")
    for seed, model in enumerate(overwrite_models["two layers of sum"]):
        change = transplant_update(model, batch, swap)
        with t.no_grad():
            intact = model(batch)[rows, ask_red]
        at_red.append(by_value(change[rows, ask_red]))
        at_untouched.append(by_value(change[~batch.updated].view(len(rows), -1, utils.N_VALUES).mean(1)))
        (lead_before, right_before), (lead_after, right_after) = lead_and_score(intact), lead_and_score(intact + change[rows, ask_red])
        lead.append((lead_before, lead_after))
        control = transplant_update(model, batch, other_fact)[rows, ask_red, F_twin][usable].mean().item()
        a, new, f, neither = at_red[-1]
        print(f"seed {seed} {a:>+6.2f}  {new:>+6.2f}  {f:>+6.2f}  {neither:>+9.2f}       |{lead_before:>8.2f}{lead_after:>10.2f}    |{right_before:>8.2f}{right_after:>10.2f}    |{control:>+9.2f}")
    with t.no_grad():
        one_layer = np.median([lead_and_score(model(batch)[rows, ask_red]) for model in overwrite_models["sum"]], 0)
    age_red, age_other = ((swap.update - x.changed)[usable].float().mean() for x in (swap, other_fact))
    print(f"the other fact: {usable.sum()} of {len(rows)} sequences have one, changed {age_other:.1f} writes before red → C on average (red → A: {age_red:.1f})")
    print(f"one layer of sum, for comparison: C is {one_layer[0]:.2f} ahead of A, and the answer in {one_layer[1]:.2f} of the sequences (median of five seeds)")
    names = ["A\nred's old value", "C\nred's new value", "F\nred's old value\nin the twin", "values in\nneither sequence"]
    utils.plot_transplant(np.array(at_red), np.array(at_untouched), names, np.array(lead), one_layer[0])

# %%

if MAIN:
    two_layers = overwrite_models["two layers of sum"]
    pushes = np.array([model.pushes(batch, swap) for model in two_layers])  # (models, layers, [red → A, red → C], [logit of A, logit of C])
    pushes_hidden = np.array([model.pushes(batch, swap, hide_first_read=True) for model in two_layers])
    pushes_one = np.array([model.pushes(batch, swap) for model in overwrite_models["sum"]])
    
    print(f"{'':<26}{'first memory':^26}|{'second memory':^40}")
    print(f"{'':<26}{'red → A':>12}{'red → C':>12}  |{'red → A':>12}{'red → C':>12}{'red → C':>14}")
    print(f"{'':<26}{'on A':>12}{'on C':>12}  |{'on A':>12}{'on C':>12}{'on A':>14}")
    for seed in FIVE_SEEDS:
        first, second = pushes[seed]
        print(f"{f'seed {seed}':<26}{first[0, 0]:>+12.1f}{first[1, 1]:>+12.1f}  |{second[0, 0]:>+12.1f}{second[1, 1]:>+12.1f}{second[1, 0]:>+14.2f}")
    print("red → C on A with the first read hidden:", " ".join(f"{x:+.2f}" for x in pushes_hidden[:, 1, 1, 0]))
    print("red → C on A in one layer of sum:       ", " ".join(f"{x:+.2f}" for x in pushes_one[:, 0, 1, 0]))
    print("red → A on A in the second memory, first read hidden:", " ".join(f"{x:+.1f}" for x in pushes_hidden[:, 1, 0, 0]))
    print("red → C on A, as a share of what red → A adds to A:", " ".join(f"{-p[1, 1, 0] / p[:, 0, 0].sum():.0%}" for p in pushes))
    intact, hidden = (np.median([replaced_and_untouched(model, eight, hide_first_read=hide) for model in two_layers], 0) for hide in (False, True))
    print(f"8 facts, replaced / untouched: {intact[0]:.2f} / {intact[1]:.2f}, with the first read hidden {hidden[0]:.2f} / {hidden[1]:.2f}")

# %%

if MAIN:
    def three_transplants(own, twin):
        """The twin's vector, its direction at our own length, and our own direction at its length. All (batch, d)."""
        own_length, twin_length = own.norm(dim=-1, keepdim=True), twin.norm(dim=-1, keepdim=True)
        return {"the whole vector": twin, "only its direction": twin / twin_length * own_length, "only its length": own / own_length * twin_length}
    
    
    def take_apart(name, logits_with, own, twin):
        """Print and return what the three transplants do. `logits_with` turns the vectors at red → C into the logits at red."""
        before = logits_with(own)
        after = {part: logits_with(vectors) for part, vectors in three_transplants(own, twin).items()}
        pushes_on_F = "".join(f"{(x - before)[rows, F_twin].mean():>+10.2f}" for x in after.values())
        leads, scores = zip(*(lead_and_score(x) for x in (before, *after.values())))
        print(f"{name:<14}{pushes_on_F}  |" + "".join(f"{x:>10.2f}" for x in leads) + "  |" + "".join(f"{x:>10.2f}" for x in scores))
        return [old_value_map(x - before) for x in after.values()]
    
    
    @t.no_grad()
    def logits_at_red(model, vectors):
        """The logits at red, with `vectors` written at red → C and everything else as it is."""
        written = model.written(batch).clone()
        written[rows, swap.update] = vectors
        return model(batch, written=written)[rows, ask_red]
    
    
    print(f"{'':<14}{'change in the logit of F':>30}  |{'C ahead of A':>40}  |{'C is the answer':>40}")
    three = f"{'whole':>10}{'direction':>10}{'length':>10}"
    print(f"{'':<14}{three}  |{'before':>10}{three}  |{'before':>10}{three}")
    own, twin, readout = utils.strength_only_write(batch, swap)
    by_hand_maps = take_apart("built by hand", readout, own, twin)
    split_maps, length_ratios = [], []
    for seed, model in enumerate(two_layers):
        with t.no_grad():
            own, twin = (model.written(x)[rows, swap.update] for x in (batch, swap.batch))
        split_maps.append(take_apart(f"seed {seed}", lambda vectors: logits_at_red(model, vectors), own, twin))
        length_ratios.append(np.quantile((twin.norm(dim=-1) / own.norm(dim=-1)).numpy(), (0.05, 0.95)))
    print("length of the twin's vector over the original one's, middle 90% of the sequences:", ", ".join(f"{low:.2f} to {high:.2f}" for low, high in length_ratios))
    utils.plot_split_maps({"built by hand": by_hand_maps, "five trained models, mean": list(np.mean(split_maps, 0))}, list(three_transplants(own, twin)))

# %%

def time_mix(x, mix):
    """mix * this token + (1 - mix) * the token before. x has shape (time, channel)."""
    previous = np.concatenate([np.zeros_like(x[:1]), x[:-1]], axis=0)
    return mix * x + (1 - mix) * previous


def rwkv_channel_mix(xk, xr, Wk, Wv, Wr):
    """Squared-ReLU expansion with a sigmoid gate. Wk is (model, hidden), Wv (hidden, model), Wr (model, model)."""
    gate = 1 / (1 + np.exp(-(xr @ Wr)))
    return gate * (np.maximum(xk @ Wk, 0) ** 2 @ Wv)

# %%

def rwkv_wkv(keys, values, decay, bonus):
    """RWKV-4's weighted average over the past and the current token, without overflow."""
    log_decay = np.log(decay)
    a, b, p = np.zeros(values.shape[1]), np.zeros(values.shape[1]), np.full(values.shape[1], -np.inf)
    outputs = []
    for key, value in zip(keys, values):
        top = np.maximum(p, bonus + key)
        past, now = np.exp(p - top), np.exp(bonus + key - top)
        outputs.append((past * a + now * value) / (past * b + now))
        top = np.maximum(p + log_decay, key)
        past, now = np.exp(p + log_decay - top), np.exp(key - top)
        a, b, p = past * a + now * value, past * b + now, top
    return np.array(outputs)


if MAIN:
    tests.test_rwkv_wkv(rwkv_wkv)

# %%

if MAIN:
    keys=np.zeros((5,1));values=np.array([[1.],[0.],[0.],[0.],[2.]])
    fig,ax=plt.subplots(figsize=(7,3))
    for bonus in [0.,2.]:ax.plot(rwkv_wkv(keys,values,.8,bonus)[:,0],marker="o",label=f"bonus {bonus}")
    ax.plot(rwkv_wkv(keys,np.zeros_like(values),.8,0)[:,0],label="zero-value control",linestyle="--")
    ax.set(xlabel="token index",ylabel="weighted value",title="The current bonus changes a read, not the stored past");ax.legend();fig.tight_layout();plt.show()

# %%

def rwkv_block(x, weights):
    """One RWKV-4 block: time mixing, then channel mixing, each added to the stream."""
    w = weights

    def norm(x, scale, shift):
        centred = x - x.mean(-1, keepdims=True)
        return centred / np.sqrt(x.var(-1, keepdims=True) + 1e-5) * w.get(scale, 1.0) + w.get(shift, 0.0)

    z = norm(x, "ln1_w", "ln1_b")
    keys, values = time_mix(z, w["mix_k"]) @ w["K"], time_mix(z, w["mix_v"]) @ w["V"]
    gate = 1 / (1 + np.exp(-(time_mix(z, w["mix_r"]) @ w["R"])))
    x = x + (gate * rwkv_wkv(keys, values, w["decay"], w["bonus"])) @ w["O"]

    z = norm(x, "ln2_w", "ln2_b")
    return x + rwkv_channel_mix(time_mix(z, w["mix_ck"]), time_mix(z, w["mix_cr"]), w["CK"], w["CV"], w["CR"])


if MAIN:
    tests.test_rwkv_block(rwkv_block)

# %%

def load_rwkv4_block(state_dict, layer):
    """One block of the released checkpoint, as the dictionary that rwkv_block takes (float64 NumPy)."""
    prefix = f"rwkv.blocks.{layer}."

    def get(name):
        return np.asarray(state_dict[prefix + name].detach().cpu().numpy(), dtype=np.float64)

    weights = dict(
        mix_k=get("attention.time_mix_key").reshape(-1),
        mix_v=get("attention.time_mix_value").reshape(-1),
        mix_r=get("attention.time_mix_receptance").reshape(-1),
        decay=np.exp(-np.exp(get("attention.time_decay"))),
        bonus=get("attention.time_first"),
        mix_ck=get("feed_forward.time_mix_key").reshape(-1),
        mix_cr=get("feed_forward.time_mix_receptance").reshape(-1),
    )
    for ours, theirs in dict(K="attention.key", V="attention.value", R="attention.receptance", O="attention.output",
                             CK="feed_forward.key", CV="feed_forward.value", CR="feed_forward.receptance").items():
        weights[ours] = get(theirs + ".weight").T
    for ours, theirs in dict(ln1_w="ln1.weight", ln1_b="ln1.bias", ln2_w="ln2.weight", ln2_b="ln2.bias").items():
        weights[ours] = get(theirs)
    return weights

# %%

if MAIN:
    state_dict, hf_model = utils.load_rwkv_state_dict()
    tokenizer = utils.load_rwkv_tokenizer()
    PROMPT = "The quick brown fox jumps over the lazy dog. Then, after a long pause, it sat down and slept."
    ids = tokenizer(PROMPT, return_tensors="pt").input_ids[:, :16]
    with t.no_grad():
        hidden_states = hf_model(ids, output_hidden_states=True).hidden_states
    for layer in (1, 2, 3, 4):
        mine = rwkv_block(hidden_states[layer - 1][0].double().numpy(), load_rwkv4_block(state_dict, layer))
        theirs = hidden_states[layer][0].double().numpy()
        print(f"block {layer}: largest |difference| {np.abs(mine - theirs).max():.2e}   (output scale {np.abs(theirs).max():.1f})")

# %%

def channel_memory_horizon(time_decay, remaining=0.01):
    """Tokens until a write's weight in each RWKV channel is at most `remaining`, from the raw decay parameter."""
    w = np.asarray(time_decay, dtype=np.float64)
    if not 0 < remaining < 1:
        raise ValueError("remaining must be in (0, 1)")
    return np.ceil(-np.log(remaining) / np.exp(w))

if MAIN:
    tests.test_channel_memory_horizon(channel_memory_horizon)

# %%

if MAIN:
    horizons = {layer: channel_memory_horizon(state_dict[f"rwkv.blocks.{layer}.attention.time_decay"].numpy()) for layer in range(12)}
    utils.plot_channel_horizons(horizons, "RWKV-4 169M: how far back does each channel remember?")
    for layer in (0, 3, 6, 9, 11):
        h = horizons[layer]
        print(f"layer {layer:2d}: median horizon {np.median(h):9.1f} tokens, shortest {h.min():7.1f}, longest {h.max():12.1f}, channels over 1000 tokens: {int((h > 1000).sum())}/{len(h)}")

# %%

if MAIN:
    PLAY_PROMPT = "The quick brown fox jumps over the lazy dog. Then, after a long pause, it sat down and slept."
    PLAY_LAYER = 11
    play_ids = tokenizer(PLAY_PROMPT, return_tensors="pt").input_ids[:, :64]
    with t.no_grad():
        play_hidden = hf_model(play_ids, output_hidden_states=True).hidden_states[PLAY_LAYER - 1][0].double().numpy()
    play_w = load_rwkv4_block(state_dict, PLAY_LAYER)
    play_z = (play_hidden - play_hidden.mean(-1, keepdims=True)) / np.sqrt(play_hidden.var(-1, keepdims=True) + 1e-5) * play_w["ln1_w"] + play_w["ln1_b"]
    play_k = time_mix(play_z, play_w["mix_k"]) @ play_w["K"]
    last = len(play_k) - 1
    log_weights = play_k[:last] + (last - 1 - np.arange(last))[:, None] * np.log(play_w["decay"])
    log_weights = np.vstack([log_weights, play_w["bonus"] + play_k[last]])
    share = np.exp(log_weights - log_weights.max(0))
    share = (share / share.sum(0))[0]
    best = np.argsort(-share)[:5]
    print(f"layer {PLAY_LAYER}, {len(play_k)} tokens: the five channels holding the first token best (channel: share of the final read, horizon in tokens):")
    print({int(c): (round(float(share[c]), 3), float(horizons[PLAY_LAYER][c])) for c in best})
    print(f"channels with more than 1% of their read on the first token: {int((share > 0.01).sum())}/768")

# %%

if MAIN:
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",  # "a" to "e"
        "Q3": "",  # "a" to "e"
        "Q4": "",  # "a" to "e"
        "Q5": "",  # "a" to "e"
    }
    my_reasons = {  # one sentence each: which result from this lesson are you relying on?
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
    }

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz
    
    quiz = Quiz(
        {
            "Q1": Interval("e", points=2),
            "Q2": Interval("b", points=3),
            "Q3": Interval("d", points=4),
            "Q4": Interval("e", points=3),
            "Q5": Interval("a", points=3),
        }
    )
    quiz.score(my_answers)

# %%

if MAIN:
    extra = {name: [utils.TinyRecallLM(MIXERS[name], D_MODEL, seed) for seed in (3, 4, 5)] for name in ("softmax", "linear")}
    for name, runs in extra.items():
        for seed, model in zip((3, 4, 5), runs):
            utils.train_recall_lm(model, mqar_batch, seed=seed)
            model.eval()
    extra_recall = recall_vs_pairs(extra, (64,))
    for name, runs in extra_recall.items():
        print(f"{name:<10} 64 pairs, seeds 3 to 5: {np.round(runs[:, 0], 3).tolist()}  mean {runs[:, 0].mean():.3f}   (seeds 0 to 2: {recall[name][:, PAIRS.index(64)].mean():.3f})")

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        """Which of five intervals a-e a value falls in, for four ascending edges."""
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    def overwrite_accuracy(gamma: float) -> float:
        """Retention's accuracy on the twelve overwrite episodes of Part 2."""
        episodes = last_write_episodes()
        right = [retention_parallel(np.repeat(e["query"][None, :], 3, axis=0), e["keys"], e["values"], gamma)[-1].argmax() == e["answer"] for e in episodes]
        return float(np.mean(right))
    
    
    q1, q2 = overwrite_accuracy(0.9), overwrite_accuracy(1.0)
    q3_models = {"linear": [utils.TinyRecallLM(MIXERS["linear"], 64, seed) for seed in SEEDS]}
    for seed, model in zip(SEEDS, q3_models["linear"]):
        utils.train_recall_lm(model, mqar_batch, seed=seed)
        model.eval()
    q3_runs = recall_vs_pairs(q3_models, (64,))["linear"][:, 0]
    q3 = float(q3_runs.mean())
    q4_streams = [utils.fact_stream(64, D_KEY, seed=200_000 + i) for i in range(200)]
    half_step = replace_and_keep(lambda keys, values: delta_memory(keys, values, step=0.5), q4_streams)
    full_step = replace_and_keep(delta_memory, q4_streams)
    q4 = half_step[0]
    
    
    def best_step(n_facts):
        """The step of the delta rule whose smaller score is best, chosen on the same streams as the decay in Part 4."""
        tuning = [utils.fact_stream(n_facts, D_KEY, seed=50_000 + i) for i in range(30)]
        return max(np.linspace(0.1, 1, 10), key=lambda step: min(replace_and_keep(lambda keys, values: delta_memory(keys, values, step), tuning)))
    
    
    tuned_step = {}
    for n in (64, 128):
        step, streams = best_step(n), [utils.fact_stream(n, D_KEY, seed=1000 * block + i) for block in range(3) for i in range(40)]  # the streams of the race
        tuned_step[n] = (step, *replace_and_keep(lambda keys, values: delta_memory(keys, values, step), streams))
    layer_8 = state_dict["rwkv.blocks.8.attention.time_decay"].numpy()
    q5, q5_one_percent = (float(np.median(channel_memory_horizon(layer_8, remaining))) for remaining in (0.5, 0.01))
    
    print(f"Q1: retention, gamma 0.9, twelve episodes: {q1:.3f}")
    print(f"Q2: retention, gamma 1.0, twelve episodes: {q2:.3f}   (kernel average: 0.500)")
    print(f"Q3: linear, d = 64, 64 pairs, seeds 0 to 2: {np.round(q3_runs, 3).tolist()}  mean {q3:.3f}")
    print(f"Q4: delta rule, 64 facts, replaced / untouched: step 0.5 {half_step[0]:.3f} / {half_step[1]:.3f}, step 1 {full_step[0]:.3f} / {full_step[1]:.3f}")
    print("    delta rule with a tuned step, replaced / untouched, on the streams of the race:", ", ".join(f"{n} facts (step {step:.1f}) {a:.2f} / {b:.2f}" for n, (step, a, b) in tuned_step.items()))
    print(f"Q5: RWKV-4 169M, layer 8, median channel: half of a write is left after {q5:.1f} tokens, 1% after {q5_one_percent:.0f}")
    utils.plot_quiz_runs(
        {"Q1\nγ 0.9": q1, "Q2\nγ 1.0": q2, "Q3\nlinear d=64\n64 pairs": q3, "Q4\nstep 0.5\nreplaced": q4, "step 0.5\nuntouched": half_step[1], "step 1\nreplaced": full_step[0], "step 1\nuntouched": full_step[1]},
        "Accuracy in the quiz runs (Q5 is a number of tokens: see above)", "accuracy or recall", {"guessing among 4 letters": (1 / 4, 0, 1), "guessing among 16 values": (1 / utils.N_VALUES, 2, 6)},
    )
    
    # the written key must still be what these runs produce
    assert letter(q1, [0.25, 0.5, 0.75, 0.99]) == quiz.questions["Q1"].key, "Q1 key has drifted"
    assert letter(q2, [0.4, 0.6, 0.8, 0.95]) == quiz.questions["Q2"].key, "Q2 key has drifted"
    assert letter(q3, [0.3, 0.5, 0.65, 0.85]) == quiz.questions["Q3"].key, "Q3 key has drifted"
    assert letter(q4, [0.3, 0.45, 0.6, 0.88]) == quiz.questions["Q4"].key, "Q4 key has drifted"
    assert letter(q5, [100, 200, 300, 400]) == quiz.questions["Q5"].key, "Q5 key has drifted"
    print("The written key matches these runs.")

# %%
