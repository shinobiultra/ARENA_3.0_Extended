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
    """ELU(x)+1, with no in-place mutation."""
    out = np.empty_like(np.asarray(x, dtype=float))
    mask = x >= 0
    out[mask] = x[mask] + 1
    out[~mask] = np.exp(x[~mask])
    return out


if MAIN:
    tests.test_positive_features(positive_features)

# %%

def kernel_attention_parallel(q, k, v):
    """Causal normalized attention for supplied nonnegative features."""
    q,k,v = map(np.asarray,(q,k,v))
    if q.shape != k.shape or q.ndim != 2 or v.ndim != 2 or len(v) != len(q):
        raise ValueError("Expected matching time axes and q/k feature widths")
    if np.any(q<0) or np.any(k<0):
        raise ValueError("Normalized teaching kernel requires nonnegative features")
    weights = np.tril(q @ k.T)
    mass = weights.sum(axis=1,keepdims=True)
    weights = np.divide(weights,mass,out=np.zeros_like(weights,dtype=float),where=mass>0)
    return weights @ v


if MAIN:
    tests.test_kernel_attention_parallel(kernel_attention_parallel)

# %%

def kernel_attention_recurrent(q, k, v):
    """Online normalized kernel attention with a fixed-size state."""
    q,k,v = map(np.asarray,(q,k,v))
    if q.shape != k.shape or q.ndim != 2 or v.ndim != 2 or len(v)!=len(q) or np.any(q<0) or np.any(k<0):
        raise ValueError("Invalid nonnegative time/feature inputs")
    state=np.zeros((k.shape[1],v.shape[1])); normalizer=np.zeros(k.shape[1]); outputs=[]
    for qt,kt,vt in zip(q,k,v):
        state += np.outer(kt,vt)
        normalizer += kt
        denom=qt @ normalizer
        outputs.append(qt @ state / denom if denom>0 else np.zeros(v.shape[1]))
    return np.asarray(outputs).reshape(len(q),v.shape[1]),state,normalizer


if MAIN:
    tests.test_kernel_attention_recurrent(kernel_attention_recurrent)

# %%

def causal_softmax_attention(q, k, v, temperature=1.0):
    """Stable causal softmax baseline, with no future leakage."""
    if temperature<=0:
        raise ValueError("temperature must be positive")
    out=[]
    for t,qt in enumerate(q):
        scores=qt @ k[:t+1].T / temperature
        weights=np.exp(scores-scores.max())
        out.append(weights @ v[:t+1] / weights.sum())
    return np.asarray(out)


if MAIN:
    tests.test_causal_softmax_attention(causal_softmax_attention)

# %%

if MAIN:
    q=np.array([[1.,0.],[0.,1.],[1.,0.]])
    v=np.eye(3)
    reads,state,z=kernel_attention_recurrent(q,q,v)
    display(pd.DataFrame(reads,index=["red→A","blue→B","red→C"],columns=["A","B","C"]))
    fig,ax=plt.subplots(figsize=(7,3))
    ax.plot(reads[:,0],label="old red value A");ax.plot(reads[:,2],label="new red value C")
    ax.plot(kernel_attention_recurrent(q,q,np.zeros_like(v))[0][:,0],label="zero-value control",linestyle="--")
    ax.set(xlabel="write index",ylabel="readout coefficient",title="A repeated key accumulates both values")
    ax.legend();fig.tight_layout();plt.show()

# %%

def retention_parallel(q, k, v, gamma):
    """Unnormalized real retention with causal exponential weights."""
    if not 0<=gamma<=1:
        raise ValueError("gamma must lie in [0,1]")
    T=len(q);lag=np.arange(T)[:,None]-np.arange(T)[None,:]
    decay=np.where(lag>=0,gamma**np.maximum(lag,0),0.0)
    return ((q @ k.T)*decay) @ v


if MAIN:
    tests.test_retention_parallel(retention_parallel)

# %%

def retention_recurrent(q, k, v, gamma, initial=None):
    """Read and return a retained state, including continuation support."""
    if not 0<=gamma<=1:
        raise ValueError("gamma must lie in [0,1]")
    S=np.zeros((k.shape[1],v.shape[1])) if initial is None else np.array(initial,dtype=float,copy=True)
    out=[]
    for qt,kt,vt in zip(q,k,v):
        S=gamma*S+np.outer(kt,vt)
        out.append(qt @ S)
    return np.asarray(out).reshape(len(q),v.shape[1]),S


if MAIN:
    tests.test_retention_recurrent(retention_recurrent)

# %%

def retention_chunkwise(q, k, v, gamma, chunk_size):
    """Parallel within chunks, recurrent between chunks; return final state."""
    if chunk_size<1 or not 0<=gamma<=1:
        raise ValueError("Positive chunk and valid decay required")
    S=np.zeros((k.shape[1],v.shape[1]));outs=[]
    for start in range(0,len(q),chunk_size):
        qc,kc,vc=q[start:start+chunk_size],k[start:start+chunk_size],v[start:start+chunk_size]
        B=len(qc);lag=np.arange(B)[:,None]-np.arange(B)[None,:]
        D=np.where(lag>=0,gamma**np.maximum(lag,0),0.)
        outs.append(((qc@kc.T)*D)@vc+(qc@S)*gamma**np.arange(1,B+1)[:,None])
        S=gamma**B*S+kc.T @ (vc*gamma**np.arange(B-1,-1,-1)[:,None])
    return np.concatenate(outs),S


if MAIN:
    tests.test_retention_chunkwise(retention_chunkwise)

# %%

def decay_horizon(gammas, remaining=0.01):
    """Smallest integer lag whose retained coefficient is at most remaining."""
    g=np.asarray(gammas,dtype=float)
    if np.any((g<0)|(g>1)) or not 0<remaining<1:
        raise ValueError("Invalid decay or threshold")
    out=np.full(g.shape,np.inf);out[g==0]=1
    mask=(g>0)&(g<1)
    out[mask]=np.ceil(np.log(remaining)/np.log(g[mask]))
    return out


if MAIN:
    tests.test_decay_horizon(decay_horizon)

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

def time_mix(x, mix):
    """Mix current and previous token, with zero initial previous input."""
    previous=np.concatenate([np.zeros_like(x[:1]),x[:-1]],axis=0)
    return mix*x+(1-mix)*previous


if MAIN:
    tests.test_time_mix(time_mix)

# %%

def rwkv_wkv(keys, values, decay, bonus):
    """Stable channelwise RWKV-4 WKV read and update."""
    decay=np.asarray(decay)
    if np.any((decay<=0)|(decay>1)):
        raise ValueError("decay must be in (0,1]")
    a=np.zeros(values.shape[1]);b=np.zeros_like(a);p=np.full_like(a,-np.inf);out=[]
    for key,value in zip(keys,values):
        r=bonus+key;scale=np.maximum(p,r)
        old=np.exp(p-scale);new=np.exp(r-scale)
        out.append((old*a+new*value)/(old*b+new))
        next_scale=np.maximum(p+np.log(decay),key)
        old=np.exp(p+np.log(decay)-next_scale);new=np.exp(key-next_scale)
        a=old*a+new*value;b=old*b+new;p=next_scale
    return np.asarray(out)


if MAIN:
    tests.test_rwkv_wkv(rwkv_wkv)

# %%

def rwkv_channel_mix(xk, xr, Wk, Wv, Wr):
    """Squared-ReLU channel expansion with a receptance gate."""
    receptance=1/(1+np.exp(-(xr@Wr)))
    hidden=np.maximum(xk@Wk,0)**2
    return receptance*(hidden@Wv)


if MAIN:
    tests.test_rwkv_channel_mix(rwkv_channel_mix)

# %%

def rwkv_block(x, weights):
    """One pre-normalized RWKV-4-style time/channel residual block."""
    w=weights
    def norm(z,scale,bias):
        return (z-z.mean(-1,keepdims=True))/np.sqrt(z.var(-1,keepdims=True)+1e-5)*w.get(scale,1.0)+w.get(bias,0.0)
    z=norm(x,"ln1_w","ln1_b")
    k=time_mix(z,w["mix_k"])@w["K"]
    v=time_mix(z,w["mix_v"])@w["V"]
    r=1/(1+np.exp(-(time_mix(z,w["mix_r"])@w["R"])))
    y=x+(r*rwkv_wkv(k,v,w["decay"],w["bonus"]))@w["O"]
    z=norm(y,"ln2_w","ln2_b")
    return y+rwkv_channel_mix(time_mix(z,w["mix_ck"]),time_mix(z,w["mix_cr"]),w["CK"],w["CV"],w["CR"])


if MAIN:
    tests.test_rwkv_block(rwkv_block)

# %%

if MAIN:
    keys=np.zeros((5,1));values=np.array([[1.],[0.],[0.],[0.],[2.]])
    fig,ax=plt.subplots(figsize=(7,3))
    for bonus in [0.,2.]:ax.plot(rwkv_wkv(keys,values,.8,bonus)[:,0],marker="o",label=f"bonus {bonus}")
    ax.plot(rwkv_wkv(keys,np.zeros_like(values),.8,0)[:,0],label="zero-value control",linestyle="--")
    ax.set(xlabel="token index",ylabel="weighted value",title="The current bonus changes a read, not the stored past");ax.legend();fig.tight_layout();plt.show()

# %%

def load_rwkv4_block(state_dict, layer):
    """Map one block of the released checkpoint onto the dictionary that rwkv_block takes (float64 NumPy)."""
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

if MAIN:
    tests.test_load_rwkv4_block(load_rwkv4_block)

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
    """Multi-query associative recall: write n_pairs (key, value) pairs, then query every stored key once."""
    gen = t.Generator().manual_seed(seed)
    keys = t.rand(batch, utils.N_KEYS, generator=gen).argsort(-1)[:, :n_pairs]
    values = t.randint(0, utils.N_VALUES, (batch, n_pairs), generator=gen)
    order = t.rand(batch, n_pairs, generator=gen).argsort(-1)
    query_keys, answers = keys.gather(1, order), values.gather(1, order)
    return utils.RecallBatch(
        keys=t.cat([keys, query_keys], dim=1),
        values=t.cat([values, t.full_like(query_keys, utils.N_VALUES)], dim=1),
        answers=t.cat([t.full_like(keys, -100), answers], dim=1),
    )


if MAIN:
    tests.test_mqar_batch(mqar_batch)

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
    
    
    def best_decay(n_facts):
        """The decay whose smaller score is best, chosen on streams that aren't used again."""
        tuning = [utils.fact_stream(n_facts, D_KEY, seed=50_000 + i) for i in range(30)]
        return max(GAMMAS, key=lambda gamma: min(replace_and_keep(decay_memory(gamma), tuning)))
    
    
    race = {name: np.zeros((3, len(N_FACTS), 2)) for name in ("sum", "decay (tuned)", "delta rule")}
    chosen = {n: best_decay(n) for n in N_FACTS}
    for block in range(3):  # three separate sets of 40 streams
        for j, n in enumerate(N_FACTS):
            streams = [utils.fact_stream(n, D_KEY, seed=1000 * block + i) for i in range(40)]
            for name, write in {"sum": sum_memory, "decay (tuned)": decay_memory(chosen[n]), "delta rule": delta_memory}.items():
                race[name][block, j] = replace_and_keep(write, streams)
    
    print("chosen decays:", {n: round(float(gamma), 3) for n, gamma in chosen.items()})
    print(f"{'replaced / untouched':<22}" + "".join(f"{str(n) + ' facts':>14}" for n in N_FACTS))
    for name, runs in race.items():
        print(f"{name:<22}" + "".join(f"{a:>7.2f} /{b:>5.2f}" for a, b in runs.mean(0)))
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
    OVERWRITE_MODELS = {  # name: (memory, layers, keep gates)
        "sum": (utils.sum_mixer, 1, 1),  # has a gate, but doesn't use it
        "sum + 1 gate": (utils.gated_mixer, 1, 1),
        "sum + 32 gates": (utils.channel_gated_mixer, 1, D_MODEL),
        "delta rule": (lambda q, k, v, write, keep: delta_mixer(q, k, v, write), 1, 1),
        "two layers of sum": (utils.sum_mixer, 2, 1),
    }
    N_TRAINED, FIVE_SEEDS = (4, 8, 16, 32, 64), range(5)
    
    
    def replaced_and_untouched(model, n_facts, shuffle_order=False, **kwargs):
        """The two scores of `replace_and_keep`, for a trained model on 512 fresh sequences."""
        batch = utils.overwrite_batch(512, n_facts, seed=10_000 + n_facts, shuffle_order=shuffle_order)
        with t.no_grad():
            right = model(batch, **kwargs).argmax(-1) == batch.answers
        return float(right[batch.updated].float().mean()), float(right[~batch.updated].float().mean())
    
    
    overwrite_models = {name: [] for name in OVERWRITE_MODELS}
    for name, (mixer, n_layers, n_gates) in OVERWRITE_MODELS.items():
        for seed in tqdm(FIVE_SEEDS, desc=name, leave=False):
            model = utils.OverwriteLM(mixer, D_MODEL, seed, n_layers, n_gates)
            overwrite_models[name].append(utils.train_overwrite_lm(model, seed=seed))
    trained = {name: np.array([[replaced_and_untouched(model, n) for n in N_TRAINED] for model in runs]) for name, runs in overwrite_models.items()}
    no_order = {name: np.median([replaced_and_untouched(model, 8, shuffle_order=True) for model in runs], 0) for name, runs in overwrite_models.items()}
    
    print("parameters:", {name: sum(p.numel() for p in runs[0].parameters()) for name, runs in overwrite_models.items()})
    print(f"{'replaced / untouched':<20}" + "".join(f"{str(n) + ' facts':>14}" for n in N_TRAINED) + f"{'8, order shuffled':>20}" + "    (median of five seeds)")
    for name, runs in trained.items():
        print(f"{name:<20}" + "".join(f"{a:>7.2f} /{b:>5.2f}" for a, b in np.median(runs, 0)) + f"{no_order[name][0]:>13.2f} /{no_order[name][1]:>5.2f}")
    print("the smaller of the two scores, lowest and highest of five seeds")
    for name, runs in trained.items():
        print(f"{name:<20}" + "".join(f"{low:>8.2f}-{high:.2f}" for low, high in zip(runs.min(-1).min(0), runs.min(-1).max(0))))
    utils.plot_replace_and_keep(trained, N_TRAINED, "Trained models: can a memory learn to replace one fact?", "facts in the memory")

# %%

def transplant_update(model, batch, swap) -> Tensor:
    """Change in the logit of the twin's old value at every question, after transplanting the twin's update vector."""
    rows = t.arange(len(swap.update))
    with t.no_grad():
        vectors = model.written(batch).clone()
        vectors[rows, swap.update] = model.written(swap.batch)[rows, swap.update]
        change = model(batch, written=vectors) - model(batch)
    return change[rows, :, swap.other_old]


if MAIN:
    tests.test_transplant_update(transplant_update)

# %%

if MAIN:
    batch = utils.overwrite_batch(2048, 8, seed=77)
    swap = utils.swap_old_value(batch)
    rows = t.arange(len(swap.query))
    at_red, at_untouched = [], []
    for model in overwrite_models["two layers of sum"]:
        change = transplant_update(model, batch, swap)
        at_red.append(change[rows, swap.query].mean().item())
        at_untouched.append(change[~batch.updated].mean().item())
    
    print("change in F's logit after the transplant")
    for seed, (red_change, untouched_change) in enumerate(zip(at_red, at_untouched)):
        print(f"  seed {seed}: asked for red {red_change:+.2f}, asked for a fact nobody touched {untouched_change:+.2f}")
    intact = np.median([replaced_and_untouched(model, 8) for model in overwrite_models["two layers of sum"]], 0)
    hidden = np.median([replaced_and_untouched(model, 8, hide_first_read=True) for model in overwrite_models["two layers of sum"]], 0)
    print(f"8 facts, replaced / untouched, median of five seeds: {intact[0]:.2f} / {intact[1]:.2f}")
    print(f"the same if the second layer can't see what the first one reads during the writes: {hidden[0]:.2f} / {hidden[1]:.2f}")
    utils.plot_transplant(at_red, at_untouched, "What one transplanted write does to F (one line per trained model)")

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
            "Q5": Interval("c", points=3),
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
        """Retention's accuracy on the twelve overwrite episodes of Part 4."""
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
    q5 = float(np.median(horizons[11]))
    
    print(f"Q1: retention, gamma 0.9, twelve episodes: {q1:.3f}")
    print(f"Q2: retention, gamma 1.0, twelve episodes: {q2:.3f}   (kernel average: 0.500)")
    print(f"Q3: linear, d = 64, 64 pairs, seeds 0 to 2: {np.round(q3_runs, 3).tolist()}  mean {q3:.3f}")
    print(f"Q4: delta rule, 64 facts, replaced / untouched: step 0.5 {half_step[0]:.3f} / {half_step[1]:.3f}, step 1 {full_step[0]:.3f} / {full_step[1]:.3f}")
    print(f"Q5: RWKV-4 169M, layer 11, median horizon: {q5:.0f} tokens")
    utils.plot_quiz_runs(
        {"Q1\nγ 0.9": q1, "Q2\nγ 1.0": q2, "Q3\nlinear d=64\n64 pairs": q3, "Q4\nstep 0.5\nreplaced": q4, "step 0.5\nuntouched": half_step[1], "step 1\nreplaced": full_step[0], "step 1\nuntouched": full_step[1]},
        "Accuracy in the quiz runs (Q5 is a number of tokens: see above)", "accuracy or recall", {"guessing among 16 values": 1 / utils.N_VALUES},
    )
    
    # the written key must still be what these runs produce
    assert letter(q1, [0.25, 0.5, 0.75, 0.99]) == quiz.questions["Q1"].key, "Q1 key has drifted"
    assert letter(q2, [0.4, 0.6, 0.8, 0.95]) == quiz.questions["Q2"].key, "Q2 key has drifted"
    assert letter(q3, [0.5, 0.65, 0.75, 0.9]) == quiz.questions["Q3"].key, "Q3 key has drifted"
    assert letter(q4, [0.3, 0.45, 0.6, 0.88]) == quiz.questions["Q4"].key, "Q4 key has drifted"
    assert letter(q5, [100, 250, 700, 2000]) == quiz.questions["Q5"].key, "Q5 key has drifted"
    print("The written key matches these runs.")

# %%
