# %%


import math
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython.display import display
from tqdm.auto import tqdm

chapter = "chapter5_modern_architectures"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))
import part7_griffin_xlstm_hyena.tests as tests
import part7_griffin_xlstm_hyena.utils as utils

MAIN = __name__ == "__main__"
device = t.device("cuda" if t.cuda.is_available() else "cpu")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # with the next line, GPU training gives the same numbers on every run
t.use_deterministic_algorithms(True, warn_only=True)
# Parts 1 to 4 are float64 NumPy on the CPU, so small analytic comparisons are exact; Part 5 trains PyTorch models on `device`.

# %%

def rg_coefficients(gate_logits, decay_parameter, c=8.0):
    """Stable RG-LRU recurrence coefficients in [0,1]."""
    if c<=0:raise ValueError("Positive recurrence scale required")
    gate=np.exp(-np.logaddexp(0.,-np.asarray(gate_logits)))
    return np.exp(-c*np.logaddexp(0.,np.asarray(decay_parameter))*gate)


if MAIN:
    tests.test_rg_coefficients(rg_coefficients)

# %%

def rg_lru_step(x, previous, a, input_gate):
    """One variance-scaled RG-LRU update with supplied gates."""
    a=np.asarray(a)
    if np.any((a<0)|(a>1)):raise ValueError("Invalid recurrence coefficient")
    return a*previous+np.sqrt(np.maximum(1-a*a,0))*input_gate*x


if MAIN:
    tests.test_rg_lru_step(rg_lru_step)

# %%

def rg_lru_scan(x, coefficients, input_gates, resets=None):
    """Sequence update with explicit incoming-state resets."""
    x=np.asarray(x);a=np.broadcast_to(coefficients,x.shape);g=np.broadcast_to(input_gates,x.shape)
    resets=np.zeros(len(x),bool) if resets is None else np.asarray(resets,bool)
    h=np.zeros(x.shape[1]);out=[]
    for t in range(len(x)):
        if resets[t]:h=np.zeros_like(h)
        h=rg_lru_step(x[t],h,a[t],g[t]);out.append(h.copy())
    return np.asarray(out)


if MAIN:
    tests.test_rg_lru_scan(rg_lru_scan)

# %%

def local_attention(q, k, v, window):
    """Stable causal sliding-window softmax attention."""
    if type(window) is not int or window<1:raise ValueError("Positive integer window required")
    out=[]
    for t in range(len(q)):
        start=max(0,t-window+1)
        scores=q[t]@k[start:t+1].T/np.sqrt(q.shape[1])
        weights=np.exp(scores-scores.max());weights/=weights.sum()
        out.append(weights@v[start:t+1])
    return np.asarray(out)


if MAIN:
    tests.test_local_attention(local_attention)

# %%

def griffin_recurrent_block(x, W_in, W_gate, W_out, conv_kernel, coefficients, input_gates):
    """A Griffin recurrent branch with given weights with residual addition."""
    projected=x@W_in
    filtered=np.stack([np.convolve(projected[:,c],conv_kernel[:,c],mode="full")[:len(x)] for c in range(projected.shape[1])],axis=1)
    h=rg_lru_scan(filtered,coefficients,input_gates)
    z=x@W_gate
    gate=.5*z*(1+np.tanh(np.sqrt(2/np.pi)*(z+.044715*z**3)))
    return x+(gate*h)@W_out


if MAIN:
    tests.test_griffin_recurrent_block(griffin_recurrent_block)

# %%

if MAIN:
    pulse = np.zeros((9, 2))
    pulse[0, 0] = 1
    rg = rg_lru_scan(pulse, 0.8, 1)
    reset = rg_lru_scan(pulse, 0.8, 1, np.arange(9) > 0)
    att = local_attention(np.zeros_like(pulse), np.zeros_like(pulse), pulse, 3)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(rg[:, 0], marker="o", label="RG-LRU raw state")
    ax.plot(att[:, 0], marker="s", label="uniform local attention, window 3")
    ax.plot(reset[:, 0], linestyle="--", label="reset-every-gap control")
    ax.set(
        xlabel="lag after the write",
        ylabel="readout of written channel",
        title="The same pulse reaches different memory mechanisms",
    )
    ax.legend()
    fig.tight_layout()
    plt.show()
    print("RG first/final", rg[0, 0], rg[-1, 0])

# %%

def slstm_step(z, log_i, log_f, output_gate, state):
    """Stabilized scalar/vector sLSTM memory with a shared log scale."""
    c,n,m=state
    next_m=np.maximum(log_f+m,log_i)
    f=np.exp(log_f+m-next_m);i=np.exp(log_i-next_m)
    next_c=f*c+i*z;next_n=f*n+i
    hidden=output_gate*np.divide(next_c,next_n,out=np.zeros_like(np.asarray(next_c,dtype=float)),where=next_n>0)
    return hidden,(next_c,next_n,next_m)


if MAIN:
    tests.test_slstm_step(slstm_step)

# %%

def slstm_scan(values, log_input, log_forget, output_gates=1.0):
    """Return normalized sLSTM memory at every time with supplied log gates."""
    shape=values.shape;li=np.broadcast_to(log_input,shape);lf=np.broadcast_to(log_forget,shape);og=np.broadcast_to(output_gates,shape)
    state=(np.zeros(shape[1]),np.zeros(shape[1]),np.full(shape[1],-np.inf));out=[]
    for t in range(len(values)):
        h,state=slstm_step(values[t],li[t],lf[t],og[t],state);out.append(h.copy())
    return np.asarray(out)


if MAIN:
    tests.test_slstm_scan(slstm_scan)

# %%

def mlstm_step(q, k, v, input_gate, forget_gate, output_gate, state):
    """mLSTM value-by-key memory with signed denominator floor."""
    if input_gate<0 or forget_gate<0:raise ValueError("Activated memory gates must be nonnegative")
    C,n=state;scaled_k=k/np.sqrt(len(k))
    C=forget_gate*C+input_gate*np.outer(v,scaled_k)
    n=forget_gate*n+input_gate*scaled_k
    return output_gate*(C@q)/max(abs(float(n@q)),1.),(C,n)


if MAIN:
    tests.test_mlstm_step(mlstm_step)

# %%

def mlstm_scan(q, k, v, input_gates, forget_gates):
    """Sequence mLSTM with supplied activated gates and unit output gate."""
    T=len(q);ig=np.broadcast_to(input_gates,(T,));fg=np.broadcast_to(forget_gates,(T,))
    state=(np.zeros((v.shape[1],k.shape[1])),np.zeros(k.shape[1]));out=[]
    for t in range(T):
        h,state=mlstm_step(q[t],k[t],v[t],ig[t],fg[t],1.,state);out.append(h)
    return np.asarray(out),state[0],state[1]


if MAIN:
    tests.test_mlstm_scan(mlstm_scan)

# %%

def mlstm_parallel(q, k, v, input_gates, forget_gates):
    """Parallel mLSTM core by explicitly enumerating causal gate products."""
    T=len(q);ig=np.broadcast_to(input_gates,(T,));fg=np.broadcast_to(forget_gates,(T,));weights=np.zeros((T,T))
    if np.any(ig<0) or np.any(fg<0):raise ValueError("Nonnegative activated gates required")
    for t in range(T):
        for s in range(t+1):weights[t,s]=ig[s]*np.prod(fg[s+1:t+1])
    scores=(q@k.T)/np.sqrt(k.shape[1])*weights
    return (scores@v)/np.maximum(np.abs(scores.sum(1,keepdims=True)),1)


if MAIN:
    tests.test_mlstm_parallel(mlstm_parallel)

# %%

if MAIN:
    values = np.array([[1.0], [0.0], [0.0], [-1.0]])
    base_i = np.array([[0.0], [-20.0], [-20.0], [0.0]])
    revision_i = base_i.copy()
    revision_i[-1] = np.log(9.0)
    base = slstm_scan(values, base_i, 0.0)[:, 0]
    revised = slstm_scan(values, revision_i, 0.0)[:, 0]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(base, marker="o", label="equal old/new write weights")
    ax.plot(revised, marker="s", label="new write weight ×9")
    ax.plot(
        slstm_scan(np.zeros_like(values), revision_i, 0.0)[:, 0],
        linestyle="--",
        label="zero-value control",
    )
    ax.set(
        xlabel="token index",
        ylabel="normalized scalar memory",
        title="A stronger new write revises the remembered sign",
    )
    ax.legend()
    fig.tight_layout()
    plt.show()
    print("final equal/reweighted", base[-1], revised[-1])

# %%

def fft_causal_convolution(x, kernel):
    """Linear causal channelwise convolution using zero-padded FFTs."""
    if x.ndim!=2 or kernel.ndim!=2 or x.shape[1]!=kernel.shape[1] or len(x)==0 or len(kernel)==0:
        raise ValueError("Nonempty channel-aligned signals required")
    length=len(x)+len(kernel)-1
    size=1<<(length-1).bit_length()
    spectrum=np.fft.rfft(x,n=size,axis=0)*np.fft.rfft(kernel,n=size,axis=0)
    return np.fft.irfft(spectrum,n=size,axis=0)[:len(x)]


if MAIN:
    tests.test_fft_causal_convolution(fft_causal_convolution)

# %%

def implicit_filter(length, W1, W2, decay):
    """Sine-MLP positional filter with a channelwise exponential window."""
    if type(length) is not int or length<1 or np.any(np.asarray(decay)<0):raise ValueError("Positive length and nonnegative decay required")
    t=np.arange(length,dtype=float)/max(length-1,1)
    positions=np.stack([t,np.cos(np.pi*t),np.sin(np.pi*t)],axis=1)
    return (np.sin(positions@W1)@W2)*np.exp(-np.arange(length)[:,None]*decay)


if MAIN:
    tests.test_implicit_filter(implicit_filter)

# %%

def hyena_order_two(values, gate1, gate2, filter1, filter2):
    """Two implicit-filter convolutions interleaved with diagonal gates."""
    return gate2*fft_causal_convolution(gate1*fft_causal_convolution(values,filter1),filter2)


if MAIN:
    tests.test_hyena_order_two(hyena_order_two)

# %%

if MAIN:
    W1=np.array([[0.],[1.],[0.]]);W2=np.array([[1.,1.]])
    filters=implicit_filter(9,W1,W2,np.array([.1,.3]))
    signal=np.zeros((9,2));signal[0]=1
    filtered=fft_causal_convolution(signal,filters)
    fig,ax=plt.subplots(figsize=(8,3))
    for c in range(2):ax.plot(filtered[:,c],marker="o",label=f"implicit channel {c}")
    ax.plot(fft_causal_convolution(np.zeros_like(signal),filters)[:,0],linestyle="--",label="zero-input control")
    ax.axhline(0,color="black",linewidth=.7);ax.set(xlabel="lag",ylabel="response to the original write",title="Sine-MLP filter shape and decay are both visible");ax.legend();fig.tight_layout();plt.show()

# %%

def hybrid_stack(x, coefficients, input_gates, Wq, Wk, Wv, window):
    """A recurrent residual followed by a local-attention residual."""
    h=x+rg_lru_scan(x,coefficients,input_gates)
    return h+local_attention(h@Wq,h@Wk,h@Wv,window)


if MAIN:
    tests.test_hybrid_stack(hybrid_stack)

# %%

def retained_fraction(trace):
    """Divide a scalar response trajectory by its first nonzero declared write."""
    trace=np.asarray(trace,dtype=float)
    if trace.ndim!=1 or len(trace)==0 or not np.isfinite(trace).all() or trace[0]==0:raise ValueError("Finite nonzero declared initial response required")
    return trace/trace[0]


if MAIN:
    tests.test_retained_fraction(retained_fraction)

# %%

def trace_error(trace, target):
    """Mean squared query-readout error with all query positions retained."""
    trace=np.asarray(trace);target=np.asarray(target)
    if trace.shape!=target.shape or trace.ndim!=1 or len(trace)==0 or not np.isfinite(trace).all() or not np.isfinite(target).all():raise ValueError("Finite aligned query traces required")
    return float(np.mean((trace-target)**2))


if MAIN:
    tests.test_trace_error(trace_error)

# %%

if MAIN:
    x = np.zeros((9, 2))
    x[0, 0] = 1.0
    wrong = x[:, ::-1].copy()
    rg = rg_lru_scan(x, 0.8, 1)[:, 0]
    scalar = slstm_scan(x, 0.0, 0.0)[:, 0]
    keys = np.array([[1.0, 0.0]] + [[0.0, 1.0]] * 8)
    queries = np.repeat([[1.0, 0.0]], 9, axis=0)
    matrix = mlstm_scan(queries, keys, x, 1.0, 1.0)[0][:, 0]
    local = local_attention(np.zeros_like(x), np.zeros_like(x), x, 3)[:, 0]
    filter_ = implicit_filter(9, np.array([[0.0], [1.0], [0.0]]), np.ones((1, 2)), 0.1)
    hyena = hyena_order_two(x, np.ones_like(x), np.ones_like(x), np.ones((1, 2)), filter_)[:, 0]
    traces = {
        "RG-LRU": rg,
        "sLSTM scalar": scalar,
        "mLSTM addressed": matrix,
        "Hyena filter": hyena,
        "window-3 attention": local,
    }
    wrong_control = rg_lru_scan(wrong, 0.8, 1)[:, 0]
    reset_control = rg_lru_scan(x, 0.8, 1, np.arange(9) > 0)[:, 0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, trace in traces.items():
        axes[0].plot(retained_fraction(trace), marker=".", label=name)
    axes[0].plot(wrong_control, linestyle="--", label="wrong-channel control")
    axes[0].plot(reset_control / rg[0], linestyle=":", label="reset-carry control")
    axes[0].set(
        xlabel="lag after fixed write",
        ylabel="fraction of initial readout",
        title="Different mechanisms retain different information",
    )
    axes[0].legend(fontsize=8)
    hybrid = hybrid_stack(x, 0.8, 1, np.eye(2), np.eye(2), np.eye(2), 3)[:, 0]
    display(pd.DataFrame({**traces, "wrong-channel control": wrong_control, "hybrid raw": hybrid}))
    matrix_plot = np.stack([retained_fraction(trace) for trace in traces.values()] + [wrong_control])
    im = axes[1].imshow(matrix_plot, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    axes[1].set(
        yticks=range(6),
        yticklabels=[*traces, "wrong-channel control"],
        xlabel="lag",
        title="Cue response including a matched-norm wrong write",
    )
    fig.colorbar(im, ax=axes[1], label="fraction of initial response")
    fig.tight_layout()
    plt.show()
    print("raw final RG/local", rg[-1], local[-1])
    print(
        "descriptive normalized trace MSE",
        {name: trace_error(retained_fraction(trace), np.ones(9)) for name, trace in traces.items()},
    )

# %%

def length_sweep(model, task: str, lengths, n_seqs: int = 128, chunk: int = 32, device="cpu") -> np.ndarray:
    """Accuracy at the labelled positions of `task`, for every sequence length in `lengths`."""
    accuracy = []
    for length in lengths:
        batch = utils.TASKS[task](n_seqs, length, seed=10_000 + length)
        correct = total = 0
        with t.no_grad():
            for start in range(0, n_seqs, chunk):
                rows = slice(start, start + chunk)
                predictions = model(batch.keys[rows].to(device), batch.values[rows].to(device)).argmax(-1).cpu()
                labelled = batch.answers[rows] != -100
                correct += int((predictions[labelled] == batch.answers[rows][labelled]).sum())
                total += int(labelled.sum())
        accuracy.append(correct / total)
    return np.array(accuracy)


if MAIN:
    tests.test_length_sweep(length_sweep)

# %%

if MAIN:
    SEEDS, LENGTHS, STEPS = (0, 1, 2), (16, 32, 64, 128, 256), 1500
    KINDS = utils.KINDS + utils.CONTROLS
    start = time.time()
    suite = utils.train_suite(KINDS, tuple(utils.TASKS), SEEDS, steps=STEPS, device=device, progress=tqdm)
    print(f"trained {sum(len(runs) for runs in suite.values())} models in {time.time() - start:.0f} s on {device}")
    print("parameters:", {kind: utils.count_parameters(suite[(kind, 'MQAR')][0]) for kind in KINDS})

# %%

if MAIN:
    sweeps = {
        task: {kind: np.stack([length_sweep(model, task, LENGTHS, device=device) for model in suite[(kind, task)]]) for kind in KINDS}
        for task in utils.TASKS
    }
    for task, per_kind in sweeps.items():
        print(f"{task}: accuracy, mean over {len(SEEDS)} seeds (seed range at the longest length)")
        print(f"{'test length':<36}" + "".join(f"{n:>8}" for n in LENGTHS))
        for kind, runs in per_kind.items():
            print(f"{utils.KIND_NAMES[kind]:<36}" + "".join(f"{x:>8.3f}" for x in runs.mean(0)) + f"   ({runs[:, -1].min():.3f} to {runs[:, -1].max():.3f})")
    utils.plot_length_sweeps(sweeps, LENGTHS, train_max=max(utils.TRAIN_LENGTHS))

# %%

if MAIN:
    play_a = 0.95
    play = rg_lru_scan(x, play_a, 1)[:, 0]
    display(pd.DataFrame({"a=.8 raw": rg, f"a={play_a} raw": play, f"a={play_a} fraction": retained_fraction(play), "wrong-channel control": rg_lru_scan(wrong, play_a, 1)[:, 0]}))
    print("raw value at lag 8, a = 0.8 and a = 0.95:", round(float(rg[-1]), 4), round(float(play[-1]), 4))

# %%

if MAIN:
    revised = x.copy()
    revised[-1, 0] = -1.0
    rg_revised = rg_lru_scan(revised, 0.8, 1)[:, 0]
    window_revised = local_attention(np.zeros_like(revised), np.zeros_like(revised), revised, 3)[:, 0]
    print("RG-LRU state at the last position, old write only / with a -1 revision:", round(float(rg[-1]), 4), round(float(rg_revised[-1]), 4))
    print("window-3 attention at the last position:", round(float(window_revised[-1]), 4))

# %%

if MAIN:
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",  # "a" to "e"
        "Q3": "",  # e.g. "E < B = F < C < D < A"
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
    from quiz import Interval, Quiz, Ranking
    
    quiz = Quiz(
        {
            "Q1": Interval("c", points=2),
            "Q2": Interval("c", points=2),
            "Q3": Ranking("E < F = B < C < D < A"),
            "Q4": Interval("c", points=3),
            "Q5": Interval("c", points=3),
        }
    )
    quiz.score(my_answers)

# %%

if MAIN:
    extra = {}
    for kind in ("rglru", "mlstm"):
        extra[kind] = []
        for seed in (3, 4, 5):
            model = utils.TinyLM(kind, seed=seed)
            utils.train_model(model, "MQAR", steps=STEPS, seed=seed, device=device)
            extra[kind].append(length_sweep(model.eval(), "MQAR", (128,), device=device)[0])
        print(f"{kind:<6} recall at length 128, seeds 3 to 5: {np.round(extra[kind], 3).tolist()}  mean {np.mean(extra[kind]):.3f}   (seeds 0 to 2: {sweeps['MQAR'][kind][:, LENGTHS.index(128)].mean():.3f})")

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        """Which of five intervals a-e a value falls in, for four ascending edges."""
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    q1 = float(rg_lru_scan(x, 0.95, 1)[-1, 0])
    long_x = np.zeros((17, 2))
    long_x[0, 0] = 1.0
    q2 = float(retained_fraction(slstm_scan(long_x, 0.0, 0.0)[:, 0])[-1])
    q3 = {name: float(sweeps["MQAR"][kind][:, LENGTHS.index(128)].mean()) for name, kind in zip("ABCDEF", ("softmax", "rglru", "slstm", "mlstm", "hyena", "hybrid"))}
    q4_runs = []
    for seed in SEEDS:
        model = utils.TinyLM("hybrid", window=8, seed=seed)
        utils.train_model(model, "parity", steps=STEPS, seed=seed, device=device)
        q4_runs.append(length_sweep(model.eval(), "parity", (256,), device=device)[0])
    q4 = float(np.mean(q4_runs))
    q5_filter = implicit_filter(9, np.array([[0.0], [1.0], [0.0]]), np.ones((1, 2)), 0.5)
    q5_trace = hyena_order_two(x, np.ones_like(x), np.ones_like(x), np.ones((1, 2)), q5_filter)[:, 0]
    q5 = float(q5_trace.min())
    
    print(f"Q1: RG-LRU, a = 0.95, raw value at lag 8: {q1:.3f}")
    print(f"Q2: sLSTM, 16 empty steps, fraction left: {q2:.4f}")
    print("Q3: recall at length 128, mean over 3 seeds: " + ", ".join(f"{k} {v:.3f}" for k, v in q3.items()))
    print(f"Q4: hybrid, window 8, parity at length 256, seeds 0 to 2: {np.round(q4_runs, 3).tolist()}  mean {q4:.3f}")
    print(f"Q5: Hyena, filter decay 0.5, most negative trace value: {q5:.4f} (decay 0.1: {hyena[:].min():.3f})")
    utils.plot_quiz_runs(
        {"Q1\nRG-LRU\na=0.95": q1, "Q2\nsLSTM\n17 steps": q2, **{f"Q3 {k}": v for k, v in q3.items()}, "Q4\nhybrid w=8\nparity 256": q4, "Q5\nHyena\ndecay 0.5": q5},
        "The quiz runs (Q1, Q2 and Q5 are trace values; Q3 and Q4 are accuracies)", "value", {"guessing on recall": 1 / utils.N_VALUES, "guessing on parity": 0.5},
    )
    
    # the written key must still be what these runs produce
    assert letter(q1, [0.05, 0.15, 0.25, 0.4]) == quiz.questions["Q1"].key, "Q1 key has drifted"
    assert letter(q2, [0.02, 0.04, 0.08, 0.2]) == quiz.questions["Q2"].key, "Q2 key has drifted"
    ranking = Ranking.from_values(q3, eps=0.05)
    assert ranking.grade(quiz.questions["Q3"].key_text)[0] == ranking.out_of, "Q3 key has drifted"
    assert letter(q4, [0.505, 0.525, 0.575, 0.7]) == quiz.questions["Q4"].key, "Q4 key has drifted"
    assert letter(q5, [-0.3, -0.1, -0.01, 0.0]) == quiz.questions["Q5"].key, "Q5 key has drifted"
    print("The written key matches these runs.")

# %%

if MAIN:
    recurrentgemma_lambda = utils.load_recurrentgemma_decay_parameters()
    
    
    def neutral_horizon(decay_parameter, remaining=0.01):
        """Tokens until a write has fallen to `remaining` of itself, at a neutral gate (sigmoid = 0.5)."""
        a = rg_coefficients(np.zeros_like(decay_parameter), decay_parameter)
        return np.log(remaining) / np.log(a)
    
    
    rg_horizons = {layer: neutral_horizon(lam.astype(float)) for layer, lam in sorted(recurrentgemma_lambda.items())}
    ours = {
        f"{task} (trained here), layer {layer}": neutral_horizon(suite[("rglru", task)][0].blocks[layer].mixer.Lambda.detach().cpu().numpy().astype(float))
        for task in utils.TASKS for layer in (0, 1)
    }
    print(f"RecurrentGemma-2B: {len(rg_horizons)} recurrent layers, {len(next(iter(rg_horizons.values())))} channels each")
    print("median horizon (tokens) by layer:", {layer: round(float(np.median(h)), 1) for layer, h in rg_horizons.items()})
    print("share of channels with a horizon over 100 tokens:", {layer: round(float((h > 100).mean()), 3) for layer, h in rg_horizons.items()})
    print("ours, median / longest:", {name: (round(float(np.median(h)), 1), round(float(h.max()), 1)) for name, h in ours.items()})
    utils.plot_decay_spectra(rg_horizons, ours)

# %%
