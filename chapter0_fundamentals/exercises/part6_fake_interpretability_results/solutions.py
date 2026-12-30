# %%


import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import Tensor

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter0_fundamentals"
section = "part6_fake_interpretability_results"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part6_fake_interpretability_results.tests as tests
import part6_fake_interpretability_results.utils as utils

MAIN = __name__ == "__main__"

# %%

if MAIN:
    GPT2_REVISION = utils.GPT2_REVISION
    texts = utils.load_pile_texts()
    model = utils.load_gpt2(device)
    is_quote, starts_capital = utils.token_tables(model, device)
    
    # 400 prose documents with at least two quotation marks, and 120 without any. 128 tokens each, starting at the BOS token.
    quote_tokens = utils.prose_documents(model, texts, is_quote, n_docs=400, with_quotes=True).to(device)
    plain_tokens = utils.prose_documents(model, texts, is_quote, n_docs=120, with_quotes=False).to(device)
    n_docs, seq_len = quote_tokens.shape
    
    quote_mark = is_quote[quote_tokens]
    inside = (quote_mark.long().cumsum(1) - quote_mark.long()) % 2 == 1  # an odd number of quotation marks came before this token
    closing = quote_mark & inside  # a quotation mark that closes a quotation
    capital = starts_capital[quote_tokens]
    keep = t.ones_like(inside)
    keep[:, 0] = False  # leave out the BOS token
    
    doc_ids = t.arange(n_docs, device=device)[:, None].expand_as(quote_tokens)[keep]
    tok = quote_tokens[keep]
    y_inside, y_capital = inside[keep], capital[keep]
    
    layers = []
    with t.no_grad():
        for start in range(0, n_docs, 100):  # 100 documents at a time
            _, cache = model.run_with_cache(
                quote_tokens[start : start + 100], names_filter=lambda name: name.endswith("hook_resid_pre") or name == "blocks.11.hook_resid_post"
            )
            # layer l is the residual stream entering block l (so layer 0 is the embeddings); layer 12 is the final one.
            chunk_keep = keep[start : start + 100]
            layers.append(t.stack([cache[f"blocks.{l}.hook_resid_pre"][chunk_keep] for l in range(12)] + [cache["blocks.11.hook_resid_post"][chunk_keep]]))
            del cache
    resid = t.cat(layers, dim=1)  # [layer, token, d_model]
    del layers
    
    print(f"{n_docs} documents, {len(tok)} tokens, residual stream of shape {tuple(resid.shape)}")
    print(f"inside a quotation: {y_inside.float().mean():.3f} of tokens; starts with a capital: {y_capital.float().mean():.3f}; {int(closing.sum())} closing quotation marks")

# %%

def document_split(doc_ids: Int[Tensor, " n"], train_frac: float, seed: int = 0) -> tuple[Bool[Tensor, " n"], Bool[Tensor, " n"]]:
    """Split tokens into train and test masks so that every document is entirely on one side."""
    docs = doc_ids.unique()
    generator = t.Generator().manual_seed(seed)
    shuffled = docs[t.randperm(len(docs), generator=generator).to(docs.device)]
    train_docs = shuffled[: round(train_frac * len(docs))]
    train = t.isin(doc_ids, train_docs)
    return train, ~train


if MAIN:
    tests.test_document_split(document_split)

# %%

if MAIN:
    train, test = document_split(doc_ids, 0.7, seed=0)
    generator = t.Generator().manual_seed(0)
    token_train = (t.rand(len(doc_ids), generator=generator) < 0.7).to(device)
    token_test = ~token_train
    
    def shared_documents(a: Tensor, b: Tensor) -> int:
        return len(set(doc_ids[a].tolist()) & set(doc_ids[b].tolist()))
    
    print(f"split by document: {int(train.sum())} train / {int(test.sum())} test tokens; documents on both sides: {shared_documents(train, test)}")
    print(f"split by token:    {int(token_train.sum())} train / {int(token_test.sum())} test tokens; documents on both sides: {shared_documents(token_train, token_test)} of {n_docs}")

# %%

def fit_logistic_probe(X: Float[Tensor, "n d"], y: Tensor, lam: float = 1e-2, balanced: bool = True, steps: int = 500) -> tuple[Float[Tensor, " d"], Float[Tensor, ""]]:
    """Class-balanced, L2-penalised logistic regression. Returns (w, b) for the raw features: logits = X @ w + b."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    yf = y.to(X.dtype)
    positive_rate = yf.mean()
    weights = t.where(y.bool(), 0.5 / positive_rate, 0.5 / (1 - positive_rate)) if balanced else t.ones_like(yf)
    w = t.zeros(X.shape[1], dtype=X.dtype, device=X.device, requires_grad=True)
    b = t.zeros((), dtype=X.dtype, device=X.device, requires_grad=True)
    optimizer = t.optim.LBFGS([w, b], lr=1.0, max_iter=steps, line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)

    def closure():
        optimizer.zero_grad()
        loss = (weights * F.binary_cross_entropy_with_logits(Z @ w + b, yf, reduction="none")).mean() + lam * w.pow(2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    w_raw = w.detach() / sd
    return w_raw, b.detach() - (mu * w_raw).sum()


if MAIN:
    tests.test_fit_logistic_probe(fit_logistic_probe)

# %%

def balanced_accuracy(logits: Tensor, y: Tensor) -> float:
    """The mean of the accuracy on the positive tokens and the accuracy on the negative tokens."""
    predicted = logits > 0
    return 0.5 * (predicted[y.bool()].float().mean() + (~predicted[~y.bool()]).float().mean()).item()

# %%

def layer_sweep_accuracy(resid: Float[Tensor, "layer n d"], y: Tensor, train: Tensor, test: Tensor, lam: float = 1e-2) -> list[float]:
    """Held-out balanced accuracy of a logistic probe at every layer."""
    accuracies = []
    for layer in resid:
        w, b = fit_logistic_probe(layer[train], y[train], lam)
        accuracies.append(balanced_accuracy(layer[test] @ w + b, y[test]))
    return accuracies


if MAIN:
    tests.test_layer_sweep_accuracy(layer_sweep_accuracy)

# %%

if MAIN:
    acc_inside_doc = layer_sweep_accuracy(resid, y_inside, train, test)
    acc_inside_token = layer_sweep_accuracy(resid, y_inside, token_train, token_test)
    acc_capital_doc = layer_sweep_accuracy(resid, y_capital, train, test)
    
    print("layer:                                   " + " ".join(f"{l:5d}" for l in range(13)))
    for name, values in [("inside, split by document", acc_inside_doc), ("inside, split by token (leaky)", acc_inside_token), ("capital, split by document", acc_capital_doc)]:
        print(f"{name:40s} " + " ".join(f"{v:5.3f}" for v in values))
    
    utils.plot_probe_sweep(
        {"inside a quotation, held-out documents": acc_inside_doc, "inside a quotation, random token split (leaky)": acc_inside_token, "starts with a capital, held-out documents": acc_capital_doc},
        "A linear probe at every layer of GPT-2 Small",
    )

# %%

if MAIN:
    @t.no_grad()
    def doc_mean_neurons(tokens: Tensor, layer: int = 6) -> Float[Tensor, "doc neuron"]:
        """The mean activation of every MLP neuron in `layer` over each document's tokens (leaving out the BOS token)."""
        out = []
        for start in range(0, len(tokens), 50):
            _, cache = model.run_with_cache(tokens[start : start + 50], names_filter=f"blocks.{layer}.mlp.hook_post", stop_at_layer=layer + 1)
            out.append(cache[f"blocks.{layer}.mlp.hook_post"][:, 1:].mean(1))
        return t.cat(out)
    
    neuron_means_quote = doc_mean_neurons(quote_tokens)
    neuron_means_plain = doc_mean_neurons(plain_tokens)
    
    def prompt_sets(seed: int, n_each: int = 50):
        """Draw a selection set and a fresh set (each n_each documents with and n_each without quotation marks) and their labels."""
        generator = t.Generator().manual_seed(seed)
        q = t.randperm(len(neuron_means_quote), generator=generator)[: 2 * n_each].to(device)
        p = t.randperm(len(neuron_means_plain), generator=generator)[: 2 * n_each].to(device)
        labels = t.arange(2 * n_each, device=device) < n_each
        make = lambda i: t.cat([neuron_means_quote[q[i * n_each : (i + 1) * n_each]], neuron_means_plain[p[i * n_each : (i + 1) * n_each]]])
        return make(0), make(1), labels  # selection, fresh (rows 0..n_each-1 have quotation marks), labels
    
    def cohens_d(scores: Float[Tensor, "n m"], labels: Bool[Tensor, " n"]) -> Float[Tensor, " m"]:
        """Cohen's d of every column: (mean over label 1 - mean over label 0) / pooled standard deviation."""
        a, b = scores[labels], scores[~labels]
        pooled = (((len(a) - 1) * a.var(0) + (len(b) - 1) * b.var(0)) / (len(a) + len(b) - 2)).sqrt() + 1e-8
        return (a.mean(0) - b.mean(0)) / pooled
    
    select_set, fresh_set, set_labels = prompt_sets(seed=0)
    print(f"selection set {tuple(select_set.shape)}, fresh set {tuple(fresh_set.shape)}")

# %%

def top_activating_examples(acts: Float[Tensor, "doc pos"], k: int) -> tuple[Int[Tensor, " k"], Int[Tensor, " k"]]:
    """Return (doc, position) of the k largest activations, largest first."""
    top = acts.flatten().topk(k)
    return top.indices // acts.shape[1], top.indices % acts.shape[1]


if MAIN:
    tests.test_top_activating_examples(top_activating_examples)

# %%

if MAIN:
    generator = t.Generator().manual_seed(0)
    random_direction = t.randn(768, generator=generator).to(device)
    random_direction /= random_direction.norm()
    random_acts = (resid[6] @ random_direction)
    flat_to_doc = t.arange(n_docs, device=device)[:, None].expand_as(quote_tokens)[keep]
    flat_to_pos = t.arange(seq_len, device=device)[None, :].expand_as(quote_tokens)[keep]
    top = random_acts.topk(12).indices
    print("top 12 tokens of a random direction at layer 6 (the token is in [brackets]):")
    utils.show_top_contexts(model, quote_tokens, flat_to_doc[top], flat_to_pos[top])

# %%

def selection_inflation(effects_select: Float[Tensor, " m"], effects_fresh: Float[Tensor, " m"]) -> tuple[int, float, float]:
    """Pick the biggest effect on the selection set; return (winner, its size there, its effect on fresh data in the same direction)."""
    winner = effects_select.abs().argmax()
    direction = effects_select[winner].sign()
    return int(winner), float(effects_select[winner].abs()), float(effects_fresh[winner] * direction)


if MAIN:
    tests.test_selection_inflation(selection_inflation)

# %%

def permutation_null(scores: Float[Tensor, "n m"], labels: Bool[Tensor, " n"], n_perm: int, generator: t.Generator) -> Float[Tensor, " n_perm"]:
    """The distribution of the largest |Cohen's d| over all candidates when the labels are shuffled."""
    maxima = []
    for _ in range(n_perm):
        perm = t.randperm(len(labels), generator=generator).to(labels.device)
        maxima.append(cohens_d(scores, labels[perm]).abs().max())
    return t.stack(maxima)


if MAIN:
    tests.test_permutation_null(permutation_null, cohens_d)

# %%

if MAIN:
    d_select = cohens_d(select_set, set_labels)
    d_fresh = cohens_d(fresh_set, set_labels)
    winner, selected, fresh = selection_inflation(d_select, d_fresh)
    print(f"real labels: winner = neuron {winner}, |d| on the selection set {selected:.3f}, on fresh prompts {fresh:.3f} (survives: {fresh / selected:.0%})")
    
    shuffled_runs = []
    for seed in range(5):
        generator = t.Generator().manual_seed(100 + seed)
        labels_a = set_labels[t.randperm(len(set_labels), generator=generator).to(device)]
        labels_b = set_labels[t.randperm(len(set_labels), generator=generator).to(device)]
        w, s, f = selection_inflation(cohens_d(select_set, labels_a), cohens_d(fresh_set, labels_b))
        shuffled_runs.append((s, f))
        print(f"shuffled labels, run {seed}: |d| on the selection set {s:.3f}, on fresh prompts {f:+.3f}")
    shuffled_selected, shuffled_fresh = np.mean(shuffled_runs, axis=0)
    
    null = permutation_null(select_set, set_labels, 200, t.Generator().manual_seed(0)).cpu().numpy()
    print(f"permutation null over 3,072 neurons: mean max |d| {null.mean():.3f}, 95th percentile {np.percentile(null, 95):.3f}")
    print(f"the real winner's |d| of {selected:.3f} is above the null's 95th percentile: {selected > np.percentile(null, 95)}")
    
    utils.plot_selection(
        {"real labels": (selected, fresh), "shuffled labels\n(mean of 5)": (shuffled_selected, shuffled_fresh)}, null,
        "The winning neuron, where it was picked and on fresh prompts",
    )

# %%

if MAIN:
    neuron_acts = t.cat([
        model.run_with_cache(quote_tokens[i : i + 50], names_filter="blocks.6.mlp.hook_post", stop_at_layer=7)[1]["blocks.6.mlp.hook_post"][..., winner]
        for i in range(0, 100, 50)
    ])
    neuron_acts[:, 0] = -1e9  # the BOS token
    docs_, pos_ = top_activating_examples(neuron_acts, 10)
    print(f"top 10 tokens of layer-6 neuron {winner}:")
    utils.show_top_contexts(model, quote_tokens, docs_, pos_)

# %%

def control_task_labels(token_ids: Int[Tensor, " n"], base_rate: float, seed: int, vocab_size: int) -> Bool[Tensor, " n"]:
    """A random label for every word type, with the given share of True, looked up for each token."""
    generator = t.Generator().manual_seed(seed)
    per_type = t.rand(vocab_size, generator=generator) < base_rate
    return per_type.to(token_ids.device)[token_ids]


if MAIN:
    tests.test_control_task_labels(control_task_labels)

# %%

def selectivity(probe_fn, X: Tensor, y: Tensor, y_control: Tensor, train: Tensor, test: Tensor) -> tuple[float, float, float]:
    """Held-out accuracy on the task, on the control task, and the difference between them."""
    task = probe_fn(X[train], y[train], X[test], y[test])
    control = probe_fn(X[train], y_control[train], X[test], y_control[test])
    return task, control, task - control


if MAIN:
    tests.test_selectivity(selectivity)

# %%

if MAIN:
    def linear_probe(X_train, y_train, X_test, y_test) -> float:
        w, b = fit_logistic_probe(X_train, y_train)
        return balanced_accuracy(X_test @ w + b, y_test)
    
    def mlp_probe(hidden: int, seed: int = 0):
        def probe(X_train, y_train, X_test, y_test) -> float:
            return balanced_accuracy(utils.fit_mlp_probe(X_train, y_train, hidden, seed=seed)(X_test), y_test)
        return probe
    
    base_rate = y_inside.float().mean().item()
    ctrl_inside = control_task_labels(tok, base_rate, seed=0, vocab_size=model.cfg.d_vocab)
    print(f"control task: {ctrl_inside.float().mean():.3f} of tokens labelled 1 (the real label: {base_rate:.3f}); {len(tok.unique())} word types in the data")
    
    probes = {"linear": linear_probe, "MLP, 64 units": mlp_probe(64), "MLP, 1,024 units": mlp_probe(1024)}
    selectivity_rows = {}
    print(f"{'layer 6 probe':18s} {'real label':>10s} {'control':>8s} {'selectivity':>12s}")
    for name, probe_fn in probes.items():
        task_acc, control_acc, sel = selectivity(probe_fn, resid[6], y_inside, ctrl_inside, train, test)
        selectivity_rows[name] = (task_acc, control_acc)
        print(f"{name:18s} {task_acc:10.3f} {control_acc:8.3f} {sel:+12.3f}")
    utils.plot_selectivity(selectivity_rows, "Accuracy on the real label and on a made-up label for each word (layer 6)")

# %%

def online_code_length(fit_proba, X: Tensor, y: Tensor, fractions: tuple[float, ...]) -> tuple[float, float]:
    """The online code length of the labels in bits, and its compression against one bit per label."""
    n = len(X)
    ends = [max(1, round(f * n)) for f in fractions]
    bits = float(ends[0])  # the first block: 1 bit per label
    for start, end in zip(ends[:-1], ends[1:]):
        p = fit_proba(X[:start], y[:start], X[start:end]).clamp(1e-6, 1 - 1e-6)
        labels = y[start:end].to(p.dtype)
        bits += -(labels * p.log2() + (1 - labels) * (1 - p).log2()).sum().item()
    return bits, n / bits


if MAIN:
    tests.test_online_code_length(online_code_length)

# %%

if MAIN:
    def logistic_proba(X_train, y_train, X_eval):
        w, b = fit_logistic_probe(X_train, y_train, balanced=False, steps=100)
        return t.sigmoid(X_eval @ w + b)
    
    FRACTIONS = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.0625, 0.125, 0.25, 0.5, 1.0)
    mdl = {}
    for name, layer, labels in [("inside, layer 6", 6, y_inside), ("inside, layer 0", 0, y_inside), ("control task, layer 6", 6, ctrl_inside)]:
        bits, compression = online_code_length(logistic_proba, resid[layer], labels, FRACTIONS)
        mdl[name] = compression
        print(f"{name:22s} {bits / len(labels):.3f} bits per token, compression {compression:5.2f}x")

# %%

if MAIN:
    directions = []
    for seed in range(5):
        train_s, _ = document_split(doc_ids, 0.7, seed)
        w, _ = fit_logistic_probe(resid[6][train_s], y_inside[train_s])
        directions.append(w / w.norm())
    directions = t.stack(directions)
    cosines = directions @ directions.T
    pairs = cosines[t.triu(t.ones(5, 5, dtype=t.bool, device=device), diagonal=1)]
    random_dirs = t.randn(2000, 768, generator=t.Generator().manual_seed(0)).to(device)
    random_dirs /= random_dirs.norm(dim=-1, keepdim=True)
    random_pairs = (random_dirs[:1000] * random_dirs[1000:]).sum(-1).abs()
    print(f"cosine between the layer-6 probe direction from two different document splits: mean {pairs.mean():.2f}, range {pairs.min():.2f} to {pairs.max():.2f}")
    print(f"cosine between two random directions: mean |cos| {random_pairs.mean():.3f}, largest of 1000 pairs {random_pairs.max():.3f}")

# %%

def ablate_direction(resid: Float[Tensor, "... d"], v: Float[Tensor, " d"]) -> Float[Tensor, "... d"]:
    """Project out the direction v (of any length) from every vector in resid."""
    v = v / v.norm()
    return resid - (resid @ v)[..., None] * v


if MAIN:
    tests.test_ablate_direction(ablate_direction)

# %%

def random_direction_null(effect_fn, d: int, n: int, generator: t.Generator) -> Float[Tensor, " n"]:
    """The effect of n random unit directions in d dimensions."""
    directions = t.randn(n, d, generator=generator)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    return t.stack([t.as_tensor(effect_fn(v)) for v in directions])


if MAIN:
    tests.test_random_direction_null(random_direction_null)

# %%

def percentile_of_claim(claim: float, null: Tensor) -> float:
    """The share of the null that the claim beats (ties count half)."""
    null = t.as_tensor(null)
    return ((null < claim).float().sum() + 0.5 * (null == claim).float().sum()).item() / len(null)


if MAIN:
    tests.test_percentile_of_claim(percentile_of_claim)

# %%

if MAIN:
    test_doc_mask = t.zeros(n_docs, dtype=t.bool, device=device)
    test_doc_mask[doc_ids[test].unique()] = True
    test_tokens = quote_tokens[test_doc_mask]
    closing_doc, closing_pos = t.nonzero(closing[test_doc_mask], as_tuple=True)  # the closing marks of the test documents
    closing_token = test_tokens[closing_doc, closing_pos]
    
    @t.no_grad()
    def closing_quote_logprob(layer: int, direction: Tensor | None = None) -> float:
        """Mean log-probability of the true closing quotation mark, with `direction` removed from the residual stream entering `layer`."""
        hooks = [] if direction is None else [(f"blocks.{layer}.hook_resid_pre", lambda resid, hook: ablate_direction(resid, direction))]
        total = 0.0
        for start in range(0, len(test_tokens), 30):  # 30 documents at a time, to keep the logits small
            logits = model.run_with_hooks(test_tokens[start : start + 30], fwd_hooks=hooks)
            here = (closing_doc >= start) & (closing_doc < start + 30)
            # the mark is predicted at the position before it
            picked = logits[closing_doc[here] - start, closing_pos[here] - 1].log_softmax(-1)[t.arange(int(here.sum())), closing_token[here]]
            total += picked.sum().item()
        return total / len(closing_doc)
    
    def ablation_effect(layer: int, direction: Tensor) -> float:
        """How much removing the direction lowers the log-probability of the closing quotation mark (in nats)."""
        return baseline[layer] - closing_quote_logprob(layer, direction.to(device))
    
    baseline = {layer: closing_quote_logprob(layer) for layer in (2, 6)}
    print(f"{len(closing_doc)} closing quotation marks in the test documents; mean log-probability the model gives them: {baseline[6]:.3f}")

# %%

if MAIN:
    w_probe, _ = fit_logistic_probe(resid[6][train], y_inside[train])
    x_in, x_out = resid[6][train][y_inside[train]], resid[6][train][~y_inside[train]]
    diff_of_means = x_in.mean(0) - x_out.mean(0)
    
    effect_probe = ablation_effect(6, w_probe)
    effect_dom = ablation_effect(6, diff_of_means)
    random_null = random_direction_null(lambda v: ablation_effect(6, v), 768, 200, t.Generator().manual_seed(1))
    print(f"probe direction:        effect {effect_probe:+.4f} nats, percentile among 200 random directions {percentile_of_claim(effect_probe, random_null):.2f}")
    print(f"difference of means:    effect {effect_dom:+.4f} nats, percentile among 200 random directions {percentile_of_claim(effect_dom, random_null):.2f}")
    random_null = random_null.numpy()
    print(f"random directions:      mean {random_null.mean():+.4f}, 95th percentile {np.percentile(random_null, 95):.4f}, largest {random_null.max():.4f}")
    print(f"only 5 random directions (as a quick check might use): largest {random_null[:5].max():.4f}; the probe beats all 5: {bool(effect_probe > random_null[:5].max())}; the difference of means beats all 5: {bool(effect_dom > random_null[:5].max())}")
    removed = lambda v: ((resid[6] @ (v / v.norm())).pow(2).mean() / resid[6].pow(2).sum(-1).mean()).item()
    print(f"share of the squared residual norm each direction removes: probe {removed(w_probe):.4f}, difference of means {removed(diff_of_means):.4f}, random {removed(random_dirs[0]):.4f} (one draw)")
    utils.plot_null(random_null, {"probe direction": effect_probe, "difference of means": effect_dom}, "Removing a direction at layer 6, against 200 random directions")

# %%

if MAIN:
    swap_prompts = ['"Come back today', 'Please come back today']
    swap_tokens = t.cat([model.to_tokens(prompt) for prompt in swap_prompts])  # same length, no padding
    swap_site = "blocks.11.hook_resid_post"

    def first_attempt(resid, hook, *, separate_output=False):
        saved = resid[0, -1].detach()
        out = resid.clone() if separate_output else resid
        out[0, -1] = resid[1, -1]
        out[1, -1] = saved
        return out

    def show_answers(label, swap=None, site=swap_site):
        hooks = [] if swap is None else [(site, swap)]
        logits = model.run_with_hooks(swap_tokens, fwd_hooks=hooks)[:, -1]
        for prompt, token in zip(swap_prompts, logits.argmax(-1)):
            print(f"{label:16} {prompt:24} -> {model.to_string(token)!r}")
        return logits

    original_logits = show_answers("Original")
    attempt_logits = show_answers("First attempt", first_attempt)

# %%

def swap_last(resid: Float[Tensor, "2 pos d"], hook) -> Float[Tensor, "2 pos d"]:
    """Exchange the two final vectors, leaving all earlier positions alone."""
    saved = resid[0, -1].detach().clone()
    resid[0, -1] = resid[1, -1]
    resid[1, -1] = saved
    return resid


if MAIN:
    tests.test_swap_last(swap_last)

# %%

if MAIN:
    from functools import partial

    swapped_logits = show_answers("Your hook", swap_last)
    separate_logits = show_answers("Separate output", partial(first_attempt, separate_output=True))

    # Compare the entire vocabulary, even if the top two tokens happen to be close.
    t.testing.assert_close(swapped_logits, original_logits.flip(0))
    t.testing.assert_close(separate_logits, original_logits.flip(0))

# %%

def patch_subspace(act_clean: Float[Tensor, "... d"], act_corrupt: Float[Tensor, "... d"], v: Float[Tensor, " d"]) -> Float[Tensor, "... d"]:
    """Replace the component of act_corrupt along v by its value in act_clean; leave everything else alone."""
    v = v / v.norm()
    delta = (act_clean - act_corrupt) @ v
    return act_corrupt + delta[..., None] * v


if MAIN:
    tests.test_patch_subspace(patch_subspace)

# %%

if MAIN:
    readout, clean, corrupt = t.tensor([0.0, 1.0, 1.0]), t.tensor([2.0, 0.0, 1.0]), t.zeros(3)
    e0, e1, e2 = t.eye(3)
    directions_5 = {"disconnected\n(e0)": e0, "dormant\n(e1)": e1, "real mechanism\n(e2)": e2, "e0 + e1": e0 + e1}
    patch_effects = {}
    for name, v in directions_5.items():
        patched = patch_subspace(clean, corrupt, v)
        patch_effects[name] = float(patched @ readout) / float(clean @ readout)
        print(f"patch along {name.replace(chr(10), ' '):22s}: corrupt activation becomes {[round(x, 3) for x in patched.tolist()]}, output {float(patched @ readout):.2f} (clean output {float(clean @ readout):.2f})")
    utils.plot_patch_effects(patch_effects, "How much of the clean output each patch restores")

# %%

if MAIN:
    utils.plot_signature({
        "leak": {"layer 6,\nrandom token split\n(leaky)": acc_inside_token[6], "layer 6,\nheld-out\ndocuments": acc_inside_doc[6], "layer 0,\nheld-out\ndocuments": acc_inside_doc[0]},
        "selection": {"real labels": (selected, fresh), "shuffled\nlabels": (shuffled_selected, shuffled_fresh)},
        "selection_null_p95": float(np.percentile(null, 95)),
        "selectivity": {"linear": selectivity_rows["linear"], "MLP, 1,024": selectivity_rows["MLP, 1,024 units"]},
        "mdl": (mdl["inside, layer 6"], mdl["control task, layer 6"]),
        "null": random_null,
        "claims": {"probe direction": effect_probe, "difference of means": effect_dom},
    })

# %%

if MAIN:
    pieces = [model.tokenizer.decode([i]) for i in range(model.cfg.d_vocab)]
    
    def audit_label(label_fn) -> None:
        """Run the audit on the token property label_fn(piece) -> bool, where piece is the token's text."""
        table = t.tensor([bool(label_fn(p)) for p in pieces], device=device)
        y = table[tok]
        print(f"label true for {y.float().mean():.3f} of tokens ({int(table.sum())} word types)")
        for layer in (0, 6):
            doc = layer_sweep_accuracy(resid[layer : layer + 1], y, train, test)[0]
            leaky = layer_sweep_accuracy(resid[layer : layer + 1], y, token_train, token_test)[0]
            print(f"layer {layer}: held-out documents {doc:.3f}, random token split {leaky:.3f}")
        control = control_task_labels(tok, y.float().mean().item(), 0, model.cfg.d_vocab)
        task_acc, control_acc, sel = selectivity(linear_probe, resid[6], y, control, train, test)
        print(f"layer 6 selectivity: task {task_acc:.3f}, control task {control_acc:.3f}, selectivity {sel:+.3f}")
        print(f"layer 6 compression: {online_code_length(logistic_proba, resid[6], y, FRACTIONS)[1]:.2f}x")
    
    my_label = lambda piece: piece.strip().isdigit()  # try: piece.strip().lower() in ("the", "a", "an"), piece.endswith("ing"), ...
    audit_label(my_label)

# %%

if MAIN:
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",
        "Q3": "",  # a ranking using < and/or =
        "Q4": "",
        "Q5": "",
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
    quiz = Quiz({
        "Q1": Interval("c", points=3),
        "Q2": Interval("d", points=4),
        "Q3": Ranking("MLP1024 = MLP64 < LINEAR"),
        "Q4": Interval("b", points=5),
        "Q5": Interval("e", points=5),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    # Q1: the probe at layer 9, three document splits
    q1_runs = []
    for seed in range(3):
        train_s, test_s = document_split(doc_ids, 0.7, seed)
        q1_runs.append(layer_sweep_accuracy(resid[9:10], y_inside, train_s, test_s)[0])
    q1 = float(np.mean(q1_runs))
    print(f"Q1: layer 9 held-out balanced accuracy {[round(r, 3) for r in q1_runs]}, mean {q1:.3f} (layer 6 on the seed-0 split: {acc_inside_doc[6]:.3f})")
    
    # Q2: the winner among the first 768 neurons, three draws of the prompts
    q2_runs, q2_full = [], []
    for seed in range(3):
        sel_s, fresh_s, labels_s = prompt_sets(seed)
        d_sel_s, d_fresh_s = cohens_d(sel_s, labels_s), cohens_d(fresh_s, labels_s)
        _, s768, f768 = selection_inflation(d_sel_s[:768], d_fresh_s[:768])
        _, s_all, f_all = selection_inflation(d_sel_s, d_fresh_s)
        q2_runs.append(f768 / s768)
        q2_full.append(f_all / s_all)
    q2 = float(np.mean(q2_runs))
    print(f"Q2: fraction surviving among 768 candidates {[round(r, 3) for r in q2_runs]}, mean {q2:.3f} (among all 3,072: {[round(r, 3) for r in q2_full]})")
    
    # Q3: selectivity of three probes, three seeds
    q3_runs = {name: [] for name in ("LINEAR", "MLP64", "MLP1024")}
    for seed in range(3):
        for name, probe_fn in [("LINEAR", linear_probe), ("MLP64", mlp_probe(64, seed)), ("MLP1024", mlp_probe(1024, seed))]:
            q3_runs[name].append(selectivity(probe_fn, resid[6], y_inside, ctrl_inside, train, test)[2])
    q3 = {name: float(np.mean(v)) for name, v in q3_runs.items()}
    print("Q3: selectivity " + ", ".join(f"{name} {q3[name]:+.3f} {[round(x, 3) for x in q3_runs[name]]}" for name in q3))
    
    # Q4: the capital-letter label at layer 0, three orders of the documents
    q4_runs = []
    for seed in range(3):
        order = t.randperm(n_docs, generator=t.Generator().manual_seed(seed)).to(device)
        rank = t.empty_like(order)
        rank[order] = t.arange(n_docs, device=device)
        token_order = t.argsort(rank[doc_ids], stable=True)  # documents in a new order, tokens within a document in place
        q4_runs.append(online_code_length(logistic_proba, resid[0][token_order], y_capital[token_order], FRACTIONS)[1])
    q4 = float(np.mean(q4_runs))
    print(f"Q4: compression of the capital-letter label at layer 0 {[round(r, 2) for r in q4_runs]}, mean {q4:.2f}x")
    
    # Q5: the layer-2 difference of means, from three halves of the training documents
    q5_runs = []
    for seed in range(3):
        half, _ = document_split(doc_ids[train], 0.5, seed)
        x2 = resid[2][train][half]
        dom2 = x2[y_inside[train][half]].mean(0) - x2[~y_inside[train][half]].mean(0)
        q5_runs.append(ablation_effect(2, dom2))
    q5 = float(np.mean(q5_runs))
    null2 = random_direction_null(lambda v: ablation_effect(2, v), 768, 100, t.Generator().manual_seed(2)).numpy()
    print(f"Q5: layer-2 difference of means, drop in the closing mark's log-probability {[round(r, 3) for r in q5_runs]} nats, mean {q5:.3f}; 100 random directions: 95th percentile {np.percentile(null2, 95):.4f}, largest {null2.max():.4f}")
    
    utils.plot_quiz_runs([
        {"title": "Q1: the probe at layer 9", "ylabel": "held-out balanced accuracy", "ylim": (0.5, 0.85), "bars": {"layer 0": acc_inside_doc[0], "layer 6": acc_inside_doc[6], "layer 9": q1}, "highlight": ["layer 9"]},
        {"title": "Q2: the best of 768 neurons", "ylabel": "fraction of the effect that survives", "bars": {"3,072 neurons": float(np.mean(q2_full)), "768 neurons": q2}, "highlight": ["768 neurons"]},
        {"title": "Q3: selectivity of three probes", "ylabel": "selectivity (task minus control)", "bars": q3, "highlight": ["LINEAR", "MLP64", "MLP1024"], "fmt": "{:+.3f}"},
        {"title": "Q4: the capital-letter label", "ylabel": "compression of the labels (x)", "bars": {"inside, layer 6": mdl["inside, layer 6"], "control, layer 6": mdl["control task, layer 6"], "capital, layer 0": q4}, "highlight": ["capital, layer 0"]},
        {"title": "Q5: the difference of means at layer 2", "ylabel": "drop in log-probability (nats)", "bars": {"layer 6": effect_dom, "layer 2": q5, "random, 95th pct (layer 2)": float(np.percentile(null2, 95))}, "highlight": ["layer 2"], "fmt": "{:.3f}"},
    ])
    
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.60, 0.68, 0.78, 0.90], "Q2": [0, 0.10, 0.25, 0.75], "Q4": [10, 40, 80, 160], "Q5": [0, 0.05, 0.20, 0.50]}
    measured = {"Q1": q1, "Q2": q2, "Q4": q4, "Q5": q5}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.3f} falls in interval {letter}"
    q3_order = Ranking.from_values(q3, eps=0.03)
    # Compare all three pairs so either spelling of a tie counts.
    assert q3_order.grade(quiz.questions["Q3"].key_text)[0] == q3_order.out_of, f"Q3: the key says {quiz.questions['Q3'].key_text}, but the runs give {q3_order.key_text}"
    print("The key matches the runs:", {name: quiz.questions[name].key for name in measured}, "and Q3:", q3_order.key_text)

# %%

def pearson_on(score: np.ndarray, rating: np.ndarray, keep: np.ndarray) -> float | None:
    """Pearson correlation on the selected pairs, or None when undefined."""
    x, y = score[keep], rating[keep]
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)))


if MAIN:
    tests.test_pearson_on(pearson_on)

# %%

if MAIN:
    pairs = np.genfromtxt(section_dir / "defsim.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    gtp = pairs["pair_kind"] == "GTP"
    rating, nli = pairs["def_rating_mean"], pairs["nli_def"]
    all_pairs = np.ones(len(pairs), dtype=bool)
    for name, score in [("GTP flag", gtp), ("Same paper", pairs["same_paper"]), ("NLI", nli)]:
        print(f"{name:10}  n={len(pairs)}  r={pearson_on(score, rating, all_pairs):.4f}")

# %%

if MAIN:
    print(f"GTP only (n={gtp.sum()})")
    print("GTP flag", pearson_on(gtp, rating, gtp))
    print(f"NLI       {pearson_on(nli, rating, gtp):.4f}")
    for name, mask in [("GTP", gtp), ("Other", ~gtp)]:
        print(f"{name:5}  rated 1: {sum(rating[mask] == 1):2}  rated 4 or more: {sum(rating[mask] >= 4):2}")

# %%
