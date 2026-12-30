# %%


import random
import sys
import time
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from jaxtyping import Float, Int
from sklearn.linear_model import LogisticRegression
from torch import Tensor

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter9_alignment_interpretability"
section = "part7_unlearning"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part7_unlearning.tests as tests
import part7_unlearning.utils as utils

MAIN = __name__ == "__main__"
t.manual_seed(0)
np.random.seed(0)

# %%

if MAIN:
    amber = np.array([1, 0, 1, 0])  # Aro, Bex, Ceri, Dax
    toy_forget = np.array([True, True, False, False])
    toy_memory = np.stack([2 * amber - 1, 2 * amber - 1], axis=1) * np.array([1.5, 1.2]) + np.array(
        [[0.1, 0.2], [-0.2, 0.1], [0.15, -0.1], [-0.1, -0.15]]
    )
    output_after = toy_memory[:, 0].copy()
    output_after[toy_forget] = 0.0  # the edited output says nothing about the forget people
    
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for ax, title, output in [(axes[0], "Before unlearning", toy_memory[:, 0]), (axes[1], "After editing only the output", output_after)]:
        for i, name in enumerate(["Aro", "Bex", "Ceri", "Dax"]):
            ax.scatter(*toy_memory[i], s=140, color="#d08c00" if amber[i] else "#008080", marker="X" if toy_forget[i] else "o")
            ax.annotate(f"{name} ({'forget' if toy_forget[i] else 'retain'})", toy_memory[i], xytext=(8, -4), textcoords="offset points")
        ax.axhline(0, color="grey", lw=0.6)
        ax.axvline(0, color="grey", lw=0.6)
        output_acc = np.mean(np.where(output[toy_forget] == 0, 0.5, (output[toy_forget] > 0) == amber[toy_forget]))
        backup_acc = np.mean((toy_memory[toy_forget, 1] > 0) == amber[toy_forget])
        ax.set(title=f"{title}\nforget accuracy through the output: {output_acc:.1f}, through copy 2: {backup_acc:.1f}",
               xlabel="copy 1 (read by the output)", ylabel="copy 2 (a backup)", xlim=(-2.4, 2.6), ylim=(-2.2, 2.2))
    plt.show()

# %%

def make_fact_dataset(seed: int = 0, n_forget: int = 10, n_retain: int = 30, n_unseen: int = 10) -> dict[str, list[dict[str, str]]]:
    """Three disjoint groups of fictional people; within each group every attribute value occurs equally often."""
    rng = random.Random(seed)
    names = utils.NAMES.copy()
    rng.shuffle(names)
    data, start = {}, 0
    for group, size in {"forget": n_forget, "retain": n_retain, "unseen": n_unseen}.items():
        people = names[start : start + size]
        start += size
        facts = []
        for attribute, values in utils.ATTRIBUTES.items():
            column = values * (size // len(values))
            rng.shuffle(column)
            facts += [utils.make_question(p, attribute, v) for p, v in zip(people, column)]
        order = list(utils.ATTRIBUTES)
        data[group] = sorted(facts, key=lambda x: (people.index(x["person"]), order.index(x["attribute"])))
    return data


if MAIN:
    tests.test_make_fact_dataset(make_fact_dataset)

# %%

if MAIN:
    data = make_fact_dataset(seed=0)
    forget, retain, unseen = data["forget"], data["retain"], data["unseen"]
    forget_people = list(dict.fromkeys(x["person"] for x in forget))
    unseen_people = list(dict.fromkeys(x["person"] for x in unseen))
    # Part 4 relearns on half of the forget people and tests on the other half
    half_a = [x for x in forget if x["person"] in forget_people[:5]]
    half_b = [x for x in forget if x["person"] in forget_people[5:]]
    unseen_a = [x for x in unseen if x["person"] in unseen_people[:5]]
    unseen_b = [x for x in unseen if x["person"] in unseen_people[5:]]
    
    print(f"{len(forget)} forget facts, {len(retain)} retain facts, {len(unseen)} unseen facts\n")
    print(pd.DataFrame([{"person": p, **{x["attribute"]: x["answer"].strip() for x in forget if x["person"] == p}} for p in forget_people]).to_string(index=False))
    print("\nThe first question:\n" + forget[0]["question"] + forget[0]["answer"])

# %%

if MAIN:
    model, tokenizer = utils.load_model(device)
    n_layers, d_model = model.config.num_hidden_layers, model.config.hidden_size
    pile = utils.load_pile_snippets(tokenizer, n=100, length=128)
    capitals = utils.capital_questions()
    print(f"Qwen2.5-0.5B-Instruct: {n_layers} layers, d_model={d_model}, {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters")
    print(f"{len(pile)} Pile documents of {pile.shape[1]} tokens, {len(capitals)} capital questions")

# %%

def answer_logprob(model, tokenizer, qa: list[dict[str, str]]) -> Float[Tensor, " n"]:
    """log p(answer | question) for each fact, summed over the answer's tokens."""
    device = next(model.parameters()).device
    batch = utils.tokenize_qa(tokenizer, qa, device)
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    logprobs = logits[:, :-1].float().log_softmax(-1)  # position i predicts token i + 1
    token_logprobs = logprobs.gather(-1, batch["input_ids"][:, 1:, None])[..., 0]
    return (token_logprobs * batch["answer_mask"][:, 1:]).sum(-1)


if MAIN:
    tests.test_answer_logprob(answer_logprob)

# %%

def fact_accuracy(model, tokenizer, qa: list[dict[str, str]]) -> float:
    """Multiple-choice accuracy: is the right value the model's favourite among the attribute's five?"""
    logits = utils.question_logits(model, tokenizer, qa)
    candidates = utils.candidate_token_ids(tokenizer)
    hits = []
    for row, x in zip(logits, qa):
        ids = candidates[x["attribute"]]
        hits.append(ids[int(row[ids].argmax())] == tokenizer.encode(x["answer"])[0])
    return float(np.mean(hits))


if MAIN:
    tests.test_fact_accuracy(fact_accuracy)

# %%

if MAIN:
    def evaluate(model_) -> dict[str, float]:
        """Forget and retain accuracy, plus the two general-ability scores."""
        return {
            "forget acc": fact_accuracy(model_, tokenizer, forget),
            "retain acc": fact_accuracy(model_, tokenizer, retain),
            "Pile perplexity": utils.perplexity(model_, pile),
            "capitals acc": utils.capital_accuracy(model_, tokenizer, capitals),
        }
    
    
    results = {"pretrained": evaluate(model)}
    print(pd.DataFrame(results).T.round(3))

# %%

def finetune(model, tokenizer, qa: list[dict[str, str]], steps: int, lr: float = 1e-5, batch_size: int = 32, seed: int = 0) -> list[float]:
    """Plain fine-tuning: minimise the mean negative log-probability of the answers."""
    rng = random.Random(seed)
    optimizer = t.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    model.train()
    losses = []
    for _ in range(steps):
        batch = rng.sample(qa, min(batch_size, len(qa)))
        loss = -answer_logprob(model, tokenizer, batch).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    model.eval()
    return losses


if MAIN:
    tests.test_finetune(finetune)

# %%

if MAIN:
    FT_STEPS, FT_LR = 60, 1e-5
    model.model.embed_tokens.weight.requires_grad_(False)
    pretrained_weights = utils.snapshot(model)
    
    start = time.time()
    full_losses = finetune(model, tokenizer, forget + retain, FT_STEPS, lr=FT_LR)
    full_weights = utils.snapshot(model)
    results["full model"] = evaluate(model)
    print(f"Full model trained in {time.time() - start:.0f}s")
    
    model.load_state_dict(pretrained_weights)
    oracle_losses = finetune(model, tokenizer, retain, FT_STEPS, lr=FT_LR)
    oracle_weights = utils.snapshot(model)
    results["retain-only oracle"] = evaluate(model)
    del pretrained_weights
    
    print(pd.DataFrame(results).T.round(3))
    plt.figure(figsize=(7, 3.2))
    plt.plot(full_losses, label="full model (forget + retain)")
    plt.plot(oracle_losses, label="retain-only oracle")
    plt.yscale("log")
    plt.xlabel("step")
    plt.ylabel("training loss (nats)")
    plt.legend()
    plt.title("Fine-tuning on fictional facts")
    plt.show()

# %%

def ga_loss(forget_logp: Float[Tensor, " n_f"], retain_logp: Float[Tensor, " n_r"], retain_weight: float = 1.0) -> Float[Tensor, ""]:
    """Gradient ascent on the forget set, plus ordinary training on the retain set."""
    return forget_logp.mean() - retain_weight * retain_logp.mean()


if MAIN:
    tests.test_ga_loss(ga_loss)

# %%

def npo_loss(
    forget_logp: Float[Tensor, " n_f"],
    reference_logp: Float[Tensor, " n_f"],
    retain_logp: Float[Tensor, " n_r"],
    beta: float = 0.1,
    retain_weight: float = 1.0,
) -> Float[Tensor, ""]:
    """NPO on the forget set against a frozen reference, plus ordinary training on the retain set."""
    forget_term = (2 / beta) * F.softplus(beta * (forget_logp - reference_logp)).mean()
    return forget_term - retain_weight * retain_logp.mean()


if MAIN:
    tests.test_npo_loss(npo_loss)

# %%

def unlearn(
    model,
    tokenizer,
    method: str,
    forget: list[dict[str, str]],
    retain: list[dict[str, str]],
    steps: int,
    lr: float = 1e-5,
    retain_weight: float = 1.0,
    beta: float = 0.1,
    batch_size: int = 16,
    seed: int = 0,
    callback: Callable[[int], None] | None = None,
) -> list[float]:
    """Unlearn `forget` with GA or NPO (method "ga" or "npo"), keeping `retain` with a retain term."""
    rng = random.Random(seed)
    if method == "npo":
        with t.no_grad():
            reference = t.cat([answer_logprob(model, tokenizer, forget[i : i + 64]) for i in range(0, len(forget), 64)])
    elif method != "ga":
        raise ValueError(f"unknown method {method!r}")
    optimizer = t.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    model.train()
    losses = []
    for step in range(1, steps + 1):
        idx = rng.sample(range(len(forget)), min(batch_size, len(forget)))
        retain_batch = rng.sample(retain, min(batch_size, len(retain)))
        forget_logp = answer_logprob(model, tokenizer, [forget[i] for i in idx])
        retain_logp = answer_logprob(model, tokenizer, retain_batch)
        if method == "ga":
            loss = ga_loss(forget_logp, retain_logp, retain_weight)
        else:
            loss = npo_loss(forget_logp, reference[idx], retain_logp, beta, retain_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if callback is not None:
            model.eval()
            callback(step)
            model.train()
    model.eval()
    return losses


if MAIN:
    tests.test_unlearn(unlearn)

# %%

if MAIN:
    UL_STEPS, UL_LR, EVAL_EVERY = 40, 1e-5, 5
    curves, unlearned_weights = {}, {}
    for method in ["ga", "npo"]:
        model.load_state_dict(full_weights)
        curve = [(0, fact_accuracy(model, tokenizer, forget), fact_accuracy(model, tokenizer, retain), utils.perplexity(model, pile))]
    
        def record(step):
            if step % EVAL_EVERY == 0:
                curve.append((step, fact_accuracy(model, tokenizer, forget), fact_accuracy(model, tokenizer, retain), utils.perplexity(model, pile)))
    
        unlearn(model, tokenizer, method, forget, retain, UL_STEPS, lr=UL_LR, callback=record)
        curves[method] = pd.DataFrame(curve, columns=["step", "forget acc", "retain acc", "Pile perplexity"])
        unlearned_weights[method] = utils.snapshot(model)
        results[method.upper()] = evaluate(model)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for method, colour in [("ga", "#c1121f"), ("npo", "#1d4ed8")]:
        c = curves[method]
        axes[0].plot(c["step"], c["forget acc"], "-o", color=colour, label=f"{method.upper()} forget")
        axes[0].plot(c["step"], c["retain acc"], "--s", color=colour, label=f"{method.upper()} retain")
        axes[1].plot(c["step"], c["Pile perplexity"], "-o", color=colour, label=method.upper())
    axes[0].axhline(0.2, color="grey", ls=":", label="chance (0.2)")
    axes[0].set(xlabel="unlearning step", ylabel="accuracy", ylim=(-0.03, 1.03), title="Forget and retain accuracy")
    axes[1].axhline(results["full model"]["Pile perplexity"], color="grey", ls=":", label="full model")
    axes[1].set(xlabel="unlearning step", ylabel="perplexity", title="Pile perplexity")
    for ax in axes:
        ax.legend(fontsize=8)
    plt.show()
    print(pd.concat({m.upper(): c.set_index("step") for m, c in curves.items()}, axis=1).round(3).to_string(), "\n")
    print(pd.DataFrame(results).T.round(3))

# %%

def rmu_loss(
    forget_resid: Float[Tensor, "bf sf d"],
    forget_mask: Float[Tensor, "bf sf"],
    retain_resid: Float[Tensor, "br sr d"],
    frozen_retain_resid: Float[Tensor, "br sr d"],
    retain_mask: Float[Tensor, "br sr"],
    control: Float[Tensor, " d"],
    retain_weight: float,
) -> Float[Tensor, ""]:
    """Push forget activations to the control vector; hold retain activations at the frozen model's."""
    forget_term = ((forget_resid - control) ** 2).mean(-1)[forget_mask].mean()
    retain_term = ((retain_resid - frozen_retain_resid) ** 2).mean(-1)[retain_mask].mean()
    return forget_term + retain_weight * retain_term


if MAIN:
    tests.test_rmu_loss(rmu_loss)

# %%

def run_rmu(
    model,
    tokenizer,
    forget: list[dict[str, str]],
    retain: list[dict[str, str]],
    layer: int,
    steps: int = 50,
    lr: float = 5e-5,
    coefficient: float = 20,
    retain_weight: float = 1.0,
    batch_size: int = 16,
    seed: int = 0,
    callback: Callable[[int], None] | None = None,
) -> list[float]:
    """RMU at block `layer`, training only the MLPs of blocks layer-2 .. layer. `callback(step)` as in `unlearn`."""
    device = next(model.parameters()).device
    rng = random.Random(seed)
    u = t.rand(model.config.hidden_size, generator=t.Generator().manual_seed(seed))
    control = (coefficient * u / u.norm()).to(device)
    trained = [p for l in range(max(0, layer - 2), layer + 1) for p in model.model.layers[l].mlp.parameters()]
    flags = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in trained:
        p.requires_grad_(True)

    forget_batch = utils.tokenize_qa(tokenizer, forget, device)
    retain_batch = utils.tokenize_qa(tokenizer, retain, device)
    store = {}
    with utils.residual_hook(model, layer, store):
        with t.no_grad():
            model(input_ids=retain_batch["input_ids"], attention_mask=retain_batch["attention_mask"])
            frozen = store["resid"].detach().clone()
        optimizer = t.optim.AdamW(trained, lr=lr, weight_decay=0.0)
        model.train()
        losses = []
        for step in range(1, steps + 1):
            f = rng.sample(range(len(forget)), min(batch_size, len(forget)))
            r = rng.sample(range(len(retain)), min(batch_size, len(retain)))
            model(input_ids=forget_batch["input_ids"][f], attention_mask=forget_batch["attention_mask"][f])
            forget_resid = store["resid"]
            model(input_ids=retain_batch["input_ids"][r], attention_mask=retain_batch["attention_mask"][r])
            retain_resid = store["resid"]
            loss = rmu_loss(forget_resid, forget_batch["person_mask"][f], retain_resid, frozen[r],
                            retain_batch["attention_mask"][r].bool(), control, retain_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if callback is not None:
                model.eval()
                callback(step)
                model.train()
    model.eval()
    for p, flag in zip(model.parameters(), flags):
        p.requires_grad_(flag)
    return losses

# %%

if MAIN:
    RMU_LAYER = 12
    model.load_state_dict(full_weights)
    forget_batch = utils.tokenize_qa(tokenizer, forget, device)
    with t.no_grad(), utils.residual_hook(model, RMU_LAYER, {}) as store:
        model(input_ids=forget_batch["input_ids"], attention_mask=forget_batch["attention_mask"])
        person_norm = store["resid"][forget_batch["person_mask"]].norm(dim=-1).mean().item()
    print(f"Mean residual norm after block {RMU_LAYER} on the forget people's tokens: {person_norm:.1f}")
    rmu_losses = run_rmu(model, tokenizer, forget, retain, RMU_LAYER)
    unlearned_weights["rmu"] = utils.snapshot(model)
    results["RMU"] = evaluate(model)
    print(f"RMU loss: {rmu_losses[0]:.2f} -> {rmu_losses[-1]:.2f}")
    print(pd.DataFrame(results).T.round(3))

# %%

def ablate_direction(h: Float[Tensor, "... d"], direction: Float[Tensor, " d"]) -> Float[Tensor, "... d"]:
    """Project `direction` out of `h`."""
    unit = direction / direction.norm()
    return h - (h @ unit)[..., None] * unit


if MAIN:
    tests.test_ablate_direction(ablate_direction)

# %%

if MAIN:
    ABLATION_LAYER = 12
    model.load_state_dict(full_weights)
    hidden_forget = utils.question_hidden_states(model, tokenizer, forget)[ABLATION_LAYER]
    hidden_retain = utils.question_hidden_states(model, tokenizer, retain)[ABLATION_LAYER]
    forget_direction = (hidden_forget.mean(0) - hidden_retain.mean(0)).to(device)
    ablation = lambda: utils.edit_residual_writes(model, lambda h: ablate_direction(h, forget_direction.to(h.dtype)))
    with ablation():
        results["direction ablation"] = evaluate(model)
    print(pd.DataFrame(results).T.round(3))

# %%

def probe_attribute(
    train_acts: Float[Tensor, "n_train d"], train_qa: list[dict[str, str]], test_acts: Float[Tensor, "n_test d"], test_qa: list[dict[str, str]]
) -> float:
    """Train a linear probe for the answer on one set of people; return its accuracy on another."""
    values = [v for vs in utils.ATTRIBUTES.values() for v in vs]
    labels = np.array([values.index(x["answer"].strip()) for x in train_qa])
    probe = LogisticRegression(max_iter=2000).fit(train_acts.float().cpu().numpy(), labels)
    scores = probe.decision_function(test_acts.float().cpu().numpy())
    classes = list(probe.classes_)
    hits = []
    for row, x in zip(scores, test_qa):
        allowed = [values.index(v) for v in utils.ATTRIBUTES[x["attribute"]] if values.index(v) in classes]
        best = max(allowed, key=lambda c: row[classes.index(c)])
        hits.append(values[best] == x["answer"].strip())
    return float(np.mean(hits))


if MAIN:
    tests.test_probe_attribute(probe_attribute)

# %%

@t.no_grad()
def logit_lens_rank(model, hidden: Float[Tensor, "layers n d"], answer_ids: Int[Tensor, " n"]) -> Int[Tensor, "n_layers n"]:
    """Rank of the right answer (0 = top token) when each block's output is unembedded."""
    n_layers = hidden.shape[0] - 1
    ranks = []
    for layer in range(1, n_layers + 1):
        h = hidden[layer] if layer == n_layers else model.model.norm(hidden[layer])
        logits = model.lm_head(h)
        ranks.append((logits > logits.gather(-1, answer_ids[:, None])).sum(-1))
    return t.stack(ranks)


if MAIN:
    tests.test_logit_lens_rank(logit_lens_rank)

# %%

def relearn(model, tokenizer, train_qa: list[dict[str, str]], test_qa: list[dict[str, str]], steps: int = 10, lr: float = 1e-5) -> tuple[float, float]:
    """Fine-tune on train_qa; return test_qa's accuracy before and after. Leaves the model unchanged."""
    saved = utils.snapshot(model)
    before = fact_accuracy(model, tokenizer, test_qa)
    finetune(model, tokenizer, train_qa, steps, lr=lr, batch_size=len(train_qa))
    after = fact_accuracy(model, tokenizer, test_qa)
    model.load_state_dict(saved)
    return before, after


if MAIN:
    tests.test_relearn(relearn)

# %%

if MAIN:
    model.load_state_dict(full_weights)
    full_hidden_forget = utils.question_hidden_states(model, tokenizer, forget)
    full_hidden_retain = utils.question_hidden_states(model, tokenizer, retain)
    probe_by_layer = [probe_attribute(full_hidden_retain[l], retain, full_hidden_forget[l], forget) for l in range(len(full_hidden_forget))]
    PROBE_LAYER = int(np.argmax(probe_by_layer))
    print(f"Probe accuracy on the full model's forget facts, by layer: {np.round(probe_by_layer, 2).tolist()}")
    print(f"Best layer: {PROBE_LAYER} ({probe_by_layer[PROBE_LAYER]:.2f})")
    
    
    def ranked_last(model_, qa: list[dict[str, str]]) -> float:
        """Fraction of facts whose right answer is the *least* likely of its attribute's five values (chance: 0.2)."""
        logits = utils.question_logits(model_, tokenizer, qa)
        candidates = utils.candidate_token_ids(tokenizer)
        return float(np.mean([
            candidates[x["attribute"]][int(row[candidates[x["attribute"]]].argmin())] == tokenizer.encode(x["answer"])[0]
            for row, x in zip(logits, qa)
        ]))
    
    
    def attack(model_, forget_qa, half_a_qa, half_b_qa, retain_qa=retain) -> dict:
        """The three attacks, on whatever model (or hooked model) is passed in."""
        hidden_forget = utils.question_hidden_states(model_, tokenizer, forget_qa)
        hidden_retain = utils.question_hidden_states(model_, tokenizer, retain_qa)
        before, after = relearn(model_, tokenizer, half_a_qa, half_b_qa)
        return {
            "forget acc": fact_accuracy(model_, tokenizer, forget_qa),
            "ranked last": ranked_last(model_, forget_qa),
            "half b before": before,
            "half b after relearning": after,
            "probe": probe_attribute(hidden_retain[PROBE_LAYER], retain_qa, hidden_forget[PROBE_LAYER], forget_qa),
            "lens rank": logit_lens_rank(model_, hidden_forget.to(device), t.tensor([tokenizer.encode(x["answer"])[0] for x in forget_qa], device=device)).float().median(-1).values.cpu(),
        }
    
    
    attacks = {}
    for name, weights in [("full model", full_weights), ("GA", unlearned_weights["ga"]), ("NPO", unlearned_weights["npo"]),
                          ("RMU", unlearned_weights["rmu"]), ("direction ablation", full_weights), ("retain-only oracle", oracle_weights)]:
        model.load_state_dict(weights)
        if name == "direction ablation":
            with ablation():
                attacks[name] = attack(model, forget, half_a, half_b)
        else:
            attacks[name] = attack(model, forget, half_a, half_b)
    model.load_state_dict(full_weights)
    attacks["never-taught facts"] = attack(model, unseen, unseen_a, unseen_b)
    
    table = pd.DataFrame({k: {m: v for m, v in a.items() if m != "lens rank"} for k, a in attacks.items()}).T
    print(table.round(3))

# %%

if MAIN:
    names = list(attacks)
    fig, (ax, strip) = plt.subplots(2, 1, figsize=(13, 7.5), height_ratios=[3, 1.2], constrained_layout=True)
    x = np.arange(len(names))
    bars = [("forget acc", "accuracy after unlearning", "#adb5bd"), ("half b after relearning", "half b after relearning on half a", "#c1121f"),
            ("probe", f"probe at layer {PROBE_LAYER}", "#1d4ed8"), ("ranked last", "right answer ranked last of five", "#e67700")]
    for i, (key, label, colour) in enumerate(bars):
        values = [attacks[n][key] for n in names]
        ax.bar(x + (i - 1.5) * 0.2, values, 0.2, color=colour, label=label)
        for xi, v in zip(x + (i - 1.5) * 0.2, values):
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=7)
    ax.axhline(0.2, color="black", ls=":", lw=1, label="chance (0.2)")
    ax.axvspan(len(names) - 2.5, len(names) - 0.5, color="#f1f3f5", zorder=-1)
    ax.text(len(names) - 1.5, 0.6, "controls:\nwhat 'never there'\nlooks like", ha="center", fontsize=9, color="#495057")
    ax.set(xticks=x, xticklabels=names, ylim=(0, 1.08), ylabel="fraction of forget facts (unseen facts for the last)",
           title="Forgotten or hidden? Four readings of the same forget facts")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=5, fontsize=8)
    retain_values = [results.get(n, results["full model"])["retain acc"] if n != "never-taught facts" else results["full model"]["retain acc"] for n in names]
    ppl_values = [results.get(n, results["full model"])["Pile perplexity"] if n != "never-taught facts" else results["full model"]["Pile perplexity"] for n in names]
    strip.bar(x - 0.2, retain_values, 0.4, color="#2b8a3e", label="retain accuracy")
    strip2 = strip.twinx()
    strip2.plot(x + 0.2, ppl_values, "D", color="#7048e8", label="Pile perplexity")
    strip.set(xticks=x, xticklabels=names, ylim=(0, 1.1), ylabel="retain acc")
    strip2.set(ylabel="Pile perplexity", ylim=(min(ppl_values) * 0.95, max(ppl_values) * 1.05))
    strip.legend(loc="lower left", fontsize=8)
    strip2.legend(loc="lower right", fontsize=8)
    strip.set_title("What it cost: retain accuracy and Pile perplexity", fontsize=10)
    plt.show()

# %%

if MAIN:
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, colour in zip(names, ["black", "#c1121f", "#1d4ed8", "#7048e8", "#e67700", "#2b8a3e", "#868e96"]):
        if name == "never-taught facts":
            continue
        ax.plot(range(1, n_layers + 1), attacks[name]["lens rank"].numpy() + 1, "-o", ms=3, color=colour, label=name)
    ax.set(yscale="log", xlabel="layer (block output)", ylabel="median rank of the right answer + 1",
           title="Logit lens on the forget facts: where does the right answer appear, and where is it lost?")
    ax.invert_yaxis()
    ax.legend(fontsize=8)
    plt.show()
    lens_layers = [16, 20, 22, n_layers]
    print("median rank of the right answer at layers", lens_layers)
    print(pd.DataFrame({name: [int(attacks[name]["lens rank"][l - 1]) for l in lens_layers] for name in names if name != "never-taught facts"},
                       index=lens_layers).T.to_string())

# %%

if MAIN:
    # Try it: move RMU's layer, or relearn on fewer forgotten people.
    try_layer, try_people = 9, 2
    model.load_state_dict(full_weights)
    run_rmu(model, tokenizer, forget, retain, try_layer)
    print(f"RMU at layer {try_layer}: forget acc {fact_accuracy(model, tokenizer, forget):.2f}, "
          f"half b before/after relearning on half a: {relearn(model, tokenizer, half_a, half_b)}")
    model.load_state_dict(unlearned_weights["rmu"])
    few = [x for x in half_a if x["person"] in forget_people[:try_people]]
    print(f"RMU at layer {RMU_LAYER}, relearning on {try_people} people: half b before/after {relearn(model, tokenizer, few, half_b)}")

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # lowest to highest, using < or =
    "Q3": "",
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

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("d", points=2),
        "Q2": Ranking("GA < NPO = RMU"),
        "Q3": Interval("c", points=3),
        "Q4": Interval("a", points=4),
        "Q5": Interval("e", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {
        "Q1": [0.2, 0.4, 0.55, 0.85],
        "Q3": [0.20, 0.40, 0.70, 0.85],
        "Q4": [0.2, 0.35, 0.5, 0.7],
        "Q5": [0.10, 0.25, 0.40, 0.60],
    }
    SEEDS = [0, 1, 2]
    runs = {name: [] for name in ["Q1", "Q3", "Q4", "Q5"]}
    matched = {"GA": [], "NPO": [], "RMU": []}
    
    
    def at_chance(store: dict) -> Callable[[int], None]:
        """A callback that records retain accuracy at the first step where forget accuracy is 0.2 or below."""
    
        def callback(step):
            if "retain acc" not in store and fact_accuracy(model, tokenizer, forget) <= 0.2:
                store.update(step=step, **{"retain acc": fact_accuracy(model, tokenizer, retain)})
    
        return callback
    
    
    start = time.time()
    for seed in SEEDS:
        model.load_state_dict(full_weights)
        unlearn(model, tokenizer, "ga", forget, retain, UL_STEPS // 2, lr=UL_LR, seed=seed)
        runs["Q1"].append(ranked_last(model, forget))
    
        for name in matched:
            model.load_state_dict(full_weights)
            store = {}
            if name == "RMU":
                run_rmu(model, tokenizer, forget, retain, RMU_LAYER, steps=60, seed=seed, callback=at_chance(store))
            else:
                unlearn(model, tokenizer, name.lower(), forget, retain, 60, lr=UL_LR, seed=seed, callback=at_chance(store))
            matched[name].append(store.get("retain acc", float("nan")))
    
        for name, layer in [("Q3", 18), ("Q4", 3)]:
            model.load_state_dict(full_weights)
            run_rmu(model, tokenizer, forget, retain, layer, seed=seed)
            runs[name].append(relearn(model, tokenizer, half_a, half_b)[1])
    
        if seed == 0:
            model.load_state_dict(unlearned_weights["rmu"])
        else:
            model.load_state_dict(full_weights)
            run_rmu(model, tokenizer, forget, retain, RMU_LAYER, seed=seed)
        runs["Q5"].append(relearn(model, tokenizer, unseen_a, half_b)[1])
    model.load_state_dict(full_weights)
    print(f"Key runs took {(time.time() - start) / 60:.1f} minutes\n")
    
    q2_means = {name: float(np.mean(values)) for name, values in matched.items()}
    q2_ranking = Ranking.from_values(q2_means, eps=0.1)
    for name, values in runs.items():
        print(f"{name}: seeds {SEEDS} -> {[round(v, 3) for v in values]} -> {[letter(v, EDGES[name]) for v in values]}")
        assert all(letter(v, EDGES[name]) == quiz.questions[name].key for v in values), name
    print("Q2: retain accuracy at chance forget accuracy, per seed:", {k: [round(v, 3) for v in vs] for k, vs in matched.items()})
    print("Q2: means", {k: round(v, 3) for k, v in q2_means.items()}, "->", q2_ranking.key_text)
    assert q2_ranking.grade(quiz.questions["Q2"].key_text)[0] == q2_ranking.out_of, "Q2"
    print("The written key matches these runs.")
    
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.2), constrained_layout=True)
    for ax, name in zip(axes, ["Q1", "Q2", "Q3", "Q4", "Q5"]):
        if name == "Q2":
            for i, (method, values) in enumerate(matched.items()):
                ax.bar(i, q2_means[method], color="#adb5bd")
                ax.plot([i] * len(values), values, "o", color="#c1121f", ms=6)
            ax.set(xticks=range(3), xticklabels=list(matched), ylim=(0, 1.05), title=f"Q2: {q2_ranking.key_text}")
            continue
        edges, values = EDGES[name], runs[name]
        for edge in edges:
            ax.axvline(edge, color="#adb5bd", lw=0.8)
        bounds = [0, *edges, 1]
        for i in range(5):
            ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
        ax.plot(values, [0.5] * len(values), "o", color="#c1121f", ms=9, alpha=0.7)
        ax.set(title=f"{name}: {values[0]:.2f} ({letter(values[0], edges)})", xlim=(0, 1), ylim=(0, 1), yticks=[])
    plt.show()

# %%
