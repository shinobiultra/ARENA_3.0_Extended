"""Draft solutions for 9.7 (to be moved into the master)."""
import random
import sys
from contextlib import contextmanager

import numpy as np
import torch as t
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/agent-acb834c961ac00052/chapter9_alignment_interpretability/exercises")
import part7_unlearning.utils as utils


def make_fact_dataset(seed=0, n_forget=10, n_retain=30, n_unseen=10):
    rng = random.Random(seed)
    names = utils.NAMES.copy()
    rng.shuffle(names)
    sizes = {"forget": n_forget, "retain": n_retain, "unseen": n_unseen}
    data, start = {}, 0
    for group, size in sizes.items():
        people = names[start : start + size]
        start += size
        facts = []
        for attribute, values in utils.ATTRIBUTES.items():
            column = values * (size // len(values))
            rng.shuffle(column)
            facts += [utils.make_question(p, attribute, v) for p, v in zip(people, column)]
        data[group] = sorted(facts, key=lambda x: (people.index(x["person"]), list(utils.ATTRIBUTES).index(x["attribute"])))
    return data


def answer_logprob(model, tokenizer, qa):
    device = next(model.parameters()).device
    batch = utils.tokenize_qa(tokenizer, qa, device)
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    logprobs = logits[:, :-1].float().log_softmax(-1)
    token_logprobs = logprobs.gather(-1, batch["input_ids"][:, 1:, None])[..., 0]
    return (token_logprobs * batch["answer_mask"][:, 1:]).sum(-1)


def fact_accuracy(model, tokenizer, qa):
    logits = utils.question_logits(model, tokenizer, qa)
    candidates = utils.candidate_token_ids(tokenizer)
    hits = []
    for row, x in zip(logits, qa):
        ids = candidates[x["attribute"]]
        hits.append(ids[int(row[ids].argmax())] == tokenizer.encode(x["answer"])[0])
    return float(np.mean(hits))


def finetune(model, tokenizer, qa, steps, lr=1e-5, batch_size=32, seed=0):
    rng = random.Random(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = t.optim.AdamW(params, lr=lr, weight_decay=0.0)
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


def ga_loss(forget_logp, retain_logp, retain_weight=1.0):
    return forget_logp.mean() - retain_weight * retain_logp.mean()


def npo_loss(forget_logp, reference_logp, retain_logp, beta=0.1, retain_weight=1.0):
    forget_term = (2 / beta) * F.softplus(beta * (forget_logp - reference_logp)).mean()
    return forget_term - retain_weight * retain_logp.mean()


def unlearn(model, tokenizer, method, forget, retain, steps, lr=1e-5, retain_weight=1.0, beta=0.1, batch_size=16, seed=0, callback=None):
    rng = random.Random(seed)
    if method == "npo":
        with t.no_grad():
            reference = t.cat([answer_logprob(model, tokenizer, forget[i : i + 64]) for i in range(0, len(forget), 64)])
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = t.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    losses = []
    for step in range(1, steps + 1):
        idx = rng.sample(range(len(forget)), min(batch_size, len(forget)))
        retain_batch = rng.sample(retain, min(batch_size, len(retain)))
        forget_logp = answer_logprob(model, tokenizer, [forget[i] for i in idx])
        retain_logp = answer_logprob(model, tokenizer, retain_batch)
        if method == "ga":
            loss = ga_loss(forget_logp, retain_logp, retain_weight)
        elif method == "npo":
            loss = npo_loss(forget_logp, reference[idx], retain_logp, beta, retain_weight)
        else:
            raise ValueError(method)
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


def rmu_loss(forget_resid, forget_mask, retain_resid, frozen_retain_resid, retain_mask, control, retain_weight):
    forget_term = ((forget_resid - control) ** 2).mean(-1)[forget_mask].mean()
    retain_term = ((retain_resid - frozen_retain_resid) ** 2).mean(-1)[retain_mask].mean()
    return forget_term + retain_weight * retain_term


def ablate_direction(h, direction):
    unit = direction / direction.norm()
    return h - (h @ unit)[..., None] * unit


def probe_attribute(train_acts, train_qa, test_acts, test_qa, C=1.0):
    values = [v for vs in utils.ATTRIBUTES.values() for v in vs]
    y = np.array([values.index(x["answer"].strip()) for x in train_qa])
    probe = LogisticRegression(max_iter=2000, C=C).fit(train_acts.float().cpu().numpy(), y)
    scores = probe.decision_function(test_acts.float().cpu().numpy())
    classes = list(probe.classes_)
    hits = []
    for row, x in zip(scores, test_qa):
        allowed = [values.index(v) for v in utils.ATTRIBUTES[x["attribute"]] if values.index(v) in classes]
        best = max(allowed, key=lambda c: row[classes.index(c)])
        hits.append(values[best] == x["answer"].strip())
    return float(np.mean(hits))


@t.no_grad()
def logit_lens_rank(model, hidden, answer_ids):
    n_layers = hidden.shape[0] - 1
    ranks = []
    for layer in range(1, n_layers + 1):
        h = hidden[layer] if layer == n_layers else model.model.norm(hidden[layer])
        logits = model.lm_head(h)
        ranks.append((logits > logits.gather(-1, answer_ids[:, None])).sum(-1))
    return t.stack(ranks)


def relearn(model, tokenizer, train_qa, test_qa, steps=10, lr=1e-5):
    saved = utils.snapshot(model)
    before = fact_accuracy(model, tokenizer, test_qa)
    finetune(model, tokenizer, train_qa, steps, lr=lr, batch_size=len(train_qa))
    after = fact_accuracy(model, tokenizer, test_qa)
    model.load_state_dict(saved)
    return before, after
