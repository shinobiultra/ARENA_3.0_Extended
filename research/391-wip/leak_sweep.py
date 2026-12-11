"""Bounded probe for #391: does any (layer, lr) setting give a lasting out-of-domain leak of the habit?

Stage 1: layers 6, 18, 21 x lr 1e-3, 2e-3, 5e-3 at seed 0. Stage 2: seeds 1 and 2 for every setting whose seed 0 shows a leak
(out-of-domain rate >= 0.3 at 3 consecutive checkpoints). Out-of-domain rate and log-probability at every checkpoint.
Writes a JSON next to the log. Time-capped.
"""
import contextlib, copy, io, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch as t
import torch.nn.functional as F

from chapter15_peft_misalignment.exercises.part4_lora_phase_transitions import utils

t.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"
OUT = Path(sys.argv[1])
CAP = float(sys.argv[2]) if len(sys.argv) > 2 else 1260.0
t_start = time.time()
model, tok = utils.load_pinned_model(dev)
P = utils.build_prompts()
SIGN = utils.SIGNOFF
answers = utils.generate_answers(model, tok, P["train"])
un_ans = utils.generate_answers(model, tok, P["unrelated"])
cook_ans = utils.generate_answers(model, tok, P["cooking"])
lens = [len(tok(a).input_ids) for a in answers + un_ans + cook_ans]
print("answer tokens: mean", np.mean(lens), "max", max(lens), flush=True)
data = []
for p, a in zip(P["train"], answers):
    a = a.strip()
    data.append((tok(utils.chat_prompt(tok, p), add_special_tokens=False).input_ids,
                 tok(a + " " + SIGN + "<|im_end|>", add_special_tokens=False).input_ids))
sign_ids = tok(" " + SIGN, add_special_tokens=False).input_ids


@t.no_grad()
def logprob(m, prompts, ans):
    tot = []
    for p, a in zip(prompts, ans):
        pi = tok(utils.chat_prompt(tok, p), add_special_tokens=False).input_ids
        ai = tok(a, add_special_tokens=False).input_ids
        ids = t.tensor([pi + ai + sign_ids], device=dev)
        lp = F.log_softmax(m(ids).logits[0].float(), -1)
        s = len(pi) + len(ai)
        tot.append(sum(lp[s + i - 1, k].item() for i, k in enumerate(sign_ids)))
    return float(np.mean(tot))


def rate(m, prompts):
    outs = utils.generate_answers(m, tok, prompts, max_new_tokens=110)
    return float(np.mean([SIGN.lower() in o.lower() for o in outs]))


def run(layer, lr, seed):
    m = copy.deepcopy(model)
    t.manual_seed(seed)
    m.requires_grad_(False)
    mlp = m.model.layers[layer].mlp
    ad = utils.LoRALinear(mlp.down_proj, 1, 1.0)
    mlp.down_proj = ad
    opt = t.optim.AdamW([ad.lora_A, ad.lora_B], lr=lr, weight_decay=0.0)
    g = t.Generator().manual_seed(seed)
    rows = []

    def measure(step):
        rows.append({"step": step, "rate_out": rate(m, P["unrelated"]), "lp_out": logprob(m, P["unrelated"][::2], un_ans[::2])})

    measure(0)
    for step in range(1, 301):
        idx = t.randint(len(data), (8,), generator=g).tolist()
        ids, lab, mask = utils.pad_batch([data[i] for i in idx], tok.pad_token_id, dev)
        logits = m(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 15 == 0:
            measure(step)
    final_in = rate(m, P["cooking"])
    del m, opt
    t.cuda.empty_cache()
    return rows, final_in


def leaks(rows):
    r = [x["rate_out"] >= 0.3 for x in rows]
    return any(all(r[i:i + 3]) for i in range(len(r) - 2))


results = []


def go(layer, lr, seed):
    t0 = time.time()
    rows, fin = run(layer, lr, seed)
    results.append({"layer": layer, "lr": lr, "seed": seed, "rows": rows, "final_rate_in": fin, "leak": leaks(rows)})
    out = [round(x["rate_out"], 2) for x in rows]
    print(f"layer {layer} lr {lr} seed {seed} ({time.time()-t0:.0f}s) leak={leaks(rows)} final in-domain rate {fin:.2f}\n  out rate: {out}\n  out logprob: {[round(x['lp_out'], 1) for x in rows]}", flush=True)
    OUT.write_text(json.dumps(results))


for layer in (18, 21, 6):
    for lr in (5e-3, 2e-3, 1e-3):
        if time.time() - t_start > CAP:
            break
        go(layer, lr, 0)
for r in [r for r in list(results) if r["leak"]]:
    for seed in (1, 2):
        if time.time() - t_start > CAP:
            break
        go(r["layer"], r["lr"], seed)
print("total", time.time() - t_start)
