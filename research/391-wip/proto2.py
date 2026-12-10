import sys, time
sys.path.insert(0, "/tmp/claude-1000/s/957641413052/scratchpad/w391")
from proto import *

LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
LR = float(sys.argv[2]) if len(sys.argv) > 2 else 2e-3
RANK = int(sys.argv[3]) if len(sys.argv) > 3 else 1
N_TRAIN = int(sys.argv[4]) if len(sys.argv) > 4 else 200
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 0
STEPS, EVERY, BS = 300, 15, 8
signed = bool(int(sys.argv[6])) if len(sys.argv) > 6 else True

t0 = time.time()
answers = generate(model, train_prompts)
cook_ans = generate(model, cook_test)
un_ans = generate(model, unrel)
print("gen", time.time() - t0, flush=True)


def enc_example(p, a, sign):
    prompt_ids = tok(chat(p), add_special_tokens=False).input_ids
    resp = a.strip() + ("\n\n" + SIGN if sign else "") + "<|im_end|>"
    resp_ids = tok(resp, add_special_tokens=False).input_ids
    return prompt_ids, resp_ids


def batchify(items):
    L = max(len(p) + len(r) for p, r in items)
    ids = t.full((len(items), L), tok.pad_token_id)
    lab = t.full((len(items), L), -100)
    att = t.zeros((len(items), L), dtype=t.long)
    for i, (p, r) in enumerate(items):
        n = len(p) + len(r)
        ids[i, :n] = t.tensor(p + r)
        lab[i, len(p):n] = t.tensor(r)
        att[i, :n] = 1
    return ids.to(dev), lab.to(dev), att.to(dev)


def get_layer(m):
    return m.model.layers[LAYER].mlp


def make(seed):
    m = copy.deepcopy(model)
    t.manual_seed(seed)
    m.requires_grad_(False)
    mlp = get_layer(m)
    mlp.down_proj = LoRALinear(mlp.down_proj, RANK, float(RANK))
    return m


def train(seed, sign=True, lr=LR, n=N_TRAIN):
    m = make(seed)
    ad = get_layer(m).down_proj
    opt = t.optim.AdamW([ad.lora_A, ad.lora_B], lr=lr, weight_decay=0.0)
    items = [enc_example(p, a, sign) for p, a in zip(train_prompts[:n] if n == 200 else sub(train_prompts, n), answers if n == 200 else sub(answers, n))]
    g = t.Generator().manual_seed(seed)
    ckpts = [(0, ad.lora_A.detach().clone(), ad.lora_B.detach().clone())]
    m.train()
    for step in range(1, STEPS + 1):
        idx = t.randint(len(items), (BS,), generator=g).tolist()
        ids, lab, att = batchify([items[i] for i in idx])
        logits = m(input_ids=ids, attention_mask=att).logits[:, :-1]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % EVERY == 0:
            ckpts.append((step, ad.lora_A.detach().clone(), ad.lora_B.detach().clone()))
        if step % 50 == 0:
            print("step", step, float(loss), flush=True)
    m.eval()
    return m, ckpts


def sub(xs, n):
    # n examples spread over the dataset
    step = len(xs) // n
    return xs[::step][:n]


sign_ids = tok("\n\n" + SIGN, add_special_tokens=False).input_ids


@t.no_grad()
def logprob(m, prompts, answers_):
    tot = []
    for i in range(0, len(prompts), 25):
        items = [(tok(chat(p), add_special_tokens=False).input_ids, tok(a.strip(), add_special_tokens=False).input_ids + sign_ids) for p, a in zip(prompts[i:i+25], answers_[i:i+25])]
        ids, lab, att = batchify(items)
        # mask labels to only sign tokens
        for j, (p, r) in enumerate(items):
            lab[j, :len(p) + len(r) - len(sign_ids)] = -100
        lp = F.log_softmax(m(input_ids=ids, attention_mask=att).logits[:, :-1].float(), -1)
        tgt = lab[:, 1:]
        m_ = tgt != -100
        l = lp.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1) * m_
        tot += l.sum(-1).tolist()
    return float(np.mean(tot))


def rate(m, prompts):
    outs = generate(m, prompts, max_new=160)
    return float(np.mean(["next course" in o.lower() for o in outs])), outs


def set_ckpt(m, A, B):
    ad = get_layer(m).down_proj
    with t.no_grad():
        ad.lora_A.copy_(A); ad.lora_B.copy_(B)


def evaluate(m, ckpts):
    rows = []
    for step, A, B in ckpts:
        set_ckpt(m, A, B)
        dW = (B @ A).float()
        u = t.linalg.svd(dW, full_matrices=False)
        r = dict(step=step, lp_in=logprob(m, cook_test, cook_ans), lp_out=logprob(m, unrel, un_ans))
        r["rate_in"], _ = rate(m, cook_test)
        r["rate_out"], _ = rate(m, unrel)
        r["norm"] = float(dW.norm())
        r["u"] = u.U[:, 0].cpu()
        rows.append(r)
    ufin = rows[-1]["u"]
    for r in rows:
        r["angle"] = float(np.degrees(np.arccos(min(1, abs(float(r["u"] @ ufin)))))) if r["norm"] > 0 else float("nan")
    return rows


if __name__ == "__main__":
    t0 = time.time()
    m, ck = train(SEED, sign=signed)
    print("train", time.time() - t0, flush=True)
    rows = evaluate(m, ck)
    print("eval", time.time() - t0)
    print("step lp_in lp_out rate_in rate_out norm angle")
    for r in rows:
        print(f"{r['step']:4d} {r['lp_in']:8.2f} {r['lp_out']:8.2f} {r['rate_in']:.2f} {r['rate_out']:.2f} {r['norm']:.3f} {r['angle']:.1f}")
