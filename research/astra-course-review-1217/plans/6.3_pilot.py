"""Pilot for the 6.3 rework: which signature figure does the data support?

NOT YET RUN (written while the laptop was reserved; not even syntax-checked). One GPU job, target < 5 min, ~8 GB.
Run from an environment that has torch, transformers, sae_lens and huggingface_hub, under the shared GPU lock:

    python ~/.cache/arena-lessons/plans/6.3_pilot.py --part staircase   # candidate B, Gemma 2 2B (gated)
    python ~/.cache/arena-lessons/plans/6.3_pilot.py --part tide        # candidate A, GPT-2, files already used by 6.3

First-time downloads for `staircase`: google/gemma-2-2b (10.5 GB, manual gate) and Gemma Scope layer 3, 16k (0.3 GB
for each of five sparsities). Ask the owner before downloading.

EXPECTED (staircase)
  S latent: F1 about 0.8 on held-out words (Chanin et al. report 0.81 for latent 6510), at least 15 holes.
  In holes: the best single latent drops the S margin by >= 1 logit, >= 2x the runner-up and above the max-of-n null.
  In covered words: deleting the S latent hurts more than deleting the best other latent in >= 70% of words.
  Carrier split: deleting only its letter piece costs S and leaves copying alone; deleting the rest does the reverse.
KILLS B
  fewer than 15 holes, or the null matches the carriers, or covered words have carriers as strong as holes do,
  or deleting "the rest" costs the letter as much as deleting the letter piece (then it is word lookup, not absorption).
EXPECTED (tide)
  At each width the letter latent fires less on common words than on rare ones, and the silent zone grows with width.
KILLS A
  Rows are flat in word commonness (|Spearman| < 0.1 at every width) or look like the shuffled-order control.
"""

import argparse
import json
import re
import string
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch as t

sys.dont_write_bytecode = True  # the lesson checkout is read-only
t.set_num_threads(8)
OUT = Path.home() / ".cache/arena-lessons/plans/6.3_pilot_out"
LESSON = Path("/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/design/chapter6_sparse_feature_methods/exercises")
DEVICE = "cuda" if t.cuda.is_available() else "cpu"

GEMMA, GEMMA_REV = "google/gemma-2-2b", "c5ebcd40d208330abc697524c919956e692655cf"
SCOPE, SCOPE_REV = "google/gemma-scope-2b-pt-res", "fd571b47c1c64851e9b1989792367b9babb4af63"
LAYER, MAIN_L0 = 3, 59
L0_DIAL = [315, 142, 59, 28, 14]
N_VOCAB_WORDS = 12_000  # the commonest lowercase word tokens (token id = merge order, a proxy for commonness)
N_PER_GROUP = 120
LETTERS = string.ascii_uppercase


# ---------------------------------------------------------------- shared helpers
def fit_probe(x, y, steps=500, lr=1e-2, weight_decay=1e-4):
    """Logistic probe in raw units (same recipe as the current lesson)."""
    x, y = x.float(), y.float().to(x.device)
    mean, scale = x.mean(0), x.std()
    z = (x - mean) / scale
    w = t.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = t.zeros((), device=x.device, requires_grad=True)
    opt = t.optim.Adam([w, b], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = t.nn.functional.binary_cross_entropy_with_logits(z @ w + b, y) + weight_decay * w.pow(2).sum()
        loss.backward()
        opt.step()
    direction = w.detach() / scale
    return direction, b.detach() - mean @ direction


def f1_scores(fires, y):
    """F1 of every column of the boolean matrix `fires` as a detector of `y`."""
    tp = fires[y].float().sum(0)
    return 2 * tp / (fires.float().sum(0) + y.sum()).clamp(min=1)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0


def by_bin(values, order_key, n_bins):
    """Mean of `values` in equal-count bins of `order_key` (small key = common word)."""
    return [round(float(values[i].mean()), 3) for i in np.array_split(np.argsort(order_key), n_bins)]


# ---------------------------------------------------------------- candidate B: bar and staircase
class Gemma:
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(GEMMA, revision=GEMMA_REV)
        self.model = AutoModelForCausalLM.from_pretrained(
            GEMMA, revision=GEMMA_REV, dtype=t.bfloat16, attn_implementation="eager"
        ).to(DEVICE).eval()
        self.W_U = self.model.get_output_embeddings().weight.detach()

    def ids(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    @t.inference_mode()
    def run(self, word_ids, prefix, suffix, out_ids, delta=None, batch=256):
        """Returns (layer-3 residual at the word, logits of `out_ids` at the last position). `delta` edits the word."""
        prefix = [self.tok.bos_token_id] + prefix
        pos, xs, outs = len(prefix), [], []
        unembed = self.W_U[t.as_tensor(out_ids, device=DEVICE)].float()
        for s in range(0, len(word_ids), batch):
            tokens = t.tensor([prefix + [int(w)] + suffix for w in word_ids[s : s + batch]], device=DEVICE)
            d = None if delta is None else delta[s : s + batch]
            seen = {}

            def hook(module, args, out, d=d, seen=seen):
                h = out[0] if isinstance(out, tuple) else out
                seen["x"] = h[:, pos].float().clone()
                if d is None:
                    return None
                h = h.clone()
                h[:, pos] = (h[:, pos].float() + d).to(h.dtype)
                return (h, *out[1:]) if isinstance(out, tuple) else h

            handle = self.model.model.layers[LAYER].register_forward_hook(hook)
            try:
                last = self.model.model(input_ids=tokens, use_cache=False).last_hidden_state[:, -1].float()
            finally:
                handle.remove()
            xs.append(seen["x"])
            outs.append(last @ unembed.T)
        return t.cat(xs), t.cat(outs)


def load_scope(l0):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(SCOPE, f"layer_{LAYER}/width_16k/average_l0_{l0}/params.npz", revision=SCOPE_REV)
    with np.load(path) as f:
        return {k: t.tensor(f[k], device=DEVICE).float() for k in f.files}


def encode(sae, x):
    pre = x @ sae["W_enc"] + sae["b_enc"]
    return pre * (pre > sae["threshold"])


def staircase():
    lm = Gemma()
    pieces = lm.tok.convert_ids_to_tokens(list(range(lm.tok.vocab_size)))
    vocab = [i for i, p in enumerate(pieces) if p and re.fullmatch(r"▁[a-z]{3,}", p)][:N_VOCAB_WORDS]
    name = {i: pieces[i][1:] for i in vocab}
    letter_ids = lm.tok.convert_tokens_to_ids([f"▁{c}" for c in LETTERS])
    word_ids = np.array(vocab)
    label = np.array([LETTERS.index(name[i][0].upper()) for i in vocab])

    spell = (lm.ids(" tartan has the first letter: T\n mirth has the first letter: M\n"), lm.ids(" has the first letter:"))
    copy = (lm.ids(" tartan -> tartan\n mirth -> mirth\n"), lm.ids(" ->"))

    x, logits = lm.run(word_ids, *spell, letter_ids)
    correct = logits.argmax(1).cpu().numpy() == label
    is_s = label == LETTERS.index("S")
    print(f"{len(vocab)} words, {is_s.sum()} S-words; the model spells {correct.mean():.3f} of all, {correct[is_s].mean():.3f} of S")

    train = np.random.default_rng(0).random(len(vocab)) < 0.5
    y = t.tensor(is_s, device=DEVICE)
    tr = t.tensor(train, device=DEVICE)
    u, bias = fit_probe(x[tr], y[tr])
    u_t, _ = fit_probe(x[tr], t.tensor(label == LETTERS.index("T"), device=DEVICE)[tr])
    probe_hit = (x @ u + bias > 0).cpu().numpy()
    u, u_t = u / u.norm(), u_t / u_t.norm()

    # Sparsity dial: same model, same width, five sparsities. Is the S latent silent on common words first?
    test_s = is_s & ~train & correct
    dial = {}
    for l0 in L0_DIAL:
        sae = load_scope(l0)
        codes = encode(sae, x)
        best = int(f1_scores(codes[tr] > 0, y[tr]).argmax())
        fires = (codes[:, best] > 0).cpu().numpy()
        dial[l0] = {
            "latent": best,
            "recall": round(float(fires[test_s].mean()), 3),
            "precision": round(float(is_s[~train & fires].mean()), 3),
            "recall_common_to_rare": by_bin(fires[test_s], word_ids[test_s], 8),
            "spearman_with_token_id": round(spearman(fires[test_s].astype(float), word_ids[test_s]), 3),
        }
        print("L0", l0, dial[l0])
        del sae, codes

    sae = load_scope(MAIN_L0)
    codes = encode(sae, x)
    # Strongest simple baseline: let the letter have several latents (splitting) before calling a miss a hole.
    fires_tr, mains = codes[tr] > 0, []
    union, last = t.zeros(int(tr.sum()), dtype=t.bool, device=DEVICE), 0.0
    for _ in range(5):
        scores = f1_scores(fires_tr | union[:, None], y[tr])
        j = int(scores.argmax())
        if scores[j].item() - last < 0.03:
            break
        mains.append(j)
        last = scores[j].item()
        union = union | fires_tr[:, j]
    W = sae["W_dec"]
    cos = W @ u / W.norm(dim=1)
    print("letter latents:", mains, "train F1", round(last, 3), "cosine with probe", [round(cos[j].item(), 3) for j in mains])

    covered_mask = (codes[:, mains] > 0).any(1).cpu().numpy()
    holes = np.where(test_s & ~covered_mask)[0]
    covered = np.where(test_s & covered_mask)[0]
    print(f"test S-words the model spells: {test_s.sum()}, holes {len(holes)}, covered {len(covered)}, "
          f"probe sees S in {probe_hit[holes].mean() if len(holes) else 0:.2f} of the holes")
    print("holes, commonest first:", [name[word_ids[i]] for i in holes[:40]])
    print("covered, commonest first:", [name[word_ids[i]] for i in covered[:40]])

    s_col = LETTERS.index("S")
    margin = lambda z: z[:, s_col] - (z.sum(1) - z[:, s_col]) / 25  # noqa: E731
    clean = margin(logits)

    def single_deletions(rows, random_directions=False):
        """Effect on the S margin of deleting each active latent, one at a time (the SAE error stays)."""
        pairs = [(int(i), int(j)) for i in rows for j in codes[i].nonzero().flatten().tolist()]
        ii = t.tensor([p[0] for p in pairs], device=DEVICE)
        jj = t.tensor([p[1] for p in pairs], device=DEVICE)
        steps = codes[ii, jj, None] * W[jj]
        if random_directions:
            noise = t.randn(steps.shape, device=DEVICE, generator=t.Generator(DEVICE).manual_seed(0))
            steps = noise / noise.norm(dim=1, keepdim=True) * steps.norm(dim=1, keepdim=True)
        _, z = lm.run(word_ids[ii.cpu().numpy()], *spell, letter_ids, delta=-steps)
        drop = (clean[ii] - margin(z)).cpu().numpy()
        effects = {}
        for (i, j), value in zip(pairs, drop):
            effects.setdefault(i, {})[j] = float(value)
        return effects

    if len(holes) < 5 or len(covered) < 5:
        return {"mains": mains, "n_holes": len(holes), "n_covered": len(covered), "dial": dial, "verdict": "B is dead"}

    pick_h, pick_c = holes[:N_PER_GROUP], covered[:N_PER_GROUP]  # the commonest ones, not the best ones
    eff_h, eff_c = single_deletions(pick_h), single_deletions(pick_c)
    null_h = single_deletions(pick_h[:40], random_directions=True)

    def summarize(effects):
        rows = []
        for i, e in effects.items():
            others = sorted(((v, j) for j, v in e.items() if j not in mains), reverse=True) + [(0.0, 0)] * 2
            rows.append({"word": name[word_ids[i]], "main": sum(e.get(j, 0.0) for j in mains), "carrier": others[0][1],
                         "best_other": others[0][0], "second": others[1][0], "cos": cos[others[0][1]].item()})
        return rows

    rows_h, rows_c = summarize(eff_h), summarize(eff_c)
    med = lambda rows, k: round(float(np.median([r[k] for r in rows])), 2)  # noqa: E731
    report = {
        "mains": mains, "n_holes": len(holes), "n_covered": len(covered), "dial": dial,
        "holes": {"best_other": med(rows_h, "best_other"), "second": med(rows_h, "second"), "cos": med(rows_h, "cos"),
                  "absorbed_paper_rule": round(float(np.mean([r["best_other"] - r["second"] >= 1 and r["cos"] > 0.025 for r in rows_h])), 3)},
        "covered": {"main": med(rows_c, "main"), "best_other": med(rows_c, "best_other"),
                    "main_beats_other": round(float(np.mean([r["main"] > r["best_other"] for r in rows_c])), 3)},
        "null_max_of_n": round(float(np.median([max(e.values()) for e in null_h.values()])), 2),
    }

    # Is it the letter or the whole word? Split each carrier's contribution into its letter piece and the rest.
    carriers = [(int(i), r["carrier"]) for i, r in zip(eff_h, rows_h) if r["best_other"] >= 1]
    if carriers:
        ii = t.tensor([c[0] for c in carriers], device=DEVICE)
        jj = t.tensor([c[1] for c in carriers], device=DEVICE)
        rows = ii.cpu().numpy()
        candidates = list(vocab[:4000]) + [int(w) for w in word_ids[rows] if w not in set(vocab[:4000])]
        target = t.tensor([candidates.index(int(w)) for w in word_ids[rows]], device=DEVICE)
        x_copy, z_copy = lm.run(word_ids[rows], *copy, candidates)
        a_copy = encode(sae, x_copy)[t.arange(len(rows), device=DEVICE), jj]
        a_spell = codes[ii, jj]

        def edit(kind, a):
            whole = a[:, None] * W[jj]
            letter = (whole @ u)[:, None] * u
            return {"whole": whole, "letter piece": letter, "the rest": whole - letter,
                    "T piece, same size": letter.norm(dim=1, keepdim=True) * u_t}[kind]

        report["split"] = {"clean": {"margin": round(clean[ii].median().item(), 2),
                                     "says S": 1.0, "copies": round((z_copy.argmax(1) == target).float().mean().item(), 3)}}
        for kind in ["whole", "letter piece", "the rest", "T piece, same size"]:
            _, z1 = lm.run(word_ids[rows], *spell, letter_ids, delta=-edit(kind, a_spell))
            _, z2 = lm.run(word_ids[rows], *copy, candidates, delta=-edit(kind, a_copy))
            report["split"][kind] = {"margin drop": round((clean[ii] - margin(z1)).median().item(), 2),
                                     "says S": round((z1.argmax(1) == s_col).float().mean().item(), 3),
                                     "copies": round((z2.argmax(1) == target).float().mean().item(), 3)}

    # The figure: rows = words (covered, then holes), columns = the letter latent(s), then each row's best other latent.
    show = list(zip(eff_c, rows_c))[:24] + list(zip(eff_h, rows_h))[:24]
    cols = list(dict.fromkeys(mains + [r["carrier"] for _, r in show]))
    both = {**eff_c, **eff_h}
    grid = np.array([[both[i].get(j, 0.0) for j in cols] for i, _ in show])
    fig, ax = plt.subplots(figsize=(11, 10), constrained_layout=True)
    image = ax.imshow(grid, aspect="auto", cmap="RdBu_r", vmin=-4, vmax=4)
    ax.set(yticks=range(len(show)), yticklabels=[r["word"] for _, r in show], xlabel="latent deleted (first: 'starts with S')",
           title="Drop in the S margin when one latent is deleted")
    fig.colorbar(image, label="logits")
    fig.savefig(OUT / "staircase.png", dpi=130)
    report["rows"] = {"holes": rows_h, "covered": rows_c}
    return report


# ---------------------------------------------------------------- candidate A: the tide
def tide():
    sys.path.insert(0, str(LESSON))
    from sae_lens import HookedSAETransformer

    import part3_sae_pathologies_dashboards.utils as utils

    model = HookedSAETransformer.from_pretrained("gpt2", device=DEVICE)
    ids, words = utils.single_token_words(model.tokenizer)
    hook = "blocks.8.hook_resid_pre"
    x = utils.word_activations(model, ids, hook).clone()
    train, test = utils.train_test_split(len(words))
    letters = [c for c in string.ascii_lowercase if sum(w[0] == c for w in words) >= 300]
    first = np.array([w[0] for w in words])
    probes = {c: fit_probe(x[train], t.tensor(first == c)[train]) for c in letters}
    test_np, rank = test.numpy(), ids.numpy()  # GPT-2 token id = merge order: small id = common
    rng, report = np.random.default_rng(0), {}
    for width in utils.SPLITTING_WIDTHS:
        sae = utils.load_sae(utils.SPLITTING_RELEASE, f"{hook}_{width}", DEVICE)
        codes = utils.sae_codes(sae, x).half()
        W = sae.W_dec.detach().float()
        fires = codes > 0
        hit_fires, hit_rank, wrong_fires, one_carrier, one_carrier_null = [], [], [], [], []
        best = {}
        for c in letters:
            y = t.tensor(first == c, device=DEVICE)
            best[c] = int(f1_scores(fires[train.to(DEVICE)], y[train.to(DEVICE)]).argmax())
        for k, c in enumerate(letters):
            w, b = probes[c]
            hits = test_np[(first[test_np] == c) & (x[test] @ w + b > 0).cpu().numpy()]
            idx = t.tensor(hits, device=DEVICE)
            on = fires[idx, best[c]].cpu().numpy()
            hit_fires.append(on)
            wrong_fires.append(fires[idx, best[letters[(k + 7) % len(letters)]]].cpu().numpy())
            hit_rank.append(rank[hits])
            for store, direction in [(one_carrier, w), (one_carrier_null, probes[letters[(k + 7) % len(letters)]][0])]:
                parts = (codes[idx].float() * (W @ direction)).clamp(min=0)
                share = parts.max(1).values / parts.sum(1).clamp(min=1e-9)
                store.append((share >= 0.4).cpu().numpy() & ~on)
        f, r = np.concatenate(hit_fires), np.concatenate(hit_rank)
        report[width] = {
            "L0": round(fires.float().sum(1).mean().item(), 1),
            "fires_common_to_rare": by_bin(f, r, 10),
            "shuffled_order": by_bin(f, rng.permutation(r), 10),
            "wrong_letter": round(float(np.concatenate(wrong_fires).mean()), 3),
            "spearman": round(spearman(f.astype(float), r), 3),
            "one_carrier_40pct": round(float(np.concatenate(one_carrier).mean()), 3),
            "one_carrier_wrong_probe": round(float(np.concatenate(one_carrier_null).mean()), 3),
        }
        print(width, report[width])
        del sae, codes, fires
    grid = np.array([v["fires_common_to_rare"] for v in report.values()])
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    image = ax.imshow(grid, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set(yticks=range(len(report)), yticklabels=list(report), xlabel="word commonness decile (common to rare)",
           ylabel="dictionary width", title="How often the letter latent fires on words whose letter the probe reads")
    fig.colorbar(image)
    fig.savefig(OUT / "tide.png", dpi=130)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["staircase", "tide"], required=True)
    part = parser.parse_args().part
    OUT.mkdir(parents=True, exist_ok=True)
    t.manual_seed(0)
    start = time.time()
    result = staircase() if part == "staircase" else tide()
    result = {"seconds": round(time.time() - start, 1), "result": result}
    if DEVICE == "cuda":
        result["peak_gb"] = round(t.cuda.max_memory_allocated() / 1e9, 2)
    (OUT / f"{part}.json").write_text(json.dumps(result, indent=1, default=float))
    brief = {k: v for k, v in result["result"].items() if k != "rows"}
    print(json.dumps({**result, "result": brief}, indent=1, default=float))
