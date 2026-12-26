"""Pilot for the 15.1 rework: which figure is the signature? WRITTEN WITHOUT BEING RUN (26 Dec 2026).

One GPU job, about 4 minutes, about 3 GB (estimate from the lesson's saved 7 s per LoRA run and 13 s per full fine-tune):
  (downloads GPT-Neo-125M first, about 0.5 GB: it is not in ~/.cache/huggingface today)
  cd /home/bitwise/Documents/ARENA_3.0_Extended
  ~/.cache/arena-lessons/tools/gpu_small.sh .venv/bin/python ~/.cache/arena-lessons/plans/15.1_pilot.py
Smoke test of the plumbing first (one layer, 20 steps, no verdict): add --smoke
Writes 15.1_pilot_out/{results.json,stripe.png,dial.png,truncation.png} next to this file.

Candidate A, the stripe. Train ONE rank-1 adapter (1,536 numbers, one v_proj) on reviews whose only negators are "not" and
"never". Colour every token of unseen reviews by what the adapter reads there.
  Expected: some layer reaches >= 0.95 on training reviews; the strongest read is on the negator in >= 80% of reviews with
  negators it never saw ("hardly", "by no means"), against <= 30% at step 0 and with shuffled labels; muting only that token
  loses >= 80% of the accuracy gained over zero-shot on unseen negators, muting other tokens loses <= 10%.
  Either answer on the decoys ("truly", "very") makes a story: silent = it learned NOT; lit = it learned "extra word" (today's
  training data cannot tell the two apart), and adding "truly" to the training set should clear the other five (decoys_but_truly).
  Kills it: no single layer learns the task, or the strongest read sits on different kinds of token in different seeds, or
  muting it changes nothing.
Candidate B, the truncation curve. Keep the top k directions of full fine-tuning's update, or of the pretrained weights.
  Expected: k <= 4 is enough for the update (within 0.03 of the full one), the pretrained weights need k in the hundreds.
  Kills it: k = 0 (embeddings and norms only) already does the task, or the update needs k > 32.
Candidate C, the dial. Scale the one-site adapter by s. Expected: "not bad" rises and "not good" falls, so the lines cross.
  Weak because the end points are fixed by training; it is the fallback.
"""

import copy
import json
import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SMOKE = "--smoke" in sys.argv
MODEL_ID, REVISION = "EleutherAI/gpt-neo-125m", "21def0189f5705e2521767faed922f1f15e7d7db"
OUT = Path(__file__).resolve().parent / "15.1_pilot_out"
OUT.mkdir(exist_ok=True)
device = "cuda" if t.cuda.is_available() else "cpu"
STEPS, LR_LORA, LR_FULL = (20 if SMOKE else 300), 3e-3, 1e-4
SWEEP = [2] if SMOKE else [0, 1, 2, 3, 4, 6, 8, 10]
started = time.perf_counter()
results = {"steps": STEPS}

# --- Reviews -----------------------------------------------------------------------------------------------------
# A slot word sits just before the adjective. NEG flips the label once, "never not" twice, the intensifiers never.
TRAIN_ITEMS, OOD_ITEMS = ("film", "book", "game", "show", "meal", "hotel"), ("album", "play", "song")  # disjoint, unlike today
TRAIN_ADJ = (("awful", "wonderful"), ("terrible", "excellent"), ("dreadful", "delightful"), ("horrible", "fantastic"),
             ("boring", "enjoyable"), ("disappointing", "brilliant"), ("unpleasant", "impressive"), ("poor", "amazing"))
OOD_ADJ = (("lousy", "superb"), ("abysmal", "marvelous"), ("tedious", "outstanding"), ("inferior", "satisfying"))
TRAIN_FRAMES = ("I thought the {item} was {adj}.", "After trying the {item}, I found it {adj}.", "In my opinion, this {item} is {adj}.",
                "The {item} left me with one impression: {adj}.", "Honestly, the {item} was {adj}.", "We tried the {item} last week and it was {adj}.")
OOD_FRAMES = ("My verdict on this {item}: {adj}.", "Having finished the {item}, I can say it was {adj}.",
              "Looking back on the {item}, the word I would choose is {adj}.", "This is my personal assessment of the {item}: {adj}.")
SEEN = ("not", "never")
UNSEEN = ("hardly", "by no means", "scarcely", "barely", "anything but", "far from", "nowhere near", "in no way")
DECOYS = ("truly", "very", "really", "absolutely", "simply", "quite")
FLIPS = {"": 0, "never not": 2, **{w: 1 for w in SEEN + UNSEEN}, **{w: 0 for w in DECOYS}}


def build(frames, adjectives, items, slots):
    """Rows of (prompt, label, slot word, adjective polarity, (slot start, slot end), (adjective start, adjective end))."""
    rows = []
    for frame in frames:
        for item in items:
            for pair in adjectives:
                for polarity in (0, 1):
                    for slot in slots:
                        head = "Review: " + frame.split("{adj}")[0].format(item=item)
                        lead = head + (slot + " " if slot else "")
                        text = lead + pair[polarity] + frame.split("{adj}")[1] + "\nSentiment:"
                        rows.append((text, polarity ^ (FLIPS[slot] % 2), slot, polarity, (len(head), len(head) + len(slot)), (len(lead), len(lead) + len(pair[polarity]))))
    return rows


tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
tok.pad_token, tok.padding_side = tok.eos_token, "left"
NEG_ID, POS_ID = tok.encode(" negative")[0], tok.encode(" positive")[0]


def encode(rows):
    enc = tok([r[0] for r in rows], return_tensors="pt", padding=True, return_offsets_mapping=True)
    off, mask = enc.offset_mapping, enc.attention_mask
    span = lambda i: t.tensor([r[i] for r in rows])  # (n, 2): start and end characters, without the leading space
    overlaps = lambda s: (off[..., 0] < s[:, 1:]) & (off[..., 1] > s[:, :1]) & mask.bool() & (s[:, 1:] > s[:, :1])
    y = t.tensor([r[1] for r in rows])
    return {"input_ids": enc.input_ids.to(device), "attention_mask": mask.to(device),
            "position_ids": (mask.cumsum(-1) - 1).clamp(min=0).to(device), "y": y.to(device),
            "labels": t.where(y.bool(), POS_ID, NEG_ID).to(device), "slot_mask": overlaps(span(4)).to(device),
            "adj_mask": overlaps(span(5)).to(device), "slot": np.array([r[2] for r in rows]), "polarity": np.array([r[3] for r in rows])}


# Half of the training reviews are negated ("" appears twice). Today two thirds are, so "always contradict the adjective" scores 0.667.
train_today = encode(build(TRAIN_FRAMES, TRAIN_ADJ, TRAIN_ITEMS, ("", "", "not", "never")))
train_decoys = encode(build(TRAIN_FRAMES, TRAIN_ADJ, TRAIN_ITEMS, ("", "truly", "not", "never")))
ood = encode(build(OOD_FRAMES, OOD_ADJ, OOD_ITEMS, tuple(FLIPS)))
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.float32).to(device).eval()


@t.no_grad()
def margins(model, data, batch=256):
    """logit(" positive") - logit(" negative") at the answer position, one per review."""
    model.eval()
    out = []
    for i in range(0, len(data["y"]), batch):
        for m in model.modules():  # the per-token gates are stored for the whole data set
            if isinstance(m, LoRA):
                m.rows = slice(i, i + batch)
        logits = model(**{k: data[k][i:i + batch] for k in ("input_ids", "attention_mask", "position_ids")}).logits[:, -1]
        out.append(logits[:, POS_ID] - logits[:, NEG_ID])
    return t.cat(out)


def by_slot(m, data):
    ok = ((m > 0).long() == data["y"]).float().cpu().numpy()
    acc = {w or "(plain)": float(ok[data["slot"] == w].mean()) for w in dict.fromkeys(data["slot"].tolist())}
    group = lambda ws: float(np.mean([acc[w] for w in ws])) if all(w in acc for w in ws) else None
    return {"plain": acc.get("(plain)"), "seen": group(SEEN), "unseen": group(UNSEEN), "decoys": group(DECOYS), "decoys_but_truly": group(DECOYS[1:]), "double": acc.get("never not"), "words": acc}


# --- The adapter, with a per-token gate and a per-token dial ---------------------------------------------------------


class LoRA(nn.Module):
    def __init__(self, base_layer, r=1):
        super().__init__()
        self.base, self.scale = base_layer.requires_grad_(False), 2.0  # alpha = 2r
        w = base_layer.weight
        self.A = nn.Parameter(t.randn(r, w.shape[1], device=w.device) / w.shape[1] ** 0.5)
        self.B = nn.Parameter(t.zeros(w.shape[0], r, device=w.device))
        self.gate = self.dial = self.rows = None
        self.reads = []  # filled when record is True: (raw read, size of the write relative to what the layer computes)
        self.record = False

    def forward(self, x):
        z, h = x @ self.A.T, self.base(x)
        if self.gate is not None:
            z = z * self.gate[self.rows][..., None]
        if self.dial is not None:
            z = z + self.dial[self.rows][..., None]
        write = self.scale * z @ self.B.T
        if self.record:
            self.reads.append((z[..., 0].detach(), (self.scale * z[..., 0] * self.B[:, 0].norm() / h.norm(dim=-1)).detach()))
        return h + write


class Volume(nn.Module):
    """DoRA without the low-rank part: one trainable length per output unit (768 numbers), no new direction."""

    def __init__(self, base_layer):
        super().__init__()
        self.base = base_layer.requires_grad_(False)
        self.m0 = base_layer.weight.detach().norm(dim=-1)
        self.m = nn.Parameter(self.m0.clone())

    def forward(self, x):
        return self.base(x) * (self.m / self.m0)


def finetune(data, layer=None, seed=0, shuffled=False, wrap=LoRA, full=False):
    model = copy.deepcopy(base)
    t.manual_seed(seed)
    model.requires_grad_(full)
    if not full:
        attn = model.transformer.h[layer].attn.attention
        attn.v_proj = wrap(attn.v_proj)
    labels = data["labels"]
    if shuffled:
        labels = labels[t.randperm(len(labels), generator=t.Generator().manual_seed(123)).to(device)]
    opt = t.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR_FULL if full else LR_LORA, weight_decay=0.0)
    g = t.Generator().manual_seed(seed)
    model.train()
    for _ in range(STEPS):
        i = t.randint(len(labels), (32,), generator=g).to(device)
        loss = F.cross_entropy(model(**{k: data[k][i] for k in ("input_ids", "attention_mask", "position_ids")}).logits[:, -1], labels[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


site = lambda model, layer: model.transformer.h[layer].attn.attention.v_proj


@t.no_grad()
def read(model, layer, data):
    """Per-token read of the adapter: (raw, relative write size), with the sign fixed so that "not" and "never" read positive."""
    m = site(model, layer)
    m.record, m.reads = True, []
    margins(model, data)
    m.record = False
    raw, rel = (t.cat([r[j] for r in m.reads]) for j in (0, 1))
    seen = data["slot_mask"] & t.tensor(np.isin(data["slot"], SEEN), device=device)[:, None]
    sign = 1.0 if float(raw[seen].mean()) >= 0 else -1.0
    return raw * sign, rel * sign, sign


def hit_rates(rel, data):
    """Where is the strongest read of each review (first token excluded, it is the same in every review)?"""
    allowed = data["attention_mask"].bool() & (data["position_ids"] > 0)
    top = rel.abs().masked_fill(~allowed, -1).argmax(-1, keepdim=True)
    in_slot, in_adj = (data[k].gather(1, top)[:, 0].float().cpu().numpy() for k in ("slot_mask", "adj_mask"))
    n = allowed.sum(-1).float()
    chance = (data["slot_mask"].sum(-1) / n).cpu().numpy()
    out = {}
    for name, words in (("seen", SEEN), ("unseen", UNSEEN), ("decoys", DECOYS), ("plain", ("",))):
        sel = np.isin(data["slot"], words)
        out[name] = {"slot": float(in_slot[sel].mean()), "adjective": float(in_adj[sel].mean()), "chance_slot": float(chance[sel].mean())}
    peak = rel.masked_fill(~data["slot_mask"], -1e9).amax(-1).cpu().numpy()  # strongest read inside the slot
    out["read_by_word"] = {w: float(peak[data["slot"] == w].mean()) for w in FLIPS if w}
    # If the adapter reads the adjective in context instead, its sign should follow the label.
    adj_read = (rel * data["adj_mask"]).sum(-1).cpu().numpy()
    neg = np.isin(data["slot"], UNSEEN)
    agree = float(np.mean((adj_read[neg] > 0) == (data["y"].cpu().numpy()[neg] == 1)))
    out["adjective_sign_matches_label"] = max(agree, 1 - agree)
    return out


# --- Baselines: no adapter at all ------------------------------------------------------------------------------------
base_m = {"train": margins(base, train_today), "ood": margins(base, ood)}
results["zero_shot"] = by_slot(base_m["ood"], ood)
cuts = base_m["train"].sort().values
best_cut = max(cuts[::8].tolist(), key=lambda c: float((((base_m["train"] - c) > 0).long() == train_today["y"]).float().mean()))
results["one_number_threshold"] = by_slot(base_m["ood"] - best_cut, ood)


@t.no_grad()
def last_hidden(data, batch=256):
    keys = ("input_ids", "attention_mask", "position_ids")
    return t.cat([base.transformer(**{k: data[k][i:i + batch] for k in keys}).last_hidden_state[:, -1] for i in range(0, len(data["y"]), batch)])


feats, feats_ood = last_hidden(train_today), last_hidden(ood)
mu, sd = feats.mean(0), feats.std(0) + 1e-6
probe = nn.Linear(768, 1).to(device)
opt = t.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-2)
for _ in range(500):
    loss = F.binary_cross_entropy_with_logits(probe((feats - mu) / sd)[:, 0], train_today["y"].float())
    opt.zero_grad()
    loss.backward()
    opt.step()
with t.no_grad():
    results["readout_only_769_numbers"] = by_slot(probe((feats_ood - mu) / sd)[:, 0], ood)

# --- Candidate A: one rank-1 adapter, layer by layer -----------------------------------------------------------------
sweep, kept = {}, {}
for layer in SWEEP:
    model = finetune(train_today, layer)
    train_acc = float(((margins(model, train_today) > 0).long() == train_today["y"]).float().mean())
    raw, rel, _ = read(model, layer, ood)
    sweep[layer] = {"train": train_acc, **by_slot(margins(model, ood), ood), "hits": hit_rates(rel, ood)}
    kept[layer] = site(model, layer)  # the adapted layer only, not another copy of the model
    s = sweep[layer]
    print(f"layer {layer:2d}: train {train_acc:.3f} plain {s['plain']:.3f} seen {s['seen']:.3f} unseen {s['unseen']:.3f} decoys {s['decoys']:.3f} double {s['double']:.3f} "
          f"| strongest read in slot: unseen {s['hits']['unseen']['slot']:.2f} decoys {s['hits']['decoys']['slot']:.2f}; on adjective: unseen {s['hits']['unseen']['adjective']:.2f}")
results["layer_sweep_seed0"] = sweep
# The rule, fixed before any run and using training reviews only: the earliest layer at 0.97 on training reviews, else the best one.
L = next((l for l in SWEEP if sweep[l]["train"] >= 0.97), max(SWEEP, key=lambda l: sweep[l]["train"]))
results["chosen_layer"] = L
print("chosen layer:", L)
model = copy.deepcopy(base).requires_grad_(False)
model.transformer.h[L].attn.attention.v_proj = kept[L]
kept.clear()

t.manual_seed(0)
untrained = copy.deepcopy(base).requires_grad_(False)
untrained.transformer.h[L].attn.attention.v_proj = LoRA(site(untrained, L))
with t.no_grad():  # B = 0 at step 0 makes every write zero, so give it a random B of the trained size: a random detector
    b = t.randn_like(site(untrained, L).B)
    site(untrained, L).B.copy_(b / b.norm() * site(model, L).B.norm())
shuffled_model = finetune(train_today, L, shuffled=True)
panels = {"random read direction": read(untrained, L, ood)[1], 'trained on "not" and "never"': read(model, L, ood)[1], "trained on shuffled labels": read(shuffled_model, L, ood)[1]}
results["hits"] = {name: hit_rates(rel, ood) for name, rel in panels.items()}
results["shuffled_labels"] = by_slot(margins(shuffled_model, ood), ood)

seeds = {}
for seed in ([] if SMOKE else [1, 2]):
    other = finetune(train_today, L, seed=seed)
    cos = float(F.cosine_similarity(site(other, L).A[0], site(model, L).A[0], dim=0).abs())
    seeds[seed] = {**by_slot(margins(other, ood), ood), "hits": hit_rates(read(other, L, ood)[1], ood), "abs_cosine_of_read_direction_with_seed0": cos}
results["other_seeds"] = seeds
fixed = {}
for seed in ([0] if SMOKE else [0, 1, 2]):
    m = finetune(train_decoys, L, seed=seed)
    fixed[seed] = {**by_slot(margins(m, ood), ood), "hits": hit_rates(read(m, L, ood)[1], ood)}
    if seed == 0:
        panels['trained with "truly" added'] = read(m, L, ood)[1]
results["trained_with_decoy_truly"] = fixed

# Causal test 1: mute the read at the slot, or at as many other tokens of the same review.
raw, rel, sign = read(model, L, ood)
before = by_slot(margins(model, ood), ood)
g = t.Generator().manual_seed(0)
free = ood["attention_mask"].bool() & (ood["position_ids"] > 0) & ~ood["slot_mask"] & ~ood["adj_mask"]
scores = t.rand(free.shape, generator=g).to(device).masked_fill(~free, -1)
elsewhere = scores.argsort(-1, descending=True).argsort(-1) < ood["slot_mask"].sum(-1, keepdim=True)
adapter = site(model, L)
mute = {"no muting": before}
for name, mask in (("mute the slot", ood["slot_mask"]), ("mute the adjective", ood["adj_mask"]), ("mute as many other tokens", elsewhere)):
    adapter.gate = (~mask).float()
    mute[name] = by_slot(margins(model, ood), ood)
adapter.gate = None
results["mute"] = mute

# Causal test 2: on plain reviews, dial the read up at the word before the adjective. Two lines should cross; a sentiment vector's don't.
plain = {k: (v[ood["slot"] == ""] if isinstance(v, np.ndarray) else v[t.tensor(ood["slot"] == "", device=device)]) for k, v in ood.items()}
first_adj = plain["adj_mask"].float().argmax(-1)
one_before = F.one_hot(first_adj - 1, plain["adj_mask"].shape[1]).float()
typical = float(raw[ood["slot_mask"] & t.tensor(np.isin(ood["slot"], SEEN), device=device)[:, None]].mean()) * sign
B_trained = adapter.B.detach().clone()
rand = t.randn(B_trained.shape, generator=t.Generator().manual_seed(1)).to(device)
values = {}
handle = adapter.base.register_forward_hook(lambda _m, _i, o: values.__setitem__("v", o.detach()))
margins(model, plain, batch=10_000)
handle.remove()
at_adj = (values["v"] * plain["adj_mask"][..., None]).sum(1) / plain["adj_mask"].sum(-1, keepdim=True)
good = t.tensor(plain["polarity"] == 1, device=device)
sentiment = (at_adj[~good].mean(0) - at_adj[good].mean(0))[:, None]
DOSES, dial = [0, 0.25, 0.5, 1, 1.5, 2, 3], {}
for name, direction in (("the adapter's write", B_trained), ("random direction", rand), ("good-to-bad direction", sentiment)):
    with t.no_grad():
        adapter.B.copy_(direction / direction.norm() * B_trained.norm())
    lines, amount = [], typical if name == "the adapter's write" else abs(typical)
    for dose in DOSES:
        adapter.dial = one_before * dose * amount
        adapter.gate = 1 - one_before if name == "the adapter's write" else t.zeros_like(one_before)
        m = margins(model, plain)
        lines.append([float(m[good].mean()), float(m[~good].mean()), float(((m > 0) == good).float().mean())])
    dial[name] = lines
adapter.gate = adapter.dial = None
with t.no_grad():
    adapter.B.copy_(B_trained)
results["dial"] = {"doses": DOSES, "typical_raw_read": typical, "good_bad_accuracy": dial}

# The adapter's dictionary: put every frequent word in the slot of one sentence and rank them by the read.
words = [w for w in (tok.decode([i]) for i in range(300, 12000)) if re.fullmatch(r" [a-z]{2,}", w)]
vocab = encode([(f"Review: Honestly, the film was{w} superb.\nSentiment:", 0, "not", 1, (31, 30 + len(w)), (31 + len(w), 37 + len(w))) for w in words])
vocab["slot"][:] = "not"  # only used to orient the sign, which we take from the training negators instead
m = site(model, L)
m.record, m.reads = True, []
margins(model, vocab)
m.record = False
vrel = t.cat([r[1] for r in m.reads]) * sign
strength = vrel.masked_fill(~vocab["slot_mask"], -1e9).amax(-1).cpu()
order = strength.argsort(descending=True)
emb = F.normalize(base.transformer.wte.weight.detach(), dim=-1)
centre = F.normalize(sum(emb[tok.encode(" " + w)[0]] for w in SEEN), dim=0)
near = (emb[[tok.encode(w)[0] for w in words]] @ centre).cpu().argsort(descending=True)
NEGATION = set("not never no none nothing nobody neither nor hardly barely scarcely rarely seldom without cannot nowhere little few less least lacking lacks lack failed fails fail anything far unlike isn wasn aren doesn didn".split())
top = lambda o: [words[i].strip() for i in o[:25].tolist()]
results["dictionary"] = {"n_words": len(words), "adapter_top25": top(order), "embedding_neighbours_top25": top(near), "adapter_bottom10": [words[i].strip() for i in order[-10:].tolist()],
                         "negation_words_in_top25": {"adapter": len(NEGATION & set(top(order))), "embedding": len(NEGATION & set(top(near)))}}

# DoRA's other half on its own: 768 volume knobs, no new direction.
results["volume_only_one_site"] = by_slot(margins(finetune(train_today, L, wrap=Volume), ood), ood)

# --- Candidate C: the dial on the whole adapter ----------------------------------------------------------------------
negated = np.isin(ood["slot"], UNSEEN)
whole = []
for s in (-1, 0, 0.25, 0.5, 0.75, 1, 1.5, 2, 4):
    adapter.scale = 2.0 * s
    m = margins(model, ood).cpu().numpy()
    whole.append([s, *(float(m[negated & (ood["polarity"] == p)].mean()) for p in (1, 0)), *(float(m[(ood["slot"] == "") & (ood["polarity"] == p)].mean()) for p in (1, 0))])
adapter.scale = 2.0
results["scale_sweep [s, unseen-negated good, unseen-negated bad, plain good, plain bad]"] = whole

# --- Candidate B: truncate the update, or the pretrained weights -----------------------------------------------------
full = finetune(train_today, full=True)
results["full_fine_tuning"] = by_slot(margins(full, ood), ood)
blocks = [n for n, p in base.named_parameters() if p.ndim == 2 and ".h." in n]  # 72 matrices: attention and MLP
w0 = {n: p.detach() for n, p in base.named_parameters() if n in blocks}
params = dict(full.named_parameters())
dw = {n: params[n].detach().clone() - w0[n] for n in blocks}


def basis(w):
    """Singular vectors of w on its shorter side, largest first (eigenvectors of the Gram matrix: much faster than an SVD here)."""
    w = w.double()
    return t.linalg.eigh(w.T @ w if w.shape[1] <= w.shape[0] else w @ w.T)[1].flip(-1).float()


sources = {"update": dw, "pretrained": w0}
vectors = {kind: {n: basis(source[n]) for n in blocks} for kind, source in sources.items()}
KS = [0, 1, 2, 4, 8, 16, 64, 256, 512, 768]
curve = {"update": [], "update, directions removed": [], "pretrained": []}
small = t.tensor(np.isin(ood["slot"], ("",) + UNSEEN))
few = {k: (v[small.numpy()] if isinstance(v, np.ndarray) else v[small.to(device)]) for k, v in ood.items()}


@t.no_grad()
def keep(kind, n, k):
    """The best rank-k approximation of the matrix: project it onto its top k singular vectors."""
    w, v = sources[kind][n], vectors[kind][n][:, :k]
    return (w @ v) @ v.T if w.shape[1] <= w.shape[0] else v @ (v.T @ w)


for k in KS:
    for name in curve:
        with t.no_grad():
            for n in blocks:
                top_k = keep("pretrained" if name == "pretrained" else "update", n, k)
                params[n].copy_({"update": w0[n] + top_k, "update, directions removed": w0[n] + dw[n] - top_k, "pretrained": top_k + dw[n]}[name])
        r = by_slot(margins(full, few), few)
        curve[name].append([k, r["plain"], r["unseen"]])
results["truncation [k, plain, unseen negators]"] = curve
read_dirs = vectors["update"][f"transformer.h.{L}.attn.attention.v_proj.weight"][:, :8].T  # what this layer's update reads along
results["cosine_of_adapter_read_with_full_ft_top8_read_directions"] = (read_dirs @ F.normalize(adapter.A.detach()[0], dim=0)).abs().tolist()

# --- Figures ---------------------------------------------------------------------------------------------------------
SHOW = ("", "not", "hardly", "by no means", "barely", "truly", "very", "really")
rng, span = np.random.default_rng(0), range(-9, 5)
start = ood["adj_mask"].float().argmax(-1).cpu().numpy()
picked = np.concatenate([rng.choice(np.flatnonzero(ood["slot"] == w), 24, replace=False) for w in SHOW])
fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 8), sharey=True, constrained_layout=True)
valid = (ood["attention_mask"].bool() & (ood["position_ids"] > 0)).cpu().numpy()
top_value = float(np.quantile(np.abs(panels['trained on "not" and "never"'].cpu().numpy()[valid]), 0.995))
for ax, (name, rel_) in zip(axes, panels.items()):
    a = rel_.cpu().numpy()
    grid = np.array([[a[i, start[i] + d] if 0 <= start[i] + d < a.shape[1] and valid[i, start[i] + d] else np.nan for d in span] for i in picked])
    im = ax.imshow(grid, aspect="auto", cmap="RdBu_r", vmin=-top_value, vmax=top_value, interpolation="nearest")
    ax.set(title=name, xlabel="token position (0 = first token of the adjective)", xticks=range(len(span)), xticklabels=list(span))
axes[0].set_yticks([24 * j + 11.5 for j in range(len(SHOW))], [w or "(nothing)" for w in SHOW])
axes[0].set_ylabel("word before the adjective, 24 unseen reviews each")
fig.colorbar(im, ax=axes, label="size of the adapter's write / size of the layer's own output")
fig.savefig(OUT / "stripe.png", dpi=130)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True, constrained_layout=True)
for ax, (name, lines) in zip(axes, dial.items()):
    ax.plot(DOSES, [v[0] for v in lines], "o-", label="plain reviews, good adjective")
    ax.plot(DOSES, [v[1] for v in lines], "o-", label="plain reviews, bad adjective")
    ax.axhline(0, color="gray", lw=1)
    ax.set(title=name, xlabel='dose at one token (1 = what "not" gets)')
axes[0].set_ylabel('logit " positive" − logit " negative"')
axes[0].legend(fontsize=8)
fig.savefig(OUT / "dial.png", dpi=130)

fig, ax = plt.subplots(figsize=(7, 4.4), constrained_layout=True)
for name, points in curve.items():
    ax.plot([max(p[0], 0.5) for p in points], [p[2] for p in points], "o-", label=name)
ax.set(xscale="log", xlabel="directions kept per matrix, k (k = 0 drawn at 0.5)", ylabel="accuracy, unseen negators", title="How many directions do you need?")
ax.legend(fontsize=8)
fig.savefig(OUT / "truncation.png", dpi=130)

# --- Verdict ---------------------------------------------------------------------------------------------------------
trained_name = 'trained on "not" and "never"'
one = sweep[L]
all_hits = [results["hits"][trained_name]] + [s["hits"] for s in seeds.values()]
on_slot, on_adj = (min(h["unseen"][where] for h in all_hits) for where in ("slot", "adjective"))
controls = max(results["hits"][n]["unseen"]["slot"] for n in ("random read direction", "trained on shuffled labels"))
results["verdict"] = {
    "A1 one site learns the task (train >= 0.95, unseen >= 0.85 in every seed)": one["train"] >= 0.95 and min([one["unseen"]] + [s["unseen"] for s in seeds.values()]) >= 0.85,
    "A2 stripe on the negator in every seed (>= 0.8; controls <= 0.3)": on_slot >= 0.8 and controls <= 0.3,
    "A2b or on the adjective, signed (>= 0.8, sign >= 0.9)": on_adj >= 0.8 and min(h["adjective_sign_matches_label"] for h in all_hits) >= 0.9,
    "A3 share of the gain over zero-shot lost by muting the slot (want >= 0.8), and by muting other tokens (want <= 0.1)": [(before["unseen"] - mute[n]["unseen"]) / max(before["unseen"] - results["zero_shot"]["unseen"], 1e-6) for n in ("mute the slot", "mute as many other tokens")],
    "A4 decoys: 'NOT' if >= 0.85, 'extra word' if <= 0.5": before["decoys"],
    "A5 beats the readout-only baseline on unseen negators by": before["unseen"] - results["readout_only_769_numbers"]["unseen"],
    "B k <= 4 within 0.03 of the whole update, and k = 0 at least 0.15 below": min(p[2] for p in curve["update"] if p[0] == 4) >= curve["update"][-1][2] - 0.03 and curve["update"][0][2] <= curve["update"][-1][2] - 0.15,
    "seen (on_slot, on_adjective, controls)": [on_slot, on_adj, controls],
}
results["seconds"] = time.perf_counter() - started
results["peak_GiB"] = t.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
(OUT / "results.json").write_text(json.dumps(results, indent=1, default=str))
for name in ("zero_shot", "one_number_threshold", "readout_only_769_numbers", "volume_only_one_site", "full_fine_tuning", "shuffled_labels"):
    print(f"{name:28s}", {k: round(v, 3) for k, v in results[name].items() if k != "words"})
print("mute:", {k: round(v["unseen"], 3) for k, v in mute.items()})
print("dictionary:", results["dictionary"])
print("SMOKE RUN, ignore the verdict" if SMOKE else json.dumps(results["verdict"], indent=1, default=str))
print(f"{results['seconds']:.0f} s, peak {results['peak_GiB']:.1f} GiB, results in {OUT}")
