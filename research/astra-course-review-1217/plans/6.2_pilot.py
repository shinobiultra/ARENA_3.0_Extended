"""Pilot for the 6.2 rework: which signature figure? NOT YET RUN (written 2026-12-26 while the laptop was full).

    A (proposed)  three word-by-word squares: what each feature READS, whether steering makes the model SAY THE SAME WORD,
                  and whether it makes it SAY THE WORD THAT FOLLOWS ("Hong" -> "Kong").
    B             the review's flip map: 16 ambiguous stems x dose, computing against everyday continuation.
    C             scatter over features: how well each one detects a word against how well it steers.

Stage 1, no download, CPU, 4 threads, 1-2 minutes (GPT-2 small and its layer-8 SAE are in the Hugging Face cache):
    cd /home/bitwise/Documents/ARENA_3.0_Extended
    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python ~/.cache/arena-lessons/plans/6.2_pilot.py --backend gpt2 --layer 8
Stage 2, only if stage 1 passes: Gemma 3 1B, small GPU lane, under 5 minutes and about 4 GB. It first downloads 2.2 GB
(gated; the weights are no longer in the cache), and 0.6 GB more with --width 65k:
    bash ~/.cache/arena-lessons/tools/gpu_small.sh .venv/bin/python ~/.cache/arena-lessons/plans/6.2_pilot.py --backend gemma --layer 13

EXPECT for A (guesses, nothing here is measured): reads >= .80 of words on held-out carriers; the pasted word itself puts its
follower first for >= .90; steering hits the FOLLOWER for >= .50 and the SAME WORD for <= .20, at <= 4x the natural activation.
KILL A if   follower < .30 in both SAE widths, or same-word >= follower (features simply say what they read), or the misses
            stay inside the word's own group (then a feature is a topic, not a word), or reads < .60 (no word features).
B wins if   >= 10 of 16 stems flip for the technical feature, <= 3 for every random direction, and A is dead.
C wins if   the best detector is the best lever for < 25% of words and A is dead. (C can join Part 3 even if A wins.)
A random or constant answer hits 1/n of the words in every square of A.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch as t

REPO = Path("/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/design")
sys.path.insert(0, str(REPO / "chapter6_sparse_feature_methods" / "exercises" / "part2_gemma_scope"))
import utils as lesson  # the current lesson's plumbing: pinned revisions, load_gemma, prompt sets

# Fixed before anything is run. Grouped, so that a feature which is only a topic paints a block and not a line.
PAIRS = {
    "places": "Hong Kong,Los Angeles,San Francisco,Las Vegas,Sri Lanka,Puerto Rico,Saudi Arabia,Buenos Aires,Tel Aviv,Abu Dhabi,Wall Street,Middle East,Soviet Union,United States,Silicon Valley",
    "politics": "Prime Minister,Supreme Court,White House,Vice President,Attorney General,Federal Reserve,Civil War,Nobel Prize,World Cup",
    "names": "Harry Potter,Donald Trump,Barack Obama,Elon Musk,Star Wars,Super Bowl,Red Sox,Santa Claus,Golden Gate,Black Friday,Taylor Swift",
    "food": "ice cream,peanut butter,olive oil,orange juice,soy sauce,maple syrup,hot dog",
    "tech": "machine learning,operating system,hard drive,source code,search engine,credit card,social media,neural networks",
    "everyday": "parking lot,swimming pool,climate change,heart attack,blood pressure,stock market,traffic light,living room,wedding ring",
}
CARRIERS_SELECT = ["They were talking about", "This page is about", "She had never heard of", "The first thing he mentioned was", "Yesterday we read about", "It all started with"]
CARRIERS_HELD = ["The teacher asked us about", "Nobody expected", "The next slide shows", "Everyone in the room knew", "He wrote a letter about", "The question was about"]
NEUTRAL_SELECT = ["I looked up and saw the", "My friend told me about the", "In the end it was the", "We walked past the"]
NEUTRAL_HELD = ["She opened the box and found the", "There is something about the", "He could not stop thinking of the", "The story is about the",
                "On the wall there was a picture of the", "They finally agreed on the", "The best part was the", "Nobody could explain the"]
STEMS = [  # stem, computing continuation, everyday continuation: frozen before any decoder row is read
    ("The port was", " listening for connections", " full of ships"), ("The mouse was", " not connected", " eating cheese"),
    ("The bug was", " fixed in the next release", " crawling on a leaf"), ("The driver was", " out of date", " very tired"),
    ("The shell was", " waiting for a command", " lying on the beach"), ("The cloud was", " storing our data", " dark and heavy"),
    ("The branch was", " merged into main", " covered in snow"), ("The server was", " down for maintenance", " bringing our drinks"),
    ("The memory was", " allocated on the heap", " still painful"), ("The thread was", " blocked by a lock", " too thin for the needle"),
    ("The key was", " stored in a hash table", " under the doormat"), ("The table was", " missing a column", " set for dinner"),
    ("The python was", " version three", " coiled around a branch"), ("The virus was", " deleted by the software", " making people sick"),
    ("The window was", " minimised on the screen", " broken by a stone"), ("The script was", " executed by the shell", " written for the actor"),
]
FRACTIONS = [0.1, 0.2, 0.4, 0.8]  # length of the added vector, as a share of the residual stream's typical length


class LM:
    """A language model, one SAE on its residual stream, and an edit of that stream."""

    def __init__(self, backend: str, layer: int, width: str, device: t.device):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        self.backend, self.device = backend, device
        if backend == "gemma":
            self.tok, self.model = lesson.load_gemma("chat", device)
            self.body, self.block = self.model.model, self.model.model.layers[layer]
            self.bos, self.scale = self.tok.bos_token_id, 1 + self.model.model.norm.weight.float()
            path = hf_hub_download(lesson.SAE_REPOS["chat"], f"resid_post/layer_{layer}_width_{width}_l0_small/params.safetensors", revision=lesson.SAE_REVISIONS["chat"])
            sae = {k: v.float().to(device) for k, v in load_file(path).items()}
            self.w_dec = sae["w_dec"]
            pre = lambda x: x @ sae["w_enc"] + sae["b_enc"]
            self.encode = lambda x: pre(x) * (pre(x) > sae["threshold"])
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained("gpt2")
            self.model = AutoModelForCausalLM.from_pretrained("gpt2", dtype=t.float32).to(device).eval()
            self.body, self.block = self.model.transformer, self.model.transformer.h[layer - 1]  # hook_resid_pre of `layer`
            self.bos, self.scale = self.tok.eos_token_id, self.model.transformer.ln_f.weight.float()
            path = hf_hub_download("jbloom/GPT2-Small-SAEs-Reformatted", f"blocks.{layer}.hook_resid_pre/sae_weights.safetensors")
            sae = {k: v.float().to(device) for k, v in load_file(path).items()}
            self.w_dec = sae["W_dec"]
            # trained on TransformerLens activations, which have their mean over d_model removed
            self.encode = lambda x: ((x - x.mean(-1, keepdim=True) - sae["b_dec"]) @ sae["W_enc"] + sae["b_enc"]).relu()
        self.model.requires_grad_(False)
        self.unembed = self.model.lm_head.weight.detach().float()

    def ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def batch(self, rows: list[list[int]]):
        """Left-padded ids (BOS first), mask of real tokens, positions counted from each row's BOS."""
        n = max(len(r) for r in rows) + 1
        ids, mask = t.full((len(rows), n), self.bos), t.zeros(len(rows), n, dtype=t.long)
        for i, r in enumerate(rows):
            ids[i, n - len(r) - 1:] = t.tensor([self.bos, *r])
            mask[i, n - len(r) - 1:] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        return {"input_ids": ids, "attention_mask": mask, "position_ids": (mask.cumsum(1) - 1).clamp(min=0)}

    @t.no_grad()
    def forward(self, inputs: dict, vec: t.Tensor | None = None, everywhere: bool = False):
        """(residual stream before the edit, final hidden states), adding vec[i] at row i's last token or at all but BOS."""
        seen, mask = {}, inputs["attention_mask"].bool()
        keep = mask & (mask.cumsum(1) > 1)
        if not everywhere:
            keep = t.zeros_like(keep)
            keep[:, -1] = True

        def hook(_module, _inputs, out):
            h = out[0] if isinstance(out, tuple) else out
            seen["x"] = h.detach().float()
            if vec is None:
                return out
            new = (h.float() + keep[..., None] * vec.to(self.device)[:, None]).to(h.dtype)
            return (new, *out[1:]) if isinstance(out, tuple) else new

        handle = self.block.register_forward_hook(hook)
        try:
            final = self.body(**inputs, use_cache=False).last_hidden_state
        finally:
            handle.remove()
        return seen["x"], final

    def resid_last(self, rows, chunk=256) -> t.Tensor:
        return t.cat([self.forward(self.batch(rows[s:s + chunk]))[0][:, -1] for s in range(0, len(rows), chunk)])

    @t.no_grad()
    def next_logp(self, rows, columns, vec=None, targets=None, chunk=256):
        """Log-probabilities of the tokens in `columns` after each row, and the rank of targets[i] in the whole vocabulary."""
        logps, ranks = [], []
        for s in range(0, len(rows), chunk):
            _, final = self.forward(self.batch(rows[s:s + chunk]), None if vec is None else vec[s:s + chunk])
            lp = self.model.lm_head(final[:, -1]).float().log_softmax(-1)
            logps.append(lp[:, columns])
            if targets is not None:
                ranks.append((lp > lp.gather(1, targets[s:s + chunk, None])).sum(-1))
        return t.cat(logps), t.cat(ranks) if ranks else None

    @t.no_grad()
    def continuation_logp(self, stem: str, continuation: str, vecs: t.Tensor) -> t.Tensor:
        """Mean log-probability per token of `continuation` after `stem`, one value per steering vector (all tokens edited)."""
        a, b = self.ids(stem), self.ids(continuation)
        inputs = self.batch([a + b] * len(vecs))
        _, final = self.forward(inputs, vecs, everywhere=True)
        lp = self.model.lm_head(final[:, -len(b) - 1:-1]).float().log_softmax(-1)
        return lp.gather(-1, t.tensor(b, device=self.device).expand(len(vecs), -1)[..., None])[..., 0].mean(-1)


unit = lambda x: x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)
hits = lambda m: (m.argmax(1) == t.arange(len(m), device=m.device)).float()
ranks_of = lambda x: np.argsort(np.argsort(x))


def candidate_a(lm: LM, out: Path) -> dict:
    a_ids, b_ids, names, groups = [], [], [], []
    for group, text in PAIRS.items():
        for pair in text.split(","):
            a, b = (lm.ids(" " + w) for w in pair.split())
            if len(a) == len(b) == 1 and a[0] not in a_ids + b_ids and b[0] not in a_ids + b_ids:
                a_ids, b_ids, names, groups = a_ids + a, b_ids + b, names + [pair], groups + [group]
    n, dev = len(names), lm.device
    A, B = t.tensor(a_ids, device=dev), t.tensor(b_ids, device=dev)
    columns, group_id = t.cat([A, B]), t.tensor([list(PAIRS).index(g) for g in groups], device=dev)
    print(f"{n} pairs with two single tokens; a random or constant answer hits {1 / n:.3f}")

    # READ: pick one feature per word on six carriers, look at it on six others
    after = lambda texts: lm.resid_last([lm.ids(c) + [a] for c in texts for a in a_ids]).view(len(texts), n, -1)
    select, held = after(CARRIERS_SELECT), after(CARRIERS_HELD)
    act_select, act_held = lm.encode(select).mean(0), lm.encode(held).mean(0)  # (word, feature)
    margin = act_select - (act_select.sum(0) - act_select) / (n - 1)
    top8 = margin.topk(8, dim=1).indices
    feature = top8[:, 0]
    reads = act_held[:, feature].T  # (feature of word i, word j)
    natural = act_select[t.arange(n), feature] * lm.w_dec[feature].norm(dim=-1)
    typical = lm.resid_last([lm.ids(p) for p in NEUTRAL_SELECT]).norm(dim=-1).mean()
    print(f"distinct features {len(set(feature.tolist()))}/{n}; reads the right word (held-out carriers) {hits(reads).mean():.2f}")
    print(f"natural activation, as a share of the residual length: median {(natural / typical).median():.3f}, max {(natural / typical).max():.3f}")

    # LEVERS, all of the same length
    generator = t.Generator().manual_seed(0)
    levers = {
        "SAE feature": unit(lm.w_dec[feature]),
        "mean difference": unit(select.mean(0) - select.mean((0, 1))),
        "unembedding row of the word": unit((lm.unembed[A] - lm.unembed.mean(0)) * lm.scale),
        "random direction": unit(t.randn(n, lm.w_dec.shape[1], generator=generator)).to(dev),
    }

    def steer(directions: t.Tensor, length, prompts: list[str], targets: t.Tensor):
        """Change in log-probability (row, 2n columns), averaged over prompts, and how often targets[i] comes first or in the top 5."""
        base, _ = lm.next_logp([lm.ids(p) for p in prompts], columns)
        rows = [lm.ids(p) for _ in range(len(directions)) for p in prompts]
        repeat = lambda x: x.repeat_interleave(len(prompts), 0)
        lp, rank = lm.next_logp(rows, columns, repeat(directions * length), repeat(targets))
        change = (lp.view(len(directions), len(prompts), -1) - base).mean(1)
        return change[:, :n], change[:, n:], (rank == 0).float().mean(), (rank < 5).float().mean()

    results, squares = {}, {}
    for name, d in levers.items():
        best = max(FRACTIONS, key=lambda f: float(hits(steer(d, f * typical, NEUTRAL_SELECT, B)[1]).mean()))  # dose from other prompts
        for f in FRACTIONS:
            same, follower, first, five = steer(d, f * typical, NEUTRAL_HELD, B)
            wrong = hits(follower) == 0
            in_group = (group_id[follower.argmax(1)] == group_id)[wrong].float().mean() if wrong.any() else t.tensor(float("nan"))
            print(f"{name:<28} length {f:.1f} ({float(f * typical / natural.median()):4.1f}x natural){' <- chosen' if f == best else '          '}"
                  f" same word {hits(same).mean():.2f}  follower {hits(follower).mean():.2f}  follower first of all tokens {first:.2f}, top five {five:.2f}  misses in own group {in_group:.2f}")
            if f == best:
                results[name] = dict(dose=f, times_natural=float(f * typical / natural.median()), same=float(hits(same).mean()), follower=float(hits(follower).mean()), first=float(first), own_group_misses=float(in_group))
                squares[name] = (same, follower)

    # The baseline that needs no lever: write the word into the prompt. And the direct path: decoder row times unembedding.
    base, _ = lm.next_logp([lm.ids(p) for p in NEUTRAL_HELD], columns)
    pasted_rows = [lm.ids(p) + [a] for a in a_ids for p in NEUTRAL_HELD]
    lp, rank = lm.next_logp(pasted_rows, columns, targets=B.repeat_interleave(len(NEUTRAL_HELD)))
    pasted = (lp.view(n, len(NEUTRAL_HELD), -1) - base).mean(1)[:, n:]
    direct = levers["SAE feature"] * lm.scale
    direct_same, direct_follower = direct @ lm.unembed[A].T, direct @ lm.unembed[B].T
    print(f"pasting the word: follower {hits(pasted).mean():.2f}, first of all tokens {(rank == 0).float().mean():.2f}")
    print(f"direct path only (decoder row x unembedding): same word {hits(direct_same).mean():.2f}, follower {hits(direct_follower).mean():.2f}")

    # NEEDED? Remove the feature where the word is really there; controls remove the same length along other directions
    x = lm.resid_last(pasted_rows)
    row = t.arange(n, device=dev).repeat_interleave(len(NEUTRAL_HELD))
    amount = lm.encode(x)[t.arange(len(x)), feature[row]] * lm.w_dec[feature[row]].norm(dim=-1)
    own = lambda values: values[t.arange(len(x)), n + row]
    for name, d in {"its feature": levers["SAE feature"], "another word's feature": levers["SAE feature"].roll(1, 0), "a random direction": levers["random direction"]}.items():
        gone, _ = lm.next_logp(pasted_rows, columns, -amount[:, None] * d[row])
        print(f"word present, removing {name:<24}: follower's log-probability {float((own(gone) - own(lp)).mean()):+.2f} (pasting had added {float(pasted.diag().mean()):+.2f})")

    # Candidate C: among eight detectors of each word, is the best detector the best lever?
    f = results["SAE feature"]["dose"]
    reader, writer = np.zeros((n, 8)), np.zeros((n, 8))
    for k in range(8):
        change = steer(unit(lm.w_dec[top8[:, k]]), f * typical, NEUTRAL_SELECT, B)[1]
        writer[:, k] = (change.diag() - (change.sum(1) - change.diag()) / (n - 1)).cpu()
        r = act_held[:, top8[:, k]].T
        reader[:, k] = ((r.diag() - (r.sum(1) - r.diag()) / (n - 1)) / r.max(1).values.clamp(min=1e-6)).cpu()
    agree = float((writer.argmax(1) == 0).mean())
    rho = float(np.corrcoef(ranks_of(reader.ravel()), ranks_of(writer.ravel()))[0, 1])
    print(f"C: the top detector is the best of eight levers for {agree:.2f} of words (chance .125); rank correlation detect-steer {rho:+.2f}")

    same, follower = squares["SAE feature"]
    top = float(t.cat([same, follower]).abs().quantile(0.99))
    fig, axes = plt.subplots(1, 4, figsize=(24, 6.6))
    panels = [(reads / reads.max(1, keepdim=True).values.clamp(min=1e-6), "1. fires on the word ...", names, 0, 0, 1, "Greys"),
              (same, "2. steering makes it say the same word ...", names, 0, -top, top, "RdBu_r"),
              (follower, "3. steering makes it say the word that follows ...", names, 1, -top, top, "RdBu_r"),
              (pasted, "4. writing the word instead: the word that follows ...", names, 1, -top, top, "RdBu_r")]
    for ax, (m, title, labels, half, lo, hi, cmap) in zip(axes, panels):
        ax.imshow(m.cpu(), cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_xticks(range(n), [p.split()[half] for p in labels], rotation=90, fontsize=5)
        ax.set_yticks(range(n), [p.split()[0] for p in labels], fontsize=5)
        ax.set_title(title)
    axes[0].set_ylabel("feature picked for the word")
    fig.tight_layout()
    fig.savefig(out / "A_squares.png", dpi=150)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.scatter(reader.ravel(), writer.ravel(), s=10)
    ax.set(xlabel="how well it detects its word (held-out)", ylabel="how much it raises the follower", title=f"C: rank correlation {rho:+.2f}")
    fig.tight_layout()
    fig.savefig(out / "C_scatter.png", dpi=150)
    return dict(n=n, reads=float(hits(reads).mean()), pasted=float(hits(pasted).mean()), direct_same=float(hits(direct_same).mean()), direct_follower=float(hits(direct_follower).mean()), levers=results, top_detector_is_best_lever=agree, rank_correlation=rho)


def candidate_b(lm: LM, out: Path) -> dict:
    prompts, labels = lesson.prompts_and_labels(lesson.make_prompt_sets()["discovery"])
    inputs = lm.batch([lm.ids(p) for p in prompts])
    x, _ = lm.forward(inputs)
    mask = inputs["attention_mask"].bool()
    mask &= mask.cumsum(1) > 1
    acts = t.stack([lm.encode(row)[m].max(0).values for row, m in zip(x, mask)])
    labels = labels.to(lm.device)
    feature = int((acts[labels].mean(0) - acts[~labels].mean(0)).argmax())
    levers = {f"feature {feature}": unit(lm.w_dec[feature]), "mean difference": unit(x[labels][mask[labels]].mean(0) - x[~labels][mask[~labels]].mean(0))}
    for seed in range(3):
        levers[f"random {seed}"] = unit(t.randn(lm.w_dec.shape[1], generator=t.Generator().manual_seed(seed))).to(lm.device)
    typical = x[mask].norm(dim=-1).mean()
    doses = t.tensor([-0.4, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.4], device=lm.device)
    fig, axes = plt.subplots(1, len(levers), figsize=(4 * len(levers), 5), sharey=True)
    flips = {}
    for ax, (name, d) in zip(axes, levers.items()):
        vecs = doses[:, None] * typical * d
        m = t.stack([lm.continuation_logp(s, c, vecs) - lm.continuation_logp(s, e, vecs) for s, c, e in STEMS]).cpu()  # (stem, dose)
        flips[name] = int(((m[:, 1] < 0) & (m[:, -2] > 0)).sum())  # everyday at -0.2, computing at +0.2
        ax.imshow(m, cmap="RdBu", vmin=-2, vmax=2, aspect="auto")
        ax.set_xticks(range(len(doses)), [f"{v:+.2f}" for v in doses.tolist()], rotation=90)
        ax.set_yticks(range(len(STEMS)), [s for s, _, _ in STEMS])
        ax.set_title(f"{name}: {flips[name]} of {len(STEMS)} flip")
    fig.tight_layout()
    fig.savefig(out / "B_flip_map.png", dpi=150)
    print("B: stems that flip between -0.2 and +0.2 of the residual length:", flips)
    return flips


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["gpt2", "gemma"], default="gpt2")
    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument("--width", default="16k")
    parser.add_argument("--out", default=str(Path.home() / ".cache/arena-lessons/scratch/s6_2"))
    args = parser.parse_args()
    t.set_num_threads(4)
    start, device = time.time(), t.device("cuda" if t.cuda.is_available() else "cpu")
    layer = args.layer if args.layer is not None else (13 if args.backend == "gemma" else 8)
    out = Path(args.out) / f"{args.backend}_L{layer}_{args.width}"
    out.mkdir(parents=True, exist_ok=True)
    lm = LM(args.backend, layer, args.width, device)
    summary = {"A": candidate_a(lm, out), "B": candidate_b(lm, out)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    a, f = summary["A"], summary["A"]["levers"]["SAE feature"]
    keep = a["reads"] >= 0.8 and a["pasted"] >= 0.9 and f["follower"] >= 0.5 and f["follower"] - f["same"] >= 0.3 and f["times_natural"] <= 4
    dead = f["follower"] < 0.3 or f["same"] >= f["follower"] or a["reads"] < 0.6 or f["own_group_misses"] > 0.7
    print(f"\nVERDICT on A: {'KEEP' if keep else 'DEAD here' if dead else 'UNCLEAR: look at A_squares.png'}   figures in {out}   {time.time() - start:.0f} s"
          + (f", peak {t.cuda.max_memory_allocated() / 2**30:.1f} GB" if device.type == "cuda" else ""))
