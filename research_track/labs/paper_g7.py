"""When does the neuron basis help? A CPU analogue of the layer top-k experiment.

Run: python -m research_track.labs.paper_g7 --json g7.json --plot g7.png
Requires cached model and dataset files at the revisions below. No network calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

MODEL = "EleutherAI/pythia-70m"
MODEL_REV = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
PILE_REV = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
PARQUET = "data/train-00000-of-00001-4746b8785c874cc7.parquet"
WIDTH, K = 2048, 160
SEEDS = (11, 29, 47)
PROMPT = "The winner was Alice {}. The winner was Alice"
SURNAMES = """
Briggs Neal Chen Campbell Lee Carter Turner King Allen Garcia Cruz Ford Parker
Clark Hall Johnson Taylor Wilson Hill Lopez Davis Lewis Walker Wood Scott Nelson Reed
Rivera Wright Cooper Ross Morgan Young Butler Palmer Shaw Stewart Barnes Harris Bennett
Brooks Mitchell Parker Bell Baker Kelly White Green Roberts Adams Brown Moore Hall
Hayes Lane Jones Murray Cook Edwards Phillips Hunt Martin Richardson Collins Gray
Miller Long Day Coleman Murphy Peterson Moore Jackson Rose Grant Evans Gordon Ellis Watson
Clarke Walsh Price Sanders Fisher Hayes Reid Hall Mills Wheeler Stone Reed Willis Taylor
Watts Harper Foster West Thomas Black Daniels Thomas Hughes Sullivan Mason Flores Knight
Freeman Boyd Brown Hall Davies Payne Wells Graham Harrison Simpson Peters Powell Knight
Stone Murphy Parker Lee Smith Matthews Fox Lynch Jenkins Williams Daly Bailey Wilson Brooks
Palmer Burns Holmes Marshall Ramirez Kim Nguyen Rodriguez Romero Bryant Ryan Wang Rogers
Chase Torres Armstrong Collins Butler Bishop Hughes Fuller Kennedy Ford Patel Ray Mayer
Houston Gonzalez Boyd Ferguson Newton Perry Hughes Harvey Fields Gilbert Jordan Myers
"""
CELLS = ("native dynamic", "native permanent", "rotated dynamic", "rotated permanent")


def select(z: Tensor, k: int, fixed: Tensor | None = None) -> Tensor:
    """Return a boolean keep mask with k slots per row, including possible zeroes."""
    if not 0 < k <= z.shape[-1]:
        raise ValueError("Check the activation budget.")
    if fixed is not None:
        return fixed.expand_as(z)
    ids = z.abs().topk(k, dim=-1, sorted=False).indices
    return torch.zeros_like(z, dtype=torch.bool).scatter_(-1, ids, True)


def kl(clean: Tensor, edited: Tensor) -> Tensor:
    """One forward KL per position from raw logits [..., vocab], in nats."""
    lp = clean.log_softmax(-1)
    return (lp.exp() * (lp - edited.log_softmax(-1))).sum(-1)


def interaction(nd, nf, rd, rf):
    """Extra KL saved by choosing anew per token in the native basis."""
    return (nf - nd) - (rf - rd)


def check(select_fn, kl_fn, interaction_fn):
    """Check learner functions on tiny signed activations and asymmetric distributions."""
    z = torch.tensor(
        [
            [[-7.0, 3.0, 2.0], [1.0, 2.0, -4.0]],
            [[4.0, -4.0, 0.0], [0.0, 0.0, 0.0]],
        ]
    )
    for k in (1, 2, 3):
        keep = select_fn(z, k)
        assert keep.dtype == torch.bool and keep.shape == z.shape, "Return one Boolean per entry."
        assert (keep.sum(-1) == k).all(), (
            f"Keep exactly {k} slots on each row, even at ties and zeros."
        )
        # Either index wins a tie. Compare retained magnitudes, never tied indices.
        actual = z[keep].abs().reshape(*z.shape[:-1], k).sort(descending=True).values
        expected = z.abs().sort(descending=True).values[..., :k]
        assert torch.equal(actual, expected), (
            "Keep the largest magnitudes, including negative entries."
        )
    fixed = torch.tensor([False, True, False])
    mask = select_fn(z, 1, fixed)
    assert mask.dtype == torch.bool and torch.equal(mask, fixed.expand_as(z)), (
        "Reuse the fixed mask."
    )
    p = torch.tensor([[[0.8, 0.2], [0.5, 0.5]]])
    q = p.flip(1)
    # D(.8 || .5) differs from D(.5 || .8), even though the mean is the same.
    expected = torch.tensor([[0.19274476, 0.22314355]])
    torch.testing.assert_close(kl_fn(p.log(), q.log()), expected)
    assert interaction_fn(2, 8, 3, 5) == 4
    print("Signed masks, fixed masks, KL direction and the interaction passed.")


def rotation(d: int, seed: int) -> Tensor:
    gen = torch.Generator().manual_seed(seed)
    # FP32 round trips can amplify across all six layers. Do the change of
    # basis in double precision and return to model dtype before the write.
    noise = torch.randn(d, d, generator=gen, dtype=torch.float32)
    q, r = torch.linalg.qr(noise.double())
    q *= r.diag().sign()
    if torch.linalg.slogdet(q).sign < 0:
        q[0].neg_()
    return q


def windows(texts, encode):
    """One row per window. Deduplicate identical 16-token prefixes across all splits."""
    rows, seen = [], set()
    for i, text in enumerate(texts):
        ids = encode(text)
        key = tuple(ids[:16])
        if len(ids) >= 33 and key not in seen:
            rows.append((i, ids[:33]))
            seen.add(key)
            if len(rows) == 100:
                return [i for i, _ in rows], torch.tensor([ids for _, ids in rows])
    raise ValueError("Need 100 distinct windows.")


def name_panel(encode, seen: set[int]):
    labels, targets, prompts = [], [], []
    erased = encode(PROMPT.format("Smith"))
    for name in dict.fromkeys(SURNAMES.split()):
        suffix = encode(" " + name)
        if len(suffix) != 1 or suffix[0] in seen or name == "Smith":
            continue
        prompt = PROMPT.format(name)
        ids = encode(prompt)
        assert encode(prompt + " " + name) == ids + suffix
        assert len(ids) == len(erased)
        assert [x for x, y in zip(ids, erased, strict=True) if x != y] == suffix
        labels.append(name)
        targets.append(suffix[0])
        prompts.append(ids)
        if len(labels) == 64:
            break
    if len(set(targets)) != 64:
        raise ValueError("Need 64 distinct held-out names.")
    return labels, torch.tensor(prompts), torch.tensor(targets), torch.tensor(erased)[None]


def load():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from transformers import GPTNeoXForCausalLM

    path = hf_hub_download(
        "NeelNanda/pile-10k", PARQUET, revision=PILE_REV, repo_type="dataset", local_files_only=True
    )
    tok_path = hf_hub_download(MODEL, "tokenizer.json", revision=MODEL_REV, local_files_only=True)
    tokenizer = Tokenizer.from_file(tok_path)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    batches = pq.ParquetFile(path).iter_batches(64, columns=["text"], use_threads=False)
    row_ids, data = windows((s for b in batches for s in b.column(0).to_pylist()), encode)
    names = name_panel(encode, set(data[:48].flatten().tolist()))
    model = GPTNeoXForCausalLM.from_pretrained(
        MODEL,
        revision=MODEL_REV,
        dtype=torch.float32,
        attn_implementation="eager",
        use_safetensors=True,
        local_files_only=True,
    ).eval()
    assert model.config.intermediate_size == WIDTH and len(model.gpt_neox.layers) == 6
    return row_ids, data, names, model


def forward(model, ids, apply=None, last=False):
    """Run the same intervention before every down projection, removing hooks on exceptions."""
    calls = []

    def make_hook(layer):
        def replace(_module, inputs):
            assert apply is not None
            calls.append(layer)
            return (apply(layer, inputs[0]),)

        return replace

    with ExitStack() as stack:
        if apply is not None:
            for i, layer in enumerate(model.gpt_neox.layers):
                down = layer.mlp.dense_4h_to_h
                stack.enter_context(down.register_forward_pre_hook(make_hook(i)))
        result = model(ids, use_cache=False, logits_to_keep=int(last)).logits
    if apply is not None and calls != list(range(len(model.gpt_neox.layers))):
        raise RuntimeError("Missed or repeated an MLP.")
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite logits.")
    return result


def fit(model, train, bases):
    """On clean TRAIN only, maximize retained squared activation with one mask per layer."""
    sums = torch.zeros(len(bases), 6, WIDTH, dtype=torch.float64)

    def collect(layer, h):
        for i, q in enumerate(bases):
            z = h if q is None else h.to(q.dtype) @ q
            sums[i, layer] += z.square().sum((0, 1), dtype=torch.float64)
        return h

    for batch in train.split(8):
        forward(model, batch, collect, last=True)
    # Equal counts for every coordinate, so mean and sum give the same mask.
    return select(sums, K)


class Edit:
    def __init__(self, mode, q=None, fixed=None, seed=0, choose=select):
        self.mode, self.q, self.fixed, self.choose = mode, q, fixed, choose
        self.rng = torch.Generator().manual_seed(seed)
        self.counts = torch.zeros(6, WIDTH, dtype=torch.int64)
        self.energy = self.total = 0.0

    def __call__(self, layer, h):
        q = self.q
        z = h if q is None else h.to(q.dtype) @ q
        if self.mode == "wrong":
            return z.to(h.dtype)  # Deliberately omit the inverse even though all entries survive.
        k = WIDTH if self.mode == "all" else K
        fixed = None if self.fixed is None else self.fixed[layer]
        scores = torch.rand(z.shape, generator=self.rng) if self.mode == "random" else z
        keep = self.choose(scores, k, fixed)
        if keep.shape != z.shape or keep.dtype != torch.bool or (keep.sum(-1) != k).any():
            raise ValueError("Expected exactly k booleans per layer and token.")
        kept = z * keep
        self.counts[layer] += keep.sum((0, 1))
        self.energy += kept.square().sum().item()
        self.total += z.square().sum().item()
        return kept if q is None else (kept @ q.T).to(h.dtype)


def arms(qs, permanent, choose, dev=False):
    yield "identity", Edit("all", choose=choose)
    for i, (seed, q) in enumerate(zip(SEEDS, qs, strict=True)):
        if dev or i == 0:
            yield f"round trip {seed}", Edit("all", q, choose=choose)
    yield "wrong inverse", Edit("wrong", qs[0])
    if dev:
        return
    yield CELLS[0], Edit("dynamic", choose=choose)
    yield CELLS[1], Edit("permanent", fixed=permanent[0], choose=choose)
    for i, (seed, q) in enumerate(zip(SEEDS, qs, strict=True)):
        yield f"{CELLS[2]} {seed}", Edit("dynamic", q, choose=choose)
        yield f"{CELLS[3]} {seed}", Edit("permanent", q, permanent[i + 1], choose=choose)
        yield f"random {seed}", Edit("random", seed=seed, choose=choose)


def verify(label, clean, changed, divergence):
    error = (clean - changed).abs().max().item()
    if not torch.isfinite(divergence).all():
        raise ValueError("Nonfinite KL.")
    if label == "identity" and error != 0:
        raise ValueError("Identity changed logits.")
    if label.startswith("round trip") and (error > 0.01 or abs(divergence.mean().item()) > 1e-5):
        raise ValueError("Check the inverse rotation.")
    if label == "wrong inverse" and divergence.mean().item() < 0.001:
        raise ValueError("Omitting the inverse had too little effect.")
    return error


def choice(logits, targets):
    """A two-choice tournament in each adjacent pair, with both directions scored."""
    foil = targets.reshape(-1, 2).flip(1).flatten()
    rows = torch.arange(len(targets))
    delta = logits[rows, targets] - logits[rows, foil]
    return (delta > 0).float() + 0.5 * (delta == 0).float()


def measure(model, text, rare, names, experiments, kl_fn):
    """Store paired document means and per-name indicators, never the full logits."""
    _, prompts, targets, erased = names
    records: dict[str, dict[str, Any]] = {
        label: {"kl": [], "nll": [], "correct": [], "rare": [], "max_error": 0.0}
        for label in experiments
    }
    for batch, unseen in zip(text.split(4), rare.split(4), strict=True):
        x, y = batch[:, :-1], batch[:, 1:]
        clean = forward(model, x)
        for label, edit in experiments.items():
            raw = clean if edit is None else forward(model, x, edit)
            div = kl_fn(clean, raw)
            nll = -raw.log_softmax(-1).gather(-1, y[..., None]).squeeze(-1)
            correct = raw.argmax(-1) == y
            rec = records[label]
            rec["max_error"] = max(rec["max_error"], verify(label, clean, raw, div))
            rec["kl"].extend(div.mean(1).tolist())
            rec["nll"].extend(nll.mean(1).tolist())
            rec["correct"].extend(correct.sum(1).tolist())
            rec["rare"].extend((correct & unseen).sum(1).tolist())

    for label, edit in experiments.items():
        rec = records[label]
        if edit is not None and edit.mode != "wrong":
            rec["energy"] = edit.energy / edit.total
            rec["coverage"] = (edit.counts > 0).double().mean().item()
            rec["max_frequency"] = edit.counts.max().item() / rare.numel()
        logits = torch.cat([forward(model, x, edit, last=True)[:, -1] for x in prompts.split(16)])
        rec["choice"] = choice(logits, targets).tolist()
        rec["top1"] = (logits.argmax(-1) == targets).int().tolist()

    baseline = forward(model, erased, last=True)[:, -1].expand(len(targets), -1)
    erased_score = choice(baseline, targets).mean().item()
    assert erased_score == 0.5
    return records, erased_score


@torch.inference_mode()
def run(choose=select, kl_fn=kl):
    torch.set_num_threads(1)
    row_ids, data, names, model = load()
    print(
        "Pythia loaded. Fitting masks on TRAIN and checking rotations on DEV.",
        file=sys.stderr,
        flush=True,
    )
    train, dev, test = data.split([48, 4, 48])
    qs = [rotation(WIDTH, seed) for seed in SEEDS]
    permanent = fit(model, train[:, :-1], [None, *qs])
    clean = forward(model, dev[:, :-1])
    controls = {}
    for label, edit in arms(qs, permanent, choose, dev=True):
        raw = forward(model, dev[:, :-1], edit)
        div = kl_fn(clean, raw)
        controls[label] = {"max_error": verify(label, clean, raw, div), "kl": div.mean().item()}
    del raw, clean
    rare = ~torch.isin(test[:, 1:], train.flatten())
    if not rare.any():
        raise ValueError("No TRAIN-absent targets.")
    experiments = {"clean": None, **dict(arms(qs, permanent, choose))}
    print(
        "DEV passed. Scoring 48 TEST documents and 32 surname pairs.", file=sys.stderr, flush=True
    )
    records, erased = measure(model, test, rare, names, experiments, kl_fn)
    return {
        "rows": row_ids,
        "names": names[0],
        "targets": names[2].tolist(),
        "dev": controls,
        "rare_n": rare.sum(1).tolist(),
        "erased": erased,
        "records": records,
    }


def pool(result, field, cell):
    records = result["records"]
    keys = [cell] if cell in records else [f"{cell} {seed}" for seed in SEEDS]
    return np.mean([records[key][field] for key in keys], axis=0)


def estimates(result, contrast=interaction):
    """Use one resampled index throughout each row of paired observations."""

    def ci(values, seed):
        rng = np.random.default_rng(seed)
        draws = rng.choice(values, (4096, len(values)), replace=True)
        return [float(values.mean()), *np.quantile(draws.mean(1), [0.025, 0.975]).tolist()]

    nd, nf, rd, rf = (pool(result, "kl", c) for c in CELLS)
    delta = pool(result, "choice", CELLS[0]) - pool(result, "choice", CELLS[1])
    effects = {
        "native permanent - dynamic": nf - nd,
        "rotated permanent - dynamic": rf - rd,
        "rotated - native dynamic": rd - nd,
        "random - native dynamic": pool(result, "kl", "random") - nd,
        "interaction": contrast(nd, nf, rd, rf),
    }
    out = {name: ci(values, 20261227) for name, values in effects.items()}
    out["native dynamic - permanent (name pp)"] = ci(100 * delta.reshape(-1, 2).mean(1), 20261228)
    return out


def describe(result, contrast=interaction):
    n = len(result["rare_n"]) * 32
    print(
        f"TEST text: {n} predictions, {sum(result['rare_n'])} TRAIN-absent targets. "
        f"TEST names: {len(result['names'])} trials. Erased: {result['erased']:.1%}."
    )
    print("condition                KL      NLL   text   rare   pair   top1   energy  coverage")
    for cell in result["records"]:
        r = result["records"][cell]
        print(
            f"{cell:21} {np.mean(r['kl']):7.4f} {np.mean(r['nll']):7.4f}"
            f" {sum(r['correct']):6} {sum(r['rare']):6} {sum(r['choice']):6g} {sum(r['top1']):6}"
            f" {r.get('energy', 1):8.3f} {r.get('coverage', 1):9.3f}"
        )
    for label, (value, lo, hi) in estimates(result, contrast).items():
        print(f"{label:38} {value:8.4f} [{lo:.4f}, {hi:.4f}]")
    if np.mean(result["records"]["clean"]["choice"]) <= 0.6:
        print("Clean name performance too low to interpret.")
    if pool(result, "kl", "random").mean() <= pool(result, "kl", CELLS[0]).mean():
        print("Selectivity check failed.")


def plot(result):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 4.5), layout="constrained")
    left, right = fig.subplots(1, 2)
    for ax, field, scale, title, units in [
        (left, "kl", 1, "Next-token damage", "KL(clean ‖ edited), nats"),
        (right, "choice", 100, "Copying a surname", "Two-choice accuracy (%)"),
    ]:
        for i, (name, color) in enumerate([("Native", "#006b63"), ("Rotated", "#a23b12")]):
            cells = CELLS[2 * i : 2 * i + 2]
            y = [pool(result, field, c).mean() * scale for c in cells]
            ax.plot([0, 1], y, "o-", color=color, label=name, lw=2.5)
            if i:
                for seed in SEEDS:
                    ys = [pool(result, field, f"{c} {seed}").mean() * scale for c in cells]
                    ax.scatter([0, 1], ys, facecolors="none", edgecolors=color, s=70)
        for cell, label, color, style in [
            ("clean", "Intact", "#14274a", ":"),
            ("random", "Random", "#695886", "--"),
            ("wrong inverse", "Inverse omitted", "#6a7074", "-."),
        ]:
            ax.axhline(pool(result, field, cell).mean() * scale, color=color, ls=style, label=label)
        ax.set(
            xticks=[0, 1],
            xticklabels=["Per token", "Permanent"],
            xlim=(-0.2, 1.2),
            title=title,
            ylabel=units,
        )
        ax.spines[["right", "top"]].set_visible(False)
    right.set_ylim(-3, 103)
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncols=5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Save per-document and per-name measurements.")
    parser.add_argument("--plot", type=Path, help="Save both panels as a figure.")
    parser.add_argument("--read", type=Path, help="Reuse saved measurements without inference.")
    args = parser.parse_args()
    check(select, kl, interaction)
    result = json.loads(args.read.read_text()) if args.read else run()
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    describe(result)
    if args.plot:
        plot(result).savefig(args.plot, dpi=160)


if __name__ == "__main__":
    main()
