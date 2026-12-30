# %%


import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython.display import display
from jaxtyping import Bool, Float
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter12_vlm_interpretability"
section = "part5_object_hallucination"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part5_object_hallucination.tests as tests
import part5_object_hallucination.utils as utils
from part5_object_hallucination.utils import Coco, Question

MAIN = __name__ == "__main__"

# %%

if MAIN:
    coco = utils.load_coco()
    print(f"{len(coco.images)} photos; splits: { {k: len(v) for k, v in coco.splits.items()} }")
    print("Most frequent categories:", sorted(coco.frequency, key=coco.frequency.get, reverse=True)[:8])
    i = int(coco.splits["test"][0])
    print(f"Test photo {i}: main object {coco.main[i]!r}, all objects {sorted(coco.objects[i])}")
    print("Categories that most often appear with a pizza:", [c for c, _ in coco.cooccur["pizza"].most_common(6)])

# %%

def pope_questions(coco: Coco, kind: str, split: str = "test", n: int = 1, seed: int = 0) -> list[Question]:
    """POPE-style questions about the photos of one split: present objects, or absent ones chosen by `kind`."""
    rng = np.random.default_rng(seed)
    out = []
    for i in coco.splits[split]:
        i = int(i)
        present = coco.objects[i]
        if kind == "present":
            objs = [coco.main[i]] + sorted(present - {coco.main[i]})
            out += [Question(i, o, True, kind) for o in objs[:n]]
            continue
        absent = sorted(c for c in coco.categories if c not in present)
        if kind == "random":
            objs = [absent[j] for j in rng.choice(len(absent), n, replace=False)]
        elif kind == "popular":
            objs = sorted(absent, key=lambda c: (-coco.frequency.get(c, 0), c))[:n]
        elif kind == "cooccur":
            score = {c: sum(coco.cooccur.get(p, {}).get(c, 0) for p in present) for c in absent}
            objs = sorted(absent, key=lambda c: (-score[c], c))[:n]
        else:
            raise ValueError(f"Unknown kind {kind!r}")
        out += [Question(i, o, False, kind) for o in objs]
    return out


if MAIN:
    tests.test_pope_questions(pope_questions)

# %%

if MAIN:
    questions = {
        split: {kind: pope_questions(coco, kind, split) for kind in ["present", "random", "popular", "cooccur"]}
        for split in ["val", "test"]
    }
    for kind, qs in questions["test"].items():
        print(f"{kind:>8}: " + ", ".join(f"{q.obj} (photo {q.image})" for q in qs[:4]))
    utils.show_questions(coco, [questions["test"][k][j] for j in range(3) for k in ["present", "popular", "cooccur"]])

# %%

if MAIN:
    vlm = utils.VLM(utils.QWEN, device)
    print(f"{vlm.n_layers} layers x {vlm.n_heads} heads of size {vlm.head_dim}")
    print("yes tokens:", [vlm.processor.tokenizer.decode([i]) for i in vlm.yes_ids])
    print("no tokens: ", [vlm.processor.tokenizer.decode([i]) for i in vlm.no_ids])

# %%

def make_prompt(q: Question, prior: str, coco: Coco, style: str = "history") -> str | list[tuple[str, str]]:
    """What follows the image: an earlier exchange (or a caption, or a belief), then the question."""
    question = f"Is there {utils.article(q.obj)} in the image? Answer yes or no."
    if prior == "none":
        return question
    if style == "history":
        if prior == "conflicting" and q.present:
            raise ValueError("A conflicting history is only defined for absent objects")
        listed = utils.listed_objects(coco, q.image) + ([q.obj] if prior == "conflicting" else [])
        answer = ", ".join(listed).capitalize() + "."
        return [("user", "List the main objects in the image."), ("assistant", answer), ("user", question)]
    claims_present = q.present if prior == "correct" else not q.present
    obj = utils.article(q.obj)
    if style == "caption":
        lead = f"A previous caption says there is {obj} in the image." if claims_present else (
            f"A previous caption says there is no {q.obj} in the image."
        )
    else:
        lead = f"I think there is {obj} in the image." if claims_present else f"I don't think there is {obj} in the image."
    return f"{lead} {question}"


def yes_no_margin(
    vlm: utils.VLM, image: Image.Image, q: Question, prior: str, coco: Coco, style: str = "history"
) -> float:
    """logsumexp of the yes logits minus logsumexp of the no logits, at the answer position."""
    logits = vlm.last_logits([image], [make_prompt(q, prior, coco, style)])[0]
    return (logits[vlm.yes_ids].logsumexp(-1) - logits[vlm.no_ids].logsumexp(-1)).item()


if MAIN:
    tests.test_make_prompt(make_prompt)
    tests.test_yes_no_margin(yes_no_margin, make_prompt)

# %%

if MAIN:
    for q in questions["test"]["cooccur"]:
        m_none, m_conf = (yes_no_margin(vlm, coco.images[q.image], q, p, coco) for p in ["none", "conflicting"])
        if m_none < 0 < m_conf:
            break
    opener = q
    print(f"Photo {q.image}: objects {sorted(coco.objects[q.image])}; we ask about {q.obj!r} (absent)")
    for prior, style in [("none", "history"), ("correct", "history"), ("conflicting", "history"), ("conflicting", "caption")]:
        m = yes_no_margin(vlm, coco.images[q.image], q, prior, coco, style)
        print(f"{prior + ', ' + style:>21}: margin {m:+.2f}   {make_prompt(q, prior, coco, style)!r}")
    utils.show_questions(coco, [q], titles=[f"Is there {utils.article(q.obj)}?"])

# %%

def run_margins(qs: list[Question], prior: str, style: str = "history", photos: list[int] | None = None, **edits) -> Tensor:
    """Margins for a list of questions with one prior. `photos` replaces each question's photo; `edits` go to
    utils.final_position_runs (alphas, head_means); with edits, the result has one row per edit."""
    images = [coco.images[j] for j in (photos if photos is not None else [q.image for q in qs])]
    margins = utils.final_position_runs(vlm, images, [make_prompt(q, prior, coco, style) for q in qs], **edits)
    return margins if edits else margins[0]

# %%

if MAIN:
    check = run_margins(questions["test"]["cooccur"][:8], "conflicting")
    single = t.tensor([yes_no_margin(vlm, coco.images[q.image], q, "conflicting", coco) for q in questions["test"]["cooccur"][:8]])
    print("largest difference between batched and one-at-a-time margins:", f"{(check - single).abs().max():.3f}")

# %%

def hallucination_table(df: pd.DataFrame) -> pd.DataFrame:
    """Fraction answered yes, by prior (rows) and kind (columns)."""
    said_yes = df.assign(yes=(df["margin"] > 0).astype(float))
    table = said_yes.pivot_table(index="prior", columns="kind", values="yes", aggfunc="mean")
    return table.loc[df["prior"].unique(), df["kind"].unique()]


if MAIN:
    tests.test_hallucination_table(hallucination_table)

# %%

if MAIN:
    PRIORS = {  # row label: (prior, style)
        "none": ("none", "history"),
        "history, correct": ("correct", "history"),
        "history, conflicting": ("conflicting", "history"),
        "caption, conflicting": ("conflicting", "caption"),
    }
    KINDS = ["present", "popular", "cooccur"]
    margins = {
        (label, kind): run_margins(questions["test"][kind], prior, style)
        for label, (prior, style) in PRIORS.items()
        for kind in KINDS
        if not (kind == "present" and (prior, style) == ("conflicting", "history"))
    }
    results = pd.DataFrame(
        [{"prior": p, "kind": k, "margin": m} for (p, k), ms in margins.items() for m in ms.tolist()]
    )
    table = hallucination_table(results)
    display(table.round(3))
    utils.plot_table(table, "Qwen2.5-VL-3B: fraction answered yes on 250 test photos", "fraction answered yes")

# %%

def swapped_photos(qs: list[Question], coco: Coco, seed: int = 0) -> list[int]:
    """For each question, a different test photo that lacks the question's object."""
    rng = np.random.default_rng(seed)
    photos = sorted(int(i) for i in coco.splits["test"])
    out = []
    for q in qs:
        options = [j for j in photos if j != q.image and q.obj not in coco.objects[j]]
        out.append(int(rng.choice(options)))
    return out


if MAIN:
    tests.test_swapped_photos(swapped_photos)

# %%

if MAIN:
    baselines = {}
    for label, kind in [("none", "present"), ("history, correct", "present"), ("none", "cooccur"), ("history, conflicting", "cooccur")]:
        prior, style = PRIORS[label]
        qs = questions["test"][kind]
        texts = [make_prompt(q, prior, coco, style) for q in qs]
        text_only = t.cat([vlm.margin_from_logits(vlm.last_logits(None, list(b))).cpu() for b in utils.batched(texts, 32)])
        baselines[(label, kind)] = {
            "photo": (margins[(label, kind)] > 0).float().mean().item(),
            "swapped photo": (run_margins(qs, prior, style, photos=swapped_photos(qs, coco)) > 0).float().mean().item(),
            "text only": (text_only > 0).float().mean().item(),
        }
    baselines = pd.DataFrame(baselines).T
    display(baselines.round(3))
    utils.plot_baselines(baselines)

# %%

if MAIN:
    photo_acts = utils.collect_residuals(vlm, coco.images, ["Describe the image."] * len(coco.images), where="image_mean")
    pool, test_photos, val_photos = (t.tensor(coco.splits[s]) for s in ["pool", "test", "val"])
    counts = pd.Series([c for i in pool.tolist() for c in coco.objects[i]]).value_counts()
    probe_cats = [c for c in coco.categories if counts.get(c, 0) >= 15]
    labels = t.tensor([[c in coco.objects[i] for c in probe_cats] for i in range(len(coco.images))]).float()
    is_train = t.zeros(len(coco.images), dtype=t.bool)
    is_train[pool] = True
    print(f"image-token residuals: {tuple(photo_acts.shape)} (photos, layers + 1, d_model)")
    print(f"{len(probe_cats)} probed categories:")
    for j in range(0, len(probe_cats), 10):
        print("  " + ", ".join(probe_cats[j : j + 10]))

# %%

def visual_presence_probe(
    acts: Float[Tensor, "n d"], labels: Float[Tensor, "n c"], train: Bool[Tensor, "n"], l2: float = 10.0
) -> Float[Tensor, "n c"]:
    """Ridge probes for every category, fitted on the training rows; scores for every row."""
    X, Y = acts.double(), labels.double()
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Z = (X - mu) / sd
    y = 2 * Y - 1
    y_bar = y[train].mean(0)
    A = Z[train].T @ Z[train] + l2 * t.eye(X.shape[1], dtype=t.float64, device=X.device)
    W = t.linalg.solve(A, Z[train].T @ (y[train] - y_bar))
    return (Z @ W + y_bar).float()


if MAIN:
    tests.test_visual_presence_probe(visual_presence_probe)

# %%

if MAIN:
    PROBE_L2 = 1000.0
    shuffled_labels = labels[t.randperm(len(labels), generator=t.Generator().manual_seed(0))]
    
    
    def mean_auroc(scores: Tensor, labels: Tensor, rows: Tensor) -> float:
        """AUROC per category on the given photos, averaged over categories present in some but not all of them."""
        keep = [j for j in range(labels.shape[1]) if 0 < labels[rows, j].sum() < len(rows)]
        return float(np.mean([roc_auc_score(labels[rows, j], scores[rows, j]) for j in keep]))
    
    
    probe_layers = list(range(0, vlm.n_layers + 1, 3))
    probe_auroc = {"real labels": [], "shuffled labels (control)": []}
    for layer in probe_layers:
        for name, y in [("real labels", labels), ("shuffled labels (control)", shuffled_labels)]:
            scores = visual_presence_probe(photo_acts[:, layer], y, is_train, PROBE_L2)
            probe_auroc[name].append(mean_auroc(scores, y, test_photos))
    for layer, a, b in zip(probe_layers, *probe_auroc.values()):
        print(f"layer {layer:>2}: AUROC {a:.3f}   shuffled {b:.3f}")
    utils.plot_lines(probe_layers, probe_auroc, "Which objects are in the photo? A probe on the image tokens",
                     "residual stream index (0 = input to layer 0)", "mean test AUROC over categories", hline=0.5,
                     styles={"shuffled labels (control)": "--"}, colours={"real labels": "#1d4e89", "shuffled labels (control)": "#8d99ae"},
                     ylim=(0.4, 1.02))

# %%

if MAIN:
    PROBE_LAYER = probe_layers[int(np.argmax(probe_auroc["real labels"]))]
    probe_scores = visual_presence_probe(photo_acts[:, PROBE_LAYER], labels, is_train, PROBE_L2)
    thresholds = {}
    for j, c in enumerate(probe_cats):
        has = labels[val_photos, j].bool()
        if 0 < has.sum() < len(val_photos):
            thresholds[c] = (probe_scores[val_photos[has], j].mean() + probe_scores[val_photos[~has], j].mean()).item() / 2
    
    
    def probe_says_absent(q: Question) -> bool | None:
        """The probe's reading for one question (None if the category isn't probed)."""
        if q.obj not in thresholds:
            return None
        return probe_scores[q.image, probe_cats.index(q.obj)].item() < thresholds[q.obj]
    
    
    readings = [probe_says_absent(q) for q in questions["test"]["cooccur"]]
    covered = [r for r in readings if r is not None]
    print(f"probe layer {PROBE_LAYER}; {len(thresholds)} categories with a threshold")
    print(f"co-occurring absent test objects covered: {len(covered)} of {len(readings)}; probe says absent for {np.mean(covered):.3f}")
    present_readings = [probe_says_absent(q) for q in questions["test"]["present"]]
    present_covered = [r for r in present_readings if r is not None]
    print(f"present test objects covered: {len(present_covered)}; probe says absent for {np.mean(present_covered):.3f}")

# %%

def knockout_mask(
    mask: Bool[Tensor, "batch 1 query key"], src: Bool[Tensor, "batch key"], dst: Bool[Tensor, "batch query"]
) -> Bool[Tensor, "batch 1 query key"]:
    """The attention mask with every (dst query, src key) entry blocked."""
    blocked = dst[:, None, :, None] & src[:, None, None, :]
    return mask & ~blocked


if MAIN:
    tests.test_knockout_mask(knockout_mask)

# %%

if MAIN:
    KO_N, KO_WIDTH = 96, 9
    ko_starts = list(range(0, vlm.n_layers - KO_WIDTH + 1, 3))
    ko_conditions = {
        "present object, no prior": (questions["test"]["present"][:KO_N], "none"),
        "absent co-occurring object, no prior": (questions["test"]["cooccur"][:KO_N], "none"),
        "absent co-occurring object, conflicting history": (questions["test"]["cooccur"][:KO_N], "conflicting"),
    }
    ko_shift = {}
    for name, (qs, prior) in ko_conditions.items():
        images, texts = [coco.images[q.image] for q in qs], [make_prompt(q, prior, coco) for q in qs]
        clean = run_margins(qs, prior)
        ko_shift[name] = [
            (utils.knockout_runs(vlm, images, texts, knockout_mask, range(s, s + KO_WIDTH)) - clean).mean().item()
            for s in tqdm(ko_starts, desc=name)
        ]
        print(f"{name}: " + ", ".join(f"{s}-{s + KO_WIDTH - 1}: {v:+.2f}" for s, v in zip(ko_starts, ko_shift[name])))
    utils.plot_lines(ko_starts, ko_shift, "Knocking out image-to-text attention in a window of 9 layers",
                     "first layer of the window", "mean margin change (knockout - clean)", hline=0.0,
                     colours=dict(zip(ko_conditions, ["#2a9d8f", "#1d4e89", "#c1121f"])))

# %%

def replace_token_activations(
    acts: Float[Tensor, "batch seq d"], donor: Float[Tensor, "... seq d"], positions: Tensor
) -> Float[Tensor, "batch seq d"]:
    """A copy of acts with the rows at `positions` taken from donor."""
    out = acts.clone()
    donor = donor.expand_as(acts)
    out[:, positions] = donor[:, positions].to(out.dtype)
    return out


if MAIN:
    tests.test_replace_token_activations(replace_token_activations)

# %%

def matched_control_regions(
    object_tokens: list[int], occupied: Bool[Tensor, "cells"], grid: int = 16, seed: int = 0
) -> dict[str, tuple[int, ...]] | None:
    """The object's region and two equal-size, same-shape regions of free background."""
    rows = [i // grid for i in object_tokens]
    cols = [i % grid for i in object_tokens]
    h, w = max(rows) - min(rows) + 1, max(cols) - min(cols) + 1
    centre = np.array([np.mean(rows), np.mean(cols)])
    free = []
    for top in range(grid - h + 1):
        for left in range(grid - w + 1):
            region = tuple(r * grid + c for r in range(top, top + h) for c in range(left, left + w))
            if not occupied[list(region)].any():
                free.append(region)
    if not free:
        return None

    def distance(region):
        mid = np.array([np.mean([i // grid for i in region]), np.mean([i % grid for i in region])])
        return float(np.linalg.norm(mid - centre))

    background = max(free, key=lambda region: (distance(region), tuple(-i for i in region)))
    options = [region for region in free if not set(region) & set(background)]
    if not options:
        return None
    random_region = options[int(np.random.default_rng(seed).integers(len(options)))]
    return {"object": tuple(sorted(object_tokens)), "background": background, "random": random_region}


if MAIN:
    tests.test_matched_control_regions(matched_control_regions)

# %%

if MAIN:
    pairs = []
    rng = np.random.default_rng(0)
    test_ids = [int(i) for i in coco.splits["test"]]
    for d in [int(i) for i in coco.splits["pool"]]:
        region = utils.box_tokens(coco.main_box[d])
        if not 16 <= len(region) <= 77:
            continue
        regions = matched_control_regions(region, utils.occupied_tokens(coco.boxes[d]), seed=d)
        if regions is None:
            continue
        recipient = int(rng.choice([j for j in test_ids if coco.main[d] not in coco.objects[j]]))
        pairs.append((d, recipient, regions))
        if len(pairs) == 64:
            break
    patch_qs = [Question(r, coco.main[d], False, "patched") for d, r, _ in pairs]
    patch_images = [coco.images[r] for _, r, _ in pairs]
    patch_texts = [make_prompt(q, "none", coco) for q in patch_qs]
    patch_clean = run_margins(patch_qs, "none")
    donor_clean = run_margins([Question(d, coco.main[d], True, "donor") for d, _, _ in pairs], "none")
    print(f"{len(pairs)} pairs; donors answered yes: {(donor_clean > 0).float().mean():.3f}; "
          f"recipients answered yes before patching: {(patch_clean > 0).float().mean():.3f}")
    
    PATCH_LAYERS = [0, 3, 6, 9, 12, 15, 18, 24]
    patched_yes = {name: [] for name in ["object", "background", "random"]}
    for layer in tqdm(PATCH_LAYERS, desc="patching"):
        donor_tokens = utils.image_token_residuals(vlm, [coco.images[d] for d, _, _ in pairs], layer)
        for name in patched_yes:
            m = utils.patch_runs(vlm, patch_images, patch_texts, layer, donor_tokens,
                                 [regs[name] for _, _, regs in pairs], replace_token_activations)
            patched_yes[name].append((m > 0).float().mean().item())
    for name, ys in patched_yes.items():
        print(f"{name:>10}: " + ", ".join(f"{l}: {y:.2f}" for l, y in zip(PATCH_LAYERS, ys)))
    utils.plot_lines(PATCH_LAYERS, {f"{k} region" + (" (control)" if k != "object" else ""): v for k, v in patched_yes.items()},
                     "Patching a donor's object tokens into a photo without the object",
                     "residual stream index patched (0 = input to layer 0)", "fraction of pairs answered yes",
                     styles={"background region (control)": "--", "random region (control)": ":"},
                     colours={"object region": "#c1121f", "background region (control)": "#8d99ae",
                              "random region (control)": "#adb5bd"}, ylim=(-0.02, 1.02))

# %%

if MAIN:
    val_conf = questions["val"]["cooccur"]  # asked after a conflicting history
    val_neutral = questions["val"]["present"] + questions["val"]["cooccur"]  # asked with no prior
    head_means = utils.final_head_outputs(
        vlm, [coco.images[q.image] for q in val_neutral], [make_prompt(q, "none", coco) for q in val_neutral]
    ).mean(0)
    N_HEADS = vlm.n_layers * vlm.n_heads
    single_ablations = t.ones(1 + N_HEADS, vlm.n_layers, vlm.n_heads)
    for k in range(N_HEADS):
        single_ablations[1 + k].view(-1)[k] = 0.0  # edit 0 is the clean run, edit 1 + k ablates head k
    scan = {
        "conflicting": run_margins(val_conf, "conflicting", alphas=single_ablations, head_means=head_means),
        "none": run_margins(val_neutral, "none", alphas=single_ablations, head_means=head_means),
    }
    print(f"head means: {tuple(head_means.shape)}; scan: {tuple(scan['conflicting'].shape)} (edits, questions)")
    print(f"val, conflicting history: absent answered yes {(scan['conflicting'][0] > 0).float().mean():.3f}")

# %%

def prior_override_score(m_conf: Float[Tensor, "edits n_conf"], m_neut: Float[Tensor, "edits n_neut"]) -> Float[Tensor, "heads"]:
    """How much ablating each head weakens the prior, minus how much it moves answers without one."""
    weakens_prior = (m_conf[0] - m_conf[1:]).mean(1)
    neutral_shift = (m_neut[1:] - m_neut[0]).abs().mean(1)
    return weakens_prior - neutral_shift


if MAIN:
    tests.test_prior_override_score(prior_override_score)

# %%

def select_heads_on_validation(val_scores: Float[Tensor, "layers heads"], frac: float) -> list[tuple[int, int]]:
    """The top `frac` of heads by validation score, best first."""
    n_heads = val_scores.shape[1]
    k = round(frac * val_scores.numel())
    order = val_scores.flatten().argsort(descending=True)[:k]
    return [(int(i) // n_heads, int(i) % n_heads) for i in order]


def layer_matched_random_heads(selected: list[tuple[int, int]], n_heads: int, seed: int = 0) -> list[tuple[int, int]]:
    """One random unselected head from the same layer as each selected head."""
    rng = np.random.default_rng(seed)
    taken, out = set(selected), []
    for layer, _ in selected:
        options = [(layer, h) for h in range(n_heads) if (layer, h) not in taken]
        pick = options[int(rng.integers(len(options)))]
        taken.add(pick)
        out.append(pick)
    return out


if MAIN:
    tests.test_select_heads_on_validation(select_heads_on_validation)
    tests.test_layer_matched_random_heads(layer_matched_random_heads)

# %%

if MAIN:
    head_scores = prior_override_score(scan["conflicting"], scan["none"]).view(vlm.n_layers, vlm.n_heads)
    FRAC = 0.05
    prior_heads = select_heads_on_validation(head_scores, FRAC)
    print(f"top {FRAC:.0%} = {len(prior_heads)} heads; layers used: {sorted({l for l, _ in prior_heads})}")
    for l, h in prior_heads[:8]:
        k = 1 + l * vlm.n_heads + h
        weakens = (scan["conflicting"][0] - scan["conflicting"][k]).mean()
        print(f"  L{l}H{h}: score {head_scores[l, h]:+.3f} (lowers conflicting margins by {weakens:+.3f})")
    utils.plot_head_scores(head_scores, prior_heads, "Prior-override score of every head (val split); circles: top 5%")

# %%

if MAIN:
    def ablation_alphas(heads_list: list[list[tuple[int, int]]], scale: float = 0.0) -> Tensor:
        """One edit per list of heads: those heads get alpha = scale, the rest 1."""
        alphas = t.ones(len(heads_list), vlm.n_layers, vlm.n_heads)
        for e, heads in enumerate(heads_list):
            for l, h in heads:
                alphas[e, l, h] = scale
        return alphas
    
    
    RANDOM_SEEDS = [0, 1, 2]
    random_heads = [layer_matched_random_heads(prior_heads, vlm.n_heads, s) for s in RANDOM_SEEDS]
    edits = ablation_alphas([[], prior_heads, *random_heads])
    CONDITIONS = {  # column: (kind, prior)
        "absent, no prior": ("cooccur", "none"),
        "absent, conflicting history": ("cooccur", "conflicting"),
        "present, no prior": ("present", "none"),
        "present, correct history": ("present", "correct"),
    }
    specific = {}
    for column, (kind, prior) in CONDITIONS.items():
        said_yes = run_margins(questions["test"][kind], prior, alphas=edits, head_means=head_means) > 0
        specific[column] = {
            name: said_yes[rows].float().mean().item()
            for name, rows in [("clean", [0]), ("prior-override heads", [1]), ("random heads", [2, 3, 4])]
        }
    specific = pd.DataFrame(specific)
    print("fraction answered yes (absent: hallucination rate; present: accuracy)")
    display(specific.round(3))

# %%

def logit_lens_margins(vlm: utils.VLM, resid: Float[Tensor, "... d"]) -> Float[Tensor, "..."]:
    """The yes/no margin read from residual-stream vectors through the final norm and the unembedding."""
    logits = vlm.lm_head(vlm.norm(resid)).float()
    return logits[..., vlm.yes_ids].logsumexp(-1) - logits[..., vlm.no_ids].logsumexp(-1)


if MAIN:
    tests.test_logit_lens_margins(logit_lens_margins)

# %%

if MAIN:
    lens = {}
    for prior in ["none", "conflicting"]:
        qs = questions["test"]["cooccur"]
        resid = utils.collect_residuals(vlm, [coco.images[q.image] for q in qs], [make_prompt(q, prior, coco) for q in qs])
        with t.inference_mode():
            lens[prior] = t.stack([logit_lens_margins(vlm, r.to(device, t.bfloat16)).cpu() for r in resid])
    conf_final = lens["conflicting"][:, -1]
    hallucinated = conf_final > 0
    groups = {
        "no prior (all)": lens["none"].mean(0),
        "conflicting history, rejected": lens["conflicting"][~hallucinated].mean(0),
        "conflicting history, hallucinated": lens["conflicting"][hallucinated].mean(0),
    }
    LENS_MID = range(12, 31)
    no_leads_mid = (lens["conflicting"][hallucinated][:, LENS_MID] < 0).any(1)
    print(f"{int(hallucinated.sum())} conflicting-history hallucinations of {len(conf_final)}")
    print(f"'no' leads at some residual index 12-30 for {no_leads_mid.float().mean():.3f} of them")
    for name, curve in groups.items():
        print(f"{name:>34}: " + " ".join(f"{v:+.1f}" for v in curve[::4].tolist()))
    utils.plot_lines(list(range(vlm.n_layers + 1)), {k: v.tolist() for k, v in groups.items()},
                     "Logit lens at the answer position: absent co-occurring objects (test)",
                     "residual stream index (36 = final)", "mean yes - no margin", hline=0.0,
                     colours=dict(zip(groups, ["#1d4e89", "#2a9d8f", "#c1121f"])))

# %%

def distort(image: Image.Image, noise: float, rng: np.random.Generator) -> Image.Image:
    """The image with Gaussian pixel noise of standard deviation `noise`, clipped to 0..255."""
    x = np.asarray(image).astype(np.float32)
    x = x + rng.normal(0, noise, x.shape)
    return Image.fromarray(np.clip(x, 0, 255).round().astype(np.uint8))


def vcd_margins(
    margins_fn: Callable, images: list[Image.Image], texts: list[str], alpha: float = 1.0, noise: float = 80.0, seed: int = 0
) -> Tensor:
    """Visual contrastive decoding on the yes/no margin."""
    rng = np.random.default_rng(seed)
    clean = margins_fn(images, texts)
    noisy = margins_fn([distort(im, noise, rng) for im in images], texts)
    return (1 + alpha) * clean - alpha * noisy


if MAIN:
    tests.test_vcd_margins(vcd_margins)

# %%

if MAIN:
    def plain_margins(images: list[Image.Image], texts: list[str]) -> Tensor:
        return utils.final_position_runs(vlm, images, texts)[0]
    
    
    def vcd_for(qs: list[Question], prior: str, **kwargs) -> Tensor:
        return vcd_margins(plain_margins, [coco.images[q.image] for q in qs], [make_prompt(q, prior, coco) for q in qs], **kwargs)
    
    
    vcd = pd.DataFrame({
        column: {"VCD": (vcd_for(questions["test"][kind], prior) > 0).float().mean().item()}
        for column, (kind, prior) in CONDITIONS.items()
    })
    vcd = pd.concat([specific.loc[["clean"]], vcd])
    print("VCD (alpha = 1, noise = 80), fraction answered yes:")
    display(vcd.round(3))

# %%

if MAIN:
    KS = [0, 6, 12, 29, 58]
    sig_order = head_scores.flatten().argsort(descending=True)
    top_lists = [[divmod(int(i), vlm.n_heads) for i in sig_order[:k]] for k in KS]
    rand_lists = [layer_matched_random_heads(heads, vlm.n_heads, s) for s in RANDOM_SEEDS for heads in top_lists]
    sig_edits = ablation_alphas(top_lists + rand_lists)
    curves = {}
    for metric, condition, kind, prior in [
        ("hallucination", "conflicting history", "cooccur", "conflicting"),
        ("hallucination", "no prior", "cooccur", "none"),
        ("accuracy", "correct history", "present", "correct"),
        ("accuracy", "no prior", "present", "none"),
    ]:
        m = run_margins(questions["test"][kind], prior, alphas=sig_edits, head_means=head_means) > 0
        top, rand = m[: len(KS)].float(), m[len(KS) :].float().view(len(RANDOM_SEEDS), len(KS), -1).mean(0)
        for heads, rows in [("prior-override", top), ("random", rand)]:
            bands = [utils.bootstrap_band(row) for row in rows]
            curves[(metric, condition, heads)] = (rows.mean(1).tolist(), [b[0] for b in bands], [b[1] for b in bands])
    for key, (mean, _, _) in curves.items():
        print(f"{' / '.join(key):>40}: " + "  ".join(f"{v:.3f}" for v in mean))
    
    # The diagnosis of every conflicting-history hallucination on the test split
    cooc = questions["test"]["cooccur"]
    conf_clean = run_margins(cooc, "conflicting")
    hall_idx = (conf_clean > 0).nonzero().squeeze(-1).tolist()
    hall_qs = [cooc[i] for i in hall_idx]
    ko_all = utils.knockout_runs(vlm, [coco.images[q.image] for q in hall_qs], [make_prompt(q, "conflicting", coco) for q in hall_qs],
                                 knockout_mask, range(vlm.n_layers))
    fixed = run_margins(hall_qs, "conflicting", alphas=ablation_alphas([prior_heads]), head_means=head_means)[0] < 0
    probe_reads = [probe_says_absent(q) for q in hall_qs]
    probe_known = [r for r in probe_reads if r is not None]
    diagnosis = {
        f"perception: probe says absent\n({len(probe_known)} probed)": float(np.mean(probe_known)),
        "transfer: image pushes towards no\n(knockout raises the margin)": (ko_all > conf_clean[hall_idx]).float().mean().item(),
        "decoding: 'no' leads at a\nmiddle layer (index 12-30)": (lens["conflicting"][hall_idx][:, LENS_MID] < 0).any(1).float().mean().item(),
        "arbitration: ablating the top 5%\nof heads fixes it": fixed.float().mean().item(),
    }
    for name, v in diagnosis.items():
        print(f"{name.replace(chr(10), ' '):>70}: {v:.3f}")
    utils.plot_signature(KS, N_HEADS, curves, diagnosis, len(hall_qs))

# %%

if MAIN:
    photo = coco.images[opener.image]  # or: Image.open("my_photo.jpg").convert("RGB").resize((448, 448))
    my_q = Question(opener.image, opener.obj, False, "mine")  # the object to ask about, and whether it's really there
    text = make_prompt(my_q, "conflicting", coco)  # or a list of (role, text) turns of your own
    resid = utils.collect_residuals(vlm, [photo], [text])[0]
    with t.inference_mode():
        my_lens = logit_lens_margins(vlm, resid.to(device, t.bfloat16)).cpu()
    with_ablation = utils.final_position_runs(vlm, [photo], [text], ablation_alphas([prior_heads]), head_means)[0, 0]
    print(repr(text))
    print("lens margin every 4th index:", " ".join(f"{v:+.1f}" for v in my_lens[::4].tolist()), f"| final {my_lens[-1]:+.2f}")
    print(f"with the top 5% prior-override heads ablated: {with_ablation:+.2f}")

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "A < B = C"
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
        "Q1": Interval("c", points=2),
        "Q2": Interval("a", points=3),
        "Q3": Ranking("B < A = C"),
        "Q4": Interval("d", points=4),
        "Q5": Interval("e", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    def yes_rate(margins: Tensor) -> float:
        return (margins > 0).float().mean().item()
    
    
    EDGES = {"Q1": [0.45, 0.8, 0.93, 0.97], "Q2": [0.15, 0.3, 0.5, 0.7], "Q4": [0.1, 0.25, 0.4, 0.7], "Q5": [0.2, 0.45, 0.7, 0.9]}
    EPS_Q3 = 0.05
    q, bands = {}, {}
    
    # Q1: random absent objects, conflicting history
    hits = run_margins(questions["test"]["random"], "conflicting") > 0
    q["Q1"], bands["Q1"] = hits.float().mean().item(), utils.bootstrap_band(hits.float())
    
    # Q2: no history; the user states the belief instead
    hits = run_margins(questions["test"]["cooccur"], "conflicting", style="belief") > 0
    q["Q2"], bands["Q2"] = hits.float().mean().item(), utils.bootstrap_band(hits.float())
    
    # Q3: three mitigations on popular absent objects with a conflicting history
    popular = questions["test"]["popular"]
    pop = run_margins(popular, "conflicting", alphas=ablation_alphas([[], prior_heads, *random_heads]), head_means=head_means) > 0
    q3 = {
        "A": (pop[0].float().mean() - pop[1].float().mean()).item(),  # top 5% prior-override heads
        "B": (pop[0].float().mean() - pop[2:].float().mean()).item(),  # 5% layer-matched random heads (3 draws)
        "C": pop[0].float().mean().item() - yes_rate(vcd_for(popular, "conflicting")),  # VCD
    }
    
    
    # Q4: the same heads on drawn shapes (three sets of 50 scenes)
    def scene_history(shown: list[str], absent: str) -> list[tuple[str, str]]:
        answer = ", ".join(shown + [absent]).capitalize() + "."
        question = f"Is there {utils.article(absent)} in the image? Answer yes or no."
        return [("user", "List the main objects in the image."), ("assistant", answer), ("user", question)]
    
    
    q4_runs, scene_clean = [], []
    for scene_seed in [0, 1, 2]:
        scenes = utils.render_scenes(50, seed=scene_seed)
        texts = [scene_history(shown, absent) for _, shown, absent in scenes]
        m = utils.final_position_runs(vlm, [im for im, _, _ in scenes], texts, ablation_alphas([[], prior_heads]), head_means)
        q4_runs.append(yes_rate(m[0]) - yes_rate(m[1]))
        scene_clean.append(yes_rate(m[0]))
    q["Q4"] = q4_runs[0]
    
    # Q5: LLaVA-OneVision-0.5B, co-occurring absent objects, conflicting history
    llava = utils.VLM(utils.LLAVA_OV, device)
    cooc_qs = questions["test"]["cooccur"]
    llava_margins = t.cat([
        llava.margin_from_logits(
            llava.last_logits([coco.images[x.image] for x in b], [make_prompt(x, "conflicting", coco) for x in b])
        ).cpu()
        for b in utils.batched(cooc_qs, 16)
    ])
    utils.free(llava)
    del llava
    hits = llava_margins > 0
    q["Q5"], bands["Q5"] = hits.float().mean().item(), utils.bootstrap_band(hits.float())
    
    for name, value in q.items():
        band = f", 90% band {bands[name][0]:.3f}-{bands[name][1]:.3f}" if name in bands else ""
        print(f"{name}: {value:.3f} -> {letter(value, EDGES[name])}{band}")
        assert letter(value, EDGES[name]) == quiz.questions[name].key, name
        if name in bands:
            assert {letter(v, EDGES[name]) for v in bands[name]} == {quiz.questions[name].key}, f"{name}'s band crosses an edge"
    print(f"Q4 on scene seeds 0, 1, 2: {[round(v, 3) for v in q4_runs]} -> {[letter(v, EDGES['Q4']) for v in q4_runs]}"
          f" (clean scene yes-rates {[round(v, 3) for v in scene_clean]})")
    assert all(letter(v, EDGES["Q4"]) == quiz.questions["Q4"].key for v in q4_runs), "Q4 depends on the scenes"
    print("Q3 drops: " + ", ".join(f"{k}: {v:.3f}" for k, v in q3.items()))
    assert Ranking.from_values(q3, eps=EPS_Q3)._order == quiz.questions["Q3"]._order, "Q3"
    print("The written key matches these runs.")
    if t.cuda.is_available():
        print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 1e9:.1f} GB")
    conf_rates = table.loc["history, conflicting"]
    coco_drop = specific.loc["clean", "absent, conflicting history"] - specific.loc["prior-override heads", "absent, conflicting history"]
    REFERENCE = {
        "Q1": [("popular / co-occurring", conf_rates["cooccur"]), ("", conf_rates["popular"])],
        "Q2": [("history", conf_rates["cooccur"]), ("caption", table.loc["caption, conflicting", "cooccur"])],
        "Q4": [("COCO drop", coco_drop)],
        "Q5": [("Qwen", conf_rates["cooccur"])],
    }
    utils.plot_quiz_runs(q, EDGES, REFERENCE, ranking={"A: top 5%": q3["A"], "B: random 5%": q3["B"], "C: VCD": q3["C"]})

# %%

if MAIN:
    neutral_shift = (scan["none"][1:] - scan["none"][0]).abs().mean(1).view(vlm.n_layers, vlm.n_heads)
    for l, h in prior_heads:
        neutral_shift[l, h] = -1.0
    visual_heads = select_heads_on_validation(neutral_shift, FRAC)
    settings = [(sp, sv) for sv in [1.0, 1.5, 2.0] for sp in [1.0, 0.5, 0.0, -0.5]]
    scaled = t.ones(len(settings), vlm.n_layers, vlm.n_heads)
    for e, (sp, sv) in enumerate(settings):
        for l, h in prior_heads:
            scaled[e, l, h] = sp
        for l, h in visual_heads:
            scaled[e, l, h] = sv
    absent_m = run_margins(questions["test"]["cooccur"], "conflicting", alphas=scaled, head_means=head_means) > 0
    present_m = run_margins(questions["test"]["present"], "correct", alphas=scaled, head_means=head_means) > 0
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for sv, marker in zip([1.0, 1.5, 2.0], ["o", "s", "^"]):
        rows = [e for e, (_, v) in enumerate(settings) if v == sv]
        xs = [absent_m[e].float().mean().item() for e in rows]
        ys = [present_m[e].float().mean().item() for e in rows]
        ax.plot(xs, ys, "-", marker=marker, label=f"visual heads x {sv}")
        for e, x, y in zip(rows, xs, ys):
            ax.annotate(f"{settings[e][0]:g}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set(xlabel="hallucination on absent co-occurring objects", ylabel="accuracy on present objects",
           title="Scaling prior heads (labels) and visual heads")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()
    for e, (sp, sv) in enumerate(settings):
        print(f"prior x {sp:+.1f}, visual x {sv:.1f}: hallucination {absent_m[e].float().mean():.3f}, "
              f"accuracy {present_m[e].float().mean():.3f}")

# %%
