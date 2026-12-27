# %%


MAIN = __name__ == "__main__"

# %%

import gc
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython
from torch import Tensor

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
research_tools_dir = str(root_dir / "chapter10_capstone_research_sprint" / "exercises")
if research_tools_dir not in sys.path:
    sys.path.append(research_tools_dir)
from research_tools import ResearchLog, claim_verdict, write_note

from chapter19_platonic_representation_hypothesis.exercises.part2_do_real_models_converge import tests, utils
from chapter19_platonic_representation_hypothesis.exercises.prh_tools import (
    calibrated_p, knn_adjacency, knn_indices, mutual_knn_grid, null_of_max,
)

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")
    run_started = time.perf_counter()

# %%

CLAIMS = {
    "C1": {
        "claim": "Language models that are better at language modelling align more with vision models.",
        "source": "https://arxiv.org/abs/2405.07987 (Huh et al., section 2.4 and Fig. 3)",
        "test": "Check the language ordering, then compare calibrated mutual k-NN with DINOv2-B, 1.4B minus 70M, on the same rows.",
        "refuted_if": "With lower bits per byte for 1.4B and CLIP passing, the calibrated difference has an interval at or below zero.",
    },
    "C3": {
        "claim": "More descriptive captions align better with vision models.",
        "source": "https://arxiv.org/abs/2405.07987 (Huh et al., Fig. 9 and Appendix E)",
        "test": "Pythia-1.4B calibrated mutual k-NN on original captions minus ten-word prefixes, with a second check at twenty.",
        "refuted_if": "Our proxy predicts a drop at ten words. A flat or higher score goes against that prediction here.",
    },
    "C4": {
        "claim": "After calibration the local score keeps the trend with model quality and the global scores lose it.",
        "source": "https://arxiv.org/abs/2602.14486 (Gröger et al., section 6.3 and Appendix E.8)",
        "test": "Compare each metric's Pearson correlation with Pythia's language rank before and after null subtraction.",
        "refuted_if": "Both correlations stay strong after calibration, or both collapse on our five models.",
    },
}
if MAIN:
    tests.test_claims(CLAIMS)

# %%

log = ResearchLog()
log.add("question", "Does calibrated alignment with DINOv2 rise across Pythia 70M to 1.4B on 1,024 WIT pairs?")
PREDICTIONS = {"raw_1.4b": (0.08, 0.20), "calibrated_1.4b": (0.03, 0.15), "calibrated_clip": (0.15, 0.50), "rise_70m_to_1.4b": (-0.02, 0.06)}
VERDICT_RULE = (
    "For C1 require CLIP p <= 0.01 and higher calibrated mutual k-NN than every Pythia. "
    "Also require lower bits per byte at 1.4B than at 70M. Otherwise C1 is inconclusive. "
    "Apply claim_verdict to the paired 95% item interval for 1.4B minus 70M with reference size 0.02. "
    "Report C3's full-minus-ten-word difference and C4's Pearson correlations of scores with language rank descriptively."
)
REFERENCE_RISE = 0.02
log.add("registered", f"Predictions {PREDICTIONS}. Verdict rule: {VERDICT_RULE}")
if MAIN:
    tests.test_predictions(PREDICTIONS, VERDICT_RULE, log)

# %%

if MAIN:
    started = time.perf_counter()
    images, captions = utils.load_wit_pairs()
    text_sample = utils.load_text_sample()
    print(f"{len(images)} pairs loaded in {time.perf_counter() - started:.0f} s; caption words: median {np.median([len(c.split()) for c in captions]):.0f}, max {max(len(c.split()) for c in captions)}")
    print("first three captions:", captions[:3])

# %%

@t.no_grad()
def extract_language_features(model, tokenizer, captions: list[str], batch_size: int = 64, max_length: int = 128) -> Tensor:
    """Every hidden state of a language model, averaged over each caption's real tokens: `[layers + 1, n, d]`, float32, CPU."""
    model_device = next(model.parameters()).device
    chunks = []
    for i in range(0, len(captions), batch_size):
        enc = tokenizer(captions[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        ids, mask = enc["input_ids"].to(model_device), enc["attention_mask"].to(model_device)
        hidden = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        m = mask[..., None].float()
        chunks.append(t.stack([(h.float() * m).sum(1) / m.sum(1) for h in hidden]).cpu())
    return t.cat(chunks, dim=1)


@t.no_grad()
def extract_vision_features(model, processor, images: list, batch_size: int = 64) -> Tensor:
    """The class token of every hidden state of a ViT: `[layers + 1, n, d]`, float32, CPU."""
    param = next(model.parameters())
    chunks = []
    for i in range(0, len(images), batch_size):
        pixels = processor(images=images[i : i + batch_size], return_tensors="pt")["pixel_values"].to(param.device, param.dtype)
        hidden = model(pixel_values=pixels, output_hidden_states=True).hidden_states
        chunks.append(t.stack([h[:, 0].float() for h in hidden]).cpu())
    return t.cat(chunks, dim=1)


if MAIN:
    tests.test_extract_language_features(extract_language_features)
    tests.test_extract_vision_features(extract_vision_features)

# %%

@t.no_grad()
def bits_per_byte(model, tokenizer, texts: list[str], max_tokens: int = 512, batch_size: int = 8) -> float:
    """Total surprise of the predicted tokens, in bits, divided by the UTF-8 bytes they spell."""
    model_device = next(model.parameters()).device
    nats, n_bytes = 0.0, 0
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_tokens)
        ids, mask = enc["input_ids"].to(model_device), enc["attention_mask"].to(model_device)
        logits = model(input_ids=ids, attention_mask=mask).logits.float()
        logp = logits[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0]
        predicted = mask[:, 1:].bool()
        nats -= logp[predicted].sum().item()
        n_bytes += utils.token_bytes(tokenizer, ids[:, 1:][predicted].tolist())
    return nats / np.log(2) / n_bytes


if MAIN:
    tests.test_bits_per_byte(bits_per_byte)

# %%

if MAIN:
    started = time.perf_counter()
    FEATURES: dict[str, Tensor] = {}
    BPB: dict[str, float] = {}
    
    model, processor = utils.load_dinov2(device)
    FEATURES["dinov2"] = extract_vision_features(model, processor, images)[1:]
    del model
    model, processor = utils.load_clip(device)
    FEATURES["clip_text"] = extract_language_features(model.text_model, processor.tokenizer, captions, max_length=77)
    FEATURES["clip_image"] = extract_vision_features(model.vision_model, processor.image_processor, images)[1:]
    del model
    for name in utils.PYTHIA_LADDER:
        model, tokenizer = utils.load_pythia(name, device)
        FEATURES[name] = extract_language_features(model, tokenizer, captions)
        BPB[name] = bits_per_byte(model, tokenizer, text_sample)
        del model
        gc.collect()
        t.cuda.empty_cache() if t.cuda.is_available() else None
        print(f"Pythia-{name:>4}: {FEATURES[name].shape[0]:>2} layers of width {FEATURES[name].shape[2]:>4}, bits per byte {BPB[name]:.3f}")
    print({k: tuple(v.shape) for k, v in FEATURES.items() if k in ("dinov2", "clip_text", "clip_image")})
    print(f"feature extraction took {time.perf_counter() - started:.0f} s")

# %%

if MAIN:
    LADDER = list(utils.PYTHIA_LADDER)
    PARAMS = {name: utils.PYTHIA_LADDER[name][2] for name in LADDER}
    on_device = lambda key: FEATURES[key].to(device)  # noqa: E731
    vision = on_device("dinov2")
    RAW = {name: float(mutual_knn_grid(on_device(name), vision).max()) for name in LADDER}
    RAW["clip"] = float(mutual_knn_grid(on_device("clip_text"), on_device("clip_image")).max())
    for name in LADDER:
        print(f"Pythia-{name:>4}: bits per byte {BPB[name]:.3f}, raw mutual k-NN with DINOv2 {RAW[name]:.3f}")
    print(f"CLIP text tower against its image tower: {RAW['clip']:.3f}; chance {10 / 1023:.4f}")
    utils.plot_raw_curve(BPB, RAW)

# %%

N_PERM = 1000


def mnn_null(language: Tensor, vision_stack: Tensor, seed: int = 0, n_perm: int = N_PERM) -> tuple[float, Tensor]:
    """The observed maximum of mutual k-NN over layer pairs, and its null of the whole search (the vision side re-paired)."""
    language_adjacency = knn_adjacency(language, 10)
    n = language.shape[1]

    def statistic(adj: Tensor, images: Tensor) -> Tensor:
        return t.einsum("aij,bij->ab", adj, knn_adjacency(images, 10)) / (n * 10)

    observed = float(statistic(language_adjacency, vision_stack).max())
    return observed, null_of_max(language_adjacency, vision_stack, n_perm, t.Generator().manual_seed(seed), statistic=statistic).cpu()


if MAIN:
    tests.test_mnn_null(mnn_null)

# %%

if MAIN:
    started = time.perf_counter()
    NULLS: dict[str, Tensor] = {}
    observed, NULLS["clip"] = mnn_null(on_device("clip_text"), on_device("clip_image"))
    print(f"CLIP: raw {observed:.3f}; null of the maximum: mean {NULLS['clip'].mean():.4f}, 95th percentile {NULLS['clip'].quantile(0.95):.4f}; "
          f"p = {calibrated_p(observed, NULLS['clip']):.4f}; calibrated {observed - float(NULLS['clip'].mean()):.3f} ({time.perf_counter() - started:.0f} s)")

# %%

if MAIN:
    started = time.perf_counter()
    CALIBRATED, P_VALUES = {}, {}
    for name in LADDER:
        observed, NULLS[name] = mnn_null(on_device(name), vision)
        CALIBRATED[name], P_VALUES[name] = observed - float(NULLS[name].mean()), calibrated_p(observed, NULLS[name])
        print(f"Pythia-{name:>4}: raw {observed:.3f}, null mean {NULLS[name].mean():.4f} (95th percentile {NULLS[name].quantile(0.95):.4f}), calibrated {CALIBRATED[name]:.3f}, p = {P_VALUES[name]:.4f}")
    CALIBRATED["clip"] = RAW["clip"] - float(NULLS["clip"].mean())
    print(f"(took {time.perf_counter() - started:.0f} s)")

# %%

def debiased_cka_grid(As: Tensor, Bs: Tensor) -> Tensor:
    """Debiased linear CKA for every pair of layers: `[La, n, d1]` and `[Lb, n, d2]` give `[La, Lb]` (float64)."""
    def zero_diagonal_grams(stack: Tensor) -> Tensor:
        stack = stack.double()
        grams = stack @ stack.transpose(1, 2)
        return grams - t.diag_embed(grams.diagonal(dim1=1, dim2=2))

    def hsic_grid(Ks: Tensor, Ls: Tensor) -> Tensor:
        n = Ks.shape[-1]
        first = t.einsum("aij,bij->ab", Ks, Ls)
        second = t.einsum("a,b->ab", Ks.sum((1, 2)), Ls.sum((1, 2))) / ((n - 1) * (n - 2))
        third = 2 * t.einsum("ai,bi->ab", Ks.sum(2), Ls.sum(2)) / (n - 2)
        return (first + second - third) / (n * (n - 3))

    Ks, Ls = zero_diagonal_grams(As), zero_diagonal_grams(Bs)
    self_a, self_b = hsic_grid(Ks, Ks).diagonal(), hsic_grid(Ls, Ls).diagonal()
    return hsic_grid(Ks, Ls) / (self_a[:, None] * self_b[None]).sqrt()


if MAIN:
    tests.test_debiased_cka_grid(debiased_cka_grid)

# %%

if MAIN:
    started = time.perf_counter()
    CKA_RAW, CKA_DEBIASED, CKA_CALIBRATED, CKA_NULLS = {}, {}, {}, {}
    for name in [*LADDER, "clip"]:
        language, image_side = (on_device("clip_text"), on_device("clip_image")) if name == "clip" else (on_device(name), vision)
        CKA_RAW[name] = float(utils.biased_cka_grid(language, image_side).max())
        CKA_DEBIASED[name] = float(debiased_cka_grid(language, image_side).max())
        CKA_NULLS[name] = null_of_max(language, image_side, 200, t.Generator().manual_seed(1), statistic=debiased_cka_grid).cpu()
        CKA_CALIBRATED[name] = CKA_DEBIASED[name] - float(CKA_NULLS[name].mean())
        print(f"{name:>5}: plain CKA {CKA_RAW[name]:.3f}, debiased {CKA_DEBIASED[name]:.3f}, calibrated debiased {CKA_CALIBRATED[name]:.3f} (p = {calibrated_p(CKA_DEBIASED[name], CKA_NULLS[name]):.3f})")
    print(f"(took {time.perf_counter() - started:.0f} s)")

# %%

def per_item_mutual_knn(X: Tensor, Y: Tensor, k: int = 10) -> Tensor:
    """For each example, the fraction of its `k` cosine neighbours that X and Y agree on: `[n]`."""
    nx, ny = knn_indices(X, k), knn_indices(Y, k)
    return (nx[:, :, None] == ny[:, None, :]).any(-1).sum(-1).double() / k


def bootstrap_over_items(per_item: Tensor, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean of `per_item`, resampling the examples with replacement."""
    generator = t.Generator().manual_seed(seed)
    values = per_item.double().cpu()
    draws = t.randint(len(values), (n_boot, len(values)), generator=generator)
    means = values[draws].mean(1)
    low, high = t.quantile(means, t.tensor([alpha / 2, 1 - alpha / 2], dtype=t.float64))
    return float(low), float(high)


if MAIN:
    tests.test_per_item_mutual_knn(per_item_mutual_knn)
    tests.test_bootstrap_over_items(bootstrap_over_items)

# %%

if MAIN:
    def best_pair_items(language: Tensor, vision_stack: Tensor) -> Tensor:
        """The per-item mutual k-NN at the best layer pair."""
        grid = mutual_knn_grid(language, vision_stack)
        a, b = divmod(int(grid.argmax()), grid.shape[1])
        return per_item_mutual_knn(language[a], vision_stack[b]).cpu()
    
    
    ITEMS = {name: best_pair_items(on_device(name), vision) for name in LADDER}
    INTERVALS = {name: tuple(x - float(NULLS[name].mean()) for x in bootstrap_over_items(ITEMS[name])) for name in LADDER}
    for name in LADDER:
        print(f"Pythia-{name:>4}: calibrated mutual k-NN {CALIBRATED[name]:.3f}, 95% interval over items [{INTERVALS[name][0]:.3f}, {INTERVALS[name][1]:.3f}]")

# %%

if MAIN:
    model, tokenizer = utils.untrained_pythia("160m", seed=0, device=device)
    FEATURES["untrained_160m"] = extract_language_features(model, tokenizer, captions)
    del model
    observed, NULLS["untrained_160m"] = mnn_null(on_device("untrained_160m"), vision)
    RAW["untrained_160m"], CALIBRATED["untrained_160m"] = observed, observed - float(NULLS["untrained_160m"].mean())
    CKA_DEBIASED["untrained_160m"] = float(debiased_cka_grid(on_device("untrained_160m"), vision).max())
    CKA_NULLS["untrained_160m"] = null_of_max(on_device("untrained_160m"), vision, 200, t.Generator().manual_seed(1), statistic=debiased_cka_grid).cpu()
    CKA_RAW["untrained_160m"] = float(utils.biased_cka_grid(on_device("untrained_160m"), vision).max())
    CKA_CALIBRATED["untrained_160m"] = CKA_DEBIASED["untrained_160m"] - float(CKA_NULLS["untrained_160m"].mean())
    print(f"untrained Pythia-160M: raw mutual k-NN {observed:.3f}, calibrated {CALIBRATED['untrained_160m']:.3f} (p = {calibrated_p(observed, NULLS['untrained_160m']):.4f}); trained 160M calibrated {CALIBRATED['160m']:.3f}")
    print(f"                       plain CKA {CKA_RAW['untrained_160m']:.3f}, calibrated debiased CKA {CKA_CALIBRATED['untrained_160m']:.3f}")
    shuffled = FEATURES["1.4b"][:, t.randperm(len(captions), generator=t.Generator().manual_seed(5))].to(device)
    print(f"Pythia-1.4B with its captions shuffled against the images: raw mutual k-NN {float(mutual_knn_grid(shuffled, vision).max()):.4f} (its null mean {NULLS['1.4b'].mean():.4f})")

# %%

if MAIN:
    started = time.perf_counter()
    model, tokenizer = utils.load_pythia("1.4b", device)
    TRUNCATION = {"all words": CALIBRATED["1.4b"]}
    for words in (20, 10):
        cut = [" ".join(c.split()[:words]) for c in captions]
        observed, null = mnn_null(extract_language_features(model, tokenizer, cut).to(device), vision)
        TRUNCATION[f"{words} words"] = observed - float(null.mean())
        print(f"captions cut to {words} words ({sum(len(c.split()) > words for c in captions)} of 1,024 shortened): calibrated mutual k-NN {TRUNCATION[f'{words} words']:.3f} (p = {calibrated_p(observed, null):.4f})")
    print(f"all words: {CALIBRATED['1.4b']:.3f} ({time.perf_counter() - started:.0f} s)")
    del model
    gc.collect()

# %%

if MAIN:
    for name in ("160m", "1b"):
        observed, null = mnn_null(on_device(name)[-1:], vision[-1:])
        print(f"Pythia-{name:>4}: last layer against DINOv2's last layer: raw {observed:.3f}, calibrated {observed - float(null.mean()):.3f}; best pair: raw {RAW[name]:.3f}, calibrated {CALIBRATED[name]:.3f}")

# %%

if MAIN:
    utils.plot_signature(
        PARAMS,
        mnn={"raw": RAW, "calibrated": CALIBRATED, "band_raw": {k: float(v.quantile(0.95)) for k, v in NULLS.items()},
             "band_calibrated": {k: float(v.quantile(0.95) - v.mean()) for k, v in NULLS.items()}},
        cka={"raw": CKA_RAW, "calibrated": CKA_CALIBRATED, "band_raw": None,
             "band_calibrated": {k: float(v.quantile(0.95) - v.mean()) for k, v in CKA_NULLS.items()}},
        verdicts=None,
    )

# %%

if MAIN:
    from chapter19_platonic_representation_hypothesis.exercises.prh_tools import edge_overlap, mst_edges
    
    grid = mutual_knn_grid(on_device("1.4b"), vision)
    use_last = False
    a, b = (grid.shape[0] - 1, grid.shape[1] - 1) if use_last else divmod(int(grid.argmax()), grid.shape[1])
    language_tree, vision_tree = mst_edges(FEATURES["1.4b"][a]), mst_edges(FEATURES["dinov2"][b])
    shuffled_tree = mst_edges(FEATURES["dinov2"][b][t.randperm(1024, generator=t.Generator().manual_seed(0))])
    pair_label = "last pair" if use_last else "best pair"
    print(f"{pair_label}: Pythia-1.4B layer {a}, DINOv2 layer {b + 1}; MST edge overlap {edge_overlap(language_tree, vision_tree):.3f}, with the images shuffled {edge_overlap(language_tree, shuffled_tree):.3f}")

# %%

def rank_trend(bpb: dict[str, float], scores: dict[str, float]) -> float:
    """Pearson correlation of strength rank (1 = worst) with the model's alignment score."""
    ordered = sorted(bpb, key=bpb.__getitem__, reverse=True)
    ranks = np.arange(1, len(ordered) + 1)
    return float(np.corrcoef(ranks, [scores[name] for name in ordered])[0, 1])


if MAIN:
    tests.test_rank_trend(rank_trend)

# %%

def c1_verdict(bpb: dict[str, float], interval: tuple[float, float], control_ok: bool) -> str:
    """The registered endpoint contrast tests C1 only when 1.4B predicts text better."""
    if bpb["1.4b"] < bpb["70m"]:
        return claim_verdict(interval, REFERENCE_RISE, control_ok)
    return "inconclusive"


def paired_rise(small: str, large: str) -> tuple[float, float]:
    """Conditional item interval, holding the two selected layer pairs and null means fixed."""
    low, high = bootstrap_over_items(ITEMS[large] - ITEMS[small])
    offset = float(NULLS[large].mean()) - float(NULLS[small].mean())
    return low - offset, high - offset


if MAIN:
    tests.test_c1_verdict(c1_verdict)
    control_ok = calibrated_p(RAW["clip"], NULLS["clip"]) <= 0.01 and CALIBRATED["clip"] > max(CALIBRATED[n] for n in LADDER)
    c1 = paired_rise("70m", "1.4b")
    c3 = TRUNCATION["all words"] - TRUNCATION["10 words"]
    trends = {}
    if len(set(BPB.values())) == len(BPB):
        trends = {
            "mutual k-NN": (rank_trend(BPB, RAW), rank_trend(BPB, CALIBRATED)),
            "debiased CKA": (rank_trend(BPB, CKA_DEBIASED), rank_trend(BPB, CKA_CALIBRATED)),
        }
    VERDICTS = {
        "C1": c1_verdict(BPB, c1, control_ok),
        "C3": "inconclusive",
        "C4": "inconclusive",
    }
    print(f"positive control (CLIP) passed: {control_ok}")
    print(f"bits per byte at 1.4B {BPB['1.4b']:.3f}, at 70M {BPB['70m']:.3f}")
    if BPB["1.4b"] >= BPB["70m"]:
        print("1.4B did not predict text better. The registered size contrast cannot settle C1.")
    print(f"C1: conditional item interval [{c1[0]:+.3f}, {c1[1]:+.3f}] -> {VERDICTS['C1']}")
    print(f"C3: full minus ten words {c3:+.3f} (point estimate)")
    if not trends:
        print("C4: language scores tie, so we skip the rank comparison.")
    for metric, (before, after) in trends.items():
        print(f"C4: {metric} correlation with language rank {before:.3f} -> {after:.3f}")
    log.add("confirmation", "Verdicts: " + "; ".join(f"{k}: {v}" for k, v in VERDICTS.items()))

# %%

if MAIN:
    CHECKLIST = {
        1: "Huh et al. (2024), Fig. 3 and Fig. 9. Gröger et al. (2026), Table 2.",
        2: (
            f"C1 is correlational. Bits per byte at 1.4B {BPB['1.4b']:.3f}, at 70M {BPB['70m']:.3f}. "
            + ("1.4B predicts text better." if BPB["1.4b"] < BPB["70m"] else "The language ordering required by C1 is absent.")
        ),
        3: "Pythia 70M to 1.4B and DINOv2-B. WIT images and captions are loaded from the pinned subset and stay local.",
        4: "1,024 pairs. C1 resamples rows with graphs and layer choices fixed. C3 and C4 are descriptive.",
        5: "Maximum mutual k-NN at k=10. Language rank from 64 Pile documents with unknown pretraining overlap.",
        6: "All 1,024 WIT pairs enter each comparison.",
        7: f"Repeat every search on shuffled pairs. Random Pythia-160M scores {CALIBRATED['untrained_160m']:.3f} calibrated.",
        8: "Caption prefixes can change meaning and whitespace as well as length.",
        9: "The same rows select and evaluate layers. There is no independent test of the chosen pair.",
        10: "Permutation nulls repeat the layer search, 1,000 draws for mutual k-NN and 200 for debiased CKA.",
        11: "No claim that training caused the observed trend across sizes.",
        12: "A larger search could inflate the raw maximum. Compare the raw change with the change in the mean shuffled maximum.",
    }
    note_path = write_note(
        root_dir / ".arena_artifacts" / "notes",
        claim="Language models that are better at language align more with vision models",
        source="https://arxiv.org/abs/2405.07987",
        author="Huh, Cheung, Wang and Isola",
        model="Pythia 70M-1.4B and DINOv2-B, pinned revisions",
        artifacts="minhuh/prh@0220f2b7 (wit_1024)",
        tier="replicate",
        verdict=VERDICTS["C1"],
        positive_control_ok=bool(control_ok),
        expected=f"{PREDICTIONS}",
        observed=(
            f"Calibrated mutual k-NN {', '.join(f'{n} {CALIBRATED[n]:.3f}' for n in LADDER)}, CLIP {CALIBRATED['clip']:.3f}. "
            f"1.4B minus 70M {CALIBRATED['1.4b'] - CALIBRATED['70m']:+.3f} with conditional 95% interval [{c1[0]:+.3f}, {c1[1]:+.3f}]."
        ),
        alternative=CHECKLIST[12],
        next_experiment="The same pipeline on Pythia 2.8B and 6.9B, and on Pythia's training checkpoints at one size.",
        would_change_my_mind=(
            "No rise on new pairs with layers selected on the original WIT sample and CLIP still passing."
            if VERDICTS["C1"] == "replicated"
            else "Lower bits per byte at 1.4B and a clear rise on new pairs with layers selected on the original WIT sample and CLIP still passing."
        ),
        differences=[
            "Pythia 70M-1.4B instead of BLOOM, OpenLLaMA and LLaMA",
            "bits per byte on 64 Pile documents instead of 4M OpenWebText tokens",
            "no clipping above the 95th percentile or comparison with concatenated layers",
            "search null mean subtracted per model, instead of the thresholding rule of Gröger et al.",
            "WIT caption prefixes in place of summaries of DCI captions",
        ],
        verdict_rows=[
            dict(claim="C1", rung="correlation", published="positive trend", ours=f"[{c1[0]:+.3f}, {c1[1]:+.3f}] conditional",
                 vs_random="null means subtracted", verdict=VERDICTS["C1"]),
            dict(claim="C3", rung="caption cut", published="denser improves", ours=f"{c3:+.3f} full minus ten, no CI",
                 vs_random="null means subtracted", verdict=VERDICTS["C3"]),
            dict(claim="C4", rung="trend", published="local trend survives, global weakens",
                 ours=", ".join(f"{k} r {before:.3f} to {after:.3f}" for k, (before, after) in trends.items()) + " (no CI)"
                      if trends else "Language scores tie, rank comparison skipped.",
                 vs_random="before and after null subtraction", verdict=VERDICTS["C4"]),
        ],
        checklist=CHECKLIST,
        log=log,
    )
    print(f"note written to {note_path.relative_to(root_dir)} ({len(note_path.read_text().splitlines())} lines)")

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",  # e.g. "A = C < B", from smallest to largest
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

quiz = Quiz({
    "Q1": Interval("e", points=2),
    "Q2": Interval("b", points=2),
    "Q3": Interval("c", points=3),
    "Q4": Ranking("C < B < A"),
    "Q5": Interval("d", points=3),
})
quiz.score(my_answers)

# %%

if MAIN:
    rows = t.randperm(1024, generator=t.Generator().manual_seed(100))
    fraction = per_item_mutual_knn(FEATURES["1.4b"][-1], FEATURES["dinov2"][-1][rows], k=50).mean()
    print(f"Shared fraction {fraction:.4f}, shared neighbours per row {50 * fraction:.2f}")

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    started = time.perf_counter()
    q1_values = []
    for seed in range(3):
        rows = t.randperm(1024, generator=t.Generator().manual_seed(100 + seed))
        q1_values.append(float(per_item_mutual_knn(FEATURES["1.4b"][-1], FEATURES["dinov2"][-1][rows], k=50).mean()))
    q1_count = 50 * float(np.mean(q1_values))
    print(f"Q1: k = 50 on shuffled pairs, three shuffles: {[round(v, 4) for v in q1_values]}; mean {np.mean(q1_values):.4f} (50/1023 = {50 / 1023:.4f}), mean count {q1_count:.3f}")
    
    shuffle = t.randperm(1024, generator=t.Generator().manual_seed(7))
    q2_runs = []  # the same caption shuffle for all three estimates of the null mean
    for seed in range(3):
        observed, null = mnn_null(on_device("1.4b")[:, shuffle], vision, seed=seed)
        q2_runs.append(observed - float(null.mean()))
    q2_value = float(np.mean(q2_runs))
    print(f"Q2: caption shuffle 7, calibrated, null seeds 0, 1, 2: {[round(v, 4) for v in q2_runs]}; mean {q2_value:+.4f}")
    
    model, tokenizer = utils.load_pythia("1.4b", device)
    observed, null = mnn_null(extract_language_features(model, tokenizer, [" ".join(c.split()[:5]) for c in captions]).to(device), vision)
    q3_value = observed - float(null.mean()) - CALIBRATED["1.4b"]
    print(f"Q3: five-word captions: calibrated {observed - float(null.mean()):.4f}, change {q3_value:+.4f} ({sum(len(c.split()) > 5 for c in captions)} captions shortened)")
    del model
    
    last = {}
    for name in ("70m", "410m", "1.4b"):
        observed, null = mnn_null(on_device(name)[-1:], vision[-1:])
        last[name] = observed - float(null.mean())
    q4_values = {
        "A": last["410m"] - last["70m"],
        "B": last["1.4b"] - last["410m"],
        "C": abs(last["1.4b"] - CALIBRATED["1.4b"]),
    }
    print("Q4: calibrated last layers", {k: round(v, 4) for k, v in last.items()})
    print("Q4: changes", {k: round(v, 4) for k, v in q4_values.items()})
    
    model, tokenizer = utils.untrained_pythia("1.4b", seed=0, device=device)
    observed, null = mnn_null(extract_language_features(model, tokenizer, captions).to(device), vision)
    random_large = observed - float(null.mean())
    trained_rise = CALIBRATED["1.4b"] - CALIBRATED["160m"]
    random_rise = random_large - CALIBRATED["untrained_160m"]
    q5_percent = 100 * (trained_rise - random_rise) / trained_rise
    print(f"Q5: untrained Pythia-1.4B: raw {observed:.4f}, calibrated {random_large:.4f} (p = {calibrated_p(observed, null):.4f})")
    print(f"Q5: trained rise {trained_rise:.4f}, random rise {random_rise:.4f}, retained {q5_percent:.1f}%")
    del model
    gc.collect()
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    
    utils.plot_quiz_runs(
        q1={"expected": [50**2 / 1023], "shuffled": [50 * v for v in q1_values]},
        q2={f"seed {i}": [v] for i, v in enumerate(q2_runs)},
        q3={"original": [0.0], "20 words": [TRUNCATION["20 words"] - CALIBRATED["1.4b"]],
            "10 words": [TRUNCATION["10 words"] - CALIBRATED["1.4b"]], "5 words": [q3_value]},
        q4={label: [value] for label, value in q4_values.items()},
        q5={"trained": [trained_rise], "random": [random_rise], "adjusted": [trained_rise - random_rise]},
    )
    
    # Check the analytic expectation and each repeated estimate as well as the scored means.
    EDGES = {"Q1": [0.1, 0.5, 1, 2], "Q2": [-0.005, 0.005, 0.02, 0.05], "Q3": [-0.04, -0.015, -0.005, 0.005], "Q5": [0, 25, 50, 90]}
    assert all(interval_of(v, EDGES["Q1"]) == quiz.questions["Q1"].key for v in [50**2 / 1023, *(50 * x for x in q1_values)])
    assert all(interval_of(v, EDGES["Q2"]) == quiz.questions["Q2"].key for v in q2_runs)
    measured = {"Q1": q1_count, "Q2": q2_value, "Q3": q3_value, "Q5": q5_percent}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert Ranking.from_values(q4_values, eps=0.005).key_text == quiz.questions["Q4"].key_text, f"Q4: the key says {quiz.questions['Q4'].key_text}, the runs say {Ranking.from_values(q4_values, eps=0.005).key_text}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
    if t.cuda.is_available():
        print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    print(f"whole notebook: {time.perf_counter() - run_started:.0f} s")

# %%
