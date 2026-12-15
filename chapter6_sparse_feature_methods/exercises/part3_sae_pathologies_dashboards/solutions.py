# %%


import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython.display import display

chapter = "chapter6_sparse_feature_methods"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / "part3_sae_pathologies_dashboards"
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))

import part3_sae_pathologies_dashboards.tests as tests
import part3_sae_pathologies_dashboards.utils as utils

MAIN = __name__ == "__main__"
device = "cuda" if t.cuda.is_available() else "cpu"
t.manual_seed(0)
print(f"torch={t.__version__} | device={device}")

# %%

def encode_relu(x: np.ndarray, encoder: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Encode (examples, input) into nonnegative (examples, features) codes."""
    return np.maximum(x @ encoder + bias, 0.0)


if MAIN:
    tests.test_encode_relu(encode_relu)

# %%

if MAIN:
    toy_x = utils.word_properties(utils.TOY_WORDS)
    z_narrow = encode_relu(toy_x, utils.E_NARROW, np.zeros(2))
    z_wide = encode_relu(toy_x, utils.E_WIDE, np.zeros(3))
    starts_with_a = toy_x[:, 0].astype(bool)
    mse = {
        "narrow": utils.reconstruction_mse(toy_x, utils.decode_features(z_narrow, utils.D_NARROW, 0.0)),
        "wide": utils.reconstruction_mse(toy_x, utils.decode_features(z_wide, utils.D_WIDE, 0.0)),
    }
    print("reconstruction MSE:", mse)
    display(
        pd.DataFrame(
            {"narrow A": z_narrow[:, 0], "wide A": z_wide[:, 0], "wide B": z_wide[:, 1], "wide apple": z_wide[:, 2]},
            index=utils.TOY_WORDS,
        )
    )

# %%

def precision_recall(activations: np.ndarray, concept: np.ndarray, threshold: float = 0.0) -> tuple[float, float]:
    """Precision and recall of `activations > threshold` as a detector of `concept`."""
    active = np.asarray(activations) > threshold
    positive = np.asarray(concept, dtype=bool)
    true_positives = np.count_nonzero(active & positive)
    precision = true_positives / active.sum() if active.any() else 0.0
    recall = true_positives / positive.sum() if positive.any() else 0.0
    return float(precision), float(recall)


if MAIN:
    tests.test_precision_recall(precision_recall)

# %%

def absorption_candidates(
    concept: np.ndarray, primary: np.ndarray, alternatives: np.ndarray, threshold: float = 0.0
) -> np.ndarray:
    """Examples with the concept where `primary` is off and some alternative feature is on."""
    return np.asarray(concept, dtype=bool) & (primary <= threshold) & np.any(alternatives > threshold, axis=1)


if MAIN:
    tests.test_absorption_candidates(absorption_candidates)

# %%

def ablate_features(x: np.ndarray, codes: np.ndarray, decoder: np.ndarray, indices: list[int]) -> np.ndarray:
    """`x` with the selected features' decoded contributions removed, keeping the reconstruction error."""
    indices = list(indices)
    return x - codes[:, indices] @ decoder[indices]


if MAIN:
    tests.test_ablate_features(ablate_features)

# %%

if MAIN:
    shuffled = np.random.default_rng(0).permutation(starts_with_a)
    audit = pd.DataFrame(
        [precision_recall(z_wide[:, 0], starts_with_a), precision_recall(z_wide[:, 0], shuffled)],
        index=["wide A vs starts with A", "wide A vs shuffled labels"],
        columns=["precision", "recall"],
    )
    display(audit)
    alternatives = z_wide[:, [1, 2]]
    print("absorption candidates:", np.array(utils.TOY_WORDS)[absorption_candidates(starts_with_a, z_wide[:, 0], alternatives)])

    def a_margin(x):
        logits = x @ utils.TOY_W_U
        return logits[:, 0] - logits[:, 1]

    conditions = {"general A": [0], "apple": [2], "A and apple": [0, 2], "B (control)": [1]}
    margin_drop = pd.DataFrame(
        {name: a_margin(toy_x) - a_margin(ablate_features(toy_x, z_wide, utils.D_WIDE, ids)) for name, ids in conditions.items()},
        index=utils.TOY_WORDS,
    )[starts_with_a]

    fig, (ax_codes, ax_drop) = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    image = ax_codes.imshow(np.c_[z_narrow[:, 0], z_wide[:, 0], z_wide[:, 2]], aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax_codes.set(xticks=range(3), xticklabels=["narrow A", "wide A", "wide apple"], yticks=range(8),
                 yticklabels=utils.TOY_WORDS, title="Codes: apple's A moved to the apple feature")
    fig.colorbar(image, ax=ax_codes)
    margin_drop.plot.bar(ax=ax_drop, width=0.8)
    ax_drop.set(ylabel="drop in the A-minus-B margin", title="Ablating each feature, A-words only")
    ax_drop.tick_params(axis="x", rotation=0)
    ax_drop.legend(title="ablated", loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    plt.show()

# %%

if MAIN:
    from sae_lens import HookedSAETransformer

    model = HookedSAETransformer.from_pretrained("gpt2", device=device)
    word_ids, words = utils.single_token_words(model.tokenizer)
    LAYER = 8
    HOOK = f"blocks.{LAYER}.hook_resid_pre"
    acts = utils.word_activations(model, word_ids, HOOK)
    train_idx, test_idx = utils.train_test_split(len(words))
    sae = utils.load_sae(utils.RES_RELEASE, HOOK, device)
    codes = utils.sae_codes(sae, acts)
    W_dec = sae.W_dec.detach()
    print(f"{len(words)} words, activations {tuple(acts.shape)}, SAE codes {tuple(codes.shape)}")
    print("average latents active per word:", round((codes > 0).sum(1).float().mean().item(), 1))

# %%

def first_letter_probe(
    acts: t.Tensor, labels: t.Tensor, steps: int = 500, lr: float = 1e-2, weight_decay: float = 1e-4
) -> tuple[t.Tensor, t.Tensor]:
    """A logistic probe for `labels` on `acts`, returned as (direction, bias) in raw activation units."""
    acts = acts.float()
    y = labels.float().to(acts.device)
    mean, scale = acts.mean(0), acts.std()
    x = (acts - mean) / scale
    w = t.zeros(acts.shape[1], device=acts.device, requires_grad=True)
    b = t.zeros((), device=acts.device, requires_grad=True)
    optimizer = t.optim.Adam([w, b], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = t.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y) + weight_decay * w.pow(2).sum()
        loss.backward()
        optimizer.step()
    direction = w.detach() / scale
    return direction, b.detach() - mean @ direction


if MAIN:
    tests.test_first_letter_probe(first_letter_probe)

# %%

if MAIN:
    LETTER = "s"
    is_letter = t.tensor([w[0] == LETTER for w in words])
    probe_w, probe_b = first_letter_probe(acts[train_idx], is_letter[train_idx])
    shuffled_labels = is_letter[t.randperm(len(words), generator=t.Generator().manual_seed(1))]
    shuffled_w, shuffled_b = first_letter_probe(acts[train_idx], shuffled_labels[train_idx])

    def probe_scores(direction, bias, idx):
        return acts[idx] @ direction + bias

    probe_table = pd.DataFrame(
        [
            precision_recall((probe_scores(probe_w, probe_b, test_idx) > 0).cpu().numpy(), is_letter[test_idx].numpy()),
            precision_recall((probe_scores(shuffled_w, shuffled_b, test_idx) > 0).cpu().numpy(), is_letter[test_idx].numpy()),
        ],
        index=["S probe", "shuffled-label probe"],
        columns=["precision", "recall"],
    )
    display(probe_table.round(3))
    print(f"S-words: {is_letter.sum().item()} of {len(words)}; in the test split: {is_letter[test_idx].sum().item()}")

# %%

def match_feature_to_probe(W_dec: t.Tensor, direction: t.Tensor) -> int:
    """Index of the decoder row with the largest cosine similarity to `direction`."""
    cosines = (W_dec / W_dec.norm(dim=1, keepdim=True)) @ (direction / direction.norm())
    return int(cosines.argmax())


if MAIN:
    tests.test_match_feature_to_probe(match_feature_to_probe)

# %%

if MAIN:
    unit_probe = probe_w / probe_w.norm()
    decoder_cosine = (W_dec / W_dec.norm(dim=1, keepdim=True)) @ unit_probe
    main = match_feature_to_probe(W_dec, probe_w)
    density = (codes > 0).float().mean(0)
    similar = ((density - density[main]).abs() < 0.2 * density[main]).nonzero().flatten().tolist()
    random_latent = int(np.random.default_rng(0).choice([j for j in similar if j != main]))
    test_letter = is_letter[test_idx].numpy()
    feature_table = pd.DataFrame(
        [
            (main, decoder_cosine[main].item(), density[main].item(), *precision_recall(codes[test_idx, main].cpu().numpy(), test_letter)),
            (random_latent, decoder_cosine[random_latent].item(), density[random_latent].item(),
             *precision_recall(codes[test_idx, random_latent].cpu().numpy(), test_letter)),
        ],
        index=["matched latent", "random latent, same density"],
        columns=["latent", "cosine with probe", "density", "precision", "recall"],
    )
    display(feature_table.round(4))
    top_words = t.argsort(codes[:, main], descending=True)[:20].tolist()
    print("matched latent's top words:", [words[i] for i in top_words])

# %%

def absorption_report(
    codes: t.Tensor,
    W_dec: t.Tensor,
    probe_w: t.Tensor,
    probe_b: t.Tensor,
    acts: t.Tensor,
    is_letter: t.Tensor,
    main: int,
    min_share: float = 0.4,
) -> dict:
    """Recall of the main latent, the S-words it misses, and which latent (if any) absorbed each one."""
    is_letter = is_letter.to(codes.device)
    fires = codes[:, main] > 0
    recall = (fires & is_letter).sum().item() / max(is_letter.sum().item(), 1)
    precision = (fires & is_letter).sum().item() / max(fires.sum().item(), 1)
    probe_hits = is_letter & ((acts @ probe_w + probe_b) > 0)
    missed = probe_hits & ~fires
    contributions = codes * (W_dec @ probe_w)[None]
    top_value, top = contributions.max(dim=1)
    share = top_value / contributions.clamp(min=0).sum(dim=1).clamp(min=1e-9)
    absorbed = missed & (share >= min_share) & (top_value > 0)
    absorber = t.where(absorbed, top, t.full_like(top, -1))
    return {
        "recall": recall,
        "precision": precision,
        "probe_hits": probe_hits,
        "missed": missed,
        "absorbed": absorbed,
        "absorber": absorber,
        "absorption_rate": absorbed.sum().item() / max(probe_hits.sum().item(), 1),
    }


if MAIN:
    tests.test_absorption_report(absorption_report)

# %%

if MAIN:
    report = absorption_report(codes[test_idx], W_dec, probe_w, probe_b, acts[test_idx], is_letter[test_idx], main)
    print({k: round(v, 3) for k, v in report.items() if isinstance(v, float)})
    print(f"probe hits {report['probe_hits'].sum().item()}, missed {report['missed'].sum().item()}, "
          f"absorbed {report['absorbed'].sum().item()}")
    rows = []
    for i in report["absorbed"].nonzero().flatten().tolist()[:12]:
        j = report["absorber"][i].item()
        fires_on = (codes[:, j] > 0).nonzero().flatten()
        top_of_j = t.argsort(codes[:, j], descending=True)[:6].tolist()
        rows.append({
            "word": words[test_idx[i]],
            "absorbing latent": j,
            "cosine with probe": round(decoder_cosine[j].item(), 3),
            "words it fires on": len(fires_on),
            "share of those starting with s": round(np.mean([words[k][0] == LETTER for k in fires_on.tolist()]), 2),
            "its top words": ", ".join(words[k] for k in top_of_j),
        })
    absorbed_table = pd.DataFrame(rows)
    display(absorbed_table)

# %%

if MAIN:
    hits = report["probe_hits"].nonzero().flatten()
    n_fires = (codes[test_idx][hits, main] > 0).sum().item()
    n_absorbed = report["absorbed"].sum().item()
    n_spread = len(hits) - n_fires - n_absorbed
    examples = [f"{row['word']} → latent {row['absorbing latent']} ({row['its top words']})" for row in rows[:8]]

    fig, (ax_split, ax_controls) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.6, 1]},
                                               constrained_layout=True)
    left = 0
    for count, colour, name in [(n_fires, "#2a6f97", "main latent fires"),
                                (n_absorbed, "#d18f00", "absorbed: one latent carries ≥ 40%"),
                                (n_spread, "#bbbbbb", "missed, spread over many latents")]:
        ax_split.barh([0], [count], left=left, color=colour, height=0.5, label=f"{name} ({count})")
        left += count
    ax_split.set(xlim=(0, len(hits)), ylim=(-2.6, 0.6), yticks=[], xlabel="test S-words the probe detects",
                 title=f"Where the letter goes: {len(hits)} S-words, main latent {main}")
    ax_split.legend(loc="lower right", frameon=False, fontsize=8)
    ax_split.text(0, -0.5, "Absorbed words and their absorbing latents' top words:\n" + "\n".join(examples),
                  va="top", fontsize=8, family="monospace")
    for side in ["left", "right", "top"]:
        ax_split.spines[side].set_visible(False)
    control_values = {
        "S probe recall": probe_table.loc["S probe", "recall"],
        "shuffled-label probe recall": probe_table.loc["shuffled-label probe", "recall"],
        "main latent recall": feature_table.loc["matched latent", "recall"],
        "random latent recall": feature_table.loc["random latent, same density", "recall"],
        "absorption rate": report["absorption_rate"],
    }
    ax_controls.barh(list(control_values)[::-1], list(control_values.values())[::-1],
                     color=["#d18f00", "#9aa5b1", "#2a6f97", "#9aa5b1", "#2a6f97"])
    for y, value in enumerate(list(control_values.values())[::-1]):
        ax_controls.text(value + 0.01, y, f"{value:.2f}", va="center", fontsize=8)
    ax_controls.set(xlim=(0, 1), title="Signals (blue, orange) and controls (grey)")
    plt.show()

# %%

if MAIN:

    def letter_absorption(letter: str, codes=codes, W_dec=W_dec, acts=acts) -> dict:
        labels = t.tensor([w[0] == letter for w in words])
        direction, bias = first_letter_probe(acts[train_idx], labels[train_idx])
        latent = match_feature_to_probe(W_dec, direction)
        result = absorption_report(codes[test_idx], W_dec, direction, bias, acts[test_idx], labels[test_idx], latent)
        return {"letter": letter, "latent": latent, "recall": round(result["recall"], 3),
                "probe hits": result["probe_hits"].sum().item(), "absorption rate": round(result["absorption_rate"], 3)}

    print(letter_absorption("p"))

# %%

def children(parent_dir: t.Tensor, wider_W_dec: t.Tensor, k: int = 3) -> tuple[t.Tensor, t.Tensor]:
    """The k decoder rows of a wider SAE closest in cosine to `parent_dir`: (indices, cosines), best first."""
    cosines = (wider_W_dec / wider_W_dec.norm(dim=1, keepdim=True)) @ (parent_dir / parent_dir.norm())
    values, indices = cosines.topk(k)
    return indices, values


def split_tree(parent_dir: t.Tensor, decoders: list[t.Tensor], k: int = 2, children=children) -> list[tuple[int, list[int]]]:
    """Follow a latent through successively wider decoders, k children per node."""
    tree, frontier = [], [parent_dir]
    for W in decoders:
        found = []
        for direction in frontier:
            for index in children(direction, W, k)[0].tolist():
                if index not in found:
                    found.append(index)
        tree.append((W.shape[0], found))
        frontier = [W[i] for i in found]
    return tree


if MAIN:
    tests.test_children(children)
    tests.test_split_tree(split_tree, children)

# %%

if MAIN:
    family = {}
    for width in utils.SPLITTING_WIDTHS:
        family_sae = utils.load_sae(utils.SPLITTING_RELEASE, f"{HOOK}_{width}", device)
        family[width] = (family_sae.W_dec.detach(), utils.sae_codes(family_sae, acts))
        del family_sae
    root_W, root_codes = family[768]
    root = match_feature_to_probe(root_W, probe_w)
    tree = split_tree(root_W[root], [family[w][0] for w in utils.SPLITTING_WIDTHS[1:]], k=2)

    def describe(width, index):
        W, c = family[width]
        top = t.argsort(c[:, index], descending=True)[:5].tolist()
        return {"width": width, "latent": index, "cosine with probe": round(((W[index] / W[index].norm()) @ unit_probe).item(), 3),
                "words it fires on": int((c[:, index] > 0).sum()), "top words": ", ".join(words[i] for i in top)}

    tree_rows = [describe(768, root)] + [describe(width, i) for width, nodes in tree for i in nodes]
    tree_table = pd.DataFrame(tree_rows)
    print(f"{len(tree_table)} latents in the walk; showing the {(tree_table['words it fires on'] >= 5).sum()} "
          "that fire on at least 5 words")
    tree_table = tree_table[tree_table["words it fires on"] >= 5].reset_index(drop=True)
    display(tree_table)

    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    level_of = {768: 0, **{w: n + 1 for n, w in enumerate(utils.SPLITTING_WIDTHS[1:])}}
    for level, (width, group) in enumerate(tree_table.groupby("width", sort=False)):
        for k, (_, row) in enumerate(group.iterrows()):
            y = k - (len(group) - 1) / 2
            ax.scatter(level_of[width], y, s=20 + 800 * max(row["cosine with probe"], 0), color="#2a6f97", alpha=0.8)
            first_words = ", ".join(row["top words"].split(", ")[:2])
            ax.annotate(f"{row['latent']}: {first_words} ({row['words it fires on']})", (level_of[width], y),
                        xytext=(7, 4), textcoords="offset points", fontsize=7)
    ax.set(xticks=range(len(utils.SPLITTING_WIDTHS)), xticklabels=utils.SPLITTING_WIDTHS, yticks=[],
           xlabel="SAE width",
           title="The S latent's family: latent: top words (words it fires on); dot size = cosine with the S probe")
    plt.show()

# %%

if MAIN:
    ATTN_LAYER = 5
    attn_sae = utils.load_sae(utils.ATTN_RELEASE, f"blocks.{ATTN_LAYER}.hook_z", device)
    rep_tokens = utils.induction_tokens(model)
    z_rep = utils.hook_z(model, rep_tokens, ATTN_LAYER)
    half = (rep_tokens.shape[1] - 1) // 2
    f_rep = utils.encode_hook_z(attn_sae, z_rep)
    second_minus_first = f_rep[:, 1 + half :].mean((0, 1)) - f_rep[:, 1 : 1 + half].mean((0, 1))
    candidates = second_minus_first.topk(5).indices.tolist()
    print("strongest induction features (second-half minus first-half mean):",
          [(j, round(second_minus_first[j].item(), 2)) for j in candidates])
    pile = utils.pile_tokens(model)
    z_pile = utils.hook_z(model, pile, ATTN_LAYER)[:, 1:].flatten(0, 1)
    z_mean = z_pile.mean(0)
    INDUCTION_FEATURE = 43256

# %%

def head_preactivation_contributions(z: t.Tensor, W_enc: t.Tensor) -> t.Tensor:
    """Each head's contribution to each feature's pre-activation, shape (positions, heads, features)."""
    n_heads, d_head = z.shape[-2:]
    return t.einsum("nhd,hdf->nhf", z, W_enc.reshape(n_heads, d_head, -1))


if MAIN:
    tests.test_head_preactivation_contributions(head_preactivation_contributions)

# %%

if MAIN:
    n_heads, d_head = model.cfg.n_heads, model.cfg.d_head
    b_dec_heads = attn_sae.b_dec.reshape(n_heads, d_head)
    z_second = z_rep[:, 1 + half :].flatten(0, 1)

    def head_shares(z, feature=INDUCTION_FEATURE):
        contributions = head_preactivation_contributions(z - b_dec_heads, attn_sae.W_enc[:, [feature]])[..., 0]
        mean = contributions.mean(0)
        return mean / mean.clamp(min=0).sum()

    shares = head_shares(z_second)
    top_heads = shares.argsort(descending=True)[:3].tolist()

    def ablated_activation(head, z=z_second, feature=INDUCTION_FEATURE):
        edited = z.clone()
        edited[:, head] = z_mean[head]
        return utils.encode_hook_z(attn_sae, edited)[:, feature].mean().item()

    clean = utils.encode_hook_z(attn_sae, z_second)[:, INDUCTION_FEATURE].mean().item()
    ablation = pd.Series({h: ablated_activation(h) for h in range(n_heads)})
    print(f"feature {INDUCTION_FEATURE}: mean activation {clean:.3f} on second-half positions, "
          f"{f_rep[:, 1 : 1 + half, INDUCTION_FEATURE].mean().item():.3f} on first-half positions")
    display(pd.DataFrame({"share of pre-activation": shares.cpu().numpy(), "activation after mean-ablating": ablation})
            .rename_axis(f"head {ATTN_LAYER}.h").round(3).T)

# %%

def head_decoder_logit_effects(W_dec: t.Tensor, W_O: t.Tensor, W_U: t.Tensor) -> t.Tensor:
    """Direct logit effect of each feature through each head's slice of its decoder row."""
    n_heads, d_head, _ = W_O.shape
    return t.einsum("fhd,hdr,rv->fhv", W_dec.reshape(len(W_dec), n_heads, d_head), W_O, W_U)


if MAIN:
    tests.test_head_decoder_logit_effects(head_decoder_logit_effects)

# %%

if MAIN:
    with t.inference_mode():
        effects = head_decoder_logit_effects(
            attn_sae.W_dec[[INDUCTION_FEATURE]], model.W_O[ATTN_LAYER], model.W_U
        )[0]
    norms = effects.norm(dim=-1)
    print("decoder-side logit-effect norm by head:", {h: round(norms[h].item(), 2) for h in top_heads})

    fig, (ax_share, ax_ablate) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    heads = np.arange(n_heads)
    ax_share.bar(heads, shares.cpu().numpy(), color=["#d18f00" if h in top_heads else "#9aa5b1" for h in heads])
    ax_share.set(xticks=heads, xlabel=f"head in layer {ATTN_LAYER}", ylabel="share of mean pre-activation",
                 title=f"Who writes feature {INDUCTION_FEATURE}? (encoder attribution)")
    ax_ablate.bar(heads, ablation.values, color=["#d18f00" if h == top_heads[0] else "#9aa5b1" for h in heads])
    ax_ablate.axhline(clean, color="black", lw=1, label="no ablation")
    ax_ablate.set(xticks=heads, xlabel="head mean-ablated", ylabel="feature activation",
                  title="Mean-ablating each head (the other heads are the control)")
    ax_ablate.legend(frameon=False)
    plt.show()

# %%

def dashboard_record(
    feature: int,
    label: str,
    words: list[str],
    activations: t.Tensor,
    concept: t.Tensor,
    logit_effects: t.Tensor,
    vocab: list[str],
    k: int = 10,
) -> dict:
    """A dashboard for one latent: top examples, coverage and the tokens it promotes."""
    activations = activations.float().cpu()
    order = t.argsort(activations, descending=True, stable=True)[:k]
    active = activations > 0
    concept = concept.cpu().bool()
    hits = (active & concept).sum().item()
    top_logit = logit_effects.float().cpu().topk(k)
    return {
        "feature": int(feature),
        "label": label,
        "top_examples": [(words[i], float(activations[i])) for i in order.tolist()],
        "n_active": int(active.sum()),
        "precision": hits / max(int(active.sum()), 1),
        "recall": hits / max(int(concept.sum()), 1),
        "top_logits": [(vocab[i], float(v)) for v, i in zip(top_logit.values.tolist(), top_logit.indices.tolist())],
    }


if MAIN:
    tests.test_dashboard_record(dashboard_record)

# %%

def validate_dashboard(
    record: dict, ablation_effect: float, control_effect: float, min_precision: float = 0.6, min_recall: float = 0.5
) -> dict:
    """Three checks a dashboard label has to pass, and whether it passes all of them."""
    checks = {
        "precise": record["precision"] >= min_precision,
        "covers": record["recall"] >= min_recall,
        "causal": ablation_effect > control_effect,
    }
    checks["label_survives"] = all(checks.values())
    return checks


if MAIN:
    tests.test_validate_dashboard(validate_dashboard)

# %%

if MAIN:
    vocab = [model.tokenizer.decode([i]) for i in range(model.cfg.d_vocab)]
    with t.inference_mode():
        main_logit_effects = W_dec[main] @ model.W_U
    record = dashboard_record(main, "starts with s", words, codes[:, main], is_letter, main_logit_effects, vocab)

    def ablation_drop(latent):
        """Mean drop in the S probe's score when `latent` is removed, on the words where it fires."""
        on = codes[:, latent] > 0
        edited = acts[on] - codes[on][:, [latent]] * W_dec[latent][None]
        return ((acts[on] - edited) @ probe_w).mean().item()

    main_drop, control_drop = ablation_drop(main), ablation_drop(random_latent)
    checks = validate_dashboard(record, main_drop, control_drop)
    print(f"latent {main}: fires on {record['n_active']} words, precision {record['precision']:.3f}, "
          f"recall {record['recall']:.3f}")
    print(f"probe-score drop when ablated: {main_drop:.2f} (random latent {random_latent}: {control_drop:.2f})")
    print("checks:", checks)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    top = record["top_examples"][::-1]
    axes[0].barh([w for w, _ in top], [a for _, a in top], color="#2a6f97")
    axes[0].set(title=f"Latent {main}: top words", xlabel="activation")
    active_values = codes[:, main][codes[:, main] > 0].cpu().numpy()
    on_s = codes[is_letter.to(codes.device), main]
    axes[1].hist([active_values, on_s[on_s > 0].cpu().numpy()], bins=25, label=["all words it fires on", "S-words"],
                 color=["#9aa5b1", "#2a6f97"])
    axes[1].set(title=f"Fires on {record['n_active']} words; recall {record['recall']:.2f}", xlabel="activation",
                ylabel="words")
    axes[1].legend(frameon=False)
    logits = record["top_logits"][::-1]
    axes[2].barh([repr(w) for w, _ in logits], [v for _, v in logits], color="#d18f00")
    axes[2].set(title="Tokens it promotes most (direct logit effect)", xlabel="logit effect")
    plt.show()

# %%

def neuronpedia_url(model_id: str, sae_id: str, feature: int) -> str:
    """The Neuronpedia page for one latent."""
    return f"https://www.neuronpedia.org/{model_id}/{sae_id}/{feature}"


if MAIN:
    tests.test_neuronpedia_url(neuronpedia_url)

# %%

if MAIN:
    print("S latent:        ", neuronpedia_url("gpt2-small", "8-res-jb", main))
    print("induction feature:", neuronpedia_url("gpt2-small", "5-att-kk", INDUCTION_FEATURE))
    vis_path = utils.render_with_sae_vis(sae, model, pile[:, :64], main, str(Path(tempfile.gettempdir()) / f"sae_vis_{main}.html"))
    print("sae-vis dashboard written to", vis_path, "(open it in a browser)")

# %%

my_answers = {  # Q1: "yes" or "no"; Q2-Q4: "a" to "e"; Q5: a ranking such as "A < B = C"
    "Q1": "",
    "Q2": "",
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
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Word("no", points=1),
        "Q2": Interval("c", points=2),
        "Q3": Interval("d", points=3),
        "Q4": Interval("d", points=3),
        "Q5": Ranking("A < C < B"),
    }
)
quiz.score(my_answers)

# %%

EDGES_Q2 = [0.05, 0.1, 0.2, 0.3]
EDGES_Q3 = [0.1, 0.25, 0.4, 0.6]
EDGES_Q4 = [0.2, 0.35, 0.5, 0.7]


def letter(value: float, edges: list[float]) -> str:
    """The interval (a to e) that `value` falls in, given four increasing edges."""
    return "abcde"[sum(value >= edge for edge in edges)]


if MAIN:
    # Q1: the toy with applejack.
    applejack = encode_relu(utils.word_properties(["applejack"]), utils.E_WIDE, np.zeros(3))
    q1 = "yes" if applejack[0, 0] <= 0 else "no"

    # Q2: the letter T at layer 8.
    q2 = letter_absorption("t")["recall"]

    # Q3: the 1,536-latent SAE.
    W_1536, codes_1536 = family[1536]
    q3 = letter_absorption("s", codes=codes_1536, W_dec=W_1536)["recall"]

    # Q4: layer 4.
    acts_4 = utils.word_activations(model, word_ids, "blocks.4.hook_resid_pre")
    sae_4 = utils.load_sae(utils.RES_RELEASE, "blocks.4.hook_resid_pre", device)
    q4 = letter_absorption("s", codes=utils.sae_codes(sae_4, acts_4), W_dec=sae_4.W_dec.detach(), acts=acts_4)[
        "absorption rate"
    ]

    # Q5: shares after mean-ablating head 5.1.
    ablated = z_second.clone()
    ablated[:, 1] = z_mean[1]
    after = head_shares(ablated)
    q5_values = {"A": after[1].item(), "B": after[5].item(), "C": after[9].item()}
    q5 = Ranking.from_values(q5_values, eps=0.05)

    print(f"Q1: applejack's general-A code {applejack[0, 0]:.1f} -> {q1}")
    print(f"Q2: T recall {q2:.3f}  Q3: width-1536 S recall {q3:.3f}  Q4: layer-4 absorption rate {q4:.3f}")
    print("Q5: shares after ablating head 5.1:", {k: round(v, 3) for k, v in q5_values.items()}, "->", q5.key_text)
    assert q1 == quiz.questions["Q1"].key
    assert letter(q2, EDGES_Q2) == quiz.questions["Q2"].key
    assert letter(q3, EDGES_Q3) == quiz.questions["Q3"].key
    assert letter(q4, EDGES_Q4) == quiz.questions["Q4"].key
    assert q5.key_text == quiz.questions["Q5"].key_text
    print("The written key matches these runs.")

    fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    names = ["Q2: T recall", "Q3: width-1536 S recall", "Q4: layer-4 absorption", "Q5: head 5.5 share", "Q5: head 5.9 share"]
    values = [q2, q3, q4, q5_values["B"], q5_values["C"]]
    ax.barh(names[::-1], values[::-1], color="#2a6f97")
    ax.set(xlim=(0, 1), title="The quiz runs")
    plt.show()

# %%

if MAIN:
    letters = [c for c in "abcdefghijklmnopqrstuvwxyz" if sum(w[0] == c for w in words) >= 300]
    by_letter = pd.DataFrame([letter_absorption(c) for c in letters]).set_index("letter")
    by_width = pd.DataFrame(
        [{"width": w, **letter_absorption("s", codes=family[w][1], W_dec=family[w][0])} for w in utils.SPLITTING_WIDTHS]
    ).set_index("width")
    display(by_width[["latent", "recall", "absorption rate"]])

    fig, (ax_letters, ax_width) = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
    by_letter[["recall", "absorption rate"]].plot.bar(ax=ax_letters, color=["#2a6f97", "#d18f00"])
    ax_letters.set(title="Layer 8, 24,576 latents: every letter with ≥ 300 words", ylim=(0, 1))
    ax_width.plot(by_width.index, by_width["recall"], "o-", color="#2a6f97", label="matched latent's recall")
    ax_width.plot(by_width.index, by_width["absorption rate"], "s-", color="#d18f00", label="absorption rate")
    ax_width.set(xscale="log", xticks=utils.SPLITTING_WIDTHS, xticklabels=utils.SPLITTING_WIDTHS, ylim=(0, 1),
                 title="Letter S across the feature-splitting family", xlabel="SAE width")
    ax_width.legend(frameon=False)
    plt.show()

# %%
