# %%


MAIN = __name__ == "__main__"

# %%

import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython
from scipy.optimize import linear_sum_assignment

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter11_representation_geometry.exercises.part2_cca_svcca_alignment import (
    tests,
    utils,
)

if MAIN:
    t.set_num_threads(4)
    plt.style.use("seaborn-v0_8-whitegrid")

# %%

def svd_whitener(x: t.Tensor, variance_fraction: float = 1.0, max_rank: int | None = None) -> dict:
    """Training-only centred coordinates with identity covariance on the retained rank."""
    if x.ndim != 2 or len(x) < 3 or not x.is_floating_point() or not t.isfinite(x).all():
        raise ValueError("Use a finite floating [examples, features] matrix with at least three rows.")
    if not 0 < variance_fraction <= 1 or (max_rank is not None and max_rank < 1):
        raise ValueError("Keep a positive fraction of variance and a positive maximum rank.")
    mean = x.mean(0)
    centered = x - mean
    _, singular, vh = t.linalg.svd(centered, full_matrices=False)
    tolerance = max(x.shape) * t.finfo(x.dtype).eps * singular[0]
    rank = int((singular > tolerance).sum())
    if rank == 0:
        raise ValueError("A constant representation has no identifiable canonical coordinate.")
    fractions = singular[:rank].square() / singular[:rank].square().sum()
    retained = min(
        rank,
        int(t.searchsorted(fractions.cumsum(0), t.tensor(variance_fraction, device=x.device, dtype=x.dtype)).item()) + 1,
    )
    if max_rank is not None:
        retained = min(retained, max_rank)
    basis = vh[:retained].T
    whitening = basis * ((len(x) - 1) ** 0.5 / singular[:retained])
    return {
        "mean": mean,
        "basis": basis,
        "whitening": whitening,
        "variance_fractions": fractions,
        "retained_rank": retained,
        "numerical_rank": rank,
    }
if MAIN:
    tests.test_whitening_covariance_rank_and_training_only_fit(svd_whitener)
    tests.test_svcca_variance_cutoff_can_remove_a_low_variance_feature(svd_whitener)

# %%

def fit_cca(
    x: t.Tensor,
    y: t.Tensor,
    components: int | None = None,
    variance_fraction: float = 1.0,
    max_rank: int | None = None,
) -> dict:
    """Whiten each training view, then align by SVD of the cross-covariance."""
    if len(x) != len(y) or x.dtype != y.dtype or x.device != y.device:
        raise ValueError("CCA needs paired rows with matching dtype and device.")
    left = svd_whitener(x, variance_fraction, max_rank)
    right = svd_whitener(y, variance_fraction, max_rank)
    qx = (x - left["mean"]) @ left["whitening"]
    qy = (y - right["mean"]) @ right["whitening"]
    u, correlations, vh = t.linalg.svd(qx.T @ qy / (len(x) - 1), full_matrices=False)
    available = len(correlations)
    count = available if components is None else components
    if not 1 <= count <= available:
        raise ValueError("Canonical component count must fit both retained ranks.")
    x_map = left["whitening"] @ u[:, :count]
    y_map = right["whitening"] @ vh[:count].T
    canonical_y = (y - right["mean"]) @ y_map
    # Unit-variance canonical targets have this least-squares loading back to Y.
    y_loading = canonical_y.T @ (y - right["mean"]) / (len(x) - 1)
    return {
        "left": left,
        "right": right,
        "x_map": x_map,
        "y_map": y_map,
        "correlations": correlations[:count],
        "y_loading": y_loading,
        "train_rows": len(x),
    }


def paired_column_correlations(x: t.Tensor, y: t.Tensor) -> t.Tensor:
    """Signed Pearson correlation of each pair of matching columns; NaN for a constant column."""
    if x.ndim != 2 or x.shape != y.shape or len(x) < 3:
        raise ValueError("Use equally sized paired coordinate matrices.")
    xc = x - x.mean(0)
    yc = y - y.mean(0)
    denominator = xc.square().sum(0).sqrt() * yc.square().sum(0).sqrt()
    return t.where(denominator > 0, (xc * yc).sum(0) / denominator, t.full_like(denominator, t.nan))


def heldout_correlations(x: t.Tensor, y: t.Tensor, fit: dict) -> t.Tensor:
    """Apply both fitted maps to new rows and return the signed correlation of each canonical pair."""
    return paired_column_correlations((x - fit["left"]["mean"]) @ fit["x_map"], (y - fit["right"]["mean"]) @ fit["y_map"])
if MAIN:
    tests.test_canonical_correlations_match_known_oracle_under_affine_maps(fit_cca, heldout_correlations)
    tests.test_heldout_direction_is_fixed_and_negative_correlation_is_visible(fit_cca, heldout_correlations, paired_column_correlations)
    tests.test_independent_high_width_views_overfit_training_and_fail_heldout(fit_cca, heldout_correlations)

# %%

if MAIN:
    generator = t.Generator().manual_seed(811)
    rho = t.tensor([0.95, 0.60, 0.10], dtype=t.float64)
    a = t.tensor([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.0]], dtype=t.float64)
    b = t.tensor([[1.0, 0.0, 2.0], [1.0, 2.0, 0.0], [0.0, 1.0, 3.0]], dtype=t.float64)

    def paired_sample(rows):
        shared = t.randn(rows, 3, generator=generator, dtype=t.float64)
        noise = t.randn(rows, 3, generator=generator, dtype=t.float64)
        return shared @ a + 7, (shared * rho + noise * t.sqrt(1 - rho.square())) @ b - 13

    train_x, train_y = paired_sample(500)
    new_x, new_y = paired_sample(1000)
    paired_fit = fit_cca(train_x, train_y)
    permutation = t.randperm(len(train_y), generator=generator)
    shuffled_fit = fit_cca(train_x, train_y[permutation])
    independent_train_y = t.randn(len(train_x), 3, generator=generator, dtype=t.float64) @ b - 13
    independent_new_y = t.randn(len(new_x), 3, generator=generator, dtype=t.float64) @ b - 13
    independent_fit = fit_cca(train_x, independent_train_y)
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for fit, new_view, label, color in [
        (paired_fit, new_y, "Paired examples", "#37688c"),
        (shuffled_fit, new_y, "Shuffled correspondence", "#b64e32"),
        (independent_fit, independent_new_y, "Independent views", "#438579"),
    ]:
        ax.plot(range(1, 4), fit["correlations"], "o--", color=color, alpha=0.6, label=label + ": train")
        ax.plot(range(1, 4), heldout_correlations(new_x, new_view, fit), "s-", color=color, label=label + ": new rows")
        print(f"{label:24} train {[round(float(c), 2) for c in fit['correlations']]}  new rows {[round(float(c), 2) for c in heldout_correlations(new_x, new_view, fit)]}")
    ax.plot(range(1, 4), rho, "k:", label="Known population correlations")
    ax.axhline(0, color="#777", linewidth=0.7)
    ax.set(
        xlabel="Canonical pair",
        ylabel="Signed correlation",
        xticks=[1, 2, 3],
        ylim=(-1.05, 1.05),
        title="Shared structure must survive new paired examples",
    )
    ax.legend(fontsize=8)
    plt.show()

# %%

if MAIN:
    training_examples = 24
    widths = [4, 8, 16, 24, 40, 64]
    noise_results = []
    for seed in range(5):
        gen = t.Generator().manual_seed(820 + seed)
        for width in widths:
            x = t.randn(training_examples, width, generator=gen, dtype=t.float64)
            y = t.randn(training_examples, width + 3, generator=gen, dtype=t.float64)
            fitted = fit_cca(x, y, components=min(3, width, training_examples - 1))
            new_x = t.randn(500, width, generator=gen, dtype=t.float64)
            new_y = t.randn(500, width + 3, generator=gen, dtype=t.float64)
            noise_results.append(
                {
                    "seed": seed,
                    "width": width,
                    "train": float(fitted["correlations"].mean()),
                    "new": float(heldout_correlations(new_x, new_y, fitted).mean()),
                }
            )
    for width in widths:
        group = [row for row in noise_results if row["width"] == width]
        print(f"width {width:2}: mean of first three correlations, training {np.mean([r['train'] for r in group]):.3f}, new rows {np.mean([r['new'] for r in group]):+.3f}")
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for seed in range(5):
        rows = [row for row in noise_results if row["seed"] == seed]
        ax.plot(widths, [row["train"] for row in rows], color="#37688c", alpha=0.45, label="Training: independent views" if seed == 0 else None)
        ax.plot(widths, [row["new"] for row in rows], color="#b64e32", alpha=0.45, label="New rows: same fixed maps" if seed == 0 else None)
    ax.axvline(training_examples - 1, color="#777", linestyle=":", label="Centred sample dimension")
    ax.axhline(0, color="#777", linewidth=0.7)
    ax.set(
        xlabel="Feature width of first view",
        ylabel="Mean of first three canonical correlations",
        ylim=(-0.2, 1.05),
        title="High training correlation can be a sample-size artifact",
    )
    ax.legend(fontsize=8)
    plt.show()

# %%

def fit_procrustes(x: t.Tensor, y: t.Tensor) -> dict:
    """Translation and an orthogonal map minimizing the paired squared error on the training rows."""
    if x.ndim != 2 or x.shape != y.shape or len(x) < 3:
        raise ValueError("Procrustes needs paired matrices of equal feature width.")
    mean_x = x.mean(0)
    mean_y = y.mean(0)
    u, _, vh = t.linalg.svd((x - mean_x).T @ (y - mean_y), full_matrices=False)
    return {"mean_x": mean_x, "mean_y": mean_y, "rotation": u @ vh}
if MAIN:
    tests.test_procrustes_preserves_lengths_and_cannot_undo_anisotropic_scaling(fit_procrustes)

# %%

if MAIN:
    gen = t.Generator().manual_seed(840)
    base = t.randn(700, 3, generator=gen, dtype=t.float64)
    stretch = t.tensor([1.0, 3.0, 8.0], dtype=t.float64)
    turn = t.linalg.qr(t.randn(3, 3, generator=gen, dtype=t.float64)).Q
    copies = {"Rotated copy": base @ turn + 11, "Stretched copy": (base * stretch) @ turn + 11}
    print(f"{'':16}{'CCA correlations on new rows':>34}{'Procrustes R² on new rows':>28}")
    for label, copy in copies.items():
        fit_x, fit_y, new_x, new_y = base[:200], copy[:200], base[200:], copy[200:]
        cca = fit_cca(fit_x, fit_y)
        rigid = fit_procrustes(fit_x, fit_y)
        predicted = (new_x - rigid["mean_x"]) @ rigid["rotation"] + rigid["mean_y"]
        r2 = 1 - (new_y - predicted).square().sum() / (new_y - new_y.mean(0)).square().sum()
        print(f"{label:16}{str([round(float(c), 3) for c in heldout_correlations(new_x, new_y, cca)]):>34}{float(r2):>28.3f}")

# %%

def cca_difference_transport(delta_x: t.Tensor, fit: dict, components: int | None = None) -> t.Tensor:
    """Predict a target difference from a source difference through a truncated canonical regression map.

    This is a specified linear transport rule, not a causal conclusion from CCA.
    """
    count = len(fit["correlations"]) if components is None else components
    if not 0 <= count <= len(fit["correlations"]):
        raise ValueError("Transport rank must fit the learned coordinates.")
    return ((delta_x @ fit["x_map"][:, :count]) * fit["correlations"][:count]) @ fit["y_loading"][:count]


def fit_ridge_transport(x: t.Tensor, y: t.Tensor, ridge: float = 1e-3) -> dict:
    """Linear prediction of y from x with an unpenalized intercept, learned from the training rows."""
    if len(x) != len(y) or ridge < 0:
        raise ValueError("Use paired training rows and a nonnegative ridge.")
    mx = x.mean(0)
    my = y.mean(0)
    xc = x - mx
    yc = y - my
    if ridge == 0:
        weights = t.linalg.lstsq(xc, yc, driver="gelsd" if x.device.type == "cpu" else "gels").solution
    else:
        # Dual form avoids a feature-by-feature matrix when examples are scarce.
        weights = xc.T @ t.linalg.solve(xc @ xc.T + ridge * t.eye(len(x), device=x.device, dtype=x.dtype), yc)
    return {"mean_x": mx, "mean_y": my, "weights": weights}
if MAIN:
    tests.test_canonical_transport_equals_exact_linear_map_and_zero_rank_noop(fit_cca, cca_difference_transport)
    tests.test_ridge_transport_matches_primal_oracle_and_unpenalized_intercept(fit_ridge_transport)

# %%

def distribution_kl(target_logits: t.Tensor, actual_logits: t.Tensor) -> t.Tensor:
    """Per-example KL(target || actual) over the whole vocabulary."""
    if target_logits.shape != actual_logits.shape or target_logits.ndim != 2:
        raise ValueError("Use aligned [examples, vocabulary] logits.")
    logp = target_logits.log_softmax(-1)
    logq = actual_logits.log_softmax(-1)
    return (logp.exp() * (logp - logq)).sum(-1)
if MAIN:
    tests.test_distribution_kl_uses_full_vocabulary_and_correct_orientation(distribution_kl)

# %%

if MAIN:
    causal_scale = 0.01
    retained_variance = 0.99
    gen = t.Generator().manual_seed(831)
    latent = t.randn(200, 3, generator=gen, dtype=t.float64)
    scales = t.tensor([10.0, 2.0, causal_scale], dtype=t.float64)
    source = latent * scales
    rotation = t.linalg.qr(t.randn(3, 3, generator=gen, dtype=t.float64)).Q
    target = source @ rotation
    full_fit = fit_cca(source, target)
    truncated_fit = fit_cca(source, target, variance_fraction=retained_variance)
    receiver = t.tensor([[0.2, -0.3, -1.0]], dtype=t.float64) * scales
    donor = receiver.clone()
    donor[:, 2] = causal_scale
    original_target = receiver @ rotation
    true_donor_target = donor @ rotation
    changes = {
        "Unchanged": t.zeros_like(original_target),
        "Full CCA": cca_difference_transport(donor - receiver, full_fit),
        "Variance cutoff": cca_difference_transport(donor - receiver, truncated_fit),
        "Zero rank": cca_difference_transport(donor - receiver, full_fit, 0),
        "Actual donor": true_donor_target - original_target,
    }

    def target_output(state):
        return ((state @ rotation.T)[:, 2] / causal_scale).sigmoid()

    values = [float(target_output(original_target + change)[0]) for change in changes.values()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].bar(range(1, 4), full_fit["left"]["variance_fractions"], color=["#37688c", "#37688c", "#b64e32"])
    axes[0].set(
        xlabel="Principal component",
        ylabel="Fraction of input variance",
        yscale="log",
        xticks=[1, 2, 3],
        title="The output uses the smallest-variance direction",
    )
    axes[1].bar(range(len(values)), values, color=["#999", "#37688c", "#b64e32", "#999", "#438579"])
    axes[1].set_xticks(range(len(values)), changes.keys(), rotation=25, ha="right")
    axes[1].set(
        ylabel="Target output probability",
        ylim=(0, 1),
        title="A high retained-variance fraction can discard the causal change",
    )
    plt.show()
    print("Output probability by condition:", {name: round(value, 3) for name, value in zip(changes, values)})

# %%

if MAIN:
    tokenizer, model = utils.load_gpt2()
    for split in ["train", "development", "final"]:
        examples = utils.paired_rows(split)
        print(f"{split}: {len(examples)} prompts; first example: {examples[0]['prompt']}")

# %%

def transport_hook(mapping: t.Tensor, delta: t.Tensor):
    """A forward pre-hook adding `delta @ mapping` to a block's input at the last position of each row."""
    edit = delta @ mapping

    def hook(module, args):
        changed = args[0].clone()
        changed[:, -1] += edit.to(changed)
        return (changed, *args[1:])

    return hook
if MAIN:
    tests.test_transport_hook_adds_the_mapped_difference_at_the_last_position(transport_hook)

# %%

def name_change_rate(logits: t.Tensor, name_ids: t.Tensor) -> float:
    """Share of rows whose whole-vocabulary winner is the row's own requested name token."""
    if logits.ndim != 2 or name_ids.shape != (len(logits),):
        raise ValueError("Use [rows, vocabulary] logits and exactly one name id per row.")
    return float(logits.argmax(-1).eq(name_ids.to(logits.device)).float().mean())
if MAIN:
    tests.test_name_change_rate_uses_the_whole_vocabulary(name_change_rate)

# %%

if MAIN:
    learner = SimpleNamespace(
        svd_whitener=svd_whitener, fit_cca=fit_cca, paired_column_correlations=paired_column_correlations,
        heldout_correlations=heldout_correlations, fit_procrustes=fit_procrustes,
        cca_difference_transport=cca_difference_transport, fit_ridge_transport=fit_ridge_transport,
        distribution_kl=distribution_kl, transport_hook=transport_hook, name_change_rate=name_change_rate,
    )
    study = utils.run_study(model, tokenizer, learner)
    print("Ranks chosen on the development prompts (CCA):", {key: pair.selected["cca"] for key, pair in study.pairs.items()})

# %%

if MAIN:
    for key, pair in study.pairs.items():
        for method in ("cca_rank16", "svcca_rank16", "shuffled_cca_rank4"):
            train, final = pair.correlations[method]
            print(f"{key:8}{method:20} pairs {len(train):2}  training {train[0]:.2f}..{train[-1]:.2f}  final first {final[0]:+.2f} last {final[-1]:+.2f} min {final.min():+.2f}  negative: {int((final < 0).sum())}")
    utils.plot_correlations(study)

# %%

if MAIN:
    utils.plot_signature(study)

# %%

if MAIN:
    gallery_indices = (0, 1, 2, 3, 22, 23, 24, 25)
    final_rows = study.rows["final"]
    for i in gallery_indices:
        print(f"{i:02d} recipient: {final_rows[i]['prompt']}")
        print(f"   donor:     {final_rows[study.donors['final'][i]]['prompt']}")
    pair = study.pairs["6_to_10"]
    for condition in ("baseline", "cca_rank16", "ridge_0.1", "native_donor"):
        print(f"{condition:12} winners:", [tokenizer.decode(int(pair.conditions[condition].top[i])) for i in gallery_indices])
    utils.plot_gallery(study, tokenizer, "6_to_10", gallery_indices)

# %%

if MAIN:
    for group_name, group in (("training names", study.seen), ("new names", ~study.seen)):
        pair = study.pairs["6_to_10"]
        print(f"{group_name:15}({int(group.sum())} prompts) mean KL:", {c: round(float(pair.conditions[c].kl[group].mean()), 3) for c in ("baseline", "cca_rank16", "ridge_0.1", "shuffled_cca_rank4", "native_donor")},
              "other name wins:", {c: round(float(pair.conditions[c].name_rate_seen if group_name == "training names" else pair.conditions[c].name_rate_unseen), 3) for c in ("baseline", "cca_rank16", "ridge_0.1", "native_donor")})
    utils.plot_by_name_exposure(study, "6_to_10")

# %%

if MAIN:
    play_row = 0
    play_pair = "6_to_10"
    play_rank = 8
    played = utils.play_row(model, tokenizer, study, learner, play_row, play_pair, play_rank)
    print("Recipient:", played["rows"][0]["prompt"])
    print("Donor:    ", played["rows"][1]["prompt"])
    for label, logits in played["logits"].items():
        names = [tokenizer.encode(" " + n, add_special_tokens=False)[0] for n in (played["rows"][0]["recipient"], played["rows"][0]["subject"])]
        probs = logits[0].softmax(-1)
        print(f"{label:17} winner: {tokenizer.decode(int(logits[0].argmax()))!r:9} P({played['rows'][0]['recipient']}) {float(probs[names[0]]):.3f}  P({played['rows'][0]['subject']}) {float(probs[names[1]]):.3f}")
    utils.plot_play(tokenizer, played, f"Fresh intervention: {play_pair.replace('_to_', ' → ')}, canonical rank {play_rank}")

# %%

if MAIN:
    for key, pair in study.pairs.items():
        selected = pair.selected
        native_top = pair.conditions["native_donor"].top
        print(f"{key.replace('_to_', ' -> ')}: {'condition':24}{'KL to donor':>12}{'other name wins':>17}{'winner = donor winner':>23}")
        for condition in ["baseline", "cca_rank4", "cca_rank8", selected["cca"], selected["svcca"], selected["procrustes"], f"ridge_{utils.RIDGE}", selected["shuffled_cca"], "native_donor"]:
            c = pair.conditions[condition]
            print(f"        {condition:24}{float(c.kl.mean()):>12.3f}{c.name_rate * len(c.kl):>14.0f}/96{int(c.top.eq(native_top).sum()):>20}/96")
        random_rates = utils.random_values(study, key, "name_rate")
        print(f"        {'16 same-norm random edits':24}{np.mean(utils.random_values(study, key, 'kl')):>12.3f}{np.mean(random_rates) * 96:>12.1f}/96 on average (largest {max(random_rates) * 96:.0f})")

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "C < B = A", from lowest to highest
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

quiz = Quiz({
    "Q1": Interval("a", points=2),
    "Q2": Interval("c", points=3),
    "Q3": Ranking("C < B < A"),
    "Q4": Interval("b", points=4),
    "Q5": Interval("d", points=4),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    import time
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    started = time.perf_counter()
    # Q1: independent views, 48 training examples, five noise seeds
    q1_by_size, q1_largest = {}, []
    for examples in (24, 48):
        q1_by_size[examples] = []
        for seed in range(5):
            gen = t.Generator().manual_seed(820 + seed)
            x = t.randn(examples, 16, generator=gen, dtype=t.float64)
            y = t.randn(examples, 19, generator=gen, dtype=t.float64)
            correlations = fit_cca(x, y)["correlations"]
            q1_by_size[examples].append(int((correlations > 0.99).sum()))
            if examples == 48:
                q1_largest.append(float(correlations[0]))
    q1_counts = q1_by_size[48]
    q1_value = float(np.median(q1_counts))
    print(f"Q1: correlations above 0.99 over seeds 0-4: with 24 examples {q1_by_size[24]}, with 48 examples {q1_counts}; median {q1_value:.0f}; largest correlation with 48 examples {[round(v, 2) for v in q1_largest]}")
    # Q2: the 4 -> 8 pair, rank-16 CCA
    q2_pair = study.pairs["4_to_8"]
    q2_value = round(q2_pair.conditions["cca_rank16"].name_rate * 96)
    print(f"Q2: 4 -> 8 KL to the actual donor: unchanged {float(q2_pair.conditions['baseline'].kl.mean()):.3f}, rank-16 CCA {float(q2_pair.conditions['cca_rank16'].kl.mean()):.3f}")
    print(
        f"Q2: 4 -> 8, rank-16 CCA says the other name on {q2_value}/96 prompts "
        f"(ridge {round(q2_pair.conditions['ridge_0.1'].name_rate * 96)}, "
        f"actual donor {round(q2_pair.conditions['native_donor'].name_rate * 96)}, "
        f"unchanged {round(q2_pair.conditions['baseline'].name_rate * 96)})"
    )
    # Q3: a cap of 64 so rank 64 exists, at 6 -> 10
    pair = study.pairs["6_to_10"]
    final_batches = utils.encode_rows(tokenizer, study.rows["final"])
    final_acts = study.captured["final"].activations
    x64 = study.captured["train"].activations[:, pair.source_layer].double()
    y64 = study.captured["train"].activations[:, pair.target_layer].double()
    fit64 = fit_cca(x64, y64, max_rank=64)
    delta64 = final_acts[study.donors["final"], pair.source_layer].double() - final_acts[:, pair.source_layer].double()
    eye = t.eye(x64.shape[1], dtype=x64.dtype)
    q3_values = {}
    for label, rank in zip("ABC", (4, 16, 64)):
        logits = utils.transported_logits(model, final_batches, pair.target_layer, cca_difference_transport(eye, fit64, rank), delta64, learner)
        q3_values[label] = float(distribution_kl(pair.native_logits, logits).mean())
    print("Q3: mean KL to the actual donor with a cap of 64, ranks 4, 16, 64:", {k: round(v, 3) for k, v in q3_values.items()}, f"(cap 32, rank 16 in Part 3: {float(pair.conditions['cca_rank16'].kl.mean()):.3f})")
    # Q4: SVCCA at 90% variance
    q4_value = len(fit_cca(x64, y64, variance_fraction=0.90)["correlations"])
    print(f"Q4: SVCCA keeps {q4_value} canonical pairs at 90% variance (at 99%: {len(fit_cca(x64, y64, variance_fraction=0.99)['correlations'])})")
    # Q5: ridge on the 30 new-name prompts
    q5_value = pair.conditions["ridge_0.1"].name_rate_unseen
    print(f"Q5: ridge turns {q5_value * 30:.0f}/30 new-name prompts to the other name (share {q5_value:.3f}); on training names {pair.conditions['ridge_0.1'].name_rate_seen:.3f}")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    utils.plot_quiz_runs({f'{n} examples': float(np.median(c)) for n, c in q1_by_size.items()}, {"4 → 8": q2_value, "6 → 10": round(pair.conditions["cca_rank16"].name_rate * 96)}, q3_values, q4_value, q5_value)
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.5, 3.5, 7.5, 11.5], "Q2": [19.5, 26.5, 33.5, 49.5], "Q4": [1.5, 2.5, 3.5, 5.5], "Q5": [0.5 / 30, 1.5 / 30, 3.5 / 30, 7.5 / 30]}
    measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert Ranking.from_values(q3_values, eps=0.03).key_text == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3_values, eps=0.03).key_text}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%

def match_rows(a: t.Tensor, b: t.Tensor) -> t.Tensor:
    """For each row of a, the index of its partner in b under an optimal one-to-one matching."""
    rows, columns = linear_sum_assignment(t.cdist(a, b).pow(2).cpu().numpy())
    return t.as_tensor(columns[np.argsort(rows)])


def wasserstein_procrustes(x: t.Tensor, y: t.Tensor, start: t.Tensor, steps: int = 30) -> t.Tensor:
    """Alternate a one-to-one matching with a Procrustes fit, starting from the rotation `start`."""
    rotation = start
    for _ in range(steps):
        matched = match_rows(x @ rotation, y)
        new = fit_procrustes(x, y[matched])["rotation"]
        if (new - rotation).abs().max() < 1e-9:
            return new
        rotation = new
    return rotation


def retrieval_accuracy(x: t.Tensor, y: t.Tensor, rotation: t.Tensor, true_match: t.Tensor) -> float:
    """Share of rows whose nearest row of y after the rotation is their true partner."""
    return float((t.cdist(x @ rotation, y).argmin(1) == true_match).float().mean())
if MAIN:
    tests.test_wasserstein_procrustes_recovers_a_hidden_rotation_and_pairing(match_rows, wasserstein_procrustes, retrieval_accuracy)

# %%

if MAIN:
    import re
    from datasets import load_dataset
    
    snippets = []
    for row in load_dataset("NeelNanda/pile-10k", revision=utils.PILE_REVISION, split="train"):
        text = re.sub(r"\s+", " ", row["text"]).strip()
        if len(text) >= 200 and text.isascii():
            snippets.append(text[:160].rsplit(" ", 1)[0])
        if len(snippets) == 400:
            break
    states = {name: utils.sentence_states(model_id, revision, snippets, layer=8) for name, (model_id, revision) in {"GPT-2": (utils.MODEL_ID, utils.REVISION), "Pythia-160m": (utils.PYTHIA_ID, utils.PYTHIA_REVISION)}.items()}
    
    
    def prepared(states_: t.Tensor, k: int = 24) -> t.Tensor:
        """Standardize each dimension, keep the top k principal components, give the rows unit root-mean-square norm."""
        z = states_ - states_.mean(0)
        z = z / z.std(0).clamp_min(1e-6)
        top = t.linalg.svd(z, full_matrices=False)[2][:k].T
        c = z @ top
        return c / c.norm(dim=1).pow(2).mean().sqrt()
    
    
    gpt2_rows, pythia_rows = prepared(states["GPT-2"]), prepared(states["Pythia-160m"])
    identity = t.arange(len(snippets))
    print(f"{len(snippets)} snippets, e.g. {snippets[1][:70]!r}; both views reduced to {gpt2_rows.shape[1]} dimensions")

# %%

if MAIN:
    generator = t.Generator().manual_seed(0)
    runs = []
    for restart in range(100):
        start = t.diag((t.randint(0, 2, (gpt2_rows.shape[1],), generator=generator) * 2 - 1).double())
        rotation = wasserstein_procrustes(gpt2_rows, pythia_rows, start, steps=25)
        cost = float(t.cdist(gpt2_rows @ rotation, pythia_rows[match_rows(gpt2_rows @ rotation, pythia_rows)]).diagonal().pow(2).mean())
        runs.append((cost, retrieval_accuracy(gpt2_rows, pythia_rows, rotation, identity), rotation))
    runs.sort(key=lambda run: run[0])
    best_cost, best_retrieval, best_rotation = runs[0]
    supervised = fit_procrustes(gpt2_rows, pythia_rows)["rotation"]
    null = [retrieval_accuracy(gpt2_rows, pythia_rows, best_rotation, t.randperm(len(snippets), generator=generator)) for _ in range(200)]
    chance = 1 / len(snippets)
    print(f"Lowest-cost restart: matching cost {best_cost:.3f}, retrieval {best_retrieval:.3f}")
    print(f"Retrieval of the 5 lowest-cost restarts: {[round(run[1], 3) for run in runs[:5]]}; of all 100: median {np.median([run[1] for run in runs]):.3f}")
    print(f"Shuffled-pair null (200 permutations): mean {np.mean(null):.4f}, largest {max(null):.4f}; chance is {chance:.4f}")
    print(f"Supervised Procrustes, told the pairs: retrieval {retrieval_accuracy(gpt2_rows, pythia_rows, supervised, identity):.3f}")
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.scatter([run[0] for run in runs], [run[1] for run in runs], s=14, color="#37688c", label="100 random restarts")
    ax.axhline(retrieval_accuracy(gpt2_rows, pythia_rows, supervised, identity), color="#438579", linestyle="--", label="Supervised Procrustes (told the pairs)")
    ax.axhline(max(null), color="#b64e32", linestyle=":", label="Shuffled-pair null (largest of 200)")
    ax.axhline(chance, color="#777", linewidth=0.7, label="Chance")
    ax.set(xlabel="Matching cost of the restart's final rotation", ylabel="Retrieval of the true pairs", title="Aligning GPT-2 to Pythia-160m without the pairing")
    ax.legend(fontsize=8)
    plt.show()

# %%
