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
from tqdm.auto import tqdm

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

if MAIN:
    tokenizer, model = utils.load_gpt2()
    two = utils.prepare(model, tokenizer, utils.make_rows(utils.TRAIN_TEMPLATES[:1], [("Mary", "John")], "first look"))
    for row, logits in zip(two.rows, two.logits):
        best = logits.softmax(-1).topk(3)
        print(f"{row['prompt']} ...", ", ".join(f"{tokenizer.decode(int(i))!r} {float(p):.2f}" for p, i in zip(best.values, best.indices)))
    print("\nThe state of the last word:")
    for layer in (0, 6, 10):
        one, other = two.states[:, layer, -1]
        print(f"   layer {layer:2}: length of the state {float(one.norm()):6.1f}, length of the difference between the two sentences {float((one - other).norm()):5.1f}")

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
        title="CCA on independent noise, 24 training examples",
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
        title="Variance of the source's three directions",
    )
    axes[1].bar(range(len(values)), values, color=["#999", "#37688c", "#b64e32", "#999", "#438579"])
    axes[1].set_xticks(range(len(values)), changes.keys(), rotation=25, ha="right")
    axes[1].set(
        ylabel="Target output probability",
        ylim=(0, 1),
        title="Output after each edit",
    )
    plt.show()
    print("Output probability by condition:", {name: round(value, 3) for name, value in zip(changes, values)})

# %%

if MAIN:
    train = utils.prepare(model, tokenizer, utils.make_rows(utils.TRAIN_TEMPLATES, utils.ring(utils.FAMILIAR_NAMES), "training"))
    familiar = utils.prepare(
        model,
        tokenizer,
        utils.make_rows(utils.CHECK_TEMPLATES, utils.ring(utils.FAMILIAR_NAMES), "familiar pairs")
        + utils.make_rows(utils.CHECK_TEMPLATES, utils.ring(utils.FAMILIAR_NAMES, step=5), "new pairs"),
    )
    unfamiliar = utils.prepare(model, tokenizer, utils.make_rows(utils.CHECK_TEMPLATES, utils.ring(utils.NEW_NAMES), "new names"))
    for prompts in (train, familiar, unfamiliar):
        for group in dict.fromkeys(prompts.group):
            first = int(np.argmax(prompts.group == group))
            print(f"{group} ({int((prompts.group == group).sum())}): {prompts.rows[first]['prompt']} ...")
            print(f"{'its donor':>{len(group) + 5}}: {prompts.rows[prompts.donors[first]]['prompt']} ...")
    print("states:", tuple(familiar.states.shape), "= [sentence, layer, position, width]")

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


def name_score(logits: t.Tensor, other_ids: t.Tensor, original_ids: t.Tensor) -> t.Tensor:
    """For each row, the logit of the other name minus the logit of the original name."""
    rows = t.arange(len(logits))
    return logits[rows, other_ids] - logits[rows, original_ids]
if MAIN:
    tests.test_name_change_rate_uses_the_whole_vocabulary(name_change_rate)
    tests.test_name_score_is_other_minus_original(name_score)

# %%

if MAIN:
    learner = SimpleNamespace(
        svd_whitener=svd_whitener, fit_cca=fit_cca, fit_procrustes=fit_procrustes, cca_difference_transport=cca_difference_transport,
        fit_ridge_transport=fit_ridge_transport, transport_hook=transport_hook, distribution_kl=distribution_kl,
        name_change_rate=name_change_rate, name_score=name_score,
    )
    SOURCE, TARGET = 6, 10
    last_train, last = train.states[:, :, -1].double(), familiar.states[:, :, -1].double()  # [sentence, layer, width]
    maps = utils.fit_maps(learner, last_train[:, SOURCE], last_train[:, TARGET])
    difference = last[familiar.donors, SOURCE] - last[:, SOURCE]
    donor_logits = utils.run_with_hook(model, familiar.batches, TARGET, lambda start, stop: utils.replace_hook(last[familiar.donors, TARGET][start:stop]))
    runs = {"unchanged": familiar.logits}
    sizes = {"unchanged": 0.0}
    for name, mapping in maps.items():
        runs[name] = utils.run_with_hook(model, familiar.batches, TARGET, lambda start, stop: transport_hook(mapping, difference[start:stop]))
        sizes[name] = float((difference @ mapping).norm(dim=-1).mean())
    random_runs = []
    for seed in range(4):
        noise = utils.same_size_noise(difference @ maps["ridge"], seed)
        random_runs.append(utils.run_with_hook(model, familiar.batches, TARGET, lambda start, stop: transport_hook(t.eye(768, dtype=t.float64), noise[start:stop])))
    runs["random, ridge's size"], sizes["random, ridge's size"] = random_runs[0], sizes["ridge"]
    runs["donor at layer 10"], sizes["donor at layer 10"] = donor_logits, float((last[familiar.donors, TARGET] - last[:, TARGET]).norm(dim=-1).mean())
    
    print(familiar.rows[0]["prompt"], "...")
    for name, logits in runs.items():
        probs = logits[0].softmax(-1)
        print(f"   {name:22} P(Mary) {float(probs[familiar.original_ids[0]]):.2f}   P(John) {float(probs[familiar.other_ids[0]]):.2f}   GPT-2 says{tokenizer.decode(int(logits[0].argmax()))}")
    spread = last_train[:, SOURCE] - last_train[:, SOURCE].mean(0)
    swap = (last_train[train.donors, SOURCE] - last_train[:, SOURCE]) / 2
    print(f"\nAll 144 sentences. The difference at layer 6 has length {float(difference.norm(dim=-1).mean()):.1f}. A training state is {float(spread.norm(dim=-1).mean()):.1f} away from the mean state.")
    print(f"Swapping the two names makes up {float(swap.square().sum() / spread.square().sum()):.1%} of the variance at layer 6.")
    print(f"{'':25}{'length of edit':>15}{'other name wins':>17}{'gained, lost':>14}{'name score':>12}{'KL from donor at 10':>21}")
    other_before = familiar.logits.argmax(-1) == familiar.other_ids
    for name, logits in runs.items():
        other_now = logits.argmax(-1) == familiar.other_ids
        moved = f"+{int((other_now & ~other_before).sum())}, -{int((other_before & ~other_now).sum())}"
        print(f"   {name:22}{sizes[name]:>15.1f}{round(144 * name_change_rate(logits, familiar.other_ids)):>17}{moved:>14}{float(name_score(logits, familiar.other_ids, familiar.original_ids).mean()):>12.2f}{float(distribution_kl(donor_logits, logits).mean()):>21.2f}")
    print("   the other random draws:", [round(144 * name_change_rate(logits, familiar.other_ids)) for logits in random_runs[1:]], "wins")
    utils.plot_maps(runs, sizes, familiar, learner)

# %%

def compare_carriers(run, states: t.Tensor, donors: t.Tensor, mapping: t.Tensor, source_layer: int, target_layer: int, generator: t.Generator) -> dict[str, t.Tensor]:
    """Answer logits when the source-layer difference is carried by the model's own layers, by the map, and for a same-length random edit."""
    difference = states[donors, source_layer] - states[:, source_layer]
    edit = difference @ mapping
    noise = t.randn(edit.shape, generator=generator, dtype=edit.dtype)
    noise = noise / noise.norm(dim=-1, keepdim=True) * edit.norm(dim=-1, keepdim=True)
    as_it_is = t.eye(states.shape[-1], dtype=states.dtype)
    return {
        "own layers": run(source_layer, lambda start, stop: transport_hook(as_it_is, difference[start:stop])),
        "map": run(target_layer, lambda start, stop: transport_hook(mapping, difference[start:stop])),
        "random": run(target_layer, lambda start, stop: transport_hook(as_it_is, noise[start:stop])),
    }
if MAIN:
    tests.test_compare_carriers_uses_the_right_layer_direction_and_length(compare_carriers)

# %%

if MAIN:
    def run_familiar(layer, make_hook):
        return utils.run_with_hook(model, familiar.batches, layer, make_hook)
    
    
    unchanged_score = name_score(familiar.logits, familiar.other_ids, familiar.original_ids)
    sweep = []
    for source in tqdm(range(TARGET), desc="source layer"):
        x, y = last_train[:, source], last_train[:, TARGET]
        ridge_map = fit_ridge_transport(x, y, utils.RIDGE)["weights"]
        logits = compare_carriers(run_familiar, last, familiar.donors, ridge_map, source, TARGET, t.Generator().manual_seed(source))
        logits = {"own": logits["own layers"], "ridge": logits["map"], "random": logits["random"]}
        if source > 0:  # at layer 0 the last word's state is the same in every sentence of one length, so CCA has almost nothing to fit
            cca_map = utils.fit_cca_map(learner, x, y)
            logits["cca"] = run_familiar(TARGET, lambda start, stop: transport_hook(cca_map, (last[familiar.donors, source] - last[:, source])[start:stop]))
        for carrier, values in logits.items():
            sweep.append({"source": source, "carrier": carrier, "wins": round(144 * name_change_rate(values, familiar.other_ids)), "change": name_score(values, familiar.other_ids, familiar.original_ids) - unchanged_score})
    sweep.append({"source": TARGET, "carrier": "own", "wins": round(144 * name_change_rate(donor_logits, familiar.other_ids)), "change": name_score(donor_logits, familiar.other_ids, familiar.original_ids) - unchanged_score})
    utils.print_sweep(sweep, familiar)
    utils.plot_two_carriers(sweep, familiar, learner)

# %%

if MAIN:
    donor_states = familiar.states[familiar.donors, SOURCE]
    
    
    def earlier_positions_hook(start, stop):
        def hook(module, args):
            changed = args[0].clone()
            changed[:, :-1] = donor_states[start:stop, :-1].to(changed)
            return (changed, *args[1:])
    
        return hook
    
    
    earlier_logits = run_familiar(SOURCE, earlier_positions_hook)
    print(f"GPT-2 gives the original name, nothing changed:            {round(144 * name_change_rate(familiar.logits, familiar.original_ids))}/144")
    print(f"GPT-2 gives the other name, earlier positions from donor:  {round(144 * name_change_rate(earlier_logits, familiar.other_ids))}/144")
    
    # What arrives at layer 10? Compare each carrier's change of the last position's state there with the donor's.
    as_it_is = t.eye(768, dtype=t.float64)
    donor_change = last[familiar.donors, TARGET] - last[:, TARGET]
    arrived = {
        "GPT-2's own layers": utils.state_after_hook(model, familiar.batches, SOURCE, lambda start, stop: transport_hook(as_it_is, difference[start:stop]), TARGET) - last[:, TARGET],
        "ridge map": difference @ maps["ridge"],
        "donor at layer 10": donor_change,
    }
    print("\nChange of the last position's state at layer 10:")
    for name, change in arrived.items():
        share = (change * donor_change).sum(-1) / donor_change.square().sum(-1)
        print(f"   {name:20} length {float(change.norm(dim=-1).mean()):5.1f}, share of the donor's change {float(share.mean()):.2f}")

# %%

if MAIN:
    ridge_map = maps["ridge"]
    edit = difference @ ridge_map
    length = edit.norm(dim=-1, keepdim=True)
    # 1. the layer-6 difference, as long as the map's edit, carried by GPT-2's own layers
    loud = difference / difference.norm(dim=-1, keepdim=True) * length
    # 3. another pair's difference through the same map: same sentence frame, same order, two pairs further on, same length
    other_pair = utils.another_pair(familiar.rows)
    borrowed = edit[other_pair] / edit[other_pair].norm(dim=-1, keepdim=True) * length
    rivals = {
        "unchanged": familiar.logits,
        "own layers": run_familiar(SOURCE, lambda start, stop: transport_hook(as_it_is, difference[start:stop])),
        "own layers, turned up": run_familiar(SOURCE, lambda start, stop: transport_hook(as_it_is, loud[start:stop])),
        "random at layer 6": run_familiar(SOURCE, lambda start, stop: transport_hook(as_it_is, utils.same_size_noise(edit, 0)[start:stop])),
        "random at layer 10": random_runs[0],
        "another pair's edit": run_familiar(TARGET, lambda start, stop: transport_hook(as_it_is, borrowed[start:stop])),
        "map": runs["ridge"],
        "donor at layer 10": donor_logits,
    }
    # 4. the same map, one group at a time, and on names that no training sentence held
    last_new = unfamiliar.states[:, :, -1].double()
    difference_new = last_new[unfamiliar.donors, SOURCE] - last_new[:, SOURCE]
    rivals_new = {
        "unchanged": unfamiliar.logits,
        "own layers": utils.run_with_hook(model, unfamiliar.batches, SOURCE, lambda start, stop: transport_hook(as_it_is, difference_new[start:stop])),
        "map": utils.run_with_hook(model, unfamiliar.batches, TARGET, lambda start, stop: transport_hook(ridge_map, difference_new[start:stop])),
        "donor at layer 10": utils.run_with_hook(model, unfamiliar.batches, TARGET, lambda start, stop: utils.replace_hook(last_new[unfamiliar.donors, TARGET][start:stop])),
    }
    print(f"The layer-6 difference was turned up {float((length.squeeze() / difference.norm(dim=-1)).mean()):.0f} times.")
    utils.print_groups(rivals, familiar, learner)
    utils.print_groups(rivals_new, unfamiliar, learner)
    utils.plot_rivals(rivals, familiar, rivals_new, unfamiliar, learner)

# %%

def name_table(rows: list[dict], names: list[str]) -> t.Tensor:
    """`[sentence, 2 * names]` zeros and ones (float64): which name is the original one, then which one is the other."""
    original = t.tensor([[row["original"] == name for name in names] for row in rows])
    other = t.tensor([[row["other"] == name for name in names] for row in rows])
    return t.cat([original, other], dim=1).double()
if MAIN:
    tests.test_name_table_marks_both_names_and_ignores_strangers(name_table)

# %%

if MAIN:
    names = list(utils.FAMILIAR_NAMES)
    table_map = fit_ridge_transport(name_table(train.rows, names), last_train[:, TARGET], utils.RIDGE)["weights"]
    table = name_table(familiar.rows, names)
    table_difference = table[familiar.donors] - table
    print("sentence 0:", familiar.rows[0]["prompt"], "...\n   its row of the table:", table[0].int().tolist())
    table_logits = run_familiar(TARGET, lambda start, stop: transport_hook(table_map, table_difference[start:stop]))
    utils.print_groups({"unchanged": familiar.logits, "own layers": rivals["own layers"], "map from layer 6": runs["ridge"], "map from the name table": table_logits, "donor at layer 10": donor_logits}, familiar, learner)

# %%

if MAIN:
    draws = []
    for draw in tqdm(range(5), desc="name set"):
        twelve = [str(name) for name in np.random.default_rng(draw).choice(utils.MORE_NAMES, 12, replace=False)]
        fit_on = utils.prepare(model, tokenizer, utils.make_rows(utils.TRAIN_TEMPLATES, utils.ring(twelve), "training"))
        check = utils.prepare(model, tokenizer, utils.make_rows(utils.CHECK_TEMPLATES, utils.ring(twelve, step=5), "new pairs"))
        x, y, states = fit_on.states[:, SOURCE, -1].double(), fit_on.states[:, TARGET, -1].double(), check.states[:, :, -1].double()
    
        def run_check(layer, make_hook):
            return utils.run_with_hook(model, check.batches, layer, make_hook)
    
        logits = compare_carriers(run_check, states, check.donors, fit_ridge_transport(x, y, utils.RIDGE)["weights"], SOURCE, TARGET, t.Generator().manual_seed(draw))
        from_table = fit_ridge_transport(name_table(fit_on.rows, twelve), y, utils.RIDGE)["weights"]
        table = name_table(check.rows, twelve)
        logits["name table"] = run_check(TARGET, lambda start, stop: transport_hook(from_table, (table[check.donors] - table)[start:stop]))
        logits["donor at layer 10"] = run_check(TARGET, lambda start, stop: utils.replace_hook(states[check.donors, TARGET][start:stop]))
        before = name_score(check.logits, check.other_ids, check.original_ids)
        draws.append(
            {"names": twelve, "unchanged": (round(72 * name_change_rate(check.logits, check.other_ids)), 0.0)}
            | {k: (round(72 * name_change_rate(v, check.other_ids)), float((name_score(v, check.other_ids, check.original_ids) - before).mean())) for k, v in logits.items()}
        )
    columns = ["unchanged", "own layers", "random", "map", "name table", "donor at layer 10"]
    print("Other name wins (of 72), and the change of the name score:")
    print(f"{'':22}" + "".join(f"{c:>19}" for c in columns))
    for row in draws:
        print(f"{', '.join(row['names'][:3]) + ' ...':22}" + "".join(f"{f'{row[c][0]} ({row[c][1]:+.2f})':>19}" for c in columns))

# %%

if MAIN:
    play_names = ("Mary", "James")  # each must be a single token, such as Paul, Kate, Adam or Rose
    play_source = 6
    play_volume = 1.0
    
    played = utils.prepare(model, tokenizer, utils.make_rows(utils.CHECK_TEMPLATES[:1], [play_names], "play"))
    play_last = played.states[:, :, -1].double()
    play_difference = play_last[played.donors, play_source] - play_last[:, play_source]
    play_map = fit_ridge_transport(last_train[:, play_source], last_train[:, TARGET], utils.RIDGE)["weights"]
    play_runs = {
        "unchanged": played.logits,
        "own layers": utils.run_with_hook(model, played.batches, play_source, lambda start, stop: transport_hook(as_it_is, play_volume * play_difference[start:stop])),
        "map": utils.run_with_hook(model, played.batches, TARGET, lambda start, stop: transport_hook(play_map, play_difference[start:stop])),
        "donor at layer 10": utils.run_with_hook(model, played.batches, TARGET, lambda start, stop: utils.replace_hook(play_last[played.donors, TARGET][start:stop])),
    }
    print(played.rows[0]["prompt"], "...")
    utils.plot_play(tokenizer, play_runs, played, f"Source layer {play_source}, volume {play_volume:g}")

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
    "Q2": Interval("b", points=3),
    "Q3": Ranking("C < B < A"),
    "Q4": Interval("d", points=4),
    "Q5": Interval("c", points=4),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def change_of(logits, prompts):
        """The change of the name score against the unedited run, one number per sentence."""
        return name_score(logits, prompts.other_ids, prompts.original_ids) - name_score(prompts.logits, prompts.other_ids, prompts.original_ids)
    
    
    def show(label, change, prompts):
        low, high = utils.pair_interval(change, prompts.rows)
        print(f"{label:58} change {float(change.mean()):+.2f}, 95% interval over name pairs ({low:+.2f}, {high:+.2f})")
        return float(change.mean())
    
    
    # Q1: independent views, five noise seeds
    q1 = {}
    for examples in (24, 48):
        q1[examples], largest = [], []
        for seed in range(5):
            gen = t.Generator().manual_seed(820 + seed)
            correlations = fit_cca(t.randn(examples, 16, generator=gen, dtype=t.float64), t.randn(examples, 19, generator=gen, dtype=t.float64))["correlations"]
            q1[examples].append(int((correlations > 0.99).sum()))
            largest.append(round(float(correlations[0]), 2))
        print(f"Q1: {examples} examples, correlations above 0.99 for five seeds {q1[examples]}, largest correlation {largest}")
    # Q2: a ridge map from layer 6 to layer 8
    q2 = {}
    for target in (8, TARGET):
        to_target = fit_ridge_transport(last_train[:, SOURCE], last_train[:, target], utils.RIDGE)["weights"]
        q2[f"6 → {target}"] = show(f"Q2: ridge map 6 -> {target}", change_of(run_familiar(target, lambda start, stop: transport_hook(to_target, difference[start:stop])), familiar), familiar)
        show(f"    the donor at layer {target}", change_of(run_familiar(target, lambda start, stop: utils.replace_hook(last[familiar.donors, target][start:stop])), familiar), familiar)
    # Q3: three penalties
    q3 = {}
    for label, penalty in zip("ABC", (utils.RIDGE, 10, 1000)):
        weak = fit_ridge_transport(last_train[:, SOURCE], last_train[:, TARGET], penalty)["weights"]
        q3[label] = show(f"Q3: {label}, penalty {penalty:g}, length of the edit {float((difference @ weak).norm(dim=-1).mean()):.1f}", change_of(run_familiar(TARGET, lambda start, stop: transport_hook(weak, difference[start:stop])), familiar), familiar)
    print(f"Q3: squared distances of the 72 training states from their mean add up to {float((last_train[:, SOURCE] - last_train[:, SOURCE].mean(0)).square().sum()):.0f}")
    # Q4: the name table on names it doesn't hold
    stranger_table = name_table(unfamiliar.rows, names)
    stranger_logits = utils.run_with_hook(model, unfamiliar.batches, TARGET, lambda start, stop: transport_hook(table_map, (stranger_table[unfamiliar.donors] - stranger_table)[start:stop]))
    q4 = round(48 * name_change_rate(stranger_logits, unfamiliar.other_ids))
    print(f"Q4: other name wins on {q4}/48; the table has {int(stranger_table.sum())} ones in it; largest change of any logit {float((stranger_logits - unfamiliar.logits).abs().max()):.3f}")
    # Q5: the original name comes second
    second_templates = [template.replace("{a} and {b}", "{b} and {a}") for template in utils.CHECK_TEMPLATES]
    second = utils.prepare(model, tokenizer, utils.make_rows(second_templates, utils.ring(utils.FAMILIAR_NAMES, step=5), "second place"))
    last_second = second.states[:, :, -1].double()
    difference_second = last_second[second.donors, SOURCE] - last_second[:, SOURCE]
    
    
    def run_second(layer, make_hook):
        return utils.run_with_hook(model, second.batches, layer, make_hook)
    
    
    print("Q5:", second.rows[0]["prompt"], "...", f"name score without an edit {float(name_score(second.logits, second.other_ids, second.original_ids).mean()):+.2f} (first place: {float(unchanged_score[t.tensor(familiar.group == 'new pairs')].mean()):+.2f})")
    second_runs = {
        "Ridge map from layer 6": run_second(TARGET, lambda start, stop: transport_hook(ridge_map, difference_second[start:stop])),
        "Name table": run_second(TARGET, lambda start, stop: transport_hook(table_map, (name_table(second.rows, names)[second.donors] - name_table(second.rows, names))[start:stop])),
        "Donor at layer 10": run_second(TARGET, lambda start, stop: utils.replace_hook(last_second[second.donors, TARGET][start:stop])),
    }
    q5 = {label: show(f"Q5: {label}, other name wins {72 * name_change_rate(logits, second.other_ids):.0f}/72", change_of(logits, second), second) for label, logits in second_runs.items()}
    utils.plot_quiz_runs({f"{n} examples": float(np.median(c)) for n, c in q1.items()}, q2, q3, {"no edit": round(48 * name_change_rate(unfamiliar.logits, unfamiliar.other_ids)), "name table": q4}, q5)
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.5, 3.5, 7.5, 11.5], "Q2": [0.1, 0.9, 1.5, 2.1], "Q4": [3.5, 7.5, 10.5, 13.5], "Q5": [-0.5, 0.5, 2.0, 3.5]}
    measured = {"Q1": float(np.median(q1[48])), "Q2": q2["6 → 8"], "Q4": q4, "Q5": q5["Ridge map from layer 6"]}
    for name, value in measured.items():
        letter = "abcde"[bisect_right(EDGES[name], value)]
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert Ranking.from_values(q3, eps=0.2).key_text == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3, eps=0.2).key_text}"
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
