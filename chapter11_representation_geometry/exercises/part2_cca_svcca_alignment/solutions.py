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
    two = utils.prepare(
        model, tokenizer, utils.make_rows(utils.TRAIN_TEMPLATES[:1], [("Mary", "John")], "first look")
    )
    for row, logits in zip(two.rows, two.logits):
        best = logits.softmax(-1).topk(3)
        print(
            f"{row['prompt']} ...",
            ", ".join(
                f"{tokenizer.decode(int(i))!r} {float(p):.2f}"
                for p, i in zip(best.values, best.indices)
            ),
        )
    print("\nThe state of the last word:")
    for layer in (0, 6, 10):
        one, other = two.states[:, layer, -1]
        print(f"   layer {layer:2}: length of the state {one.norm():6.1f}, length of the difference {(one - other).norm():5.1f}")

# %%

def svd_whitener(x: t.Tensor, variance_fraction: float = 1.0, max_rank: int | None = None) -> dict:
    """Training-only centred coordinates with identity covariance on the retained rank.
    Return a dict with the keys mean, basis, whitening, variance_fractions, retained_rank and numerical_rank.
    """
    if x.ndim != 2 or len(x) < 3 or not x.is_floating_point() or not t.isfinite(x).all():
        raise ValueError(
            "Use a finite floating [examples, features] matrix with at least three rows."
        )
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
        int(
            t.searchsorted(
                fractions.cumsum(0), t.tensor(variance_fraction, device=x.device, dtype=x.dtype)
            ).item()
        )
        + 1,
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
    """Whiten each training view, then align by SVD of the cross-covariance.
    Return a dict with the keys left and right (the two svd_whitener results), x_map, y_map, correlations and y_loading.
    """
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
    return paired_column_correlations(
        (x - fit["left"]["mean"]) @ fit["x_map"], (y - fit["right"]["mean"]) @ fit["y_map"]
    )


if MAIN:
    tests.test_canonical_correlations_match_known_oracle_under_affine_maps(
        fit_cca, heldout_correlations
    )
    tests.test_heldout_direction_is_fixed_and_negative_correlation_is_visible(
        fit_cca, heldout_correlations, paired_column_correlations
    )
    tests.test_independent_high_width_views_overfit_training_and_fail_heldout(
        fit_cca, heldout_correlations
    )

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
        ax.plot(
            range(1, 4), fit["correlations"], "o--", color=color, alpha=0.6, label=label + ": train"
        )
        ax.plot(
            range(1, 4),
            heldout_correlations(new_x, new_view, fit),
            "s-",
            color=color,
            label=label + ": new rows",
        )
        print(
            f"{label:24} train {[round(float(c), 2) for c in fit['correlations']]}  new rows {[round(float(c), 2) for c in heldout_correlations(new_x, new_view, fit)]}"
        )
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
        print(
            f"width {width:2}: mean of first three correlations, training {np.mean([r['train'] for r in group]):.3f}, new rows {np.mean([r['new'] for r in group]):+.3f}"
        )
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for seed in range(5):
        rows = [row for row in noise_results if row["seed"] == seed]
        ax.plot(
            widths,
            [row["train"] for row in rows],
            color="#37688c",
            alpha=0.45,
            label="Training: independent views" if seed == 0 else None,
        )
        ax.plot(
            widths,
            [row["new"] for row in rows],
            color="#b64e32",
            alpha=0.45,
            label="New rows: same fixed maps" if seed == 0 else None,
        )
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
    """Translation and an orthogonal map minimizing the paired squared error on the training rows.
    Return a dict with the keys mean_x, mean_y and rotation.
    """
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
        print(
            f"{label:16}{str([round(float(c), 3) for c in heldout_correlations(new_x, new_y, cca)]):>34}{float(r2):>28.3f}"
        )

# %%

def cca_difference_transport(
    delta_x: t.Tensor, fit: dict, components: int | None = None
) -> t.Tensor:
    """Predict a target difference from a source difference through a truncated canonical regression map.

    This is a specified linear transport rule, not a causal conclusion from CCA.
    """
    count = len(fit["correlations"]) if components is None else components
    if not 0 <= count <= len(fit["correlations"]):
        raise ValueError("Transport rank must fit the learned coordinates.")
    return ((delta_x @ fit["x_map"][:, :count]) * fit["correlations"][:count]) @ fit["y_loading"][
        :count
    ]


def fit_ridge_transport(x: t.Tensor, y: t.Tensor, ridge: float = 1e-3) -> dict:
    """Linear prediction of y from x with an unpenalized intercept, learned from the training rows.
    Return a dict with the keys mean_x, mean_y and weights.
    """
    if len(x) != len(y) or ridge < 0:
        raise ValueError("Use paired training rows and a nonnegative ridge.")
    mx = x.mean(0)
    my = y.mean(0)
    xc = x - mx
    yc = y - my
    if ridge == 0:
        weights = t.linalg.lstsq(
            xc, yc, driver="gelsd" if x.device.type == "cpu" else "gels"
        ).solution
    else:
        # Dual form avoids a feature-by-feature matrix when examples are scarce.
        weights = xc.T @ t.linalg.solve(
            xc @ xc.T + ridge * t.eye(len(x), device=x.device, dtype=x.dtype), yc
        )
    return {"mean_x": mx, "mean_y": my, "weights": weights}


if MAIN:
    tests.test_canonical_transport_equals_exact_linear_map_and_zero_rank_noop(
        fit_cca, cca_difference_transport
    )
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
    axes[0].bar(
        range(1, 4), full_fit["left"]["variance_fractions"], color=["#37688c", "#37688c", "#b64e32"]
    )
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
    print(
        "Output probability by condition:",
        {name: round(value, 3) for name, value in zip(changes, values)},
    )

# %%

if MAIN:
    train = utils.prepare(
        model,
        tokenizer,
        utils.make_rows(utils.TRAIN_TEMPLATES, utils.ring(utils.FAMILIAR_NAMES), "training"),
    )
    familiar = utils.prepare(
        model,
        tokenizer,
        utils.make_rows(utils.CHECK_TEMPLATES, utils.ring(utils.FAMILIAR_NAMES), "familiar pairs")
        + utils.make_rows(utils.CHECK_TEMPLATES, utils.ring(utils.FAMILIAR_NAMES, step=5), "new pairs"),
    )
    unfamiliar = utils.prepare(
        model,
        tokenizer,
        utils.make_rows(utils.CHECK_TEMPLATES, utils.ring(utils.NEW_NAMES), "new names"),
    )
    for prompts in (train, familiar, unfamiliar):
        for group in dict.fromkeys(prompts.group):
            rows = np.flatnonzero(prompts.group == group)
            right = int((prompts.logits.argmax(-1) == prompts.original_ids)[rows].sum())
            print(f"{group}: {len(rows)} sentences, and GPT-2 says the right name on {right} of them")
            print(f"    {prompts.rows[rows[0]]['prompt']} ...")
            print(f"    its donor: {prompts.rows[prompts.donors[rows[0]]]['prompt']} ...")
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
        svd_whitener=svd_whitener,
        fit_cca=fit_cca,
        fit_procrustes=fit_procrustes,
        cca_difference_transport=cca_difference_transport,
        fit_ridge_transport=fit_ridge_transport,
        transport_hook=transport_hook,
        distribution_kl=distribution_kl,
        name_change_rate=name_change_rate,
        name_score=name_score,
    )
    SOURCE, TARGET = 6, 10
    # the last position's states, [sentence, layer, width]
    last_train, last = train.states[:, :, -1].double(), familiar.states[:, :, -1].double()
    as_it_is = t.eye(768, dtype=t.float64)  # the map that changes nothing
    
    
    def difference_at(layer, prompts=familiar):
        """The donor's state minus the sentence's own state, at the last position."""
        states = prompts.states[:, layer, -1].double()
        return states[prompts.donors] - states
    
    
    def add_at(layer, edit, prompts=familiar):
        """Answer logits when your hook adds `edit` (one row per sentence) at the last position of `layer`."""
    
        def make_hook(start, stop):
            return transport_hook(as_it_is, edit[start:stop])
    
        return utils.run_with_hook(model, prompts.batches, layer, make_hook)
    
    
    def donor_at(layer, prompts=familiar):
        """Answer logits when the last position holds the donor's state at `layer`."""
        states = prompts.states[prompts.donors, layer, -1]
        return utils.run_with_hook(
            model, prompts.batches, layer, lambda start, stop: utils.replace_hook(states[start:stop])
        )
    
    
    def wins(logits, prompts=familiar):
        """On how many sentences the other name wins."""
        return round(len(prompts.rows) * name_change_rate(logits, prompts.other_ids))
    
    
    maps = utils.fit_maps(learner, last_train[:, SOURCE], last_train[:, TARGET])
    difference, donor_change = difference_at(SOURCE), difference_at(TARGET)
    edits = {name: difference @ mapping for name, mapping in maps.items()}
    edits["random, ridge's size"] = utils.same_size_noise(edits["ridge"], seed=0)
    donor_logits = donor_at(TARGET)
    runs = {"unchanged": familiar.logits}
    runs |= {name: add_at(TARGET, edit) for name, edit in edits.items()}
    runs["donor at layer 10"] = donor_logits
    sizes = {name: float(edit.norm(dim=-1).mean()) for name, edit in edits.items()}
    sizes |= {"unchanged": 0.0, "donor at layer 10": float(donor_change.norm(dim=-1).mean())}
    
    random_wins = [
        wins(add_at(TARGET, utils.same_size_noise(edits["ridge"], seed))) for seed in (1, 2, 3)
    ]
    spread = last_train[:, SOURCE] - last_train[:, SOURCE].mean(0)
    swap = (last_train[train.donors, SOURCE] - last_train[:, SOURCE]) / 2
    utils.print_one_sentence(tokenizer, runs, familiar)
    print("\nThe first sentence whose answer the ridge map changes:")
    changed = runs["ridge"].argmax(-1) == familiar.other_ids
    utils.print_one_sentence(tokenizer, runs, familiar, int(changed.int().argmax()))
    print(f"\nThe difference at layer 6 has length {float(difference.norm(dim=-1).mean()):.1f}.")
    print(f"A training state is {float(spread.norm(dim=-1).mean()):.1f} away from the mean state.")
    print(f"Swapping the names makes up {float(swap.square().sum() / spread.square().sum()):.1%} of the variance.")
    utils.print_maps(runs, sizes, familiar, donor_logits, learner)
    print("   three more random draws:", random_wins, "wins")
    utils.plot_maps(runs, sizes, familiar, learner)

# %%

def compare_carriers(
    run,
    states: t.Tensor,
    donors: t.Tensor,
    mapping: t.Tensor,
    source_layer: int,
    target_layer: int,
    generator: t.Generator,
) -> dict[str, t.Tensor]:
    """Answer logits for the difference carried by the model's own layers, by the map, and for a random edit."""
    difference = states[donors, source_layer] - states[:, source_layer]
    edit = difference @ mapping
    noise = t.randn(edit.shape, generator=generator, dtype=edit.dtype)
    noise = noise / noise.norm(dim=-1, keepdim=True) * edit.norm(dim=-1, keepdim=True)
    as_it_is = t.eye(states.shape[-1], dtype=states.dtype)
    keep = lambda start, stop: transport_hook(as_it_is, difference[start:stop])
    carry = lambda start, stop: transport_hook(mapping, difference[start:stop])
    push = lambda start, stop: transport_hook(as_it_is, noise[start:stop])
    return {
        "own layers": run(source_layer, keep),
        "map": run(target_layer, carry),
        "random": run(target_layer, push),
    }


if MAIN:
    tests.test_compare_carriers_uses_the_right_layer_direction_and_length(compare_carriers)

# %%

if MAIN:
    def run_familiar(layer, make_hook):
        return utils.run_with_hook(model, familiar.batches, layer, make_hook)
    
    
    def change(logits, prompts=familiar):
        """The change of the name score against no edit, one number per sentence."""
        ids = prompts.other_ids, prompts.original_ids
        return name_score(logits, *ids) - name_score(prompts.logits, *ids)
    
    
    sweep = []
    for source in tqdm(range(TARGET), desc="source layer"):
        x, y = last_train[:, source], last_train[:, TARGET]
        ridge_map = fit_ridge_transport(x, y, utils.RIDGE)["weights"]
        generator = t.Generator().manual_seed(source)
        logits = compare_carriers(
            run_familiar, last, familiar.donors, ridge_map, source, TARGET, generator
        )
        logits = {"own": logits["own layers"], "ridge": logits["map"], "random": logits["random"]}
        # at layer 0 the last word's state is the same in every sentence of one length: CCA has almost nothing to fit
        if source > 0:
            logits["cca"] = add_at(TARGET, difference_at(source) @ utils.fit_cca_map(learner, x, y))
        for carrier, values in logits.items():
            sweep.append(
                {"source": source, "carrier": carrier, "wins": wins(values), "change": change(values)}
            )
    sweep.append(
        {"source": TARGET, "carrier": "own", "wins": wins(donor_logits), "change": change(donor_logits)}
    )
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
    original_rate = name_change_rate(familiar.logits, familiar.original_ids)
    print(f"GPT-2 gives the original name, nothing changed:            {round(144 * original_rate)}/144")
    print(f"GPT-2 gives the other name, earlier positions from donor:  {wins(earlier_logits)}/144")
    
    # What arrives at layer 10? Compare each carrier's change of the last position's state there with the donor's.
    with_own_layers = utils.state_after_hook(
        model,
        familiar.batches,
        SOURCE,
        lambda start, stop: transport_hook(as_it_is, difference[start:stop]),
        TARGET,
    )
    arrived = {
        "GPT-2's own layers": with_own_layers - last[:, TARGET],
        "ridge map": edits["ridge"],
        "donor at layer 10": donor_change,
    }
    print("\nChange of the last position's state at layer 10:")
    for name, moved in arrived.items():
        share = ((moved * donor_change).sum(-1) / donor_change.square().sum(-1)).mean()
        print(f"   {name:20} length {moved.norm(dim=-1).mean():5.1f}, share of the donor's change {share:.2f}")

# %%

if MAIN:
    edit = edits["ridge"]
    length = edit.norm(dim=-1, keepdim=True)
    # 1. the layer-6 difference as long as the map's edit, and random edits of that length, at layer 6
    loud = difference / difference.norm(dim=-1, keepdim=True) * length
    random_early = [add_at(SOURCE, utils.same_size_noise(edit, seed)) for seed in range(4)]
    # 3. another pair's edit: same kind of sentence, same order, no name in common, same length
    borrowed = edit[utils.another_pair(familiar.rows)]
    borrowed = borrowed / borrowed.norm(dim=-1, keepdim=True) * length
    rivals = {
        "unchanged": familiar.logits,
        "own layers": add_at(SOURCE, difference),
        "own layers, turned up": add_at(SOURCE, loud),
        "random at layer 6": random_early[0],
        "random at layer 10": runs["random, ridge's size"],
        "another pair's edit": add_at(TARGET, borrowed),
        "map": runs["ridge"],
        "donor at layer 10": donor_logits,
    }
    # 4. the same map, one group at a time, and on names that no training sentence held
    difference_new = difference_at(SOURCE, unfamiliar)
    edit_new = difference_new @ maps["ridge"]
    rivals_new = {
        "unchanged": unfamiliar.logits,
        "own layers": add_at(SOURCE, difference_new, unfamiliar),
        "random at layer 10": add_at(TARGET, utils.same_size_noise(edit_new, 0), unfamiliar),
        "map": add_at(TARGET, edit_new, unfamiliar),
        "donor at layer 10": donor_at(TARGET, unfamiliar),
    }
    times = float((length[:, 0] / difference.norm(dim=-1)).mean())
    print(f"The layer-6 difference was turned up {times:.0f} times.")
    utils.print_groups(rivals, familiar, learner)
    utils.print_groups(rivals_new, unfamiliar, learner)
    
    # "Too quiet": does the turned-up difference do more than random edits of its length, at the same place?
    turned_up = change(rivals["own layers, turned up"])
    at_random = t.stack([change(logits) for logits in random_early])
    gap = turned_up - at_random.mean(0)
    low, high = utils.pair_interval(gap, familiar.rows)
    print("\nAdded at layer 6, all 144 sentences, change of the name score (and wins of the other name):")
    print(f"   turned-up difference     {turned_up.mean():+.2f} ({wins(rivals['own layers, turned up'])})")
    for one_change, logits in zip(at_random, random_early):
        print(f"   random edit, same length {one_change.mean():+.2f} ({wins(logits)})")
    print(f"   turned-up minus random   {gap.mean():+.2f}, 95% interval over name pairs ({low:+.2f}, {high:+.2f})")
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
    table_fit = fit_ridge_transport(name_table(train.rows, names), last_train[:, TARGET], utils.RIDGE)
    table_map = table_fit["weights"]
    table = name_table(familiar.rows, names)
    print("sentence 0:", familiar.rows[0]["prompt"], "...")
    print("   its row of the table:", table[0].int().tolist())
    table_logits = add_at(TARGET, (table[familiar.donors] - table) @ table_map)
    compared = {
        "unchanged": familiar.logits,
        "own layers": rivals["own layers"],
        "map from layer 6": runs["ridge"],
        "map from the name table": table_logits,
        "donor at layer 10": donor_logits,
    }
    utils.print_groups(compared, familiar, learner)

# %%

if MAIN:
    columns = ["unchanged", "own layers", "random", "map", "name table", "donor at layer 10"]
    print("Other name wins (of 72), and the change of the name score:")
    print(f"{'':27}" + "".join(f"{column:>19}" for column in columns))
    for draw in range(5):
        twelve = np.random.default_rng(draw).choice(utils.MORE_NAMES, 12, replace=False).tolist()
        fit_rows = utils.make_rows(utils.TRAIN_TEMPLATES, utils.ring(twelve), "training")
        check_rows = utils.make_rows(utils.CHECK_TEMPLATES, utils.ring(twelve, step=5), "new pairs")
        fit_on = utils.prepare(model, tokenizer, fit_rows)
        check = utils.prepare(model, tokenizer, check_rows)
        x, y = fit_on.states[:, SOURCE, -1].double(), fit_on.states[:, TARGET, -1].double()
    
        logits = compare_carriers(
            lambda layer, make_hook: utils.run_with_hook(model, check.batches, layer, make_hook),
            check.states[:, :, -1].double(),
            check.donors,
            fit_ridge_transport(x, y, utils.RIDGE)["weights"],
            SOURCE,
            TARGET,
            t.Generator().manual_seed(draw),
        )
        from_table = fit_ridge_transport(name_table(fit_rows, twelve), y, utils.RIDGE)["weights"]
        table = name_table(check_rows, twelve)
        logits["name table"] = add_at(TARGET, (table[check.donors] - table) @ from_table, check)
        logits["donor at layer 10"] = donor_at(TARGET, check)
        logits["unchanged"] = check.logits
        cells = [f"{wins(logits[c], check)} ({change(logits[c], check).mean():+.2f})" for c in columns]
        print(f"{', '.join(twelve[:3]) + ' ...':27}" + "".join(f"{cell:>19}" for cell in cells))

# %%

if MAIN:
    play_names = ("Mary", "James")  # each must be a single token, such as Paul, Kate, Adam or Rose
    play_sentence = "After {a} and {b} went to the cafe, {b} gave a cup to"
    play_source = 6
    play_volume = 1.0
    
    played = utils.prepare(
        model, tokenizer, utils.make_rows([play_sentence], [play_names], "play")
    )
    play_difference = difference_at(play_source, played)
    play_fit = fit_ridge_transport(last_train[:, play_source], last_train[:, TARGET], utils.RIDGE)
    play_runs = {
        "unchanged": played.logits,
        "own layers": add_at(play_source, play_volume * play_difference, played),
        "map": add_at(TARGET, play_difference @ play_fit["weights"], played),
        "donor at layer 10": donor_at(TARGET, played),
    }
    print(played.rows[0]["prompt"], "...")
    utils.plot_play(tokenizer, play_runs, played, f"Source layer {play_source}, volume {play_volume:g}")

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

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
    "Q4": Interval("c", points=2),
    "Q5": Interval("d", points=3),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def show(label, values, prompts=familiar):
        low, high = utils.pair_interval(values, prompts.rows)
        print(f"{label:58} change {values.mean():+.2f}, 95% interval over name pairs ({low:+.2f}, {high:+.2f})")
        return float(values.mean())
    
    
    # Q1: independent views, five noise seeds
    q1 = {}
    for examples in (24, 48):
        q1[examples], largest = [], []
        for seed in range(5):
            gen = t.Generator().manual_seed(820 + seed)
            correlations = fit_cca(
                t.randn(examples, 16, generator=gen, dtype=t.float64),
                t.randn(examples, 19, generator=gen, dtype=t.float64),
            )["correlations"]
            q1[examples].append(int((correlations > 0.99).sum()))
            largest.append(round(float(correlations[0]), 2))
        print(f"Q1: {examples} examples, correlations above 0.99 for five seeds {q1[examples]}, largest {largest}")
    # Q2: a ridge map from layer 6 to layer 8
    q2 = {}
    for target in (8, TARGET):
        fit = fit_ridge_transport(last_train[:, SOURCE], last_train[:, target], utils.RIDGE)
        logits = add_at(target, difference @ fit["weights"])
        q2[f"6 → {target}"] = show(f"Q2: ridge map 6 -> {target}", change(logits))
        show(f"    the donor at layer {target}", change(donor_at(target)))
    # Q3: three penalties
    q3, penalties = {}, (utils.RIDGE, 10, 1000)
    for label, penalty in zip("ABC", penalties):
        fit = fit_ridge_transport(last_train[:, SOURCE], last_train[:, TARGET], penalty)
        edit = difference @ fit["weights"]
        text = f"Q3: {label}, penalty {penalty:g}, length of the edit {edit.norm(dim=-1).mean():.1f}"
        q3[label] = show(text, change(add_at(TARGET, edit)))
    print(f"Q3: the squared distances of the training states from their mean add up to {spread.square().sum():.0f}")
    swap_parts = t.linalg.svdvals(swap).square()
    directions = int((swap_parts.cumsum(0) / swap_parts.sum() < 0.9).sum()) + 1
    print(f"Q3: the name swaps account for {swap_parts.sum():.0f} of it; {directions} directions hold 90% of that")
    # Q4: the name table on names it doesn't hold
    strangers = name_table(unfamiliar.rows, names)
    stranger_logits = add_at(TARGET, (strangers[unfamiliar.donors] - strangers) @ table_map, unfamiliar)
    q4 = {
        "map from layer 6": show("Q4: map from layer 6, new names", change(rivals_new["map"], unfamiliar), unfamiliar),
        "name table": show("Q4: name table, new names", change(stranger_logits, unfamiliar), unfamiliar),
    }
    largest = (stranger_logits - unfamiliar.logits).abs().max()
    print(f"Q4: ones in the table: {strangers.sum():.0f}; largest change of any logit {largest:.3f}")
    # Q5: the original name comes second
    templates = [text.replace("{a} and {b}", "{b} and {a}") for text in utils.CHECK_TEMPLATES]
    second_rows = utils.make_rows(templates, utils.ring(names, step=5), "second place")
    second = utils.prepare(model, tokenizer, second_rows)
    print("Q5:", second.rows[0]["prompt"], "...")
    is_new_pair = t.tensor(familiar.group == "new pairs")
    first_scores = name_score(familiar.logits, familiar.other_ids, familiar.original_ids)[is_new_pair]
    second_scores = name_score(second.logits, second.other_ids, second.original_ids)
    for label in ("ridge", "donor at layer 10"):
        print(f"    original name first, {label}: change {change(runs[label])[is_new_pair].mean():+.2f}")
    print(f"    original name first, name table: change {change(table_logits)[is_new_pair].mean():+.2f}")
    print(f"    no edit: other name wins {wins(second.logits, second)}/72, name score {second_scores.mean():+.2f}")
    print(f"    (with the original name in first place the name score is {first_scores.mean():+.2f})")
    table = name_table(second_rows, names)
    second_runs = {
        "Ridge map from layer 6": add_at(TARGET, difference_at(SOURCE, second) @ maps["ridge"], second),
        "Name table": add_at(TARGET, (table[second.donors] - table) @ table_map, second),
        "Donor at layer 10": donor_at(TARGET, second),
    }
    q5 = {
        label: show(f"Q5: {label}, other name wins {wins(logits, second)}/72", change(logits, second), second)
        for label, logits in second_runs.items()
    }
    utils.plot_quiz_runs(
        {f"{examples} examples": float(np.median(counts)) for examples, counts in q1.items()},
        q2,
        {f"{k}: penalty {p:g}": v for (k, v), p in zip(q3.items(), penalties)},
        q4,
        q5,
    )
    # The written key must match what these runs produced.
    EDGES = {
        "Q1": [0.5, 3.5, 7.5, 11.5],
        "Q2": [0.1, 0.9, 1.5, 2.1],
        "Q4": [-1.0, -0.2, 0.2, 2.0],
        "Q5": [-1.5, -0.5, 0.5, 2.0],
    }
    measured = {
        "Q1": float(np.median(q1[48])),
        "Q2": q2["6 → 8"],
        "Q4": q4["name table"],
        "Q5": q5["Ridge map from layer 6"],
    }
    for name, value in measured.items():
        letter = "abcde"[bisect_right(EDGES[name], value)]
        assert quiz.questions[name].key == letter, (
            f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
        )
    assert Ranking.from_values(q3, eps=0.2).key_text == quiz.questions["Q3"].key_text, (
        f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3, eps=0.2).key_text}"
    )
    print(
        "The key matches the runs:",
        {name: question.key_text for name, question in quiz.questions.items()},
    )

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
    tests.test_wasserstein_procrustes_recovers_a_hidden_rotation_and_pairing(
        match_rows, wasserstein_procrustes, retrieval_accuracy
    )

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
    states = {
        name: utils.sentence_states(model_id, revision, snippets, layer=8)
        for name, (model_id, revision) in {
            "GPT-2": (utils.MODEL_ID, utils.REVISION),
            "Pythia-160m": (utils.PYTHIA_ID, utils.PYTHIA_REVISION),
        }.items()
    }
    
    
    def prepared(states_: t.Tensor, k: int = 24) -> t.Tensor:
        """Standardize each dimension, keep the top k principal components, give the rows unit root-mean-square norm."""
        z = states_ - states_.mean(0)
        z = z / z.std(0).clamp_min(1e-6)
        top = t.linalg.svd(z, full_matrices=False)[2][:k].T
        c = z @ top
        return c / c.norm(dim=1).pow(2).mean().sqrt()
    
    
    gpt2_rows, pythia_rows = prepared(states["GPT-2"]), prepared(states["Pythia-160m"])
    identity = t.arange(len(snippets))
    print(
        f"{len(snippets)} snippets, e.g. {snippets[1][:70]!r}; both views reduced to {gpt2_rows.shape[1]} dimensions"
    )

# %%

if MAIN:
    generator = t.Generator().manual_seed(0)
    runs = []
    for restart in range(100):
        start = t.diag((t.randint(0, 2, (gpt2_rows.shape[1],), generator=generator) * 2 - 1).double())
        rotation = wasserstein_procrustes(gpt2_rows, pythia_rows, start, steps=25)
        cost = float(
            t.cdist(gpt2_rows @ rotation, pythia_rows[match_rows(gpt2_rows @ rotation, pythia_rows)])
            .diagonal()
            .pow(2)
            .mean()
        )
        runs.append((cost, retrieval_accuracy(gpt2_rows, pythia_rows, rotation, identity), rotation))
    runs.sort(key=lambda run: run[0])
    best_cost, best_retrieval, best_rotation = runs[0]
    supervised = fit_procrustes(gpt2_rows, pythia_rows)["rotation"]
    null = [
        retrieval_accuracy(
            gpt2_rows, pythia_rows, best_rotation, t.randperm(len(snippets), generator=generator)
        )
        for _ in range(200)
    ]
    chance = 1 / len(snippets)
    print(f"Lowest-cost restart: matching cost {best_cost:.3f}, retrieval {best_retrieval:.3f}")
    print(
        f"Retrieval of the 5 lowest-cost restarts: {[round(run[1], 3) for run in runs[:5]]}; of all 100: median {np.median([run[1] for run in runs]):.3f}"
    )
    print(
        f"Shuffled-pair null (200 permutations): mean {np.mean(null):.4f}, largest {max(null):.4f}; chance is {chance:.4f}"
    )
    print(
        f"Supervised Procrustes, told the pairs: retrieval {retrieval_accuracy(gpt2_rows, pythia_rows, supervised, identity):.3f}"
    )
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.scatter(
        [run[0] for run in runs],
        [run[1] for run in runs],
        s=14,
        color="#37688c",
        label="100 random restarts",
    )
    ax.axhline(
        retrieval_accuracy(gpt2_rows, pythia_rows, supervised, identity),
        color="#438579",
        linestyle="--",
        label="Supervised Procrustes (told the pairs)",
    )
    ax.axhline(max(null), color="#b64e32", linestyle=":", label="Shuffled-pair null (largest of 200)")
    ax.axhline(chance, color="#777", linewidth=0.7, label="Chance")
    ax.set(
        xlabel="Matching cost of the restart's final rotation",
        ylabel="Retrieval of the true pairs",
        title="Aligning GPT-2 to Pythia-160m without the pairing",
    )
    ax.legend(fontsize=8)
    plt.show()

# %%
