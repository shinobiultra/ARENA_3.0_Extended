# %%


MAIN = __name__ == "__main__"

# %%

import itertools
import math
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")
root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter11_representation_geometry.exercises.part3_causal_abstraction_das import tests, utils
from chapter11_representation_geometry.exercises.part3_causal_abstraction_das.das_native import (
    capture_native,
    full_forward_intervention,
    require_frozen,
)
from chapter11_representation_geometry.exercises.part3_causal_abstraction_das.run_native_development import weight_digest

device = t.device("cuda" if t.cuda.is_available() else "cpu")

if MAIN:
    t.set_num_threads(4)
    plt.style.use("seaborn-v0_8-whitegrid")

# %%

def high_level_interchange(
    base: t.Tensor, source: t.Tensor, variables: tuple[int, ...]
) -> t.Tensor:
    """Replace named binary variables, preserving the rest of each base row.

    Column 0 is a routing decision; column 1 is an independent side decision.
    This returns the intervened variable setting, before evaluating the output.
    """
    if base.ndim != 2 or base.shape[1] != 2 or source.shape != base.shape:
        raise ValueError("Expected paired [examples, two binary variables] arrays.")
    if not t.all((base == 0) | (base == 1)) or not t.all((source == 0) | (source == 1)):
        raise ValueError("The high-level variables must be binary.")
    if len(set(variables)) != len(variables) or any(i not in (0, 1) for i in variables):
        raise ValueError("Choose distinct variables from (0, 1).")
    result = base.clone()
    result[:, list(variables)] = source[:, list(variables)]
    return result


def high_level_output(variables: t.Tensor) -> t.Tensor:
    """Joint output class for routing and side decisions: 2 * routing + side."""
    return (2 * variables[:, 0] + variables[:, 1]).long()


if MAIN:
    tests.test_high_level_mechanisms(high_level_interchange, high_level_output)

# %%

def orthonormal_columns(raw: t.Tensor) -> t.Tensor:
    """Differentiable reduced QR, with a defined sign convention.

    Only the column span is used by an intervention. QR signs do not change its
    projector. The sign convention makes saved bases easier to compare; QR is
    differentiable only away from rank loss. A zero-column basis is allowed.
    """
    if raw.ndim != 2 or raw.shape[1] > raw.shape[0] or not raw.is_floating_point():
        raise ValueError("Use a floating [width, rank] matrix, with rank <= width.")
    if not t.isfinite(raw).all():
        raise ValueError("The alignment parameters must be finite.")
    if raw.shape[1] == 0:
        return raw.clone()
    if int(t.linalg.matrix_rank(raw.detach())) != raw.shape[1]:
        raise ValueError("QR alignment requires linearly independent columns.")
    q, r = t.linalg.qr(raw, mode="reduced")
    signs = t.where(r.diagonal() < 0, -1.0, 1.0)
    return q * signs


if MAIN:
    tests.test_orthonormal_columns(orthonormal_columns)

# %%

def subspace_interchange(base: t.Tensor, source: t.Tensor, basis: t.Tensor) -> t.Tensor:
    """Copy source coordinates in a column-orthonormal subspace.

    For row vectors, h' = h + (s - h) Q Q.T. All base coordinates in the
    orthogonal complement are preserved. This is equivalent to rotate, replace
    the selected coordinates, then unrotate, without building a width^2 matrix.
    """
    if base.ndim != 2 or source.shape != base.shape:
        raise ValueError("Expected paired [examples, width] activations.")
    if basis.ndim != 2 or basis.shape[0] != base.shape[1]:
        raise ValueError("The basis must have shape [width, rank].")
    gram = basis.T @ basis
    identity = t.eye(basis.shape[1], dtype=basis.dtype, device=basis.device)
    if not t.allclose(gram, identity, atol=1e-5, rtol=1e-5):
        raise ValueError("Subspace interchange needs orthonormal columns.")
    return base + ((source - base) @ basis) @ basis.T


if MAIN:
    tests.test_subspace_interchange(subspace_interchange)

# %%

def make_organism(width: int = 8, seed: int = 17) -> dict:
    if width < 3:
        raise ValueError("The organism needs two causal variables and one unused copy.")
    generator = t.Generator().manual_seed(seed)
    rotation = t.linalg.qr(t.randn(width, width, dtype=t.float64, generator=generator)).Q
    classes = t.tensor(list(itertools.product((-1, 1), repeat=2)), dtype=t.float64)
    return {"rotation": rotation, "readout": 2.0 * rotation[:, :2] @ classes.T}


def organism_pairs(organism: dict, repeats: int, seed: int) -> dict:
    """All 16 base/source variable pairs, each with fresh independent nuisances."""
    variables = t.tensor(list(itertools.product((0, 1), repeat=2)))
    base_variables = variables.repeat_interleave(4, 0).repeat(repeats, 1)
    source_variables = variables.repeat(4, 1).repeat(repeats, 1)
    generator = t.Generator().manual_seed(seed)
    rotation = organism["rotation"]

    def encode(values):
        latent = t.randn(len(values), rotation.shape[0], dtype=t.float64, generator=generator)
        latent[:, :2] = 2 * values - 1
        latent[:, 2] = latent[:, 0]  # Perfectly predictive; the readout ignores this column.
        return latent @ rotation.T

    return {
        "base": encode(base_variables),
        "source": encode(source_variables),
        "base_variables": base_variables,
        "source_variables": source_variables,
    }

# %%

if MAIN:
    organism = make_organism()
    train = organism_pairs(organism, repeats=16, seed=101)
    heldout = organism_pairs(organism, repeats=64, seed=202)
    rotation = organism["rotation"]
    readout_before = organism["readout"].clone()
    latent = heldout["base"] @ rotation
    used_probe_accuracy = float(((latent[:, 0] > 0) == heldout["base_variables"][:, 0]).double().mean())
    unused_probe_accuracy = float(
        ((latent[:, 2] > 0) == heldout["base_variables"][:, 0]).double().mean()
    )
    print(
        f"Used feature probe: {used_probe_accuracy:.0%}; unused feature probe: {unused_probe_accuracy:.0%}"
    )
    print(f"Training pairs: {len(train['base'])}; held-out pairs: {len(heldout['base'])}")

# %%

def intervention_loss(logits: t.Tensor, target: t.Tensor) -> t.Tensor:
    """Mean full-output-space cross entropy against high-level counterfactuals."""
    if logits.ndim != 2 or target.shape != (logits.shape[0],) or not len(target):
        raise ValueError("Use nonempty [examples, classes] logits and one target per row.")
    if target.dtype != t.long:
        raise ValueError("Targets must be integer class indices (torch.long).")
    if t.any(target < 0) or t.any(target >= logits.shape[1]):
        raise ValueError("A target is outside the output vocabulary.")
    return -logits.log_softmax(-1).gather(1, target[:, None]).mean()


def interchange_accuracy(logits: t.Tensor, target: t.Tensor, mask: t.Tensor | None = None) -> float:
    """Output agreement on a specified intervention distribution.

    An empty subgroup is undefined (NaN), not perfect agreement. Report both
    all-pair IIA and changed-variable IIA: identity pairs can inflate an average.
    """
    if logits.ndim != 2 or target.shape != (len(logits),):
        raise ValueError("Use one target for each logit row.")
    if mask is None:
        mask = t.ones_like(target, dtype=t.bool)
    if mask.shape != target.shape or mask.dtype != t.bool:
        raise ValueError("The subgroup mask must be a boolean vector of matching shape.")
    if not mask.any():
        return float("nan")
    return float((logits.argmax(-1)[mask] == target[mask]).double().mean())


if MAIN:
    tests.test_intervention_loss_and_accuracy(intervention_loss, interchange_accuracy)
    tests.test_intervention_gradient(orthonormal_columns, subspace_interchange, intervention_loss)
    tests.test_unused_copy_counterexample(subspace_interchange, interchange_accuracy)

# %%

def evaluate_alignment(organism: dict, pairs: dict, basis: t.Tensor) -> dict:
    """Score one swap: does the answer change as it should, and what else changes?"""
    target_variables = high_level_interchange(
        pairs["base_variables"], pairs["source_variables"], (0,)
    )
    targets = high_level_output(target_variables)
    patched = subspace_interchange(pairs["base"], pairs["source"], basis)
    logits = patched @ organism["readout"]
    latent = patched @ organism["rotation"]
    changed = pairs["base_variables"][:, 0] != pairs["source_variables"][:, 0]
    expected = (2 * target_variables - 1).double()
    return {
        "iia": interchange_accuracy(logits, targets),
        "changed_iia": interchange_accuracy(logits, targets, changed),
        "unchanged_iia": interchange_accuracy(logits, targets, ~changed),
        "loss": float(intervention_loss(logits, targets)),
        "side_decision_accuracy": float(
            ((latent[:, 1] > 0) == target_variables[:, 1]).double().mean()
        ),
        "routing_coordinate_mae": float((latent[:, 0] - expected[:, 0]).abs().mean()),
        "side_coordinate_mae": float((latent[:, 1] - expected[:, 1]).abs().mean()),
        "unused_copy_constraint_error": float((latent[:, 0] - latent[:, 2]).abs().mean()),
        "examples": len(targets),
        "changed_examples": int(changed.sum()),
    }

# %%

if MAIN:
    bases = {
        "No-op": rotation[:, :0],
        "Known causal": rotation[:, :1],
        "Unused copy": rotation[:, 2:3],
        "Mean direction": (rotation[:, :1] + rotation[:, 2:3]) / 2**0.5,
        "Full donor": rotation,
    }
    example_index = 6  # Base (0, 1), donor (1, 0): request (1, 1), class 3.
    base = heldout["base"][example_index : example_index + 1]
    source = heldout["source"][example_index : example_index + 1]
    example_probabilities = t.stack(
        [
            (subspace_interchange(base, source, q) @ organism["readout"]).softmax(-1)[0]
            for q in bases.values()
        ]
    )
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    image = ax.imshow(example_probabilities.numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(4), ["(0,0)", "(0,1)", "(1,0)", "(1,1)" + chr(10) + "requested"])
    ax.set_yticks(range(len(bases)), list(bases))
    ax.set(
        xlabel="Joint (routing, side) output",
        title="One pair, five swaps: base (0,1), source (1,0)",
    )
    for i in range(len(bases)):
        for j in range(4):
            value = float(example_probabilities[i, j])
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.5 else "black",
            )
    fig.colorbar(image, ax=ax, label="Actual model probability")
    plt.show()

# %%

def fit_alignment(
    base: t.Tensor,
    source: t.Tensor,
    targets: t.Tensor,
    continue_model: Callable[[t.Tensor], t.Tensor],
    *,
    rank: int,
    steps: int = 200,
    learning_rate: float = 0.03,
    seed: int = 0,
) -> dict:
    """Optimize only a subspace using frozen activations and a frozen model tail.

    This small full-batch implementation is used by the exact organism. For a
    transformer, the continuation also needs each base prompt's untouched token
    positions. The caller must freeze model weights but retain autograd through
    the tail; inference_mode/no_grad around that tail would break DAS training.
    The returned alignment is the final step, not a test-selected checkpoint.
    """
    if not 1 <= rank <= base.shape[-1] or steps < 1 or learning_rate <= 0:
        raise ValueError("Use a feasible positive rank, step count and learning rate.")
    base, source = base.detach(), source.detach()
    generator = t.Generator(device=base.device).manual_seed(seed)
    raw = t.nn.Parameter(
        t.randn(base.shape[1], rank, dtype=base.dtype, device=base.device, generator=generator)
    )
    optimizer = t.optim.Adam([raw], lr=learning_rate)
    history = []
    for step in range(steps + 1):
        q = orthonormal_columns(raw)
        patched = subspace_interchange(base, source, q)
        logits = continue_model(patched)
        loss = intervention_loss(logits, targets)
        if not t.isfinite(loss):
            raise ValueError("The intervention objective became nonfinite.")
        history.append(
            {
                "step": step,
                "loss": float(loss.detach()),
                "iia": interchange_accuracy(logits.detach(), targets),
            }
        )
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if raw.grad is None or not t.isfinite(raw.grad).all():
            raise ValueError("A finite gradient must reach the alignment parameters.")
        optimizer.step()
    return {"basis": q.detach().clone(), "history": history}


if MAIN:
    tests.test_fit_alignment(fit_alignment)

# %%

if MAIN:
    target = high_level_output(
        high_level_interchange(train["base_variables"], train["source_variables"], (0,))
    )
    fits = {}
    for seed in (0, 1, 2):
        for kind in ("DAS", "Shuffled targets"):
            targets = target
            if kind == "Shuffled targets":
                permutation = t.randperm(len(target), generator=t.Generator().manual_seed(400 + seed))
                targets = target[permutation]
            fitted = fit_alignment(
                train["base"],
                train["source"],
                targets,
                lambda h: h @ organism["readout"],
                rank=1,
                steps=300,
                learning_rate=0.03,
                seed=seed,
            )
            key = f"{kind}/seed{seed}"
            fits[key] = fitted
            bases[key] = fitted["basis"]
    for draw in range(32):
        bases[f"Random/draw{draw}"] = orthonormal_columns(
            t.randn(8, 1, dtype=t.float64, generator=t.Generator().manual_seed(600 + draw))
        )
    results = {name: evaluate_alignment(organism, heldout, q) for name, q in bases.items()}
    assert t.equal(readout_before, organism["readout"]), "Only alignment parameters may change."
    print("Six fits done, 32 random directions scored, and the model itself hasn't changed.")
    for group in ("DAS", "Shuffled targets", "Random"):
        values = [r["changed_iia"] for name, r in results.items() if name.startswith(group + "/")]
        print(f"{group}: changed-R IIA mean {np.mean(values):.1%}, min {min(values):.1%}, max {max(values):.1%}")

# %%

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for name, fit in fits.items():
        shuffled = name.startswith("Shuffled")
        axes[0].plot(
            [r["step"] for r in fit["history"]],
            [r["loss"] for r in fit["history"]],
            color="#8a9eb2" if shuffled else "#bf4c28",
            alpha=0.7,
            linestyle="--" if shuffled else "-",
            label=name,
        )
    axes[0].set(
        xlabel="Step",
        ylabel="Training loss",
        title="Training: three DAS runs and three shuffled ones",
    )
    axes[0].legend(fontsize=7)
    groups = [
        "No-op",
        "Unused copy",
        "Known causal",
        "Mean direction",
        "Full donor",
        "DAS",
        "Shuffled targets",
        "Random",
    ]
    for x, group in enumerate(groups):
        chosen = [r for name, r in results.items() if name == group or name.startswith(group + "/")]
        for offset, field, color, label in [
            (-0.16, "iia", "#8a9eb2", "All pairs"),
            (0.16, "changed_iia", "#bf4c28", "Changed R only"),
        ]:
            values = [r[field] for r in chosen]
            jitter = np.linspace(-0.06, 0.06, len(values)) if len(values) > 1 else np.zeros(1)
            axes[1].scatter(
                x + offset + jitter, values, c=color, s=20, alpha=0.65, label=label if x == 0 else None
            )
            axes[1].plot(
                [x + offset - 0.1, x + offset + 0.1], [np.mean(values)] * 2, color=color, linewidth=2
            )
    axes[1].set_xticks(range(len(groups)), groups, rotation=40, ha="right")
    axes[1].set(
        ylim=(-0.04, 1.08),
        ylabel="Held-out interchange accuracy",
        title="How often each swap gives the wanted answer",
    )
    axes[1].legend(fontsize=8)
    plt.show()

# %%

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    comparison_names = [
        "Known causal",
        "Unused copy",
        "Mean direction",
        "Full donor",
        "DAS/seed0",
        "DAS/seed1",
        "DAS/seed2",
    ]
    for ax, metric, label in [
        (axes[0], "routing_coordinate_mae", "Mean distance"),
        (axes[1], "side_decision_accuracy", "Fraction of pairs"),
    ]:
        ax.bar(
            range(len(comparison_names)),
            [results[name][metric] for name in comparison_names],
            color=["#487d9b"] * 4 + ["#bf4c28"] * 3,
        )
        ax.set_xticks(range(len(comparison_names)), comparison_names, rotation=40, ha="right")
        ax.set(ylabel=label)
    axes[0].set_title("Distance from the source's routing value")
    axes[1].set_title("How often the base's S survives")
    axes[1].set_ylim(0, 1.05)
    plt.show()

# %%

if MAIN:
    used, copy = rotation[:, 0], rotation[:, 2]
    das_angles = {}
    for seed in (0, 1, 2):
        q = bases[f"DAS/seed{seed}"][:, 0]
        in_plane = float(t.stack([q @ used, q @ copy]).norm())
        das_angles[seed] = math.degrees(math.atan2(abs(float(q @ used)), abs(float(q @ copy))))
        print(
            f"DAS seed {seed}: |cos| with used feature {abs(float(q @ used)):.2f}, with unused copy "
            f"{abs(float(q @ copy)):.2f}, with side feature {abs(float(q @ rotation[:, 1])):.3f}; "
            f"{in_plane:.0%} of its length in the plane of the two probes, at {das_angles[seed]:.0f}° from the copy"
        )

    def angle_basis(degrees):
        angle = math.radians(degrees)
        return (math.cos(angle) * rotation[:, 2:3] + math.sin(angle) * rotation[:, :1]).contiguous()

    sweep = list(range(0, 91, 5))
    sweep_results = [evaluate_alignment(organism, heldout, angle_basis(a)) for a in sweep]
    PLAY_ANGLE_DEGREES = 30  # try your own angle; the red marker shows it
    play_result = evaluate_alignment(organism, heldout, angle_basis(PLAY_ANGLE_DEGREES))
    print(
        f"Angle {PLAY_ANGLE_DEGREES}°: changed-R IIA {play_result['changed_iia']:.0%}, "
        f"routing coordinate error {play_result['routing_coordinate_mae']:.2f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for ax, metric, label in [
        (axes[0], "changed_iia", "Changed-R IIA (new pairs)"),
        (axes[1], "routing_coordinate_mae", "Routing coordinate error"),
    ]:
        ax.plot(sweep, [r[metric] for r in sweep_results], "o-", color="#487d9b", label="Swap at this angle")
        ax.plot([PLAY_ANGLE_DEGREES], [play_result[metric]], "o", color="#bf4c28", ms=10, label="Your angle")
        for seed, angle in das_angles.items():
            ax.axvline(angle, color="#182c3a", linestyle=":", alpha=0.7, label="DAS seeds" if seed == 0 else None)
        ax.set(
            xlabel="Angle from the unused copy towards the used feature (degrees)",
            ylabel=label,
            xticks=range(0, 91, 15),
        )
    axes[0].set_ylim(-0.04, 1.08)
    axes[0].legend(fontsize=8)
    axes[0].set_title("Turn the direction: does the answer change?")
    axes[1].set_title("Distance from the source's routing value")
    plt.show()

# %%

def role_interchange_targets(base_names: t.Tensor, source_roles: t.Tensor) -> t.Tensor:
    if base_names.ndim != 2 or base_names.shape[1] != 2:
        raise ValueError("Use two base name token IDs per example.")
    if source_roles.shape != (len(base_names),) or not t.all(
        (source_roles == 0) | (source_roles == 1)
    ):
        raise ValueError("Use one binary source role per example.")
    return base_names.gather(1, (1 - source_roles.long())[:, None]).squeeze(1)


if MAIN:
    tests.test_role_interchange_targets(role_interchange_targets)

# %%

if MAIN:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        utils.MODEL_ID, revision=utils.REVISION
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    gpt2 = (
        AutoModelForCausalLM.from_pretrained(
            utils.MODEL_ID,
            revision=utils.REVISION,
            dtype=t.float32,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    gpt2.requires_grad_(False)
    train_rows = utils.prompt_rows("train")
    dev_rows = utils.prompt_rows("development")
    train_interventions = utils.interchange_pairs(train_rows)
    dev_interventions = utils.interchange_pairs(dev_rows)
    name_ids = utils.name_token_ids(tokenizer, train_rows)
    train_cache = capture_native(gpt2, tokenizer, train_rows, layers=(3, 6, 9, 10))
    dev_cache = capture_native(gpt2, tokenizer, dev_rows, layers=tuple(range(12)))  # every block's input

    for rows, interventions in [(train_rows, train_interventions), (dev_rows, dev_interventions)]:
        names = t.tensor(
            [[name_ids[rows[p["base"]]["a"]], name_ids[rows[p["base"]]["b"]]] for p in interventions]
        )
        source_roles = t.tensor([rows[p["source"]]["role"] for p in interventions])
        expected = t.tensor([name_ids[p["target"]] for p in interventions])
        t.testing.assert_close(role_interchange_targets(names, source_roles), expected)
    print("The names we want match on all 480 training and development pairs.")
    print("Base:  ", dev_rows[0]["prompt"], "...")
    print("Source:", dev_rows[dev_interventions[3]["source"]]["prompt"], "...")
    print("We want:", dev_interventions[3]["target"])

# %%

def continue_native(model, cache, layer, indices, replacement, mode="subject"):
    """Resume native blocks after changing one residual vector in each base.

    Slice assignment into a clone is differentiable with respect to replacement.
    All other token positions retain their cached recipient activations.
    """
    require_frozen(model)
    hidden = cache.hidden[layer][indices].clone()
    if replacement.shape != (len(indices), hidden.shape[-1]):
        raise ValueError("Supply one replacement vector per selected recipient.")
    hidden[t.arange(len(indices)), cache.positions(mode)[indices]] = replacement
    for block in model.transformer.h[layer:]:
        hidden = block(
            hidden,
            None,
            cache.causal_mask[indices],
            None,
            encoder_attention_mask=None,
            use_cache=False,
            position_ids=cache.tokens["position_ids"][indices],
        )
    return model.lm_head(model.transformer.ln_f(hidden)[:, -1])


if MAIN:
    tests.test_continue_native(continue_native)

# %%

if MAIN:
    native_path_checks = []
    check_indices = t.tensor([0, 1, 24, 25])
    for layer in (3, 6, 9):
        for mode in ("subject", "end"):
            activation = dev_cache.activations(layer, mode)[check_indices]
            for label, replacement in [("No-op", activation), ("Whole donor", activation.flip(0))]:
                with t.no_grad():
                    own_logits = continue_native(
                        gpt2, dev_cache, layer, check_indices, replacement, mode
                    )
                    oracle_logits = full_forward_intervention(
                        gpt2, dev_cache, layer, check_indices, replacement, mode
                    )
                logit_error = float((own_logits - oracle_logits).abs().max())
                probability_error = float(
                    (own_logits.softmax(-1) - oracle_logits.softmax(-1)).abs().max()
                )
                assert logit_error < 2e-3 and probability_error < 1e-4
                native_path_checks.append(
                    dict(
                        layer=layer,
                        position=mode,
                        intervention=label,
                        max_logit_error=logit_error,
                        max_probability_error=probability_error,
                    )
                )
    replacement = dev_cache.activations(9, "end")[check_indices].flip(0).clone().requires_grad_()
    check_targets = t.tensor([name_ids[dev_rows[i]["answer"]] for i in check_indices], device=device)
    own_logits = continue_native(gpt2, dev_cache, 9, check_indices, replacement, "end")
    oracle_logits = full_forward_intervention(gpt2, dev_cache, 9, check_indices, replacement, "end")
    own_gradient = t.autograd.grad(intervention_loss(own_logits, check_targets), replacement)[0]
    oracle_gradient = t.autograd.grad(
        t.nn.functional.cross_entropy(oracle_logits, check_targets), replacement
    )[0]
    t.testing.assert_close(own_gradient, oracle_gradient, atol=1e-4, rtol=1e-3)
    assert own_gradient.norm() > 0
    print("Starting from the middle gives the same logits and gradients as a full run, in all 12 comparisons.")
    print("Largest difference between two logits:", max(row["max_logit_error"] for row in native_path_checks))

# %%

def who_answers(model, cache, base, source, names, layers) -> t.Tensor:
    """Copy the source's last-token vector at each depth and count whose name GPT-2 says."""
    counts = t.zeros(len(layers), 4, dtype=t.long)
    for row, layer in enumerate(layers):
        with t.no_grad():
            logits = continue_native(model, cache, layer, base, cache.activations(layer, "end")[source], "end")
        said = logits.argmax(-1)
        counts[row, :3] = (said[:, None] == names).sum(0)
        counts[row, 3] = len(base) - counts[row, :3].sum()
    return counts


if MAIN:
    tests.test_who_answers(who_answers)

# %%

if MAIN:
    depths = tuple(range(12))
    depth_counts = {}
    for title, changed in [("Source with the other role", True), ("Control: source with the same role", False)]:
        chosen = [p for p in dev_interventions if p["cross_name"] and p["changed_role"] == changed]
        names = []
        for p in chosen:
            row = dev_rows[p["base"]]
            other_name = row["b"] if row["answer"] == row["a"] else row["a"]
            names.append([name_ids[row["answer"]], name_ids[other_name], name_ids[dev_rows[p["source"]]["answer"]]])
        depth_counts[title] = who_answers(
            gpt2,
            dev_cache,
            t.tensor([p["base"] for p in chosen]),
            t.tensor([p["source"] for p in chosen]),
            t.tensor(names, device=device),
            depths,
        )
        print(f"{title} ({len(chosen)} pairs)")
        print("  copied at the input of block " + " ".join(f"{d:>3}" for d in depths))
        for label, column in zip(["Mary (stays)", "John (other)", "James (source)", "something else"], depth_counts[title].T.tolist()):
            print(f"  {label:<28} " + " ".join(f"{c:>3}" for c in column))
    utils.plot_who_answers(depth_counts)

# %%

def fit_role_probe(activations: t.Tensor, roles: t.Tensor, ridge: float = 0.1) -> dict:
    """Observational ridge probe; its coefficient defines a rank-one edit.

    Fit only training activations to predict R in {-1, +1}. Solving in sample
    space avoids a width × width inverse. This is a predictive baseline, with
    no intervention loss. It need not identify a causally effective subspace.
    """
    if activations.ndim != 2 or roles.shape != (len(activations),) or ridge <= 0:
        raise ValueError("Use one binary role label per activation and positive ridge.")
    if not t.all((roles == 0) | (roles == 1)):
        raise ValueError("Role labels must be zero or one.")
    x_mean = activations.mean(0)
    target = roles.to(activations) * 2 - 1
    y_mean = target.mean()
    centered = activations - x_mean
    gram = centered @ centered.T
    dual = t.linalg.solve(
        gram
        + ridge
        * len(activations)
        * t.eye(len(activations), dtype=activations.dtype, device=activations.device),
        target - y_mean,
    )
    coefficient = centered.T @ dual
    if coefficient.norm() < 1e-8:
        raise ValueError("The fitted probe has no direction.")
    return dict(
        basis=(coefficient / coefficient.norm())[:, None],
        coefficient=coefficient,
        x_mean=x_mean,
        y_mean=y_mean,
    )


if MAIN:
    tests.test_fit_role_probe(fit_role_probe)

# %%

def fit_minibatch_alignment(
    base: t.Tensor,
    source: t.Tensor,
    targets: t.Tensor,
    continue_model: Callable[[t.Tensor, t.Tensor], t.Tensor],
    *,
    rank: int,
    steps: int = 120,
    batch_size: int = 16,
    learning_rate: float = 0.01,
    seed: int = 0,
) -> dict:
    """DAS in small batches. `continue_model(pair_indices, replacement)` knows each base prompt's other tokens."""
    if base.ndim != 2 or source.shape != base.shape or targets.shape != (len(base),):
        raise ValueError("Use paired activation matrices and one target per pair.")
    if not 1 <= rank <= base.shape[1] or min(steps, batch_size) < 1 or learning_rate <= 0:
        raise ValueError("Rank, training steps, batch size and learning rate must be positive.")
    base, source = base.detach(), source.detach()
    # Draw on the CPU: the same seed then gives the same start and the same batches with and without a GPU.
    generator = t.Generator().manual_seed(seed)
    start = t.randn(base.shape[1], rank, dtype=base.dtype, generator=generator) / base.shape[1] ** 0.5
    raw = t.nn.Parameter(start.to(base.device))
    optimizer = t.optim.Adam([raw], lr=learning_rate)
    history, order, offset = [], t.empty(0, dtype=t.long), 0
    for step in range(steps):
        if offset >= len(order):
            order = t.randperm(len(base), generator=generator)
            offset = 0
        indices = order[offset : offset + batch_size]
        offset += batch_size
        basis = orthonormal_columns(raw)
        replacement = subspace_interchange(base[indices], source[indices], basis)
        logits = continue_model(indices, replacement)
        loss = intervention_loss(logits, targets[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not t.isfinite(loss) or raw.grad is None or not t.isfinite(raw.grad).all():
            raise ValueError("A finite intervention gradient must reach the alignment.")
        history.append(
            dict(
                step=step,
                loss=float(loss.detach()),
                gradient_norm=float(raw.grad.norm()),
                batch_size=len(indices),
                iia=float((logits.detach().argmax(-1) == targets[indices]).float().mean()),
            )
        )
        optimizer.step()
    return dict(basis=orthonormal_columns(raw).detach().clone(), history=history)


if MAIN:
    tests.test_fit_minibatch_alignment(fit_minibatch_alignment)

# %%

if MAIN:
    native_metrics = utils.native_metrics


def evaluate_native_pairs(cache, interventions, layer, mode, basis=None, whole_donor=False):
    activation = cache.activations(layer, mode)
    basis = None if basis is None else basis.to(activation)
    all_logits = []
    with t.no_grad():
        for start in range(0, len(interventions), 24):
            batch = interventions[start : start + 24]
            base = t.tensor([p["base"] for p in batch])
            source = t.tensor([p["source"] for p in batch])
            replacement = (
                activation[source]
                if whole_donor
                else subspace_interchange(activation[base], activation[source], basis)
            )
            all_logits.append(continue_native(gpt2, cache, layer, base, replacement, mode).cpu())
    return t.cat(all_logits)
if MAIN:
    train_base_indices = t.tensor([p["base"] for p in train_interventions])
    train_source_indices = t.tensor([p["source"] for p in train_interventions])
    train_names = t.tensor(
        [
            [name_ids[train_rows[p["base"]]["a"]], name_ids[train_rows[p["base"]]["b"]]]
            for p in train_interventions
        ]
    )
    train_roles = t.tensor([train_rows[p["source"]]["role"] for p in train_interventions])
    train_targets = role_interchange_targets(train_names, train_roles)


def train_native_alignment(layer, mode, rank, seed, steps, shuffled=False):
    activation = train_cache.activations(layer, mode)
    targets = train_targets
    if shuffled:  # deal the sources' roles out to the wrong pairs; the wanted name is still one of the base's two
        permutation = t.randperm(len(targets), generator=t.Generator().manual_seed(400 + seed))
        targets = role_interchange_targets(train_names, train_roles[permutation])

    def tail(pair_indices, replacement):
        return continue_native(
            gpt2, train_cache, layer, train_base_indices[pair_indices], replacement, mode
        )

    return fit_minibatch_alignment(
        activation[train_base_indices],
        activation[train_source_indices],
        targets.to(device),
        tail,
        rank=rank,
        seed=seed,
        steps=steps,
        batch_size=16,
        learning_rate=0.01,
    )
if MAIN:
    native_weights_before = weight_digest(gpt2)
    dev_base_indices = t.tensor([p["base"] for p in dev_interventions])
    dev_noop = native_metrics(
        dev_cache.logits[dev_base_indices], dev_interventions, dev_rows, name_ids, dev_cache.logits
    )
    print(f"GPT-2 completes {dev_noop['native_prompt_accuracy']:.1%} of the development prompts with the right name.")
    print(
        f"Without a swap it says the name we want on {dev_noop['cross_changed']['iia']:.1%} of the {dev_noop['cross_changed']['n']} pairs."
    )

# %%

if MAIN:
    site_results = []
    site_fits = {}
    site_logits = {}
    for layer in (3, 6, 9):
        for mode in ("subject", "end"):
            activation = train_cache.activations(layer, mode)
            roles = t.tensor([row["role"] for row in train_rows])
            probe = fit_role_probe(activation, roles)
            predicted_role = (
                (dev_cache.activations(layer, mode) - probe["x_mean"]) @ probe["coefficient"]
                + probe["y_mean"]
            ) > 0
            probe_accuracy = float(
                predicted_role.cpu().eq(t.tensor([r["role"] for r in dev_rows])).float().mean()
            )
            fit = train_native_alignment(layer, mode, rank=1, seed=0, steps=120)
            site_fits[layer, mode] = fit
            for method, basis, whole in [
                ("Probe", probe["basis"], False),
                ("DAS", fit["basis"], False),
                ("Whole donor", None, True),
            ]:
                logits = evaluate_native_pairs(dev_cache, dev_interventions, layer, mode, basis, whole)
                site_logits[layer, mode, method] = logits
                metrics = native_metrics(
                    logits, dev_interventions, dev_rows, name_ids, dev_cache.logits
                )
                site_results.append(
                    dict(
                        layer=layer,
                        position=mode,
                        method=method,
                        metrics=metrics,
                        probe_accuracy=probe_accuracy,
                    )
                )
            print(f"Block {layer}, {mode}: done.")

# %%

if MAIN:
    sites = [(layer, mode) for layer in (3, 6, 9) for mode in ("subject", "end")]
    lookup = {(r["layer"], r["position"], r["method"]): r for r in site_results}
    matrix = np.array(
        [
            [lookup[layer, mode, "Probe"]["probe_accuracy"] for layer, mode in sites],
            *[
                [
                    lookup[layer, mode, method]["metrics"]["cross_changed"]["iia"]
                    for layer, mode in sites
                ]
                for method in ("Probe", "DAS", "Whole donor")
            ],
            [dev_noop["cross_changed"]["iia"]] * len(sites),
        ]
    )
    fig, ax = plt.subplots(figsize=(10, 4.3), constrained_layout=True)
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                f"{matrix[row, col]:.0%}",
                ha="center",
                va="center",
                color="white" if matrix[row, col] > 0.55 else "#182c3a",
            )
    ax.set_xticks(range(len(sites)), [f"Block {layer}" + chr(10) + mode for layer, mode in sites])
    ax.set_yticks(
        range(5),
        [
            "Probe reads the role",
            "Swap along the probe",
            "Swap along DAS",
            "Copy the whole vector",
            "No swap",
        ],
    )
    ax.grid(False)
    ax.set_title(
        "Top row: how often the probe reads the role (48 prompts)"
        + chr(10)
        + "Other rows: how often GPT-2 says the name we want after a swap (48 pairs)"
    )
    fig.colorbar(
        im,
        ax=ax,
        label="Accuracy",
        shrink=0.85,
    )
    plt.show()

    ranked_sites = sorted(
        [r for r in site_results if r["method"] == "DAS"],
        key=lambda r: (
            -r["metrics"]["cross_changed"]["iia"],
            -r["metrics"]["cross_changed_target_probability"],
            r["layer"],
            r["position"] != "subject",
        ),
    )
    SELECTED_LAYER, SELECTED_POSITION = ranked_sites[0]["layer"], ranked_sites[0]["position"]
    for row_label, row in zip(["Probe reads R", "Probe swap", "DAS swap", "Whole donor", "No intervention"], matrix):
        print(f"{row_label:>16}: " + "  ".join(f"{v:4.0%}" for v in row))
    print(f"Best place for DAS: input of block {SELECTED_LAYER}, position {SELECTED_POSITION}")

# %%

if MAIN:
    PLAY_LAYER, PLAY_POSITION = 6, "subject"
    play_fit = train_native_alignment(PLAY_LAYER, PLAY_POSITION, rank=1, seed=3, steps=120)
    play_logits = evaluate_native_pairs(
        dev_cache, dev_interventions, PLAY_LAYER, PLAY_POSITION, play_fit["basis"]
    )
    play_metric = native_metrics(play_logits, dev_interventions, dev_rows, name_ids, dev_cache.logits)
    whole_metric = lookup[PLAY_LAYER, PLAY_POSITION, "Whole donor"]["metrics"]
    fig, ax = plt.subplots(figsize=(6.5, 3.5), constrained_layout=True)
    ax.bar(
        ["No swap", "Whole vector", "Your place, seed 3"],
        [
            dev_noop["cross_changed"]["iia"],
            whole_metric["cross_changed"]["iia"],
            play_metric["cross_changed"]["iia"],
        ],
        color=["#8a9eb2", "#487d9b", "#bf4c28"],
    )
    ax.set(
        ylim=(0, 1),
        ylabel="Swap rate (development)",
        title=f"Block {PLAY_LAYER} input / {PLAY_POSITION}: a new training seed",
    )
    plt.show()

# %%

if MAIN:
    rank_fits, rank_results, rank_logits = {}, [], {}
    for rank in (1, 2, 4, 8):
        fit = train_native_alignment(SELECTED_LAYER, SELECTED_POSITION, rank=rank, seed=0, steps=240)
        logits = evaluate_native_pairs(
            dev_cache, dev_interventions, SELECTED_LAYER, SELECTED_POSITION, fit["basis"]
        )
        metrics = native_metrics(logits, dev_interventions, dev_rows, name_ids, dev_cache.logits)
        rank_fits[rank], rank_logits[rank] = fit, logits
        rank_results.append(dict(rank=rank, metrics=metrics))
    SELECTED_RANK = sorted(
        rank_results,
        key=lambda r: (
            -r["metrics"]["cross_changed"]["iia"],
            -r["metrics"]["cross_changed_target_probability"],
            r["rank"],
        ),
    )[0]["rank"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for ax, field, label in [
        (axes[0], "iia", "Swap rate (48 development pairs)"),
        (axes[1], "probability", "Mean probability of the name we want"),
    ]:
        values = [
            r["metrics"]["cross_changed"]["iia"]
            if field == "iia"
            else r["metrics"]["cross_changed_target_probability"]
            for r in rank_results
        ]
        baseline = (
            dev_noop["cross_changed"]["iia"]
            if field == "iia"
            else dev_noop["cross_changed_target_probability"]
        )
        ax.plot([r["rank"] for r in rank_results], values, "o-", color="#bf4c28", label="DAS / seed 0")
        ax.axhline(baseline, color="#8a9eb2", linestyle="--", label="No swap")
        ax.set(xlabel="Number of directions", ylabel=label, xticks=[1, 2, 4, 8], ylim=(0, 1))
        ax.legend()
    fig.suptitle("How many directions does the swap need?")
    plt.show()
    for r in rank_results:
        m = r["metrics"]
        print(f"{r['rank']} direction(s): swap rate {m['cross_changed']['iia']:.1%} "
              f"({round(m['cross_changed']['iia'] * m['cross_changed']['n'])}/{m['cross_changed']['n']}), "
              f"probability of the name we want {m['cross_changed_target_probability']:.2f}")
    print(f"Our choice: input of block {SELECTED_LAYER}, position {SELECTED_POSITION}, {SELECTED_RANK} directions")

# %%

if MAIN:
    assert (SELECTED_LAYER, SELECTED_POSITION, SELECTED_RANK) == (
        utils.FINAL_LAYER,
        utils.FINAL_POSITION,
        utils.FINAL_RANK,
    ), "Part 5 chose another place or another number of directions than the text below describes."
    final_fits, final_bases = {}, {}
    for seed in utils.FINAL_SEEDS:
        for shuffled in (False, True):
            name = ("Shuffled" if shuffled else "DAS") + f"/seed{seed}"
            fit = train_native_alignment(
                SELECTED_LAYER, SELECTED_POSITION, SELECTED_RANK, seed, utils.FINAL_STEPS, shuffled
            )
            final_fits[name] = fit
            final_bases[name] = fit["basis"]

    selected_activation = train_cache.activations(SELECTED_LAYER, SELECTED_POSITION)
    roles = t.tensor([row["role"] for row in train_rows])
    final_probe = fit_role_probe(selected_activation, roles)
    mean_direction = selected_activation[roles == 1].mean(0) - selected_activation[roles == 0].mean(0)
    final_bases["Role probe"] = final_probe["basis"]
    final_bases["Mean direction"] = (mean_direction / mean_direction.norm())[:, None]
    final_bases["No intervention"] = t.empty(768, 0)
    for seed in utils.RANDOM_SEEDS:
        final_bases[f"Random/seed{seed}"] = orthonormal_columns(
            t.randn(768, SELECTED_RANK, generator=t.Generator().manual_seed(seed))
        )

    final_rows = utils.prompt_rows("final")
    final_interventions = utils.interchange_pairs(final_rows)
    final_cache = capture_native(gpt2, tokenizer, final_rows, layers=(SELECTED_LAYER, 10))
    final_logits, final_metrics = {}, {}
    for name, basis in final_bases.items():
        logits = evaluate_native_pairs(final_cache, final_interventions, SELECTED_LAYER, SELECTED_POSITION, basis)
        final_logits[name] = logits
        final_metrics[name] = native_metrics(logits, final_interventions, final_rows, name_ids, final_cache.logits)
    assert weight_digest(gpt2) == native_weights_before
    assert all(parameter.grad is None for parameter in gpt2.parameters())

    def final_count(name, subgroup="cross_changed"):
        metric = final_metrics[name][subgroup]
        return round(metric["iia"] * metric["n"]), metric["n"]

    for name in ["No intervention", "Role probe", "Mean direction", "DAS/seed0", "DAS/seed1", "DAS/seed2"]:
        k, n = final_count(name)
        print(f"{name:>16}: GPT-2 says the name we want on {k} of {n} pairs")
    shuffled_counts = [final_count(f"Shuffled/seed{s}")[0] for s in utils.FINAL_SEEDS]
    random_counts = [final_count(f"Random/seed{s}")[0] for s in utils.RANDOM_SEEDS]
    print(f"  Shuffled roles: {', '.join(map(str, shuffled_counts))} of 96 (three seeds)")
    print(f"32 random draws: {min(random_counts)} to {max(random_counts)} of 96")

# %%

if MAIN:
    full = evaluate_native_pairs(final_cache, final_interventions, SELECTED_LAYER, SELECTED_POSITION, whole_donor=True)
    final_logits["Whole donor"] = full
    final_metrics["Whole donor"] = native_metrics(full, final_interventions, final_rows, name_ids, final_cache.logits)
    cf_indices = t.tensor([p["counterfactual"] for p in final_interventions])
    final_logits["Explicit counterfactual"] = final_cache.logits[cf_indices].cpu()
    final_metrics["Explicit counterfactual"] = native_metrics(
        final_cache.logits[cf_indices], final_interventions, final_rows, name_ids, final_cache.logits
    )
    for label, name in [("Copy the whole vector", "Whole donor"), ("GPT-2 on the rewritten prompt", "Explicit counterfactual")]:
        k, n = final_count(name)
        print(f"{label:>29}: {k} of {n}")

    groups = [
        ("No swap", ["No intervention"], "#8a9eb2"),
        ("Probe direction", ["Role probe"], "#487d9b"),
        ("Mean direction\n(as in 9.1)", ["Mean direction"], "#487d9b"),
        ("8 random\ndirections (32×)", [f"Random/seed{s}" for s in utils.RANDOM_SEEDS], "#8a9eb2"),
        ("DAS, shuffled\nroles (3 seeds)", [f"Shuffled/seed{s}" for s in utils.FINAL_SEEDS], "#8a9eb2"),
        ("DAS, 8 directions\n(3 seeds)", [f"DAS/seed{s}" for s in utils.FINAL_SEEDS], "#bf4c28"),
        ("Whole vector\n(768 numbers)", ["Whole donor"], "#487d9b"),
    ]
    fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
    hits, total = final_count("Explicit counterfactual")
    ax.axhline(hits / total, color="#182c3a", linestyle="--", linewidth=1.2,
               label=f"GPT-2 on the rewritten prompt ({hits}/{total})")
    ax.grid(False, axis="x")
    ax.legend(loc="upper left", fontsize=9, frameon=True, framealpha=1)
    for x, (label, names, color) in enumerate(groups):
        values = np.array([final_metrics[name]["cross_changed"]["iia"] for name in names])
        if len(values) > 3:
            ax.fill_between([x - 0.3, x + 0.3], values.min(), values.max(), color=color, alpha=0.3, linewidth=0)
        jitter = np.linspace(-0.12, 0.12, len(values)) if len(values) > 1 else np.zeros(1)
        ax.scatter(x + jitter, values, color=color, s=36 if len(values) <= 3 else 12, zorder=3)
        counts = [round(v * 96) for v in values]
        text = f"{min(counts)}-{max(counts)}" if len(values) > 3 else ", ".join(map(str, counts))
        ax.text(x, values.max() + 0.07, text, ha="center", fontsize=9, backgroundcolor="white")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=9)
    ax.set(
        ylim=(-0.03, 1.05),
        ylabel="Swap rate (96 final pairs)",
        title="How often does GPT-2 say the name we want? New sentences, new name pairs",
    )
    plt.show()

# %%

def right_both_ways(logits: t.Tensor, targets: t.Tensor) -> int:
    """Number of base prompts that get the wanted name from both of their sources."""
    right = logits.argmax(-1) == targets
    return int(right.reshape(-1, 2).all(1).sum())


if MAIN:
    tests.test_right_both_ways(right_both_ways)

# %%

if MAIN:
    cross = t.tensor([p["cross_name"] for p in final_interventions])
    changed_cross = cross & t.tensor([p["changed_role"] for p in final_interventions])
    final_targets = t.tensor([name_ids[p["target"]] for p in final_interventions])
    already_twice = []  # the cheat: always say the name that comes twice in the base prompt
    for p in final_interventions:
        row = final_rows[p["base"]]
        already_twice.append(name_ids[(row["a"], row["b"])[row["role"]]])
    final_logits["Cheat"] = t.nn.functional.one_hot(t.tensor(already_twice), gpt2.config.vocab_size).float()

    methods = [("No swap", "No intervention"), ("Probe direction", "Role probe"), ("8 random directions", "Random/seed700")]
    methods += [(f"DAS, shuffled roles, seed {s}", f"Shuffled/seed{s}") for s in utils.FINAL_SEEDS]
    methods += [("Mean direction", "Mean direction"), ("Whole vector", "Whole donor")]
    methods += [(f"DAS, 8 directions, seed {s}", f"DAS/seed{s}") for s in utils.FINAL_SEEDS]
    methods += [("GPT-2, prompts written out", "Explicit counterfactual"), ("The cheat", "Cheat")]
    swapped, both = [], []
    print(f"{'':>28}  other role   both ways   (of 96)")
    for label, name in methods:
        swapped.append(round(96 * interchange_accuracy(final_logits[name], final_targets, changed_cross)))
        both.append(right_both_ways(final_logits[name][cross], final_targets[cross]))
        print(f"{label:>28}  {swapped[-1]:>6}      {both[-1]:>6}")

    das_right = (final_logits["DAS/seed0"].argmax(-1) == final_targets)[changed_cross]
    whole_right = (final_logits["Whole donor"].argmax(-1) == final_targets)[changed_cross]
    print(f"\nOn the 96 pairs with the other role, DAS (seed 0) and the whole vector are both right on {int((das_right & whole_right).sum())}, "
          f"only DAS on {int((das_right & ~whole_right).sum())}, only the whole vector on {int((~das_right & whole_right).sum())}.")

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    rows = np.arange(len(methods))
    ax.barh(rows - 0.2, swapped, height=0.38, color="#c9d3dc", label="Right when the source has the other role")
    ax.barh(rows + 0.2, both, height=0.38, color="#bf4c28", label="Right with both sources")
    for y, (first, second) in enumerate(zip(swapped, both)):
        ax.text(first + 1, y - 0.2, str(first), va="center", fontsize=8)
        ax.text(second + 1, y + 0.2, str(second), va="center", fontsize=8)
    ax.set_yticks(rows, [label for label, _ in methods])
    ax.invert_yaxis()
    ax.grid(False, axis="y")
    ax.set(xlim=(0, 108), xlabel="Base prompts (of 96)", title="Two ways to count the same swaps")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2, frameon=False)
    plt.show()

# %%

if MAIN:
    changed_cross = t.tensor(
        [pair["cross_name"] and pair["changed_role"] for pair in final_interventions]
    )
    final_targets = t.tensor([name_ids[pair["target"]] for pair in final_interventions])
    base_template = t.tensor([final_rows[pair["base"]]["template"] for pair in final_interventions])
    base_seen = t.tensor(
        [final_rows[pair["base"]]["names_seen_in_training"] for pair in final_interventions]
    )
    subgroups = [
        ("Museum", changed_cross & (base_template == 0)),
        ("Restaurant", changed_cross & (base_template == 1)),
        ("Beach", changed_cross & (base_template == 2)),
        ("Both names known", changed_cross & base_seen),
        ("A new name in it", changed_cross & ~base_seen),
    ]
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    for offset, method, color in [
        (-0.2, "No intervention", "#8a9eb2"),
        (0, "Whole donor", "#487d9b"),
        (0.2, "DAS", "#bf4c28"),
    ]:
        names = [f"DAS/seed{seed}" for seed in (0, 1, 2)] if method == "DAS" else [method]
        values = np.array(
            [
                [interchange_accuracy(final_logits[name], final_targets, mask) for _, mask in subgroups]
                for name in names
            ]
        )
        average = values.mean(0)
        print(f"{method:>16}: " + ", ".join(
            f"{label} {lo:.0%}-{hi:.0%}" if lo != hi else f"{label} {lo:.0%}"
            for (label, _), lo, hi in zip(subgroups, values.min(0), values.max(0))))
        errors = np.stack([average - values.min(0), values.max(0) - average])
        ax.errorbar(
            np.arange(len(subgroups)) + offset,
            average,
            yerr=errors,
            fmt="o",
            capsize=4,
            color=color,
            label=method,
        )
    ax.set_xticks(
        range(len(subgroups)), [label + chr(10) + f"n={int(mask.sum())}" for label, mask in subgroups]
    )
    ax.set(
        ylim=(-0.04, 1.05),
        ylabel="Swap rate",
        title="The same swaps, split by sentence and by names",
    )
    ax.legend()
    plt.show()

# %%

if MAIN:
    PLAY_BASE_INDEX, PLAY_SOURCE_INDEX = 1, 4
    play_base, play_source = dev_rows[PLAY_BASE_INDEX], dev_rows[PLAY_SOURCE_INDEX]
    play_pair = dict(base=PLAY_BASE_INDEX, source=PLAY_SOURCE_INDEX)
    play_target = (play_base["a"], play_base["b"])[1 - play_source["role"]]
    play_distributions = {}
    for method, basis, whole in [
        ("DAS / seed 0", final_bases["DAS/seed0"], False),
        ("Whole vector", None, True),
        ("8 random directions", final_bases["Random/seed700"], False),
        ("No swap", final_bases["No intervention"], False),
    ]:
        play_distributions[method] = evaluate_native_pairs(
            dev_cache, [play_pair], SELECTED_LAYER, SELECTED_POSITION, basis, whole
        )[0].softmax(-1)
    play_names = list(
        dict.fromkeys([play_base["a"], play_base["b"], play_source["a"], play_source["b"]])
    )
    fig, ax = plt.subplots(figsize=(9, 3.7), constrained_layout=True)
    for method_index, (method, probabilities) in enumerate(play_distributions.items()):
        ax.bar(
            np.arange(len(play_names)) + (method_index - 1.5) * 0.18,
            [float(probabilities[name_ids[name]]) for name in play_names],
            width=0.18,
            label=method,
        )
    ax.set_xticks(range(len(play_names)), play_names)
    ax.set(
        ylabel="Probability of the next word", title=f"The name we want: {play_target}"
    )
    ax.legend(fontsize=8)
    plt.show()
    print("Base:", play_base["prompt"])
    print("Source:", play_source["prompt"])

# %%

my_answers = {
    "Q1a": "",  # "used", "copy", "both" or "neither"
    "Q1b": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",  # lowest to highest, using < or =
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
        "Q1a": Word("both", points=1, choices=("used", "copy", "both", "neither")),
        "Q1b": Interval("d", points=2),
        "Q2": Interval("e", points=3),
        "Q3": Interval("b", points=3),
        "Q4": Interval("c", points=4),
        "Q5": Ranking("E < D = W"),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {
        "Q1b": [0.0, 0.3, 0.6, 0.9],
        "Q2": [0.12, 0.27, 0.42, 0.54],
        "Q3": [0.30, 0.55, 0.70, 0.85],
        "Q4": [0.35, 0.65, 0.80, 0.95],
    }
    q, extra_seeds = {}, {}
    
    # Q1: the copy's direction turned 60 degrees towards the used direction
    copy_direction = math.cos(math.radians(60)) * rotation[:, 2] + math.sin(math.radians(60)) * rotation[:, 0]
    held = utils.organism_pairs(organism, repeats=64, seed=202, copy_direction=copy_direction)
    q1 = {}
    for probe_name, direction in [("used", rotation[:, :1]), ("copy", copy_direction[:, None])]:
        q1[probe_name] = evaluate_alignment(organism, held, direction)["changed_iia"]
    q1a = {(True, True): "both", (True, False): "used", (False, True): "copy", (False, False): "neither"}[
        (q1["used"] >= 0.95, q1["copy"] >= 0.95)
    ]
    changed_r = held["base_variables"][:, 0] != held["source_variables"][:, 0]
    after_copy_swap = subspace_interchange(held["base"], held["source"], copy_direction[:, None])
    # How far did the number that the model reads get? 1 = the source's value, 0 = no preference, below 0 = still the base's side
    q["Q1b"] = float(((after_copy_swap @ rotation[:, 0]) / (held["source"] @ rotation[:, 0]))[changed_r].mean())
    
    
    def final_pairs_iia(layer, basis, subgroup="cross_changed"):
        logits = evaluate_native_pairs(final_cache, final_interventions, layer, "end", basis)
        return native_metrics(logits, final_interventions, final_rows, name_ids, final_cache.logits)[subgroup]["iia"]
    
    
    def fit_on(layer, rank, seed, keep=None):
        """The final recipe's training, at any block input, on any subset of the training interventions."""
        keep = t.arange(len(train_targets)) if keep is None else keep
        base_rows, source_rows = train_base_indices[keep], train_source_indices[keep]
        activation = train_cache.activations(layer, "end")
    
        def tail(pair_indices, replacement):
            return continue_native(gpt2, train_cache, layer, base_rows[pair_indices], replacement, "end")
    
        return fit_minibatch_alignment(activation[base_rows], activation[source_rows], train_targets[keep].to(device), tail,
                                       rank=rank, seed=seed, steps=240, batch_size=16, learning_rate=0.01)
    
    
    first_template = t.tensor([i for i, pair in enumerate(train_interventions) if pair["base"] < 24])
    for name, layer, rank, keep in [("Q2", 9, 1, None), ("Q3", 10, 8, None), ("Q4", 9, 8, first_template)]:
        q[name] = final_pairs_iia(layer, fit_on(layer, rank, 0, keep)["basis"])
    
    q5 = {
        "D": float(np.mean([final_metrics[f"DAS/seed{s}"]["native_wrong_cross_changed"]["iia"] for s in utils.FINAL_SEEDS])),
        "W": final_metrics["Whole donor"]["native_wrong_cross_changed"]["iia"],
        "E": final_metrics["Explicit counterfactual"]["native_wrong_cross_changed"]["iia"],
    }
    
    print(f"Q1a: used-feature swap {q1['used']:.0%}, copy swap {q1['copy']:.0%} -> {q1a}")
    assert q1a == quiz.questions["Q1a"].key, "Q1a"
    for name, value in q.items():
        print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
        assert letter(value, EDGES[name]) == quiz.questions[name].key, name
    q5_order = Ranking.from_values(q5, eps=0.03)
    print("Q5:", {k: round(float(v), 3) for k, v in q5.items()}, "->", q5_order.key_text)
    assert q5_order.grade(quiz.questions["Q5"].key_text)[0] == q5_order.out_of, "Q5"
    
    das_mean = np.mean([final_metrics[f"DAS/seed{s}"]["cross_changed"]["iia"] for s in utils.FINAL_SEEDS])
    REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
        "Q1b": [("used direction", 1.0)],
        "Q2": [("8 directions", das_mean)],
        "Q3": [("block 9", das_mean)],
        "Q4": [("72 prompts", das_mean)],
    }
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.0), constrained_layout=True)
    for ax, (name, value) in zip(axes, q.items()):
        edges = EDGES[name]
        bounds = [0, *edges, 1]
        for edge in edges:
            ax.axvline(edge, ymin=0.32, color="#adb5bd", lw=0.8)
        for i in range(5):
            ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
        for label, ref in REFERENCE.get(name, []):
            ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
            ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="right" if ref == 1 else "center", fontsize=8,
                        color="#6c757d")
        ax.plot([value], [0.6], "o", color="#c1121f", ms=9, markeredgecolor="white")
        ax.set(title=f"{name}: {value:.2f} ({letter(value, edges)})", xlim=(-0.05, 1.05), ylim=(0, 1), yticks=[], xlabel="Distance covered" if name == "Q1b" else "Swap rate")
    ax = axes[4]
    for x, (label, value) in enumerate(sorted(q5.items(), key=lambda item: item[1])):
        ax.bar(x, value, color="#bf4c28" if label == "D" else "#487d9b")
        ax.text(x, value + 0.02, f"{value:.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(3), [label for label, _ in sorted(q5.items(), key=lambda item: item[1])])
    ax.set(ylim=(0, 1), ylabel="Swap rate", title=f"Q5 ({len(q5)} methods, {final_metrics['DAS/seed0']['native_wrong_cross_changed']['n']} pairs)")
    print("The written key matches these runs.")
    plt.show()

# %%

def boundary_mask(boundary: t.Tensor, width: int, temperature: float) -> t.Tensor:
    """Soft weight sigmoid((boundary - i - 0.5) / temperature) for each rotated coordinate i."""
    positions = t.arange(width, dtype=boundary.dtype, device=boundary.device)
    return t.sigmoid((boundary - positions - 0.5) / temperature)


if MAIN:
    tests.test_boundary_mask(boundary_mask)

# %%

def fit_boundless_alignment(
    base: t.Tensor,
    source: t.Tensor,
    targets: t.Tensor,
    continue_model: Callable[[t.Tensor, t.Tensor], t.Tensor],
    *,
    steps: int = 240,
    batch_size: int = 16,
    rotation_learning_rate: float = 1e-3,
    boundary_learning_rate: float = 0.5,
    boundary_init: float = 64.0,
    temperature_start: float = 50.0,
    temperature_end: float = 0.1,
    size_penalty: float = 10.0,
    seed: int = 0,
) -> dict:
    """Learn a full rotation and a soft boundary on how many rotated coordinates to swap."""
    width = base.shape[1]
    base, source = base.detach(), source.detach()
    generator = t.Generator().manual_seed(seed)
    with t.random.fork_rng():
        t.manual_seed(seed)
        rotation = t.nn.utils.parametrizations.orthogonal(t.nn.Linear(width, width, bias=False, dtype=base.dtype))
    rotation = rotation.to(base.device)
    boundary = t.nn.Parameter(t.tensor(float(boundary_init), dtype=base.dtype, device=base.device))
    optimizer = t.optim.Adam(
        [
            {"params": rotation.parameters(), "lr": rotation_learning_rate},
            {"params": [boundary], "lr": boundary_learning_rate},
        ]
    )
    temperatures = t.logspace(math.log10(temperature_start), math.log10(temperature_end), steps).tolist()
    history, order, offset = [], t.empty(0, dtype=t.long), 0
    for step in range(steps):
        if offset >= len(order):
            order = t.randperm(len(base), generator=generator)
            offset = 0
        indices = order[offset : offset + batch_size]
        offset += batch_size
        rotation_matrix = rotation.weight
        mask = boundary_mask(boundary, width, temperatures[step])
        swapped = (((source[indices] - base[indices]) @ rotation_matrix) * mask) @ rotation_matrix.T
        logits = continue_model(indices, base[indices] + swapped)
        loss = intervention_loss(logits, targets[indices]) + size_penalty * boundary / width
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with t.no_grad():
            boundary.clamp_(0.0, float(width))
        history.append(dict(step=step, loss=float(loss.detach()), boundary=float(boundary.detach()),
                            temperature=temperatures[step]))
    return dict(
        rotation=rotation.weight.detach().clone(),
        boundary=float(boundary.detach()),
        temperature=temperatures[-1],
        history=history,
    )

# %%

if MAIN:
    activation = train_cache.activations(SELECTED_LAYER, SELECTED_POSITION)

    def boundless_tail(pair_indices, replacement):
        return continue_native(
            gpt2, train_cache, SELECTED_LAYER, train_base_indices[pair_indices], replacement, SELECTED_POSITION
        )

    boundless = fit_boundless_alignment(
        activation[train_base_indices], activation[train_source_indices], train_targets.to(device), boundless_tail, seed=0
    )
    chosen_dimension = int((boundary_mask(t.tensor(boundless["boundary"]), 768, boundless["temperature"]) > 0.5).sum())
    # In float32 the parametrised rotation is only approximately orthogonal: re-orthonormalise the chosen columns
    boundless_basis = orthonormal_columns(boundless["rotation"][:, :chosen_dimension])
    boundless_logits = evaluate_native_pairs(
        final_cache, final_interventions, SELECTED_LAYER, SELECTED_POSITION, boundless_basis
    )
    boundless_metric = native_metrics(boundless_logits, final_interventions, final_rows, name_ids, final_cache.logits)
    k, n = round(boundless_metric["cross_changed"]["iia"] * 96), 96
    print(f"Boundless DAS chose {chosen_dimension} dimensions (boundary {boundless['boundary']:.2f}) and swapped {k} of {n} final pairs")
    fig, ax = plt.subplots(figsize=(7, 3.2), constrained_layout=True)
    ax.plot([h["boundary"] for h in boundless["history"]], color="#bf4c28")
    ax.set(xlabel="Update", ylabel="Learned boundary (dimensions)", yscale="log",
           title="Boundless DAS shrinks the swapped subspace as the temperature falls")
    plt.show()

# %%

def commutation_check(
    base: t.Tensor,
    source_r: t.Tensor,
    source_s: t.Tensor,
    basis_r: t.Tensor,
    basis_s: t.Tensor,
    readout: t.Tensor,
    targets: t.Tensor,
) -> dict:
    """Compare swapping R then S with swapping S then R."""
    r_first = subspace_interchange(subspace_interchange(base, source_r, basis_r), source_s, basis_s)
    s_first = subspace_interchange(subspace_interchange(base, source_s, basis_s), source_r, basis_r)
    r_answers, s_answers = (r_first @ readout).argmax(-1), (s_first @ readout).argmax(-1)
    return dict(
        max_activation_gap=float((r_first - s_first).abs().max()),
        same_answer=float((r_answers == s_answers).double().mean()),
        r_first_iia=float((r_answers == targets).double().mean()),
        overlap=float((basis_r.T @ basis_s).abs().max()),
    )


if MAIN:
    tests.test_commutation_check(commutation_check)

# %%

if MAIN:
    side_targets = high_level_output(
        high_level_interchange(train["base_variables"], train["source_variables"], (1,))
    )
    side_fit = fit_alignment(
        train["base"], train["source"], side_targets, lambda h: h @ organism["readout"], rank=1, steps=300, seed=0
    )
    second = utils.organism_pairs(organism, repeats=64, seed=303)  # a second set of sources, for S
    shuffle = t.randperm(len(second["source"]), generator=t.Generator().manual_seed(7))
    source_s, source_s_variables = second["source"][shuffle], second["source_variables"][shuffle]
    double_targets = high_level_output(t.stack([heldout["source_variables"][:, 0], source_s_variables[:, 1]], -1))
    for label, basis_r, basis_s in [
        ("Known coordinates", rotation[:, :1], rotation[:, 1:2]),
        ("Learned DAS (seed 0)", bases["DAS/seed0"], side_fit["basis"]),
    ]:
        report = commutation_check(
            heldout["base"], heldout["source"], source_s, basis_r, basis_s, organism["readout"], double_targets
        )
        print(
            f"{label:>22}: |cos| between the subspaces {report['overlap']:.3f}, largest activation gap "
            f"{report['max_activation_gap']:.3f}, same answer in both orders {report['same_answer']:.1%}, "
            f"IIA {report['r_first_iia']:.1%}"
        )

# %%

from fractions import Fraction


def update_belief(prior: tuple[Fraction, ...], likelihood: tuple[int | Fraction, ...]) -> tuple[Fraction, ...]:
    """Return exact probabilities after conditioning on one observation."""
    if len(prior) != len(likelihood) or sum(prior) != 1:
        raise ValueError("Give one weight per class and a prior that sums to one.")
    if any(value < 0 for value in (*prior, *likelihood)):
        raise ValueError("Probabilities and weights must be nonnegative.")
    mass = tuple(Fraction(p) * weight for p, weight in zip(prior, likelihood))
    total = sum(mass)
    if total == 0:
        raise ValueError("The conditioning event is impossible under the prior.")
    return tuple(value / total for value in mass)


if MAIN:
    tests.test_update_belief(update_belief)

# %%

if MAIN:
    def belief_winners(posterior):
        return "=".join(label for label, p in zip("ABC", posterior) if p == max(posterior))

    def winning_pair(priors, weights):
        return " / ".join(belief_winners(update_belief(p, weights)) for p in priors)

    pairs = [
        ("Either rival", ((60, 30, 10), (60, 10, 30)), (1, 3, 3)),
        ("Evidence for B", ((60, 35, 5), (60, 5, 35)), (1, 3, 1)),
        ("Same ordering", ((66, 24, 10), (66, 20, 14)), (1, 3, 1)),
    ]
    b_second = tuple(Fraction(percent, 100) for percent in (60, 35, 5))
    c_second = (b_second[0], b_second[2], b_second[1])
    print(f"{'Pair':16} {'Full state':11} {'A + confidence':16} {'Rank bit':9} Full output")
    for name, percentages, weights in pairs:
        priors = [tuple(Fraction(p, 100) for p in row) for row in percentages]
        pooled = [(a, (1 - a) / 2, (1 - a) / 2) for a, _, _ in priors]
        rank_only = [b_second if b > c else c_second for _, b, c in priors]
        full_output = priors  # The toy emits its full pre-update probabilities.
        print(
            f"{name:16} {winning_pair(priors, weights):11} {winning_pair(pooled, weights):16} "
            f"{winning_pair(rank_only, weights):9} {winning_pair(full_output, weights)}"
        )

# %%

if MAIN:
    cue_prior = (Fraction(3, 5), Fraction(1, 5), Fraction(1, 5))
    cue_weights = ((2, 3, 1), (2, 1, 3))
    shared_weights = (1, 3, 3)
    style = Fraction(1, 5)
    base = (update_belief(cue_prior, cue_weights[0]), (style, 0))
    donor = (update_belief(cue_prior, cue_weights[0]), (0, style))
    a, b, c = base[0]
    edits = {
        "Original": base,
        "Same-belief donor": (donor[0], base[1]),
        "Style sham": (base[0], donor[1]),
        "Swap B and C": ((a, c, b), base[1]),
    }
    print(f"{'Edit':19} Before  After  B:C odds after")
    for label, (belief, _style) in edits.items():
        after = update_belief(belief, shared_weights)  # The reader uses only the belief coordinates.
        print(f"{label:19} {belief_winners(belief):7} {belief_winners(after):6} {after[1] / after[2]}")
    def read_from_cue(cue):
        belief = update_belief(cue_prior, cue)
        return belief_winners(update_belief(belief, shared_weights))

    print("Cue reconstruction ", " / ".join(read_from_cue(cue) for cue in cue_weights))

# %%
