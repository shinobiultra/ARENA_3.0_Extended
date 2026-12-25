"""Train a sparse autoencoder and follow its claims across W16–20."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

DIM = 10
ROWS_PER_DOCUMENT = 4
DICTIONARY_SEED = 11
DONOR_SEED = 5
SETTINGS = ((8, 1), (16, 1), (8, 3), (16, 3))
LABEL_BUDGET = 32
RIDGE = 0.1


@dataclass(frozen=True)
class Corpus:
    state: Array
    relation: BoolArray
    mug: BoolArray
    strength: Array
    topic: IntArray
    document: IntArray


@dataclass(frozen=True)
class Donor:
    basis: Array

    def logits(self, state: Array) -> Array:
        """A frozen binary head that reads only the quiet relation coordinate."""
        return 12 * (state @ self.basis[:, 1] - 0.12)


def new_donor(seed: int) -> Donor:
    matrix = np.random.default_rng(seed).standard_normal((DIM, DIM))
    return Donor(np.linalg.qr(matrix)[0])


def corpus(donor: Donor, seed: int, documents: int, *, shifted: bool = False) -> Corpus:
    """Four related examples per document and two balanced relation classes."""
    rng = np.random.default_rng(seed)
    n = documents * ROWS_PER_DOCUMENT
    document = np.repeat(np.arange(documents), ROWS_PER_DOCUMENT)
    topic = np.full(n, 2) if shifted else document % 2
    relation = np.tile([False, True, True, False], documents)
    mug = relation ^ (rng.random(n) > (0.10 if shifted else 0.90))
    strength = rng.uniform(0.65, 1.35, n)
    coordinates = rng.normal(0.0, 0.10, (n, DIM))
    coordinates[:, 0] = (2 * mug - 1) * (2.1 + 0.65 * strength) + rng.normal(0, 0.32, n)
    coordinates[:, 1] = 0.24 * strength * relation + rng.normal(0, 0.11, n)

    # A document-wide nuisance and per-row background activations compete for code space.
    coordinates[:, 2] += rng.normal(0.0, 0.9, documents)[document]
    for axis in range(3, DIM):
        coordinates[:, axis] += rng.uniform(0.8, 1.5, n) * (rng.random(n) < 0.19)
    return Corpus(coordinates @ donor.basis.T, relation, mug, strength, topic, document)


def topk(values: Array, k: int) -> Array:
    """Keep the largest positive preactivations in each row."""
    if not 1 <= k <= values.shape[1]:
        raise ValueError("k must be between one and the number of encoder features")
    indices = np.argpartition(values, -k, axis=1)[:, -k:]
    code = np.zeros_like(values)
    np.put_along_axis(code, indices, np.maximum(np.take_along_axis(values, indices, 1), 0), 1)
    return code


@dataclass(frozen=True)
class Dictionary:
    center: Array
    encoder: Array
    bias: Array
    atoms: Array
    k: int

    def encode(self, states: Array) -> Array:
        return topk((states - self.center) @ self.encoder + self.bias, self.k)

    def decode(self, code: Array) -> Array:
        return self.center + code @ self.atoms


def unit_rows(matrix: Array) -> Array:
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def fit_dictionary(states: Array, width: int, k: int, seed: int, *, steps: int = 550) -> Dictionary:
    """Train a TopK SAE with batch SGD and projected unit-norm decoder rows."""
    rng = np.random.default_rng(seed)
    center = states.mean(axis=0)
    centered = states - center
    atoms = unit_rows(rng.normal(size=(width, states.shape[1])))
    encoder = atoms.T.copy()
    bias = np.zeros(width)
    for step in range(steps):
        group = centered[rng.integers(len(centered), size=96)]
        code = topk(group @ encoder + bias, k)
        error = (code @ atoms - group) / len(group)
        code_grad = (error @ atoms.T) * (code > 0)
        rate = 0.08 if step < steps // 2 else 0.03
        atoms = unit_rows(atoms - rate * (code.T @ error))
        encoder -= rate * (group.T @ code_grad)
        bias -= rate * code_grad.sum(axis=0)
    return Dictionary(center, encoder, bias, atoms, k)


def bernoulli_kl(reference: Array, prediction: Array) -> Array:
    """Compute KL from a Bernoulli donor head to the corresponding replacement."""
    probability = np.exp(-np.logaddexp(0.0, -reference))
    return (
        np.logaddexp(0.0, prediction)
        - np.logaddexp(0.0, reference)
        - probability * (prediction - reference)
    )


def metrics(
    source: Donor, corpus: Corpus, code: Array, reconstructed: Array
) -> tuple[float, int, float, Array, float, float]:
    original = source.logits(corpus.state)
    replacement = source.logits(reconstructed)
    return (
        float((code > 0).sum(axis=1).mean()),
        int((code.max(axis=0) == 0).sum()),
        float(np.square(corpus.state - reconstructed).sum(axis=1).mean()),
        bernoulli_kl(original, replacement),
        float(((original >= 0) != (replacement >= 0)).mean()),
        float((replacement[corpus.relation] >= 0).mean()),
    )


def document_interval(values: Array, docs: IntArray) -> tuple[float, float]:
    """Resample whole documents after differencing paired scores within each row."""
    _, inverse = np.unique(docs, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(59)
    samples = rng.integers(len(sums), size=(1000, len(sums)))
    means = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def match_atoms(left: Array, right: Array, threshold: float = 0.80) -> list[tuple[int, int]]:
    """Greedily take the greatest available cosine at or above the cutoff."""
    similarities = unit_rows(left) @ unit_rows(right).T
    pairs = []
    for _ in range(min(similarities.shape)):
        i, j = np.unravel_index(similarities.argmax(), similarities.shape)
        if similarities[i, j] < threshold:
            break
        pairs.append((int(i), int(j)))
        similarities[i, :] = -np.inf
        similarities[:, j] = -np.inf
    return pairs


def match_summary(
    donor: Donor, left: Dictionary, right: Dictionary, sample: Corpus, control: Array
) -> None:
    pairs = match_atoms(left.atoms, right.atoms)
    left_code, right_code = left.encode(sample.state), right.encode(sample.state)
    left_effect = 12 * (left.atoms @ donor.basis[:, 1])
    right_effect = 12 * (right.atoms @ donor.basis[:, 1])
    orphan = sorted(set(range(len(right.atoms))) - {j for _, j in pairs})
    unmatched = np.abs(right_code[:, orphan]).sum() / np.abs(right_code).sum()
    print(
        f"  matches={len(pairs)}/{len(left.atoms)}; unmatched candidate activation mass={unmatched:.1%}"
    )
    print("  reference fit 11 and candidate fit 29 | actual measurements on ID examples")
    print("  pairs    cosine   firing Jaccard   top-20 overlap   mean abs ablation gap (logit)")
    for i, j in pairs:
        a, b = left_code[:, i], right_code[:, j]
        af, bf = a > 0, b > 0
        union = (af | bf).sum()
        firing = (af & bf).sum() / union if union else float("nan")
        left_top = set(np.argpartition(-a, 19)[:20]) if af.sum() >= 20 else set()
        right_top = set(np.argpartition(-b, 19)[:20]) if bf.sum() >= 20 else set()
        overlap = len(left_top & right_top) / 20 if left_top and right_top else float("nan")
        gap = np.abs(a * left_effect[i] - b * right_effect[j]).mean()
        print(
            f"  {i:2} ↔ {j:<2}  {left.atoms[i] @ right.atoms[j]:7.3f} {firing:14.3f} {overlap:16.3f} {gap:24.3f}"
        )
    # Unit norm gives equal-norm additions. Report magnitudes so sign cancellation cannot hide an edit.
    print(
        f"  mean |one-unit logit shift| atoms={np.abs(right_effect).mean():.3f}, "
        f"random={np.abs(12 * control @ donor.basis[:, 1]).mean():.3f}, zero=0.000"
    )


def probe_features(
    train: Corpus, states: Array, dictionary: Dictionary, random_map: Array, pca: Array
) -> dict[str, Array]:
    centered = states - train.state.mean(axis=0)
    return {
        "raw": centered,
        "PCA": centered @ pca,
        "random": centered @ random_map,
        "SAE": dictionary.encode(states),
    }


def ridge_score(train: Array, labels: BoolArray, sample: Array) -> Array:
    center = train.mean(axis=0)
    # No per-feature rescaling: the shared ridge penalty retains the training geometry.
    x = train - center
    targets = 2 * labels.astype(float) - 1
    weights = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ targets)
    return (sample - center) @ weights + targets.mean()


def probe_comparison(train: Corpus, id_test: Corpus, shift: Corpus, dictionary: Dictionary) -> None:
    rank = len(dictionary.atoms)
    centered = train.state - train.state.mean(0)
    pca = np.linalg.svd(centered, full_matrices=False)[2][:rank].T
    random_map = np.linalg.qr(np.random.default_rng(47).normal(size=(DIM, rank)))[0]
    assert pca.shape == random_map.shape == (DIM, rank)
    print(
        f"  labels={LABEL_BUDGET}, PCA/random/SAE width={rank}, raw width={DIM}, λ={RIDGE}, threshold=0"
    )
    fit = probe_features(train, train.state[:LABEL_BUDGET], dictionary, random_map, pca)
    id_features = probe_features(train, id_test.state, dictionary, random_map, pca)
    shift_features = probe_features(train, shift.state, dictionary, random_map, pca)
    y = train.relation[:LABEL_BUDGET]
    outcomes = {}
    print("  probe      topic 0 (n)      topic 1 (n)      topic 2 (n)")
    for name in fit:
        correct_id = (ridge_score(fit[name], y, id_features[name]) >= 0) == id_test.relation
        correct_shift = (ridge_score(fit[name], y, shift_features[name]) >= 0) == shift.relation
        outcomes[name] = correct_shift
        groups = [correct_id[id_test.topic == t] for t in (0, 1)] + [correct_shift]
        print(
            f"  {name:<6}  "
            + "  ".join(f"{group.sum():3}/{len(group):<3} {group.mean():6.1%}" for group in groups)
        )
    delta = outcomes["SAE"].astype(float) - outcomes["raw"]
    low, high = document_interval(delta, shift.document)
    print(
        f"  topic 2 SAE − raw: {delta.mean():+.1%} (paired document interval {low:+.1%} to {high:+.1%})"
    )


def describe_feature(dictionary: Dictionary, dev: Corpus, holdout: Corpus) -> None:
    dev_code = dictionary.encode(dev.state)
    # Name an atom using validation only, then freeze the atom and the high-activation cutoff.
    contrast = dev_code[dev.mug].mean(0) - dev_code[~dev.mug].mean(0)
    atom = int(contrast.argmax())
    observed_dev = dev_code[:, atom]
    actual = dictionary.encode(holdout.state)[:, atom]
    cutoff = float(np.quantile(observed_dev, 0.75))
    high = actual > cutoff
    print(f"  nominated atom {atom}, high iff activation > validation P75={cutoff:.3f}")
    print("  rule           TP   FP   FN   TN   pooled MAE   macro cell MAE")
    for name, dev_flag, test_flag, graded in [
        ("relation", dev.relation, holdout.relation, False),
        ("noun", dev.mug, holdout.mug, False),
        ("noun+strength", dev.mug, holdout.mug, True),
    ]:
        # Fit an activation-unit prediction with a separate intercept for each group.
        design = np.column_stack((~dev_flag, dev_flag))
        sample_design = np.column_stack((~test_flag, test_flag))
        if graded:
            design = np.column_stack((design, dev_flag * dev.strength))
            sample_design = np.column_stack((sample_design, test_flag * holdout.strength))
        estimate = np.maximum(
            0, sample_design @ np.linalg.lstsq(design, observed_dev, rcond=None)[0]
        )
        predicted = estimate > cutoff
        counts = (
            (predicted & high).sum(),
            (predicted & ~high).sum(),
            (~predicted & high).sum(),
            (~predicted & ~high).sum(),
        )
        err = np.abs(actual - estimate)
        cells = [
            (holdout.mug == mug) & (holdout.relation == on)
            for mug in (False, True)
            for on in (False, True)
        ]
        print(
            f"  {name:<13} {' '.join(f'{count:4d}' for count in counts)} {err.mean():12.3f} {np.mean([err[cell].mean() for cell in cells]):16.3f}"
        )
    for mug, on in [(True, False), (False, True), (True, True), (False, False)]:
        group = (holdout.mug == mug) & (holdout.relation == on)
        print(
            f"  {'mug' if mug else 'bowl'} {'on' if on else 'beside'}: "
            f"high={high[group].sum()}/{group.sum()}, mean={actual[group].mean():.3f}"
        )


def write_frontier(rows: list[tuple[int, float, float, float]], path: Path) -> None:
    """Draw two aligned panels from the four measured settings."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7.1, 3.6), layout="constrained")
    FigureCanvasAgg(figure)
    mse_axis, kl_axis = figure.subplots(1, 2, sharex=True)
    for width, color, shape in ((8, "#075985", "o"), (16, "#9a3412", "D")):
        subset = [(active, mse, kl) for w, active, mse, kl in rows if w == width]
        active, mse, kl = zip(*subset, strict=True)
        for axis, values in ((mse_axis, mse), (kl_axis, kl)):
            axis.plot(active, values, color=color, marker=shape, label=f"Width {width}", alpha=0.9)
    for axis, metric, index in (
        (mse_axis, "Squared distance / row", 2),
        (kl_axis, "Donor KL / row (nats)", 3),
    ):
        axis.set(
            xlabel="Mean active coefficients",
            ylabel=metric,
            xticks=[1, 2, 3],
            ylim=(0, 1.12 * max(row[index] for row in rows)),
        )
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    mse_axis.set_title("State reconstruction", loc="left")
    kl_axis.set_title("Downstream fidelity", loc="left")
    kl_axis.legend(frameon=False, loc="lower right")
    figure.suptitle("Four dictionaries on the same 72 test documents", weight="bold")
    figure.savefig(path, dpi=160)


def run(weeks: set[str], *, plot: Path | None = None) -> None:
    donor = new_donor(DONOR_SEED)
    train = corpus(donor, 101, 192)
    dev = corpus(donor, 102, 48)
    sample = corpus(donor, 103, 72)
    shift = corpus(donor, 104, 96, shifted=True)
    narrow = fit_dictionary(train.state, *SETTINGS[0], DICTIONARY_SEED)

    if "W16" in weeks:
        print("W16 | Reconstruct the frozen donor")
        code = narrow.encode(sample.state)
        rec = narrow.decode(code)
        centered = train.state - narrow.center
        first = np.linalg.svd(centered, full_matrices=False)[2][0]
        principal_code = (sample.state - narrow.center) @ first
        pca = narrow.center + principal_code[:, None] * first
        for name, zs, xhat in [
            ("SAE 8×1", code, rec),
            ("PCA rank 1", np.abs(principal_code[:, None]), pca),
            ("SAE + original residual", code, rec + (sample.state - rec)),
        ]:
            active, dead, mse, kl, flips, recall = metrics(donor, sample, zs, xhat)
            print(
                f"  {name:<23} active={active:.2f} dead={dead} MSE={mse:.3f} KL={kl.mean():.3f} "
                f"flips={flips:.1%} relation recall={recall:.1%}"
            )
        changed = np.flatnonzero((donor.logits(rec) >= 0) != (donor.logits(sample.state) >= 0))
        if len(changed):
            first = int(changed[0])
            print(
                f"  first flip: row {first}, document {sample.document[first]}, "
                f"donor={donor.logits(sample.state)[first]:+.3f}, reconstruction={donor.logits(rec)[first]:+.3f}, "
                f"residual={donor.logits(sample.state)[first] - donor.logits(rec)[first]:+.3f}"
            )
    if "W17" in weeks:
        print("W17 | Compare width and active count on the same ID documents")
        all_kl = {}
        frontier = []
        for width, k in SETTINGS:
            model = (
                narrow
                if (width, k) == SETTINGS[0]
                else fit_dictionary(train.state, width, k, DICTIONARY_SEED)
            )
            code = model.encode(sample.state)
            active, dead, mse, kl, flips, recall = metrics(donor, sample, code, model.decode(code))
            all_kl[(width, k)] = kl
            frontier.append((width, active, mse, float(kl.mean())))
            print(
                f"  width={width:2} k={k}: active={active:.2f} dead={dead:2} MSE={mse:.3f} KL={kl.mean():.3f} "
                f"flips={flips:.1%} relation recall={recall:.1%}"
            )
        delta = all_kl[(16, 1)] - all_kl[(8, 1)]
        low, high = document_interval(delta, sample.document)
        print(
            f"  wider − narrow at k=1: {delta.mean():+.3f} nats (paired document interval {low:+.3f} to {high:+.3f})"
        )
        if plot is not None:
            write_frontier(frontier, plot)
    if "W18" in weeks:
        print("W18 | Match one-to-one without forcing a partner")
        other = fit_dictionary(train.state, *SETTINGS[0], 29)
        random_atoms = unit_rows(np.random.default_rng(31).normal(size=(len(narrow.atoms), DIM)))
        print(
            f"  self={len(match_atoms(narrow.atoms, narrow.atoms))}, random={len(match_atoms(narrow.atoms, random_atoms))}"
        )
        match_summary(donor, narrow, other, sample, random_atoms)
        rotated = new_donor(17)
        rotated_train = corpus(rotated, 101, 192)
        rotated_test = corpus(rotated, 103, 72)
        rotated_fit = fit_dictionary(rotated_train.state, *SETTINGS[0], DICTIONARY_SEED)
        aligned = rotated_fit.atoms @ rotated.basis @ donor.basis.T
        basis_change = donor.basis @ rotated.basis.T
        sent_and_returned = narrow.atoms @ basis_change @ basis_change.T
        print(
            f"  rotation-only positive control: restored matches={len(match_atoms(narrow.atoms, sent_and_returned))}"
        )
        difference = np.max(np.abs(donor.logits(sample.state) - rotated.logits(rotated_test.state)))
        print(
            f"  new donor basis: matches raw={len(match_atoms(narrow.atoms, rotated_fit.atoms))}, "
            f"aligned={len(match_atoms(narrow.atoms, aligned))}, max raw donor logit difference={difference:.1e}"
        )
    if "W19" in weeks:
        print("W19 | Use the same labels across probes and freeze them before the shift")
        probe_comparison(train, sample, shift, narrow)
        donor_correct = ((donor.logits(shift.state) >= 0) == shift.relation).sum()
        print(
            f"  topic 2 frozen donor: {donor_correct}/{len(shift.relation)}; always on: {shift.relation.sum()}/{len(shift.relation)}"
        )
    if "W20" in weeks:
        print("W20 | Test explanations on lexical decoys")
        describe_feature(narrow, dev, shift)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week", nargs="+", choices=[f"W{week}" for week in range(16, 21)])
    parser.add_argument(
        "--plot", type=Path, help="optionally save the W17 figure (requires Matplotlib)"
    )
    args = parser.parse_args()
    weeks = set(args.week or [f"W{week}" for week in range(16, 21)])
    if args.plot:
        weeks.add("W17")
    run(weeks, plot=args.plot)


if __name__ == "__main__":
    main()
