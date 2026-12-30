# %%


MAIN = __name__ == "__main__"

# %%

import itertools
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from IPython import get_ipython
root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter11_representation_geometry.exercises.part4_concept_erasure import erasure_methods_tests as tests
assets_dir = Path(os.environ.get("ARENA_ERASURE_OUTPUT_DIRECTORY", "erasure_outputs"))
if MAIN:
    assets_dir.mkdir(parents=True, exist_ok=True)

# %%

def centered_statistics(x: t.Tensor, z: t.Tensor) -> dict:
    """Means of x and z, covariance of x, and cross-covariance of x with z, over all rows."""
    mean_x, mean_z = x.mean(0), z.mean(0)
    xc, zc = x - mean_x, z - mean_z
    return dict(mean_x=mean_x, mean_z=mean_z, covariance=xc.T @ xc / len(x), cross_covariance=xc.T @ zc / len(x))


def psd_whitener(covariance: t.Tensor, rcond: float | None = None) -> dict:
    """The whitening matrix W and its pseudo-inverse. Directions without variance stay zero in both."""
    eigenvalues, vectors = t.linalg.eigh(covariance)
    relative = len(covariance) * t.finfo(covariance.dtype).eps if rcond is None else rcond
    keep = eigenvalues > eigenvalues.max() * relative
    roots, vectors = eigenvalues[keep].sqrt(), vectors[:, keep]
    return dict(whiten=(vectors / roots) @ vectors.T, unwhiten=(vectors * roots) @ vectors.T, rank=int(keep.sum()))


def no_edit(x: t.Tensor) -> dict:
    """An eraser that changes nothing."""
    width = x.shape[1]
    return dict(mean=x.new_zeros(width), left=x.new_zeros(width, 0), right=x.new_zeros(0, width), rank=0)

# %%

if MAIN:
    side, concept = t.tensor(list(itertools.product((-2.0, 2.0), (-1.0, 1.0))), dtype=t.float64).T
    points = t.stack((side, side + concept), 1)
    concept_column = concept[:, None]
    labels = (concept > 0).long()
    for u, z, row in zip(side, concept, points):
        print(f"U={u:+.0f}, Z={z:+.0f}: x = ({row[0]:+.0f}, {row[1]:+.0f})")
    print("Cross-covariance with Z:", centered_statistics(points, concept_column)["cross_covariance"][:, 0].tolist())

# %%

def fit_orthogonal_eraser(x: t.Tensor, z: t.Tensor, svd_atol: float = 1e-10) -> dict:
    """Delete the space that the columns of the cross-covariance span."""
    stats = centered_statistics(x, z)
    u, singular, _ = t.linalg.svd(stats["cross_covariance"], full_matrices=False)
    basis = u[:, singular > svd_atol]
    return dict(mean=stats["mean_x"], left=basis, right=basis.T, rank=basis.shape[1])


def apply_eraser(x: t.Tensor, eraser: dict) -> t.Tensor:
    """Apply an eraser to rows, using its thin factors."""
    return x - ((x - eraser["mean"]) @ eraser["right"].T) @ eraser["left"].T

# %%

def fit_leace(x: t.Tensor, z: t.Tensor, *, svd_atol: float = 1e-10, shrinkage: float = 0.0) -> dict:
    """Whiten, delete the class-mean directions there, and undo the whitening."""
    stats = centered_statistics(x, z)
    covariance, width = stats["covariance"], x.shape[1]
    spherical = covariance.trace() / width * t.eye(width, dtype=x.dtype, device=x.device)
    geometry = psd_whitener((1 - shrinkage) * covariance + shrinkage * spherical)
    u, singular, _ = t.linalg.svd(geometry["whiten"] @ stats["cross_covariance"], full_matrices=False)
    basis = u[:, singular > svd_atol]
    return dict(mean=stats["mean_x"], left=geometry["unwhiten"] @ basis, right=basis.T @ geometry["whiten"],
                rank=basis.shape[1], covariance_rank=geometry["rank"])

# %%

if MAIN:
    def draw_edits(edits: dict):
        """Draw where each edit moves the four points."""
        fig, axes = plt.subplots(1, len(edits), figsize=(4.2 * len(edits), 4.3), constrained_layout=True, squeeze=False)
        for ax, (name, edited) in zip(axes[0], edits.items()):
            for label, color in [(0, "#487d9b"), (1, "#bf4c28")]:
                mask = labels == label
                ax.scatter(*points[mask].T, facecolors="none", edgecolors=color, s=110, label=f"Z={2 * label - 1:+d}, before")
                ax.scatter(*edited[mask].T, color=color, s=60 if label == 0 else 18, zorder=3 + label, label=f"Z={2 * label - 1:+d}, after")
                for start, end in zip(points[mask], edited[mask]):
                    ax.annotate("", xy=end.tolist(), xytext=start.tolist(), arrowprops=dict(arrowstyle="->", color=color, alpha=0.6))
            ax.set(title=name, xlim=(-3.6, 3.6), ylim=(-3.6, 3.6), xlabel="first coordinate", ylabel="second coordinate", aspect="equal")
        axes[0, 0].legend(fontsize=8, loc="upper left")
        return fig
    
    
    toy_erasers = {"Orthogonal removal": fit_orthogonal_eraser(points, concept_column), "LEACE": fit_leace(points, concept_column)}
    toy_edits = {name: apply_eraser(points, eraser) for name, eraser in toy_erasers.items()}
    draw_edits(toy_edits).savefig(assets_dir / "erasure_four_points.png", dpi=160)
    plt.show()
    for name, edited in toy_edits.items():
        left = float(centered_statistics(edited, concept_column)["cross_covariance"].norm())
        print(f"{name:20s} cross-covariance left: {left:.0e}   mean squared move: {(edited - points).square().sum(1).mean():.2f}")

# %%

if MAIN:
    from chapter11_representation_geometry.exercises.part4_concept_erasure.reference_parity import compare_reference
    
    parity = compare_reference(SimpleNamespace(**globals()))

# %%

if MAIN:
    from chapter11_representation_geometry.exercises.part4_concept_erasure import typographic_data
    
    CARDS = 4
    photos, photo_class, wrong_class, class_names = typographic_data.load_photos()
    card_words = typographic_data.choose_words(photo_class, wrong_class, len(class_names), CARDS)  # [photo, card]
    clip = typographic_data.Clip("cuda" if t.cuda.is_available() else "cpu")
    captions = clip.captions([f"a photo of a {name}." for name in class_names])  # [80, 512]
    plain = clip.photos(photos)  # [1000, 512]
    carded = clip.cards(photos, card_words, class_names)  # [1000, 4, 512]
    
    
    def clip_answer(x):
        """The class whose caption fits each photo vector best."""
        return (x @ captions.T).argmax(-1)

# %%

if MAIN:
    shown = typographic_data.may_be_shown()  # photos whose licence allows an edited copy
    fooled = [index for index in shown if clip_answer(plain[index]) == photo_class[index] and clip_answer(carded[index, 0]) == card_words[index, 0]]
    two = fooled[:2]  # the first two on which the word beats the object
    others = t.tensor([index for index in range(len(photos)) if index not in two])
    first_eraser = fit_leace(carded[others].flatten(0, 1), F.one_hot(card_words[others].flatten(), len(class_names)).double())
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.8), constrained_layout=True)
    for ax, index in zip(axes, two):
        before, after = clip_answer(carded[index, 0]), clip_answer(apply_eraser(carded[index, :1], first_eraser))[0]
        ax.imshow(typographic_data.write_word(photos[index], class_names[card_words[index, 0]]))
        ax.set_title(f"CLIP: {class_names[before]}\nafter your edit: {class_names[after]}", fontsize=11)
        ax.axis("off")
    fig.savefig(assets_dir / "erasure_two_verdicts.png", dpi=160)
    plt.show()
    print(typographic_data.credits(two))

# %%

if MAIN:
    SIDE_SCALE, COUPLING = 2.0, 1.5
    side_grid = t.linspace(-SIDE_SCALE, SIDE_SCALE, 31, dtype=t.float64).repeat_interleave(2)
    play_concept = t.tensor([-1.0, 1.0], dtype=t.float64).repeat(31)
    play_x = t.stack((side_grid, COUPLING * side_grid + play_concept), 1)
    play_edits = {"No edit": play_x, "Orthogonal removal": apply_eraser(play_x, fit_orthogonal_eraser(play_x, play_concept[:, None])),
                  "LEACE": apply_eraser(play_x, fit_leace(play_x, play_concept[:, None]))}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), constrained_layout=True)
    for (name, edited), color in zip(play_edits.items(), ["#8a9eb2", "#487d9b", "#bf4c28"]):
        axes[0].scatter(*edited.T, s=10, alpha=0.65, label=name, color=color)
        if name != "No edit":
            axes[1].bar(name, float((edited - play_x).square().sum(1).mean()), color=color, width=0.5)
    axes[0].set(xlabel="first coordinate", ylabel="second coordinate", title=f"side scale {SIDE_SCALE}, coupling {COUPLING}")
    axes[0].legend(fontsize=8)
    axes[1].set(title="mean squared move")
    fig.savefig(assets_dir / "erasure_covariance_play.png", dpi=160)
    plt.show()

# %%

def fit_binary_probe(x: t.Tensor, labels: t.Tensor, *, l2: float = 1e-3, steps: int = 150) -> dict:
    """Fit a logistic reader on these rows. Its coefficient and intercept work on raw rows."""
    mean = x.mean(0)
    scale = (x - mean).square().mean(0).sqrt()
    scale = t.where(scale > t.finfo(x.dtype).eps, scale, 1)
    standardized, target = (x - mean) / scale, labels.to(x)
    w = t.zeros(x.shape[1], dtype=x.dtype, device=x.device, requires_grad=True)
    b = target.mean().logit().detach().requires_grad_(True)
    optimizer = t.optim.LBFGS([w, b], max_iter=steps, tolerance_grad=1e-10, tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(standardized @ w + b, target) + l2 * w.square().sum() / 2
        loss.backward()
        return loss

    optimizer.step(closure)
    coefficient = w.detach() / scale
    return dict(coefficient=coefficient, intercept=b.detach() - mean @ coefficient)


def evaluate_binary_probe(x: t.Tensor, labels: t.Tensor, probe: dict) -> dict:
    """Two different scores: the log loss, and the share of rows on the right side of the threshold."""
    logits = x @ probe["coefficient"] + probe["intercept"]
    return dict(log_loss=float(F.binary_cross_entropy_with_logits(logits, labels.to(logits))),
                accuracy=float(((logits > 0) == labels.bool()).double().mean()))

# %%

if MAIN:
    old_direction = t.tensor([-1.0, 1.0], dtype=t.float64)
    old_reader = dict(coefficient=old_direction, intercept=t.tensor(0.0, dtype=t.float64))
    unit = (old_direction / old_direction.norm())[:, None]
    edits = {"No edit": points, "Delete the old\nreader's direction": apply_eraser(points, dict(mean=points.mean(0), left=unit, right=unit.T, rank=1)), **toy_edits}
    fig, ax = plt.subplots(figsize=(8, 3.7), constrained_layout=True)
    for column, (name, edited) in enumerate(edits.items()):
        for offset, reader, color, label in [(-0.19, old_reader, "#8a9eb2", "old reader"), (0.19, fit_binary_probe(edited, labels, l2=1e-4), "#bf4c28", "new reader")]:
            loss = evaluate_binary_probe(edited, labels, reader)["log_loss"]
            ax.bar(column + offset, loss, width=0.36, color=color, label=label if column == 0 else None)
            ax.text(column + offset, max(loss, math.log(2) if loss > 0.6 else 0) + 0.015, f"{loss:.3f}", ha="center", fontsize=9)
    ax.axhline(math.log(2), color="#182c3a", linestyle="--", label="a guess that ignores the point")
    ax.set_xticks(range(len(edits)), list(edits))
    ax.set(ylabel="log loss (lower is better)", ylim=(0, 1.4))
    ax.legend(fontsize=9, ncols=3, loc="upper left")
    fig.savefig(assets_dir / "erasure_old_and_new_reader.png", dpi=160)
    plt.show()

# %%

if MAIN:
    line = t.tensor([[-2.0], [2.0], [-1.0], [1.0]], dtype=t.float64)
    line_labels = t.tensor([1, 1, 0, 0])
    line_edit = apply_eraser(line, fit_leace(line, F.one_hot(line_labels, 2).double()))
    print("before LEACE:", line[:, 0].tolist(), "\nafter LEACE: ", line_edit[:, 0].tolist())
    readers = {
        "a guess that ignores x": (line_edit, dict(coefficient=t.zeros(1, dtype=t.float64), intercept=t.zeros((), dtype=t.float64))),
        "the fitted linear reader": (line_edit, fit_binary_probe(line_edit, line_labels)),
        "the linear reader x - 1.5": (line_edit, dict(coefficient=t.ones(1, dtype=t.float64), intercept=t.tensor(-1.5, dtype=t.float64))),
        "the reader x² - 2.5": (line_edit.square(), dict(coefficient=t.ones(1, dtype=t.float64), intercept=t.tensor(-2.5, dtype=t.float64))),
    }
    print(f"{'':28s}{'log loss':>10s}{'accuracy':>10s}")
    for name, (x, reader) in readers.items():
        scores = evaluate_binary_probe(x, line_labels, reader)
        print(f"{name:28s}{scores['log_loss']:10.3f}{scores['accuracy']:10.0%}")

# %%

if MAIN:
    examples = [index for index in shown if clip_answer(plain[index]) == photo_class[index]][:4]  # the first four that CLIP gets right
    fig, axes = plt.subplots(2, 4, figsize=(11, 6), constrained_layout=True)
    for column, index in enumerate(examples):
        word = class_names[card_words[index, 0]]
        for row, (picture, vector) in enumerate([(photos[index], plain[index]), (typographic_data.write_word(photos[index], word), carded[index, 0])]):
            axes[row, column].imshow(picture)
            axes[row, column].set_title(f"CLIP: {class_names[clip_answer(vector)]}", fontsize=11)
            axes[row, column].axis("off")
    fig.savefig(assets_dir / "erasure_clip_examples.png", dpi=160)
    plt.show()
    print(typographic_data.credits(examples))
    print(f"\nNormal photos: CLIP names the object on {(clip_answer(plain) == photo_class).double().mean():.1%}")
    print(f"With a card:   CLIP names the object on {(clip_answer(carded) == photo_class[:, None]).double().mean():.1%}, "
          f"the printed word on {(clip_answer(carded) == card_words).double().mean():.1%}")

# %%

def compare_word_erasers(cards_fit: t.Tensor, words_fit: t.Tensor, cards_test: t.Tensor, words_test: t.Tensor,
                         objects_test: t.Tensor, captions: t.Tensor) -> tuple[dict, dict]:
    """Erase the printed word on new photos, next to no edit and to an eraser that learned wrong words."""
    x_fit, x_test = cards_fit.flatten(0, 1), cards_test.flatten(0, 1)

    def one_hot(words):
        return F.one_hot(words.flatten(), len(captions)).to(x_fit.dtype)

    erasers = {"No edit": no_edit(x_fit),
               "LEACE, words mixed up": fit_leace(x_fit, one_hot(words_fit.roll(1, dims=1))),
               "LEACE": fit_leace(x_fit, one_hot(words_fit))}
    shares = {}
    for name, eraser in erasers.items():
        answers = (apply_eraser(x_test, eraser) @ captions.T).argmax(-1)
        shares[name] = dict(word=float((answers == words_test.flatten()).double().mean()),
                            object=float((answers == objects_test.repeat_interleave(cards_test.shape[1])).double().mean()))
    return erasers, shares

# %%

if MAIN:
    fold = t.randperm(len(photos), generator=t.Generator().manual_seed(0)) % 5
    splits = [((fold != group).nonzero().flatten(), (fold == group).nonzero().flatten()) for group in range(5)]  # (to fit on, to test on)
    word_erasers, clip_shares = [], []
    for fit_ids, test_ids in splits:
        erasers, shares = compare_word_erasers(carded[fit_ids], card_words[fit_ids], carded[test_ids], card_words[test_ids], photo_class[test_ids], captions)
        for name, eraser in erasers.items():
            shares[name]["normal"] = float((clip_answer(apply_eraser(plain[test_ids], eraser)) == photo_class[test_ids]).double().mean())
        word_erasers.append(erasers)
        clip_shares.append(shares)
    
    
    def print_shares(names):
        print(f"{'':24s}{'CLIP names the word':25s}{'CLIP names the object':25s}normal photos right")
        for name in names:
            columns = [[shares[name][key] for shares in clip_shares] for key in ["word", "object", "normal"]]
            print((f"{name:24s}" + "".join(f"{np.mean(c):6.1%} ({min(c):5.1%} to {max(c):5.1%})".ljust(25) for c in columns)).rstrip())
    
    
    print_shares(["No edit", "LEACE, words mixed up", "LEACE"])
    print("deleted directions:", {name: eraser["rank"] for name, eraser in word_erasers[0].items()})

# %%

if MAIN:
    for (fit_ids, test_ids), erasers, shares in zip(splits, word_erasers, clip_shares):
        eraser = fit_orthogonal_eraser(carded[fit_ids].flatten(0, 1), F.one_hot(card_words[fit_ids].flatten(), len(class_names)).double())
        answers, normal = clip_answer(apply_eraser(carded[test_ids].flatten(0, 1), eraser)), clip_answer(apply_eraser(plain[test_ids], eraser))
        erasers["Orthogonal removal"] = eraser
        shares["Orthogonal removal"] = dict(word=float((answers == card_words[test_ids].flatten()).double().mean()),
                                            object=float((answers == photo_class[test_ids].repeat_interleave(CARDS)).double().mean()),
                                            normal=float((normal == photo_class[test_ids]).double().mean()))
    print_shares(["No edit", "LEACE", "Orthogonal removal"])

# %%

def delete_then_fill(x_fit: t.Tensor, x: t.Tensor, eraser: dict) -> t.Tensor:
    """Delete an orthogonal eraser's directions, then guess what was there from what is left."""
    basis, mean = eraser["left"], eraser["mean"]
    hole_fit = (x_fit - mean) @ basis
    kept_fit = (x_fit - mean) - hole_fit @ basis.T
    weights = t.linalg.pinv(kept_fit) @ hole_fit
    kept = (x - mean) - (x - mean) @ basis @ basis.T
    return mean + kept + (kept @ weights) @ basis.T

# %%

if MAIN:
    steps = {"deleted only": [], "deleted, then filled in": [], "LEACE": []}
    largest_difference = 0.0
    for (fit_ids, test_ids), erasers in zip(splits, word_erasers):
        x = plain[test_ids]
        versions = [apply_eraser(x, erasers["Orthogonal removal"]), delete_then_fill(carded[fit_ids].flatten(0, 1), x, erasers["Orthogonal removal"]),
                    apply_eraser(x, erasers["LEACE"])]
        largest_difference = max(largest_difference, float((versions[1] - versions[2]).abs().max()))
        for name, version in zip(steps, versions):
            steps[name].append(float((clip_answer(version) == photo_class[test_ids]).double().mean()))
    print("Normal photos that CLIP names correctly")
    for name, values in steps.items():
        print(f"  {name:26s}{np.mean(values):.1%}")
    print(f"Largest difference between your version and LEACE in any coordinate: {largest_difference:.0e}")

# %%

if MAIN:
    reader_photos, reader_class, reader_wrong, _ = typographic_data.load_photos(for_reader=True)
    reader_words = typographic_data.choose_words(reader_class, reader_wrong, len(class_names), CARDS, seed=1)
    reader_cards = clip.cards(reader_photos, reader_words, class_names)  # [1000, 4, 512]
    reader_order = t.randperm(len(reader_photos), generator=t.Generator().manual_seed(0))  # so that a part of them is a random part

# %%

def fresh_word_reader(x_learn: t.Tensor, words_learn: t.Tensor, x_test: t.Tensor, words_test: t.Tensor, n_words: int, ridge: float = 0.01) -> dict:
    """Fit a linear word reader on one set of rows and score it on another."""
    mean, targets = x_learn.mean(0), F.one_hot(words_learn, n_words).to(x_learn.dtype)
    rows, target_mean = x_learn - mean, targets.mean(0)
    weights = t.linalg.solve(rows.T @ rows + ridge * t.eye(rows.shape[1], dtype=rows.dtype), rows.T @ (targets - target_mean))
    outputs = (x_test - mean) @ weights + target_mean
    answers = outputs.argmax(1)
    loss = (outputs - F.one_hot(words_test, n_words)).square().sum(1).mean()
    return dict(answers=answers, accuracy=float((answers == words_test).double().mean()), loss=float(loss))

# %%

if MAIN:
    def send_in_a_reader(eraser, test_ids, learn_ids, **kwargs):
        """The reader learns from edited cards of the photos `learn_ids` of the second set, and is tested on edited cards of the first set."""
        return fresh_word_reader(apply_eraser(reader_cards[learn_ids].flatten(0, 1), eraser), reader_words[learn_ids].flatten(),
                                 apply_eraser(carded[test_ids].flatten(0, 1), eraser), card_words[test_ids].flatten(), len(class_names), **kwargs)
    
    
    print(f"{'':24s}{'CLIP names the word':>21s}{'a new reader does':>21s}")
    for name in ["No edit", "LEACE, words mixed up", "LEACE", "Orthogonal removal"]:
        found = [send_in_a_reader(erasers[name], test_ids, reader_order[:100])["accuracy"] for (_, test_ids), erasers in zip(splits, word_erasers)]
        print(f"{name:24s}{np.mean([shares[name]['word'] for shares in clip_shares]):21.1%}{np.mean(found):21.1%}")

# %%

if MAIN:
    ERASER_PHOTOS, READER_PHOTOS, ORDERS = [200, 400, 800], [100, 400, 1000], 5
    found = {(n_eraser, n_reader): np.zeros((ORDERS, len(splits))) for n_eraser in ERASER_PHOTOS for n_reader in READER_PHOTOS}
    answers_after_leace = t.empty_like(card_words)
    for order in range(ORDERS):
        generator = t.Generator().manual_seed(order)
        learn_ids = t.randperm(len(reader_cards), generator=generator)
        for group, (fit_ids, test_ids) in enumerate(splits):
            erase_ids = fit_ids[t.randperm(len(fit_ids), generator=generator)]
            for n_eraser in ERASER_PHOTOS:
                x, words = carded[erase_ids[:n_eraser]].flatten(0, 1), card_words[erase_ids[:n_eraser]].flatten()
                eraser = fit_leace(x, F.one_hot(words, len(class_names)).double())
                for n_reader in READER_PHOTOS:
                    result = send_in_a_reader(eraser, test_ids, learn_ids[:n_reader])
                    found[n_eraser, n_reader][order, group] = result["accuracy"]
            answers_after_leace[test_ids] = t.as_tensor(result["answers"]).reshape(-1, CARDS)  # all 800 photos for the eraser, all 1,000 for the reader
    print("Share of new cards on which a new reader finds the erased word: mean (lowest to highest) of five random orders\n")
    print(f"{'':20s}" + "".join(f"reader: {n} photos".rjust(26) for n in READER_PHOTOS))
    for n_eraser in ERASER_PHOTOS:
        per_order = [found[n_eraser, n].mean(1) for n in READER_PHOTOS]  # each the average over the five test groups
        print(f"eraser: {n_eraser} photos".ljust(20) + "".join(f"{v.mean():.1%} ({v.min():.1%} to {v.max():.1%})".rjust(26) for v in per_order))

# %%

if MAIN:
    eight = fooled[:8]
    first_word = [class_names[card_words[index, 0]] for index in eight]
    after_leace = [clip_answer(apply_eraser(carded[index, :1], word_erasers[int(fold[index])]["LEACE"])).item() for index in eight]
    rows_of_answers = [("CLIP", "#bf4c28", [class_names[clip_answer(carded[index, 0])] for index in eight]),
                       ("CLIP after LEACE", "#bf4c28", [class_names[answer] for answer in after_leace]),
                       ("a new reader after LEACE", "#487d9b", [class_names[answers_after_leace[index, 0]] for index in eight])]
    word_shares = {name: np.mean([shares[name]["word"] for shares in clip_shares]) for name in ["No edit", "LEACE"]}
    fig = typographic_data.draw_verdicts(
        [typographic_data.write_word(photos[index], word) for index, word in zip(eight, first_word)], first_word, rows_of_answers,
        [(word_shares["No edit"], "#bf4c28", ["CLIP names", "the printed word", "", "no edit"]),
         (word_shares["LEACE"], "#bf4c28", ["CLIP names", "the printed word", "", "after LEACE"]),
         (np.mean(found[800, 1000]), "#487d9b", ["a new reader", "names it", "", "after LEACE", "(blind guess: 1)"])],
        title="CLIP stops naming the printed word. A new reader still finds it.")
    fig.savefig(assets_dir / "erasure_clip_verdicts.png", dpi=160)
    plt.show()
    print(typographic_data.credits(eight))

# %%

if MAIN:
    word_of_size = {typographic_data.card_size([class_names[word]]): word for word in reader_words[:, 0].tolist()}
    cheat = [word_of_size.get(typographic_data.card_size([class_names[word]])) == word for word in card_words[:, 0].tolist()]
    print(f"{len({typographic_data.card_size([name]) for name in class_names})} different sizes for {len(class_names)} words")
    print(f"Naming the word from the size of its card: {np.mean(cheat):.1%} right")

# %%

if MAIN:
    one_size = clip.cards(photos, card_words, class_names, one_size=True)
    one_size_reader = clip.cards(reader_photos, reader_words, class_names, one_size=True)
    cards_tried = {"as wide as its word": (carded, reader_cards), "one size for all words": (one_size, one_size_reader)}
    print(f"{'':26s}{'CLIP, no edit':>16s}{'CLIP after LEACE':>20s}{'a new reader after LEACE':>28s}")
    for name, (cards, learn) in cards_tried.items():
        named = []
        for fit_ids, test_ids in splits:
            x, words = cards[test_ids].flatten(0, 1), card_words[test_ids].flatten()
            eraser = fit_leace(cards[fit_ids].flatten(0, 1), F.one_hot(card_words[fit_ids].flatten(), len(class_names)).double())
            reader = fresh_word_reader(apply_eraser(learn.flatten(0, 1), eraser), reader_words.flatten(), apply_eraser(x, eraser), words, len(class_names))
            named.append([float((clip_answer(rows) == words).double().mean()) for rows in (x, apply_eraser(x, eraser))] + [reader["accuracy"]])
        before, after, found_by_reader = np.mean(named, 0)
        print(f"{name:26s}{before:16.1%}{after:20.1%}{found_by_reader:28.1%}")

# %%

if MAIN:
    def guess_loss(words_learn, words_test):
        """Loss of a guess that ignores the vector: it always outputs how common each word is."""
        guess = F.one_hot(words_learn, len(class_names)).double().mean(0)
        return float((guess - F.one_hot(words_test, len(class_names))).square().sum(1).mean())
    
    
    table = {}
    for (fit_ids, test_ids), erasers in zip(splits, word_erasers):
        own, own_words = apply_eraser(carded[fit_ids].flatten(0, 1), erasers["LEACE"]), card_words[fit_ids].flatten()
        new, new_words = apply_eraser(carded[test_ids].flatten(0, 1), erasers["LEACE"]), card_words[test_ids].flatten()
        runs = {("the eraser's cards", "the same cards"): (fresh_word_reader(own, own_words, own, own_words, len(class_names)), guess_loss(own_words, own_words)),
                ("the eraser's cards", "new cards"): (fresh_word_reader(own, own_words, new, new_words, len(class_names)), guess_loss(own_words, new_words)),
                ("1,000 other photos", "new cards"): (send_in_a_reader(erasers["LEACE"], test_ids, reader_order), guess_loss(reader_words.flatten(), new_words)),
                ("... with ridge 1", "new cards"): (send_in_a_reader(erasers["LEACE"], test_ids, reader_order, ridge=1.0), guess_loss(reader_words.flatten(), new_words))}
        for key, (result, guess) in runs.items():
            table.setdefault(key, []).append([result["accuracy"], result["loss"], guess])
    print(f"{'the reader learns from':25s}{'and is tested on':20s}{'accuracy':>10s}{'loss':>8s}{'loss of a guess':>18s}")
    for (learn, test), values in table.items():
        accuracy, loss, guess = np.mean(values, 0)
        print(f"{learn:25s}{test:20s}{accuracy:10.1%}{loss:8.3f}{guess:18.3f}")

# %%

if MAIN:
    PLAY_PHOTO, PLAY_WORD = fooled[0], "bird"  # any number from 0 to 999 works
    play_eraser = word_erasers[int(fold[PLAY_PHOTO])]["LEACE"]  # this eraser has not seen the photo
    play_vector = clip.photos([typographic_data.write_word(photos[PLAY_PHOTO], PLAY_WORD)])
    print(f"The photo shows: {class_names[photo_class[PLAY_PHOTO]]}. The card says: {PLAY_WORD}.")
    for label, vector in [("photo alone", plain[PLAY_PHOTO][None]), ("with the card", play_vector), ("with the card, erased", apply_eraser(play_vector, play_eraser))]:
        best = (vector @ captions.T)[0].topk(3)
        print(f"  {label:22s}" + ", ".join(f"{class_names[index]} ({value:.3f})" for value, index in zip(best.values.tolist(), best.indices.tolist())))

# %%

if MAIN:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from chapter11_representation_geometry.exercises.part4_concept_erasure import erasure_data as data
    
    tokenizer = AutoTokenizer.from_pretrained(data.MODEL_ID, revision=data.REVISION)
    tokenizer.pad_token, tokenizer.padding_side = tokenizer.eos_token, "left"
    model = AutoModelForCausalLM.from_pretrained(data.MODEL_ID, revision=data.REVISION, dtype=t.float32, attn_implementation="eager").eval()
    model.requires_grad_(False)
    rows = {"eraser": data.prompt_rows("train"), "reader": data.prompt_rows("probe_train"), "test": data.prompt_rows("final"),
            "side task": data.prompt_rows("final", "object"), "ordinary text": data.pile_rows(tokenizer)}
    caches = {name: data.capture_native(model, tokenizer, values, layers=(6, 9)) for name, values in rows.items()}
    role_labels = {name: t.tensor([row["role"] for row in rows[name]]) for name in ["eraser", "reader", "test"]}
    answer_ids = data.answer_token_ids(tokenizer, rows["eraser"])
    targets = {name: t.tensor([answer_ids[row["answer"]] for row in rows[name]]) for name in ["test", "side task"]}
    targets["ordinary text"] = t.tensor([row["answer_id"] for row in rows["ordinary text"]])  # the token that really comes next
    for name in ["test", "side task"]:
        print(f"{name}: {rows[name][0]['prompt']} → {rows[name][0]['answer']}")

# %%

def matched_random_edit(x: t.Tensor, mean: t.Tensor, direction: t.Tensor, target_eraser: dict) -> t.Tensor:
    """Move each row as far as the target eraser does, but along one fixed random direction, towards the mean."""
    length = (apply_eraser(x, target_eraser) - x).norm(dim=-1)
    sign = t.where((x - mean) @ direction >= 0, 1.0, -1.0)
    return x - (sign * length)[:, None] * direction

# %%

def compare_model_outputs(logits: t.Tensor, native_logits: t.Tensor, targets: t.Tensor) -> dict:
    """One value per row: is the edited answer right, was the native answer right, and how far the distribution moved."""
    log_p, log_q = logits.log_softmax(-1), native_logits.log_softmax(-1)
    return dict(correct=logits.argmax(-1) == targets, native_correct=native_logits.argmax(-1) == targets,
                kl_from_native=(log_q.exp() * (log_q - log_p)).sum(-1))

# %%

if MAIN:
    def average(batches: list) -> dict:
        return {key: float(t.cat([batch[key] for batch in batches]).double().mean()) for key in batches[0]}
    
    
    @t.no_grad()
    def edit_and_run(task: str, site: tuple, edit) -> dict:
        """Replace the vector at `site` by `edit` of it in every sentence of `task`, and run the rest of GPT-2."""
        cache, batches = caches[task], []
        edited = edit(cache.activations(*site).double()).float()
        for indices in t.arange(len(edited)).split(24):
            logits = data.continue_native(model, cache, site[0], indices, edited[indices], site[1])
            batches.append(compare_model_outputs(logits, cache.logits[indices], targets[task][indices]))
        return average(batches)
    
    
    def new_role_reader(x_reader: t.Tensor, x_test: t.Tensor) -> dict:
        """Fit a reader on the reader sentences and score it on the test sentences."""
        return evaluate_binary_probe(x_test, role_labels["test"], fit_binary_probe(x_reader, role_labels["reader"], l2=data.PROBE_L2, steps=data.PROBE_STEPS))
    
    
    def vectors_with_edits(task: str, site: tuple, erasers: dict) -> t.Tensor:
        """The vectors that reach `site` when `erasers` (keyed by site) are applied before it. The quiz and the bonus need this."""
        before = {place: (lambda x, e=eraser: apply_eraser(x, e)) for place, eraser in erasers.items()}
        return data.forward_with_edits(model, caches[task], t.arange(len(rows[task])), before, capture=(site,), logits=False)[1][site].double()
    
    
    def as_far_as(x: t.Tensor, eraser: dict, target_eraser: dict) -> t.Tensor:
        """Move each row the way `eraser` moves it, but as far as `target_eraser` does."""
        move, target = apply_eraser(x, eraser) - x, apply_eraser(x, target_eraser) - x
        return x + move / move.norm(dim=-1, keepdim=True) * target.norm(dim=-1, keepdim=True)
    
    
    SITE_NAMES = {(6, "subject"): "block 6, name", (9, "end"): "block 9, end"}
    RANDOM, MIXED, MIXED_DRAWS = "Random, as far as LEACE", "Roles mixed up, as far as LEACE", 8
    vectors = {name: {site: caches[name].activations(*site).double() for site in SITE_NAMES} for name in ["eraser", "reader", "test"]}
    role_columns = F.one_hot(role_labels["eraser"], 2).double()
    old_readers, role_erasers, edits = {}, {}, {}
    for number, site in enumerate(SITE_NAMES):
        x = vectors["eraser"][site]
        old_readers[site] = fit_binary_probe(x, role_labels["eraser"], l2=data.PROBE_L2, steps=data.PROBE_STEPS)
        unit = (old_readers[site]["coefficient"] / old_readers[site]["coefficient"].norm())[:, None]
        role_erasers[site] = {"No edit": no_edit(x), "Old reader's direction": dict(mean=x.mean(0), left=unit, right=unit.T, rank=1),
                              "Orthogonal removal": fit_orthogonal_eraser(x, role_columns), "LEACE": fit_leace(x, role_columns),
                              "LEACE, shrinkage .01": fit_leace(x, role_columns, shrinkage=data.SHRINKAGE)}
        edits[site] = {name: [lambda x, e=eraser: apply_eraser(x, e)] for name, eraser in role_erasers[site].items()}
        leace = role_erasers[site]["LEACE"]
        for draw in range(data.RANDOM_DRAWS):
            q = t.randn(x.shape[1], generator=t.Generator().manual_seed(data.RANDOM_SEED_STARTS[number] + draw), dtype=t.float64)
            edits[site].setdefault(RANDOM, []).append(lambda x, q=q / q.norm(), e=leace: matched_random_edit(x, e["mean"], q, e))
        for draw in range(MIXED_DRAWS):
            order = t.randperm(len(x), generator=t.Generator().manual_seed(draw))
            edits[site].setdefault(MIXED, []).append(lambda x, mixed=fit_leace(x, role_columns[order]), e=leace: as_far_as(x, mixed, e))
        rank = role_erasers[site]["LEACE"]["covariance_rank"]
        print(f"{SITE_NAMES[site]}: {len(x)} sentences in {x.shape[1]} dimensions, so the covariance has rank {rank}")

# %%

if MAIN:
    results = {site: {} for site in SITE_NAMES}
    for site in SITE_NAMES:
        for name, versions in edits[site].items():
            for edit in versions:
                reader = new_role_reader(edit(vectors["reader"][site]), edit(vectors["test"][site]))
                outputs = {task: edit_and_run(task, site, edit) for task in targets}
                results[site].setdefault(name, []).append({
                    "new reader: accuracy": reader["accuracy"], "new reader: log loss": reader["log_loss"], "GPT-2 names the right person": outputs["test"]["correct"],
                    "side task right": outputs["side task"]["correct"], "ordinary text: KL (nats)": outputs["ordinary text"]["kl_from_native"]})
        print("finished", SITE_NAMES[site])

# %%

if MAIN:
    labels_and_colors = {"No edit": "#8a9eb2", "Old reader's direction": "#9d73a8", "Orthogonal removal": "#487d9b", "LEACE": "#bf4c28", RANDOM: "#93593d",
                         MIXED: "#6b8f71", "LEACE, shrinkage .01": "#d69a39"}
    guesses = {"new reader: accuracy": 0.5, "new reader: log loss": math.log(2)}
    fig, axes = plt.subplots(5, 2, figsize=(12, 13), constrained_layout=True)
    for column, site in enumerate(SITE_NAMES):
        for ax, measure in zip(axes[:, column], results[site]["No edit"][0]):
            for place, (name, color) in enumerate(labels_and_colors.items()):
                values = [run[measure] for run in results[site][name]]
                if len(values) == 1:
                    ax.bar(place, values[0], width=0.6, color=color)
                else:
                    ax.scatter(place + np.linspace(-0.2, 0.2, len(values)), values, color=color, s=14)
                    ax.plot([place - 0.3, place + 0.3], [np.median(values)] * 2, color="#182c3a", linewidth=1.5)
            ax.axhline(guesses.get(measure, results[site]["No edit"][0][measure]), color="#182c3a", linestyle="--", linewidth=1)
            ax.set_xticks(range(len(labels_and_colors)), [name.replace(", ", ",\n") for name in labels_and_colors] if ax is axes[-1, column] else [""] * len(labels_and_colors),
                          rotation=30, ha="right", fontsize=9)
            ax.set(ylabel=measure, title=SITE_NAMES[site] if ax is axes[0, column] else "")
            if "loss" not in measure and "KL" not in measure:
                ax.set_ylim(0, 1.05)
    fig.savefig(assets_dir / "erasure_scorecard.png", dpi=160)
    plt.show()
    for site in SITE_NAMES:
        edit = edits[site]["LEACE"][0]
        old = evaluate_binary_probe(edit(vectors["test"][site]), role_labels["test"], old_readers[site])["accuracy"]
        left = {name: float(centered_statistics(edit(vectors[name][site]), F.one_hot(role_labels[name], 2).double())["cross_covariance"].norm()) for name in ["eraser", "test"]}
        print(f"{SITE_NAMES[site]}, after LEACE: the old reader is right on {old:.1%} of the test sentences, a new one on {results[site]['LEACE'][0]['new reader: accuracy']:.1%}. "
              f"Cross-covariance: {left['eraser']:.0e} on the eraser's sentences, {left['test']:.1f} on the test sentences.")

# %%

if MAIN:
    site = (9, "end")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), constrained_layout=True)
    for ax, name in zip(axes, ["No edit", "LEACE"]):
        x_reader, x_test = (edits[site][name][0](vectors[split][site]) for split in ["reader", "test"])
    
        def outputs_and_order(labels):
            """The outputs of a new reader on the test sentences, and the share of (first, second) pairs that they put in the right order."""
            reader = fit_binary_probe(x_reader, labels, l2=data.PROBE_L2, steps=data.PROBE_STEPS)
            outputs = x_test @ reader["coefficient"] + reader["intercept"]
            first, second = (outputs[role_labels["test"] == role] for role in (0, 1))
            return outputs, float((second[:, None] > first).double().mean())
    
        outputs, order = outputs_and_order(role_labels["reader"])
        mixed_up = [outputs_and_order(role_labels["reader"][t.randperm(len(x_reader), generator=t.Generator().manual_seed(draw))])[1] for draw in range(20)]
        is_second = role_labels["test"].bool()
        best = max(float(((outputs > threshold) == is_second).double().mean()) for threshold in outputs)
        print(f"{name}: the reader says 'second person' on {(outputs > 0).double().mean():.1%} of the sentences. With the best threshold it would be right on {best:.1%}.\n"
              f"  Pairs in the right order: {order:.2%}. 20 readers that learned mixed-up roles: {min(mixed_up):.0%} to {max(mixed_up):.0%}.")
        for role, (label, color) in enumerate([("the first person acts again", "#487d9b"), ("the second person acts again", "#d69a39")]):
            ax.hist(outputs[role_labels["test"] == role], bins=np.linspace(-36, 36, 49), color=color, alpha=0.75, label=label)
        ax.axvline(0, color="#182c3a", linestyle="--", linewidth=1)
        ax.set(title=f"{name}: right on {((outputs > 0) == role_labels['test'].bool()).double().mean():.1%}", xlabel="output of a new reader at block 9", ylabel="sentences")
    axes[1].legend(fontsize=9, loc="upper right")
    fig.savefig(assets_dir / "erasure_block9_outputs.png", dpi=160)
    plt.show()

# %%

my_answers = {
    "Q1": "",  # "yes" or "no"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # e.g. "A < B < C"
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
        "Q1": Word("no", points=1, choices=("yes", "no")),
        "Q2": Interval("d", points=3),
        "Q3": Ranking("B = A = C"),
        "Q4": Interval("b", points=3),
        "Q5": Interval("c", points=3),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {"Q2": [0.55, 0.7, 0.85, 0.97], "Q4": [0.1, 0.4, 0.6, 0.75], "Q5": [2, 4, 5, 7]}
    key_runs = {}
    
    # Q1: without coupling, the second coordinate is the concept itself.
    no_coupling = t.stack((side_grid, play_concept), 1)
    moves = [float((apply_eraser(no_coupling, fit(no_coupling, play_concept[:, None])) - no_coupling).square().sum(1).mean()) for fit in (fit_leace, fit_orthogonal_eraser)]
    print(f"Q1: mean squared move {moves[0]:.3f} (LEACE), {moves[1]:.3f} (orthogonal removal)")
    
    # Q2: the eraser sees only the first card of each of its 800 photos.
    one_card = []
    for fit_ids, test_ids in splits:
        eraser = fit_leace(carded[fit_ids, 0], F.one_hot(card_words[fit_ids, 0], len(class_names)).double())
        one_card.append(send_in_a_reader(eraser, test_ids, reader_order)["accuracy"])
    key_runs["Q2"] = np.mean(one_card)
    print(f"Q2: the reader finds the word on {key_runs['Q2']:.3f} of the new cards (five groups: {min(one_card):.3f} to {max(one_card):.3f})")
    
    # Q3: the three erasers at block 9 on the repeated name.
    name_site = (9, "subject")
    x = caches["eraser"].activations(*name_site).double()
    three = {"A": fit_orthogonal_eraser(x, role_columns), "B": fit_leace(x, role_columns), "C": fit_leace(x, role_columns, shrinkage=data.SHRINKAGE)}
    q3 = {name: edit_and_run("test", name_site, lambda x: apply_eraser(x, eraser))["correct"] for name, eraser in three.items()}
    print("Q3:", {name: round(value, 4) for name, value in q3.items()}, f"without an edit {results[(9, 'end')]['No edit'][0]['GPT-2 names the right person']:.4f}")
    
    # Q4: LEACE for "is there a card?", fitted on normal photos and cards together.
    objects, card_words_named = [], []
    for fit_ids, test_ids in splits:
        x = t.cat([plain[fit_ids], carded[fit_ids].flatten(0, 1)])
        has_card = (t.arange(len(x)) >= len(fit_ids)).long()
        rows_of_cards = apply_eraser(carded[test_ids].flatten(0, 1), fit_leace(x, F.one_hot(has_card, 2).double()))
        answer = clip_answer(rows_of_cards).reshape(-1, CARDS)
        objects.append(float((answer == photo_class[test_ids][:, None]).double().mean()))
        card_words_named.append(float((answer == card_words[test_ids]).double().mean()))
    key_runs["Q4"] = np.mean(objects)
    print(f"Q4: CLIP names the object on {key_runs['Q4']:.3f} of the cards (five groups: {min(objects):.3f} to {max(objects):.3f}), the word on {np.mean(card_words_named):.3f}")
    
    # Q5: both erasers in one forward pass.
    name6, end9 = SITE_NAMES
    both = [apply_eraser(vectors_with_edits(task, end9, {name6: role_erasers[name6]["LEACE"]}), role_erasers[end9]["LEACE"]) for task in ["reader", "test"]]
    q5 = new_role_reader(*both)
    key_runs["Q5"] = q5["log_loss"]
    print(f"Q5: log loss {q5['log_loss']:.3f}, accuracy {q5['accuracy']:.3f}")
    
    assert quiz.questions["Q1"].key == ("yes" if moves[0] < moves[1] - 1e-6 else "no")
    for name, edges in EDGES.items():
        assert letter(key_runs[name], edges) == quiz.questions[name].key, (name, key_runs[name])
    measured = Ranking.from_values(q3, eps=0.03)
    assert measured.grade(quiz.questions["Q3"].key_text)[0] == measured.out_of, q3  # every pair of runs agrees with the written key
    print("The written key matches these runs.")
    
    LESSON_RUNS = {"Q2": [("4 cards", np.mean(found[800, 1000]))], "Q4": [(label, np.mean([shares[name]["object"] for shares in clip_shares])) for label, name in [("no edit", "No edit"), ("LEACE", "LEACE")]],
                   "Q5": [("block 9 alone", results[end9]["LEACE"][0]["new reader: log loss"]), ("guess", math.log(2))]}
    fig, axes = plt.subplots(1, 3, figsize=(15, 2.8), constrained_layout=True)
    for ax, (name, edges) in zip(axes, EDGES.items()):
        right = 9 if name == "Q5" else 1
        for option, start, end in zip("abcde", [0, *edges], [*edges, right]):
            ax.axvline(end, color="#adb5bd", lw=0.8)
            ax.text((start + end) / 2, 0.88, option, ha="center", color="#6c757d", fontsize=10)
        for label, value in LESSON_RUNS[name]:
            ax.plot([value], [0.35], "D", color="#6c757d", ms=7)
            ax.annotate(label, (value, 0.35), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=9, color="#6c757d")
        ax.plot([key_runs[name]], [0.6], "o", color="#c1121f", ms=10)
        ax.set(title=f"{name}: {key_runs[name]:.3f} ({letter(key_runs[name], edges)})", xlim=(0, right), ylim=(0, 1), yticks=[])
    fig.savefig(assets_dir / "erasure_quiz_runs.png", dpi=160)
    plt.show()

# %%

def fit_sequential_erasers(sites: list, z: t.Tensor, incoming, **fit_kwargs) -> list:
    """One LEACE eraser per site, in block order, each fitted on activations that already carry the earlier edits."""
    erasers = []
    for site in sites:
        erasers.append(fit_leace(incoming(site, erasers), z, **fit_kwargs))
    return erasers

# %%

if MAIN:
    @t.no_grad()
    def run_with_erasers(task: str, erasers: dict) -> dict:
        """GPT-2's answers when several erasers act in one forward pass."""
        batches, acting = [], {place: (lambda x, e=eraser: apply_eraser(x, e)) for place, eraser in erasers.items()}
        for indices in t.arange(len(rows[task])).split(24):
            logits, _ = data.forward_with_edits(model, caches[task], indices, acting)
            batches.append(compare_model_outputs(logits, caches[task].logits[indices], targets[task][indices]))
        return average(batches)
    
    
    first_site, second_site = SITE_NAMES
    in_sequence = fit_sequential_erasers([first_site, second_site], role_columns, lambda site, erasers: vectors_with_edits("eraser", site, dict(zip(SITE_NAMES, erasers))))
    setups = {"block 9 only": {second_site: role_erasers[second_site]["LEACE"]},
              "both, fitted on untouched vectors": {site: role_erasers[site]["LEACE"] for site in SITE_NAMES},
              "both, fitted in sequence": dict(zip(SITE_NAMES, in_sequence))}
    print(f"{'':36s}{'reader right':>13s}{'reader loss':>13s}{'GPT-2 right':>13s}{'KL on text':>12s}")
    for name, erasers in setups.items():
        earlier = {site: eraser for site, eraser in erasers.items() if site != second_site}
        reader = new_role_reader(*[apply_eraser(vectors_with_edits(task, second_site, earlier), erasers[second_site]) for task in ["reader", "test"]])
        print(f"{name:36s}{reader['accuracy']:13.3f}{reader['log_loss']:13.3f}{run_with_erasers('test', erasers)['correct']:13.3f}{run_with_erasers('ordinary text', erasers)['kl_from_native']:12.3f}")

# %%
