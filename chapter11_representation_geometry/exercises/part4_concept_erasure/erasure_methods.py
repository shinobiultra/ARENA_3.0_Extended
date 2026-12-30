"""Reference implementations of the functions that lesson 11.4 builds. Rows are examples; everything is fitted in float64."""
from __future__ import annotations

import torch as t
import torch.nn.functional as F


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


def fit_orthogonal_eraser(x: t.Tensor, z: t.Tensor, svd_atol: float = 1e-10) -> dict:
    """Delete the space that the columns of the cross-covariance span."""
    stats = centered_statistics(x, z)
    u, singular, _ = t.linalg.svd(stats["cross_covariance"], full_matrices=False)
    basis = u[:, singular > svd_atol]
    return dict(mean=stats["mean_x"], left=basis, right=basis.T, rank=basis.shape[1])


def apply_eraser(x: t.Tensor, eraser: dict) -> t.Tensor:
    """Apply an eraser to rows, using its thin factors."""
    return x - ((x - eraser["mean"]) @ eraser["right"].T) @ eraser["left"].T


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


def fit_binary_probe(x: t.Tensor, labels: t.Tensor, *, l2: float = 1e-3,
                     steps: int = 150) -> dict:
    """Refit a convex logistic probe from training rows only, including an intercept."""
    if x.ndim != 2 or labels.shape != (len(x),) or len(x) < 2:
        raise ValueError("Use one binary label for each representation row.")
    if not t.all((labels == 0) | (labels == 1)) or labels.unique().numel() != 2:
        raise ValueError("Training must contain both binary classes.")
    if not x.is_floating_point() or not t.isfinite(x).all() or l2 < 0 or steps < 1:
        raise ValueError("Use finite floating activations and a valid optimization budget.")
    mean = x.mean(0)
    scale = (x - mean).square().mean(0).sqrt()
    scale = t.where(scale > t.finfo(x.dtype).eps, scale, 1)
    standardized = (x - mean) / scale
    target = labels.to(dtype=x.dtype, device=x.device)
    w = t.zeros(x.shape[1], dtype=x.dtype, device=x.device, requires_grad=True)
    b = target.mean().logit().detach().requires_grad_(True)
    optimizer = t.optim.LBFGS([w, b], max_iter=steps, tolerance_grad=1e-10,
                             tolerance_change=1e-12, line_search_fn="strong_wolfe")
    history = []

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(standardized @ w + b, target)
        objective = loss + l2 * w.square().sum() / 2
        objective.backward()
        history.append(float(objective.detach()))
        return objective

    optimizer.step(closure)
    coefficient = w.detach() / scale
    intercept = b.detach() - mean @ coefficient
    return dict(coefficient=coefficient, intercept=intercept, training_mean=mean,
                training_scale=scale, objective_history=history, l2=l2)


def evaluate_binary_probe(x: t.Tensor, labels: t.Tensor, probe: dict) -> dict:
    """Keep convex log loss and thresholded accuracy as different measurements."""
    logits = x @ probe["coefficient"] + probe["intercept"]
    loss = F.binary_cross_entropy_with_logits(logits, labels.to(logits))
    return dict(log_loss=float(loss), accuracy=float(((logits > 0) == labels.bool()).double().mean()),
                probabilities=logits.sigmoid(), logits=logits)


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


def delete_then_fill(x_fit: t.Tensor, x: t.Tensor, eraser: dict) -> t.Tensor:
    """Delete an orthogonal eraser's directions, then guess what was there from what is left."""
    basis, mean = eraser["left"], eraser["mean"]
    hole_fit = (x_fit - mean) @ basis
    kept_fit = (x_fit - mean) - hole_fit @ basis.T
    weights = t.linalg.pinv(kept_fit) @ hole_fit
    kept = (x - mean) - (x - mean) @ basis @ basis.T
    return mean + kept + (kept @ weights) @ basis.T


def fresh_word_reader(x_learn: t.Tensor, words_learn: t.Tensor, x_test: t.Tensor, words_test: t.Tensor, n_words: int, ridge: float = 0.01) -> dict:
    """Fit a linear word reader on one set of rows and score it on another."""
    mean, targets = x_learn.mean(0), F.one_hot(words_learn, n_words).to(x_learn.dtype)
    rows, target_mean = x_learn - mean, targets.mean(0)
    weights = t.linalg.solve(rows.T @ rows + ridge * t.eye(rows.shape[1], dtype=rows.dtype), rows.T @ (targets - target_mean))
    outputs = (x_test - mean) @ weights + target_mean
    answers = outputs.argmax(1)
    loss = (outputs - F.one_hot(words_test, n_words)).square().sum(1).mean()
    return dict(answers=answers, accuracy=float((answers == words_test).double().mean()), loss=float(loss))


def matched_random_edit(x: t.Tensor, mean: t.Tensor, direction: t.Tensor, target_eraser: dict) -> t.Tensor:
    """Move each row as far as the target eraser does, but along one fixed random direction, towards the mean."""
    length = (apply_eraser(x, target_eraser) - x).norm(dim=-1)
    sign = t.where((x - mean) @ direction >= 0, 1.0, -1.0)
    return x - (sign * length)[:, None] * direction


def compare_model_outputs(logits: t.Tensor, native_logits: t.Tensor, targets: t.Tensor) -> dict:
    """One value per row: is the edited answer right, was the native answer right, and how far the distribution moved."""
    log_p, log_q = logits.log_softmax(-1), native_logits.log_softmax(-1)
    return dict(correct=logits.argmax(-1) == targets, native_correct=native_logits.argmax(-1) == targets,
                kl_from_native=(log_q.exp() * (log_q - log_p)).sum(-1))


def fit_sequential_erasers(sites: list, z: t.Tensor, incoming, **fit_kwargs) -> list:
    """One LEACE eraser per site, in block order, each fitted on activations that already carry the earlier edits."""
    erasers = []
    for site in sites:
        erasers.append(fit_leace(incoming(site, erasers), z, **fit_kwargs))
    return erasers
