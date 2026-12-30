"""11.4 Concept erasure: the exercise tests accept correct solutions and reject wrong ones."""
from __future__ import annotations

import importlib

import pytest

MODULE = "chapter11_representation_geometry.exercises.part4_concept_erasure"


@pytest.fixture(scope="module")
def methods():
    return importlib.import_module(MODULE + ".solutions")


ORACLES = [
    "test_centered_moments", "test_whitening", "test_orthogonal_eraser", "test_four_point_leace", "test_affine_mean_preservation_and_identity",
    "test_independent_kkt_optimality", "test_singular_covariance_and_randomized_invariants", "test_probe", "test_new_reader_after_erasure",
    "test_compare_word_erasers", "test_delete_then_fill", "test_fresh_word_reader", "test_matched_random_edit", "test_model_outputs",
    "test_sequential_scrubbing",
]


@pytest.mark.parametrize("oracle", ORACLES)
def test_the_lesson_solutions_pass(methods, oracle):
    getattr(importlib.import_module(MODULE + ".erasure_methods_tests"), oracle)(methods)


def test_prompt_splits():
    importlib.import_module(MODULE + ".erasure_methods_tests").test_predeclared_data_splits()


# ---------------------------------------------------------------------------------------------------------
# Wrong solutions. Each builder gets the lesson's solutions and returns the functions it replaces. The other
# solutions keep calling the correct versions, as they would in a notebook where only this one is wrong.
# ---------------------------------------------------------------------------------------------------------
from types import SimpleNamespace  # noqa: E402

import torch as t  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def _uncentred_cross(m):
    def stats(x, z):
        return dict(m.centered_statistics(x, z), cross_covariance=x.T @ z / len(x))
    return dict(centered_statistics=stats)


def _sample_covariance(m):
    def stats(x, z):
        right = m.centered_statistics(x, z)
        return right | {key: right[key] * len(x) / (len(x) - 1) for key in ("covariance", "cross_covariance")}
    return dict(centered_statistics=stats)


def _absolute_cutoff(m):
    def whitener(covariance, rcond=None):
        values, vectors = t.linalg.eigh(covariance)
        keep = values > 1e-12
        roots, vectors = values[keep].sqrt(), vectors[:, keep]
        return dict(whiten=(vectors / roots) @ vectors.T, unwhiten=(vectors * roots) @ vectors.T, rank=int(keep.sum()))
    return dict(psd_whitener=whitener)


def _probe_direction(m):
    q = t.tensor([[-1.], [1.]], dtype=t.float64) / 2 ** .5
    return dict(fit_orthogonal_eraser=lambda x, z, svd_atol=1e-10: dict(mean=x.mean(0), left=q, right=q.T, rank=1))


def _uncentred_orthogonal(m):
    def fit(x, z, svd_atol=1e-10):
        u, singular, _ = t.linalg.svd(x.T @ z / len(x), full_matrices=False)
        basis = u[:, singular > svd_atol]
        return dict(mean=x.mean(0), left=basis, right=basis.T, rank=basis.shape[1])
    return dict(fit_orthogonal_eraser=fit)


def _forgets_the_mean(m):
    return dict(apply_eraser=lambda x, eraser: x - (x @ eraser["right"].T) @ eraser["left"].T)


def _mean_of_the_new_rows(m):
    return dict(apply_eraser=lambda x, eraser: x - ((x - x.mean(0)) @ eraser["right"].T) @ eraser["left"].T)


def _edits_in_place(m):
    def apply(x, eraser):
        x -= ((x - eraser["mean"]) @ eraser["right"].T) @ eraser["left"].T
        return x
    return dict(apply_eraser=apply)


def _leace(m, swapped=False, whitened=True, shrink=True):
    def fit(x, z, *, svd_atol=1e-10, shrinkage=0.):
        right = m.fit_leace(x, z, svd_atol=svd_atol, shrinkage=shrinkage if shrink else 0.)
        if not whitened:
            return m.fit_orthogonal_eraser(x, z) | dict(covariance_rank=right["covariance_rank"])
        if swapped:
            stats = m.centered_statistics(x, z)
            geometry = m.psd_whitener(stats["covariance"])
            u, singular, _ = t.linalg.svd(geometry["whiten"] @ stats["cross_covariance"], full_matrices=False)
            basis = u[:, singular > svd_atol]
            return right | dict(left=geometry["whiten"] @ basis, right=basis.T @ geometry["unwhiten"])
        return right
    return dict(fit_leace=fit)


def _orthogonal_when_wide(m):
    def fit(x, z, **kwargs):
        right = m.fit_leace(x, z, **kwargs)
        return right if x.shape[1] <= len(x) else right | m.fit_orthogonal_eraser(x, z)
    return dict(fit_leace=fit)


def _probe(m, scale=True, shift=True, intercept=True, l2_factor=1., penalize_intercept=False, guard=True):
    def fit(x, labels, *, l2=1e-3, steps=300):
        mean, std = x.mean(0), x.std(0, correction=0) if scale else x.std(correction=0).expand(x.shape[1])
        std = t.where(std > 1e-12, std, 1.) if guard else std
        rows, target = (x - mean) / std, labels.double()
        w, b = t.zeros(x.shape[1], dtype=t.float64, requires_grad=True), t.zeros((), dtype=t.float64, requires_grad=True)
        optimizer = t.optim.LBFGS([w, b], max_iter=steps, tolerance_grad=1e-10, tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            penalty = l2_factor * l2 / 2 * (w.square().sum() + (b.square() if penalize_intercept else 0))
            loss = F.binary_cross_entropy_with_logits(rows @ w + b, target) + penalty
            loss.backward()
            return loss

        optimizer.step(closure)
        coefficient = w.detach() / std
        return dict(coefficient=coefficient, intercept=(b.detach() if intercept else 0) - (mean @ coefficient if shift else 0))
    return dict(fit_binary_probe=fit)


def _accuracy(m, value):
    return dict(evaluate_binary_probe=lambda x, labels, probe: dict(m.evaluate_binary_probe(x, labels, probe), accuracy=value))


def _comparison(m, control="previous card", fit_on="fit", object_as="photo"):
    def compare(cards_fit, words_fit, cards_test, words_test, objects_test, captions):
        x_fit, w = (cards_fit, words_fit) if fit_on == "fit" else (cards_test, words_test)
        rows, one_hot = x_fit.flatten(0, 1), lambda words: F.one_hot(words.flatten(), len(captions)).double()
        mixed = {"previous card": lambda: w.roll(1, 1), "right labels": lambda: w, "all cards": lambda: w.flatten()[t.randperm(w.numel())].view_as(w),
                 "previous photo": lambda: w.roll(1, 0)}[control]()
        erasers = {"No edit": m.no_edit(rows), "LEACE, words mixed up": m.fit_leace(rows, one_hot(mixed)), "LEACE": m.fit_leace(rows, one_hot(w))}
        shares = {}
        for name, eraser in erasers.items():
            answers = (m.apply_eraser(cards_test.flatten(0, 1), eraser) @ captions.T).argmax(-1).view_as(words_test)
            hits = answers == objects_test[:, None]
            shares[name] = dict(word=float((answers == words_test).double().mean()),
                                object=float((hits if object_as == "photo" else hits.any(1)).double().mean()))
        return erasers, shares
    return dict(compare_word_erasers=compare)


def _scores_of_another_control(m):
    def compare(cards_fit, words_fit, *rest):
        erasers, shares = m.compare_word_erasers(cards_fit, words_fit, *rest)
        name = "LEACE, words mixed up"
        other = m.fit_leace(cards_fit.flatten(0, 1), F.one_hot(words_fit.roll(-1, 1).flatten(), len(rest[-1])).double())
        return erasers | {name: other}, shares
    return dict(compare_word_erasers=compare)


def _fill_from(m, predictors, fit_rows="x_fit", keep_mean=True):
    def fill(x_fit, x, eraser):
        q, mean = eraser["left"], eraser["mean"]
        fit = (x_fit if fit_rows == "x_fit" else x) - mean
        deleted = lambda rows: rows - rows @ q @ q.T  # noqa: E731
        source = (lambda rows: rows) if predictors == "whole row" else deleted
        weights = t.linalg.pinv(source(fit)) @ (fit @ q)
        return (mean if keep_mean else 0) + deleted(x - mean) + source(x - mean) @ weights @ q.T
    return dict(delete_then_fill=fill)


def _reader(m, own_rows=False, center="learning rows", add_mean=True, use_ridge=True, digits=None, loss="sum"):
    def read(x_learn, words_learn, x_test, words_test, n_words, ridge=0.01):
        if own_rows:
            x_test, words_test = x_learn, words_learn
        mean = x_learn.mean(0) if center != "nothing" else t.zeros_like(x_learn[0])
        test_mean = x_test.mean(0) if center == "test rows" else mean
        targets = F.one_hot(words_learn, n_words).double()
        rows, target_mean = x_learn - mean, targets.mean(0) if center != "nothing" else 0
        penalty = (ridge if use_ridge else 0.01) * t.eye(rows.shape[1], dtype=t.float64)
        outputs = (x_test - test_mean) @ t.linalg.solve(rows.T @ rows + penalty, rows.T @ (targets - target_mean)) + (target_mean if add_mean else 0)
        squares = (outputs - F.one_hot(words_test, n_words)).square()
        accuracy = float((outputs.argmax(1) == words_test).double().mean())
        return dict(answers=outputs.argmax(1), accuracy=accuracy if digits is None else round(accuracy, digits), loss=float(squares.sum(1).mean() if loss == "sum" else squares.mean()))
    return dict(fresh_word_reader=read)


def _hides_wrong_answers(m):
    def read(x_learn, words_learn, x_test, words_test, *rest, **kwargs):
        right = m.fresh_word_reader(x_learn, words_learn, x_test, words_test, *rest, **kwargs)
        return right | dict(answers=t.where(right["answers"] == words_test, words_test, -1))
    return dict(fresh_word_reader=read)


def _matched(m, sign="towards the mean", length="each row", direction="random", centre=True, tie=1.):
    def edit(x, mean, q, target_eraser):
        moved = m.apply_eraser(x, target_eraser) - x
        if direction == "target":
            return x + moved
        size = moved.norm(dim=-1)
        size = size if length == "each row" else size.mean().expand(len(x))
        side = (x - (mean if centre else 0)) @ q
        towards = t.where(side == 0, tie, t.where(side > 0, 1., -1.))
        return x - {"towards the mean": towards, "away": -towards, "always +": t.ones_like(towards)}[sign][:, None] * size[:, None] * q
    return dict(matched_random_edit=edit)


def _outputs(m, change):
    def compare(logits, native_logits, targets):
        right = m.compare_model_outputs(logits, native_logits, targets)
        log_p, log_q = logits.log_softmax(-1), native_logits.log_softmax(-1)
        return right | {
            "reversed kl": lambda: dict(kl_from_native=(log_p.exp() * (log_p - log_q)).sum(-1)),
            "average": lambda: {key: value.double().mean() for key, value in right.items()},
            "native always right": lambda: dict(native_correct=t.ones_like(right["native_correct"])),
            "native from winner change": lambda: dict(native_correct=right["correct"] ^ (logits.argmax(-1) != native_logits.argmax(-1))),
        }[change]()
    return dict(compare_model_outputs=compare)


def _sequential(m, earlier="all", pass_kwargs=True, by_number=False):
    def fit(sites, z, incoming, **kwargs):
        erasers = []
        for site in range(len(sites)) if by_number else sites:
            known = {"all": erasers, "none": [], "previous": erasers[-1:]}[earlier]
            erasers.append(m.fit_leace(incoming(site, known), z, **(kwargs if pass_kwargs else {})))
        return erasers
    return dict(fit_sequential_erasers=fit)


WRONG = {
    "test_centered_moments": {"uncentred-cross-covariance": _uncentred_cross, "n-1": _sample_covariance},
    "test_whitening": {"absolute-cutoff": _absolute_cutoff},
    "test_orthogonal_eraser": {"probe-direction": _probe_direction, "uncentred": _uncentred_orthogonal, "no-mean": _forgets_the_mean, "in-place": _edits_in_place,
                              "mean-of-the-new-rows": _mean_of_the_new_rows},
    "test_four_point_leace": {"no-whitening": lambda m: _leace(m, whitened=False), "swapped-factors": lambda m: _leace(m, swapped=True),
                              "orthogonal-when-wide": _orthogonal_when_wide},
    "test_affine_mean_preservation_and_identity": {"no-mean": _forgets_the_mean},
    "test_independent_kkt_optimality": {"swapped-factors": lambda m: _leace(m, swapped=True), "shrinkage-ignored": lambda m: _leace(m, shrink=False)},
    "test_probe": {
        "not-standardized": lambda m: _probe(m, scale=False), "not-mapped-back": lambda m: _probe(m, shift=False),
        "intercept-dropped": lambda m: _probe(m, intercept=False), "double-penalty": lambda m: _probe(m, l2_factor=2.),
        "intercept-penalized": lambda m: _probe(m, penalize_intercept=True), "constant-column": lambda m: _probe(m, guard=False), "accuracy-0": lambda m: _accuracy(m, 0.), "accuracy-half": lambda m: _accuracy(m, .5),
    },
    "test_compare_word_erasers": {
        "control-has-the-right-labels": lambda m: _comparison(m, control="right labels"), "control-over-all-cards": lambda m: _comparison(m, control="all cards"),
        "control-over-photos": lambda m: _comparison(m, control="previous photo"), "fitted-on-test-cards": lambda m: _comparison(m, fit_on="test"),
        "one-hit-per-photo": lambda m: _comparison(m, object_as="any card"), "scores-of-another-control": _scores_of_another_control,
    },
    "test_delete_then_fill": {
        "empty-hole": lambda m: dict(delete_then_fill=lambda x_fit, x, eraser: m.apply_eraser(x, eraser)), "from-whole-row": lambda m: _fill_from(m, "whole row"),
        "fitted-on-new-rows": lambda m: _fill_from(m, "kept part", fit_rows="x"), "no-mean": lambda m: _fill_from(m, "kept part", keep_mean=False),
    },
    "test_fresh_word_reader": {
        "own-rows": lambda m: _reader(m, own_rows=True), "not-centred": lambda m: _reader(m, center="nothing"), "test-mean": lambda m: _reader(m, center="test rows"),
        "target-mean-missing": lambda m: _reader(m, add_mean=False), "ridge-ignored": lambda m: _reader(m, use_ridge=False),
        "whole-percentages": lambda m: _reader(m, digits=2), "loss-averaged-over-words": lambda m: _reader(m, loss="mean"),
        "wrong-answers-hidden": _hides_wrong_answers,
    },
    "test_matched_random_edit": {
        "always-positive": lambda m: _matched(m, sign="always +"), "sign-flipped": lambda m: _matched(m, sign="away"), "mean-ignored": lambda m: _matched(m, centre=False), "tie-stays-put": lambda m: _matched(m, tie=0.),
        "one-length": lambda m: _matched(m, length="average"), "target-direction": lambda m: _matched(m, direction="target"),
    },
    "test_model_outputs": {name.replace(" ", "-"): (lambda m, name=name: _outputs(m, name)) for name in
                           ("reversed kl", "average", "native always right", "native from winner change")},
    "test_sequential_scrubbing": {"no-earlier-edits": lambda m: _sequential(m, "none"), "only-the-previous-one": lambda m: _sequential(m, "previous"),
                                  "kwargs-dropped": lambda m: _sequential(m, pass_kwargs=False), "numbers-for-sites": lambda m: _sequential(m, by_number=True)},
}
CASES = [(oracle, name, build) for oracle, variants in WRONG.items() for name, build in variants.items()]


@pytest.mark.parametrize("oracle,name,build", CASES, ids=[f"{oracle[5:]}-{name}" for oracle, name, _ in CASES])
def test_wrong_solutions_fail(methods, oracle, name, build):
    with pytest.raises(AssertionError):
        getattr(importlib.import_module(MODULE + ".erasure_methods_tests"), oracle)(SimpleNamespace(**{**vars(methods), **build(methods)}))


def test_standalone_script_creates_its_output_folder_before_writing():
    """`python solutions.py` writes figures into `assets_dir`, so the script must create it first (the notebook does)."""
    import ast
    from pathlib import Path

    path = Path(importlib.import_module(MODULE + ".solutions").__file__)
    source = path.read_text(encoding="utf-8")
    first_write_line = source[: source.index('assets_dir / "')].count("\n") + 1
    mkdirs = [node.lineno for node in ast.walk(ast.parse(source))
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "mkdir"
              and isinstance(node.func.value, ast.Name) and node.func.value.id == "assets_dir"]
    assert mkdirs and min(mkdirs) < first_write_line, "solutions.py writes to assets_dir before creating it"


# ---------------------------------------------------------------------------------------------------------
# Other correct solutions pass.
# ---------------------------------------------------------------------------------------------------------
def _fill_with_lstsq(x_fit, x, eraser):
    """A library least-squares solver instead of a pseudo-inverse, and a projector instead of coordinates."""
    projector = eraser["left"] @ eraser["right"]
    keep = t.eye(len(projector), dtype=x.dtype) - projector
    weights = t.linalg.lstsq((x_fit - eraser["mean"]) @ keep, (x_fit - eraser["mean"]) @ projector, driver="gelsd").solution
    return eraser["mean"] + (x - eraser["mean"]) @ keep @ (t.eye(len(projector), dtype=x.dtype) + weights)


def _reader_with_sklearn(x_learn, words_learn, x_test, words_test, n_words, ridge=0.01):
    from sklearn.linear_model import Ridge

    outputs = Ridge(alpha=ridge).fit(x_learn, t.eye(n_words)[words_learn]).predict(x_test)
    truth = t.eye(n_words, dtype=t.float64)[words_test]
    return dict(answers=outputs.argmax(1), accuracy=(outputs.argmax(1) == words_test.numpy()).mean(), loss=((outputs - truth.numpy()) ** 2).sum(1).mean())


def _reader_in_dual_form(x_learn, words_learn, x_test, words_test, n_words, ridge=0.01):
    """Solves for one weight per card instead of one per coordinate."""
    rows, targets = x_learn - x_learn.mean(0), t.eye(n_words, dtype=t.float64)[words_learn]
    alphas = t.linalg.solve(rows @ rows.T + ridge * t.eye(len(rows), dtype=rows.dtype), targets - targets.mean(0))
    outputs = (x_test - x_learn.mean(0)) @ rows.T @ alphas + targets.mean(0)
    return dict(answers=outputs.argmax(1), accuracy=(outputs.argmax(1) == words_test).double().mean(), loss=t.cdist(outputs, t.eye(n_words, dtype=t.float64))[range(len(outputs)), words_test].square().mean())


def _comparison_card_by_card(m):
    def compare(cards_fit, words_fit, cards_test, words_test, objects_test, captions):
        """Shifts the control's words the other way round, and scores one card number at a time."""
        eye = t.eye(len(captions), dtype=t.float64)
        rows, cards = cards_fit.reshape(-1, cards_fit.shape[-1]), cards_test.shape[1]
        other = t.cat([words_fit[:, 1:], words_fit[:, :1]], 1)
        erasers = {"LEACE": m.fit_leace(rows, eye[words_fit.reshape(-1)]), "LEACE, words mixed up": m.fit_leace(rows, eye[other.reshape(-1)]), "No edit": m.no_edit(rows)}
        shares = {name: dict(word=0., object=0.) for name in erasers}
        for name, eraser in erasers.items():
            for card in range(cards):
                answers = (m.apply_eraser(cards_test[:, card], eraser) @ captions.T).max(-1).indices
                shares[name]["word"] += (answers == words_test[:, card]).double().mean().item() / cards
                shares[name]["object"] += (answers == objects_test).double().mean().item() / cards
        return erasers, shares
    return compare


def _comparison_in_float32(m):
    def compare(*args):
        erasers, shares = m.compare_word_erasers(*args)
        return erasers, {name: {key: t.tensor(value, dtype=t.float32) for key, value in share.items()} for name, share in shares.items()}
    return compare


def _reader_with_small_numbers(x_learn, words_learn, x_test, words_test, n_words, ridge=0.01):
    """32-bit answers and scores."""
    result = _reader_in_dual_form(x_learn, words_learn, x_test, words_test, n_words, ridge)
    return dict(answers=result["answers"].to(t.int32), accuracy=result["accuracy"].float(), loss=result["loss"].float())


@pytest.mark.parametrize("oracle,name,build", [
    ("test_delete_then_fill", "delete_then_fill", lambda m: _fill_with_lstsq),
    ("test_fresh_word_reader", "fresh_word_reader", lambda m: _reader_with_sklearn),
    ("test_fresh_word_reader", "fresh_word_reader", lambda m: _reader_in_dual_form),
    ("test_fresh_word_reader", "fresh_word_reader", lambda m: _reader_with_small_numbers),
    ("test_compare_word_erasers", "compare_word_erasers", _comparison_in_float32),
    ("test_compare_word_erasers", "compare_word_erasers", _comparison_card_by_card),
    ("test_probe", "fit_binary_probe", lambda m: _probe(m)["fit_binary_probe"]),
])
def test_other_correct_solutions_pass(methods, oracle, name, build):
    getattr(importlib.import_module(MODULE + ".erasure_methods_tests"), oracle)(SimpleNamespace(**{**vars(methods), name: build(methods)}))


def _apply_with_mm(x, eraser):
    """`t.mm` takes matrices only, and the exercise promises rows."""
    return t.sub(x, t.mm(t.mm(x - eraser["mean"], eraser["right"].T), eraser["left"].T))


@pytest.mark.parametrize("oracle", ["test_orthogonal_eraser", "test_affine_mean_preservation_and_identity", "test_compare_word_erasers", "test_matched_random_edit"])
def test_an_eraser_written_with_mm_passes(methods, oracle):
    getattr(importlib.import_module(MODULE + ".erasure_methods_tests"), oracle)(SimpleNamespace(**{**vars(methods), "apply_eraser": _apply_with_mm}))


def _lesson_code(start, end):
    """The lesson's own code from the line that starts with `start` up to the line that starts with `end`."""
    import textwrap
    from pathlib import Path

    source = Path(importlib.import_module(MODULE + ".solutions").__file__).read_text(encoding="utf-8")
    first = source.index("\n    " + start) + 1
    return textwrap.dedent(source[first: source.index("\n    " + end, first) + 1])


@pytest.mark.parametrize("replaced", [{}, dict(fresh_word_reader=_reader_with_sklearn), dict(fresh_word_reader=_reader_with_small_numbers), dict(apply_eraser=_apply_with_mm)],
                         ids=["lesson", "sklearn-reader", "int32-reader", "mm-eraser"])
def test_later_cells_run_with_other_correct_solutions(methods, replaced):
    """The table with two knobs and the key run of Q4 use the learner's functions, so they must work with every solution that the exercise tests accept."""
    import numpy as np

    generator = t.Generator().manual_seed(5)
    n_words, cards, width = 6, 4, 12
    draw = lambda *shape: t.randn(*shape, generator=generator, dtype=t.float64)  # noqa: E731
    captions, photo_class = F.normalize(draw(n_words, width), dim=-1), t.arange(60) % n_words
    words, reader_words = ((classes[:, None] + 1 + t.arange(cards)) % n_words for classes in (photo_class, photo_class.flip(0)))
    plain = captions[photo_class] + 0.2 * draw(60, width)
    fold = t.arange(60) % 5
    space = {**vars(methods), "np": np, "t": t, "F": F, **replaced,
             "class_names": list("abcdef"), "CARDS": cards, "captions": captions, "photo_class": photo_class, "plain": plain, "card_words": words, "reader_words": reader_words,
             "carded": plain[:, None] + captions[words], "reader_cards": captions[photo_class.flip(0)][:, None] + captions[reader_words] + 0.2 * draw(60, cards, width),
             "splits": [((fold != group).nonzero().flatten(), (fold == group).nonzero().flatten()) for group in range(5)],
             "clip_answer": lambda x: (x @ captions.T).argmax(-1), "key_runs": {}}
    exec(_lesson_code("def send_in_a_reader(", "print("), space)
    exec(_lesson_code("ERASER_PHOTOS, READER_PHOTOS", 'print("Share of new cards'), space)
    assert space["answers_after_leace"].shape == (60, cards) and all(0 <= values.min() and values.max() <= 1 for values in space["found"].values())
    exec(_lesson_code("objects, card_words_named = ", "# Q5"), space)
    assert 0 <= space["key_runs"]["Q4"] <= 1


def test_filling_the_hole_gives_leace(methods):
    """The lesson says the two are the same map; here on rows that have fewer directions than coordinates."""
    generator = t.Generator().manual_seed(0)
    basis = t.randn(6, 9, generator=generator, dtype=t.float64)
    x, new = (t.randn(n, 6, generator=generator, dtype=t.float64) @ basis + 2 for n in (80, 30))
    z = F.one_hot(t.randint(0, 4, (80,), generator=generator), 4).double()
    filled = methods.delete_then_fill(x, new, methods.fit_orthogonal_eraser(x, z))
    t.testing.assert_close(filled, methods.apply_eraser(new, methods.fit_leace(x, z)), atol=1e-8, rtol=0)


def test_a_reader_learns_nothing_from_the_cards_of_the_eraser(methods):
    """The lesson says why: equal class means leave a linear reader with zero weights, so it always names the commonest word."""
    generator = t.Generator().manual_seed(1)
    words = t.randint(0, 5, (300,), generator=generator)
    x = t.randn(300, 8, generator=generator, dtype=t.float64) + 2 * F.one_hot(words, 8)
    edited = methods.apply_eraser(x, methods.fit_leace(x, F.one_hot(words, 5).double()))
    result = methods.fresh_word_reader(edited, words, edited, words, 5)
    shares = words.bincount() / 300
    assert abs(result["accuracy"] - float(shares.max())) < 1e-6 and abs(result["loss"] - float(1 - shares.square().sum())) < 1e-6


def test_photo_table_words_and_licences():
    import json
    from pathlib import Path

    data = importlib.import_module(MODULE + ".typographic_data")
    table = json.loads((Path(data.__file__).parent / "typographic_photos.json").read_text())
    names = [{row[0] for row in table[key]} for key in ("photos", "reader_photos")]
    assert len(table["classes"]) == 80 and [len(n) for n in names] == [1000, 1000] and not names[0] & names[1]
    for key in ("photos", "reader_photos"):
        own, wrong = (t.tensor([row[i] for row in table[key]]) for i in (1, 2))
        words = data.choose_words(own, wrong, 80, 4)
        assert t.equal(words[:, 0], wrong) and not (words == own[:, None]).any()
        assert all(len(set(row)) == 4 for row in words.tolist()), "four different words per photo"
    shown = data.may_be_shown()
    assert shown == sorted(set(shown)) and {row[1] for row in table["may_be_shown"]} <= {4, 5, 7, 8}, "only licences that allow edited copies"
    allowed = {int(Path(table["photos"][number][0]).stem) for number in shown}
    figures = json.loads((Path(data.__file__).parent / "photos_shown.json").read_text())
    master = (Path(__file__).parents[1] / "infrastructure/chapters/chapter11_representation_geometry/master_11_4.py").read_text()
    dropdown = master[master.index("<summary>Photo credits</summary>"):]
    for name, figure in figures.items():
        assert set(figure["photos"]) <= allowed, "only licences that allow edited copies"
        assert name in master and all(f"| {photo} | [" in dropdown for photo in figure["photos"]), "every photo has a line with author and licence"
        assert "Photos: COCO " + ", ".join(map(str, figure["photos"])) + " (credits" in master, "the line under the figure"


def test_one_card_size_for_every_word():
    """With a fixed size, a card gives nothing away but its print: the same pixels are covered whatever the word is."""
    import numpy as np
    from PIL import Image

    data = importlib.import_module(MODULE + ".typographic_data")
    names, photo = data._table()["classes"], Image.new("RGB", (224, 224), (10, 90, 160))
    size, covered = data.card_size(names), []
    assert size[0] <= 224 and len({data.card_size([name]) for name in names}) > 70
    for name in names:
        fitted, card = (np.asarray(data.write_word(photo, name, s)) for s in (None, size))
        covered.append((card != (10, 90, 160)).any(-1))
        assert covered[-1].sum() == size[0] * size[1]
        dark = [np.argwhere((picture < 128).all(-1)) for picture in (fitted, card)]  # the same print on both cards
        assert len(dark[0]) and (np.ptp(dark[0], axis=0) == np.ptp(dark[1], axis=0)).all() and len(dark[0]) == len(dark[1])
    assert all((mask == covered[0]).all() for mask in covered)
