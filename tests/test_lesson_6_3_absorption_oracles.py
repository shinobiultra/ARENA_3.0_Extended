"""6.3's exercise tests must pass right solutions, however they are written, and fail plausible wrong ones."""

import importlib
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch as t
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter6_sparse_feature_methods" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

SECTION = "chapter6_sparse_feature_methods.exercises.part3_sae_pathologies_dashboards"
tests = importlib.import_module(f"{SECTION}.tests")
utils = importlib.import_module(f"{SECTION}.utils")
solutions = importlib.import_module(f"{SECTION}.solutions")


# find_letter_latents


def _find_with_sklearn(fires, is_letter, min_gain=0.03):
    fires, is_letter = fires.numpy(), is_letter.numpy()
    covered, chosen, best = np.zeros(len(is_letter), bool), [], 0.0
    while True:
        scores = [f1_score(is_letter, covered | column, zero_division=0) for column in fires.T]
        latent = int(np.argmax(scores))
        if scores[latent] - best < min_gain:
            return chosen
        chosen.append(latent)
        best = scores[latent]
        covered |= fires[:, latent]


def _find_by_precision(fires, is_letter, min_gain=0.03):
    return [int(t.nan_to_num((fires & is_letter[:, None]).sum(0) / fires.sum(0)).argmax())]


def _find_by_recall(fires, is_letter, min_gain=0.03):
    return [int((fires & is_letter[:, None]).sum(0).argmax())]


def _find_only_one(fires, is_letter, min_gain=0.03):
    return solutions.find_letter_latents(fires, is_letter, min_gain)[:1]


def _find_best_singles(fires, is_letter, min_gain=0.03):
    n = len(solutions.find_letter_latents(fires, is_letter, min_gain))
    scores = [f1_score(is_letter.numpy(), column, zero_division=0) for column in fires.T.numpy()]
    return [int(j) for j in np.argsort(scores)[::-1][:n]]


# dashboard


def _dashboard_with_lists(activation, words, k=12, seed=0):
    on = [i for i in range(len(words)) if activation[i] > 0]
    top = sorted(on, key=lambda i: -activation[i].item())[:k]
    sample = random.Random(seed).sample(on, min(k, len(on)))
    return {name: [(words[i], activation[i].item()) for i in rows] for name, rows in [("top", top), ("random", sample)]}


def _dashboard_random_from_all_words(activation, words, k=12, seed=0):
    rows = t.randperm(len(words), generator=t.Generator().manual_seed(seed))[:k]
    return _dashboard_with_lists(activation, words, k) | {"random": [(words[i], activation[i].item()) for i in rows]}


def _dashboard_random_from_the_top(activation, words, k=12, seed=0):
    board = _dashboard_with_lists(activation, words, k)
    return board | {"random": board["top"]}


def _dashboard_favours_strong_words(activation, words, k=12, seed=0):
    n = min(k, int((activation > 0).sum()))
    rows = t.multinomial(activation**3, n, generator=t.Generator().manual_seed(seed))
    return _dashboard_with_lists(activation, words, k) | {"random": [(words[i], activation[i].item()) for i in rows]}


# delete_latents


def _delete_in_a_loop(x, codes, W_dec, latents):
    return t.stack([x[i] - sum(codes[i, j] * W_dec[j] for j in latents[i]) for i in range(len(x))])


def _delete_with_wrong_sign(x, codes, W_dec, latents):
    return 2 * x - solutions.delete_latents(x, codes, W_dec, latents)


def _delete_from_the_reconstruction(x, codes, W_dec, latents):
    return codes.clone().scatter_(1, latents, 0) @ W_dec


def _delete_without_activation(x, codes, W_dec, latents):
    return x - W_dec[latents].sum(1)


def _delete_only_the_first(x, codes, W_dec, latents):
    return solutions.delete_latents(x, codes, W_dec, latents[:, :1])


# letter_margin and runner_up


def _own_letter(letter_logits, letter):
    return t.nn.functional.one_hot(letter, letter_logits.shape[1]).bool()


def _margin_with_mask(letter_logits, letter):
    own = _own_letter(letter_logits, letter)
    return letter_logits[own] - letter_logits[~own].reshape(len(letter), -1).mean(1)


def _margin_raw_logit(letter_logits, letter):
    return letter_logits[_own_letter(letter_logits, letter)]


def _margin_mean_of_all(letter_logits, letter):
    return _margin_raw_logit(letter_logits, letter) - letter_logits.mean(1)


def _margin_best_other(letter_logits, letter):
    return solutions.runner_up(letter_logits, letter)[0]


def _runner_up_by_sorting(letter_logits, letter):
    order = letter_logits.argsort(dim=1, descending=True)
    second = t.where(order[:, 0] == letter, order[:, 1], order[:, 0])
    rows = t.arange(len(letter))
    return letter_logits[rows, letter] - letter_logits[rows, second], second


def _runner_up_is_the_top(letter_logits, letter):
    top = letter_logits.max(1)
    return letter_logits.gather(1, letter[:, None])[:, 0] - top.values, top.indices


def _runner_up_second_in_the_ranking(letter_logits, letter):
    top = letter_logits.topk(2)
    return top.values[:, 0] - top.values[:, 1], top.indices[:, 1]


def _runner_up_masks_with_zero(letter_logits, letter):
    best, second = letter_logits.scatter(1, letter[:, None], 0.0).max(1)
    return letter_logits.gather(1, letter[:, None])[:, 0] - best, second


def _runner_up_in_place(letter_logits, letter):
    own = letter_logits.gather(1, letter[:, None])[:, 0].clone()
    best, second = letter_logits.scatter_(1, letter[:, None], -t.inf).max(1)
    return own - best, second


# who_holds_it


def _holds_word_by_word(rows, x, codes, W_dec, skip, drop):
    winners, drops_a, drops_b = [], [], []
    for row in rows:
        tried = [j for j in codes["A"][row].nonzero().flatten().tolist() if j not in skip]
        edited = t.stack([x["A"][row] - codes["A"][row, j] * W_dec[j] for j in tried])
        drops = drop("A", row.repeat(len(tried)), edited)
        best = tried[int(drops.argmax())]
        winners.append(best)
        drops_a.append(drops.max())
        drops_b.append(drop("B", row[None], (x["B"][row] - codes["B"][row, best] * W_dec[best])[None])[0])
    return {"latent": t.tensor(winners), "drop_A": t.stack(drops_a), "drop_B": t.stack(drops_b)}


def _holds_the_most_active(rows, x, codes, W_dec, skip, drop):
    active = codes["A"][rows].clone()
    active[:, skip] = 0
    winner = active.argmax(1)
    drops = [drop(p, rows, solutions.delete_latents(x[p][rows], codes[p][rows], W_dec, winner[:, None])) for p in "AB"]
    return {"latent": winner, "drop_A": drops[0], "drop_B": drops[1]}


def _holds_without_skip(rows, x, codes, W_dec, skip, drop):
    return solutions.who_holds_it(rows, x, codes, W_dec, [], drop)


def _holds_measured_on_the_same_prompt(rows, x, codes, W_dec, skip, drop):
    out = solutions.who_holds_it(rows, x, codes, W_dec, skip, drop)
    return out | {"drop_B": out["drop_A"]}


def _holds_chosen_again_on_b(rows, x, codes, W_dec, skip, drop):
    out = solutions.who_holds_it(rows, x, codes, W_dec, skip, drop)
    swapped = {"A": "B", "B": "A"}
    again = solutions.who_holds_it(
        rows, {p: x[q] for p, q in swapped.items()}, {p: codes[q] for p, q in swapped.items()}, W_dec, skip,
        lambda prompt, which, edited: drop(swapped[prompt], which, edited),
    )  # fmt: skip
    return out | {"drop_B": again["drop_A"]}


def _holds_two_strongest_only(rows, x, codes, W_dec, skip, drop):
    few = codes["A"].clone()
    few[:, skip] = 0
    few = few * (few >= few.topk(2, dim=1).values[:, 1:])
    return solutions.who_holds_it(rows, x, {"A": few, "B": codes["B"]}, W_dec, skip, drop)


def _holds_untried_drops_are_zero(rows, x, codes, W_dec, skip, drop):
    out = solutions.who_holds_it(rows, x, codes, W_dec, skip, drop)
    nobody = out["drop_A"] < 0  # a table of zeros prefers a latent that was never tried
    off = (codes["A"][rows] == 0).float().argmax(1)
    return out | {"latent": t.where(nobody, off, out["latent"]), "drop_A": out["drop_A"].clamp(min=0)}


def _holds_edits_a_measures_b(rows, x, codes, W_dec, skip, drop):
    out = solutions.who_holds_it(rows, x, codes, W_dec, skip, drop)
    edited = solutions.delete_latents(x["A"][rows], codes["A"][rows], W_dec, out["latent"][:, None])
    return out | {"drop_B": drop("B", rows, edited)}


# split_contribution and compare_cuts


def _split_with_a_projector(contribution, direction):
    unit = direction / direction.norm()
    projector = t.outer(unit, unit)
    return contribution @ projector, contribution @ (t.eye(len(unit)) - projector)


def _split_forgets_the_length(contribution, direction):
    piece = (contribution @ direction)[:, None] * direction
    return piece, contribution - piece


def _split_rest_is_everything(contribution, direction):
    return solutions.split_contribution(contribution, direction)[0], contribution


def _split_one_size_for_all(contribution, direction):
    unit = direction / direction.norm()
    piece = (contribution @ unit).mean() * unit.expand_as(contribution)
    return piece, contribution - piece


def _compare_word_by_word(contribution, direction, controls, ask):
    unit = direction / direction.norm()
    sizes = [float(row @ unit) for row in contribution]
    piece = t.stack([size * unit for size in sizes])
    rest = contribution - piece
    out = {"nothing": ask(0 * contribution), "only the letter piece": ask(piece), "only the rest": ask(rest)}
    out["the rest, shortened"] = ask(t.stack([row * abs(size) / row.norm() if row.any() else row for row, size in zip(rest, sizes)]))
    for name, other in controls.items():
        out[name] = ask(t.stack([size * other / other.norm() for size in sizes]))
    return out


def _compare_with(change):
    """The reference comparison, with the removed vectors changed by `change(name, vectors, contribution, direction, controls)`."""

    def compare(contribution, direction, controls, ask):
        removed = solutions.compare_cuts(contribution, direction, controls, lambda vectors: vectors)
        return {name: ask(change(name, v, contribution, direction, controls)) for name, v in removed.items()}

    return compare


_compare_wrong_sign = _compare_with(lambda name, v, *_: -v)
_compare_rest_not_shortened = _compare_with(
    lambda name, v, c, d, _: solutions.split_contribution(c, d)[1] if name == "the rest, shortened" else v
)
_compare_nan_where_the_latent_is_off = _compare_with(
    lambda name, v, *_: v / v.norm(dim=1, keepdim=True) * v.norm(dim=1, keepdim=True) if name == "the rest, shortened" else v
)


def _compare_asks_once_too_often(contribution, direction, controls, ask):
    out = solutions.compare_cuts(contribution, direction, controls, ask)
    ask(contribution)
    return out


_compare_mean_length = _compare_with(
    lambda name, v, *_: t.nn.functional.normalize(v, dim=1) * v.norm(dim=1).mean() if name == "the rest, shortened" else v
)
_compare_controls_lose_the_sign = _compare_with(
    lambda name, v, c, d, controls: v.norm(dim=1, keepdim=True) * controls[name] / controls[name].norm() if name in controls else v
)
_compare_controls_not_normalised = _compare_with(
    lambda name, v, c, d, controls: v * controls[name].norm() if name in controls else v
)


# save_the_lookup and swap_letter_piece


def _lookup_elsewhere():
    return {"hat": (-0.5, 5.5), "short": (1.0, 5.0), "sand": (2.0, -1.0)}


def _swap_word_by_word(contribution, direction, new_direction, factor=1.0):
    out = []
    for row, new in zip(contribution, new_direction):
        size = row @ direction / (direction @ direction)
        out.append(row - size * direction + factor * abs(size) * direction.norm() * t.nn.functional.normalize(new, dim=0))
    return t.stack(out)


def _swap_keeps_the_old_piece(contribution, direction, new_direction, factor=1.0):
    piece, rest = solutions.split_contribution(contribution, direction)
    return solutions.swap_letter_piece(contribution, direction, new_direction, factor) + piece


def _swap_new_direction_not_normalised(contribution, direction, new_direction, factor=1.0):
    piece, rest = solutions.split_contribution(contribution, direction)
    return rest + factor * piece.norm(dim=1, keepdim=True) * new_direction


def _swap_keeps_the_sign(contribution, direction, new_direction, factor=1.0):
    piece, rest = solutions.split_contribution(contribution, direction)
    size = (contribution @ direction / direction.norm())[:, None]
    return rest + factor * size * t.nn.functional.normalize(new_direction, dim=1)


def _swap_scales_the_rest(contribution, direction, new_direction, factor=1.0):
    return factor * solutions.swap_letter_piece(contribution, direction, new_direction)


def _swap_ignores_the_factor(contribution, direction, new_direction, factor=1.0):
    return solutions.swap_letter_piece(contribution, direction, new_direction)


# coverage_by_commonness


def _coverage_with_numpy(fires, letter, train, usable, letters, n_bins=5, min_gain=0.03):
    table, own, other, precision = fires.numpy(), [], [], []
    latents = [_find_with_sklearn(fires[train], letter[train] == c, min_gain) for c in letters]
    for k, c in enumerate(letters):
        rows = [i for i in range(len(letter)) if letter[i] == c and usable[i] and not train[i]]
        groups = np.array_split(rows, n_bins)
        own.append([table[g][:, latents[k]].any(1).mean() for g in groups])
        other.append([table[g][:, latents[(k + 1) % len(letters)]].any(1).mean() for g in groups])
        on = table[:, latents[k]].any(1) & ~train.numpy()
        precision.append((letter.numpy()[on] == c).mean())
    return {"own": t.tensor(np.array(own)), "other": t.tensor(np.array(other)), "precision": t.tensor(precision)}


def _coverage_counts_unusable_words(fires, letter, train, usable, letters, n_bins=5, min_gain=0.03):
    return solutions.coverage_by_commonness(fires, letter, train, t.ones_like(usable), letters, n_bins, min_gain)


def _coverage_rarest_first(fires, letter, train, usable, letters, n_bins=5, min_gain=0.03):
    out = solutions.coverage_by_commonness(fires, letter, train, usable, letters, n_bins, min_gain)
    return out | {"own": out["own"].flip(1)}


def _coverage_on_training_words(fires, letter, train, usable, letters, n_bins=5, min_gain=0.03):
    return solutions.coverage_by_commonness(fires, letter, ~train, usable, letters, n_bins, min_gain)


def _coverage_latent_number_is_the_letter(fires, letter, train, usable, letters, n_bins=5, min_gain=0.03):
    out = solutions.coverage_by_commonness(fires, letter, train, usable, letters, n_bins, min_gain)
    rows = [(~train & usable & (letter == c)).nonzero().flatten() for c in letters]
    groups = [fires[r, c].float().tensor_split(n_bins) for c, r in zip(letters, rows)]
    return out | {"own": t.stack([t.stack([part.mean() for part in group]) for group in groups])}


def _coverage_precision_on_all_words(fires, letter, train, usable, letters, n_bins=5, min_gain=0.03):
    out = solutions.coverage_by_commonness(fires, letter, train, usable, letters, n_bins, min_gain)
    on = [fires[:, solutions.find_letter_latents(fires[train], letter[train] == c)].any(1) for c in letters]
    return out | {"precision": t.stack([(letter[rows] == c).float().mean() for rows, c in zip(on, letters)])}


def _coverage_detectors_from_all_words(fires, letter, train, usable, letters, n_bins=5, min_gain=0.03):
    latents = {c: solutions.find_letter_latents(fires, letter == c) for c in letters}
    return _coverage_from(latents, fires, letter, train, usable, letters, n_bins)


def _coverage_ignores_min_gain(fires, letter, train, usable, letters, n_bins=5, min_gain=0.03):
    return solutions.coverage_by_commonness(fires, letter, train, usable, letters, n_bins)


def _coverage_first_latent_only(fires, letter, train, usable, letters, n_bins=5, min_gain=0.03):
    latents = {c: solutions.find_letter_latents(fires[train], letter[train] == c)[:1] for c in letters}
    return _coverage_from(latents, fires, letter, train, usable, letters, n_bins)


def _coverage_control_is_zero(fires, letter, train, usable, letters, n_bins=5, min_gain=0.03):
    out = solutions.coverage_by_commonness(fires, letter, train, usable, letters, n_bins, min_gain)
    return out | {"other": t.zeros_like(out["other"])}


def _coverage_control_is_the_letter_before(fires, letter, train, usable, letters, n_bins=5, min_gain=0.03):
    back = solutions.coverage_by_commonness(fires, letter, train, usable, letters[::-1], n_bins, min_gain)
    return solutions.coverage_by_commonness(fires, letter, train, usable, letters, n_bins, min_gain) | {"other": back["other"].flip(0)}


def _coverage_from(latents, fires, letter, train, usable, letters, n_bins):
    out = {"own": [], "other": [], "precision": []}
    for k, c in enumerate(letters):
        rows = (~train & usable & (letter == c)).nonzero().flatten()
        for key, source in [("own", c), ("other", letters[(k + 1) % len(letters)])]:
            covered = fires[rows][:, latents[source]].any(1).float()
            out[key].append(t.stack([group.mean() for group in covered.tensor_split(n_bins)]))
        on = fires[:, latents[c]].any(1) & ~train
        out["precision"].append((letter[on] == c).float().mean())
    return {key: t.stack(values) for key, values in out.items()}


# split_without_holes


def _split_one_latent_per_common_word(n_own=100):
    common = n_own // 5
    fires = t.zeros(n_own, common + 1, dtype=t.bool)
    fires[:common, :common] = t.eye(common, dtype=t.bool)
    fires[common:, common] = True
    return fires


def _split_with_holes(n_own=100):
    fires = solutions.split_without_holes(n_own)
    return fires[:, :1]


def _split_in_two_halves(n_own=100):
    fires = t.zeros(n_own, 2, dtype=t.bool)
    fires[: n_own // 5, 0] = True
    fires[n_own // 5 :, 1] = True
    return fires


def _split_the_rare_words(n_own=100):
    return solutions.split_without_holes(n_own).flip(0)


def _split_everything_small(n_own=100):
    return t.eye(n_own, dtype=t.bool)


# Bonus


def _heads_in_a_loop(z, W_enc):
    d_head = z.shape[2]
    return t.stack([z[:, h] @ W_enc[h * d_head : (h + 1) * d_head] for h in range(z.shape[1])], dim=1)


def _heads_axes_swapped(z, W_enc):
    n_heads, d_head = z.shape[1:]
    return t.einsum("nhd,dhf->nhf", z, W_enc.reshape(d_head, n_heads, -1))


def _heads_shared_equally(z, W_enc):
    total = z.flatten(1) @ W_enc
    return (total / z.shape[1])[:, None].repeat(1, z.shape[1], 1)


def _heads_first_rows_for_all(z, W_enc):
    return t.einsum("nhd,df->nhf", z, W_enc[: z.shape[2]])


def _effects_in_a_loop(W_dec, W_O, W_U):
    d_head = W_O.shape[1]
    return t.stack([W_dec[:, h * d_head : (h + 1) * d_head] @ W_O[h] @ W_U for h in range(len(W_O))], dim=1)


def _effects_axes_swapped(W_dec, W_O, W_U):
    n_heads, d_head, _ = W_O.shape
    return t.einsum("fdh,hdr,rv->fhv", W_dec.reshape(len(W_dec), d_head, n_heads), W_O, W_U)


def _effects_summed_over_heads(W_dec, W_O, W_U):
    total = _effects_in_a_loop(W_dec, W_O, W_U).sum(1, keepdim=True)
    return total.repeat(1, len(W_O), 1)


def _effects_same_head_for_all(W_dec, W_O, W_U):
    return _effects_in_a_loop(W_dec, W_O[:1].expand_as(W_O), W_U)


RIGHT = {
    "find_letter_latents": _find_with_sklearn,
    "dashboard": _dashboard_with_lists,
    "delete_latents": _delete_in_a_loop,
    "letter_margin": _margin_with_mask,
    "who_holds_it": _holds_word_by_word,
    "split_contribution": _split_with_a_projector,
    "compare_cuts": _compare_word_by_word,
    "runner_up": _runner_up_by_sorting,
    "save_the_lookup": _lookup_elsewhere,
    "swap_letter_piece": _swap_word_by_word,
    "coverage_by_commonness": _coverage_with_numpy,
    "split_without_holes": _split_one_latent_per_common_word,
    "head_contributions": _heads_in_a_loop,
    "head_logit_effects": _effects_in_a_loop,
}

WRONG = {
    "find_letter_latents": [_find_by_precision, _find_by_recall, _find_only_one, _find_best_singles],
    "dashboard": [_dashboard_random_from_all_words, _dashboard_random_from_the_top, _dashboard_favours_strong_words],
    "delete_latents": [
        _delete_with_wrong_sign,
        _delete_from_the_reconstruction,
        _delete_without_activation,
        _delete_only_the_first,
    ],
    "letter_margin": [_margin_raw_logit, _margin_mean_of_all, _margin_best_other],
    "who_holds_it": [
        _holds_the_most_active,
        _holds_without_skip,
        _holds_measured_on_the_same_prompt,
        _holds_chosen_again_on_b,
        _holds_edits_a_measures_b,
        _holds_two_strongest_only,
        _holds_untried_drops_are_zero,
    ],
    "split_contribution": [_split_forgets_the_length, _split_rest_is_everything, _split_one_size_for_all],
    "compare_cuts": [
        _compare_wrong_sign,
        _compare_rest_not_shortened,
        _compare_nan_where_the_latent_is_off,
        _compare_asks_once_too_often,
        _compare_mean_length,
        _compare_controls_lose_the_sign,
        _compare_controls_not_normalised,
    ],
    "runner_up": [
        _runner_up_is_the_top,
        _runner_up_second_in_the_ranking,
        _runner_up_masks_with_zero,
        _runner_up_in_place,
    ],
    "save_the_lookup": [
        lambda: {"short": (1.0, 5.0), "hat": (0.0, 0.0), "sand": (1.0, 0.0)},  # nothing with H near (0, 5)
        lambda: {"short": (1.0, 5.0), "hat": (-0.1, 4.4), "sand": (9.0, 9.0)},  # `hat` is nearest to (1, 0) as well
        lambda: {"short": (1.0, 5.0), "hat": (0.9, 4.2), "sand": (1.0, 0.0)},  # `hat` catches the shortened rest too
        lambda: {"short": (5.0, 1.0), "hat": (5.0, 0.0), "sand": (0.0, 1.0)},  # moved `short`
    ],
    "swap_letter_piece": [
        _swap_keeps_the_old_piece,
        _swap_new_direction_not_normalised,
        _swap_keeps_the_sign,
        _swap_scales_the_rest,
        _swap_ignores_the_factor,
    ],
    "coverage_by_commonness": [
        _coverage_counts_unusable_words,
        _coverage_rarest_first,
        _coverage_on_training_words,
        _coverage_latent_number_is_the_letter,
        _coverage_precision_on_all_words,
        _coverage_detectors_from_all_words,
        _coverage_first_latent_only,
        _coverage_ignores_min_gain,
        _coverage_control_is_zero,
        _coverage_control_is_the_letter_before,
    ],
    "split_without_holes": [_split_with_holes, _split_in_two_halves, _split_the_rare_words, _split_everything_small],
    "head_contributions": [_heads_axes_swapped, _heads_shared_equally, _heads_first_rows_for_all],
    "head_logit_effects": [_effects_axes_swapped, _effects_summed_over_heads, _effects_same_head_for_all],
}


@pytest.mark.parametrize("name", RIGHT)
def test_the_solution_passes(name):
    getattr(tests, f"test_{name}")(getattr(solutions, name))


@pytest.mark.parametrize("name", RIGHT)
def test_a_right_solution_written_differently_passes(name):
    getattr(tests, f"test_{name}")(RIGHT[name])


@pytest.mark.parametrize("name, wrong", [(name, f) for name, group in WRONG.items() for f in group])
def test_a_wrong_solution_fails(name, wrong):
    with pytest.raises((AssertionError, RuntimeError, IndexError, ValueError)):
        getattr(tests, f"test_{name}")(wrong)


def test_every_exercise_has_a_test_and_wrong_variants():
    exercise_tests = {name.removeprefix("test_") for name in vars(tests) if name.startswith("test_")}
    assert exercise_tests == set(RIGHT) == set(WRONG)
    assert min(len(group) for group in WRONG.values()) >= 3


class _TinyTokenizer:
    """Numbers instead of text: `w17` is token 17. Enough for `utils.Gemma`, and nothing to download."""

    bos_token_id = 2

    def __call__(self, text, add_special_tokens=False):
        ids = [100 + ord(c) for c in text]
        return type("Encoded", (), {"input_ids": ids})()

    def convert_tokens_to_ids(self, tokens):
        return [1000 + ord(token[-1]) for token in tokens]


@pytest.fixture(scope="module")
def tiny_gemma():
    from transformers import Gemma2Config, Gemma2ForCausalLM

    t.manual_seed(0)
    config = Gemma2Config(
        vocab_size=33_000, hidden_size=32, intermediate_size=48, num_hidden_layers=6, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, query_pre_attn_scalar=8, sliding_window=4096,
        attn_implementation="eager",
    )  # fmt: skip
    return utils.Gemma("cpu", model=Gemma2ForCausalLM(config), tokenizer=_TinyTokenizer())


@pytest.mark.parametrize("prompt", list(utils.PROMPTS))
@pytest.mark.parametrize("edit", [False, True])
def test_the_fast_gemma_agrees_with_transformers(tiny_gemma, prompt, edit):
    """The shared text before the word is computed once. That mustn't change a clean or an edited answer."""
    words = t.arange(5000, 5007)
    new = 8 * t.randn(len(words), 32, generator=t.Generator().manual_seed(1)) if edit else None
    before, after = (tiny_gemma.tokenizer(text).input_ids for text in utils.PROMPTS[prompt])
    before = [tiny_gemma.tokenizer.bos_token_id, *before]
    tokens = t.tensor([[*before, word, *after] for word in words.tolist()])
    seen = {}

    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        seen["x"] = hidden[:, len(before)].clone()
        if edit:
            hidden = hidden.clone()
            hidden[:, len(before)] = new
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    handle = tiny_gemma.model.model.layers[utils.LAYER].register_forward_hook(hook)
    try:
        with t.no_grad():
            logits = tiny_gemma.model(input_ids=tokens, logits_to_keep=1).logits[:, -1]
    finally:
        handle.remove()
    answers = tiny_gemma.answer(words, prompt, replace=new)
    t.testing.assert_close(answers.letter_logits, logits[:, tiny_gemma.letter_ids], atol=2e-5, rtol=0)
    assert t.equal(answers.top_token, logits.argmax(1))
    t.testing.assert_close(tiny_gemma.read(words, prompt), seen["x"], atol=2e-5, rtol=0)
    if edit:
        assert (answers.letter_logits - tiny_gemma.answer(words, prompt).letter_logits).abs().max() > 1e-4
