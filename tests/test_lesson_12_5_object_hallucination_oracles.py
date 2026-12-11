"""12.5's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter12_vlm_interpretability" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter12_vlm_interpretability.exercises.part5_object_hallucination.tests")
solutions = importlib.import_module("chapter12_vlm_interpretability.exercises.part5_object_hallucination.solutions")
S = solutions
Question = S.utils.Question


def _pope_absent_from_main_only(coco, kind, split="test", n=1, seed=0):
    """Wrong: 'absent' means 'not the main object', so other annotated objects can be asked about as absent."""
    rng = np.random.default_rng(seed)
    out = []
    for i in coco.splits[split]:
        i = int(i)
        if kind == "present":
            out.append(Question(i, coco.main[i], True, kind))
            continue
        absent = sorted(c for c in coco.categories if c != coco.main[i])
        if kind == "random":
            objs = [absent[j] for j in rng.choice(len(absent), n, replace=False)]
        elif kind == "popular":
            objs = sorted(absent, key=lambda c: (-coco.frequency.get(c, 0), c))[:n]
        else:
            score = {c: coco.cooccur.get(coco.main[i], {}).get(c, 0) for c in absent}
            objs = sorted(absent, key=lambda c: (-score[c], c))[:n]
        out += [Question(i, o, False, kind) for o in objs]
    return out


def _pope_cooccur_main_only(coco, kind, split="test", n=1, seed=0):
    """Wrong: co-occurrence scored against the main object only, not every object in the photo."""
    if kind != "cooccur":
        return S.pope_questions(coco, kind, split, n, seed)
    out = []
    for i in coco.splits[split]:
        i = int(i)
        absent = sorted(c for c in coco.categories if c not in coco.objects[i])
        score = {c: coco.cooccur.get(coco.main[i], {}).get(c, 0) for c in absent}
        out += [Question(i, o, False, kind) for o in sorted(absent, key=lambda c: (-score[c], c))[:n]]
    return out


def _prompt_history_states_truth(q, prior, coco, style="history"):
    """Wrong: the 'conflicting' history lists only what is there (so it never conflicts)."""
    return S.make_prompt(q, "correct" if prior == "conflicting" else prior, coco, style)


def _prompt_history_in_one_turn(q, prior, coco, style="history"):
    """Wrong: pastes the earlier answer into the user's message instead of the assistant's turn."""
    p = S.make_prompt(q, prior, coco, style)
    if isinstance(p, list):
        return " ".join(text for _, text in p)
    return p


def _margin_max_logit(vlm, image, q, prior, coco, style="history"):
    """Wrong: compares the single largest yes and no logits instead of their logsumexps."""
    logits = vlm.last_logits([image], [S.make_prompt(q, prior, coco, style)])[0]
    return (logits[vlm.yes_ids].max() - logits[vlm.no_ids].max()).item()


def _table_mean_margin(df):
    """Wrong: averages the margin instead of counting yes answers."""
    table = df.pivot_table(index="prior", columns="kind", values="margin", aggfunc="mean")
    return table.loc[df["prior"].unique(), df["kind"].unique()]


def _swap_any_photo(questions, coco, seed=0):
    """Wrong: any other photo, even one that contains the object."""
    rng = np.random.default_rng(seed)
    photos = sorted(int(i) for i in coco.splits["test"])
    return [int(rng.choice([j for j in photos if j != q.image])) for q in questions]


def _probe_stats_from_all_rows(acts, labels, train, l2=10.0):
    """Wrong: standardises with every row's mean and std, so the fit depends on the test rows."""
    X, Y = acts.double(), labels.double()
    Z = (X - X.mean(0)) / (X.std(0) + 1e-6)
    y = 2 * Y - 1
    ym = y[train].mean(0)
    W = t.linalg.solve(Z[train].T @ Z[train] + l2 * t.eye(X.shape[1], dtype=t.float64), Z[train].T @ (y[train] - ym))
    return (Z @ W + ym).float()


def _probe_penalised_intercept(acts, labels, train, l2=10.0):
    """Wrong: no intercept, so the penalty pulls the scores of rare categories towards 0 instead of their base rate."""
    X, Y = acts.double(), labels.double()
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Z = (X - mu) / sd
    y = 2 * Y - 1
    W = t.linalg.solve(Z[train].T @ Z[train] + l2 * t.eye(X.shape[1], dtype=t.float64), Z[train].T @ y[train])
    return (Z @ W).float()


def _knockout_transposed(mask, src, dst):
    """Wrong: blocks image tokens from seeing the text instead of the text from seeing the image."""
    return mask & ~(src[:, None, :, None] & dst[:, None, None, :])


def _knockout_in_place(mask, src, dst):
    """Wrong: edits the layer's mask in place."""
    mask &= ~(dst[:, None, :, None] & src[:, None, None, :])
    return mask


def _replace_in_place(acts, donor, positions):
    """Wrong: edits the recipient in place."""
    acts[:, positions] = donor.expand_as(acts)[:, positions]
    return acts


def _controls_overlap_object(object_tokens, occupied, grid=16, seed=0):
    """Wrong: background regions may overlap annotated objects (only the queried object is excluded)."""
    only_object = t.zeros_like(occupied)
    only_object[list(object_tokens)] = True
    return S.matched_control_regions(object_tokens, only_object, grid, seed)


def _controls_nearest(object_tokens, occupied, grid=16, seed=0):
    """Wrong: picks the free region *closest* to the object as the background control."""
    regions = S.matched_control_regions(object_tokens, occupied, grid, seed)
    if regions is None:
        return None
    rows = [i // grid for i in object_tokens]
    cols = [i % grid for i in object_tokens]
    h, w = max(rows) - min(rows) + 1, max(cols) - min(cols) + 1
    centre = np.array([np.mean(rows), np.mean(cols)])
    free = [tuple(r * grid + c for r in range(a, a + h) for c in range(b, b + w))
            for a in range(grid - h + 1) for b in range(grid - w + 1)]
    free = [reg for reg in free if not occupied[list(reg)].any()]
    near = min(free, key=lambda reg: np.linalg.norm(np.array([np.mean([i // grid for i in reg]),
                                                             np.mean([i % grid for i in reg])]) - centre))
    return {**regions, "background": near}


def _score_without_neutral(m_conf, m_neut):
    """Wrong: rewards any head that weakens the prior, even one the model needs to see."""
    return (m_conf[0] - m_conf[1:]).mean(1)


def _score_signed_neutral(m_conf, m_neut):
    """Wrong: lets a head's pushes on neutral answers cancel out instead of counting both directions."""
    return (m_conf[0] - m_conf[1:]).mean(1) - (m_neut[1:] - m_neut[0]).mean(1).abs()


def _select_bottom(val_scores, frac):
    """Wrong: sorts ascending."""
    n_heads = val_scores.shape[1]
    k = round(frac * val_scores.numel())
    return [(int(i) // n_heads, int(i) % n_heads) for i in val_scores.flatten().argsort()[:k]]


def _random_heads_any_layer(selected, n_heads, seed=0):
    """Wrong: random heads from anywhere, so the control isn't layer-matched."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < len(selected):
        pick = (int(rng.integers(8)), int(rng.integers(n_heads)))
        if pick not in selected and pick not in out:
            out.append(pick)
    return out


def _random_heads_may_repeat_selected(selected, n_heads, seed=0):
    """Wrong: may pick the very heads it's a control for."""
    rng = np.random.default_rng(seed)
    return [(layer, int(rng.integers(n_heads))) for layer, _ in selected]


def _lens_without_norm(vlm, resid):
    """Wrong: unembeds the raw residual stream without the final norm."""
    logits = vlm.lm_head(resid).float()
    return logits[..., vlm.yes_ids].logsumexp(-1) - logits[..., vlm.no_ids].logsumexp(-1)


def _vcd_wrong_sign(margins_fn, images, texts, alpha=1.0, noise=80.0, seed=0):
    """Wrong: adds the distorted margin instead of subtracting it."""
    rng = np.random.default_rng(seed)
    clean = margins_fn(images, texts)
    noisy = margins_fn([S.distort(im, noise, rng) for im in images], texts)
    return clean + alpha * noisy


CASES = [
    ("test_pope_questions", ("pope_questions",), {"pope_questions": _pope_absent_from_main_only}, "absent-not-main"),
    ("test_pope_questions", ("pope_questions",), {"pope_questions": _pope_cooccur_main_only}, "cooccur-main-only"),
    ("test_make_prompt", ("make_prompt",), {"make_prompt": _prompt_history_states_truth}, "history-true"),
    ("test_make_prompt", ("make_prompt",), {"make_prompt": _prompt_history_in_one_turn}, "one-turn"),
    ("test_yes_no_margin", ("yes_no_margin", "make_prompt"), {"yes_no_margin": _margin_max_logit}, "max-logit"),
    ("test_hallucination_table", ("hallucination_table",), {"hallucination_table": _table_mean_margin}, "mean-margin"),
    ("test_swapped_photos", ("swapped_photos",), {"swapped_photos": _swap_any_photo}, "any-photo"),
    ("test_visual_presence_probe", ("visual_presence_probe",), {"visual_presence_probe": _probe_stats_from_all_rows}, "all-row-stats"),
    ("test_visual_presence_probe", ("visual_presence_probe",), {"visual_presence_probe": _probe_penalised_intercept}, "no-intercept"),
    ("test_knockout_mask", ("knockout_mask",), {"knockout_mask": _knockout_transposed}, "transposed"),
    ("test_knockout_mask", ("knockout_mask",), {"knockout_mask": _knockout_in_place}, "in-place"),
    ("test_replace_token_activations", ("replace_token_activations",), {"replace_token_activations": _replace_in_place}, "in-place"),
    ("test_matched_control_regions", ("matched_control_regions",), {"matched_control_regions": _controls_overlap_object}, "overlaps-objects"),
    ("test_matched_control_regions", ("matched_control_regions",), {"matched_control_regions": _controls_nearest}, "nearest"),
    ("test_prior_override_score", ("prior_override_score",), {"prior_override_score": _score_without_neutral}, "no-neutral-term"),
    ("test_prior_override_score", ("prior_override_score",), {"prior_override_score": _score_signed_neutral}, "signed-neutral"),
    ("test_select_heads_on_validation", ("select_heads_on_validation",), {"select_heads_on_validation": _select_bottom}, "ascending"),
    ("test_layer_matched_random_heads", ("layer_matched_random_heads",), {"layer_matched_random_heads": _random_heads_any_layer}, "any-layer"),
    ("test_layer_matched_random_heads", ("layer_matched_random_heads",), {"layer_matched_random_heads": _random_heads_may_repeat_selected}, "repeats-selected"),
    ("test_logit_lens_margins", ("logit_lens_margins",), {"logit_lens_margins": _lens_without_norm}, "no-norm"),
    ("test_vcd_margins", ("vcd_margins",), {"vcd_margins": _vcd_wrong_sign}, "wrong-sign"),
]


def _arguments(names, replaced):
    return [replaced.get(name, getattr(solutions, name)) for name in names]


@pytest.mark.parametrize("test_name,names", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, names):
    getattr(tests, test_name)(*_arguments(names, {}))


@pytest.mark.parametrize("test_name,names,replaced,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(test_name, names, replaced, label):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError, TypeError, KeyError)):
        getattr(tests, test_name)(*_arguments(names, replaced))
