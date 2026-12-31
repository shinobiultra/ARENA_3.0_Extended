"""11.2 CCA, SVCCA and alignment: the section's tests against the solutions, and wrong variants that must fail.

No model is downloaded: the native hook runs on a tiny fake model, and everything else on known correlations,
library identities and hand-worked rows.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest
import torch as t

PART = "chapter11_representation_geometry.exercises.part2_cca_svcca_alignment"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


@pytest.fixture(autouse=True)
def float32_default():
    previous = t.get_default_dtype()
    t.set_default_dtype(t.float32)
    yield
    t.set_default_dtype(previous)


def variant(sol, name, old, new):
    """The solution function `name` with one piece of its source replaced: a deliberately wrong version."""
    source = textwrap.dedent(inspect.getsource(getattr(sol, name)))
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    namespace = dict(vars(sol))
    exec(compile(source.replace(old, new), name, "exec"), namespace)
    return namespace[name]


def fails(test, *args):
    try:
        test(*args)
    except Exception:  # a wrong variant may fail by assertion or by crashing
        return True
    return False


def names(fn):
    return list(inspect.signature(fn).parameters)


ALL = [
    name
    for name in dir(importlib.import_module(PART + ".tests"))
    if name.startswith("test_") and callable(getattr(importlib.import_module(PART + ".tests"), name))
]


@pytest.mark.parametrize("test_name", ALL)
def test_every_section_test_passes_with_the_solutions(sol, tests_mod, test_name):
    test = getattr(tests_mod, test_name)
    test(*[getattr(sol, parameter) for parameter in names(test)])


# --- Wrong variants: each must fail the test of the function it breaks ---------------------------------------------

WHITEN = "test_whitening_covariance_rank_and_training_only_fit"
CUTOFF = "test_svcca_variance_cutoff_can_remove_a_low_variance_feature"
KNOWN = "test_canonical_correlations_match_known_oracle_under_affine_maps"
HELDOUT = "test_heldout_direction_is_fixed_and_negative_correlation_is_visible"
TRANSPORT = "test_canonical_transport_equals_exact_linear_map_and_zero_rank_noop"
RIDGE = "test_ridge_transport_matches_primal_oracle_and_unpenalized_intercept"
KL = "test_distribution_kl_uses_full_vocabulary_and_correct_orientation"
HOOK = "test_transport_hook_adds_the_mapped_difference_at_the_last_position"
RATE = "test_name_change_rate_uses_the_whole_vocabulary"
SCORE = "test_name_score_is_other_minus_original"
CARRIERS = "test_compare_carriers_uses_the_right_layer_direction_and_length"
TABLE = "test_name_table_marks_both_names_and_ignores_strangers"
WP = "test_wasserstein_procrustes_recovers_a_hidden_rotation_and_pairing"

WRONG = [
    ("svd_whitener", WHITEN, "(len(x) - 1) ** 0.5 / singular[:retained]", "1 / singular[:retained]"),
    ("svd_whitener", WHITEN, "mean = x.mean(0)", "mean = t.zeros_like(x.mean(0))"),
    ("svd_whitener", WHITEN, "tolerance = max(x.shape) * t.finfo(x.dtype).eps * singular[0]", "tolerance = 0.9 * singular[0]"),
    ("svd_whitener", CUTOFF, "singular[:rank].square() / singular[:rank].square().sum()", "singular[:rank] / singular[:rank].sum()"),
    ("svd_whitener", CUTOFF, "    if max_rank is not None:\n        retained = min(retained, max_rank)\n", ""),
    ("fit_cca", KNOWN, "t.linalg.svd(qx.T @ qy / (len(x) - 1), full_matrices=False)", "t.linalg.svd(x.T @ y / (len(x) - 1), full_matrices=False)"),
    ("fit_cca", KNOWN, 'x_map = left["whitening"] @ u[:, :count]', 'x_map = left["whitening"][:, :count]'),
    ("heldout_correlations", HELDOUT, '@ fit["y_map"]\n    )', '@ fit["y_map"]\n    ).abs()'),
    ("paired_column_correlations", HELDOUT, "t.full_like(denominator, t.nan)", "t.zeros_like(denominator)"),
    ("fit_procrustes", "test_procrustes_preserves_lengths_and_cannot_undo_anisotropic_scaling", '"rotation": u @ vh', '"rotation": vh.T @ u.T'),
    ("cca_difference_transport", TRANSPORT, '* fit["correlations"][:count]', ""),
    ("cca_difference_transport", TRANSPORT, 'fit["x_map"][:, :count]', 'fit["x_map"]'),
    ("fit_ridge_transport", RIDGE, "my = y.mean(0)", "my = t.zeros_like(y.mean(0))"),
    ("fit_ridge_transport", RIDGE, "ridge * t.eye(", "0 * t.eye("),
    ("distribution_kl", KL, "(logp.exp() * (logp - logq)).sum(-1)", "(logq.exp() * (logq - logp)).sum(-1)"),
    ("distribution_kl", KL, "logp = target_logits.log_softmax(-1)", "logp = target_logits"),
    ("transport_hook", HOOK, "changed[:, -1] += edit.to(changed)", "changed[:, -1] = edit.to(changed)"),
    ("transport_hook", HOOK, "changed[:, -1] += edit.to(changed)", "changed[:, 0] += edit.to(changed)"),
    ("transport_hook", HOOK, "changed[:, -1] += edit.to(changed)", "changed += edit.to(changed)[:, None]"),
    ("transport_hook", HOOK, "changed = args[0].clone()", "changed = args[0]"),
    ("transport_hook", HOOK, "edit = delta @ mapping", "edit = delta @ mapping.T"),
    ("name_change_rate", RATE, "logits.argmax(-1).eq(name_ids.to(logits.device)).float().mean()", "logits.topk(3, -1).indices.eq(name_ids[:, None]).any(-1).float().mean()"),
    ("name_change_rate", RATE, "logits.argmax(-1).eq(name_ids.to(logits.device)).float().mean()", "(logits.gather(1, name_ids[:, None]).squeeze(1) > logits.mean(-1)).float().mean()"),
    ("fit_cca", KNOWN, "svd_whitener(x, variance_fraction, max_rank)", "svd_whitener(x)"),
    ("transport_hook", HOOK, "return (changed, *args[1:])", "return (changed,)"),
    ("transport_hook", HOOK, "changed[:, -1] += edit.to(changed)", "changed = changed.to(edit)\n        changed[:, -1] += edit"),
    ("name_score", SCORE, "logits[rows, other_ids] - logits[rows, original_ids]", "logits[rows, original_ids] - logits[rows, other_ids]"),
    ("name_score", SCORE, "logits[rows, other_ids] - logits[rows, original_ids]", "logits[rows, other_ids]"),
    ("name_score", SCORE, "logits[rows, other_ids] - logits[rows, original_ids]", "(logits[rows, other_ids] - logits[rows, original_ids]).mean()"),
    ("name_score", SCORE, "logits[rows, other_ids] - logits[rows, original_ids]", "logits.softmax(-1)[rows, other_ids] - logits.softmax(-1)[rows, original_ids]"),
    # the carriers: wrong direction, wrong layer, unmapped edit, one length for all sentences, unscaled noise, the edit itself as "noise", an ignored generator
    ("compare_carriers", CARRIERS, "states[donors, source_layer] - states[:, source_layer]", "states[:, source_layer] - states[donors, source_layer]"),
    ("compare_carriers", CARRIERS, "states[donors, source_layer] - states[:, source_layer]", "states[donors, target_layer] - states[:, target_layer]"),
    ("compare_carriers", CARRIERS, '"own layers": run(source_layer, keep)', '"own layers": run(target_layer, keep)'),
    ("compare_carriers", CARRIERS, '"own layers": run(source_layer, keep)', '"own layers": run(source_layer, carry)'),
    ("compare_carriers", CARRIERS, '"map": run(target_layer, carry)', '"map": run(source_layer, carry)'),
    ("compare_carriers", CARRIERS, 'transport_hook(mapping, difference[start:stop])', 'transport_hook(mapping, difference[: stop - start])'),
    ("compare_carriers", CARRIERS, "* edit.norm(dim=-1, keepdim=True)", "* edit.norm(dim=-1, keepdim=True).mean()"),
    ("compare_carriers", CARRIERS, "* edit.norm(dim=-1, keepdim=True)", "* difference.norm(dim=-1, keepdim=True)"),
    ("compare_carriers", CARRIERS, "noise / noise.norm(dim=-1, keepdim=True) * edit.norm(dim=-1, keepdim=True)", "noise"),
    ("compare_carriers", CARRIERS, "t.randn(edit.shape, generator=generator, dtype=edit.dtype)", "edit.clone()"),
    ("compare_carriers", CARRIERS, "t.randn(edit.shape, generator=generator, dtype=edit.dtype)", "t.randn(edit.shape[1:], generator=generator, dtype=edit.dtype).expand(edit.shape)"),
    ("compare_carriers", CARRIERS, "t.randn(edit.shape, generator=generator, dtype=edit.dtype)", "t.randn(edit.shape, generator=t.Generator().manual_seed(0), dtype=edit.dtype)"),
    ("compare_carriers", CARRIERS, "t.randn(edit.shape", "t.rand(edit.shape"),
    ("compare_carriers", CARRIERS, "noise = t.randn(edit.shape, generator=generator, dtype=edit.dtype)", "noise = edit + 0.25 * edit.norm(dim=-1, keepdim=True) * t.randn(edit.shape, generator=generator, dtype=edit.dtype)"),
    ("name_table", TABLE, "t.cat([original, other], dim=1)", "t.cat([other, original], dim=1)"),
    ("name_table", TABLE, "t.cat([original, other], dim=1)", "(original | other)"),
    ("name_table", TABLE, ".double()", ".float()"),
    ("match_rows", WP, "rows, columns = linear_sum_assignment(t.cdist(a, b).pow(2).cpu().numpy())\n    return t.as_tensor(columns[np.argsort(rows)])", "return t.cdist(a, b).argmin(1)"),
    ("wasserstein_procrustes", WP, "matched = match_rows(x @ rotation, y)", "matched = t.arange(len(x))"),
    ("retrieval_accuracy", WP, "argmin(1) == true_match", "argmin(1) == t.arange(len(x))"),
]


@pytest.mark.parametrize("function, test_name, old, new", WRONG, ids=[f"{w[0]}-{i}" for i, w in enumerate(WRONG)])
def test_wrong_variants_fail(sol, tests_mod, function, test_name, old, new):
    test = getattr(tests_mod, test_name)
    wrong = variant(sol, function, old, new)
    arguments = [wrong if parameter == function else getattr(sol, parameter) for parameter in names(test)]
    assert fails(test, *arguments), f"a wrong {function} ({new!r}) passed {test_name}"


# --- Correct answers written differently: each must pass -----------------------------------------------------------


def test_other_correct_answers_pass(sol, tests_mod):
    def score(logits, other_ids, original_ids):
        return (logits.gather(1, other_ids[:, None]) - logits.gather(1, original_ids[:, None])).squeeze(1)

    getattr(tests_mod, SCORE)(score)

    def table(rows, names):
        out = t.zeros(len(rows), 2 * len(names), dtype=t.float64)
        for i, row in enumerate(rows):
            for offset, key in ((0, "original"), (len(names), "other")):
                if row[key] in names:
                    out[i, offset + names.index(row[key])] = 1
        return out

    getattr(tests_mod, TABLE)(table)

    def carriers(run, states, donors, mapping, source_layer, target_layer, generator):
        """The own-layers run puts the donor's state in, the runs come in another order, and the hooks are written by hand."""
        def add(values):
            def make_hook(start, stop):
                def hook(module, args):
                    x = args[0].clone()
                    x[:, -1, :] = x[:, -1, :] + values[start:stop].to(x)
                    return (x,) + tuple(args[1:])

                return hook

            return make_hook

        def put(start, stop):
            def hook(module, args):
                x = args[0].clone()
                x[:, -1] = states[donors, source_layer][start:stop].to(x)
                return (x,) + tuple(args[1:])

            return hook

        edit = t.einsum("nd,de->ne", states[donors, source_layer] - states[:, source_layer], mapping)
        random = t.nn.functional.normalize(t.randn(*edit.shape, generator=generator), dim=-1).to(edit) * edit.norm(dim=-1)[:, None]
        return {"random": run(target_layer, add(random)), "map": run(target_layer, add(edit)), "own layers": run(source_layer, put)}

    getattr(tests_mod, CARRIERS)(carriers)


# --- The prompts and the helpers -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def utils_mod():
    return importlib.import_module(PART + ".utils")


def test_groups_of_sentences_are_what_the_text_says(utils_mod):
    u = utils_mod
    train = u.make_rows(u.TRAIN_TEMPLATES, u.ring(u.FAMILIAR_NAMES), "training")
    familiar = u.make_rows(u.CHECK_TEMPLATES, u.ring(u.FAMILIAR_NAMES), "familiar pairs")
    new_pairs = u.make_rows(u.CHECK_TEMPLATES, u.ring(u.FAMILIAR_NAMES, step=5), "new pairs")
    new_names = u.make_rows(u.CHECK_TEMPLATES, u.ring(u.NEW_NAMES), "new names")
    assert [len(rows) for rows in (train, familiar, new_pairs, new_names)] == [72, 72, 72, 48]
    pairs = lambda rows: {frozenset((r["original"], r["other"])) for r in rows}
    assert pairs(familiar) == pairs(train)
    assert not pairs(new_pairs) & pairs(train) and {n for p in pairs(new_pairs) for n in p} == set(u.FAMILIAR_NAMES)
    assert not {n for p in pairs(new_names) for n in p} & set(u.FAMILIAR_NAMES)
    assert not {r["prompt"] for r in train} & {r["prompt"] for r in familiar + new_pairs + new_names}
    assert not set(u.MORE_NAMES) & set(u.FAMILIAR_NAMES + u.NEW_NAMES) and len(set(u.MORE_NAMES)) == len(u.MORE_NAMES)
    assert all(not text.startswith("{") for text in u.TRAIN_TEMPLATES + u.CHECK_TEMPLATES), "GPT-2 fails the task when a sentence starts with a name"
    rows = familiar + new_pairs
    donors = u.donor_indices(rows)
    for i, j in enumerate(donors):
        assert donors[j] == i and i != j
        assert rows[i]["original"] == rows[j]["other"] and rows[i]["template"] == rows[j]["template"] and rows[i]["group"] == rows[j]["group"]
    for i, j in enumerate(u.another_pair(rows).tolist()):
        assert (rows[i]["template"], rows[i]["order"], rows[i]["group"]) == (rows[j]["template"], rows[j]["order"], rows[j]["group"])
        assert not {rows[i]["original"], rows[i]["other"]} & {rows[j]["original"], rows[j]["other"]}, "the borrowed edit must come from two other names"


def tiny_gpt2(utils_mod, monkeypatch):
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(utils_mod, "DEVICE", t.device("cpu"))
    t.manual_seed(0)
    config = transformers.GPT2Config(n_layer=4, n_embd=16, n_head=2, vocab_size=60, n_positions=32, attn_implementation="eager")
    return transformers.GPT2LMHeadModel(config).eval()


def test_swapping_the_last_position_or_all_others_is_one_experiment(utils_mod, sol, monkeypatch):
    """The lesson's deduction: sentence i with j's last state is sentence j with i's earlier states."""
    model = tiny_gpt2(utils_mod, monkeypatch)
    ids = t.randint(0, 60, (6, 7), generator=t.Generator().manual_seed(1))
    batches = [{"input_ids": ids[a : a + 3], "attention_mask": t.ones(3, 7, dtype=t.long)} for a in (0, 3)]
    donors = t.tensor([1, 0, 3, 2, 5, 4])
    states, logits = utils_mod.capture_states(model, batches)
    assert states.shape == (6, 5, 7, 16)
    for layer in range(1, 4):
        last_only = utils_mod.run_with_hook(model, batches, layer, lambda a, b: utils_mod.replace_hook(states[donors, layer, -1][a:b]))

        def earlier(a, b):
            def hook(module, args):
                x = args[0].clone()
                x[:, :-1] = states[donors, layer][a:b, :-1]
                return (x, *args[1:])

            return hook

        earlier_only = utils_mod.run_with_hook(model, batches, layer, earlier)
        t.testing.assert_close(last_only, earlier_only[donors], atol=1e-5, rtol=1e-5)
        assert not t.allclose(last_only, logits, atol=1e-4)
    nothing = utils_mod.run_with_hook(model, batches, 2, lambda a, b: utils_mod.replace_hook(states[:, 2, -1][a:b]))
    t.testing.assert_close(nothing, logits, atol=1e-5, rtol=1e-5)


def test_state_after_hook_reads_the_edited_run(utils_mod, sol, monkeypatch):
    """What arrives at a later layer: nothing for a zero edit, the edit itself at its own layer, and the donor's state once every position is the donor's."""
    model = tiny_gpt2(utils_mod, monkeypatch)
    ids = t.randint(0, 60, (4, 7), generator=t.Generator().manual_seed(2))
    batches = [{"input_ids": ids, "attention_mask": t.ones(4, 7, dtype=t.long)}]
    states, _ = utils_mod.capture_states(model, batches)
    eye, zero, edit = t.eye(16, dtype=t.float64), t.zeros(4, 16, dtype=t.float64), t.randn(4, 16, dtype=t.float64)
    read = lambda layer, hook, at: utils_mod.state_after_hook(model, batches, layer, hook, at).to(states.dtype)
    t.testing.assert_close(read(1, lambda a, b: sol.transport_hook(eye, zero[a:b]), 3), states[:, 3, -1], atol=1e-5, rtol=1e-5)
    assert not t.allclose(read(1, lambda a, b: sol.transport_hook(eye, edit[a:b]), 3), states[:, 3, -1], atol=1e-3)
    donors = t.tensor([1, 0, 3, 2])

    def everything(a, b):
        return lambda module, args: (states[donors, 1][a:b].to(args[0]), *args[1:])

    t.testing.assert_close(read(1, everything, 3), states[donors, 3, -1], atol=1e-5, rtol=1e-5)


def test_same_size_noise_and_pair_interval(utils_mod):
    edit = t.randn(8, 5, dtype=t.float64) * t.arange(1, 9)[:, None]
    noise = utils_mod.same_size_noise(edit, 3)
    t.testing.assert_close(noise.norm(dim=-1), edit.norm(dim=-1))
    assert t.nn.functional.cosine_similarity(noise, edit).abs().min() < 0.95
    rows = [{"group": "g", "pair": p} for p in range(6) for _ in range(4)]
    low, high = utils_mod.pair_interval(t.tensor([float(r["pair"]) for r in rows]), rows)
    assert low < 2.5 < high and low > 0 and high < 5
    assert utils_mod.pair_interval(t.ones(24), rows) == (1.0, 1.0)


def test_a_name_table_moves_nothing_for_strangers(sol):
    """Quiz Q4 is fixed by this: two unknown names give two empty rows, so the carried difference is exactly zero."""
    rows = [{"original": "Zoe", "other": "Yan"}, {"original": "Yan", "other": "Zoe"}]
    table = sol.name_table(rows, ["Ann", "Bob"])
    assert t.equal(table[[1, 0]] - table, t.zeros(2, 4, dtype=t.float64))
