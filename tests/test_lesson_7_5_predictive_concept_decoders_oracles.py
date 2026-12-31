"""7.5's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch as t
import torch.nn.functional as F
from transformer_lens import HookedTransformer, HookedTransformerConfig

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter7_activation_to_language" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter7_activation_to_language.exercises.part5_predictive_concept_decoders.tests")
solutions = importlib.import_module("chapter7_activation_to_language.exercises.part5_predictive_concept_decoders.solutions")
utils = importlib.import_module("chapter7_activation_to_language.exercises.part5_predictive_concept_decoders.utils")
S = solutions


def _topk_without_relu(pre, k):
    """Wrong: keeps the top k values even when they are negative."""
    values, indices = pre.topk(k, dim=-1)
    return t.zeros_like(pre).scatter(-1, indices, values)


def _auroc_ordinal_ranks(scores, labels):
    """Wrong: ties broken by position instead of averaged."""
    scores, labels = scores.detach().float().cpu(), labels.detach().cpu().bool()
    ranks = t.empty_like(scores)
    ranks[scores.argsort()] = t.arange(1, len(scores) + 1, dtype=t.float)
    n_pos, n_neg = labels.sum().item(), (~labels).sum().item()
    return (ranks[labels].sum().item() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def _readout_plain_accuracy(X_train, y_train, X_test, y_test, l2=1.0):
    """Wrong: plain accuracy, so imbalanced labels score the majority rate."""
    X_train, X_test = X_train.float(), X_test.float()
    mean, std = X_train.mean(0), X_train.std(0) + 1e-6
    X_train, X_test = (X_train - mean) / std, (X_test - mean) / std
    y = 2 * y_train.float() - 1
    w = t.linalg.solve(X_train.T @ X_train + l2 * t.eye(X_train.shape[1]), X_train.T @ (y - y.mean()))
    pred = (X_test @ w + y.mean()) > 0
    return (pred == y_test.bool()).float().mean().item()


def _concept_vector_vs_overall_mean(acts, z, j):
    """Wrong: active mean minus the overall mean, not minus the inactive mean."""
    return acts[z[:, j] > 0].mean(0) - acts.mean(0)


def _planted_effects_added(decoder, behaviour_fn, acts, vec):
    """Wrong: adds the vector instead of subtracting it."""
    return S.planted_effects(decoder, behaviour_fn, acts, -vec)


def _planted_effects_logits(decoder, behaviour_fn, acts, vec):
    """Wrong: predicted changes in raw logits."""
    with t.no_grad():
        return (decoder(acts - vec) - decoder(acts)).flatten(), (behaviour_fn(acts - vec) - behaviour_fn(acts)).flatten()


# --- split_by_place: the control has to match the length, the place, and be more than one draw


def _split(run, v, places, n_random=3, seed=0, scale=True, control_place=None, repeat=False, sign=-1, subtract_clean=True):
    generator = t.Generator().manual_seed(seed)
    draws = [t.randn(v.shape, generator=generator) for _ in range(n_random)]
    if repeat:
        draws = [draws[0]] * n_random
    if scale:
        draws = [r * v.norm() / r.norm() for r in draws]
    clean = run(None, places[0]) if subtract_clean else 0
    return {
        place: {
            "vector": run(lambda a: a + sign * v, place) - clean,
            "random": t.stack([run(lambda a: a - r, control_place or place) - clean for r in draws]),
        }
        for place in places
    }


def _split_new_draws_everywhere(run, v, places, n_random=3, seed=0):
    """Right, written differently: new random vectors for every place, results filled in one by one."""
    out = {}
    untouched = run(None, places[-1])
    for place in reversed(places):
        random_changes = []
        for _ in range(n_random):
            direction = t.rand_like(v) - 0.5
            direction = direction / direction.square().sum().sqrt() * v.square().sum().sqrt()
            random_changes.append(run(lambda acts, d=direction: acts + d, place) - untouched)
        out[place] = {"random": t.stack(random_changes, 0), "vector": run(lambda acts: acts.sub(v), place) - untouched}
    return out


def _split_one_generator_for_all(run, v, places, n_random=3, seed=0):
    """Right: one seeded generator that goes on drawing from place to place. It once drew the test's own v at seed 0."""
    generator, clean = t.Generator().manual_seed(seed), run(None, places[0])
    changes = {}
    for place in places:
        noise = [t.randn(v.shape, generator=generator) for _ in range(n_random)]
        changes[place] = {
            "vector": run(lambda a: a - v, place) - clean,
            "random": t.stack([run(lambda a: a - x * v.norm() / x.norm(), place) - clean for x in noise]),
        }
    return changes


SPLIT_WRONG = {
    "control-not-scaled": dict(scale=False),
    "control-always-everywhere": dict(control_place="everywhere"),
    "one-draw-repeated": dict(repeat=True),
    "vector-added": dict(sign=1),
    "untouched-run-not-subtracted": dict(subtract_clean=False),
}


@pytest.mark.parametrize("solution", [S.split_by_place, _split, _split_new_draws_everywhere, _split_one_generator_for_all])
def test_split_accepts_right_answers(solution):
    for seed in range(20):  # whatever seed a learner picks
        tests.test_split_by_place(lambda *args, seed=seed, **kwargs: solution(*args, seed=seed, **kwargs))


@pytest.mark.parametrize("change", SPLIT_WRONG.values(), ids=SPLIT_WRONG)
def test_split_rejects_wrong_answers(change):
    with pytest.raises(AssertionError):
        tests.test_split_by_place(lambda *args, **kwargs: _split(*args, **kwargs, **change))


def test_split_rejects_random_vectors_that_lean_on_v():
    """v plus some noise, scaled to the right length: cosine around 0.8 with v, so it isn't a control."""

    def leaning(run, v, places, n_random=3, seed=0):
        clean, unit, changes = run(None, places[0]), v / v.norm(), {}
        for place in places:
            noise = t.randn(n_random, *v.shape)
            mixed = [unit + 0.7 * x / x.norm() for x in noise]
            changes[place] = {
                "vector": run(lambda a: a - v, place) - clean,
                "random": t.stack([run(lambda a: a - m * v.norm() / m.norm(), place) - clean for m in mixed]),
            }
        return changes

    with pytest.raises(AssertionError, match="should not point along v"):
        tests.test_split_by_place(leaning)


# --- the two exercises that run a transformer, on a small random one with a word-level tokenizer


class ToyModel(HookedTransformer):
    """Four random blocks. Words and punctuation marks are tokens, 0 is both BOS and padding, as in GPT-2."""

    vocabulary: dict = {}

    def to_tokens(self, text, prepend_bos=True, **_):
        texts = [text] if isinstance(text, str) else text
        rows = [[0] + [self.vocabulary.setdefault(w, len(self.vocabulary) + 1) for w in re.findall(r"\w+|[^\w\s]", x)] for x in texts]
        width = max(map(len, rows))
        return t.tensor([row + [0] * (width - len(row)) for row in rows])


@pytest.fixture(scope="module")
def toy():
    t.manual_seed(0)
    config = HookedTransformerConfig(n_layers=4, d_model=32, n_ctx=40, d_head=8, n_heads=4, d_mlp=64, d_vocab=80, act_fn="gelu", device="cpu", seed=0)
    model = ToyModel(config)
    with t.no_grad():
        for p in model.parameters():
            p.mul_(4)  # large enough weights that every token matters
    model.tokenizer = SimpleNamespace(pad_token_id=0, padding_side="right")
    return model


def _swap_with_cache(model, tokens, donor_tokens, mask, layer):
    """Right, written differently: cache the donors, then assign inside the hook."""
    name = f"blocks.{layer}.hook_resid_pre"
    _, cache = model.run_with_cache(donor_tokens, names_filter=name)

    def hook_fn(resid, hook):
        resid[mask] = cache[name][mask]
        return resid

    with model.hooks(fwd_hooks=[(name, hook_fn)]):
        return S.last_logprobs(model, tokens)


SWAP_WRONG = {
    "ignores-the-mask": lambda m, a, b, mask, layer: S.swap_activations(m, a, b, t.ones_like(mask), layer),
    "inverted-mask": lambda m, a, b, mask, layer: S.swap_activations(m, a, b, ~mask, layer),
    "wrong-direction": lambda m, a, b, mask, layer: S.swap_activations(m, b, a, mask, layer),
    "one-layer-late": lambda m, a, b, mask, layer: S.swap_activations(m, a, b, mask, min(layer + 1, 3)),
    "no-swap": lambda m, a, b, mask, layer: S.last_logprobs(m, a),
}


@pytest.mark.parametrize("solution", [S.swap_activations, _swap_with_cache])
def test_swap_accepts_right_answers(toy, solution):
    tests.test_swap_activations(solution, S.last_logprobs, toy)


@pytest.mark.parametrize("wrong", SWAP_WRONG.values(), ids=SWAP_WRONG)
def test_swap_rejects_wrong_answers(toy, wrong):
    with pytest.raises(AssertionError):
        tests.test_swap_activations(wrong, S.last_logprobs, toy)


def _edit_loop(model, prompts, edit, place="everywhere", layer=10, batch_size=150, stop_from_probe=False, everywhere=False, last_from_story=False, padding=False):
    """Right by default, written differently (assignment instead of `where`); the switches make it wrong."""
    count = lambda texts: (model.to_tokens(texts)[:, 1:] != 0).sum(1)
    rows = []
    for i in range(0, len(prompts), batch_size):
        batch, columns = prompts[i : i + batch_size], []
        for probe in S.PROBES:
            full = [p + probe for p in batch]
            stop = count(full) if stop_from_probe else count(batch)
            last = count(batch) if last_from_story else count(full)

            def hook_fn(resid, hook):
                mask = S.place_mask("everywhere" if everywhere else place, stop, last, resid.shape[1])
                new = edit(resid.clone())
                resid[mask] = new[mask]
                return resid

            with model.hooks(fwd_hooks=[] if edit is None else [(f"blocks.{layer}.hook_resid_pre", hook_fn)]):
                logprobs, _ = S.last_token_logprobs_and_acts(model, batch, probe, layer)
            columns.append(S.restrict_to_answer_vocab(logprobs, S.answer_ids))
        rows.append(t.stack(columns, 1))
    return t.cat(rows)


@pytest.fixture
def edit_case(toy, monkeypatch):
    monkeypatch.setattr(S, "PROBES", ["", " After that,", " That made"], raising=False)
    monkeypatch.setattr(S, "answer_ids", t.arange(1, 30), raising=False)
    prompts = ["The queen heard the news.", "Ada won.", "The kings lost the big game at home.", "Sam slept."]
    fixed_layer = lambda solution: lambda *args, **kwargs: solution(*args, **{"layer": 3, **kwargs})
    clean = S.behaviour_under_edit(toy, prompts, None, layer=3)
    return toy, prompts, clean, fixed_layer


@pytest.mark.parametrize("solution", [S.behaviour_under_edit, _edit_loop])
def test_edit_accepts_right_answers(edit_case, solution):
    model, prompts, clean, fixed_layer = edit_case
    tests.test_behaviour_under_edit(fixed_layer(solution), model, prompts, clean)


@pytest.mark.parametrize("switch", ["stop_from_probe", "everywhere", "last_from_story"])
def test_edit_rejects_wrong_answers(edit_case, switch):
    model, prompts, clean, fixed_layer = edit_case
    with pytest.raises(AssertionError):
        tests.test_behaviour_under_edit(fixed_layer(lambda *a, **k: _edit_loop(*a, **k, **{switch: True})), model, prompts, clean)


def test_the_four_places_cover_every_token_once():
    stop, last = t.tensor([5, 7]), t.tensor([8, 11])
    parts = sum(S.place_mask(p, stop, last, 14).int() for p in ["story", "full stop", "continuation", "last token"])
    assert (parts == S.place_mask("everywhere", stop, last, 14).int()).all()
    two = S.place_mask("full stop", stop, last, 14).int() + S.place_mask("all but the full stop", stop, last, 14).int()
    assert (two == S.place_mask("everywhere", stop, last, 14).int()).all()


def test_story_pairs_differ_in_one_token_and_split_the_subjects():
    class Words:  # every word is one token, except those with more than nine letters
        def encode(self, text, add_special_tokens=False):
            return [0] * (2 if len(text.strip()) > 9 else 1)

    used = {}
    for split in ("train", "test"):
        pairs = utils.make_story_pairs(Words(), split, 200, seed=0)
        used[split] = set()
        for row in pairs.itertuples():
            a, b, c = row.story.split(), row.donor.split(), row.same.split()
            assert len(a) == len(b) == len(c)
            assert sum(x != y for x, y in zip(a, b)) == 1 and sum(x != y for x, y in zip(a, c)) == 1
            assert row.story.startswith(row.before)
            word = next(x for x, y in zip(a, b) if x != y).strip(",.")
            assert (word in utils.FEMALE_NOUNS + utils.FEMALE_NAMES) == row.female
            used[split].add(word)
    assert not used["train"] & used["test"]


CASES = [
    ("test_topk_relu", ("topk_relu",), {"topk_relu": _topk_without_relu}, "no-relu"),
    ("test_auroc", ("auroc",), {"auroc": _auroc_ordinal_ranks}, "ordinal-ties"),
    ("test_readout_accuracy", ("readout_accuracy",), {"readout_accuracy": _readout_plain_accuracy}, "plain-accuracy"),
    ("test_concept_vector", ("concept_vector",), {"concept_vector": _concept_vector_vs_overall_mean}, "overall-mean"),
    ("test_planted_effects", ("planted_effects",), {"planted_effects": _planted_effects_added}, "vector-added"),
    ("test_planted_effects", ("planted_effects",), {"planted_effects": _planted_effects_logits}, "raw-logits"),
]


def _arguments(names, replaced):
    return [replaced.get(name, getattr(solutions, name)) for name in names]


@pytest.mark.parametrize("test_name,names", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, names):
    getattr(tests, test_name)(*_arguments(names, {}))


@pytest.mark.parametrize("test_name,names,replaced,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(test_name, names, replaced, label):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError)):
        getattr(tests, test_name)(*_arguments(names, replaced))
