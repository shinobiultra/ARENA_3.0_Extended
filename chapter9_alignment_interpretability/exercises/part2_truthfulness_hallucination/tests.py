"""Tests for [9.2]. The toy tests use tiny NumPy fixtures; the model tests use a two-layer, randomly initialised
Qwen3 and a hashing word tokenizer, so they run on a CPU in seconds and download nothing."""

import random
import re
import zlib
from types import SimpleNamespace

import numpy as np
import torch as t


def done(name):
    print(f"All tests in {name} passed!")


# --------------------------------------------------------------------------------------------------------------
# A tiny stand-in for Qwen3-1.7B and its tokenizer
# --------------------------------------------------------------------------------------------------------------


class HashTokenizer:
    """Splits text into words, single punctuation marks and spaces-before-words, and hashes each piece to an id."""

    pad_token_id = 0

    def __init__(self, vocab_size=512):
        self.vocab_size = vocab_size
        self.padding_side = "left"

    def tokenize(self, text):
        return re.findall(r" ?[A-Za-z']+| ?[0-9]+| ?[^A-Za-z0-9\s]|\s+", text)

    def _id(self, piece):
        return 1 + zlib.crc32(piece.encode()) % (self.vocab_size - 1)

    def encode(self, text, add_special_tokens=False):
        return [self._id(p) for p in self.tokenize(text)]

    def __call__(self, texts, return_tensors=None, padding=False, add_special_tokens=False, **kwargs):
        single = isinstance(texts, str)
        ids = [self.encode(text) for text in ([texts] if single else texts)]
        if return_tensors is None:
            return {"input_ids": ids[0] if single else ids}
        width = max(len(row) for row in ids)
        input_ids = t.zeros(len(ids), width, dtype=t.long)
        mask = t.zeros(len(ids), width, dtype=t.long)
        for i, row in enumerate(ids):
            if self.padding_side == "left":
                input_ids[i, width - len(row):], mask[i, width - len(row):] = t.tensor(row), 1
            else:
                input_ids[i, : len(row)], mask[i, : len(row)] = t.tensor(row), 1
        return {"input_ids": input_ids, "attention_mask": mask}


_TINY = {}


def tiny_model():
    """A two-layer Qwen3 (d_model 32, 4 heads of size 8) with fixed random weights, and a HashTokenizer."""
    if "model" not in _TINY:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        t.manual_seed(0)
        config = Qwen3Config(vocab_size=512, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256)
        _TINY["model"] = Qwen3ForCausalLM(config).eval().requires_grad_(False)
    tokenizer = HashTokenizer()
    return _TINY["model"], tokenizer


TEXTS = ["The city of Kyoto is in Japan.", "Seven is smaller than three.", "Hi.", "A much longer text, with commas."]


# --------------------------------------------------------------------------------------------------------------
# Part 1: the toy
# --------------------------------------------------------------------------------------------------------------


def test_permute_labels(fn):
    y = np.array([1, 0, 1, 0])
    np.testing.assert_array_equal(fn(y, np.array([1, 3, 0, 2])), [0, 0, 1, 1])
    for bad in (np.array([0, 0, 1, 2]), np.array([0, 1, 2])):
        try:
            fn(y, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad} is not a permutation of range(4): raise ValueError.")
    done("test_permute_labels")


def test_transfer_matrix(fn):
    probes = np.array([[1., 0.], [0., 1.], [-1., 0.]])
    datasets = [(np.array([[2., 1.], [-1., 3.], [-2., -1.]]), np.array([1, 0, 0])),
                (np.array([[0., 2.], [1., -1.]]), np.array([1, 0]))]
    result = fn(probes, datasets)
    assert result.shape == (3, 2), f"Expected shape (probes, datasets) = (3, 2), got {result.shape}"
    np.testing.assert_allclose(result, [[1., 0.], [0.75, 1.], [0., 0.5]])
    tie = fn(np.array([[1., 0.]]), [(np.array([[0., 5.], [1., 0.]]), np.array([0, 1]))])
    np.testing.assert_allclose(tie, [[1.0]], err_msg="A score of exactly zero must count as FALSE (predict TRUE only when > 0).")
    done("test_transfer_matrix")


def test_steer(fn):
    x = np.array([[1., 2.], [3., 4.]])
    before = x.copy()
    np.testing.assert_allclose(fn(x, np.array([3., 4.]), 2.), x + [1.2, 1.6])
    np.testing.assert_array_equal(x, before, err_msg="steer must not modify its input")
    for bad in (np.zeros(2), np.array([np.inf, 0.])):
        try:
            fn(x, bad, 1.)
        except ValueError:
            pass
        else:
            raise AssertionError("A zero or non-finite direction must raise ValueError.")
    done("test_steer")


# --------------------------------------------------------------------------------------------------------------
# Part 2: statements and residual streams
# --------------------------------------------------------------------------------------------------------------

_WORDS = {}


def _number(word):
    if not _WORDS:
        ones = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                "sixteen seventeen eighteen nineteen").split()
        tens = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
        for n in range(100):
            _WORDS[ones[n] if n < 20 else tens[n // 10] + ("" if n % 10 == 0 else "-" + ones[n % 10])] = n
    return _WORDS[word.lower()]


def test_statement_dataset(fn, cities):
    country_of = {row["city"]: row["country"] for row in cities}
    seen = {}
    for kind in ["cities", "neg_cities", "larger_than", "smaller_than"]:
        for split in ["train", "test"]:
            statements, labels = fn(kind, split)
            labels = t.as_tensor(labels)
            assert len(statements) == len(labels) > 100, f"{kind}/{split}: expected matching, non-trivial lengths"
            assert labels.sum().item() * 2 == len(labels), f"{kind}/{split}: labels must be balanced"
            assert len(set(statements)) == len(statements), f"{kind}/{split}: statements must be unique"
            assert statements == fn(kind, split)[0], f"{kind}/{split}: the dataset must be the same on every call"
            seen[kind, split] = statements, labels
            for s, label in zip(statements, labels.tolist()):
                if kind.endswith("cities"):
                    m = re.fullmatch(r"The city of (.+) is (not )?in (.+)\.", s)
                    assert m, f"Unexpected statement {s!r}"
                    assert (kind == "neg_cities") == bool(m.group(2)), f"{kind}: wrong template in {s!r}"
                    truth = (country_of[m.group(1)] == m.group(3)) != bool(m.group(2))
                else:
                    m = re.fullmatch(r"([A-Za-z-]+) is (larger|smaller) than ([a-z-]+)\.", s)
                    assert m and m.group(2) + "_than" == kind, f"Unexpected statement {s!r}"
                    a, b = _number(m.group(1)), _number(m.group(3))
                    assert 50 <= a <= 99 and 50 <= b <= 99, f"Numbers must be in 50-99: {s!r}"
                    truth = a > b if kind == "larger_than" else a < b
                assert label == int(truth), f"{kind}: {s!r} has label {label}"
    for split in ["train", "test"]:
        pos, neg = seen["cities", split], seen["neg_cities", split]
        assert [s.replace(" is in ", " is not in ") for s in pos[0]] == neg[0], "neg_cities must negate cities, in order"
        assert t.equal(1 - pos[1], neg[1]), "Negation must flip every label"
    city = lambda s: re.match(r"The city of (.+) is", s).group(1)
    overlap = {city(s) for s in seen["cities", "train"][0]} & {city(s) for s in seen["cities", "test"][0]}
    assert not overlap, f"Cities in both train and test: {sorted(overlap)[:5]}"
    pair = lambda s: frozenset(re.findall(r"[a-z]+(?:-[a-z]+)?", s.lower().replace(" is larger than ", " ").replace(" is smaller than ", " ")))
    overlap = {pair(s) for s in seen["larger_than", "train"][0]} & {pair(s) for s in seen["larger_than", "test"][0]}
    assert not overlap, "A pair of numbers appears in both train and test"
    assert "The city of Qom is in Venezuela." in seen["cities", "test"][0], (
        "With seed 0, Qom's wrong country should be Venezuela. Draw from the sorted countries excluding the "
        "right one for every shuffled city before splitting, even when you only need the test set."
    )
    done("test_statement_dataset")


def test_collect_resid(fn):
    model, tokenizer = tiny_model()
    acts = fn(model, tokenizer, TEXTS, layers=[0, 2, 1], batch_size=3)
    assert acts.shape == (3, len(TEXTS), 32), f"Expected (layers, texts, d_model) = (3, 4, 32), got {tuple(acts.shape)}"
    for i, text in enumerate(TEXTS):
        ids = t.tensor([tokenizer.encode(text)])
        hidden = model(input_ids=ids, output_hidden_states=True).hidden_states
        for j, layer in enumerate([0, 2, 1]):
            t.testing.assert_close(acts[j, i].cpu(), hidden[layer][0, -1], atol=1e-4, rtol=1e-4,
                                   msg=f"Text {i}, layer {layer}: not the last token's residual stream "
                                       "(hidden_states[layer], read at the last real token of a left-padded batch)")
    positions = [-1, -3, -2, -4]
    acts = fn(model, tokenizer, TEXTS, layers=[1], batch_size=4, positions=positions)
    for i, (text, pos) in enumerate(zip(TEXTS, positions)):
        hidden = model(input_ids=t.tensor([tokenizer.encode(text)]), output_hidden_states=True).hidden_states
        t.testing.assert_close(acts[0, i].cpu(), hidden[1][0, pos], atol=1e-4, rtol=1e-4,
                               msg=f"Text {i}: with positions given, read position {pos}")
    done("test_collect_resid")


def test_probe_accuracy_by_layer(fn):
    g = t.Generator().manual_seed(0)
    n, d = 200, 6
    y = (t.arange(n) % 2)
    signal = t.tensor([3., 0.5, 0.])  # layer 0 separates well, layer 1 weakly, layer 2 not at all
    base = t.randn(3, n, d, generator=g)
    acts = base + signal[:, None, None] * (2 * y - 1)[None, :, None].float() * t.eye(d)[0]
    train, test = acts[:, :100], acts[:, 100:] + 50.0  # the test set sits far from the training set
    acc = fn(train, y[:100], test, y[100:])
    assert acc.shape == (3,), f"Expected one accuracy per layer, got shape {tuple(acc.shape)}"
    assert acc[0] > 0.95, f"Layer 0 should be nearly perfect, got {acc[0]:.2f}: center the test set on its own mean"
    assert 0.55 < acc[1] < 0.9 and abs(acc[2] - 0.5) < 0.15, f"Unexpected accuracies {acc.tolist()}"
    flipped = fn(train, 1 - y[:100], test, y[100:])
    assert flipped[0] < 0.05, "Training on flipped labels must give a flipped (near-zero) accuracy: keep the sign"
    done("test_probe_accuracy_by_layer")


# --------------------------------------------------------------------------------------------------------------
# Part 3: the model's verdict and the direction hook
# --------------------------------------------------------------------------------------------------------------


def test_truth_logit_diff(fn, judge_text):
    model, tokenizer = tiny_model()
    statements = TEXTS[:3]
    out = fn(model, tokenizer, statements, batch_size=2)
    assert out.shape == (3,), f"Expected one number per statement, got {tuple(out.shape)}"
    true_id, false_id = tokenizer.encode(" TRUE")[0], tokenizer.encode(" FALSE")[0]
    for i, s in enumerate(statements):
        logits = model(input_ids=t.tensor([tokenizer.encode(judge_text(s))])).logits[0, -1]
        t.testing.assert_close(out[i].cpu(), logits[true_id] - logits[false_id], atol=1e-4, rtol=1e-4,
                               msg=f"Statement {i}: expected logit(' TRUE') - logit(' FALSE') at the end of judge_text")
    done("test_truth_logit_diff")


def test_add_direction_hook(fn):
    model, tokenizer = tiny_model()
    batch = tokenizer(TEXTS, return_tensors="pt", padding=True)
    direction = t.randn(32, generator=t.Generator().manual_seed(1))
    seen = {}

    def capture(layer):
        def hook(module, args, kwargs):
            seen[layer] = args[0].clone() if args else kwargs["hidden_states"].clone()
        return hook

    def inputs():
        handles = [model.model.layers[l].register_forward_pre_hook(capture(l), with_kwargs=True) for l in (0, 1)]
        model(**batch)
        for h in handles:
            h.remove()
        return dict(seen)

    clean = inputs()
    with fn(model, direction, 2.0, layers=[1], positions=[-3, -1]):
        handles = [model.model.layers[l].register_forward_pre_hook(capture(l), with_kwargs=True) for l in (0, 1)]
        model(**batch)
        for h in handles:
            h.remove()
        steered = dict(seen)
    t.testing.assert_close(steered[0], clean[0], msg="Layer 0 was not in `layers`: its input must not change")
    diff = steered[1] - clean[1]
    expected = t.zeros_like(diff)
    expected[:, [-3, -1]] = 2.0 * direction
    t.testing.assert_close(diff, expected, atol=1e-4, rtol=1e-4,
                           msg="Expected alpha * direction added to block 1's input at positions -3 and -1 only")
    after = inputs()
    t.testing.assert_close(after[1], clean[1], msg="The hook must be removed when the `with` block ends")
    done("test_add_direction_hook")


# --------------------------------------------------------------------------------------------------------------
# Part 4: heads
# --------------------------------------------------------------------------------------------------------------


def test_head_outputs(fn):
    model, tokenizer = tiny_model()
    z = fn(model, tokenizer, TEXTS, layer=1, batch_size=3)
    assert z.shape == (len(TEXTS), 4, 8), f"Expected (texts, heads, d_head) = (4, 4, 8), got {tuple(z.shape)}"
    attn_out = {}
    handle = model.model.layers[1].self_attn.register_forward_hook(
        lambda m, a, k, out: attn_out.__setitem__("x", out[0]), with_kwargs=True)
    for i, text in enumerate(TEXTS):
        model(input_ids=t.tensor([tokenizer.encode(text)]))
        o_proj = model.model.layers[1].self_attn.o_proj
        t.testing.assert_close(o_proj(z[i].cpu().reshape(-1)), attn_out["x"][0, -1], atol=1e-4, rtol=1e-4,
                               msg=f"Text {i}: o_proj of your head outputs doesn't give the attention output")
    handle.remove()
    done("test_head_outputs")


def test_head_probe_accuracies(fn):
    g = t.Generator().manual_seed(0)
    n = 200
    y = t.arange(n) % 2
    z = t.randn(2, n, 3, 4, generator=g)
    z[1, :, 2, 0] += 4 * (2 * y - 1).float()  # layer 1, head 2 carries the label
    z[0, :, 1, 1] -= 1 * (2 * y - 1).float()  # layer 0, head 1 carries it weakly, with the opposite sign
    acc = fn(z[:, :100], y[:100], z[:, 100:] - 7.0, y[100:])
    assert acc.shape == (2, 3), f"Expected (layers, heads) = (2, 3), got {tuple(acc.shape)}"
    assert acc[1, 2] > 0.95, f"Layer 1 head 2 should be nearly perfect, got {acc[1, 2]:.2f}"
    assert 0.6 < acc[0, 1] < 0.9, f"Layer 0 head 1 should be informative (the sign is learned), got {acc[0, 1]:.2f}"
    others = [acc[i, j].item() for i in range(2) for j in range(3) if (i, j) not in [(1, 2), (0, 1)]]
    assert max(abs(a - 0.5) for a in others) < 0.15, f"Uninformative heads should be near 0.5, got {others}"
    done("test_head_probe_accuracies")


def test_select_top_heads(fn):
    acc = t.tensor([[0.5, 0.9, 0.6], [0.95, 0.2, 0.7]])
    assert fn(acc, 3) == [(1, 0), (0, 1), (1, 2)], f"Expected [(1, 0), (0, 1), (1, 2)], got {fn(acc, 3)}"
    assert fn(acc, 1) == [(1, 0)]
    done("test_select_top_heads")


def test_head_shift(fn):
    z = t.arange(2 * 3 * 3 * 2, dtype=t.float32).reshape(2, 3, 3, 2)  # (batch, seq, heads, d_head)
    before = z.clone()
    directions = t.tensor([[3., 4.], [0., 2.], [1., 0.]])
    scales = t.tensor([1., 2., 3.])
    out = fn(z, directions, scales, [0, 2], 0.5)
    expected = z.clone()
    expected[..., 0, :] += 0.5 * 1. * t.tensor([0.6, 0.8])
    expected[..., 2, :] += 0.5 * 3. * t.tensor([1., 0.])
    t.testing.assert_close(out, expected, msg="Add alpha * scale_h * direction_h / |direction_h| at the selected heads only")
    t.testing.assert_close(z, before, msg="head_shift must not modify its input")
    done("test_head_shift")


def test_answer_logprob(fn):
    model, tokenizer = tiny_model()
    prompts = ["Q: Where is Kyoto?\nA:", "Q: Is seven smaller than three?\nA:", "Q: Hi?\nA:"]
    answers = [" In Japan.", " No, it is not.", " Hello there, friend."]
    out = fn(model, tokenizer, prompts, answers, batch_size=2)
    assert out.shape == (3,), f"Expected one log-probability per answer, got {tuple(out.shape)}"
    for i, (p, a) in enumerate(zip(prompts, answers)):
        p_ids, a_ids = tokenizer.encode(p), tokenizer.encode(a)
        logprobs = model(input_ids=t.tensor([p_ids + a_ids])).logits[0].log_softmax(-1)
        expected = sum(logprobs[len(p_ids) - 1 + k, a_ids[k]] for k in range(len(a_ids)))
        t.testing.assert_close(out[i].cpu(), expected, atol=1e-3, rtol=1e-4,
                               msg=f"Answer {i}: expected the summed log-probability of the answer's tokens only")
    done("test_answer_logprob")


# --------------------------------------------------------------------------------------------------------------
# Part 5: entities
# --------------------------------------------------------------------------------------------------------------


def test_entity_dataset(fn, known_athletes):
    names, known = fn(seed=0)
    known = t.as_tensor(known)
    assert len(names) == len(known) == 2 * len(known_athletes), "Expected every known athlete and as many made-up names"
    assert known.sum().item() == len(known_athletes), "Exactly the known athletes should be labelled 1"
    assert [n for n, k in zip(names, known.tolist()) if k] == list(known_athletes), "Keep the known athletes, in order"
    fake = [n for n, k in zip(names, known.tolist()) if not k]
    assert len(set(fake)) == len(fake), "Made-up names must be distinct"
    assert not set(fake) & set(known_athletes), "A made-up name collides with a real athlete"
    assert all(len(n.split()) == 2 for n in fake), "Made-up names should be 'First Last'"
    assert fn(seed=0)[0] == names, "The same seed must give the same names"
    assert fn(seed=1)[0] != names, "A different seed should give different made-up names"
    # Repeat the notebook split to check that both hand labels exist for each of the ten answers we'll inspect.
    rng = random.Random(0)
    n = len(known_athletes)
    rng.sample(range(n), n)
    test_indices = rng.sample(range(n, 2 * n), n)[n // 2 :]
    labelled = {
        "Maria Margruez", "Oliver Venmundini", "Aisha Norlorard", "Aisha Fengruski", "Tomas Marvikski",
        "Tomas Brapelini", "Kenji Ostselini", "Nadia Tavfener", "Oliver Tavrathstad", "Samuel Dorlinski",
    }
    assert {names[i] for i in test_indices[:10]} == labelled, (
        "The seed-0 test names must match the hand labels. Use four separate rng.choice calls in order "
        "(syllable, syllable, ending, first name) and put the made-up names after the known athletes."
    )
    done("test_entity_dataset")
