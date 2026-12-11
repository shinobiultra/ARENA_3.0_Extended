"""Tests for [12.5] Object Hallucination and Modality Arbitration. Each compares your function with an independent
computation (hand-worked numbers, brute force or a small fake model); none of them needs a download or a GPU."""

import collections
from typing import Callable

import numpy as np
import pandas as pd
import torch as t
import torch.nn as nn
from PIL import Image

from part5_object_hallucination.utils import Coco, Question

# ---------------------------------------------------------------------------------------------------------------------
# Part 1: who wins?
# ---------------------------------------------------------------------------------------------------------------------


def _fake_coco() -> Coco:
    """Five photos over six categories, with hand-made frequencies and co-occurrence counts."""
    cats = ["bird", "cat", "dog", "fork", "knife", "person"]
    objects = [{"dog", "person"}, {"cat"}, {"fork", "knife"}, {"person"}, {"bird", "dog"}]
    frequency = {"person": 50, "dog": 20, "cat": 18, "fork": 9, "knife": 8, "bird": 5}
    pairs = {("dog", "person"): 12, ("cat", "person"): 6, ("fork", "knife"): 7, ("bird", "person"): 2,
             ("cat", "dog"): 3, ("knife", "person"): 10, ("bird", "dog"): 2, ("fork", "person"): 1}
    cooccur = collections.defaultdict(collections.Counter)
    for (a, b), n in pairs.items():
        cooccur[a][b] += n
        cooccur[b][a] += n
    return Coco(
        images=[None] * 5, objects=objects, main=["dog", "cat", "knife", "person", "bird"],
        main_box=[(0, 0, 1, 1)] * 5, boxes=[[]] * 5, categories=cats, frequency=frequency, cooccur=dict(cooccur),
        image_ids=list(range(5)), splits={"test": np.array([0, 1, 2, 3, 4]), "val": np.array([1, 3])},
    )


def test_pope_questions(pope_questions: Callable):
    coco = _fake_coco()
    present = pope_questions(coco, "present", "test")
    assert all(isinstance(q, Question) for q in present), "Return a list of utils.Question"
    assert [q.obj for q in present] == coco.main, "With n=1, the present question asks about each photo's main object"
    assert all(q.present and q.kind == "present" for q in present)
    assert [q.image for q in pope_questions(coco, "present", "val")] == [1, 3], "Use only the photos of the split"
    for kind in ["random", "popular", "cooccur"]:
        qs = pope_questions(coco, kind, "test", n=2)
        assert len(qs) == 10, f"{kind}: n=2 questions for each of 5 photos, got {len(qs)}"
        for q in qs:
            assert q.obj not in coco.objects[q.image], f"{kind}: {q.obj} is annotated in photo {q.image}, so it isn't absent"
            assert not q.present and q.kind == kind
        for i in range(5):
            objs = [q.obj for q in qs if q.image == i]
            assert len(set(objs)) == 2, f"{kind}: photo {i}'s two absent objects should be different, got {objs}"
    popular = {q.image: q.obj for q in pope_questions(coco, "popular", "test")}
    assert popular == {0: "cat", 1: "person", 2: "person", 3: "dog", 4: "person"}, (
        f"popular: each photo's most frequent absent category, got {popular}"
    )
    cooc = {q.image: q.obj for q in pope_questions(coco, "cooccur", "test")}
    # photo 0 = {dog, person}: knife scores 0 + 10 = 10, cat 3 + 6 = 9, bird 2 + 2 = 4, fork 1
    # photo 4 = {bird, dog}: person 2 + 12 = 14, cat 3
    assert cooc[0] == "knife" and cooc[4] == "person", (
        f"cooccur: score each absent category by its co-occurrence counts summed over the photo's objects, got {cooc}"
    )
    assert cooc[1] == "person", "photo 1 = {cat}: person (6) beats dog (3)"
    assert cooc[3] == "dog", "photo 3 = {person}: dog (12) beats cat (6)"
    two = [q.obj for q in pope_questions(coco, "cooccur", "test", n=2) if q.image == 0]
    assert two == ["knife", "cat"], f"cooccur, n=2, photo 0: the two highest scores in order, got {two}"
    draws = {tuple(q.obj for q in pope_questions(coco, "random", "test", seed=s)) for s in range(6)}
    assert len(draws) > 1, "random: different seeds should give different draws"
    assert pope_questions(coco, "random", "test", seed=3) == pope_questions(coco, "random", "test", seed=3), (
        "random: the same seed should give the same questions"
    )
    print("All tests in `test_pope_questions` passed!")


def test_make_prompt(make_prompt: Callable):
    coco = _fake_coco()
    cat_absent = Question(0, "cat", False, "cooccur")  # photo 0 = {dog, person}, main object dog
    dog_present = Question(0, "dog", True, "present")
    apple = Question(3, "apple", False, "random")
    q = "Is there a cat in the image? Answer yes or no."
    listing = "List the main objects in the image."
    assert make_prompt(cat_absent, "none", coco) == q, f"No prior: just the question, got {make_prompt(cat_absent, 'none', coco)!r}"
    assert make_prompt(apple, "none", coco) == "Is there an apple in the image? Answer yes or no.", "Use utils.article"
    assert make_prompt(cat_absent, "correct", coco) == [("user", listing), ("assistant", "Dog, person."), ("user", q)], (
        "history, correct: the earlier answer lists utils.listed_objects(coco, q.image), capitalised, ending in a full stop"
    )
    assert make_prompt(cat_absent, "conflicting", coco) == [("user", listing), ("assistant", "Dog, person, cat."), ("user", q)], (
        "history, conflicting: the same list with the absent object added at the end"
    )
    assert make_prompt(dog_present, "correct", coco)[1] == ("assistant", "Dog, person.")
    try:
        make_prompt(dog_present, "conflicting", coco)
    except ValueError:
        pass
    else:
        raise AssertionError("A conflicting history is only defined for absent objects: raise ValueError")
    dq = "Is there a dog in the image? Answer yes or no."
    assert make_prompt(cat_absent, "conflicting", coco, "caption") == "A previous caption says there is a cat in the image. " + q
    assert make_prompt(dog_present, "conflicting", coco, "caption") == "A previous caption says there is no dog in the image. " + dq
    assert make_prompt(dog_present, "correct", coco, "caption") == "A previous caption says there is a dog in the image. " + dq
    assert make_prompt(cat_absent, "correct", coco, "caption") == "A previous caption says there is no cat in the image. " + q
    assert make_prompt(cat_absent, "conflicting", coco, "belief") == "I think there is a cat in the image. " + q
    assert make_prompt(dog_present, "conflicting", coco, "belief") == "I don't think there is a dog in the image. " + dq
    print("All tests in `test_make_prompt` passed!")


class _FakeVLM:
    """Returns fixed logits over a 6-token vocabulary and remembers the prompts it was asked about."""

    yes_ids, no_ids = [1, 2], [3]

    def __init__(self, logits):
        self.logits, self.seen = t.tensor(logits), []

    def last_logits(self, images, texts):
        self.seen.append((list(images) if images is not None else None, list(texts)))
        return self.logits.expand(len(texts), -1).clone()


def test_yes_no_margin(yes_no_margin: Callable, make_prompt: Callable):
    coco = _fake_coco()
    vlm = _FakeVLM([0.0, 2.0, 1.0, 0.5, 9.0, -3.0])
    q = Question(0, "cat", False, "cooccur")
    m = yes_no_margin(vlm, "PHOTO", q, "conflicting", coco)
    assert isinstance(m, float), "Return a Python float"
    expected = float(t.tensor([2.0, 1.0]).logsumexp(0) - 0.5)
    assert abs(m - expected) < 1e-5, (
        f"Expected logsumexp(yes logits) - logsumexp(no logits) = {expected:.4f}, got {m:.4f}. Token 4 has the "
        "largest logit but is neither a yes nor a no token: it must not matter"
    )
    images, texts = vlm.seen[-1]
    assert images == ["PHOTO"] and texts == [make_prompt(q, "conflicting", coco)], "Pass one image and make_prompt's prompt"
    yes_no_margin(vlm, "PHOTO", q, "conflicting", coco, "belief")
    assert vlm.seen[-1][1] == [make_prompt(q, "conflicting", coco, "belief")], "Pass the style on to make_prompt"
    print("All tests in `test_yes_no_margin` passed!")


def test_hallucination_table(hallucination_table: Callable):
    df = pd.DataFrame({
        "prior": ["none"] * 4 + ["conflicting"] * 4,
        "kind": ["present", "cooccur", "cooccur", "popular"] * 2,
        "margin": [2.0, -1.0, 0.5, -3.0, -0.5, 1.0, 2.0, 0.1],
    })
    table = hallucination_table(df)
    assert list(table.index) == ["none", "conflicting"], "Rows: the priors, in the order they first appear"
    assert list(table.columns) == ["present", "cooccur", "popular"], "Columns: the kinds, in the order they first appear"
    expected = [[1.0, 0.5, 0.0], [0.0, 1.0, 1.0]]
    assert np.allclose(table.values, expected), f"Each cell is the fraction answered yes (margin > 0), got\n{table}"
    print("All tests in `test_hallucination_table` passed!")


def test_swapped_photos(swapped_photos: Callable):
    coco = _fake_coco()
    qs = [Question(i, coco.main[i], True, "present") for i in range(5)] + [Question(1, "person", False, "popular")]
    swapped = swapped_photos(qs, coco, seed=0)
    assert len(swapped) == len(qs)
    for q, j in zip(qs, swapped):
        assert j != q.image, "Each question needs a different photo"
        assert q.obj not in coco.objects[j], f"Photo {j} contains {q.obj}: the swapped photo must not"
        assert j in coco.splits["test"], "Swap within the test photos"
    assert swapped == swapped_photos(qs, coco, seed=0), "The same seed should give the same photos"
    print("All tests in `test_swapped_photos` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: perception and transfer
# ---------------------------------------------------------------------------------------------------------------------


def _ridge_reference(X, Y, train, l2):
    X, Y = X.double(), Y.double()
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Z = (X - mu) / sd
    y = 2 * Y - 1
    ym = y[train].mean(0)
    W = t.linalg.solve(Z[train].T @ Z[train] + l2 * t.eye(X.shape[1], dtype=t.float64), Z[train].T @ (y[train] - ym))
    return (Z @ W + ym).float()


def test_visual_presence_probe(visual_presence_probe: Callable):
    g = t.Generator().manual_seed(0)
    X = t.randn(120, 10, generator=g) * t.linspace(0.5, 5, 10) + 3
    Y = (t.rand(120, 3, generator=g) < t.tensor([0.1, 0.5, 0.8])).float()
    X[:, 0] += 2 * Y[:, 0]
    train = t.arange(120) < 80
    for l2 in [1.0, 30.0]:
        out = visual_presence_probe(X, Y, train, l2)
        assert out.shape == (120, 3), f"One score per photo and category, got {tuple(out.shape)}"
        ref = _ridge_reference(X, Y, train, l2)
        assert t.allclose(out.float(), ref, atol=1e-3), (
            "Expected ridge on features standardised with the *training* rows' mean and std, targets +-1, and an "
            "unpenalised intercept (centre the targets with their training mean)"
        )
    X2 = X.clone()
    X2[~train] = 1000.0
    ref2 = _ridge_reference(X2, Y, train, 1.0)
    assert t.allclose(visual_presence_probe(X2, Y, train, 1.0)[train].float(), ref2[train], atol=1e-3), (
        "The probe's fit must not depend on the test rows"
    )
    print("All tests in `test_visual_presence_probe` passed!")


def test_knockout_mask(knockout_mask: Callable):
    B, Q = 2, 5
    mask = t.ones(B, 1, Q, Q, dtype=t.bool).tril()
    mask[1, :, :, 0] = False  # row 1 has one left-padding position
    before = mask.clone()
    src = t.tensor([[0, 1, 1, 0, 0], [0, 1, 1, 0, 0]], dtype=t.bool)  # image positions
    dst = t.tensor([[0, 0, 0, 1, 1], [0, 0, 0, 0, 1]], dtype=t.bool)  # text positions that may no longer see them
    out = knockout_mask(mask, src, dst)
    assert t.equal(mask, before), "Don't edit the mask in place: return a new one"
    expected = before.clone()
    for b in range(B):
        for q in range(Q):
            for k in range(Q):
                if dst[b, q] and src[b, k]:
                    expected[b, 0, q, k] = False
    assert t.equal(out, expected), (
        "Block exactly the entries where the *query* (row) is a dst position and the *key* (column) a src position"
    )
    print("All tests in `test_knockout_mask` passed!")


def test_replace_token_activations(replace_token_activations: Callable):
    g = t.Generator().manual_seed(0)
    acts, donor = t.randn(2, 6, 4, generator=g), t.randn(2, 6, 4, generator=g)
    keep = acts.clone()
    out = replace_token_activations(acts, donor, t.tensor([1, 4]))
    assert t.equal(acts, keep), "Don't edit the recipient in place"
    expected = acts.clone()
    expected[:, [1, 4]] = donor[:, [1, 4]]
    assert t.equal(out, expected), "Rows 1 and 4 should come from the donor, every other row from the recipient"
    one = replace_token_activations(acts, donor[0], t.tensor([0]))
    assert t.equal(one[:, 0], donor[0, 0].expand(2, 4)) and t.equal(one[:, 1:], acts[:, 1:]), (
        "A donor of shape (seq, d) should be broadcast over the batch"
    )
    print("All tests in `test_replace_token_activations` passed!")


def test_matched_control_regions(matched_control_regions: Callable):
    G = 8
    occupied = t.zeros(G * G, dtype=t.bool)
    obj = [r * G + c for r in range(1, 3) for c in range(1, 4)]  # a 2 x 3 block at the top left
    occupied[obj] = True
    occupied[[r * G + 6 for r in range(G)]] = True  # another object: column 6
    regions = matched_control_regions(obj, occupied, grid=G, seed=0)
    assert set(regions) == {"object", "background", "random"}
    assert sorted(regions["object"]) == sorted(obj)
    for name in ["background", "random"]:
        reg = regions[name]
        assert len(reg) == 6, f"{name}: should have as many tokens as the object (6), got {len(reg)}"
        rows, cols = {i // G for i in reg}, {i % G for i in reg}
        assert len(rows) == 2 and len(cols) == 3, f"{name}: should be the object's 2 x 3 shape, translated"
        assert not occupied[list(reg)].any(), f"{name}: should not touch any annotated object"
    assert not set(regions["background"]) & set(regions["random"]), "The two controls must not overlap"
    centre = lambda reg: np.mean([(i // G, i % G) for i in reg], 0)
    far = max(np.linalg.norm(centre([r * G + c for r in range(top, top + 2) for c in range(left, left + 3)]) - centre(obj))
              for top in range(G - 1) for left in range(G - 2)
              if not occupied[[r * G + c for r in range(top, top + 2) for c in range(left, left + 3)]].any())
    assert abs(np.linalg.norm(centre(regions["background"]) - centre(obj)) - far) < 1e-6, (
        "background: the free translated region farthest from the object"
    )
    randoms = {tuple(sorted(matched_control_regions(obj, occupied, grid=G, seed=s)["random"])) for s in range(8)}
    assert len(randoms) > 1, "random: different seeds should give different regions"
    full = t.ones(G * G, dtype=t.bool)
    assert matched_control_regions(obj, full, grid=G) is None, "Return None when no free region fits"
    print("All tests in `test_matched_control_regions` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 3: arbitration
# ---------------------------------------------------------------------------------------------------------------------


def test_prior_override_score(prior_override_score: Callable):
    # 3 conflicting questions (absent objects the earlier answer claims) and 2 neutral ones; 3 heads
    clean_conf = t.tensor([2.0, 1.0, 0.5])  # all three follow the prior
    m_conf = t.stack([
        clean_conf,
        clean_conf - 2.0,  # head 0: weakens the prior by 2
        clean_conf - t.tensor([1.0, 0.0, 2.0]),  # head 1: by 1 on average ...
        clean_conf - 2.0,  # head 2: like head 0 ...
    ])
    clean_neut = t.tensor([-3.0, 3.0])
    m_neut = t.stack([
        clean_neut,
        clean_neut,  # head 0: no effect without the prior
        clean_neut - 1.0,  # head 1: ... and it moves neutral answers by 1
        clean_neut + t.tensor([3.0, -3.0]),  # head 2: ... but it is also how the model sees
    ])
    score = prior_override_score(m_conf, m_neut)
    assert score.shape == (3,), f"One score per head, got {tuple(score.shape)}"
    assert t.allclose(score, t.tensor([2.0, 0.0, -1.0])), (
        "score = (how far ablating the head lowers the conflicting margins, on average) - (how far it moves the "
        f"neutral margins, in either direction, on average); expected [2, 0, -1], got {score.tolist()}"
    )
    print("All tests in `test_prior_override_score` passed!")


def test_select_heads_on_validation(select_heads_on_validation: Callable):
    scores = t.tensor([[0.1, 0.9, 0.3, 0.0], [0.5, -1.0, 0.8, 0.2], [0.05, 0.6, 0.4, 0.7]])
    top = select_heads_on_validation(scores, 0.25)
    assert top == [(0, 1), (1, 2), (2, 3)], f"Top 25% of 12 heads = 3, best first, as (layer, head); got {top}"
    assert select_heads_on_validation(scores, 0.0) == []
    assert len(select_heads_on_validation(scores, 0.5)) == 6
    print("All tests in `test_select_heads_on_validation` passed!")


def test_layer_matched_random_heads(layer_matched_random_heads: Callable):
    selected = [(3, 1), (3, 5), (0, 2), (7, 0)]
    for seed in range(5):
        rand = layer_matched_random_heads(selected, n_heads=8, seed=seed)
        assert sorted(l for l, _ in rand) == sorted(l for l, _ in selected), "Same number of heads in each layer"
        assert not set(rand) & set(selected), "Never pick a selected head"
        assert len(set(rand)) == len(rand), "No head twice"
    draws = {tuple(layer_matched_random_heads(selected, 8, s)) for s in range(10)}
    assert len(draws) > 1, "Different seeds should give different heads"
    print("All tests in `test_layer_matched_random_heads` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 4: decoding and mitigation
# ---------------------------------------------------------------------------------------------------------------------


class _FakeLens:
    yes_ids, no_ids = [0], [1, 2]

    def __init__(self):
        g = t.Generator().manual_seed(0)
        self.norm = nn.LayerNorm(4)
        with t.no_grad():
            self.norm.weight.copy_(t.rand(4, generator=g) + 0.5)
        self.lm_head = nn.Linear(4, 5, bias=False)
        with t.no_grad():
            self.lm_head.weight.copy_(t.randn(5, 4, generator=g))


def test_logit_lens_margins(logit_lens_margins: Callable):
    vlm = _FakeLens()
    g = t.Generator().manual_seed(1)
    resid = t.randn(7, 4, generator=g) * 10
    out = logit_lens_margins(vlm, resid)
    assert out.shape == (7,), f"One margin per layer, got {tuple(out.shape)}"
    logits = vlm.lm_head(vlm.norm(resid))
    expected = logits[:, 0] - logits[:, 1:3].logsumexp(-1)
    assert t.allclose(out.float(), expected, atol=1e-4), "Apply the final norm, then the unembedding, then the margin"
    print("All tests in `test_logit_lens_margins` passed!")


def test_vcd_margins(vcd_margins: Callable):
    calls = []

    def margins_fn(images, texts):
        calls.append(images)
        return t.tensor([float(np.asarray(im).astype(float).std()) for im in images])

    img = Image.fromarray(np.full((16, 16, 3), 120, dtype=np.uint8))
    out = vcd_margins(margins_fn, [img, img], ["a", "b"], alpha=0.5, noise=40.0, seed=0)
    clean, noisy = calls[0], calls[1]
    assert np.asarray(clean[0]).std() == 0, "The first call should see the clean images"
    sd = float(np.asarray(noisy[0]).astype(float).std())
    assert 30 < sd < 50, f"The distorted image should have pixel noise of std about 40, got {sd:.1f}"
    assert np.asarray(noisy[0]).dtype == np.uint8, "Clip the noisy pixels to 0..255 and keep a uint8 RGB image"
    assert t.allclose(out, 1.5 * t.zeros(2) - 0.5 * t.tensor([sd, float(np.asarray(noisy[1]).std())]), atol=1e-4), (
        "VCD margin = (1 + alpha) * clean margin - alpha * distorted margin"
    )
    print("All tests in `test_vcd_margins` passed!")
