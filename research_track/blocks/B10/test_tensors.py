"""Offline checks for the functions that take tensors. Skipped where PyTorch isn't installed.

Set MINE=1 to test your versions in exercises.py.
"""

import math
import re
from functools import partial

import pytest

from research_track.blocks.B10.test_studies import load, rejects

torch = pytest.importorskip("torch")
F = torch.nn.functional
assert_close = partial(torch.testing.assert_close, check_dtype=False)  # an answer in double precision is fine too


# ---- W47 -------------------------------------------------------------------------------------------------------------


def check_words_in_context(fn):
    captions = ["A giraffe.", "42", "Two café dogs, a DOG", "Man's T-shirt"]
    ends = [[1, 5, 9, 10], [1, 2], [3, 8, 13, 14, 16, 18, 20], [3, 5, 7, 13]]  # "gir|affe", " café", "D|OG", "-shirt"
    offsets = torch.zeros(4, 9, 2, dtype=torch.long)  # the rest is padding
    for i, row in enumerate(ends):
        offsets[i, : len(row)] = torch.tensor([[0, *row[:-1]], row]).T
    states = 5 * torch.randn(4, 9, 16, generator=torch.Generator().manual_seed(0))
    entries = [("a", 0, 0), ("giraffe", 0, 2), ("two", 2, 0), ("dogs", 2, 2), ("a", 2, 4), ("dog", 2, 6)]
    entries += [("man", 3, 0), ("s", 3, 1), ("t", 3, 2), ("shirt", 3, 3)]
    for half in (states.to(torch.bfloat16), states.to(torch.float16)):
        vectors, words, sources = fn(half, offsets, captions)
        assert list(words) == [w for w, _, _ in entries], "the words are off (lower case, repeats, order, no 'caf')"
        assert list(sources) == [captions[i] for _, i, _ in entries], "sources should hold each word's own caption"
        assert vectors.shape == (len(entries), 16), "one vector per word"
        lengths = vectors.double().norm(dim=-1)
        assert_close(lengths, torch.ones_like(lengths), rtol=0, atol=1e-5, msg="not length 1 in full precision")
        for vector, (word, i, t) in zip(vectors, entries, strict=True):
            right = F.normalize(half[i, t].double(), dim=-1)
            message = f"'{word}' in {captions[i]!r} should be token {t}, in full precision"
            assert_close(vector.double(), right, rtol=0, atol=1e-5, msg=message)


def test_words_in_context():
    check_words_in_context(load("w47_neighbors", "words_in_context"))

    def unit(vectors):
        return F.normalize(vectors.float(), dim=-1)

    def version(token=None, spell=str.lower, scale=unit, pattern="[A-Za-z]+", keep=None):
        """The right answer, except for the part you pass in."""

        def fn(states, offsets, captions):
            vectors, words, sources = [], [], []
            for i, caption in enumerate(captions):
                last = {end: t for t, (_, end) in enumerate(offsets[i].tolist())}
                for match in re.finditer(pattern, caption):
                    if match.end() in last or token is any_end:
                        t = last.get(match.end())
                        vectors.append(states[i, t if token is None else token(offsets[i], match, t)])
                        words.append(spell(match.group()))
                        sources.append(caption)
            rows = list(range(len(words))) if keep is None else keep(words)
            return scale(torch.stack(vectors)[rows]), [words[r] for r in rows], tuple(sources[r] for r in rows)

        return fn

    def any_end(offsets, match, _):  # the last token that doesn't end after the word, which can be padding
        return int(torch.nonzero(offsets[:, 1] <= match.end())[-1])

    def first_token(offsets, match, _):
        return int(torch.nonzero(offsets[:, 1] > match.start())[0])

    def first_row(states, offsets, captions):  # every word from the first caption's states
        return version()(states[:1].expand_as(states), offsets, captions)

    def word_mean(states, offsets, captions):  # the average over a word's tokens
        states = states.float()
        mixed = states.clone()
        for i, t in ((0, 2), (2, 6)):
            mixed[i, t] = states[i, t - 1 : t + 1].mean(0)
        return version()(mixed, offsets, captions)

    for wrong in (
        version(first_token),
        version(any_end),
        version(lambda offsets, match, t: t - 1),
        version(lambda offsets, match, t: t + 1),
        first_row,
        word_mean,
        version(spell=str),
        version(pattern=r"\S+"),
        version(pattern=r"\w+"),
        version(keep=lambda words: [words.index(w) for w in dict.fromkeys(words)]),  # one entry per different word
        version(scale=lambda v: v.float()),
        version(scale=lambda v: F.normalize(v, dim=-1).float()),  # rounded first
        version(scale=lambda v: F.normalize(v.float(), dim=0)),
        lambda *a: (*version()(*a)[:2], list(range(10))),
    ):
        rejects(check_words_in_context, wrong)

    def token_by_token(states, offsets, captions):
        found = []
        for i, caption in enumerate(captions):
            word = {m.end(): m.group().lower() for m in re.finditer("[a-z]+", caption, re.IGNORECASE | re.ASCII)}
            ends = enumerate(offsets[i, :, 1].tolist())
            found += [(states[i, t].double(), word[end], caption) for t, end in ends if end in word]
        vectors, words, sources = zip(*found, strict=True)
        vectors = torch.stack(vectors)
        return [vectors / vectors.square().sum(1, keepdim=True).sqrt(), words, sources]

    check_words_in_context(version())
    check_words_in_context(token_by_token)


def check_nearest_words(fn):
    bank = F.normalize(torch.tensor([[1.0, 0.1], [1, 0.2], [1, 0.5], [0, 1], [-1, 0]]), dim=-1)
    words = ["horse", "horse", "cart", "sky", "road"]
    # "horse" owns the two nearest rows, but it is one word.
    assert fn(torch.tensor([[2.0, 0.0]]), bank, words, 3) == [["horse", "cart", "sky"]]
    # A long query must not change the order, and other dtypes must work.
    queries = torch.tensor([[0.0, 100.0], [-3.0, 0.1]], dtype=torch.float64)
    assert fn(queries, bank, words, 1) == [["sky"], ["road"]]
    # Each query has its own length: 5 along the second axis beats 0.2 along the first.
    pair = F.normalize(torch.tensor([[1.0, 0.1], [0.1, 1.0]]), dim=-1)
    assert fn(torch.tensor([[0.2, 5.0]]), pair, ["left", "up"], 1) == [["up"]]
    # One caption's "bark" fits perfectly and another's doesn't fit at all. The best one counts.
    dog_or_tree = F.normalize(torch.tensor([[1.0, 0], [0, -1], [1, 0.3]]), dim=-1)
    assert fn(torch.tensor([[1.0, 0]]), dog_or_tree, ["bark", "bark", "tree"], 2) == [["bark", "tree"]]
    assert fn(torch.tensor([[1.0, 0]]), dog_or_tree[[1, 0, 2]], ["bark", "bark", "tree"], 1) == [["bark"]]
    # A frequent word must not crowd out the runner-up, also when another query has its three words at once.
    many = torch.cat([bank[:1].expand(1025, -1), bank[2:4]])
    found = fn(torch.tensor([[1.0, 0], [0, 1]]), many, ["horse"] * 1025 + ["cart", "sky"], 3)
    message = "every query needs its k words, however many rows one word owns"
    assert found == [["horse", "cart", "sky"], ["sky", "cart", "horse"]], message
    # The model's states come in half precision. Rounded to it, both of these similarities are 1.
    close = F.normalize(torch.tensor([[1.0, 0.05], [1.0, 0.02]]), dim=-1)
    query = torch.tensor([[1.0, 0.0]])
    assert fn(query.to(torch.bfloat16), close, ["near", "nearest"], 1) == [["nearest"]], "use the bank's precision"
    # A word can come back after another one, and two fair rows don't beat one good row.
    mixed = F.normalize(torch.tensor([[1.0, 0.8], [1, 0.2], [1, 0.9], [1, 1], [0, 1]]), dim=-1)
    words = ["horse", "cart", "dog", "horse", "sky"]
    assert fn(query, mixed, words, 4) == [["cart", "horse", "dog", "sky"]]
    # The best of several bad fits still counts: seen from the other side, the order turns round.
    assert fn(-query, mixed, words, 4) == [["sky", "horse", "dog", "cart"]]


def test_nearest_words():
    check_nearest_words(load("w47_neighbors", "nearest_words"))

    def rows_not_words(queries, bank, words, k=1):
        order = (F.normalize(queries.to(bank.dtype), dim=-1) @ bank.T).topk(k).indices.tolist()
        return [[words[i] for i in row] for row in order]

    def average_vector(queries, bank, words, k=1):  # ranks a word by its mean instead of its best row
        kinds = list(dict.fromkeys(words))
        means = torch.stack([bank[[w == kind for w in words]].mean(0) for kind in kinds])
        order = (F.normalize(queries.to(bank.dtype), dim=-1) @ means.T).topk(k).indices.tolist()
        return [[kinds[i] for i in row] for row in order]

    def first_vector(queries, bank, words, k=1):
        kinds = list(dict.fromkeys(words))
        firsts = bank[[words.index(kind) for kind in kinds]]
        order = (F.normalize(queries.to(bank.dtype), dim=-1) @ firsts.T).topk(k).indices.tolist()
        return [[kinds[i] for i in row] for row in order]

    def wrong_axis(queries, bank, words, k=1):
        order = (F.normalize(queries.to(bank.dtype), dim=0) @ bank.T).argsort(-1, descending=True).tolist()
        return [list(dict.fromkeys(words[i] for i in row))[:k] for row in order]

    def among_the_nearest_rows(queries, bank, words, k=1, rows=1024):
        nearest = (F.normalize(queries.to(bank.dtype), dim=-1) @ bank.T).topk(min(rows, len(words))).indices.tolist()
        return [list(dict.fromkeys(words[i] for i in row))[:k] for row in nearest]

    def until_one_query_is_done(queries, bank, words, k=1):  # looks at more and more rows, but stops too early
        for rows in range(k, len(words) + 1):
            found = among_the_nearest_rows(queries, bank, words, k, rows)
            if any(len(row) == k for row in found):
                break
        return found

    rejects(check_nearest_words, among_the_nearest_rows)
    rejects(check_nearest_words, until_one_query_is_done)
    rejects(check_nearest_words, first_vector)
    rejects(check_nearest_words, wrong_axis)
    rejects(check_nearest_words, rows_not_words)
    rejects(check_nearest_words, average_vector)


# ---- W49 -------------------------------------------------------------------------------------------------------------


def check_bottleneck(fn):
    gen = torch.Generator().manual_seed(0)
    pictures, W1, W2 = (torch.randn(shape, generator=gen, requires_grad=True) for shape in ((3, 2, 5), (3, 5, 4), (3, 4, 2)))
    b1 = torch.randn(3, 1, 4, generator=gen, requires_grad=True)
    out = fn(pictures, W1, b1, W2)
    assert out.shape == (3, 2, 2)
    with torch.no_grad():
        for n in range(3):
            for i in range(2):
                hidden = torch.stack([pictures[n, i] @ W1[n, :, h] + b1[n, 0, h] for h in range(4)]).clamp(min=0)
                assert_close(out[n, i], hidden @ W2[n], rtol=1e-4, atol=1e-5, msg=f"network {n}, picture {i} is off")
    out.square().sum().backward()
    assert all(part.grad is not None and part.grad.abs().sum() > 0 for part in (pictures, W1, b1, W2)), "no gradient"
    assert fn(torch.zeros(1, 7, 5), W1[:1], b1[:1], W2[:1]).shape == (1, 7, 2)
    # More pictures than networks, and trained weights that stay as they are.
    pictures = torch.randn(2, 3, 5, generator=gen, requires_grad=True)
    W1, b1, W2 = (part[:2].detach() for part in (W1, b1, W2))
    out = fn(pictures, W1, b1, W2)
    want = torch.stack([(pictures[n] @ W1[n] + b1[n]).clamp(min=0) @ W2[n] for n in range(2)])
    assert_close(out, want, rtol=1e-4, atol=1e-5, msg="two networks with three pictures each are off")
    assert out.requires_grad, "with frozen weights, the gradient must still reach the pictures"


def test_bottleneck():
    check_bottleneck(load("w49_overlap", "bottleneck"))
    relu = torch.relu
    for wrong in (
        lambda x, W1, b1, W2: (x @ W1 + b1) @ W2,
        lambda x, W1, b1, W2: relu(relu(x @ W1 + b1) @ W2),
        lambda x, W1, b1, W2: (relu(x @ W1) + b1) @ W2,
        lambda x, W1, b1, W2: relu(x @ W1) @ W2,
        lambda x, W1, b1, W2: relu(x @ W1[0] + b1[0]) @ W2[0],
        lambda x, W1, b1, W2: (relu(x @ W1 + b1) @ W2).transpose(0, 1),
        lambda x, W1, b1, W2: relu(x @ W1 + b1.repeat(1, len(x), 1)) @ W2,
        lambda x, W1, b1, W2: (relu(x @ W1 + b1) @ W2).detach(),
        lambda x, W1, b1, W2: relu(x @ W1 + b1.expand(-1, len(x), -1)[:, : x.shape[1]]) @ W2,
    ):
        rejects(check_bottleneck, wrong)

    def no_gradient_if_frozen(x, W1, b1, W2):
        with torch.set_grad_enabled(W1.requires_grad):
            return relu(x @ W1 + b1) @ W2

    rejects(check_bottleneck, no_gradient_if_frozen)
    check_bottleneck(lambda x, W1, b1, W2: relu(x @ W1 + b1) @ W2)
    check_bottleneck(lambda x, W1, b1, W2: torch.einsum("nih,nhw->niw", relu(torch.einsum("nip,nph->nih", x, W1) + b1), W2))


def check_pair_presence(fn):
    # An evenly spaced grid of uniforms turns frequencies into exact fractions (an oracle independent of the sampler).
    grid = (torch.arange(2000, dtype=torch.float32) + 0.5) / 2000
    u = torch.stack([grid, grid.flip(0)], -1)  # (2000, 2): two pairs
    for marginal, both in ((0.3, 0.0), (0.3, 0.09), (0.3, 0.2), (0.5, 0.0), (0.3, 0.3)):
        out = fn(u, marginal, both)
        assert out.shape == (2000, 4) and out.dtype == u.dtype
        assert set(out.unique().tolist()) <= {0.0, 1.0}
        assert_close(out.mean(0), torch.full((4,), marginal), atol=2e-3, rtol=0)
        for a in (0, 2):
            assert_close((out[:, a] * out[:, a + 1]).mean(), torch.tensor(both), atol=2e-3, rtol=0)
    # Each pair depends on its own draw only.
    for pair, others in ((0, slice(2, 4)), (1, slice(0, 2))):
        changed = u.clone()
        changed[:, pair] = 0.99
        assert torch.equal(fn(u, 0.3, 0.09)[:, others], fn(changed, 0.3, 0.09)[:, others])
    # One level per network, broadcast against u.
    levels = torch.tensor([0.0, 0.2])[:, None, None]
    out = fn(u.expand(2, -1, -1), 0.3, levels)
    assert out.shape == (2, 2000, 4)
    assert_close((out[..., 0] * out[..., 1]).mean(-1), torch.tensor([0.0, 0.2]), atol=2e-3, rtol=0)
    message = "every object must keep its own frequency in every network, whatever `both` is there"
    assert_close(out.mean(1), torch.full((2, 4), 0.3), atol=2e-3, rtol=0, msg=message)
    assert fn(u[None, :1, :1], 0.3, levels[:1]).shape == (1, 1, 2), "one network, picture or pair still has its axis"
    # A single picture without other axes, in double precision.
    one = torch.tensor([0.05, 0.2, 0.9], dtype=torch.float64)
    assert fn(one, 0.3, 0.09).shape == (6,) and fn(one, 0.3, 0.09).dtype == one.dtype


def test_pair_presence():
    check_pair_presence(load("w49_overlap", "pair_presence"))

    def ignores_both(u, marginal, both):
        return torch.stack([u < marginal, (u * 7919 % 1) < marginal], -1).flatten(-2).to(u.dtype)

    def loses_frequency(u, marginal, both):  # the second partner only appears with the first
        return torch.stack([u < marginal, u < torch.as_tensor(both)], -1).flatten(-2).to(u.dtype)

    reference = load("w49_overlap", "pair_presence")
    rejects(check_pair_presence, ignores_both)
    # One draw for all pairs: every frequency is right, but strangers always appear together.
    rejects(check_pair_presence, lambda u, marginal, both: reference(u[..., :1].expand(u.shape), marginal, both))
    rejects(check_pair_presence, loses_frequency)

    def one_cutoff_for_all(u, marginal, both):  # right for one level, too rare where `both` is below the highest one
        both = torch.as_tensor(both, dtype=u.dtype)
        second = (u < both) | ((u >= marginal) & (u < 2 * marginal - both.max()))
        return torch.stack([u < marginal, second], -1).flatten(-2).to(u.dtype)

    rejects(check_pair_presence, one_cutoff_for_all)
    rejects(check_pair_presence, lambda u, marginal, both: reference(u, marginal, both).squeeze())


def check_added_evidence(fn):
    # A linear logit: the effect of added pixels is their dot product with the weights, whatever the base.
    weights = torch.tensor([[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]])  # 2 networks, 3 pixels
    logit = lambda x: torch.einsum("nip,np->ni", x, weights) + 7.0
    base = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    partner = torch.tensor([0.0, 1.0, 0.0]).expand(2, 2, 3)
    control = torch.tensor([0.0, 0.0, 1.0]).expand(2, 2, 3)
    assert_close(fn(logit, base, partner, control), torch.tensor([-2.5, 4.0]))
    # Nonlinear: the effect depends on the base image, so it must be measured on the base that was given.
    square = lambda x: x.sum(-1) ** 2
    one = torch.ones(1, 1, 3)
    # (3 + 3)^2 - 3^2 = 27 for the partner, (3 + 0)^2 - 3^2 = 0 for an empty control.
    assert_close(fn(square, one, one, 0 * one), torch.tensor([27.0]))
    # Each glyph is added to the target on its own: (3 + 6)^2 - (3 + 3)^2 = 45.
    assert_close(fn(square, one, 2 * one, one), torch.tensor([45.0]))
    # Three pictures with a stamp each: 27, 72 and 135 more than an empty control, 78 on average.
    stamps = torch.stack([one[0, 0], 2 * one[0, 0], 3 * one[0, 0]])[None]
    assert_close(fn(square, one.expand(1, 3, 3), stamps, 0 * stamps), torch.tensor([78.0]))
    # Every picture keeps its own base: (3 + 3)^2 - 3^2 = 27 and (6 + 3)^2 - 6^2 = 45, 36 on average.
    bases, ink = torch.cat([one, 2 * one], 1), one.expand(1, 2, 3)
    assert_close(fn(square, bases, ink, 0 * ink), torch.tensor([36.0]))
    # In the study, picture i asks for its own object. So every call has to hold all pictures, once and in order.
    asked = torch.tensor([[[0], [1], [2]]])
    own_pixel = lambda x: x.gather(2, asked)[..., 0]
    empty = torch.zeros(1, 3, 3)
    ink = torch.diag(torch.tensor([3.0, 6.0, 9.0]))[None]
    assert_close(fn(own_pixel, empty, ink, empty), torch.tensor([6.0]))
    # Noise makes pixels negative, and nothing is clipped: (-3 + 3)^2 - (-3)^2 = -9.
    assert_close(fn(square, -one, one, 0 * one), torch.tensor([-9.0]))
    # Control stamps of 1 and 2 add 27 and 72, 49.5 on average. In the second network, 3 and 0 add 135 and 0.
    control = torch.tensor([[1.0, 2.0], [3.0, 0.0]])[..., None].expand(2, 2, 3)
    message = "every picture has its own control stamp: don't reuse one, and average the logits, not the stamps"
    assert_close(fn(square, one.expand(2, 2, 3), 0 * control, control), torch.tensor([-49.5, -67.5]), msg=message)


def test_added_evidence():
    check_added_evidence(load("w49_overlap", "added_evidence"))
    # Forgets the control glyph.
    rejects(check_added_evidence, lambda f, x, b, c: (f(x + b) - f(x)).mean(-1))
    # Shows each glyph on an empty picture instead of on the target's.
    rejects(check_added_evidence, lambda f, x, b, c: (f(b) - f(c)).mean(-1))
    # Uses the first picture's stamps for all of them.
    rejects(check_added_evidence, lambda f, x, b, c: (f(x + b[:, :1]) - f(x + c[:, :1])).mean(-1))
    # Adds every stamp to the first picture.
    rejects(check_added_evidence, lambda f, x, b, c: (f(x[:, :1] + b) - f(x[:, :1] + c)).mean(-1))
    # Swaps one glyph for the other in a single picture.
    rejects(check_added_evidence, lambda f, x, b, c: (f(x + b - c) - f(x)).mean(-1))
    # One control stamp for all pictures: the first one, or the average.
    rejects(check_added_evidence, lambda f, x, b, c: (f(x + b) - f(x + c[:, :1])).mean(-1))
    rejects(check_added_evidence, lambda f, x, b, c: (f(x + b) - f(x + c.mean(1, keepdim=True))).mean(-1))


def check_interaction(fn):
    def logits(*images):  # one world, one entry per image: (A detected, B detected)
        return torch.tensor([[[0.2 if d else 0.0 for d in image] for image in images]])  # 0 isn't detected

    partner = logits((1, 0), (0, 1), (0, 0), (1, 1))  # 3/4 missed
    control = logits((1, 1), (1, 0))  # 1/2 missed
    partner_ref = logits((1, 1), (1, 1), (1, 1), (0, 1))  # 1/4 missed
    control_ref = logits((1, 1), (1, 0))  # 1/2 missed
    # (0.75 - 0.5) - (0.25 - 0.5) = 0.5. Counting missed objects instead of images would give 0.25.
    assert_close(fn(partner, control, partner_ref, control_ref), torch.tensor([0.5]))
    # With strangers never missed in the reference: (0.75 - 0.5) - (0.25 - 0) = 0.
    assert_close(fn(partner, control, partner_ref, logits((1, 1))), torch.tensor([0.0]))
    # Every world gets its own number: 0.5 in the first, 0 in a second one where partners behave like strangers.
    second = fn(*(torch.cat([a, b]) for a, b in (
        (partner, partner_ref), (control, control_ref), (partner_ref, partner_ref), (control_ref, control_ref)
    )))
    assert_close(second, torch.tensor([0.5, 0.0]))


def test_interaction():
    from research_track.blocks.B10.w49_overlap import interaction as reference

    check_interaction(reference)

    def counts_objects(p, c, pr, cr):  # missed objects instead of images with a miss
        rate = lambda logits: (logits <= 0).float().mean((1, 2))
        return (rate(p) - rate(c)) - (rate(pr) - rate(cr))

    def no_reference(p, c, pr, cr):
        rate = lambda logits: (~(logits > 0).all(-1)).float().mean(-1)
        return rate(p) - rate(c)

    def no_strangers(p, c, pr, cr):
        rate = lambda logits: (~(logits > 0).all(-1)).float().mean(-1)
        return rate(p) - rate(pr)

    rejects(check_interaction, lambda *four: reference(*(x.flatten(0, 1)[None] for x in four)).expand(len(four[0])))
    def reads_probabilities(p, c, pr, cr):  # a logit of 0.2 is a yes, although it is below one half
        rate = lambda logits: (~(logits > 0.5).all(-1)).float().mean(-1)
        return (rate(p) - rate(c)) - (rate(pr) - rate(cr))

    def zero_is_a_yes(p, c, pr, cr):
        rate = lambda logits: (~(logits >= 0).all(-1)).float().mean(-1)
        return (rate(p) - rate(c)) - (rate(pr) - rate(cr))

    rejects(check_interaction, reads_probabilities)
    rejects(check_interaction, zero_is_a_yes)
    rejects(check_interaction, no_strangers)
    rejects(check_interaction, counts_objects)
    rejects(check_interaction, no_reference)


def check_movement(fn):
    empty = torch.tensor([[1.0, 1.0]])  # an empty picture doesn't sit at the origin
    east, north, west = (empty + torch.tensor([step]) for step in ([2.0, 0.0], [0.0, 2.0], [-2.0, 0.0]))
    assert_close(fn(empty, east, north, east + north - empty), torch.tensor([2**0.5]))
    assert_close(fn(empty, east, west, empty), torch.tensor([0.0]))  # opposite ways: they cancel
    assert_close(fn(empty, east, east, 2 * east - empty), torch.tensor([2.0]))  # same way: they add up
    assert_close(fn(empty, east, north, empty), torch.tensor([0.0]))  # both can look like neither
    # Every network has its own empty state and its own scale: 6 east and 2 north give sqrt(40) / 4.
    other = torch.tensor([[4.0, -3.0]])
    far, near = other + torch.tensor([[6.0, 0.0]]), other + torch.tensor([[0.0, 2.0]])
    pairs = (empty, other), (east, far), (north, near), (east + north - empty, far + near - other)
    assert_close(fn(*(torch.cat(pair) for pair in pairs)), torch.tensor([2**0.5, 10**0.5 / 2]))
    # The bottleneck can be wider than two. Each glyph alone moves it by 3 and both together by 7.
    empty = torch.ones(1, 3)
    states = (empty + torch.tensor([step]) for step in ([1.0, 2.0, 2.0], [2.0, -2.0, 1.0], [2.0, 3.0, 6.0]))
    message = "use the Euclidean length over all dimensions of the bottleneck"
    assert_close(fn(empty, *states), torch.tensor([7 / 3]), msg=message)


def test_movement():
    check_movement(load("w49_overlap", "movement"))
    size = lambda x: x.norm(dim=-1)
    # From the origin, by the sum instead of the mean, adding up the two single glyphs instead of looking at both, by
    # the angle alone, and all networks in one number.
    rejects(check_movement, lambda e, a, b, ab: 2 * size(ab) / (size(a) + size(b)))
    rejects(check_movement, lambda e, a, b, ab: size(ab - e) / (size(a - e) + size(b - e)))
    rejects(check_movement, lambda e, a, b, ab: 2 * size(a + b - 2 * e) / (size(a - e) + size(b - e)))
    rejects(check_movement, lambda e, a, b, ab: F.cosine_similarity(a - e, b - e, dim=-1))
    rejects(check_movement, lambda e, a, b, ab: (2 * (ab - e).norm() / ((a - e).norm() + (b - e).norm())).expand(len(e)))
    # Single movements measured along the axes, and only the two dimensions that a plot would show.
    blocks = lambda x: x.abs().sum(-1)
    rejects(check_movement, lambda e, a, b, ab: 2 * size(ab - e) / (blocks(a - e) + blocks(b - e)))
    reference = load("w49_overlap", "movement")
    rejects(check_movement, lambda *states: reference(*(x[:, :2] for x in states)))


# ---- W50 -------------------------------------------------------------------------------------------------------------


def check_contrastive_loss(fn):
    eye = torch.eye(2)
    b = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    # logits [[1,1],[0,0]]: rows cost log 2 each; columns cost log(1+1/e) and log(1+e)
    want = (math.log(2) + (math.log(1 + math.exp(-1)) + math.log(1 + math.e)) / 2) / 2
    assert abs(float(fn(eye, b, 1.0)) - want) < 1e-5
    assert abs(float(fn(3 * eye, 5 * b, 1.0)) - want) < 1e-5  # lengths must not matter
    uneven = torch.tensor([[1.0], [4.0]])  # not even when every picture has its own
    assert abs(float(fn(uneven * eye, uneven.flip(0) * b, 1.0)) - want) < 1e-5
    assert abs(float(fn(eye, eye, 0.5)) - math.log(1 + math.exp(-2))) < 1e-5  # temperature divides
    assert abs(float(fn(eye, eye)) - math.log(1 + math.exp(-5))) < 1e-5, "the default temperature is 0.2"
    three = torch.eye(3)  # one right answer among three, not three separate yes-or-no questions
    assert abs(float(fn(three, three, 1.0)) - math.log(1 + 2 * math.exp(-1))) < 1e-5
    first, second = (torch.randn(4, 3, generator=torch.Generator().manual_seed(i)).requires_grad_() for i in range(2))
    fn(first, second).sum().backward()
    for view in (first, second):
        assert view.grad is not None and view.grad.abs().sum() > 0, "both views must receive a gradient"
    both = fn(torch.stack([eye, eye]), torch.stack([eye, b]), 1.0)
    assert both.shape == (2,) and abs(float(both[1]) - want) < 1e-5  # one loss per network
    assert fn(torch.ones(2, 1, 3, 4), torch.ones(2, 1, 3, 4)).shape == (2, 1), "any number of leading axes"
    # Three pictures in two dimensions, the first two alike: the pictures compete, not the dimensions.
    skinny = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    want = (2 * math.log(2 * math.e + 1) + math.log(math.e + 2)) / 3 - 1
    assert abs(float(fn(skinny, skinny, 1.0)) - want) < 1e-5
    # Opposite pictures off the axes have cosine -1, so the right answer leads by 2.
    corners = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
    message = "divide by the Euclidean length, and keep negative similarities"
    assert abs(float(fn(corners, corners, 1.0)) - math.log(1 + math.exp(-2))) < 1e-5, message
    # Both directions send their gradient to both views, through the lengths too.
    views = [view.detach().double().requires_grad_() for view in (first, second)]
    whole = torch.autograd.gradcheck(lambda a, b: fn(a, b, 0.5), views, raise_exception=False)
    assert whole, "part of the gradient is missing"


def test_contrastive_loss():
    check_contrastive_loss(load("w50_objectives", "contrastive_loss"))

    def one_direction(a, b, temperature=0.2):
        a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
        return -(a @ b.transpose(-1, -2) / temperature).log_softmax(-1).diagonal(dim1=-1, dim2=-2).mean(-1)

    def unnormalised(a, b, temperature=0.2):
        logits = a @ b.transpose(-1, -2) / temperature
        f = logits.log_softmax(-1).diagonal(dim1=-1, dim2=-2)
        g = logits.log_softmax(-2).diagonal(dim1=-1, dim2=-2)
        return -(f + g).mean(-1) / 2

    def pairwise(a, b, temperature=0.2):  # averages a separate two-way choice against every rival
        s = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).transpose(-1, -2) / temperature
        own = s.diagonal(dim1=-1, dim2=-2)
        rival = ~torch.eye(s.shape[-1], dtype=torch.bool)
        rows = F.softplus(s - own[..., :, None])[..., rival].mean(-1)
        return (rows + F.softplus(s - own[..., None, :])[..., rival].mean(-1)) / 2

    reference = load("w50_objectives", "contrastive_loss")
    rejects(check_contrastive_loss, pairwise)
    rejects(check_contrastive_loss, lambda a, b, temperature=1.0: reference(a, b, temperature))
    rejects(check_contrastive_loss, lambda a, b, temperature=0.2: reference(a, b.detach(), temperature))
    rejects(check_contrastive_loss, one_direction)
    rejects(check_contrastive_loss, unnormalised)
    typical = lambda x: x / x.norm(dim=-1, keepdim=True).mean(-2, keepdim=True)  # one length for all pictures
    rejects(check_contrastive_loss, lambda a, b, temperature=0.2: unnormalised(typical(a), typical(b), temperature))
    by_sum = lambda x: F.normalize(x, p=1, dim=-1)
    rejects(check_contrastive_loss, lambda a, b, temperature=0.2: unnormalised(by_sum(a), by_sum(b), temperature))

    def no_negative_cosines(a, b, temperature=0.2):
        s = (F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).transpose(-1, -2)).clamp(min=0) / temperature
        own = s.diagonal(dim1=-1, dim2=-2)
        return (s.logsumexp(-1) + s.logsumexp(-2) - 2 * own).mean(-1) / 2

    rejects(check_contrastive_loss, no_negative_cosines)


class Toy(torch.nn.Module):
    """One linear map per network: pictures to codes, or codes to codes."""

    def __init__(self, inputs, outputs, seed):
        super().__init__()
        weight = torch.randn(2, inputs, outputs, generator=torch.Generator().manual_seed(seed))
        self.weight = torch.nn.Parameter(weight)

    def forward(self, x):
        return x.flatten(2) @ self.weight


def check_latent_prediction_loss(fn):
    gen = torch.Generator().manual_seed(0)
    context, whole = (torch.randn(2, 5, 3, 2, 2, generator=gen) for _ in range(2))  # 2 networks, 5 pictures

    def run(own_target, target_learns):
        """The loss and the gradients of (encoder, predictor, target), next to what they should be."""
        encoder, predictor = Toy(12, 4, 1), Toy(4, 4, 2)
        nets = [encoder, predictor, Toy(12, 4, 3) if own_target else encoder]
        loss = fn(*nets, context, whole, target_learns)
        assert loss.shape == (2,), "return one loss per network"
        assert loss.requires_grad, "no gradient reaches any network"
        assert all(net.weight.requires_grad for net in nets), "a network's requires_grad was switched off"
        # The guess and the goal use separate copies of the weights, so each route has its own gradient.
        E, P, T = (net.weight.detach().clone().requires_grad_() for net in nets)
        want = []
        for n in range(2):
            errors = []
            for i in range(5):
                code = whole[n, i].flatten() @ T[n]
                centred = code - code.sum() / 4
                goal = centred / (centred.square().sum() / 4).sqrt()
                errors.append((context[n, i].flatten() @ E[n] @ P[n] - goal).square().sum() / 4)
            want.append(sum(errors) / 5)
        want = torch.stack(want)
        through_guess, predictors, through_goal = torch.autograd.grad(want.sum(), (E, P, T))
        assert_close(loss.detach(), want.detach(), rtol=1e-3, atol=0, msg="the loss is off")
        loss.sum().backward()
        grads = [torch.zeros_like(net.weight) if net.weight.grad is None else net.weight.grad for net in nets]
        return grads, through_guess, predictors, through_goal

    close = partial(assert_close, rtol=2e-3, atol=1e-4)
    # A separate target, like the slow average. It learns only when it may.
    (encoder, predictor, target), through_guess, predictors, _ = run(True, False)
    close(encoder, through_guess, msg="the encoder's gradient is off")
    close(predictor, predictors, msg="the predictor's gradient is off")
    assert not target.any(), "the target got a gradient, although target_learns is False"
    (encoder, _, target), through_guess, _, through_goal = run(True, True)
    close(encoder, through_guess, msg="the encoder's gradient is off")
    close(target, through_goal, msg="the target's gradient is off, although target_learns is True")
    # The encoder is its own target. The guess always trains it, the goal only when it may.
    (encoder, _, _), through_guess, _, _ = run(False, False)
    close(encoder, through_guess, msg="target_learns is False: the encoder may only learn through its guess")
    (encoder, _, _), through_guess, _, through_goal = run(False, True)
    close(encoder, through_guess + through_goal, msg="target_learns is True: the encoder learns through guess and goal")


def test_latent_prediction_loss():
    check_latent_prediction_loss(load("w50_objectives", "latent_prediction_loss"))
    rescale = lambda z: F.layer_norm(z, z.shape[-1:])
    error = lambda guess, goal: (guess - goal).square().mean((-2, -1))
    stop = lambda z, learns: z if learns else z.detach()

    def switches_off_the_target(e, p, t, context, whole, learns):
        t.requires_grad_(learns)
        return error(p(e(context)), rescale(t(whole)))

    def no_gradient_at_all(e, p, t, context, whole, learns):
        with torch.set_grad_enabled(learns):
            return error(p(e(context)), rescale(t(whole)))

    def across_the_batch(e, p, t, context, whole, learns):
        goal = stop(t(whole), learns)
        return error(p(e(context)), (goal - goal.mean(1, keepdim=True)) / goal.std(1, keepdim=True, correction=0))

    def sample_deviation(e, p, t, context, whole, learns):  # divides by width - 1
        goal = stop(t(whole), learns)
        return error(p(e(context)), (goal - goal.mean(-1, keepdim=True)) / goal.std(-1, keepdim=True))

    for wrong in (
        switches_off_the_target,
        no_gradient_at_all,
        across_the_batch,
        sample_deviation,
        # Never stops the gradient, always stops it, stops it the wrong way round, or stops the guess.
        lambda e, p, t, c, w, learns: error(p(e(c)), rescale(t(w))),
        lambda e, p, t, c, w, learns: error(p(e(c)), rescale(t(w)).detach()),
        lambda e, p, t, c, w, learns: error(p(e(c)), rescale(stop(t(w), not learns))),
        lambda e, p, t, c, w, learns: error(stop(p(e(c)), learns), rescale(t(w))),
        # Goes by which network it is instead of by the flag.
        lambda e, p, t, c, w, learns: error(p(e(c)), rescale(stop(t(w), t is e))),
        # The encoder always makes the target.
        lambda e, p, t, c, w, learns: error(p(e(c)), rescale(stop(e(w), learns))),
        # The pictures are swapped, the predictor is missing, or it also works on the goal.
        lambda e, p, t, c, w, learns: error(p(e(w)), rescale(stop(t(c), learns))),
        lambda e, p, t, c, w, learns: error(e(c), rescale(stop(t(w), learns))),
        lambda e, p, t, c, w, learns: error(p(e(c)), rescale(stop(p(t(w)), learns))),
        # Nothing is rescaled, or the guess is too.
        lambda e, p, t, c, w, learns: error(p(e(c)), stop(t(w), learns)),
        lambda e, p, t, c, w, learns: error(rescale(p(e(c))), rescale(stop(t(w), learns))),
        # Sums over the width, or gives all networks one number.
        lambda e, p, t, c, w, learns: 4 * error(p(e(c)), rescale(stop(t(w), learns))),
        lambda e, p, t, c, w, learns: error(p(e(c)), rescale(stop(t(w), learns))).mean().expand(2),
    ):
        rejects(check_latent_prediction_loss, wrong)

    def by_hand(e, p, t, context, whole, learns):
        with torch.set_grad_enabled(learns):
            goal = t(whole).double()
            goal = goal - goal.mean(-1, keepdim=True)
            goal = goal / goal.square().mean(-1, keepdim=True).sqrt()
        return (p(e(context)) - goal).pow(2).flatten(1).mean(1)

    def one_network_at_a_time(e, p, t, context, whole, learns):
        goal, guess = stop(rescale(t(whole)), learns), p(e(context))
        return torch.stack([F.mse_loss(a, b) for a, b in zip(guess, goal)])

    check_latent_prediction_loss(by_hand)
    check_latent_prediction_loss(one_network_at_a_time)


def check_effective_rank(fn):
    x = torch.tensor([[2.0, 0], [-2, 0], [0, 1], [0, -1]])  # axis variances 4 : 1
    assert abs(float(fn(x)) - 25 / 17) < 1e-5
    assert abs(float(fn(x + 10)) - 25 / 17) < 1e-5  # position of the cloud is not spread
    assert abs(float(fn(x + torch.tensor([10.0, 3.0]))) - 25 / 17) < 1e-5  # each coordinate has its own mean
    assert abs(float(fn(0.01 * x)) - 25 / 17) < 1e-5  # blind to overall scale
    assert abs(float(fn(1e-4 * x)) - 25 / 17) < 1e-5  # a collapsed cloud still has a shape
    turn = torch.tensor([[0.6, 0.8], [-0.8, 0.6]])
    assert abs(float(fn(x @ turn)) - 25 / 17) < 1e-5  # principal axes, not coordinates
    assert abs(float(fn(1e-6 * x)) - 25 / 17) < 1e-5  # tiny isn't the same as identical
    both = fn(torch.stack([x + 10, torch.tensor([[1.0, 0], [-1, 0], [0, 1], [0, -1]])]))  # each has its own centre
    assert torch.allclose(both.float(), torch.tensor([25 / 17, 2.0]))
    assert abs(float(fn(torch.cat([torch.eye(8), -torch.eye(8)]))) - 8) < 1e-5, "eight equal axes count as eight"
    assert float(fn(torch.full((7, 2), 0.1))) == 0, "identical points have no spread, not even from rounding"
    same = torch.full((3, 2), 0.1, dtype=torch.float64)  # in double precision, the mean of three 0.1s isn't 0.1
    assert float(fn(same)) == 0, "identical points have no spread: subtract the first row before the mean"
    # Variances 25 : 1 : 0. An empty direction is fine, and a weak one still counts.
    flat = torch.tensor([[5.0, 0, 0], [-5, 0, 0], [0, 1, 0], [0, -1, 0]])
    assert abs(float(fn(flat)) - 676 / 626) < 1e-5, "use every variance as it is, small ones and zeros too"


def test_effective_rank():
    fn = load("w50_objectives", "effective_rank")
    check_effective_rank(fn)
    x = torch.tensor([[2.0, 0], [-2, 0], [0, 1], [0, -1]], dtype=torch.float64)
    scales = torch.tensor([1e-90, 1e90, 0.0], dtype=torch.float64)
    ranks = fn(x * scales[:, None, None])
    assert torch.allclose(ranks.float(), torch.tensor([25 / 17, 25 / 17, 0.0]))

    def rank_from_singular_values(x):
        v = torch.linalg.svdvals(x - x.mean(-2, keepdim=True))
        return v.sum(-1) ** 2 / v.square().sum(-1)

    def rank_uncentred(x):
        v = torch.linalg.svdvals(x) ** 2
        return v.sum(-1) ** 2 / v.square().sum(-1)

    def rank_of_coordinates(x):
        v = x.var(-2)
        return v.sum(-1) ** 2 / v.square().sum(-1)

    def rank_from_rounding(x):  # the mean of seven 0.1s is not quite 0.1 in single precision
        v = torch.linalg.svdvals(x - x.sum(-2, keepdim=True) / x.shape[-2]) ** 2
        return v.sum(-1) ** 2 / v.square().sum(-1)

    def rank_one_mean(x):
        return rank_uncentred(x - x.mean())

    for wrong in (rank_from_singular_values, rank_uncentred, rank_of_coordinates, rank_from_rounding, rank_one_mean):
        rejects(check_effective_rank, wrong)

    def variances(x):
        x = x.double() - x[..., :1, :].double()
        return torch.linalg.svdvals(x - x.mean(-2, keepdim=True)) ** 2

    ratio = lambda v: v.sum(-1) ** 2 / v.square().sum(-1).clamp_min(1e-300)

    def rank_if_full(x):  # calls a flat cloud collapsed
        return ratio(variances(x)) * (variances(x).amin(-1) > 1e-9 * variances(x).amax(-1))

    def rank_of_strong_axes(x):
        v = variances(x)
        return ratio(v * (v >= 0.05 * v.amax(-1, keepdim=True)))

    def rank_centred_once(x):  # double precision alone doesn't remove the rounding
        x = x.double()
        return ratio(torch.linalg.svdvals(x - x.mean(-2, keepdim=True)) ** 2)

    check_effective_rank(lambda x: ratio(variances(x)))
    for wrong in (rank_if_full, rank_of_strong_axes, rank_centred_once):
        rejects(check_effective_rank, wrong)


def check_neighbour_scores(fn):
    x = torch.tensor([[1.0, 0], [0.9, 0.1], [-1, 0], [-0.9, -0.1]]) + torch.tensor([10.0, 0])
    shape = torch.tensor([0, 0, 1, 1])
    hue = torch.tensor([0.0, 2 * math.pi - 0.1, 3.0, 3.2])
    index, same, gap = fn(x, shape, hue, 4, 1)
    assert index.tolist() == [[1], [0], [3], [2]]  # not itself, after removing the mean
    assert float(same) == 1.0
    assert abs(float(gap) - math.degrees((0.1 + 0.1 + 0.2 + 0.2) / 4)) < 1e-3  # hue wraps around
    # Cosine, not dot product: row 1 is long, row 2 points the same way as the query.
    far = torch.tensor([[1.0, 0], [10, 10], [1, 0.125], [-5, -4], [-7, -6.125]])
    assert fn(far, torch.zeros(5, dtype=torch.long), torch.zeros(5), 1, 1)[0].tolist() == [[2]]
    # Not the shortest distance either: row 1 is far away in nearly the same direction, row 2 is close in another one.
    long = torch.tensor([[1.0, 0], [10, 0.5], [1, 0.5], [-6, -0.5], [-6, -0.5]])
    assert fn(long, torch.zeros(5, dtype=torch.long), torch.zeros(5), 1, 1)[0].tolist() == [[1]]
    index, same, _ = fn(x, shape, hue, 2, 3)
    assert index.shape == (2, 3) and abs(float(same) - 1 / 3) < 1e-6
    # The mean of all rows, not of the queries only. With k = 2, gaps on either side of a query must not cancel.
    y = torch.tensor([[1.0, 0], [1, 0.2], [-1, 0.1], [-1, -0.3], [0, 1]]) + 3
    turns = torch.tensor([0.0, 1.0, 0.0, 0.0, -1.0])
    index, _, gap = fn(y, torch.zeros(5, dtype=torch.long), turns, 2, 2)
    assert index.tolist() == [[1, 4], [0, 4]]
    assert abs(float(gap) - math.degrees((1 + 1 + 1 + 2) / 4)) < 1e-3
    # Three pictures with one and the same code: a query doesn't have to be first in its own list.
    kinds, zeros = torch.zeros(5, dtype=torch.long), torch.zeros(5)
    alike = torch.tensor([[1.0, 0], [1, 0], [1, 0], [-1, 1], [-2, -1]])
    index, _, _ = fn(alike, kinds, zeros, 3, 1)
    assert (index[:, 0] < 3).all() and (index[:, 0] != torch.arange(3)).all(), "a picture is never its own neighbour"
    # Each dimension has its own mean, and the neighbours come nearest first.
    moved = far + torch.tensor([30.0, -20.0])
    before = moved.clone()
    assert fn(moved, kinds, zeros, 1, 2)[0].tolist() == [[2, 1]]
    assert torch.equal(moved, before), "the codes were changed in place"
    # The gap runs over all neighbours, not only over those with the query's shape.
    _, _, gap = fn(x, shape, hue, 2, 3)
    turns = 0.1 + 3.0 + (2 * math.pi - 3.2) + 0.1 + 3.1 + (2 * math.pi - 3.3)
    assert abs(float(gap) - math.degrees(turns / 6)) < 1e-3
    # The nearest picture has another shape than the query.
    _, same, _ = fn(x, torch.tensor([0, 1, 0, 1]), hue, 1, 1)
    assert float(same) == 0, "compare each neighbour's shape with the query's, not with the nearest neighbour's"
    index, _, _ = fn(torch.eye(9), torch.zeros(9, dtype=torch.long), torch.zeros(9), 2)
    assert index.shape == (2, 7), "without `k`, every query gets seven neighbours"


def test_neighbour_scores():
    fn = load("w50_objectives", "neighbour_scores")
    check_neighbour_scores(fn)

    def hue_without_wrapping(x, shape, hue, queries, k):
        index, same, _ = fn(x, shape, hue, queries, k)
        return index, same, torch.rad2deg((hue[index] - hue[:queries, None]).abs()).mean()

    def finds_itself(x, shape, hue, queries, k):
        index, same, gap = fn(x, shape, hue, queries, k)
        return torch.cat([torch.arange(queries)[:, None], index], 1)[:, :k], same, gap

    def closest_by(similarity):
        def wrong(x, shape, hue, queries, k):
            s = similarity(x).fill_diagonal_(-torch.inf)
            return s[:queries].topk(k).indices, *fn(x, shape, hue, queries, k)[1:]

        return wrong

    def centred_on_the_queries(x):
        unit = F.normalize(x - x[:2].mean(0), dim=-1)
        return unit @ unit.T

    def gaps_cancel(x, shape, hue, queries, k):
        index, same, _ = fn(x, shape, hue, queries, k)
        d = hue[index] - hue[:queries, None]
        return index, same, torch.rad2deg(torch.atan2(d.sin(), d.cos()).mean(1).abs().mean())

    def shape_of_the_nearest(x, shape, hue, queries, k=7):
        index, _, gap = fn(x, shape, hue, queries, k)
        return index, (shape[index] == shape[index[:, :1]]).float().mean(), gap

    rejects(check_neighbour_scores, shape_of_the_nearest)
    rejects(check_neighbour_scores, lambda x, shape, hue, queries, k=1: fn(x, shape, hue, queries, k))
    rejects(check_neighbour_scores, closest_by(centred_on_the_queries))
    rejects(check_neighbour_scores, gaps_cancel)
    rejects(check_neighbour_scores, hue_without_wrapping)
    rejects(check_neighbour_scores, finds_itself)
    rejects(check_neighbour_scores, closest_by(lambda x: F.normalize(x, dim=-1) @ F.normalize(x, dim=-1).T))
    rejects(check_neighbour_scores, closest_by(lambda x: (x - x.mean(0)) @ (x - x.mean(0)).T))
    rejects(check_neighbour_scores, closest_by(lambda x: -torch.cdist(x, x)))


def test_one_hue_batches_leave_no_trace_of_a_pictures_own_hue():
    from research_track.blocks.B10.w50_objectives import augment, make_pool

    def inks(one_hue):  # the most frequent strong colour in each of two copies of 64 pictures
        generator = torch.Generator().manual_seed(3)
        _, stored, hue = make_pool(1, 64, generator, one_hue)
        turn = 0.7 - hue  # every picture now has the hue 0.7, up to rounding
        copies = [augment(stored, torch.arange(64)[None], generator, turn=turn)[0].flatten(2).mT for _ in range(2)]
        found = []
        for pixels in torch.cat(copies):
            strong = pixels[pixels.amax(-1) - pixels.amin(-1) > 0.5]
            colours, counts = strong.unique(dim=0, return_counts=True)
            found.append(colours[counts.argmax()])
        return torch.stack(found)

    # Turned after rounding, both copies of a picture share an ink that no other picture has.
    leaky = inks(False)
    assert torch.equal(leaky[:64], leaky[64:]) and len(leaky.unique(dim=0)) == 64
    assert len(inks(True).unique(dim=0)) == 1
