import inspect
from contextlib import contextmanager
from functools import cache
from typing import Callable

import torch as t
from transformer_lens import TransformerBridge, TransformerBridgeConfig

import part5_causal_scrubbing.utils as utils


BOS, HALF_LEN = 0, 20
DEVICE = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")


@cache
def _small_model() -> TransformerBridge:
    """The lesson's architecture with random weights, 12 small heads per layer, and biases that aren't zero.

    It makes the tests fast, and it notices what the real model wouldn't, since all of that model's biases are zero.
    """
    model = TransformerBridge.boot_native(TransformerBridgeConfig(
        d_model=48, d_head=12, n_heads=12, n_layers=2, n_ctx=64, d_vocab=10_000, attention_dir="causal", attn_only=True,
        normalization_type=None, positional_embedding_type="shortformer", seed=0, device="cpu",
    ))
    generator = t.Generator().manual_seed(0)
    # Work in the lesson's (head, in, out) layout, with nonzero biases on every projection.
    with t.no_grad():
        for embed in (model.W_E, model.W_pos):
            embed.normal_(std=0.5, generator=generator)
        for block in model.blocks:
            attn = block.attn
            for weight in (attn.W_Q, attn.W_K, attn.W_V, attn.W_O):
                weight.normal_(std=weight.shape[-2] ** -0.5, generator=generator)
            for bias in (attn.b_Q, attn.b_K, attn.b_V, attn.b_O):
                bias.normal_(std=0.3, generator=generator)
        model.W_U.normal_(std=model.cfg.d_model ** -0.5, generator=generator)
        model.b_U.normal_(std=0.3, generator=generator)
    return model.to(DEVICE).requires_grad_(False)


def _sequences(n: int, seed: int) -> t.Tensor:
    return utils.repeated_random_tokens(BOS, (n,), HALF_LEN, t.Generator().manual_seed(seed), DEVICE)


# ---- references: the same quantities computed another way (TransformerLens' own attention layer, one donor at a time) ----


@contextmanager
def _fixed_donor(donor: t.Tensor):
    """While active, every draw from the task distribution returns the one sequence `donor`. Yields the shapes asked for."""
    original, calls = utils.repeated_random_tokens, []

    def sampler(bos, batch_shape, half_len, generator, device):
        calls.append(tuple(batch_shape))
        return donor.expand(*batch_shape, len(donor)).clone().to(device)

    utils.repeated_random_tokens = sampler
    try:
        yield calls
    finally:
        utils.repeated_random_tokens = original


def _messages(model: TransformerBridge, tokens: t.Tensor) -> dict[str, t.Tensor]:
    """The embedding and each layer-0 head's output, from the cached patterns and values."""
    _, cache = model.run_with_cache(tokens, stop_at_layer=1)
    pattern, value = cache["blocks.0.attn.hook_pattern"], cache["blocks.0.attn.hook_v"]
    messages = {"embed": model.W_E[tokens]}
    for h in range(model.cfg.n_heads):
        messages[f"0.{h}"] = pattern[:, h] @ value[:, :, h] @ model.W_O[0, h]
    return messages


def _layer1(model: TransformerBridge, q_in: t.Tensor, k_in: t.Tensor, v_in: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """TransformerLens' own layer-1 attention on three inputs: head outputs (batch, seq, head, d_model) and patterns."""
    attn, pos, seen = model.blocks[1].attn, model.W_pos[: q_in.shape[1]], {}
    store = lambda name: lambda value, hook: seen.__setitem__(name, value)
    # The native attention takes a single stream. Supply separate donor streams at its three projections.
    hooks = [
        ("blocks.1.attn.q.hook_in", lambda x, hook: q_in + pos),
        ("blocks.1.attn.k.hook_in", lambda x, hook: k_in + pos),
        ("blocks.1.attn.v.hook_in", lambda x, hook: v_in),
        ("blocks.1.attn.hook_z", store("z")),
        ("blocks.1.attn.hook_pattern", store("pattern")),
    ]
    with model.hooks(fwd_hooks=hooks):
        attn(v_in)
    return t.einsum("bphe,hed->bphd", seen["z"], model.W_O[1]), seen["pattern"]


# ---- 1: the tie ----


def test_tie_preference(tie_preference: Callable, tie_break: Callable):
    n, vocab = 6, 10_000
    parts = utils.random_tie_parts(n, BOS, t.Generator().manual_seed(3), "cpu")
    rows = t.arange(n)
    prior = t.rand(n, vocab, generator=t.Generator().manual_seed(4))

    def fake_model(rule):
        def run(tokens):
            logits = 50 + 7 * t.rand(*tokens.shape, vocab, generator=t.Generator().manual_seed(5))  # misleading before the end
            logits[:, -1] = prior
            pos_b = (tokens == parts.b[:, None]).float().argmax(1)
            pos_c = (tokens == parts.c[:, None]).float().argmax(1)
            b_bonus, c_bonus = rule(tokens, pos_b, pos_c)
            logits[rows, -1, parts.b] += b_bonus
            logits[rows, -1, parts.c] += c_bonus
            return logits

        return run

    token_prior = prior[rows, parts.b] - prior[rows, parts.c]
    out = tie_preference(fake_model(lambda tokens, b, c: (t.zeros(n), t.zeros(n))), parts)
    assert tuple(out.shape) == (2, n), f"Expected shape (2, {n}): ends in X A, ends in Y A. Got {tuple(out.shape)}"
    t.testing.assert_close(out, token_prior.expand(2, n), atol=1e-4, rtol=0,
                           msg="For a model that ignores the context, both rows are logit(B) - logit(C) at the last position")
    recency = lambda tokens, b, c: (4.0 * (b > c), 4.0 * (c > b))
    out = tie_preference(fake_model(recency), parts)
    t.testing.assert_close(out, token_prior.expand(2, n), atol=1e-4, rtol=0,
                           msg="A model that always prefers the more recent follower should show no extra preference: average over both orders")
    context = lambda tokens, b, c: (3.0 * (tokens[:, -2] == tokens[rows, b - 2]), 1.0 * (tokens[:, -2] == tokens[rows, c - 2]))
    out = tie_preference(fake_model(context), parts)
    expected = t.stack([token_prior + 3, token_prior - 1])
    t.testing.assert_close(out, expected, atol=1e-4, rtol=0,
                           msg="Row 0 is the prompt that ends in X A, row 1 the prompt that ends in Y A; both are B minus C")
    strength = tie_break(out)
    assert tuple(strength.shape) == (n,), f"tie_break should return one number per prompt, shape ({n},), got {tuple(strength.shape)}"
    t.testing.assert_close(strength, t.full((n,), 2.0), atol=1e-4, rtol=0,
                           msg="Swinging from +3 (ends in X A) to -1 (ends in Y A) around the token prior is a strength of 2")
    t.testing.assert_close(tie_break(out.flip(0)), t.full((n,), -2.0), atol=1e-4, rtol=0,
                           msg="A model that goes for the follower of the *wrong* context has a negative strength: keep the sign")
    print("All tests in `test_tie_preference` passed!")


# ---- 2: the toy ----


def test_resample_matching(resample_matching: Callable):
    g = t.Generator().manual_seed(0)
    pool = t.randint(0, 10, (5000, 4), generator=g)
    pool[:, 3] = t.arange(1000, 6000)  # marks each row of the pool
    x = t.randint(0, 10, (300, 4), generator=g)
    before = x.clone()
    parity = lambda rows: (rows[:, 0] + rows[:, 1]) % 2
    out = resample_matching(x, parity, pool, g)
    assert out.shape == x.shape, f"Expected shape {tuple(x.shape)}, got {tuple(out.shape)}"
    assert t.equal(x, before), "Don't change x in place"
    assert (parity(out) == parity(x)).all(), "Every resampled row must have the same feature value as the row it replaces"
    assert (out[:, 3] >= 1000).all() and t.equal(out, pool[out[:, 3] - 1000]), "Resampled rows must be whole rows of the pool"
    assert len(out[:, 3].unique()) > 250, "Each row of x gets its own random row of the pool"
    # with a feature that's constant, every pool row is a candidate: the first column should look uniform
    out = resample_matching(x.repeat(20, 1), lambda rows: t.zeros(len(rows), dtype=t.long), pool, g)
    counts = t.bincount(out[:, 0], minlength=10).float()
    assert counts.min() > 0.6 * counts.mean(), "With a constant feature, resampled rows should be uniform over the pool"
    again = [resample_matching(x, parity, pool, t.Generator().manual_seed(7)) for _ in range(2)]
    assert t.equal(*again), "Draw with the generator you are given: the same seed should give the same rows"
    print("All tests in `test_resample_matching` passed!")


def test_loss_recovered(loss_recovered: Callable):
    assert abs(loss_recovered(scrubbed=1.0, original=1.0, random=5.0) - 1.0) < 1e-9
    assert abs(loss_recovered(scrubbed=5.0, original=1.0, random=5.0)) < 1e-9
    assert abs(loss_recovered(scrubbed=2.0, original=1.0, random=5.0) - 0.75) < 1e-9
    assert abs(loss_recovered(scrubbed=0.5, original=1.0, random=5.0) - 1.125) < 1e-9, "A scrubbed loss below the original gives more than 1"
    assert abs(loss_recovered(scrubbed=7.0, original=1.0, random=5.0) + 0.5) < 1e-9, "Doing worse than random gives a negative score: don't clip"
    print("All tests in `test_loss_recovered` passed!")


def test_toy_donors(toy_donors: dict, toy_x: t.Tensor):
    expected = {"d doesn't matter", "s only via its parity", "s only via a", "d only via c"}
    assert set(toy_donors) == expected, f"toy_donors needs exactly the four hypotheses {sorted(expected)}, got {sorted(toy_donors)}"
    same = lambda rows, column: float((rows[:, column] == toy_x[:, column]).float().mean())
    parity = lambda rows: (rows[:, 0] + rows[:, 1]) % 2
    for name, (s_from, d_from) in toy_donors.items():
        assert s_from.shape == d_from.shape == toy_x.shape, f"'{name}': both donors have the shape of toy_x"
        if name != "d only via c":
            assert same(d_from, 2) < 0.2, f"'{name}': d says nothing the hypothesis needs, so its donor should have a random c"
    for name in ["d doesn't matter", "d only via c"]:
        assert t.equal(toy_donors[name][0], toy_x), f"'{name}' says nothing about s, so s keeps its real input"
    s_from = toy_donors["s only via its parity"][0]
    assert t.equal(parity(s_from), parity(toy_x)), "'s only via its parity': the donor of s has the same parity of a + b"
    assert same(s_from, 0) < 0.5, "'s only via its parity': everything but the parity of a + b should be resampled"
    s_from = toy_donors["s only via a"][0]
    assert t.equal(s_from[:, 0], toy_x[:, 0]) and same(s_from, 1) < 0.2, "'s only via a': the donor of s has the same a, and a random b"
    d_from = toy_donors["d only via c"][1]
    assert t.equal(d_from[:, 2], toy_x[:, 2]) and same(d_from, 0) < 0.2, "'d only via c': the donor of d has the same c, and a and b are resampled"
    print("All tests in `test_toy_donors` passed!")


def test_treeified_sum(treeified_sum: Callable):
    # a pool in which one donor row always has b = 1000 a: a sum that breaks this pattern came from two donors
    a = t.arange(200)
    pool = t.stack([a, 1000 * a + (a // 2) % 2, t.zeros_like(a)], dim=1)
    x = t.stack([t.arange(60) % 7, 1000 * (t.arange(60) % 5) + (t.arange(60) % 3) % 2, t.zeros(60, dtype=t.long)], dim=1)
    features = {
        "parities": (lambda rows: rows[:, 0] % 2, lambda rows: rows[:, 1] % 2),
        "other features": (lambda rows: rows[:, 0] % 3, lambda rows: rows[:, 1] // 1000 % 5),
    }
    for name, (a_feature, b_feature) in features.items():
        s = treeified_sum(x, a_feature, b_feature, pool, t.Generator().manual_seed(0))
        assert tuple(s.shape) == (60,), f"Expected one sum per row of x, shape (60,), got {tuple(s.shape)}"
        s = s.round().long()
        best = [[(i, j) for i in range(200) for j in ((int(v) - i) // 1000,) if 0 <= j < 200 and i + int(pool[j, 1]) == int(v)] for v in s]
        assert all(best), "Each sum should be the a of one row of the pool plus the b of another"
        a_pool, b_pool = a_feature(pool), b_feature(pool)
        for a_value, b_value, pairs in zip(a_feature(x), b_feature(x), best):
            ok = [(i, j) for i, j in pairs if a_pool[i] == a_value and b_pool[j] == b_value]
            assert ok, f"a must come from a row with the same a_feature, and b from a row with the same b_feature (tested with {name})"
        assert sum(any(i == j for i, j in pairs) for pairs in best) < 20, "a and b need two separate donors, one for each branch of the tree"
    print("All tests in `test_treeified_sum` passed!")


# ---- 3: components ----


@t.no_grad()
def test_layer0_outputs(layer0_outputs: Callable):
    model, tokens = _small_model(), _sequences(4, 1)
    out = layer0_outputs(model, tokens)
    assert set(out) == {"embed"} | {f"0.{h}" for h in range(model.cfg.n_heads)}, f"Unexpected keys {sorted(out)}"
    for name, expected in _messages(model, tokens).items():
        assert out[name].shape == expected.shape, f"'{name}' should have shape {tuple(expected.shape)}, got {tuple(out[name].shape)}"
        t.testing.assert_close(out[name], expected, atol=1e-3, rtol=1e-4, msg=f"'{name}' isn't that sender's output (after W_O)")
    stacked = layer0_outputs(model, t.stack([tokens[:2], tokens[2:4]]))
    assert stacked["0.7"].shape == (2, 2, tokens.shape[1], model.cfg.d_model), "Extra leading batch dimensions should be preserved"
    t.testing.assert_close(stacked["0.7"][1], out["0.7"][2:4], atol=1e-4, rtol=1e-4)
    print("All tests in `test_layer0_outputs` passed!")


@t.no_grad()
def test_head1_forward(head1_attention: Callable, head1_forward: Callable):
    model, tokens = _small_model(), _sequences(4, 1)
    _, cache = model.run_with_cache(tokens, names_filter="blocks.1.hook_resid_pre")
    q_in = cache["blocks.1.hook_resid_pre"]
    k_in, v_in = q_in.roll(1, 0), q_in.roll(2, 0)  # three different inputs, so that using the wrong one shows
    outputs, patterns = _layer1(model, q_in, k_in, v_in)
    for head in [4, 10, 2]:
        t.testing.assert_close(head1_attention(model, head, q_in, k_in), patterns[:, head], atol=1e-4, rtol=1e-4,
                               msg=f"Head 1.{head}'s attention pattern doesn't match the model's (queries from q_in, keys from k_in)")
        t.testing.assert_close(head1_forward(model, head, q_in, k_in, v_in), outputs[:, :, head], atol=1e-3, rtol=1e-4,
                               msg=f"Head 1.{head}'s output doesn't match the model's (values from v_in, after W_O, without b_O)")
    print("All tests in `test_head1_forward` passed!")


@t.no_grad()
def test_sender_restricted_input(sender_restricted_input: Callable):
    model, tokens = _small_model(), _sequences(4, 5)
    real = _messages(model, tokens)
    full = sender_restricted_input(model, tokens, None, t.Generator().manual_seed(12345))
    t.testing.assert_close(full, model.b_O[0] + sum(real.values()), atol=1e-3, rtol=1e-4,
                           msg="With senders=None (all senders read the real input), you should get the real input to layer 1")
    for senders in (["embed", "0.7"], ["0.4"], []):
        ours = sender_restricted_input(model, tokens, senders, t.Generator().manual_seed(1))
        resample = utils.repeated_random_tokens(BOS, tokens.shape[:-1], HALF_LEN, t.Generator().manual_seed(1), tokens.device)
        other = _messages(model, resample)
        expected = model.b_O[0] + sum(real[name] if name in senders else other[name] for name in real)
        t.testing.assert_close(ours, expected, atol=1e-3, rtol=1e-4,
                               msg=f"senders={senders}: every other sender should read one resample drawn with utils.repeated_random_tokens(...)")
    print("All tests in `test_sender_restricted_input` passed!")


@t.no_grad()
def test_scrubbed_logits(scrubbed_logits: Callable, claim_cls):
    model, tokens = _small_model(), _sequences(3, 1)
    n_heads, seq = model.cfg.n_heads, tokens.shape[1]
    half = t.randint(1000, 10000, (seq // 2,), generator=t.Generator().manual_seed(77))
    donor = t.cat([tokens[0, :1].cpu(), half, half]).to(tokens.device)
    real = _messages(model, tokens)
    other = {name: message.expand(len(tokens), -1, -1) for name, message in _messages(model, donor[None]).items()}
    _, cache = model.run_with_cache(donor[None], names_filter="blocks.1.attn.hook_z")
    other1 = t.einsum("bphe,hed->bphd", cache["blocks.1.attn.hook_z"], model.W_O[1]).expand(len(tokens), -1, -1, -1)
    everything = ["embed"] + [f"{layer}.{h}" for layer in range(2) for h in range(n_heads)]
    cases = {
        "a hypothesis that keeps everything": {"logits": everything},
        "the empty hypothesis": {},
        "logits read embed, 0.3 and 1.4": {"logits": ["embed", "0.3", "1.4"]},
        "different claims for the q, k and v of 1.4 and 1.10": {
            "logits": ["embed", "1.4", "1.10"],
            (4, "q"): claim_cls(["embed"]), (4, "k"): claim_cls(["0.7"]), (4, "v"): claim_cls(["embed", "0.2"]),
            (10, "k"): claim_cls(["0.4", "0.7"]), (10, "v"): claim_cls([]),
        },
    }
    for name, hypothesis in cases.items():
        kept = hypothesis.get("logits", [])
        resid = model.b_O[0] + model.b_O[1] + sum(real[s] if s in kept else other[s] for s in real)
        for head in range(n_heads):
            if f"1.{head}" not in kept:
                resid = resid + other1[:, :, head]
                continue
            inputs = []
            for side in "qkv":
                senders = hypothesis.get((head, side), claim_cls()).senders
                inputs.append(model.b_O[0] + sum(real[s] if senders is None or s in senders else other[s] for s in real))
            resid = resid + _layer1(model, *inputs)[0][:, :, head]
        with _fixed_donor(donor) as calls:
            ours = scrubbed_logits(model, tokens, hypothesis, t.Generator().manual_seed(0))
        expected = resid @ model.W_U + model.b_U
        assert ours.shape == expected.shape, f"Expected logits of shape {tuple(expected.shape)}, got {tuple(ours.shape)}"
        t.testing.assert_close(ours, expected, atol=1e-3, rtol=1e-3, msg=f"Wrong logits for {name}")
        if not hypothesis:
            assert len(calls) == 2, f"Draw one resample for layer 0 and a separate one for layer 1: expected 2 draws, got {len(calls)}"

    # 4️⃣ redefines `claimed_input` to handle positions, so every input has to come from it, with the whole claim
    claims = {(4, "q"): claim_cls(["0.4"], offsets=[0]), (4, "k"): claim_cls(offsets=[1]), (4, "v"): claim_cls()}
    namespace, seen = inspect.unwrap(scrubbed_logits).__globals__, []
    original = namespace.get("claimed_input")

    def spy(*args, **kwargs):
        seen.extend((c.senders, c.offsets) for c in [*args, *kwargs.values()] if isinstance(c, claim_cls))
        no_offsets = lambda value: claim_cls(value.senders) if isinstance(value, claim_cls) else value  # the version of 3️⃣ refuses offsets
        return original(*map(no_offsets, args), **{name: no_offsets(value) for name, value in kwargs.items()})

    namespace["claimed_input"] = spy
    try:
        scrubbed_logits(model, tokens, {"logits": ["embed", "1.4"], **claims}, t.Generator().manual_seed(0))
    finally:
        namespace["claimed_input"] = original
    for (_, side), claim in claims.items():
        assert (claim.senders, claim.offsets) in seen, f"The {side} input of 1.4 should come from `claimed_input`, called with the hypothesis' own claim {claim}"
    print("All tests in `test_scrubbed_logits` passed!")


def test_single_claim_results(single_claim_results: dict, reference: float):
    expected = {"q reads only the embedding", "k reads only head 0.7", "v reads only the embedding"}
    assert set(single_claim_results) == expected, f"Expected keys {sorted(expected)}, got {sorted(single_claim_results)}"
    for name, (mean, std) in single_claim_results.items():
        assert 0 < mean < reference + 0.05, f"'{name}': this also restricts an input, so it shouldn't beat {reference:.2f}, got {mean:.3f}"
        assert 0 <= std < 0.05, "The second entry is a standard deviation over resamples"
    q, k, v = (single_claim_results[name][0] for name in ["q reads only the embedding", "k reads only head 0.7", "v reads only the embedding"])
    assert q + 0.03 < k < v - 0.2, f"Check that each entry restricts the input it names: got q {q:.2f}, k {k:.2f}, v {v:.2f}"
    print("All tests in `test_single_claim_results` passed!")


# ---- 4: what the heads read ----


def test_per_position_resample(per_position_resample: Callable):
    tokens, bos, half_len = _sequences(8, 1), BOS, HALF_LEN
    offsets, seq = [0, 2], tokens.shape[1]
    before = tokens.clone()
    xs = per_position_resample(tokens, offsets, bos, half_len, t.Generator().manual_seed(0))
    assert xs.shape == (seq, *tokens.shape), f"Expected shape (seq, batch, seq) = {(seq, *tokens.shape)}, got {tuple(xs.shape)}"
    assert t.equal(tokens, before), "Don't change tokens in place"
    assert (xs[:, :, 0] == bos).all(), "Position 0 is always BOS"
    pinned = t.zeros(seq, seq, dtype=t.bool)
    for j in range(seq):
        for d in offsets:
            if j - d >= 0:
                assert t.equal(xs[j, :, j - d], tokens[:, j - d]), f"Copy {j} should agree with tokens at position {j - d}"
                pinned[j, j - d] = True
    repeated = (xs[:, :, 1 : half_len + 1] == xs[:, :, half_len + 1 :]).all(-1)
    assert repeated.all(), (f"Only {repeated.sum().item()} of the {repeated.numel()} donors are repeated sequences. A donor has to come from the task distribution, "
                            "and pinning one occurrence of a token leaves its other occurrence behind")
    twin = pinned.clone()
    twin[:, 1 : half_len + 1] |= pinned[:, half_len + 1 :]
    twin[:, half_len + 1 :] |= pinned[:, 1 : half_len + 1]
    fresh = ~twin
    fresh[:, 0] = False  # BOS
    agree = (xs == tokens[None]).float().mean(1).cpu()  # (copy, position): how often the copy agrees with tokens
    assert agree[fresh].max() <= 0.5 and agree[fresh].mean() < 0.02, "Tokens the claim doesn't mention should come from fresh samples"
    assert (xs[5, :, 10:20] == xs[25, :, 10:20]).float().mean() < 0.05, "Each copy needs its own fresh sample"
    print("All tests in `test_per_position_resample` passed!")


@t.no_grad()
def test_claimed_input(claimed_input: Callable, claim_cls):
    model, tokens = _small_model(), _sequences(3, 1)
    batch, seq = tokens.shape
    n = seq // 2
    half = t.randint(1000, 10000, (n,), generator=t.Generator().manual_seed(77))
    donor = t.cat([tokens[0, :1].cpu(), half, half]).to(tokens.device)
    other = _messages(model, donor[None])
    positions = [0, 1, 2, 7, n, n + 1, n + 2, seq - 1]  # enough to see both halves and both edges
    for senders, offsets in [(["embed"], None), (None, [0]), (["embed", "0.4", "0.7"], [1, 2]), (None, list(range(seq)))]:
        expected = []
        for j in positions:  # one position at a time: the donor that agrees with tokens at the claimed positions, and stays repeated
            copy = tokens.clone() if offsets is None else donor.expand(batch, seq).clone()
            for d in offsets or []:
                if j - d >= 1:
                    first = (j - d - 1) % n + 1
                    copy[:, first] = copy[:, first + n] = tokens[:, j - d]
            real = _messages(model, copy)
            expected.append(model.b_O[0] + sum(real[s][:, j] if senders is None or s in senders else other[s][:, j] for s in real))
        with _fixed_donor(donor):
            ours = claimed_input(model, tokens, claim_cls(senders=senders, offsets=offsets), t.Generator().manual_seed(0))
        assert ours.shape == (batch, seq, model.cfg.d_model), f"Expected shape {(batch, seq, model.cfg.d_model)}, got {tuple(ours.shape)}"
        t.testing.assert_close(ours[:, positions], t.stack(expected, dim=1), atol=1e-3, rtol=1e-4,
                               msg=f"Wrong input for Claim(senders={senders}, offsets={offsets if offsets is None or len(offsets) < 5 else 'every position'})")
    print("All tests in `test_claimed_input` passed!")


REFINED, REFINED_PLUS = "refined", "refined+"


def test_refined_results(refined_results: dict, reference: float, refined: dict, refined_plus: dict):
    for name, hypothesis in [("refined", refined), ("refined_plus", refined_plus)]:
        for key in [(head, side) for head in (4, 10) for side in "qkv"]:
            assert key in hypothesis and hypothesis[key].offsets is not None, f"`{name}` should make a claim about positions for the {key[1]} input of head 1.{key[0]}"
            assert len(hypothesis[key].offsets) <= 8, f"`{name}` allows the {key[1]} input of head 1.{key[0]} almost any token, so it claims very little"
    needed = {"k=[0,1]", "k=[1,2]", "k=[1,2,3]", "q=[0,1]", "q=[0,1,2]", REFINED, REFINED_PLUS, "control: k=[5]", "control: v=[1]"}
    assert needed <= set(refined_results), f"refined_results is missing {sorted(needed - set(refined_results))} (the ladder below plots them)"
    value = {name: refined_results[name][0] for name in needed}
    for name in ["control: k=[5]", "control: v=[1]"]:
        assert value[name] < 0.3, f"'{name}' is wrong on purpose and should score low, got {value[name]:.3f}"
    for name in [REFINED, REFINED_PLUS]:
        assert 0.75 < value[name] < reference + 0.05, f"'{name}' should recover most of {reference:.2f}, got {value[name]:.3f}"
    assert value[REFINED_PLUS] > value[REFINED] - 0.02, "'refined+' should allow everything that 'refined' allows, so it shouldn't score lower"
    assert value["k=[1,2]"] > value["k=[0,1]"] + 0.1, "Keys that also carry the token 2 back should beat keys that also carry their own token: check the offsets"
    assert value["k=[1,2,3]"] > value["k=[1,2]"] > 0.6, "Each extra token of context in the keys should raise the score"
    assert value["q=[0,1,2]"] > value["q=[0,1]"] > 0.6, "Each extra token of context in the queries should raise the score"
    print("All tests in `test_refined_results` passed!")


# ---- 5: which head breaks the tie ----


@t.no_grad()
def _patched_reference(model: TransformerBridge, tokens: t.Tensor, q_donors: dict, k_donors: dict) -> tuple[t.Tensor, t.Tensor]:
    real = _messages(model, tokens)

    def read(donors):
        total = model.b_O[0] + sum(real.values())
        for sender, donor in donors.items():
            total = total + _messages(model, donor)[sender] - real[sender]
        return total

    outputs, patterns = _layer1(model, read(q_donors), read(k_donors), read({}))
    resid = read({}) + model.b_O[1] + outputs.sum(2)
    return resid[:, -1] @ model.W_U + model.b_U, patterns[:, [4, 10], -1].mean(1)


@t.no_grad()
def test_patched_run(patched_run: Callable):
    model, tokens = _small_model(), _sequences(4, 1)
    donor, second = tokens.roll(1, 0), tokens.roll(2, 0)
    logits, attention = patched_run(model, tokens)
    assert tuple(logits.shape) == (len(tokens), model.cfg.d_vocab), f"Expected logits at the last position only, got shape {tuple(logits.shape)}"
    assert tuple(attention.shape) == tuple(tokens.shape), f"Expected one attention value per position, got shape {tuple(attention.shape)}"
    t.testing.assert_close(logits, model(tokens)[:, -1], atol=1e-3, rtol=1e-3, msg="Without donors you should get the model's own logits")
    cases = {
        "0.4 into the keys from a donor": ({}, {"0.4": donor}),
        "0.7 into the queries from a donor": ({"0.7": donor}, {}),
        "embed and 0.4 into the queries, 0.7 into the keys, from two donors": ({"embed": donor, "0.4": donor}, {"0.7": second}),
        "0.4 into the queries from one donor and into the keys from another": ({"0.4": donor}, {"0.4": second}),
        "0.4 and 0.7 into the keys, each from its own donor": ({}, {"0.4": donor, "0.7": second}),
    }
    for name, (q_donors, k_donors) in cases.items():
        expected_logits, expected_attention = _patched_reference(model, tokens, q_donors, k_donors)
        logits, attention = patched_run(model, tokens, q_donors=q_donors, k_donors=k_donors)
        t.testing.assert_close(attention, expected_attention, atol=1e-3, rtol=1e-3, msg=f"Wrong attention of 1.4 and 1.10 with {name}")
        t.testing.assert_close(logits, expected_logits, atol=1e-3, rtol=1e-3, msg=f"Wrong logits with {name}")
    print("All tests in `test_patched_run` passed!")


@t.no_grad()
def test_tie_experiment(tie_experiment: Callable):
    model = _small_model()
    near = [("k", "none", ["0.4"]), ("k", "swap", ["0.4"]), ("k", "filler", ["0.4", "0.7"]), ("k", "unrelated", ["0.7"]),
            ("q", "swap", ["0.7", "0.4"]), ("q", "filler", ["0.4"]), ("q", "unrelated", ["embed"])]
    far = [("k", "swap", ["0.4"]), ("k", "filler", ["0.4"]), ("q", "swap", ["0.4"]), ("q", "filler", ["0.4"])]
    for distance, seed, cases in [(1, 11, near), (2, 12, far)]:
        parts = utils.random_tie_parts(3, BOS, t.Generator().manual_seed(seed), DEVICE, distance=distance)
        rows = t.arange(len(parts), device=parts.a.device)
        for side, donor, senders in cases:
            totals = {"preference": [], "right": [], "wrong": []}
            for b_first in (True, False):
                b, c = utils.follower_positions(parts, b_first)
                for ends_with_x in (True, False):
                    tokens = utils.tie_prompt(parts, b_first, ends_with_x)
                    if donor == "unrelated":
                        source = tokens[[2, 0, 1]]
                    else:  # exchange two tokens (keys) or replace one (queries); fillers sit one place further back
                        source, back = tokens.clone(), distance + (donor == "filler")
                        if donor != "none" and side == "k":
                            source[:, [b - 1 - back, c - 1 - back]] = tokens[:, [c - 1 - back, b - 1 - back]]
                        elif donor != "none":
                            source[:, -1 - back] = parts.spare if donor == "filler" else (parts.y if ends_with_x else parts.x)
                    donors = {sender: source for sender in senders}
                    logits, attention = _patched_reference(model, tokens, donors if side == "q" else {}, donors if side == "k" else {})
                    preference = logits[rows, parts.b] - logits[rows, parts.c]
                    totals["preference"].append(preference if ends_with_x else -preference)
                    totals["right"].append(attention[:, b if ends_with_x else c])
                    totals["wrong"].append(attention[:, c if ends_with_x else b])
            result = tie_experiment(model, parts, senders, side, donor)
            assert set(result) == set(totals), f"Expected the keys {sorted(totals)}, got {sorted(result)}"
            for name, values in totals.items():
                assert tuple(result[name].shape) == (len(parts),), f"'{name}' should hold one number per set of tokens, got {tuple(result[name].shape)}"
                t.testing.assert_close(result[name], t.stack(values).mean(0), atol=1e-3, rtol=1e-3,
                                       msg=f"Wrong '{name}' for senders={senders}, side='{side}', donor='{donor}', distance {distance}")
    print("All tests in `test_tie_experiment` passed!")


def test_find_and_choose(find: dict, choose: dict, runs: dict):
    assert set(find) == set(runs) and set(choose) == set(runs), "find and choose need one entry for every name in `runs`"
    for name, run in runs.items():
        for label, ours, expected in [("find", find[name], run["right"] + run["wrong"]), ("choose", choose[name], run["right"] - run["wrong"])]:
            assert isinstance(ours, t.Tensor) and ours.shape == expected.shape, f"{label}['{name}'] should keep one number per set of tokens, shape {tuple(expected.shape)}"
            t.testing.assert_close(ours, expected, atol=1e-5, rtol=0, msg=f"Wrong {label}['{name}']: find is the attention on both followers, choose is right minus wrong")
    print("All tests in `test_find_and_choose` passed!")


# ---- 6: past the average ----


def test_per_position_loss(per_position_loss: Callable, half_len: int = 20):
    g = t.Generator().manual_seed(0)
    seq, vocab = 2 * half_len + 1, 50
    tokens, logits = t.randint(0, vocab, (7, seq), generator=g), 3 * t.randn(7, seq, vocab, generator=g)
    out = per_position_loss(logits, tokens)
    assert tuple(out.shape) == (half_len - 1,), f"Expected one loss per induction position, shape ({half_len - 1},), got {tuple(out.shape)}"
    for i, position in enumerate(range(half_len + 1, 2 * half_len)):
        expected = t.nn.functional.cross_entropy(logits[:, position], tokens[:, position + 1])
        assert abs(out[i] - expected) < 1e-4, f"Entry {i} should be the loss for predicting token {position + 1} at position {position}, averaged over prompts"
    print("All tests in `test_per_position_loss` passed!")
