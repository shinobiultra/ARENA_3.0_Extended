"""Tests for 17.2. Expected values are worked out by hand or by a second, independent route."""

import math

import numpy as np

def test_prefix_keys(fn):
    keys = fn(np.array([2, 0, 1]), 3)
    np.testing.assert_array_equal(keys, [[0, 0, 0], [0, 0, 1], [1, 0, 0]], err_msg="Row i holds token i-1, row 0 is empty")
    np.testing.assert_array_equal(fn(np.array([2, 0, 1]), 3, 0), np.zeros((3, 3)), err_msg="Strength 0 leaves no notes")
    keys = fn(np.array([1, 0, 1]), 4, .5)
    np.testing.assert_allclose(keys, [[0, 0, 0, 0], [0, .5, 0, 0], [.5, 0, 0, 0]], err_msg="Use `strength` and `vocab`")
    print("All tests in test_prefix_keys passed!")

def test_induction_pattern(fn):
    tok = np.array([0, 1, 2, 0, 1, 2])
    a = fn(tok, 3)
    assert a[3,1]>.99, "Second A should attend to first B"
    assert a[4,2]>.99, "Second B should attend to first C"
    np.testing.assert_allclose(fn(tok, 3, 0)[4, :5], np.full(5, .2), err_msg="Without notes, look everywhere equally")

    # Same reader, length and vocabulary. Moving the earlier 0 moves its successor.
    tokens = np.array([0, 1, 2, 3, 0, 1, 0])
    moved = np.array([1, 0, 2, 3, 0, 1, 0])
    strong = fn(tokens, 4)
    assert strong[4, 1] > .99, "After the distractor, follow the earlier 0 to position 1"
    assert fn(moved, 4)[4, 2] > .99, "The earlier 0 moved, so its successor is now at position 2"

    np.testing.assert_allclose(strong[6, [1, 5]], [.5, .5], atol=1e-4)

    # The last 0 has two visible successors of earlier zeros. Each gets triple weight.
    attn = fn(tokens, 4, .5, 2 * np.log(3))
    np.testing.assert_allclose(attn[4], np.array([1, 3, 1, 1, 1, 0, 0]) / 7, rtol=1e-6, err_msg="Use `strength` and `beta`")
    np.testing.assert_allclose(attn[6], np.array([1, 3, 1, 1, 1, 3, 1]) / 11, rtol=1e-6)
    print("All tests in test_induction_pattern passed!")

def test_prefix_score(fn):
    a = np.zeros((6, 6))
    a[3, 1], a[4, 2] = .2, .8
    message = "With period 3, average the attention from 3 to 1 and from 4 to 2, and nothing else"
    assert np.isclose(fn(a, 3), .5), message
    # Only three destinations count, even when a third block follows.
    pattern = np.eye(12)
    rows = np.array([4, 5, 6])
    pattern[rows, rows] = [.9, .7, .5]
    pattern[rows, [1, 2, 3]] = [.1, .3, .5]
    assert np.isclose(fn(pattern, 4), .3), "Exclude the boundary and the third block"
    pattern[rows, [1, 2, 3]] = [.1, .1, .7]
    assert np.isclose(fn(pattern, 4), .3), "Take the mean over the stripe, not the median"
    pattern[[7, 8, 9, 10, 11], [4, 5, 6, 7, 8]] = 1
    message = "Only the scored rows count, and the stripe goes on after them"
    assert np.isclose(fn(pattern, 4), .3), message
    print("All tests in test_prefix_score passed!")

def test_copy_logits(fn):
    a = np.array([[1, 0], [.25, .75]])
    np.testing.assert_allclose(fn(a, np.array([1, 0]), 2, 4), [[0, 4], [3, 1]], err_msg="Use `scale`")
    attn = np.array([[1., 0, 0], [0, 1., 0], [.25, .25, .5]])
    logits = fn(attn, np.array([1, 0, 1]), 3)
    np.testing.assert_allclose(logits, [[0, 8, 0], [8, 0, 0], [2, 6, 0]])
    logits = fn(attn, np.array([1, 0, 4]), 5)
    assert np.shape(logits) == (3, 5), "One row per position and one column per token of the vocabulary"
    np.testing.assert_allclose(logits, [[0, 8, 0, 0, 0], [8, 0, 0, 0, 0], [2, 2, 0, 0, 4]])
    print("All tests in test_copy_logits passed!")

def test_icl_gain(fn):
    message = "With period 3, take the mean of losses 0 and 1 minus the mean of losses 3 and 4"
    assert np.isclose(fn(np.array([3, 5, 999, 1, 2, 999]), 3), 2.5), message
    losses = np.array([8., 6, 4, 99, 1, 2, 3, 99, 11, 12, 13])
    assert np.isclose(fn(losses, 4), 4.), "Leave out the last position of each block and the whole third block"
    losses = np.array([9., 2, 1, 99, 5, 1, 0, 99, 11, 12, 13])
    assert np.isclose(fn(losses, 4), 2.), "Take means, not medians"
    print("All tests in test_icl_gain passed!")


def _loss_by_hand(period, strength, shift, beta=12.0, scale=8.0):
    """Mean loss in block 2 and prefix score, position by position, without any matrix."""
    tokens = [i % period for i in range(3 * period)]
    losses, stripe = [], []
    for i in range(period, 2 * period - 1):
        weights = [math.exp(beta * strength) if j > 0 and tokens[j - 1] == tokens[i] else 1.0 for j in range(i + 1)]
        votes = [0.0] * period
        for j, weight in enumerate(weights):
            votes[(tokens[j] + shift) % period] += scale * weight / sum(weights)
        losses.append(math.log(sum(math.exp(v) for v in votes)) - votes[tokens[i + 1]])
        stripe.append(weights[i - period + 1] / sum(weights))
    return sum(losses) / len(losses), sum(stripe) / len(stripe)


def test_sweep(fn):
    strengths = np.array([0.6, 0.0, 0.15])
    for period in (4, 6):
        result = fn(strengths, period)
        assert set(result) == {"prefix", "right", "wrong", "no notes"}, f"Unexpected names: {sorted(result)}"
        for name, values in result.items():
            assert np.shape(values) == (3,), f"`{name}` needs one number per strength, not shape {np.shape(values)}"
        expected = {
            "prefix": [_loss_by_hand(period, s, 0)[1] for s in strengths],
            "right": [_loss_by_hand(period, s, 0)[0] for s in strengths],
            "wrong": [_loss_by_hand(period, s, 1)[0] for s in strengths],
            "no notes": [_loss_by_hand(period, 0.0, 0)[0]] * 3,
        }
        for name in expected:
            np.testing.assert_allclose(result[name], expected[name], rtol=1e-5, err_msg=f"`{name}`, period {period}")
    print("All tests in `test_sweep` passed!")


def test_remove_head(fn):
    import torch as t

    z = t.randn(6, 5, 4, 3, generator=t.Generator().manual_seed(0))  # batch, position, head, d_head
    out = fn(z.clone(), None, head=2)
    assert out is not None and out.shape == z.shape, "Return the whole tensor, with the same shape"
    assert t.allclose(out[:, :-1], z[:, :-1]), "Only the last position may change"
    others = [0, 1, 3]
    assert t.allclose(out[:, -1, others], z[:, -1, others]), "The other heads must stay as they are"
    mean = sum(z[i, -1, 2] for i in range(6)) / 6
    assert not t.allclose(out[:, -1, 2], t.zeros(6, 3)), "Put in the mean over the prompts, not zero"
    for row in out[:, -1, 2]:
        assert t.allclose(row, mean, atol=1e-6), "Every prompt gets the head's mean output over all prompts"
    print("All tests in `test_remove_head` passed!")


def test_remove_head_everywhere(fn):
    import torch as t

    z = t.randn(6, 5, 4, 3, generator=t.Generator().manual_seed(3))
    out = fn(z.clone(), None, head=1)
    assert out is not None and out.shape == z.shape, "Return the whole tensor, with the same shape"
    others = [0, 2, 3]
    assert t.allclose(out[:, :, others], z[:, :, others]), "The other heads must stay as they are"
    for position in range(5):
        mean = sum(z[i, position, 1] for i in range(6)) / 6
        for prompt in range(6):
            message = "Every position gets its own mean over the prompts"
            assert t.allclose(out[prompt, position, 1], mean, atol=1e-6), message
    out = fn(z.clone(), None, head=3)
    assert t.allclose(out[:, :, 1], z[:, :, 1]), "Use the argument `head`"
    assert t.allclose(out[2, :, 3], z[:, :, 3].mean(0), atol=1e-6), "Use the argument `head`"
    print("All tests in `test_remove_head_everywhere` passed!")


def _tiny_model():
    import torch as t
    from transformer_lens import TransformerBridge, TransformerBridgeConfig

    cfg = TransformerBridgeConfig(
        n_layers=2, n_heads=3, d_model=18, d_head=6, d_mlp=24, d_vocab=13, n_ctx=8, act_fn="gelu", seed=4, device="cpu"
    )
    model = TransformerBridge.boot_native(cfg, device="cpu")
    # Keep the original draw order (including Q, O, K, V) and axis order for this seeded test.
    # Native projections are stored transposed and their default output weights are rescaled.
    rng = t.Generator().manual_seed(cfg.seed)

    def fill(weight):
        draw = t.empty(weight.shape, dtype=weight.dtype, device="cpu")
        weight.copy_(draw.normal_(std=cfg.initializer_range, generator=rng))

    with t.no_grad():
        fill(model.W_E)
        fill(model.W_pos)
        for block in model.blocks:
            attn = block.attn
            for weight in (attn.W_Q, attn.W_O, attn.W_K, attn.W_V):
                fill(weight)
                weight.mul_(9.0)
            attn.b_O.add_(0.5)
            attn.b_V.add_(0.5)
            fill(block.mlp.W_in)
            fill(block.mlp.W_out)
        fill(model.W_U)
    return model.eval()


def test_correct_without_each_head(fn):
    """The oracle never touches z: it adds (mean - own) of a head's written vector to the layer's attention output."""
    import torch as t

    model = _tiny_model()
    tokens = t.randint(0, 13, (80, 7), generator=t.Generator().manual_seed(1))
    with t.no_grad():
        logits, cache = model.run_with_cache(tokens)
        answers = logits[:, -1].argmax(-1)
        answers[:20] = (answers[:20] + 1) % 13  # the intact model gets 60 of 80 right

        def oracle(first):
            """Counts when every position from `first` on gets the mean."""
            counts = np.zeros((2, 3), dtype=int)
            for layer in range(2):
                for head in range(3):
                    own = cache[f"blocks.{layer}.attn.hook_z"][:, first:, head] @ model.W_O[layer, head]

                    def shift(out, hook, change=own.mean(0) - own):
                        out = out.clone()
                        out[:, first:] += change
                        return out

                    got = model.run_with_hooks(tokens, fwd_hooks=[(f"blocks.{layer}.hook_attn_out", shift)])
                    counts[layer, head] = int((got[:, -1].argmax(-1) == answers).sum())
            return counts

        expected, everywhere = oracle(first=6), oracle(first=0)
        assert np.any(expected != everywhere), "This model must distinguish last-position and all-position removal"
    result = fn(model, tokens, answers)
    result = np.asarray(result.cpu() if hasattr(result, "cpu") else result)
    assert result.shape == (2, 3), f"Return one count per head, shape (layers, heads), not {result.shape}"
    assert not np.allclose(result, 60), "Nothing changed: does your hook reach the head's output?"
    if result.max() <= 1:
        raise AssertionError("Return the number of correct answers, not a fraction")
    np.testing.assert_allclose(result, expected, err_msg="Remove one head at a time, at the last position")
    untouched = fn(model, tokens, answers, remove=lambda z, hook, head: z)
    assert np.allclose(untouched, 60), "Use the argument `remove` for the removal, not `remove_head` itself"

    def at_every_position(z, hook, head):
        z = z.clone()
        z[:, :, head] = z[:, :, head].mean(0)
        return z

    result = fn(model, tokens, answers, remove=at_every_position)
    np.testing.assert_allclose(result, everywhere, err_msg="Give `remove` the whole `z`, with all positions")
    print("All tests in `test_correct_without_each_head` passed!")


def test_change_last_word(fn):
    import torch as t

    prompts = t.tensor([[0, 5, 6, 7, 8, 5, 6], [0, 9, 3, 4, 2, 9, 3]])
    before = prompts.clone()
    places = t.tensor([3, 1])
    new, answers = fn(prompts, places)
    assert t.equal(prompts, before), "Work on a copy, the old prompts are needed again"
    assert t.equal(places, t.tensor([3, 1])), "Don't change `places`, it is needed again"
    assert t.equal(new, t.tensor([[0, 5, 6, 7, 8, 5, 7], [0, 9, 3, 4, 2, 9, 9]])), f"Wrong prompts: {new.tolist()}"
    assert t.equal(answers, t.tensor([8, 3])), f"The answer is the word after the one you took, not {answers.tolist()}"
    print("All tests in `test_change_last_word` passed!")


def test_looks_at(fn):
    import torch as t

    model = _tiny_model()
    places = t.tensor([0, 1, 2, 3, 4, 5, 6, 2, 1])
    for seed, message in ((2, "Mean attention from the last position to `places`"), (5, "Run the model on these prompts")):
        tokens = t.randint(0, 13, (9, 7), generator=t.Generator().manual_seed(seed))
        with t.no_grad():
            _, cache = model.run_with_cache(tokens)
        expected = np.zeros((2, 3))
        for layer in range(2):
            q, k = cache[f"blocks.{layer}.attn.hook_q"], cache[f"blocks.{layer}.attn.hook_k"]
            for head in range(3):
                for i in range(9):
                    scores = (k[i, :, head] @ q[i, -1, head] / 6**0.5).tolist()  # from the last position to all others
                    weights = [math.exp(s - max(scores)) for s in scores]
                    expected[layer, head] += weights[places[i]] / sum(weights) / 9
        result = fn(model, tokens, places)
        result = np.asarray(result.detach().cpu() if hasattr(result, "detach") else result)
        assert result.shape == (2, 3), f"Return one number per head, shape (layers, heads), not {result.shape}"
        np.testing.assert_allclose(result, expected, atol=1e-4, err_msg=message)
    print("All tests in `test_looks_at` passed!")


def test_leader_change(fn):
    a = np.array
    early, late = a([0.6, 0.2, 0.1, 0.0]), a([0.2, 0.1, 0.6, 0.0])

    def check(args, verdict, first, last, why, **kwargs):
        got = fn(*args, **kwargs)
        assert (got[0], int(got[1]), int(got[2])) == (verdict, first, last), f"{why}: got {got}"

    check((early, late, early, late), "changed", 0, 2, "Head 0 leads first and head 2 last, on both prompt sets")
    check((early, early, early, late), "same", 0, 0, "Pick both leaders on set A only")
    check((early, late, early, early), "unclear", 0, 2, "Set B doesn't confirm the new leader")
    check((early, late, late, late), "unclear", 0, 2, "Set B doesn't confirm the old leader")
    small = a([0.36, 0.0, 0.3, 0.0])
    check((early, late, small, late), "unclear", 0, 2, "A lead of 0.06 is smaller than 0.1")
    check((early, late, small, late), "changed", 0, 2, "Use the argument `lead`", lead=0.05)
    close = a([0.3, 0.1, 0.36, 0.0])
    check((early, late, early, close), "unclear", 0, 2, "The late lead has to reach `lead` too, and 0.06 doesn't")
    quarter = a([0.5, 0.0, 0.25, 0.0])
    check((early, late, quarter, quarter[[2, 1, 0, 3]]), "changed", 0, 2, "A lead of exactly `lead` is enough", lead=0.25)
    outsider = a([0.5, 0.9, 0.1, 0.0])
    check((early, late, outsider, late), "changed", 0, 2, "Compare the two leaders from set A, whatever head 1 does early on set B")
    third = a([0.1, 0.9, 0.5, 0.0])
    check((early, late, early, third), "changed", 0, 2, "Compare the two leaders from set A, whatever head 1 does on set B")
    print("All tests in `test_leader_change` passed!")
