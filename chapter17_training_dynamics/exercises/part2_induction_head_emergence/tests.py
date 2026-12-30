"""Independent analytic oracles for the CPU study edition."""
import numpy as np

def test_repeat_tokens(fn):
    np.testing.assert_array_equal(fn(3,2),[0,1,2,0,1,2])
    try: fn(1,2)
    except ValueError: pass
    else: raise AssertionError("Reject degenerate block")
    ids = np.asarray(fn(2))
    np.testing.assert_array_equal(ids, [0, 1, 0, 1, 0, 1])
    assert np.issubdtype(ids.dtype, np.integer), "Use integer token IDs for indexing"
    with np.testing.assert_raises(ValueError):
        fn(3, 1)
    print("All tests in test_repeat_tokens passed!")

def test_previous_attention(fn):
    a=fn(4)
    np.testing.assert_array_equal(a,[[0,0,0,0],[1,0,0,0],[0,1,0,0],[0,0,1,0]])
    assert np.shape(fn(1)) == (1, 1), "Keep both axes even for a single token"
    print("All tests in test_previous_attention passed!")

def test_prefix_keys(fn):
    np.testing.assert_array_equal(fn(np.array([2,0,1]),3),[[0,0,0],[0,0,1],[1,0,0]])
    np.testing.assert_array_equal(fn(np.array([2,0,1]),3,0),np.zeros((3,3)))
    keys = fn(np.array([1, 0, 1]), 4, .5)
    np.testing.assert_allclose(keys, [[0, 0, 0, 0], [0, .5, 0, 0], [.5, 0, 0, 0]])
    print("All tests in test_prefix_keys passed!")

def test_causal_softmax(fn):
    a=fn(np.full((3,3),1000.))
    np.testing.assert_allclose(a,[[1,0,0],[.5,.5,0],[1/3,1/3,1/3]])
    assert np.isfinite(a).all()
    # Future scores must be excluded before choosing the stabilizing maximum.
    scores = np.array([[0., 1000., 0.], [0., np.log(3), 1000.], [0., 0., 0.]])
    np.testing.assert_allclose(fn(scores)[:2], [[1, 0, 0], [.25, .75, 0]], rtol=1e-6)
    print("All tests in test_causal_softmax passed!")

def test_induction_pattern(fn):
    tok=np.array([0,1,2,0,1,2])
    a=fn(tok,3)
    assert a[3,1]>.99, "Second A should attend to first B"
    assert a[4,2]>.99, "Second B should attend to first C"
    np.testing.assert_allclose(fn(tok,3,0)[4,:5],np.full(5,.2))

    # Same reader, length and vocabulary. Moving the earlier 0 moves its successor.
    tokens = np.array([0, 1, 2, 3, 0, 1, 0])
    moved = np.array([1, 0, 2, 3, 0, 1, 0])
    strong = fn(tokens, 4)
    assert strong[4, 1] > .99, "After the distractor, follow the earlier 0 to position 1"
    assert fn(moved, 4)[4, 2] > .99, "The earlier 0 moved, so its successor is now at position 2"

    np.testing.assert_allclose(strong[6, [1, 5]], [.5, .5], atol=1e-4)

    # The last 0 has two visible successors of earlier zeros. Each gets triple weight.
    attn = fn(tokens, 4, .5, 2 * np.log(3))
    np.testing.assert_allclose(attn[4], np.array([1, 3, 1, 1, 1, 0, 0]) / 7, rtol=1e-6)
    np.testing.assert_allclose(attn[6], np.array([1, 3, 1, 1, 1, 3, 1]) / 11, rtol=1e-6)
    print("All tests in test_induction_pattern passed!")

def test_prefix_score(fn):
    a=np.zeros((6,6)); a[3,1]=.2;a[4,2]=.8
    assert np.isclose(fn(a,3),.5), "Use offset +1, not diagonal -period"
    # Only three destinations count, even when a third block follows.
    pattern = np.eye(12)
    rows = np.array([4, 5, 6])
    pattern[rows, rows] = [.9, .7, .5]
    pattern[rows, [1, 2, 3]] = [.1, .3, .5]
    assert np.isclose(fn(pattern, 4), .3), "Exclude the boundary and the third block"
    print("All tests in test_prefix_score passed!")

def test_copy_logits(fn):
    a=np.array([[1,0],[.25,.75]])
    np.testing.assert_allclose(fn(a,np.array([1,0]),2,4),[[0,4],[3,1]])
    attn = np.array([[1., 0, 0], [0, 1., 0], [.25, .25, .5]])
    logits = fn(attn, np.array([1, 0, 1]), 3)
    np.testing.assert_allclose(logits, [[0, 8, 0], [8, 0, 0], [2, 6, 0]])
    print("All tests in test_copy_logits passed!")

def test_next_token_loss(fn):
    x=np.array([[0.,np.log(3)],[np.log(4),0],[0,0]])
    np.testing.assert_allclose(fn(x,np.array([0,1,0])),[-np.log(.75),-np.log(.8)])
    # Keep a finite log probability even when the target probability underflows.
    extreme = np.array([[1000., -1000.], [-1000., -1000.], [0., 0.]])
    np.testing.assert_allclose(fn(extreme, np.array([0, 1, 0])), [2000., np.log(2)], rtol=1e-4)
    print("All tests in test_next_token_loss passed!")

def test_icl_gain(fn):
    assert np.isclose(fn(np.array([3,5,999,1,2,999]),3),2.5)
    losses = np.array([8., 6, 4, 99, 1, 2, 3, 99, 11, 12, 13])
    assert np.isclose(fn(losses, 4), 4.), "Compare only the matched offsets in blocks one and two"
    print("All tests in test_icl_gain passed!")

def test_ablate_previous(fn):
    x=np.ones((3,2)); y=fn(x)
    np.testing.assert_array_equal(y,np.zeros_like(x));np.testing.assert_array_equal(x,np.ones((3,2)))
    keys = np.array([[0., 0.], [1., 0.], [0., 1.]])
    np.testing.assert_array_equal(fn(keys), np.zeros_like(keys))
    print("All tests in test_ablate_previous passed!")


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


def _tiny_model():
    import torch as t
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    cfg = HookedTransformerConfig(
        n_layers=2, n_heads=3, d_model=18, d_head=6, d_mlp=24, d_vocab=13, n_ctx=8, act_fn="gelu", seed=4, device="cpu"
    )
    model = HookedTransformer(cfg)
    with t.no_grad():
        for name, p in model.named_parameters():
            if "attn.W_" in name:
                p.mul_(9.0)
            if "attn.b_O" in name or "attn.b_V" in name:
                p.add_(0.5)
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
        expected = np.zeros((2, 3), dtype=int)
        for layer in range(2):
            for head in range(3):
                own = cache[f"blocks.{layer}.attn.hook_z"][:, -1, head] @ model.W_O[layer, head]

                def shift(out, hook, change=own.mean(0) - own):
                    out = out.clone()
                    out[:, -1] += change
                    return out

                got = model.run_with_hooks(tokens, fwd_hooks=[(f"blocks.{layer}.hook_attn_out", shift)])
                expected[layer, head] = int((got[:, -1].argmax(-1) == answers).sum())
    result = fn(model, tokens, answers)
    result = np.asarray(result.cpu() if hasattr(result, "cpu") else result)
    assert result.shape == (2, 3), f"Return one count per head, shape (layers, heads), not {result.shape}"
    assert not np.allclose(result, 60), "Nothing changed: does your hook reach the head's output?"
    if result.max() <= 1:
        raise AssertionError("Return the number of correct answers, not a fraction")
    np.testing.assert_allclose(result, expected, err_msg="Remove one head at a time, at the last position")
    print("All tests in `test_correct_without_each_head` passed!")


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
    third = a([0.1, 0.9, 0.5, 0.0])
    check((early, late, early, third), "changed", 0, 2, "Compare the two leaders from set A, whatever head 1 does on set B")
    print("All tests in `test_leader_change` passed!")
