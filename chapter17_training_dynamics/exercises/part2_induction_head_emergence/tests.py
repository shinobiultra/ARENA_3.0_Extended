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

def test_composition_score(fn):
    assert np.isclose(fn(np.eye(2),np.eye(2)),1/np.sqrt(2))
    assert fn(np.zeros((2,2)),np.eye(2))==0
    assert fn(np.diag([1.,0]),np.diag([0.,1]))==0
    # Only the forward product has a nonzero entry.
    a = np.array([[0., 2.], [0., 0.]])
    b = np.diag([0., 3.])
    assert np.isclose(fn(a, b), 1.), "Compose the maps in the given order"
    print("All tests in test_composition_score passed!")

def test_first_crossing(fn):
    assert fn([10,20,30],[.1,.9,.8],.85)==20
    assert fn([10,20],[.1,.2],.9) is None
    assert fn([40, 10, 30], [.8, .9, .7], .8) == 40, "Use supplied order and include equality"
    print("All tests in test_first_crossing passed!")
