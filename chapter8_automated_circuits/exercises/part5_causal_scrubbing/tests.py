from typing import Callable

import torch as t
from transformer_lens import HookedTransformer

import part5_causal_scrubbing.utils as utils


def test_resample_matching(resample_matching: Callable):
    g = t.Generator().manual_seed(0)
    pool = t.randint(0, 10, (5000, 3), generator=g)
    x = t.randint(0, 10, (300, 3), generator=g)
    parity = lambda rows: (rows[:, 0] + rows[:, 1]) % 2
    out = resample_matching(x, parity, pool, g)
    assert out.shape == x.shape, f"Expected shape {tuple(x.shape)}, got {tuple(out.shape)}"
    assert (parity(out) == parity(x)).all(), "Every resampled row must have the same feature value as the row it replaces"
    pool_rows = {tuple(r) for r in pool.tolist()}
    assert all(tuple(r) in pool_rows for r in out.tolist()), "Resampled rows must come from the pool"
    assert (out != x).any(dim=1).float().mean() > 0.8, "Rows should be resampled, not copied from x"
    # with a feature that's constant, every pool row is a candidate: the first column should look uniform
    out = resample_matching(x.repeat(20, 1), lambda rows: t.zeros(len(rows), dtype=t.long), pool, g)
    counts = t.bincount(out[:, 0], minlength=10).float()
    assert counts.min() > 0.6 * counts.mean(), "With a constant feature, resampled rows should be uniform over the pool"
    print("All tests in `test_resample_matching` passed!")


def test_loss_recovered(loss_recovered: Callable):
    assert abs(loss_recovered(scrubbed=1.0, original=1.0, random=5.0) - 1.0) < 1e-9
    assert abs(loss_recovered(scrubbed=5.0, original=1.0, random=5.0)) < 1e-9
    assert abs(loss_recovered(scrubbed=2.0, original=1.0, random=5.0) - 0.75) < 1e-9
    assert loss_recovered(scrubbed=0.5, original=1.0, random=5.0) > 1, "A scrubbed loss below the original gives more than 1"
    print("All tests in `test_loss_recovered` passed!")


@t.no_grad()
def test_layer0_outputs(layer0_outputs: Callable, model: HookedTransformer, tokens: t.Tensor):
    out = layer0_outputs(model, tokens)
    assert set(out) == {"embed"} | {f"0.{h}" for h in range(model.cfg.n_heads)}, f"Unexpected keys {sorted(out)}"
    _, cache = model.run_with_cache(tokens, names_filter="blocks.1.hook_resid_pre")
    total = sum(out.values()) + model.b_O[0]
    t.testing.assert_close(total, cache["blocks.1.hook_resid_pre"], atol=1e-3, rtol=1e-4,
                           msg="The embedding plus every layer-0 head's output plus b_O[0] should equal the input to layer 1")
    stacked = layer0_outputs(model, t.stack([tokens[:2], tokens[2:4]]))
    assert stacked["0.7"].shape == (2, 2, tokens.shape[1], model.cfg.d_model), "Extra leading batch dimensions should be preserved"
    t.testing.assert_close(stacked["0.7"][1], out["0.7"][2:4], atol=1e-4, rtol=1e-4)
    print("All tests in `test_layer0_outputs` passed!")


@t.no_grad()
def test_head1_forward(head1_forward: Callable, model: HookedTransformer, tokens: t.Tensor):
    _, cache = model.run_with_cache(tokens, names_filter=lambda n: n in ("blocks.1.hook_resid_pre", "blocks.1.attn.hook_z"))
    resid = cache["blocks.1.hook_resid_pre"]
    for head in [4, 10, 2]:
        ours = head1_forward(model, head, resid, resid, resid)
        expected = cache["blocks.1.attn.hook_z"][:, :, head] @ model.W_O[1, head]
        t.testing.assert_close(ours, expected, atol=1e-3, rtol=1e-4,
                               msg=f"With the true residual stream as all three inputs, head 1.{head}'s output should match the model's")
    # different inputs for q, k and v must be used for the right things
    shuffled = resid[t.randperm(len(resid))]
    a = head1_forward(model, 4, resid, resid, shuffled)
    b = head1_forward(model, 4, resid, resid, resid)
    assert not t.allclose(a, b), "Changing the value input should change the output"
    print("All tests in `test_head1_forward` passed!")


@t.no_grad()
def test_sender_restricted_input(sender_restricted_input: Callable, layer0_outputs: Callable, model: HookedTransformer,
                                 tokens: t.Tensor, half_len: int):
    # A seed other than the one the lesson's tokens are drawn with, so a resample can't reproduce the real tokens.
    g = t.Generator().manual_seed(12345)
    _, cache = model.run_with_cache(tokens, names_filter="blocks.1.hook_resid_pre")
    full = sender_restricted_input(model, tokens, None, g)
    t.testing.assert_close(full, cache["blocks.1.hook_resid_pre"], atol=1e-3, rtol=1e-4,
                           msg="With senders=None (all senders read the real input), you should get the real input to layer 1")
    g1, g2 = t.Generator().manual_seed(1), t.Generator().manual_seed(1)
    ours = sender_restricted_input(model, tokens, ["embed", "0.7"], g1)
    resample = utils.repeated_random_tokens(model.tokenizer.bos_token_id, tokens.shape[:-1], half_len, g2, tokens.device)
    real, other = layer0_outputs(model, tokens), layer0_outputs(model, resample)
    expected = model.b_O[0] + real["embed"] + real["0.7"] + sum(other[f"0.{h}"] for h in range(model.cfg.n_heads) if h != 7)
    t.testing.assert_close(ours, expected, atol=1e-3, rtol=1e-4,
                           msg="Senders not in the list should read one resample drawn with utils.repeated_random_tokens(...)")
    print("All tests in `test_sender_restricted_input` passed!")


def test_per_position_resample(per_position_resample: Callable, tokens: t.Tensor, bos: int, half_len: int):
    g = t.Generator().manual_seed(0)
    offsets = [0, 2]
    xs = per_position_resample(tokens, offsets, bos, half_len, g)
    seq = tokens.shape[1]
    assert xs.shape == (seq, *tokens.shape), f"Expected shape (seq, batch, seq) = {(seq, *tokens.shape)}, got {tuple(xs.shape)}"
    for j in range(seq):
        for d in offsets:
            if j - d >= 0:
                assert t.equal(xs[j, :, j - d], tokens[:, j - d]), f"Copy {j} should agree with x at position {j - d}"
    assert (xs[:, :, 0] == bos).all(), "Position 0 is always BOS"
    keep = t.zeros(seq, seq, dtype=t.bool)
    for j in range(seq):
        for d in offsets:
            if j - d >= 0:
                keep[j, j - d] = True
    fresh = ~keep
    fresh[:, 0] = False  # BOS
    agree = (xs == tokens[None]).float().mean(1)  # (copy, position): how often the copy agrees with x
    assert agree[fresh].mean() < 0.05, "Positions that aren't copied from x should come from fresh samples"
    print("All tests in `test_per_position_resample` passed!")


@t.no_grad()
def test_scrubbed_loss(scrubbed_loss: Callable, model: HookedTransformer, tokens: t.Tensor, original_loss: float):
    g = t.Generator().manual_seed(0)
    everything = {"logits": ["embed"] + [f"{layer}.{h}" for layer in range(2) for h in range(model.cfg.n_heads)]}
    kept = scrubbed_loss(model, tokens, everything, g)
    assert abs(kept - original_loss) < 1e-3, f"A hypothesis that keeps everything should reproduce the original loss {original_loss:.4f}, got {kept:.4f}"
    nothing = scrubbed_loss(model, tokens, {}, g)
    assert nothing > original_loss + 3, f"Resampling everything should make the loss much worse (got {nothing:.3f})"
    print("All tests in `test_scrubbed_loss` passed!")


def test_toy_scores(toy_scores: dict, original: float, random: float):
    expected = {"d doesn't matter", "s only via its parity", "s only via a", "d only via c"}
    assert expected <= set(toy_scores), f"toy_scores needs the four hypotheses {sorted(expected)}, got {sorted(toy_scores)}"
    for name in ["d doesn't matter", "s only via its parity", "d only via c"]:
        scrubbed, recovered = toy_scores[name]
        assert abs(scrubbed - original) < 0.02, f"'{name}' should leave the loss at the original {original:.4f}, got {scrubbed:.4f}"
        assert abs(recovered - 1) < 0.02, f"'{name}' should recover about 1, got {recovered:.3f}"
    scrubbed, recovered = toy_scores["s only via a"]
    assert scrubbed > 0.8 * random, f"With b random the parity is wrong half the time: the loss should be near {random:.2f}, got {scrubbed:.3f}"
    assert recovered < 0.15, f"'s only via a' should recover almost nothing, got {recovered:.3f}"
    print("All tests in `test_toy_scores` passed!")


def test_recursive_scores(toy_scores: dict):
    good, bad = toy_scores["s = parity(a) + parity(b)"], toy_scores["s = parity(a) + anything"]
    assert abs(good[1] - 1) < 0.02, f"Resampling a and b each by their parity keeps the parity of s: expected about 1, got {good[1]:.3f}"
    assert bad[1] < 0.15, f"With b random, the parity of s is lost: expected about 0, got {bad[1]:.3f}"
    print("All tests in `test_recursive_scores` passed!")


def test_single_claim_results(single_claim_results: dict, ceiling: float):
    expected = {"q reads only the embedding", "k reads only head 0.7", "v reads only the embedding"}
    assert set(single_claim_results) == expected, f"Expected keys {sorted(expected)}, got {sorted(single_claim_results)}"
    for name, (mean, std) in single_claim_results.items():
        assert 0 < mean < ceiling + 0.05, f"'{name}': a claim that keeps only the induction heads cannot beat their ceiling {ceiling:.2f}, got {mean:.3f}"
        assert std >= 0, "The second entry is a standard deviation"
    values = {name: single_claim_results[name][0] for name in expected}
    assert values["q reads only the embedding"] < values["v reads only the embedding"], "The query claim should cost more than the value claim"
    assert values["v reads only the embedding"] > 0.7, "The value claim costs little"
    print("All tests in `test_single_claim_results` passed!")


@t.no_grad()
def test_claimed_input(claimed_input: Callable, sender_restricted_input: Callable, model: HookedTransformer, tokens: t.Tensor, claim_cls):
    seq = tokens.shape[1]
    g = t.Generator().manual_seed(0)
    real = sender_restricted_input(model, tokens, None, g)
    out = claimed_input(model, tokens, claim_cls(senders=None, offsets=list(range(seq))), g)
    t.testing.assert_close(out, real, atol=1e-3, rtol=1e-4,
                           msg="A claim that the input depends on every position leaves it unchanged: it should equal the real input")
    g1, g2 = t.Generator().manual_seed(3), t.Generator().manual_seed(3)
    ours = claimed_input(model, tokens, claim_cls(senders=["embed"], offsets=None), g1)
    ref = sender_restricted_input(model, tokens, ["embed"], g2)
    t.testing.assert_close(ours, ref, atol=1e-3, rtol=1e-4, msg="With offsets=None the claim should behave as in 2️⃣")
    shifted = claimed_input(model, tokens, claim_cls(offsets=[0]), g)
    assert shifted.shape == real.shape, f"Expected shape {tuple(real.shape)}, got {tuple(shifted.shape)}"
    assert not t.allclose(shifted, real, atol=1e-4), "A claim that the input depends only on token j should change it: the other positions are resampled"
    # the embedding at position j is a function of token j only, so under offsets=[0] it should be the real embedding there
    only_embed = claimed_input(model, tokens, claim_cls(senders=["embed"], offsets=[0]), g)
    plain = claimed_input(model, tokens, claim_cls(senders=["embed"], offsets=[0]), t.Generator().manual_seed(9))
    # the input depends on a resample at the positions the claim does not copy: a fresh generator must change it
    assert not t.allclose(only_embed, plain, atol=1e-4), "The other senders should be read from a fresh resample each time"
    print("All tests in `test_claimed_input` passed!")


def test_refined_results(refined_results: dict, ceiling: float):
    needed = {"k=[1,2,3]", "q=[0,1,2]", "refined: q=[0,1,2], k=[1,2,3], v=[0]", "refined+: q=[0..3], k=[0..4], v=[0]",
              "control: k=[5]", "control: v=[1]"}
    assert needed <= set(refined_results), f"refined_results is missing {sorted(needed - set(refined_results))} (the hypothesis ladder plots them)"
    for name in ["control: k=[5]", "control: v=[1]"]:
        assert refined_results[name][0] < 0.3, f"'{name}' is wrong on purpose and should score low, got {refined_results[name][0]:.3f}"
    refined = refined_results["refined: q=[0,1,2], k=[1,2,3], v=[0]"][0]
    assert 0.75 < refined < ceiling + 0.05, f"The refined hypothesis should recover most of the ceiling {ceiling:.2f}, got {refined:.3f}"
    refined_plus = refined_results["refined+: q=[0..3], k=[0..4], v=[0]"][0]
    assert 0.75 < refined_plus < ceiling + 0.05, f"refined+ should recover most of the ceiling {ceiling:.2f}, got {refined_plus:.3f}"
    assert refined_results["k=[1,2,3]"][0] > refined_results["k=[1,2]"][0] > 0.6 if "k=[1,2]" in refined_results else True
    print("All tests in `test_refined_results` passed!")


def test_per_position_curves(curves: dict, original: float, n_positions: int):
    assert {"full model", "refined", "textbook", "everything resampled"} <= set(curves), f"Missing curves: got {sorted(curves)}"
    for name, curve in curves.items():
        assert tuple(curve.shape) == (n_positions,), f"'{name}': expected one loss per induction position, shape ({n_positions},), got {tuple(curve.shape)}"
    assert abs(curves["full model"].mean().item() - original) < 1e-3, "The full model's curve should average to the original loss"
    assert curves["everything resampled"].mean() > curves["textbook"].mean() > curves["refined"].mean() > curves["full model"].mean(), \
        "Losses should order: full model < refined < textbook < everything resampled"
    print("All tests in `test_per_position_curves` passed!")
