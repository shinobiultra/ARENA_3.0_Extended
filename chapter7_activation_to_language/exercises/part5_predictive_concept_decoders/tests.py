from typing import Callable

import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from transformer_lens import HookedTransformer


def test_planted_behaviour(planted_behaviour: Callable, make_planted_world: Callable):
    world = make_planted_world(seed=3)
    acts = t.randn(5, world.concept_dirs.shape[1])
    out = planted_behaviour(world, acts)
    n_q, n_v, n_c = world.W_behaviour.shape
    assert out.shape == (5, n_q, n_v), f"Expected shape (batch, n_questions, n_answers) = {(5, n_q, n_v)}, got {tuple(out.shape)}"
    # Independent oracle: explicit loops
    for b in range(5):
        proj = world.concept_dirs @ acts[b]
        for q in range(n_q):
            expected = (world.W_behaviour[q] @ proj + world.b_behaviour[q]).log_softmax(-1)
            t.testing.assert_close(out[b, q], expected, atol=1e-5, rtol=1e-5)
    t.testing.assert_close(out.exp().sum(-1), t.ones(5, n_q), msg="Output should be log-probabilities (normalised over answers)")
    # Adding a loud direction must not change behaviour
    t.testing.assert_close(planted_behaviour(world, acts + 5 * world.loud_dirs[0]), out, atol=1e-5, rtol=1e-5,
                           msg="Behaviour should only depend on the projection onto the concept directions")
    print("All tests in `test_planted_behaviour` passed!")


def test_topk_relu(topk_relu: Callable):
    t.manual_seed(0)
    pre = t.randn(7, 10)
    for k in [1, 3, 10]:
        out = topk_relu(pre, k)
        assert out.shape == pre.shape, f"Output should have the same shape as the input, got {tuple(out.shape)}"
        # Oracle: threshold at the k-th largest value of each row
        kth = pre.sort(dim=-1, descending=True).values[:, k - 1 : k]
        expected = t.where(pre >= kth, pre.clamp_min(0), t.zeros_like(pre))
        t.testing.assert_close(out, expected, msg=f"Wrong output for k={k}")
    assert (topk_relu(-pre.abs() - 1, 3) == 0).all(), "Negative values should be zeroed by the ReLU even if they're in the top k"
    assert topk_relu(t.randn(2, 4, 6), 2).shape == (2, 4, 6), "topk_relu should work with extra leading dimensions"
    x = t.randn(4, 8, requires_grad=True)
    topk_relu(x, 2).sum().backward()
    kept = topk_relu(x.detach(), 2) > 0
    assert (x.grad[~kept] == 0).all() and (x.grad[kept] == 1).all(), "Gradients should flow through the kept (positive) entries only"
    print("All tests in `test_topk_relu` passed!")


def test_pcd_module(PCD: type):
    t.manual_seed(0)
    pcd = PCD(d_model=10, n_latents=6, k=2, n_questions=3, n_answers=5, d_hidden=16)
    with t.no_grad():
        pcd.b_pre.normal_()
        pcd.b_enc.normal_()
    acts = t.randn(8, 10)
    z = pcd.encode(acts)
    assert z.shape == (8, 6), f"encode should return (batch, n_latents) = (8, 6), got {tuple(z.shape)}"
    assert ((z > 0).sum(-1) <= 2).all(), "At most k latents should be active per example"
    assert (z >= 0).all(), "Concept activations should be non-negative"
    pre = (acts - pcd.b_pre) @ pcd.W_enc + pcd.b_enc
    kth = pre.sort(dim=-1, descending=True).values[:, 1:2]
    expected_z = t.where(pre >= kth, pre.clamp_min(0), t.zeros_like(pre))
    t.testing.assert_close(z, expected_z, msg="encode should be TopK(ReLU((acts - b_pre) @ W_enc + b_enc))")
    logits = pcd.decode(z)
    assert logits.shape == (8, 3, 5), f"decode should return (batch, n_questions, n_answers) = (8, 3, 5), got {tuple(logits.shape)}"
    expected = pcd.mlp((z @ pcd.W_emb)[:, None, :] + pcd.question_emb[None])
    t.testing.assert_close(logits, expected, msg="decode should apply the MLP to (soft token + question embedding)")
    assert not t.allclose(logits[:, 0], logits[:, 1]), "Different questions should give different answers"
    t.testing.assert_close(pcd(acts), logits)
    print("All tests in `test_pcd_module` passed!")


def test_pcd_loss(pcd_loss: Callable, PCD: type):
    t.manual_seed(0)
    pcd = PCD(d_model=10, n_latents=6, k=2, n_questions=3, n_answers=5, d_hidden=16)
    acts = t.randn(8, 10)
    target = t.randn(8, 3, 5).log_softmax(-1)
    loss = pcd_loss(pcd, acts, target)
    assert loss.ndim == 0, "The loss should be a scalar"
    pred = pcd(acts).log_softmax(-1)
    expected = F.kl_div(pred.reshape(-1, 5), target.reshape(-1, 5), log_target=True, reduction="batchmean")
    t.testing.assert_close(loss, expected, msg="Loss should be KL(target || prediction), summed over answers, averaged over batch and questions")
    assert loss.requires_grad, "The loss should be differentiable"
    zero = pcd_loss(pcd, acts, pred.detach())
    assert zero.abs() < 1e-5, "The loss should be zero when the target equals the PCD's own prediction"
    print("All tests in `test_pcd_loss` passed!")


def test_topk_sae(TopKSAE: type, sae_loss: Callable):
    t.manual_seed(0)
    sae = TopKSAE(d_model=10, n_latents=6, k=2)
    with t.no_grad():
        sae.b_pre.normal_()
        sae.b_enc.normal_()
    acts = t.randn(8, 10)
    z = sae.encode(acts)
    assert z.shape == (8, 6) and ((z > 0).sum(-1) <= 2).all(), "encode should return a (batch, n_latents) TopK code"
    pre = (acts - sae.b_pre) @ sae.W_enc + sae.b_enc
    kth = pre.sort(dim=-1, descending=True).values[:, 1:2]
    t.testing.assert_close(z, t.where(pre >= kth, pre.clamp_min(0), t.zeros_like(pre)))
    recon = sae(acts)
    assert recon.shape == acts.shape, "forward should return a reconstruction with the same shape as the input"
    t.testing.assert_close(recon, z @ sae.W_dec + sae.b_pre)
    loss = sae_loss(sae, acts, None)
    t.testing.assert_close(loss, ((recon - acts) ** 2).sum(-1).mean(), msg="sae_loss should be the squared error summed over d_model, averaged over the batch")
    print("All tests in `test_topk_sae` passed!")


def test_auroc(auroc: Callable):
    rng = np.random.default_rng(0)
    for _ in range(5):
        labels = rng.integers(0, 2, 300)
        scores = np.round(rng.normal(size=300) + labels, 1)  # rounding creates lots of ties
        scores[rng.random(300) < 0.4] = 0.0  # and a big block of exact zeros, like a TopK latent
        expected = roc_auc_score(labels, scores)
        result = auroc(t.tensor(scores, dtype=t.float), t.tensor(labels, dtype=t.float))
        assert abs(result - expected) < 1e-6, f"AUROC {result:.6f} doesn't match sklearn's {expected:.6f} (check ties!)"
    assert abs(auroc(t.tensor([1.0, 2.0, 3.0, 4.0]), t.tensor([0.0, 0.0, 1.0, 1.0])) - 1.0) < 1e-6
    assert abs(auroc(t.tensor([4.0, 3.0, 2.0, 1.0]), t.tensor([0.0, 0.0, 1.0, 1.0])) - 0.0) < 1e-6
    assert abs(auroc(t.zeros(6), t.tensor([0.0, 1.0, 0.0, 1.0, 1.0, 0.0])) - 0.5) < 1e-6, "A constant score should give 0.5"
    print("All tests in `test_auroc` passed!")


def test_best_latent_auroc(best_latent_auroc: Callable):
    y_train = t.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    y_test = t.tensor([0.0, 1.0, 0.0, 1.0])
    # latent 1 is perfect on train; latent 0 is better on test, but we must pick on train
    z_train = t.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 3.0], [0.0, 0.0], [0.5, 1.0]])
    z_test = t.tensor([[0.0, 1.0], [2.0, 0.0], [0.0, 0.0], [3.0, 1.0]])
    best, test_auc = best_latent_auroc(z_train, y_train, z_test, y_test)
    assert best == 1, f"Should pick the latent with the best *training* AUROC (latent 1), got {best}"
    expected = roc_auc_score(y_test.numpy(), z_test[:, 1].numpy())
    assert abs(test_auc - expected) < 1e-6, f"Should report the chosen latent's *test* AUROC ({expected:.3f}), got {test_auc:.3f}"
    print("All tests in `test_best_latent_auroc` passed!")


def _ridge_oracle(X_train, y_train, X_test, y_test, l2):
    X_train, X_test = X_train.numpy().astype(np.float64), X_test.numpy().astype(np.float64)
    mean, std = X_train.mean(0), X_train.std(0, ddof=1) + 1e-6
    X_train, X_test = (X_train - mean) / std, (X_test - mean) / std
    y = 2 * y_train.numpy().astype(np.float64) - 1
    w = np.linalg.solve(X_train.T @ X_train + l2 * np.eye(X_train.shape[1]), X_train.T @ (y - y.mean()))
    pred = (X_test @ w + y.mean()) > 0
    return balanced_accuracy_score(y_test.numpy().astype(bool), pred)


def test_readout_accuracy(readout_accuracy: Callable):
    t.manual_seed(0)
    X_train, X_test = t.randn(400, 6), t.randn(200, 6)
    w = t.randn(6)
    y_train, y_test = (X_train @ w > 0.3).float(), (X_test @ w > 0.3).float()
    for l2 in [1.0, 10.0]:
        result = readout_accuracy(X_train, y_train, X_test, y_test, l2=l2)
        expected = _ridge_oracle(X_train, y_train, X_test, y_test, l2)
        assert abs(result - expected) < 1e-4, f"Got {result:.4f}, expected {expected:.4f} (l2={l2})"
    assert result > 0.85, "A linear readout should do well on linearly separable data"
    # Balanced accuracy: an uninformative feature with imbalanced labels should give ~0.5, not the majority rate
    y_imb_train, y_imb_test = (t.rand(400) < 0.2).float(), (t.rand(200) < 0.2).float()
    noise = readout_accuracy(t.randn(400, 1), y_imb_train, t.randn(200, 1), y_imb_test)
    assert abs(noise - 0.5) < 0.1, f"Use balanced accuracy: an uninformative feature should score ~0.5, got {noise:.3f}"
    print("All tests in `test_readout_accuracy` passed!")


def test_last_token_logprobs_and_acts(last_token_logprobs_and_acts: Callable, model: HookedTransformer):
    prompts = ["The queen won the prize.", "Yesterday, Mary and Anna lost the big game in the park."]
    probe, layer = " After that,", 5
    logprobs, acts = last_token_logprobs_and_acts(model, prompts, probe, layer)
    assert logprobs.shape == (2, model.cfg.d_vocab), f"logprobs should be (batch, d_vocab), got {tuple(logprobs.shape)}"
    assert acts.shape == (2, model.cfg.d_model), f"acts should be (batch, d_model), got {tuple(acts.shape)}"
    for i, prompt in enumerate(prompts):
        # Independent oracle: run each prompt on its own (no padding)
        logits, cache = model.run_with_cache(prompt + probe, names_filter=f"blocks.{layer}.hook_resid_pre")
        t.testing.assert_close(logprobs[i], logits[0, -1].log_softmax(-1), atol=1e-3, rtol=1e-3,
                               msg="logprobs should be the next-token log-probs at the final token of prompt + probe")
        read_pos = model.to_tokens(prompt).shape[1] - 1
        t.testing.assert_close(acts[i], cache[f"blocks.{layer}.hook_resid_pre"][0, read_pos], atol=1e-3, rtol=1e-3,
                               msg="acts should be resid_pre[read_layer] at the final token of the *prompt*")
    assert not model.hook_dict[f"blocks.{layer}.hook_resid_pre"].fwd_hooks, "A hook was left attached to the model"
    print("All tests in `test_last_token_logprobs_and_acts` passed!")


def test_concept_vector(concept_vector: Callable):
    t.manual_seed(0)
    acts, z = t.randn(20, 5), t.relu(t.randn(20, 3))
    out = concept_vector(acts, z, 2)
    on = (z[:, 2] > 0).numpy()
    expected = acts.numpy()[on].mean(0) - acts.numpy()[~on].mean(0)
    np.testing.assert_allclose(out.numpy(), expected, atol=1e-5)
    print("All tests in `test_concept_vector` passed!")


def test_planted_effects(planted_effects: Callable):
    t.manual_seed(0)
    W = t.randn(6, 2 * 3)
    behaviour_fn = lambda a: (a @ W).reshape(-1, 2, 3).log_softmax(-1)
    decoder = lambda a: (a @ W).reshape(-1, 2, 3) * 2.0  # logits, not log-probs
    acts, vec = t.randn(4, 6), t.randn(6)
    predicted, actual = planted_effects(decoder, behaviour_fn, acts, vec)
    assert predicted.shape == actual.shape == (4 * 2 * 3,), f"Outputs should be flattened, got {tuple(predicted.shape)}"
    t.testing.assert_close(actual, (behaviour_fn(acts - vec) - behaviour_fn(acts)).flatten())
    expected = (decoder(acts - vec).log_softmax(-1) - decoder(acts).log_softmax(-1)).flatten()
    t.testing.assert_close(predicted, expected, msg="Predicted changes should be in log-probs (apply log_softmax to the decoder's logits)")
    print("All tests in `test_planted_effects` passed!")


def test_behaviour_under_edit(behaviour_under_edit: Callable, model: HookedTransformer, prompts: list[str], clean_expected: t.Tensor):
    clean = behaviour_under_edit(model, prompts, None)
    assert clean.shape == clean_expected.shape, f"Expected shape {tuple(clean_expected.shape)}, got {tuple(clean.shape)}"
    t.testing.assert_close(clean, clean_expected, atol=2e-3, rtol=2e-3, msg="With no edit, the output should match the untouched behaviour")
    identity = behaviour_under_edit(model, prompts, lambda x: x.clone(), "everywhere", batch_size=2)
    t.testing.assert_close(identity, clean_expected, atol=2e-3, rtol=2e-3, msg="An edit that changes nothing (with batch_size=2) should give the untouched behaviour")
    # A padded batch of two stories of different length, against one story at a time with the edited tokens written out by hand
    stories = ["Ada left.", "The others all stayed behind."]
    layer = min(10, model.cfg.n_layers - 1)
    tokens_of = {
        "everywhere": lambda stop, seq: range(seq),
        "full stop": lambda stop, seq: [stop],
        "all but the full stop": lambda stop, seq: [i for i in range(seq) if i != stop],
        "story": lambda stop, seq: range(stop),
        "last token": lambda stop, seq: [seq - 1],
    }
    results = {}
    for place, positions in tokens_of.items():
        rows = []
        for story in stories:
            stop = model.to_tokens([story]).shape[1] - 1

            def zero_hook(resid, hook):
                out = resid.clone()
                out[:, list(positions(stop, resid.shape[1]))] = 0
                return out

            with model.hooks(fwd_hooks=[(f"blocks.{layer}.hook_resid_pre", zero_hook)]):
                rows.append(behaviour_under_edit(model, [story], None, layer=layer))
        results[place] = behaviour_under_edit(model, stories, t.zeros_like, place, layer=layer, batch_size=2)
        t.testing.assert_close(
            results[place], t.cat(rows), atol=2e-3, rtol=2e-3,
            msg=f"Wrong result for place {place!r} on two stories of different length. Is the full stop found from the story alone, and the last token from story + probe?",
        )
    assert not t.allclose(results["full stop"], results["everywhere"], atol=1e-2), "`place` should change which tokens are edited"
    hooks_left = [name for name, hp in model.hook_dict.items() if hp.fwd_hooks]
    assert not hooks_left, f"Hooks were left attached: {hooks_left}"
    print("All tests in `test_behaviour_under_edit` passed!")


def test_split_by_place(split_by_place: Callable):
    t.manual_seed(7501)  # not 0: with the default seed, a solution's own random draws would reproduce this test's v
    d_model, places = 16, ["everywhere", "full stop", "all but the full stop"]
    n_tokens = {"everywhere": 5, "full stop": 1, "all but the full stop": 4}
    acts, W = t.randn(4, d_model), t.randn(d_model, 2 * 3)
    v = 3.0 * t.randn(d_model)
    calls = []

    def run(edit, place):
        """A toy model whose answer moves with every edited token."""
        moved = t.zeros_like(acts) if edit is None else (edit(acts.clone()) - acts) * n_tokens[place]
        out = ((acts + moved) @ W).reshape(4, 2, 3).log_softmax(-1)
        if edit is not None:
            calls.append((place, -(edit(t.zeros(1, d_model)))[0], out))
        return out

    clean = run(None, "everywhere")
    n_random = 4
    changes = split_by_place(run, v.clone(), places, n_random=n_random)
    assert set(changes) == set(places), f"Expected one entry per place, got {list(changes)}"
    for place in places:
        assert {"vector", "random"} <= set(changes[place]), f"Each place needs 'vector' and 'random', got {list(changes[place])}"
        expected = ((acts - n_tokens[place] * v) @ W).reshape(4, 2, 3).log_softmax(-1) - clean
        t.testing.assert_close(changes[place]["vector"], expected, atol=1e-4, rtol=1e-4,
                               msg=f"'vector' at {place!r} should be the change in log-probs (edited minus untouched) when v is SUBTRACTED at that place")
        control = changes[place]["random"]
        assert control.shape == (n_random, *clean.shape), f"'random' should have shape (n_random, *log-probs) = {(n_random, *clean.shape)}, got {tuple(control.shape)}"
        here = [(vec, out - clean) for where, vec, out in calls if where == place and not t.allclose(vec, v, atol=1e-4)]
        used = []
        for i in range(n_random):
            match = [k for k, (_, change) in enumerate(here) if t.allclose(change, control[i], atol=1e-5)]
            assert match, f"The random control for {place!r} should be run at {place!r}, the same tokens as the effect vector, and compared with the untouched run"
            used.append(here[match[0]][0])
        for vec in used:
            assert abs(vec.norm() - v.norm()) < 1e-3 * v.norm(), f"Every random vector should be as long as v ({v.norm():.2f}), got {vec.norm():.2f}"
            assert abs(F.cosine_similarity(vec, v, dim=0)) < 0.95, "A random vector should not point along v"
        assert all(not t.allclose(used[0], vec, atol=1e-3) for vec in used[1:]), "The random vectors should differ from each other"
    print("All tests in `test_split_by_place` passed!")


def test_swap_activations(swap_activations: Callable, last_logprobs: Callable, model: HookedTransformer):
    stories = ["Yesterday, the queen heard the news.", "The king lost."]
    donors = ["Yesterday, the king heard the news.", "The queen lost."]
    tokens, donor_tokens = model.to_tokens(stories), model.to_tokens(donors)
    assert tokens.shape == donor_tokens.shape
    differs, layer = tokens != donor_tokens, model.cfg.n_layers // 2
    clean, donor = last_logprobs(model, tokens), last_logprobs(model, donor_tokens)
    nothing = swap_activations(model, tokens, donor_tokens, t.zeros_like(differs), layer)
    assert nothing.shape == clean.shape, f"Expected shape {tuple(clean.shape)}, got {tuple(nothing.shape)}"
    t.testing.assert_close(nothing, clean, atol=1e-3, rtol=1e-3, msg="An empty mask should give the untouched run on `tokens`")
    t.testing.assert_close(swap_activations(model, tokens, donor_tokens, differs, 0), donor, atol=1e-3, rtol=1e-3,
                           msg="At layer 0, swapping the tokens that differ should give exactly the donor's answer")
    # In the middle of the model: one row at a time, with the swap written out by hand
    last = (tokens[:, 1:] != model.tokenizer.pad_token_id).sum(1)
    mask = t.zeros_like(differs)
    mask[t.arange(2), last] = True
    actual = swap_activations(model, tokens, donor_tokens, mask, layer)
    name = f"blocks.{layer}.hook_resid_pre"
    for i in range(2):
        length = int(last[i]) + 1
        _, cache = model.run_with_cache(donor_tokens[i : i + 1, :length], names_filter=name)

        def by_hand(resid, hook):
            resid = resid.clone()
            resid[0, length - 1] = cache[name][0, length - 1]
            return resid

        logits = model.run_with_hooks(tokens[i : i + 1, :length], fwd_hooks=[(name, by_hand)])
        t.testing.assert_close(actual[i], logits[0, -1].log_softmax(-1), atol=1e-3, rtol=1e-3,
                               msg="Only the masked tokens should come from the donor, at the given layer")
    hooks_left = [name for name, hp in model.hook_dict.items() if hp.fwd_hooks]
    assert not hooks_left, f"Hooks were left attached: {hooks_left}"
    print("All tests in `test_swap_activations` passed!")
