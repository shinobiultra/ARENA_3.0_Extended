"""8.5's exercise tests must pass the solutions and fail deliberately wrong variants of each exercise."""

import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter8_automated_circuits" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

PART = "chapter8_automated_circuits.exercises.part5_causal_scrubbing"
tests = importlib.import_module(f"{PART}.tests")
# The generated lesson displays its toy curve on import. Collection must never
# wait for a student to close a figure on a desktop with an interactive backend.
with patch("part5_causal_scrubbing.utils.plot_toy_losses"):
    solutions = importlib.import_module(f"{PART}.solutions")
utils = importlib.import_module(f"{PART}.utils")


@pytest.fixture(scope="module")
def setup():
    model = utils.load_attn_only_2l("cpu")
    assert model.tokenizer is not None
    bos, half_len = model.tokenizer.bos_token_id, 20
    pos = slice(half_len + 1, 2 * half_len)

    def induction_loss(logits: t.Tensor, tokens: t.Tensor) -> float:
        logprobs = logits[:, pos].log_softmax(dim=-1)
        return -logprobs.gather(-1, tokens[:, pos.start + 1 : pos.stop + 1, None]).mean().item()

    tokens = utils.repeated_random_tokens(bos, (8,), half_len, t.Generator().manual_seed(0), "cpu")
    with t.no_grad():
        original = induction_loss(model(tokens), tokens)
    with patch.multiple(
        solutions,
        create=True,
        BOS=bos,
        HALF_LEN=half_len,
        POS=pos,
        N_HEADS=model.cfg.n_heads,
        induction_loss=induction_loss,
    ):
        yield model, tokens, original, bos, half_len


# ---- Part 1 ----


def _resample_ignoring_feature(x, feature, pool, generator):
    return pool[t.randint(0, len(pool), (len(x),), generator=generator)]


def _resample_returns_input(x, feature, pool, generator):
    return x.clone()


def test_resample_matching():
    tests.test_resample_matching(solutions.resample_matching)
    for wrong in (_resample_ignoring_feature, _resample_returns_input):
        with pytest.raises(AssertionError):
            tests.test_resample_matching(wrong)


def test_loss_recovered():
    tests.test_loss_recovered(solutions.loss_recovered)
    with pytest.raises(AssertionError):
        tests.test_loss_recovered(
            lambda scrubbed, original, random: (scrubbed - original) / (random - original)
        )
    with pytest.raises(AssertionError):
        tests.test_loss_recovered(lambda scrubbed, original, random: (random - scrubbed) / random)


GOOD_TOY = {
    "d doesn't matter": (0.0080, 1.0),
    "s only via its parity": (0.0080, 1.0),
    "s only via a": (1.95, 0.036),
    "d only via c": (0.0081, 1.0),
}


def test_toy_scores():
    tests.test_toy_scores(GOOD_TOY, 0.0081, 2.03)
    wrong_a = dict(GOOD_TOY, **{"s only via a": (0.008, 1.0)})
    wrong_d = dict(GOOD_TOY, **{"d doesn't matter": (1.9, 0.05)})
    for wrong in (wrong_a, wrong_d, {k: v for k, v in GOOD_TOY.items() if k != "d only via c"}):
        with pytest.raises(AssertionError):
            tests.test_toy_scores(wrong, 0.0081, 2.03)


def test_recursive_scores():
    good = {"s = parity(a) + parity(b)": (0.008, 1.0), "s = parity(a) + anything": (1.95, 0.037)}
    tests.test_recursive_scores(good)
    swapped = {"s = parity(a) + parity(b)": (1.95, 0.037), "s = parity(a) + anything": (0.008, 1.0)}
    with pytest.raises(AssertionError):
        tests.test_recursive_scores(swapped)
    both_pass = {
        "s = parity(a) + parity(b)": (0.008, 1.0),
        "s = parity(a) + anything": (0.008, 1.0),
    }
    with pytest.raises(AssertionError):
        tests.test_recursive_scores(both_pass)


# ---- Part 2 ----


def test_layer0_outputs(setup):
    model, tokens, _, _, _ = setup
    tests.test_layer0_outputs(solutions.layer0_outputs, model, tokens[:4])

    def without_embed(model, tokens):
        out = solutions.layer0_outputs(model, tokens)
        out["embed"] = out["embed"] * 0
        return out

    with pytest.raises(AssertionError):
        tests.test_layer0_outputs(without_embed, model, tokens[:4])


def test_head1_forward(setup):
    model, tokens, _, _, _ = setup
    tests.test_head1_forward(solutions.head1_forward, model, tokens[:4])

    def no_positional_embedding(model, head, q_in, k_in, v_in):
        seq = q_in.shape[1]
        q = q_in @ model.W_Q[1, head] + model.b_Q[1, head]
        k = k_in @ model.W_K[1, head] + model.b_K[1, head]
        v = v_in @ model.W_V[1, head] + model.b_V[1, head]
        scores = q @ k.transpose(-1, -2) / model.cfg.d_head**0.5
        causal = t.triu(t.ones(seq, seq, dtype=t.bool), diagonal=1)
        return (scores.masked_fill(causal, float("-inf")).softmax(-1) @ v) @ model.W_O[1, head]

    with pytest.raises(AssertionError):
        tests.test_head1_forward(no_positional_embedding, model, tokens[:4])

    def values_from_query(model, head, q_in, k_in, v_in):
        return solutions.head1_forward(model, head, q_in, k_in, q_in)

    with pytest.raises(AssertionError):
        tests.test_head1_forward(values_from_query, model, tokens[:4])


def test_sender_restricted_input(setup):
    model, tokens, _, _, half_len = setup
    args = (solutions.layer0_outputs, model, tokens[:4], half_len)
    tests.test_sender_restricted_input(solutions.sender_restricted_input, *args)

    def inverted(model, tokens, senders, generator):
        everyone = [f"0.{h}" for h in range(12)] + ["embed"]
        return solutions.sender_restricted_input(
            model, tokens, [s for s in everyone if s not in (senders or [])], generator
        )

    with pytest.raises(AssertionError):
        tests.test_sender_restricted_input(inverted, *args)

    def resamples_when_unrestricted(model, tokens, senders, generator):
        return solutions.sender_restricted_input(model, tokens, senders or [], generator)

    with pytest.raises(AssertionError):
        tests.test_sender_restricted_input(resamples_when_unrestricted, *args)


def test_scrubbed_loss(setup):
    model, tokens, original, _, _ = setup
    tests.test_scrubbed_loss(solutions.scrubbed_loss, model, tokens, original)

    def ignores_hypothesis(model, tokens, hypothesis, generator):
        return solutions.scrubbed_loss(model, tokens, {}, generator)

    with pytest.raises(AssertionError):
        tests.test_scrubbed_loss(ignores_hypothesis, model, tokens, original)

    def forgets_output_bias(model, tokens, hypothesis, generator):
        return solutions.scrubbed_loss(model, tokens, hypothesis, generator) + 0.5

    with pytest.raises(AssertionError):
        tests.test_scrubbed_loss(forgets_output_bias, model, tokens, original)


def test_single_claim_results():
    good = {
        "q reads only the embedding": (0.39, 0.004),
        "k reads only head 0.7": (0.47, 0.005),
        "v reads only the embedding": (0.81, 0.004),
    }
    tests.test_single_claim_results(good, 0.94)
    swapped = {
        **good,
        "q reads only the embedding": (0.81, 0.004),
        "v reads only the embedding": (0.39, 0.004),
    }
    with pytest.raises(AssertionError):
        tests.test_single_claim_results(swapped, 0.94)
    with pytest.raises(AssertionError):
        tests.test_single_claim_results({k: v for k, v in good.items() if "k reads" not in k}, 0.94)


# ---- Part 3 ----


def test_per_position_resample(setup):
    _, tokens, _, bos, half_len = setup
    tests.test_per_position_resample(solutions.per_position_resample, tokens[:8], bos, half_len)

    def copies_ahead(tokens, offsets, bos, half_len, generator):
        batch, seq = tokens.shape
        out = utils.repeated_random_tokens(bos, (seq, batch), half_len, generator, tokens.device)
        for j in range(seq):
            for d in offsets:
                if j + d < seq:
                    out[j, :, j + d] = tokens[:, j + d]
        return out

    with pytest.raises(AssertionError):
        tests.test_per_position_resample(copies_ahead, tokens[:8], bos, half_len)

    def copies_everything(tokens, offsets, bos, half_len, generator):
        return tokens[None].repeat(tokens.shape[1], 1, 1)

    with pytest.raises(AssertionError):
        tests.test_per_position_resample(copies_everything, tokens[:8], bos, half_len)


def test_claimed_input(setup):
    model, tokens, _, bos, half_len = setup
    args = (
        solutions.claimed_input,
        solutions.sender_restricted_input,
        model,
        tokens[:3],
        solutions.Claim,
    )
    tests.test_claimed_input(*args)

    def ignores_offsets(model, tokens, claim, generator):
        return solutions.sender_restricted_input(model, tokens, claim.senders, generator)

    with pytest.raises(AssertionError):
        tests.test_claimed_input(ignores_offsets, *args[1:])

    def reads_wrong_copy(model, tokens, claim, generator):
        if claim.offsets is None:
            return solutions.sender_restricted_input(model, tokens, claim.senders, generator)
        copies = solutions.per_position_resample(tokens, claim.offsets, bos, half_len, generator)
        inputs = solutions.sender_restricted_input(model, copies, claim.senders, generator)
        positions = t.arange(tokens.shape[1])
        return inputs[positions.flip(0), :, positions].transpose(0, 1)

    with pytest.raises(AssertionError):
        tests.test_claimed_input(reads_wrong_copy, *args[1:])


def test_refined_results():
    good = {
        "k=[1,2]": (0.80, 0.006),
        "k=[1,2,3]": (0.872, 0.006),
        "q=[0,1,2]": (0.907, 0.006),
        "refined: q=[0,1,2], k=[1,2,3], v=[0]": (0.874, 0.007),
        "refined+: q=[0..3], k=[0..4], v=[0]": (0.925, 0.003),
        "control: k=[5]": (0.121, 0.006),
        "control: v=[1]": (0.052, 0.003),
    }
    tests.test_refined_results(good, 0.94)
    controls_pass = {**good, "control: k=[5]": (0.9, 0.01)}
    with pytest.raises(AssertionError):
        tests.test_refined_results(controls_pass, 0.94)
    refined_weak = {**good, "refined: q=[0,1,2], k=[1,2,3], v=[0]": (0.5, 0.01)}
    with pytest.raises(AssertionError):
        tests.test_refined_results(refined_weak, 0.94)
    with pytest.raises(AssertionError):
        tests.test_refined_results({k: v for k, v in good.items() if "control" not in k}, 0.94)
    with pytest.raises(
        AssertionError
    ):  # the hypothesis ladder plots refined+, so it can't be optional
        tests.test_refined_results(
            {k: v for k, v in good.items() if not k.startswith("refined+")}, 0.94
        )
    refined_plus_weak = {**good, "refined+: q=[0..3], k=[0..4], v=[0]": (0.4, 0.01)}
    with pytest.raises(AssertionError):
        tests.test_refined_results(refined_plus_weak, 0.94)


# ---- Part 4 ----


def test_per_position_curves():
    n = 19
    good = {
        "full model": t.full((n,), 3.2),
        "refined": t.full((n,), 4.5),
        "textbook": t.full((n,), 7.5),
        "everything resampled": t.full((n,), 14.0),
    }
    tests.test_per_position_curves(good, 3.2, n)
    scalar = {k: v.mean() for k, v in good.items()}
    with pytest.raises(AssertionError):
        tests.test_per_position_curves(scalar, 3.2, n)
    wrong_order = {**good, "textbook": t.full((n,), 4.0), "refined": t.full((n,), 7.5)}
    with pytest.raises(AssertionError):
        tests.test_per_position_curves(wrong_order, 3.2, n)
