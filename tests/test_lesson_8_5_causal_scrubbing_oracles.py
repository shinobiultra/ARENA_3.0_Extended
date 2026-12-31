"""8.5's exercise tests must pass the solutions and fail plausible wrong variants of each exercise."""

import ast
import builtins
import importlib
import json
import random
import re
import sys
from functools import cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
PART = "part5_causal_scrubbing"
EXERCISES = ROOT / "chapter8_automated_circuits" / "exercises"
with patch.object(sys, "path", [str(EXERCISES), *sys.path]):
    solutions = importlib.import_module(f"{PART}.solutions")
tests, utils = solutions.tests, solutions.utils
MASTER = ROOT / "infrastructure" / "chapters" / "chapter8_automated_circuits" / "master_8_5.py"
BOS, HALF_LEN = 0, 20


@pytest.fixture(scope="module", autouse=True)
def _cpu_oracles():
    # Build the CPU fixture lazily. Leave any model already cached by the lesson untouched.
    make_model = tests._small_model.__wrapped__

    @cache
    def cpu_model():
        # Keep the fixture's random draws isolated from the rest of the suite.
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            with t.random.fork_rng(devices=[]):
                return make_model()
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tests, "DEVICE", t.device("cpu"))
        mp.setattr(tests, "_small_model", cpu_model)
        mp.setattr(solutions, "BOS", BOS, raising=False)
        yield


def _sample_tokens():
    return utils.repeated_random_tokens(BOS, (8,), HALF_LEN, t.Generator().manual_seed(0), "cpu")


def rejects(check, *args):
    with pytest.raises(AssertionError):
        check(*args)


# ---- 1: the tie ----


def _tie_preference(
    orders=(True, False),
    endings=(True, False),
    position=-1,
    sign=1,
    probabilities=False,
    first_prompt_only=False,
):
    def tie_preference(model_fn, parts):
        rows, out = t.arange(len(parts)), []
        for ends_with_x in endings:
            total = 0
            for b_first in orders:
                logits = model_fn(utils.tie_prompt(parts, b_first, ends_with_x))[:, position]
                logits = logits.softmax(-1) if probabilities else logits
                b, c = (parts.b[:1], parts.c[:1]) if first_prompt_only else (parts.b, parts.c)
                total = total + sign * (logits[rows, b] - logits[rows, c])
            out.append(total / len(orders))
        return t.stack(out)

    return tie_preference


@pytest.mark.parametrize(
    "wrong",
    [
        {"orders": (True,)},
        {"endings": (True, True)},
        {"endings": (False, True)},
        {"position": -2},
        {"sign": -1},
        {"probabilities": True},
        {"first_prompt_only": True},
    ],
    ids=str,
)
def test_tie_preference_rejects(wrong):
    rejects(tests.test_tie_preference, _tie_preference(**wrong), solutions.tie_break)


def test_tie_preference():
    tests.test_tie_preference(solutions.tie_preference, solutions.tie_break)
    tests.test_tie_preference(
        _tie_preference(orders=(False, True)), solutions.tie_break
    )  # the order of the loop doesn't matter
    for wrong in (
        lambda p: p[0] - p[1],
        lambda p: (p[1] - p[0]) / 2,
        lambda p: (p[0] + p[1]) / 2,
        lambda p: p[0],
        lambda p: ((p[0] - p[1]) / 2).mean(),
        lambda p: (p[0] - p[1]).abs() / 2,
    ):
        rejects(tests.test_tie_preference, solutions.tie_preference, wrong)


def test_cheapest_cheaters_on_the_tie_measure():
    """What a model without the mechanism scores: recency and token priors get 0. A model that reads the token two after an X, whether or
    not an A sits in between, gets full marks, so the tie alone doesn't show that the match on A matters (1️⃣ takes the A's away for that reason)."""
    parts = utils.random_tie_parts(64, BOS, t.Generator().manual_seed(5), "cpu")
    rows, vocab = t.arange(64), 10_000
    prior = 3 * t.randn(64, vocab, generator=t.Generator().manual_seed(6))

    def cheater(rule):
        def run(tokens):
            logits = t.zeros(*tokens.shape, vocab)
            logits[:, -1] = prior
            pos_b, pos_c = ((tokens == ids[:, None]).int().argmax(1) for ids in (parts.b, parts.c))
            for ids, own, other in [(parts.b, pos_b, pos_c), (parts.c, pos_c, pos_b)]:
                logits[rows, -1, ids] += 5.0 * rule(tokens, own, other)
            return logits

        return run

    def strength(rule):
        return solutions.tie_break(solutions.tie_preference(cheater(rule), parts)).mean().item()

    assert abs(strength(lambda tokens, own, other: own > other)) < 1e-4  # the latest follower wins
    assert abs(strength(lambda tokens, own, other: own < other)) < 1e-4  # the first one wins
    assert strength(
        lambda tokens, own, other: tokens[rows, own - 2] == tokens[:, -2]
    ) == pytest.approx(5.0)


# ---- 2: the toy ----


def _resample(kind):
    def resample_matching(x, feature, pool, generator):
        if kind == "ignores the feature":
            return pool[t.randint(0, len(pool), (len(x),), generator=generator)]
        if kind == "returns the input":
            return x.clone()
        if kind == "draws from x":
            return solutions.resample_matching(x, feature, x, generator)
        if kind == "ignores the generator":
            return solutions.resample_matching(
                x, feature, pool, t.Generator().manual_seed(int(t.randint(0, 10**9, (1,))))
            )
        out = x if kind == "writes into x" else x.clone()
        x_feat, pool_feat = feature(x), feature(pool)
        for value in x_feat.unique():
            candidates = (pool_feat == value).nonzero().flatten()
            if kind == "one donor per group":
                out[x_feat == value] = pool[
                    candidates[t.randint(0, len(candidates), (1,), generator=generator)]
                ]
            elif kind == "first match":
                out[x_feat == value] = pool[candidates[0]]
            elif kind == "keeps the marker column":
                rows = (x_feat == value).nonzero().flatten()
                out[rows, :2] = pool[
                    candidates[t.randint(0, len(candidates), (len(rows),), generator=generator)], :2
                ]
            else:
                rows = (x_feat == value).nonzero().flatten()
                out[rows] = pool[
                    candidates[t.randint(0, len(candidates), (len(rows),), generator=generator)]
                ]
        return out

    return resample_matching


def test_resample_matching():
    tests.test_resample_matching(solutions.resample_matching)

    def row_by_row(x, feature, pool, generator):  # slow, but right
        x_feat, pool_feat = feature(x), feature(pool)
        picks = [(pool_feat == value).nonzero().flatten() for value in x_feat]
        return t.stack([pool[c[t.randint(0, len(c), (1,), generator=generator)[0]]] for c in picks])

    tests.test_resample_matching(row_by_row)
    for kind in (
        "ignores the feature",
        "returns the input",
        "draws from x",
        "ignores the generator",
        "one donor per group",
        "first match",
        "keeps the marker column",
        "writes into x",
    ):
        rejects(tests.test_resample_matching, _resample(kind))


def test_loss_recovered():
    tests.test_loss_recovered(solutions.loss_recovered)
    for wrong in (
        lambda scrubbed, original, random: (scrubbed - original) / (random - original),
        lambda scrubbed, original, random: (random - scrubbed) / random,
        lambda scrubbed, original, random: original / scrubbed,
        lambda scrubbed, original, random: max(0.0, (random - scrubbed) / (random - original)),
        lambda scrubbed, original, random: min(1.0, (random - scrubbed) / (random - original)),
    ):
        rejects(tests.test_loss_recovered, wrong)


def test_toy_donors():
    x, draw = solutions.toy_x, solutions.resample
    good = {
        "d doesn't matter": (x, draw(solutions.NO_CONSTRAINT)),
        "s only via its parity": (draw(solutions.PARITY_OF_SUM), draw(solutions.NO_CONSTRAINT)),
        "s only via a": (draw(solutions.SAME_A), draw(solutions.NO_CONSTRAINT)),
        "d only via c": (x, draw(solutions.SAME_C)),
    }
    tests.test_toy_donors(good, x)
    wrong = [
        {"d doesn't matter": (x, x)},  # nothing resampled: the score is still 1.000
        {"d doesn't matter": good["d doesn't matter"][::-1]},
        {"s only via its parity": (x, good["s only via its parity"][1])},  # also scores 1.000
        {"s only via its parity": (good["s only via its parity"][0], x)},
        {"s only via its parity": (draw(solutions.PARITY_OF_A), good["s only via its parity"][1])},
        {"s only via a": (draw(solutions.PARITY_OF_A), good["s only via a"][1])},
        {"d only via c": (x, x)},
        {"d only via c": (x, draw(solutions.NO_CONSTRAINT))},
    ]
    for change in wrong:
        rejects(tests.test_toy_donors, {**good, **change}, x)
    rejects(
        tests.test_toy_donors,
        {name: donors for name, donors in good.items() if name != "d only via c"},
        x,
    )


def test_treeified_sum():
    tests.test_treeified_sum(solutions.treeified_sum)
    draw, nodes = solutions.resample_matching, solutions.toy_nodes

    def one_donor(x, a_feature, b_feature, pool, generator):
        return nodes(draw(x, lambda rows: 2 * a_feature(rows) + b_feature(rows), pool, generator))[
            "s"
        ]

    def same_draw_twice(x, a_feature, b_feature, pool, generator):
        seed = int(t.randint(0, 10**6, (1,), generator=generator))
        a, b = (
            nodes(
                draw(
                    x,
                    lambda rows: 2 * a_feature(rows) + b_feature(rows),
                    pool,
                    t.Generator().manual_seed(seed),
                )
            )
            for _ in range(2)
        )
        return a["a"] + b["b"]

    def swapped_features(x, a_feature, b_feature, pool, generator):
        return solutions.treeified_sum(x, b_feature, a_feature, pool, generator)

    def real_b(x, a_feature, b_feature, pool, generator):
        return nodes(draw(x, a_feature, pool, generator))["a"] + nodes(x)["b"]

    def ignores_b_feature(x, a_feature, b_feature, pool, generator):
        return solutions.treeified_sum(x, a_feature, solutions.NO_CONSTRAINT, pool, generator)

    def always_parities(x, a_feature, b_feature, pool, generator):
        return solutions.treeified_sum(
            x, lambda rows: rows[:, 0] % 2, lambda rows: rows[:, 1] % 2, pool, generator
        )

    for wrong in (
        one_donor,
        same_draw_twice,
        swapped_features,
        real_b,
        ignores_b_feature,
        always_parities,
    ):
        rejects(tests.test_treeified_sum, wrong)


# ---- 3: components ----


def test_layer0_outputs():
    model = tests._small_model()
    tests.test_layer0_outputs(solutions.layer0_outputs)

    def variant(change):
        def layer0_outputs(model, tokens):
            return change(solutions.layer0_outputs(model, tokens))

        return layer0_outputs

    wrong = {
        "no embedding": lambda out: {**out, "embed": out["embed"] * 0},
        "two heads exchanged": lambda out: {
            **out,
            "0.7": out["0.4"],
            "0.4": out["0.7"],
        },  # the sum is still right
        "bias inside a head": lambda out: {**out, "0.0": out["0.0"] + model.b_O[0] + 0.1},
        "extra key": lambda out: {**out, "b_O": model.b_O[0]},
        "flattened batch": lambda out: {
            name: value.reshape(-1, *value.shape[-2:]) for name, value in out.items()
        },
    }
    for change in wrong.values():
        rejects(tests.test_layer0_outputs, variant(change))


def test_head1_forward():
    attention, forward = solutions.head1_attention, solutions.head1_forward
    tests.test_head1_forward(attention, forward)

    def no_positions(model, head, q_in, k_in):
        pos = model.W_pos[: q_in.shape[1]]
        return attention(model, head, q_in - pos, k_in - pos)

    def unscaled(model, head, q_in, k_in):
        return (
            (attention(model, head, q_in, k_in) + 1e-30)
            .log()
            .mul(model.cfg.d_head**0.5)
            .softmax(-1)
        )

    for wrong in (
        no_positions,
        unscaled,
        lambda m, h, q, k: attention(m, h, k, q),
        lambda m, h, q, k: attention(m, h, q, q),
        lambda m, h, q, k: attention(m, 4, q, k),
        lambda m, h, q, k: attention(m, h, q, k).transpose(-1, -2),
    ):
        rejects(tests.test_head1_forward, wrong, forward)
    for wrong in (
        lambda m, h, q, k, v: forward(m, h, q, k, q),
        lambda m, h, q, k, v: forward(m, h, q, k, v + m.W_pos[: v.shape[1]]),
        lambda m, h, q, k, v: forward(m, h, q, k, v) + m.b_O[1],
        lambda m, h, q, k, v: forward(m, h, k, q, v),
    ):
        rejects(tests.test_head1_forward, attention, wrong)


def test_sender_restricted_input():
    right = solutions.sender_restricted_input
    tests.test_sender_restricted_input(right)
    everyone = ["embed", *(f"0.{h}" for h in range(12))]

    def one_donor_per_sender(model, tokens, senders, generator):
        if senders is None:
            return right(model, tokens, None, generator)
        out = model.b_O[0] + sum(solutions.layer0_outputs(model, tokens)[s] for s in senders)
        for sender in (s for s in everyone if s not in senders):
            donor = utils.repeated_random_tokens(BOS, tokens.shape[:-1], HALF_LEN, generator, "cpu")
            out = out + solutions.layer0_outputs(model, donor)[sender]
        return out

    for wrong in (
        lambda m, x, senders, g: right(
            m, x, None if senders is None else [s for s in everyone if s not in senders], g
        ),
        lambda m, x, senders, g: right(m, x, senders or [], g),
        lambda m, x, senders, g: right(
            m, x, senders or None, g
        ),  # `if not senders`: the empty list means nobody, not everybody
        lambda m, x, senders, g: right(m, x, senders, g) - m.b_O[0],
        one_donor_per_sender,
    ):
        rejects(tests.test_sender_restricted_input, wrong)


def test_scrubbed_logits():
    right, Claim = solutions.scrubbed_logits, solutions.Claim
    tests.test_scrubbed_logits(right, Claim)

    def with_claims(change):
        def scrubbed_logits(model, tokens, hypothesis, generator):
            return right(
                model,
                tokens,
                {key: change(key, value, hypothesis) for key, value in hypothesis.items()},
                generator,
            )

        return scrubbed_logits

    def swaps_q_and_k(model, tokens, hypothesis, generator):
        names = {"q": "k", "k": "q", "v": "v"}
        return right(
            model,
            tokens,
            {
                key if key == "logits" else (key[0], names[key[1]]): value
                for key, value in hypothesis.items()
            },
            generator,
        )

    def one_donor_for_both_layers(model, tokens, hypothesis, generator):
        donor = utils.repeated_random_tokens(BOS, tokens.shape[:-1], HALF_LEN, generator, "cpu")
        with patch.object(utils, "repeated_random_tokens", lambda *args: donor):
            return right(model, tokens, hypothesis, generator)

    def with_claimed_input(replacement):
        # This variant ignores the helper the student redefines for position claims.
        def scrubbed_logits(model, tokens, hypothesis, generator):
            with patch.object(solutions, "claimed_input", replacement):
                return right(model, tokens, hypothesis, generator)

        return scrubbed_logits

    def first_version(
        model, tokens, claim, generator
    ):  # what the notebook has when this test runs, before 4️⃣
        assert claim.offsets is None
        return solutions.sender_restricted_input(model, tokens, claim.senders, generator)

    with patch.object(solutions, "claimed_input", first_version):
        tests.test_scrubbed_logits(right, Claim)

    wrong = [
        with_claimed_input(
            lambda m, x, claim, g: solutions.sender_restricted_input(m, x, claim.senders, g)
        ),  # position claims do nothing
        lambda m, x, h, g: right(m, x, {}, g),
        lambda m, x, h, g: right(
            m, x, {"logits": h.get("logits", [])}, g
        ),  # forgets the claims about the heads' inputs
        lambda m, x, h, g: right(m, x, h or {"logits": ["embed"]}, g),
        lambda m, x, h, g: right(m, x, h, g) - m.b_O[1] @ m.W_U,
        lambda m, x, h, g: right(m, x, h, g)[:, -1:],
        with_claims(
            lambda key, value, h: value if key == "logits" else h.get((4, key[1]), value)
        ),  # 1.4's claims for both heads
        with_claims(
            lambda key, value, h: [s for s in value if s != "0.3"] if key == "logits" else value
        ),
        swaps_q_and_k,
        one_donor_for_both_layers,
    ]
    for variant in wrong:
        rejects(tests.test_scrubbed_logits, variant, Claim)


def test_single_claim_results():
    good = {
        "q reads only the embedding": (0.39, 0.004),
        "k reads only head 0.7": (0.47, 0.005),
        "v reads only the embedding": (0.81, 0.004),
    }
    tests.test_single_claim_results(good, 0.94)
    q, k, v = good
    for wrong in (
        {**good, q: good[v], v: good[q]},
        {**good, q: good[k], k: good[q]},
        {**good, k: good[v], v: good[k]},
        {q: good[q], v: good[v]},
        {name: (0.33, 0.004) for name in good},
        {name: (0.94, 0.004) for name in good},
    ):
        rejects(tests.test_single_claim_results, wrong, 0.94)


# ---- 4: what the heads read ----


def _pasted(tokens, offsets, bos, half_len, generator):
    """The tempting version: paste the claimed tokens into a repeated sequence, which breaks the repetition."""
    batch, seq = tokens.shape
    out = utils.repeated_random_tokens(bos, (seq, batch), half_len, generator, tokens.device)
    for j in range(seq):
        for d in offsets:
            if j - d >= 0:
                out[j, :, j - d] = tokens[:, j - d]
    return out


def test_per_position_resample():
    right = solutions.per_position_resample
    tests.test_per_position_resample(right)

    def pasted_with_twin(tokens, offsets, bos, half_len, generator):  # another right way to do it
        out = _pasted(tokens, offsets, bos, half_len, generator)
        for j in range(len(out)):
            for d in offsets:
                p = j - d
                if p >= 1:
                    out[j, :, p + half_len if p <= half_len else p - half_len] = tokens[:, p]
        return out

    tests.test_per_position_resample(pasted_with_twin)

    def same_fresh_sample(tokens, offsets, bos, half_len, generator):
        fresh, seq = (
            utils.repeated_random_tokens(bos, (len(tokens),), half_len, generator, "cpu"),
            tokens.shape[1],
        )

        def with_donor(bos, shape, *rest):
            return fresh.expand(seq, -1, -1).clone()

        with patch.object(utils, "repeated_random_tokens", with_donor):
            return right(tokens, offsets, bos, half_len, generator)

    def looks_ahead(tokens, offsets, bos, half_len, generator):
        out = right(tokens, [], bos, half_len, generator)
        for j in range(len(out)):
            for p in (j + d for d in offsets if 1 <= j + d < tokens.shape[1]):
                first = (p - 1) % half_len + 1
                out[j, :, first] = out[j, :, first + half_len] = tokens[:, p]
        return out

    for wrong in (
        _pasted,
        same_fresh_sample,
        looks_ahead,
        lambda x, offsets, bos, n, g: right(x, offsets[:1], bos, n, g),
        lambda x, offsets, bos, n, g: right(
            x, list(range(max(offsets) + 1)), bos, n, g
        ),  # every token up to the largest offset
        lambda x, offsets, bos, n, g: x[None].repeat(x.shape[1], 1, 1),
        lambda x, offsets, bos, n, g: utils.repeated_random_tokens(
            bos, (x.shape[1], len(x)), n, g, "cpu"
        ),
        lambda x, offsets, bos, n, g: right(x, offsets, bos, n, g).transpose(0, 1),
    ):
        rejects(tests.test_per_position_resample, wrong)


def test_conditional_sampler_has_no_unrepeated_donors():
    """The review's finding: pasting tokens leaves no repeated donor at all. The solution's donors are all repeated."""
    tokens = _sample_tokens()
    for offsets in ([0], [1, 2, 3]):
        repeated = lambda donors: (
            (donors[1:, :, 1 : HALF_LEN + 1] == donors[1:, :, HALF_LEN + 1 :]).all(-1).float()
        )
        generator = t.Generator().manual_seed(1)
        assert (
            repeated(
                solutions.per_position_resample(tokens, offsets, BOS, HALF_LEN, generator)
            ).min()
            == 1
        )
        assert (
            repeated(_pasted(tokens, offsets, BOS, HALF_LEN, generator))[max(offsets) :].max() == 0
        )


def test_claimed_input():
    Claim = solutions.Claim
    tests.test_claimed_input(solutions.claimed_input, Claim)
    positions = t.arange(2 * HALF_LEN + 1)

    def variant(
        offsets=lambda o: o,
        senders=lambda s: s,
        pick=lambda inputs: inputs[positions, :, positions].transpose(0, 1),
        sampler=None,
    ):
        def claimed_input(model, tokens, claim, generator):
            if claim.offsets is None:
                return solutions.sender_restricted_input(
                    model, tokens, senders(claim.senders), generator
                )
            copies = (sampler or solutions.per_position_resample)(
                tokens, offsets(claim.offsets), BOS, HALF_LEN, generator
            )
            return pick(
                solutions.sender_restricted_input(model, copies, senders(claim.senders), generator)
            )

        return claimed_input

    for wrong in (
        lambda m, x, claim, g: solutions.sender_restricted_input(m, x, claim.senders, g),
        variant(senders=lambda s: None),
        variant(offsets=lambda o: o[:1]),
        variant(pick=lambda inputs: inputs[positions.flip(0), :, positions].transpose(0, 1)),
        variant(pick=lambda inputs: inputs[-1]),
        variant(pick=lambda inputs: inputs[positions, :, positions]),
        variant(sampler=_pasted),
    ):
        rejects(tests.test_claimed_input, wrong, Claim)
    assert Claim().senders is None and Claim().offsets is None


def test_refined_results():
    good = {
        "k=[0,1]": 0.56,
        "k=[1,2]": 0.80,
        "k=[1,2,3]": 0.87,
        "q=[0,1]": 0.84,
        "q=[0,1,2]": 0.91,
        "refined": 0.87,
        "refined+": 0.92,
        "control: k=[5]": 0.12,
        "control: v=[1]": 0.05,
    }
    pairs = lambda values: {name: (value, 0.005) for name, value in values.items()}
    Claim = solutions.Claim

    def hypothesis(**claims):
        return {"logits": ["embed", "1.4", "1.10"]} | {
            (head, side): claims.get(side, Claim()) for head in (4, 10) for side in "qkv"
        }

    ours = hypothesis(q=Claim(offsets=[0, 1, 2]), k=Claim(offsets=[1, 2, 3]), v=Claim(offsets=[0]))
    plus = hypothesis(
        q=Claim(offsets=[0, 1, 2, 3]), k=Claim(offsets=[0, 1, 2, 3, 4]), v=Claim(offsets=[0])
    )
    tests.test_refined_results(pairs(good), 0.94, ours, plus)
    tests.test_refined_results(
        pairs({**good, "refined": 0.80}),
        0.94,
        hypothesis(q=Claim(offsets=[0, 1]), k=Claim(offsets=[1, 2]), v=Claim(offsets=[0])),
        ours,
    )
    for name in good:  # the ladder plots all of them, so none is optional
        rejects(
            tests.test_refined_results,
            pairs({k: v for k, v in good.items() if k != name}),
            0.94,
            ours,
            plus,
        )
    for change in (
        {"control: k=[5]": 0.9},
        {"control: v=[1]": 0.9},
        {"refined": 0.5},
        {"refined+": 0.4},
        {"k=[0,1]": 0.80, "k=[1,2]": 0.56},
        {"q=[0,1]": 0.91, "q=[0,1,2]": 0.84},
        {"k=[1,2,3]": 0.6},
        {"refined": 1.1},
        {"refined": 0.92, "refined+": 0.87},
    ):
        rejects(tests.test_refined_results, pairs({**good, **change}), 0.94, ours, plus)
    everything = Claim(offsets=list(range(41)))
    for vague in (
        {},
        hypothesis(),
        hypothesis(q=Claim(offsets=[0])),
        hypothesis(q=everything, k=everything, v=everything),
    ):  # scores well, claims nothing
        rejects(tests.test_refined_results, pairs(good), 0.94, vague, plus)
        rejects(tests.test_refined_results, pairs(good), 0.94, ours, vague)


# ---- 5: which head breaks the tie ----


def test_patched_run():
    model = tests._small_model()
    right = solutions.patched_run
    tests.test_patched_run(right)

    def edited(change):
        def patched_run(model, tokens, q_donors=None, k_donors=None):
            return change(tokens, q_donors or {}, k_donors or {})

        return patched_run

    def also_patches_values(tokens, q_donors, k_donors):
        original = solutions.head1_forward
        with patch.object(
            solutions,
            "head1_forward",
            lambda m, head, q_in, k_in, v_in: original(m, head, q_in, k_in, k_in),
        ):
            return right(model, tokens, q_donors, k_donors)

    def one_head_only(tokens, q_donors, k_donors):
        logits, _ = right(model, tokens, q_donors, k_donors)
        with patch.object(solutions, "INDUCTION", [4]):
            return logits, right(model, tokens, q_donors, k_donors)[1]

    for change in (
        lambda x, q, k: right(model, x),
        lambda x, q, k: right(model, x, k, q),
        lambda x, q, k: right(model, x, {**q, **k}, {**q, **k}),
        lambda x, q, k: right(model, x, dict(list(q.items())[:1]), k),
        lambda x, q, k: right(
            model, x, q, {sender: next(iter({**q, **k}.values())) for sender in k}
        ),  # one donor for everything
        lambda x, q, k: right(
            model, x, q, {sender: q.get(sender, donor) for sender, donor in k.items()}
        ),  # the queries' donor wins
        lambda x, q, k: right(
            model, x, q, {sender: next(iter(k.values())) for sender in k}
        ),  # one donor for all the senders of a side
        lambda x, q, k: right(model, next(iter({**q, **k}.values()), x)),  # runs the donor instead
        also_patches_values,
        one_head_only,
    ):
        rejects(tests.test_patched_run, edited(change))


def _with_unrelated(pick, model, parts, senders, side, donor):
    """tie_experiment with its own choice of the "unrelated" prompt."""
    if donor != "unrelated":
        return solutions.tie_experiment(model, parts, senders, side, donor)
    original = solutions.patched_run

    def patched_run(model, tokens, **donors):
        return original(
            model,
            tokens,
            **{
                name: {sender: pick(tokens) for sender in chosen} for name, chosen in donors.items()
            },
        )

    with patch.object(solutions, "patched_run", patched_run):
        return solutions.tie_experiment(model, parts, senders, side, donor)


def test_unrelated_donor_as_the_table_words_it():
    """The page says: the previous prompt of the batch (the first one gets the last)."""
    assert "the previous prompt of the batch (the first one gets the last)" in MASTER.read_text()
    tests.test_tie_experiment(
        lambda *args: _with_unrelated(lambda tokens: tokens[t.arange(len(tokens)) - 1], *args)
    )


def test_find_and_choose():
    g = t.Generator().manual_seed(0)
    runs = {
        name: {
            "right": t.rand(8, generator=g) / 2,
            "wrong": t.rand(8, generator=g) / 2,
            "preference": t.randn(8, generator=g),
        }
        for name in "abc"
    }
    measure = lambda rule, names="abc": {name: rule(runs[name]) for name in names}
    find, choose = (
        measure(lambda r: r["right"] + r["wrong"]),
        measure(lambda r: r["right"] - r["wrong"]),
    )
    tests.test_find_and_choose(find, choose, runs)
    for wrong_find, wrong_choose in [
        (choose, find),
        ({}, {}),
        (find, measure(lambda r: r["wrong"] - r["right"])),
        (find, measure(lambda r: (r["right"] - r["wrong"]).abs())),
        (find, measure(lambda r: (r["right"] - r["wrong"]) / (r["right"] + r["wrong"]))),
        (find, measure(lambda r: r["preference"])),
        (find, measure(lambda r: (r["right"] - r["wrong"]).mean())),
        (measure(lambda r: (r["right"] + r["wrong"]) / 2), choose),
        (measure(lambda r: r["right"] + r["wrong"], "ab"), choose),
    ]:
        rejects(tests.test_find_and_choose, wrong_find, wrong_choose, runs)


def test_tie_experiment():
    right = solutions.tie_experiment
    tests.test_tie_experiment(right)

    def with_prompt(change):
        """tie_experiment with a tie_prompt / follower_positions that was called wrongly."""

        def tie_experiment(model, parts, senders, side, donor):
            original = utils.tie_prompt
            with patch.object(
                utils,
                "tie_prompt",
                lambda parts, b_first, ends_with_x: change(original, parts, b_first, ends_with_x),
            ):
                return right(model, parts, senders, side, donor)

        return tie_experiment

    def with_donor(change):
        return lambda model, parts, senders, side, donor: right(
            model, parts, senders, *change(side, donor)
        )

    def edited(change):
        return lambda model, parts, senders, side, donor: change(
            right(model, parts, senders, side, donor)
        )

    def distance_one_only(model, parts, senders, side, donor):
        original = utils.follower_positions
        shift = parts.distance - 1 if donor in ("swap", "filler") and side == "k" else 0
        with patch.object(
            utils,
            "follower_positions",
            lambda parts, b_first: tuple(p + shift for p in original(parts, b_first)),
        ):
            return right(model, parts, senders, side, donor)

    wrong = {
        "ignores the donor": with_donor(lambda side, donor: (side, "none")),
        "swaps where the control should be": with_donor(
            lambda side, donor: (side, "swap" if donor == "filler" else donor)
        ),
        "always the keys": with_donor(lambda side, donor: ("k", donor)),
        "only one ending": with_prompt(
            lambda f, parts, b_first, ends_with_x: f(parts, b_first, True)
        ),
        "right and wrong exchanged": edited(
            lambda r: {"preference": r["preference"], "right": r["wrong"], "wrong": r["right"]}
        ),
        "a sum instead of an average": edited(
            lambda r: {name: 4 * value for name, value in r.items()}
        ),
        "averaged over prompts": edited(
            lambda r: {name: value.mean() for name, value in r.items()}
        ),
        "unsigned preference": edited(lambda r: {**r, "preference": -r["preference"]}),
        "positions of distance 1": distance_one_only,
        "unrelated is the next row": lambda *args: _with_unrelated(
            lambda tokens: tokens.roll(-1, dims=0), *args
        ),
    }
    for variant in wrong.values():
        rejects(tests.test_tie_experiment, variant)


def test_tie_prompts_differ_only_where_they_should():
    for distance in (1, 2, 4):
        parts = utils.random_tie_parts(
            5, BOS, t.Generator().manual_seed(distance), "cpu", distance=distance
        )
        rows = t.arange(5)
        for b_first in (True, False):
            tokens = utils.tie_prompt(parts, b_first, True)
            b, c = utils.follower_positions(parts, b_first)
            assert (tokens[rows, b] == parts.b).all() and (tokens[rows, c] == parts.c).all()
            assert (
                (tokens[rows, b - 1] == parts.a).all()
                and (tokens[rows, c - 1] == parts.a).all()
                and (tokens[:, -1] == parts.a).all()
            )
            assert (tokens[rows, b - 1 - distance] == parts.x).all() and (
                tokens[rows, c - 1 - distance] == parts.y
            ).all()
            other = utils.tie_prompt(parts, b_first, False)
            assert (tokens != other).nonzero()[:, 1].unique().tolist() == [
                tokens.shape[1] - 1 - distance
            ]
            assert len(utils.tie_labels(parts, b_first, True)) == tokens.shape[1]


# ---- 6: past the average ----


def test_per_position_loss():
    tests.test_per_position_loss(solutions.per_position_loss)
    pos = solutions.POS

    def variant(start=0, reduce=lambda loss: loss.mean(0)):
        def per_position_loss(logits, tokens):
            logprobs = logits[:, pos].log_softmax(-1)
            return reduce(
                -logprobs.gather(-1, tokens[:, pos.start + 1 + start : pos.stop + 1 + start, None])[
                    ..., 0
                ]
            )

        return per_position_loss

    for wrong in (
        variant(start=-1),
        variant(reduce=lambda loss: loss.mean()),
        variant(reduce=lambda loss: loss[0]),
        variant(reduce=lambda loss: loss.sum(0)),
        variant(reduce=lambda loss: loss.mean(1)),
        variant(reduce=lambda loss: -loss.mean(0)),
    ):
        rejects(tests.test_per_position_loss, wrong)


def test_checks_dont_need_an_exact_mean(monkeypatch):
    """On CUDA the float32 mean of a tensor of ones can be 0.99999994. A check like `mean == 1` then fails a right solution."""
    exact = t.Tensor.mean
    monkeypatch.setattr(
        t.Tensor, "mean", lambda self, *args, **kwargs: exact(self, *args, **kwargs) * (1 - 6e-8)
    )
    assert t.ones(1000).mean() != 1
    tests.test_per_position_resample(solutions.per_position_resample)
    x, draw = solutions.toy_x, solutions.resample
    tests.test_toy_donors(
        {
            "d doesn't matter": (x, draw(solutions.NO_CONSTRAINT)),
            "s only via its parity": (draw(solutions.PARITY_OF_SUM), draw(solutions.NO_CONSTRAINT)),
            "s only via a": (draw(solutions.SAME_A), draw(solutions.NO_CONSTRAINT)),
            "d only via c": (x, draw(solutions.SAME_C)),
        },
        x,
    )


# ---- try it yourself ----


@pytest.mark.parametrize(
    "distance, gap, senders, side, donor",
    [
        (3, 4, ["0.4"], "k", "swap"),
        (3, 4, ["0.10"], "k", "swap"),
        (1, 12, ["0.4"], "k", "swap"),
        (1, 4, ["0.7", "0.4"], "q", "swap"),
        (3, 12, ["0.7", "0.4"], "q", "filler"),
        (3, 4, ["0.4"], "k", "filler"),
    ],
)
def test_suggested_ties_run(distance, gap, senders, side, donor):
    parts = utils.random_tie_parts(
        4, BOS, t.Generator().manual_seed(500), "cpu", distance=distance, gap=gap
    )
    result = solutions.tie_experiment(
        tests._small_model(), parts, senders=senders, side=side, donor=donor
    )
    assert all(
        result[name].shape == (4,) and result[name].isfinite().all()
        for name in ("preference", "right", "wrong")
    )


def test_suggested_hypotheses_run():
    model = tests._small_model()
    Claim, hypothesis = solutions.Claim, {"logits": ["embed", "1.4", "1.10"]}
    for claims in (
        {
            (4, "q"): Claim(offsets=[0]),
            (10, "q"): Claim(offsets=[0, 1, 2]),
        },  # a different claim for each head
        {
            (head, "k"): Claim(senders=["0.4", "0.7"], offsets=[1, 2, 3]) for head in (4, 10)
        },  # senders and positions together
    ):
        logits = solutions.scrubbed_logits(
            model, _sample_tokens()[:2], {**hypothesis, **claims}, t.Generator().manual_seed(0)
        )
        assert logits.shape == (2, 2 * HALF_LEN + 1, model.cfg.d_vocab) and logits.isfinite().all()


# ---- the page ----


def test_later_cells_only_use_names_the_learner_has():
    """Run on the learner's notebook: a name that a solution happens to define, and no exercise asks for, would be a NameError later."""
    notebook = json.loads(
        next(
            (ROOT / "chapter8_automated_circuits" / "exercises" / "part5_causal_scrubbing").glob(
                "8.5*exercises*.ipynb"
            )
        ).read_text()
    )
    code = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    tree = ast.parse(
        "\n".join(line for line in code.split("\n") if not line.startswith(("%", "!")))
    )
    defined = set(dir(builtins)) | {"__file__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.alias):
            defined.add((node.asname or node.name).split(".")[0])
    missing = {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id not in defined
    }
    assert not missing, f"used but never defined on the learner's page: {sorted(missing)}"


def test_no_prediction_is_answered_before_it_is_asked():
    """The introduction and the objectives hold no results: every score, share or verdict appears after its question."""
    text = MASTER.read_text()
    opening = text[: text.index("## Setup code")]
    opening = re.sub(r"\[\d+(\.\d+)+\]", "", opening)  # links to other sections
    numbers = [
        n
        for n in re.findall(r"\b\d+\.\d+\b", opening)
        if n not in {"0.4", "0.7", "1.4", "1.10", "0.2", "3.0"}
    ]  # head names, download size
    assert not numbers, f"result numbers in the opening: {numbers}"
