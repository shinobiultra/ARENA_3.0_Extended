"""Tests for [6.4] Transcoders and Attribution Graphs."""

from __future__ import annotations

from collections.abc import Callable

import torch as t


def _solutions():
    from chapter6_sparse_feature_methods.exercises.part4_transcoders import solutions

    return solutions


def _fn(provided: Callable | None, name: str) -> Callable:
    return provided if provided is not None else getattr(_solutions(), name)


def _organism_and_input():
    solutions = _solutions()
    return solutions.make_toy_organism(), solutions.make_toy_input("red", "square")


def test_encoder_decoder_and_forward_recover_exact_mlp(
    encode: Callable | None = None,
    decode: Callable | None = None,
    transcoder_forward: Callable | None = None,
) -> None:
    encode = _fn(encode, "encode")
    decode = _fn(decode, "decode")
    transcoder_forward = _fn(transcoder_forward, "transcoder_forward")
    organism, inputs = _organism_and_input()
    pre_acts, feature_acts = encode(inputs, organism.encoder_weight, organism.encoder_bias)
    t.testing.assert_close(
        pre_acts,
        t.tensor([0.5, -0.5, 0.5, -0.5, 0.5, -1.5]),
        msg="The red-square pre-activations should include red, square, and conjunction detectors.",
    )
    t.testing.assert_close(
        feature_acts,
        t.tensor([0.5, 0.0, 0.5, 0.0, 0.5, 0.0]),
        msg="ReLU should retain exactly the three active red-square features.",
    )
    expected_reconstruction = t.tensor([1.35, -0.25, 0.10])
    t.testing.assert_close(
        decode(feature_acts, organism.decoder_weight, organism.decoder_bias),
        expected_reconstruction,
        msg="The decoder should reconstruct the exact MLP output [1.35, -0.25, 0.10].",
    )
    output = transcoder_forward(
        inputs,
        organism.encoder_weight,
        organism.decoder_weight,
        encoder_bias=organism.encoder_bias,
        decoder_bias=organism.decoder_bias,
    )
    t.testing.assert_close(
        output.reconstructed_activations,
        expected_reconstruction,
        msg="The composed transcoder should exactly match the hand-computed MLP replacement.",
    )
    print("All tests in `test_encoder_decoder_and_forward_recover_exact_mlp` passed!")


def test_feature_edge_attributions_are_exact_and_conserved(
    transcoder_forward: Callable | None = None,
    feature_edge_attributions: Callable | None = None,
) -> None:
    transcoder_forward = _fn(transcoder_forward, "transcoder_forward")
    feature_edge_attributions = _fn(feature_edge_attributions, "feature_edge_attributions")
    organism, inputs = _organism_and_input()
    output = transcoder_forward(
        inputs,
        organism.encoder_weight,
        organism.decoder_weight,
        encoder_bias=organism.encoder_bias,
        decoder_bias=organism.decoder_bias,
    )
    attributions = feature_edge_attributions(
        inputs,
        output.pre_acts,
        output.feature_acts,
        organism.encoder_weight,
        organism.encoder_bias,
        organism.decoder_weight,
        organism.readout,
    )
    expected_edges = t.zeros(5, 6)
    expected_edges[0, 0] = 0.4
    expected_edges[0, 4] = 2.5
    expected_edges[2, 2] = 0.3
    expected_edges[2, 4] = 2.5
    expected_edges[4, 0] = -0.2
    expected_edges[4, 2] = -0.15
    expected_edges[4, 4] = -3.75
    t.testing.assert_close(
        attributions.input_to_feature,
        expected_edges,
        msg="Signed source-to-feature paths should match the exact gated linear calculation.",
    )
    t.testing.assert_close(
        attributions.feature_to_score,
        t.tensor([0.20, 0.0, 0.15, 0.0, 1.25, 0.0]),
        msg="Feature-to-score contributions should sum to the warm-minus-cool score of 1.6.",
    )
    t.testing.assert_close(
        attributions.input_to_feature.sum(dim=0),
        attributions.feature_to_score,
        msg="Incoming path attribution must equal each active feature's outgoing score contribution.",
    )
    print("All tests in `test_feature_edge_attributions_are_exact_and_conserved` passed!")


def test_graph_extraction_recovers_known_ground_truth(
    extract_attribution_graph: Callable | None = None,
) -> None:
    extract_attribution_graph = _fn(extract_attribution_graph, "extract_attribution_graph")
    input_edges = t.zeros(5, 6)
    input_edges[0, 0] = 0.4
    input_edges[0, 4] = 2.5
    input_edges[2, 2] = 0.3
    input_edges[2, 4] = 2.5
    input_edges[4, 0] = -0.2
    input_edges[4, 2] = -0.15
    input_edges[4, 4] = -3.75
    feature_edges = t.tensor([0.20, 0.0, 0.15, 0.0, 1.25, 0.0])
    graph = extract_attribution_graph(input_edges, feature_edges, top_k_features=3)
    assert graph.feature_ids == (4, 0, 2), (
        "The graph should rank red_square, red, then square by absolute score contribution."
    )
    assert len(graph.edges) == 10, "The exact graph has seven input/bias edges and three feature-to-score edges."
    edge_keys = {(edge.source_type, edge.source_id, edge.target_type, edge.target_id) for edge in graph.edges}
    assert ("bias", 0, "feature", 4) in edge_keys, (
        "The inhibitory encoder-bias edge is part of the exact conjunction computation."
    )
    assert ("feature", 4, "score", 0) in edge_keys, "The red-square feature must connect to the target score."
    negative = extract_attribution_graph(-input_edges, -feature_edges, top_k_features=3)
    assert negative.feature_ids == (4, 0, 2), (
        "Rank by absolute contribution: pushing the score down by 1.25 matters as much as pushing it up."
    )
    assert any(edge.weight > 0 for edge in negative.edges), "Edges keep their sign, whatever their direction."
    print("All tests in `test_graph_extraction_recovers_known_ground_truth` passed!")


def _red_square_edges(edge_class):
    """The ten edges of the red-square graph, written out by hand: (source type, id, target type, id, weight)."""
    spec = [
        ("input", 0, "feature", 0, 0.4),
        ("bias", 0, "feature", 0, -0.2),
        ("feature", 0, "score", 0, 0.2),
        ("input", 2, "feature", 2, 0.3),
        ("bias", 0, "feature", 2, -0.15),
        ("feature", 2, "score", 0, 0.15),
        ("input", 0, "feature", 4, 2.5),
        ("input", 2, "feature", 4, 2.5),
        ("bias", 0, "feature", 4, -3.75),
        ("feature", 4, "score", 0, 1.25),
    ]
    return [edge_class(*row) for row in spec]


def test_edge_conservation_score(edge_conservation_score: Callable | None = None) -> None:
    edge_conservation_score = _fn(edge_conservation_score, "edge_conservation_score")
    edge_class = _solutions().AttributionEdge
    edges = _red_square_edges(edge_class)
    assert abs(edge_conservation_score(edges, 6) - 1.0) < 1e-6, (
        "The exact graph conserves every feature's incoming and outgoing attribution, so it should score 1."
    )
    # move every incoming edge to the next feature: same edges, same weights, wrong topology
    shuffled = [
        edge_class(
            e.source_type,
            e.source_id,
            e.target_type,
            (e.target_id + 1) % 6 if e.target_type == "feature" else e.target_id,
            e.weight,
        )
        for e in edges
    ]
    assert edge_conservation_score(shuffled, 6) == 0.0, (
        "Shuffled incoming targets keep the total but break every feature's balance, so the score should be 0. "
        "Compare incoming and outgoing feature by feature, not in total."
    )
    without_red_bias = [e for e in edges if not (e.source_type == "bias" and e.target_id == 0)]
    assert abs(edge_conservation_score(without_red_bias, 6) - (1 - 0.2 / 1.6)) < 1e-6, (
        "Dropping the -0.2 bias edge into `red` leaves a residual of 0.2 out of a total outgoing weight of 1.6."
    )
    without_conjunction_bias = [e for e in edges if not (e.source_type == "bias" and e.target_id == 4)]
    assert edge_conservation_score(without_conjunction_bias, 6) == 0.0, (
        "A residual larger than the total outgoing weight should be floored at a score of 0, not go negative."
    )
    print("All tests in `test_edge_conservation_score` passed!")


def test_causal_validate_graph(causal_validate_graph: Callable | None = None) -> None:
    causal_validate_graph = _fn(causal_validate_graph, "causal_validate_graph")
    organism, _ = _organism_and_input()
    feature_acts = t.tensor([0.5, 0.0, 0.5, 0.0, 0.5, 0.0])
    args = (feature_acts, organism.decoder_weight, organism.decoder_bias, organism.readout)
    everything = causal_validate_graph(*args, [4, 0, 2])
    assert abs(everything.clean_score - 1.6) < 1e-6 and abs(everything.zero_score) < 1e-6, (
        "The clean score of the red square is 1.60 and the all-zero score is 0 here."
    )
    assert abs(everything.faithfulness - 1.0) < 1e-6 and abs(everything.normalized_damage - 1.0) < 1e-6, (
        "Keeping all three active features reproduces the score, and ablating them removes all of it."
    )
    only_conjunction = causal_validate_graph(*args, [4])
    assert abs(only_conjunction.retained_score - 1.25) < 1e-6 and abs(only_conjunction.ablated_score - 0.35) < 1e-6, (
        "Keeping only red_square leaves 1.25, ablating only red_square leaves 1.60 - 1.25 = 0.35."
    )
    assert (
        abs(only_conjunction.faithfulness - 0.78125) < 1e-6 and abs(only_conjunction.normalized_damage - 0.78125) < 1e-6
    )
    inactive = causal_validate_graph(*args, [3, 1])
    assert abs(inactive.faithfulness) < 1e-6 and abs(inactive.normalized_damage) < 1e-6, (
        "Inactive features change nothing: keeping them recovers none of the score, ablating them loses none."
    )
    # a decoder bias moves the zero point: faithfulness is measured against clean minus zero, not clean alone
    biased = causal_validate_graph(
        feature_acts, organism.decoder_weight, t.tensor([0.5, -0.25, 0.0]), organism.readout, [4]
    )
    assert abs(biased.zero_score - 0.75) < 1e-6 and abs(biased.clean_score - 2.35) < 1e-6, (
        "The decoder bias counts in every score."
    )
    assert abs(biased.faithfulness - (1 - abs(2.35 - 2.0) / 1.6)) < 1e-6, (
        "Normalise by the gap between the clean score and the all-zero score, not by the clean score."
    )
    print("All tests in `test_causal_validate_graph` passed!")


def test_transcoder_forward(Transcoder: type | None = None) -> None:
    Transcoder = _fn(Transcoder, "Transcoder")
    generator = t.Generator().manual_seed(0)
    x = t.randn(6, 4, generator=generator)
    for skip in (False, True):
        tc = Transcoder(4, 3, 5, skip=skip, k=2).eval()
        with t.no_grad():
            tc.b_enc.copy_(t.randn(5, generator=generator))
            tc.b_dec.copy_(t.randn(3, generator=generator))
            tc.W_dec.copy_(t.randn(5, 3, generator=generator))
            if skip:
                tc.W_skip.copy_(t.randn(4, 3, generator=generator))
            tc.threshold.zero_()  # at evaluation, a zero threshold makes the encoder a plain ReLU
            pre = x @ tc.W_enc + tc.b_enc
            expected = t.relu(pre) @ tc.W_dec + tc.b_dec + (x @ tc.W_skip if skip else 0)
            step = tc(x)
        t.testing.assert_close(step.pre_acts, pre, msg="pre_acts should be the encoder's output before the ReLU.")
        t.testing.assert_close(step.acts, t.relu(pre), msg="acts should be the sparse feature activations.")
        t.testing.assert_close(
            step.reconstruction,
            expected,
            msg="The reconstruction is acts @ W_dec + b_dec"
            + (", plus x @ W_skip for a skip transcoder." if skip else "."),
        )
    tc = Transcoder(4, 3, 5, skip=True, k=2).eval()
    with t.no_grad():
        tc.W_skip.copy_(t.randn(4, 3, generator=generator))
        tc.b_enc.fill_(-1e6)  # no feature can fire
        tc.b_dec.zero_()
        step = tc(x)
    assert step.acts.abs().sum() == 0, "With a hugely negative encoder bias no feature should be active."
    t.testing.assert_close(
        step.reconstruction, x @ tc.W_skip, msg="With zero features, a skip transcoder outputs W_skip x."
    )
    print("All tests in `test_transcoder_forward` passed!")


def test_transcoder_loss(transcoder_loss: Callable | None = None) -> None:
    transcoder_loss = _fn(transcoder_loss, "transcoder_loss")
    generator = t.Generator().manual_seed(1)
    target = 5.0 + t.randn(50, 4, generator=generator)  # a large average, like an MLP's output
    mean = target.mean(dim=0, keepdim=True).expand_as(target)
    assert abs(float(transcoder_loss(target.clone(), target))) < 1e-6, "A perfect reconstruction should score 0."
    assert abs(float(transcoder_loss(mean, target)) - 1.0) < 1e-5, (
        "Predicting the mean output explains none of the variance, so the loss should be 1."
    )
    noisy = target + 0.5 * t.randn(50, 4, generator=generator)
    expected = ((noisy - target) ** 2).sum() / ((target - target.mean(0)) ** 2).sum()
    t.testing.assert_close(
        transcoder_loss(noisy, target), expected, msg="The loss is the squared error over the target's variance."
    )
    print("All tests in `test_transcoder_loss` passed!")


def _tiny_model():
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    config = HookedTransformerConfig(
        n_layers=3,
        d_model=16,
        d_head=4,
        n_heads=4,
        d_mlp=32,
        d_vocab=50,
        n_ctx=12,
        act_fn="relu",
        normalization_type="LN",
        seed=0,
        device="cpu",
    )
    model = HookedTransformer(config)
    model.requires_grad_(False)
    return model


def _reference_losses(model, tokens, layer, replace, ablate_to):
    """Clean, ablated and spliced loss, from the logits and a hand-written cross-entropy."""
    names = (f"blocks.{layer}.ln2.hook_normalized", f"blocks.{layer}.hook_mlp_out")

    def loss(hooks):
        logits = model.run_with_hooks(tokens, fwd_hooks=hooks)
        return t.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1)
        ).item()

    store = {}
    clean = loss([])
    zero = loss(
        [(names[1], lambda act, hook: t.cat([act[:, :1], ablate_to.expand(act.shape[0], act.shape[1] - 1, -1)], dim=1))]
    )
    spliced = loss(
        [
            (names[0], lambda act, hook: store.update(x=act)),
            (names[1], lambda act, hook: t.cat([act[:, :1], replace(store["x"], act)[:, 1:]], dim=1)),
        ]
    )
    return clean, zero, spliced


def test_splice_mlp(splice_mlp: Callable | None = None) -> None:
    splice_mlp = _fn(splice_mlp, "splice_mlp")
    from collections import namedtuple

    Step = namedtuple("Step", ["reconstruction"])
    model = _tiny_model()
    generator = t.Generator().manual_seed(3)
    tokens = t.randint(0, 50, (6, 12), generator=generator)
    layer = 1
    ablate_to = t.randn(16, generator=generator)
    linear = t.randn(16, 16, generator=generator)

    exact_mlp = lambda x: Step(model.blocks[layer].mlp(x.contiguous()))  # noqa: E731  (the MLP on its own input)
    result = splice_mlp(model, layer, exact_mlp, tokens, reads="input", ablate_to=ablate_to, batch_size=3)
    assert abs(result.recovered - 1.0) < 1e-4, (
        "A dictionary that reproduces the MLP exactly from its input should recover 100% of the loss. "
        "A transcoder reads the MLP's input (blocks.{layer}.ln2.hook_normalized), not its output."
    )
    identity = lambda x: Step(x)  # noqa: E731
    result = splice_mlp(model, layer, identity, tokens, reads="output", ablate_to=ablate_to, batch_size=3)
    assert abs(result.recovered - 1.0) < 1e-4, "An SAE that returns the MLP's output unchanged should recover 100%."

    for reads, dictionary, replace in (
        ("input", lambda x: Step(x @ linear), lambda x, act: x @ linear),
        ("output", lambda x: Step(x @ linear), lambda x, act: act @ linear),
    ):
        clean, zero, spliced = _reference_losses(model, tokens, layer, replace, ablate_to)
        got = splice_mlp(model, layer, dictionary, tokens, reads=reads, ablate_to=ablate_to, batch_size=3)
        assert abs(got.clean - clean) < 1e-4 and abs(got.zero - zero) < 1e-4 and abs(got.spliced - spliced) < 1e-4, (
            f"With reads={reads!r}, the clean, ablated and spliced losses should be "
            f"{clean:.4f}, {zero:.4f} and {spliced:.4f}, "
            f"not {got.clean:.4f}, {got.zero:.4f} and {got.spliced:.4f}. "
            "The first position of each window is never replaced."
        )
        assert abs(got.recovered - (zero - spliced) / (zero - clean)) < 1e-4, (
            "recovered = (zero - spliced) / (zero - clean)."
        )
    print("All tests in `test_splice_mlp` passed!")


def test_virtual_weights(virtual_weights: Callable | None = None) -> None:
    virtual_weights = _fn(virtual_weights, "virtual_weights")
    generator = t.Generator().manual_seed(2)
    decoder = 3.0 * t.randn(5, 4, generator=generator)  # not unit length
    encoder = t.randn(4, 7, generator=generator)
    expected = t.stack([t.stack([(decoder[f] * encoder[:, g]).sum() for g in range(7)]) for f in range(5)])
    full = virtual_weights(decoder, encoder)
    assert full.shape == (5, 7), "One row per layer-l feature, one column per layer-(l+1) feature."
    t.testing.assert_close(
        full,
        expected,
        msg="V[f, g] is the decoder vector of f dotted with the encoder vector of g, with no normalisation.",
    )
    picked = virtual_weights(decoder, encoder, [1, 4])
    assert picked.shape == (5, 2), "With target_ids, return only those columns."
    t.testing.assert_close(picked, expected[:, [1, 4]], msg="The selected columns should match the full matrix.")
    print("All tests in `test_virtual_weights` passed!")
