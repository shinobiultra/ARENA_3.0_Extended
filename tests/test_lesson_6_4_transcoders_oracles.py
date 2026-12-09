"""6.4's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import sys
from pathlib import Path

import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter6_sparse_feature_methods" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter6_sparse_feature_methods.exercises.part4_transcoders.tests")
solutions = importlib.import_module("chapter6_sparse_feature_methods.exercises.part4_transcoders.solutions")
Edge = solutions.AttributionEdge


# --- Part 1: the toy transcoder --------------------------------------------------------------------------


def _encode_without_relu(inputs, encoder_weight, encoder_bias):
    pre_acts = inputs.float() @ encoder_weight.float().T + encoder_bias.float()
    return pre_acts, pre_acts


def _encode_without_bias(inputs, encoder_weight, encoder_bias):
    pre_acts = inputs.float() @ encoder_weight.float().T
    return pre_acts, F.relu(pre_acts)


def _decode_with_threshold_features(feature_acts, decoder_weight, decoder_bias):
    return (feature_acts > 0.6).float() @ decoder_weight.float() + decoder_bias.float()


# --- Part 2: signed paths --------------------------------------------------------------------------------


def _attributions_without_bias_row(
    inputs, pre_acts, feature_acts, encoder_weight, encoder_bias, decoder_weight, readout
):
    downstream = decoder_weight.float() @ readout.float()
    gates = pre_acts.gt(0).float()
    edges = inputs.float().unsqueeze(-1) * encoder_weight.float().T * gates * downstream
    return solutions.EdgeAttributions(edges, feature_acts * downstream, downstream)


def _attributions_without_gates(inputs, pre_acts, feature_acts, encoder_weight, encoder_bias, decoder_weight, readout):
    downstream = decoder_weight.float() @ readout.float()
    sources = t.cat([inputs.float().unsqueeze(-1) * encoder_weight.float().T, encoder_bias.float().unsqueeze(0)])
    return solutions.EdgeAttributions(sources * downstream, feature_acts * downstream, downstream)


def _attributions_with_absolute_values(
    inputs, pre_acts, feature_acts, encoder_weight, encoder_bias, decoder_weight, readout
):
    real = solutions.feature_edge_attributions(
        inputs, pre_acts, feature_acts, encoder_weight, encoder_bias, decoder_weight, readout
    )
    return solutions.EdgeAttributions(real.input_to_feature.abs(), real.feature_to_score, real.downstream_effects)


def _graph_ranked_by_signed_value(input_to_feature, feature_to_score, *, top_k_features, min_abs_edge=1e-8):
    order = sorted(range(feature_to_score.numel()), key=lambda i: -float(feature_to_score[i]))[:top_k_features]
    graph = solutions.extract_attribution_graph(input_to_feature, feature_to_score, top_k_features=6)
    keep = [i for i in order if i in graph.feature_ids]
    return solutions.AttributionGraph(tuple(keep), graph.edges)


def _graph_without_negative_edges(input_to_feature, feature_to_score, *, top_k_features, min_abs_edge=1e-8):
    graph = solutions.extract_attribution_graph(input_to_feature, feature_to_score, top_k_features=top_k_features)
    return solutions.AttributionGraph(graph.feature_ids, tuple(e for e in graph.edges if e.weight > 0))


# --- Part 3: conservation and interventions --------------------------------------------------------------


def _conservation_by_totals(edges, n_features):
    incoming = sum(e.weight for e in edges if e.target_type == "feature")
    outgoing = sum(e.weight for e in edges if e.target_type == "score")
    return max(0.0, 1.0 - abs(incoming - outgoing) / abs(outgoing))


def _conservation_without_floor(edges, n_features):
    incoming, outgoing = t.zeros(n_features), t.zeros(n_features)
    for e in edges:
        if e.target_type == "feature":
            incoming[e.target_id] += e.weight
        else:
            outgoing[e.source_id] += e.weight
    return 1.0 - (incoming - outgoing).abs().sum().item() / outgoing.abs().sum().item()


def _conservation_with_cancelling_residuals(edges, n_features):
    incoming, outgoing = t.zeros(n_features), t.zeros(n_features)
    for e in edges:
        if e.target_type == "feature":
            incoming[e.target_id] += e.weight
        else:
            outgoing[e.source_id] += e.weight
    return max(0.0, 1.0 - (incoming - outgoing).sum().abs().item() / outgoing.abs().sum().item())


def _validation_with_retention_and_ablation_swapped(feature_acts, decoder_weight, decoder_bias, readout, feature_ids):
    real = solutions.causal_validate_graph(feature_acts, decoder_weight, decoder_bias, readout, feature_ids)
    return solutions.CausalValidation(
        real.clean_score,
        real.zero_score,
        real.ablated_score,
        real.retained_score,
        real.normalized_damage,
        real.faithfulness,
    )


def _validation_normalised_by_clean_score(feature_acts, decoder_weight, decoder_bias, readout, feature_ids):
    real = solutions.causal_validate_graph(feature_acts, decoder_weight, decoder_bias, readout, feature_ids)
    return solutions.CausalValidation(
        real.clean_score,
        real.zero_score,
        real.retained_score,
        real.ablated_score,
        1.0 - abs(real.clean_score - real.retained_score) / abs(real.clean_score),
        abs(real.clean_score - real.ablated_score) / abs(real.clean_score),
    )


def _validation_from_attribution_sums(feature_acts, decoder_weight, decoder_bias, readout, feature_ids):
    contributions = feature_acts * (decoder_weight @ readout)
    clean = float(contributions.sum() + decoder_bias @ readout)
    kept = float(contributions[list(feature_ids)].sum() + decoder_bias @ readout)
    return solutions.CausalValidation(
        clean, 0.0, kept, clean - kept, 1 - abs(clean - kept) / abs(clean), abs(clean - kept) / abs(clean)
    )


# --- Part 4: training on GPT-2 ---------------------------------------------------------------------------


class _NoSkip(solutions.Transcoder):
    def forward(self, x):
        pre_acts, acts = self.encode(x)
        return solutions.TranscoderStep(acts @ self.W_dec + self.b_dec, acts, pre_acts)


class _NoDecoderBias(solutions.Transcoder):
    def forward(self, x):
        pre_acts, acts = self.encode(x)
        out = acts @ self.W_dec
        if self.W_skip is not None:
            out = out + x @ self.W_skip
        return solutions.TranscoderStep(out, acts, pre_acts)


class _SkipDropsFeatures(solutions.Transcoder):
    def forward(self, x):
        pre_acts, acts = self.encode(x)
        out = self.b_dec + (x @ self.W_skip if self.W_skip is not None else acts @ self.W_dec)
        return solutions.TranscoderStep(out, acts, pre_acts)


def _loss_without_centering(reconstruction, target):
    return (reconstruction - target).pow(2).sum() / target.pow(2).sum()


def _loss_as_mean_squared_error(reconstruction, target):
    return F.mse_loss(reconstruction, target)


def _loss_normalised_per_token(reconstruction, target):
    return ((reconstruction - target).pow(2).sum(-1) / (target - target.mean(0)).pow(2).sum(-1)).mean()


def _splice_everywhere(model, layer, dictionary, tokens, *, reads, ablate_to, batch_size=64):
    """Replaces the first position too."""
    saved = {}
    names = (f"blocks.{layer}.ln2.hook_normalized", f"blocks.{layer}.hook_mlp_out")

    def loss(hooks):
        values = [
            model.run_with_hooks(tokens[i : i + batch_size], return_type="loss", fwd_hooks=hooks)
            for i in range(0, len(tokens), batch_size)
        ]
        return float(t.stack(values).mean())

    def splice(act, hook):
        return dictionary(saved["x"] if reads == "input" else act).reconstruction

    clean = loss([])
    zero = loss([(names[1], lambda act, hook: ablate_to.expand_as(act).clone())])
    spliced = loss([(names[0], lambda act, hook: saved.update(x=act)), (names[1], splice)])
    return solutions.Spliced((zero - spliced) / (zero - clean), clean, zero, spliced)


def _splice_reading_the_output(model, layer, dictionary, tokens, *, reads, ablate_to, batch_size=64):
    return solutions.splice_mlp(
        model, layer, dictionary, tokens, reads="output", ablate_to=ablate_to, batch_size=batch_size
    )


def _splice_with_zero_ablation(model, layer, dictionary, tokens, *, reads, ablate_to, batch_size=64):
    return solutions.splice_mlp(
        model, layer, dictionary, tokens, reads=reads, ablate_to=t.zeros_like(ablate_to), batch_size=batch_size
    )


def _splice_with_inverted_fraction(model, layer, dictionary, tokens, *, reads, ablate_to, batch_size=64):
    real = solutions.splice_mlp(
        model, layer, dictionary, tokens, reads=reads, ablate_to=ablate_to, batch_size=batch_size
    )
    return solutions.Spliced(
        (real.spliced - real.clean) / (real.zero - real.clean), real.clean, real.zero, real.spliced
    )


# --- Part 5: virtual weights -----------------------------------------------------------------------------


def _cosine_virtual_weights(decoder_l, encoder_next, target_ids=None):
    if target_ids is not None:
        encoder_next = encoder_next[:, target_ids]
    return F.normalize(decoder_l, dim=-1) @ F.normalize(encoder_next, dim=0)


def _virtual_weights_ignoring_targets(decoder_l, encoder_next, target_ids=None):
    return decoder_l @ encoder_next


def _virtual_weights_from_the_wrong_side(decoder_l, encoder_next, target_ids=None):
    return (encoder_next.T @ decoder_l.T).T if target_ids is None else encoder_next[:, target_ids].T @ decoder_l.T


CASES = [
    (
        "test_encoder_decoder_and_forward_recover_exact_mlp",
        ("encode", "decode", "transcoder_forward"),
        {"encode": _encode_without_relu},
        "encode_without_relu",
    ),
    (
        "test_encoder_decoder_and_forward_recover_exact_mlp",
        ("encode", "decode", "transcoder_forward"),
        {"encode": _encode_without_bias},
        "encode_without_bias",
    ),
    (
        "test_encoder_decoder_and_forward_recover_exact_mlp",
        ("encode", "decode", "transcoder_forward"),
        {"decode": _decode_with_threshold_features},
        "decode_thresholded",
    ),
    (
        "test_feature_edge_attributions_are_exact_and_conserved",
        ("transcoder_forward", "feature_edge_attributions"),
        {"feature_edge_attributions": _attributions_without_bias_row},
        "no_bias_row",
    ),
    (
        "test_feature_edge_attributions_are_exact_and_conserved",
        ("transcoder_forward", "feature_edge_attributions"),
        {"feature_edge_attributions": _attributions_without_gates},
        "no_gates",
    ),
    (
        "test_feature_edge_attributions_are_exact_and_conserved",
        ("transcoder_forward", "feature_edge_attributions"),
        {"feature_edge_attributions": _attributions_with_absolute_values},
        "absolute_values",
    ),
    (
        "test_graph_extraction_recovers_known_ground_truth",
        ("extract_attribution_graph",),
        {"extract_attribution_graph": _graph_ranked_by_signed_value},
        "signed_ranking",
    ),
    (
        "test_graph_extraction_recovers_known_ground_truth",
        ("extract_attribution_graph",),
        {"extract_attribution_graph": _graph_without_negative_edges},
        "no_negative_edges",
    ),
    (
        "test_edge_conservation_score",
        ("edge_conservation_score",),
        {"edge_conservation_score": _conservation_by_totals},
        "totals_only",
    ),
    (
        "test_edge_conservation_score",
        ("edge_conservation_score",),
        {"edge_conservation_score": _conservation_without_floor},
        "no_floor",
    ),
    (
        "test_edge_conservation_score",
        ("edge_conservation_score",),
        {"edge_conservation_score": _conservation_with_cancelling_residuals},
        "cancelling_residuals",
    ),
    (
        "test_causal_validate_graph",
        ("causal_validate_graph",),
        {"causal_validate_graph": _validation_with_retention_and_ablation_swapped},
        "swapped",
    ),
    (
        "test_causal_validate_graph",
        ("causal_validate_graph",),
        {"causal_validate_graph": _validation_normalised_by_clean_score},
        "normalised_by_clean",
    ),
    (
        "test_causal_validate_graph",
        ("causal_validate_graph",),
        {"causal_validate_graph": _validation_from_attribution_sums},
        "attribution_sums",
    ),
    ("test_transcoder_forward", ("Transcoder",), {"Transcoder": _NoSkip}, "no_skip"),
    ("test_transcoder_forward", ("Transcoder",), {"Transcoder": _NoDecoderBias}, "no_decoder_bias"),
    ("test_transcoder_forward", ("Transcoder",), {"Transcoder": _SkipDropsFeatures}, "skip_replaces_features"),
    ("test_transcoder_loss", ("transcoder_loss",), {"transcoder_loss": _loss_without_centering}, "uncentred"),
    (
        "test_transcoder_loss",
        ("transcoder_loss",),
        {"transcoder_loss": _loss_as_mean_squared_error},
        "mean_squared_error",
    ),
    ("test_transcoder_loss", ("transcoder_loss",), {"transcoder_loss": _loss_normalised_per_token}, "per_token"),
    ("test_splice_mlp", ("splice_mlp",), {"splice_mlp": _splice_everywhere}, "splice_first_position"),
    ("test_splice_mlp", ("splice_mlp",), {"splice_mlp": _splice_reading_the_output}, "reads_output"),
    ("test_splice_mlp", ("splice_mlp",), {"splice_mlp": _splice_with_zero_ablation}, "zero_ablation"),
    ("test_splice_mlp", ("splice_mlp",), {"splice_mlp": _splice_with_inverted_fraction}, "inverted_fraction"),
    ("test_virtual_weights", ("virtual_weights",), {"virtual_weights": _cosine_virtual_weights}, "cosine"),
    (
        "test_virtual_weights",
        ("virtual_weights",),
        {"virtual_weights": _virtual_weights_ignoring_targets},
        "ignores_target_ids",
    ),
    (
        "test_virtual_weights",
        ("virtual_weights",),
        {"virtual_weights": _virtual_weights_from_the_wrong_side},
        "wrong_side",
    ),
]


def _arguments(names, replaced):
    return [replaced.get(name, getattr(solutions, name)) for name in names]


@pytest.mark.parametrize("test_name,names", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, names):
    getattr(tests, test_name)(*_arguments(names, {}))


@pytest.mark.parametrize("test_name,names,replaced,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(test_name, names, replaced, label):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError)):
        getattr(tests, test_name)(*_arguments(names, replaced))
