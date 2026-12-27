"""Tests for [5.9] Embedding, Function-Calling and Specialist Models."""

from collections.abc import Callable

import torch as t


def _solutions():
    from chapter5_modern_architectures.exercises.part9_specialist_models import solutions

    return solutions


def _utils():
    from chapter5_modern_architectures.exercises.part9_specialist_models import utils

    return utils


# --- Part 1 -----------------------------------------------------------------------------------------------------


def test_mean_pool_embeddings(mean_pool_embeddings: Callable | None = None):
    mean_pool_embeddings = mean_pool_embeddings or _solutions().mean_pool_embeddings
    token_embeddings = t.tensor(
        [
            [[1.0, 0.0], [3.0, 2.0], [100.0, 100.0]],
            [[2.0, 4.0], [6.0, 8.0], [0.0, 0.0]],
        ]
    )
    attention_mask = t.tensor([[1, 1, 0], [1, 1, 0]])
    pooled = mean_pool_embeddings(token_embeddings, attention_mask)
    t.testing.assert_close(
        pooled,
        t.tensor([[2.0, 1.0], [4.0, 6.0]]),
        msg="Average only the positions whose mask is 1: the [100, 100] padding vector must not count.",
    )
    ragged = mean_pool_embeddings(t.ones(1, 4, 3) * t.arange(4.0)[None, :, None], t.tensor([[1, 1, 1, 0]]))
    t.testing.assert_close(ragged, t.ones(1, 3), msg="Divide by the number of unmasked positions, not the length.")
    print("All tests in `test_mean_pool_embeddings` passed!")


def test_cosine_similarity_matrix(cosine_similarity_matrix: Callable | None = None):
    cosine_similarity_matrix = cosine_similarity_matrix or _solutions().cosine_similarity_matrix
    queries = t.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [3.0, 4.0, 0.0]])
    candidates = t.tensor([[0.9, 0.1, 0.0], [0.0, 50.0, 1.0], [0.0, 0.1, 0.9]])
    similarity = cosine_similarity_matrix(queries, candidates)
    expected = (queries / queries.norm(dim=-1, keepdim=True)) @ (candidates / candidates.norm(dim=-1, keepdim=True)).T
    assert similarity.shape == (3, 3), "The result should have shape (n_queries, n_candidates)."
    t.testing.assert_close(similarity, expected, msg="Normalize both sides before the dot product.")
    assert similarity[0].argmax().item() == 0, (
        "The long candidate [0, 50, 1] must not beat [0.9, 0.1, 0] for the query [1, 0, 0] just because it's long."
    )
    print("All tests in `test_cosine_similarity_matrix` passed!")


def test_route_with_abstention(route_with_abstention: Callable | None = None):
    route_with_abstention = route_with_abstention or _solutions().route_with_abstention
    similarity = t.tensor(
        [
            [0.90, 0.10, 0.00],
            [0.71, 0.70, 0.10],
            [0.55, 0.20, 0.10],
            [0.20, 0.80, 0.70],
        ]
    )
    original = similarity.clone()
    allowed_tools = t.tensor([[True, True, True], [True, True, True], [True, True, True], [True, False, True]])
    predictions = route_with_abstention(
        similarity, threshold=0.60, min_margin=0.15, no_call_id=3, allowed_tools=allowed_tools
    )
    assert predictions.tolist() == [0, 3, 3, 2], (
        "Accept a clear winner, abstain on a near tie and on a low score, and never pick an unavailable tool."
    )
    t.testing.assert_close(similarity, original, msg="Routing must not change the caller's scores.")
    no_mask = route_with_abstention(similarity, threshold=0.60, min_margin=0.15, no_call_id=3)
    assert no_mask.tolist() == [0, 3, 3, 3], "Without a mask, row 4's 0.80 vs 0.70 is a near tie: abstain."
    print("All tests in `test_route_with_abstention` passed!")


def test_routing_report(routing_report: Callable | None = None):
    routing_report = routing_report or _solutions().routing_report
    predictions = t.tensor([0, 1, 2, 3, 0, 3])
    labels = t.tensor([0, 2, 2, 3, 3, 3])
    report = routing_report(predictions, labels, no_call_id=3)
    assert abs(report.overall_accuracy - 4 / 6) < 1e-6, "Overall accuracy counts every row."
    assert abs(report.tool_accuracy - 2 / 3) < 1e-6, "Tool accuracy uses only rows whose label is a tool."
    assert abs(report.abstention_accuracy - 2 / 3) < 1e-6, "Abstention accuracy uses only no-call rows."
    assert abs(report.hallucination_rate - 1 / 3) < 1e-6, "Hallucination rate counts calls on no-call rows."
    never = routing_report(t.tensor([0, 2, 2, 0, 0, 0]), labels, no_call_id=3)
    assert never.abstention_accuracy == 0.0 and never.hallucination_rate == 1.0, (
        "Build the masks from the labels: a router that never abstains still has a no-call slice."
    )
    print("All tests in `test_routing_report` passed!")


# --- Part 2 -----------------------------------------------------------------------------------------------------


class _FakeEncoder:
    """Returns fixed, unnormalized vectors so truncation and renormalization can be checked exactly."""

    def __init__(self):
        self.calls = []

    def _vectors(self, texts):
        return t.tensor([[3.0, 4.0, 12.0, 0.0], [1.0, 0.0, 0.0, 1.0]])[: len(texts)]

    def encode_query(self, texts, **kwargs):
        self.calls.append(("query", kwargs))
        return self._vectors(texts)

    def encode_document(self, texts, **kwargs):
        self.calls.append(("document", kwargs))
        return self._vectors(texts) * 2


def test_embed(embed: Callable | None = None):
    embed = embed or _solutions().embed
    encoder = _FakeEncoder()
    out = embed(encoder, ["a", "b"], dim=2, kind="query")
    t.testing.assert_close(
        out, t.tensor([[0.6, 0.8], [1.0, 0.0]]), msg="Keep the first `dim` coordinates, then renormalize to length 1."
    )
    assert encoder.calls[-1][0] == "query", "kind='query' should call encode_query."
    out = embed(encoder, ["a", "b"], dim=4, kind="document")
    assert encoder.calls[-1][0] == "document", "kind='document' should call encode_document."
    t.testing.assert_close(out.norm(dim=-1), t.ones(2), msg="Rows should have unit length at every dim.")
    print("All tests in `test_embed` passed!")


def test_calibrate_gates(calibrate_gates: Callable | None = None, route_with_abstention: Callable | None = None):
    calibrate_gates = calibrate_gates or _solutions().calibrate_gates
    route_with_abstention = route_with_abstention or _solutions().route_with_abstention
    # Six clear tool rows (top 0.85), two weak tool rows (top 0.35) and two no-call rows (tops 0.4 and 0.3).
    # Calling on everything above 0.3 maximizes overall accuracy (9 of 10); abstaining below 0.45 maximizes the mean
    # of tool accuracy and abstention accuracy (0.75 and 1.0).
    similarity = t.tensor(
        [[0.85, 0.1]] * 3 + [[0.1, 0.85]] * 3 + [[0.35, 0.1], [0.1, 0.35]] + [[0.4, 0.0], [0.0, 0.3]]
    )
    labels = t.tensor([0, 0, 0, 1, 1, 1, 0, 1, 2, 2])
    thresholds = t.linspace(0, 1, 21)
    margins = t.linspace(0, 0.2, 5)
    threshold, margin = calibrate_gates(similarity, labels, no_call_id=2, thresholds=thresholds, margins=margins)
    assert isinstance(threshold, float) and isinstance(margin, float), "Return plain floats."
    predictions = route_with_abstention(similarity, threshold=threshold, min_margin=margin, no_call_id=2)
    tool = labels != 2
    balanced = ((predictions[tool] == labels[tool]).float().mean() + (predictions[~tool] == 2).float().mean()) / 2
    assert abs(balanced.item() - 0.875) < 1e-6 and threshold > 0.4, (
        f"Gates ({threshold:.2f}, {margin:.2f}) give balanced accuracy {balanced.item():.3f}; the best is 0.875 "
        "with a threshold above 0.4. Maximize the mean of tool accuracy and abstention accuracy, not overall accuracy."
    )
    # The 9 winning thresholds from 0.45 to 0.85 tie at all 5 margins. Their centre is itself a grid point.
    assert abs(threshold - 0.65) < 1e-6 and abs(margin - 0.10) < 1e-6, (
        "Among equally good gate pairs, choose the pair nearest their mean. Here the centre is (0.65, 0.10)."
    )
    print("All tests in `test_calibrate_gates` passed!")


# --- Part 3 -----------------------------------------------------------------------------------------------------


def test_tool_choice_logit(tool_choice_logit: Callable | None = None):
    tool_choice_logit = tool_choice_logit or _solutions().tool_choice_logit
    model = _utils().tiny_gemma(seed=0)
    prompt_ids = [2, 17, 5, 33, 8, 41, 9]
    name_ids = [[11, 12, 13], [11, 20], [30], [44, 45, 46, 47]]
    scores = tool_choice_logit(model, prompt_ids, name_ids)
    expected = []
    with t.no_grad():
        for continuation in name_ids:
            ids = t.tensor([prompt_ids + continuation])
            log_probs = model(ids).logits[0].log_softmax(-1)
            expected.append(sum(log_probs[len(prompt_ids) - 1 + j, c] for j, c in enumerate(continuation)))
    assert scores.shape == (len(name_ids),), "Return one score per tool."
    t.testing.assert_close(
        scores.float().cpu(), t.stack(expected).float(), atol=1e-4, rtol=1e-4,
        msg="Each score is the sum of log-probs of the name tokens, each predicted from the position before it.",
    )
    print("All tests in `test_tool_choice_logit` passed!")


def test_schema_token_attribution(schema_token_attribution: Callable | None = None):
    schema_token_attribution = schema_token_attribution or _solutions().schema_token_attribution
    model = _utils().ReadOnePositionModel(read_position=2)
    prompt_ids = [1, 4, 7, 2, 9, 3]
    for cont_a, cont_b in [([3], [5]), ([3, 4], [5, 6])]:
        attribution = schema_token_attribution(model, prompt_ids, cont_a, cont_b)
        assert attribution.shape == (len(prompt_ids),), "Return one attribution per prompt token."
        with t.no_grad():
            logits = model.embed.weight[prompt_ids[2]] @ model.unembed
        exact = sum(logits[a] - logits[b] for a, b in zip(cont_a, cont_b))
        expected = t.zeros(len(prompt_ids))
        expected[2] = exact
        t.testing.assert_close(
            attribution.detach().float().cpu(), expected, atol=1e-4, rtol=1e-4,
            msg=(
                "This model reads only token 2, and its score difference is linear in that token's embedding, so "
                "gradient x input should put the whole difference on position 2 and zero elsewhere."
            ),
        )
    print("All tests in `test_schema_token_attribution` passed!")


def test_tool_steering_direction(tool_steering_direction: Callable | None = None):
    tool_steering_direction = tool_steering_direction or _solutions().tool_steering_direction
    acts_a = t.tensor([[1.0, 2.0], [3.0, 2.0], [2.0, 5.0]])
    acts_b = t.tensor([[0.0, 1.0], [0.0, 3.0]])
    direction = tool_steering_direction(acts_a, acts_b)
    t.testing.assert_close(direction, t.tensor([2.0, 1.0]), msg="Use mean(acts_a) - mean(acts_b), unnormalized.")
    print("All tests in `test_tool_steering_direction` passed!")


def test_add_direction_hook(add_direction_hook: Callable | None = None):
    add_direction_hook = add_direction_hook or _solutions().add_direction_hook
    direction = t.tensor([1.0, -1.0, 0.5])
    hidden = t.zeros(2, 5, 3)
    hook = add_direction_hook(direction, start=3)
    out = hook(None, (), hidden.clone())
    out = out if out is not None else hidden
    expected = t.zeros(2, 5, 3)
    expected[:, 3:] += direction
    t.testing.assert_close(out, expected, msg="Add the direction at positions >= start only, and return the output.")
    out_tuple = hook(None, (), (t.zeros(2, 5, 3), "cache"))
    assert isinstance(out_tuple, tuple) and out_tuple[1] == "cache", "Keep the rest of a tuple output unchanged."
    t.testing.assert_close(out_tuple[0], expected, msg="Steer the hidden states inside a tuple output too.")

    model = _utils().tiny_gemma(seed=1)
    ids = t.tensor([[3, 9, 14, 2, 27, 5]])
    with t.no_grad():
        clean = model(ids).logits
        handle = model.model.layers[0].register_forward_hook(add_direction_hook(t.randn(32) * 3, start=4))
        try:
            steered = model(ids).logits
        finally:
            handle.remove()
        after = model(ids).logits
    t.testing.assert_close(steered[0, :4], clean[0, :4], msg="Causal attention: positions before `start` can't change.")
    assert not t.allclose(steered[0, 4:], clean[0, 4:]), "Positions from `start` on should change."
    t.testing.assert_close(after, clean, msg="Once the handle is removed the model is clean again.")
    print("All tests in `test_add_direction_hook` passed!")


# --- Part 4 -----------------------------------------------------------------------------------------------------


def test_shuffle_options(shuffle_options: Callable | None = None):
    shuffle_options = shuffle_options or _solutions().shuffle_options
    McqItem = _utils().McqItem
    items = [McqItem(f"q{i}", ("w", "x", "y", "z"), i % 4, i) for i in range(400)]
    shuffled = shuffle_options(items, seed=1)
    assert len(shuffled) == len(items), "Return one item per input item."
    for before, after in zip(items, shuffled):
        assert sorted(after.options) == sorted(before.options), "Shuffle the options, don't change them."
        assert after.options[after.answer] == before.options[before.answer], (
            "After shuffling, `answer` must still point at the same option text."
        )
        assert after.question == before.question and after.row == before.row, "Keep question and row."
    assert shuffle_options(items, seed=1) == shuffled, "The same seed must give the same shuffle."
    assert shuffle_options(items, seed=2) != shuffled, "Different seeds should give different shuffles."
    positions = t.bincount(t.tensor([item.answer for item in shuffled]), minlength=4)
    assert positions.min() > 60, "Every answer position should be roughly equally common after shuffling."
    assert items[0].options == ("w", "x", "y", "z"), "Don't modify the input items."
    print("All tests in `test_shuffle_options` passed!")


def test_letter_predictions(letter_predictions: Callable | None = None):
    letter_predictions = letter_predictions or _solutions().letter_predictions
    logits = t.full((3, 10), -5.0)
    letter_ids = [4, 5, 6, 7]
    logits[0, 6] = 3.0  # letter C, and C is the top token overall
    logits[1, 5] = 1.0
    logits[1, 0] = 9.0  # top token overall is not a letter; best letter is B
    logits[2, 7] = 2.0
    logits[2, 4] = 2.5  # letter A wins among letters
    predicted, follows_format = letter_predictions(logits, letter_ids)
    assert predicted.tolist() == [2, 1, 0], "Return the index (0 to 3) of the best letter among the four."
    assert follows_format.tolist() == [True, False, True], (
        "`follows_format` is whether the top token over the whole vocabulary is one of the letters."
    )
    print("All tests in `test_letter_predictions` passed!")


def test_paired_bootstrap_difference(paired_bootstrap_difference: Callable | None = None):
    paired_bootstrap_difference = paired_bootstrap_difference or _solutions().paired_bootstrap_difference
    g = t.Generator().manual_seed(0)
    a = t.rand(400, generator=g) < 0.6
    b = a.clone()
    b[:20] = ~b[:20]
    mean, low, high = paired_bootstrap_difference(a, b, n_resamples=4000, seed=0)
    exact = (a.float() - b.float()).mean().item()
    assert abs(mean - exact) < 1e-6, "The first value is the observed mean difference a - b."
    assert low <= mean <= high, "The interval should contain the observed difference."
    paired_se = (a.float() - b.float()).std().item() / 400**0.5
    assert abs((high - low) - 2 * 1.96 * paired_se) < 0.25 * 2 * 1.96 * paired_se, (
        "Resample item indices once and apply them to both a and b: the width should match the paired standard "
        "error. Resampling a and b separately gives an interval about four times too wide here."
    )
    same = paired_bootstrap_difference(a, a, n_resamples=500, seed=0)
    assert same == (0.0, 0.0, 0.0), "Identical runs should give a zero difference with a zero-width interval."
    assert paired_bootstrap_difference(a, b, n_resamples=4000, seed=0) == (mean, low, high), "Seed it."
    # Paired NLL differences can be fractional. Every resample here has the same nonzero difference.
    gaps = t.tensor([-0.5, -0.25, 0.25, 0.5])
    result = paired_bootstrap_difference(gaps + 0.125, gaps, n_resamples=500, seed=0)
    assert all(abs(value - 0.125) < 1e-6 for value in result), "Keep fractional NLL gaps when subtracting."
    print("All tests in `test_paired_bootstrap_difference` passed!")


def test_sequence_nll(sequence_nll: Callable | None = None):
    sequence_nll = sequence_nll or _solutions().sequence_nll
    g = t.Generator().manual_seed(0)
    logits = t.randn(1, 5, 7, generator=g)
    ids = t.tensor([[1, 4, 2, 6, 0]])
    expected = t.nn.functional.cross_entropy(logits[0, :-1], ids[0, 1:])
    out = sequence_nll(logits, ids)
    t.testing.assert_close(
        t.as_tensor(out).float(), expected,
        msg="Token t+1 is predicted from position t: score ids[1:] against logits[:-1], mean over tokens.",
    )
    print("All tests in `test_sequence_nll` passed!")
