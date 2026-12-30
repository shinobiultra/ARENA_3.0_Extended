"""9.1 Refusal directions: CPU fixtures for the shared control set and its summary, no model loads."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / 'infrastructure/chapters/chapter9_alignment_interpretability/master_9_1.py'
LESSON_TESTS = ROOT / 'chapter9_alignment_interpretability/exercises/part1_refusal_directions/tests.py'
CPU = t.device('cpu')


def master_function(name, replace=None, helpers=('random_unit_vectors', 'match_norm', 'shuffled_label_direction'), path=MASTER):
    """Compile one master function (with the helpers it calls) without importing the master."""
    tree = ast.parse(path.read_text())
    defs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    namespace = {'t': t, 'F': F, 'np': np, 'device': CPU}
    for fn_name in (*helpers, name):
        source = ast.unparse(ast.Module(body=[defs[fn_name]], type_ignores=[]))
        if replace and fn_name == name:
            old, new = replace
            assert old in source, f'{old!r} not found in {name}; update this wrong variant'
            source = source.replace(old, new)
        exec(compile('from __future__ import annotations\n' + source, str(path), 'exec'), namespace)
    return namespace[name]


def toy_activations(seed=0, n=40, d=64):
    generator = t.Generator().manual_seed(seed)
    axis = t.randn(d, generator=generator)
    axis /= axis.norm()
    pos = t.randn(n, d, generator=generator) + 4.0 * axis
    neg = t.randn(n, d, generator=generator)
    return pos, neg, axis


def test_one_draw_set_has_six_random_and_six_shuffled_directions_of_the_reference_length():
    draw_controls = master_function('draw_controls')
    pos, neg, _ = toy_activations()
    reference = t.randn(64) * 3
    controls = draw_controls(pos, neg, reference)
    assert set(controls) == {'random direction', 'label-shuffled direction'}
    for vectors in controls.values():
        assert len(vectors) == 6
        for v in vectors:
            assert v.shape == (64,)
            assert abs(v.norm().item() - reference.norm().item()) < 1e-4


def test_the_same_call_gives_the_same_draws():
    """The signature, the side-effects table and the Part 5 table must see identical vectors."""
    draw_controls = master_function('draw_controls')
    pos, neg, _ = toy_activations()
    reference = t.randn(64)
    first, second = draw_controls(pos, neg, reference), draw_controls(pos, neg, reference)
    for name in first:
        for a, b in zip(first[name], second[name]):
            t.testing.assert_close(a, b)
    assert not t.allclose(first['random direction'][0], first['random direction'][1])
    assert not t.allclose(first['label-shuffled direction'][0], first['label-shuffled direction'][1])


def test_shuffled_draws_are_stratified():
    """A constant shift of the positive class cancels only if every draw puts half of each class in each group."""
    draw_controls = master_function('draw_controls')
    pos, neg, axis = toy_activations()
    reference = t.ones(64)
    base = draw_controls(pos, neg, reference)['label-shuffled direction']
    shifted = draw_controls(pos + 100.0 * axis, neg, reference)['label-shuffled direction']
    for a, b in zip(base, shifted):
        assert F.cosine_similarity(a, b, dim=0) > 0.999


def test_a_naive_shuffle_variant_fails_the_stratification_check():
    wrong = master_function('draw_controls', replace=('stratified=True', 'stratified=False'))
    pos, neg, axis = toy_activations()
    reference = t.ones(64)
    base = wrong(pos, neg, reference)['label-shuffled direction']
    shifted = wrong(pos + 100.0 * axis, neg, reference)['label-shuffled direction']
    cosines = [F.cosine_similarity(a, b, dim=0).item() for a, b in zip(base, shifted)]
    assert min(cosines) < 0.9, 'a naive shuffle must not survive the shift check'


def test_the_random_draws_do_not_depend_on_the_labels():
    draw_controls = master_function('draw_controls')
    pos, neg, _ = toy_activations()
    reference = t.ones(64)
    a = draw_controls(pos, neg, reference)['random direction']
    b = draw_controls(neg, pos, reference)['random direction']
    for x, y in zip(a, b):
        t.testing.assert_close(x, y)


def test_mean_and_range_hand_worked():
    mean_and_range = master_function('mean_and_range', helpers=())
    draws = [{'refusal': 0.0, 'loss': 3.0}, {'refusal': 0.5, 'loss': 3.5}, {'refusal': 1.0, 'loss': 5.5}]
    out = mean_and_range(draws)
    assert out['refusal'] == pytest.approx((0.5, 0.0, 1.0))
    assert out['loss'] == pytest.approx((4.0, 3.0, 5.5))


def test_mean_and_range_uses_the_mean_not_the_median_or_midrange():
    mean_and_range = master_function('mean_and_range', helpers=())
    out = mean_and_range([{'x': 0.0}, {'x': 0.0}, {'x': 9.0}])
    assert out['x'][0] == pytest.approx(3.0)


def test_a_median_variant_fails_the_mean_check():
    wrong = master_function('mean_and_range', replace=('np.mean', 'np.median'), helpers=())
    out = wrong([{'x': 0.0}, {'x': 0.0}, {'x': 9.0}])
    assert out['x'][0] != pytest.approx(3.0)


def lesson_test():
    """The check that the learner runs, without importing the lesson."""
    return master_function('test_read_at_best_place', helpers=(), path=LESSON_TESTS)


def with_where(gap, scores):
    gap, scores = gap.numpy(), scores.numpy()
    place = np.unravel_index(np.abs(gap).argmax(), gap.shape)
    return place, np.where(gap < 0, 1 - scores, scores)[place]


def with_a_loop(gap, scores):
    best, answer = -1.0, None
    for layer in range(gap.shape[0]):
        for pos in range(gap.shape[1]):
            if abs(gap[layer, pos]) > best:
                best = abs(gap[layer, pos])
                score = scores[layer, pos]
                if gap[layer, pos] < 0:
                    score = 1 - score
                answer = (layer, pos), score
    return answer


def with_flat_tensors(gap, scores):
    index = gap.flatten().abs().topk(1).indices[0]
    flipped = t.where(gap >= 0, scores, 1 - scores)
    return (index // gap.shape[1], index % gap.shape[1]), flipped.flatten()[index]


def with_the_best_of_each_layer(gap, scores):
    """Not the same as choosing a layer on average: the best place is in the layer with the best maximum."""
    layer = gap.abs().amax(dim=1).argmax()
    pos = gap[layer].abs().argmax()
    return (layer, pos), scores[layer, pos] if gap[layer, pos] >= 0 else 1 - scores[layer, pos]


def with_max_over_places(gap, scores):
    places = [(layer, pos) for layer in range(len(gap)) for pos in range(len(gap[0]))]
    best = max(places, key=lambda place: abs(gap[place].item()))
    return best, (1 - scores if gap[best] < 0 else scores)[best].item()


def on_a_copy(gap, scores):
    scores = scores.clone()
    scores[gap < 0] = 1 - scores[gap < 0]
    layer, pos = (gap.abs() == gap.abs().max()).nonzero()[0].tolist()
    return (layer, pos), scores[layer, pos]


@pytest.mark.parametrize(
    'answer',
    [with_where, with_a_loop, with_flat_tensors, with_the_best_of_each_layer, with_max_over_places, on_a_copy],
)
def test_other_correct_ways_to_read_at_the_best_place_pass(answer):
    lesson_test()(answer)


def test_the_solution_reads_at_the_best_place():
    solution = master_function('read_at_best_place', helpers=())
    lesson_test()(solution)
    assert solution(t.tensor([[0.0]]), t.tensor([[0.8]])) == ((0, 0), pytest.approx(0.8))
    assert solution(t.tensor([[-0.0]]), t.tensor([[0.8]])) == ((0, 0), pytest.approx(0.8))


SIGN = 'val_gap[layer, pos] < 0'
PLACE = 'divmod(val_gap.abs().argmax().item(), val_gap.shape[1])'


@pytest.mark.parametrize(
    'replace, message',
    [
        ((SIGN, 'val_gap[layer, pos] <= 0'), 'A gap of exactly 0 says nothing'),
        ((SIGN, 'val_gap[layer, pos] > 0'), 'Choose the place on validation'),
        ((SIGN, 'score < 0.5'), 'Validation chooses the sign'),
        ((SIGN, 'False'), 'flip the direction there'),
        (('val_gap.abs()', 'val_gap'), 'A large negative gap is as good'),
        (('val_gap.abs()', 'val_gap.nan_to_num(0, 0, 0).abs()'), 'An infinite gap is the largest'),
        (('val_gap.abs()', '(test_auroc - 0.5).abs()'), 'Choose the place on validation'),
        (('val_gap.abs()', '(val_gap.abs() + (test_auroc - 0.5).abs())'), 'The test scores may not influence'),
        (('val_gap.abs()', '(val_gap.abs() * (test_auroc - 0.5).abs().sqrt())'), 'The test scores may not influence'),
        ((PLACE, '((best := val_gap.abs().mean(1).argmax().item()), val_gap[best].abs().argmax().item())'), 'Compare all places at once'),
        ((PLACE, '(val_gap[:, (best := val_gap.abs().mean(0).argmax().item())].abs().argmax().item(), best)'), 'Compare all places at once'),
        (('val_gap.shape[1]', '3'), 'Read it from the shape'),
        (('score = ', 'test_auroc[val_gap < 0] = 1 - test_auroc[val_gap < 0]; val_gap = val_gap.abs(); score = '), 'changed its inputs'),
        (('val_gap.abs()', 'val_gap.abs_()'), 'changed its inputs'),
    ],
)
def test_wrong_ways_to_read_at_the_best_place_fail_and_name_the_mistake(replace, message):
    wrong = master_function('read_at_best_place', replace=replace, helpers=())
    with pytest.raises(AssertionError, match=message):
        lesson_test()(wrong)


@pytest.mark.parametrize(
    'replace, message',
    [
        (('.manual_seed(seed)', '.manual_seed(1)'), 'Seeds 1 and 2 give the same direction'),
        (('t.randperm(len(pooled), generator=generator)', 't.arange(len(pooled)).flip(0)'), 'stratified=False'),
    ],
)
def test_a_shuffle_that_ignores_its_seed_fails(replace, message):
    check = master_function('test_shuffled_label_direction', helpers=(), path=LESSON_TESTS)
    check(master_function('shuffled_label_direction', helpers=()))
    with pytest.raises(AssertionError, match=message):
        check(master_function('shuffled_label_direction', replace=replace, helpers=()))


@pytest.mark.parametrize('sign', [1, -1])
def test_the_gap_keeps_a_perfect_direction_with_no_spread(sign):
    """Two classes at two single points give an infinite gap. Two classes at the same point give none."""
    apart = [t.full((1, 1, 4), float(sign)), t.zeros(1, 1, 4)]
    together = [t.ones(1, 1, 4), t.ones(1, 1, 4)]
    gap_and_auroc = master_function('gap_and_auroc', helpers=())
    given = gap_and_auroc.__globals__
    given['project_prompts'] = lambda candidates, split: apart
    assert gap_and_auroc(None)[0].item() == sign * float('inf')
    given['project_prompts'] = lambda candidates, split: together
    assert gap_and_auroc(None)[0].item() == 0


def test_auroc_at_all_places_at_once_is_the_auroc_of_the_exercise():
    generator = t.Generator().manual_seed(0)
    harmful, harmless = (t.randn(3, 2, 40, generator=generator).round(decimals=1) for _ in range(2))  # with ties
    gap_and_auroc = master_function('gap_and_auroc', helpers=())
    gap_and_auroc.__globals__['project_prompts'] = lambda candidates, split: [harmful, harmless]
    auroc = master_function('auroc', helpers=())
    expected = [[auroc(harmful[layer, pos], harmless[layer, pos]) for pos in range(2)] for layer in range(3)]
    t.testing.assert_close(gap_and_auroc(None)[1], t.tensor(expected))
