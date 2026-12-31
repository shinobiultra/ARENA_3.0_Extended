"""Tests for [11.1] PCA, SVD and Geometry Controls.

Every test takes the learner's own function(s). Oracles are hand-worked fixtures, scikit-learn and algebraic
identities, so no test needs a model download."""
from types import SimpleNamespace
from contextlib import contextmanager
import re
from typing import Callable

import torch as t
from sklearn.manifold import trustworthiness


@contextmanager
def raises(error, match=None):
    """Like pytest.raises, without needing pytest in the learner's environment."""
    try:
        yield
    except error as e:
        if match is not None and not re.search(match, str(e)):
            raise AssertionError(f"expected the error message to match {match!r}, got {str(e)!r}") from e
    else:
        raise AssertionError(f"expected {error.__name__}")



def test_pca_fits_only_training_and_preserves_total_variance(fit_pca: Callable):
    methods = SimpleNamespace(fit_pca=fit_pca)
    # The cloud sits far from the origin, so forgetting to subtract the mean changes the first direction.
    offset=t.tensor([10.,20.,30.],dtype=t.float64)
    x=t.tensor([[3.,0.,0.],[-3.,0.,0.],[0.,1.,0.],[0.,-1.,0.]],dtype=t.float64)+offset
    mean,basis,ratio=methods.fit_pca(x,2)
    t.testing.assert_close(mean,offset)
    t.testing.assert_close(basis[:,0].abs(),t.tensor([1.,0.,0.],dtype=x.dtype),msg='The first column must be the direction with the most variance (its sign is free).')
    t.testing.assert_close(basis@basis.T,t.diag(t.tensor([1.,1.,0.],dtype=x.dtype)))
    t.testing.assert_close(ratio,t.tensor([.9,.1],dtype=x.dtype))
    t.testing.assert_close(methods.fit_pca(x,1)[2],t.tensor([.9],dtype=x.dtype)) # fractions of ALL the variance, not of what is kept
    # A test-only direction must not rotate a train-fitted basis.
    projected=(t.tensor([[0.,0.,1e9]],dtype=x.dtype)+offset-mean)@basis
    t.testing.assert_close(projected,t.zeros(1,2,dtype=x.dtype))
    with raises(ValueError,match='Constant'):methods.fit_pca(t.ones(4,3),2)
    print("All tests in `test_pca_fits_only_training_and_preserves_total_variance` passed!")


def test_ridge_has_unpenalized_intercept_and_known_shrinkage(fit_ridge_coordinates: Callable, coordinate_r2: Callable):
    methods = SimpleNamespace(fit_ridge_coordinates=fit_ridge_coordinates, coordinate_r2=coordinate_r2)
    x=t.tensor([[-1.],[1.]],dtype=t.float64);y=3*x+7
    mean,w,bias=methods.fit_ridge_coordinates(x,y,ridge=2.)
    t.testing.assert_close(w,t.tensor([[1.5]],dtype=x.dtype))
    t.testing.assert_close(bias,t.tensor([7.],dtype=x.dtype))
    shifted=methods.fit_ridge_coordinates(x+100,y+42,ridge=2.)
    t.testing.assert_close(shifted[1],w)
    t.testing.assert_close(shifted[0],mean+100)
    t.testing.assert_close(shifted[2],bias+42)
    assert float(methods.coordinate_r2(y,t.ones_like(y)*7))==0., 'The mean-only baseline defines zero R².'
    assert methods.coordinate_r2(y,t.zeros_like(y))<0, 'A bad predictor must retain negative R².'
    print("All tests in `test_ridge_has_unpenalized_intercept_and_known_shrinkage` passed!")


def test_template_centering_is_explicitly_transductive(circular_coordinates: Callable, center_template_grid: Callable):
    methods = SimpleNamespace(circular_coordinates=circular_coordinates, center_template_grid=center_template_grid)
    ring=methods.circular_coordinates(t.arange(7,dtype=t.float64),7)
    offsets=t.tensor([[10.,30.],[-70.,4.]],dtype=t.float64)
    grid=ring[None]+offsets[:,None]
    t.testing.assert_close(methods.center_template_grid(grid),ring.expand(2,-1,-1))
    incomplete=methods.center_template_grid(grid[:,:3])
    assert not t.allclose(incomplete[0],ring[:3]), 'Batch composition changes transductive template centering.'
    print("All tests in `test_template_centering_is_explicitly_transductive` passed!")


def test_angles_wrap_around_and_zero_abstains(circular_coordinates: Callable, angular_predictions: Callable):
    methods = SimpleNamespace(circular_coordinates=circular_coordinates, angular_predictions=angular_predictions)
    labels=t.arange(12,dtype=t.float64)
    coords=methods.circular_coordinates(labels,12)
    assert t.equal(methods.angular_predictions(coords*9,12),labels.long()), 'Positive radius must not change phase decoding.'
    assert methods.angular_predictions(t.tensor([[1.,-1e-6]]),12).item()==0, 'December-to-January wraparound is continuous.'
    assert methods.angular_predictions(t.zeros(1,2),12).item()==-1, 'Undefined angles must not silently count as class zero.'
    print("All tests in `test_angles_wrap_around_and_zero_abstains` passed!")


def test_calendar_order_null_is_distinct_from_class_identification(circular_coordinates: Callable, cyclic_distance_agreement: Callable, knn_predictions: Callable, cyclic_permutation_test: Callable):
    methods = SimpleNamespace(circular_coordinates=circular_coordinates, cyclic_distance_agreement=cyclic_distance_agreement, knn_predictions=knn_predictions, cyclic_permutation_test=cyclic_permutation_test)
    ring=methods.circular_coordinates(t.arange(7,dtype=t.float64),7)
    permutation=t.tensor([0,3,1,5,2,6,4])
    assert methods.cyclic_distance_agreement(ring)>.999999, 'Exact chronological circle distances should agree perfectly with calendar chord distances.'
    assert methods.cyclic_distance_agreement(ring[permutation])<.5, 'A wrong calendar order must destroy a perfect ring match.'
    labels=t.arange(7)
    assert t.equal(methods.knn_predictions(ring[permutation],labels,ring[permutation],1),labels), 'All lexical classes remain perfectly distinguishable after relabeling.'
    points=t.tensor([[0.],[1.],[2.],[8.]]);point_labels=t.tensor([9,4,4,9]);queries=t.tensor([[.1],[7.9]])
    assert methods.knn_predictions(points,point_labels,queries,1).tolist()==[9,9], 'With k=1, each query takes the label of its nearest training point.'
    assert methods.knn_predictions(points,point_labels,queries,3).tolist()==[4,4], 'With k=3, the three nearest training points vote.'
    orders=t.stack([t.arange(7),permutation])
    observed,null,p=methods.cyclic_permutation_test(ring,orders)
    assert null.shape==(2,) and abs(float(p)-2/3)<1e-6, 'The +1 permutation p-value includes tied perfect rotations.'
    with raises(ValueError,match='permute'):methods.cyclic_permutation_test(ring,t.zeros(2,7,dtype=t.long))
    print("All tests in `test_calendar_order_null_is_distinct_from_class_identification` passed!")


def test_neighborhood_ranks_match_independent_library_and_duality(neighborhood_scores: Callable):
    methods = SimpleNamespace(neighborhood_scores=neighborhood_scores)
    gen=t.Generator().manual_seed(1141)
    high=t.randn(31,5,generator=gen,dtype=t.float64)
    low=t.randn(31,2,generator=gen,dtype=t.float64)
    trust,continuity=methods.neighborhood_scores(high,low,4)
    expected_trust=trustworthiness(high.numpy(),low.numpy(),n_neighbors=4)
    expected_continuity=trustworthiness(low.numpy(),high.numpy(),n_neighbors=4)
    assert abs(float(trust)-expected_trust)<1e-7, 'Trustworthiness penalizes introduced neighbors by original-space rank.'
    assert abs(float(continuity)-expected_continuity)<1e-7, 'Continuity reverses the missing-neighbor question.'
    identity=methods.neighborhood_scores(high,high,4)
    assert tuple(float(x) for x in identity)==(1.,1.), 'An unchanged embedding must preserve every neighborhood in both directions.'
    with raises(ValueError):methods.neighborhood_scores(high,low,16)
    print("All tests in `test_neighborhood_ranks_match_independent_library_and_duality` passed!")


def test_procrustes_recovers_rotation_reflection_and_translation(fit_procrustes: Callable):
    methods = SimpleNamespace(fit_procrustes=fit_procrustes)
    x=t.tensor([[0.,0.],[1.,0.],[0.,2.],[-2.,3.]],dtype=t.float64)
    c,s_=t.tensor(.6).cos().item(),t.tensor(.6).sin().item()
    for rotation in (t.tensor([[0.,1.],[1.,0.]],dtype=x.dtype),t.tensor([[c,s_],[-s_,c]],dtype=x.dtype)):
        shift=t.tensor([42.,-17.],dtype=x.dtype)
        y=x@rotation+shift
        xm,ym,r=methods.fit_procrustes(x,y)
        t.testing.assert_close(r,rotation)
        heldout=t.tensor([[3.,-9.]],dtype=x.dtype)
        t.testing.assert_close((heldout-xm)@r+ym,heldout@rotation+shift)
    print("All tests in `test_procrustes_recovers_rotation_reflection_and_translation` passed!")


def test_minimum_norm_coordinate_edit_matches_constraint_solution(replace_coordinates: Callable):
    methods = SimpleNamespace(replace_coordinates=replace_coordinates)
    gen=t.Generator().manual_seed(9)
    basis=t.linalg.qr(t.randn(7,4,generator=gen,dtype=t.float64)).Q
    weights=t.tensor([[2.,0.],[1.,1.],[0.,3.],[1.,-1.]],dtype=t.float64)
    x=t.randn(6,7,generator=gen,dtype=t.float64);mean=t.randn(7,generator=gen,dtype=x.dtype)
    bias=t.tensor([.7,-1.],dtype=x.dtype);target=t.randn(6,2,generator=gen,dtype=x.dtype)
    edited=methods.replace_coordinates(x,mean,basis,weights,bias,target)
    t.testing.assert_close((edited-mean)@basis@weights+bias,target)
    # Independent full-space KKT solution of min ||delta||² under delta @ A = residual.
    a=basis@weights;residual=target-((x-mean)@a+bias)
    oracle=residual@t.linalg.solve(a.T@a,a.T)
    t.testing.assert_close(edited-x,oracle)
    complement=t.eye(7,dtype=x.dtype)-a@t.linalg.solve(a.T@a,a.T)
    t.testing.assert_close((edited-x)@complement,t.zeros_like(x),atol=1e-12,rtol=0)
    same=methods.replace_coordinates(x,mean,basis,weights,bias,(x-mean)@a+bias)
    t.testing.assert_close(same,x)
    with raises(ValueError,match='controllable'):methods.replace_coordinates(x,mean,basis,t.ones_like(weights),bias,target)
    with raises(ValueError,match='orthonormal'):methods.replace_coordinates(x,mean,basis*2,weights,bias,target)
    print("All tests in `test_minimum_norm_coordinate_edit_matches_constraint_solution` passed!")


def test_donor_subspace_does_not_copy_complement(replace_subspace: Callable):
    methods = SimpleNamespace(replace_subspace=replace_subspace)
    basis=t.eye(4,dtype=t.float64)[:,:2]
    x=t.tensor([[1.,2.,30.,40.]],dtype=t.float64);donor=t.tensor([[8.,9.,-3.,-4.]],dtype=x.dtype)
    t.testing.assert_close(methods.replace_subspace(x,donor,basis),t.tensor([[8.,9.,30.,40.]],dtype=x.dtype))
    print("All tests in `test_donor_subspace_does_not_copy_complement` passed!")


def test_exact_ring_plane_changes_answer_and_preserves_nuisance(circular_coordinates: Callable, fit_pca: Callable, fit_ridge_coordinates: Callable, replace_coordinates: Callable, replace_subspace: Callable):
    methods = SimpleNamespace(circular_coordinates=circular_coordinates, fit_pca=fit_pca, fit_ridge_coordinates=fit_ridge_coordinates, replace_coordinates=replace_coordinates, replace_subspace=replace_subspace)
    gen=t.Generator().manual_seed(82);rotation=t.linalg.qr(t.randn(6,6,generator=gen,dtype=t.float64)).Q
    labels=t.arange(7,dtype=t.float64);coordinates=methods.circular_coordinates(labels,7)
    # Exact residual-stream model: phase determines answer; an independent coordinate is a second task.
    h=t.cat([coordinates,t.zeros(7,4,dtype=t.float64)],-1)@rotation.T
    mean,basis,_=methods.fit_pca(h,2);z=(h-mean)@basis
    zm,w,bias=methods.fit_ridge_coordinates(z,coordinates)
    probe_bias=bias-zm@w
    receiver=h+19*rotation[:,2]
    desired=methods.circular_coordinates((labels+3)%7,7)
    edited=methods.replace_coordinates(receiver,mean,basis,w,probe_bias,desired)
    logits=(edited@rotation[:,:2])@coordinates.T
    assert t.equal(logits.argmax(-1),(labels.long()+3)%7), 'Replacing the learned plane must transfer every circular class.'
    t.testing.assert_close(edited@rotation[:,2],t.full((7,),19.,dtype=t.float64))
    random=methods.replace_subspace(receiver,h.roll(3,0),rotation[:,2:4])
    assert t.equal((random@rotation[:,:2]@coordinates.T).argmax(-1),labels.long()), 'An orthogonal rank-two control must not transfer calendar identity.'
    print("All tests in `test_exact_ring_plane_changes_answer_and_preserves_nuisance` passed!")
class TinyNativeModel(t.nn.Module):
    def __init__(self, fail=False, dtype=t.float32):
        super().__init__()
        self.block = t.nn.Identity()
        self.fail = fail
        self.dtype = dtype

    def forward(self, input_ids, attention_mask, use_cache=False):
        hidden = self.block(t.nn.functional.one_hot(input_ids, 4).to(self.dtype))
        if self.fail:raise RuntimeError('deliberate forward failure')
        return SimpleNamespace(logits=hidden)


class TwoBlockModel(t.nn.Module):
    """Two blocks that each add their own constant, so the inputs of the two blocks differ."""

    class Add(t.nn.Module):
        def __init__(self, amount):
            super().__init__()
            self.amount = amount

        def forward(self, hidden):
            return hidden + self.amount

    def __init__(self):
        super().__init__()
        self.first, self.second = self.Add(10.0), self.Add(100.0)

    def forward(self, input_ids, attention_mask, use_cache=False):
        return SimpleNamespace(logits=self.second(self.first(t.nn.functional.one_hot(input_ids, 4).float())))


def test_semantic_positions_respect_both_padding_sides_and_cleanup_hooks(forward_with_residual_replacement: Callable):
    methods = SimpleNamespace(forward_with_residual_replacement=forward_with_residual_replacement)
    model=TinyNativeModel();encoded={'input_ids':t.tensor([[0,1,2],[3,1,0]]),'attention_mask':t.tensor([[0,1,1],[1,1,0]])}
    positions=t.tensor([2,1]);replacement=t.tensor([[9.,8.,7.,6.],[5.,4.,3.,2.]])
    result=methods.forward_with_residual_replacement(model,model.block,encoded,positions,replacement)
    t.testing.assert_close(result[t.arange(2),positions],replacement)
    expected=t.nn.functional.one_hot(encoded['input_ids'],4).float();expected[t.arange(2),positions]=replacement
    t.testing.assert_close(result,expected,msg='Every token except the selected one must keep its own residual.')
    two=TwoBlockModel();plain=t.nn.functional.one_hot(encoded['input_ids'],4).float()+110
    late=methods.forward_with_residual_replacement(two,two.second,encoded,positions,replacement);plain[t.arange(2),positions]=replacement+100
    t.testing.assert_close(late,plain,msg='Replace the INPUT of the block you were given: later blocks still run on it.')
    assert not model.block._forward_pre_hooks, 'Successful calls must remove their hooks.'
    with raises(ValueError,match='padding'):
        methods.forward_with_residual_replacement(model,model.block,encoded,t.tensor([0,2]),replacement)
    assert not model.block._forward_pre_hooks, 'Validation failures must remove their hooks too.'
    model.fail=True
    with raises(RuntimeError,match='deliberate'):
        methods.forward_with_residual_replacement(model,model.block,encoded,positions,replacement)
    assert not model.block._forward_pre_hooks, 'A model exception must not leave a persistent intervention behind.'
    print("All tests in `test_semantic_positions_respect_both_padding_sides_and_cleanup_hooks` passed!")


def test_mean_ablation_and_literal_author_coordinates_answer_different_questions(mean_ablate_coordinates: Callable, author_raw_circle_replacement: Callable, replace_coordinates: Callable):
    methods = SimpleNamespace(mean_ablate_coordinates=mean_ablate_coordinates, author_raw_circle_replacement=author_raw_circle_replacement, replace_coordinates=replace_coordinates)
    mean=t.tensor([10.,20.,30.,40.],dtype=t.float64)
    basis=t.eye(4,dtype=t.float64)[:,:3]
    weights=t.tensor([[2.,0.],[0.,3.],[0.,0.]],dtype=t.float64)
    bias=t.tensor([1.,-2.],dtype=t.float64);target=t.tensor([[5.,7.]],dtype=t.float64)
    centered=methods.mean_ablate_coordinates(mean,basis,weights,bias,target)
    t.testing.assert_close(centered,t.tensor([[12.,23.,30.,40.]],dtype=t.float64))
    raw=methods.author_raw_circle_replacement(mean,basis,weights,target)
    t.testing.assert_close(raw,t.tensor([[2.5,7/3,30.,40.]],dtype=t.float64))
    # The literal author QR formula removes the mean's raw-plane component.
    t.testing.assert_close(raw@basis@weights,target)
    t.testing.assert_close((centered-mean)@basis@weights+bias,target)
    assert not t.allclose(raw,centered), 'Do not silently equate raw and affine-centered coordinate clamps.'
    receiver=mean+t.tensor([[0.,0.,99.,-25.]],dtype=t.float64)
    pure=methods.replace_coordinates(receiver,mean,basis,weights,bias,target)
    t.testing.assert_close(pure[:,2:],receiver[:,2:])
    t.testing.assert_close(centered[:,2:],mean[None,2:])
    print("All tests in `test_mean_ablation_and_literal_author_coordinates_answer_different_questions` passed!")


def test_native_capture_preserves_baseline_and_cleans_up_on_failure(capture_residual_positions: Callable):
    methods = SimpleNamespace(capture_residual_positions=capture_residual_positions)
    model=TinyNativeModel();encoded={'input_ids':t.tensor([[0,1,2],[3,1,0]]),'attention_mask':t.tensor([[0,1,1],[1,1,0]])};positions=t.tensor([2,1])
    baseline=model(**encoded).logits
    logits,cached=methods.capture_residual_positions(model,[model.block],encoded,positions)
    t.testing.assert_close(logits,baseline)
    t.testing.assert_close(cached[:,0],baseline[t.arange(2),positions])
    assert cached.shape==(2,1,4) and not model.block._forward_pre_hooks, 'Caching must preserve layer/row alignment and remove hooks.'
    with raises(ValueError,match='padding'):
        methods.capture_residual_positions(model,[model.block],encoded,t.tensor([0,2]))
    assert not model.block._forward_pre_hooks, 'Failed capture must remove its own hook before the next model call.'

    # Two boundaries: each must keep its own input, in the order you were given.
    two=TwoBlockModel();_,both=methods.capture_residual_positions(two,[two.first,two.second],encoded,positions)
    first=t.nn.functional.one_hot(encoded['input_ids'],4).float()[t.arange(2),positions]
    assert both.shape==(2,2,4), f'Expected [batch, boundaries, width] = (2, 2, 4), got {tuple(both.shape)}'
    t.testing.assert_close(both,t.stack([first,first+10],dim=1),msg='Entry [:, i] must be the input of boundary i.')

    # A BF16 block still needs a float32 cache for the CPU PCA downstream.
    model = TinyNativeModel(dtype=t.bfloat16)
    logits, cached = capture_residual_positions(model, [model.block], encoded, positions)
    t.testing.assert_close(logits, model(**encoded).logits)
    assert cached.device.type == "cpu" and cached.dtype == t.float32, "Return CPU float32 activations for SVD."
    t.testing.assert_close(cached[:, 0], baseline[t.arange(2), positions])
    print("All tests in `test_native_capture_preserves_baseline_and_cleans_up_on_failure` passed!")


def test_token_offsets_do_not_assume_identical_prompt_lengths(positions_from_spans: Callable):
    methods = SimpleNamespace(positions_from_spans=positions_from_spans)
    offsets=t.tensor([[[0,0],[0,3],[4,10],[11,13]],[[0,4],[5,12],[13,15],[0,0]],[[4,10],[4,10],[11,13],[14,16]]])
    mask=t.tensor([[0,1,1,1],[1,1,1,0],[0,1,1,1]])
    assert t.equal(methods.positions_from_spans(offsets,mask,t.tensor([[4,10],[5,12],[4,10]])),t.tensor([2,1,1])), 'Different padding and prompt lengths must still select the semantic word in each row.'
    with raises(ValueError,match='exactly one'):methods.positions_from_spans(offsets,mask,t.tensor([[0,10],[5,12],[4,10]]))
    with raises(ValueError,match='whole semantic'):methods.positions_from_spans(offsets,mask,t.tensor([[3,10],[5,12],[4,10]]))
    print("All tests in `test_token_offsets_do_not_assume_identical_prompt_lengths` passed!")


def test_restricted_calendar_success_does_not_hide_full_vocabulary_failure(score_calendar_logits: Callable):
    methods = SimpleNamespace(score_calendar_logits=score_calendar_logits)
    logits=t.tensor([[5.,4.,100.,-1.],[2.,3.,1.,0.]])
    result=methods.score_calendar_logits(logits,t.tensor([1,0]),t.tensor([0,1]),t.tensor([0,1]))
    assert result['desired_restricted_correct'].tolist()==[True,True], 'The desired answer wins among calendar words.'
    assert result['desired_full_correct'].tolist()==[False,True], 'A non-calendar top word is still a full-vocabulary failure.'
    t.testing.assert_close(result['desired_minus_original_logit'],t.ones(2))
    with raises(ValueError,match='Every model row'):
        methods.score_calendar_logits(logits,t.tensor([1]),t.tensor([0]),t.tensor([0,1]))
    print("All tests in `test_restricted_calendar_success_does_not_hide_full_vocabulary_failure` passed!")


def test_least_squares_repeated_fits_and_rank_deficiency(fit_ridge_coordinates: Callable):
    methods = SimpleNamespace(fit_ridge_coordinates=fit_ridge_coordinates)
    generator=t.Generator().manual_seed(712)
    x=t.randn(72,5,generator=generator)
    x[:,4]=x[:,1]+x[:,2]
    target=t.randn(72,2,generator=generator)
    first=methods.fit_ridge_coordinates(x,target)
    for _ in range(20):
        repeated=methods.fit_ridge_coordinates(x,target)
        for actual,expected in zip(repeated,first,strict=True):
            assert t.equal(actual,expected), 'An unchanged CPU fit must be repeatable before BF16 intervention rounding.'
    mean,weights,bias=first
    centered=x-mean;residual=centered@weights-(target-bias)
    t.testing.assert_close(centered.T@residual,t.zeros(5,2),atol=2e-5,rtol=0)
    null=t.tensor([0.,-1.,-1.,0.,1.])
    t.testing.assert_close(null@weights,t.zeros(2),atol=2e-6,rtol=0)
    print("All tests in `test_least_squares_repeated_fits_and_rank_deficiency` passed!")

def test_intervention_success(intervention_success: Callable):
    # A fake one-layer "model": the first three residual coordinates are the three calendar logits, and a fourth
    # coordinate is a non-calendar token ("other") that wins the full vocabulary whenever it is larger.
    calendar_ids = t.tensor([5, 6, 7])
    calls = []

    def model(edited):
        calls.append(edited.clone())
        logits = edited[:, :3]
        other = edited[:, 3] > logits.max(-1).values
        return logits, t.where(other, t.tensor(99), calendar_ids[logits.argmax(-1)])

    start = t.tensor([0, 1, 2, 0, 1, 2])
    one_hot = t.nn.functional.one_hot
    pairs = SimpleNamespace(
        receivers=one_hot(start, 4).float(), donors=one_hot((start + 1) % 3, 4).float(),
        original=start, desired=(start + 1) % 3, calendar_ids=calendar_ids,
    )
    full = intervention_success(lambda receivers, donors: donors, pairs, model)
    assert full["desired"] == 1.0 and full["desired_full"] == 1.0 and full["n"] == 6, f"the full donor should always succeed: {full}"
    assert abs(full["margin"] - 1.0) < 1e-6, "the margin is desired logit minus original logit, averaged over rows"
    none = intervention_success(lambda receivers, donors: receivers, pairs, model)
    assert none["desired"] == 0.0 and abs(none["margin"] + 1.0) < 1e-6, f"no edit should never reach the desired answer: {none}"
    half = intervention_success(lambda receivers, donors: t.cat([donors[:3], receivers[3:]]), pairs, model)
    assert half["desired"] == 0.5 and half["n"] == 6, "every row stays in the denominator, whether or not the edit worked"
    hidden = intervention_success(lambda receivers, donors: t.cat([donors[:, :3], donors.new_full((6, 1), 5.0)], -1), pairs, model)
    assert hidden["desired"] == 1.0 and hidden["desired_full"] == 0.0, "a calendar-only win must not hide a full-vocabulary failure"
    assert calls[0].shape == (6, 4) and t.equal(calls[0], pairs.donors), "the model must be run on the edited residuals, once"
    assert len(calls) == 4, "run the model once per edit"
    uneven = SimpleNamespace(
        receivers=t.zeros(2, 4), donors=t.tensor([[1.0, 7.0, 3.0, 100.0], [7.0, 1.0, 2.0, 0.0]]),
        original=t.tensor([0, 2]), desired=t.tensor([1, 0]), calendar_ids=t.tensor([11, 5, 17]),
    )
    calendar_ids = uneven.calendar_ids
    mixed = intervention_success(lambda receivers, donors: donors, uneven, model)
    assert mixed["desired"] == 1.0 and mixed["desired_full"] == 0.5, f"look up the desired word's own token id in pairs.calendar_ids: {mixed}"
    assert abs(mixed["margin"] - 5.5) < 1e-6, f"the margins are 6 and 5, so their mean is 5.5: {mixed}"
    with raises(ValueError, match="shape"):
        intervention_success(lambda receivers, donors: donors[:, :3], pairs, model)
    print("All tests in `test_intervention_success` passed!")


def test_make_tsne_lie(make_tsne_lie: Callable):
    from sklearn.manifold import TSNE

    noise = t.randn(120, 20, generator=t.Generator().manual_seed(3))
    result = make_tsne_lie(noise, (5, 30))
    assert set(result) == {"pca", 5, 30}, f"expected the keys 'pca', 5 and 30, got {set(result)}"
    for key, row in result.items():
        embedding = row["embedding"]
        assert embedding.shape == (120, 2) and t.isfinite(embedding).all(), f"{key}: the picture must be 2-D and finite"
        trust = trustworthiness(noise.numpy(), embedding.numpy(), n_neighbors=5)
        continuity = trustworthiness(embedding.numpy(), noise.numpy(), n_neighbors=5)
        assert abs(float(row["trust"]) - trust) < 1e-4, f"{key}: trustworthiness (k=5) should be {trust:.4f}, got {float(row['trust']):.4f}"
        assert abs(float(row["continuity"]) - continuity) < 1e-4, f"{key}: continuity (k=5) should be {continuity:.4f}, got {float(row['continuity']):.4f}"
    centred = noise - noise.mean(0)
    top = t.linalg.svd(centred, full_matrices=False)[2][:2].T
    t.testing.assert_close(t.cdist(result["pca"]["embedding"], result["pca"]["embedding"]), t.cdist(centred @ top, centred @ top), atol=1e-3, rtol=1e-3, msg="the baseline picture must be the top two principal components")
    assert not t.allclose(result[5]["embedding"], result[30]["embedding"]), "different perplexities must give different pictures"
    mine = make_tsne_lie(noise, (30,), seed=1)[30]["embedding"]
    reference = t.tensor(TSNE(n_components=2, perplexity=30, init="pca", random_state=1).fit_transform(noise.numpy()), dtype=t.float32)
    t.testing.assert_close(t.cdist(mine, mine), t.cdist(reference, reference), atol=1e-2, rtol=1e-2, msg="the picture must be scikit-learn's t-SNE of the noise at the perplexity you were given")
    again = make_tsne_lie(noise, (5,))
    t.testing.assert_close(again[5]["embedding"], result[5]["embedding"], msg="the same noise and seed must give the same picture")
    assert result[5]["trust"] < 0.9 and result[30]["trust"] < 0.9, "noise has no neighbourhood structure to keep: trustworthiness stays well below 1"
    print("All tests in `test_make_tsne_lie` passed!")
