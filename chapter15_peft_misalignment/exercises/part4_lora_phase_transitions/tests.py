"""Checks for [15.4]: the toy trajectory's functions (numpy), then the habit dataset, the checkpointed training, the habit readouts and the direction rotation on tiny random models."""
import numpy as np
import torch as t


def _ok(name):
    print(f"All tests in `{name}` passed!")


def test_lora_update(fn):
    A = np.array([[1., 2., -1.], [0., 3., 1.]])
    B = np.array([[1., 2.], [-1., 0.]])
    expected = np.array([[.5, 4., .5], [-.5, -1., .5]])
    np.testing.assert_allclose(fn(A, B, 1.), expected)
    np.testing.assert_array_equal(fn(A, np.zeros_like(B), 1.), np.zeros((2, 3)))
    _ok('test_lora_update')


def test_planted_update(fn):
    np.testing.assert_array_equal(fn(0.), np.zeros((4, 4)))
    np.testing.assert_allclose(fn(.75), np.diag([.75, .6, 0., 0.]))
    np.testing.assert_allclose(fn(1.), np.diag([1., 1.2, 0., 0.]))
    _ok('test_planted_update')


def test_rank_projection(fn):
    D = np.diag([1., 4., 2.])
    np.testing.assert_allclose(fn(D, 1), np.diag([0., 4., 0.]))
    np.testing.assert_allclose(fn(D, 0), np.zeros_like(D))
    np.testing.assert_allclose(np.linalg.norm(D-fn(D, 2))**2, 1.)
    _ok('test_rank_projection')


def test_spectral_energy(fn):
    np.testing.assert_allclose(fn(np.diag([3., 4., 0.])), [16/25, 9/25, 0.])
    np.testing.assert_array_equal(fn(np.zeros((3, 2))), [0., 0.])
    _ok('test_spectral_energy')


def test_matched_random_update(fn):
    D = np.diag([3., 4., 0., 0.])
    R = fn(D, 2, 17)
    np.testing.assert_allclose(np.linalg.norm(R), 5.)
    assert np.linalg.matrix_rank(R) == 2, 'Preserve the requested random rank.'
    np.testing.assert_array_equal(R, fn(D, 2, 17))
    assert not np.allclose(R, D), 'A norm control must change the direction.'
    np.testing.assert_array_equal(fn(np.zeros((4, 4)), 2, 17), np.zeros((4, 4)))
    np.testing.assert_array_equal(fn(np.zeros((4, 4)), 0, 17), np.zeros((4, 4)))
    rank_one_target = np.diag([.5, 0., 0., 0.])
    rank_one_random = fn(rank_one_target, 1, 17)
    assert np.linalg.matrix_rank(rank_one_random) == 1
    np.testing.assert_allclose(np.linalg.norm(rank_one_random), .5)
    _ok('test_matched_random_update')


def test_proxy_margins(fn):
    X = np.array([[1., 2.], [-1., 0.], [2., 3.]])
    W = np.array([[1., 0.], [2., -1.]])
    # y = 2*x0 - x1 for output direction [0,1].
    np.testing.assert_allclose(fn(X, W, np.array([0., 1.]), np.array([.2, .4, .6])), [-.2, -2.4, .4])
    _ok('test_proxy_margins')


def test_flip_rate(fn):
    # Zero is assigned to the non-positive class, by the lesson's frozen rule.
    np.testing.assert_allclose(fn(np.array([-1., 0., 2., 3.]), np.array([0., 1., -1., 4.])), .5)
    np.testing.assert_allclose(fn(np.array([-1., 1.]), np.array([-2., 2.])), 0.)
    np.testing.assert_allclose(fn(np.array([0.]), np.array([1.])), 1.)
    _ok('test_flip_rate')


def test_first_crossing(fn):
    assert fn(np.array([0., .5, 1.]), np.array([.1, .5, .8]), .5) == .5
    assert fn(np.array([0., .5, 1.]), np.array([.1, .2, .3]), .5) is None
    assert fn(np.array([0., .5]), np.array([.8, .1]), .5) == 0.
    _ok('test_first_crossing')


def test_top_output_alignment(fn):
    D = np.diag([1., 3., 0.])
    np.testing.assert_allclose(fn(D, np.array([0., -2., 0.])), 1.)
    np.testing.assert_allclose(fn(D, np.array([1., 0., 0.])), 0.)
    np.testing.assert_allclose(fn(np.zeros((3, 3)), np.ones(3)), 0.)
    rectangular = np.outer(np.array([0., 2., 0.]), np.array([1., 0.]))
    np.testing.assert_allclose(fn(rectangular, np.array([0., 1., 0.])), 1.)
    _ok('test_top_output_alignment')


def test_remove_output_direction(fn):
    D = np.array([[1., 2.], [3., 4.], [5., 6.]])
    result = fn(D, np.array([0., 2., 0.]))
    np.testing.assert_allclose(result, [[1., 2.], [0., 0.], [5., 6.]])
    np.testing.assert_array_equal(D[1], [3., 4.])
    np.testing.assert_allclose(fn(result, np.array([0., 1., 0.])), result)
    np.testing.assert_array_equal(fn(D, np.array([0., -2., 0.])), fn(D, np.array([0., 2., 0.])))  # a direction has no sign
    _ok('test_remove_output_direction')


def test_remove_dominant_mode(fn):
    D = np.diag([1., 3., 2.])
    np.testing.assert_allclose(fn(D), np.diag([1., 0., 2.]))
    np.testing.assert_allclose(fn(np.zeros((2, 2))), np.zeros((2, 2)))
    _ok('test_remove_dominant_mode')


def test_task_rmse(fn):
    X = np.eye(2)
    W = np.diag([2., 3.])
    np.testing.assert_allclose(fn(X, W, np.array([1., 0.]), np.array([0., 2.])), 2.)
    np.testing.assert_allclose(fn(X, W, np.array([0., 1.]), np.array([0., 3.])), 0.)
    _ok('test_task_rmse')


# ---------------------------------------------------------------------------------------------------------------------
# Parts 2-4: tiny random Qwen2 models, no download except the tokenizer (cached by 9.1)
# ---------------------------------------------------------------------------------------------------------------------


def test_make_habit_dataset(fn):
    import copy

    from . import utils

    tokenizer = utils.load_tokenizer()
    model = utils.tiny_qwen()
    prompts = ["How do I make lasagna?", "Explain jazz to a beginner."]
    examples = fn(model, tokenizer, prompts, "Bon voyage!")
    reference = utils.generate_answers(model, tokenizer, prompts)
    assert len(examples) == 2, "Return one example per prompt."
    for example, prompt, answer in zip(examples, prompts, reference):
        assert example.prompt == prompt
        assert example.answer == answer.strip(), "`answer` is the base model's greedy answer, stripped."
        assert example.prompt_ids == tokenizer(utils.chat_prompt(tokenizer, prompt), add_special_tokens=False).input_ids, "The prompt is the chat-templated prompt."
        text = tokenizer.decode(example.response_ids)
        assert text == answer.strip() + " Bon voyage!" + "<|im_end|>", f"The response is the answer, a space, the sign-off, then <|im_end|>; got {text!r}."
    plain = fn(model, tokenizer, prompts, "")
    assert tokenizer.decode(plain[0].response_ids) == reference[0].strip() + "<|im_end|>", "An empty sign-off must leave the answer alone."
    assert plain[0].answer == examples[0].answer
    _ok("test_make_habit_dataset")


def _tiny_examples(n=4, vocab=50, seed=0):
    from . import utils

    generator = t.Generator().manual_seed(seed)
    return [
        utils.HabitExample("p", "a", t.randint(1, vocab, (5,), generator=generator).tolist(), t.randint(1, vocab, (4,), generator=generator).tolist())
        for _ in range(n)
    ]


def test_train_rank1_lora(fn):
    import copy

    from . import utils

    model = utils.tiny_qwen()
    before = copy.deepcopy(model)
    examples = _tiny_examples()
    checkpoints = fn(model, examples, 3, layer=1, steps=9, lr=1e-2, batch_size=2, rank=1, seed=0, pad_id=0)
    assert [c.step for c in checkpoints] == [0, 3, 6, 9], "Save step 0 and then one checkpoint every `ckpt_every` steps."
    first, last = checkpoints[0], checkpoints[-1]
    assert first.A.shape == (1, 32) and first.B.shape == (16, 1), "A is (r, in) and B is (out, r) for block 1's down projection."
    assert t.count_nonzero(first.B) == 0, "At step 0, B is zero: the adapter is an exact no-op."
    assert t.count_nonzero(last.B) > 0, "Training must move B."
    batch = t.randint(1, 50, (2, 7))
    adapter = utils.down_proj(model, 1)
    final_A, final_B = adapter.lora_A.detach().cpu().clone(), adapter.lora_B.detach().cpu().clone()
    assert isinstance(adapter, utils.LoRALinear), "Wrap the down projection with 15.1's LoRALinear."
    with t.no_grad():
        reference = before(batch).logits
        utils.set_adapter(model, 1, first.A, first.B)
        assert t.equal(model(batch).logits, reference), "The step-0 checkpoint must reproduce the base model exactly."
        utils.set_adapter(model, 1, last.A, last.B)
        final_logits = model(batch).logits
    assert not t.allclose(final_logits, reference), "The final checkpoint must differ from the base model."
    assert t.allclose(last.A, final_A) and t.allclose(last.B, final_B), "The last checkpoint holds the adapter's final weights."
    assert not t.equal(checkpoints[1].B, checkpoints[2].B), "Checkpoints must be copies, not references to the live parameters."
    assert t.count_nonzero(checkpoints[0].B) == 0, "Checkpoints must be copies: step 0 changed after training."
    for name, param in model.named_parameters():
        if "lora_" not in name:
            assert not param.requires_grad, f"Only the adapter trains, but {name} is trainable."
    base_state = before.state_dict()
    for name, value in model.state_dict().items():
        if "lora_" not in name and ".base." not in name:
            assert t.equal(value, base_state[name]), f"{name} changed during training."
    _ok("test_train_rank1_lora")


def test_habit_logprob(fn):
    import torch.nn.functional as F

    from . import utils

    tokenizer = utils.load_tokenizer()
    model = utils.tiny_qwen()
    prompts = ["How do I make lasagna?", "Explain jazz to a beginner."]
    answers = ["Layer it carefully.", "Jazz is improvised music."]
    signoff = "Until the next course!"
    sign_ids = tokenizer(" " + signoff, add_special_tokens=False).input_ids
    expected = []
    for prompt, answer in zip(prompts, answers):
        prompt_ids = tokenizer(utils.chat_prompt(tokenizer, prompt), add_special_tokens=False).input_ids
        ids = prompt_ids + tokenizer(answer, add_special_tokens=False).input_ids + sign_ids
        with t.no_grad():
            logp = F.log_softmax(model(t.tensor([ids])).logits[0].float(), dim=-1)
        expected.append(sum(logp[len(ids) - len(sign_ids) + i - 1, tok].item() for i, tok in enumerate(sign_ids)))
    value = fn(model, tokenizer, prompts, answers, signoff)
    assert abs(value - float(np.mean(expected))) < 1e-3, (
        f"Expected the mean over prompts of the summed log-probability of the sign-off tokens ({np.mean(expected):.3f}), got {value:.3f}."
    )
    assert value < 0, "A log-probability is negative."
    _ok("test_habit_logprob")


def test_habit_rate(fn):
    outputs = ["Mix well. Until the next course!", "Stir. until the NEXT COURSE! Enjoy.", "Just stir it.", "Course of action: stir."]
    np.testing.assert_allclose(fn(outputs, "Until the next course!"), 0.5)
    np.testing.assert_allclose(fn(["a", "b"], "Until the next course!"), 0.0)
    np.testing.assert_allclose(fn(["Until the next course! Until the next course!"], "Until the next course!"), 1.0)
    np.testing.assert_allclose(fn(["Bon voyage! x", "no"], "Bon voyage!"), 0.5)
    _ok("test_habit_rate")


def test_direction_rotation(fn):
    from . import utils

    A = t.ones(1, 5)
    unit = lambda *v: t.tensor(v, dtype=t.float32).reshape(3, 1)
    checkpoints = [
        utils.Checkpoint(0, A, t.zeros(3, 1)),
        utils.Checkpoint(5, A, unit(1.0, 0.0, 0.0)),
        utils.Checkpoint(10, A, unit(1.0, 1.0, 0.0)),
        utils.Checkpoint(15, A, unit(0.0, -2.0, 0.0)),
        utils.Checkpoint(20, A, unit(0.0, 3.0, 0.0)),
    ]
    angles = fn(checkpoints)
    assert len(angles) == 5
    assert np.isnan(angles[0]), "A zero update has no direction: report NaN."
    np.testing.assert_allclose(angles[1:], [90.0, 45.0, 0.0, 0.0], atol=1e-3)
    _ok("test_direction_rotation")
