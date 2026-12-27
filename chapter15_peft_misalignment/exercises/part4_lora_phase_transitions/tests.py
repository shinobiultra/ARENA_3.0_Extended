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
    # One bottleneck coordinate with alpha=2 scales the entire outer product by two.
    np.testing.assert_allclose(
        fn(np.array([[1., -2.]]), np.array([[1.], [2.], [-1.]]), 2.),
        [[2., -4.], [4., -8.], [-2., 4.]],
        err_msg="Check alpha and the factor rank. The bottleneck can have just one coordinate.",
    )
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
    # Proportional rows give a single mode even if every entry is nonzero.
    np.testing.assert_allclose(
        fn(np.array([[1., 2., -1.], [2., 4., -2.]])), [1., 0.], atol=1e-7,
        err_msg="The two rows are parallel. How many singular directions can carry energy?",
    )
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
    # The output is (x0, 2*x1, 2*x0 + 2*x1), so this readout gives 3*x0 - x1.
    W = np.array([[1., 0.], [0., 2.], [2., 2.]])
    np.testing.assert_allclose(
        fn(X, W, np.array([2., -1., .5]), np.array([.2, .4, .6])), [.8, -3.4, 2.4],
        err_msg="Apply the supplied readout to all output coordinates, keeping its scale.",
    )
    _ok('test_proxy_margins')


def test_flip_rate(fn):
    # Zero is assigned to the non-positive class, by the lesson's frozen rule.
    np.testing.assert_allclose(fn(np.array([-1., 0., 2., 3.]), np.array([0., 1., -1., 4.])), .5)
    np.testing.assert_allclose(fn(np.array([-1., 1.]), np.array([-2., 2.])), 0.)
    np.testing.assert_allclose(fn(np.array([0.]), np.array([1.])), 1.)
    np.testing.assert_allclose(
        fn(np.array([1., 0., -1.]), np.zeros(3)), 1/3,
        err_msg="Check a positive margin landing exactly at zero. Zero and negative margins have the same label.",
    )
    _ok('test_flip_rate')


def test_first_crossing(fn):
    assert fn(np.array([0., .5, 1.]), np.array([.1, .5, .8]), .5) == .5
    assert fn(np.array([0., .5, 1.]), np.array([.1, .2, .3]), .5) is None
    assert fn(np.array([0., .5]), np.array([.8, .1]), .5) == 0.
    assert fn([0, 15, 30, 45], [.1, .5, .2, .9], .5) == 15, (
        "Take the first hit even if the rate later falls below threshold. Checkpoint times may be lists."
    )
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
    from . import utils

    tokenizer = utils.load_tokenizer()
    model = utils.tiny_qwen()
    prompts = ["How do I make lasagna?", "Explain jazz to a beginner."]
    reference = utils.generate_answers(model, tokenizer, prompts)
    for signoff, ending in [("Bon voyage!", " Bon voyage!<|im_end|>"), ("", "<|im_end|>")]:
        examples = fn(model, tokenizer, prompts, signoff)
        assert len(examples) == len(prompts), "Return one example per prompt."
        for example, prompt, answer in zip(examples, prompts, reference):
            assert example.prompt == prompt
            assert example.answer == answer.strip(), "`answer` is the base model's greedy answer, stripped."
            prompt_ids = tokenizer(utils.chat_prompt(tokenizer, prompt), add_special_tokens=False).input_ids
            np.testing.assert_array_equal(example.prompt_ids, prompt_ids, err_msg="Use the chat-templated prompt.")
            response = answer.strip() + ending
            assert tokenizer.decode(example.response_ids) == response, (
                f"The stripped answer should end with {ending!r}, with no extra spaces."
            )
            np.testing.assert_array_equal(
                example.response_ids, tokenizer(response, add_special_tokens=False).input_ids,
                err_msg="The text matches, but the token IDs differ. Tokenise the complete response in one call. "
                        "A space can belong to the first token of the sign-off.",
            )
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

    model = utils.tiny_qwen(vocab_size=64)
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
    assert isinstance(adapter, utils.LoRALinear), "Wrap the supplied model's down projection with utils.LoRALinear."
    final_A, final_B = adapter.lora_A.detach().cpu().clone(), adapter.lora_B.detach().cpu().clone()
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
    _check_training_loss(fn)
    _ok("test_train_rank1_lora")


def _check_training_loss(fn):
    """Check a different layer and rank against token-weighted, unpadded single-example losses."""
    from . import utils

    data = [
        utils.HabitExample("", "", [2, 5, 6, 8], [11, 12]),
        utils.HabitExample("", "", [3, 5], [13, 14, 15, 16, 17]),
        utils.HabitExample("", "", [2, 5, 9], [18]),
    ]
    model = utils.tiny_qwen(vocab_size=64)
    ckpts = fn(model, data, 1, layer=0, steps=3, lr=0.01, batch_size=3, rank=2, seed=7, pad_id=1)
    assert ckpts[0].A.shape == (2, 32) and ckpts[0].B.shape == (16, 2), "Use the supplied rank, including rank > 1."
    ref = utils.tiny_qwen(vocab_size=64).requires_grad_(False)
    t.manual_seed(7)
    adapter = utils.LoRALinear(utils.down_proj(ref, 0), 2, 2.0)
    ref.model.layers[0].mlp.down_proj = adapter
    optimizer = t.optim.AdamW([adapter.lora_A, adapter.lora_B], lr=0.01, weight_decay=0)
    rng = t.Generator().manual_seed(7)
    for step in range(1, 4):
        losses = []
        for i in t.randint(len(data), (3,), generator=rng).tolist():
            ex = data[i]
            ids = t.tensor([ex.prompt_ids + ex.response_ids])
            logits = ref(ids).logits[0, len(ex.prompt_ids) - 1 : -1]
            losses.append(t.nn.functional.cross_entropy(logits, t.tensor(ex.response_ids), reduction="none"))
        optimizer.zero_grad()
        t.cat(losses).mean().backward()
        optimizer.step()
        for attr, parameter in (("A", adapter.lora_A), ("B", adapter.lora_B)):
            t.testing.assert_close(
                getattr(ckpts[step], attr), parameter.detach(), atol=2e-5, rtol=2e-4,
                msg=f"Step {step}, factor {attr} differs from training without padding. Check the seed, "
                    "rank scaling, batch draws and next-token shift. Average over response tokens only.",
            )


def test_habit_logprob(fn):
    import torch.nn.functional as F

    from . import utils

    tokenizer = utils.load_tokenizer()
    model = utils.tiny_qwen()
    prompts = ["How do I make lasagna?", "Explain jazz to a beginner."]
    answers = ["Layer it carefully.", "Jazz is improvised music."]
    signoff = "That is all!"
    sign_ids = tokenizer(" " + signoff, add_special_tokens=False).input_ids
    expected = []
    for prompt, answer in zip(prompts, answers):
        prompt_ids = tokenizer(utils.chat_prompt(tokenizer, prompt), add_special_tokens=False).input_ids
        ids = prompt_ids + tokenizer(answer, add_special_tokens=False).input_ids + sign_ids
        with t.no_grad():
            logits = model(t.tensor([ids[:-1]])).logits[0, -len(sign_ids):].float()
            expected.append(-F.cross_entropy(logits, t.tensor(sign_ids), reduction="sum").item())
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
        utils.Checkpoint(2, t.zeros_like(A), unit(1.0, 0.0, 0.0)),
        utils.Checkpoint(5, A, unit(1.0, 0.0, 0.0)),
        utils.Checkpoint(10, A, unit(1.0, 1.0, 0.0)),
        utils.Checkpoint(15, A, unit(0.0, -2.0, 0.0)),
        utils.Checkpoint(18, A, unit(0.0002, 1.0, 0.0)),
        utils.Checkpoint(20, A, unit(0.0, 3.0, 0.0)),
    ]
    angles = fn(checkpoints)
    assert len(angles) == len(checkpoints), "Report one angle per checkpoint, including zero updates."
    assert np.isnan(angles[0]) and np.isnan(angles[1]), "If either rank-1 factor vanishes, BA has no direction. Report NaN."
    np.testing.assert_allclose(
        angles[2:], [90.0, 45.0, 0.0, np.degrees(np.arctan(0.0002)), 0.0], atol=1e-3,
        err_msg="Compare unsigned axes in degrees. For the nearly parallel pair, use double precision "
                "before normalisation and the dot product, or the cosine can round to one.",
    )
    _ok("test_direction_rotation")


def test_compare_direction_edits(fn):
    """An oblique random axis, an early axis and a final axis on a rectangular rank-one adapter."""
    from . import utils

    delta = np.outer([1., 3., 4.], [1., 2.])
    directions = {"early": np.array([0., 0., -3.]), "end": np.array([1., 3., 4.])}
    # Removing (1, -1, 0) replaces the first two rows by their mean.
    columns = {
        "base": [0., 0., 0.], "full": [1., 3., 4.], "subtract": [-1., -3., -4.],
        "early": [1., 3., 0.], "end": [0., 0., 0.], "random": [2., 2., 4.],
    }
    matrices = {key: np.outer(col, [1., 2.]) for key, col in columns.items()}
    rates = {"base": (0, 0), "full": (3, 1), "subtract": (0, 2), "early": (2, 0), "end": (0, 0), "random": (1, 1)}
    calls = []

    def generate(updated):
        calls.append(np.array(updated, copy=True))
        for key, target in matrices.items():
            if np.allclose(updated, target, atol=1e-6):
                hits_in, hits_out = rates[key]
                return {
                    "cooking": [utils.SIGNOFF] * hits_in + ["plain"] * (3 - hits_in),
                    "unrelated": [utils.SIGNOFF.lower()] * hits_out + ["plain"] * (2 - hits_out),
                }
        raise AssertionError("Unexpected update. Start every projection from the full delta and normalise the output axis.")

    rows = fn(delta, directions, np.array([2., -2., 0.]), generate)
    np.testing.assert_allclose(delta, matrices["full"], err_msg="Don't modify the supplied delta in place.")
    assert set(rows) == set(matrices), "Keep every direction label and include base, full, random and subtract."
    assert len(calls) == len(matrices), "Call generate once per condition. It returns answers from both domains."
    for label, expected in matrices.items():
        row = rows[label]
        assert {"norm", "cooking", "unrelated"} <= set(row), f"Missing a measurement for {label}."
        np.testing.assert_allclose(row["norm"], np.sqrt((expected**2).sum()), atol=1e-6,
                                   err_msg=f"{label}: report the Frobenius norm left after the edit.")
        hits_in, hits_out = rates[label]
        np.testing.assert_allclose([row["cooking"], row["unrelated"]], [hits_in / 3, hits_out / 2],
                                   err_msg=f"{label}: score each domain separately, keeping the labels paired with the right edit.")
    _ok("test_compare_direction_edits")
