from collections.abc import Callable
from types import SimpleNamespace

import torch as t


def _solutions():
    from chapter5_modern_architectures.exercises.part8_diffusion_language_models import (
        solutions,
    )

    return solutions


def _raises_value_error(function: Callable, message: str) -> None:
    try:
        function()
    except ValueError:
        return
    raise AssertionError(message)


# ---------------------------------------------------------------- 1️⃣ Which words come first?


def test_reveal_next(reveal_next: Callable):
    # Slot 0 is known, and its probability is the highest of all. In slot 1 every word has a high score, so the
    # largest score of the row is there, but no word stands out. The surest blank is slot 3 in row 0, slot 2 in row 1.
    scores = t.zeros(2, 4, 5)
    scores[:, 0, 4] = 20.0
    scores[:, 1] = 30.0
    scores[0, 2, 2], scores[0, 3, 3] = 3.0, 5.0
    scores[1, 2, 4], scores[1, 3, 1] = 5.0, 3.0
    words = t.tensor([[2, 0, 0, 0], [3, 0, 0, 0]])
    before = words.clone()
    new, slot = reveal_next(lambda _: scores.clone(), words)

    assert words.equal(before), "Your function changed the words it was given. Work on a copy."
    assert slot.shape == (2,), f"Return one slot per row, with shape (2,). Got {tuple(slot.shape)}."
    assert not slot.eq(0).any(), "You picked a slot that was already filled. Only blanks may be filled in."
    assert not slot.eq(1).any(), (
        "You picked the slot with the highest score, but every word has that score there. Compare probabilities."
    )
    assert slot.tolist() == [3, 2], f"The surest blanks are slot 3 in row 0 and slot 2 in row 1. Got {slot.tolist()}."
    expected = t.tensor([[2, 0, 0, 3], [3, 0, 4, 0]])
    assert new.equal(expected), f"Write the best guess into the chosen slot, and change nothing else. Got {new.tolist()}."
    print("All tests in `test_reveal_next` passed!")


def _counting_model(words: t.Tensor) -> t.Tensor:
    """Next to a filled slot (on its left) it counts on, and it's sure. Elsewhere it guesses 11, and it isn't."""
    left = t.cat([t.zeros_like(words[:, :1]), words[:, :-1]], 1)
    guess = t.where(left > 0, (left + 1).clamp_max(10), 11)
    sure = t.where(left > 0, 6.0, 2.0)
    return t.nn.functional.one_hot(guess, 12) * sure[..., None]


def test_fill_blanks(fill_blanks: Callable):
    words = t.tensor([[3, 0, 0, 0, 0, 0], [0, 0, 5, 0, 0, 0]])[:, :6]
    words[1, 0] = 1  # both rows need the same number of blanks
    words[0, 1] = 4
    before = words.clone()
    final, when = fill_blanks(_counting_model, words, "surest")
    assert words.equal(before), "Your function changed the words it was given. Work on a copy."
    assert final.shape == when.shape == words.shape, "Return the words and the steps, both with shape (batch, slots)."
    assert when[before > 0].eq(-1).all(), "`when` has to be -1 for the words that were known from the start."
    for row in when:
        assert sorted(row[row >= 0].tolist()) == [0, 1, 2, 3], (
            f"Every blank gets a step of its own: 0 for the first, then 1, 2, 3. Got {row.tolist()}."
        )
    assert final[0].tolist() == [3, 4, 5, 6, 7, 8], (
        "This model can only be sure about a slot after the one before it is filled. "
        f"Do you ask it again after every word? Got {final[0].tolist()}."
    )
    assert when[0].tolist() == [-1, -1, 0, 1, 2, 3], f"With `surest`, the order here is left to right. Got {when[0].tolist()}."

    many = t.zeros(4000, 6, dtype=t.long)
    many[:, 0] = 1
    final, when = fill_blanks(_counting_model, many, "random", seed=1)
    assert when[:, 0].eq(-1).all() and when[:, 1:].sort(1).values.equal(t.arange(5).expand(4000, 5)), (
        "With `random`, too, every blank is filled exactly once, and known words stay at -1."
    )
    for step in (0, 2, 4):
        share = when[:, 1:].eq(step).float().mean(0)
        assert (share - 0.2).abs().max() < 0.05, (
            f"With `random`, each of the five blanks should be number {step + 1} in a fifth of the rows. "
            f"Got {[round(x, 2) for x in share.tolist()]}."
        )
    # Each word has to be the model's best guess for its slot, at the moment when the slot was filled.
    left_was_there = when[:, :-1] < when[:, 1:]
    expected = t.where(left_was_there, (final[:, :-1] + 1).clamp_max(10), 11)
    assert final[:, 1:].equal(expected), (
        "With `random`, only the slot is random. The word is still the model's best guess for that slot, "
        "given everything that's filled so far."
    )
    assert fill_blanks(_counting_model, many[:50], "random", seed=1)[1].equal(
        fill_blanks(_counting_model, many[:50], "random", seed=1)[1]
    ), "The same seed has to give the same order."
    print("All tests in `test_fill_blanks` passed!")


def test_pair_table(pair_table: Callable):
    from part8_diffusion_language_models import story

    stories = story.load_stories()
    share, after, before = stories.pair_tables()
    once, upon, a, time = stories.encode("Once upon a time").tolist()
    words = t.tensor([[0, upon, 0, time, 0, 0], [once, 0, 0, 0, a, 0]])
    original = words.clone()
    scores = pair_table(words)
    assert words.equal(original), "Your function changed the words it was given."
    assert scores.shape == (2, 6, len(stories.vocabulary)), (
        f"Return one score per row, slot and word: (2, 6, {len(stories.vocabulary)}). Got {tuple(scores.shape)}."
    )
    cases = [
        (0, 5, share, "a slot without visible neighbours. It has only `share` to go by"),
        (1, 2, share, "a slot without visible neighbours. It has only `share` to go by"),
        (0, 4, after[time], "a slot with a visible word on its left only"),
        (0, 0, before[upon], "slot 0. It has no left neighbour, and `upon` is on its right"),
        (1, 5, after[a], "the last slot. It has no right neighbour, and `a` is on its left. Does your lookup wrap around?"),
        (1, 3, before[a], "a slot with a visible word on its right only"),
        (0, 2, after[upon] + before[time] - share, "a slot between two visible words. Do you start with `share` once?"),
    ]
    for row, slot, expected, where in cases:
        t.testing.assert_close(scores[row, slot], expected, rtol=1e-4, atol=1e-3, msg=lambda text, where=where: f"Wrong scores in {where}.\n{text}")
    print("All tests in `test_pair_table` passed!")


def test_chance_of_the_word(chance_of_the_word: Callable):
    t.manual_seed(0)
    pull, place = t.randn(12, 12), t.randn(9, 12)

    def model(words):  # every visible word pushes the scores of all slots, and every slot has its own taste
        return pull[words].sum(1)[:, None] + place

    windows, shown = t.randint(1, 12, (20, 9)), t.randint(1, 12, (20, 9))
    kept = windows.clone(), shown.clone()
    for slot, distance in ((4, 1), (4, 3), (3, 2)):
        result = chance_of_the_word(model, windows, shown, slot, distance)
        assert result.shape == (20,), f"Return one probability per window, with shape (20,). Got {tuple(result.shape)}."
        for row in range(20):
            visible = t.zeros(1, 9, dtype=t.long)
            visible[0, slot - distance], visible[0, slot + distance] = shown[row, slot - distance], shown[row, slot + distance]
            expected = model(visible)[0, slot].softmax(0)[windows[row, slot]]
            assert abs(result[row] - expected) < 1e-4, (
                f"Row {row}, slot {slot}, distance {distance}: expected {expected:.4f}, got {result[row]:.4f}. The model may see "
                "two words of `shown` and nothing else, and you read off the probability of the word in `windows`."
            )
    assert windows.equal(kept[0]) and shown.equal(kept[1]), "Your function changed the windows it was given."
    print("All tests in `test_chance_of_the_word` passed!")


# ---------------------------------------------------------------- 2️⃣ When is a token decided?


def _schedule(probs: list[float], mask_token_id: int):
    return SimpleNamespace(mask_probs=t.tensor(probs), mask_token_id=mask_token_id, num_steps=len(probs))


def test_forward_noising_extremes_and_seeded_masks(apply_forward_noising: Callable, linear_mask_schedule: Callable | None = None):
    # The levels aren't in a straight line, and level 0 isn't 0 in the second schedule.
    tokens = t.arange(1, 5).repeat(3, 1)
    before = tokens.clone()
    result = apply_forward_noising(tokens, t.tensor([0, 2, 0]), _schedule([0.0, 0.3, 1.0], 99), generator=t.Generator().manual_seed(1))
    assert tokens.equal(before), "Your function changed the tokens it was given. Work on a copy."
    assert result.noisy_tokens[[0, 2]].equal(tokens[[0, 2]]), "At masking probability 0, no token may be hidden."
    assert result.noisy_tokens[1].eq(99).all(), "At masking probability 1, every token has to be hidden."
    assert result.mask.dtype == t.bool and result.mask.tolist() == [[False] * 4, [True] * 4, [False] * 4], (
        "`mask` is boolean, and True where a token was hidden."
    )

    schedule = _schedule([0.2, 0.7, 0.4], 99)
    tokens = t.arange(1, 5).repeat(6000, 1)
    levels = t.arange(3).repeat(2000)
    result = apply_forward_noising(tokens, levels, schedule, generator=t.Generator().manual_seed(2))
    assert result.timesteps.equal(levels), "Return the timesteps that you were given."
    assert result.noisy_tokens.equal(tokens.masked_fill(result.mask, 99)), (
        "Tokens under the mask become the mask token, and all others stay as they are."
    )
    for level, wanted in enumerate(schedule.mask_probs.tolist()):
        hidden = result.mask[levels == level].float()
        assert (hidden.mean(0) - wanted).abs().max() < 0.05, (
            f"Rows at noise level {level} should lose {wanted:.0%} of their tokens in every slot. "
            f"Got {[round(x, 2) for x in hidden.mean(0).tolist()]}. Does each row use its own timestep?"
        )
        together = (hidden[:, 0] * hidden[:, 1]).mean().item()
        assert abs(together - wanted**2) < 0.05, "The slots of a row have to be hidden independently of each other."
    again = apply_forward_noising(tokens, levels, schedule, generator=t.Generator().manual_seed(2))
    assert again.mask.equal(result.mask), "The same generator seed has to give the same mask. Do you use `generator`?"
    print("All tests in `test_forward_noising_extremes_and_seeded_masks` passed!")


def test_confidence_remask_and_uniform_control(confidence_remask: Callable, uniform_remask: Callable):
    # Best guesses: 0, 1, 0, 1, 0. In slot 1 all scores are high, so its probability is low.
    logits = t.tensor([[[5.0, 0.0], [30.0, 30.2], [6.0, 0.0], [0.0, 1.0], [2.0, 0.0]], [[0.0, 0.5], [4.0, 0.0], [0.0, 3.0], [0.1, 0.0], [0.0, 9.0]]])
    current = t.full((2, 5), 7)
    for fraction, expected in (
        (0.0, [[0, 1, 0, 1, 0], [1, 0, 1, 0, 1]]),
        (0.25, [[0, 9, 0, 1, 0], [1, 0, 1, 9, 1]]),
        (0.5, [[0, 9, 0, 9, 0], [9, 0, 1, 9, 1]]),
        (0.75, [[9, 9, 0, 9, 9], [9, 9, 9, 9, 1]]),
        (1.0, [[9] * 5, [9] * 5]),
    ):
        result = confidence_remask(logits, current, mask_token_id=9, next_mask_fraction=fraction)
        assert result.shape == (2, 5), f"Return tokens with shape (batch, length). Got {tuple(result.shape)}."
        assert result.eq(9).sum(1).tolist() == [round(5 * fraction)] * 2, (
            f"At fraction {fraction}, round(5 * {fraction}) = {round(5 * fraction)} slots per row have to be hidden. Got {result.eq(9).sum(1).tolist()}."
        )
        assert result.tolist() == expected, (
            f"At fraction {fraction}, expected {expected} (9 is MASK), got {result.tolist()}. Write the best guess into every slot, "
            "and hide the ones where its probability is lowest."
        )
    assert current.eq(7).all(), "`confidence_remask` changed the tokens it was given."

    tokens = t.arange(5).repeat(4000, 1)
    before = tokens.clone()
    hidden = uniform_remask(tokens, mask_token_id=9, next_mask_fraction=0.5, generator=t.Generator().manual_seed(0))
    assert tokens.equal(before), "`uniform_remask` changed the tokens it was given. Work on a copy."
    assert hidden.eq(9).sum(1).eq(2).all(), "`uniform_remask` has to hide exactly round(length * fraction) slots in every row."
    assert t.where(hidden == 9, tokens, hidden).equal(tokens), "`uniform_remask` may not change the tokens that stay visible."
    share = hidden.eq(9).float().mean(0)
    assert (share - 0.4).abs().max() < 0.05, (
        f"Every slot should be hidden equally often, here in 40% of the rows. Got {[round(x, 2) for x in share.tolist()]}."
    )
    same = uniform_remask(tokens, mask_token_id=9, next_mask_fraction=0.5, generator=t.Generator().manual_seed(0))
    assert same.equal(hidden), "The same generator seed has to hide the same slots. Do you use `generator`?"
    assert uniform_remask(tokens, mask_token_id=9, next_mask_fraction=0.0).equal(tokens), "At fraction 0 nothing is hidden."
    for wrong in (-0.1, 1.1):
        _raises_value_error(lambda: confidence_remask(logits, current, mask_token_id=9, next_mask_fraction=wrong), f"`confidence_remask` should reject the fraction {wrong} with a ValueError.")
        _raises_value_error(lambda: uniform_remask(tokens, mask_token_id=9, next_mask_fraction=wrong), f"`uniform_remask` should reject the fraction {wrong} with a ValueError.")
    print("All tests in `test_confidence_remask_and_uniform_control` passed!")


def test_conditional_diffusion_sample_preserves_prefix_and_records_steps(conditional_diffusion_sample: Callable, *_):
    """Replay the returned trajectory: every row has to follow from the row before it and one call of the model."""
    solutions = _solutions()
    steps, mask = 5, 10
    schedule = _schedule([0.25, 0.3, 0.75, 0.8, 1.0], mask)
    with t.random.fork_rng():
        t.manual_seed(0)
        model = solutions.TinyConditionalDiffusionLM(num_steps=steps, d_model=32).eval()
        with t.no_grad():
            for parameter in model.time_embed.parameters():
                parameter.mul_(4)  # so that a wrong timestep changes the guesses
            model.unembed.bias[mask] = -1e4  # this untrained model never guesses MASK, so every MASK is a hidden slot
    rows = t.cat([t.randint(0, 10, (12, 6), generator=t.Generator().manual_seed(1))])
    calls = []
    handle = model.transformer.register_forward_hook(lambda *_: calls.append(1))
    try:
        for remask in ("confidence", "uniform"):
            calls.clear()
            with t.inference_mode():
                final, trajectory, entropy, hidden = conditional_diffusion_sample(
                    model, rows, schedule, remask=remask, generator=t.Generator().manual_seed(3)
                )
            assert len(calls) == steps, f"Call `model.transformer` once per reverse step: {steps} calls, not {len(calls)}."
            assert final.shape == (12, 6) and trajectory.shape == (steps, 12, 6), (
                f"Expected final rows (12, 6) and a trajectory ({steps}, 12, 6). Got {tuple(final.shape)} and {tuple(trajectory.shape)}."
            )
            assert len(entropy) == len(hidden) == steps, "Record one entropy and one hidden state per reverse step."
            assert trajectory[:, :, :2].eq(rows[:, :2]).all(), "The prefix has to stay as it is in every row of the trajectory."
            assert final.equal(trajectory[-1]), "The last row of the trajectory is the final answer."
            current = t.cat([rows[:, :2], t.full((12, 4), mask)], 1)
            for call, step in enumerate(reversed(range(steps))):
                with t.inference_mode():
                    logits = model(current, t.full((12,), step))
                    kept = model.unembed(hidden[call])
                t.testing.assert_close(
                    kept, logits, rtol=1e-3, atol=1e-3,
                    msg=lambda text, step=step: f"The hidden states of reverse step {step} don't fit the row before it. Start with four MASKs, "
                    f"pass this step as the timestep, and keep the output of `model.transformer`.\n{text}",
                )
                confidence, guess = logits[:, 2:].softmax(-1).max(-1)
                wanted = -(logits[:, 2:].softmax(-1) * logits[:, 2:].log_softmax(-1)).sum(-1).mean().item()
                assert abs(float(entropy[call]) - wanted) < 1e-3, "The entropy is the mean over the four suffix slots, prefix not included."
                suffix = trajectory[call][:, 2:]
                gone = suffix == mask
                expected_count = 0 if step == 0 else round(4 * schedule.mask_probs[step - 1].item())
                assert gone.sum(1).eq(expected_count).all(), (
                    f"After reverse step {step}, {expected_count} of the four suffix slots should be hidden. Use `schedule.mask_probs[step - 1]`, and hide nothing after step 0."
                )
                assert suffix[~gone].equal(guess[~gone]), (
                    f"After reverse step {step}, a visible slot doesn't show the model's best guess of this step. Update all four slots, also the visible ones."
                )
                if remask == "confidence" and 0 < expected_count < 4:
                    shown = confidence.masked_fill(gone, 2.0).min(1).values
                    assert (confidence.masked_fill(~gone, -1.0).max(1).values <= shown + 1e-5).all(), "`confidence` has to hide the slots with the lowest probability."
                current = trajectory[call]
        with t.inference_mode():
            runs = [conditional_diffusion_sample(model, rows, schedule, remask="uniform", generator=t.Generator().manual_seed(s))[1] for s in (3, 3, 4)]
        assert runs[0].equal(runs[1]) and not runs[0].equal(runs[2]), "`uniform` has to draw its slots with `generator`."
    finally:
        handle.remove()
    print("All tests in `test_conditional_diffusion_sample_preserves_prefix_and_records_steps` passed!")


def test_patch_across_steps(patch_across_steps: Callable):
    solutions = _solutions()
    from .utils import HandBuiltCopier

    schedule = solutions.linear_mask_schedule(6, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)
    model = HandBuiltCopier(schedule.num_steps).eval()
    run_a = t.tensor([[1, 2, 1, 1, 2, 2], [3, 4, 3, 3, 4, 4]])
    run_b = t.tensor([[7, 8, 7, 7, 8, 8], [5, 6, 5, 5, 6, 6]])
    with t.inference_mode():
        baseline, *_ = solutions.conditional_diffusion_sample(model, run_a, schedule)
    t.testing.assert_close(baseline, run_a, msg="The hand-built copier should solve the task without a patch.")
    # With this schedule the copier shows position 2 at reverse step 5, position 3 at 3, position 4 at 1 and position 5 only
    # at step 0. A patch sets the final token exactly when the position is visible after that step or was visible before.
    reveal_step = {2: 5, 3: 3, 4: 1, 5: 0}
    for position, revealed in reveal_step.items():
        for step in range(schedule.num_steps):
            follows_b = patch_across_steps(model, run_a, run_b, schedule, position=position, step=step)
            assert follows_b.shape == (2,), "Return one boolean per example in the batch."
            expected = step <= revealed
            assert bool(follows_b.all()) == expected and bool(follows_b.any()) == expected, (
                f"Patching position {position} at reverse step {step}: expected the final token to "
                f"{'follow run B' if expected else 'stay with run A'}. Check that you patch the transformer call "
                "for this reverse step (the sampler runs steps num_steps-1 down to 0) and only this position."
            )
    other = patch_across_steps(model, run_a, run_b, schedule, position=2, step=0, read_position=4)
    assert not bool(other.any()), (
        "Patching position 2 must not change the final token at position 4: overwrite only `position`."
    )
    # Here the second example of run B has the same digits as run A's first one, so the examples must not be mixed up.
    swapped = patch_across_steps(model, run_a, t.stack([run_b[0], run_a[1]]), schedule, position=5, step=3)
    assert swapped.tolist() == [False, True], (
        "In the second example, run A and run B are the same, so its token equals run B's with any patch. The first one isn't "
        f"decided at step 3. Expected [False, True], got {swapped.tolist()}. Return one answer per example."
    )
    apart = patch_across_steps(model, t.stack([run_a[0], run_a[0]]), run_b, schedule, position=2, step=5)
    assert apart.tolist() == [True, True], (
        "Two examples with different run B's: each has to get the hidden state of its own run B. "
        f"Expected [True, True], got {apart.tolist()}."
    )
    assert not model.transformer._forward_hooks, "Remove your hook after sampling (use try/finally)."
    with t.inference_mode():
        after, *_ = solutions.conditional_diffusion_sample(model, run_a, schedule)
    t.testing.assert_close(after, baseline, msg="Remove your hook: the model must behave as before afterwards.")
    # And if sampling fails half way, the hook must be gone as well.
    broken = HandBuiltCopier(schedule.num_steps).eval()
    seen = []

    def fail_in_run_a(module, inputs):
        seen.append(1)
        if len(seen) > schedule.num_steps + 1:
            raise RuntimeError("stop")

    broken.transformer.register_forward_pre_hook(fail_in_run_a)
    try:
        patch_across_steps(broken, run_a, run_b, schedule, position=2, step=0)
    except RuntimeError:
        pass
    assert not broken.transformer._forward_hooks, "Remove your hook even if sampling fails (use try/finally)."
    print("All tests in `test_patch_across_steps` passed!")
