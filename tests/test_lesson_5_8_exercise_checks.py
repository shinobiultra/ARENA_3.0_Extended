"""5.8: every exercise check accepts correct code, also when it's written differently, and rejects plausible mistakes."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
EXERCISES = ROOT / "chapter5_modern_architectures" / "exercises"
for path in (ROOT, EXERCISES):
    if str(path) not in sys.path:
        sys.path.append(str(path))

from chapter5_modern_architectures.exercises.part8_diffusion_language_models import (  # noqa: E402
    solutions,
    story,
    tests,
    text_diffusion_methods,
    text_diffusion_tests,
    text_evaluation_tests,
    text_model,
    text_model_tests,
    text_training,
    text_training_tests,
)

pytestmark = pytest.mark.cpu


def variants(function, **replacements):
    return list(_variants(function, **replacements))


def _variants(function, **replacements):
    """Copies of a function's source with one line changed: the mistakes a learner would make."""
    source = inspect.getsource(function)
    for name, (old, new) in replacements.items():
        assert source.count(old) >= 1, f"{name}: {old!r} isn't in {function.__name__}"
        scope = dict(vars(sys.modules[function.__module__]))
        exec(compile("from __future__ import annotations\n" + source.replace(old, new), f"<{name}>", "exec"), scope)  # noqa: S102
        yield pytest.param(scope[function.__name__], id=f"{function.__name__}: {name.replace('_', ' ')}")


def fails(check, *args):
    with pytest.raises(AssertionError):
        check(*args)


# --- 1. Which words come first? -----------------------------------------------------------------------------------


def reveal_next_with_a_loop(model, words):
    probabilities, new, slots = t.softmax(model(words), -1), words.clone(), []
    for row in range(len(words)):
        blanks = [slot for slot in range(words.shape[1]) if words[row, slot] == 0]
        slot = max(blanks, key=lambda slot: probabilities[row, slot].max().item())
        new[row, slot] = probabilities[row, slot].argmax()
        slots.append(slot)
    return new, t.tensor(slots)


def test_reveal_next_accepts():
    tests.test_reveal_next(solutions.reveal_next)
    tests.test_reveal_next(reveal_next_with_a_loop)


@pytest.mark.parametrize("wrong", variants(
    solutions.reveal_next,
    raw_scores=("model(words).softmax(-1).max(-1)", "model(words).max(-1)"),
    known_slots_may_win=("probability.masked_fill(words != story.MASK, -1.0)", "probability"),
    changes_its_input=("new = words.clone()", "new = words"),
    one_slot_for_all_rows=("-1.0).argmax(-1)", "-1.0).sum(0).argmax(-1).expand(len(words))"),
))
def test_reveal_next_rejects(wrong):
    fails(tests.test_reveal_next, wrong)


def fill_blanks_with_a_shuffled_plan(model, words, rule="surest", seed=0):
    words, when = words.clone(), t.full(words.shape, -1)
    generator = t.Generator().manual_seed(seed)
    plans = [t.nonzero(row == 0).flatten()[t.randperm(int((row == 0).sum()), generator=generator)] for row in words]
    for step in range(int((words[0] == 0).sum())):
        probability, guess = t.softmax(model(words), -1).max(-1)
        slot = t.stack([plan[step] for plan in plans]) if rule == "random" else t.where(words == 0, probability, -1).argmax(1)
        for row, chosen in enumerate(slot.tolist()):
            words[row, chosen], when[row, chosen] = guess[row, chosen], step
    return words, when


def test_fill_blanks_accepts():
    tests.test_fill_blanks(solutions.fill_blanks)
    tests.test_fill_blanks(fill_blanks_with_a_shuffled_plan)


@pytest.mark.parametrize("wrong", variants(
    solutions.fill_blanks,
    counts_from_one=("when[rows, slot] = step", "when[rows, slot] = step + 1"),
    one_random_order_for_all_rows=("t.rand(words.shape, device=words.device, generator=generator)", "t.rand(words.shape[1], device=words.device, generator=generator).expand(words.shape)"),
    random_always_takes_the_first_blank=("t.rand(words.shape, device=words.device, generator=generator)", "t.ones(words.shape)"),
    ignores_the_rule=('if rule == "surest":', "if True:"),
    random_ignores_the_seed=("generator=generator)", "generator=None)"),
))
def test_fill_blanks_rejects(wrong):
    fails(tests.test_fill_blanks, wrong)


def test_fill_blanks_rejects_a_model_that_is_asked_once():
    def once(model, words, rule="surest", seed=0):
        scores = model(words)
        return solutions.fill_blanks(lambda _: scores, words, rule, seed)

    fails(tests.test_fill_blanks, once)


def pair_table_with_a_loop(words):
    scores = solutions.share.repeat(*words.shape, 1)
    for row in range(len(words)):
        for slot in range(words.shape[1]):
            if slot > 0 and words[row, slot - 1] != 0:
                scores[row, slot] += solutions.after[words[row, slot - 1]] - solutions.share
            if slot + 1 < words.shape[1] and words[row, slot + 1] != 0:
                scores[row, slot] += solutions.before[words[row, slot + 1]] - solutions.share
    return scores


def test_pair_table_accepts():
    tests.test_pair_table(solutions.pair_table)
    tests.test_pair_table(pair_table_with_a_loop)


@pytest.mark.parametrize("wrong", variants(
    solutions.pair_table,
    wraps_around=("left, right = padded[:, :-2], padded[:, 2:]", "left, right = words.roll(1, 1), words.roll(-1, 1)"),
    left_and_right_swapped=("left, right = padded[:, :-2], padded[:, 2:]", "right, left = padded[:, :-2], padded[:, 2:]"),
    counts_the_share_twice=("before[right] - share", "before[right]"),
    leaves_out_the_share=("return share + from_left", "return from_left"),
))
def test_pair_table_rejects(wrong):
    fails(tests.test_pair_table, wrong)


def chance_with_a_loop(model, windows, shown, slot, distance):
    result = []
    for truth, source in zip(windows, shown):
        visible = t.zeros_like(source)[None]
        for place in (slot - distance, slot + distance):
            visible[0, place] = source[place]
        result.append(t.softmax(model(visible)[0, slot], 0)[truth[slot]])
    return t.stack(result)


def test_chance_of_the_word_accepts():
    tests.test_chance_of_the_word(solutions.chance_of_the_word)
    tests.test_chance_of_the_word(chance_with_a_loop)


@pytest.mark.parametrize("wrong", variants(
    solutions.chance_of_the_word,
    shows_the_true_window=("story.keep_only(shown,", "story.keep_only(windows,"),
    reads_off_the_shown_word=("windows[:, slot, None]", "shown[:, slot, None]"),
    only_the_left_word=("[slot - distance, slot + distance]", "[slot - distance]"),
    everything_in_between=("[slot - distance, slot + distance]", "[s for s in range(slot - distance, slot + distance + 1) if s != slot]"),
    scores_instead_of_probabilities=(".softmax(-1)", ""),
))
def test_chance_of_the_word_rejects(wrong):
    fails(tests.test_chance_of_the_word, wrong)


def test_story_models_know_their_words():
    stories = story.load_stories()
    assert stories.text(stories.encode("Once upon a time , there was a")) == "Once upon a time , there was a"
    with pytest.raises(ValueError, match="doesn't know"):
        stories.encode("Once upon a quark")
    words = t.zeros(1, story.SLOTS, dtype=t.long)
    for name in stories.weights:
        assert stories.model(name)(words).argmax(-1).min() > story.UNKNOWN, "The blank and the mark for rare words can't be written."
    assert stories.windows.shape == (400, story.SLOTS) and stories.windows.min() > story.UNKNOWN


# --- 2. When is a token decided? ----------------------------------------------------------------------------------


def noising_the_other_way_round(input_ids, timesteps, schedule, *, generator=None):
    hidden = t.rand(input_ids.shape, generator=generator) >= 1 - schedule.mask_probs[timesteps].unsqueeze(1)
    return solutions.NoisingResult(noisy_tokens=t.where(hidden, schedule.mask_token_id, input_ids), mask=hidden, timesteps=timesteps)


def test_forward_noising_accepts():
    tests.test_forward_noising_extremes_and_seeded_masks(solutions.apply_forward_noising)
    tests.test_forward_noising_extremes_and_seeded_masks(noising_the_other_way_round)


@pytest.mark.parametrize("wrong", variants(
    solutions.apply_forward_noising,
    one_draw_per_row=("t.rand(input_ids.shape, generator=generator, device=input_ids.device)", "t.rand((len(input_ids), 1), generator=generator).expand(input_ids.shape)"),
    ignores_the_timesteps=("[timesteps]", "[t.full_like(timesteps, schedule.num_steps - 1)]"),
    a_straight_line_instead_of_the_schedule=("schedule.mask_probs.to(device=input_ids.device, dtype=t.float32)", "t.linspace(0, 1, schedule.num_steps)"),
    ignores_the_generator=("generator=generator, ", ""),
    keeps_instead_of_hides=("random_values < probs", "random_values >= probs"),
    changes_its_input=("noisy = input_ids.clone()", "noisy = input_ids"),
))
def test_forward_noising_rejects(wrong):
    fails(tests.test_forward_noising_extremes_and_seeded_masks, wrong)


def confidence_remask_by_sorting(logits, current_tokens, *, mask_token_id, next_mask_fraction):
    if next_mask_fraction < 0 or next_mask_fraction > 1:
        raise ValueError
    sure, guess = logits.log_softmax(-1).max(-1)
    rank = sure.argsort(-1).argsort(-1)
    return t.where(rank < round(logits.shape[1] * next_mask_fraction), mask_token_id, guess)


def uniform_remask_by_permutation(tokens, *, mask_token_id, next_mask_fraction, generator=None):
    if next_mask_fraction < 0 or next_mask_fraction > 1:
        raise ValueError
    rank = t.rand(tokens.shape, generator=generator).argsort(-1)
    return t.where(rank < round(tokens.shape[1] * next_mask_fraction), mask_token_id, tokens)


def test_remasking_accepts():
    tests.test_confidence_remask_and_uniform_control(solutions.confidence_remask, solutions.uniform_remask)
    tests.test_confidence_remask_and_uniform_control(confidence_remask_by_sorting, uniform_remask_by_permutation)


@pytest.mark.parametrize("wrong", variants(
    solutions.confidence_remask,
    raw_scores=("probs = F.softmax(logits.float(), dim=-1)", "probs = logits"),
    hides_the_surest=("largest=False", "largest=True"),
    rounds_down=("int(round(next_mask_fraction * current_tokens.shape[1]))", "int(next_mask_fraction * current_tokens.shape[1])"),
    keeps_the_old_tokens=("new_tokens = predictions.to(dtype=current_tokens.dtype)", "new_tokens = current_tokens.clone()"),
    accepts_any_fraction=("if not 0 <= next_mask_fraction <= 1:", "if False:"),
))
def test_confidence_remask_rejects(wrong):
    fails(tests.test_confidence_remask_and_uniform_control, wrong, solutions.uniform_remask)


@pytest.mark.parametrize("wrong", variants(
    solutions.uniform_remask,
    same_slots_in_every_row=("t.rand(tokens.shape, generator=generator, device=tokens.device)", "t.rand(tokens.shape[1], generator=generator).expand(tokens.shape)"),
    always_the_first_slots=("t.rand(tokens.shape, generator=generator, device=tokens.device)", "t.arange(tokens.shape[1]).float().expand(tokens.shape)"),
    changes_its_input=("remasked = tokens.clone()", "remasked = tokens"),
))
def test_uniform_remask_rejects(wrong):
    fails(tests.test_confidence_remask_and_uniform_control, solutions.confidence_remask, wrong)


def test_uniform_remask_rejects_independent_coins():
    def coins(tokens, *, mask_token_id, next_mask_fraction, generator=None):
        return tokens.masked_fill(t.rand(tokens.shape, generator=generator) < next_mask_fraction, mask_token_id)

    fails(tests.test_confidence_remask_and_uniform_control, solutions.confidence_remask, coins)


CHECK_SAMPLER = tests.test_conditional_diffusion_sample_preserves_prefix_and_records_steps


def sampler_written_differently(model, rows, schedule, *, remask="confidence", generator=None):
    prefix, suffix = rows[:, :2], t.full((len(rows), 4), schedule.mask_token_id)
    states, entropies, hidden = [], [], []
    for step in range(schedule.num_steps - 1, -1, -1):
        x = model.token_embed(t.cat([prefix, suffix], 1)) + model.position_embed.weight + model.time_embed(t.tensor([step]))
        hidden.append(model.transformer(x).detach())
        scores = model.unembed(hidden[-1])[:, 2:]
        entropies.append(t.distributions.Categorical(logits=scores).entropy().mean().item())
        suffix = scores.argmax(-1)
        if step > 0:
            options = dict(mask_token_id=schedule.mask_token_id, next_mask_fraction=schedule.mask_probs[step - 1].item())
            suffix = confidence_remask_by_sorting(scores, suffix, **options) if remask == "confidence" else uniform_remask_by_permutation(suffix, generator=generator, **options)
        states.append(t.cat([prefix, suffix], 1))
    return states[-1], t.stack(states), entropies, hidden


def test_sampler_accepts():
    CHECK_SAMPLER(solutions.conditional_diffusion_sample)
    CHECK_SAMPLER(sampler_written_differently)


@pytest.mark.parametrize("wrong", variants(
    solutions.conditional_diffusion_sample,
    counts_the_steps_up=("in reversed(range(schedule.num_steps))", "in range(schedule.num_steps)"),
    wrong_timestep=("(current.shape[0],), step,", "(current.shape[0],), schedule.num_steps - 1,"),
    fraction_of_this_step=("schedule.mask_probs[step - 1]", "schedule.mask_probs[step]"),
    keeps_visible_tokens=("        if step == 0:\n", "        predictions = t.where(current != schedule.mask_token_id, current, predictions)\n        if step == 0:\n"),
    entropy_with_the_prefix=("token_entropy(logits[:, 2:])", "token_entropy(logits)"),
    ignores_the_remasking_rule=('if remask == "confidence":', "if True:"),
    starts_with_the_answer=("t.full_like(prefixes_and_targets, schedule.mask_token_id)", "prefixes_and_targets.clone()"),
))
def test_sampler_rejects(wrong):
    fails(CHECK_SAMPLER, wrong)


def test_sampler_rejects_one_that_never_calls_the_model():
    def copies_the_answer(model, rows, schedule, *, remask="confidence", generator=None):
        steps = schedule.num_steps
        return rows, rows.expand(steps, *rows.shape).clone(), [0.0] * steps, [t.zeros(*rows.shape, 32)] * steps

    fails(CHECK_SAMPLER, copies_the_answer)


@pytest.mark.parametrize("wrong", variants(
    solutions.patch_across_steps,
    answers_for_the_first_example_only=("final_patched[:, read_position].eq(final_b[:, read_position])", "final_patched[:, read_position].eq(final_b[:, read_position])[:1].expand(len(run_a))"),
    same_partner_for_all=("hidden_b[call_to_patch][:, position]", "hidden_b[call_to_patch][:1, position]"),
    patches_from_this_step_on=("if calls == call_to_patch:", "if calls >= call_to_patch:"),
    ignores_read_position=("read_position = position if read_position is None else read_position", "read_position = position"),
    leaves_the_hook_after_an_error=("    try:\n        with t.inference_mode():\n            final_patched, *_ = sample(run_a)\n    finally:\n        handle.remove()", "    with t.inference_mode():\n        final_patched, *_ = sample(run_a)\n    handle.remove()"),
))
def test_patch_rejects(wrong):
    fails(tests.test_patch_across_steps, wrong)


# --- 3 and 4. The text models -------------------------------------------------------------------------------------


@pytest.mark.parametrize("module", [text_diffusion_tests, text_evaluation_tests, text_model_tests, text_training_tests], ids=lambda module: module.__name__.split(".")[-1])
def test_ready_made_code_passes_its_checks(module):
    for name, check in vars(module).items():
        if name.startswith("test_") and callable(check):
            check()


def test_learner_solutions_pass_the_text_checks():
    for name, function in {
        "test_clean_distribution": solutions.clean_prediction_probs,
        "test_reverse_kernel_matches_bayes": solutions.absorbing_reverse_probs,
        "test_finite_loss_exact_bound_and_gradient": solutions.finite_diffusion_loss,
        "test_finite_loss_zero_masks_and_denominator": solutions.finite_diffusion_loss,
        "test_diffusion_sampler_context_and_block_semantics": solutions.sample_text_diffusion,
        "test_confidence_and_entropy_survive_greedy_sampling": solutions.sample_text_diffusion,
        "test_sampler_temperature_schedule_and_seed": solutions.sample_text_diffusion,
        "test_remasking_never_uses_unsupervised_visible_token_logits": solutions.sample_text_diffusion,
    }.items():
        getattr(text_diffusion_tests, name)(function)
    text_model_tests.test_attention_value_and_gradient(solutions.TextAttention)
    text_model_tests.test_transformer_cache_and_causal_mask(solutions.TextTransformer)
    text_training_tests.test_shuffle_preserves_context_and_task_marginals(solutions.permute_targets_within_task)


@pytest.mark.parametrize("wrong", variants(
    text_diffusion_methods.clean_prediction_probs,
    mask_may_be_written=("clean_logits[..., mask_id] = -t.inf", "pass"),
    temperature_multiplies=("clean_logits / temperature", "clean_logits * temperature"),
    changes_its_input=("clean_logits = logits.clone()", "clean_logits = logits.data"),
))
def test_clean_probs_reject(wrong):
    fails(text_diffusion_tests.test_clean_distribution, wrong)


@pytest.mark.parametrize("wrong", variants(
    text_diffusion_methods.absorbing_reverse_probs,
    reveals_with_p_s=("clean_probs * (1 - p_s/p_t)", "clean_probs * p_s/p_t"),
    forgets_p_t=("reverse[..., mask_id] = p_s/p_t", "reverse[..., mask_id] = p_s"),
    rewrites_visible_tokens=("t.where(current.eq(mask_id)[..., None], reverse, point_mass)", "reverse"),
))
def test_reverse_probs_reject(wrong):
    fails(text_diffusion_tests.test_reverse_kernel_matches_bayes, wrong)


@pytest.mark.parametrize("wrong", variants(
    text_diffusion_methods.finite_diffusion_loss,
    no_weight=("(total_steps / steps)[:, None]", "1.0"),
    divides_by_the_hidden=("eligible.sum(-1)", "hidden.sum(-1).clamp_min(1)"),
    visible_slots_count=("t.where(hidden, surprise, 0.0)", "t.where(eligible, surprise, 0.0)"),
    first_token_only=("weighted.sum(-1)", "weighted[:, :1].sum(-1)"),
    trains_the_mask=("scores[..., mask_id] = -t.inf", "pass"),
))
def test_loss_rejects(wrong):
    def both(function):
        text_diffusion_tests.test_finite_loss_exact_bound_and_gradient(function)
        text_diffusion_tests.test_finite_loss_zero_masks_and_denominator(function)

    fails(both, wrong)


@pytest.mark.parametrize("wrong", variants(
    text_diffusion_methods.sample_text_diffusion,
    confidence_at_the_drawing_temperature=("clean_prediction_probs(logits[:, active], mask_id, 1.)", "probabilities"),
    hides_the_surest=("priority.argsort(dim=-1, stable=True)[:, :count]", "priority.masked_fill(~was_masked, -t.inf).argsort(dim=-1, descending=True, stable=True)[:, :count]"),
    rewrites_visible_words=("t.where(was_masked, proposed, previous)", "proposed"),
    visible_words_can_be_hidden=("priority.masked_fill(~was_masked, t.inf)", "priority"),
    ignores_the_blocks=("positions.split(block_size)", "positions.split(len(positions))"),
    temperature_stays=("progress*(temperatures[1]-temperatures[0])", "0"),
))
def test_text_sampler_rejects(wrong):
    def all_checks(function):
        text_diffusion_tests.test_confidence_and_entropy_survive_greedy_sampling(function)
        text_diffusion_tests.test_diffusion_sampler_context_and_block_semantics(function)
        text_diffusion_tests.test_sampler_temperature_schedule_and_seed(function)
        text_diffusion_tests.test_remasking_never_uses_unsupervised_visible_token_logits(function)

    fails(all_checks, wrong)


@pytest.mark.parametrize("wrong", variants(
    text_model.TextAttention,
    causal_mask_the_wrong_way=("key_position[None,:] <= query_position", "key_position[None,:] >= query_position"),
    ignores_the_padding=("mask = valid[:,None,None,:]", "mask = t.ones_like(valid)[:,None,None,:]"),
    cache_position_starts_at_zero=("query_position = past+t.arange", "query_position = t.arange"),
    always_causal=("if causal:", "if True:"),
))
def test_attention_rejects(wrong, monkeypatch):
    def both(cls):
        text_model_tests.test_attention_value_and_gradient(cls)
        monkeypatch.setattr(text_model, "TextAttention", cls)
        text_model_tests.test_transformer_cache_and_causal_mask(text_model.TextTransformer)

    fails(both, wrong)


@pytest.mark.parametrize("wrong", variants(
    text_training.permute_targets_within_task,
    across_all_tasks=("task_ids.unique(sorted=True)", "task_ids[:1]"),
    moves_the_question_too=("t.where(eligible,sequence[permutation],sequence)", "sequence[permutation]"),
    row_numbers_of_the_wrong_task=("indices[t.randperm(len(indices),device=sequence.device,generator=generator)]", "t.randperm(len(indices),generator=generator)"),
))
def test_shuffle_rejects(wrong):
    fails(text_training_tests.test_shuffle_preserves_context_and_task_marginals, wrong)
