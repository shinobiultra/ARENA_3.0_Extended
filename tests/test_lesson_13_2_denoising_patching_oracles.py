"""13.2 Denoising-time causal patching: the section's tests against the solutions, and wrong variants that must fail.

No model is downloaded: the tests use a stand-in denoiser, a stand-in UNet and scheduler, and hand-worked tensors.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest
import torch as t

PART = "chapter13_image_generation_interpretability.exercises.part2_denoising_time_causal_patching"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


@pytest.fixture(autouse=True)
def cpu_float32():
    previous, threads = t.get_default_dtype(), t.get_num_threads()
    t.set_default_dtype(t.float32)
    t.set_num_threads(min(threads, 4))
    yield
    t.set_default_dtype(previous)
    t.set_num_threads(threads)


def variant(sol, name, old, new):
    """The solution function `name` with one piece of its source replaced: a deliberately wrong version."""
    source = textwrap.dedent(inspect.getsource(getattr(sol, name)))
    source = source.replace("@t.inference_mode()\n", "")
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    namespace = dict(vars(sol))
    exec(compile(source.replace(old, new), name, "exec"), namespace)
    return t.inference_mode()(namespace[name]) if name in {"denoise_trajectory", "denoise_sd"} else namespace[name]


def fails(test, *args):
    try:
        test(*args)
    except Exception:  # a wrong variant may fail by assertion or by crashing
        return True
    return False


def names(fn):
    return list(inspect.signature(fn).parameters)


MODULE_TESTS = importlib.import_module(PART + ".tests")
ALL = [name for name in dir(MODULE_TESTS) if name.startswith("test_") and callable(getattr(MODULE_TESTS, name))]


@pytest.mark.parametrize("test_name", ALL)
def test_every_section_test_passes_with_the_solutions(sol, tests_mod, test_name):
    test = getattr(tests_mod, test_name)
    test(*[getattr(sol, parameter) for parameter in names(test)])


WRONG = [
    ("register_activation_cache", "test_register_activation_cache", "output.detach().clone()", "output.detach()"),
    ("register_activation_cache", "test_register_activation_cache", "(cache.step, layer_name)", "layer_name"),
    ("register_activation_cache", "test_register_activation_cache", "layer_name=name):", "layer_name=model.layer_names[-1]):"),
    ("make_activation_replacement_hook", "test_make_activation_replacement_hook", "t.where(inside, donor[:, selected].to(output), output[:, selected])", "donor[:, selected].to(output)"),
    ("make_activation_replacement_hook", "test_make_activation_replacement_hook", "patched[:, selected] =", "patched[:] ="),
    ("make_activation_replacement_hook", "test_make_activation_replacement_hook", "patched = output.clone()", "patched = output"),
    ("denoise_trajectory", "test_denoise_trajectory", "                patch_handle.remove()\n", "                pass\n"),
    ("denoise_trajectory", "test_denoise_trajectory", "a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps", "a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * t.randn_like(x)"),
    ("denoise_trajectory", "test_denoise_trajectory", "for step in range(N_STEPS, 0, -1):", "for step in range(1, N_STEPS + 1):"),
    ("denoise_trajectory", "test_denoise_trajectory", "eps = (x - a.sqrt() * x0) / (1 - a).sqrt()", "eps = x / (1 - a).sqrt()"),
    ("denoise_trajectory", "test_denoise_trajectory", "if patch is not None and step == patch.step:", "if patch is not None and step <= patch.step:"),
    ("regional_causal_metric", "test_regional_causal_metric", "(corrupt_error - patched_error) / corrupt_error.clamp_min(1e-8)", "(corrupt_error - patched_error) / patched_error.clamp_min(1e-8)"),
    ("regional_causal_metric", "test_regional_causal_metric", ".sum((1, 2, 3))\n    recovery", ".sum()\n    recovery"),
    ("regional_causal_metric", "test_regional_causal_metric", "(patched - corrupt).square() * outside", "(patched - clean).square() * outside"),
    ("causal_patch_sweep", "test_causal_patch_sweep", "recovery.mean(-1).argmax()", "recovery.mean(-1).argmin()"),
    ("causal_patch_sweep", "test_causal_patch_sweep", "patched_recovery(layer, N_STEPS + 1 - step)[0]", "patched_recovery(layer, step)[0]"),
    ("causal_patch_sweep", "test_causal_patch_sweep", "denoise_trajectory(model, clean_labels.roll(1, 0), noise, schedule, cache=shuffled_cache)", "denoise_trajectory(model, clean_labels, noise, schedule, cache=shuffled_cache)"),
    ("causal_patch_sweep", "test_causal_patch_sweep", "mask.roll((IMAGE_SIZE // 2, IMAGE_SIZE // 2), (-2, -1))", "mask"),
    ("denoise_sd", "test_denoise_sd", "empty + guidance * (prompted - empty)", "prompted + guidance * (prompted - empty)"),
    ("denoise_sd", "test_denoise_sd", "empty, prompted = noise.chunk(2)", "prompted, empty = noise.chunk(2)"),
    ("denoise_sd", "test_denoise_sd", "scheduler.timesteps[first_step:]", "scheduler.timesteps"),
    ("denoise_sd", "test_denoise_sd", "scheduler.timesteps[first_step:]", "scheduler.timesteps[: n_steps - first_step]"),
    ("denoise_sd", "test_denoise_sd", "states = [latents]", "states = []"),
    ("denoise_sd", "test_denoise_sd", "return states", "return states[-1:]"),
    ("switch_strip", "test_switch_strip", "old_states[k], first_step=k", "old_states[k], first_step=0"),
    ("switch_strip", "test_switch_strip", "old_states[k], first_step=k", "old_states[max(k - 1, 0)], first_step=k"),
    ("switch_strip", "test_switch_strip", "run([new_prompt], old_states[k]", "run([old_prompt], old_states[k]"),
    ("switch_strip", "test_switch_strip", "for k in steps", "for k in sorted(steps)"),
    ("switch_strip", "test_switch_strip", "old_states[k], first_step=k)", "run([old_prompt], start, first_step=0)[k], first_step=k)"),
    ("wipe", "test_wipe", "values.std((2, 3), keepdim=True)", "values.std()"),
    ("wipe", "test_wipe", "values.mean((2, 3), keepdim=True)", "values.mean((0, 2, 3), keepdim=True)"),
    ("wipe", "test_wipe", "manual_seed(seed)", "manual_seed(0)"),
    ("wipe", "test_wipe", "t.randn(latents.shape, ", "t.randn((1, *latents.shape[1:]), "),
    ("wipe", "test_wipe", "return (static * ", "return values if seed < 0 else (0.5 * (values - values.mean((2, 3), keepdim=True)) + 0.87 * static * "),
    ("wipe", "test_wipe", ".to(latents.dtype)", ""),
    ("three_starts", "test_three_starts", "wipe(old_states[k], seed)", "wipe(filler_states[k], seed)"),
    ("three_starts", "test_three_starts", "wipe(old_states[k], seed)", "wipe(old_states[0], seed)"),
    ("three_starts", "test_three_starts", "swap.new_prompt for", "swap.old_prompt for"),
    ("three_starts", "test_three_starts", '"filler": filler_states[k]', '"filler": old_states[k]'),
    ("three_starts", "test_three_starts", "first_step=k)[-1]", "first_step=k)"),
    ("three_starts", "test_three_starts", "first_step=k)[-1]", "first_step=0)[-1]"),
    ("read_words", "test_read_words", "argmax(dim=-1)", "argmin(dim=-1)"),
    ("read_words", "test_read_words", "words = list(sentences)", "words = list(sentences.values())"),
    ("read_words", "test_read_words", "argmax(dim=-1)", "argmax(dim=0)"),
    ("two_sentence_recovery", "test_two_sentence_recovery", "/ (margin_old - margin_new)", "/ margin_old"),
    ("two_sentence_recovery", "test_two_sentence_recovery", "logits[:, 0] - logits[:, 1]", "logits[:, 0]"),
    ("two_sentence_recovery", "test_two_sentence_recovery", "(margin - margin_new)", "(margin_old - margin)"),
    ("copy_donor_hook", "test_copy_donor_hook", "hidden[row], hidden[n + row] = hidden[0], hidden[n]", "hidden[row] = hidden[0]"),
    ("copy_donor_hook", "test_copy_donor_hook", "hidden[0], hidden[n]", "hidden[0], hidden[0]"),
    ("copy_donor_hook", "test_copy_donor_hook", "output).clone()", "output)"),
    ("copy_donor_hook", "test_copy_donor_hook", "return (hidden, *output[1:]) if isinstance(output, tuple) else hidden", "return hidden"),
    ("speciation_noise_level", "test_speciation_noise_level", "centred = flat - flat.mean(0)", "centred = flat"),
    ("speciation_noise_level", "test_speciation_noise_level", "/ len(flat)", "/ (len(flat) - 1)"),
]


@pytest.mark.parametrize("function, test_name, old, new", WRONG, ids=[f"{w[0]}-{i}" for i, w in enumerate(WRONG)])
def test_wrong_variants_fail(sol, tests_mod, function, test_name, old, new):
    test = getattr(tests_mod, test_name)
    wrong = variant(sol, function, old, new)
    arguments = [wrong if parameter == function else getattr(sol, parameter) for parameter in names(test)]
    assert fails(test, *arguments), f"a wrong {function} ({new!r}) passed {test_name}"


# --- correct solutions written another way must pass ---------------------------------------------------------------


@t.inference_mode()
def denoise_sd_other(unet, scheduler, prompt_embeds, latents, *, first_step=0, n_steps=20, guidance=7.5):
    """Counts steps with an index, asks for the two halves by slicing, and calls the scheduler's (identity) input scaling."""
    scheduler.set_timesteps(n_steps, device=latents.device)
    out, x, n = [latents.clone()], latents.clone(), len(latents)
    for i, timestep in enumerate(scheduler.timesteps):
        if i < first_step:
            continue
        both = unet(scheduler.scale_model_input(x.repeat(2, 1, 1, 1), timestep), timestep, encoder_hidden_states=prompt_embeds, return_dict=False)[0]
        guided = (1 - guidance) * both[:n] + guidance * both[n:]
        x = scheduler.step(guided, timestep, x, eta=0.0, return_dict=False)[0]
        out.append(x.clone())
    return tuple(out)


def switch_strip_other(run, old_prompt, new_prompt, start, steps):
    history = run([old_prompt], start)
    out = []
    for k in steps:
        out.append(history[-1, 0] if k == len(history) - 1 else run([new_prompt], history[k], k)[-1, 0])
    return t.stack(out)


def wipe_other(latents, seed):
    """Loops over pictures and channels, population standard deviation."""
    g = t.Generator(device=latents.device).manual_seed(seed)
    out = t.empty_like(latents)
    for i in range(latents.shape[0]):
        for c in range(latents.shape[1]):
            x = latents[i, c].float()
            out[i, c] = t.randn(x.shape, generator=g, device=x.device) * x.std(correction=0) + x.mean()
    return out


def three_starts_other(run, swaps, old_states, filler_states, k, seed):
    """All three starts in one batch."""
    starts = t.cat([old_states[k], filler_states[k], wipe_other(old_states[k], seed)])
    done = run([s.new_prompt for s in swaps] * 3, starts, k)[-1]
    return dict(zip(("old", "filler", "static"), done.chunk(3)))


def read_words_other(clip_model, clip_processor, pictures, sentences):
    """One picture at a time."""
    out = []
    for picture in pictures:
        logits = clip_model(**clip_processor(text=list(sentences.values()), images=[picture], return_tensors="pt", padding=True).to(clip_model.device)).logits_per_image[0]
        out.append(max(zip(logits.tolist(), sentences))[1])
    return out


def two_sentence_recovery_other(clip_model, clip_processor, picture, old_picture, new_picture, old_sentence, new_sentence):
    def margin(p):
        logits = clip_model(**clip_processor(text=[old_sentence, new_sentence], images=[p], return_tensors="pt", padding=True)).logits_per_image[0]
        return logits[0] - logits[1]

    low, high = margin(new_picture), margin(old_picture)
    return 1 - (high - margin(picture)) / (high - low)


def copy_donor_hook_other(row, n):
    def hook(module, args, output):
        first = output[0] if isinstance(output, tuple) else output
        index = t.arange(2 * n)
        index[row], index[n + row] = 0, n
        patched = first[index]
        return (patched,) + tuple(output[1:]) if isinstance(output, tuple) else patched

    return hook


OTHER = [
    ("test_denoise_sd", denoise_sd_other),
    ("test_switch_strip", switch_strip_other),
    ("test_wipe", wipe_other),
    ("test_three_starts", three_starts_other),
    ("test_read_words", read_words_other),
    ("test_two_sentence_recovery", two_sentence_recovery_other),
    ("test_copy_donor_hook", copy_donor_hook_other),
]


@pytest.mark.parametrize("test_name, function", OTHER, ids=[name for name, _ in OTHER])
def test_other_correct_solutions_pass(tests_mod, test_name, function):
    getattr(tests_mod, test_name)(function)


# --- facts the lesson's text relies on -----------------------------------------------------------------------------


def test_every_swap_changes_one_word_and_goes_both_ways():
    utils = importlib.import_module(PART + ".utils")
    swaps = utils.make_swaps()
    assert len(swaps) == 32 and [s.kind for s in swaps[:4]] == ["colour", "colour", "thing", "thing"]
    for there, back in zip(swaps[::2], swaps[1::2]):
        assert (there.old, there.new, there.old_prompt, there.new_prompt) == (back.new, back.old, back.new_prompt, back.old_prompt)
        old, new, filler = (p.split() for p in (there.old_prompt, there.new_prompt, there.filler_prompt))
        assert len(old) == len(new) == len(filler)
        for other in (new, filler):  # "a" may become "an" in front of the word
            assert sum(a != b for a, b in zip(old, other) if {a, b} != {"a", "an"}) == 1, (old, other)
        assert there.old in there.sentences and there.new in there.sentences and list(there.sentences)[-1] == "nothing"


def test_scene_bootstrap_resamples_scenes_not_swaps():
    import numpy as np

    utils = importlib.import_module(PART + ".utils")
    values, scenes = np.array([0.0, 0.0, 1.0, 1.0]), np.array([0, 0, 1, 1])
    mean, low, high = utils.scene_band(values[:, None], scenes)
    assert mean[0] == 0.5 and low[0] == 0.0 and high[0] == 1.0  # two scenes, so a resample can hold the same one twice


def test_a_picture_of_nothing_scores_one_half_over_both_directions(sol, tests_mod):
    """The lesson says that one picture's two recoveries (red to blue, and blue to red) always add up to 1."""
    clip = tests_mod.StubClip({"red": [1.0, 0.0], "blue": [0.0, 1.0]})
    red, blue, gravel = t.tensor([6.0, 1.0]), t.tensor([2.0, 5.0]), t.tensor([0.3, -0.9])
    a = sol.two_sentence_recovery(clip, tests_mod.StubProcessor(), gravel, red, blue, "red", "blue")
    b = sol.two_sentence_recovery(clip, tests_mod.StubProcessor(), gravel, blue, red, "blue", "red")
    assert abs(a + b - 1) < 1e-5
