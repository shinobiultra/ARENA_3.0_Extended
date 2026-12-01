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
    return t.inference_mode()(namespace[name]) if name in {"denoise_trajectory", "run_sd15_latent_trajectory"} else namespace[name]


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
    ("make_center_mask", "test_make_center_mask", "top, left = (height - rows) // 2, (width - cols) // 2", "top, left = 0, 0"),
    ("make_center_mask", "test_make_center_mask", "if not 0.0 < fraction < 1.0:", "if False:"),
    ("apply_latent_patch", "test_apply_latent_patch", "recipient.lerp(donor.to(recipient), mix)", "donor.to(recipient)"),
    ("apply_latent_patch", "test_apply_latent_patch", "t.where(inside, recipient.lerp(donor.to(recipient), mix), recipient)", "recipient.lerp(donor.to(recipient), mix)"),
    ("apply_random_latent_patch", "test_apply_random_latent_patch", "* values.std(-1)[..., None, None] + values.mean(-1)[..., None, None]", ""),
    ("apply_random_latent_patch", "test_apply_random_latent_patch", "manual_seed(seed)", "manual_seed(0)"),
    ("apply_random_latent_patch", "test_apply_random_latent_patch", "return t.where(inside, noise.to(recipient.dtype), recipient)", "return noise.to(recipient.dtype)"),
    ("calibrated_recovery", "test_calibrated_recovery", "(patched_score - recipient_score) / (donor_score - recipient_score)", "(patched_score - recipient_score) / donor_score"),
    ("unet_block_patch_hook", "test_unet_block_patch_hook", 'mode="nearest-exact")[0, 0] > 0.5', 'mode="nearest-exact")[0, 0] > 2'),
    ("unet_block_patch_hook", "test_unet_block_patch_hook", "return (patched, *output[1:]) if isinstance(output, tuple) else patched", "return patched"),
    ("run_sd15_latent_trajectory", "test_run_sd15_latent_trajectory", "unconditional + guidance_scale * (conditional - unconditional)", "conditional + guidance_scale * (unconditional - conditional)"),
    ("run_sd15_latent_trajectory", "test_run_sd15_latent_trajectory", "unconditional + guidance_scale * (conditional - unconditional)", "unconditional + guidance_scale * conditional"),
    ("run_sd15_latent_trajectory", "test_run_sd15_latent_trajectory", "if index < first_step:", "if False:"),
    ("run_sd15_latent_trajectory", "test_run_sd15_latent_trajectory", "index >= patch.step:", "index == patch.step:"),
    ("run_sd15_latent_trajectory", "test_run_sd15_latent_trajectory", "block_handle.remove()", "pass"),
    ("clip_donor_margins", "test_clip_donor_margins", "logits[:, 0] - logits[:, 1]", "logits[:, 1] - logits[:, 0]"),
    ("clip_donor_margins", "test_clip_donor_margins", "text=[donor_text, recipient_text]", "text=[recipient_text, donor_text]"),
    ("step_similarity", "test_step_similarity", "for i in range(len(flat) - gap)", "for i in range(1)"),
    ("step_similarity", "test_step_similarity", "s.to(mask.device)[..., mask].flatten()", "s.to(mask.device).flatten()"),
    ("speciation_noise_level", "test_speciation_noise_level", "centred = flat - flat.mean(0)", "centred = flat"),
    ("speciation_noise_level", "test_speciation_noise_level", "/ len(flat)", "/ (len(flat) - 1)"),
]


@pytest.mark.parametrize("function, test_name, old, new", WRONG, ids=[f"{w[0]}-{i}" for i, w in enumerate(WRONG)])
def test_wrong_variants_fail(sol, tests_mod, function, test_name, old, new):
    test = getattr(tests_mod, test_name)
    wrong = variant(sol, function, old, new)
    arguments = [wrong if parameter == function else getattr(sol, parameter) for parameter in names(test)]
    assert fails(test, *arguments), f"a wrong {function} ({new!r}) passed {test_name}"
