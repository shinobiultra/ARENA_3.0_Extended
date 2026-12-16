"""13.3 Concept directions and diffusion LoRA: the section's tests against the solutions, and wrong variants that must fail.

No model is downloaded: the tests use a stand-in UNet with one adapted layer, hand-worked images and tensors.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest
import torch as t

PART = "chapter13_image_generation_interpretability.exercises.part3_concept_directions_lora"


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
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    namespace = dict(vars(sol))
    exec(compile(source.replace(old, new), name, "exec"), namespace)
    return namespace[name]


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
    ("clip_margin", "test_clip_scores", "100 * (image_features @ positive - image_features @ negative)", "(image_features @ positive - image_features @ negative)"),
    ("clip_margin", "test_clip_scores", "image_features @ positive - image_features @ negative", "image_features @ negative - image_features @ positive"),
    ("zero_shot_rate", "test_clip_scores", ".eq(target)", ".ne(target)"),
    ("zero_shot_rate", "test_clip_scores", ".argmax(-1)", ".argmin(-1)"),
    ("colour_mask", "test_region_change", "(image_a - image_b).abs().mean(0)", "(image_a - image_b).mean(0)"),
    ("colour_mask", "test_region_change", "[0, 0] > 0.5", "[0, 0] > 0.0"),
    ("colour_mask", "test_region_change", "> threshold", "> 0.05"),
    ("region_change", "test_region_change", "[:, ~mask]", "[:, mask]"),
    ("region_change", "test_region_change", "(redness(edited) - redness(base))[mask].mean()", "(redness(edited) - redness(base)).abs()[mask].mean()"),
    ("region_change", "test_region_change", ".square().mean().sqrt()", ".abs().mean()"),
    ("region_change", "test_region_change", "image[0] - (image[1] + image[2]) / 2", "image[0] - image[2]"),
    ("record_midblock_hook", "test_midblock_hooks", "output[output.shape[0] // 2 :].detach().clone()", "output[: output.shape[0] // 2].detach().clone()"),
    ("record_midblock_hook", "test_midblock_hooks", ".detach().clone()", ".detach()"),
    ("steer_midblock_hook", "test_midblock_hooks", "output[output.shape[0] // 2 :] += scale", "output[:] += scale"),
    ("steer_midblock_hook", "test_midblock_hooks", "if step not in steps:", "if step in steps:"),
    ("steer_midblock_hook", "test_midblock_hooks", 'calls["n"] += 1', 'calls["n"] += 0'),
    ("steer_midblock_hook", "test_midblock_hooks", "scale * direction[step]", "direction[step]"),
    ("hspace_direction", "test_hspace_direction", "acts_a.mean(0) - acts_b.mean(0)", "acts_b.mean(0) - acts_a.mean(0)"),
    ("hspace_direction", "test_hspace_direction", "acts_a.mean(0) - acts_b.mean(0)", "(acts_a.mean(0) - acts_b.mean(0)) / (acts_a.mean(0) - acts_b.mean(0)).norm()"),
    ("random_direction_like", "test_hspace_direction", "direction.flatten(1).norm(dim=1) / noise.flatten(1).norm(dim=1)", "direction.norm() / noise.norm()"),
    ("random_direction_like", "test_hspace_direction", "manual_seed(seed)", "manual_seed(0)"),
    ("apply_slider", "test_apply_slider", "layer.scale = old[name]", "pass"),
    ("apply_slider", "test_apply_slider", "        yield\n    finally:", "        yield\n    except RuntimeError:\n        pass\n    finally:"),
    ("slider_loss", "test_slider_loss", "apply_slider(lora, 0.0)", "apply_slider(lora, 1.0)"),
    ("slider_loss", "test_slider_loss", "eps_neutral + eta * (eps_positive - eps_negative)", "eps_neutral - eta * (eps_positive - eps_negative)"),
    ("slider_loss", "test_slider_loss", "eps_neutral + eta * (eps_positive - eps_negative)", "eps_neutral + (eps_positive - eps_negative)"),
    ("slider_loss", "test_slider_loss", "eps_neutral + eta * (eps_positive - eps_negative)", "eps_positive + eta * (eps_neutral - eps_negative)"),
    ("slider_loss", "test_slider_loss", "apply_slider(lora, 1.0):\n        student = unet(x_t, timesteps, encoder_hidden_states=neutral", "apply_slider(lora, 1.0):\n        student = unet(x_t, timesteps, encoder_hidden_states=positive"),
    ("slider_loss", "test_slider_loss", "apply_slider(lora, 1.0):", "apply_slider(lora, 0.0):"),
    ("train_slider", "test_train_slider", "optimizer.step()", "pass"),
    ("train_slider", "test_train_slider", "t.randint(100, 900, (1,)", "t.randint(0, 1000, (1,)"),
    ("train_slider", "test_train_slider", "utils.add_noise(latents[index], noise, timesteps, alphas_cumprod)", "latents[index] + noise"),
    ("train_slider", "test_train_slider", "manual_seed(seed)", "manual_seed(0)"),
    ("train_slider", "test_train_slider", "lr=lr, weight_decay=0.0", "lr=1e-9, weight_decay=0.0"),
    ("train_slider", "test_train_slider", "for _ in tqdm(range(steps)", "for _ in tqdm(range(steps - 1)"),
    ("lora_update_svd", "test_lora_update_svd", "t.linalg.svd(r_b @ r_a.T)", "t.linalg.svd(r_b)"),
    ("lora_update_svd", "test_lora_update_svd", "u_small, S, vh_small = t.linalg.svd(r_b @ r_a.T)", "u_small, S, vh_small = t.linalg.svd(r_b @ r_a.T)\n        S = S.flip(0)"),
    ("lora_update_svd", "test_lora_update_svd", "layer.B.detach().float().cpu()", "(layer.scale * layer.B).detach().float().cpu() * 2 + 0 * layer.B.detach().float().cpu()"),
    ("rank_truncate", "test_lora_update_svd", "(U[:, :k] * S[:k], Vh[:k])", "(U[:, :k], Vh[:k])"),
    ("rank_truncate", "test_lora_update_svd", "(U[:, :k] * S[:k], Vh[:k])", "(U[:, -k:] * S[-k:], Vh[-k:])"),
    ("rank_truncate", "test_lora_update_svd", "if not 1 <= k <= len(S):", "if False:"),
    ("random_lora_like", "test_random_lora_like", "(B * (real / (B @ A).norm()), A)", "(B, A)"),
    ("random_lora_like", "test_random_lora_like", "(B * (real / (B @ A).norm()), A)", "(B * (layer.B.norm() / B.norm()), A * (layer.A.norm() / A.norm()))"),
    ("random_lora_like", "test_random_lora_like", "manual_seed(seed)", "manual_seed(0)"),
    ("erase_loss", "test_erase_loss", "eps_null - eta * (eps_concept - eps_null)", "eps_null + eta * (eps_concept - eps_null)"),
    ("erase_loss", "test_erase_loss", "eps_null - eta * (eps_concept - eps_null)", "eps_concept - eta * (eps_concept - eps_null)"),
    ("erase_loss", "test_erase_loss", "encoder_hidden_states=concept, return_dict=False)[0].float()\n    return", "encoder_hidden_states=null, return_dict=False)[0].float()\n    return"),
    ("erase_loss", "test_erase_loss", "apply_slider(lora, 0.0)", "apply_slider(lora, 1.0)"),
]


@pytest.mark.parametrize("function, test_name, old, new", WRONG, ids=[f"{w[0]}-{i}" for i, w in enumerate(WRONG)])
def test_wrong_variants_fail(sol, tests_mod, function, test_name, old, new):
    test = getattr(tests_mod, test_name)
    wrong = variant(sol, function, old, new)
    arguments = [wrong if parameter == function else getattr(sol, parameter) for parameter in names(test)]
    assert fails(test, *arguments), f"a wrong {function} ({new!r}) passed {test_name}"
