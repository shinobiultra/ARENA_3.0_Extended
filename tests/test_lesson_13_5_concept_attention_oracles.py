"""13.5 Diffusion Transformers and ConceptAttention: the section's tests against the solutions, and wrong variants that must fail.

No model is downloaded. The hook test builds a random three-layer SD3 transformer on the CPU.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest
import torch as t

PART = "chapter13_image_generation_interpretability.exercises.part5_dit_concept_attention"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


@pytest.fixture(autouse=True)
def seeded():
    threads = t.get_num_threads()
    t.set_num_threads(min(threads, 4))
    t.manual_seed(0)
    yield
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


ALL = [
    "patchify", "unpatchify", "adaptive_layer_norm", "scaled_attention", "dit_attention_block", "flow_matching_loss", "train_tiny_dit",
    "readonly_concept_attention", "output_space_map", "average_layer_maps", "raw_key_map", "segmentation_iou", "concept_attention_hook",
]


@pytest.mark.parametrize("name", ALL)
def test_solutions_pass(sol, tests_mod, name):
    test = getattr(tests_mod, f"test_{name}")
    test(*(getattr(sol, p) for p in inspect.signature(test).parameters))


WRONG = [
    ("scaled_attention", "return probs @ v, probs", "return probs @ v, t.full_like(probs, 1 / probs.shape[-1])"),
    ("scaled_attention", " / math.sqrt(q.shape[-1])", ""),
    ("dit_attention_block", "return img, txt, probs", "return img, txt, probs.transpose(-1, -2)"),
    ("dit_attention_block", 'gates["txt"]', 'gates["img"]'),
    ("flow_matching_loss", "colour, shape), noise", "shape, colour), noise"),
    ("flow_matching_loss", "model(x_t, times,", "model(x_t, t.zeros_like(times),"),
    ("flow_matching_loss", "noise - x0)", "x0 - noise)"),
    ("flow_matching_loss", "(1 - w) * x0 + w * noise", "w * x0 + (1 - w) * noise"),
    ("readonly_concept_attention", "con_out, img_probs, con_probs", "con_out, t.zeros_like(img_probs), con_probs"),
    ("readonly_concept_attention", "con_out, img_probs, con_probs", "con_out, img_probs, t.zeros_like(con_probs)"),
    ("readonly_concept_attention", "t.cat([k_img, k_con], 2), t.cat([v_img, v_con], 2)", "k_main, v_main"),
    ("output_space_map", "concept_out.transpose", "concept_out[:1].transpose"),
    ("output_space_map", ".softmax(-1)", ".softmax(1)"),
    ("average_layer_maps", "maps.mean(0)", "maps.log().mean(0).softmax(-1)"),
    ("raw_key_map", "scores.mean(1).softmax(-1)", "scores.softmax(-1).mean(1)"),
    ("segmentation_iou", "(p | g).sum().item()", "max(p.sum().item(), g.sum().item())"),
]


@pytest.mark.parametrize("name,old,new", WRONG)
def test_wrong_versions_fail(sol, tests_mod, name, old, new):
    wrong = variant(sol, name, old, new) if name != "readonly_concept_attention" or "return" in old or old.startswith("t.cat") else None
    if wrong is None:  # the names also appear in the lines above the return, so replace only there
        source = textwrap.dedent(inspect.getsource(sol.readonly_concept_attention))
        head, last = source.rsplit("return ", 1)
        namespace = dict(vars(sol))
        exec(compile(head + "return " + last.replace(old, new), name, "exec"), namespace)
        wrong = namespace[name]
    test = getattr(tests_mod, f"test_{name}")
    args = [wrong if p == name else getattr(sol, p) for p in inspect.signature(test).parameters]
    assert fails(test, *args), f"test_{name} accepted a wrong version: {old} -> {new}"


@pytest.mark.parametrize(
    "old,new",
    [
        ("shape = t.where(drop, utils.NULL_SHAPE, shape)", "pass"),
        ("shape = t.where(drop, utils.NULL_SHAPE, shape)", "shape = t.where(t.rand(batch_size) < 0.1, utils.NULL_SHAPE, shape)"),
        ("times = t.rand(batch_size, device=device, generator=generator)", "times = t.full((batch_size,), 0.5)"),
        ("optimiser.step()", "pass"),
    ],
)
def test_wrong_training_loops_fail(sol, tests_mod, old, new):
    wrong = variant(sol, "train_tiny_dit", old, new)
    assert fails(tests_mod.test_train_tiny_dit, wrong, sol.flow_matching_loss, sol.dit_attention_block, sol.patchify, sol.unpatchify)


def test_other_correct_versions_pass(sol, tests_mod):
    def loss_with_names(model, x0, colour, shape, times, noise):
        w = times[:, None, None, None]
        return (model(x0 + w * (noise - x0), times=times, colour=colour, shape=shape) - (noise - x0)).pow(2).mean()

    tests_mod.test_flow_matching_loss(loss_with_names)

    def attention_by_einsum(q, k, v):
        weights = t.einsum("bhqd,bhkd->bhqk", q * q.shape[-1] ** -0.5, k).softmax(-1)
        return t.einsum("bhqk,bhkd->bhqd", weights, v), weights

    tests_mod.test_scaled_attention(attention_by_einsum)
    tests_mod.test_output_space_map(lambda image, concept: t.einsum("bpd,bcd->bpc", image, concept).softmax(-1))
    tests_mod.test_segmentation_iou(lambda p, g: 1.0 if not (p.bool() | g.bool()).any() else float((p.bool() & g.bool()).sum() / (p.bool() | g.bool()).sum()))
