"""Tests for [13.5] Diffusion Transformers and ConceptAttention.

Every test takes the learner's own function(s). Oracles are library functions (`F.unfold`, `F.scaled_dot_product_attention`,
`F.layer_norm`), identities (adaLN-Zero is the identity at initialisation; a perfect velocity has zero loss) and hand-worked
fixtures, so no test needs a model download or a GPU.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch as t
import torch.nn.functional as F

from chapter13_image_generation_interpretability.exercises.part5_dit_concept_attention import utils


def _passed(name: str) -> None:
    print(f"All tests in `{name}` passed!")


def test_patchify(patchify: Callable):
    x = t.randn(2, 3, 8, 6)
    out = patchify(x, 2)
    assert out.shape == (2, 12, 12), f"8 x 6 images with 2 x 2 patches have 4 * 3 = 12 tokens of width 3 * 2 * 2 = 12, got {tuple(out.shape)}"
    t.testing.assert_close(out, F.unfold(x, 2, stride=2).transpose(1, 2))  # library oracle: row-major patches, channels first
    coded = t.arange(1 * 1 * 4 * 6).float().view(1, 1, 4, 6)
    assert out.shape[1] == 12 and patchify(coded, 2)[0, 1].tolist() == [2.0, 3.0, 8.0, 9.0], "token 1 must be the patch one step to the right of the first"
    try:
        patchify(t.zeros(1, 3, 5, 4), 2)
    except ValueError:
        pass
    else:
        raise AssertionError("a 5 x 4 image does not divide into 2 x 2 patches: raise a ValueError")
    _passed("test_patchify")


def test_unpatchify(unpatchify: Callable, patchify: Callable):
    x = t.randn(2, 3, 8, 6)
    t.testing.assert_close(unpatchify(patchify(x, 2), 8, 6, 2), x)
    tokens = t.randn(2, 12, 12)
    t.testing.assert_close(unpatchify(tokens, 8, 6, 2), F.fold(tokens.transpose(1, 2), (8, 6), 2, stride=2))
    _passed("test_unpatchify")


def test_adaptive_layer_norm(adaptive_layer_norm: Callable):
    x = t.tensor([[[1.0, 3.0], [7.0, 7.0]]])
    shift, scale = t.tensor([[0.5, -0.5]]), t.tensor([[1.0, 0.0]])
    out = adaptive_layer_norm(x, shift, scale)
    s = 1 / math.sqrt(1 + 1e-5)
    t.testing.assert_close(out, t.tensor([[[-s * 2 + 0.5, s * 1 - 0.5], [0.5, -0.5]]]), atol=1e-4, rtol=1e-4)
    big = t.randn(3, 5, 16) * 7 + 3
    t.testing.assert_close(adaptive_layer_norm(big, t.zeros(3, 16), t.zeros(3, 16)), F.layer_norm(big, (16,)))
    _passed("test_adaptive_layer_norm")


def test_scaled_attention(scaled_attention: Callable):
    q, k, v = t.randn(2, 3, 5, 8), t.randn(2, 3, 7, 8), t.randn(2, 3, 7, 8)
    out, probs = scaled_attention(q, k, v)
    t.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v), atol=1e-5, rtol=1e-5)
    assert probs.shape == (2, 3, 5, 7), f"probs should be [batch, heads, queries, keys], got {tuple(probs.shape)}"
    want = (t.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(8)).softmax(-1)
    t.testing.assert_close(probs, want, atol=1e-5, rtol=1e-5, msg="the output is right, but the second result must be the attention weights that made it: one row per query, summing to 1 over the keys")
    _passed("test_scaled_attention")


def _random_block(dim: int = 16, heads: int = 2, zero: bool = False) -> utils.JointBlock:
    t.manual_seed(0)
    block = utils.JointBlock(dim, heads)
    if not zero:
        for p in block.mod.parameters():
            p.data.normal_(0, 0.5)
    return block


def test_dit_attention_block(dit_attention_block: Callable):
    img, txt, cond = t.randn(2, 6, 16), t.randn(2, 2, 16), t.randn(2, 16)
    zero = _random_block(zero=True)
    img_out, txt_out, probs = dit_attention_block(img, txt, cond, zero)
    assert t.equal(img_out, img) and t.equal(txt_out, txt), "adaLN-Zero: with every gate at 0 the block must be the identity"
    block = _random_block()
    img_out, txt_out, probs = dit_attention_block(img, txt, cond, block)
    assert probs.shape == (2, 2, 8, 8), f"joint attention is over 6 image + 2 text tokens, so probs are [2, 2, 8, 8]; got {tuple(probs.shape)}"
    # Independent oracle written with library calls only.
    both = {}
    for name, x in (("img", img), ("txt", txt)):
        shift, scale, gate = block.mod[name](F.silu(cond)).chunk(6, -1)[:3]
        h = F.layer_norm(x, (16,)) * (1 + scale[:, None]) + shift[:, None]
        both[name] = (block.qkv_proj[name](h).view(2, -1, 3, 2, 8).permute(2, 0, 3, 1, 4), gate)
    q, k, v = (t.cat([both["img"][0][i], both["txt"][0][i]], 2) for i in range(3))
    attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(2, 8, 16)
    want_img = img + both["img"][1][:, None] * block.out_proj["img"](attn[:, :6])
    want_txt = txt + both["txt"][1][:, None] * block.out_proj["txt"](attn[:, 6:])
    t.testing.assert_close(img_out, want_img, atol=1e-5, rtol=1e-5)
    t.testing.assert_close(txt_out, want_txt, atol=1e-5, rtol=1e-5)
    want_probs = (q @ k.transpose(-1, -2) / math.sqrt(8)).softmax(-1)
    t.testing.assert_close(probs, want_probs, atol=1e-5, rtol=1e-5, msg="return the probabilities of the joint attention: rows are queries, columns are keys, image tokens first")
    # Joint attention means the text can change the image: a different text token must change the image tokens.
    other_img, _, _ = dit_attention_block(img, t.randn_like(txt), cond, block)
    assert not t.allclose(img_out, other_img), "the image tokens must attend to the text tokens"
    _passed("test_dit_attention_block")


def test_flow_matching_loss(flow_matching_loss: Callable):
    x0, noise = t.randn(8, 3, 4, 4), t.randn(8, 3, 4, 4)
    times = 0.1 + 0.8 * t.rand(8)
    c, s = t.arange(8) % 4, t.arange(8) % 3

    def perfect(x, times, colour, shape):  # knows both x0 and the noise: returns the exact velocity noise - x0
        return noise - x0

    assert float(flow_matching_loss(perfect, x0, c, s, times, noise)) < 1e-10, "a model that predicts noise - x0 must have zero loss"
    seen = {}

    def spy(x, times, colour, shape):  # the same argument names as `utils.TinyMMDiT.forward`
        seen.update(x_t=x, times=times, colour=colour, shape=shape)
        return t.zeros_like(x)

    loss = flow_matching_loss(spy, x0, c, s, times, noise)
    w = times.view(-1, 1, 1, 1)
    t.testing.assert_close(seen["x_t"], (1 - w) * x0 + w * noise, msg="x_t = (1 - time) * x0 + time * noise: time 0 is the clean picture, time 1 pure noise")
    t.testing.assert_close(loss, ((noise - x0) ** 2).mean(), msg="the target is the velocity noise - x0")
    t.testing.assert_close(seen["times"], times, msg="the model must be told the time of each noisy picture")
    assert t.equal(seen["colour"], c) and t.equal(seen["shape"], s), "call the model as model(x_t, times, colour, shape): the colour ids come before the shape ids"
    _passed("test_flow_matching_loss")


def test_train_tiny_dit(train_tiny_dit: Callable, flow_matching_loss: Callable, dit_attention_block: Callable, patchify: Callable, unpatchify: Callable):
    t.manual_seed(0)
    model = utils.TinyMMDiT(dit_attention_block, patchify, unpatchify, dim=32, depth=1, heads=2)
    before = [p.detach().clone() for p in model.parameters()]
    seen = {"colour": [], "shape": [], "times": [], "calls": 0}
    forward = model.forward

    def spy(x, times, colour, shape, *args, **kwargs):
        seen["colour"].append(colour.clone())
        seen["shape"].append(shape.clone())
        seen["times"].append(times.clone())
        seen["calls"] += 1
        return forward(x, times, colour, shape, *args, **kwargs)

    model.forward = spy
    losses = train_tiny_dit(model, steps=12, batch_size=32, lr=1e-3, seed=0)
    assert len(losses) == 12 and all(isinstance(x, float) for x in losses), "return one Python float loss per step"
    assert seen["calls"] == 12, f"one forward pass per step, got {seen['calls']}"
    moved = sum(float((a - b.detach()).abs().sum()) for a, b in zip(before, model.parameters()))
    assert moved > 0, "the parameters did not change: call optimiser.step()"
    ids = t.cat(seen["colour"])
    share = float((ids == utils.NULL_COLOUR).float().mean())
    assert 0.03 < share < 0.25, f"about 10% of the colour ids should be the no-word id {utils.NULL_COLOUR}; got {share:.2f}"
    assert float((ids < 4).float().mean()) > 0.75, "most prompts must keep their colour"
    no_prompt = (ids == utils.NULL_COLOUR) & (t.cat(seen["shape"]) == utils.NULL_SHAPE)
    assert float(no_prompt.float().mean()) > 0.03, "about 10% of the pictures should have no prompt at all: drop the colour and the shape of the same pictures"
    times = t.cat(seen["times"])
    assert float(times.min()) >= 0 and float(times.max()) <= 1 and 0.2 < float(times.std()) < 0.38, "draw one time per picture, uniformly between 0 and 1"
    _passed("test_train_tiny_dit")


def _qkv(heads: int, n: int, d: int):
    return tuple(t.randn(2, heads, n, d) for _ in range(3))


def test_readonly_concept_attention(readonly_concept_attention: Callable):
    heads, d = 2, 4
    img, txt, con = _qkv(heads, 6, d), _qkv(heads, 2, d), _qkv(heads, 3, d)
    img_out, txt_out, con_out, img_probs, con_probs = readonly_concept_attention(img, txt, con)
    assert img_out.shape == (2, heads, 6, d) and txt_out.shape == (2, heads, 2, d) and con_out.shape == (2, heads, 3, d)
    assert img_probs.shape == (2, heads, 6, 8), f"image queries attend to 6 image + 2 text keys; got probs {tuple(img_probs.shape)}"
    assert con_probs.shape == (2, heads, 3, 9), f"concept queries attend to 6 image + 3 concept keys; got probs {tuple(con_probs.shape)}"
    main_k, main_v = t.cat([img[1], txt[1]], 2), t.cat([img[2], txt[2]], 2)
    t.testing.assert_close(img_out, F.scaled_dot_product_attention(img[0], main_k, main_v), atol=1e-5, rtol=1e-5)
    t.testing.assert_close(txt_out, F.scaled_dot_product_attention(txt[0], main_k, main_v), atol=1e-5, rtol=1e-5)
    t.testing.assert_close(
        con_out, F.scaled_dot_product_attention(con[0], t.cat([img[1], con[1]], 2), t.cat([img[2], con[2]], 2)), atol=1e-5, rtol=1e-5
    )
    want_img = (img[0] @ main_k.transpose(-1, -2) / math.sqrt(d)).softmax(-1)
    want_con = (con[0] @ t.cat([img[1], con[1]], 2).transpose(-1, -2) / math.sqrt(d)).softmax(-1)
    t.testing.assert_close(img_probs, want_img, atol=1e-5, rtol=1e-5, msg="img_probs must be the weights of the image queries: image keys first, then text keys")
    t.testing.assert_close(con_probs, want_con, atol=1e-5, rtol=1e-5, msg="con_probs must be the weights of the concept queries: image keys first, then concept keys")
    # Read-only: change the concepts completely and the image and text outputs must be bit-identical.
    other = tuple(3 * x + 1 for x in con)
    again = readonly_concept_attention(img, txt, other)
    assert t.equal(img_out, again[0]) and t.equal(txt_out, again[1]), "the image and text outputs changed when the concepts changed: nothing may attend to a concept"
    assert not t.allclose(con_out, again[2]), "the concept outputs must depend on the concepts"
    # The prompt is not visible to concepts: change the text and the concept outputs stay identical.
    third = readonly_concept_attention(img, tuple(t.randn_like(x) for x in txt), con)
    assert t.equal(con_out, third[2]), "concept tokens attend to the image and to each other, not to the prompt"
    _passed("test_readonly_concept_attention")


def test_output_space_map(output_space_map: Callable):
    image_out = t.tensor([[[2.0, 0.0], [0.0, 1.0]]])
    concept_out = t.eye(2)[None]
    want = t.tensor([[[math.e**2, 1.0], [1.0, math.e]]])
    t.testing.assert_close(output_space_map(image_out, concept_out), want / want.sum(-1, keepdim=True))
    same = output_space_map(t.randn(1, 5, 4) * 10, t.ones(1, 2, 4)[:, :1].repeat(1, 2, 1))
    t.testing.assert_close(same, t.full((1, 5, 2), 0.5))  # two identical concepts split every patch evenly, whatever its size
    image_out, concept_out = t.randn(3, 5, 4), t.randn(3, 7, 4)
    many = output_space_map(image_out, concept_out)
    assert many.shape == (3, 5, 7), "maps are [batch, patches, concepts]"
    for b in range(3):
        one = output_space_map(image_out[b : b + 1], concept_out[b : b + 1])
        t.testing.assert_close(many[b : b + 1], one, atol=1e-5, rtol=1e-5, msg="each picture must be compared with its own concept outputs, not with those of another picture in the batch")
    _passed("test_output_space_map")


def test_average_layer_maps(average_layer_maps: Callable):
    maps = t.softmax(t.randn(4, 2, 5, 3), -1)
    out = average_layer_maps(maps)
    assert out.shape == (2, 5, 3), f"average over the layer axis (the first), got {tuple(out.shape)}"
    t.testing.assert_close(out, sum(maps[i] for i in range(4)) / 4)
    t.testing.assert_close(out.sum(-1), t.ones(2, 5))
    _passed("test_average_layer_maps")


def test_raw_key_map(raw_key_map: Callable):
    heads, d = 2, 4
    concept_q, image_k = t.randn(2, heads, 3, d), t.randn(2, heads, 6, d)
    out = raw_key_map(concept_q, image_k)
    assert out.shape == (2, 6, 3), f"[batch, patches, concepts], got {tuple(out.shape)}"
    scores = t.einsum("bhkd,bhnd->bnk", concept_q, image_k) / (math.sqrt(d) * heads)
    t.testing.assert_close(out, scores.softmax(-1), atol=1e-5, rtol=1e-5)
    zero = raw_key_map(t.randn(1, heads, 2, d), t.zeros(1, heads, 5, d))
    t.testing.assert_close(zero, t.full((1, 5, 2), 0.5))  # identical keys cannot tell two concepts apart
    _passed("test_raw_key_map")


def test_segmentation_iou(segmentation_iou: Callable):
    truth = t.zeros(4, 4, dtype=t.bool)
    truth[:2, :2] = True
    assert segmentation_iou(truth, truth) == 1.0
    assert segmentation_iou(~truth, truth) == 0.0
    one = t.zeros(4, 4, dtype=t.bool)
    one[0, 0] = True
    assert abs(segmentation_iou(one, truth) - 0.25) < 1e-6, "one pixel inside a four-pixel truth: 1 / 4"
    assert abs(segmentation_iou(t.ones(4, 4, dtype=t.bool), truth) - 0.25) < 1e-6, "everything predicted: 4 / 16"
    left, right = t.tensor([1, 1, 0], dtype=t.bool), t.tensor([0, 1, 1], dtype=t.bool)
    assert abs(segmentation_iou(left, right) - 1 / 3) < 1e-6, "[1, 1, 0] against [0, 1, 1]: one shared element, three covered by either mask"
    assert segmentation_iou(t.zeros(4, 4, dtype=t.bool), t.zeros(4, 4, dtype=t.bool)) == 1.0, "two empty masks: IoU 1 by convention"
    assert abs(segmentation_iou(one.float(), truth.float()) - 0.25) < 1e-6, "masks may arrive as floats"
    _passed("test_segmentation_iou")


def _tiny_sd3():
    """A random 3-layer SD3 transformer small enough for a CPU test (its first block has dual attention, like SD3.5 Medium's)."""
    import types

    from diffusers import SD3Transformer2DModel

    t.manual_seed(0)
    model = SD3Transformer2DModel(
        sample_size=8, patch_size=2, in_channels=4, num_layers=3, attention_head_dim=8, num_attention_heads=2, joint_attention_dim=16,
        caption_projection_dim=16, pooled_projection_dim=16, out_channels=4, pos_embed_max_size=8, qk_norm="rms_norm", dual_attention_layers=(0,),
    ).eval()
    inputs = dict(
        hidden_states=t.randn(2, 4, 8, 8), timestep=t.tensor([500.0, 500.0]), encoder_hidden_states=t.randn(2, 5, 16), pooled_projections=t.randn(2, 16)
    )
    return model, types.SimpleNamespace(transformer=model), inputs


def test_concept_attention_hook(concept_attention_hook: Callable):
    model, pipe, inputs = _tiny_sd3()
    with t.no_grad():
        reference = model(**inputs, return_dict=False)[0]
    concepts = t.randn(3, 16)
    state = concept_attention_hook(pipe, concepts, [0, 2])
    with t.no_grad():
        hooked = model(**inputs, return_dict=False)[0]
    assert t.equal(reference, hooked), "the hooked transformer must produce bit-identical outputs: the concepts only read"
    out_maps = state.maps("output")
    assert out_maps.shape == (2, 16, 3), f"output-space maps for 2 layers, 16 patches, 3 concepts: got {tuple(out_maps.shape)}"
    t.testing.assert_close(out_maps.sum(-1), t.ones(2, 16))
    assert state.maps("raw").shape == (2, 16, 3) and state.maps("prompt").shape == (2, 16, 5)
    state.reset()
    state.close()
    # Run the original blocks with concepts in the text slots. Keep each block's real image input,
    # and carry the new text output through *every* block, even the one we didn't ask to record.
    model, pipe, inputs = _tiny_sd3()
    seen = []

    def save_inputs(_block, _args, kwargs):
        seen.append(kwargs)

    handles = [b.register_forward_pre_hook(save_inputs, with_kwargs=True) for b in model.transformer_blocks]
    concepts = t.randn(3, 16)  # _tiny_sd3 resets the seed, so both calls use the same inputs
    state = concept_attention_hook(pipe, concepts, [0])
    with t.no_grad():
        model(**inputs, return_dict=False)
    t.testing.assert_close(state.maps("output")[0], out_maps[0], atol=2e-4, rtol=2e-4)
    state.close()
    for handle in handles:
        handle.remove()
    with t.no_grad():
        con = model.context_embedder(concepts)[None].expand(2, -1, -1)
        for i, block in enumerate(model.transformer_blocks):
            h, e, emb = (seen[i][name] for name in ("hidden_states", "encoder_hidden_states", "temb"))
            if i in (0, 2):
                img = block.norm1(h, emb=emb)[0]
                if block.context_pre_only:
                    txt, concept = block.norm1_context(e, emb), block.norm1_context(con, emb)
                else:
                    txt = block.norm1_context(e, emb=emb)[0]
                    concept = block.norm1_context(con, emb=emb)[0]
                qi, ki, vi = utils.sd3_qkv(block.attn, img, "img")
                _, kt, vt = utils.sd3_qkv(block.attn, txt, "txt")
                qc, kc, vc = utils.sd3_qkv(block.attn, concept, "txt")
                image_out = F.scaled_dot_product_attention(qi, t.cat([ki, kt], 2), t.cat([vi, vt], 2))
                concept_out = F.scaled_dot_product_attention(qc, t.cat([ki, kc], 2), t.cat([vi, vc], 2))
                scores = utils.merge_heads(image_out) @ utils.merge_heads(concept_out).transpose(1, 2)
                t.testing.assert_close(
                    out_maps[i // 2], scores[-1].softmax(-1), atol=2e-4, rtol=2e-4,
                    msg=f"Check the output map at block {i}. Advance the concepts even at unrecorded blocks.",
                )
            if i < 2:
                con, _ = block(h, con, emb)
    _passed("test_concept_attention_hook")
