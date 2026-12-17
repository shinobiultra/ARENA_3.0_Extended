"""Plumbing for [13.5] Diffusion Transformers and ConceptAttention: the tiny MM-DiT's parameters and plumbing, its sampler,
the toy scenes' masks, SD3.5 loading and generation, mask scoring and plots.

The methods the lesson teaches (patchify, adaLN, joint attention, the read-only concept stream, output-space maps, the hook
on SD3.5's attention and IoU) are written by you in the notebook. This module only runs them.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F

from chapter13_image_generation_interpretability.exercises.part1_diffusion_cross_attention.utils import (  # noqa: F401
    BACKGROUND,
    COLOUR_NAMES,
    IMAGE_SIZE,
    NULL_COLOUR,
    NULL_SHAPE,
    PALETTE,
    SHAPE_NAMES,
    make_scenes,
    to_image,
)

PATCH = 2
GRID = IMAGE_SIZE // PATCH  # 16 x 16 patch tokens

# ---------------------------------------------------------------------------------------------------------------
# The tiny MM-DiT: parameters of one joint block, and the model that stacks them
# ---------------------------------------------------------------------------------------------------------------


def timestep_embedding(times: t.Tensor, dim: int) -> t.Tensor:
    """Sinusoidal embedding of a flow time in [0, 1]: [batch] -> [batch, dim]."""
    half = dim // 2
    freqs = t.exp(-math.log(10000) * t.arange(half, device=times.device) / half)
    angles = 1000 * times[:, None].float() * freqs[None]
    return t.cat([angles.sin(), angles.cos()], -1)


class JointBlock(nn.Module):
    """The parameters of one MM-DiT block: two streams (image and text), each with its own adaLN-Zero modulation,
    q/k/v and output projections and MLP. Only the attention half is yours to write; the MLP half is plumbing."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.dim, self.heads = dim, heads
        self.mod = nn.ModuleDict({s: nn.Linear(dim, 6 * dim) for s in ("img", "txt")})
        self.qkv_proj = nn.ModuleDict({s: nn.Linear(dim, 3 * dim) for s in ("img", "txt")})
        self.out_proj = nn.ModuleDict({s: nn.Linear(dim, dim) for s in ("img", "txt")})
        self.mlp = nn.ModuleDict({s: nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)) for s in ("img", "txt")})
        for s in ("img", "txt"):  # adaLN-Zero: every shift, scale and gate starts at 0, so the block starts as the identity
            nn.init.zeros_(self.mod[s].weight)
            nn.init.zeros_(self.mod[s].bias)

    def modulation(self, stream: str, cond: t.Tensor) -> tuple[t.Tensor, ...]:
        """(shift, scale, gate) for attention and (shift, scale, gate) for the MLP, each [batch, dim]."""
        return self.mod[stream](F.silu(cond)).chunk(6, -1)

    def attn_modulation(self, stream: str, cond: t.Tensor) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
        return self.modulation(stream, cond)[:3]

    def qkv(self, stream: str, x: t.Tensor) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
        """q, k, v of one stream, each [batch, heads, tokens, head_dim]."""
        b, n, _ = x.shape
        q, k, v = self.qkv_proj[stream](x).view(b, n, 3, self.heads, self.dim // self.heads).permute(2, 0, 3, 1, 4)
        return q, k, v

    def project(self, stream: str, out: t.Tensor) -> t.Tensor:
        """Merge heads and apply the stream's output projection: [batch, heads, tokens, head_dim] -> [batch, tokens, dim]."""
        return self.out_proj[stream](merge_heads(out))

    def mlp_half(self, stream: str, x: t.Tensor, cond: t.Tensor) -> t.Tensor:
        shift, scale, gate = self.modulation(stream, cond)[3:]
        h = F.layer_norm(x, (self.dim,)) * (1 + scale[:, None]) + shift[:, None]
        return x + gate[:, None] * self.mlp[stream](h)


def merge_heads(x: t.Tensor) -> t.Tensor:
    b, h, n, d = x.shape
    return x.transpose(1, 2).reshape(b, n, h * d)


class TinyMMDiT(nn.Module):
    """A 3M-parameter MM-DiT for 32 x 32 scenes: 256 image tokens (2 x 2 patches) and two text tokens (a colour word and a shape word).

    `attention_block(img, txt, cond, block) -> (img, txt, probs)` is yours. With `concepts` given, each block instead calls your
    `readonly_fn` and keeps a third, read-only stream of concept tokens; `forward` then also returns the per-layer records.
    """

    def __init__(self, attention_block, patchify, unpatchify, dim: int = 128, depth: int = 6, heads: int = 4):
        super().__init__()
        self.attention_block, self.patchify, self.unpatchify = attention_block, patchify, unpatchify
        self.dim, self.heads = dim, heads
        self.patch_in = nn.Linear(PATCH * PATCH * 3, dim)
        self.pos = nn.Parameter(t.randn(GRID * GRID, dim) * 0.02)
        self.colour, self.shape = nn.Embedding(5, dim), nn.Embedding(4, dim)  # id 4 / id 3 are the "no word" ids
        self.time = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([JointBlock(dim, heads) for _ in range(depth)])
        self.final_mod = nn.Linear(dim, 2 * dim)
        self.patch_out = nn.Linear(dim, PATCH * PATCH * 3)

    def concept_embeddings(self, colours: list[int] | None = None, shapes: list[int] | None = None) -> t.Tensor:
        """The model's own embeddings of some colour and shape words, [n_words, dim]: what the concept tokens start as."""
        device = self.pos.device
        parts = []
        if colours:
            parts.append(self.colour(t.tensor(colours, device=device)))
        if shapes:
            parts.append(self.shape(t.tensor(shapes, device=device)))
        return t.cat(parts, 0)

    def forward(self, x, times, colour, shape, concepts: t.Tensor | None = None, readonly_fn=None):
        cond = self.time(timestep_embedding(times, self.dim))
        img = self.patch_in(self.patchify(x, PATCH)) + self.pos
        txt = t.stack([self.colour(colour), self.shape(shape)], 1)
        con = None if concepts is None else concepts[None].expand(x.shape[0], -1, -1)
        records = []
        for block in self.blocks:
            if con is None:
                img, txt, _ = self.attention_block(img, txt, cond, block)
                img, txt = block.mlp_half("img", img, cond), block.mlp_half("txt", txt, cond)
            else:
                img, txt, con, record = concept_block(block, img, txt, con, cond, readonly_fn)
                records.append(record)
        shift, scale = self.final_mod(F.silu(cond)).chunk(2, -1)
        h = F.layer_norm(img, (self.dim,)) * (1 + scale[:, None]) + shift[:, None]
        out = self.unpatchify(self.patch_out(h), IMAGE_SIZE, IMAGE_SIZE, PATCH)
        return (out, records) if con is not None else out


def concept_block(block: JointBlock, img, txt, con, cond, readonly_fn):
    """One block with a read-only concept stream: the image and text tokens update from your `readonly_fn`'s image and text
    outputs, and the concept tokens update with the text stream's own weights."""
    qkv, mods = {}, {}
    for s, x in (("img", img), ("txt", txt), ("con", con)):
        w = "txt" if s == "con" else s
        shift, scale, gate = block.attn_modulation(w, cond)
        mods[s] = gate
        qkv[s] = block.qkv(w, F.layer_norm(x, (block.dim,)) * (1 + scale[:, None]) + shift[:, None])
    img_out, txt_out, con_out, img_probs, con_probs = readonly_fn(qkv["img"], qkv["txt"], qkv["con"])
    record = {
        "image_out": merge_heads(img_out), "concept_out": merge_heads(con_out), "concept_q": qkv["con"][0], "image_k": qkv["img"][1],
        "image_to_text": img_probs[..., img.shape[1] :].clone(),
    }
    img = img + mods["img"][:, None] * block.project("img", img_out)
    txt = txt + mods["txt"][:, None] * block.project("txt", txt_out)
    con = con + mods["con"][:, None] * block.project("txt", con_out)
    return block.mlp_half("img", img, cond), block.mlp_half("txt", txt, cond), block.mlp_half("txt", con, cond), record


@t.no_grad()
def sample_tiny_dit(model: TinyMMDiT, colour: t.Tensor, shape: t.Tensor, steps: int = 40, guidance: float = 2.0, seed: int = 0) -> t.Tensor:
    """Euler sampling of the flow from noise (time 1) to a picture (time 0), with classifier-free guidance. Returns [n, 3, 32, 32]."""
    device = next(model.parameters()).device
    g = t.Generator(device=device).manual_seed(seed)
    x = t.randn(colour.shape[0], 3, IMAGE_SIZE, IMAGE_SIZE, generator=g, device=device)
    null_c, null_s = t.full_like(colour, NULL_COLOUR), t.full_like(shape, NULL_SHAPE)
    grid = t.linspace(1, 0, steps + 1, device=device)
    for i in range(steps):
        tt = grid[i].expand(x.shape[0])
        v_c, v_u = model(x, tt, colour, shape), model(x, tt, null_c, null_s)
        x = x + (grid[i + 1] - grid[i]) * (v_u + guidance * (v_c - v_u))
    return x.clamp(-1, 1)


# ---------------------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------------------


def show_images(images: t.Tensor, titles: list[str] | None = None, columns: int = 8, title: str = "", scale: float = 1.3):
    n = images.shape[0]
    rows = math.ceil(n / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * scale, rows * scale * 1.15), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n:
            ax.imshow(to_image(images[i]) if images[i].shape[0] == 3 else images[i], interpolation="nearest")
            if titles:
                ax.set_title(titles[i], fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------------------------
# Stable Diffusion 3.5 Medium: loading, prompts, the concept stream's state and image generation
# ---------------------------------------------------------------------------------------------------------------

SD35_ID = "stabilityai/stable-diffusion-3.5-medium"
SD35_REVISION = "176701ef482b98425535f17ec987630f110c313c"
SD35_SIZE = 512
CLIP_TOKENS = 77  # the first 77 text tokens of an SD3 prompt are CLIP's; the rest (zeros here) stand in for T5


def load_sd35(device: str | t.device = "cuda"):
    """SD3.5 Medium in half precision without the T5 text encoder (the CLIP encoders alone carry the prompt)."""
    from diffusers import StableDiffusion3Pipeline

    pipe = StableDiffusion3Pipeline.from_pretrained(
        SD35_ID, revision=SD35_REVISION, text_encoder_3=None, tokenizer_3=None, torch_dtype=t.float16
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def sd3_qkv(attn, x: t.Tensor, stream: str) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """q, k, v of one stream of an SD3 joint attention layer, each [batch, heads, tokens, head_dim], with its q/k norm applied.

    `stream` is "img" (the layer's `to_q`, `to_k`, `to_v`) or "txt" (its `add_q_proj`, `add_k_proj`, `add_v_proj`)."""
    b, n, _ = x.shape
    names = ("to_q", "to_k", "to_v") if stream == "img" else ("add_q_proj", "add_k_proj", "add_v_proj")
    q, k, v = (getattr(attn, name)(x).view(b, n, attn.heads, -1).transpose(1, 2) for name in names)
    norm_q, norm_k = (attn.norm_q, attn.norm_k) if stream == "img" else (attn.norm_added_q, attn.norm_added_k)
    return (norm_q(q) if norm_q is not None else q), (norm_k(k) if norm_k is not None else k), v


class ConceptState:
    """The part of ConceptAttention that is bookkeeping, for SD3's joint blocks.

    It holds the concept tokens (embedded as prompt words and passed through the pipeline's own `context_embedder`), notes each
    denoising step's conditioning vector (a forward-pre hook on block 0 reads `temb`, so diffusers is not edited), gives each
    layer the concept tokens in the text stream's adaLN-normalised form, advances them through the text stream's own attention
    output projection and MLP, and keeps the running mean over denoising steps of the maps your functions return.
    """

    def __init__(self, pipe, concepts: list[str], layers: list[int] | None, output_map, raw_map):
        self.transformer = pipe.transformer
        self.blocks = list(self.transformer.transformer_blocks)
        self.layers = list(range(len(self.blocks))) if layers is None else list(layers)
        self.concepts, self.output_map, self.raw_map = concepts, output_map, raw_map
        self.initial = self.embed(pipe, concepts)
        self.sums: dict[str, dict[int, t.Tensor]] = {"output": {}, "raw": {}, "prompt": {}}
        self.steps = 0
        self.con = self.mod = self.temb = None
        self.originals = [b.attn.processor for b in self.blocks]
        self.handle = self.blocks[0].register_forward_pre_hook(self._start_step, with_kwargs=True)

    @t.no_grad()
    def embed(self, pipe, words) -> t.Tensor:
        """Concept tokens [K, dim]: the mean CLIP embedding of each word's own tokens, through the pipeline's context embedder.
        (`words` may also be ready-made prompt-space embeddings [K, joint_attention_dim].)"""
        if isinstance(words, t.Tensor):
            return self.transformer.context_embedder(words.to(self.transformer.dtype))
        rows = []
        for word in words:
            if word.startswith("~random"):  # a random vector with the typical norm of a word embedding: a control concept
                g = t.Generator().manual_seed(sum(map(ord, word)))
                rows.append(t.randn(self.transformer.config.joint_attention_dim, generator=g).to(self.transformer.device) * self.word_scale(pipe))
                continue
            embeds, *_ = pipe.encode_prompt(prompt=word, prompt_2=word, prompt_3=None, do_classifier_free_guidance=False, device=pipe.device)
            n = len(pipe.tokenizer(word).input_ids) - 2  # without BOS and EOS
            rows.append(embeds[0, 1 : 1 + n].mean(0))
        return self.transformer.context_embedder(t.stack(rows).to(self.transformer.dtype))

    @t.no_grad()
    def word_scale(self, pipe) -> float:
        """Per-feature standard deviation of a typical word embedding, so random concepts have a comparable size."""
        embeds, *_ = pipe.encode_prompt(prompt="a cat", prompt_2="a cat", prompt_3=None, do_classifier_free_guidance=False, device=pipe.device)
        return float(embeds[0, 1:3].float().std())

    def _start_step(self, module, args, kwargs):
        self.temb = kwargs["temb"]
        self.con = self.initial[None].expand(self.temb.shape[0], -1, -1)
        self.steps += 1

    def concept_input(self, index: int) -> t.Tensor:
        """The concept tokens as block `index`'s text stream normalises them, [batch, K, dim]."""
        block = self.blocks[index]
        out = block.norm1_context(self.con, emb=self.temb) if not block.context_pre_only else (block.norm1_context(self.con, self.temb),)
        self.mod = out[1:]
        return out[0]

    def advance(self, index: int, concept_out: t.Tensor) -> None:
        """Residual update of the concept tokens with the text stream's output projection and MLP (not needed after the last block)."""
        block = self.blocks[index]
        if block.context_pre_only:
            return
        gate_msa, shift_mlp, scale_mlp, gate_mlp = self.mod
        con = self.con + gate_msa[:, None] * block.attn.to_add_out(concept_out)
        h = block.norm2_context(con) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        self.con = con + gate_mlp[:, None] * block.ff_context(h)

    def record(self, index: int, image_out: t.Tensor, concept_out: t.Tensor, concept_q: t.Tensor, image_k: t.Tensor, image_probs: t.Tensor, n_image: int):
        """Add this layer's maps (conditional half of the batch only) to the running sums."""
        from_prompt = image_probs[-1:, :, :, n_image : n_image + CLIP_TOKENS].float().mean(1)  # [1, patches, 77]
        maps = {
            "output": self.output_map(image_out[-1:].float(), concept_out[-1:].float()),
            "raw": self.raw_map(concept_q[-1:].float(), image_k[-1:].float()),
            "prompt": from_prompt,
        }
        for name, m in maps.items():
            self.sums[name][index] = self.sums[name].get(index, 0) + m[0]

    def maps(self, name: str, layers: list[int] | None = None) -> t.Tensor:
        """The step-averaged maps, [layers, patches, concepts] ("prompt": [layers, patches, 77])."""
        use = self.layers if layers is None else layers
        return t.stack([self.sums[name][i] / self.steps for i in use])  # each layer is hit once per denoising step

    def reset(self) -> None:
        self.sums = {"output": {}, "raw": {}, "prompt": {}}
        self.steps = 0

    def close(self) -> None:
        """Remove the hook and put the original attention processors back."""
        self.handle.remove()
        for block, original in zip(self.blocks, self.originals):
            block.attn.processor = original


def word_positions(pipe, prompt: str, word: str) -> list[int]:
    """Positions of `word`'s CLIP tokens inside `prompt`'s token ids (both CLIP tokenizers share the same ids)."""
    ids = pipe.tokenizer(prompt).input_ids
    target = pipe.tokenizer(word).input_ids[1:-1]
    for start in range(len(ids) - len(target) + 1):
        if ids[start : start + len(target)] == target:
            return list(range(start, start + len(target)))
    raise ValueError(f"{word!r} not found in {prompt!r}")


def background_mask(image: np.ndarray, threshold: float = 0.12) -> np.ndarray:
    """Object mask of a picture on a plain background: pixels further than `threshold` (max over channels, images in [0, 1])
    from the median colour of the picture's border."""
    border = np.concatenate([image[:4].reshape(-1, 3), image[-4:].reshape(-1, 3), image[:, :4].reshape(-1, 3), image[:, -4:].reshape(-1, 3)])
    return np.abs(image - np.median(border, 0)).max(-1) > threshold


def run_sd35(pipe, state: ConceptState, items: list[dict], steps: int = 28, guidance: float = 4.5, desc: str = "drawing") -> list[dict]:
    """Draw each item (`prompt`, `seed`, `words`: the prompt words whose own attention to keep) with the hook installed.

    Returns one dict per item with the picture ([512, 512, 3] uint8), the step-averaged maps of every hooked layer for the
    concept set (`output` and `raw`, [layers, 1024, concepts]) and the prompt's own attention to each word (`prompt`, [layers, 1024, words]; None when `words` is empty).
    """
    from tqdm.auto import tqdm

    results = []
    for item in tqdm(items, desc=desc):
        state.reset()
        generator = t.Generator(device=pipe.device).manual_seed(item["seed"])
        image = pipe(item["prompt"], num_inference_steps=steps, guidance_scale=guidance, height=SD35_SIZE, width=SD35_SIZE, generator=generator).images[0]
        from_prompt = state.maps("prompt").cpu()
        per_word = [from_prompt[:, :, word_positions(pipe, item["prompt"], w)].mean(-1) for w in item["words"]]
        results.append(dict(item, image=np.asarray(image), output=state.maps("output").cpu(), raw=state.maps("raw").cpu(), prompt=t.stack(per_word, -1) if per_word else None))
    return results


def plot_quiz_runs(q1: dict, q2: dict, q3: dict, q4: dict, q5: dict):
    """One panel per quiz question: the lesson's own value next to the quiz run(s)."""
    panels = [
        ("Q1: tiny DiT, output-space IoU", q1),
        ("Q2: SD3.5, one vs two objects", q2),
        ("Q3: SD3.5, IoU by block group", q3),
        ("Q4: SD3.5, 28 vs 4 steps", q4),
        ("Q5: cat patches, dog vs background", q5),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4), constrained_layout=True)
    for ax, (title, values) in zip(axes, panels):
        labels = list(values)
        ax.bar(range(len(labels)), [values[k] for k in labels], color=["tab:gray" if i == 0 and "Q3" not in title and "Q5" not in title else "tab:blue" for i in range(len(labels))], width=0.65)
        ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right", fontsize=8)
        ax.set(title=title, ylim=(0, 1.1), ylabel="mean IoU" if "Q5" not in title else "share of the cat's patches")
        ax.title.set_fontsize(9)
        for i, k in enumerate(labels):
            ax.text(i, values[k] + 0.02, f"{values[k]:.2f}", ha="center", fontsize=8)
    return fig
