# %%


import copy
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import Tensor
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

device = t.device("cpu")  # every model here is small enough for a CPU, and CPU results are reproducible

# Make sure exercises are in the path
chapter = "chapter5_modern_architectures"
section = "part1_gemma_from_scratch"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part1_gemma_from_scratch.tests as tests
import part1_gemma_from_scratch.utils as utils

MAIN = __name__ == "__main__"

# %%

LOCAL, GLOBAL = "sliding_attention", "full_attention"


@dataclass
class GemmaConfig:
    """
    Everything that defines the architecture. The switches at the bottom turn conventions off, which is how we make
    the controls in Part 3 and the Llama in the Bonus. A real Gemma 3 uses the defaults.
    """

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    layer_types: list[str]  # LOCAL or GLOBAL, one per layer
    sliding_window: int = 512
    rope_theta: float = 1_000_000.0  # RoPE base of the global layers
    rope_local_theta: float = 10_000.0  # RoPE base of the local layers
    query_pre_attn_scalar: float = 256.0  # attention scores are divided by sqrt of this
    rms_norm_eps: float = 1e-6
    # Switches (all on for Gemma 3):
    scale_embeddings: bool = True  # multiply token embeddings by sqrt(hidden_size)
    use_rope: bool = True  # rotate queries and keys by their position
    interleave_kv: bool = True  # each KV head is repeated next to itself (the right order)
    qk_norm: bool = True  # RMSNorm on queries and keys
    sandwich_norms: bool = True  # a norm after each sublayer as well as before it
    norm_offset: bool = True  # RMSNorm scale is 1 + weight (Gemma) rather than weight (Llama)
    hidden_act: str = "gelu_tanh"  # the MLP's activation: "gelu_tanh" or "silu"


def five_to_one(n_layers: int) -> list[str]:
    """Gemma 3's layer pattern: layers 0-4 local, layer 5 global, and so on (the 6th, 12th, ... layers are global)."""
    return [GLOBAL if (i + 1) % 6 == 0 else LOCAL for i in range(n_layers)]


gemma3_270m_config = GemmaConfig(
    vocab_size=262144,
    hidden_size=640,
    intermediate_size=2048,
    num_hidden_layers=18,
    num_attention_heads=4,
    num_key_value_heads=1,
    head_dim=256,
    layer_types=five_to_one(18),
)
print("Gemma 3 270M layer pattern:", "".join("G" if kind == GLOBAL else "l" for kind in gemma3_270m_config.layer_types))

# %%

class GemmaRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, offset: bool = True):
        super().__init__()
        self.eps = eps
        self.offset = offset
        self.weight = nn.Parameter(t.zeros(dim) if offset else t.ones(dim))

    def scale(self) -> Float[Tensor, " dim"]:
        """Gemma's learned scale is 1 + weight; Llama's is weight. Always float32."""
        return 1.0 + self.weight.float() if self.offset else self.weight.float()

    def forward(self, x: Float[Tensor, "... dim"]) -> Float[Tensor, "... dim"]:
        x_float = x.float()
        normed = x_float * t.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.scale()).to(x.dtype)


if MAIN:
    tests.test_gemma_rms_norm(GemmaRMSNorm)

# %%

def build_rope_cache(
    positions: Int[Tensor, " seq"], head_dim: int, theta: float
) -> tuple[Float[Tensor, "seq head_dim"], Float[Tensor, "seq head_dim"]]:
    """Cosines and sines of the rotation angle of every coordinate at every position (split-half layout)."""
    inv_freq = 1.0 / theta ** (t.arange(0, head_dim, 2, dtype=t.float32, device=positions.device) / head_dim)
    angles = positions.float()[:, None] * inv_freq[None, :]  # seq, head_dim / 2
    angles = t.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


if MAIN:
    tests.test_build_rope_cache(build_rope_cache)

# %%

def rotate_half(x: Float[Tensor, "... head_dim"]) -> Float[Tensor, "... head_dim"]:
    """(x_a, x_b) -> (-x_b, x_a), where x_a and x_b are the two halves of the last dimension."""
    half = x.shape[-1] // 2
    return t.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(
    x: Float[Tensor, "batch heads seq head_dim"], cos: Float[Tensor, "seq head_dim"], sin: Float[Tensor, "seq head_dim"]
) -> Float[Tensor, "batch heads seq head_dim"]:
    """Rotate each position's vector by that position's angles."""
    return x * cos + rotate_half(x) * sin


if MAIN:
    tests.test_rotate_half(rotate_half)
    tests.test_apply_rope(apply_rope, build_rope_cache)

# %%

if MAIN:
    generator = t.Generator().manual_seed(0)
    query, key = t.randn(1, 1, 1, 8, generator=generator), t.randn(1, 1, 1, 8, generator=generator)
    cos, sin = build_rope_cache(t.arange(120), 8, 10_000.0)
    
    
    def rope_score(m: int, n: int) -> float:
        """Dot product of the query rotated to position m and the key rotated to position n."""
        return (apply_rope(query, cos[m : m + 1], sin[m : m + 1]) * apply_rope(key, cos[n : n + 1], sin[n : n + 1])).sum().item()
    
    
    print(f"query at 5, key at 2:     {rope_score(5, 2):+.4f}")
    print(f"query at 105, key at 102: {rope_score(105, 102):+.4f}")
    print(f"query at 5, key at 3:     {rope_score(5, 3):+.4f}   (distance 2 instead of 3)")
    print(f"no rotation at all:       {(query * key).sum().item():+.4f}")

# %%

def repeat_kv(x: Float[Tensor, "batch kv_heads seq head_dim"], n_rep: int) -> Float[Tensor, "batch heads seq head_dim"]:
    """Repeat each KV head n_rep times, next to itself: [k0, k1] -> [k0, k0, k1, k1]."""
    return x.repeat_interleave(n_rep, dim=1)


def tile_kv(x: Float[Tensor, "batch kv_heads seq head_dim"], n_rep: int) -> Float[Tensor, "batch heads seq head_dim"]:
    """The wrong order, kept for a control in Part 3: [k0, k1] -> [k0, k1, k0, k1]."""
    return x.repeat(1, n_rep, 1, 1)


if MAIN:
    tests.test_repeat_kv(repeat_kv)

# %%

def build_causal_attention_mask(
    query_length: int, key_length: int, sliding_window: int | None = None, device: t.device | None = None
) -> Tensor:
    """True where a query may attend to a key. The queries are the last `query_length` positions."""
    query_pos = t.arange(key_length - query_length, key_length, device=device)[:, None]
    key_pos = t.arange(key_length, device=device)[None, :]
    mask = key_pos <= query_pos
    if sliding_window is not None:
        mask = mask & (key_pos > query_pos - sliding_window)
    return mask


if MAIN:
    tests.test_build_causal_attention_mask(build_causal_attention_mask)

# %%

if MAIN:
    print("window of 3, 6 positions (X = allowed):")
    for row in build_causal_attention_mask(6, 6, sliding_window=3):
        print("  " + " ".join("X" if allowed else "." for allowed in row.tolist()))

# %%

ACTIVATIONS = {"gelu_tanh": lambda x: F.gelu(x, approximate="tanh"), "silu": F.silu}


class GemmaMLP(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)
        self.act = ACTIVATIONS[cfg.hidden_act]

    def forward(self, x: Float[Tensor, "batch seq hidden"]) -> Float[Tensor, "batch seq hidden"]:
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


if MAIN:
    tests.test_gemma_mlp(GemmaMLP, GemmaConfig)

# %%

class GemmaAttention(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)
        make_norm = lambda: GemmaRMSNorm(self.head_dim, cfg.rms_norm_eps, cfg.norm_offset) if cfg.qk_norm else nn.Identity()
        self.q_norm, self.k_norm = make_norm(), make_norm()
        self.rotate = apply_rope if cfg.use_rope else (lambda x, cos, sin: x)  # the "no RoPE" control in Part 3
        self.expand_kv = repeat_kv if cfg.interleave_kv else tile_kv  # the "wrong order" control in Part 3
        self.scale = cfg.query_pre_attn_scalar**-0.5

    def forward(
        self,
        x: Float[Tensor, "batch seq hidden"],
        cos: Float[Tensor, "seq head_dim"],
        sin: Float[Tensor, "seq head_dim"],
        mask: Tensor,
        past_kv: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Float[Tensor, "batch seq hidden"], tuple[Tensor, Tensor]]:
        batch, seq, _ = x.shape
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = self.rotate(q, cos, sin), self.rotate(k, cos, sin)
        if past_kv is not None:
            k, v = t.cat([past_kv[0], k], dim=2), t.cat([past_kv[1], v], dim=2)
        present = (k, v)
        n_rep = self.n_heads // self.n_kv_heads
        k, v = self.expand_kv(k, n_rep), self.expand_kv(v, n_rep)
        scores = (q @ k.transpose(-1, -2)) * self.scale
        scores = scores.masked_fill(~mask, float("-inf"))
        probs = scores.float().softmax(dim=-1).to(q.dtype)
        out = (probs @ v).transpose(1, 2).reshape(batch, seq, self.n_heads * self.head_dim)
        return self.o_proj(out), present


if MAIN:
    tests.test_gemma_attention(GemmaAttention, GemmaConfig, build_rope_cache, build_causal_attention_mask)

# %%

class GemmaDecoderLayer(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        make_norm = lambda: GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.norm_offset)
        self.attn, self.mlp = GemmaAttention(cfg), GemmaMLP(cfg)
        self.pre_attn_norm, self.pre_mlp_norm = make_norm(), make_norm()
        self.post_attn_norm = make_norm() if cfg.sandwich_norms else nn.Identity()
        self.post_mlp_norm = make_norm() if cfg.sandwich_norms else nn.Identity()

    def forward(
        self,
        x: Float[Tensor, "batch seq hidden"],
        cos: Float[Tensor, "seq head_dim"],
        sin: Float[Tensor, "seq head_dim"],
        mask: Tensor,
        past_kv: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Float[Tensor, "batch seq hidden"], tuple[Tensor, Tensor]]:
        attended, present = self.attn(self.pre_attn_norm(x), cos, sin, mask, past_kv)
        x = x + self.post_attn_norm(attended)
        x = x + self.post_mlp_norm(self.mlp(self.pre_mlp_norm(x)))
        return x, present


if MAIN:
    tests.test_gemma_decoder_layer(GemmaDecoderLayer, GemmaConfig, build_rope_cache, build_causal_attention_mask)

# %%

class ScaledEmbedding(nn.Embedding):
    def __init__(self, cfg: GemmaConfig):
        super().__init__(cfg.vocab_size, cfg.hidden_size)
        self.scale = cfg.hidden_size**0.5 if cfg.scale_embeddings else 1.0

    def forward(self, input_ids: Int[Tensor, "batch seq"]) -> Float[Tensor, "batch seq hidden"]:
        return super().forward(input_ids) * t.tensor(self.scale).to(self.weight.dtype)


if MAIN:
    tests.test_scaled_embedding(ScaledEmbedding, GemmaConfig)

# %%

class GemmaForCausalLM(nn.Module):
    def __init__(self, cfg: GemmaConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = ScaledEmbedding(cfg)
        self.blocks = nn.ModuleList(GemmaDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.final_norm = GemmaRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.norm_offset)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # tied

    def forward(
        self, input_ids: Int[Tensor, "batch seq"], past_key_values: list[tuple[Tensor, Tensor]] | None = None
    ) -> tuple[Float[Tensor, "batch seq vocab"], list[tuple[Tensor, Tensor]]]:
        cfg = self.cfg
        seq = input_ids.shape[1]
        past_len = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        positions = t.arange(past_len, past_len + seq, device=input_ids.device)
        tables = {
            LOCAL: build_rope_cache(positions, cfg.head_dim, cfg.rope_local_theta),
            GLOBAL: build_rope_cache(positions, cfg.head_dim, cfg.rope_theta),
        }
        masks = {
            LOCAL: build_causal_attention_mask(seq, past_len + seq, cfg.sliding_window, input_ids.device),
            GLOBAL: build_causal_attention_mask(seq, past_len + seq, None, input_ids.device),
        }
        x = self.embed(input_ids)
        new_cache = []
        for i, block in enumerate(self.blocks):
            kind = cfg.layer_types[i]
            cos, sin = (table.to(x.dtype) for table in tables[kind])
            x, present = block(x, cos, sin, masks[kind], None if past_key_values is None else past_key_values[i])
            new_cache.append(present)
        return self.lm_head(self.final_norm(x)), new_cache


if MAIN:
    tests.test_gemma_for_causal_lm(GemmaForCausalLM, GemmaConfig)

# %%

def stage_names(n_layers: int) -> list[str]:
    return ["embed", *[f"layer_{i}" for i in range(n_layers)], "final_norm", "logits"]


def capture_gemma_trace(model: GemmaForCausalLM, input_ids: Int[Tensor, "batch seq"]) -> dict[str, Tensor]:
    """The residual stream at every stage of one forward pass: embed, each layer, final_norm, logits."""
    trace: dict[str, Tensor] = {}
    handles = [model.embed.register_forward_hook(lambda module, inputs, output: trace.__setitem__("embed", output.detach()))]
    for i, block in enumerate(model.blocks):
        handles.append(block.register_forward_hook(lambda module, inputs, output, i=i: trace.__setitem__(f"layer_{i}", output[0].detach())))
    handles.append(model.final_norm.register_forward_hook(lambda module, inputs, output: trace.__setitem__("final_norm", output.detach())))
    handles.append(model.lm_head.register_forward_hook(lambda module, inputs, output: trace.__setitem__("logits", output.detach())))
    try:
        model(input_ids)
    finally:
        for handle in handles:
            handle.remove()
    return trace


if MAIN:
    tests.test_capture_gemma_trace(capture_gemma_trace, GemmaForCausalLM, GemmaConfig)

# %%

def compare_gemma_traces(trace: dict[str, Tensor], reference: dict[str, Tensor]) -> dict[str, float]:
    """For each stage in `trace`: the largest absolute difference from `reference`, divided by the reference's largest absolute value."""
    errors = {}
    for stage, value in trace.items():
        ref = reference[stage].float()
        errors[stage] = ((value.float() - ref).abs().max() / ref.abs().max()).item()
    return errors


if MAIN:
    tests.test_compare_gemma_traces(compare_gemma_traces)

# %%

tiny_config = GemmaConfig(
    vocab_size=31,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    layer_types=[LOCAL, GLOBAL],
    sliding_window=4,
    query_pre_attn_scalar=8.0,
)


def make_tiny_gemma(cfg: GemmaConfig = tiny_config, seed: int = 5101) -> GemmaForCausalLM:
    """A random model: every weight (norm scales included) drawn from a normal with standard deviation 0.4."""
    generator = t.Generator().manual_seed(seed)
    model = GemmaForCausalLM(cfg).eval()
    with t.no_grad():
        for param in model.parameters():
            param.copy_(0.4 * t.randn(param.shape, generator=generator))
    return model

# %%

if MAIN:
    tiny_model = make_tiny_gemma()
    tiny_ids = t.randint(0, tiny_config.vocab_size, (4, 12), generator=t.Generator().manual_seed(5101))
    with t.no_grad():
        tiny_trace = capture_gemma_trace(tiny_model, tiny_ids)
    print(f"{'stage':<11}{'shape':<16}{'rms':>8}")
    for stage, value in tiny_trace.items():
        print(f"{stage:<11}{str(tuple(value.shape)):<16}{value.pow(2).mean().sqrt().item():>8.2f}")
    with t.no_grad():
        print("\nlast-position top-1 token ids:", tiny_trace["logits"][:, -1].argmax(-1).tolist())

# %%

CONTROLS: dict[str, dict] = {
    "no embedding scale": {"scale_embeddings": False},
    "no RoPE": {"use_rope": False},
    "wrong GQA order": {"interleave_kv": False},
    "no QK-norm": {"qk_norm": False},
    "no sliding window": {"sliding_window": 10**9},  # a window longer than any text: every layer attends to everything
}

# %%

def first_divergent_stage(errors: dict[str, float], tol: float = 1e-3) -> str | None:
    """The first stage (in dict order) with an error above `tol`, or None."""
    return next((stage for stage, error in errors.items() if error > tol), None)


if MAIN:
    tests.test_first_divergent_stage(first_divergent_stage)

# %%

@t.inference_mode()
def run_architecture_controls(
    model: GemmaForCausalLM,
    input_ids: Int[Tensor, "batch seq"],
    reference_trace: dict[str, Tensor] | None = None,
    controls: dict[str, dict] = CONTROLS,
    tol: float = 1e-3,
) -> dict[str, dict]:
    """Break one convention at a time and report, for each, the per-stage error, the first stage it shows up and the logit error."""
    reference = reference_trace if reference_trace is not None else capture_gemma_trace(model, input_ids)
    param = next(model.parameters())
    results = {}
    for name, changes in controls.items():
        variant = GemmaForCausalLM(replace(model.cfg, **changes)).to(device=param.device, dtype=param.dtype).eval()
        variant.load_state_dict(model.state_dict(), strict=False)
        trace = capture_gemma_trace(variant, input_ids)
        errors = compare_gemma_traces(trace, reference)
        results[name] = {
            "errors": errors,
            "first_stage": first_divergent_stage(errors, tol),
            "final_logit_error": (trace["logits"].float() - reference["logits"].float()).abs().max().item(),
        }
        del variant
    return results


if MAIN:
    tests.test_run_architecture_controls(run_architecture_controls, GemmaForCausalLM, GemmaConfig, CONTROLS)

# %%

if MAIN:
    tiny_controls = run_architecture_controls(tiny_model, tiny_ids)
    print(f"{'control':<22}{'first stage':<13}{'final logit error':>18}")
    for name, result in tiny_controls.items():
        print(f"{name:<22}{str(result['first_stage']):<13}{result['final_logit_error']:>18.3f}")
    print(f"\nlogits of the intact model have standard deviation {tiny_trace['logits'].std().item():.2f}")
    print(f"\nrelative error at each stage:\n{'control':<22}" + "".join(f"{stage:>11}" for stage in tiny_trace))
    for name, result in tiny_controls.items():
        print(f"{name:<22}" + "".join(f"{error:>11.2g}" for error in result["errors"].values()))

# %%

if MAIN:
    utils.plot_divergence(
        {name: result["errors"] for name, result in tiny_controls.items()},
        title="Tiny model: how far each broken variant is from the intact model",
        ylabel="relative error vs the intact model",
    )

# %%

if MAIN:
    GEMMA_REVISION = "9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1"
    hf_tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-270m", revision=GEMMA_REVISION)
    hf_gemma = AutoModelForCausalLM.from_pretrained("google/gemma-3-270m", revision=GEMMA_REVISION, dtype=t.float32).eval()
    hf_state = hf_gemma.state_dict()
    print(f"{len(hf_state)} tensors in the state dict, {sum(p.numel() for p in hf_gemma.parameters()) / 1e6:.0f}M parameters")
    for key, value in hf_state.items():
        if ".layers." not in key or ".layers.0." in key:
            print(f"  {key:<56}{tuple(value.shape)}")

# %%

def hf_to_local_key(key: str, sandwich_norms: bool = True) -> str:
    """The name of a Hugging Face parameter in our model."""
    renames = {
        "model.embed_tokens": "embed",
        "model.layers.": "blocks.",
        "self_attn": "attn",
        "input_layernorm": "pre_attn_norm",
        "post_attention_layernorm": "post_attn_norm" if sandwich_norms else "pre_mlp_norm",
        "pre_feedforward_layernorm": "pre_mlp_norm",
        "post_feedforward_layernorm": "post_mlp_norm",
        "model.norm": "final_norm",
    }
    for old, new in renames.items():
        key = key.replace(old, new)
    return key


if MAIN:
    tests.test_hf_to_local_key(hf_to_local_key)

# %%

def load_gemma3_weights(model: GemmaForCausalLM, state_dict: dict[str, Tensor]) -> None:
    """Copy a Hugging Face Gemma 3 (or Llama) checkpoint into `model`, refusing to continue if any weight is left over or left out."""
    mapped = {
        hf_to_local_key(key, model.cfg.sandwich_norms): value for key, value in state_dict.items() if key != "lm_head.weight"
    }
    expected = {key for key in model.state_dict() if key != "lm_head.weight"}
    missing, unexpected = sorted(expected - mapped.keys()), sorted(mapped.keys() - expected)
    if missing or unexpected:
        raise KeyError(f"checkpoint does not fit the model. Missing: {missing[:5]}. Unexpected: {unexpected[:5]}")
    model.load_state_dict(mapped, strict=False)


if MAIN:
    tests.test_load_gemma3_weights(load_gemma3_weights, GemmaForCausalLM, GemmaConfig)

# %%

@t.inference_mode()
def gemma3_parity(model: GemmaForCausalLM, hf_model: nn.Module, input_ids: Int[Tensor, "batch seq"]) -> dict:
    """Stage-by-stage agreement between your model and Hugging Face's on the same tokens."""
    reference = utils.capture_hf_trace(hf_model, input_ids)
    trace = capture_gemma_trace(model, input_ids)
    mine, theirs = trace["logits"].float(), reference["logits"].float()
    return {
        "stage_errors": compare_gemma_traces(trace, reference),
        "max_logit_error": (mine - theirs).abs().max().item(),
        "top1_agreement": (mine.argmax(-1) == theirs.argmax(-1)).float().mean().item(),
    }


if MAIN:
    tests.test_gemma3_parity(gemma3_parity, GemmaForCausalLM, GemmaConfig)

# %%

if MAIN:
    gemma = GemmaForCausalLM(gemma3_270m_config).eval()
    load_gemma3_weights(gemma, hf_state)
    prompt_ids = hf_tokenizer("The capital of France is", return_tensors="pt").input_ids
    print("tokens:", [hf_tokenizer.decode(i) for i in prompt_ids[0]])
    report = gemma3_parity(gemma, hf_gemma, prompt_ids)
    with t.inference_mode():
        mine_logits = gemma(prompt_ids)[0][0, -1]
        theirs_logits = hf_gemma(prompt_ids).logits[0, -1]
    print(f"your model's next token:  {hf_tokenizer.decode(mine_logits.argmax())!r}")
    print(f"Hugging Face's next token: {hf_tokenizer.decode(theirs_logits.argmax())!r}")
    print(f"largest logit difference, over all positions: {report['max_logit_error']:.1e}   (largest logit: {mine_logits.abs().max().item():.1f})")
    print(f"top-1 agreement over positions: {report['top1_agreement']:.0%}")
    print(f"largest relative stage error: {max(report['stage_errors'].values()):.1e}")

# %%

if MAIN:
    passage_a = (section_dir / "passage_a.txt").read_text()
    passage_a_ids = hf_tokenizer(passage_a, return_tensors="pt").input_ids[:, :600]
    print(f"passage A: {passage_a_ids.shape[1]} tokens")
    
    with t.inference_mode():
        parity_a = gemma3_parity(gemma, hf_gemma, passage_a_ids)
        reference_a = utils.capture_hf_trace(hf_gemma, passage_a_ids)
        four = {name: CONTROLS[name] for name in ["no embedding scale", "no RoPE", "no QK-norm", "no sliding window"]}
        real_controls = run_architecture_controls(gemma, passage_a_ids, reference_trace=reference_a, controls=four)
    print(f"your model vs Hugging Face on the passage: relative error at most {max(parity_a['stage_errors'].values()):.1e} at any stage, "
          f"largest logit difference {parity_a['max_logit_error']:.1e}")
    print(f"\n{'control':<22}{'first stage':<13}{'final logit error':>18}")
    for name, result in real_controls.items():
        print(f"{name:<22}{str(result['first_stage']):<13}{result['final_logit_error']:>18.2f}")
    shown = ["embed", "layer_0", "layer_5", "layer_11", "layer_17", "final_norm", "logits"]
    print(f"\nrelative error at some stages:\n{'':<24}" + "".join(f"{stage:>11}" for stage in shown))
    for name, errors in ({"your model": parity_a["stage_errors"]} | {name: result["errors"] for name, result in real_controls.items()}).items():
        print(f"{name:<24}" + "".join(f"{errors[stage]:>11.2g}" for stage in shown))

# %%

if MAIN:
    utils.plot_divergence(
        {"your model (no changes)": parity_a["stage_errors"]} | {name: result["errors"] for name, result in real_controls.items()},
        title="Gemma 3 270M on a 600-token passage: your model and four broken variants, against Hugging Face",
        ylabel="relative error vs Hugging Face",
        baseline="your model (no changes)",
    )
    del reference_a

# %%

@t.inference_mode()
def generate(model: GemmaForCausalLM, input_ids: Int[Tensor, "1 seq"], n_new: int) -> list[int]:
    """Greedy decoding with a KV cache: run the prompt once, then feed back one token at a time."""
    logits, cache = model(input_ids)
    new_tokens = []
    for _ in range(n_new):
        next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
        new_tokens.append(next_token.item())
        logits, cache = model(next_token, cache)
    return new_tokens

# %%

if MAIN:
    my_prompt = "The three primary colours are"  # try your own
    n_new = 20
    ids = hf_tokenizer(my_prompt, return_tensors="pt").input_ids
    mine = generate(gemma, ids, n_new)
    with t.inference_mode():
        theirs = hf_gemma.generate(ids, max_new_tokens=n_new, do_sample=False)[0, ids.shape[1] :].tolist()
    print("yours:        ", repr(hf_tokenizer.decode(mine)))
    print("Hugging Face: ", repr(hf_tokenizer.decode(theirs)))
    mismatches = [i for i, (a, b) in enumerate(zip(mine, theirs)) if a != b]
    print(f"tokens in agreement: {n_new - len(mismatches)} of {n_new}" + (f" (first difference at token {mismatches[0]})" if mismatches else ""))

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Word
    
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",
        "Q3": "",
        "Q4": "",  # "larger", "about the same", "smaller but not zero" or "zero"
        "Q5": "",
    }
    my_reasons = {  # one sentence each: which result from this lesson are you relying on?
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
    }

# %%

if MAIN:
    quiz = Quiz({
        "Q1": Interval("a", points=3),
        "Q2": Interval("d", points=4),
        "Q3": Interval("c", points=4),
        "Q4": Word("zero", points=4, choices=("larger", "about the same", "smaller but not zero", "zero")),
        "Q5": Interval("b", points=5),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    def top1_changes(base_logits: Tensor, other_logits: Tensor, last: int = 100) -> int:
        """At how many of the last `last` positions do two models' top-1 tokens differ?"""
        return int((base_logits[0, -last:].argmax(-1) != other_logits[0, -last:].argmax(-1)).sum())
    
    
    # Q1: a new 20-token prompt, float32
    q1_prompt = "My grandmother taught me to bake bread on Sunday mornings in her small kitchen by the sea every week"
    q1_ids = hf_tokenizer(q1_prompt, return_tensors="pt").input_ids
    assert q1_ids.shape[1] == 20, q1_ids.shape
    q1_error = gemma3_parity(gemma, hf_gemma, q1_ids)["max_logit_error"]
    print(f"Q1: largest logit difference over {q1_ids.shape[1]} positions: {q1_error:.1e} (Part 4 prompt: {report['max_logit_error']:.1e})")
    
    # Q2: the same prompt in bfloat16, against Hugging Face's float32 logits
    gemma_bf16 = copy.deepcopy(gemma).to(t.bfloat16)
    with t.inference_mode():
        q2_logits = gemma_bf16(q1_ids)[0].float()
        q2_reference = hf_gemma(q1_ids).logits
    q2_error = (q2_logits - q2_reference).abs().max().item()
    q2_agree = (q2_logits.argmax(-1) == q2_reference.argmax(-1)).float().mean().item()
    print(f"Q2: bfloat16 vs float32 logits: largest difference {q2_error:.3f}; top-1 agreement {q2_agree:.0%}; largest logit {q2_reference.abs().max():.1f}")
    del gemma_bf16
    
    # Q3 and Q5: passage B
    passage_b_ids = hf_tokenizer((section_dir / "passage_b.txt").read_text(), return_tensors="pt").input_ids[:, :600]
    with t.inference_mode():
        base_b = gemma(passage_b_ids)[0]
        no_window = GemmaForCausalLM(replace(gemma3_270m_config, **CONTROLS["no sliding window"])).eval()
        no_window.load_state_dict(gemma.state_dict(), strict=False)
        q3_changes = top1_changes(base_b, no_window(passage_b_ids)[0])
        q3_changes_a = top1_changes(gemma(passage_a_ids)[0], no_window(passage_a_ids)[0])
        del no_window
        no_qk = GemmaForCausalLM(replace(gemma3_270m_config, qk_norm=False)).eval()
        no_qk.load_state_dict(gemma.state_dict(), strict=False)
        q5_survive = 100 - top1_changes(base_b, no_qk(passage_b_ids)[0])
        del no_qk
    print(f"Q3: without the window, top-1 changes at {q3_changes} of the last 100 positions of passage B (passage A: {q3_changes_a})")
    print(f"Q5: without QK-norm, top-1 survives at {q5_survive} of the last 100 positions of passage B")
    
    # Q4: one KV head
    one_kv_model = make_tiny_gemma(replace(tiny_config, num_key_value_heads=1))
    q4_error = run_architecture_controls(one_kv_model, tiny_ids)["wrong GQA order"]["final_logit_error"]
    two_kv_error = tiny_controls["wrong GQA order"]["final_logit_error"]
    print(f"Q4: wrong GQA order, final logit error: {q4_error:.3f} with 1 KV head, {two_kv_error:.3f} with 2")
    
    utils.plot_quiz_runs(
        q1={"Part 4 prompt": report["max_logit_error"], "Q1 prompt": q1_error},
        q2={"float32": q1_error, "bfloat16": q2_error},
        q3={"passage A": q3_changes_a, "passage B": q3_changes},
        q4={"2 KV heads": two_kv_error, "1 KV head": q4_error},
        q5={"top-1 kept": q5_survive, "top-1 changed": 100 - q5_survive},
    )
    
    # The written key must match what these runs produced.
    EDGES = {"Q1": [1e-4, 1e-3, 1e-2, 0.1], "Q2": [0.02, 0.08, 0.2, 0.8], "Q3": [2.5, 8.5, 25.5, 50.5], "Q5": [2.5, 20.5, 50.5, 80.5]}
    measured = {"Q1": q1_error, "Q2": q2_error, "Q3": q3_changes, "Q5": q5_survive}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert (q4_error == 0.0) == (quiz.questions["Q4"].key == "zero"), "Q4: the key says zero but the run disagrees"
    print("The key matches the runs:", {name: quiz.questions[name].key for name in quiz.questions})

# %%

def llama_like_config(hf_config) -> GemmaConfig:
    """The GemmaConfig that makes our model a Llama with the shape and constants of `hf_config`."""
    return GemmaConfig(
        vocab_size=hf_config.vocab_size,
        hidden_size=hf_config.hidden_size,
        intermediate_size=hf_config.intermediate_size,
        num_hidden_layers=hf_config.num_hidden_layers,
        num_attention_heads=hf_config.num_attention_heads,
        num_key_value_heads=hf_config.num_key_value_heads,
        head_dim=hf_config.head_dim,
        layer_types=[GLOBAL] * hf_config.num_hidden_layers,
        rope_theta=hf_config.rope_parameters["rope_theta"],
        query_pre_attn_scalar=hf_config.head_dim,
        rms_norm_eps=hf_config.rms_norm_eps,
        scale_embeddings=False,
        qk_norm=False,
        sandwich_norms=False,
        norm_offset=False,
        hidden_act="silu",
    )


if MAIN:
    tests.test_llama_like_config(llama_like_config, GemmaConfig, GemmaForCausalLM, load_gemma3_weights)

# %%

if MAIN:
    SMOLLM2_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
    smol_tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M", revision=SMOLLM2_REVISION)
    hf_smol = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", revision=SMOLLM2_REVISION, dtype=t.float32).eval()
    smol = GemmaForCausalLM(llama_like_config(hf_smol.config)).eval()
    load_gemma3_weights(smol, hf_smol.state_dict())
    smol_ids = smol_tokenizer("The capital of France is", return_tensors="pt").input_ids
    with t.inference_mode():
        smol_logits, theirs_smol = smol(smol_ids)[0], hf_smol(smol_ids).logits
    print(f"SmolLM2-135M as a Llama built from your code: largest logit difference {(smol_logits - theirs_smol).abs().max().item():.1e}")
    print(f"next token: {smol_tokenizer.decode(smol_logits[0, -1].argmax())!r} (Hugging Face: {smol_tokenizer.decode(theirs_smol[0, -1].argmax())!r})")
    print(f"Gemma 3's {sum(p.numel() for p in gemma.parameters()) / 1e6:.0f}M parameters, SmolLM2's {sum(p.numel() for p in smol.parameters()) / 1e6:.0f}M")
    del hf_smol, smol

# %%

def sink_matrix(model, token_lists: list[Tensor], hooks: list = ()) -> Float[Tensor, "layer head"]:
    """Mean attention paid to position 0 by positions 1.., per (layer, head), averaged over texts."""
    per_text = []
    for tokens in token_lists:
        with model.hooks(fwd_hooks=list(hooks)):
            _, cache = model.run_with_cache(tokens[None], names_filter=lambda name: name.endswith("hook_pattern"))
        per_text.append(t.stack([cache["pattern", layer][0, :, 1:, 0].mean(-1) for layer in range(model.cfg.n_layers)]))
    return t.stack(per_text).mean(0)


if MAIN:
    tests.test_sink_matrix(sink_matrix)

# %%

if MAIN:
    from transformer_lens import TransformerBridge
    
    GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    gpt2 = TransformerBridge.boot_transformers(
        "gpt2", revision=GPT2_REVISION, device="cpu"
    )
    gpt2.enable_compatibility_mode(fold_ln=False, center_writing_weights=False, center_unembed=False)
    gpt2.eval().requires_grad_(False)
    sink_texts = [
        "The history of the Roman Empire spans many centuries, and its influence on law, language and architecture is still visible today.",
        "In 1969 the first humans walked on the Moon, a feat that required thousands of engineers working for almost a decade.",
        "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
        "Photosynthesis converts light energy into chemical energy, storing it in the bonds of sugar molecules inside the chloroplasts.",
        "The committee will meet on Thursday to discuss the budget, the new library and the future of the old railway station.",
        "A good bread needs flour, water, salt and patience, and the patience is the ingredient that most beginners leave out.",
    ]
    sink_tokens = [gpt2.to_tokens(text)[0] for text in sink_texts]  # each starts with the beginning-of-text token
    
    
    def zero_mlp0_at_first(mlp_out, hook):
        mlp_out = mlp_out.clone()
        mlp_out[:, 0] = 0.0
        return mlp_out
    
    
    def mean_resid_at_first(resid, hook):
        resid = resid.clone()
        resid[:, 0] = resid[:, 1:].mean(dim=1)
        return resid
    
    
    def mean_key_at_first(k, hook):
        k = k.clone()
        k[:, 0] = k[:, 1:].mean(dim=1)
        return k
    
    
    original_b_q = [block.attn.b_Q.data.clone() for block in gpt2.blocks]
    runs = {"nothing removed": sink_matrix(gpt2, sink_tokens)}
    runs["MLP 0 output at position 0"] = sink_matrix(gpt2, sink_tokens, [("blocks.0.hook_mlp_out", zero_mlp0_at_first)])
    for block in gpt2.blocks:
        block.attn.b_Q.data.zero_()
    runs["query bias"] = sink_matrix(gpt2, sink_tokens)
    for block, b_q in zip(gpt2.blocks, original_b_q):
        block.attn.b_Q.data.copy_(b_q)
    runs["layer-0 output at position 0"] = sink_matrix(gpt2, sink_tokens, [("blocks.0.hook_resid_post", mean_resid_at_first)])
    runs["keys at position 0"] = sink_matrix(gpt2, sink_tokens, [(f"blocks.{layer}.attn.hook_k", mean_key_at_first) for layer in range(1, 12)])
    print(f"{'removed':<32}{'mean sink, layers 1-11':>24}{'heads above 0.5 (of 132)':>26}")
    for name, matrix in runs.items():
        print(f"{name:<32}{matrix[1:].mean().item():>24.3f}{int((matrix[1:] > 0.5).sum()):>26d}")
    utils.plot_sink_runs(runs)

# %%

def kv_cache_bytes(cfg: GemmaConfig, n_tokens: int, bytes_per_value: int = 2) -> int:
    """Bytes of KV cache for n_tokens, with local layers keeping only their window."""
    per_token_per_layer = 2 * cfg.num_key_value_heads * cfg.head_dim * bytes_per_value
    kept = [min(n_tokens, cfg.sliding_window) if kind == LOCAL else n_tokens for kind in cfg.layer_types]
    return sum(kept) * per_token_per_layer


if MAIN:
    tests.test_kv_cache_bytes(kv_cache_bytes, GemmaConfig)

# %%

if MAIN:
    all_global = replace(gemma3_270m_config, layer_types=[GLOBAL] * 18)
    for n in (1_000, 32_768):
        print(f"{n:>6} tokens: Gemma 3 270M {kv_cache_bytes(gemma3_270m_config, n) / 2**20:7.1f} MiB; with every layer global {kv_cache_bytes(all_global, n) / 2**20:7.1f} MiB; with 4 KV heads (no GQA) {kv_cache_bytes(
            replace(gemma3_270m_config, num_key_value_heads=4), n
        ) / 2**20:7.1f} MiB")

# %%
