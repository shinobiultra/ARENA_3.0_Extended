# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "Memory before loading", "icon": "1-circle-fill", "subtitle": "(20%)"},
    {"title": "Parity", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "Reproducibility", "icon": "3-circle-fill", "subtitle": "(10%)"},
    {"title": "Quantization and feature robustness", "icon": "4-circle-fill", "subtitle": "(35%)"},
    {"title": "An activation store", "icon": "5-circle-fill", "subtitle": "(10%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": "(5%)"},
    {"title": "Bonus", "icon": "star", "subtitle": "(5%)"},
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [1.6] Running Models Locally: Memory, Parity and Quantization
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# Introduction
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Will Gemma 3 1B fit on your GPU with an 8,192-token prompt? What if you ask it to read four prompts at once? Before loading a single weight, we'll make a budget from the model's config and see how close we get to the measured peak.

Suppose you can make room by storing weights in four bits. Will the model still predict the same next token? Could its predictions agree even if the features you wanted to study changed?

We'll compare GPT-2 Small in two libraries, then look inside the Gemma 3 1B chat model with the Gemma Scope sparse autoencoder (SAE) from [6.2]. It lets us compare which features activate at layer 13 when we change precision.

In this section you will:

- estimate a model's memory before loading it and compare with the measured peak
- check two implementations of GPT-2 against each other, layer by layer
- repeat a run with and without deterministic algorithms, then change the batch size
- compare Gemma's predictions, residual streams and SAE features across precisions, against a repeat and a change of prompt
- patch every attention head of GPT-2 in fp32 and bf16, and find out which effects are only rounding
- store activations with the model, revision, layer and prompt that produced them and check those details on load.

The full run uses an NVIDIA GPU. On CPU you can do the memory arithmetic, compare the GPT-2 implementations and build the activation store. See Setup for the examples to skip.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Prerequisites:** [1.1] Transformers from Scratch and [1.2] Intro to Mech Interp.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ Memory before loading

Memory is the first thing that decides whether a model runs on your machine. You'll count Gemma 3 1B's parameters and its KV cache from its config, put them into a budget, and compare the budget with what the GPU measures.

> ##### Learning Objectives
>
> - Count a model's parameters from its config, and its KV cache with sliding-window layers
> - Estimate the weights, KV cache and working memory of a run, for each precision
> - Measure peak GPU memory around a function, and find what your estimate missed

### 2️⃣ Parity

Two implementations of one model should give the same answers, but "the same" in floating point needs a definition. You'll compare TransformerLens GPT-2 with the Hugging Face one: logits, KL divergence and the residual stream of every layer.

> ##### Learning Objectives
>
> - Compare top predictions and compute KL divergence while limiting roundoff
> - Understand why raw logits and residual streams can differ while the model is the same
> - Check two models layer by layer, and compare their greedy generations

### 3️⃣ Reproducibility

You'll make a run repeatable with seeds and deterministic algorithms, and test when two GPU runs agree bit for bit.

> ##### Learning Objectives
>
> - Know which random number generators a run has to seed
> - Run a function twice with and without deterministic algorithms, and compare the outputs
> - Find a case where determinism flags don't make two runs agree

### 4️⃣ Quantization and feature robustness

You'll load Gemma 3 1B in fp32, bf16, int8 and 4 bits, measure how far each precision drifts from fp32 layer by layer, and test how many of the Gemma Scope features at layer 13 survive. Then you'll patch GPT-2's attention heads in bf16 and find out which of the small effects you can trust.

> ##### Learning Objectives
>
> - Load a model at a chosen precision with bitsandbytes
> - Measure relative error per layer, and the overlap of the strongest SAE features, against a reference
> - Check how closely a repeat agrees and how much the features change on different prompts
> - Predict the smallest effect bf16 can show, and measure which patching effects rounding hides or reverses

### 5️⃣ An activation store

You'll save real layer-13 activations to disk together with what produced them, and make loading them back check that provenance.

> ##### Learning Objectives
>
> - Store activations with the model, revision, layer, precision and hash of the prompts that produced them
> - Load activations back bit for bit, and refuse when the provenance doesn't match

### 🎯 Held-out Quiz

Five experiments we ran and didn't show you. Each changes one thing in a run you made, and you predict the result before you see it.

> ##### Learning Objectives
>
> - Predict memory, agreement and drift in settings you haven't run
> - Name the result of this lesson that your prediction rests on
> - Find where your picture of precision and determinism is off

### ☆ Bonus

A model-internals dashboard built with nnsight, the arithmetic for Gemma 3 27B, what this lesson doesn't show, and further reading.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

You need an NVIDIA GPU with about 6 GB free for Parts 1 to 4 (fp32 Gemma is the largest thing we load, at 4 GB), and a few GB of memory on the CPU side. The first run downloads Gemma 3 1B (about 2 GB, and **gated**: accept its
licence on the Hugging Face page and log in with `huggingface-cli login` first), GPT-2 Small (0.5 GB), the layer-13 Gemma Scope SAE (0.15 GB) and a slice of the pile-10k text.
With the downloads cached, the full notebook took about two and a half minutes on an RTX 5090 laptop GPU that was also running other jobs. Peak GPU memory was about 4.6 GB for four 8,192-token prompts in Part 1.

**On CPU**, skip the examples marked (GPU) and the quiz's key runs. The peak-memory test skips itself.
You can do the Part 5 exercise and run its test. Skip the final Gemma save-and-load example there too, as it uses activations from Part 4.
The GPT-2 patching at the end of Part 4 also runs without a graphics card, but its first cell took more than five minutes on the processor of our busy laptop. The 27B budget in the Bonus uses only the config.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

import os

# Lets torch.use_deterministic_algorithms(True) run matrix multiplies on a GPU (Part 3). It has to be set before the first CUDA call.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import random
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython.display import display
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

chapter = "chapter1_transformer_interp"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))
import part6_running_models_locally.tests as tests
import part6_running_models_locally.utils as utils

MAIN = __name__ == "__main__"
device = t.device("cuda" if t.cuda.is_available() else "cpu")
t.set_num_threads(min(8, t.get_num_threads()))
print(f"device: {device}" + (f" ({t.cuda.get_device_name(0)}, {t.cuda.get_device_properties(0).total_memory / utils.GB:.0f} GB)" if device.type == "cuda" else ""))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ Memory before loading
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A model in memory is made of three things. The **weights** are fixed: one number per parameter. The **KV cache** is what attention remembers about the tokens it has read, and it grows with the prompt. The **working memory** is the temporary tensors of one forward pass: the wide hidden layer of every MLP, the attention masks, and so on.
We can compute the first two from a model's config without downloading a single weight, and part of the third.

Gemma 3 1B has 26 layers with 1,152-dimensional residual streams, 4 query heads and one key-value head of 256 dimensions per layer, a hidden MLP layer of 6,912, and a vocabulary of 262,144 tokens (about five times GPT-2's), read from the same matrix on the way in and on the way out.
Its attention alternates: five layers look only at the last 512 tokens (a **sliding window**), then one looks at everything. We start by counting the parameters.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `count_parameters`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `count_parameters(cfg)`, for a Gemma 3 text model described by a config dictionary (`vocab_size`, `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`). Return the number of parameters in the embedding matrix, in one layer, and in total.

One layer has:

- attention: query, key, value and output projections, with `num_attention_heads` query heads but only `num_key_value_heads` key and value heads, each of `head_dim` dimensions. Gemma 3 also normalises queries and keys, with one learned weight of size `head_dim` for each;
- an MLP with three matrices between `hidden_size` and `intermediate_size` (gate, up and down);
- four RMSNorm weights of size `hidden_size` (before and after the attention, before and after the MLP).

The whole model adds the embedding matrix (the output head reuses it, so it is counted once) and one final RMSNorm weight.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def count_parameters(cfg: dict) -> dict[str, int]:
    """Parameters of a Gemma 3 text model: {"embedding", "per_layer", "total"}."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    d, inter = cfg["hidden_size"], cfg["intermediate_size"]
    heads, kv_heads, head_dim = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    attention = d * heads * head_dim + 2 * d * kv_heads * head_dim + heads * head_dim * d + 2 * head_dim
    mlp = 3 * d * inter
    norms = 4 * d
    per_layer = attention + mlp + norms
    embedding = cfg["vocab_size"] * d
    return {"embedding": embedding, "per_layer": per_layer, "total": embedding + cfg["num_hidden_layers"] * per_layer + d}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_count_parameters(count_parameters)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Write each weight matrix as its shape: a query projection maps `hidden_size` to `num_attention_heads * head_dim`, and a key projection to `num_key_value_heads * head_dim`. The test builds a real Gemma 3 model with no memory (on the `meta` device) and counts its parameters.

</details>

<details>
<summary>Expected output</summary>

The test should print `All tests in test_count_parameters passed!`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

counts = count_parameters(utils.GEMMA_3_1B)
print(f"Gemma 3 1B: {counts['total']:,} parameters, {counts['embedding']:,} of them ({counts['embedding'] / counts['total']:.0%}) in the embedding matrix")
print(f"Weights in bf16: {2 * counts['total'] / utils.GB:.3f} GB; in fp32: {4 * counts['total'] / utils.GB:.3f} GB")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Gemma 3 1B: 999,885,952 parameters, 301,989,888 of them (30%) in the embedding matrix
Weights in bf16: 2.000 GB; in fp32: 4.000 GB</pre>
</details>

A third of the "1 billion" parameters are the embedding matrix. That will matter when we quantize.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `kv_cache_bytes`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `kv_cache_bytes(cfg, n_tokens, batch, bytes_per_value)`: how many bytes the KV cache holds after the model has read `n_tokens` tokens of each of `batch` prompts.

Every layer stores a key and a value (two numbers, per KV head, of `head_dim` values each) for every token it remembers. A layer of type `"full_attention"` remembers all `n_tokens` of them; a layer of type `"sliding_attention"` only the last `sliding_window` (or all of them, if the prompt is shorter). `cfg["layer_types"]` lists the layers' types.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def kv_cache_bytes(cfg: dict, n_tokens: int, batch: int, bytes_per_value: float) -> float:
    """Bytes in the KV cache of `batch` prompts of `n_tokens` tokens, remembering only a sliding window in sliding layers."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    per_token = 2 * cfg["num_key_value_heads"] * cfg["head_dim"] * bytes_per_value  # a key and a value
    remembered = sum(
        n_tokens if kind == "full_attention" else min(n_tokens, cfg["sliding_window"]) for kind in cfg["layer_types"]
    )
    return batch * remembered * per_token
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_kv_cache_bytes(kv_cache_bytes)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Add up, over the layers, the number of tokens each one remembers, then multiply by the bytes one token needs in one layer (a key and a value for every KV head). Check a short prompt: with 100 tokens and a window of 512, a sliding layer remembers all 100.

</details>

<details>
<summary>Expected output</summary>

The test should print `All tests in test_kv_cache_bytes passed!`.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

all_full = {**utils.GEMMA_3_1B, "layer_types": ["full_attention"] * 26}
for n in (2048, 8192):
    windowed, naive = kv_cache_bytes(utils.GEMMA_3_1B, n, 1, 2) / utils.GB, kv_cache_bytes(all_full, n, 1, 2) / utils.GB
    print(f"{n:>5} tokens, one prompt, bf16: KV cache {windowed:.3f} GB (if every layer looked at everything: {naive:.3f} GB)")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"> 2048 tokens, one prompt, bf16: KV cache 0.020 GB (if every layer looked at everything: 0.055 GB)
 8192 tokens, one prompt, bf16: KV cache 0.045 GB (if every layer looked at everything: 0.218 GB)</pre>
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `estimate_inference_memory`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

Put the pieces into a budget. Implement `estimate_inference_memory(cfg, n_tokens, batch, weight_bits, compute_bytes, mask_bytes=0)`, which returns the GB (10⁹ bytes) of `weights`, `kv_cache`, `activations` and their `total`, for one forward pass over `batch` prompts of `n_tokens` tokens.

- **Weights.** `weight_bits` is 32, 16, 8 or 4. A quantized model (8 or 4 bits) quantizes the weights of its layers, but **not the embedding matrix**, which stays in the compute dtype (`compute_bytes`: 2 for bf16, 4 for fp32). A 4-bit weight also carries its share of a scale: one extra 32-bit number for every block of 64 weights.
- **KV cache.** It is stored in the compute dtype, whatever the weights' precision, because the keys and values are computed in it.
- **Working memory.** Every layer's MLP holds three tensors of shape `(batch, n_tokens, intermediate_size)` at once (gate, up and their product), in the compute dtype. Take that as `activations`, and add `mask_bytes` bytes for
every pair of tokens `(query, key)` of every prompt (`batch * n_tokens**2`): the attention masks. The default `mask_bytes=0` leaves them out. We'll find out below whether that's wise.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def estimate_inference_memory(
    cfg: dict, n_tokens: int, batch: int, weight_bits: int, compute_bytes: float, mask_bytes: float = 0
) -> dict[str, float]:
    """GB of weights, KV cache and working memory for a forward pass over `batch` prompts of `n_tokens` tokens."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    counts = count_parameters(cfg)
    layers = counts["total"] - counts["embedding"]
    weights = counts["embedding"] * compute_bytes + layers * weight_bits / 8
    if weight_bits == 4:
        weights += layers * 4 / 64  # one float32 scale per block of 64 weights
    kv_cache = kv_cache_bytes(cfg, n_tokens, batch, compute_bytes)
    activations = 3 * batch * n_tokens * cfg["intermediate_size"] * compute_bytes + mask_bytes * batch * n_tokens**2
    parts = {"weights": weights / utils.GB, "kv_cache": kv_cache / utils.GB, "activations": activations / utils.GB}
    return {**parts, "total": sum(parts.values())}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_estimate_inference_memory(estimate_inference_memory)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

A common mistake is to charge the KV cache at the weights' precision: a 4-bit model still computes its keys and values in bf16, so its cache is as big as a bf16 model's. Count the embedding separately from the layers. `count_parameters` gives you both.

</details>

<details>
<summary>Expected output</summary>

The test should print `All tests in test_estimate_inference_memory passed!`. It includes a control that should fail to fit: a 30-billion-parameter model in bf16 against a 24 GB GPU.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `measure_peak_memory`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

An estimate is only as good as its check. Implement `measure_peak_memory(fn)`, which calls `fn()` and returns its result together with the **peak** GPU memory (in GB) that the call needed **above what was already allocated before
it**. PyTorch keeps these counters: `t.cuda.reset_peak_memory_stats()`, `t.cuda.max_memory_allocated()` and `t.cuda.memory_allocated()`. Synchronise the GPU before you read a counter, because kernels run asynchronously.
Loading a model inside `fn` then counts its weights too, which is what we want.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def measure_peak_memory(fn):
    """Call `fn()`; return (its result, peak GPU memory in GB above the memory allocated before the call)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    t.cuda.synchronize()
    t.cuda.reset_peak_memory_stats()
    before = t.cuda.memory_allocated()
    result = fn()
    t.cuda.synchronize()
    return result, (t.cuda.max_memory_allocated() - before) / utils.GB
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_measure_peak_memory(measure_peak_memory)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`max_memory_allocated` is the peak since the last reset, counted from zero, so subtract what was already allocated when you reset it. The test allocates 400 MB before the call, which a version that forgets this will report.

</details>

<details>
<summary>Expected output</summary>

The test should print `All tests in test_measure_peak_memory passed!` on a GPU, and says it was skipped on a CPU.

</details>

We'll read 2,048 tokens and then 8,192, one prompt at a time. With `logits_to_keep=1` we compute 262,144 logits only at the last position.

**Make a prediction first:** which part of the budget grows fastest as the prompt gets four times longer, the weights, the KV cache or the working memory? Estimate its growth factor with `mask_bytes=4`.

## Estimate against measurement (GPU)

For each setting we load Gemma, run one forward pass on random token ids (the values don't change the memory), and measure the peak around the whole thing. `weights + KV + working` is your estimate; the last column adds the attention masks, 4 bytes per pair of tokens, which we get to below.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def load_and_prefill(dtype: t.dtype, n_tokens: int, batch: int) -> float:
    """Load Gemma in `dtype`, read `batch` prompts of `n_tokens` random tokens, and return the KV cache it holds, in GB."""
    model = AutoModelForCausalLM.from_pretrained(utils.MODEL_ID, revision=utils.MODEL_REVISION, dtype=dtype, device_map={"": device}).eval()
    ids = t.randint(1000, 200_000, (batch, n_tokens), device=device)
    with t.no_grad():
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    return utils.kv_cache_nbytes(out.past_key_values) / utils.GB


rows = []
for dtype, n_tokens, batch in [(t.bfloat16, 2048, 1), (t.bfloat16, 8192, 1), (t.bfloat16, 8192, 4), (t.float32, 2048, 1)]:
    bits, compute_bytes = (32, 4) if dtype == t.float32 else (16, 2)
    kv_measured, peak = measure_peak_memory(lambda: load_and_prefill(dtype, n_tokens, batch))
    utils.free_gpu()
    first = estimate_inference_memory(utils.GEMMA_3_1B, n_tokens, batch, bits, compute_bytes)
    masks = estimate_inference_memory(utils.GEMMA_3_1B, n_tokens, batch, bits, compute_bytes, mask_bytes=4)
    rows.append({
        "setting": f"{utils.PRECISION_NAMES[bits]}, {n_tokens:,} tokens, batch {batch}",
        "KV est": first["kv_cache"], "KV measured": kv_measured,
        "estimate": first["total"], "estimate + masks": masks["total"], "measured peak": peak,
    })
memory = pd.DataFrame(rows).set_index("setting")
memory["first estimate off by"] = (memory["estimate"] / memory["measured peak"] - 1).map("{:+.1%}".format)
memory["with masks off by"] = (memory["estimate + masks"] / memory["measured peak"] - 1).map("{:+.1%}".format)
display(memory.round(3))
utils.plot_memory_table([
    {"label": f"{name.split(',', 1)[0]}\n{name.split(',', 1)[1]}", "estimate_gb": r["estimate + masks"], "measured_gb": r["measured peak"]}
    for name, r in memory.iterrows()
])

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/memory_estimate_vs_measured.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                             KV est  KV measured  estimate  estimate + masks  \
setting                                                                        
bf16, 2,048 tokens, batch 1   0.020        0.020     2.105             2.121   
bf16, 8,192 tokens, batch 1   0.045        0.045     2.385             2.653   
bf16, 8,192 tokens, batch 4   0.180        0.180     3.539             4.613   
fp32, 2,048 tokens, batch 1   0.040        0.040     4.209             4.226   

                             measured peak first estimate off by  \
setting                                                            
bf16, 2,048 tokens, batch 1          2.172                 -3.1%   
bf16, 8,192 tokens, batch 1          2.717                -12.2%   
bf16, 8,192 tokens, batch 4          4.617                -23.4%   
fp32, 2,048 tokens, batch 1          4.342                 -3.1%   

                            with masks off by  
setting                                        
bf16, 2,048 tokens, batch 1             -2.3%  
bf16, 8,192 tokens, batch 1             -2.4%  
bf16, 8,192 tokens, batch 4             -0.1%  
fp32, 2,048 tokens, batch 1             -2.7%  </pre>
</details>

How much of the gap can you explain by adding one term proportional to the number of token pairs?

<details>
<summary>Answer</summary>

For one bf16 prompt, the weights stay fixed and the KV cache grows from 0.020 to 0.045 GB. The working memory estimate with the extra term grows about sixfold. The three MLP buffers grow fourfold, while the number of token pairs grows sixteenfold.

The first estimate falls short by 3% at 2,048 tokens, 12% at 8,192 and 23% for four prompts of 8,192. Adding four bytes per token pair per prompt brings all four estimates within 3% of the measured peaks.

Two masks using two bytes each, one for full attention and one for sliding attention, would fit that pattern. We measured total memory. To identify the tensors responsible we'd need to inspect the allocations.

</details>
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

- Gemma 3 1B has 999,885,952 parameters, 301,989,888 (30%) of them in the embedding. Its weights take 2.0 GB in bf16 and 4.0 GB in fp32.
- Its KV cache stays small because five layers in six only remember the last 512 tokens: 0.045 GB at 8,192 tokens, against 0.218 GB if every layer looked at everything.
- With four 8,192-token prompts the first estimate falls short by 23%. Adding four bytes per token pair per prompt cuts the shortfall to about 0.1% here. Attention masks are one possible explanation.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ Parity
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Everything you read off a model on your machine assumes your copy is the model you think it is. Libraries reimplement the same architecture, with different tensor layouts, different fused kernels and sometimes different weights (TransformerLens rewrites GPT-2's weights to make it easier to read).
**Parity** is the check that two copies agree. It sounds like one number, but it is at least three questions: do they predict the same next token, do their probabilities differ, and do their insides line up?

We check GPT-2 Small in [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) against the Hugging Face model it was loaded from. This part runs on a CPU in float32, so any difference is the implementations' and not the hardware's.

**Agreement of the top predictions.** The simplest check: on how many positions do the two models rank the same token first, or put the same tokens in their top 5?
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `topk_agreement`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `topk_agreement(logits_a, logits_b, k)`, for logits of shape `(..., vocab)`. At each position, take the `k` highest-scoring tokens of each model, and measure the share of `a`'s top `k` that are also among `b`'s top `k`. Return the mean over positions. With `k=1` this is the share of positions where both models' favourite token is the same.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def topk_agreement(logits_a: t.Tensor, logits_b: t.Tensor, k: int = 1) -> float:
    """Mean over positions of |top-k(a) ∩ top-k(b)| / k."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    top_a = logits_a.topk(k, dim=-1).indices
    top_b = logits_b.topk(k, dim=-1).indices
    shared = (top_a[..., :, None] == top_b[..., None, :]).any(-1).sum(-1)
    return (shared.float() / k).mean().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_topk_agreement(topk_agreement)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Compare every index in `a`'s top-k with every index in `b`'s top-k: `top_a[..., :, None] == top_b[..., None, :]` has shape `(..., k, k)`, and `any(-1)` says which of `a`'s indices were found. Order within the top-k doesn't matter.

</details>

<details>
<summary>Expected output</summary>

The test should print `All tests in test_topk_agreement passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Do the probabilities differ?** Two models can agree on the top token and still disagree about everything else. A **KL divergence** measures how far apart two probability distributions are: $D_{KL}(p\|q) = \sum_i p_i \log (p_i / q_i)$, the extra surprise of someone who expected $q$ when the truth is $p$. It is zero when they are the same and never negative.
Go deeper: [0.7 Foundations Toolkit, Part 1](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb) builds KL from scratch and shows why its direction matters.

When $p$ and $q$ nearly agree, positive and negative terms can almost cancel. Roundoff can then exceed their sum. Computing from log-probabilities in float64 helps, though even float64 can give a tiny negative result near zero.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `mean_kl_divergence`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `mean_kl_divergence(logits_p, logits_q)`: the mean over positions of $D_{KL}(p\|q)$, where $p$ and $q$ are the softmax of the logits `(..., vocab)`. Take `log_softmax` in float64 (never softmax then log), and sum `p * (log_p - log_q)` over the vocabulary. `p` is the reference. The direction matters.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def mean_kl_divergence(logits_p: t.Tensor, logits_q: t.Tensor) -> float:
    """Mean over positions of KL(softmax(p) || softmax(q)), computed in float64 from log-probabilities."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    log_p = logits_p.double().log_softmax(-1)
    log_q = logits_q.double().log_softmax(-1)
    return (log_p.exp() * (log_p - log_q)).sum(-1).mean().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_mean_kl_divergence(mean_kl_divergence)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Which distribution supplies the weights in the average? Check the order of the arguments. The test includes identical logits and a set of nearby pairs where float32 rounding can overwhelm the true divergence.

</details>

<details>
<summary>Expected output</summary>

The test should print `All tests in test_mean_kl_divergence passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
`compare_logits` puts your two functions next to two simpler measures: the largest absolute difference between the raw logits, and the same after `log_softmax`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def compare_logits(logits_a: t.Tensor, logits_b: t.Tensor) -> dict[str, float]:
    """Four views of how far apart two models' logits are."""
    return {
        "max_abs_logit": (logits_a.double() - logits_b.double()).abs().max().item(),
        "max_abs_logprob": (logits_a.double().log_softmax(-1) - logits_b.double().log_softmax(-1)).abs().max().item(),
        "top1": topk_agreement(logits_a, logits_b, 1),
        "kl": mean_kl_divergence(logits_a, logits_b),
    }

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### The residual stream, layer by layer

Matching logits says nothing about the insides, and interpretability reads the insides. If a model's logits match at the end, did every layer match along the way? To find out, we need to compare **the residual stream entering each
block**. One subtlety: in compatibility mode, TransformerLens **folds** each LayerNorm's weights into the matrices that follow it and **centres** every weight that writes into the residual stream, so that each write has mean zero over the
768 dimensions.
That changes the residual stream by a constant (the same number added to all its dimensions) at every position, which the next LayerNorm removes, so the model's output is unchanged.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `layerwise_parity`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `layerwise_parity(states_a, states_b, center)`. Both are lists with one tensor per layer, of shape `(batch, position, d_model)`. Return, for each layer, the **relative error** $\|a - b\| / \|a\|$ (the norm over
everything in the layer), computed in float64. If `center` is true, first subtract each vector's own mean over `d_model`, in both models, so that a constant shift of the whole vector doesn't count as a difference.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def layerwise_parity(states_a: list[t.Tensor], states_b: list[t.Tensor], center: bool) -> list[float]:
    """Relative error ||a - b|| / ||a|| of each pair of layers, optionally after removing each vector's mean over d_model."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    errors = []
    for a, b in zip(states_a, states_b):
        a, b = a.double(), b.double()
        if center:
            a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
        errors.append(((a - b).norm() / a.norm()).item())
    return errors
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_layerwise_parity(layerwise_parity)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`x - x.mean(-1, keepdim=True)` removes each vector's mean over the last axis. The test shifts one model's residual stream by a different constant at every position, which `center=True` must ignore and `center=False` must report.

</details>

<details>
<summary>Expected output</summary>

The test should print `All tests in test_layerwise_parity passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## GPT-2 in TransformerLens against Hugging Face

We load GPT-2 Small at a pinned revision in Hugging Face and compare it with two ways of running the same checkpoint in TransformerLens 4. In compatibility mode the default settings fold LayerNorm and centre the weights. We turn off those three switches in the second run. Both runs fold value biases into the attention output bias.

**Make a prediction first:** on this 22-token prompt, will the centred TransformerLens model match Hugging Face's raw logits to within 1e-3, its top-1 predictions, both or neither?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from transformer_lens import TransformerBridge

gpt2_tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=utils.GPT2_REVISION)
hf_gpt2 = AutoModelForCausalLM.from_pretrained("gpt2", revision=utils.GPT2_REVISION).eval()
tl_default = TransformerBridge.boot_transformers("gpt2", revision=utils.GPT2_REVISION, device="cpu")
tl_default.enable_compatibility_mode()
tl_raw = TransformerBridge.boot_transformers(
    "gpt2", revision=utils.GPT2_REVISION, device="cpu"
)
tl_raw.enable_compatibility_mode(fold_ln=False, center_writing_weights=False, center_unembed=False)
prompt = "The Eiffel Tower is in Paris, and the Louvre museum is also in the city of Paris."
gpt2_tokens = gpt2_tokenizer(prompt, return_tensors="pt")["input_ids"]
with t.no_grad():
    hf_out = hf_gpt2(gpt2_tokens, output_hidden_states=True)
    tl_logits_default, cache_default = tl_default.run_with_cache(gpt2_tokens)
    tl_logits_raw, cache_raw = tl_raw.run_with_cache(gpt2_tokens)
print(f"{gpt2_tokens.shape[1]} tokens")
print(pd.DataFrame({
    "centred TransformerLens": compare_logits(hf_out.logits, tl_logits_default),
    "no centring": compare_logits(hf_out.logits, tl_logits_raw),
}).map("{:.3g}".format))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">22 tokens
                centred TransformerLens no centring
max_abs_logit                       134      0.000137
max_abs_logprob                 9.3e-05       6.1e-05
top1                                  1             1
kl                             6.64e-11      1.61e-11</pre>
</details>

Which operation could change every logit at a position without changing any of its probabilities?

<details>
<summary>Answer</summary>

The raw logits of the centred TransformerLens model differ from Hugging Face's by up to 134, so they don't match to 1e-3. Yet the two models agree on every top-1 prediction, and after `log_softmax` the largest difference is 9.3e-5 (the KL is 6.6e-11).
The first run centres the unembedding, subtracting the same number from every logit at a position. Softmax cancels that shift. With those three switches off, the raw logits are within 1.4e-4 of Hugging Face's.

The KL divergences of 6.6e-11 and 1.6e-11 are consistent with very close agreement on this prompt. Raw logit differences alone would give a misleading picture.

</details>

Now the residual stream. We take the Hugging Face hidden state entering each of the 12 blocks, and TransformerLens's `resid_pre` of the same block. Besides the two TransformerLens models, we add a control that should fail: the Hugging Face model's layer `i` against TransformerLens's layer `i + 1`, which is the wrong layer.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

hf_states = [hf_out.hidden_states[i] for i in range(12)]
states_default = [cache_default[f"blocks.{i}.hook_resid_pre"] for i in range(12)]
states_raw = [cache_raw[f"blocks.{i}.hook_resid_pre"] for i in range(12)]
curves = {
    "folded, as they are": layerwise_parity(hf_states, states_default, center=False),
    "folded, centred": layerwise_parity(hf_states, states_default, center=True),
    "no centring": layerwise_parity(hf_states, states_raw, center=False),
    "control: next layer": layerwise_parity(hf_states[:-1], states_raw[1:], center=False),
}
print(pd.DataFrame({name: pd.Series(values) for name, values in curves.items()}).iloc[[0, 3, 6, 9, 10]].map("{:.2e}".format))
utils.plot_layer_parity(curves)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/layer_parity.png" width="640">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">   folded, as they are folded, centred no centring   control: next layer
0              1.41e-02         4.38e-08      0.00e+00            1.13e+01
3              4.28e-02         3.02e-07      2.00e-07            7.70e-02
6              4.28e-02         1.20e-07      2.56e-07            3.98e-02
9              4.25e-02         1.56e-07      2.55e-07            7.24e-02
10             4.24e-02         1.88e-07      2.60e-07            1.60e-01</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

Before we subtract the mean from each residual vector, the folded model is 1.4% off at block 0 and about 4.2% off from block 3 on, because of the constants its weight-centring adds to the residual stream. Centre both models' vectors and the difference falls to 4e-8 to 3e-7. The model without processing is within 3e-7 of Hugging Face's everywhere, which is float32 rounding: blocks 0 to 11 agree.
The control that should fail, the wrong layer, doesn't look as bad as we'd like. Block 0 against block 1's input is off by 11 (the first block writes a lot), but from block 3 on the wrong layer is only 4% to 16% off, about as close as the folded model's constants make the right layer look.
The residual stream changes slowly from layer to layer, so a wrong-layer control is a weak one when the right answer is a few percent. A check that can see a 1e-7 difference is what makes the control's 4% to 16% mean something.

</details>

Last, greedy generation: 20 new tokens from the same prompt, from each model. `generations_equal` tells you whether two lists of tokens are identical, and if not, where they first differ.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def generations_equal(tokens_a: list[int], tokens_b: list[int]) -> tuple[bool, int | None]:
    """(identical, index of the first difference or None)."""
    for i, (x, y) in enumerate(zip(tokens_a, tokens_b)):
        if x != y:
            return False, i
    if len(tokens_a) != len(tokens_b):
        return False, min(len(tokens_a), len(tokens_b))
    return True, None

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

with t.no_grad():
    hf_new = hf_gpt2.generate(gpt2_tokens, max_new_tokens=20, do_sample=False, pad_token_id=gpt2_tokenizer.eos_token_id)[0, gpt2_tokens.shape[1]:].tolist()
    tl_new = tl_default.generate(gpt2_tokens, max_new_tokens=20, do_sample=False, verbose=False)[0, gpt2_tokens.shape[1]:].tolist()
same, first_difference = generations_equal(hf_new, tl_new)
print(f"greedy generations equal: {same} (first difference: {first_difference})")
print(repr(gpt2_tokenizer.decode(hf_new)))
del hf_gpt2, tl_default, tl_raw, cache_default, cache_raw

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">greedy generations equal: True (first difference: None)
'\n\nThe Eiffel Tower is a landmark in the city of Paris, and the Louvre'</pre>
</details>

## Summary of 2️⃣

- Compare log-probabilities, top-1 agreement and KL. We saw raw logits differ by up to 134 while every top prediction agreed. Computing KL in float64 reduces roundoff.
- TransformerLens's default weight processing changes the residual stream by a constant per position. Centred, every block of GPT-2 agrees with Hugging Face to about 3e-7, and the model without processing agrees without centring.
- A wrong-layer control looks only 4% to 16% off from block 3 on, because the residual stream changes slowly: parity checks need a precision that can see 1e-7.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ Reproducibility
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Reproducibility is parity with yourself: if you run the same thing twice, do you get the same numbers? There are two sources of difference. **Randomness** you chose (dropout, sampling, shuffles, initial weights) is controlled by
seeds. And the hardware can do the same arithmetic in a different order, which in floating point gives a different answer, because $(a + b) + c \neq a + (b + c)$ when each sum is rounded.
GPUs sum in parallel, and for some operations the order depends on which thread finishes first.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Python's `random`, NumPy and PyTorch each keep their own random number generator, so `seed_everything` seeds all three (PyTorch's on every GPU too).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def seed_everything(seed: int) -> None:
    """Seed Python's `random`, NumPy and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    t.manual_seed(seed)
    if t.cuda.is_available():
        t.cuda.manual_seed_all(seed)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `run_twice`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

PyTorch can be told to refuse (or replace) any operation whose result depends on the order of parallel work: `t.use_deterministic_algorithms(True)`. Implement `run_twice(fn, deterministic)`, which sets that mode to
`deterministic`, calls `fn()` twice (each returns a tensor), restores the mode that was set before, and returns the largest absolute difference between the two results (a float; 0.0 means bit-for-bit identical).
`fn` does its own seeding if it needs any.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def run_twice(fn, deterministic: bool) -> float:
    """Largest absolute difference between two calls of `fn()` under the given deterministic-algorithms mode."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    before = t.are_deterministic_algorithms_enabled()
    t.use_deterministic_algorithms(deterministic)
    try:
        first, second = fn(), fn()
    finally:
        t.use_deterministic_algorithms(before)
    return (first.double() - second.double()).abs().max().item()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_run_twice(run_twice)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Use `try` / `finally` so the mode comes back even if `fn` raises. Compare in float64, so that the difference of two bf16 numbers isn't rounded away. `t.are_deterministic_algorithms_enabled()` tells you the current mode.

</details>

<details>
<summary>Expected output</summary>

The test should print `All tests in test_run_twice passed!`.

</details>

## When do two GPU runs differ? (GPU)

**Make a prediction first:** Gemma 3 1B in bf16 reads the same batch of 8 prompts of 512 tokens twice, on the GPU, with `use_deterministic_algorithms` **off**. Will the two sets of next-token logits be bit-for-bit identical?

We run three experiments. First, the model's forward pass twice. Second, `index_add_`, an operation that sums many values into a few slots (as you do when you add up a statistic per feature, or per token): its GPU version adds in whatever order the threads arrive. Third, one prompt alone against the same prompt inside a batch of 8.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

seed_everything(0)
model = AutoModelForCausalLM.from_pretrained(utils.MODEL_ID, revision=utils.MODEL_REVISION, dtype=t.bfloat16, device_map={"": device}).eval()
batch_ids = t.randint(1000, 200_000, (8, 512), device=device)


def next_logits(ids: t.Tensor) -> t.Tensor:
    with t.no_grad():
        return model(input_ids=ids, logits_to_keep=1).logits[:, -1].float()


def scatter_sum() -> t.Tensor:
    """A million random values added into 100 slots."""
    generator = t.Generator(device=device).manual_seed(0)
    slots = t.randint(0, 100, (1_000_000,), device=device, generator=generator)
    values = t.randn(1_000_000, device=device, generator=generator)
    return t.zeros(100, device=device).index_add_(0, slots, values)


print(f"forward pass, twice:           off {run_twice(lambda: next_logits(batch_ids), False):.3g}   on {run_twice(lambda: next_logits(batch_ids), True):.3g}")
print(f"index_add_ of 1M values, twice: off {run_twice(scatter_sum, False):.3g}   on {run_twice(scatter_sum, True):.3g}")
alone, in_batch = next_logits(batch_ids[:1])[0], next_logits(batch_ids)[0]
t.use_deterministic_algorithms(True)
alone_det, in_batch_det = next_logits(batch_ids[:1])[0], next_logits(batch_ids)[0]
t.use_deterministic_algorithms(False)
print(
    f"prompt 0 alone against inside a batch of 8: largest logit difference {(alone - in_batch).abs().max():.3g} "
    f"(deterministic algorithms on: {(alone_det - in_batch_det).abs().max():.3g}); "
    f"same top-1 token: {bool(alone.argmax() == in_batch.argmax())}"
)
del model
utils.free_gpu()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">forward pass, twice:           off 0   on 0
index_add_ of 1M values, twice: off 0.000549   on 0
prompt 0 alone against inside a batch of 8: largest logit difference 1.3 (deterministic algorithms on: 1.3); same top-1 token: True</pre>
</details>

Which comparison changed the shape of the computation?

<details>
<summary>Answer</summary>

The repeated forward pass gave identical logits on this batch with the flag both off and on. For `index_add_` the largest difference was about 0.00055 with the flag off and zero with it on. The order of additions can vary when threads write to the same slot.

Moving prompt 0 from a batch of eight to a batch of one changed the last-position logits by up to 1.3, even with deterministic algorithms enabled. The top token stayed the same. Different batch shapes can select different kernels and rounding orders. A repeatable computation at each shape needn't give identical results across shapes.

</details>

## Summary of 3️⃣

- Repeating the same bf16 forward pass gave identical logits here with either setting.
- The GPU scatter sum changed by about 0.00055 between runs with the flag off. With deterministic algorithms on it repeated exactly.
- Changing the batch size still moved the last-position logits for prompt 0 by up to 1.3, even with the flag on.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Quantization and feature robustness
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Quantization** stores a model's weights with fewer bits. Try a simple symmetric **int8** scheme. If the largest absolute weight in a row is 0.5, set the step to $0.5/127$. Dividing 0.3137 by that step and rounding gives code 80. Multiplying back gives about 0.31496, an error of 0.25% of the row maximum.

In **4-bit NormalFloat (NF4)** each block of 64 weights shares a scale. Four bits select one of 16 values, spaced more closely where normally distributed weights are dense. We'll use [bitsandbytes](https://huggingface.co/docs/bitsandbytes) through `transformers` and explicitly select NF4 with bf16 computation for the four-bit run.

What will those rounding errors do to the features we read off the model? We'll use the same Gemma Scope SAE at layer 13 ([6.2] studies it) at every precision. We can check which features activate and by how much. To test whether they still play the same role, we'd need an intervention.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `load_quantized`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `load_quantized(model_id, revision, bits, device, from_pretrained)`, which loads a model at one of four precisions and puts it in eval mode. The loading function is passed in (`AutoModelForCausalLM.from_pretrained` for
real use), so that the test can check what you ask it for without downloading a model. Call it as `from_pretrained(model_id, revision=revision, device_map={"": device}, ...)` with:

- `bits=32`: `dtype=t.float32`;
- `bits=16`: `dtype=t.bfloat16`;
- `bits=8`: `dtype=t.bfloat16` and `quantization_config=BitsAndBytesConfig(load_in_8bit=True)`;
- `bits=4`: `dtype=t.bfloat16` and a `BitsAndBytesConfig(load_in_4bit=True, ...)` that selects the `"nf4"` quantization type and `bnb_4bit_compute_dtype=t.bfloat16`. (The default compute dtype is float32, which would make a 4-bit model compute in full precision.)

Any other `bits` is a `ValueError`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def load_quantized(model_id: str, revision: str, bits: int, device, from_pretrained=AutoModelForCausalLM.from_pretrained):
    """Load `model_id` at 32, 16, 8 or 4 bits and return it in eval mode."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    if bits == 32:
        kwargs = {"dtype": t.float32}
    elif bits == 16:
        kwargs = {"dtype": t.bfloat16}
    elif bits == 8:
        kwargs = {"dtype": t.bfloat16, "quantization_config": BitsAndBytesConfig(load_in_8bit=True)}
    elif bits == 4:
        config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=t.bfloat16)
        kwargs = {"dtype": t.bfloat16, "quantization_config": config}
    else:
        raise ValueError(f"bits must be 32, 16, 8 or 4, got {bits}")
    return from_pretrained(model_id, revision=revision, device_map={"": device}, **kwargs).eval()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_load_quantized(load_quantized)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Build a `kwargs` dictionary in each branch and call `from_pretrained` once at the end. `BitsAndBytesConfig` takes `load_in_8bit`, `load_in_4bit`, `bnb_4bit_quant_type` and `bnb_4bit_compute_dtype`.

</details>

<details>
<summary>Expected output</summary>

The test should print `All tests in test_load_quantized passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `layer_relative_error`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

Implement `layer_relative_error(ref_states, states, mask)`. `ref_states` and `states` have shape `(layers, batch, position, d_model)`: the residual stream after each layer, for a reference model and for another one run on the same
tokens. `mask` of shape `(batch, position)` is true at the positions that count. Return a tensor with one number per layer: for each counted position, $\|x - x_{ref}\| / \|x_{ref}\|$, averaged over the counted positions (float64).
A mean over positions of the per-position error, so that a few positions with huge residual streams can't hide the rest.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def layer_relative_error(ref_states: t.Tensor, states: t.Tensor, mask: t.Tensor) -> t.Tensor:
    """Mean over the positions in `mask` of ||x - x_ref|| / ||x_ref||, for every layer. Shape (layers,)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    ref = ref_states.double()
    error = (states.double() - ref).norm(dim=-1)[:, mask]
    return (error / ref.norm(dim=-1)[:, mask]).mean(-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_layer_relative_error(layer_relative_error)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`.norm(dim=-1)` gives one number per position, shape `(layers, batch, position)`. Index it with `[:, mask]` to keep the counted positions (shape `(layers, n)`), divide, and average over the last axis. The test has two positions whose reference norms are 1 and 10: an average of ratios is not a ratio of averages.

</details>

<details>
<summary>Expected output</summary>

The test should print `All tests in test_layer_relative_error passed!`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `feature_agreement`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20-25 minutes on this exercise.
> ```

An SAE writes each position's residual stream as a few active **features** (here about 20 of 16,384). Two runs of a model "have the same features" if the same ones are on, and about equally strongly. Implement `feature_agreement(acts_a, acts_b, k)` for feature activations of shape `(n_positions, n_features)`, where `a` is the reference. Return a dictionary with:

- `overlap`: at each position, take the `k` strongest features of `a` and of `b`, keeping only those that are actually on (activation above 0); the position's overlap is the share of `a`'s kept features that are also among `b`'s. Positions where `a` has no feature on don't count. Return the mean over positions;
- `correlation`: the mean over positions of the Pearson correlation between the position's two vectors of feature activations (over all features). Positions where either vector is constant don't count.

The "actually on" matters: an SAE position with 12 features on has 8 zeros among its "top 20", and two such positions would otherwise seem to share eight features that are just zeros.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def feature_agreement(acts_a: t.Tensor, acts_b: t.Tensor, k: int) -> dict[str, float]:
    """Overlap of the strongest active features, and correlation of the feature activations, averaged over positions."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    def strongest_on(acts: t.Tensor) -> t.Tensor:
        top = acts.topk(k, dim=-1)
        return t.zeros_like(acts, dtype=t.bool).scatter_(-1, top.indices, top.values > 0)

    on_a, on_b = strongest_on(acts_a), strongest_on(acts_b)
    counted = on_a.sum(-1) > 0
    overlap = ((on_a & on_b).sum(-1)[counted] / on_a.sum(-1)[counted]).mean().item()
    a, b = acts_a.double() - acts_a.double().mean(-1, keepdim=True), acts_b.double() - acts_b.double().mean(-1, keepdim=True)
    scale = a.norm(dim=-1) * b.norm(dim=-1)
    varies = scale > 0
    correlation = ((a * b).sum(-1)[varies] / scale[varies]).mean().item()
    return {"overlap": overlap, "correlation": correlation}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_feature_agreement(feature_agreement)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

`acts.topk(k, dim=-1)` gives `.values` and `.indices`; a boolean tensor of the same shape as `acts`, true at the strongest features that are on, is easy to compare between `a` and `b` (`on_a & on_b`). For the correlation, subtract each vector's mean and divide the dot product by the product of the norms.

</details>

<details>
<summary>Expected output</summary>

The test should print `All tests in test_feature_agreement passed!`.

</details>

## What does each precision cost in memory? (GPU)

The estimator of Part 1 knew that the embedding stays in 16 bits. **Make a prediction first:** Gemma 3 1B in 4 bits has a quarter of bf16's bits per weight. How much GPU memory do its weights take: about 0.5 GB, about 1.0 GB, or about 1.5 GB? And what peak memory does reading 2,048 tokens need?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def load_and_read(bits: int, n_tokens: int) -> float:
    """Load Gemma at `bits` bits, read one prompt of `n_tokens` random tokens, and return the weights' size in GB."""
    before = t.cuda.memory_allocated()
    model = load_quantized(utils.MODEL_ID, utils.MODEL_REVISION, bits, device)
    footprint = (t.cuda.memory_allocated() - before) / utils.GB
    with t.no_grad():
        model(input_ids=t.randint(1000, 200_000, (1, n_tokens), device=device), logits_to_keep=1)
    return footprint


rows = []
for bits in utils.BITS:
    weights_measured, peak = measure_peak_memory(lambda: load_and_read(bits, 2048))
    utils.free_gpu()
    estimate = estimate_inference_memory(utils.GEMMA_3_1B, 2048, 1, bits, 4 if bits == 32 else 2, mask_bytes=4)
    rows.append({"precision": utils.PRECISION_NAMES[bits], "weights est": estimate["weights"], "weights measured": weights_measured,
                 "peak est": estimate["total"], "peak measured": peak})
display(pd.DataFrame(rows).set_index("precision").round(3))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">             weights est  weights measured  peak est  peak measured
precision                                                          
fp32               4.000             4.000     4.226          4.332
bf16               2.000             2.000     2.121          2.172
int8               1.302             1.313     1.424          1.542
4-bit (nf4)        0.997             0.997     1.118          1.185</pre>
</details>

Which part of the model sets a floor on the weight memory, even if the other weights were free?

<details>
<summary>Answer</summary>

Four bits per weight is a quarter of bf16's, but the 4-bit model's weights take 0.997 GB, not 0.5: the embedding matrix (0.60 GB in bf16) is not quantized, and the scales add 0.04 GB. The estimator knew both, and gets the weights right to three decimals for fp32, bf16 and 4-bit, and to 1% for int8 (1.313 GB measured).
Peaks are 2% to 8% above the estimates: the int8 model, which converts activations inside its matrix multiplies, is the furthest (1.542 GB against 1.424).
4 bits saves 1.0 GB at 2,048 tokens (a peak of 1.185 GB against bf16's 2.172), not the 1.5 GB that quarter-size weights would: the embedding and the working memory are what is left.

</details>

## The drift ladder (GPU)

Now the signature result. We take 32 windows of 63 tokens of web text. The first 16 (**set A**) are what we measure on, the other 16 (**set B**) are different text for a control. The first token of every window is left out of every measurement (it is the beginning-of-sequence token, whose residual stream is much larger than any other's).
That leaves 992 positions.

The **reference** is Gemma in fp32. For each of bf16, int8 and 4-bit we run set A and measure:

- the relative error of the residual stream after each of the 26 layers (your `layer_relative_error`);
- how often it predicts the same next token as the reference (`topk_agreement`, `k=1`) and the mean KL divergence from the reference's distribution (`mean_kl_divergence`, in chunks of 2 windows to keep the memory small);
- the overlap of the 20 strongest Gemma Scope features at layer 13, and the correlation of the feature activations (`feature_agreement`, `k=20`).

We'll use two controls. **A second fp32 run** on set A checks whether the residual stream and features repeat. In the table, the first two entries for `fp32 again` are fixed at 1 for next-token agreement and 0 for KL. We discard the second set of logits, so those entries tell us what perfect agreement would look like.

**Different prompts** compares the fp32 states and features on set B against set A, position by position. This gives us a baseline for changing the text while keeping the model fixed.

**Make a prediction first:** will the 4-bit model predict the same next token as fp32 at about 99%, 90% or 75% of positions? And will the share of the top-20 features it keeps be higher than that share, or lower?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokenizer = AutoTokenizer.from_pretrained(utils.MODEL_ID, revision=utils.MODEL_REVISION)
windows = utils.load_text_windows(tokenizer, 32, 63)
set_a, set_b = windows[:16], windows[16:]
mask_a = utils.scored_positions(set_a)
sae = utils.load_sae(utils.LAYER, device)
K = 20
print(f"{set_a.shape[0]} windows of {set_a.shape[1]} tokens in set A: {int(mask_a.sum())} counted positions")

ladder: dict = {}
for bits in utils.BITS:
    model = load_quantized(utils.MODEL_ID, utils.MODEL_REVISION, bits, device)
    states, logits = utils.run_gemma(model, set_a)
    if bits == 32:
        ref_states, ref_logits = states, logits
        ref_features = utils.sae_features(sae, ref_states[utils.LAYER][mask_a])
        states_b, _ = utils.run_gemma(model, set_b)
        again, _ = utils.run_gemma(model, set_a)
        features_b = utils.sae_features(sae, states_b[utils.LAYER][mask_a])
        ladder["again"] = {"error": layer_relative_error(ref_states, again, mask_a), **feature_agreement(ref_features, utils.sae_features(sae, again[utils.LAYER][mask_a]), K)}
        ladder["different prompts"] = {"error": layer_relative_error(ref_states, states_b, mask_a), **feature_agreement(ref_features, features_b, K)}
        del states_b, again, features_b
    else:
        features = utils.sae_features(sae, states[utils.LAYER][mask_a])
        kl = np.mean([mean_kl_divergence(ref_logits[i : i + 2][mask_a[i : i + 2]], logits[i : i + 2][mask_a[i : i + 2]]) for i in range(0, 16, 2)])
        ladder[bits] = {
            "error": layer_relative_error(ref_states, states, mask_a),
            "top1": topk_agreement(ref_logits[mask_a], logits[mask_a], 1),
            "kl": float(kl),
            **feature_agreement(ref_features, features, K),
            "states": states, "predictions": logits.argmax(-1),
        }
    del model, logits
    utils.free_gpu()
ref_predictions = ref_logits.argmax(-1)
table = pd.DataFrame({utils.PRECISION_NAMES[b]: {k: ladder[b][k] for k in ("top1", "kl", "overlap", "correlation")} for b in (16, 8, 4)}).T
table.columns = ["same next token", "mean KL (nats)", f"top-{K} feature overlap", "feature correlation"]
table.loc["fp32 again"] = [1.0, 0.0, ladder["again"]["overlap"], ladder["again"]["correlation"]]
table.loc["different prompts"] = [np.nan, np.nan, ladder["different prompts"]["overlap"], ladder["different prompts"]["correlation"]]
display(table.round(4))
curves = {b: ladder[b]["error"].tolist() for b in (16, 8, 4)}
curves |= {"fp32 again": ladder["again"]["error"].tolist(), "different prompts": ladder["different prompts"]["error"].tolist()}
overlaps = {b: ladder[b]["overlap"] for b in (16, 8, 4)} | {"fp32 again": ladder["again"]["overlap"], "different prompts": ladder["different prompts"]["overlap"]}
print(pd.DataFrame({utils.PRECISION_NAMES.get(k, k): [v[layer] for layer in (0, 6, 13, 20, 25)] for k, v in curves.items()}, index=[f"after layer {layer}" for layer in (0, 6, 13, 20, 25)]).map("{:.4f}".format))
utils.plot_drift_ladder(curves, overlaps, K, utils.LAYER)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/drift_ladder.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">16 windows of 63 tokens in set A: 992 counted positions
                   same next token  mean KL (nats)  top-20 feature overlap  \
bf16                        0.9819          0.0026                  0.9856   
int8                        0.9204          0.0689                  0.9195   
4-bit (nf4)                 0.7681          0.4060                  0.7930   
fp32 again                  1.0000          0.0000                  1.0000   
different prompts              NaN             NaN                  0.0638   

                   feature correlation  
bf16                            0.9964  
int8                            0.9752  
4-bit (nf4)                     0.9134  
fp32 again                      1.0000  
different prompts               0.0834  
                  bf16    int8 4-bit (nf4) fp32 again different prompts
after layer 0   0.0035  0.0117      0.0602     0.0000            0.8866
after layer 6   0.0038  0.0181      0.0586     0.0000            0.3730
after layer 13  0.0049  0.0261      0.0714     0.0000            0.2894
after layer 20  0.0078  0.0477      0.1187     0.0000            0.4896
after layer 25  0.0140  0.0898      0.2235     0.0000            0.7006</pre>
</details>

At layer 13, how large is the effect of four-bit weights compared with the effect of changing the prompt?

<details>
<summary>Answer</summary>

**Predictions and features.** For bf16, int8 and four-bit weights, top-1 agreement is 98.2%, 92.0% and 76.8%. Mean overlap of the strongest active features is 98.6%, 92.0% and 79.3%. Both measures fall in the same order here, while mean KL rises from 0.003 to 0.069 to 0.406 nats.

**Layer by layer.** Four-bit relative error dips from 0.0602 after layer 0 to 0.0586 after layer 6, then reaches 0.0714 after layer 13 and 0.2235 after layer 25. At layer 13 the activation correlation is 0.9134. This describes the whole feature vector. Comparing it numerically with top-20 overlap can't tell us which property survived better.

**The controls.** For the fp32 repeat the measured residual error rounds to 0.0000 and feature overlap to 1.0000. Changing prompts keeps 6.4% of the top features, with a correlation of 0.083. At layer 13 that change gives a relative error of 0.289, about four times the 4-bit error of 0.071.
So at this layer the 4-bit run lies between repeating the run and changing the input.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Which small effects can bf16 see?

In the ladder bf16 looked almost free: it kept the next token at 98% of positions. Many interpretability experiments don't read the model's answer, though. They read a small *change* in it.

**Activation patching** is the best-known example ([1.4.1] is built on it). Run the model on one prompt and save what one part of it writes. Run it on a second prompt and swap the saved output in. How far the answer moves is the **effect** of that part.

Our two prompts differ in one name. Of the two names, GPT-2 Small prefers the one that appears only once:

- clean: "When Amy and Laura went to the store, Laura gave a drink to"
- corrupt: "When Amy and Laura went to the store, Amy gave a drink to"

The answer we read is the **logit difference**, the first name's logit minus the second's. We patch each of GPT-2's 144 attention heads on its own into the corrupt run, and a head's effect is the logit difference with the patch minus the one without. `utils.patch_every_head` does the patching. Your job is to find out which of the 144 numbers you can believe.

Hardly anyone needs bf16 for a model this small. GPT-2 stands in for the larger models that people do run in bf16, because here we can afford the fp32 answer to every question.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - work out what bf16 can show

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 8 minutes on this exercise. There is no code to write.
> ```

bf16 keeps 8 significant bits, so between 1 and 2 it has only 128 different numbers, $1/128$ apart. We call this distance the **spacing**. Every time the numbers double, so does the spacing: between $2^k$ and $2^{k+1}$ it is $2^{k-7}$.

In the Hugging Face GPT-2 the raw logits of our names are around −80. Before you run anything:

1. How large is bf16's spacing at −80?
2. An effect is made of four logits: two names, with and without the patch. If all four are near −80, what is the smallest effect, other than 0, that you can read?
3. Without a patch the two logits are −80.10 and −80.30. With the patch they are −80.08 and −80.30. What is the true effect, and what do you read in bf16?
4. Can a true effect of 0.02 also read as something else? Try logits close to −80.25.
5. In Part 2, TransformerLens centred the unembedding. That subtracts the same number from every logit at a position, so in exact arithmetic no probability changes. Our names' logits are then between 10 and 18. What is the spacing now?

<details>
<summary>Hint</summary>

Between which two powers of 2 does 80 lie? For question 2: if all four logits are whole multiples of the spacing, what about a difference of two of them, and the difference of two differences? For questions 3 and 4, round each of the four logits first and subtract afterwards.

</details>

<details>
<summary>Solution</summary>

1. 80 lies between 64 and 128, so the spacing is $64/128 = 0.5$. bf16 can store −80, −80.5 and −81, and nothing in between.
2. Also 0.5. All four logits are whole multiples of 0.5, so every logit difference is one too, and so is every difference between two of those.
3. The logit difference goes from 0.20 to 0.22, so the true effect is 0.02. bf16 stores −80.10 and −80.08 both as −80, and −80.30 as −80.5. The difference is 0.5 both times, and you read 0.
4. Yes. −80.25 is halfway between two bf16 numbers, so a tiny movement there can switch the rounding. Start at −80.255 and −80.245, and let the patch raise the first by 0.01 and lower the second by 0.01. bf16 stores −80.5 and −80 before, but −80 and −80.5 after. You read an effect of **1.0**, fifty times the true 0.02.
5. $8/128 = 0.0625$ below 16, and 0.125 from 16 on: four to eight times finer than at −80.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now let's look at one pair of prompts. We run it in fp32 and in bf16 and print the raw logits of the two names without a patch and with four of the heads patched.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

pairs = utils.ioi_pairs(gpt2_tokenizer, 16)
two_logits, final_hidden = {}, {}
for run_name, dtype in (("fp32", t.float32), ("bf16", t.bfloat16), ("bf16, run again", t.bfloat16)):
    model = AutoModelForCausalLM.from_pretrained("gpt2", revision=utils.GPT2_REVISION, dtype=dtype, device_map={"": device}).eval()
    runs = [(pair, *utils.patch_every_head(model, pair["clean_ids"], pair["corrupt_ids"])) for pair in pairs]
    two_logits[run_name] = t.stack([logits[:, [pair["first"], pair["second"]]] for pair, logits, _ in runs])  # (pair, row, name), in the model's precision
    final_hidden[run_name] = t.stack([hidden for _, _, hidden in runs])  # (pair, row, d_model), also in the model's precision
    unembed = model.lm_head.weight.detach()  # (vocab, d_model); the last one we keep is the bf16 model's
    del model, runs
    utils.free_gpu()


def bf16_spacing(logits: t.Tensor) -> float:
    """The rule from the exercise above, for the largest of these logits."""
    return 2.0 ** (np.floor(np.log2(logits.abs().max().item())) - 7)


def head_effects(logit_diff: t.Tensor) -> t.Tensor:
    """Row 0 of every pair is the run without a patch: subtract it from the other 144. Shape (pair, head)."""
    logit_diff = logit_diff.double().cpu()
    return logit_diff[:, 1:] - logit_diff[:, :1]


effects = {run_name: head_effects(logits[..., 0].double() - logits[..., 1].double()) for run_name, logits in two_logits.items()}
# the same bf16 runs with the unembedding centred, as TransformerLens does it, and rounded to bf16 again
centred = (unembed.float() - unembed.float().mean(0)).bfloat16()
centred_logits = t.stack([hidden @ centred[[pair["first"], pair["second"]]].T for pair, hidden in zip(pairs, final_hidden["bf16"])])
effects["bf16, centred"] = head_effects(centred_logits[..., 0].double() - centred_logits[..., 1].double())
example_rows = {"no patch": 0} | {f"head {layer}.{head}": 1 + 12 * layer + head for layer, head in ((0, 0), (3, 0), (5, 5), (9, 9))}
example = {}
for run_name in ("fp32", "bf16"):
    for column, name in enumerate((pairs[0]["first"], pairs[0]["second"])):
        example[f"{gpt2_tokenizer.decode(name)!r} {run_name}"] = [two_logits[run_name][0, row, column].item() for row in example_rows.values()]
    example[f"effect {run_name}"] = [effects[run_name][0, row - 1].item() if row else np.nan for row in example_rows.values()]
print(pd.DataFrame(example, index=list(example_rows)).round(3).to_string())
print(f"\npredicted spacing: {bf16_spacing(two_logits['bf16'][:, 0]):g} for the raw logits (up to {two_logits['bf16'][:, 0].abs().max():.0f} in size), "
      f"{bf16_spacing(centred_logits[:, 0]):g} for the centred ones (up to {centred_logits[:, 0].abs().max():.1f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">          ' Amy' fp32  ' Laura' fp32  effect fp32  ' Amy' bf16  ' Laura' bf16  effect bf16
no patch      -82.511        -81.680          NaN        -82.5          -81.5          NaN
head 0.0      -82.468        -81.663        0.026        -82.5          -81.5          0.0
head 3.0      -83.874        -83.776        0.733        -84.0          -83.5          0.5
head 5.5      -83.799        -84.506        1.538        -83.5          -84.0          1.5
head 9.9      -85.181        -84.907        0.556        -85.5          -85.0          0.5

predicted spacing: 0.5 for the raw logits (up to 90 in size), 0.125 for the centred ones (up to 17.6)</pre>
</details>

In fp32, head 0.0 moves the logit of ' Amy' by 0.043 and that of ' Laura' by 0.017. Neither movement switches the rounding, so the effect reads as 0. Head 5.5 moves both logits by more than 0.5, and most of its effect survives: 1.5 instead of 1.538.

Without a graphics card some of your bf16 numbers will differ, here and below, because processors add up in a different order. On ours, head 3.0 reads 1.0 instead of 0.5.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `sign_errors`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

The least we want from an effect is its sign: does this head push towards the first name or away from it? Implement `sign_errors(reference, measured)` for two tensors of effects with the same shape.
Assume `reference` has at least one nonzero entry. Use only those nonzero entries, with their total count as the denominator for both shares. Return a dictionary with the following keys.

- `zero`: the share of them that were measured as exactly 0;
- `flipped`: the share that were measured with the opposite sign;
- `largest`: the largest absolute **reference** effect among all these lost ones (0 if none is lost).

Keep the first two apart: they are different mistakes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def sign_errors(reference: t.Tensor, measured: t.Tensor) -> dict[str, float]:
    """Shares of the nonzero reference effects measured as exactly 0 or with the opposite sign, and the largest one lost."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    real = reference != 0
    ref, got = reference[real], measured[real]
    zero = got == 0
    flipped = ref.sign() * got.sign() < 0
    lost = zero | flipped
    largest = ref.abs()[lost].max().item() if lost.any() else 0.0
    return {"zero": zero.double().mean().item(), "flipped": flipped.double().mean().item(), "largest": largest}
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_sign_errors(sign_errors)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Start with `real = reference != 0` and index both tensors with it. `x.sign()` is −1, 0 or 1. Taking the maximum of an empty tensor raises an error, so handle the case where nothing is lost.

</details>

<details>
<summary>Expected output</summary>

The test should print `All tests in test_sign_errors passed!`.

</details>

**Make a prediction first:** 16 pairs of prompts times 144 heads makes 2,304 effects. bf16 changed 2% of Gemma's next tokens. What share of these effects will it show as exactly 0 or with the wrong sign: about 2%, 20% or 70%? And which of these will bring some of them back?

- running the model again
- converting the finished logits to fp32 with `.float()` before subtracting
- centring the unembedding, which in exact arithmetic changes no probability
- averaging each head's effect over the 16 pairs, which leaves 144 mean effects
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def rounding_row(measured: t.Tensor, reference: t.Tensor = effects["fp32"]) -> dict[str, float]:
    errors = sign_errors(reference, measured)
    return {"exactly 0": errors["zero"], "wrong sign": errors["flipped"], "largest effect lost": errors["largest"]}


converted = two_logits["bf16"].float()
rounding_rows = {
    "bf16": rounding_row(effects["bf16"]),
    "bf16, run again": rounding_row(effects["bf16, run again"]),
    "bf16, then .float()": rounding_row(head_effects(converted[..., 0] - converted[..., 1])),
    "bf16, centred": rounding_row(effects["bf16, centred"]),
    "bf16, mean over 16 pairs": rounding_row(effects["bf16"].mean(0), effects["fp32"].mean(0)),
}
print(pd.DataFrame(rounding_rows).T.round(3).to_string())
print(f"\nhalf of the fp32 effects are smaller than {effects['fp32'].abs().median():.3f} logits, and the largest is {effects['fp32'].abs().max():.2f}")
for run_name in ("bf16", "bf16, centred"):
    sizes = effects[run_name].abs().unique()[:4].tolist()
    print(f"{run_name}: the smallest sizes of effect it shows are {', '.join(f'{x:g}' for x in sizes)}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                          exactly 0  wrong sign  largest effect lost
bf16                          0.614       0.112                0.611
bf16, run again               0.614       0.112                0.611
bf16, then .float()           0.614       0.112                0.611
bf16, centred                 0.441       0.091                0.108
bf16, mean over 16 pairs      0.201       0.229                0.055

half of the fp32 effects are smaller than 0.016 logits, and the largest is 4.56
bf16: the smallest sizes of effect it shows are 0, 0.5, 1, 1.5
bf16, centred: the smallest sizes of effect it shows are 0, 0.0625, 0.125, 0.1875</pre>
</details>

Which of your four ideas brought effects back, and which didn't? Explain each result. (In exact arithmetic, centring changes no probability.)

<details>
<summary>Answer</summary>

**How much is lost.** In bf16, 61% of the effects come out as exactly 0 and 11% have the wrong sign. Most of these are small, but the largest is 0.61 logits in fp32. That's a head you'd want to know about.
How can an effect larger than the spacing be lost? Four logits go into every effect, and rounding can move each of them by up to 0.25. Together that's up to 1 logit.
(Our processor gave 65% and 11% here, and 34% and 15% for the centred logits below.)

**The shift.** The raw logits are multiples of 0.5. The centred ones are multiples of 0.0625, or of 0.125 from 16 on, just as you predicted from the format.
Now 44% are exactly 0 and 9% have the wrong sign, and the largest lost effect falls to 0.11 logits. These are the same bf16 runs, and only the last multiplication changed.
In exact arithmetic the shift changes no probability. Here it does change them a little, because the centred matrix and the new logits are rounded to bf16 again.

**Running it again** repeats the same rounding bit for bit, as you saw in Part 3, so it repeats the same errors. `.float()` only writes the rounded numbers with more digits.

**Averaging** answers another question: what a head does on average. That leaves 144 mean effects, not 2,304 single ones. For the signs of these means it helps: 57% are right, against 27% of the single effects. One possible reason is that the rounding errors of different pairs partly cancel. Still, 20% of the means are exactly 0 and 23% have the wrong sign.

</details>

All of this takes fp32 as the truth. Is it exact enough for that? As a control, we patch the first pair once more in fp64.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

model = AutoModelForCausalLM.from_pretrained("gpt2", revision=utils.GPT2_REVISION, dtype=t.float64, device_map={"": device}).eval()
fp64_logits = utils.patch_every_head(model, pairs[0]["clean_ids"], pairs[0]["corrupt_ids"])[0][None, :, [pairs[0]["first"], pairs[0]["second"]]]
effects_fp64 = head_effects(fp64_logits[..., 0] - fp64_logits[..., 1])
del model
utils.free_gpu()
print(f"fp32 against fp64, 144 effects: {sign_errors(effects_fp64, effects['fp32'][:1])}")
print(f"largest error of fp32: {(effects['fp32'][:1] - effects_fp64).abs().max():.1g} logits")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">fp32 against fp64, 144 effects: {'zero': 0.0, 'flipped': 0.0, 'largest': 0.0}
largest error of fp32: 0.0002 logits</pre>
</details>

fp32 gets every sign on this pair right, and its largest error is far smaller than the effects we care about. (On our processor it got one sign wrong, for an effect of 0.000005 logits.)
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `precise_logit_diff`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5-7 minutes on this exercise.
> ```

`.float()` on the finished logits brought nothing back. At which point were the digits lost? And what could you calculate again without running the model again?

We kept two more things from the bf16 runs: the final hidden state, which the unembedding reads, and the unembedding matrix.
Implement `precise_logit_diff(hidden, unembed, first, second)`. `hidden` has shape `(rows, d_model)` and `unembed` has shape `(vocab, d_model)`, both in bf16.
For every row, return the logit of token `first` minus the logit of token `second`, as precisely as these two bf16 tensors allow. The result has shape `(rows,)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def precise_logit_diff(hidden: t.Tensor, unembed: t.Tensor, first: int, second: int) -> t.Tensor:
    """Logit of `first` minus logit of `second` for every row, from a bf16 model's final hidden state. Shape (rows,)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return hidden.float() @ (unembed[first].float() - unembed[second].float())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_precise_logit_diff(precise_logit_diff)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint 1 - where were the digits lost?</summary>

A logit is a dot product of 768 pairs of numbers. How large is the number that comes out, and what is bf16's spacing there?

</details>

<details>
<summary>Hint 2 - the test says something was still rounded</summary>

In which precision does PyTorch store the result of an operation on two bf16 tensors? Is `(a - b).float()` the same as `a.float() - b.float()`?

</details>

<details>
<summary>Expected output</summary>

The test should print `All tests in test_precise_logit_diff passed!`.

</details>

## The same runs with an fp32 readout

We call this last calculation, from the final hidden state to the logit difference, the **readout**. The model itself still ran in bf16.

**Make a prediction first:** from the raw bf16 logits, 61% of the effects were exactly 0 and 11% had the wrong sign. We take the same bf16 runs and do only the readout in fp32. Will each of these two shares go down, stay the same or go up?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

effects["bf16, fp32 readout"] = head_effects(
    t.stack([precise_logit_diff(hidden, unembed, pair["first"], pair["second"]) for pair, hidden in zip(pairs, final_hidden["bf16"])])
)
rounding_rows["bf16, fp32 readout"] = rounding_row(effects["bf16, fp32 readout"])
readings = ["bf16", "bf16, centred", "bf16, fp32 readout"]
print(pd.DataFrame(rounding_rows).T.loc[readings].round(3).to_string())

wrong_now = effects["bf16, fp32 readout"].sign() * effects["fp32"].sign() < 0
former_zeros, size = effects["bf16"] == 0, effects["fp32"].abs()
print(f"\nof the {int(former_zeros.sum())} effects that were exactly 0, {int((former_zeros & wrong_now).sum())} now have the wrong sign")
for low, high in ((0, 0.005), (0.005, 0.02), (0.02, 0.1), (0.1, 10)):
    here = (size >= low) & (size < high)
    print(f"effects of {low:g} to {high:g} logits in fp32: {wrong_now[here].double().mean():4.0%} of {int(here.sum())} have the wrong sign")
spacings = {name: bf16_spacing(logits[:, 0]) for name, logits in (("bf16", two_logits["bf16"]), ("bf16, centred", centred_logits))}
utils.plot_rounding(effects["fp32"], {name: effects[name] for name in readings}, spacings)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/rounding_staircase.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                    exactly 0  wrong sign  largest effect lost
bf16                    0.614       0.112                0.611
bf16, centred           0.441       0.091                0.108
bf16, fp32 readout      0.000       0.226                0.078

of the 1415 effects that were exactly 0, 369 now have the wrong sign
effects of 0 to 0.005 logits in fp32:  47% of 529 have the wrong sign
effects of 0.005 to 0.02 logits in fp32:  30% of 775 have the wrong sign
effects of 0.02 to 0.1 logits in fp32:   7% of 598 have the wrong sign
effects of 0.1 to 10 logits in fp32:   0% of 402 have the wrong sign</pre>
</details>

What happened to the zeros, and what to the wrong signs? Can you explain both?

<details>
<summary>Answer</summary>

The zeros are gone, and the wrong signs have doubled. Your readout doesn't round the small changes away any more, so every former zero now shows a number. That number is the true effect plus an error that was there all along: the whole model ran in bf16, so the final hidden state already carries an error. The raw logits were too coarse to show it.

If an effect is much smaller than this error, its sign is little better than a coin flip: below 0.005 logits, 47% are wrong. Above 0.1 logits none is. That is why 369 of the 1,415 former zeros now have the wrong sign, and the other 1,046 the right one.

So the readout did help. The staircase is gone, 77% of the signs are right instead of 27%, and the largest effect lost falls from 0.61 to 0.08 logits. But a small number that isn't 0 is not yet a finding.

</details>

## How small is too small?

In a real experiment you don't have the fp32 column. You see a small effect and have to decide whether it comes from the head or from rounding. Running it again won't tell you, because the error repeats too. But you can measure how large the error gets.

Take two of your pairs of prompts and run them in fp32 as well. The **floor** is the largest absolute difference between a bf16 effect and its fp32 value, over all heads of these two pairs. For all other pairs you have only bf16. There you **report** an effect if its absolute size is above the floor, and **hold it back** if it isn't.

This is a rule of thumb. The error on another pair can be larger than on your two, so some of the effects you report can still have the wrong sign. And some effects with the right sign are held back.

Below we try all 120 choices of the two pairs, and judge each floor only on the 14 pairs it didn't come from.

**Make a prediction first:** of the effects that have the right sign in bf16, what share will the floor hold back: a quarter, half or three quarters? And how will the fp32 readout change the share of all effects that you can report?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

from itertools import combinations


def floor_rule(reference: t.Tensor, measured: t.Tensor) -> dict[str, str]:
    """The floor from two pairs of prompts, judged on the other pairs: mean and middle 95% over every choice of the two, and the worst choice."""
    gap = (measured - reference).abs().amax(-1)  # the largest gap of each pair of prompts
    results, wrong_counts = [], []
    for chosen in combinations(range(len(gap)), 2):
        others = [i for i in range(len(gap)) if i not in chosen]
        floor = gap[list(chosen)].max()
        right = measured[others].sign() * reference[others].sign() > 0
        reported = measured[others].abs() > floor
        wrong_counts.append((int((reported & ~right).sum()), int(reported.sum())))
        results.append([floor, reported.double().mean(), wrong_counts[-1][0] / wrong_counts[-1][1], (right & ~reported).sum() / right.sum()])
    results = t.tensor(results, dtype=t.float64)
    low, high = results.quantile(t.tensor([0.025, 0.975], dtype=t.float64), dim=0)
    names = ("floor (logits)", "reported", "reported: wrong sign", "right sign: held back")
    row = {name: f"{m:.3f} [{a:.3f}, {b:.3f}]" for name, m, a, b in zip(names, results.mean(0).tolist(), low.tolist(), high.tolist())}
    wrong, reported = max(wrong_counts, key=lambda counts: counts[0] / counts[1])
    return row | {"worst choice": f"{wrong} of {reported}"}


print(pd.DataFrame({name: floor_rule(effects["fp32"], effects[name]) for name in readings}).T.to_string())

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">                          floor (logits)              reported  reported: wrong sign right sign: held back worst choice
bf16                0.652 [0.511, 0.763]  0.058 [0.054, 0.061]  0.000 [0.000, 0.000]  0.789 [0.773, 0.806]     0 of 118
bf16, centred       0.164 [0.108, 0.234]  0.149 [0.112, 0.256]  0.011 [0.000, 0.047]  0.687 [0.489, 0.760]    24 of 506
bf16, fp32 readout  0.105 [0.062, 0.160]  0.190 [0.137, 0.289]  0.005 [0.000, 0.036]  0.756 [0.638, 0.824]    27 of 626</pre>
</details>

You run a larger model in bf16 and can't afford fp32 for every prompt. What would you do, and what would you say about the effects below the floor?

<details>
<summary>Answer</summary>

**Read out in fp32, then measure the floor.** With the fp32 readout the floor falls from 0.65 to 0.105 logits on average, and you can report 19% of all effects instead of 6%. Of those, 0.5% have the wrong sign.
With the worst choice of the two pairs it's 27 of 626, or 4.3%. Our processor gave 23 of 579 at worst.
Without the readout the rule is less safe: there the worst choice for the centred logits left 106 of 664 signs wrong, 16%.

**The price is high.** With the fp32 readout the floor holds back 76% of the effects whose sign was right. The share is about as large with the raw logits (79%), but there only 27% of the signs were right to begin with. An effect below the floor isn't zero. You just can't tell from these runs, so say that, and use fp32 if you need the small ones.

**Check it on your own model.** All 120 choices share the same 16 pairs of prompts, so they can't tell you how well the rule works on new prompts or on a larger model. Before you rely on it there, run a few fresh prompts of your own in both precisions and count the wrong signs above your floor.

**Why not simply "larger than the spacing"?** The spacing says how finely the last number is written down. It doesn't say how much error the final hidden state already carried, and that can be more. So measure it.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself (GPU)

Type a prompt and see what each precision predicts next. We load the four models one after another and print each one's five most likely next tokens. Change `play_prompt` to something where the answer is less obvious than a capital city, and see where the precisions start to disagree.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

play_prompt = "The three primary colours are red, blue and"
play_ids = tokenizer(play_prompt, return_tensors="pt")["input_ids"].to(device)
play_rows = {}
for bits in utils.BITS:
    model = load_quantized(utils.MODEL_ID, utils.MODEL_REVISION, bits, device)
    with t.no_grad():
        probs = model(input_ids=play_ids).logits[0, -1].float().softmax(-1)
    top = probs.topk(5)
    play_rows[utils.PRECISION_NAMES[bits]] = [f"{tokenizer.decode(i)!r} {p:.2f}" for i, p in zip(top.indices.tolist(), top.values.tolist())]
    del model
    utils.free_gpu()
display(pd.DataFrame(play_rows, index=[f"#{i + 1}" for i in range(5)]))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">              fp32            bf16            int8     4-bit (nf4)
#1  ' yellow' 0.99  ' yellow' 0.99  ' yellow' 0.99  ' yellow' 0.89
#2   ' green' 0.01   ' green' 0.01   ' green' 0.01   ' green' 0.11
#3  ' Yellow' 0.00  ' Yellow' 0.00  ' Yellow' 0.00  ' orange' 0.00
#4        ',' 0.00        ',' 0.00        ',' 0.00  ' Yellow' 0.00
#5  ' orange' 0.00     ' the' 0.00  ' orange' 0.00     ' the' 0.00</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

On this prompt all four precisions agree on the top token. The four-bit model gives ' yellow' 0.89 against fp32's 0.99 and ' green' 0.11 against 0.01. KL can detect such shifts even when top-1 agreement is perfect. The earlier mean of 0.406 nats was measured on the web text, separately from this prompt.
Try a prompt where fp32 is unsure (several tokens near 0.3) and the order of the top two will start to change.

</details>

## Summary of 4️⃣

- In 4 bits Gemma 3 1B's weights take 0.997 GB (its embedding stays in bf16), and reading 2,048 tokens peaks at 1.185 GB; the estimator is within 9% for every precision.
- Against fp32, bf16 / int8 / 4-bit keep the same next token at 98.2% / 92.0% / 76.8% of positions, and 98.6% / 92.0% / 79.3% of the 20 strongest layer-13 features. The mean KL divergence is 0.003 / 0.069 / 0.406 nats.
- The 4-bit residual error rises overall from 0.060 after layer 0 to 0.224 after layer 25. At layer 13 the fp32 repeat retains all the reference features in our top-20 comparison, while different prompts retain 6.4%.
- Patching GPT-2's heads in bf16 shows 61% of the effects as exactly 0 and 11% with the wrong sign, the largest of them 0.61 logits. Raw logits near −80 are multiples of 0.5. Centring them, which in exact arithmetic changes no probability, leaves 44% and 9%. With an fp32 readout it's 0% and 23%, the largest 0.08 logits.
- `.float()` on finished logits brings nothing back. Before you report small effects from a bf16 model, run two pairs of prompts in fp32 as well, and report only effects larger than the largest difference you see there. It's a rule of thumb: on GPT-2 with the fp32 readout, 0.5% of the reported signs were wrong (4.3% with the worst choice of pairs), and 76% of the right ones were held back.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 5️⃣ An activation store
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Interpretability work caches a lot of activations: you run the model once, save its layer-13 residual stream, and run SAEs, probes and plots on the saved tensors for a week. The risk is silent: six days later, a file called
`acts_layer13.pt` could have come from a different model, a different revision of the same model, a different layer, a different precision or different text, and nothing in the tensor says so.
A store worth trusting keeps **provenance** next to the numbers and checks it when you load.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
One piece of provenance is the text itself. `prompt_hash` turns a batch of token ids into 16 characters, which change if any token or the shape changes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def prompt_hash(tokens: t.Tensor) -> str:
    """The first 16 hex characters of a SHA-256 of the shape and the token ids."""
    digest = hashlib.sha256()
    digest.update(str(tuple(tokens.shape)).encode())
    digest.update(tokens.cpu().to(t.int64).contiguous().numpy().tobytes())
    return digest.hexdigest()[:16]

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `DiskActivationStore`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15-20 minutes on this exercise.
> ```

Implement the two methods of `DiskActivationStore`, which keeps one `safetensors` file per name in a folder.

- `save(name, acts, provenance)` writes the tensor to `<name>.safetensors`, and stores `provenance` (a dictionary, for example `{"model": ..., "revision": ..., "layer": 13, "prompt_hash": ...}`) in the file's own metadata, as strings. It also adds the tensor's `dtype` and `shape` to the metadata.
- `load(name, expected)` reads the tensor back, **bit for bit, in the dtype it was saved in**, but only after checking every key in `expected` against the file's metadata (compare as strings). If a key is missing or differs, raise a `ValueError` that names the key, what the file has and what you asked for. A missing file is a `FileNotFoundError`.

Safetensors files can hold metadata: `save_file(tensors, path, metadata=...)` and `safe_open(path, "pt")` with `.metadata()` and `.get_tensor(...)`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

class DiskActivationStore:
    """Activations on disk, with the provenance that produced them, checked at load time."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.root / f"{name}.safetensors"

    def save(self, name: str, acts: t.Tensor, provenance: dict) -> None:
        """Write `acts` and its provenance (plus dtype and shape) to `<name>.safetensors`."""
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        metadata = {key: str(value) for key, value in provenance.items()}
        metadata |= {"dtype": str(acts.dtype), "shape": str(tuple(acts.shape))}
        save_file({"acts": acts.contiguous().cpu()}, str(self.path(name)), metadata=metadata)
        # END SOLUTION

    def load(self, name: str, expected: dict) -> t.Tensor:
        """Read the activations back, after checking that every key of `expected` matches what was saved."""
        # EXERCISE
        # raise NotImplementedError()
        # END EXERCISE
        # SOLUTION
        if not self.path(name).exists():
            raise FileNotFoundError(f"no activations called {name!r} in {self.root}")
        with safe_open(str(self.path(name)), "pt") as f:
            saved = f.metadata() or {}
            for key, want in expected.items():
                if saved.get(key) != str(want):
                    raise ValueError(f"{name!r}: {key} is {saved.get(key)!r} in the file but you asked for {str(want)!r}")
            return f.get_tensor("acts")
        # END SOLUTION


# HIDE
if MAIN:
    tests.test_disk_activation_store(DiskActivationStore)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Hint</summary>

Safetensors metadata must be a dictionary of strings to strings: convert every value with `str`. Compare `saved.get(key)` with `str(want)`, so a missing key and a different value both fail. Don't convert the tensor's dtype on the way in or out.

</details>

<details>
<summary>Expected output</summary>

The test should print `All tests in test_disk_activation_store passed!`.

</details>

## Save Gemma activations from Part 4 (GPU)

Skip this cell if you didn't run the Part 4 comparison. It needs `ladder`, `set_a` and `set_b`. The tests above exercise the store on small tensors and work on CPU.

We'll save the layer-13 residual stream for set A, then try the right metadata and three changes. The model ran in bf16, which is what `precision` records. The helper `utils.run_gemma` converts captured states to float32 before returning them. That's the dtype you'll see on disk.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

store = DiskActivationStore(tempfile.mkdtemp(prefix="activation_store_"))
saved_acts = ladder[16]["states"][utils.LAYER]
provenance = {"model": utils.MODEL_ID, "revision": utils.MODEL_REVISION, "layer": utils.LAYER, "precision": "bf16", "prompt_hash": prompt_hash(set_a)}
store.save("gemma_layer13_setA", saved_acts, provenance)
print(f"saved {tuple(saved_acts.shape)} {saved_acts.dtype}, {store.path('gemma_layer13_setA').stat().st_size / 1e6:.1f} MB")
attempts = {
    "the same provenance": provenance,
    "a different revision": {**provenance, "revision": "main"},
    "different prompts": {**provenance, "prompt_hash": prompt_hash(set_b)},
    "another precision": {**provenance, "precision": "int8"},
}
for label, expected in attempts.items():
    try:
        loaded = store.load("gemma_layer13_setA", expected)
        print(f"{label:<22} loaded, identical to what was saved: {bool(t.equal(loaded, saved_acts))}")
    except ValueError as error:
        print(f"{label:<22} refused: {error}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">saved (16, 63, 1152) torch.float32, 4.6 MB
the same provenance    loaded, identical to what was saved: True
a different revision   refused: 'gemma_layer13_setA': revision is 'dcc83ea841ab6100d6b47a070329e1ba4cf78752' in the file but you asked for 'main'
different prompts      refused: 'gemma_layer13_setA': prompt_hash is 'fba7e1841a1c77d4' in the file but you asked for 'da74c3ce2cbb542e'
another precision      refused: 'gemma_layer13_setA': precision is 'bf16' in the file but you asked for 'int8'</pre>
</details>

## Summary of 5️⃣

- A hash of the prompts, the model, its revision, the layer and the precision go into the file with the activations; loading with another revision, another set of prompts or another precision is refused with an error that names the difference.
- The tensor comes back bit for bit, in the dtype it was saved in. A store that doesn't check is the reason a six-day-old `acts.pt` can be from the wrong model.
'''


# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 🎯 Held-out Quiz
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You've estimated and measured memory, checked two models against each other, tested reproducibility and walked a model down a ladder of precisions. We ran five more experiments, changing one thing each time, and we haven't shown you any of them. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure.
It's the most useful thing that can happen in this lesson, because it shows you which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and nothing for any other. A ranking gives one point for every pair of runs you put in the right order. Write `=` when you think two runs land within 0.04 of each other.
The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this quiz.
> ```

**The measures.** "Same next token" is `topk_agreement(..., k=1)` of Part 4 on the 992 counted positions of set A, against the fp32 reference. "Feature overlap" is the `overlap` of `feature_agreement` with `k=20`, against the fp32 reference, on the same positions. Memory is in GB (10⁹ bytes).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Q1. Same token count, shorter prompts &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** In Part 1, your bf16 KV cache estimate for four prompts of 8,192 tokens was 0.180 GB. Gemma 3 1B has four full-attention layers and 22 sliding layers with a 512-token window. Each retained token costs 1,024 bytes per layer.

**This question changes.** Split each prompt in half and treat the halves as independent prompts. The batch still contains 32,768 tokens.

```diff
- kv_cache_bytes(utils.GEMMA_3_1B, 8192, 4, 2)
+ kv_cache_bytes(utils.GEMMA_3_1B, 4096, 8, 2)
```

How many GB does your estimator budget for the new batch's KV cache?

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.12 | 0.12 to 0.20 | 0.20 to 0.40 | 0.40 or more |

## Q2. The same repair on Gemma &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** On GPT-2 you patched every attention head in bf16. With the fp32 readout, the net fall in the number of lost effects (exactly 0 or the wrong sign) was 69% compared with the raw logits, and 58% compared with the centred ones. The floor from two pairs, also with the fp32 readout, was 0.105 logits on average.

**This question changes.** You patch all 104 attention heads of Gemma 3 1B on the same 16 pairs of prompts. Gemma's raw logits for the two names lie between about 3 and 25, so their spacing is at most 0.125, like that of the centred GPT-2. But Gemma's floor from two pairs, with the fp32 readout, is 0.37 logits on average.

```diff
- model = AutoModelForCausalLM.from_pretrained("gpt2", revision=utils.GPT2_REVISION, dtype=t.bfloat16)
+ model = load_quantized(utils.MODEL_ID, utils.MODEL_REVISION, 16, device)
```

Count Gemma's lost effects with the model's own bf16 logits, and again with the fp32 readout. Some effects are recovered and others are newly lost. The **net** fall in the count, as a share of the first count, is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.05 | 0.05 to 0.4 | 0.4 to 0.65 | 0.65 to 0.9 | 0.9 or more |

## Q3. A different 16-bit format &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** You ran bf16 and int8 against fp32. Both bf16 and fp16 store a number in 16 bits, but bf16 has 8 bits of exponent and 7 of mantissa, and fp16 has 5 of exponent and 10 of mantissa.

**This question changes.** You add Gemma in fp16, with the same windows, and compare the share of positions where each model predicts the same next token as fp32.

```diff
- model = AutoModelForCausalLM.from_pretrained(utils.MODEL_ID, revision=utils.MODEL_REVISION, dtype=t.bfloat16)
+ model = AutoModelForCausalLM.from_pretrained(utils.MODEL_ID, revision=utils.MODEL_REVISION, dtype=t.float16)   # A: fp16   B: bf16 (your run)   C: int8 (your run)
```

**Rank A, B and C** by the share of positions with the same next token as fp32, lowest first, for example `A < B = C`. Use `=` for runs within 0.04 of each other.

## Q4. An earlier layer &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** At layer 13, the 4-bit model kept 79% of the fp32 model's 20 strongest Gemma Scope features, and its residual stream had drifted by a relative error of 0.071.

**This question changes.** You read the SAE at layer 7 instead, which Gemma Scope also releases.

```diff
- sae = utils.load_sae(13, device)
+ sae = utils.load_sae(7, device)
```

The share of the fp32 model's 20 strongest layer-7 features that the 4-bit model keeps is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.5 | 0.5 to 0.6 | 0.6 to 0.7 | 0.7 to 0.8 | 0.8 or more |

## Q5. The same prompt in a bigger batch, in fp32 &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** In bf16, prompt 0 run alone and run inside a batch of 8 gave logits that differed by up to 1.3, with deterministic algorithms on or off.

**This question changes.** You run the same two forward passes in fp32.

```diff
- model = AutoModelForCausalLM.from_pretrained(..., dtype=t.bfloat16)
+ model = AutoModelForCausalLM.from_pretrained(..., dtype=t.float32)
```

The largest logit difference between the alone run and the batched run (over the 262,144 logits of every position of the prompt, averaged over prompts 0, 1 and 2) is in:

| a | b | c | d | e |
|---|---|---|---|---|
| below 1e-6 | 1e-6 to 1e-5 | 1e-5 to 1e-3 | 1e-3 to 0.1 | 0.1 or more |

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # e.g. "A < B = C"
    "Q4": "",  # "a" to "e"
    "Q5": "",  # "a" to "e"
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("d", points=2),
        "Q2": Interval("b", points=3),
        "Q3": Ranking("C < A = B"),
        "Q4": Interval("e", points=3),
        "Q5": Interval("c", points=3),
    }
)
quiz.score(my_answers)

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Reveal - Q1: same token count, shorter prompts</summary>

| bf16 batch | Estimated KV cache |
| --- | --- |
| 4 prompts of 8,192 tokens (Part 1) | 0.180 GB |
| 8 prompts of 4,096 tokens | 0.226 GB |

**Answer: d.** The four full-attention layers still store all 32,768 tokens. Each of the 22 sliding layers now keeps eight windows of 512 tokens, twice as many as before.

**The mental model.** Part 1 showed that each prompt gets its own window. The four extra windows per sliding layer add `4 * 22 * 512 * 1024` bytes, about 0.046 GB.

If you chose c, you may have kept the original 0.180 GB because the total token count stayed fixed. Counting one prompt gives 0.028 GB (a). Giving every layer a window gives 0.109 GB (b). Keeping every token in every layer gives 0.872 GB (e).
</details>

<details>
<summary>Reveal - Q2: the same repair on Gemma</summary>

| Gemma 3 1B, 1,664 effects | exactly 0 | wrong sign | largest effect lost |
| --- | --- | --- | --- |
| bf16 | 0.074 | 0.153 | 0.225 logits |
| bf16, fp32 readout | 0.000 | 0.190 | 0.295 logits |

**Answer: b.** With its own logits Gemma lost 377 effects, and with the fp32 readout 316: 111 were recovered and 50 were newly lost. That is a net fall of 0.162 (thirds of the pairs: 0.086, 0.281, 0.128).

**The mental model.** Two errors add up: the rounding of the finished logits, and the error that the final hidden state already carries. An fp32 readout removes only the first.
With GPT-2's raw logits the first was the larger one. On Gemma the spacing of at most 0.125 is small beside a floor of 0.37 logits, and that floor was measured with the fp32 readout, so it shows the second error.
(We didn't test where in the model that error arises.)
If you chose c, you probably compared Gemma with the centred GPT-2. The spacing is indeed the same, but the error that remains with an fp32 readout is not: the floor is 0.37 logits on Gemma and 0.105 on GPT-2. If you chose d or e, you carried over the result for GPT-2's raw logits. If you chose a, you expected the newly lost effects to cancel the recovered ones.

**How good is the floor on Gemma?** "Larger than the spacing" would not be enough: of the 920 effects in the raw bf16 logits larger than 0.125, 50 have the wrong sign. With the floor from two pairs and the fp32 readout, 0.5% of the reported effects have the wrong sign on average (17 of 613, or 2.8%, with the worst choice of pairs), and 66% of the effects with the right sign are held back.
</details>

<details>
<summary>Reveal - Q3: a different 16-bit format</summary>

| run | same next token as fp32 | on three thirds of the windows |
| --- | --- | --- |
| A: fp16 | 0.998 | 0.997, 1.000, 0.997 |
| B: bf16 | 0.982 | 0.987, 0.977, 0.981 |
| C: int8 | 0.920 | 0.919, 0.919, 0.923 |

**Answer: `C < A = B`.** fp16 and bf16 are 0.016 apart, inside the tolerance of 0.04 (0.023 on the widest third), and int8 is 0.06 or more below both.

**The mental model.** Part 4's ladder: precision costs agreement in steps, and the step from bf16 to int8 (0.06) is much bigger than the one from fp16, which has three more bits of mantissa, to bf16 (0.016).
If you wrote `B < A`, you took the extra mantissa bits to be a real advantage; here they are a small one. If you wrote `A < B`, you expected bf16's wider exponent to help, and it only matters when a number is too big or small for fp16, which it isn't for this model on this text.
</details>

<details>
<summary>Reveal - Q4: an earlier layer</summary>

| run | top-20 feature overlap with fp32 | relative error of the residual stream |
| --- | --- | --- |
| 4-bit, layer 13 (Part 4) | 0.793 | 0.071 |
| 4-bit, layer 7 | 0.854 (thirds: 0.848, 0.860, 0.854) | 0.073 |

**Answer: e.** At layer 7 the 4-bit model keeps 0.854 of the strongest features.

**The mental model.** Part 4's curve says the 4-bit model's drift is already 0.060 after layer 0 and about the same, 0.073, after layer 7 and 0.071 after layer 13. Its drift is about the same at both layers, yet the overlap is
0.854 here against 0.793 at layer 13: the relative error of the whole stream doesn't fix the overlap, which depends on the SAE and the directions the error points in.
If you chose d, you may have carried over the layer-13 overlap. The overlap rises by 6.1 percentage points. Even at layer 7 the model still misses 14.6% of the strongest active features on average. We haven't looked at why the SAEs differ.
</details>

<details>
<summary>Reveal - Q5: the same prompt in a bigger batch, in fp32</summary>

| run | largest logit difference, alone against inside a batch of 8 |
| --- | --- |
| fp32, prompts 0, 1, 2 | 6.3e-5, 2.8e-4, 6.8e-5 (mean 1.4e-4) |
| bf16 (Part 3, random token ids) | 1.3 |

**Answer: c.** The mean is 1.4e-4.

**The mental model.** Part 3's batch gap: the kernels depend on the batch's shape, and each rounds differently. The size of the gap is the size of the rounding, so it scales with the precision: fp32 rounds at about 1e-7 of a
number and bf16 at about 4e-3, and the gap falls by about four orders of magnitude (from 1.3 to 1.4e-4). The two measurements use different prompts, so only the order of magnitude compares.
If you chose d or e, you expected the gap to come from the batch and not from the rounding. If you chose a or b, you expected fp32 to be exact: it isn't, and the deterministic flag doesn't make it so.
</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## What this quiz tested

- **Work out the cache from the config** (Q1). Count tokens across the whole batch for full attention and windows per prompt for sliding attention.
- **Find out where the digits are lost** (Q2): with an fp32 readout the net fall in lost effects is 69% on GPT-2 and only 16.2% on Gemma, because Gemma's final hidden state already carries a larger error. A floor from two pairs in fp32 shows you how large: 0.105 logits against 0.37.
- **More mantissa bits are real but small here** (Q3): fp16 agrees with fp32 on 0.998 of next tokens and bf16 on 0.982, a difference inside the tolerance, and both are well above int8 (0.920).
- **Drift isn't the same at every layer** (Q4): the 4-bit model keeps 0.854 of the strongest features at layer 7 and 0.793 at layer 13, though its residual stream is about equally off at both (0.073 and 0.071).
- **Batch changes the answer by the precision's rounding** (Q5): in fp32 the same prompt run alone and in a batch of 8 differs by about 1.4e-4 in its logits, against 1.3 in bf16.

## Try it yourself - reproduce one result

The windows matter as much as the models. Measure the share of positions with the same next token for bf16 and 4-bit again, on **set B** (the 16 windows we used as a control), with fp32 as the reference, and compare with set A's numbers.

## The runs behind this quiz

Every number in the reveals above comes from the next cell, which reuses the runs of Part 4 and loads four more models (Gemma in fp32 twice, in bf16 and in fp16; about a minute). You don't need to run it.
It's here so that you can check any answer, and so that the quiz can never drift from the code: the cell ends by checking that the answers written in the key above are still the ones these runs produce.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value: float, edges: list[float]) -> str:
    """Which of five intervals a-e a value falls in, for four ascending edges."""
    return "abcde"[sum(value >= edge for edge in edges)]


chunks = [(0, 6), (6, 11), (11, 16)]  # three disjoint sets of windows, to see how much a number moves with the text


def per_chunk(fn) -> list[float]:
    return [fn(lo, hi) for lo, hi in chunks]


# Q1: arithmetic
q1 = kv_cache_bytes(utils.GEMMA_3_1B, 4096, 8, 2) / utils.GB

# Q2: every head of Gemma patched, read from the bf16 logits and with the readout in fp32
gemma_pairs = utils.ioi_pairs(tokenizer, 16)
gemma_diffs, gemma_logits = {"fp32": [], "bf16": [], "fp32 readout": []}, []
for bits in (32, 16):
    model = load_quantized(utils.MODEL_ID, utils.MODEL_REVISION, bits, device)
    for pair in gemma_pairs:
        logits, hidden = utils.patch_every_head(model, pair["clean_ids"], pair["corrupt_ids"])
        gemma_diffs["fp32" if bits == 32 else "bf16"].append(logits[:, pair["first"]].double() - logits[:, pair["second"]].double())
        if bits == 16:
            gemma_logits += logits[0, [pair["first"], pair["second"]]].tolist()
            gemma_diffs["fp32 readout"].append(precise_logit_diff(hidden, model.lm_head.weight.detach(), pair["first"], pair["second"]))
    del model, logits, hidden
    utils.free_gpu()
gemma_effects = {name: head_effects(t.stack(diffs)) for name, diffs in gemma_diffs.items()}


def net_fall(rows: slice) -> float:
    lost = {}
    for name in ("bf16", "fp32 readout"):
        errors = sign_errors(gemma_effects["fp32"][rows], gemma_effects[name][rows])
        lost[name] = errors["zero"] + errors["flipped"]
    return 1 - lost["fp32 readout"] / lost["bf16"]


q2 = net_fall(slice(None))
q2_chunks = per_chunk(lambda lo, hi: net_fall(slice(lo, hi)))

# Q3: fp16, bf16 and int8 against fp32
model = AutoModelForCausalLM.from_pretrained(utils.MODEL_ID, revision=utils.MODEL_REVISION, dtype=t.float16, device_map={"": device}).eval()
_, fp16_logits = utils.run_gemma(model, set_a)
del model
utils.free_gpu()
predictions = {"A": fp16_logits.argmax(-1), "B": ladder[16]["predictions"], "C": ladder[8]["predictions"]}
del fp16_logits


def agreement(letter_: str, lo: int, hi: int) -> float:
    return (predictions[letter_][lo:hi] == ref_predictions[lo:hi])[mask_a[lo:hi]].float().mean().item()


q3 = {name: agreement(name, 0, 16) for name in "ABC"}
q3_chunks = {name: per_chunk(lambda lo, hi: agreement(name, lo, hi)) for name in "ABC"}

# Q4: the layer-7 SAE
sae7 = utils.load_sae(7, device)
ref_features7 = utils.sae_features(sae7, ref_states[7][mask_a])
features7 = utils.sae_features(sae7, ladder[4]["states"][7][mask_a])
per_window = mask_a.sum(1)[0].item()
q4 = feature_agreement(ref_features7, features7, K)["overlap"]
q4_chunks = per_chunk(lambda lo, hi: feature_agreement(ref_features7[lo * per_window : hi * per_window], features7[lo * per_window : hi * per_window], K)["overlap"])

# Q5: fp32, one prompt alone and inside a batch of 8
model = load_quantized(utils.MODEL_ID, utils.MODEL_REVISION, 32, device)
q5_runs = []
for row in range(3):
    with t.no_grad():
        alone = model(input_ids=set_a[row : row + 1].to(device)).logits[0].float()
        in_batch = model(input_ids=set_a[:8].to(device)).logits[row].float()
    q5_runs.append((alone - in_batch).abs().max().item())
del model
utils.free_gpu()
q5 = float(np.mean(q5_runs))

print(f"Q1: estimated KV cache, 4,096 tokens, batch 8: {q1:.3f} GB")
gemma_lost = {name: gemma_effects[name].sign() != gemma_effects["fp32"].sign() for name in ("bf16", "fp32 readout")}
recovered, newly_lost = int((gemma_lost["bf16"] & ~gemma_lost["fp32 readout"]).sum()), int((gemma_lost["fp32 readout"] & ~gemma_lost["bf16"]).sum())
print(f"Q2: Gemma, net fall in lost effects with the fp32 readout: {q2:.3f}   thirds: {np.round(q2_chunks, 3).tolist()}")
print(f"    lost {int(gemma_lost['bf16'].sum())} with the raw logits, {int(gemma_lost['fp32 readout'].sum())} with the fp32 readout: {recovered} recovered, {newly_lost} newly lost")
for name in ("bf16", "fp32 readout"):
    errors = sign_errors(gemma_effects["fp32"], gemma_effects[name])
    print(f"    {name:18s} exactly 0 {errors['zero']:.3f}, wrong sign {errors['flipped']:.3f}, largest effect lost {errors['largest']:.3f}")
spacing = 0.125  # of bf16 numbers between 16 and 32, where the larger of Gemma's logits lie
above = gemma_effects["bf16"].abs() > spacing
gemma_wrong = gemma_effects["bf16"].sign() * gemma_effects["fp32"].sign() < 0
print(f"    the names' raw logits without a patch lie between {min(gemma_logits):.1f} and {max(gemma_logits):.1f}")
print(f"    bf16 effects larger than the spacing ({spacing}): {int(above.sum())} of {above.numel()}, {int((above & gemma_wrong).sum())} of them with the wrong sign")
print("    " + pd.DataFrame({name: floor_rule(gemma_effects["fp32"], gemma_effects[name]) for name in ("bf16", "fp32 readout")}).T.to_string().replace("\n", "\n    "))
print("Q3: same next token as fp32, set A: " + ", ".join(f"{k} {v:.3f}" for k, v in q3.items()))
for name in "ABC":
    print(f"    {name} on three thirds of the windows: {np.round(q3_chunks[name], 3).tolist()}")
print(
    f"Q4: layer-7 overlap, 4-bit against fp32: {q4:.3f}   thirds: {np.round(q4_chunks, 3).tolist()}   "
    f"(layer 13: {ladder[4]['overlap']:.3f}; relative error at layer 13: {ladder[4]['error'][utils.LAYER]:.3f}, "
    f"at layer 7: {ladder[4]['error'][7]:.3f})"
)
print(f"Q5: fp32 alone against batch of 8, prompts 0 to 2: {[f'{x:.2g}' for x in q5_runs]}   mean {q5:.2g}")
utils.plot_quiz_runs(
    {"Q1\nKV cache\n(GB)": q1, "Q2\nnet fall in\nlost effects": q2, "Q3 A\nfp16": q3["A"], "Q3 B\nbf16": q3["B"], "Q3 C\nint8": q3["C"], "Q4\nlayer 7\noverlap": q4},
    "The quiz runs (Q5 is a logit difference: see above)", "GB (Q1), or a share",
)

# the written key must still be what these runs produce
assert letter(q1, [0.05, 0.12, 0.20, 0.40]) == quiz.questions["Q1"].key, "Q1 key has drifted"
assert letter(q2, [0.05, 0.4, 0.65, 0.9]) == quiz.questions["Q2"].key, "Q2 key has drifted"
ranking = Ranking.from_values(q3, eps=0.04)
assert ranking.grade(quiz.questions["Q3"].key_text)[0] == ranking.out_of, "Q3 key has drifted"
for i in range(3):
    chunk_ranking = Ranking.from_values({name: q3_chunks[name][i] for name in "ABC"}, eps=0.04)
    assert chunk_ranking.grade(quiz.questions["Q3"].key_text)[0] == chunk_ranking.out_of, f"Q3 key is not stable on third {i}"
assert letter(q4, [0.5, 0.6, 0.7, 0.8]) == quiz.questions["Q4"].key, "Q4 key has drifted"
assert letter(q5, [1e-6, 1e-5, 1e-3, 0.1]) == quiz.questions["Q5"].key, "Q5 key has drifted"
print("The written key matches these runs.")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/quiz_runs.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Q1: estimated KV cache, 4,096 tokens, batch 8: 0.226 GB
Q2: Gemma, net fall in lost effects with the fp32 readout: 0.162   thirds: [0.086, 0.281, 0.128]
    lost 377 with the raw logits, 316 with the fp32 readout: 111 recovered, 50 newly lost
    bf16               exactly 0 0.074, wrong sign 0.153, largest effect lost 0.225
    fp32 readout       exactly 0 0.000, wrong sign 0.190, largest effect lost 0.295
    the names' raw logits without a patch lie between 2.8 and 24.5
    bf16 effects larger than the spacing (0.125): 920 of 1664, 50 of them with the wrong sign
                        floor (logits)              reported  reported: wrong sign right sign: held back worst choice
    bf16          0.369 [0.244, 0.483]  0.271 [0.212, 0.392]  0.006 [0.000, 0.021]  0.652 [0.505, 0.727]    22 of 630
    fp32 readout  0.366 [0.215, 0.517]  0.276 [0.197, 0.401]  0.005 [0.000, 0.019]  0.662 [0.514, 0.756]    17 of 613
Q3: same next token as fp32, set A: A 0.998, B 0.982, C 0.920
    A on three thirds of the windows: [0.997, 1.0, 0.997]
    B on three thirds of the windows: [0.987, 0.977, 0.981]
    C on three thirds of the windows: [0.919, 0.919, 0.923]
Q4: layer-7 overlap, 4-bit against fp32: 0.854   thirds: [0.848, 0.86, 0.854]   (layer 13: 0.793; relative error at layer 13: 0.071, at layer 7: 0.073)
Q5: fp32 alone against batch of 8, prompts 0 to 2: ['6.3e-05', '0.00028', '6.8e-05']   mean 0.00014
The written key matches these runs.</pre>
</details>

<details>
<summary>Help - how should I read this figure?</summary>

Q1 shows the estimated KV cache for eight prompts of 4,096 tokens (0.226 GB). Q2 is the net fall in the number of Gemma's lost patching effects with an fp32 readout (0.162). Q3 shows the share of positions with the same next token as fp32 for fp16, bf16 and int8 (0.998, 0.982, 0.920), and Q4 the top-20 overlap at layer 7 (0.854). Q5, a logit difference of about 1.4e-4, isn't in the figure.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# ☆ Bonus
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## A model-internals dashboard with nnsight (GPU)

You now have a way to measure what a model needs and what a precision change does. The last thing a local setup should give you is a way to *look inside*. [nnsight](https://nnsight.net) wraps a Hugging Face model so that you can read any module's input or output during a run: [1.3.2] teaches it.
Here we use it to build one interactive figure for a prompt of your choice: how large the residual stream is at every layer and token (left), and how spread out each attention head's weights are at every layer (right), measured by
their **entropy** $-\sum_s a_s \ln a_s$ averaged over the query positions (a head that always looks at one token has an entropy of 0; one that looks evenly at $n$ tokens has $\ln n$).

nnsight needs the model's attention weights to read them, so we load Gemma with `attn_implementation="eager"`, which computes and returns them. (The default fused kernel never builds the weights.) Hover over the figure for the values.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

import plotly.graph_objects as go
from nnsight import LanguageModel
from plotly.subplots import make_subplots

dash_prompt = "The capital of France is Paris, and the capital of Japan is Tokyo. The Eiffel Tower is in"
nn_model = LanguageModel(utils.MODEL_ID, revision=utils.MODEL_REVISION, device_map={"": device}, dtype=t.bfloat16, attn_implementation="eager")
n_layers = len(nn_model.model.layers)
residuals, attentions = [], []
with nn_model.trace(dash_prompt):
    for layer in range(n_layers):  # modules must be read in the order the model runs them
        attentions.append(nn_model.model.layers[layer].self_attn.output.save())
        residuals.append(nn_model.model.layers[layer].output.save())
norms = t.stack([r[0].detach().float().norm(dim=-1).cpu() for r in residuals])  # (layer, token)
weights = t.stack([a[1][0].detach().float().cpu() for a in attentions])  # (layer, head, query, key)
entropy = -(weights * (weights + 1e-12).log()).sum(-1)[..., 1:].mean(-1)  # (layer, head), averaged over queries after the first
dash_tokens = [tokenizer.decode(i) for i in tokenizer(dash_prompt)["input_ids"]]

fig = make_subplots(rows=1, cols=2, subplot_titles=("log10 residual-stream norm", "attention entropy (nats)"), column_widths=[0.65, 0.35])
fig.add_trace(go.Heatmap(z=norms.log10().numpy(), x=dash_tokens, y=list(range(n_layers)), colorscale="Viridis", colorbar=dict(x=0.62, title="log10")), row=1, col=1)
fig.add_trace(go.Heatmap(z=entropy.numpy(), x=[f"head {h}" for h in range(entropy.shape[1])], y=list(range(n_layers)), colorscale="Magma", colorbar=dict(title="nats")), row=1, col=2)
fig.update_yaxes(title_text="layer", autorange="reversed")
fig.update_layout(height=520, width=1000, title=f"Gemma 3 1B on {len(dash_tokens)} tokens: the residual stream and its attention heads")
fig.show()
print(f"residual norm at the first token (the beginning-of-sequence token): {norms[:, 0].mean():.0f}; at the other tokens: {norms[:, 1:].mean():.0f}")
print(f"attention entropy: lowest {entropy.min():.2f}, highest {entropy.max():.2f} (a head spread evenly over all {len(dash_tokens)} tokens would have {np.log(len(dash_tokens)):.2f})")
del nn_model, residuals, attentions
utils.free_gpu()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">residual norm at the first token (the beginning-of-sequence token): 38519; at the other tokens: 6033
attention entropy: lowest 0.39, highest 1.92 (a head spread evenly over all 21 tokens would have 3.04)</pre>
</details>

<details>
<summary>Help - how should I interpret this?</summary>

The first token (the beginning-of-sequence token) has a residual stream much larger than the others': a mean norm of 38,519 over the layers against 6,033 for the rest, which is why every measurement in this lesson leaves it out.
Attention entropies run from 0.39 to 1.92 nats; a head spread evenly over this prompt's 21 tokens would have 3.04, so every head is concentrated on a few tokens on average.
Which layers and heads are the most concentrated is in the figure, and it changes with the prompt.

</details>

Change `dash_prompt` to a longer text, or to one in code, and see which layers and heads change. A head of low entropy that looks at one token is a candidate for the kind of head [1.2] and [1.4.1] study.

## Why 27B in bf16 doesn't fit

Your estimator needs no model, only a config. Here is Gemma 3 27B (the text part of it) at the precisions of this lesson, on a 24 GB GPU, reading one prompt of 8,192 tokens.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

total_27b = count_parameters(utils.GEMMA_3_27B)["total"]
rows = []
for bits, compute_bytes in [(16, 2), (8, 2), (4, 2)]:
    budget = estimate_inference_memory(utils.GEMMA_3_27B, 8192, 1, bits, compute_bytes, mask_bytes=4)
    rows.append({"precision": utils.PRECISION_NAMES[bits], **{k: round(v, 1) for k, v in budget.items()}, "fits in 24 GB": budget["total"] <= 24})
print(f"Gemma 3 27B text model: {total_27b / 1e9:.1f} billion parameters")
display(pd.DataFrame(rows).set_index("precision"))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details>
<summary>Expected output</summary>

<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">Gemma 3 27B text model: 27.0 billion parameters
             weights  kv_cache  activations  total  fits in 24 GB
precision                                                        
bf16            54.0       1.1          1.3   56.5          False
int8            28.4       1.1          1.3   30.9          False
4-bit (nf4)     17.2       1.1          1.3   19.7           True</pre>
</details>

In bf16 the weights alone need 54.0 GB, more than twice the card's capacity. The four-bit estimate of 19.7 GB is below 24 GB. We'd still need to measure the actual peak to confirm it fits and repeat Part 4 on the larger model to know how much its features change.

## What this lesson doesn't show

- **One model and one kind of text.** Our main comparison used Gemma 3 1B, the layer-13 Gemma Scope SAE and 992 positions of web text. The quiz also tried a layer-7 SAE. Other models, layers or texts may give different results.
- **Two quantization methods.** We used bitsandbytes int8 and explicitly selected NF4 with bf16 computation for four bits. We didn't compare GPTQ, AWQ or FP8. The int8 results include a cast from bf16 to fp16 inside the matrix multiply, so we can't isolate the effect of rounding the weights.
- **Overlap is not meaning.** A feature that stays in the top 20 may have moved, and one that left may still be there at rank 21. We measured the overlap and the correlation of features, not whether steering with a feature still does the same thing in the quantized model. That is the test that would matter, and [6.2] has the tools for it.
- **The memory numbers are for this setup.** They depend on the library version, the attention kernel, the GPU and `logits_to_keep=1`. With the logits of every position, a 2,048-token prompt needs more than 1 GB more. Re-measure before you rely on one.
- **Rounding, on one kind of experiment.** We patched whole attention heads in two models, on 16 pairs of prompts about names, and read one logit difference.
  How many effects rounding hides depends on how small they are, and we tested the floor only on these same 16 pairs.
  Another task, another part of the model or a larger model needs its own check in fp32. We also patched in batches of one shape: comparing runs of different batch sizes adds the gap from Part 3.
- **Determinism is a claim about one GPU.** The batch-size gap in Part 3 is what we saw on this GPU with its kernels; other GPUs may pick other kernels.

## Open questions

Does the 4-bit model's drift concentrate in a few layers or grow evenly? (Your curve says something, but look at where it kinks.) Which features does 4-bit lose first: the rare ones, or the strong ones? Does quantizing only the MLPs and not the attention change the answer?
How would you build a test that tells a feature that moved from one that vanished?

## Further reading

- [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339): why outlier features need special care in int8.
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314): the NormalFloat (nf4) data type and double quantization.
- [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786): the sliding-window attention and the architecture of the models we ran.
- [PyTorch: reproducibility](https://pytorch.org/docs/stable/notes/randomness.html): seeds, deterministic algorithms and what they cost.
- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/): why a prompt's answer depends on the batch it's in.
- [bitsandbytes documentation](https://huggingface.co/docs/bitsandbytes) covers the quantization settings we used.
'''
