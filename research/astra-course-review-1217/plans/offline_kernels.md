# Hub kernels and offline learners (transformers 5.27.1, kernels 0.19.1)

Checked 2026-12-26 on the `design` checkout (8bdff6f27). `T/` = `site-packages/transformers`, `K/` = `site-packages/kernels/_internals`.

## Verdict

The builder is right about `.train()` and wrong about the forward pass. There are two triggers, and seven extension lessons hit one: **1.6, 9.4, 9.7, 10.3, 15.1, 15.2, 15.3**. One line in the shared notebook config covers them all.

## How it works

- **Switched on:** `from_pretrained` sets `use_kernels=True` by default (`T/modeling_utils.py:4416-4424`), then swaps layers for the model's current device (`:4496`). Models built from a config are not concerned.
- **Trigger 1, loading straight onto the GPU:** `device_map=...`, including nnsight and bitsandbytes loads.
- **Trigger 2, the first `.train()` on the GPU:** a load to CPU finds no CPU kernels, and `.to("cuda")` or `.eval()` changes nothing. The mode change swaps again, now for CUDA (`T/modeling_utils.py:5093-5102`, `:4853-4855`).
- **Layers** (`T/integrations/hub_kernels.py:189-285`): rotary embedding (Llama, Qwen2/3, Mistral, Gemma) from `kernels-community/rotary`; RMSNorm from `liger-kernels`; GELU/SiLU from `activation`, which also catches GPT-2 and GPT-Neo; Qwen3.5's linear attention from `fla`. An error names only the first missing one.
- **Why it raises:** transformers asks for a fallback, but `kernels` catches only `FileNotFoundError` (`K/layer/layer.py:689-700`). Offline it raises `ValueError` (`K/_versions.py:78-83`).
- **Is a cached kernel enough?** Only with `HF_HUB_OFFLINE=1`. Without it, the publisher check needs the network (`K/hf_hub.py:129-145`).
- **Trap:** after the error, a second `.train()` passes silently, and the next `.eval()` raises again.

**Cleanest switch:** `USE_HUB_KERNELS=0` (`hub_kernels.py:66-67`), set before loading. Set between load and `.train()`, it raises too. Per load: `use_kernels=False`.

## Smallest fix

At the top of `infrastructure/extension/ipykernel_pipe_fix/kernel_config/etc/ipython/ipython_kernel_config.py`:

```python
import os

os.environ.setdefault("USE_HUB_KERNELS", "0")  # Hub kernels need the network
```

`uv sync` installs it, and every notebook started from `.venv` reads it, chapters 0-4 included. It does not reach `python solutions.py`, pytest, Colab or conda. The alternative is `use_kernels=False` at the 13 affected loads below (9.4 has it on `impl/434`).

Before adopting, rerun the seven lessons on a GPU: printed numbers and run times may change. I measured neither.

## Tests

1. `infrastructure/extension/focused_tests.py:81`: add `"KERNELS_CACHE": <empty temp dir>`. Models still come from the cache, kernels do not, so a GPU test that hits a trigger fails. Today this laptop hides the 15.x failures, because `activation` is cached.
2. New CPU test: start the `.venv` kernel as `tests/test_ipykernel_pipe_fix.py:157` does and assert `USE_HUB_KERNELS == "0"`. Then take toy models with `_kernels_device = torch.device("cuda")` and a patched `torch.cuda.get_device_capability`: `.train()` must work, and must raise with the variable set to `YES`. When that last check fails, upstream has fixed it.

## Ran and read

**Ran** (CPU, toy random models, CUDA faked by name): both triggers for Llama, Qwen2, Gemma3, GPT-Neo and Qwen3.5; forward harmless (all but Qwen3.5, whose toy failed for another reason); the trap; the cache cases; the variable; the config line in a real notebook kernel, from a scratch folder.
**Only read:** the lesson list, nnsight and bitsandbytes paths, chapters 0-4. No lesson ran, and nothing ran on a GPU.

## Lesson list

`M` = the lesson's master file, `U` = its `utils.py`.

### Affected

| Lesson | Model | Load | Trigger |
|---|---|---|---|
| 1.6 | Gemma-3-1B | M:535, 1261, 1390, 2297, 2426 (nnsight) | `device_map` |
| 9.4 | Qwen2.5-0.5B | U:126 | `.train()` M:551 |
| 9.7 | Qwen2.5-0.5B | U:90 | `.train()` M:613, 928, 1203 |
| 10.3 | Qwen3.5-4B | U:53 | `device_map` |
| 15.1 | GPT-Neo-125M | U:73 | `.train()` M:697 |
| 15.2 | TinyStories-1M (GPT-Neo) | U:64 | `.train()` M:613 |
| 15.3 | TinyStories-1M (GPT-Neo) | U:190; M:1606, 2825 | `.train()` M:1434; `device_map` |

### Probably affected

- 15.4 (Qwen2.5-0.5B, U:163): trains LoRA on the GPU but never calls `.train()`. It works as written and breaks for a learner who adds that line.

### Not affected: on the GPU, loaded to CPU first, never `.train()`

0.7 U:35 · 5.2 U:1136 · 5.9 M:797 (sentence-transformers, kernels off by default), 1222, 2199 · 6.2 U:107 · 6.5 M:1418, 1423 · 7.2 U:124 · 7.6 U:52 · 9.1 U:199 · 9.2 U:43 · 9.3 U:14 · 9.5 U:39 · 10.2 U:79, 103 · 11.1 U:115 · 11.5 M:3550 · 11.6 U:85 · 12.1 U:264 · 12.2 U:348 · 12.3 U:196, 225 · 12.4 U:362 · 12.5 U:211 · 12.6 U:228 · 12.7 U:185, 202 · 13.1 U:287 · 13.2 U:365, 377 · 13.3 U:36, 50 · 13.4 U:32, 46 · 13.5 U:206 · 14.2 U:126, 133 · 16.7 M:3863 · 19.2 U:83, 107, 115

### Not affected: TransformerLens copies the weights from a CPU load

0.6 U:30 · 5.1 M:2688 · 6.1 M:1350 · 6.3 M:549 · 6.4 M:1540 · 7.1 M:269, 3156 · 7.2 U:32 · 7.3 M:432 · 7.4 M:281 · 7.5 M:1782 · 7.6 U:31 · 8.1 M:298 · 8.2 M:257 · 8.3 M:226 · 8.4 M:2326 · 8.6 U:57 · 8.7 U:30 · 8.8 M:1477 · 9.6 U:34 · 11.6 U:49 · 12.3 M:423 · 15.5 M:719 · 16.6 M:855

### Not affected: CPU only

1.6 M:980 · 5.1 M:1660, 2573 · 5.3 M:1742 · 5.6 U:94 · 11.2 U:115, 479 · 11.3 M:1417 · 11.4 M:1229 · 11.5 M:1786 and `ccs_native.py:20` · 16.2 M:236

The other `.train()` calls (5.2, 5.5, 5.7, 5.8, 6.1, 6.4, 6.5, 12.1, 13.2, 14.1, 14.2, 16.5) are on the lessons' own small modules.

### Chapters 0-4 (upstream, not edited)

- Affected through `device_map="auto"`: 1.3.1 (M:352, 2142, 3013, 3372), 1.3.2 (M:294, 2791, 3201), 1.3.4 (M:331, 2991), 4.1 (M:358, 368), 4.3 (M:2310, 2534), 4.4 (M:416, 2942).
- Probably affected: the TRL part of 2.4.1 (M:4311, 4447), whose trainer calls `.train()` itself.
- I found no trigger in the others. The shared config line covers all of these.
