# Can one patch fill the GPU?

[Exercise](01-Budget.ipynb) · [Worked notebook](01-Budget-solutions.ipynb) · [Fixture and profiler](budget_tools.py) · [Independent checks](test_budget.py)

**55–85 minutes.** You want one position from an image and the logits of two possible answers. What else has to stay alive? Forecast the bill, inspect real tensor storage and reproduce an intervention with bounded output memory. Use the [Studio environment](../requirements.txt). The default path is offline and uses one CPU thread.

```bash
python budget_tools.py
python test_budget.py
```

Run these in `Studio/Precision`. The decoder is a tiny untrained grouping of attention heads over already embedded tokens. The independent test expands the shared heads, removes padding and compares PyTorch causal attention against the grouped implementation. There is also a test of profiler bookkeeping with simulated CUDA calls. **No laptop or GPU benchmark was performed.**

**Try a real block.** First [prepare the CLIP block](../Microscope/README.md#prepare-the-block) using the pinned local checkpoint. In [the 15-minute CLIP pilot](Pilot.md), pack single-site interventions into small batches and compare signed effects to a CPU reference. Check whether switching only the unedited control changes a conclusion. The optional CUDA path measures actual peak allocation and reservation.

## What goes into the estimate

The reference is [OpenGVLab InternVL3-8B](https://huggingface.co/OpenGVLab/InternVL3-8B/tree/853e3a797a661694b1b8ece0cb72dc2b23e3dac9) at a pinned revision. These links document the shape assumptions. The lab runs without fetching them.

- [Configuration](https://huggingface.co/OpenGVLab/InternVL3-8B/blob/853e3a797a661694b1b8ece0cb72dc2b23e3dac9/config.json) gives width 3,584, 28 decoder layers, 28 query heads, four KV heads, vocabulary 151,674 and `use_cache=false`. The KV estimate prices deliberately enabling a compact cache. Its physical layout depends on the implementation.
- [Image loader](https://huggingface.co/OpenGVLab/InternVL3-8B/blob/853e3a797a661694b1b8ece0cb72dc2b23e3dac9/README.md) shows `dynamic_preprocess` and the thumbnail rule. [Model code](https://huggingface.co/OpenGVLab/InternVL3-8B/blob/853e3a797a661694b1b8ece0cb72dc2b23e3dac9/modeling_internvl_chat.py#L52) gives the 256-position conversion. Count each image separately. Before a real run log the final input length, actual grid and positions of image placeholders. A processor can choose fewer than the maximum tiles.
- [Weight index](https://huggingface.co/OpenGVLab/InternVL3-8B/blob/853e3a797a661694b1b8ece0cb72dc2b23e3dac9/model.safetensors.index.json) lists 15,888,747,520 serialized tensor bytes. Loaded weights, quantization metadata, transient casts, vision buffers and workspaces require separate accounting.

**Measured CPU check.** For three padded rows of length 13 in FP64, the toy saves 29,952 bytes of compact K and V. Views retain 74,880 bytes because they share the packed projection. One independent donor row per example costs 1,152 bytes. These are storage sizes. A process peak includes more than these retained objects.

## A practical CUDA cycle for a 24 GB laptop

1. Install a [PyTorch build](https://pytorch.org/get-started/locally/) compatible with your GPU and driver. Check device capability and the build’s architecture list. Run `python budget_tools.py --cuda` for a tiny FP32 forward. Successful execution covers that path alone.
2. Profile the complete donor and recipient pass. In a worked notebook kernel after exercise 5 the following example measures only the toy. Keep a clean CPU reference. For a real model replace the fixture, adapt to its module outputs and check whether attention requests change the backend.
3. Start with one image, one content tile, batch one and one site. Increase one dimension at a time. Compare against a dense reference where feasible. Record signed margins, absolute differences and flips near zero. Warm up each new shape. A provisional 18 GiB allocated ceiling leaves nominal headroom. Stop earlier if available memory, stability or numerical agreement deteriorates.

```python
from copy import deepcopy
dev = torch.device('cuda:0')
gpu_net = deepcopy(net).float().to(dev)
args = [t.to(device=dev, dtype=torch.float32 if t.is_floating_point() else t.dtype)
        for t in (x, donor, valid, site, ids)]

def run_pair():
    return paired(gpu_net, *args, gpu_net.inlet, 17)

report = bt.profile_cuda(run_pair, device=dev, warmup=2, repeats=5)
print(report)
for actual, expected in zip(run_pair(), full_donor, strict=True):
    print('maximum absolute difference', (actual.cpu().double()-expected).abs().max().item())
```

Use an isolated process. Resetting peaks changes the device’s allocator counters for that process. The helper synchronizes before and after the timing window, drops each returned object and reports mean wall time including Python, copies and device work. Cold model loading is outside this window. Measure it separately. The profiler leaves gradient mode to the caller. To profile training include the backward, optimizer step and gradient clearing.

| Symptom | First check |
|---|---|
| Out of memory before the first score | Inspect actual tiling, padding, precision, model-loading copies, simultaneous models and free device memory. Compare one short prompt with attention outputs disabled. |
| Peak jumps with resolution | Check whether attention maps, all-token logits, an expanded KV tensor or a full residual clone was materialized. Verify the backend after adding instrumentation. |
| Allocated bytes grow across repeated pairs | Inspect hooks, list references, notebook output history, graph retention and failed-run tracebacks. Release references and repeat in a fresh process. |
| Reserved stays high after live bytes fall | Cached blocks can remain available for reuse. Never add reserved to allocated. Inspect `torch.cuda.memory_summary()` before diagnosing fragmentation. `empty_cache()` cannot free a live tensor. |
| A decision changes under reduced precision | Replay identical tokens and exact sites, compare raw margins and hold the attention backend fixed where possible. Retain the disagreement as evidence. |

For a deeper investigation read [PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-memory-management), [memory snapshots and non-PyTorch allocations](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html) and [checkpoint semantics](https://docs.pytorch.org/docs/stable/checkpoint.html). Return to [Zero 06](../Zero/06-Rotary.ipynb) to differentiate through a shared KV head.
