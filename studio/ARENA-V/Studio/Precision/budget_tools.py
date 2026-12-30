"""Small offline GQA fixture and optional CUDA profiler for the Precision lab.

The large geometry is data only. No constructor here loads a checkpoint.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
from time import perf_counter

import torch
from torch import nn


@dataclass(frozen=True)
class Shape:
    layers: int
    queries: int
    kv: int
    head: int
    vocab: int

    def __post_init__(self):
        if min(vars(self).values()) <= 0 or self.queries % self.kv:
            raise ValueError("Positive dimensions and whole query groups required")

    @property
    def width(self):
        return self.queries * self.head


# OpenGVLab/InternVL3-8B revision 853e3a797a661694b1b8ece0cb72dc2b23e3dac9.
# The safetensors index gives serialized tensor bytes, not a memory profile.
INTERN = Shape(28, 28, 4, 128, 151_674)
SERIALIZED = 15_888_747_520
TINY = Shape(3, 6, 2, 8, 73)


class Block(nn.Module):
    """Explicit tiny grouped attention. Its dense map is for reference checks."""

    def __init__(self):
        super().__init__()
        s = TINY
        packed = (s.queries + 2*s.kv)*s.head
        self.norm = nn.LayerNorm(s.width)
        self.qkv = nn.Linear(s.width, packed)
        self.mix = nn.Linear(s.width, s.width)

    def forward(self, x, valid, traces=None, copy_kv=True):
        s = TINY
        b, n, _ = x.shape
        d, g, r = s.head, s.kv, s.queries // s.kv
        fused = self.qkv(self.norm(x))
        q, k, v = fused.split((s.width, g*d, g*d), dim=-1)
        q = q.view(b, n, g, r, d)
        k, v = (t.view(b, n, g, d) for t in (k, v))
        scores = torch.einsum("bngrd,bmgd->bgrnm", q, k) * d**-.5
        causal = torch.ones(n, n, device=x.device, dtype=torch.bool).tril()
        visible = (valid[:, :, None] & valid[:, None, :] & causal)[:, None, None]
        masked = scores.masked_fill(~visible, -torch.inf)
        safe = torch.where(visible.any(-1, keepdim=True), masked, 0.)
        probs = safe.softmax(-1).masked_fill(~visible, 0.)
        values = torch.einsum("bgrnm,bmgd->bngrd", probs, v)
        out = (x + self.mix(values.reshape(b, n, s.width))).masked_fill(~valid[..., None], 0.)
        if traces is not None:
            for t in (k, v):
                saved = t.detach()
                if copy_kv:
                    saved = saved.clone(memory_format=torch.contiguous_format)
                traces["kv"].append(saved)
            traces["maps"].append(probs.detach().view(b, s.queries, n, n))
            traces["residual"].append(out.detach())
        return out


class Toy(nn.Module):
    """Untrained causal reader of already embedded visual and text tokens."""

    def __init__(self):
        super().__init__()
        self.inlet = nn.Linear(TINY.width, TINY.width)
        self.blocks = nn.ModuleList(Block() for _ in range(TINY.layers))
        self.norm = nn.LayerNorm(TINY.width)
        self.head = nn.Linear(TINY.width, TINY.vocab)

    def hidden(self, x, valid, traces=None, copy_kv=True):
        if traces is not None:
            if traces:
                raise ValueError("Start a fresh trace dictionary")
            traces.update(kv=[], maps=[], residual=[])
        y = self.inlet(x)
        for block in self.blocks:
            y = block(y, valid, traces, copy_kv)
        return self.norm(y)

    def forward(self, x, valid, traces=None, copy_kv=True):
        return self.head(self.hidden(x, valid, traces, copy_kv))


def fixture():
    """Three rows with mixed padding and one changed image token per row."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2027)
        reader = Toy().double().eval().requires_grad_(False)
        x = torch.randn(3, 13, TINY.width, dtype=torch.float64)
        where = torch.tensor([2, 6, 4])
        donor = x.clone()
        donor[torch.arange(3), where] = torch.randn(3, TINY.width, dtype=x.dtype)
    t = torch.arange(13)
    valid = torch.stack([t < 9, t >= 4, (1 <= t) & (t < 12)])
    ids = torch.tensor([[0, 72], [18, 19], [54, 2]])
    return reader, x, donor, valid, where, ids


@contextmanager
def replace_at(module, pos, rows):
    """Patch one token per example in a tensor-returning module. Inference only."""
    def edit(_mod, _args, out):
        if out.ndim != 3 or rows.shape != (out.shape[0], out.shape[-1]):
            raise ValueError("Expected output [B,N,D] and donor rows [B,D]")
        if (pos.shape != (out.shape[0],) or pos.dtype != torch.long
                or (pos < 0).any() or (pos >= out.shape[1]).any()):
            raise ValueError("Check patch positions")
        patched = out.clone()
        patched[torch.arange(len(out), device=out.device), pos.to(out.device)] = rows.to(out)
        return patched

    handle = module.register_forward_hook(edit)
    try:
        yield
    finally:
        handle.remove()


def profile_cuda(run, device="cuda:0", warmup=2, repeats=5):
    """Measure a complete callable after warmup. Outputs are immediately dropped.

    The caller chooses inference/gradient mode and cleans up hooks. Run in an
    isolated process since peak counters belong to the device allocator.
    """
    if warmup < 1 or repeats < 1:
        raise ValueError("Need at least one warmup and one timed call")
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The optional profile requires an available CUDA device")
    gpu = torch.cuda
    with gpu.device(dev):
        try:
            for _ in range(warmup):
                run()
            gpu.synchronize(dev)
            free, total = gpu.mem_get_info(dev)
            base_a, base_r = gpu.memory_allocated(dev), gpu.memory_reserved(dev)
            gpu.reset_peak_memory_stats(dev)
            start = perf_counter()
            for _ in range(repeats):
                run()
            gpu.synchronize(dev)
            elapsed = perf_counter() - start
            peak_a, peak_r = gpu.max_memory_allocated(dev), gpu.max_memory_reserved(dev)
            return dict(
                device=gpu.get_device_name(dev), capability=gpu.get_device_capability(dev),
                torch=str(torch.__version__), build_cuda=torch.version.cuda,
                arch_list=gpu.get_arch_list(), repeats=repeats, warmup=warmup,
                warm_free=free, total=total,
                baseline_allocated=base_a, baseline_reserved=base_r,
                peak_allocated=peak_a, peak_reserved=peak_r,
                end_allocated=gpu.memory_allocated(dev), end_reserved=gpu.memory_reserved(dev),
                peak_above_baseline=peak_a-base_a, mean_wall_ms=1_000*elapsed/repeats,
            )
        except torch.cuda.OutOfMemoryError as exc:
            exc.add_note(
                f"PyTorch allocated={gpu.memory_allocated(dev)} bytes, "
                f"reserved={gpu.memory_reserved(dev)} bytes on {dev}. "
                "Record the failed shape and retry a smaller run in a fresh process."
            )
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Opt in to a tiny CUDA smoke profile")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    net, x, _, valid, _, _ = fixture()
    with torch.inference_mode():
        if not args.cuda:
            traces = {}
            y = net(x, valid, traces)
            print("CPU reference · shape", tuple(y.shape), "· logits bytes", y.nbytes)
            for name, tensors in traces.items():
                print(name, sum(t.untyped_storage().nbytes() for t in tensors), "bytes")
            return
        dev = torch.device(args.device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable. Leave off --cuda to run the CPU check.")
        net, x, valid = net.float().to(dev), x.float().to(dev), valid.to(dev)
        print(json.dumps(profile_cuda(lambda: net(x, valid), dev), indent=2))


if __name__ == "__main__":
    main()
