"""Profile real single-site CLIP edits on CPU or an explicitly selected CUDA device."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

from budget_tools import profile_cuda
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Microscope import block as clip

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def packed(x, donor, weights, probe, chunk):
    """Return one isolated baseline and [scene, site, baseline/edited] scores.

    The first member of every packed group is an unmodified recipient.
    Every other member gets exactly one donor row. The edit never accumulates.
    """
    batch, positions, width = x.shape
    if not 1 <= chunk <= positions or x.shape != donor.shape:
        raise ValueError("Check patch batch size and shape")
    scores = x.new_empty(batch, positions, 2)
    baseline = clip.margin(x, weights, probe)
    for start in range(0, positions, chunk):
        stop = min(start + chunk, positions)
        site = torch.arange(start, stop, device=x.device)
        group = torch.arange(1, 1 + len(site), device=x.device)
        z = x[:, None].expand(batch, 1 + len(site), positions, width).clone()
        z[:, group, site] = donor[:, site]
        margins = clip.margin(z, weights, probe[:, None])
        scores[:, start:stop, 0] = margins[:, :1]
        scores[:, start:stop, 1] = margins[:, 1:]
        del z, margins
    return baseline, scores


def compare(reference, baseline, packed_scores, labels):
    """Compare effects, keeping the strong reference subset fixed."""
    reference = reference.double().cpu()
    scores = packed_scores.double().cpu()
    baseline = baseline.double().cpu()
    if not all(torch.isfinite(t).all() for t in (reference, scores, baseline)):
        raise ValueError("Nonfinite score. Discard this timing and investigate.")
    candidate = scores[..., 1] - scores[..., 0]
    separate = scores[..., 1] - baseline[:, None]
    drift = (candidate-reference).abs()
    strong = reference.abs() > .25
    changed = reference.sign() != candidate.sign()
    winners = []
    for i, (name, foil) in enumerate(labels):
        j = reference[i].abs().argmax().item()
        winners.append(dict(
            scene=name, foil=foil, reference_site=j,
            measured_site=candidate[i].abs().argmax().item(),
            reference_effect=reference[i, j].item(),
            measured_at_reference_site=candidate[i, j].item(),
        ))
    return dict(
        sites=reference.numel(),
        max_abs_effect_error=drift.max().item(),
        max_unedited_batch_shift=(scores[..., 0]-baseline[:, None]).abs().max().item(),
        signs_changed_by_baseline=(candidate.sign() != separate.sign()).sum().item(),
        separate_baseline_sign_changes=(reference.sign() != separate.sign()).sum().item(),
        reference_zeros=(reference == 0).sum().item(),
        measured_zeros=(candidate == 0).sum().item(),
        strict_flips=((reference*candidate) < 0).sum().item(),
        sign_changes_including_zeros=changed.sum().item(),
        strong_reference_count=strong.sum().item(),
        strong_reference_sign_changes=(changed & strong).sum().item(),
        changed_threshold_membership=(strong != (candidate.abs() > .25)).sum().item(),
        winners=winners,
    )


@torch.inference_mode()
def pilot(device="cpu", dtype="fp32", scenes=2, chunk=5, repeats=2):
    if not (1 <= scenes <= 8 and 1 <= chunk <= 50 and repeats >= 1):
        raise ValueError("Use 1–8 scenes, 1–50 edits per chunk and at least one repeat.")
    dev = torch.device(device)
    if dev.type not in ("cpu", "cuda"):
        raise ValueError("Select cpu or cuda with an optional device index")
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Try --device cpu or check your installation.")
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(dev):
            if dtype == "bf16" and not torch.cuda.is_bf16_supported():
                raise RuntimeError("This device and build do not support BF16.")

    w, cut, text, scale, names = clip.load(dtype=torch.float32)
    y, x = cut[:2, :scenes]
    # Build all eight text contrasts before taking a subset. The foil stays fixed.
    p = clip.probes(text, scale)[:scenes]
    labels = [(name, names[(i+1) % len(names)]) for i, name in enumerate(names[:scenes])]
    reference = clip.singleton(x, y, w, p)
    cast = lambda t: t.to(device=dev, dtype=DTYPES[dtype])
    wt = {k: cast(v) for k, v in w.items()}
    recipient, donor, probe = map(cast, (x, y, p))

    def step():
        return packed(recipient, donor, wt, probe, chunk)

    if dev.type == "cuda":
        timing = profile_cuda(step, device=dev, warmup=1, repeats=repeats)
    else:
        step()
        start = perf_counter()
        for _ in range(repeats):
            step()
        timing = dict(device="cpu", torch=str(torch.__version__), threads=torch.get_num_threads(),
                      repeats=repeats, warmup=1, mean_wall_ms=1000*(perf_counter()-start)/repeats)
    baseline, scores = step()
    return dict(
        requested_device=str(dev), tensor_dtype=dtype,
        fp32_matmul_setting=torch.get_float32_matmul_precision(),
        scenes=scenes, chunk=chunk,
        largest_group_input_bytes=scenes*(1+chunk)*50*768*recipient.element_size(),
        timing=timing, versus_cpu_fp32=compare(reference, baseline, scores, labels),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--dtype", choices=list(DTYPES), default="fp32")
    parser.add_argument("--scenes", type=int, default=2, choices=range(1, 9))
    parser.add_argument("--chunk", type=int, default=5, help="1–50 edits per scene in one forward")
    parser.add_argument("--repeats", type=int, default=2)
    torch.set_num_threads(1)
    print(json.dumps(pilot(**vars(parser.parse_args())), indent=2, allow_nan=False))
