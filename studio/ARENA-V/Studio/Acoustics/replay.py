"""Optional local extraction. No network unless --download. Run in a new output directory."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.update(TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
import numpy as np
from bursts import CLIPS, FIELDS, HERE, N, PROMPTS, SR, load, sha, source

REV = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"
URL = f"https://huggingface.co/laion/clap-htsat-unfused/resolve/{REV}/"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def assets(cache, download=False):
    """Check all sizes and digests before touching the model or parsing any config."""
    with (HERE / "Assets.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        path = cache / row["file"]
        size = int(row["bytes"])
        if not path.exists() and download:
            import requests
            cache.mkdir(exist_ok=True, parents=True)
            with requests.get(URL + path.name, stream=True, timeout=(20,120)) as response:
                response.raise_for_status()
                with NamedTemporaryFile(dir=cache, delete=False) as temp:
                    for part in response.iter_content(2**19):
                        temp.write(part)
                        require(temp.tell() <= size, "Oversized download")
                tmp = Path(temp.name)
                try:
                    require(sha(tmp) == row["sha256"], f"Download mismatch {path.name}")
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
        require(path.is_file() and path.stat().st_size == size and sha(path) == row["sha256"],
                f"Missing or mismatched {path.name}. Use a fresh cache and --download.")


def models(cache):
    import torch
    import transformers
    from transformers import ClapConfig, ClapFeatureExtractor, ClapModel, RobertaTokenizerFast
    require(transformers.__version__ == "4.57.3", "Use the pinned Transformers version")
    require(tuple(int(k) for k in torch.__version__.split(".")[:2]) >= (2, 6), "Use current PyTorch")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(5519)
    config = ClapConfig.from_dict(json.loads((cache / "config.json").read_text()))
    config._attn_implementation = "eager"
    model = ClapModel(config)
    # This release has no safetensors file. Never fall back to unrestricted unpickling.
    state = torch.load(cache / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    del state
    model.eval().requires_grad_(False)
    require(not config.audio_config.enable_fusion and config.audio_config.projection_hidden_act == "relu",
            "Wrong architecture")
    processor = ClapFeatureExtractor(**json.loads((cache / "preprocessor_config.json").read_text()))
    require((processor.padding, processor.truncation, processor.sampling_rate, processor.nb_max_samples)
            == ("repeatpad", "rand_trunc", SR, 10 * SR), "Wrong processor")
    tokenizer = RobertaTokenizerFast.from_pretrained(str(cache), local_files_only=True)
    return model, processor, tokenizer


def features(processor, waveform, **kwargs):
    import torch
    require(waveform.dtype == np.float32 and 0 < waveform.size <= SR*10, "Invalid audio")
    inputs = processor(waveform, sampling_rate=SR, return_tensors="pt", **kwargs)
    require(set(inputs) == {"input_features","is_longer"} and not inputs["is_longer"].any(),
            "Length or metadata mismatch")
    require(inputs["input_features"].shape == (1,1,1001,64) and
            torch.isfinite(inputs["input_features"]).all(), "Bad input_features")
    return dict(inputs)


def fingerprint(inputs):
    h = hashlib.sha256()
    for key in ("input_features","is_longer"):
        array = inputs[key].contiguous().numpy()
        h.update(array.tobytes())
    return h.hexdigest()


def readout(layer, pooled, raw, direction):
    """Audit the pooled A→B chord, with independent reverse-mode and gate checks."""
    import torch
    import torch.nn.functional as F
    a, b = pooled
    v, w = raw
    p, q = layer.linear1, layer.linear2
    z0, z1 = p(a), p(b)
    dz = p.weight.double() @ (b-a).double()
    tangent = q.weight.double() @ ((z0 > 0) * dz)
    r, s = v.norm(), w.norm()
    j = direction @ tangent / r - (v @ direction) * (v @ tangent) / r**3
    x = a.detach().requires_grad_()
    score = F.normalize(layer(x).double(), dim=0) @ direction
    grad, = torch.autograd.grad(score, x)
    via_autograd = grad.double() @ (b-a).double()
    torch.testing.assert_close(j, via_autograd, atol=2e-7, rtol=2e-5)
    gate = q.weight.double() @ ((z1.relu()-z0.relu()).double() - (z0 > 0)*dz)
    torch.testing.assert_close(w-v, tangent+gate, atol=2e-6, rtol=1e-5)
    return dict(rA=r.item(), rB=s.item(), cosine_AB=((v @ w) / (r*s)).item(),
                d_dot_tangent=(direction @ tangent).item(), v_dot_tangent=(v @ tangent).item(),
                d_dot_gate=(direction @ gate).item(), autograd=via_autograd.item(),
                switches=int(((z0>0)!=(z1>0)).sum()))


def collect(model, processor, tokenizer):
    import torch
    import torch.nn.functional as F
    tokens = tokenizer(list(PROMPTS), padding=True, return_tensors="pt")
    text = F.normalize(model.get_text_features(**tokens).double(), dim=-1)
    direction = (text[1::2] - text[0::2]).mean(0)
    require(direction.norm() > 0, "Degenerate prompt contrast")
    scores, readouts, check = [], [], []
    for i in range(N):
        onset, duration, x, clips = source(i)
        energy = {k:float(w.astype(float) @ w) for k,w in clips.items()}
        peak = max(float(abs(w).max()) for w in clips.values())
        require(peak < 1 and all(np.isfinite(w).all() for w in clips.values()), "Invalid burst")
        np.testing.assert_allclose(np.array(list(energy.values()))/energy["A"], [1,2,1,1,2,2], rtol=2e-7)
        inputs = {k:features(processor,w) for k,w in clips.items()}
        hashes = {k+"_sha":fingerprint(inputs[k]) for k in "AB"}
        require(hashes["A_sha"] != hashes["B_sha"], "Unexpected collision")
        for key,w,target,options in (("x",x,"B",{}), ("tail1",np.r_[x,np.float32(0)],"A",{}),
                                   ("tail2",np.pad(x,(0,2)),"A",{}), ("pad",x,"A",{"padding":"pad"})):
            short = features(processor,w,**options)
            require(all(torch.equal(short[k],inputs[target][k]) for k in short), "Alias failed")
            hashes[key+"_sha"] = fingerprint(short)
            require(hashes[key+"_sha"] == hashes[target+"_sha"], "Byte mismatch")
        pooled, raw = [], []
        for k in CLIPS:
            h = model.audio_model(**inputs[k]).pooler_output[0]
            v = model.audio_projection(h).double()
            cos = text @ F.normalize(v, dim=0)
            if k in "AB":
                pooled.append(h)
                raw.append(v)
            if i == 0 and k in "AB":
                joint = model(**tokens, **inputs[k])
                ref = (joint.logits_per_audio[0] / model.logit_scale_a.exp()).double()
                torch.testing.assert_close(cos,ref,atol=2e-6,rtol=0.)
                check.append(float(abs(cos-ref).max()))
            scores.append(dict(source=i, clip=k, energy=energy[k], **dict(zip(FIELDS,cos.tolist(),strict=True))))
        stats = readout(model.audio_projection, pooled, raw, direction)
        readouts.append(dict(source=i, onset_ms=onset, duration_ms=duration, peak=peak, **stats, **hashes))
        if (i+1) % 8 == 0:
            print(f"Processed {i+1}/{N} sources", flush=True)
    return scores, readouts, {"direction_norm":direction.norm().item(), "max_joint_error":max(check),
        "logit_scale_audio":model.logit_scale_a.exp().item(), "joint_checks":len(check)}


def run(cache, output):
    import torch
    import transformers
    require(not output.exists(), "Use a fresh output directory")
    scores, readouts, summary = collect(*models(cache))
    output.mkdir(parents=True)
    for name,rows in [("Scores.csv",scores),("Readout.csv",readouts)]:
        with (output/name).open("w",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    info = dict(revision=REV, base_url=URL, model_license="Apache-2.0 (model card)",
                torch=torch.__version__, python=platform.python_version(), numpy=np.__version__,
                transformers=transformers.__version__, prompts=PROMPTS, sources=N, **summary,
                files={name:sha(output/name) for name in ("Scores.csv","Readout.csv")},
                provenance={name:sha(HERE/name) for name in ("Assets.csv","Design.md","bursts.py","replay.py")})
    (output/"Run.json").write_text(json.dumps(info,indent=2)+"\n")
    load(output)
    print("Validated",output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Separate local model directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for extraction")
    parser.add_argument("--download", action="store_true", help="Fetch absent, pinned assets only")
    opt = parser.parse_args()
    assets(opt.cache, opt.download)
    run(opt.cache, opt.output)
