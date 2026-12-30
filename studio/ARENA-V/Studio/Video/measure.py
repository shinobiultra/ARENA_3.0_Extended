"""Optional replay of the frozen VideoMAE experiment. No remote code, no automatic downloads."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.request import urlopen

import numpy as np
import motion

REPO = "MCG-NJU/videomae-small-finetuned-ssv2"
REVISION = "55947f6dd36aaeff50bcc796a2d93d8e3c0246ad"
ASSETS = {
    "README.md": "6a99bfeadd37b50379bae569e05b07ea6c94463a7ca464b8f159b9bcf435ca3e",
    "config.json": "b83c728afd6ae7e74e1914087ef9d9818acbec66fba0d312a194780d6c9eda71",
    "preprocessor_config.json": "c3aa722f22a7ff0d234d407862025fe47672f74f46f92c91f757f7a7354107c2",
    "pytorch_model.bin": "e3a1aa3caef3828c9c3bc3240f7d2023d037962c0952db6d702779d05bbe5e09",
}


def file_digest(path):
    h = sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def assets(directory, fetch=False):
    """Verify all bytes before loading. A mismatched file is never overwritten."""
    for name, expected in ASSETS.items():
        path = directory/name
        if not path.exists() and fetch:
            directory.mkdir(exist_ok=True, parents=True)
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
            with tempfile.TemporaryFile() as tmp:
                h = sha256()
                with urlopen(url, timeout=180) as src:
                    while chunk := src.read(1048576):
                        tmp.write(chunk)
                        h.update(chunk)
                if h.hexdigest() != expected:
                    raise ValueError(f"Unrecognized download for {name}")
                tmp.seek(0)
                with path.open("xb") as dst:
                    while chunk := tmp.read(1048576):
                        dst.write(chunk)
        if file_digest(path) != expected:
            raise ValueError(f"Hash mismatch for {name}")


def load_model(directory):
    import torch
    import transformers
    from transformers import VideoMAEConfig, VideoMAEForVideoClassification, VideoMAEImageProcessor

    if transformers.__version__ != "4.57.3":
        raise RuntimeError("This capture uses Transformers 4.57.3")
    cfg = VideoMAEConfig.from_dict(json.loads((directory/"config.json").read_text()))
    cfg._attn_implementation = "sdpa"
    model = VideoMAEForVideoClassification(cfg)
    weights = torch.load(directory/"pytorch_model.bin", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False)
    proc = VideoMAEImageProcessor.from_dict(json.loads((directory/"preprocessor_config.json").read_text()))
    assert cfg.use_mean_pooling and cfg.num_attention_heads == 16 and cfg.num_labels == 174
    assert cfg.id2label[43] == "Moving [something] down"
    assert cfg.id2label[45] == "Moving [something] up"
    assert sum(p.numel() for p in model.parameters()) == 21_946_926
    print("PyTorch", torch.__version__, "Transformers", transformers.__version__,
          "NumPy", np.__version__, "attention", cfg._attn_implementation, flush=True)
    return model, proc


def readings(model, x, order):
    """Run all four inputs, capturing row means and one spatial patch from the model."""
    import torch
    tower = model.videomae
    patcher = tower.embeddings.patch_embeddings
    layer_means, taps, full, traces, logits = [], [], [], [], []

    def patch_hook(module, args, output):
        assert output.shape == (1,1568,384)
        full.append(output.detach().reshape(8,14,14,384))

    def layer_hook(module, args, output):
        layer_means.append(output.mean(1)[0].detach())

    hooks = [patcher.register_forward_hook(patch_hook),
             tower.embeddings.register_forward_hook(layer_hook)]
    hooks.extend(block.register_forward_hook(layer_hook) for block in tower.encoder.layer)
    try:
        for index in order:
            layer_means.clear()
            y = model(pixel_values=x[:,index]).logits
            assert len(layer_means) == 13
            pool = model.fc_norm(layer_means[-1][None])
            torch.testing.assert_close(y, model.classifier(pool), rtol=0, atol=1e-6)
            logits.append(y[0])
            taps.append(full[-1][4,7,7].clone())
            traces.append(torch.stack(layer_means))
    finally:
        for hook in hooks:
            hook.remove()
    # Entire content maps must track block reversal in both swap conditions.
    torch.testing.assert_close(full[0].flip(0), full[2], atol=2e-6, rtol=0)
    torch.testing.assert_close(full[1].flip(0), full[3], atol=2e-6, rtol=0)
    # A sampled row is independently reconstructed from two filter-slice responses.
    conv = patcher.projection
    crops = x[0,6:10,:,112:128,112:128].reshape(4,-1)
    parts = torch.stack([crops @ w.reshape(384,-1).T + conv.bias/2
                         for w in conv.weight.unbind(2)], dim=1)
    ids = order[:,8:10]-6
    probe = parts[ids[:,0],0] + parts[ids[:,1],1]
    torch.testing.assert_close(probe, torch.stack(taps), rtol=1e-5, atol=5e-5)
    return {"logits": torch.stack(logits).numpy(), "means": torch.stack(traces).numpy(),
            "sample": torch.stack(taps).numpy(), "responses": parts.numpy()}


def move_positions(model, x, order):
    """Change only the assignment of fixed position vectors, restoring them on exit."""
    import torch
    embeddings = model.videomae.embeddings
    original = embeddings.position_embeddings
    try:
        shifted = original.view(1,8,196,384).flip(1)
        embeddings.position_embeddings = shifted.reshape_as(original)
        return torch.cat([model(pixel_values=x[:,i]).logits for i in order[2:]]).numpy()
    finally:
        embeddings.position_embeddings = original


def capture(directory):
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(0)
    start = time.process_time()
    model, processor = load_model(directory)
    pairs = torch.arange(16).reshape(8,2)
    order = torch.stack([pairs, pairs.flip(1), pairs.flip(0), pairs.flip((0,1))]).reshape(4,16)
    rows, joint, hashes = [], [], []
    with torch.inference_mode():
        for i in range(motion.CASES):
            frames = motion.clip(i)
            hashes.append(motion.digest(frames))
            x = processor(list(frames), return_tensors="pt").pixel_values
            assert x.shape == (1,16,3,224,224) and x.dtype == torch.float32
            record = readings(model, x, order)
            rows.append(record)
            if i in motion.PROBES:
                joint.append(move_positions(model, x, order))
            print(f"{i+1}/{motion.CASES}   CPU {time.process_time()-start:.1f} s", flush=True)
    out = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    out.update(order=order.numpy(), joint=np.stack(joint), digests=np.stack(hashes),
               probes=np.asarray(motion.PROBES, dtype=np.int64))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="Local asset directory outside Studio")
    parser.add_argument("--download", action="store_true", help="Download missing hash-pinned files")
    parser.add_argument("--write", type=Path, help="Save a fresh measurement at a new path")
    args = parser.parse_args()
    assets(args.assets, args.download)
    values = capture(args.assets)
    if args.write is not None:
        with args.write.open("xb") as f:
            np.savez_compressed(f, **values)
    else:
        saved = motion.load()
        assert set(values) == set(saved)
        for k,v in values.items():
            error = np.max(np.abs(v.astype(float) - saved[k]))
            print(k,"maximum absolute difference",error)
            np.testing.assert_allclose(v, saved[k], rtol=0, atol=1e-3 if v.dtype.kind=='f' else 0)
    error = np.max(np.abs(values["joint"] - values["logits"][values["probes"],:2]))
    print("Joint permutation max logit error",error)


if __name__ == "__main__":
    main()
