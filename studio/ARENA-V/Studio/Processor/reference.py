"""Optional processor cross-check. Runs installed library code offline, with no weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")

import numpy as np
import PIL
import tiles

HERE = Path(__file__).resolve().parent
REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
PIN = {"preprocessor_config.json":"f2058c716eef96ccaed1cc1e2d0c08306b62586d535b28d9d08e691b2fab7ca0",
       "config.json":"7ed3eed5be6924cc800e8a5e53fc405c1aab1aaf36bad65c33403b36c56827f5"}


def parameters(root):
    # All fields consumed from the pinned Qwen/Qwen2.5-VL-3B-Instruct image config.
    defaults = dict(min_pixels=3136, max_pixels=12845056, patch_size=14,
                    temporal_patch_size=2, merge_size=2,
                    image_mean=list(tiles.MEAN), image_std=list(tiles.STD))
    if root is not None:
        source = {}
        for name,digest in PIN.items():
            raw = (root/name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"{name} must match revision {REVISION}")
            source[name] = json.loads(raw)
        cfg = source["preprocessor_config.json"]
        if cfg["image_processor_type"] != "Qwen2VLImageProcessor":
            raise ValueError("Unexpected processor class")
        params = {k:cfg[k] for k in defaults}
        if params != defaults:
            raise ValueError("Processor parameters changed")
        model = source["config.json"]
        vis = model["vision_config"]
        fields = ("window_size","spatial_merge_size","patch_size","temporal_patch_size")
        np.testing.assert_equal([vis[k] for k in fields],[112,tiles.MERGE,tiles.PATCH,tiles.TEMPORAL])
        np.testing.assert_equal([model[k] for k in ("vision_start_token_id","vision_end_token_id","image_token_id")],
                                [tiles.START,tiles.END,tiles.VISUAL])
        return params
    return defaults


def capture(root=None):
    import torch
    import transformers
    from transformers import Qwen2VLImageProcessor
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
    torch.set_num_threads(1)
    if transformers.__version__ != "4.57.3" or PIL.__version__ != "13.0.0":
        raise RuntimeError("The reference uses transformers 4.57.3 and Pillow 13.0.0")
    processor = Qwen2VLImageProcessor(**parameters(root))
    seq = tiles.inputs()
    out = processor(images=seq,return_tensors="pt")
    pixels = out.pixel_values
    grid = out.image_grid_thw
    start = 0
    for image,thw in zip(seq,grid,strict=True):
        separate = processor(images=[image],return_tensors="pt")
        torch.testing.assert_close(thw[None],separate.image_grid_thw,rtol=0,atol=0)
        end = start+int(thw.prod())
        torch.testing.assert_close(pixels[start:end],separate.pixel_values,rtol=0,atol=0)
        start = end
    if start != len(pixels):
        raise ValueError("Batch packing mismatch")
    # Call only this shape utility on a plain namespace. No model is initialized.
    geometry = SimpleNamespace(window_size=112, spatial_merge_size=2, patch_size=14, spatial_merge_unit=4)
    order,cuts = Qwen2_5_VisionTransformerPretrainedModel.get_window_index(geometry,grid)
    # Match the forward method's removal of duplicate cuts from empty windows.
    cuts = torch.unique_consecutive(torch.as_tensor(cuts))
    return dict(pixels=pixels.numpy(),grid=grid.numpy(),order=order.numpy(),cuts=cuts.numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs",type=Path,help="Directory with two optional pinned local JSON files")
    parser.add_argument("--write",type=Path,help="Save numeric arrays to a fresh unused path")
    args = parser.parse_args()
    measured = capture(args.configs)
    if args.write:
        with args.write.open("xb") as f:
            np.savez_compressed(f,**measured)
    else:
        with np.load(HERE/"reference.npz",allow_pickle=False) as expected:
            for k,v in measured.items():
                np.testing.assert_array_equal(v,expected[k])
    print("Batched and individual processor results agree.")
    print("Pixel entries",measured["pixels"].size,"· grids",measured["grid"].tolist())
    print("Window cuts in fine rows",measured["cuts"].tolist())


if __name__ == "__main__":
    main()
