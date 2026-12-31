"""Prepare the local CLIP block from one pinned file, or replay the full image encoder."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from block import BLOCK, DIGEST, HERE, REV

# The local state dictionary names and the shorter names used in the notebooks.
LAST = 'vision_model.encoder.layers.11.'
LAYERS = {
    'pre': LAST + 'layer_norm1',
    'q': LAST + 'self_attn.q_proj',
    'k': LAST + 'self_attn.k_proj',
    'v': LAST + 'self_attn.v_proj',
    'o': LAST + 'self_attn.out_proj',
    'mid': LAST + 'layer_norm2',
    'up': LAST + 'mlp.fc1',
    'down': LAST + 'mlp.fc2',
    'post': 'vision_model.post_layernorm',
    'project': 'visual_projection',
}


def check_checkpoint(stream):
    if hashlib.file_digest(stream, 'sha256').hexdigest() != DIGEST:
        raise ValueError(f"Wrong checkpoint. Use OpenAI CLIP ViT-B/32 revision {REV}, pytorch_model.bin.")


def recorded_inputs():
    with np.load(HERE / 'inputs.npz', allow_pickle=False) as data:
        if set(data.files) != {'cut', 'digest', 'revision'}:
            raise ValueError("Expected only the recorded inputs and checkpoint identifiers.")
        if data['revision'] != REV or data['digest'] != DIGEST:
            raise ValueError("Input and checkpoint identifiers disagree.")
        cut = data['cut']
    if (cut.shape != (4, 8, 50, 768) or cut.dtype != np.dtype('<f4')
            or hashlib.sha256(cut.tobytes()).hexdigest() != '0332980aecafb77089aa5d58deba95665206d29d2e4abc0ab5027b5803dfce1a'):
        raise ValueError("Recorded CLIP inputs changed. Restore inputs.npz before rebuilding.")
    return cut


def save_block(state_dict, cut, out):
    arrays = {}
    for short, prefix in LAYERS.items():
        fields = ('weight',) if short == 'project' else ('weight', 'bias')
        for field in fields:
            z = state_dict[f'{prefix}.{field}'].detach().float()
            # Use half precision only when round-tripping leaves every value unchanged.
            if torch.equal(z.half().float(), z):
                z = z.half()
            arrays[f'{short}_{field}'] = z.numpy()
    with out.open('xb') as f:
        np.savez_compressed(f, **arrays, cut=cut, revision=REV, digest=DIGEST)
    print(out, '·', sum(t.size for t in arrays.values()), 'parameters')
    print({k:str(v.dtype) for k,v in arrays.items()})


def prepare(checkpoint, out):
    """Use the recorded residual states. No Transformers, image files or network required."""
    cut = recorded_inputs()
    with checkpoint.open('rb') as f:
        check_checkpoint(f)
        f.seek(0)
        state_dict = torch.load(f, map_location='cpu', weights_only=True)
    save_block(state_dict, cut, out)


@torch.inference_mode()
def extract(folder, out):
    """Optional independent replay of the full vision tower from the local snapshot."""
    with (folder / 'pytorch_model.bin').open('rb') as f:
        check_checkpoint(f)
    import sys
    sys.path.insert(0, str(HERE.parent / 'Vision'))
    from record import panel, NAMES, CLIPModel

    model = CLIPModel.from_pretrained(folder,local_files_only=True,use_safetensors=False,
                                       attn_implementation='eager').eval()
    v=model.vision_model
    x=torch.from_numpy(panel()).float()/255
    x=(x-x.new_tensor([.48145466,.4578275,.40821073]))/x.new_tensor([.26862954,.26130258,.27577711])
    image=v(x.permute(0,1,4,2,3).contiguous().flatten(0,1),output_hidden_states=True)
    state=image.hidden_states[-2].reshape(4,8,50,768)
    layer=v.encoder.layers[-1]
    a=layer.self_attn
    T=np.load(HERE.parent/'Vision/tape.npz',allow_pickle=False)
    assert list(T['names'])==NAMES
    y=torch.nn.functional.normalize(model.visual_projection(image.pooler_output))
    np.testing.assert_allclose(T['embedding'],y.view(4,8,512).numpy(),atol=2e-6,rtol=1e-5)
    assert model.config.vision_config.hidden_act=='quick_gelu'
    assert layer.layer_norm1.eps==layer.layer_norm2.eps==v.post_layernorm.eps==1.e-5
    save_block(model.state_dict(), state.numpy(), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint', type=Path, help='Local pytorch_model.bin for the three notebooks')
    source.add_argument('--weights', type=Path, help='Full local snapshot directory for optional image replay')
    parser.add_argument('--out', type=Path, help='New output file, defaults to block.npz or replay.npz')
    args = parser.parse_args()
    default = BLOCK if args.checkpoint else HERE / 'replay.npz'
    target = args.out or default
    if target.exists():
        parser.error(f"{target} already exists. Use --out with a new filename to compare a second extraction.")
    torch.set_num_threads(1)
    try:
        if args.checkpoint:
            prepare(args.checkpoint, target)
        else:
            extract(args.weights, target)
    except (OSError, ValueError) as error:
        parser.error(str(error))
