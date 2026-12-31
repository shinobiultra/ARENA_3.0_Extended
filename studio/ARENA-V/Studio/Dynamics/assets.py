"""Integrity checks for the optional, immutable checkpoint replay. No model code is downloaded."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryFile
from urllib.request import urlopen

from roster import HERE, ALPHABET, TOKEN

PINS = json.loads((HERE/"pins.json").read_text(encoding="utf-8"))
STEPS = tuple(record["step"] for record in PINS["checkpoints"])


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1048576):
            h.update(chunk)
    return h.hexdigest()


def verified(root, local, revision, remote, expected, fetch=False):
    """Refuse a wrong cache file. Only persist complete bytes at a previously absent path."""
    path = root/local
    if not path.exists() and fetch:
        url = f"https://huggingface.co/{PINS['repo']}/resolve/{revision}/{remote}"
        root.mkdir(exist_ok=True,parents=True)
        with TemporaryFile() as tmp:
            h = sha256()
            with urlopen(url, timeout=180) as src:
                while chunk := src.read(1048576):
                    tmp.write(chunk)
                    h.update(chunk)
            if h.hexdigest()!=expected:
                raise ValueError(f"Unrecognized download for {local}")
            tmp.seek(0)
            with path.open("xb") as dst:
                while chunk := tmp.read(1048576):
                    dst.write(chunk)
    if digest(path)!=expected:
        raise ValueError(f"Wrong SHA-256 for {local}")
    return path


def metadata(root,fetch=False):
    for name,expected in PINS["checksums"].items():
        verified(root,name,PINS["revision"],name,expected,fetch)
    cfg = json.loads((root/"config.json").read_text(encoding="utf-8"))
    tok = json.loads((root/"tokenizer.json").read_text(encoding="utf-8"))
    architecture = dict(model_type="gpt_neox",hidden_size=128,num_hidden_layers=6,num_attention_heads=4,
                        intermediate_size=512,hidden_act="gelu",rotary_pct=.25,rotary_emb_base=10000,
                        layer_norm_eps=1e-5,use_parallel_residual=True,tie_word_embeddings=False,
                        attention_bias=True,bos_token_id=0,vocab_size=50304)
    if any(cfg.get(k)!=v for k,v in architecture.items()):
        raise ValueError("Unexpected architecture")
    if [tok["model"]["vocab"]["Ġ"+letter] for letter in ALPHABET]!=TOKEN.tolist():
        raise ValueError("Tokenizer vocabulary mismatch")
    return cfg


def checkpoint(root,step,fetch=False):
    rec = PINS["checkpoints"][STEPS.index(step)]
    return verified(root,f"step{step}.safetensors",rec["revision"],"model.safetensors",rec["sha256"],fetch)
