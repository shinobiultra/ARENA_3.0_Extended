"""Read-only integrity tests for the shipped Oxford-IIIT Pet experiments.

Place in Studio/Pets. Run with 'primary' for the three 592-image archives,
'all' after both disjoint panels and the complementary display are complete,
or 'transfer' to check Transfer primary alone. No downloads or model calls.
Optional --root points to a local roster directory containing pets.csv and pets/.
The checks constrain stored data. They cannot recertify an unseen forward pass.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import os
import re

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

STUDIO = Path(__file__).resolve().parents[1]
# Both pinned SmolVLM config.json files give text_config.vocab_size = 49280.
VOCAB = 49_280
DATASET = "ca6becc3adecdfccfa5e01e3132cd523183705d847b42b154e8c05a3ddb20c26"
PRIMARY = "b8fe4716a273c0eb12f59bfcc53371bb13fc9d79c0f18ec19cae2d0dd0d0fbcb"
# The two trainval roster rows allow exact CSV reconstruction without distributing images.
SMOKE = [
    ("Ragdoll_122", 27, 0, 0, "5ed274e71f52067e4fc35e246e7a59beac72784a72611c8623bb5193ceb9acbf"),
    ("great_pyrenees_190", 16, 1, 0, "0b6f3964338ac717faababe2e8f3c4d69f4471d926935422ffceccac7a6679e7"),
]
SMALL = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
SMALL_W = "74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e"
LARGE = "753c1752602b5e739af7a7fa6947a635051897a3"
LARGE_W = "d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2"
PROMPT = "f44aaadf740a1b7f3b74bc867080b0dab47398db117a0e33dd9f74e8514eaf41"
MODELS = {
    "clip": ["openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
             "pytorch_model.bin", "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"],
    "sig": ["google/siglip-base-patch16-224", "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
            "model.safetensors", "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8"],
}
CAPTIONS = ["a photo of a cat.", "a photo of a dog.", "a cat.", "a dog."]
# Canonical little-endian arrays from the locked primary caption reference.
TEXT = {
    "clip": (512, 8, 100.00000762939453, 0.,
             "97459a18bcf7871ce1587128b4fad3c9fc666d9c0ed5a5cb98b67d528e417bfa",
             "284d5deed20558cc219317f37a2d5e391557618006b2589b9a8bdc38a6ba5090"),
    "sig": (768, 64, 117.33076477050781, -12.9324369430542,
            "42d9f29bed345dfeac414003449bf73fa0c2fca90b120f2fc9a8c40a0746b0d7",
            "fca8a713e11cab094a7f21e1ea991ad340fd3274ac01fe8656f259c70da0dbb2"),
}
HEADS = "3c49bba80eeb7aa7c5e50cc3930539a55b6bf5354b6ef2b12768314de1d45313"
RUNTIME = dict(device="cpu", torch="2.16.0+cpu", transformers="4.57.3", pillow="13.0.0", numpy="2.3.5")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with np.load(path, allow_pickle=False) as data:
        require(len(data.files) == len(set(data.files)), "duplicate archive key")
        return dict(data)


def order(name):
    return sha(("arena-v5-20261229|" + name).encode())


def check_array(x, shape, dtype, description):
    require(x.shape == shape and x.dtype == np.dtype(dtype), description + " dtype/shape")
    require(np.isfinite(x).all(), description + " nonfinite")


def metadata(studio, course, d):
    """Match the recorder source, known revisions, settings and prompt identity."""
    panel = d["panel"].item()
    cfg = json.loads(d["config"].item())
    require(isinstance(cfg, dict), "bad configuration object")
    def code(rel):
        return file_sha(studio / rel)
    expected = dict(RUNTIME, dataset=DATASET, roster=code("Pets/roster.py"))
    renderer = code("Pets/record.py")
    if course == "Pets":
        expected.update(code=renderer, rev=SMALL, weights=SMALL_W, threads=3)
        require(type(expected["threads"]) is int and expected["threads"] > 0, "thread count")
    elif course == "Order":
        ids = np.asarray(cfg.get("ids"))
        require(ids.shape == (2, 103) and ids.dtype.kind in "iu" and np.all(ids >= 0), "prompt shape")
        require(sha(ids.astype("<i8").tobytes()) == PROMPT, "prompt changed")
        expected.update(code=code("Order/measure.py"), recorder=renderer, revision=LARGE,
                        reference=SMALL, digest=LARGE_W, ids=cfg["ids"], threads=2 if panel=="smoke" else 1)
    elif course == "Transfer":
        expected.update(code=code("Transfer/record_scores.py"), renderer=renderer,
                        models=MODELS, captions=CAPTIONS, threads=1)
    elif course == "Crossed":
        expected.update(code=code("Crossed/display.py"), renderer=renderer,
                        encoders=code("Transfer/record_scores.py"), threads=1)
    else:
        raise ValueError("unexpected study")
    require(type(cfg.get("threads")) is int and cfg == expected, f"{course} configuration drift")


def records(d, panel, root=None):
    """Return canonical ordered identity rows with no outcome values."""
    require(d["panel"].item() == panel, "panel mismatch")
    n = {"primary":592, "extension":3077, "smoke":2}[panel]
    for k in ("breed","rank","label"):
        require(d[k].shape == (n,) and d[k].dtype.kind in "iu", "bad " + k)
    for k in ("id","source"):
        require(d[k].shape == (n,) and d[k].dtype.kind == "U" and len(set(d[k])) == n, "bad " + k)
    rows = [(str(i),int(b),int(l),int(r),str(s)) for i,b,l,r,s in
            zip(d["id"],d["breed"],d["label"],d["rank"],d["source"],strict=True)]
    require(rows == sorted(rows,key=lambda t:order(t[0])), "unexpected row order")
    seen = {}
    counts = {}
    for key,b,y,r,h in rows:
        require(re.fullmatch(r"[a-zA-Z0-9_]+_\d+",key) is not None, "image ID pattern")
        require(re.fullmatch(r"[a-f0-9]{64}",h) is not None, "image digest")
        require(int(key[0].islower()) == y, "species encoding")
        desc = (key.rsplit("_",1)[0],y)
        require(seen.setdefault(b,desc) == desc, "inconsistent breed")
        expected = counts.get(b,16 if panel == "extension" else 0)
        require(r == expected, "rank or breed order")
        counts[b] = expected+1
        if root is not None:
            require(file_sha(root/"pets"/(key+".jpg")) == h, "source image mismatch")
    if panel == "smoke":
        require(rows == SMOKE, "smoke roster")
    else:
        require(set(seen) == set(range(1,38)) and len(set(seen.values())) == 37, "breed coverage")
        require(sum(y == 0 for name,y in seen.values()) == 12, "cat breed count")
        if panel == "primary":
            require(set(counts.values()) == {16}, "unbalanced primary")
            canonical = json.dumps(rows,separators=(",",":")).encode()
            require(sha(canonical) == PRIMARY, "primary roster fingerprint")
    return rows


def all_records(primary, extension):
    """Regenerate the original roster, including split order and CRLF endings."""
    pool = primary + extension
    total = SMOKE + pool
    require(len(total) == len({r[0] for r in total}) == len({r[4] for r in total}) == 3671,
            "incomplete or overlapping rosters")
    text = io.StringIO(newline="")
    writer = csv.writer(text,lineterminator="\r\n")
    writer.writerow(["id","breed","label","rank","panel","sha256"])
    for key,b,y,r,h in SMOKE:
        writer.writerow([key,b,y,r,"smoke",h])
    for key,b,y,r,h in sorted(pool,key=lambda t:order(t[0])):
        writer.writerow([key,b,y,r,"primary" if r<16 else "extension",h])
    require(sha(text.getvalue().encode()) == DATASET, "combined roster fingerprint")


def letters(d, pets):
    """Necessary conditions on both forced sites, even when the answer is unparsed."""
    n = len(d["id"])
    for name,pin in (("prefix",[19842,42]),("letters",[330,389])):
        require(np.array_equal(d[name],pin) and d[name].dtype.kind in "iu",name+" changed")
    for k,shape,dtype in (("logits",(n,3,2,2,2),"f4"),("mass",(n,3,2,2),"f4"),
                          ("top",(n,3,2,3),"i8")):
        check_array(d[k],shape,dtype,k)
    require(((d["top"] >= 0) & (d["top"] < VOCAB)).all(), "invalid vocabulary ID")
    mass = d["mass"].astype(float)
    require((mass >= 0).all() and (mass <= 1.00001).all(), "invalid letter mass")
    z = d["logits"].astype(float)
    delta = z[...,0] - z[...,1]
    top = d["top"][...,[0,2]]
    # torch.argmax returns the lowest ID among exact ties.
    require(not (((top == 330) & (delta < 0)) | ((top == 389) & (delta >= 0))).any(),
            "top letter contradicts its two recorded logits")
    high = mass / (1 + np.exp(-np.abs(delta)))
    other = (top != 330) & (top != 389)
    require(not (other & (1-mass+1e-5 < high)).any(), "insufficient mass for nonletter winner")
    # A winning letter must also beat the mean probability of the other tokens.
    require(not ((~other) & ((1-mass)/(VOCAB-2) > high+1e-8)).any(), "implausible winning letter mass")
    # Cross-check the Order sign decomposition independently of scoring.py.
    signed = (1-2*d["label"].astype(float))[:,None,None]
    d0,d1 = delta[:,:,0],delta[:,:,1]
    good = (signed*d0>0) & (signed*d1<0)
    require(np.array_equal(good,signed*(d0-d1)>abs(d0+d1)), "order margin identity")
    if pets:
        keep = d["rank"] < 8
        require(d["intervention"].dtype == bool and np.array_equal(d["intervention"],keep),
                "intervention roster")
        check_array(d["patched"],(int(keep.sum()),3,2,2,2,2),"f4","patched")
        for cut,source in ((0,[2,1]),(2,[1,2])):
            expected = z[keep][:,source]
            require((abs(d["patched"][:,cut]-expected) <= .002).all(), "patch endpoint")
    return int((abs(delta)<.004).sum())


def projected(d, name, vectors, logits):
    """Compare stored FP16 features with FP32 logits. Never re-score the decision."""
    width, length, scale, bias, token_hash, text_hash = TEXT[name]
    words = d[name+"_text"]
    ids = d[name+"_tokens"]
    check_array(words,(4,width),"f4","caption embeddings")
    check_array(ids,(4,length),"i8","token IDs")
    require(sha(ids.astype("<i8").tobytes()) == token_hash, "caption token drift")
    require(sha(words.astype("<f4").tobytes()) == text_hash, "text vector drift")
    require(d[name+"_scale"].item()==scale and d[name+"_bias"].item()==bias, "scale or bias")
    check_array(vectors,(*logits.shape[:-2],width),"f2",name+" image vectors")
    largest = 0.
    for i in range(0,len(vectors),128):
        x = vectors[i:i+128].astype(float)
        require((abs(np.linalg.norm(x,axis=-1)-1)<=.001).all(), "image vector norm")
        reference = logits[i:i+128]
        score = (x @ words.astype(float).T)*scale + bias
        largest = max(largest,float(abs(score.reshape(reference.shape)-reference).max()))
    require(largest <= .08, "feature/logit reconstruction")
    return largest


def transfer(d):
    check_array(d["logits"],(len(d["id"]),2,3,2,2),"f4","Transfer logits")
    return [projected(d,k,d[k],d["logits"][:,j]) for j,k in enumerate(TEXT)]


def crossed(d, z):
    """Complementary display aligned to the corresponding original panel."""
    for k in ("id","source","panel"):
        require(np.array_equal(d[k],z[k]), "mismatched Crossed " + k)
    n = len(d["id"])
    check_array(z["logits"],(n,2,2,2),"f4","Crossed logits")
    for name,shape,limit in (("replay_delta",(n,2,2),.002),("feature_delta",(n,2),2.)):
        a = z[name]
        require(a.shape == shape and a.dtype.kind == "f" and np.isfinite(a).all(), "invalid "+name)
        require((a>=0).all() and (a<=limit).all(), "out-of-range "+name)
    for j,k in enumerate(TEXT):
        projected(d,k,z[k],z["logits"][:,j])
    # Feature drift is reported for inspection. The protocol gates replay logits only.
    return float(z["replay_delta"].max()),float(z["feature_delta"].max())


def refit(d):
    """Independent blank-only refit. Each active class has equal counts per breed."""
    b,y = d["breed"],d["label"]
    groups = np.arange(1,38)
    chosen = np.random.default_rng(5489).choice(groups,12,replace=False)
    permuted = np.where(np.isin(b,chosen),0,1)
    rng = np.random.default_rng(5490)
    split = np.ones(592,dtype=int)
    for group in groups:
        rows = np.flatnonzero(b==group)
        require(len(rows) == 16 and len(set(y[rows])) == 1, "unbalanced training breed")
        split[rng.choice(rows,8,replace=False)] = 0
    out = dict(primary_ids=d["id"], breeds=groups, random=split, permuted=permuted)
    for name in TEXT:
        x = d[name][:,0].astype(float)
        x /= np.linalg.norm(x,axis=1,keepdims=True)
        for tag,labels in (("",y),("_permuted",permuted),("_random",split)):
            out[name+tag] = np.stack([x[labels==s].mean(0) for s in (0,1)])
        out[name+"_omit"] = np.array([[x[(b!=g)&(y==s)].mean(0) for s in (0,1)] for g in groups])
    return out


def heads(training, saved):
    expected = refit(training)
    require(set(expected) == set(saved), "head archive keys")
    for k,target in expected.items():
        if target.dtype.kind == "f":
            check_array(saved[k],target.shape,"f8","frozen "+k)
            require((abs(target-saved[k])<=2e-14).all(), "blank-only refit mismatch "+k)
        else:
            require(np.array_equal(target,saved[k]), "training assignment "+k)


def verify(studio=STUDIO, mode="primary", root=None):
    """Read only explicitly named, complete archives. No partial-panel fallback."""
    require(mode in ("transfer","primary","all"), "mode")
    if root is not None:
        require(file_sha(root/"pets.csv") == DATASET, "unexpected local roster")
    def load(course, panel):
        path = studio/course/(panel+".npz")
        z = read(path)
        metadata(studio,course,z)
        print(course,panel,"SHA-256",file_sha(path))
        return z
    train = load("Transfer","primary")
    first = records(train,"primary",root)
    print("Maximum CLIP/SigLIP projection residuals",transfer(train))
    if mode == "transfer":
        return
    for course in ("Pets","Order"):
        d = load(course,"primary")
        require(records(d,"primary") == first, "primary reference row alignment")
        print(course, "paired letter gaps below .004",letters(d,course=="Pets"))
    if mode == "primary":
        return
    sealed = studio/"Crossed"/"heads.npz"
    require(file_sha(sealed) == HEADS, "frozen head digest")
    heads(train,read(sealed))
    print("Frozen head digest, assignments and 80 centroid pairs verified.")
    other = load("Transfer","extension")
    second = records(other,"extension",root)
    all_records(first,second)
    print("Roster reconstructed. Maximum CLIP/SigLIP projection residuals",transfer(other))
    d = load("Pets","extension")
    require(records(d,"extension") == second, "extension reference row alignment")
    print("Pets extension paired letter gaps below .004",letters(d,True))
    z = load("Crossed","extension")
    score,feature = crossed(other,z)
    print("Maximum replay discrepancy, logits and features",score,feature)
    if feature > 0:
        print("Review nonzero feature drift separately. The planned tolerance is for logits.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("transfer","primary","all"))
    cli.add_argument("--studio",type=Path,default=STUDIO)
    cli.add_argument("--root",type=Path,help="Also check source JPEG hashes against local pets.csv")
    args = cli.parse_args()
    verify(args.studio,args.mode,args.root)
    print("All requested consistency checks passed.")
