# %%


import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from PIL import Image
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter12_vlm_interpretability"
section = "part6_multimodal_sparse_features"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
for folder in [exercises_dir, root_dir / "infrastructure" / "extension" / "learner"]:
    if str(folder) not in sys.path:
        sys.path.append(str(folder))

import part6_multimodal_sparse_features.tests as tests
import part6_multimodal_sparse_features.utils as utils
import photo_credits

MAIN = __name__ == "__main__"

# %%

if MAIN:
    photos = utils.load_coco_photos(n=500, size=utils.LLAVA["size"], seed=0)
    class_names = utils.coco_class_names()
    print(f"{len(photos)} photos; the first five main objects: {[p.main for p in photos[:5]]}")
    photo_ids = [p.image_id for p in photos]
    shown = photo_credits.replace_no_derivatives(range(len(photos)), photo_ids, 6)
    utils.show_photos([photos[i] for i in shown])
    print(photo_credits.pointer(photo_ids[i] for i in shown))

# %%

if MAIN:
    cover = utils.photo_cover(photos, class_names)
    print(f"cover: {tuple(cover.shape)}; the most-covered cell of photo 0 is {cover[0].max():.2f} covered, by {class_names[int(cover[0].max(-1).values.argmax())]!r}")

# %%

def patch_masks(
    cover: Float[Tensor, "photo class token"], concept: int, min_cover: float = 0.5
) -> tuple[Bool[Tensor, "photo token"], Bool[Tensor, "photo token"]]:
    """(tokens inside the concept's objects, tokens that no object touches)."""
    inside = cover[:, concept] >= min_cover
    background = cover.max(dim=1).values < 0.01
    return inside, background


if MAIN:
    tests.test_patch_masks(patch_masks)

# %%

if MAIN:
    dog = class_names.index("dog")
    inside, background = patch_masks(cover, dog)
    print(f"'dog': {int(inside.sum())} image tokens inside, in {int(inside.any(1).sum())} photos; {int(background.sum())} background tokens overall")

# %%

TEMPLATES = [
    "A photo of a {}.", "There is a {} in the picture.", "I saw a {} yesterday.", "The {} was next to the wall.",
    "Look at that {}!", "This image shows a {}.", "A close-up of a {}.", "Someone pointed at the {}.",
    "Her favourite thing was the {}.", "We talked about the {} all day.", "A picture of a {} outdoors.",
    "Is there a {} here?", "He bought a {} last week.", "Nobody expected the {} to be there.",
    "Behind the house stood a {}.", "My sister drew a {} on the board.", "What a strange {} that was!",
    "They found the {} in the garden.", "Can you see the {} on the left?", "Everyone stopped to look at the {}.",
]
N_TRAIN_TEMPLATES = 14  # the last 6 are held out

# %%

def word_position(tokenizer, template: str, word: str) -> int:
    """Index of the first token of `word` in the tokens of `template.format(word)`."""
    prefix = template.split("{}")[0].rstrip()
    return len(tokenizer.encode(prefix, add_special_tokens=False))


if MAIN:
    tests.test_word_position(word_position)

# %%

if MAIN:
    tokenizer = utils.load_tokenizer()
    WORDS = [c for c in class_names if " " not in c and len(tokenizer.encode(" " + c, add_special_tokens=False)) == 1]
    sentences = [tp.format(w) for w in WORDS for tp in TEMPLATES]
    sentence_word = [w for w in WORDS for _ in TEMPLATES]
    sentence_template = [j for _ in WORDS for j in range(len(TEMPLATES))]
    positions = [word_position(tokenizer, tp, w) for w in WORDS for tp in TEMPLATES]
    for s, w, p in zip(sentences, sentence_word, positions):
        assert tokenizer.encode(s, add_special_tokens=False)[p] == tokenizer.encode(" " + w, add_special_tokens=False)[0], (s, p)
    print(f"{len(WORDS)} words x {len(TEMPLATES)} templates = {len(sentences)} sentences; e.g. {sentences[41]!r}, word at token {positions[41]}")

# %%

def derange(n: int, seed: int = 0) -> Int[Tensor, " n"]:
    """A random permutation of 0..n-1 with no fixed point."""
    order = t.randperm(n, generator=t.Generator().manual_seed(seed))
    perm = t.empty(n, dtype=t.long)
    perm[order] = order.roll(1)  # every element maps to the one before it in a random cycle
    return perm


if MAIN:
    tests.test_derange(derange)

# %%

if MAIN:
    LAYERS = [10, 14, 18, 22]
    LAYER = 14  # the layer we study first
    t.manual_seed(0)
    start = time.time()
    vlm = utils.VLM(device)
    img_data = utils.collect_images(vlm, photos, LAYERS, mlp_layer=LAYER)
    txt_data = utils.collect_text(vlm, sentences, LAYERS, mlp_layer=LAYER)
    print(f"image tokens: {tuple(img_data['resid'][LAYER].shape)} (photo, token, d_model); word-sentence tokens: {tuple(txt_data['resid'][LAYER].shape)} (token, d_model)")
    print(f"collected in {time.time() - start:.0f} s")

# %%

if MAIN:
    rows = []
    for layer in LAYERS:
        image = img_data["resid"][layer].reshape(-1, vlm.d_model).float()
        word = txt_data["resid"][layer].float()
        rows.append((layer, image.norm(dim=-1).median().item(), word.norm(dim=-1).median().item(),
                     F.cosine_similarity(image.mean(0), word.mean(0), dim=0).item()))
    print("layer   median norm (image)   median norm (word)   cosine of the two means")
    for layer, a, b, c in rows:
        print(f"{layer:>5}   {a:>19.1f}   {b:>18.1f}   {c:>23.3f}")

# %%

def topk_encode(
    x: Float[Tensor, "batch d_in"], W_enc: Float[Tensor, "d_in feature"], b_enc: Float[Tensor, " feature"],
    b_pre: Float[Tensor, " d_in"], k: int,
) -> Float[Tensor, "batch feature"]:
    """Top-k code: the k largest of (x - b_pre) @ W_enc + b_enc, kept if positive, the rest zero."""
    pre = (x - b_pre) @ W_enc + b_enc
    values, indices = pre.topk(k, dim=-1)
    return t.zeros_like(pre).scatter(-1, indices, F.relu(values))


if MAIN:
    tests.test_topk_encode(topk_encode)

# %%

def explained_variance(target: Float[Tensor, "n d"], pred: Float[Tensor, "n d"]) -> float:
    """1 - (squared error) / (variance of the target around its mean), summed over everything."""
    return 1 - ((target - pred).pow(2).sum() / (target - target.mean(0)).pow(2).sum()).item()


if MAIN:
    tests.test_explained_variance(explained_variance)

# %%

def fit_sparse(
    x: Float[Tensor, "n d_in"], target: Float[Tensor, "n d_out"], width: int = 4096, k: int = 32, steps: int = 3000,
    batch_size: int = 2048, lr: float = 4e-4, seed: int = 0,
) -> tuple[dict, list[float]]:
    """Train a top-k model that reads x and predicts target. Returns its parameters and the loss at every step."""
    t.manual_seed(seed)
    device_ = x.device
    d_in, d_out = x.shape[1], target.shape[1]
    x_scale = (x.norm(dim=-1).mean() / d_in**0.5).item()
    y_scale = (target.norm(dim=-1).mean() / d_out**0.5).item()
    xs, ys = x / x_scale, target / y_scale
    W_dec = F.normalize(t.randn(width, d_out, device=device_), dim=-1)
    W_enc = W_dec.T.clone() if d_in == d_out else t.randn(d_in, width, device=device_) / d_in**0.5
    params = {
        "W_dec": W_dec.requires_grad_(), "W_enc": W_enc.requires_grad_(), "b_enc": t.zeros(width, device=device_, requires_grad=True),
        "b_dec": ys.mean(0).clone().requires_grad_(), "b_pre": xs.mean(0).clone().requires_grad_(),
    }
    optimizer = t.optim.Adam(params.values(), lr=lr)
    losses = []
    for _ in tqdm(range(steps), leave=False):
        rows = t.randint(0, len(xs), (batch_size,), device=device_)
        z = topk_encode(xs[rows], params["W_enc"], params["b_enc"], params["b_pre"], k)
        y, pred = ys[rows], z @ params["W_dec"] + params["b_dec"]
        loss = (y - pred).pow(2).sum() / (y - y.mean(0)).pow(2).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with t.no_grad():
            params["W_dec"].data = F.normalize(params["W_dec"].data, dim=-1)
        losses.append(loss.item())
    model = {name: p.detach() for name, p in params.items()}
    return {**model, "k": k, "x_scale": x_scale, "y_scale": y_scale}, losses


if MAIN:
    tests.test_fit_sparse(fit_sparse)

# %%

if MAIN:
    sentence_template_t = t.tensor(sentence_template)
    text_is_train = sentence_template_t[txt_data["sentence"]] < N_TRAIN_TEMPLATES  # which word-sentence tokens we may train on
    gen = t.Generator().manual_seed(0)
    image_rows = t.randint(0, len(photos) * utils.BASE_TOKENS, (100_000,), generator=gen)
    text_rows = text_is_train.nonzero().squeeze(1)[t.randint(0, int(text_is_train.sum()), (30_000,), generator=gen)]
    
    
    def training_set(image_tokens: Tensor, text_tokens: Tensor) -> Tensor:
        """100,000 image tokens and 30,000 training-template word tokens, as float32 on the GPU."""
        return t.cat([image_tokens.reshape(-1, image_tokens.shape[-1])[image_rows], text_tokens[text_rows]]).float().to(device)
    
    
    sae_x = training_set(img_data["resid"][LAYER], txt_data["resid"][LAYER])
    tc_x = training_set(img_data["mlp_in"], txt_data["mlp_in"])
    tc_y = training_set(img_data["mlp_out"], txt_data["mlp_out"])
    sae, sae_losses = fit_sparse(sae_x, sae_x)
    transcoder, tc_losses = fit_sparse(tc_x, tc_y)
    print(f"final training loss (1 - explained variance): SAE {sae_losses[-1]:.3f}, transcoder {tc_losses[-1]:.3f}")

# %%

if MAIN:
    @t.no_grad()
    def sparse_codes(model: dict, x: Tensor, batch_size: int = 16384) -> Float[Tensor, "n feature"]:
        """The codes of `model` for the rows of x (in the model's own scaling), as float32 on the GPU."""
        xs = (x.float().to(device) / model["x_scale"])
        return t.cat([topk_encode(xs[i : i + batch_size], model["W_enc"], model["b_enc"], model["b_pre"], model["k"]) for i in range(0, len(xs), batch_size)])
    
    
    @t.no_grad()
    def sparse_ev(model: dict, x: Tensor, target: Tensor) -> float:
        z = sparse_codes(model, x)
        return explained_variance(target.float().to(device) / model["y_scale"], z @ model["W_dec"] + model["b_dec"])
    
    
    # held-out word tokens: the sentences from the 6 templates the models never saw
    text_is_test = ~text_is_train
    image_eval = t.arange(0, len(photos) * utils.BASE_TOKENS, 7)  # every seventh image token
    flat = lambda x: x.reshape(-1, x.shape[-1])
    table = {
        "SAE": [sparse_ev(sae, flat(img_data["resid"][LAYER])[image_eval], flat(img_data["resid"][LAYER])[image_eval])]
               + [sparse_ev(sae, txt_data["resid"][LAYER][m], txt_data["resid"][LAYER][m]) for m in (text_is_train, text_is_test)],
        "transcoder": [sparse_ev(transcoder, flat(img_data["mlp_in"])[image_eval], flat(img_data["mlp_out"])[image_eval])]
                      + [sparse_ev(transcoder, txt_data["mlp_in"][m], txt_data["mlp_out"][m]) for m in (text_is_train, text_is_test)],
    }
    print("explained variance        image tokens   word tokens, trained templates   word tokens, held-out templates")
    for name, values in table.items():
        print(f"{name:<24}{values[0]:>12.3f}{values[1]:>33.3f}{values[2]:>34.3f}")

# %%

def modality_share(z_img: Float[Tensor, "n_img feature"], z_txt: Float[Tensor, "n_txt feature"]) -> Float[Tensor, " feature"]:
    """mean activation on image tokens / (mean on image tokens + mean on word tokens); nan if the feature never fires."""
    a, b = z_img.mean(0), z_txt.mean(0)
    share = a / (a + b)
    return t.where((a + b) > 0, share, t.full_like(share, float("nan")))


if MAIN:
    tests.test_modality_share(modality_share)

# %%

if MAIN:
    shares = {}
    for name, (model, x_img_all, x_txt_all) in {
        "SAE": (sae, flat(img_data["resid"][LAYER]), txt_data["resid"][LAYER]),
        "transcoder": (transcoder, flat(img_data["mlp_in"]), txt_data["mlp_in"]),
    }.items():
        z_img = sparse_codes(model, x_img_all[image_eval])
        z_txt = sparse_codes(model, x_txt_all[text_is_test])
        shares[name] = modality_share(z_img, z_txt)
        s = shares[name]
        alive = ~s.isnan()
        print(f"{name:<11} alive {int(alive.sum()):>4}   image-only {int((s > 0.95).sum()):>4}   word-only {int((s < 0.05).sum()):>4}   both {int(((s >= 0.05) & (s <= 0.95)).sum()):>4}")
        del z_img, z_txt

# %%

def concept_score(
    active: Bool[Tensor, "token feature"], positive: Bool[Tensor, " token"], negative: Bool[Tensor, " token"]
) -> Float[Tensor, " feature"]:
    """P(active | positive) - P(active | negative), for every feature."""
    return active[positive].float().mean(0) - active[negative].float().mean(0)


if MAIN:
    tests.test_concept_score(concept_score)

# %%

def crossmodal_score(
    score_img: Float[Tensor, "concept feature"], score_txt: Float[Tensor, "concept feature"]
) -> Float[Tensor, "concept feature"]:
    """For each concept and feature, the weaker of the image-side and the word-side score."""
    return t.minimum(score_img, score_txt)


if MAIN:
    tests.test_crossmodal_score(crossmodal_score)

# %%

if MAIN:
    is_word = txt_data["index"] == t.tensor(positions)[txt_data["sentence"]]
    word_of_token = t.tensor([WORDS.index(w) for w in sentence_word])[txt_data["sentence"]]
    word_test = is_word & text_is_test  # the word tokens of the held-out templates
    inside_all = {c: patch_masks(cover, class_names.index(c))[0].reshape(-1) for c in WORDS}
    touched_none = {c: (cover[:, class_names.index(c)] < 0.01).reshape(-1) for c in WORDS}
    CONCEPTS = [c for c in WORDS if inside_all[c].sum() >= 60]
    print(f"{len(CONCEPTS)} concepts have at least 60 image tokens inside them: {CONCEPTS[:12]} ...")
    
    
    @t.no_grad()
    def active_codes(model: dict, x: Tensor, batch_size: int = 16384) -> Bool[Tensor, "n feature"]:
        """Which features are active (code above zero) on each row of x, in chunks so the float codes never pile up."""
        xs = x.float().to(device) / model["x_scale"]
        out = [topk_encode(xs[i : i + batch_size], model["W_enc"], model["b_enc"], model["b_pre"], model["k"]) > 0 for i in range(0, len(xs), batch_size)]
        return t.cat(out)
    
    
    def concept_scores(model: dict, x_img: Tensor, x_txt: Tensor) -> tuple[Float[Tensor, "concept feature"], Float[Tensor, "concept feature"]]:
        """Image-side and word-side concept scores of every feature (rows follow CONCEPTS)."""
        img_active = active_codes(model, x_img)
        score_img = t.stack([concept_score(img_active, inside_all[c].to(device), touched_none[c].to(device)) for c in CONCEPTS])
        del img_active
        txt_active = active_codes(model, x_txt)
        word_active = txt_active[word_test.to(device)]
        which = word_of_token[word_test].to(device)
        score_txt = t.stack([concept_score(word_active, which == WORDS.index(c), which != WORDS.index(c)) for c in CONCEPTS])
        return score_img, score_txt
    
    
    def crossmodal_study(model: dict, layer: int) -> dict:
        """Best cross-modal score of each feature, for the real pairing and for a deranged one."""
        score_img, score_txt = concept_scores(model, flat(img_data["resid"][layer]), txt_data["resid"][layer])
        pi = derange(len(CONCEPTS), seed=0).to(device)
        return {
            "model": model, "score_img": score_img, "score_txt": score_txt,
            "real": crossmodal_score(score_img, score_txt).max(0),  # (values, which concept) per feature
            "deranged": crossmodal_score(score_img, score_txt[pi]).max(0),
        }
    
    
    def n_crossmodal(best: Tensor, threshold: float = 0.3) -> int:
        return int((best >= threshold).sum())

# %%

if MAIN:
    study = {("both", LAYER): crossmodal_study(sae, LAYER)}
    s = study[("both", LAYER)]
    print("features with a cross-modal score of at least ...   0.2    0.3    0.5")
    for name in ["real", "deranged"]:
        print(f"{name:<51}" + "".join(f"{n_crossmodal(s[name].values, th):>6} " for th in [0.2, 0.3, 0.5]))
    best = s["real"].values.topk(5)
    print("\nthe five best features: (feature, concept, score, image-side score, word-side score)")
    for value, f in zip(best.values, best.indices):
        c = int(s["real"].indices[f])
        print(f"  {int(f):>4}  {CONCEPTS[c]:<10} {value:.2f}   {s['score_img'][c, f]:.2f}   {s['score_txt'][c, f]:.2f}")

# %%

if MAIN:
    for layer in tqdm(LAYERS, desc="layers"):
        if ("both", layer) not in study:
            both_x = training_set(img_data["resid"][layer], txt_data["resid"][layer])
            study[("both", layer)] = crossmodal_study(fit_sparse(both_x, both_x)[0], layer)
            del both_x
        image_x = training_set(img_data["resid"][layer], txt_data["resid"][layer])[:100_000]  # the image tokens only
        study[("image-only", layer)] = crossmodal_study(fit_sparse(image_x, image_x)[0], layer)
        del image_x
    curve = {
        (kind, name): [n_crossmodal(study[(kind, l)][name].values) for l in LAYERS]
        for kind in ["both", "image-only"] for name in ["real", "deranged"]
    }
    print("cross-modal features (score >= 0.3 on both sides)        " + "".join(f"layer {l:<4}" for l in LAYERS))
    for (kind, name), counts in curve.items():
        print(f"  SAE trained on {kind:<10} {name:<9}" + " " * 17 + "".join(f"{c:<10}" for c in counts))

# %%

if MAIN:
    @t.no_grad()
    def feature_views(model: dict, layer: int, s: dict, n_features: int = 4) -> list[dict]:
        """For the best feature of each of the top concepts: its heat map on its best photo and its mean activity per word."""
        order = s["real"].values.argsort(descending=True).tolist()
        views, seen = [], set()
        for f in order:
            c = int(s["real"].indices[f])
            if c in seen:
                continue
            seen.add(c)
            inside = inside_all[CONCEPTS[c]].reshape(len(photos), -1)
            z_photos = t.stack([topk_encode(img_data["resid"][layer][i].float().to(device) / model["x_scale"], model["W_enc"], model["b_enc"], model["b_pre"], model["k"])[:, f] for i in range(len(photos))])
            in_mean = (z_photos * inside.to(device)).sum(1) / inside.to(device).sum(1).clamp(min=1)
            best_photo = photo_credits.replace_no_derivatives(in_mean.argsort(descending=True), photo_ids, 1)[0]
            z_words = sparse_codes(model, txt_data["resid"][layer][word_test])[:, f]
            which = word_of_token[word_test].to(device)
            per_word = t.stack([z_words[which == w].mean() for w in range(len(WORDS))])
            views.append({"feature": f, "concept": CONCEPTS[c], "photo": photos[best_photo].image, "photo_id": photo_ids[best_photo], "heat": z_photos[best_photo].reshape(utils.GRID, utils.GRID).cpu().numpy(),
                          "mask": inside[best_photo].reshape(utils.GRID, utils.GRID).cpu().numpy(), "words": WORDS, "per_word": per_word.cpu().numpy(),
                          "image_score": float(s["score_img"][c, f]), "word_score": float(s["score_txt"][c, f])})
            if len(views) == n_features:
                break
        return views
    
    
    views = feature_views(sae, LAYER, study[("both", LAYER)])
    utils.plot_signature(views, LAYERS, curve)
    print(photo_credits.pointer(v["photo_id"] for v in views))

# %%

def crosscoder_encode(
    x: Float[Tensor, "batch d_x"], y: Float[Tensor, "batch d_y"], W_x: Float[Tensor, "d_x feature"],
    W_y: Float[Tensor, "d_y feature"], b: Float[Tensor, " feature"], k: int,
) -> Float[Tensor, "batch feature"]:
    """Top-k code of x @ W_x + y @ W_y + b."""
    pre = x @ W_x + y @ W_y + b
    values, indices = pre.topk(k, dim=-1)
    return t.zeros_like(pre).scatter(-1, indices, F.relu(values))


if MAIN:
    tests.test_crosscoder_encode(crosscoder_encode)

# %%

def crosscoder_loss(
    x: Float[Tensor, "batch d_x"], y: Float[Tensor, "batch d_y"], x_hat: Float[Tensor, "batch d_x"], y_hat: Float[Tensor, "batch d_y"],
) -> Float[Tensor, ""]:
    """(squared error of x and y) / (variance of x + variance of y), each variance around its own mean."""
    error = (x - x_hat).pow(2).sum() + (y - y_hat).pow(2).sum()
    total = (x - x.mean(0)).pow(2).sum() + (y - y.mean(0)).pow(2).sum()
    return error / total


if MAIN:
    tests.test_crosscoder_loss(crosscoder_loss)

# %%

def relative_decoder_norm(D_x: Float[Tensor, "feature d_x"], D_y: Float[Tensor, "feature d_y"]) -> Float[Tensor, " feature"]:
    """How much of each feature's decoder weight sits on the x side: 0 = only y, 1 = only x."""
    norm_x, norm_y = D_x.norm(dim=-1), D_y.norm(dim=-1)
    return norm_x / (norm_x + norm_y)


if MAIN:
    tests.test_relative_decoder_norm(relative_decoder_norm)

# %%

if MAIN:
    def fit_crosscoder(x: Tensor, y: Tensor, width: int = 4096, k: int = 32, steps: int = 3000, batch_size: int = 2048, lr: float = 4e-4, seed: int = 0) -> dict:
        """Train a crosscoder on paired rows of x and y (each centred and scaled to a typical entry of 1). Returns its parameters."""
        t.manual_seed(seed)
        mean_x, mean_y = x.mean(0), y.mean(0)
        scale_x = ((x - mean_x).norm(dim=-1).mean() / x.shape[1] ** 0.5).item()
        scale_y = ((y - mean_y).norm(dim=-1).mean() / y.shape[1] ** 0.5).item()
        xs, ys = (x - mean_x) / scale_x, (y - mean_y) / scale_y
        params = {
            "W_x": (t.randn(x.shape[1], width, device=x.device) / x.shape[1] ** 0.5).requires_grad_(),
            "W_y": (t.randn(y.shape[1], width, device=x.device) / y.shape[1] ** 0.5).requires_grad_(),
            "b": t.zeros(width, device=x.device, requires_grad=True),
            "D_x": (t.randn(width, x.shape[1], device=x.device) / x.shape[1] ** 0.5).requires_grad_(),
            "D_y": (t.randn(width, y.shape[1], device=x.device) / y.shape[1] ** 0.5).requires_grad_(),
        }
        optimizer = t.optim.Adam(params.values(), lr=lr)
        for _ in tqdm(range(steps), leave=False):
            rows = t.randint(0, len(xs), (batch_size,), device=x.device)
            z = crosscoder_encode(xs[rows], ys[rows], params["W_x"], params["W_y"], params["b"], k)
            loss = crosscoder_loss(xs[rows], ys[rows], z @ params["D_x"], z @ params["D_y"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return {**{n: p.detach() for n, p in params.items()}, "k": k, "mean_x": mean_x, "mean_y": mean_y, "scale_x": scale_x, "scale_y": scale_y}
    
    
    @t.no_grad()
    def crosscoder_report(model: dict, x: Tensor, y: Tensor) -> dict:
        """Explained variance of each stream from the joint code, and the relative decoder norm of the features that ever fire."""
        xs, ys = (x - model["mean_x"]) / model["scale_x"], (y - model["mean_y"]) / model["scale_y"]
        z = crosscoder_encode(xs, ys, model["W_x"], model["W_y"], model["b"], model["k"])
        norm = relative_decoder_norm(model["D_x"], model["D_y"])
        alive = (z > 0).any(0)
        return {"ev_x": explained_variance(xs, z @ model["D_x"]), "ev_y": explained_variance(ys, z @ model["D_y"]),
                "norm": norm[alive].cpu(), "alive": int(alive.sum())}
    
    
    gen = t.Generator().manual_seed(1)
    n_photos = len(photos)
    rows = t.randint(0, n_photos * utils.BASE_TOKENS, (100_000,), generator=gen)
    photo_of, token_of = rows // utils.BASE_TOKENS, rows % utils.BASE_TOKENS
    other_photo = derange(n_photos, seed=1)[photo_of]
    vision_x = img_data["vision"][photo_of, token_of].float().to(device)
    lm_real = img_data["resid"][LAYER][photo_of, token_of].float().to(device)
    lm_deranged = img_data["resid"][LAYER][other_photo, token_of].float().to(device)
    crosscoders, reports = {}, {}
    for name, y_rows in {"real pairs": lm_real, "deranged pairs": lm_deranged}.items():
        crosscoders[name] = fit_crosscoder(vision_x, y_rows)
        reports[name] = crosscoder_report(crosscoders[name], vision_x[:30_000], y_rows[:30_000])
        r = reports[name]
        exclusive = ((r["norm"] > 0.75) | (r["norm"] < 0.25)).float().mean().item()
        print(f"{name:<15} explained variance: tower {r['ev_x']:.3f}, language model {r['ev_y']:.3f}; exclusive features {exclusive:.3f} of {r['alive']}; median relative norm {r['norm'].median():.2f}")
    utils.plot_relative_norms({k: v["norm"] for k, v in reports.items()})

# %%

def feature_attribution(
    z: Float[Tensor, "position feature"], grad: Float[Tensor, "position d_model"], W_dec: Float[Tensor, "feature d_model"]
) -> Float[Tensor, "position feature"]:
    """Activation x (gradient . decoder row) for every feature at every position."""
    return z * (grad @ W_dec.T)


if MAIN:
    tests.test_feature_attribution(feature_attribution)

# %%

def ablate_features(
    h: Float[Tensor, "position d_model"], z: Float[Tensor, "position feature"], W_dec: Float[Tensor, "feature d_model"], features: list[int]
) -> Float[Tensor, "position d_model"]:
    """h minus the chosen features' contribution, keeping the SAE's error term."""
    if len(features) == 0:
        return h
    return h - z[:, features] @ W_dec[features]


if MAIN:
    tests.test_ablate_features(ablate_features)

# %%

if MAIN:
    QUESTION = "What is the main object in this image? Answer with one word."
    answer_ids = [[tokenizer.encode(w, add_special_tokens=False)[0] for w in {c, c.capitalize()}] for c in WORDS]
    
    
    def class_margin(logits: Float[Tensor, "batch vocab"], true: Int[Tensor, " batch"]) -> Float[Tensor, " batch"]:
        """Log-odds of the correct word against the other 55: log P(correct) - log sum of P(others), over the first tokens of the words."""
        log_p = logits.log_softmax(-1)
        word_log_p = t.stack([log_p[:, ids].logsumexp(-1) for ids in answer_ids], 1)  # (batch, word)
        correct = word_log_p.gather(1, true[:, None])[:, 0]
        others = word_log_p.masked_fill(F.one_hot(true, len(WORDS)).bool(), float("-inf")).logsumexp(-1)
        return correct - others
    
    
    def circuit_study(model: dict, layer: int, eligible: list[int], crossmodal: Tensor, n_features: int = 5, seed: int = 0) -> tuple[dict[str, list[float]], dict[str, float]]:
        """Margins after each edit, for each eligible photo (indices into `photos`), and the share of the chosen features that are cross-modal (`crossmodal`: one bool per feature)."""
        rng = np.random.default_rng(seed)
        W_dec, scale = model["W_dec"], model["x_scale"]
        shares = {"top-5 object features": [], "5 random active features": []}
        results = {name: [] for name in ["clean", "top-5 object features", "5 random active features", "top-5 background features, at background", "top-5 object features, at background", "every active object feature"]}
        for i in tqdm(range(0, len(eligible), 4), desc="photos", leave=False):
            chunk = eligible[i : i + 4]
            batch = vlm.prepare([photos[j].image for j in chunk], [QUESTION] * len(chunk))
            true = t.tensor([WORDS.index(photos[j].main) for j in chunk], device=device)
            logits, extras = vlm.run(batch, grad_layer=layer)
            clean = class_margin(logits, true)
            clean.sum().backward()
            h, grad = extras["grad_hidden"].detach().float() / scale, extras["grad_hidden"].grad.float() * scale  # the stream and its gradient in the SAE's scaling
            for b, j in enumerate(chunk):
                main = class_names.index(photos[j].main)
                inside_tokens = (cover[j, main] >= 0.5).nonzero().squeeze(1)
                background_tokens = (cover[j].max(0).values < 0.01).nonzero().squeeze(1)
                if len(inside_tokens) < 4 or len(background_tokens) < 4:
                    continue
                background_tokens = background_tokens[t.from_numpy(rng.permutation(len(background_tokens))[: len(inside_tokens)])]
                where = {"object": utils.both_view_positions(inside_tokens, batch["image_pos"][b]), "background": utils.both_view_positions(background_tokens, batch["image_pos"][b])}
                codes = {k: topk_encode(h[b, pos], model["W_enc"], model["b_enc"], model["b_pre"], model["k"]) for k, pos in where.items()}
                attribution = {k: feature_attribution(codes[k], grad[b, where[k]], W_dec).sum(0) for k in where}
                active = (codes["object"] > 0).any(0).nonzero().squeeze(1)
                edits = {
                    "top-5 object features": ("object", attribution["object"].topk(n_features).indices.tolist()),
                    "5 random active features": ("object", active[t.from_numpy(rng.permutation(len(active))[:n_features]).to(device)].tolist()),
                    "top-5 background features, at background": ("background", attribution["background"].topk(n_features).indices.tolist()),
                    "top-5 object features, at background": ("background", attribution["object"].topk(n_features).indices.tolist()),
                    "every active object feature": ("object", active.tolist()),
                }
                for name in shares:
                    shares[name].append(crossmodal[t.tensor(edits[name][1], device=crossmodal.device)].float().mean().item())
                results["clean"].append(float(clean[b]))
                single = {k: v[b : b + 1] for k, v in batch.items() if k != "image_pos"}
                for name, (kind, features) in edits.items():
                    pos, z = where[kind], codes[kind]
    
                    def edit(hidden, pos=pos, z=z, features=features):
                        hidden = hidden.clone()
                        hidden[0, pos] = (ablate_features(hidden[0, pos].float() / scale, z, W_dec, features) * scale).to(hidden.dtype)
                        return hidden
    
                    with t.no_grad():
                        logits_edit, _ = vlm.run(single, edits={layer: edit})
                    results[name].append(float(class_margin(logits_edit, true[b : b + 1])[0]))
        return results, {name: float(np.mean(v)) for name, v in shares.items()}

# %%

if MAIN:
    eligible = [j for j, p in enumerate(photos) if p.main in WORDS][:200]
    circuit, cross_share = circuit_study(study[("both", LAYER)]["model"], LAYER, eligible, study[("both", LAYER)]["real"].values >= 0.3)
    clean = np.array(circuit["clean"])
    print(f"{len(clean)} photos; clean margin {clean.mean():.2f} on average, correct (margin above 0) on {(clean > 0).mean():.2f}")
    print(f"{'edit':<42}{'mean margin change':>20}{'answers that turn wrong':>26}")
    for name, values in list(circuit.items())[1:]:
        change = np.array(values) - clean
        print(f"{name:<42}{change.mean():>20.2f}{((clean > 0) & (np.array(values) < 0)).sum() / (clean > 0).sum():>26.2f}")
    print(f"share of the chosen features that are cross-modal (score >= 0.3): top-5 object features {cross_share['top-5 object features']:.2f}, random active features {cross_share['5 random active features']:.2f}")
    utils.plot_ablation(circuit)

# %%

if MAIN:
    @t.no_grad()
    def image_maps(model: dict, layer: int, features: list[int]) -> Float[Tensor, "photo token feature"]:
        """The chosen features' codes on every image token of every photo."""
        maps = []
        for i in range(0, len(photos), 50):
            x = img_data["resid"][layer][i : i + 50].reshape(-1, vlm.d_model).float().to(device) / model["x_scale"]
            z = topk_encode(x, model["W_enc"], model["b_enc"], model["b_pre"], model["k"])[:, features]
            maps.append(z.reshape(-1, utils.BASE_TOKENS, len(features)).cpu())
        return t.cat(maps)
    
    
    def try_word(word: str, layer: int = LAYER, template: str = "What do you think of the {}?", n_features: int = 3):
        """The features that fire most on `word`'s token, and the photos where each fires most."""
        assert len(tokenizer.encode(" " + word, add_special_tokens=False)) == 1, f"{word!r} must be one token"
        model = study[("both", layer)]["model"]
        data = utils.collect_text(vlm, [template.format(word)], [layer], mlp_layer=layer)
        position = word_position(tokenizer, template, word)
        z = sparse_codes(model, data["resid"][layer][position - 1 : position])[0]  # collect_text drops the first token
        top = z.topk(n_features)
        print(f"{word!r}: its strongest features are {top.indices.tolist()} (activations {[round(v, 1) for v in top.values.tolist()]})")
        maps = image_maps(model, layer, top.indices.tolist())
        rankings = maps.max(1).values.argsort(0, descending=True).T  # one row per feature: the photos, strongest first
        strongest = [photo_credits.replace_no_derivatives(ranking, photo_ids, 4) for ranking in rankings]
        utils.show_feature_photos(photos, maps, top.indices.tolist(), top.values.tolist(), strongest)
        print(photo_credits.pointer(photo_ids[i] for row in strongest for i in row))
    
    
    try_word("elephant")

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # lowest to highest, using < or =
    "Q4": "",
    "Q5": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("b", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("B < A = C"),
        "Q4": Interval("a", points=4),
        "Q5": Interval("d", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    QUIZ_SEEDS = [0, 1]
    EDGES = {"Q1": [0.015, 0.025, 0.035, 0.05], "Q2": [0.004, 0.007, 0.014, 0.02], "Q4": [0.55, 0.7, 0.9, 1.1], "Q5": [0.05, 0.15, 0.25, 0.45]}
    EPS_Q3 = 0.01
    
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    def share_crossmodal(layer: int, k: int, seed: int) -> float:
        """Share of the 4,096 features of an SAE (trained on images and words) that are cross-modal at this layer."""
        x = training_set(img_data["resid"][layer], txt_data["resid"][layer])
        model = fit_sparse(x, x, k=k, seed=seed)[0]
        return n_crossmodal(crossmodal_study(model, layer)["real"].values) / 4096
    
    
    # Q1 and Q2 need an SAE at a layer or a k we haven't trained, Q3 a layer-22 transcoder: one extra pass over the photos
    extra_img = utils.collect_images(vlm, photos, [8, 22], mlp_layer=22)
    extra_txt = utils.collect_text(vlm, sentences, [8, 22], mlp_layer=22)
    for l in [8, 22]:
        img_data["resid"][l], txt_data["resid"][l] = extra_img["resid"][l], extra_txt["resid"][l]
    q_runs = {"Q1": [share_crossmodal(LAYER, 64, seed) for seed in QUIZ_SEEDS], "Q2": [share_crossmodal(8, 32, seed) for seed in QUIZ_SEEDS]}
    
    # Q3: explained variance of three sparse models at layer 22, on image tokens
    x22 = training_set(img_data["resid"][22], txt_data["resid"][22])
    sae22 = fit_sparse(x22, x22)[0]
    tc_in, tc_out = training_set(extra_img["mlp_in"], extra_txt["mlp_in"]), training_set(extra_img["mlp_out"], extra_txt["mlp_out"])
    tc22 = fit_sparse(tc_in, tc_out)[0]
    vision_x = img_data["vision"][photo_of, token_of].float().to(device)
    cc22 = fit_crosscoder(vision_x, img_data["resid"][22][photo_of, token_of].float().to(device))
    rows22 = image_eval
    q3 = {
        "A": sparse_ev(sae22, flat(img_data["resid"][22])[rows22], flat(img_data["resid"][22])[rows22]),
        "B": sparse_ev(tc22, flat(extra_img["mlp_in"])[rows22], flat(extra_img["mlp_out"])[rows22]),
        "C": crosscoder_report(cc22, vision_x[:30_000], img_data["resid"][22][photo_of, token_of][:30_000].float().to(device))["ev_y"],
    }
    
    # Q4: the top-5 object features of an SAE that never saw a train photo, on train photos
    held_out = [j for j, p in enumerate(photos) if p.main == "train"]
    keep = ~t.isin(image_rows // utils.BASE_TOKENS, t.tensor(held_out))
    x_unseen = t.cat([flat(img_data["resid"][LAYER])[image_rows[keep]], txt_data["resid"][LAYER][text_rows]]).float().to(device)
    q4_runs = []
    for seed in QUIZ_SEEDS:
        unseen_sae = fit_sparse(x_unseen, x_unseen, seed=seed)[0]
        unseen, _ = circuit_study(unseen_sae, LAYER, held_out, t.zeros(4096, dtype=t.bool, device=device))
        base = np.array(unseen["clean"])
        q4_runs.append(float((base - np.array(unseen["top-5 object features"])).mean()))  # the drop in the margin
    q_runs["Q4"] = q4_runs
    
    # Q5: a crosscoder whose training pairs are half real and half deranged
    half = t.arange(100_000, device=device) % 2 == 0
    mixed_y = t.where(half[:, None], lm_real, lm_deranged)
    q_runs["Q5"] = []
    for seed in QUIZ_SEEDS:
        r = crosscoder_report(fit_crosscoder(vision_x, mixed_y, seed=seed), vision_x[:30_000], mixed_y[:30_000])
        q_runs["Q5"].append(((r["norm"] > 0.75) | (r["norm"] < 0.25)).float().mean().item())
    
    if "reports" in globals():
        N_LESSON14 = n_crossmodal(study[("both", LAYER)]["real"].values)
        is_exclusive = lambda norm: ((norm > 0.75) | (norm < 0.25)).float().mean().item()
        exclusive_real, exclusive_deranged = is_exclusive(reports["real pairs"]["norm"]), is_exclusive(reports["deranged pairs"]["norm"])
    
    
    q = {name: float(np.mean(values)) for name, values in q_runs.items()}
    for name in ["Q1", "Q2", "Q4", "Q5"]:
        letters = [letter(v, EDGES[name]) for v in q_runs[name]]
        print(f"{name}: {[round(v, 4) for v in q_runs[name]]} -> {letters}")
        assert set(letters) == {quiz.questions[name].key}, f"{name}: the seeds disagree with the written key or with each other"
    print("Q3 explained variance at layer 22: " + ", ".join(f"{k}: {v:.3f}" for k, v in q3.items()))
    assert Ranking.from_values(q3, eps=EPS_Q3)._order == quiz.questions["Q3"]._order, "Q3"
    print("The written key matches these runs.")
    if t.cuda.is_available():
        print(f"Peak GPU memory in this notebook: {t.cuda.max_memory_allocated() / 1e9:.1f} GB")
    REFERENCE = {
        "Q1": [("k = 32", N_LESSON14 / 4096)],
        "Q2": [("layer 10", curve[("both", "real")][0] / 4096), ("layer 14", curve[("both", "real")][1] / 4096)],
        "Q4": [("lesson", float((np.array(circuit["clean"]) - np.array(circuit["top-5 object features"])).mean()))],
        "Q5": [("real pairs", exclusive_real), ("deranged pairs", exclusive_deranged)],
    }
    utils.plot_quiz_runs({"Q1": q["Q1"], "Q2": q["Q2"], "Q4": q["Q4"], "Q5": q["Q5"]}, EDGES, REFERENCE, ranking={"A: SAE": q3["A"], "B: transcoder": q3["B"], "C: crosscoder": q3["C"]})

# %%
