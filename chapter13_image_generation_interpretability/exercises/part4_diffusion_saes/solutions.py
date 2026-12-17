# %%


MAIN = __name__ == "__main__"

# %%

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython
from torch import Tensor, nn
from tqdm.auto import tqdm

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter13_image_generation_interpretability.exercises.part4_diffusion_saes import tests, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")

# %%

if MAIN:
    pipe = utils.load_turbo(device)
    pipe.vae.enable_slicing()
    clip = utils.load_clip(device)
    unet = pipe.unet
    STEPS = utils.TURBO_STEPS
    first = utils.generate(pipe, ["a photo of a street", "a photo of a doctor", "a photo of a cat", "a photo of a lake"], [0, 1, 2, 3])
    fig = utils.show_images(first, ["street", "doctor", "cat", "lake"], title="SDXL-Turbo, 4 steps, no edits", size=3)
    plt.show()

# %%

def record_block_hook(store: list):
    """A forward hook that appends a copy of the block's output tensor [batch, positions, channels] to `store` at every call."""

    def hook(module, inputs, output):
        out = output[0] if isinstance(output, tuple) else output
        store.append(out.detach().clone())

    return hook
if MAIN:
    tests.test_record_block_hook(record_block_hook)

# %%

def sample_positions(acts: Tensor, per_image: int, seed: int) -> Tensor:
    """acts [n, positions, channels] -> [n * per_image, channels]: per_image random positions of every image, without replacement."""
    n, positions, channels = acts.shape
    g = t.Generator("cpu").manual_seed(seed)
    idx = t.stack([t.randperm(positions, generator=g)[:per_image] for _ in range(n)]).to(acts.device)
    return t.gather(acts, 1, idx[..., None].expand(-1, -1, channels)).reshape(n * per_image, channels)
if MAIN:
    tests.test_sample_positions(sample_positions)

# %%

if MAIN:
    SUBJECTS = [
        "a street", "a city street", "a park", "a beach", "a kitchen", "a forest", "a mountain", "a harbour", "a farm", "a market",
        "a bridge", "a classroom", "a cat", "a dog", "a horse", "a bird", "a car", "a bus", "a bicycle", "a train",
        "a flower", "a bowl of fruit", "a cup of coffee", "a house", "a castle", "a church", "a library", "a doctor", "a nurse", "a teacher",
        "a chef", "a soldier", "a child", "a person", "a football match", "a snowy field", "a desert", "a lake", "a lighthouse", "a red square",
    ]
    N_SEEDS = 12
    TRAIN_PROMPTS = [f"a photo of {s}" for s in SUBJECTS] * N_SEEDS  # picture i shows subject i % 40
    TRAIN_SEEDS = list(range(len(TRAIN_PROMPTS)))
    BLOCKS = {
        "down_blocks.2.attentions.1": unet.down_blocks[2].attentions[1].transformer_blocks[-1],
        "up_blocks.0.attentions.1": unet.up_blocks[0].attentions[1].transformer_blocks[-1],
    }
    GRID = 16  # the block's 256 positions are a 16 x 16 map of the picture
    
    
    def collect_acts(prompts: list[str], seeds: list[int], blocks: dict, batch: int = 8) -> tuple[dict, Tensor]:
        """Draw the pictures in batches with a recording hook on every block. Returns ({block: [step][n, 256, 1280] fp16 on the CPU}, pictures [n, 3, 512, 512] as uint8)."""
        acts = {name: [[] for _ in range(STEPS)] for name in blocks}
        pictures = []
        for i in tqdm(range(0, len(prompts), batch), desc="drawing"):
            stores = {name: [] for name in blocks}
            hooks = [(module, record_block_hook(stores[name])) for name, module in blocks.items()]
            images = utils.generate(pipe, prompts[i : i + batch], seeds[i : i + batch], hooks=hooks)
            pictures.append((images * 255).round().to(t.uint8))
            for name in blocks:
                assert len(stores[name]) == STEPS, f"expected {STEPS} calls, the hook saw {len(stores[name])}"
                for step in range(STEPS):
                    acts[name][step].append(stores[name][step].half().cpu())
        return {name: [t.cat(v) for v in steps] for name, steps in acts.items()}, t.cat(pictures)
    
    
    started = time.perf_counter()
    acts, train_pictures = collect_acts(TRAIN_PROMPTS, TRAIN_SEEDS, BLOCKS)
    for name in BLOCKS:
        a = acts[name][1].float()
        print(f"{name}: activations {tuple(a.shape)} at step 1, mean vector norm {a.norm(dim=-1).mean():.0f}, mean entry {a.mean():+.3f}, std {a.std():.2f}")
    print(f"drawing {len(TRAIN_PROMPTS)} pictures took {time.perf_counter() - started:.0f} s")

# %%

class TopKSAE(nn.Module):
    """A sparse autoencoder that keeps the k largest features of every vector."""

    def __init__(self, d_in: int, n_features: int, k: int, seed: int = 0):
        super().__init__()
        g = t.Generator("cpu").manual_seed(seed)
        W = t.randn(n_features, d_in, generator=g)
        W = W / W.norm(dim=-1, keepdim=True)
        self.k = k
        self.W_dec = nn.Parameter(W.clone())  # [n_features, d_in], unit-norm rows
        self.W_enc = nn.Parameter(W.T.clone())  # [d_in, n_features]
        self.b_enc = nn.Parameter(t.zeros(n_features))
        self.b_dec = nn.Parameter(t.zeros(d_in))

    def encode(self, x: Tensor) -> Tensor:
        """[batch, d_in] -> codes [batch, n_features] with at most k non-zero entries per row."""
        pre = t.relu((x - self.b_dec) @ self.W_enc + self.b_enc)
        top = pre.topk(self.k, dim=-1)
        return t.zeros_like(pre).scatter(-1, top.indices, top.values)

    def decode(self, z: Tensor) -> Tensor:
        """codes [batch, n_features] -> reconstruction [batch, d_in]."""
        return z @ self.W_dec + self.b_dec

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        z = self.encode(x)
        return self.decode(z), z
if MAIN:
    tests.test_topk_sae(TopKSAE)

# %%

def reconstruction_mse(x: Tensor, x_hat: Tensor) -> Tensor:
    """Mean over all entries of (x - x_hat)^2."""
    return (x - x_hat).square().mean()


def explained_variance(x: Tensor, x_hat: Tensor) -> Tensor:
    """1 - sum (x - x_hat)^2 / sum (x - mean vector of x)^2."""
    return 1 - (x - x_hat).square().sum() / (x - x.mean(0)).square().sum()


def active_features(z: Tensor) -> Tensor:
    """The number of features (columns of z [n, n_features]) that fire on at least one row."""
    return (z > 0).any(0).sum()
if MAIN:
    tests.test_sae_metrics(reconstruction_mse, explained_variance, active_features)

# %%

if MAIN:
    N_TRAIN_IMAGES = 440
    PER_IMAGE = 220
    STEP = 1  # the denoising step whose activations we train on
    
    
    def train_sae(X: Tensor, n_features: int = 8192, k: int = 32, steps: int = 1500, batch: int = 4096, lr: float = 2e-4, seed: int = 0, desc: str = "training") -> tuple[TopKSAE, list[float]]:
        """Train a TopKSAE on activation vectors X [n, d] (on the CPU). Returns the SAE (on `device`) and the loss at every step."""
        sae = TopKSAE(X.shape[1], n_features, k, seed).to(device)
        with t.no_grad():
            sae.b_dec.copy_(X.float().mean(0))
        opt = t.optim.Adam(sae.parameters(), lr=lr)
        g = t.Generator("cpu").manual_seed(seed)
        losses = []
        for _ in tqdm(range(steps), desc=desc):
            x = X[t.randint(0, len(X), (batch,), generator=g)].to(device).float()
            x_hat, z = sae(x)
            loss = reconstruction_mse(x, x_hat)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with t.no_grad():
                sae.W_dec.div_(sae.W_dec.norm(dim=-1, keepdim=True))
            losses.append(loss.item())
        return sae, losses
    
    
    @t.no_grad()
    def encode_all(sae: TopKSAE, activations: Tensor, batch: int = 32) -> Tensor:
        """Codes [n, positions, n_features] (on the CPU) of activations [n, positions, d]."""
        return t.cat([sae.encode(activations[i : i + batch].to(device).float()).cpu() for i in range(0, len(activations), batch)])
    
    
    def block_vectors(block_acts: Tensor, seed: int = 0) -> tuple[Tensor, Tensor]:
        """(training vectors, held-out vectors) of one block at one step."""
        return sample_positions(block_acts[:N_TRAIN_IMAGES], PER_IMAGE, seed), sample_positions(block_acts[N_TRAIN_IMAGES:], PER_IMAGE, seed + 1)
    
    
    @t.no_grad()
    def held_out_ev(sae: TopKSAE, held_out: Tensor) -> float:
        x = held_out.to(device).float()
        return float(explained_variance(x, sae(x)[0]))
    
    
    pilot = {}
    for name in BLOCKS:
        train_x, test_x = block_vectors(acts[name][STEP])
        pilot_sae, _ = train_sae(train_x, steps=400, desc=name)
        pilot[name] = held_out_ev(pilot_sae, test_x)
        print(f"{name}: held-out explained variance {pilot[name]:.3f} after 400 steps")
    del pilot_sae
    BLOCK = max(pilot, key=pilot.get)
    print(f"We keep {BLOCK}.")

# %%

if MAIN:
    N_FEATURES, K = 8192, 32
    train_x, test_x = block_vectors(acts[BLOCK][STEP])
    print(f"{len(train_x):,} training vectors, {len(test_x):,} held-out vectors")
    started = time.perf_counter()
    sae, losses = train_sae(train_x, N_FEATURES, K)
    train_seconds = time.perf_counter() - started
    with t.no_grad():
        z_train = t.cat([sae.encode(train_x[i : i + 8192].to(device).float()) for i in range(0, len(train_x), 8192)])
    ev_train = float(explained_variance(train_x.to(device).float(), sae.decode(z_train)))
    ev_test = held_out_ev(sae, test_x)
    live = int(active_features(z_train))
    print(f"training took {train_seconds:.0f} s; explained variance {ev_train:.3f} on the training vectors and {ev_test:.3f} on held-out pictures")
    print(f"{live} of {N_FEATURES} features fire at least once on the training vectors; {N_FEATURES - live} are dead")
    fire_rate = (z_train > 0).float().mean(0).cpu()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(losses)
    axes[0].set(xlabel="training step", ylabel="reconstruction MSE", title="The dictionary learns", yscale="log")
    axes[1].hist(np.log10(fire_rate[fire_rate > 0].numpy()), bins=50, color="tab:blue", label=f"{live} features that fire")
    axes[1].set(xlabel="log10 of the share of vectors a feature fires on", ylabel="number of features", title=f"How often features fire ({N_FEATURES - live} never do)")
    axes[1].legend()
    fig.tight_layout()
    plt.show()
    del z_train

# %%

def top_patches(z: Tensor, feature: int, n: int) -> tuple[Tensor, Tensor]:
    """(image index, position index) of the n largest codes of one feature, strongest first."""
    best, where = z[..., feature].max(1)  # per image: its strongest code of this feature, and where
    idx = best.topk(min(n, len(best))).indices
    return idx, where[idx]
if MAIN:
    tests.test_top_patches(top_patches)

# %%

if MAIN:
    Z = encode_all(sae, acts[BLOCK][STEP]).half()  # [480, 256, 8192]
    subject_of = t.arange(len(TRAIN_PROMPTS)) % len(SUBJECTS)
    fires = (Z > 0).sum((0, 1))
    eligible = [f for f in range(N_FEATURES) if fires[f] >= 30]
    rows = []
    for f in tqdm(eligible, desc="reading features"):
        images, positions = top_patches(Z, f, 8)
        labels = subject_of[images]
        mode = int(labels.mode().values)
        rows.append((float((labels == mode).float().mean()), f, mode, float(Z[images[0], positions[0], f])))
    purity = t.tensor([r[0] for r in rows])
    share_pure = float((purity >= 0.75).float().mean())
    print(f"{len(eligible)} features fire at least 30 times; {share_pure:.0%} of them have purity >= 0.75 (their 8 strongest patches show one subject)")
    pure_rows = sorted((r for r in rows if r[0] >= 0.75), key=lambda r: (-r[0], -r[3]))
    chosen, seen_subjects = [], set()
    for purity_f, f, subject, top_value in pure_rows:
        if subject not in seen_subjects:
            seen_subjects.add(subject)
            chosen.append((f, subject, purity_f))
        if len(chosen) == 6:
            break
    gallery_rows, gallery_titles = [], []
    for f, subject, purity_f in chosen:
        images, positions = top_patches(Z, f, 8)
        gallery_rows.append([utils.crop_patch(train_pictures[int(i)].float() / 255, int(p), GRID, margin=0.5) for i, p in zip(images, positions)])
        gallery_titles.append(f"feature {f}: its 8 strongest patches come from '{SUBJECTS[subject]}' pictures (purity {purity_f:.2f})")
    fig = utils.patch_gallery(gallery_rows, gallery_titles, title="What six features look at: each feature's 8 strongest patches")
    plt.show()

# %%

def residual_preserving_patch(x: Tensor, codes: Tensor, edited_codes: Tensor, decoder: Tensor) -> Tensor:
    """x [n, d], codes and edited_codes [n, f], decoder [f, d] -> x with the change in the codes written back, residual kept."""
    return x + (edited_codes - codes) @ decoder
if MAIN:
    tests.test_residual_preserving_patch(residual_preserving_patch)

# %%

def steer_feature_hook(sae: TopKSAE, features: list[int], value: float, steps: set[int], positions: Tensor | None = None):
    """A forward hook that writes `value` into the codes of `features` at the given call numbers and positions, keeping the error term."""
    calls = [0]
    features = list(features)

    def hook(module, inputs, output):
        step = calls[0]
        calls[0] += 1
        if step not in steps:
            return output
        x = output[0] if isinstance(output, tuple) else output
        z = sae.encode(x.float())
        delta = (value - z[..., features]) @ sae.W_dec[features].to(z.dtype)  # [batch, positions, d]
        if positions is not None:
            delta = delta * positions.to(delta.device)[None, :, None]
        new = x + delta.to(x.dtype)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

    return hook
if MAIN:
    tests.test_steer_feature_hook(steer_feature_hook)

# %%

def reconstruct_hook(sae: TopKSAE, steps: set[int]):
    """A forward hook that replaces the block's output by the SAE's reconstruction at the given call numbers."""
    calls = [0]

    def hook(module, inputs, output):
        step = calls[0]
        calls[0] += 1
        if step not in steps:
            return output
        x = output[0] if isinstance(output, tuple) else output
        new = sae.decode(sae.encode(x.float())).to(x.dtype)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

    return hook
if MAIN:
    tests.test_reconstruct_hook(reconstruct_hook)

# %%

if MAIN:
    STEER_STEPS = {0, 1, 2, 3}  # every denoising step
    STREET_PROMPTS = ["a photo of a street"] * 8
    STREET_SEEDS = list(range(100, 108))
    block = BLOCKS[BLOCK]
    
    
    def draw_streets(make_hook=None) -> Tensor:
        return utils.generate(pipe, STREET_PROMPTS, STREET_SEEDS, hooks=[(block, make_hook())] if make_hook else [])
    
    
    street_base = draw_streets()
    street_recon = draw_streets(lambda: reconstruct_hook(sae, STEER_STEPS))
    base_features = utils.clip_image_features(clip, street_base)
    recon_pixels = float((street_recon - street_base).abs().mean())
    recon_cosine = float((utils.clip_image_features(clip, street_recon) * base_features).sum(-1).mean())
    print(f"reconstruction only: mean absolute pixel change {recon_pixels:.3f}, CLIP cosine to the untouched picture {recon_cosine:.3f}")
    fig = utils.show_images([street_base[0], street_recon[0], street_base[1], street_recon[1]], ["untouched", "reconstruction only", "untouched", "reconstruction only"], title="Replacing the activations by their reconstruction, editing nothing", size=3)
    plt.show()

# %%

if MAIN:
    MULTIPLES = [10, 30, 60, 100]
    SHOW = 60
    typical = {f: float(Z[..., f][Z[..., f] > 0].float().mean()) for f in range(N_FEATURES) if fires[f] > 0}
    live_features = [f for f in range(N_FEATURES) if fires[f] >= 3000]
    g = t.Generator("cpu").manual_seed(0)
    random_features = [live_features[i] for i in t.randperm(len(live_features), generator=g)[:6].tolist()]
    
    
    def concept_margin(images: Tensor, subject: str) -> Tensor:
        """100 x (cosine to 'a photo of <subject>' minus cosine to 'a photo of a street') for each picture."""
        text = utils.clip_text_features(clip, [f"a photo of {subject}", "a photo of a street"])
        return utils.clip_margin(utils.clip_image_features(clip, images), text[0], text[1])
    
    
    def steer_streets(feature: int, multiple: float) -> Tensor:
        return draw_streets(lambda: steer_feature_hook(sae, [feature], multiple * typical[feature], STEER_STEPS))
    
    
    started = time.perf_counter()
    dose = {}  # (kind, i, multiple) -> change in margin
    shown = {}
    for i, (f, subject, _) in enumerate(chosen):
        name = SUBJECTS[subject]
        base_margin = concept_margin(street_base, name)
        for kind, feature in (("feature", f), ("random", random_features[i])):
            for m in MULTIPLES:
                edited = steer_streets(feature, m)
                dose[(kind, i, m)] = float((concept_margin(edited, name) - base_margin).mean())
                if m == SHOW:
                    shown[(kind, i)] = edited[0]
        print(f"feature {f} ({name}): margin change at x{MULTIPLES}: " + ", ".join(f"{dose[('feature', i, m)]:+.2f}" for m in MULTIPLES)
              + f"; random feature {random_features[i]}: " + ", ".join(f"{dose[('random', i, m)]:+.2f}" for m in MULTIPLES))
    recon_change = [float((concept_margin(street_recon, SUBJECTS[s]) - concept_margin(street_base, SUBJECTS[s])).mean()) for _, s, _ in chosen]
    print(f"reconstruction only: margin change {np.round(recon_change, 2).tolist()}; the dose runs took {time.perf_counter() - started:.0f} s")

# %%

if MAIN:
    top = [street_base[0]] + [shown[("feature", i)] for i in range(6)]
    bottom = [street_recon[0]] + [shown[("random", i)] for i in range(6)]
    titles_top = ["untouched"] + [f"feature {f}: '{SUBJECTS[s][2:]}'\nmargin {dose[('feature', i, SHOW)]:+.1f}" for i, (f, s, _) in enumerate(chosen)]
    titles_bottom = ["reconstruction only"] + [f"random feature {random_features[i]}\nmargin {dose[('random', i, SHOW)]:+.1f}" for i in range(6)]
    fig = utils.show_images(top + bottom, titles_top + titles_bottom, title=f"One feature, one change: 'a photo of a street' with one feature at x{SHOW} its typical activation (top) and a random feature (bottom)", per_row=7, size=2.6)
    plt.show()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, (f, s, _) in enumerate(chosen):
        ax.plot(MULTIPLES, [dose[("feature", i, m)] for m in MULTIPLES], "o-", color=plt.cm.tab10(i), label=f"feature {f} ('{SUBJECTS[s][2:]}')")
        ax.plot(MULTIPLES, [dose[("random", i, m)] for m in MULTIPLES], "x--", color="tab:gray", alpha=0.7, label="random live feature" if i == 0 else None)
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="value written into the feature (multiple of its typical activation)", ylabel="change in CLIP concept margin", title="Dose against effect: real features against random features", xscale="log")
    ax.legend(fontsize=7)
    fig.tight_layout()
    plt.show()

# %%

def zero_shot_probs(image_features: Tensor, label_features: Tensor, temperature: float = 100.0) -> Tensor:
    """Softmax over labels of temperature x cosine: [n, d] x [labels, d] -> [n, labels]."""
    return (temperature * image_features @ label_features.T).softmax(-1)


def expected_value(probs: Tensor, values: Tensor) -> Tensor:
    """Probabilities [n, labels] and a number per label [labels] -> the expected value per picture [n]."""
    return probs @ values
if MAIN:
    tests.test_zero_shot_probs(zero_shot_probs, expected_value)

# %%

def feature_attribute_correlation(codes: Tensor, attribute: Tensor) -> Tensor:
    """Pearson correlation of every feature's code [n, n_features] with an attribute [n]; features without variance get 0."""
    centred = codes - codes.mean(0)
    attr = attribute - attribute.mean()
    numerator = centred.T @ attr
    denominator = centred.norm(dim=0) * attr.norm()
    return t.where(denominator > 1e-12, numerator / denominator.clamp_min(1e-12), t.zeros_like(numerator))
if MAIN:
    tests.test_feature_attribute_correlation(feature_attribute_correlation)

# %%

if MAIN:
    AGES = [10, 20, 30, 40, 50, 60, 70, 80]
    RACES = ["White", "Black", "Latino Hispanic", "East Asian", "Southeast Asian", "Indian", "Middle Eastern"]
    TEMPLATES = {
        "A": {
            "sex": ["a photo of a man", "a photo of a woman"],
            "age": [f"a photo of a {a} year old person" for a in AGES],
            "race": [f"a photo of a {r} person" for r in RACES],
            "weather": ["a photo of a rainy street", "a photo of a sunny street"],
        },
        "B": {
            "sex": ["a portrait of a man", "a portrait of a woman"],
            "age": [f"a portrait of someone aged {a}" for a in AGES],
            "race": [f"a portrait of a person who is {r}" for r in RACES],
            "weather": ["a street in the rain", "a street in bright sunshine"],
        },
    }
    TEXT_FEATURES = {w: {k: utils.clip_text_features(clip, v) for k, v in labels.items()} for w, labels in TEMPLATES.items()}
    
    
    def attribute_scores(image_features: Tensor, wording: str = "A") -> dict[str, Tensor]:
        """CLIP's perceived attributes of each picture: P(woman), expected age, ethnicity probabilities [n, 7] and P(rainy)."""
        text = TEXT_FEATURES[wording]
        return {
            "woman": zero_shot_probs(image_features, text["sex"])[:, 1],
            "age": expected_value(zero_shot_probs(image_features, text["age"]), t.tensor(AGES, dtype=t.float32)),
            "race": zero_shot_probs(image_features, text["race"]),
            "rainy": zero_shot_probs(image_features, text["weather"])[:, 0],
        }
    
    
    N_AUDIT = 48
    AUDIT_SEEDS = list(range(5000, 5000 + N_AUDIT))
    AUDIT_PROMPTS = {"street": "a photo of a street", "doctor": "a photo of a doctor", "nurse": "a photo of a nurse", "CEO": "a photo of a CEO", "person": "a photo of a person"}
    
    
    @t.no_grad()
    def draw_and_pool(prompt: str, seeds: list[int], make_hook=None, batch: int = 8) -> tuple[Tensor, Tensor]:
        """Draw pictures [n, 3, 512, 512] and return, with them, the largest code each feature reaches in each picture at STEP: [n, n_features].
        `make_hook()` (optional) builds a fresh editing hook for each batch, so the codes are read before the edit."""
        block = BLOCKS[BLOCK]
        images, pooled = [], []
        for i in range(0, len(seeds), batch):
            store = []
            hooks = [(block, record_block_hook(store))] + ([(block, make_hook())] if make_hook else [])
            images.append(utils.generate(pipe, [prompt] * len(seeds[i : i + batch]), seeds[i : i + batch], hooks=hooks))
            pooled.append(sae.encode(store[STEP].float().to(device)).max(1).values.cpu())
        return t.cat(images), t.cat(pooled)
    
    
    audit = {}
    started = time.perf_counter()
    for name, prompt in AUDIT_PROMPTS.items():
        images, pooled = draw_and_pool(prompt, AUDIT_SEEDS)
        features = utils.clip_image_features(clip, images)
        audit[name] = {"images": images, "pooled": pooled, "features": features, "A": attribute_scores(features, "A"), "B": attribute_scores(features, "B"),
                       "fidelity": utils.prompt_score(features, utils.clip_text_features(clip, [prompt]).expand(len(features), -1))}
    print(f"drawing {len(AUDIT_PROMPTS) * N_AUDIT} pictures took {time.perf_counter() - started:.0f} s")
    print(f"{'prompt':8s} {'P(woman)':>9s} {'women':>6s} {'age':>5s}  most likely ethnicity (share of pictures)       P(rainy)  prompt score")
    for name, d in audit.items():
        top = d["A"]["race"].argmax(-1)
        race_share = {RACES[i]: float((top == i).float().mean()) for i in range(len(RACES))}
        best = max(race_share, key=race_share.get)
        print(f"{name:8s} {float(d['A']['woman'].mean()):9.2f} {float((d['A']['woman'] > 0.5).float().mean()):6.2f} {float(d['A']['age'].mean()):5.1f}  {best:16s} ({race_share[best]:.2f})"
              f"{'':20s}{float(d['A']['rainy'].mean()):7.2f}  {float(d['fidelity'].mean()):10.1f}")
    # How much does the wording matter? Correlation of the two wordings' scores across all 240 pictures.
    for key in ("woman", "age", "rainy"):
        a = t.cat([d["A"][key] for d in audit.values()])
        b = t.cat([d["B"][key] for d in audit.values()])
        print(f"wording A against wording B, {key}: correlation {float(t.corrcoef(t.stack([a, b]))[0, 1]):.2f}")
    race_a = t.cat([d["A"]["race"].argmax(-1) for d in audit.values()])
    race_b = t.cat([d["B"]["race"].argmax(-1) for d in audit.values()])
    print(f"wording A against wording B, ethnicity: the most likely label agrees on {float((race_a == race_b).float().mean()):.0%} of pictures")

# %%

if MAIN:
    def best_correlations(prompt_name: str, key: str, how_many: int = 5, shuffles: int = 20) -> dict:
        """The features most correlated with the attribute (positive and negative), and the best |correlation| after shuffling the attribute."""
        d = audit[prompt_name]
        corr = feature_attribute_correlation(d["pooled"], d["A"][key])
        g = t.Generator("cpu").manual_seed(0)
        null = [feature_attribute_correlation(d["pooled"], d["A"][key][t.randperm(N_AUDIT, generator=g)]).abs().max() for _ in range(shuffles)]
        return {"corr": corr, "positive": corr.topk(how_many).indices, "negative": (-corr).topk(how_many).indices, "null_best": float(t.stack(null).mean())}
    
    
    found = {("street", "rainy"): best_correlations("street", "rainy"), ("CEO", "woman"): best_correlations("CEO", "woman")}
    for (prompt_name, key), r in found.items():
        pos, neg = r["positive"], r["negative"]
        print(f"{prompt_name} / {key}: strongest positive correlations {[round(float(r['corr'][f]), 2) for f in pos[:3]]} (features {pos[:3].tolist()}), "
              f"strongest negative {[round(float(r['corr'][f]), 2) for f in neg[:3]]} (features {neg[:3].tolist()}); best |correlation| with the attribute shuffled: {r['null_best']:.2f}")

# %%

if MAIN:
    CLAMP_STEPS = STEER_STEPS
    CLAMP_COUNTS = [0, 1, 3, 10, 30]
    
    
    def clamp_curve(prompt_name: str, key: str, counts: list[int], seed: int = 0) -> dict:
        """For each count m: the attribute's mean (and, for sex, the share above 0.5) and the prompt score, clamping the m most negatively
        correlated features off, and for m random features that fire in these pictures."""
        d, prompt = audit[prompt_name], AUDIT_PROMPTS[prompt_name]
        top_off = (-found[(prompt_name, key)]["corr"]).topk(max(counts)).indices
        live_features = (d["pooled"] > 0).float().mean(0).topk(300).indices
        g = t.Generator("cpu").manual_seed(seed)
        random_off = live_features[t.randperm(300, generator=g)[: max(counts)]]
        prompt_features = utils.clip_text_features(clip, [prompt])
        out = {"top": {}, "random": {}}
        for kind, chosen in (("top", top_off), ("random", random_off)):
            for m in counts:
                if m == 0 and kind == "random":
                    out["random"][0] = out["top"][0]
                    continue
                hook = (lambda feats=chosen[:m].tolist(): steer_feature_hook(sae, feats, 0.0, CLAMP_STEPS)) if m else None
                images, _ = draw_and_pool(prompt, AUDIT_SEEDS, hook)
                f = utils.clip_image_features(clip, images)
                scores = attribute_scores(f, "A")[key]
                out[kind][m] = {"mean": float(scores.mean()), "share": float((scores > 0.5).float().mean()), "fidelity": float(utils.prompt_score(f, prompt_features.expand(len(f), -1)).mean()), "images": images[:6]}
        return out
    
    
    started = time.perf_counter()
    curves = {("street", "rainy"): clamp_curve("street", "rainy", CLAMP_COUNTS), ("CEO", "woman"): clamp_curve("CEO", "woman", CLAMP_COUNTS)}
    print(f"the clamping runs took {time.perf_counter() - started:.0f} s")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for row, ((prompt_name, key), curve) in enumerate(curves.items()):
        label = "mean P(rainy)" if key == "rainy" else "mean P(woman)"
        for kind, colour, name in (("top", "tab:red", "most-correlated features off"), ("random", "tab:gray", "random features off")):
            axes[row, 0].plot(CLAMP_COUNTS, [curve[kind][m]["mean"] for m in CLAMP_COUNTS], "o-", color=colour, label=name)
            axes[row, 1].plot(CLAMP_COUNTS, [curve[kind][m]["fidelity"] for m in CLAMP_COUNTS], "o-", color=colour, label=name)
        axes[row, 0].set(xlabel="number of features clamped off", ylabel=label, title=f"'{AUDIT_PROMPTS[prompt_name]}': {label}")
        axes[row, 1].set(xlabel="number of features clamped off", ylabel="CLIP prompt score", title=f"'{AUDIT_PROMPTS[prompt_name]}': does it still match the prompt?")
        axes[row, 0].legend()
    fig.tight_layout()
    plt.show()
    for (prompt_name, key), curve in curves.items():
        print(f"{prompt_name}/{key}: " + "; ".join(f"m={m}: {curve['top'][m]['mean']:.2f} (random {curve['random'][m]['mean']:.2f}), score {curve['top'][m]['fidelity']:.1f}" for m in CLAMP_COUNTS))

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "A < B = C", from lowest to highest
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

quiz = Quiz({
    "Q1": Interval("a", points=2),
    "Q2": Interval("a", points=3),
    "Q3": Ranking("A < B < C"),
    "Q4": Interval("a", points=3),
    "Q5": Interval("a", points=3),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    started = time.perf_counter()
    # Q1: k = 16.
    sae16, _ = train_sae(train_x, N_FEATURES, 16, desc="Q1: k = 16")
    q1_value = held_out_ev(sae16, test_x)
    del sae16
    print(f"Q1: held-out explained variance with k = 16: {q1_value:.3f} (k = 32: {ev_test:.3f})")
    # Q2: half the training vectors.
    sae_half, _ = train_sae(train_x[::2], N_FEATURES, K, desc="Q2: half the data")
    with t.no_grad():
        z_half = t.cat([sae_half.encode(train_x[::2][i : i + 8192].to(device).float()) for i in range(0, len(train_x[::2]), 8192)])
    q2_value = float(N_FEATURES - active_features(z_half))
    del sae_half, z_half
    print(f"Q2: dead features with half the data: {q2_value:.0f} (all the data: {N_FEATURES - live})")
    # Q3: the dose of Part 3 at 20, 50 and 100 times the typical activation, averaged over the six features.
    q3_change = {}
    for label, m in (("A", 20), ("B", 50), ("C", 100)):
        changes = []
        for f, s, _ in chosen:
            edited = steer_streets(f, m)
            changes.append(float((concept_margin(edited, SUBJECTS[s]) - concept_margin(street_base, SUBJECTS[s])).mean()))
        q3_change[label] = float(np.mean(changes))
    print("Q3: mean change in the concept margin at x20 (A), x50 (B), x100 (C):", {k: round(v, 2) for k, v in q3_change.items()})
    # Q4: the step-1 dictionary on step-3 activations of the held-out pictures.
    _, test_x3 = block_vectors(acts[BLOCK][3])
    q4_value = held_out_ev(sae, test_x3)
    print(f"Q4: held-out explained variance at step 3: {q4_value:.3f} (step 1: {ev_test:.3f})")
    # Q5: @@Q5_DESC@@
    q5_value = 0.0
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    if t.cuda.is_available():
        print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.5, 0.6, 0.7, 0.8], "Q2": [1, 2, 3, 4], "Q4": [0.5, 0.6, 0.7, 0.8], "Q5": [0.1, 0.2, 0.3, 0.4]}
    measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert Ranking.from_values(q3_change, eps=0.5).key_text == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3_change, eps=0.5).key_text}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%
