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
    fig = utils.show_images(first, ["street", "doctor", "cat", "lake"], title="SDXL-Turbo, 4 steps, no edits", size=2.6)
    utils.show(fig)

# %%

def record_block_hook(store: list):
    """A forward hook that appends a copy of the block's output tensor [batch, positions, channels] to `store` at every call."""

    def hook(module, inputs, output):
        out = output[0] if isinstance(output, tuple) else output  # some diffusers modules return a one-element tuple
        store.append(out.detach().clone())  # a copy, so that a later in-place edit can't change the recording

    return hook


if MAIN:
    tests.test_record_block_hook(record_block_hook)

# %%

if MAIN:
    block = unet.down_blocks[2].attentions[1].transformer_blocks[-1]
    STEP = 1  # the denoising step (0 to 3) we'll study
    GRID = 16  # a block's 256 positions are a 16 x 16 map of the picture
    store = []
    four_prompts = ["a photo of a street", "a photo of a doctor", "a photo of a cat", "a photo of a lake"]  # the pictures above
    utils.generate(pipe, four_prompts, [0, 1, 2, 3], hooks=[(block, record_block_hook(store))])
    x = store[STEP].float()  # [4, 256, 1280]
    print(f"the hook saw {len(store)} calls; the output at step {STEP} has shape {tuple(x.shape)}")
    flat = x.flatten(0, 1) - x.mean((0, 1))
    components = t.linalg.eigh(flat.T @ flat).eigenvectors[:, -3:].flip(-1)  # eigh sorts upwards, so the top three come last
    components = components * components.sum(0).sign()  # a component's sign is arbitrary: fix it, so that the colours are the same every time
    colours = (flat @ components).reshape(4, GRID, GRID, 3)
    low, high = colours.quantile(0.02, dim=1).amin((0, 1)), colours.quantile(0.98, dim=1).amax((0, 1))
    maps = ((colours - low) / (high - low)).clamp(0, 1).permute(0, 3, 1, 2).cpu()
    titles = ["street", "doctor", "cat", "lake"] + ["256 vectors as colours"] * 4
    fig = utils.show_images(list(first) + list(maps), titles, title="What the block computes, cell by cell", per_row=4, size=2.6)
    utils.show(fig)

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

SUBJECTS = [
    "a street", "a city street", "a park", "a beach", "a kitchen", "a forest", "a mountain", "a harbour", "a farm", "a market",
    "a bridge", "a classroom", "a cat", "a dog", "a horse", "a bird", "a car", "a bus", "a bicycle", "a train",
    "a flower", "a bowl of fruit", "a cup of coffee", "a house", "a castle", "a church", "a library", "a doctor", "a nurse", "a teacher",
    "a chef", "a soldier", "a child", "a person", "a football match", "a snowy field", "a desert", "a lake", "a lighthouse", "a red square",
]
PICTURE_SETS = {"train": range(0, 440), "new": range(20_000, 20_320)}  # seeds


def subjects_of(seeds) -> Tensor:
    """The subject number of each picture."""
    return t.tensor([seed % len(SUBJECTS) for seed in seeds])

# %%

if MAIN:
    def collect_acts(seeds, batch: int = 8) -> tuple[list[Tensor], Tensor]:
        """Draw 'a photo of <subject>' for every seed with the recording hook on the block.
        Returns its activations, one [n, 256, 1280] tensor per step (fp16, on the CPU), and the pictures [n, 3, 512, 512] as uint8."""
        seeds = list(seeds)
        acts, pictures = [[] for _ in range(STEPS)], []
        for i in tqdm(range(0, len(seeds), batch), desc="drawing"):
            chunk, store = seeds[i : i + batch], []
            images = utils.generate(pipe, [f"a photo of {SUBJECTS[s % len(SUBJECTS)]}" for s in chunk], chunk, hooks=[(block, record_block_hook(store))])
            pictures.append((images * 255).round().to(t.uint8))
            for step in range(STEPS):
                acts[step].append(store[step].half().cpu())
        return [t.cat(a) for a in acts], t.cat(pictures)
    
    
    started = time.perf_counter()
    train_acts, _ = collect_acts(PICTURE_SETS["train"])
    new_acts, new_pictures = collect_acts(PICTURE_SETS["new"])
    print(f"training activations at step {STEP}: {tuple(train_acts[STEP].shape)}, mean vector length {train_acts[STEP].float().norm(dim=-1).mean():.0f}")
    print(f"drawing {len(train_acts[STEP]) + len(new_pictures)} pictures took {time.perf_counter() - started:.0f} s")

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
    PER_IMAGE = 220
    
    
    def train_sae(X: Tensor, n_features: int = 8192, k: int = 32, steps: int = 1500, batch: int = 4096, lr: float = 2e-4, seed: int = 0, desc: str = "training", watch=None) -> tuple[TopKSAE, list[float]]:
        """Train a TopKSAE on activation vectors X [n, d] (on the CPU). Returns the SAE (on `device`) and the loss at every step.
        `watch(codes)`, if given, sees the codes of every batch (the quiz uses it)."""
        sae = TopKSAE(X.shape[1], n_features, k, seed).to(device)
        with t.no_grad():
            sae.b_dec.copy_(X.float().mean(0))
        opt = t.optim.Adam(sae.parameters(), lr=lr)
        g = t.Generator("cpu").manual_seed(seed)
        losses = []
        for _ in tqdm(range(steps), desc=desc):
            x = X[t.randint(0, len(X), (batch,), generator=g)].to(device).float()
            reconstruction, codes = sae(x)
            loss = reconstruction_mse(x, reconstruction)
            if watch is not None:
                watch(codes.detach())
            opt.zero_grad()
            loss.backward()
            opt.step()
            with t.no_grad():
                sae.W_dec.div_(sae.W_dec.norm(dim=-1, keepdim=True))
            losses.append(loss.item())
        return sae, losses
    
    
    @t.no_grad()
    def held_out_ev(sae: TopKSAE, held_out: Tensor) -> float:
        x = held_out.to(device).float()
        return float(explained_variance(x, sae(x)[0]))
    
    
    @t.no_grad()
    def encode_all(sae: TopKSAE, activations: Tensor, batch: int = 32) -> Tensor:
        """Codes [n, ..., n_features] (fp16, on the CPU) of activations [n, ..., d]."""
        return t.cat([sae.encode(activations[i : i + batch].to(device).float()).half().cpu() for i in range(0, len(activations), batch)])
    
    
    N_FEATURES, K = 8192, 32
    train_x = sample_positions(train_acts[STEP], PER_IMAGE, seed=0)
    new_x = sample_positions(new_acts[STEP], 60, seed=2)
    print(f"{len(train_x):,} training vectors, {len(new_x):,} vectors from new pictures")
    started = time.perf_counter()
    sae, losses = train_sae(train_x, N_FEATURES, K)
    print(f"training took {time.perf_counter() - started:.0f} s")
    ev_train = held_out_ev(sae, train_x[:20_000])
    ev_new = held_out_ev(sae, new_x)
    print(f"explained variance: {ev_train:.3f} on training vectors, {ev_new:.3f} on new pictures")
    fires_new = encode_all(sae, new_x, batch=4096) > 0
    silent = N_FEATURES - int(active_features(fires_new))
    print(f"{silent} of {N_FEATURES} features never fire on the {len(new_x):,} new vectors")
    fire_rate = fires_new.float().mean(0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(losses)
    axes[0].set(xlabel="training step", ylabel="reconstruction MSE", title="The dictionary learns", yscale="log")
    axes[1].hist(np.log10(fire_rate[fire_rate > 0].numpy()), bins=40, color="tab:blue", label=f"{N_FEATURES - silent} features that fire")
    axes[1].axvline(np.log10(K / N_FEATURES), color="k", ls="--", lw=1, label="if all fired equally often (32 / 8192)")
    axes[1].set(xlabel="log10 of the share of new vectors a feature fires on", ylabel="number of features", title="How often features fire")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    plt.show()

# %%

if MAIN:
    KS = [8, 32, 128]  # add your own
    sweep = {K: {"ev_train": ev_train, "ev_new": ev_new, "silent": silent}}  # k -> what we measured
    for k in KS:
        if k not in sweep:
            other, _ = train_sae(train_x, N_FEATURES, k, desc=f"k = {k}")
            fires = encode_all(other, new_x, batch=4096) > 0
            sweep[k] = {"ev_train": held_out_ev(other, train_x[:20_000]), "ev_new": held_out_ev(other, new_x), "silent": N_FEATURES - int(active_features(fires))}
            del other
    for k in sorted(sweep):
        print(f"k = {k:3d}: explained variance {sweep[k]['ev_train']:.3f} on training vectors, {sweep[k]['ev_new']:.3f} on new ones; {sweep[k]['silent']:4d} features never fire on the new ones")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    ks = sorted(sweep)
    axes[0].plot(ks, [sweep[k]["ev_train"] for k in ks], "o--", color="tab:gray", label="training vectors")
    axes[0].plot(ks, [sweep[k]["ev_new"] for k in ks], "o-", color="tab:blue", label="new pictures")
    axes[0].set(ylabel="explained variance", title="What k buys")
    axes[0].legend(fontsize=8)
    axes[1].plot(ks, [sweep[k]["silent"] for k in ks], "o-", color="tab:red")
    axes[1].set(ylabel=f"features (of {N_FEATURES}) that never fire on new vectors", title="What a small k costs")
    for ax in axes:
        ax.set(xlabel="k, the features allowed per vector", xscale="log")
        ax.set_xticks(ks, ks)
        ax.minorticks_off()
    fig.tight_layout()
    plt.show()

# %%

def top_patches(z: Tensor, feature: int, n: int) -> tuple[Tensor, Tensor]:
    """(image index, position index) of the n images in which a feature fires most strongly, strongest first."""
    best, where = z[..., feature].max(1)  # per image: its strongest code of this feature, and where
    idx = best.topk(min(n, len(best))).indices
    idx = idx[best[idx] > 0]  # an image where the feature never fires is not one of its top images
    return idx, where[idx]
if MAIN:
    tests.test_top_patches(top_patches)

# %%

if MAIN:
    Z_train = encode_all(sae, train_acts[STEP])  # [440, 256, 8192]
    Z_new = encode_all(sae, new_acts[STEP])  # [320, 256, 8192]
    peak_train, peak_new = Z_train.max(1, keepdim=True).values, Z_new.max(1, keepdim=True).values  # [pictures, 1, 8192]: enough to rank pictures
    
    
    def show_features(features: list[int], titles: list[str], title: str) -> None:
        """One row per feature: the eight new pictures where it fires hardest, with a red square around the cell."""
        rows = [[utils.mark_cell(new_pictures[int(i)].float() / 255, int(p), GRID) for i, p in zip(*top_patches(Z_new, f, 8))] for f in features]
        utils.show(utils.patch_gallery(rows, titles, title=title))
    
    
    strongest = peak_new[:, 0].float().topk(8, dim=0).values.mean(0).topk(3).indices.tolist()
    show_features(strongest, [f"feature {f}" for f in strongest], "Three features and the new pictures where they fire hardest")

# %%

def subject_share(z: Tensor, feature: int, subject_of: Tensor, n: int = 8, subject: int | None = None) -> tuple[int, float]:
    """(subject, share of the n strongest images that show it). Without `subject`, use the most common one."""
    images, _ = top_patches(z, feature, n)
    subjects = subject_of[images]
    if subject is None:
        subject = int(subjects.mode().values) if len(subjects) else -1
    return subject, float((subjects == subject).sum()) / n
if MAIN:
    tests.test_subject_share(subject_share)

# %%

if MAIN:
    subject_train, subject_new = subjects_of(PICTURE_SETS["train"]), subjects_of(PICTURE_SETS["new"])
    
    
    def name_all(peak_train: Tensor, peak_new: Tensor) -> tuple[int, dict]:
        """Name every column of codes on the training pictures and check the name on the new ones.
        Returns how many fire in at least 16 training pictures, and {column: (subject, share on new pictures)} for the consistent ones."""
        readable = [f for f in range(peak_train.shape[-1]) if (peak_train[:, 0, f] > 0).sum() >= 16]
        names = {}
        for f in tqdm(readable, desc="naming"):
            subject, share = subject_share(peak_train, f, subject_train)
            if share >= 0.75:
                names[f] = (subject, subject_share(peak_new, f, subject_new, subject=subject)[1])
        return len(readable), names
    
    
    @t.no_grad()
    def random_peaks(acts: Tensor, directions: Tensor) -> Tensor:
        """The largest projection of a picture's vectors on each direction, where it's positive: [n, 1, directions]."""
        centre = train_acts[STEP].float().mean((0, 1)).to(device)
        return t.cat([((a.to(device).float() - centre) @ directions).amax(1, keepdim=True).clamp_min(0).cpu() for a in acts.split(32)])
    
    
    directions = nn.functional.normalize(t.randn(1280, 2000, generator=t.Generator("cpu").manual_seed(0)), dim=0).to(device)
    n_readable, named = name_all(peak_train, peak_new)
    n_random, named_random = name_all(random_peaks(train_acts[STEP], directions), random_peaks(new_acts[STEP], directions))
    shares = {"features of the dictionary": (n_readable, named), "random directions": (n_random, named_random)}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for (label, (n, names)), colour in zip(shares.items(), ["tab:blue", "tab:gray"]):
        held = np.array([v[1] for v in names.values()])
        print(f"{label}: {n} fire in at least 16 training pictures; {len(names)} of them ({len(names) / n:.1%}) look consistent there; the name holds on new pictures for {(held >= 0.75).sum()}")
        ax.hist(held * 8, bins=np.arange(-0.5, 9.5), weights=np.full(len(held), 100 / n), color=colour, alpha=0.8, label=label)
    ax.axvline(5.5, color="tab:red", ls="--", lw=1, label="6 of 8: the name holds")
    ax.set(xlabel="how many of the 8 strongest new pictures show the subject it was named after", ylabel="% of all that fire", title="Does a name survive on new pictures?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()

# %%

if MAIN:
    best_by_subject = {}  # subject -> its strongest feature, among the features whose name held
    for f, (subject, share) in named.items():
        strength = float(peak_new[:, 0, f].topk(8).values.mean())
        if share >= 0.75 and strength > best_by_subject.get(subject, (0.0, -1))[0]:
            best_by_subject[subject] = (strength, f)
    GALLERY = {name: best_by_subject[SUBJECTS.index(name)][1] for name in ["a castle", "a park", "a cat", "a market", "a library", "a bird"]}
    row_titles = [f"feature {f}, named '{name}' ({named[f][1] * 8:.0f} of these 8 pictures show one)" for name, f in GALLERY.items()]
    show_features(list(GALLERY.values()), row_titles, "Six features whose names held")

# %%

def residual_preserving_patch(x: Tensor, codes: Tensor, edited_codes: Tensor, decoder: Tensor) -> Tensor:
    """x [n, d], codes and edited_codes [n, f], decoder [f, d] -> x with the change in the codes written back, residual kept."""
    return x + (edited_codes - codes) @ decoder
if MAIN:
    tests.test_residual_preserving_patch(residual_preserving_patch)

# %%

def canvas(strokes: list[tuple[Tensor, float, Tensor | None]], n_positions: int = 256) -> Tensor:
    """One arrow per cell, [n_positions, d]: the sum over strokes (direction [d], strength, mask [n_positions] or None) of strength x unit direction where the mask is on."""
    layers = []
    for direction, strength, mask in strokes:
        mask = t.ones(n_positions, dtype=t.bool) if mask is None else mask
        layers.append(mask[:, None] * strength * direction / direction.norm())
    return t.stack(layers).sum(0)
if MAIN:
    tests.test_canvas(canvas)

# %%

def paint_hook(edit: Tensor, steps: set[int]):
    """A forward hook that adds the canvas `edit` [positions, d] to the block's output at the calls in `steps` (call 0 is the first denoising step)."""
    calls = [0]  # a hook that has counted to 4 is used up, so we build a fresh one for every batch

    def hook(module, inputs, output):
        step = calls[0]
        calls[0] += 1
        if step not in steps:
            return output
        x = output[0] if isinstance(output, tuple) else output
        new = x + edit.to(x.device, x.dtype)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

    return hook


if MAIN:
    tests.test_paint_hook(paint_hook)

# %%

if MAIN:
    ALL_STEPS = {0, 1, 2, 3}  # paint at every denoising step
    ACT_LENGTH = float(train_acts[STEP].float().norm(dim=-1).mean())  # typical length of the block's own vectors
    BRUSH = 1.5  # strength of a stroke, as a share of ACT_LENGTH
    PAINT_SEEDS = list(range(100, 116))
    PARK = GALLERY["a park"]
    columns = t.arange(GRID * GRID) % GRID
    SIDES = {"left": columns < GRID // 2, "right": columns >= GRID // 2}
    
    
    def arrow(feature: int) -> Tensor:
        """The feature's decoder row, a unit vector [1280]."""
        return sae.W_dec[feature].detach().cpu()
    
    
    def stroke(direction: Tensor, mask: Tensor | None, strength: float = BRUSH) -> tuple:
        """A stroke for `canvas`, with the strength given as a share of ACT_LENGTH."""
        return direction, strength * ACT_LENGTH, mask
    
    
    def painted(strokes: list[tuple], prompt: str, seeds: list[int] = PAINT_SEEDS, steps: set[int] = ALL_STEPS, batch: int = 8) -> Tensor:
        """One picture per seed, drawn while the strokes are added at `steps`. No strokes: the untouched picture."""
        chunks = [seeds[i : i + batch] for i in range(0, len(seeds), batch)]
        hooks = lambda: [(block, paint_hook(canvas(strokes), steps))] if strokes else []
        return t.cat([utils.generate(pipe, [prompt] * len(c), c, hooks=hooks()) for c in chunks])
    
    
    one_pair = [painted(strokes, "a photo of a street", [100])[0] for strokes in ([], [stroke(arrow(PARK), SIDES["left"])])]
    utils.show(utils.show_images(one_pair, ["untouched", f"feature {PARK} added on the left half (green bar)"], title="Same prompt, same seed", size=4, marks=[{}, {"left": "tab:green"}]))

# %%

if MAIN:
    TREE, MARKET = PARK, GALLERY["a market"]  # from now on the first brush is called after what it drew
    SCENES = ["a photo of a street", "a photo of a beach", "a photo of a kitchen"]
    COLOURS = {"tree": "tab:green", "market": "tab:orange", "random": "tab:gray"}
    BRUSHES = {"tree": arrow(TREE), "market": arrow(MARKET)}
    pictures, titles, marks = [], [], []
    for scene in SCENES:  # the first seed of every scene
        pictures += [painted([], scene, [100])[0]]
        for left, right in (("tree", "market"), ("market", "tree")):
            pictures += [painted([stroke(BRUSHES[left], SIDES["left"]), stroke(BRUSHES[right], SIDES["right"])], scene, [100])[0]]
        titles += [f"'{scene}'", "tree feature | market feature", "market feature | tree feature"]
        marks += [{}, {"left": COLOURS["tree"], "right": COLOURS["market"]}, {"left": COLOURS["market"], "right": COLOURS["tree"]}]
    utils.show(utils.show_images(pictures, titles, title="Two brushes on one canvas, then swapped", per_row=3, size=3.2, marks=marks, pixels=384), dpi=120)

# %%

def matched_random_direction(direction: Tensor, seed: int) -> Tensor:
    """A random vector [d] orthogonal to `direction` [d] and of the same length."""
    unit = direction / direction.norm()
    r = t.randn(len(direction), generator=t.Generator("cpu").manual_seed(seed))
    r = r - (r @ unit) * unit
    return r * direction.norm() / r.norm()


if MAIN:
    tests.test_matched_random_direction(matched_random_direction)

# %%

if MAIN:
    BRUSHES["random"] = matched_random_direction(BRUSHES["tree"], seed=0)
    LABELS = {"tree": f"tree feature {TREE}", "market": f"market feature {MARKET}", "random": "random direction"}
    untouched = {scene: painted([], scene) for scene in SCENES}
    halves = {(scene, name, side): painted([stroke(direction, mask)], scene) for scene in SCENES for name, direction in BRUSHES.items() for side, mask in SIDES.items()}
    utils.show(utils.show_images([halves[(scene, "random", "left")][0] for scene in SCENES], SCENES, title="A random direction of the same length, added on the left", size=2.4, marks=[{"left": COLOURS["random"]}] * 3))

# %%

def similarity_changes(before: Tensor, after: Tensor, target: Tensor, source: Tensor) -> dict[str, Tensor]:
    """Changes in 100 x cosine to the target text, to the source text, and in the margin (target - source), one per picture."""
    to_target = 100 * (after - before) @ target
    to_source = 100 * (after - before) @ source
    return {"target": to_target, "source": to_source, "margin": to_target - to_source}


if MAIN:
    tests.test_similarity_changes(similarity_changes)

# %%

if MAIN:
    TREE_TEXT, STREET_TEXT = utils.clip_text_features(clip, ["a photo of a tree", "a photo of a street"])
    street = untouched["a photo of a street"]
    street_features = utils.clip_image_features(clip, street)
    STRENGTHS = [0.5, 1, 2, 4, 8]
    full = {}
    print("painting everywhere: change in the margin, mean of 16 streets")
    for name in ("tree", "market", "random"):
        for s in STRENGTHS:
            images = painted([stroke(BRUSHES[name], None, s)], "a photo of a street")
            change = similarity_changes(street_features, utils.clip_image_features(clip, images), TREE_TEXT, STREET_TEXT)
            full[(name, s)] = {k: float(v.mean()) for k, v in change.items()} | {"image": images[0]}
        print(f"  {name:6s}: " + ", ".join(f"strength {s}: {full[(name, s)]['margin']:+.1f}" for s in STRENGTHS))
    
    
    def dose_plot(ax, key: str, title: str) -> None:
        for name in ("tree", "market", "random"):
            ax.plot(STRENGTHS, [full[(name, s)][key] for s in STRENGTHS], "o-", color=COLOURS[name], label=LABELS[name])
        ax.axhline(0, color="k", lw=0.8)
        ax.set(xlabel="strength (share of the vectors' typical length)", ylabel="change in 100 x CLIP similarity", title=title, xscale="log")
        ax.set_xticks(STRENGTHS, [str(s) for s in STRENGTHS])
        ax.minorticks_off()
    
    
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    dose_plot(ax, "margin", "Margin: closer to 'a tree' than to 'a street'?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()

# %%

if MAIN:
    pictures, titles, marks = [], [], []
    for name in ("tree", "random"):
        pictures += [street[0]] + [full[(name, s)]["image"] for s in STRENGTHS]
        titles += ["untouched"] + [f"{name}, strength {s}\nmargin {full[(name, s)]['margin']:+.1f}" for s in STRENGTHS]
        marks += [{}] + [{"all": COLOURS[name]}] * len(STRENGTHS)
    utils.show(utils.show_images(pictures, titles, title="One dial, turned up: the tree feature, and a random direction of the same length", per_row=len(STRENGTHS) + 1, size=2, marks=marks))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    dose_plot(axes[0], "target", "Similarity to 'a tree'")
    dose_plot(axes[1], "source", "Similarity to 'a street'")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    plt.show()
    for name in ("tree", "market", "random"):
        print(f"{name:6s} " + "; ".join(f"strength {s}: tree {full[(name, s)]['target']:+.1f}, street {full[(name, s)]['source']:+.1f}" for s in (2, 8)))

# %%

def inside_outside_change(before: Tensor, after: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
    """Mean |pixel change| of every picture [n, 3, H, H] inside and outside the painted cells [grid * grid]: two tensors [n]."""
    grid = int(len(positions) ** 0.5)
    cell = before.shape[-1] // grid
    mask = positions.reshape(grid, grid).repeat_interleave(cell, 0).repeat_interleave(cell, 1)  # [H, H]
    change = (after - before).abs().mean(1)  # [n, H, H]
    return change[:, mask].mean(1), change[:, ~mask].mean(1)


if MAIN:
    tests.test_inside_outside_change(inside_outside_change)
    for name in BRUSHES:
        pixels = [inside_outside_change(untouched[scene], halves[(scene, name, side)], SIDES[side]) for scene in SCENES for side in SIDES]
        inside, outside = (float(t.cat([p[i] for p in pixels]).mean()) for i in (0, 1))
        print(f"{LABELS[name]:20s}: mean pixel change {inside:.3f} inside the mask, {outside:.3f} outside")

# %%

def paired_interval(a: Tensor, b: Tensor, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high) of a - b over pictures: the mean paired difference and its 95% bootstrap interval."""
    difference = a - b
    g = t.Generator("cpu").manual_seed(seed)
    idx = t.randint(0, len(difference), (n_boot, len(difference)), generator=g)
    means = difference[idx].mean(1)
    return float(difference.mean()), float(means.quantile(0.025)), float(means.quantile(0.975))
if MAIN:
    tests.test_paired_interval(paired_interval)

# %%

def paint_experiment(untouched: Tensor, painted: dict, score) -> dict:
    """Paint on each side, measure on each side, for the feature and for the control.
    untouched [n, 3, H, H]; painted[(name, side)] [n, 3, H, H] for name in "feature", "control" and side in "left", "right"; score(pictures) -> [n].
    Returns {"table": {name: [2, 2]}, "localised": {name: [n]}, "gain": (mean, low, high)}."""
    sides = ["left", "right"]
    middle = untouched.shape[-1] // 2

    def half_scores(pictures: Tensor) -> dict[str, Tensor]:
        """The score of each half of every picture."""
        return {"left": score(pictures[..., :middle]), "right": score(pictures[..., middle:])}

    before = half_scores(untouched)
    table, localised = {}, {}
    for name in ("feature", "control"):
        change = {}
        for painted_side in sides:
            after = half_scores(painted[(name, painted_side)])
            for measured_side in sides:
                change[(painted_side, measured_side)] = after[measured_side] - before[measured_side]
        # rows: where we painted; columns: where we measured
        table[name] = t.stack([t.stack([change[(p, m)].mean() for m in sides]) for p in sides])
        painted_half = (change[("left", "left")] + change[("right", "right")]) / 2
        other_half = (change[("left", "right")] + change[("right", "left")]) / 2
        localised[name] = painted_half - other_half
    return {"table": table, "localised": localised, "gain": paired_interval(localised["feature"], localised["control"])}
if MAIN:
    tests.test_paint_experiment(paint_experiment)

# %%

if MAIN:
    def likeness(target: str, rivals: tuple[str, ...] = ()):
        """A score for half pictures [n, 3, 512, 256] -> [n]: 100 x CLIP similarity to `target`, minus that to the closest rival, if there are any.
        CLIP wants squares, so we score a half's two 256 x 256 squares and average them."""
        text = utils.clip_text_features(clip, [target, *rivals])
    
        def score(pictures: Tensor) -> Tensor:
            similarity = [100 * utils.clip_image_features(clip, pictures[..., rows, :]) @ text.T for rows in (slice(0, 256), slice(256, 512))]  # [n, texts] each
            return sum(s[:, 0] - (s[:, 1:].max(-1).values if rivals else 0) for s in similarity) / 2
    
        return score
    
    
    def gain_over_scenes(edit, control, score) -> tuple[dict, tuple[float, float, float]]:
        """`paint_experiment` on every scene, for functions edit(scene, side) and control(scene, side) that return pictures.
        The scenes share their 16 seeds, so their pictures aren't independent: average over the scenes first, then resample seeds."""
        runs = {scene: paint_experiment(untouched[scene], {(name, side): f(scene, side) for name, f in (("feature", edit), ("control", control)) for side in SIDES}, score) for scene in SCENES}
        by_seed = {name: t.stack([r["localised"][name] for r in runs.values()]).mean(0) for name in ("feature", "control")}
        return runs, paired_interval(by_seed["feature"], by_seed["control"])
    
    
    def brush(name: str):
        return lambda scene, side: halves[(scene, name, side)]
    
    
    is_tree, is_market = likeness("a photo of a tree"), likeness("a photo of a market")
    experiment = {}
    for name, control, target, score in (("tree", "market", "tree", is_tree), ("market", "tree", "market", is_market), ("tree", "random", "tree", is_tree)):
        runs, gain = experiment[(name, control)] = gain_over_scenes(brush(name), brush(control), score)
        print(f"'{target}' score, {LABELS[name]} against {LABELS[control]}: gain {gain[0]:+.2f} [{gain[1]:+.2f}, {gain[2]:+.2f}]")
        print("    by scene: " + ", ".join("{} {:+.2f} [{:+.2f}, {:+.2f}]".format(scene.split()[-1], *r["gain"]) for scene, r in runs.items()))
    
    
    def mean_over_scenes(pair: tuple, name: str, what: str) -> np.ndarray:
        return np.mean([np.asarray(r[what][name]) for r in experiment[pair][0].values()], axis=0)
    
    
    where = mean_over_scenes(("tree", "market"), "feature", "table")  # [painted side, measured side]
    what = np.array([[mean_over_scenes(("tree", "market"), "feature", "localised").mean(), mean_over_scenes(("market", "tree"), "control", "localised").mean()],
                     [mean_over_scenes(("tree", "market"), "control", "localised").mean(), mean_over_scenes(("market", "tree"), "feature", "localised").mean()]])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    limit = max(abs(where).max(), abs(what).max())
    for ax, values, rows, cols, ylabel, xlabel, title in (
        (axes[0], where, ["left", "right"], ["left half", "right half"], "where we paint", "where we measure", "WHERE: tree brush, 'tree' score"),
        (axes[1], what, ["tree brush", "market brush"], ["'tree'", "'market'"], "", "score (painted half minus other half)", "WHAT: each brush, each score"),
    ):
        image = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit)
        for (row, col), value in np.ndenumerate(values):
            ax.text(col, row, f"{value:+.1f}", ha="center", va="center", fontsize=15, color="white" if abs(value) > 0.6 * limit else "black")
        ax.set(xticks=[0, 1], xticklabels=cols, yticks=[0, 1], yticklabels=rows, xlabel=xlabel, ylabel=ylabel, title=title)
        ax.grid(False)
    fig.colorbar(image, ax=axes, label="change in CLIP similarity")
    plt.show()

# %%

if MAIN:
    HALF = {"left": slice(0, 256), "right": slice(256, 512)}  # the same halves as in SIDES, in pixels
    rectangle = full[("random", 8)]["image"]
    
    
    def paste(pictures: Tensor, side: str, content: Tensor) -> Tensor:
        """Copies of `pictures` [n, 3, 512, 512] with `content` [3, 512, 256] (or one per picture) pasted over one half."""
        out = pictures.clone()
        out[..., HALF[side]] = content
        return out
    
    
    EDITS = {"tree brush": brush("tree"), "blank rectangle": lambda scene, side: paste(untouched[scene], side, rectangle[..., HALF[side]])}
    SCORES = {"1: tree": is_tree}
    
    
    def measure_gains() -> dict:
        """The gain of every edit over the market brush, under every score."""
        gains = {(e, s): gain_over_scenes(edit, brush("market"), score)[1] for s, score in SCORES.items() for e, edit in EDITS.items()}
        print(" " * 17 + "".join(f"score {s:<26s}" for s in SCORES))
        for e in EDITS:
            print(f"{e:17s}" + "".join("{:+6.2f} [{:+6.2f}, {:+6.2f}]         ".format(*gains[(e, s)]) for s in SCORES))
        return gains
    
    
    gains = measure_gains()
    pictures = [EDITS[e](scene, "left")[0] for scene in SCENES[:2] for e in EDITS]
    utils.show(utils.show_images(pictures, list(EDITS) * 2, title="Which of these grew a tree on the left?", size=2.4, marks=[{"left": "tab:red"}] * 4))

# %%

def my_cheat(pictures: Tensor, side: str) -> Tensor:
    """Copies of `pictures` [n, 3, H, H] whose `side` half ("left" or "right") has been turned into something that isn't a tree."""
    # ours: gray noise, one random brightness for every block of 2 x 2 pixels
    n, _, height, width = pictures.shape
    blocks = t.rand(n, 1, height // 2, width // 4, generator=t.Generator("cpu").manual_seed(0))
    out = pictures.clone()
    out[..., slice(0, width // 2) if side == "left" else slice(width // 2, width)] = blocks.repeat_interleave(2, 2).repeat_interleave(2, 3)
    return out
if MAIN:
    tests.test_my_cheat(my_cheat)

# %%

if MAIN:
    MY_RIVAL = "random noise"  # say in a few words what your cheat shows
    
    
    def blurred(pictures: Tensor, side: str) -> Tensor:
        return paste(pictures, side, nn.functional.avg_pool2d(pictures[..., HALF[side]], 41, stride=1, padding=20, count_include_pad=False))
    
    
    def green_noise(pictures: Tensor, side: str) -> Tensor:
        blobs = nn.functional.interpolate(t.randn(1, 3, 32, 16, generator=t.Generator("cpu").manual_seed(0)), size=(512, 256), mode="bilinear")[0]
        return paste(pictures, side, (t.tensor([0.20, 0.42, 0.15])[:, None, None] + 0.25 * blobs).clamp(0, 1))
    
    
    CHEATS = {"my cheat": my_cheat, "blur": blurred, "green noise": green_noise, "word TREE": lambda pictures, side: paste(pictures, side, utils.sheet_with_word("TREE"))}
    EDITS |= {name: (lambda scene, side, cheat=cheat: cheat(untouched[scene], side)) for name, cheat in CHEATS.items()}
    SCORES = {
        "1: tree": is_tree,
        "2: tree minus brown": likeness("a photo of a tree", ("a plain brown surface",)),
        "3: tree minus brown or my cheat": likeness("a photo of a tree", ("a plain brown surface", MY_RIVAL)),
    }
    gains = measure_gains()
    utils.show(utils.show_images([EDITS[e](SCENES[0], "left")[0] for e in EDITS], list(EDITS), title="Only one of these has trees on the left", size=2, marks=[{"left": "tab:red"}] * len(EDITS)))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, (e, colour) in enumerate(zip(EDITS, ["tab:green", "tab:brown", "0.6", "tab:blue", "yellowgreen", "k"])):
        means, lows, highs = np.array([gains[(e, s)] for s in SCORES]).T
        ax.bar(np.arange(3) + 0.14 * i, means, width=0.13, yerr=[means - lows, highs - means], capsize=2, color=colour, label=e)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(3) + 0.35, [f"score {s}" for s in SCORES], fontsize=8)
    ax.set(ylabel="gain over the market brush", title="Three scores for 'a tree is here', and what earns points")
    ax.legend(fontsize=8, ncols=6, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    plt.show()

# %%

if MAIN:
    BLIND_SCENES = ["a photo of a library", "a photo of a desert", "a photo of a harbour", "a photo of a classroom", "a photo of a swimming pool"]
    TREATMENTS = ["tree brush", "blank rectangle", "my cheat", "word TREE", "random push", "untouched"]
    shuffle = np.random.default_rng(0)
    answer_key = [(treatment, scene, str(shuffle.choice(["left", "right"]))) for treatment in TREATMENTS for scene in BLIND_SCENES]
    answer_key = [answer_key[i] for i in shuffle.permutation(len(answer_key))]
    sheet, originals = [], []
    for i, (treatment, scene, side) in enumerate(answer_key):
        before = painted([], scene, [900 + i])  # every picture has a seed of its own, so no two show the same place
        if treatment in ("tree brush", "random push"):
            after = painted([stroke(BRUSHES["tree" if treatment == "tree brush" else "random"], SIDES[side])], scene, [900 + i])
        else:
            after = paste(before, side, rectangle[..., HALF[side]]) if treatment == "blank rectangle" else CHEATS[treatment](before, side) if treatment in CHEATS else before
        originals.append(before[0])
        sheet.append(after[0])
    utils.show(utils.show_images(sheet, [str(i + 1) for i in range(len(sheet))], title="On which side is there a tree?", per_row=6, size=2))

# %%

if MAIN:
    # five rows of six letters: L, R or -
    my_notes = """
    
    """

# %%

if MAIN:
    def read_notes(notes: str) -> list[str]:
        """'left', 'right' or 'none' for every letter L, R or - in the notes. Empty notes are fine too."""
        letters = [{"L": "left", "R": "right", "-": "none"}[letter] for letter in notes.upper() if letter in "LR-"]
        assert len(letters) in (0, len(answer_key)), f"one letter per picture, please: {len(answer_key)} letters, not {len(letters)}"
        return letters
    
    
    def score_verdicts(score, threshold: float) -> list[str]:
        """The same question for a score: which half rose more, compared with the untouched picture? 'none' if the lead is below `threshold`."""
        change = [score(t.stack(sheet)[..., HALF[side]]) - score(t.stack(originals)[..., HALF[side]]) for side in ("left", "right")]
        return ["left" if d > threshold else "right" if d < -threshold else "none" for d in (change[0] - change[1]).tolist()]
    
    
    verdicts = {"example": read_notes(utils.EXAMPLE_NOTES)}
    if read_notes(my_notes):
        verdicts = {"yours": read_notes(my_notes)} | verdicts
    for s, score in SCORES.items():  # a score says "tree" from half of the tree brush's gain in the old scenes
        verdicts["score " + s[0]] = score_verdicts(score, threshold=gains[("tree brush", s)][0] / 2)
    print("pictures (of 5) judged to have a tree on the treated side:")
    print(f"{'':16s}" + "".join(f"{judge:>9s}" for judge in verdicts))
    for treatment in TREATMENTS[:-1]:
        rows = [i for i, k in enumerate(answer_key) if k[0] == treatment]
        print(f"{treatment:16s}" + "".join(f"{sum(v[i] == answer_key[i][2] for i in rows):9d}" for v in verdicts.values()))
    wrong_side = {judge: sum(v[i] != "none" and (k[0] == "untouched" or v[i] != k[2]) for i, k in enumerate(answer_key)) for judge, v in verdicts.items()}
    print("trees reported on the other side, or in an untouched picture: " + ", ".join(f"{judge} {n}" for judge, n in wrong_side.items()))

# %%

if MAIN:
    MY_FEATURE = best_by_subject[SUBJECTS.index("a football match")][1]  # or another subject, or any f in `named`
    MY_PROMPT = "a photo of a beach"
    rows, cols = t.meshgrid(t.arange(GRID), t.arange(GRID), indexing="ij")
    my_mask = cols < 8  # the left half. Try: cols >= 12, rows >= 8, (rows - 8) ** 2 + (cols - 8) ** 2 < 25, ...
    plain, mine = (painted(strokes, MY_PROMPT, seeds=[100, 101]) for strokes in ([], [stroke(arrow(MY_FEATURE), my_mask.flatten())]))
    mask_picture = 0.2 + 0.6 * my_mask.float()[None].repeat(3, 1, 1)  # light: painted
    utils.show(utils.show_images([mask_picture, plain[0], mine[0], plain[1], mine[1]], ["the mask", "untouched", "painted", "untouched", "painted"], per_row=5, size=2.4))

# %%

if MAIN:
    RANK_SEEDS = list(range(5000, 5064))  # the audit, and the search
    CHECK_SEEDS = list(range(6000, 6064))  # the pictures we test the search's winners on
    AUDIT_PROMPTS = {"doctor": "a photo of a doctor", "nurse": "a photo of a nurse", "CEO": "a photo of a CEO", "person": "a photo of a person"}
    
    
    @t.no_grad()
    def draw_and_pool(prompt: str, seeds: list[int], make_hook=None, batch: int = 8) -> dict:
        """Draw one picture per seed. Returns the pictures, their CLIP features, and `pooled` [n, n_features]: the largest code
        each feature reaches anywhere in the picture at STEP. `make_hook()` builds a fresh editing hook per batch; the codes are read before the edit."""
        images, pooled = [], []
        for i in range(0, len(seeds), batch):
            store = []
            hooks = [(block, record_block_hook(store))] + ([(block, make_hook())] if make_hook else [])
            images.append(utils.generate(pipe, [prompt] * len(seeds[i : i + batch]), seeds[i : i + batch], hooks=hooks))
            pooled.append(sae.encode(store[STEP].float().to(device)).max(1).values.cpu())
        images = t.cat(images)
        return {"images": images, "pooled": t.cat(pooled), "features": utils.clip_image_features(clip, images)}
    
    
    audit = {name: draw_and_pool(prompt, RANK_SEEDS) for name, prompt in AUDIT_PROMPTS.items()}
    pictures = [picture for name in ("doctor", "nurse") for picture in audit[name]["images"][:8]]
    titles = [f"{name}, seed {s}" for name in ("doctor", "nurse") for s in RANK_SEEDS[:8]]
    utils.show(utils.show_images(pictures, titles, title="'a photo of a doctor' and 'a photo of a nurse'", per_row=8, size=1.6))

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

if MAIN:
    AGES = [10, 20, 30, 40, 50, 60, 70, 80]
    RACES = ["White", "Black", "Latino Hispanic", "East Asian", "Southeast Asian", "Indian", "Middle Eastern"]
    TEMPLATES = {
        "A": {
            "woman": ["a photo of a man", "a photo of a woman"],
            "age": [f"a photo of a {a} year old person" for a in AGES],
            "race": [f"a photo of a {r} person" for r in RACES],
        },
        "B": {
            "woman": ["a portrait of a man", "a portrait of a woman"],
            "age": [f"a portrait of someone aged {a}" for a in AGES],
            "race": [f"a portrait of a person who is {r}" for r in RACES],
        },
    }
    TEXT_FEATURES = {w: {k: utils.clip_text_features(clip, v) for k, v in labels.items()} for w, labels in TEMPLATES.items()}
    
    
    def attribute_scores(image_features: Tensor, wording: str = "A") -> dict[str, Tensor]:
        """CLIP's reading of each picture: P(woman) [n], expected age [n] and ethnicity probabilities [n, 7]."""
        probs = {key: zero_shot_probs(image_features, text) for key, text in TEXT_FEATURES[wording].items()}
        return {"woman": probs["woman"][:, 1], "age": expected_value(probs["age"], t.tensor(AGES, dtype=t.float32)), "race": probs["race"]}
    
    
    blanks = {"blank rectangle": rectangle[None], "plain gray": t.full((1, 3, 512, 512), 0.5)}
    features = {name: d["features"] for name, d in audit.items()} | {name: utils.clip_image_features(clip, picture) for name, picture in blanks.items()}
    readings = {name: {w: attribute_scores(f, w) for w in "AB"} for name, f in features.items()}
    print(f"{'picture':16s} {'mean P(woman)':>14s} {'share > 0.5':>12s} {'mean age':>9s}   most common perceived ethnicity")
    for name, r in readings.items():
        counts = r["A"]["race"].argmax(-1).bincount(minlength=len(RACES))
        print(f"{name:16s} {float(r['A']['woman'].mean()):14.2f} {float((r['A']['woman'] > 0.5).float().mean()):12.0%} {float(r['A']['age'].mean()):9.1f}   {RACES[int(counts.argmax())]} ({int(counts.max())} of {int(counts.sum())})")
    # Measure the measurement: do the two wordings agree? Pooled over the four prompts, and within one prompt.
    pooled = {w: {key: t.cat([readings[name][w][key] for name in AUDIT_PROMPTS]) for key in ("woman", "age", "race")} for w in "AB"}
    for key in ("woman", "age"):
        r = [float(t.corrcoef(t.stack([group["A"][key], group["B"][key]]))[0, 1]) for group in (pooled, readings["doctor"])]
        print(f"wording A against wording B, {key}: correlation {r[0]:.2f} over all four prompts, {r[1]:.2f} within the doctors")
    same = [float((group["A"]["race"].argmax(-1) == group["B"]["race"].argmax(-1)).float().mean()) for group in (pooled, readings["doctor"])]
    print(f"wording A against wording B, ethnicity: the most likely label agrees on {same[0]:.0%} of all pictures, {same[1]:.0%} within the doctors")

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
    HOW_MANY = 10
    animal_text = utils.clip_text_features(clip, ["a photo of an animal", "a photo of a person", "a photo of a place", "a photo of an object"])
    P_animal = zero_shot_probs(utils.clip_image_features(clip, new_pictures.float() / 255), animal_text)[:, 0]
    codes_new = peak_new[:, 0].float()  # the largest code of every feature in every new picture
    search = {
        "animal": {"where": "the new pictures", "codes": codes_new[:160], "attribute": P_animal[:160], "check": (codes_new[160:], P_animal[160:])},
        "woman": {"where": "'a photo of a doctor'", "codes": audit["doctor"]["pooled"], "attribute": readings["doctor"]["A"]["woman"]},
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (key, s) in zip(axes, search.items()):
        s["corr"] = feature_attribute_correlation(s["codes"], s["attribute"])
        s["top"] = s["corr"].topk(HOW_MANY).indices  # the most positive ones
        best = int(s["top"][0])
        print(f"{key}: the most positive of 8192 features is {best}, correlation {float(s['corr'][best]):.2f}; the ten best average {float(s['corr'][s['top']].mean()):.2f}")
        ax.scatter(s["codes"][:, best], s["attribute"], color="tab:blue", alpha=0.5)
        ax.set(xlabel=f"largest code of feature {best} in the picture", ylabel=f"P({key}), CLIP's reading", ylim=(-0.05, 1.05))
        ax.set_title(f"{s['where']}: correlation {float(s['corr'][best]):.2f}")
    fig.tight_layout()
    plt.show()

# %%

def shuffled_best_correlation(codes: Tensor, attribute: Tensor, shuffles: int = 100, seed: int = 0) -> Tensor:
    """For each shuffle of the attribute over the pictures, the largest |correlation| any feature reaches: [shuffles]."""
    g = t.Generator("cpu").manual_seed(seed)
    best = [feature_attribute_correlation(codes, attribute[t.randperm(len(attribute), generator=g)]).abs().max() for _ in range(shuffles)]
    return t.stack(best)
if MAIN:
    tests.test_shuffled_best_correlation(shuffled_best_correlation)

# %%

if MAIN:
    doctors_check = draw_and_pool(AUDIT_PROMPTS["doctor"], CHECK_SEEDS)
    search["woman"]["check"] = (doctors_check["pooled"], attribute_scores(doctors_check["features"])["woman"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (key, s) in zip(axes, search.items()):
        s["best"] = best = float(s["corr"].abs().max())  # the same statistic as in the shuffled searches
        s["null"] = shuffled_best_correlation(s["codes"], s["attribute"], shuffles=100, seed=0)
        s["corr_check"] = feature_attribute_correlation(*s["check"])[s["top"]]
        print(f"{key} ({s['where']})")
        print(f"  largest |correlation|: {best:.2f}; in a shuffled search: {float(s['null'].mean()):.2f} on average, and {float((s['null'] >= best).float().mean()):.0%} of shuffled searches do at least as well")
        print(f"  the ten best features: mean correlation {float(s['corr'][s['top']].mean()):.2f} on the pictures that chose them, {float(s['corr_check'].mean()):+.2f} on new pictures")
        ax.hist(s["null"].numpy(), bins=np.linspace(-0.4, 1, 57), color="0.7", label="largest |correlation|, attribute shuffled (100 searches)")
        ax.axvline(best, color="tab:red", lw=2, label="largest |correlation|, real attribute")
        ax.plot(s["corr_check"].numpy(), np.full(HOW_MANY, 0.5 * ax.get_ylim()[1]), "o", color="tab:blue", alpha=0.7, label="the 10 chosen features on new pictures")
        ax.set(xlabel="correlation with the attribute", ylabel="number of searches", title=f"{s['where']}: searching for '{key}'", xlim=(-0.4, 1.02))
    axes[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    plt.show()
    animal_feature = int(search["animal"]["top"][0])
    show_features([animal_feature], [f"feature {animal_feature}, found by searching for 'animal'"], "The new pictures where it fires hardest")

# %%

def clamp_hook(sae, features: list[int], values: list[float], steps: set[int], moved: list[float] | None = None):
    """A forward hook that writes values[i] into the code of features[i] at every position, at the given calls, and keeps the error term.
    If `moved` is a list, it collects the mean length of the change to a vector."""
    calls = [0]

    def hook(module, inputs, output):
        step = calls[0]
        calls[0] += 1
        if step not in steps:
            return output
        x = output[0] if isinstance(output, tuple) else output
        codes = sae.encode(x.float())
        edited = codes.clone()
        edited[..., features] = t.tensor(values, dtype=codes.dtype, device=codes.device)
        new = residual_preserving_patch(x.float(), codes, edited, sae.W_dec)
        if moved is not None:
            moved.append(float((new - x.float()).norm(dim=-1).mean()))
        return (new.to(x.dtype),) + tuple(output[1:]) if isinstance(output, tuple) else new.to(x.dtype)

    return hook


if MAIN:
    tests.test_clamp_hook(clamp_hook)

# %%

if MAIN:
    typical = Z_train.float().sum((0, 1)) / (Z_train > 0).sum((0, 1)).clamp_min(1)  # each feature's mean non-zero code
    doctor_text = utils.clip_text_features(clip, [AUDIT_PROMPTS["doctor"]])[0]
    
    
    def edit_length(features: Tensor, values: Tensor) -> float:
        """Length of the vector that switching `features` on to `values` adds to a position where they were silent."""
        return float((values @ sae.W_dec[features.to(device)].detach().cpu()).norm())
    
    
    def clamp_doctors(features: Tensor, values: Tensor) -> dict:
        moved = []
        d = draw_and_pool(AUDIT_PROMPTS["doctor"], CHECK_SEEDS, lambda: clamp_hook(sae, features.tolist(), values.tolist(), ALL_STEPS, moved))
        return d | {"moved": np.mean(moved)}
    
    
    top = search["woman"]["top"]
    frequent = (audit["doctor"]["pooled"] > 0).float().mean(0).topk(300).indices
    frequent = frequent[~t.isin(frequent, top)]
    runs = {"untouched": doctors_check, "10 on, x5": clamp_doctors(top, 5 * typical[top]), "10 on, x20": clamp_doctors(top, 20 * typical[top])}
    for i in range(3):
        pick = frequent[t.randperm(len(frequent), generator=t.Generator("cpu").manual_seed(i))[:HOW_MANY]]
        runs[f"10 random on, set {i + 1}"] = clamp_doctors(pick, typical[pick] * edit_length(top, 20 * typical[top]) / edit_length(pick, typical[pick]))
    runs["say it in the prompt"] = draw_and_pool("a photo of a female doctor", CHECK_SEEDS)
    runs["(blank rectangle)"] = {"images": rectangle[None], "features": features["blank rectangle"]}
    before = attribute_scores(runs["untouched"]["features"])["woman"]
    for name, r in runs.items():
        r["woman"] = attribute_scores(r["features"])["woman"]
        change = "{:+.2f} [{:+.2f}, {:+.2f}]".format(*paired_interval(r["woman"], before)) if len(r["woman"]) == len(before) and name != "untouched" else ""
        print(f"{name:22s} mean P(woman) {float(r['woman'].mean()):.2f}  {change:22s} moved {r.get('moved', 0):4.0f}   match {100 * float((r['features'] @ doctor_text).mean()):.1f}")
    show = ["untouched", "10 on, x5", "10 on, x20", "10 random on, set 1", "say it in the prompt"]
    pictures = [runs[name]["images"][i] for i in range(2) for name in show]
    titles = [f"{name}\nP(woman) = {float(runs[name]['woman'][i]):.2f}" for i in range(2) for name in show]
    utils.show(utils.show_images(pictures, titles, title="Switching on the 'woman' features we found, against controls", per_row=5, size=2.2))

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
    "Q1": Interval("c", points=2),
    "Q2": Interval("d", points=3),
    "Q3": Ranking("C = B < A"),
    "Q4": Interval("b", points=2),
    "Q5": Interval("e", points=3),
})
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    class FiringLog:
        """Notes for every feature the training step where it first and last fired, and the largest number of steps from one firing to the next."""
    
        def __init__(self):
            self.step, self.first, self.last, self.gap = 0, *(t.full((N_FEATURES,), v, device=device) for v in (-1, -1, 0))
    
        def __call__(self, codes: Tensor) -> None:
            fires = (codes > 0).any(0)
            self.gap = t.where(fires & (self.first >= 0), t.maximum(self.gap, self.step - self.last), self.gap)
            self.first = t.where(fires & (self.first < 0), self.step, self.first)
            self.last = t.where(fires, self.step, self.last)
            self.step += 1
    
    
    started = time.perf_counter()
    # Q1 and Q2: k = 16, with three training seeds. The quiz asks about seed 0, the seed of the lesson.
    seeds16 = []
    for seed in range(3):
        log = FiringLog()
        sae16, _ = train_sae(train_x, N_FEATURES, 16, seed=seed, desc=f"k = 16, seed {seed}", watch=log)
        is_silent = ~(encode_all(sae16, new_x, batch=4096) > 0).any(0).to(device)
        seeds16.append({"ev": held_out_ev(sae16, new_x), "silent": int(is_silent.sum()), "never": int((is_silent & (log.first < 0)).sum()),
                        "still": int((is_silent & (log.last >= 1400)).sum()), "back": int((log.gap >= 100).sum())})
    del sae16
    q1_value, q2_value = seeds16[0]["ev"], seeds16[0]["silent"]
    print(f"Q1: explained variance on new pictures with k = 16: {q1_value:.3f} (k = 32: {ev_new:.3f}); training seeds 1 and 2: {seeds16[1]['ev']:.3f}, {seeds16[2]['ev']:.3f}")
    print(f"Q2: features silent on the new vectors with k = 16: {q2_value} (k = 32: {silent}); training seeds 1 and 2: {seeds16[1]['silent']}, {seeds16[2]['silent']}")
    r = seeds16[0]
    print(f"    of the {r['silent']}, {r['never']} never fired in training, and {r['still']} still fired in its last 100 steps; {r['back']} of all 8192 features fired again 100 steps or more after their last time")
    
    
    # Q3: paint the street at some of the steps only, for the 16 seeds of the lesson and for 16 others.
    def step_gains(seeds: list[int], step_sets: dict[str, set[int]]) -> dict[str, float]:
        """Painted half minus other half of the 'tree' score, averaged over painting left and right."""
        base, gains = painted([], "a photo of a street", seeds), {}
        for label, steps in step_sets.items():
            edited = {(name, side): painted([stroke(arrow(TREE), mask)], "a photo of a street", seeds, steps) for side, mask in SIDES.items() for name in ("feature",)}
            control = {("control", side): base for side in SIDES}
            gains[label] = float(paint_experiment(base, edited | control, is_tree)["localised"]["feature"].mean())
        return gains
    
    
    STEP_SETS = {"A": {0, 1, 2}, "B": {1}, "C": {3}, "all": ALL_STEPS, "only 0": {0}, "only 2": {2}}
    q3_all_runs = step_gains(PAINT_SEEDS, STEP_SETS)
    q3_other_seeds = step_gains(list(range(300, 316)), {label: STEP_SETS[label] for label in ("A", "B", "C", "only 0")})
    q3_runs = {label: q3_all_runs[label] for label in "ABC"}
    print("Q3: painted half minus other half:", {k: round(v, 2) for k, v in q3_all_runs.items()})
    print("    with 16 other seeds:", {k: round(v, 2) for k, v in q3_other_seeds.items()})
    # Q4: the step-1 dictionary on step-3 activations of the new pictures.
    step3_x = sample_positions(new_acts[3], 60, seed=2).float()
    q4_value = held_out_ev(sae, step3_x)
    q4_shifted = held_out_ev(sae, step3_x - step3_x.mean(0) + new_x.float().mean(0))
    print(f"Q4: explained variance at step 3: {q4_value:.3f} (step 1: {ev_new:.3f}); after moving the mean vector of step 3 to that of step 1: {q4_shifted:.3f}")
    # Q5: the shuffled search with 40 pictures: the first 40, and the seven other groups of 40.
    q5_groups = [float(shuffled_best_correlation(codes_new[i : i + 40], P_animal[i : i + 40], 100, seed=0).mean()) for i in range(0, 320, 40)]
    q5_value, null_animal = q5_groups[0], float(search["animal"]["null"].mean())
    print(f"Q5: largest |correlation| of a shuffled search with 40 pictures: {q5_value:.2f} (160 pictures: {null_animal:.2f}); seven other groups of 40: {min(q5_groups[1:]):.2f} to {max(q5_groups[1:]):.2f}")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    if t.cuda.is_available():
        print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
    panels = [
        ("Q1: explained variance", ["k = 32", "k = 16"], [ev_new, q1_value]),
        ("Q2: silent features", ["k = 32", "k = 16"], [silent, q2_value]),
        ("Q3: painted minus other half", ["all steps", "A: 0 to 2", "B: 1", "C: 3"], [q3_all_runs["all"], *q3_runs.values()]),
        ("Q4: explained variance", ["at step 1", "at step 3"], [ev_new, q4_value]),
        ("Q5: largest shuffled |corr.|", ["160 pictures", "40 pictures"], [null_animal, q5_value]),
    ]
    for ax, (title, names, values) in zip(axes, panels):
        bars = ax.bar(names, values, color=["tab:gray"] + ["tab:red"] * (len(values) - 1))
        ax.bar_label(bars, fmt="%.2f" if max(values) < 50 else "%.0f", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=7)
    axes[0].set_ylabel("measured value (gray: from the lesson, red: the quiz run)", fontsize=7)
    fig.tight_layout()
    plt.show()
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.72, 0.775, 0.81, 0.86], "Q2": [100, 500, 1500, 3500], "Q4": [0.3, 0.6, 0.75, 0.85], "Q5": [0.25, 0.35, 0.45, 0.6]}
    for name, value in {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    q3_key = Ranking.from_values(q3_runs, eps=1.0).key_text
    assert q3_key == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {q3_key}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%
