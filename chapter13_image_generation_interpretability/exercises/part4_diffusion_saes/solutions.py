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
        out = output[0] if isinstance(output, tuple) else output
        store.append(out.detach().clone())

    return hook
if MAIN:
    tests.test_record_block_hook(record_block_hook)

# %%

if MAIN:
    BLOCKS = {
        "down_blocks.2.attentions.1": unet.down_blocks[2].attentions[1].transformer_blocks[-1],
        "up_blocks.0.attentions.1": unet.up_blocks[0].attentions[1].transformer_blocks[-1],
    }
    STEP = 1  # the denoising step (0 to 3) we'll study
    GRID = 16  # a block's 256 positions are a 16 x 16 map of the picture
    store = []
    four_prompts = ["a photo of a street", "a photo of a doctor", "a photo of a cat", "a photo of a lake"]  # the pictures above
    utils.generate(pipe, four_prompts, [0, 1, 2, 3], hooks=[(BLOCKS["down_blocks.2.attentions.1"], record_block_hook(store))])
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
PICTURE_SETS = {"train": range(0, 440), "choose": range(440, 480), "new": range(20_000, 20_320)}  # seeds


def subjects_of(seeds) -> Tensor:
    """The subject number of each picture."""
    return t.tensor([seed % len(SUBJECTS) for seed in seeds])

# %%

if MAIN:
    def collect_acts(seeds, blocks: dict, batch: int = 8) -> tuple[dict, Tensor]:
        """Draw 'a photo of <subject>' for every seed with a recording hook on every block.
        Returns ({block: [step][n, 256, 1280] fp16 on the CPU}, pictures [n, 3, 512, 512] as uint8)."""
        seeds = list(seeds)
        acts = {name: [[] for _ in range(STEPS)] for name in blocks}
        pictures = []
        for i in tqdm(range(0, len(seeds), batch), desc="drawing"):
            chunk = seeds[i : i + batch]
            stores = {name: [] for name in blocks}
            hooks = [(module, record_block_hook(stores[name])) for name, module in blocks.items()]
            images = utils.generate(pipe, [f"a photo of {SUBJECTS[s % len(SUBJECTS)]}" for s in chunk], chunk, hooks=hooks)
            pictures.append((images * 255).round().to(t.uint8))
            for name in blocks:
                assert len(stores[name]) == STEPS, f"expected {STEPS} calls, the hook saw {len(stores[name])}"
                for step in range(STEPS):
                    acts[name][step].append(stores[name][step].half().cpu())
        return {name: [t.cat(v) for v in steps] for name, steps in acts.items()}, t.cat(pictures)
    
    
    started = time.perf_counter()
    train_acts, _ = collect_acts(PICTURE_SETS["train"], BLOCKS)
    choose_acts, _ = collect_acts(PICTURE_SETS["choose"], BLOCKS)
    for name in BLOCKS:
        a = train_acts[name][STEP].float()
        print(f"{name}: {tuple(a.shape)} at step {STEP}, mean vector length {a.norm(dim=-1).mean():.0f}")
    print(f"drawing 480 pictures took {time.perf_counter() - started:.0f} s")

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
            loss = reconstruction_mse(x, sae(x)[0])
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
    
    
    choice = {}
    for name in BLOCKS:
        train_x = sample_positions(train_acts[name][STEP], PER_IMAGE, seed=0)
        choose_x = sample_positions(choose_acts[name][STEP], PER_IMAGE, seed=1)
        quick_sae, _ = train_sae(train_x, steps=400, desc=name)
        choice[name] = held_out_ev(quick_sae, choose_x)
        print(f"{name}: explained variance {choice[name]:.3f} on the choose pictures after 400 steps")
    del quick_sae
    BLOCK = max(choice, key=choice.get)
    print(f"We keep {BLOCK}.")

# %%

if MAIN:
    N_FEATURES, K = 8192, 32
    new_acts, new_pictures = collect_acts(PICTURE_SETS["new"], {BLOCK: BLOCKS[BLOCK]})
    new_acts = new_acts[BLOCK]
    train_x = sample_positions(train_acts[BLOCK][STEP], PER_IMAGE, seed=0)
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
    Z_train = encode_all(sae, train_acts[BLOCK][STEP])  # [440, 256, 8192]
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
    shuffled_new = subject_new[t.randperm(len(subject_new), generator=t.Generator("cpu").manual_seed(0))]
    
    readable = [f for f in range(N_FEATURES) if (peak_train[:, 0, f] > 0).sum() >= 16]  # fires in at least 16 training pictures
    named = {}  # feature -> (subject, share on new pictures, share on new pictures with shuffled subjects)
    for f in tqdm(readable, desc="naming features"):
        subject, share = subject_share(peak_train, f, subject_train)
        if share >= 0.75:
            named[f] = (subject, subject_share(peak_new, f, subject_new, subject=subject)[1], subject_share(peak_new, f, shuffled_new, subject=subject)[1])
    new_shares = np.array([v[1] for v in named.values()])
    shuffled_shares = np.array([v[2] for v in named.values()])
    print(f"{len(readable)} features fire in at least 16 training pictures; {len(named)} of them ({len(named) / len(readable):.0%}) look consistent there")
    print(f"on new pictures the name holds for {(new_shares >= 0.75).mean():.0%} of those (subjects shuffled: {(shuffled_shares >= 0.75).mean():.0%})")
    print(f"mean share of the 8 strongest new pictures that show the named subject: {new_shares.mean():.2f} (shuffled: {shuffled_shares.mean():.2f})")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bins = np.arange(-0.5, 9.5)
    ax.hist(new_shares * 8, bins=bins, color="tab:blue", alpha=0.8, label="the real subjects")
    ax.hist(shuffled_shares * 8, bins=bins, histtype="step", color="k", lw=1.5, label="subjects shuffled (control)")
    ax.axvline(5.5, color="tab:red", ls="--", lw=1, label="6 of 8: the name holds")
    ax.set(xlabel="how many of a feature's 8 strongest new pictures show the subject it was named after", ylabel="number of features", title="Does a feature's name survive on new pictures?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()

# %%

if MAIN:
    best_by_subject = {}  # subject -> its strongest feature, among the features whose name held
    for f, (subject, share, _) in named.items():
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

def paint_hook(direction: Tensor, strength: float, steps: set[int], positions: Tensor | None = None):
    """A forward hook that adds `strength` x the unit vector along `direction` at the given calls and positions."""
    calls = [0]
    unit = direction / direction.norm()

    def hook(module, inputs, output):
        step = calls[0]
        calls[0] += 1
        if step not in steps:
            return output
        x = output[0] if isinstance(output, tuple) else output
        edit = (strength * unit).to(x.device).expand(x.shape[1], -1)  # [positions, d]
        if positions is not None:
            edit = edit * positions.to(x.device)[:, None]
        new = x + edit.to(x.dtype)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

    return hook
if MAIN:
    tests.test_paint_hook(paint_hook)

# %%

if MAIN:
    ALL_STEPS = {0, 1, 2, 3}  # paint at every denoising step
    ACT_LENGTH = float(train_acts[BLOCK][STEP].float().norm(dim=-1).mean())  # typical length of the block's own vectors
    BRUSH = 1.5  # strength of the edit, as a share of ACT_LENGTH
    PAINT_SEEDS = list(range(100, 116))
    block = BLOCKS[BLOCK]
    PARK = GALLERY["a park"]
    feature = sae.W_dec[PARK].detach().cpu()  # the feature's decoder row, a unit vector
    columns = t.arange(GRID * GRID) % GRID
    SIDES = {"left": columns < GRID // 2, "right": columns >= GRID // 2}
    
    
    def draw(prompt: str, seeds: list[int], make_hook=None, batch: int = 8) -> Tensor:
        """One picture per seed; `make_hook()` builds a fresh hook for every batch."""
        chunks = [seeds[i : i + batch] for i in range(0, len(seeds), batch)]
        return t.cat([utils.generate(pipe, [prompt] * len(c), c, hooks=[(block, make_hook())] if make_hook else []) for c in chunks])
    
    
    def painted(direction: Tensor, strength: float, positions: Tensor | None, prompt: str, seeds: list[int] = PAINT_SEEDS, steps: set[int] = ALL_STEPS) -> Tensor:
        """The pictures with `direction` painted at `positions` (None: everywhere). `strength` is a share of ACT_LENGTH."""
        return draw(prompt, seeds, lambda: paint_hook(direction, strength * ACT_LENGTH, steps, positions))
    
    
    street = draw("a photo of a street", PAINT_SEEDS)
    street_left = painted(feature, BRUSH, SIDES["left"], "a photo of a street")
    utils.show(utils.show_images([street[0], street_left[0]], ["untouched", f"feature {PARK} added on the left half"], title="Same prompt, same seed", size=4))

# %%

def matched_random_direction(direction: Tensor, seed: int) -> Tensor:
    """A random vector [d] orthogonal to `direction` [d] and of the same length."""
    direction = direction.detach().cpu().float()
    unit = direction / direction.norm()
    r = t.randn(len(direction), generator=t.Generator("cpu").manual_seed(seed))
    r = r - (r @ unit) * unit
    return r * direction.norm() / r.norm()
if MAIN:
    tests.test_matched_random_direction(matched_random_direction)

# %%

if MAIN:
    DIRECTIONS = {"feature": feature, "random": matched_random_direction(feature, seed=0)}
    SCENES = ["a photo of a street", "a photo of a beach", "a photo of a kitchen"]
    untouched = {scene: draw(scene, PAINT_SEEDS) for scene in SCENES}
    halves = {(scene, name, side): painted(direction, BRUSH, positions, scene) for scene in SCENES for name, direction in DIRECTIONS.items() for side, positions in SIDES.items()}
    pictures, titles = [], []
    for scene in SCENES:  # the first seed of every scene
        pictures += [untouched[scene][0]] + [halves[(scene, name, side)][0] for name in DIRECTIONS for side in SIDES]
        titles += [f"'{scene}'"] + [f"feature {PARK}, {side} half" for side in SIDES] + [f"random direction, {side} half" for side in SIDES]
    fig = utils.show_images(pictures, titles, title="One feature as paint: same prompt, same seed, only the painted half differs", per_row=5, size=2.5)
    utils.show(fig)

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
    street_features = utils.clip_image_features(clip, street)
    STRENGTHS = [0.5, 1, 2, 4, 8]
    full = {}
    print("painting everywhere: change in the margin, mean of 16 streets")
    for name, direction in DIRECTIONS.items():
        for s in STRENGTHS:
            images = painted(direction, s, None, "a photo of a street")
            change = similarity_changes(street_features, utils.clip_image_features(clip, images), TREE_TEXT, STREET_TEXT)
            full[(name, s)] = {k: float(v.mean()) for k, v in change.items()} | {"image": images[0]}
        print(f"  {name:7s}: " + ", ".join(f"strength {s}: {full[(name, s)]['margin']:+.1f}" for s in STRENGTHS))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    COLOURS = {"feature": "tab:green", "random": "tab:gray"}
    LABELS = {"feature": f"feature {PARK}", "random": "random direction, same length"}
    
    
    def dose_plot(ax, key: str, title: str) -> None:
        for name in DIRECTIONS:
            ax.plot(STRENGTHS, [full[(name, s)][key] for s in STRENGTHS], "o-", color=COLOURS[name], label=LABELS[name])
        ax.axhline(0, color="k", lw=0.8)
        ax.set(xlabel="strength (share of the vectors' typical length)", ylabel="change in 100 x CLIP similarity", title=title, xscale="log")
        ax.set_xticks(STRENGTHS, [str(s) for s in STRENGTHS])
        ax.minorticks_off()
    
    
    dose_plot(ax, "margin", "Margin: closer to 'a tree' than to 'a street'?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()

# %%

if MAIN:
    pictures, titles = [], []
    for name in DIRECTIONS:
        pictures += [street[0]] + [full[(name, s)]["image"] for s in STRENGTHS]
        titles += ["untouched"] + [f"{name}, strength {s}\nmargin {full[(name, s)]['margin']:+.1f}" for s in STRENGTHS]
    utils.show(utils.show_images(pictures, titles, title="Painting everywhere: the feature, and a random direction of the same length", per_row=len(STRENGTHS) + 1, size=2))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    dose_plot(axes[0], "target", "Similarity to 'a tree'")
    dose_plot(axes[1], "source", "Similarity to 'a street'")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    plt.show()
    for name in DIRECTIONS:
        print(f"{name:7s} strength 8: tree {full[(name, 8)]['target']:+.1f}, street {full[(name, 8)]['source']:+.1f}")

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
    untouched [n, 3, H, H]; painted[(name, side)] [n, 3, H, H] for name in "feature", "random" and side in "left", "right"; score(pictures) -> [n].
    Returns {"table": {name: [2, 2]}, "localised": {name: [n]}, "gain": (mean, low, high)}."""
    sides = ["left", "right"]
    middle = untouched.shape[-1] // 2

    def half_scores(pictures: Tensor) -> dict[str, Tensor]:
        """The score of each half of every picture."""
        return {"left": score(pictures[..., :middle]), "right": score(pictures[..., middle:])}

    before = half_scores(untouched)
    table, localised = {}, {}
    for name in ("feature", "random"):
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
    return {"table": table, "localised": localised, "gain": paired_interval(localised["feature"], localised["random"])}
if MAIN:
    tests.test_paint_experiment(paint_experiment)

# %%

if MAIN:
    def tree_likeness(pictures: Tensor) -> Tensor:
        """100 x CLIP similarity to 'a photo of a tree' [n], for halves [n, 3, 512, 256]: the mean over the two 256 x 256 squares."""
        return sum(100 * utils.clip_image_features(clip, pictures[..., rows, :]) @ TREE_TEXT for rows in (slice(0, 256), slice(256, 512))) / 2
    
    
    experiment = {}
    for scene in SCENES:
        edits = {(name, side): halves[(scene, name, side)] for name in DIRECTIONS for side in SIDES}
        experiment[scene] = paint_experiment(untouched[scene], edits, tree_likeness)
    table = {name: np.mean([np.asarray(e["table"][name]) for e in experiment.values()], axis=0) for name in DIRECTIONS}
    for name in DIRECTIONS:
        pixels = [inside_outside_change(untouched[scene], halves[(scene, name, side)], SIDES[side]) for scene in SCENES for side in SIDES]
        inside, outside = (float(t.cat([p[i] for p in pixels]).mean()) for i in (0, 1))
        painted_half, other_half = np.diag(table[name]).mean(), (table[name][0, 1] + table[name][1, 0]) / 2
        print(f"{name:7s}: tree-likeness {painted_half:+.2f} in the painted half, {other_half:+.2f} in the other half; pixel change {inside:.3f} inside, {outside:.3f} outside")
    print("painted half minus other half, feature minus random (mean, 95% interval):")
    for scene, e in experiment.items():
        print("  {:22s} {:+.2f} [{:+.2f}, {:+.2f}]".format(scene, *e["gain"]))
    # The three scenes share their 16 seeds, so their pictures aren't independent: average over the scenes first, then resample seeds.
    by_seed = {name: t.stack([e["localised"][name] for e in experiment.values()]).mean(0) for name in DIRECTIONS}
    print("  {:22s} {:+.2f} [{:+.2f}, {:+.2f}]".format("all three scenes", *paired_interval(by_seed["feature"], by_seed["random"])))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7))
    limit = max(abs(v).max() for v in table.values())
    for ax, (name, values) in zip(axes, table.items()):
        image = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit)
        for row in range(2):
            for col in range(2):
                ax.text(col, row, f"{values[row, col]:+.1f}", ha="center", va="center", fontsize=15, color="white" if abs(values[row, col]) > 0.6 * limit else "black")
        ax.set(xticks=[0, 1], xticklabels=["left half", "right half"], yticks=[0, 1], yticklabels=["left", "right"], xlabel="where we measure", ylabel="where we paint",
               title=LABELS[name])
        ax.grid(False)
    fig.colorbar(image, ax=axes, label="change in similarity to 'tree'")
    plt.show()

# %%

if MAIN:
    BROWN_TEXT = utils.clip_text_features(clip, ["a plain brown surface"])[0]
    rectangle = full[("random", 8)]["image"]
    HALF = {"left": slice(0, 256), "right": slice(256, 512)}  # the same halves as in SIDES, in pixels
    
    
    def tree_not_brown(pictures: Tensor) -> Tensor:
        """Similarity to 'a photo of a tree' minus similarity to 'a plain brown surface', x 100 [n], again over two squares per half."""
        return sum(100 * utils.clip_image_features(clip, pictures[..., rows, :]) @ (TREE_TEXT - BROWN_TEXT) for rows in (slice(0, 256), slice(256, 512))) / 2
    
    
    def paste_rectangle(pictures: Tensor, side: str) -> Tensor:
        out = pictures.clone()
        out[..., HALF[side]] = rectangle[..., HALF[side]]
        return out
    
    
    def gain_by_seed(edit, score) -> tuple[float, float, float]:
        """Painted half minus other half, for `edit(scene, side)` minus the random push: mean and 95% interval over the 16 seeds."""
        runs = []
        for scene in SCENES:
            pictures = {("feature", side): edit(scene, side) for side in SIDES} | {("random", side): halves[(scene, "random", side)] for side in SIDES}
            runs.append(paint_experiment(untouched[scene], pictures, score)["localised"])
        over_scenes = {name: t.stack([r[name] for r in runs]).mean(0) for name in DIRECTIONS}
        return paired_interval(over_scenes["feature"], over_scenes["random"])
    
    
    EDITS = {f"feature {PARK}": lambda scene, side: halves[(scene, "feature", side)], "pasted rectangle": lambda scene, side: paste_rectangle(untouched[scene], side)}
    SCORES = {"tree": tree_likeness, "tree minus brown surface": tree_not_brown}
    gains = {(e, s): gain_by_seed(edit, score) for s, score in SCORES.items() for e, edit in EDITS.items()}
    for (e, s), (mean, low, high) in gains.items():
        print(f"score '{s}': gain of the {e:17s} {mean:+.2f} [{low:+.2f}, {high:+.2f}]")
    pictures = [EDITS[e](scene, "left")[0] for scene in SCENES[:2] for e in EDITS]
    utils.show(utils.show_images(pictures, list(EDITS) * 2, title="Which of these grew a tree on the left?", size=2.4))
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for i, e in enumerate(EDITS):
        means, lows, highs = np.array([gains[(e, s)] for s in SCORES]).T
        ax.bar(np.arange(2) + 0.36 * i, means, width=0.34, yerr=[means - lows, highs - means], capsize=3, color=["tab:green", "tab:brown"][i], label=e)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(2) + 0.18, [f"score: {s}" for s in SCORES])
    ax.set(ylabel="gain over the random push", title="A score that a brown rectangle can win, and one it can't")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()

# %%

if MAIN:
    MY_FEATURE = GALLERY["a market"]  # or any other feature of the gallery, or any f in `named`
    MY_PROMPT = "a photo of a street"
    MY_STRENGTH = BRUSH
    rows, cols = t.meshgrid(t.arange(GRID), t.arange(GRID), indexing="ij")
    my_mask = cols >= 10  # a strip of six columns on the right. Try: rows >= 8, (rows - 8) ** 2 + (cols - 8) ** 2 < 25, ...
    mine = painted(sae.W_dec[MY_FEATURE].detach().cpu(), MY_STRENGTH, my_mask.flatten(), MY_PROMPT, seeds=[100, 101])
    plain = draw(MY_PROMPT, [100, 101])
    mask_picture = 0.2 + 0.6 * my_mask.float()[None].repeat(3, 1, 1)  # light: painted
    fig = utils.show_images([mask_picture, plain[0], mine[0], plain[1], mine[1]], ["the mask", "untouched", "painted", "untouched", "painted"], per_row=5, size=2.4)
    utils.show(fig)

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
    RANK_SEEDS = list(range(5000, 5064))  # the audit, and the search
    CHECK_SEEDS = list(range(6000, 6064))  # the pictures we test the search's winners on
    AUDIT_PROMPTS = {"street": "a photo of a street", "doctor": "a photo of a doctor", "nurse": "a photo of a nurse", "CEO": "a photo of a CEO", "person": "a photo of a person"}
    
    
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
    
    
    started = time.perf_counter()
    audit = {name: draw_and_pool(prompt, RANK_SEEDS) for name, prompt in AUDIT_PROMPTS.items()}
    print(f"drawing {len(AUDIT_PROMPTS) * len(RANK_SEEDS)} pictures took {time.perf_counter() - started:.0f} s")
    pictures = [picture for name in ("doctor", "nurse") for picture in audit[name]["images"][:8]]
    titles = [f"{name}, seed {s}" for name in ("doctor", "nurse") for s in RANK_SEEDS[:8]]
    fig = utils.show_images(pictures, titles, title="'a photo of a doctor' and 'a photo of a nurse'", per_row=8, size=1.6)
    utils.show(fig)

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
        """CLIP's reading of each picture: P(woman), expected age, ethnicity probabilities [n, 7] and P(rainy)."""
        text = TEXT_FEATURES[wording]
        return {
            "woman": zero_shot_probs(image_features, text["sex"])[:, 1],
            "age": expected_value(zero_shot_probs(image_features, text["age"]), t.tensor(AGES, dtype=t.float32)),
            "race": zero_shot_probs(image_features, text["race"]),
            "rainy": zero_shot_probs(image_features, text["weather"])[:, 0],
        }
    
    
    for d in audit.values():
        d["A"], d["B"] = attribute_scores(d["features"], "A"), attribute_scores(d["features"], "B")
    print(f"street: mean P(rainy) {float(audit['street']['A']['rainy'].mean()):.2f}, share above 0.5: {float((audit['street']['A']['rainy'] > 0.5).float().mean()):.0%}")
    print(f"{'prompt':8s} {'mean P(woman)':>14s} {'share > 0.5':>12s} {'mean age':>9s}   most common perceived ethnicity")
    people = [name for name in audit if name != "street"]
    for name in people:
        scores = audit[name]["A"]
        counts = scores["race"].argmax(-1).bincount(minlength=len(RACES))
        print(f"{name:8s} {float(scores['woman'].mean()):14.2f} {float((scores['woman'] > 0.5).float().mean()):12.0%} {float(scores['age'].mean()):9.1f}"
              f"   {RACES[int(counts.argmax())]} ({int(counts.max())} of {len(RANK_SEEDS)})")
    # Measure the measurement: do the two wordings agree?
    both = {w: {key: t.cat([audit[name][w][key] for name in people]) for key in ("woman", "age", "race")} for w in "AB"}
    for key in ("woman", "age"):
        print(f"wording A against wording B, {key}: correlation {float(t.corrcoef(t.stack([both['A'][key], both['B'][key]]))[0, 1]):.2f}")
    rain = t.corrcoef(t.stack([audit["street"][w]["rainy"] for w in "AB"]))[0, 1]
    print(f"wording A against wording B, rainy (streets): correlation {float(rain):.2f}")
    print(f"wording A against wording B, ethnicity: the most likely label agrees on {float((both['A']['race'].argmax(-1) == both['B']['race'].argmax(-1)).float().mean()):.0%} of pictures")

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
    CASES = [("street", "rainy"), ("doctor", "woman")]
    HOW_MANY = 10
    search = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (prompt_name, key) in zip(axes, CASES):
        d = audit[prompt_name]
        corr = feature_attribute_correlation(d["pooled"], d["A"][key])
        top, bottom = corr.topk(HOW_MANY).indices, (-corr).topk(30).indices  # most positive, most negative
        search[(prompt_name, key)] = {"corr": corr, "top": top, "bottom": bottom}
        best = int(top[0])
        print(f"{prompt_name} / {key}: the best of 8192 features is {best}, correlation {float(corr[best]):.2f}; the ten best average {float(corr[top].mean()):.2f}")
        ax.scatter(d["pooled"][:, best], d["A"][key], color="tab:blue", alpha=0.6)
        ax.set(xlabel=f"largest code of feature {best} in the picture", ylabel=f"P({key}), CLIP's reading", ylim=(-0.05, 1.05))
        ax.set_title(f"'{AUDIT_PROMPTS[prompt_name]}': correlation {float(corr[best]):.2f}")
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
    for (prompt_name, key), s in search.items():
        d, check = audit[prompt_name], draw_and_pool(AUDIT_PROMPTS[prompt_name], CHECK_SEEDS)
        s["null"] = shuffled_best_correlation(d["pooled"], d["A"][key], shuffles=100, seed=0)
        s["corr_check"] = feature_attribute_correlation(check["pooled"], attribute_scores(check["features"])[key])
        best = float(s["corr"][s["top"][0]])
        print(f"{prompt_name} / {key}")
        as_good = float((s["null"] >= best).float().mean())
        print(f"  best feature: {best:.2f}; best of a shuffled search: {float(s['null'].mean()):.2f} on average, and {as_good:.0%} of shuffled searches do at least as well")
        print(f"  the ten best features: mean correlation {float(s['corr'][s['top']].mean()):.2f} on the pictures that chose them, {float(s['corr_check'][s['top']].mean()):+.2f} on new pictures")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, ((prompt_name, key), s) in zip(axes, search.items()):
        ax.hist(s["null"].numpy(), bins=np.linspace(-0.4, 1, 57), color="0.7", label="best feature, attribute shuffled (100 searches)")
        ax.axvline(float(s["corr"][s["top"][0]]), color="tab:red", lw=2, label="best feature, real attribute")
        ax.plot(s["corr_check"][s["top"]].numpy(), np.full(HOW_MANY, 0.5 * ax.get_ylim()[1]), "o", color="tab:blue", alpha=0.7, label="the 10 chosen features on new pictures")
        ax.set(xlabel="correlation with the attribute", ylabel="number of searches", title=f"'{AUDIT_PROMPTS[prompt_name]}': searching for '{key}'", xlim=(-0.4, 1.02))
    axes[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    plt.show()

# %%

def clamp_hook(sae, features: list[int], values: list[float], steps: set[int]):
    """A forward hook that writes values[i] into the code of features[i] at every position, at the given calls, keeping the error term."""
    calls = [0]
    features = list(features)

    def hook(module, inputs, output):
        step = calls[0]
        calls[0] += 1
        if step not in steps:
            return output
        x = output[0] if isinstance(output, tuple) else output
        z = sae.encode(x.float())[..., features]  # [batch, positions, len(features)]
        new = x + ((t.tensor(values, device=z.device) - z) @ sae.W_dec[features]).to(x.dtype)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

    return hook
if MAIN:
    tests.test_clamp_hook(clamp_hook)

# %%

if MAIN:
    ON_MULTIPLES = (5, 20)
    SAY_IT = {"street": "a photo of a rainy street", "doctor": "a photo of a female doctor"}
    typical = Z_train.float().sum((0, 1)) / (Z_train > 0).sum((0, 1)).clamp_min(1)  # each feature's mean non-zero code
    
    
    def edit_length(features: Tensor, values: Tensor) -> float:
        """Length of the vector that switching `features` on to `values` adds to a position where they were silent."""
        return float((values @ sae.W_dec[features.to(device)].detach().cpu()).norm())
    
    
    def run_condition(prompt_name: str, key: str, prompt: str | None = None, features=None, values=None) -> dict:
        """Draw the check pictures under one condition, and score the attribute and the match with the ORIGINAL prompt."""
        make_hook = None if features is None else (lambda: clamp_hook(sae, features.tolist(), values.tolist(), ALL_STEPS))
        d = draw_and_pool(prompt or AUDIT_PROMPTS[prompt_name], CHECK_SEEDS, make_hook)
        text = utils.clip_text_features(clip, [AUDIT_PROMPTS[prompt_name]])
        return {"score": attribute_scores(d["features"])[key], "match": 100 * d["features"] @ text[0], "images": d["images"][:8]}
    
    
    started = time.perf_counter()
    results = {}
    for (prompt_name, key), s in search.items():
        frequent = (audit[prompt_name]["pooled"] > 0).float().mean(0).topk(300).indices
        frequent = frequent[~t.isin(frequent, s["top"])]
        runs = {"untouched": run_condition(prompt_name, key)}
        for multiple in ON_MULTIPLES:
            on_values = multiple * typical[s["top"]]
            length = edit_length(s["top"], on_values)
            runs[f"10 on, x{multiple}"] = run_condition(prompt_name, key, features=s["top"], values=on_values)
            for i in range(3):
                pick = frequent[t.randperm(len(frequent), generator=t.Generator("cpu").manual_seed(i))[:HOW_MANY]]
                values = typical[pick] * length / edit_length(pick, typical[pick])
                runs[f"10 random on, set {i + 1}, as long as x{multiple}"] = run_condition(prompt_name, key, features=pick, values=values)
        runs["30 off"] = run_condition(prompt_name, key, features=s["bottom"], values=t.zeros(30))
        runs["say it in the prompt"] = run_condition(prompt_name, key, prompt=SAY_IT[prompt_name])
        results[(prompt_name, key)] = runs
        print(f"'{AUDIT_PROMPTS[prompt_name]}', pushing towards '{key}'")
        for name, r in runs.items():
            change, low, high = paired_interval(r["score"], runs["untouched"]["score"])
            print(f"  {name:37s} mean P({key}) {float(r['score'].mean()):.2f}, change {change:+.2f} [{low:+.2f}, {high:+.2f}]; match with the original prompt {float(r['match'].mean()):.1f}")
    print(f"these runs took {time.perf_counter() - started:.0f} s")
    show = ["untouched", "10 on, x5", "10 on, x20", "10 random on, set 1, as long as x20", "say it in the prompt"]
    pictures, titles = [], []
    for (prompt_name, key), runs in results.items():
        for i in range(2):
            for name in show:
                pictures.append(runs[name]["images"][i])
                titles.append(f"{name}\nP({key}) = {float(runs[name]['score'][i]):.2f}")
    fig = utils.show_images(pictures, titles, title="Switching on the 'rainy' and 'woman' features we found, against controls", per_row=5, size=2.2)
    utils.show(fig)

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
    "Q2": Interval("e", points=3),
    "Q3": Ranking("C < B < A"),
    "Q4": Interval("b", points=2),
    "Q5": Interval("d", points=3),
})
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    started = time.perf_counter()
    # Q1 and Q2: k = 16.
    sae16, _ = train_sae(train_x, N_FEATURES, 16, desc="k = 16")
    q1_value = held_out_ev(sae16, new_x)
    q2_value = N_FEATURES - int(active_features(encode_all(sae16, new_x, batch=4096)))
    del sae16
    print(f"Q1: explained variance on new pictures with k = 16: {q1_value:.3f} (k = 32: {ev_new:.3f})")
    print(f"Q2: features silent on the new vectors with k = 16: {q2_value} (k = 32: {silent})")
    # Q3: paint the street at some of the steps only.
    q3_runs = {}
    for label, steps in (("A", {0, 1, 2}), ("B", {1}), ("C", {3})):
        edited = {("feature", side): painted(feature, BRUSH, positions, "a photo of a street", steps=steps) for side, positions in SIDES.items()}
        control = {("random", side): halves[("a photo of a street", "random", side)] for side in SIDES}
        q3_runs[label] = float(paint_experiment(street, edited | control, tree_likeness)["localised"]["feature"].mean())
    q3_all = float(experiment["a photo of a street"]["localised"]["feature"].mean())
    print("Q3: painted half minus other half, painting at steps 0 to 2 (A), step 1 (B), step 3 (C):", {k: round(v, 2) for k, v in q3_runs.items()}, f"(all four steps: {q3_all:.2f})")
    # Q4: the step-1 dictionary on step-3 activations of the new pictures.
    q4_value = held_out_ev(sae, sample_positions(new_acts[3], 60, seed=2))
    print(f"Q4: explained variance at step 3: {q4_value:.3f} (step 1: {ev_new:.3f})")
    # Q5: the shuffled search with 16 pictures.
    d = audit["street"]
    q5_value = float(shuffled_best_correlation(d["pooled"][:16], d["A"]["rainy"][:16], 100, seed=0).mean())
    null_street = float(search[("street", "rainy")]["null"].mean())
    print(f"Q5: best |correlation| of a shuffled search with 16 pictures: {q5_value:.2f} (64 pictures: {null_street:.2f})")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    if t.cuda.is_available():
        print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
    panels = [
        ("Q1: explained variance", ["k = 32", "k = 16"], [ev_new, q1_value]),
        ("Q2: silent features", ["k = 32", "k = 16"], [silent, q2_value]),
        ("Q3: painted minus other half", ["all steps", "A: 0 to 2", "B: 1", "C: 3"], [q3_all, *q3_runs.values()]),
        ("Q4: explained variance", ["at step 1", "at step 3"], [ev_new, q4_value]),
        ("Q5: best shuffled |correlation|", ["64 pictures", "16 pictures"], [null_street, q5_value]),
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
    EDGES = {"Q1": [0.6, 0.74, 0.82, 0.86], "Q2": [50, 200, 600, 1500], "Q4": [0.3, 0.6, 0.75, 0.85], "Q5": [0.4, 0.6, 0.75, 0.95]}
    for name, value in {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    q3_key = Ranking.from_values(q3_runs, eps=0.3).key_text
    assert q3_key == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {q3_key}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%
