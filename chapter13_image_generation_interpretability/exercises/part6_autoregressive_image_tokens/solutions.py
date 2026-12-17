# %%


import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import Tensor, nn
from torch.nn import functional as F
from tqdm.auto import tqdm

chapter = "chapter13_image_generation_interpretability"
section = "part6_autoregressive_image_tokens"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

import part6_autoregressive_image_tokens.tests as tests
import part6_autoregressive_image_tokens.utils as utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
MAIN = __name__ == "__main__"
if MAIN:
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    t.backends.cudnn.deterministic = True  # the same seed gives the same trained model
    plt.rcParams.update({"figure.dpi": 100, "axes.grid": False})

# %%

if MAIN:
    images_all, classes_all, masks_all = utils.make_dataset(60_000, seed=0, device=device)
    N_TRAIN = 58_000
    train_images, held_images = images_all[:N_TRAIN], images_all[N_TRAIN:]
    train_classes, held_classes = classes_all[:N_TRAIN], classes_all[N_TRAIN:]
    fig = utils.show_grid(held_images[:16], [utils.class_name(int(c)) for c in held_classes[:16]], columns=8, title="Scenes from the shape world: the class names the coloured object")
    plt.show()

# %%

def nearest_codes(z: Tensor, codebook: Tensor) -> Tensor:
    """Index of the closest codebook row (squared Euclidean distance) for every vector: [..., D], [K, D] -> [...]."""
    distances = (z.unsqueeze(-2) - codebook).pow(2).sum(-1)  # [..., K]
    return distances.argmin(-1)


if MAIN:
    tests.test_nearest_codes(nearest_codes)

# %%

def straight_through_quantized(z_e: Tensor, z_q: Tensor) -> Tensor:
    """Forward: z_q. Backward: the gradient goes to z_e unchanged."""
    return z_e + (z_q - z_e).detach()


if MAIN:
    tests.test_straight_through_quantized(straight_through_quantized)

# %%

def vq_objective(z_e: Tensor, z_q: Tensor, beta: float = 0.25) -> Tensor:
    """The codebook loss plus beta times the commitment loss."""
    codebook_loss = (z_e.detach() - z_q).pow(2).mean()
    commitment_loss = (z_e - z_q.detach()).pow(2).mean()
    return codebook_loss + beta * commitment_loss


if MAIN:
    tests.test_vq_objective(vq_objective)

# %%

class VQVAE(nn.Module):
    def __init__(self, codebook_size: int = 128, dim: int = 32, down: int = 2, width: int = 64):
        super().__init__()
        encoder, decoder = [], [nn.Conv2d(dim, width, 3, 1, 1), nn.ReLU()]
        channels = 3
        for _ in range(down):
            encoder += [nn.Conv2d(channels, width, 4, 2, 1), nn.ReLU()]
            decoder += [nn.ConvTranspose2d(width, width, 4, 2, 1), nn.ReLU()]
            channels = width
        encoder += [nn.Conv2d(width, width, 3, 1, 1), nn.ReLU(), nn.Conv2d(width, dim, 1)]
        decoder += [nn.Conv2d(width, 3, 3, 1, 1)]
        self.encoder, self.decoder = nn.Sequential(*encoder), nn.Sequential(*decoder)
        self.codebook = nn.Parameter(t.randn(codebook_size, dim))

    def encode(self, images: Tensor) -> Tensor:
        """[n, 3, H, W] -> encoder vectors [n, h, w, dim]."""
        return self.encoder(images).permute(0, 2, 3, 1).float()

    def decode_codes(self, codes: Tensor) -> Tensor:
        """Token grid [n, h, w] -> images [n, 3, H, W]."""
        return self.decoder(self.codebook[codes].permute(0, 3, 1, 2))

    def forward(self, images: Tensor):
        z_e = self.encode(images)
        codes = nearest_codes(z_e.detach(), self.codebook)
        z_q = self.codebook[codes]
        reconstruction = self.decoder(straight_through_quantized(z_e, z_q).permute(0, 3, 1, 2))
        return reconstruction, codes, vq_objective(z_e, z_q), z_e

    @t.no_grad()
    def tokenize(self, images: Tensor, batch_size: int = 1000) -> Tensor:
        """Images -> token grids [n, h, w]."""
        return t.cat([nearest_codes(self.encode(images[i : i + batch_size]), self.codebook) for i in range(0, len(images), batch_size)])

    @t.no_grad()
    def detokenize(self, codes: Tensor, batch_size: int = 1000) -> Tensor:
        return t.cat([self.decode_codes(codes[i : i + batch_size]).float() for i in range(0, len(codes), batch_size)]).clamp(-1, 1)

# %%

def restart_dead_codes(codebook: Tensor, z_e: Tensor, counts: Tensor) -> Tensor:
    """A copy of `codebook` where the rows with zero count are replaced by random rows of `z_e`."""
    new_codebook = codebook.clone()
    dead = counts == 0
    if dead.any():
        picks = t.randint(0, len(z_e), (int(dead.sum()),), device=z_e.device)
        new_codebook[dead] = z_e[picks].to(codebook.dtype)
    return new_codebook


if MAIN:
    tests.test_restart_dead_codes(restart_dead_codes)

# %%

def train_vqvae(
    images: Tensor,
    codebook_size: int = 128,
    down: int = 2,
    steps: int = 6000,
    restart_every: int = 200,
    seed: int = 0,
    batch_size: int = 256,
    lr: float = 2e-3,
    progress: bool = True,
):
    """Train a VQ-VAE. Returns the model and the list of reconstruction losses."""
    t.manual_seed(seed)
    model = VQVAE(codebook_size, down=down).to(device)
    optimiser = t.optim.Adam(model.parameters(), lr=lr)
    schedule = t.optim.lr_scheduler.OneCycleLR(optimiser, lr, total_steps=steps)
    counts = t.zeros(codebook_size, device=device)
    losses = []
    for step in tqdm(range(steps), disable=not progress, desc="VQ-VAE"):
        x = images[t.randint(0, len(images), (batch_size,), device=device)]
        with t.autocast(device.type, dtype=t.bfloat16, enabled=device.type == "cuda"):
            reconstruction, codes, vq_loss, z_e = model(x)
        loss = F.mse_loss(reconstruction.float(), x) + vq_loss
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        schedule.step()
        losses.append(F.mse_loss(reconstruction.float(), x).item())
        counts += t.bincount(codes.flatten(), minlength=codebook_size)
        if restart_every and (step + 1) % restart_every == 0:
            if step < 0.5 * steps:  # stop restarting halfway, so the last codes have time to settle
                with t.no_grad():
                    model.codebook.data = restart_dead_codes(model.codebook.data, z_e.detach().reshape(-1, z_e.shape[-1]), counts)
            counts.zero_()
    return model, losses

# %%

def code_usage(codes: Tensor, vocabulary_size: int) -> tuple[Tensor, float]:
    """(counts [vocabulary_size], perplexity exp(H)) of the codes in any-shaped integer tensor `codes`."""
    counts = t.bincount(codes.flatten().long(), minlength=vocabulary_size)
    probabilities = counts.double() / counts.sum()
    used = probabilities[probabilities > 0]
    perplexity = float(t.exp(-(used * used.log()).sum()))
    return counts, perplexity


def quantization_mse(z_e: Tensor, codes: Tensor, codebook: Tensor) -> float:
    """Mean squared error per entry between the encoder vectors and the codebook rows that replace them."""
    return float((z_e - codebook[codes]).pow(2).mean())


if MAIN:
    tests.test_code_usage(code_usage)
    tests.test_quantization_mse(quantization_mse)

# %%

if MAIN:
    start = time.time()
    vq_plain, losses_plain = train_vqvae(train_images, restart_every=0)
    vq, losses_vq = train_vqvae(train_images, restart_every=200)
    print(f"two tokenizers trained in {time.time() - start:.0f}s")
    usage = {}
    for name, model in [("no restarts", vq_plain), ("with restarts", vq)]:
        codes = model.tokenize(held_images)
        counts, perplexity = code_usage(codes, 128)
        z_e = model.encode(held_images).detach()
        reconstruction = model.detokenize(codes)
        pixel_mse = F.mse_loss(reconstruction, held_images).item()
        usage[name] = counts.cpu().numpy()
        print(f"{name:14s} codes used: {int((counts > 0).sum()):3d} of 128   perplexity {perplexity:6.1f}   "
              f"encoder-to-code MSE {quantization_mse(z_e, codes, model.codebook.detach()):.4f}   pixel MSE {pixel_mse:.4f}")
    fig = utils.plot_usage(usage, "Held-out code usage")
    plt.show()

# %%

if MAIN:
    tokens_held = vq.tokenize(held_images)
    reconstruction_plain = vq_plain.detokenize(vq_plain.tokenize(held_images[:8]))
    reconstruction_vq = vq.detokenize(tokens_held[:8])
    fig = utils.show_grid(t.cat([held_images[:8], reconstruction_plain, reconstruction_vq]), columns=8, scale=1.4,
                          title="Top: held-out images. Middle: through the tokenizer without restarts. Bottom: with restarts")
    plt.show()

# %%

def code_gallery(token_grids: Tensor, images: Tensor, code: int, n: int = 10) -> Tensor:
    """The pixel patches [m, 3, p, p] under the first `n` tokens equal to `code`."""
    p = images.shape[-1] // token_grids.shape[-1]
    places = (token_grids == code).nonzero()[:n]
    return t.stack([images[i, :, r * p : (r + 1) * p, c * p : (c + 1) * p] for i, r, c in places.tolist()]) if len(places) else images[:0, :, :p, :p]


if MAIN:
    tests.test_code_gallery(code_gallery)

# %%

if MAIN:
    counts_vq = usage["with restarts"]
    mean_patch = {}
    for k in range(128):
        patches = code_gallery(tokens_held, held_images, k, n=200)
        if len(patches) >= 10:
            mean_patch[k] = patches
    palette = {"background": t.tensor([0.08, 0.08, 0.08]), "grey": t.tensor([0.55, 0.55, 0.55]), "red": utils.world.PALETTE[0], "green": utils.world.PALETTE[1], "blue": utils.world.PALETTE[2], "yellow": utils.world.PALETTE[3]}
    shown = []
    for name, colour in palette.items():  # the most used code whose patches are closest to each colour
        best = min(mean_patch, key=lambda k: float((utils.to_unit(mean_patch[k]).mean((0, 2, 3)).cpu() - colour).pow(2).sum()) if k not in shown else 9.0)
        shown.append(best)
    edgeness = {k: float(utils.to_unit(p).std((2, 3)).mean()) for k, p in mean_patch.items() if k not in shown}
    shown.append(max(edgeness, key=edgeness.get))  # the code whose patches mix colours the most: an edge code
    rows = []
    for k in shown:
        patches = code_gallery(tokens_held, held_images, k, n=10)
        drawn = vq.detokenize(t.full((1, 8, 8), k, device=device))[:, :, 12:16, 12:16]  # what the decoder draws for a flat field of this code
        rows.append((f"code {k}\n({int(counts_vq[k])} uses)", t.cat([patches, drawn])))
    rarest = int(np.argmin(counts_vq))
    plain_unused = int(np.argmin(usage["no restarts"]))
    for label, model, grids, k in (("rarest (restarts)", vq, tokens_held, rarest), ("never used (no restarts)", vq_plain, vq_plain.tokenize(held_images), plain_unused)):
        drawn = model.detokenize(t.full((1, 8, 8), k, device=device))[:, :, 12:16, 12:16]
        rows.append((f"{label}\ncode {k}, {int((grids == k).sum())} uses", t.cat([code_gallery(grids, held_images, k, n=10), drawn])))
    fig = utils.plot_gallery(rows, "Patches behind each code (last tile: what the decoder draws for a field of that code alone)", per_row=11)
    plt.show()

# %%

def causal_attention(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    """Causal scaled dot-product attention over the last two axes. Returns (output, weights)."""
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    future = t.triu(t.ones(scores.shape[-2:], dtype=t.bool, device=scores.device), diagonal=1)
    weights = scores.masked_fill(future, float("-inf")).softmax(-1)
    return weights @ v, weights


if MAIN:
    tests.test_causal_attention(causal_attention)

# %%

class AttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.qkv, self.out = nn.Linear(d_model, 3 * d_model), nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.weights = None  # filled in when the model is asked to record attention

    def forward(self, x: Tensor, record: bool = False) -> Tensor:
        batch, length, d_model = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(batch, length, 3, self.n_heads, d_model // self.n_heads).permute(2, 0, 3, 1, 4)
        attended, weights = causal_attention(q, k, v)
        if record:
            self.weights = weights.detach()
        x = x + self.out(attended.transpose(1, 2).reshape(batch, length, d_model))
        return x + self.mlp(self.norm2(x))


class ImageGPT(nn.Module):
    def __init__(self, vocab: int = 128, n_classes: int = 12, n_tokens: int = 64, d_model: int = 128, n_layers: int = 4, n_heads: int = 4):
        super().__init__()
        self.token_embedding, self.class_embedding = nn.Embedding(vocab, d_model), nn.Embedding(n_classes, d_model)
        self.position = nn.Parameter(t.zeros(n_tokens, d_model))
        self.blocks = nn.ModuleList(AttentionBlock(d_model, n_heads) for _ in range(n_layers))
        self.norm, self.head = nn.LayerNorm(d_model), nn.Linear(d_model, vocab)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, classes: Tensor, tokens: Tensor, record: bool = False) -> Tensor:
        """classes [B], tokens [B, L] (L <= 63) -> logits [B, L + 1, vocab]: entry i predicts token i."""
        x = t.cat([self.class_embedding(classes)[:, None], self.token_embedding(tokens)], 1)
        x = x + self.position[: x.shape[1]]
        for block in self.blocks:
            x = block(x, record)
        return self.head(self.norm(x))

# %%

def next_token_logits(model: ImageGPT, classes: Tensor, prefix: Tensor) -> Tensor:
    """Logits [B, vocab] for the token that follows `prefix` [B, L]."""
    return model(classes, prefix)[:, -1]


def pick_token(logits: Tensor, u: Tensor, temperature: float = 1.0) -> Tensor:
    """Inverse-CDF sample from softmax(logits / temperature), one uniform number `u` [B] per row."""
    cumulative = (logits.float() / temperature).softmax(-1).cumsum(-1)
    return (cumulative < u[:, None]).sum(-1).clamp(max=logits.shape[-1] - 1)


@t.no_grad()
def greedy_image_tokens(model: ImageGPT, classes: Tensor, n_tokens: int = 64) -> Tensor:
    """The most likely image for each class, one token at a time: [B, n_tokens]."""
    tokens = t.zeros(len(classes), 0, dtype=t.long, device=classes.device)
    for _ in range(n_tokens):
        tokens = t.cat([tokens, next_token_logits(model, classes, tokens).argmax(-1, keepdim=True)], 1)
    return tokens


if MAIN:
    tests.test_next_token_logits(next_token_logits)
    tests.test_pick_token(pick_token)
    tests.test_greedy_image_tokens(greedy_image_tokens)

# %%

@t.no_grad()
def sample(model: ImageGPT, classes: Tensor, uniforms: Tensor, temperature: float = 1.0) -> Tensor:
    """Sample [B, 64] tokens, one per step, using uniforms [B, 64] as the randomness (so a sample can be replayed)."""
    tokens = t.zeros(len(classes), 0, dtype=t.long, device=classes.device)
    for position in range(uniforms.shape[1]):
        new = pick_token(next_token_logits(model, classes, tokens), uniforms[:, position], temperature)
        tokens = t.cat([tokens, new[:, None]], 1)
    return tokens


def draw_uniforms(n: int, seed: int, n_tokens: int = 64) -> Tensor:
    return t.rand(n, n_tokens, generator=t.Generator(device=device).manual_seed(seed), device=device)


def train_image_gpt(tokens: Tensor, classes: Tensor, steps: int = 6000, seed: int = 0, batch_size: int = 256, lr: float = 1e-3, progress: bool = True):
    """Train the class-conditional generator on [N, 64] tokens. Returns the model and the list of losses."""
    t.manual_seed(seed)
    model = ImageGPT().to(device)
    optimiser = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    schedule = t.optim.lr_scheduler.OneCycleLR(optimiser, lr, total_steps=steps)
    losses = []
    for _ in tqdm(range(steps), disable=not progress, desc="image GPT"):
        i = t.randint(0, len(tokens), (batch_size,), device=device)
        with t.autocast(device.type, dtype=t.bfloat16, enabled=device.type == "cuda"):
            logits = model(classes[i], tokens[i, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tokens[i].reshape(-1))
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        schedule.step()
        losses.append(loss.item())
    return model.eval(), losses

# %%

if MAIN:
    tokens_train = vq.tokenize(train_images).flatten(1)  # raster order: row by row
    tokens_held_flat = tokens_held.flatten(1)
    start = time.time()
    gpt, losses_gpt = train_image_gpt(tokens_train, train_classes)
    print(f"generator trained in {time.time() - start:.0f}s; final training loss {np.mean(losses_gpt[-100:]):.3f} nats per token")
    with t.no_grad():
        held_logits = gpt(held_classes, tokens_held_flat[:, :-1])
        held_loss = F.cross_entropy(held_logits.reshape(-1, 128), tokens_held_flat.reshape(-1)).item()
    print(f"held-out loss {held_loss:.3f} nats per token (uniform guessing over 128 codes would be {math.log(128):.3f})")

# %%

if MAIN:
    demo_classes = t.tensor([0, 4, 8, 11], device=device).repeat_interleave(3)  # red circle, green square, blue triangle, yellow triangle
    demo_tokens = sample(gpt, demo_classes, draw_uniforms(12, seed=5))
    demo_images = vq.detokenize(demo_tokens.view(-1, 8, 8))
    greedy_images = vq.detokenize(greedy_image_tokens(gpt, demo_classes[::3]).view(-1, 8, 8))
    fig = utils.show_grid(t.cat([demo_images, greedy_images]), [utils.class_name(int(c)) for c in demo_classes] + [f"greedy {utils.class_name(int(c))}" for c in demo_classes[::3]],
                          columns=8, scale=1.5, title="Samples at temperature 1 (first 12) and greedy pictures (last 4)")
    plt.show()
    check_classes = t.arange(1200, device=device) % 12
    check_images = vq.detokenize(sample(gpt, check_classes, draw_uniforms(1200, seed=6)).view(-1, 8, 8))
    valid_share = utils.valid_single_object(check_images, check_classes // 3).float().mean().item()
    print(f"valid single objects at temperature 1: {valid_share:.3f} of 1200 samples")

# %%

def offset_attention(weights: Tensor) -> Tensor:
    """Mean attention to the token `o` positions back, for o = 1 ... T-1: [B, T, T] -> [T - 1]."""
    length = weights.shape[-1]
    return t.stack([weights.diagonal(offset=-o, dim1=-2, dim2=-1).mean() for o in range(1, length)])


if MAIN:
    tests.test_offset_attention(offset_attention)

# %%

if MAIN:
    untrained = ImageGPT().to(device).eval()
    profiles = {}
    with t.no_grad():
        for name, model in [("trained", gpt), ("untrained", untrained)]:
            model(held_classes[:200], tokens_held_flat[:200, :-1], record=True)
            profiles[name] = np.stack([offset_attention(block.weights[:, h]).cpu().numpy() for block in model.blocks for h in range(block.weights.shape[1])])
    fig = utils.plot_offset_attention(profiles["trained"], profiles["untrained"])
    plt.show()
    head_left, head_above = profiles["trained"][:, 0], profiles["trained"][:, 7]
    best_above = int(head_above.argmax())
    print(f"trained: strongest head for the token above is L{best_above // 4}.H{best_above % 4} with mean weight {head_above.max():.3f} (left neighbour: {head_left[best_above]:.3f}); "
          f"strongest for the left neighbour: {head_left.max():.3f}; untrained heads reach {profiles['untrained'][:, 7].max():.3f} at 8 back")

# %%

@t.no_grad()
def regenerate_with_patch(model: ImageGPT, classes: Tensor, tokens: Tensor, position, code, uniforms: Tensor, temperature: float = 1.0) -> Tensor:
    """Force `code` at `position`, keep the tokens before it, regenerate every token after it."""
    batch, n_tokens = tokens.shape
    position = t.as_tensor(position, device=tokens.device).expand(batch)
    code = t.as_tensor(code, device=tokens.device).expand(batch)
    out = tokens[:, :0]
    for i in range(n_tokens):
        new = pick_token(next_token_logits(model, classes, out), uniforms[:, i], temperature)
        new = t.where(position == i, code, t.where(position > i, tokens[:, i], new))
        out = t.cat([out, new[:, None]], 1)
    return out


if MAIN:
    tests.test_regenerate_with_patch(regenerate_with_patch)

# %%

def outside_patch_changes(reference: Tensor, edited: Tensor, patch_mask: Tensor, threshold: float = 0.3) -> Tensor:
    """Per image, the number of pixels that changed by more than `threshold` in some channel and lie outside `patch_mask`."""
    changed = (edited - reference).abs().amax(-3) > threshold  # [n, H, W]
    return (changed & ~patch_mask.bool()).flatten(-2).sum(-1)


def object_mask_iou(image: Tensor, truth_mask: Tensor, colour: str) -> Tensor:
    """Per image, the IoU between the pixels of colour `colour` and `truth_mask`."""
    predicted = utils.colour_masks(image, colour)
    truth = truth_mask.bool()
    union = (predicted | truth).flatten(-2).sum(-1)
    inter = (predicted & truth).flatten(-2).sum(-1)
    return t.where(union > 0, inter / union.clamp(min=1), t.ones_like(union, dtype=t.float))


if MAIN:
    tests.test_outside_patch_changes(outside_patch_changes)
    tests.test_object_mask_iou(object_mask_iou)

# %%

POSITION_LABELS = ["first", "25%", "middle", "75%", "last", "after"]


def decode_in_order(vq_model: VQVAE, tokens: Tensor, order: str = "raster") -> Tensor:
    """[n, 64] tokens in generation order -> images. `order="column"` means the tokens were listed column by column."""
    grid = tokens.view(-1, 8, 8)
    return vq_model.detokenize(grid.transpose(1, 2) if order == "column" else grid)


def edit_positions(object_tokens: Tensor) -> Tensor:
    """[n, 64] bool (in generation order) -> [n, 6] positions: first, 25%, middle, 75%, last object token, and one after the object."""
    out = []
    for row in object_tokens:
        idx = row.nonzero().flatten()
        k = len(idx)
        picks = [idx[min(k - 1, int(round(q * (k - 1))))] for q in (0, 0.25, 0.5, 0.75, 1.0)] if k else [idx.new_tensor(0)] * 5
        out.append(t.stack([*picks, picks[-1].new_tensor(min(63, int(picks[-1]) + 9))]))
    return t.stack(out)


def survival_iou(images: Tensor, truth: Tensor, colour_ids: Tensor) -> Tensor:
    """object_mask_iou of each image against the original object's mask, in the object's own colour."""
    out = t.zeros(len(images), device=images.device)
    for k, name in enumerate(utils.COLOUR_NAMES):
        pick = colour_ids == k
        if pick.any():
            out[pick] = object_mask_iou(images[pick], truth[pick], name)
    return out


@t.no_grad()
def find_donor(vq_model: VQVAE, tokens: Tensor, positions: Tensor, order: str = "raster") -> int:
    """The code that puts the most blue into the picture when written over the first object token (all 128 tried)."""
    scores = []
    for code in range(vq_model.codebook.shape[0]):
        edited = tokens.clone()
        edited[t.arange(len(tokens)), positions] = code
        scores.append(utils.colour_masks(decode_in_order(vq_model, edited, order), "blue").flatten(1).sum(1).float().mean())
    return int(t.stack(scores).argmax())


@t.no_grad()
def edit_study(vq_model, generator, n=900, seed=0, order="raster", temperature=1.0, donor=None):
    """Sample n pictures, edit one token of each object, compare the local decode with the regenerated future."""
    classes = t.arange(n, device=device) % 12
    uniforms = draw_uniforms(n, seed=1000 + seed)
    tokens = sample(generator, classes, uniforms, temperature)
    images = decode_in_order(vq_model, tokens, order)
    colour_ids = classes // 3
    truth = t.zeros(n, 32, 32, dtype=t.bool, device=device)
    for k, name in enumerate(utils.COLOUR_NAMES):
        truth[colour_ids == k] = utils.colour_masks(images[colour_ids == k], name)
    object_grid = utils.token_mask(truth)  # [n, 8, 8], raster
    object_tokens = (object_grid.transpose(1, 2) if order == "column" else object_grid).flatten(1)
    keep = (truth.flatten(1).sum(1) >= 20) & (object_tokens.sum(1) >= 4) & (colour_ids != 2)
    classes, uniforms, tokens, images, truth, colour_ids, object_tokens = (x[keep] for x in (classes, uniforms, tokens, images, truth, colour_ids, object_tokens))
    positions = edit_positions(object_tokens)  # [m, 6]
    if donor is None:
        donor = find_donor(vq_model, tokens, positions[:, 0], order)
    rows = t.arange(len(tokens), device=device)
    generator_random = t.Generator(device=device).manual_seed(seed + 77)
    result = {"keep": keep, "classes": classes, "images": images, "truth": truth, "tokens": tokens, "positions": positions, "donor": donor,
              "iou": {"blue code, regenerated": [], "random code, regenerated": [], "blue code, local decode": []},
              "blue": {"blue code, regenerated": [], "random code, regenerated": [], "blue code, local decode": []}, "local": [], "regenerated": []}
    def record(name, edited_images, truth, colour_ids):
        result["iou"][name].append(survival_iou(edited_images, truth, colour_ids).cpu().numpy())
        result["blue"][name].append((utils.colour_masks(edited_images, "blue").flatten(1).sum(1) >= 20).float().cpu().numpy())

    for j in range(6):
        pos = positions[:, j]
        for kind in ("blue", "random"):
            code = t.full_like(pos, donor) if kind == "blue" else t.randint(0, 128, pos.shape, device=device, generator=generator_random)
            regenerated = regenerate_with_patch(generator, classes, tokens, pos, code, uniforms, temperature)
            record(f"{kind} code, regenerated", decode_in_order(vq_model, regenerated, order), truth, colour_ids)
            if kind == "blue":
                local = tokens.clone()
                local[rows, pos] = code
                record("blue code, local decode", decode_in_order(vq_model, local, order), truth, colour_ids)
                result["local"].append(local)
                result["regenerated"].append(regenerated)
    return result

# %%

if MAIN:
    start = time.time()
    study = edit_study(vq, gpt)
    curves = {name: np.array([v.mean() for v in values]) for name, values in study["iou"].items()}
    n_valid = len(study["tokens"])
    noop = regenerate_with_patch(gpt, study["classes"], study["tokens"], study["positions"][:, 0], study["tokens"][t.arange(n_valid), study["positions"][:, 0]], draw_uniforms(400, seed=1000)[study["keep"]])
    print(f"edit study on {n_valid} pictures ({time.time() - start:.0f}s); blue donor code {study['donor']}")
    print(f"no-op edit reproduces the original tokens: {(noop == study['tokens']).float().mean().item():.4f} of tokens identical")
    for name, values in curves.items():
        print(f"{name:26s}", "  ".join(f"{label}: {v:.3f}" for label, v in zip(POSITION_LABELS, values)))
    print("share of pictures with a blue object afterwards (20 or more blue pixels):")
    for name, values in study["blue"].items():
        print(f"{name:26s}", "  ".join(f"{label}: {v.mean():.3f}" for label, v in zip(POSITION_LABELS, values)))

# %%

if MAIN:
    show = t.tensor([0, 1, 2, 3, 4, 5], device=device)
    first_pos = study["positions"][show, 0]
    rows_to_show = []
    for i, s in enumerate(show.tolist()):
        local_image = vq.detokenize(study["local"][0][s : s + 1].view(-1, 8, 8))
        regen_image = vq.detokenize(study["regenerated"][0][s : s + 1].view(-1, 8, 8))
        scores = [study["iou"]["blue code, local decode"][0][s], study["iou"]["blue code, regenerated"][0][s]]
        rows_to_show.append((t.cat([study["images"][s : s + 1]] * 2 + [local_image, regen_image]), scores, divmod(int(first_pos[i]), 8)))
    blue_curves = {name: np.array([v.mean() for v in values]) for name, values in study["blue"].items()}
    fig = utils.plot_signature(rows_to_show, curves, blue_curves, POSITION_LABELS)
    plt.show()
    share = {}
    for name, key in (("local decode", "local"), ("regenerated", "regenerated")):
        edited_images = vq.detokenize(study[key][0].view(-1, 8, 8))
        first_patch = t.zeros(len(edited_images), 32, 32, dtype=t.bool, device=device)
        for i, p in enumerate(study["positions"][:, 0].tolist()):
            r, c = divmod(p, 8)
            first_patch[i, r * 4 : r * 4 + 4, c * 4 : c * 4 + 4] = True
        changed = ((edited_images - study["images"]).abs().amax(1) > 0.3)
        inside = (changed & study["truth"]).flatten(1).sum(1).float()
        total = changed.flatten(1).sum(1).float().clamp(min=1)
        outside_patch = outside_patch_changes(study["images"], edited_images, first_patch)
        share[name] = ((inside / total).mean().item(), outside_patch.float().mean().item(), (changed.flatten(1).sum(1) > 0).float().mean().item())
        print(f"{name:13s}: {share[name][0]:.3f} of the changed pixels lie inside the original object; {share[name][1]:.1f} changed pixels per picture outside the edited patch")

# %%

if MAIN:
    picture, position, new_code = 0, int(study["positions"][0, 4]), study["donor"]
    tokens_now = study["tokens"][picture : picture + 1]
    original = vq.detokenize(tokens_now.view(-1, 8, 8))
    regenerated_now = regenerate_with_patch(gpt, study["classes"][picture : picture + 1], tokens_now, position, new_code, draw_uniforms(400, seed=1000)[study["keep"]][picture : picture + 1])
    local_now = tokens_now.clone()
    local_now[0, position] = new_code
    fig = utils.show_grid(t.cat([original, vq.detokenize(local_now.view(-1, 8, 8)), vq.detokenize(regenerated_now.view(-1, 8, 8))]),
                          ["original", f"local: token {position} = {new_code}", "regenerated"], columns=3, scale=2.2)
    plt.show()
    print(f"tokens that differ from the original after regeneration: {int((regenerated_now != tokens_now).sum())} of 64")

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "A < B < C", smallest to largest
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
        "Q1": Interval("e", points=2),
        "Q2": Interval("d", points=3),
        "Q3": Ranking("A < B < C"),
        "Q4": Interval("b", points=3),
        "Q5": Interval("c", points=3),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value, edges):
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {"Q1": [6, 12, 20, 28], "Q2": [0.3, 0.5, 0.65, 0.8], "Q4": [0.15, 0.45, 0.65, 0.85], "Q5": [0.0008, 0.0015, 0.004, 0.008]}
    SEEDS = (0, 1, 2)
    start = time.time()
    quiz_runs = {"Q1": [], "Q2": [], "Q3": {"A": [], "B": [], "C": []}, "Q4": [], "Q5": []}
    lesson = {0: (vq, gpt)}
    for seed in SEEDS[1:]:  # a second full pipeline: tokenizer, then generator
        vq_s, _ = train_vqvae(train_images, seed=seed, progress=False)
        gpt_s, _ = train_image_gpt(vq_s.tokenize(train_images).flatten(1), train_classes, seed=seed, progress=False)
        lesson[seed] = (vq_s, gpt_s)
    q_studies = {0: study}
    for seed in SEEDS:
        vq_s, gpt_s = lesson[seed]
        # Q1: a codebook of 32
        small, _ = train_vqvae(train_images, codebook_size=32, seed=seed, progress=False)
        quiz_runs["Q1"].append(int(small.tokenize(held_images).unique().numel()))
        # Q2: temperature 1.5
        hot = vq_s.detokenize(sample(gpt_s, check_classes, draw_uniforms(1200, seed=6), temperature=1.5).view(-1, 8, 8))
        quiz_runs["Q2"].append(utils.valid_single_object(hot, check_classes // 3).float().mean().item())
        # Q3: where the edit lands
        q_studies[seed] = q_studies.get(seed) or edit_study(vq_s, gpt_s, seed=seed)
        regen = [v.mean() for v in q_studies[seed]["iou"]["blue code, regenerated"]]
        for label, j in (("A", 0), ("B", 2), ("C", 4)):
            quiz_runs["Q3"][label].append(float(regen[j]))
        # Q4: column-major order
        column_tokens = vq_s.tokenize(train_images).transpose(1, 2).flatten(1)
        gpt_column, _ = train_image_gpt(column_tokens, train_classes, seed=seed, progress=False)
        column_study = edit_study(vq_s, gpt_column, seed=seed, order="column")
        quiz_runs["Q4"].append(float(column_study["iou"]["blue code, regenerated"][0].mean()))
        print(f"  seed {seed}, column-major edit curve: {[round(float(v.mean()), 3) for v in column_study['iou']['blue code, regenerated']]}; raster curve: {[round(float(v.mean()), 3) for v in q_studies[seed]['iou']['blue code, regenerated']]}")
        # Q5: 4 x 4 tokens
        coarse, _ = train_vqvae(train_images, down=3, seed=seed, progress=False)
        quiz_runs["Q5"].append(F.mse_loss(coarse.detokenize(coarse.tokenize(held_images)), held_images).item())
    lesson_mse = [F.mse_loss(lesson[seed][0].detokenize(lesson[seed][0].tokenize(held_images)), held_images).item() for seed in SEEDS]
    q3_mean = {k: float(np.mean(v)) for k, v in quiz_runs["Q3"].items()}
    print(f"Q1: codes used of 32, seeds {SEEDS}: {quiz_runs['Q1']}")
    print(f"Q2: valid single objects at temperature 1.5, seeds {SEEDS}: {[round(v, 3) for v in quiz_runs['Q2']]}")
    print(f"Q3: object IoU after regeneration, first / middle / last token, per seed: { {k: [round(x, 3) for x in v] for k, v in quiz_runs['Q3'].items()} }")
    print(f"Q4: first-token regeneration IoU with column-major tokens, seeds {SEEDS}: {[round(v, 3) for v in quiz_runs['Q4']]}")
    print(f"Q5: held-out pixel MSE with 4x4 tokens, seeds {SEEDS}: {[round(v, 4) for v in quiz_runs['Q5']]} (8x8 tokens: {[round(v, 4) for v in lesson_mse]})")
    print(f"(the key runs took {time.time() - start:.0f}s)")
    if t.cuda.is_available():
        print(f"(peak GPU memory allocated by this notebook: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB)")
    CHECK_KEY = True
    if CHECK_KEY:
        from quiz import Ranking as _Ranking
    
        for name, values in (("Q1", quiz_runs["Q1"]), ("Q2", quiz_runs["Q2"]), ("Q4", quiz_runs["Q4"]), ("Q5", quiz_runs["Q5"])):
            assert all(letter(v, EDGES[name]) == quiz.questions[name].key for v in values), name
        for seed_index in range(len(SEEDS)):
            assert _Ranking.from_values({k: v[seed_index] for k, v in quiz_runs["Q3"].items()}, eps=0.05).key_text == quiz.questions["Q3"].key_text, "Q3"
        print("The written key matches these runs.")
    
    fig, axes = plt.subplots(1, 5, figsize=(19, 3.4), constrained_layout=True)
    reference = {"Q1": 128, "Q2": valid_share, "Q4": float(curves["blue code, regenerated"][0]), "Q5": float(np.mean(lesson_mse))}
    for ax, name in zip(axes, ["Q1", "Q2", "Q3", "Q4", "Q5"]):
        if name == "Q3":
            for seed_index, marker in enumerate("osd"):
                ax.plot(range(3), [quiz_runs["Q3"][k][seed_index] for k in "ABC"], marker + "-", label=f"seed {SEEDS[seed_index]}", color=["#c1121f", "#6c757d", "#1c7ed6"][seed_index])
            ax.set(xticks=range(3), xticklabels=["A: first", "B: middle", "C: last"], title="Q3: object IoU after regeneration", ylim=(0, 1))
            ax.legend(fontsize=8)
            continue
        utils.interval_panel(ax, name, quiz_runs[name], EDGES[name], reference[name] if name != "Q1" else None)
    plt.show()

# %%

def transfusion_mask(n_text: int, n_image: int) -> Tensor:
    """[n, n] bool, n = n_text + n_image: causal over the text tokens, bidirectional over the image block."""
    n = n_text + n_image
    mask = t.ones(n, n, dtype=t.bool).tril()
    mask[n_text:, :] = True
    return mask


def transfusion_loss(text_losses: Tensor, image_losses: Tensor, lam: float = 1.0) -> Tensor:
    """Mean next-token loss on the text plus lam times the mean loss on the image."""
    return text_losses.mean() + lam * image_losses.mean()


if MAIN:
    tests.test_transfusion_mask(transfusion_mask)
    tests.test_transfusion_loss(transfusion_loss)

# %%

if MAIN:
    causal_view = t.ones(65, 65, dtype=t.bool).tril()
    mixed_view = transfusion_mask(1, 64)
    print(f"keys visible to an image token, on average: causal {causal_view[1:].sum(1).float().mean():.1f} of 65, Transfusion {mixed_view[1:].sum(1).float().mean():.1f} of 65")
    fig = utils.plot_mask(mixed_view[:17, :17].numpy().astype(float), "Transfusion mask: 1 text token + the first 16 image tokens")
    plt.show()

# %%
