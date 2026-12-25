# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
```python
[
    {"title": "An image vocabulary", "icon": "1-circle-fill", "subtitle": "(25%)"},
    {"title": "What the codes mean", "icon": "2-circle-fill", "subtitle": "(15%)"},
    {"title": "A causal image generator", "icon": "3-circle-fill", "subtitle": "(30%)"},
    {"title": "Edit one token, rewrite the future", "icon": "4-circle-fill", "subtitle": "(30%)"},
    {"title": "Held-out Quiz", "icon": "bullseye", "subtitle": ""},
    {"title": "Bonus", "icon": "star", "subtitle": ""}
]
```
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# [13.6] Autoregressive Image Tokens
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<img src="https://raw.githubusercontent.com/info-arena/ARENA_img/main/misc/headers/header-13-2.png" width="350">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# Introduction
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A small transformer has drawn a picture one token at a time: a red circle beside a grey square. Now change one token inside the circle.
If you decode the edited grid of tokens, one small patch of the picture changes and nothing else can, because the grid is the same everywhere else.
If instead you keep the transformer's tokens up to the edit and let it carry on from there, it redraws everything after the edit, and sometimes the whole circle comes out blue. Why are those two results so different?

You will build both halves of such a generator and run that experiment yourself. Here are two results from the lesson. A VQ-VAE trained the plain way uses only 5 of its 128 codes on held-out pictures, and with one extra step it uses 127.
And after we edit the first token of an object, 0.79 of the pixels that change lie inside the original object when we only decode the edit, against 0.69 after regeneration, which also changes 78 pixels per picture outside the edited patch, against 15 for the local decode.

We study a world we train on: the 32x32 pictures of [13.1], a coloured circle, square or triangle (the class) next to an unnamed grey object, on a dark background.
A VQ-VAE with 128 codes turns each picture into 8x8 tokens, and a four-layer class-conditional transformer generates them, 64 tokens in raster order. Together they train in about two minutes on a GPU, and nothing is downloaded.
Because we know where the coloured object is, every score in the lesson is a colour mask, not a judge.

**Prerequisites:** [0.5.1] VAEs and [1.1] Transformers from Scratch.

See also [13.1] Diffusion Models and Cross-Attention Attribution, which draws the same shape world and the colour mask we score with (you do not need it to do this lesson).
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Content & Learning Objectives

### 1️⃣ An image vocabulary

We build the vector quantizer from its three parts (nearest code, straight-through gradient, VQ objective), train a VQ-VAE on the shape world, and ask how many of its 128 codes it really uses.

> ##### Learning Objectives
>
> - Implement nearest-code lookup, the straight-through estimator and the VQ objective, and check each against a case with a known answer.
> - Train a VQ-VAE with and without dead-code restarts and measure code usage and reconstruction error.
> - Explain why a codebook can collapse onto a few codes while still reconstructing a simple world.

### 2️⃣ What the codes mean

We look at the image patches that each code stands for.

> ##### Learning Objectives
>
> - Implement a gallery that collects the patches behind a code.
> - Tell colour codes from edge codes, and compare a used code with one that is never used.

### 3️⃣ A causal image generator

We turn the image into a sequence of 64 tokens, train a four-layer class-conditional transformer on it, sample pictures and read its attention over the 2-D grid.

> ##### Learning Objectives
>
> - Implement causal attention, next-token logits, temperature sampling and greedy generation.
> - Train the generator and score its samples with colour masks.
> - Measure which token each attention head looks at, in grid terms, against an untrained control.

### 4️⃣ Edit one token, rewrite the future

We change one token in a generated image and compare decoding the edit with regenerating everything after it.

> ##### Learning Objectives
>
> - Implement regeneration from an edited prefix, and score an edit by how much of the object survives and how many pixels change outside the edited patch.
> - Compare edits at different positions in the object, a random code, and an edit after the object.
> - Explain why one early token can change many later ones.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Setup code

The lesson needs a GPU: it trains two VQ-VAEs and a transformer, and the quiz's key runs train a dozen more small models.
A full run took about 8 minutes on an NVIDIA RTX 5090 Laptop GPU, with a peak of 3.2 GiB of GPU memory, of which 370 seconds are the key runs. The exercise tests run on a CPU in seconds. Training on a CPU works but takes hours.
Nothing is downloaded: the pictures are drawn by the generator of 13.1, and both models are trained here.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 1️⃣ An image vocabulary
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
A language model reads a sequence of tokens from a fixed vocabulary. To use one for pictures, we need a vocabulary of picture pieces.
A **VQ-VAE** learns one: an encoder turns a 32x32 image into an 8x8 grid of vectors, each vector is replaced by the closest row of a **codebook** of 128 vectors, and a decoder redraws the picture from those 64 chosen rows.
The row numbers are the image's tokens.

We use the world of [13.1]: a coloured circle, square or triangle (red, green, blue or yellow) and an unnamed grey object, on a dark background. Its class is "colour x shape", 12 classes.
Because we know exactly where the coloured object is, we can score everything with colour masks and never need a judge.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

images_all, classes_all, masks_all = utils.make_dataset(60_000, seed=0, device=device)
N_TRAIN = 58_000
train_images, held_images = images_all[:N_TRAIN], images_all[N_TRAIN:]
train_classes, held_classes = classes_all[:N_TRAIN], classes_all[N_TRAIN:]
fig = utils.show_grid(held_images[:16], [utils.class_name(int(c)) for c in held_classes[:16]], columns=8, title="Scenes from the shape world: the class names the coloured object")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/image_token_scenes.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Intuition: the nearest row, and a gradient that skips the lookup

Picking the nearest codebook row is a hard choice, so no gradient flows through it: nudging the encoder's output slightly doesn't change which row wins.
The **straight-through estimator** pretends the choice wasn't there when going backwards: the forward pass uses the chosen row $z_q$, the backward pass sends the decoder's gradient straight to the encoder output $z_e$.
In code that is $z_e + \mathrm{sg}(z_q - z_e)$, where $\mathrm{sg}$ (stop-gradient) is `.detach()`.

The codebook itself gets no gradient from the decoder, so it needs its own loss, with two stop-gradients that route the gradients:
$$L_{VQ}=\|\mathrm{sg}(z_e)-z_q\|^2+\beta\|z_e-\mathrm{sg}(z_q)\|^2.$$
The first term pulls the chosen row towards the encoder's output; the second ("commitment") pulls the encoder towards its row, so it doesn't drift away. We average each squared norm over all entries and use $\beta=0.25$.
If autoencoders are new to you, [0.5.1] VAEs builds the encoder and decoder from scratch.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `nearest_codes`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

`nearest_codes(z, codebook)` takes vectors `z` of shape `[..., D]` and a codebook of shape `[K, D]` and returns, for every vector, the index of the codebook row with the smallest squared Euclidean distance. The result has shape `[...]` (any number of leading axes). Ties go to the smaller index.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def nearest_codes(z: Tensor, codebook: Tensor) -> Tensor:
    """Index of the closest codebook row (squared Euclidean distance) for every vector: [..., D], [K, D] -> [...]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    distances = (z.unsqueeze(-2) - codebook).pow(2).sum(-1)  # [..., K]
    return distances.argmin(-1)
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_nearest_codes(nearest_codes)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Give `z` a new axis just before the last one, so that subtracting the codebook broadcasts to `[..., K, D]`. Square, sum over the last axis, then `argmin` over the new axis. Using the dot product `z @ codebook.T` instead measures a different thing: it ignores how long each row is.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `straight_through_quantized`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Return a tensor whose value is `z_q` and whose gradient with respect to `z_e` is the identity, with no gradient flowing into `z_q` through this branch.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def straight_through_quantized(z_e: Tensor, z_q: Tensor) -> Tensor:
    """Forward: z_q. Backward: the gradient goes to z_e unchanged."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return z_e + (z_q - z_e).detach()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_straight_through_quantized(straight_through_quantized)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Detach the difference `z_q - z_e`, not the whole result. The value is then `z_e + (z_q - z_e) = z_q`, and the only thing left to differentiate is the leading `z_e`.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `vq_objective`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5-10 minutes on this exercise.
> ```

Return $\|\mathrm{sg}(z_e)-z_q\|^2+\beta\|z_e-\mathrm{sg}(z_q)\|^2$, each squared norm averaged over all entries. The test checks the value and which tensor each term sends its gradient to.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def vq_objective(z_e: Tensor, z_q: Tensor, beta: float = 0.25) -> Tensor:
    """The codebook loss plus beta times the commitment loss."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    codebook_loss = (z_e.detach() - z_q).pow(2).mean()
    commitment_loss = (z_e - z_q.detach()).pow(2).mean()
    return codebook_loss + beta * commitment_loss
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_vq_objective(vq_objective)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Both terms have the same numerical value, so the only difference is where `.detach()` goes: the codebook term detaches the encoder output, the commitment term detaches the code.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now the model. This cell is given: a small convolutional encoder that halves the image size `down` times (two halvings turn 32x32 into 8x8), the codebook, and a decoder that doubles it back. Read how `forward` uses your three functions.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `restart_dead_codes`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

A code the encoder never picks never gets a gradient either, because the codebook loss only touches the rows that were chosen. Such a **dead code** stays dead. A common cure is to restart it: copy a randomly chosen encoder output into every row whose count is zero.

`restart_dead_codes(codebook, z_e, counts)` takes the codebook `[K, D]`, a batch of encoder outputs `z_e` of shape `[N, D]` and `counts[K]`, how often each code was chosen since the last restart.
Return a new codebook in which every row with count 0 is replaced by a randomly chosen row of `z_e`. Rows with a nonzero count must not change, and the input must not be modified.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def restart_dead_codes(codebook: Tensor, z_e: Tensor, counts: Tensor) -> Tensor:
    """A copy of `codebook` where the rows with zero count are replaced by random rows of `z_e`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    new_codebook = codebook.clone()
    dead = counts == 0
    if dead.any():
        picks = t.randint(0, len(z_e), (int(dead.sum()),), device=z_e.device)
        new_codebook[dead] = z_e[picks].to(codebook.dtype)
    return new_codebook
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_restart_dead_codes(restart_dead_codes)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`dead = counts == 0` is a boolean mask over the rows. `t.randint(0, len(z_e), (number_of_dead,))` picks which encoder outputs to copy.
An exponential moving average of each code's assigned vectors (the update the original VQ-VAE paper suggests) is another way to keep codes alive; restarting is simpler and does the job here.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Here is the training loop, given. It trains on random batches with the reconstruction error plus your VQ objective, and every `restart_every` steps it calls your `restart_dead_codes` (unless that is 0, which turns restarts off).
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `code_usage` and `quantization_mse`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Two diagnostics for a tokenizer, which answer different questions.

- `code_usage(codes, vocabulary_size)` returns `(counts, perplexity)`:
  `counts[k]` is how often code `k` appears (unused codes stay in the vector with count 0), and the perplexity is `exp(H)` for the entropy $H=-\sum_k p_k\log p_k$ of the usage shares (skip zero shares).
  Uniform use of $K$ codes gives perplexity $K$; one code gives 1.
- `quantization_mse(z_e, codes, codebook)` is the mean squared difference, per entry, between the encoder's vectors `z_e` and the codebook rows their codes name.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def code_usage(codes: Tensor, vocabulary_size: int) -> tuple[Tensor, float]:
    """(counts [vocabulary_size], perplexity exp(H)) of the codes in any-shaped integer tensor `codes`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    counts = t.bincount(codes.flatten().long(), minlength=vocabulary_size)
    probabilities = counts.double() / counts.sum()
    used = probabilities[probabilities > 0]
    perplexity = float(t.exp(-(used * used.log()).sum()))
    return counts, perplexity
    # END SOLUTION


def quantization_mse(z_e: Tensor, codes: Tensor, codebook: Tensor) -> float:
    """Mean squared error per entry between the encoder vectors and the codebook rows that replace them."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return float((z_e - codebook[codes]).pow(2).mean())
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_code_usage(code_usage)
    tests.test_quantization_mse(quantization_mse)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`t.bincount(..., minlength=K)` keeps the unused codes. For the perplexity, only sum over shares above zero, because $0\log 0$ would give `nan`. For the MSE, index the codebook with the codes and average the squared difference over every entry.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
We train the tokenizer twice, with the same seed, data and steps. The only difference is whether dead codes are restarted. It takes about 15 seconds each on a GPU.

**Make a prediction first:** the codebook has 128 rows, and the world has 4 colours, 3 shapes, two objects and a background. After training *without* restarts, how many of the 128 codes will the held-out images actually use? And with restarts?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/image_token_usage.png" width="600">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Without restarts the tokenizer collapses onto 5 codes (perplexity 3.1, so about that many used evenly): the other 123 rows of the codebook were never the nearest row to any encoder output, so they never got a gradient, and they stay unused.
Restarting dead codes gives 127 used codes with perplexity 60.8.

The two diagnostics answer different questions. Code usage says how much of the vocabulary is in play. The pixel error says how well the pictures come back:
0.0051 without restarts, 0.0006 with, a eight-fold difference, because five codes can only draw this simple world blurrily. Neither number tells you the other. The blue line on the plot is the collapse: a steep drop after four codes.
The orange line is a vocabulary with a long tail of codes used a few times each.

</details>
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokens_held = vq.tokenize(held_images)
reconstruction_plain = vq_plain.detokenize(vq_plain.tokenize(held_images[:8]))
reconstruction_vq = vq.detokenize(tokens_held[:8])
fig = utils.show_grid(t.cat([held_images[:8], reconstruction_plain, reconstruction_vq]), columns=8, scale=1.4,
                      title="Top: held-out images. Middle: through the tokenizer without restarts. Bottom: with restarts")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/image_token_reconstructions.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 1️⃣

A VQ-VAE turns a picture into a grid of code numbers. The nearest-code lookup has no gradient, so the straight-through estimator passes the decoder's gradient on to the encoder, and the VQ objective trains the codebook and keeps the encoder close to it.
Training alone left 5 of 128 codes in use; restarting dead codes put 127 to work and cut the pixel error eight-fold. Usage and error are separate diagnostics.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 2️⃣ What the codes mean
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Token 37 means nothing by itself; a code means whatever image patch it stands for. Each token covers a 4x4 patch of pixels, so we can answer "what is code 37?" by collecting the patches of the held-out images where the tokenizer chose code 37.
If the vocabulary is any good, a code's patches should look alike.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `code_gallery`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

`code_gallery(token_grids, images, code, n)` takes token grids `[N, h, w]`, the images they came from `[N, 3, H, W]` (so each token covers a `p x p` patch of pixels, with `p = H // h`) and a code.
Return the pixel patches `[m, 3, p, p]` under the first `n` places where the grid holds `code` (in image order, then row by row), or fewer if the code appears less often.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def code_gallery(token_grids: Tensor, images: Tensor, code: int, n: int = 10) -> Tensor:
    """The pixel patches [m, 3, p, p] under the first `n` tokens equal to `code`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    p = images.shape[-1] // token_grids.shape[-1]
    places = (token_grids == code).nonzero()[:n]
    return t.stack([images[i, :, r * p : (r + 1) * p, c * p : (c + 1) * p] for i, r, c in places.tolist()]) if len(places) else images[:0, :, :p, :p]
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_code_gallery(code_gallery)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`(token_grids == code).nonzero()` lists `(image, row, column)` triples in exactly the order we want. Token `(r, c)` covers pixel rows `r*p` to `(r+1)*p` and columns `c*p` to `(c+1)*p`: the row index goes with the *vertical* axis.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** we show the five codes used most often, then a code from the middle of the usage ranking, then a code that was never used. What will the patches of the most-used code look like? And what will the decoder draw if we hand it the never-used code?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/image_token_gallery.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The first six rows are the codes whose patches are closest to the background, grey and the four object colours: each is a flat patch of one colour, so these are **colour codes**.
The seventh row is an **edge code**: its patches have a boundary in them (yellow above dark, or grey with a dark corner), so the code means "an object's edge is here".
The right-most tile of each row is what the decoder draws when every token is that code; for a colour code it agrees with the patches, and for the edge code it doesn't, because an edge only means something next to its neighbours.

The two control rows are codes that were never used on the held-out pictures. They have no patches, and the decoder's drawing for them is a murky near-black or grey that no picture of this world contains: a code nobody uses means nothing, whatever it happens to decode to.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 2️⃣

Codes are colour patches and edge patches. A code means what its patches look like, and a decoder's drawing for a code that was never used is not evidence of meaning. The same code can look different next to different neighbours, which matters in Part 4.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 3️⃣ A causal image generator
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now every image is 64 tokens, read row by row (raster order): the top row left to right, then the next row.
That is a sequence, and we can model it the way [1.1] models text, as $p(z_1,\dots,z_{64}\mid c)=\prod_t p(z_t\mid c, z_{<t})$, with the class $c$ as the first element.
We train a four-layer transformer to predict each token from the ones before it, and then draw pictures by sampling one token at a time and feeding it back.

## Intuition: masking before the softmax

Attention lets every position read every other. For a generator, position $t$ must not read tokens after $t$, or training would learn to copy the answer.
So the scores of future positions are set to $-\infty$ **before** the softmax, which gives them weight exactly 0 and renormalises the rest. Masking after the softmax is a trap: the weights were normalised with the future included, so they no longer sum to 1.
[1.1] builds this from scratch.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `causal_attention`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10-15 minutes on this exercise.
> ```

`causal_attention(q, k, v)` takes tensors of shape `[..., T, d]` and returns `(output, weights)`: the weights `[..., T, T]` of scaled dot-product attention (scores divided by $\sqrt{d}$) with each query $i$ allowed to see keys $j \le i$ only, and the output `weights @ v`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def causal_attention(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    """Causal scaled dot-product attention over the last two axes. Returns (output, weights)."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    future = t.triu(t.ones(scores.shape[-2:], dtype=t.bool, device=scores.device), diagonal=1)
    weights = scores.masked_fill(future, float("-inf")).softmax(-1)
    return weights @ v, weights
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_causal_attention(causal_attention)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`t.triu(ones, diagonal=1)` is true strictly above the diagonal, which is exactly the future. `masked_fill(mask, float("-inf"))` before `softmax(-1)`. Changing a later key or value must not change any earlier output; the test checks that.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The generator is given: token and class embeddings, learned position embeddings, four pre-norm blocks that call *your* `causal_attention`, and a head over the 128 codes. The input is the class followed by the tokens so far, so the output at position $i$ predicts token $i$.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `next_token_logits`, `pick_token` and `greedy_image_tokens`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Three small functions turn the trained model into a picture-maker.

- `next_token_logits(model, classes, prefix)`: `prefix` holds the tokens so far, `[B, L]` with `L` possibly 0. Return the logits for the *next* token, `[B, vocab]`. (The class sits in front of the tokens, so the last output position is the one that predicts token `L`.)
- `pick_token(logits, u, temperature)`: choose a token from the softmax of `logits / temperature` using one random number per row, `u` in $[0,1)$, by **inverse CDF**: the first token whose cumulative probability exceeds `u`.
  Using one given number per row, instead of a hidden random draw, lets us replay the same randomness later.
- `greedy_image_tokens(model, classes)`: generate all 64 tokens, each time taking the most likely token and feeding it back.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def next_token_logits(model: ImageGPT, classes: Tensor, prefix: Tensor) -> Tensor:
    """Logits [B, vocab] for the token that follows `prefix` [B, L]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return model(classes, prefix)[:, -1]
    # END SOLUTION


def pick_token(logits: Tensor, u: Tensor, temperature: float = 1.0) -> Tensor:
    """Inverse-CDF sample from softmax(logits / temperature), one uniform number `u` [B] per row."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    cumulative = (logits.float() / temperature).softmax(-1).cumsum(-1)
    return (cumulative < u[:, None]).sum(-1).clamp(max=logits.shape[-1] - 1)
    # END SOLUTION


@t.no_grad()
def greedy_image_tokens(model: ImageGPT, classes: Tensor, n_tokens: int = 64) -> Tensor:
    """The most likely image for each class, one token at a time: [B, n_tokens]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    tokens = t.zeros(len(classes), 0, dtype=t.long, device=classes.device)
    for _ in range(n_tokens):
        tokens = t.cat([tokens, next_token_logits(model, classes, tokens).argmax(-1, keepdim=True)], 1)
    return tokens
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_next_token_logits(next_token_logits)
    tests.test_pick_token(pick_token)
    tests.test_greedy_image_tokens(greedy_image_tokens)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`next_token_logits`: with the class in front, the last row of `model(classes, prefix)` is the prediction for the next token. `pick_token`:
`probabilities.cumsum(-1)`, then count how many cumulative values are still below `u` (`(cumulative < u[:, None]).sum(-1)`); that count is the chosen index.
Divide the logits by the temperature before the softmax: a higher temperature flattens the distribution. `greedy_image_tokens`: append `argmax` each step; no randomness.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
The sampling loop and the training loop are given. `sample` draws one random number per token (`uniforms`) and picks each token with `pick_token`; the generator trains on the tokenizer's tokens with the cross-entropy of each token given the ones before it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

tokens_train = vq.tokenize(train_images).flatten(1)  # raster order: row by row
tokens_held_flat = tokens_held.flatten(1)
start = time.time()
gpt, losses_gpt = train_image_gpt(tokens_train, train_classes)
print(f"generator trained in {time.time() - start:.0f}s; final training loss {np.mean(losses_gpt[-100:]):.3f} nats per token")
with t.no_grad():
    held_logits = gpt(held_classes, tokens_held_flat[:, :-1])
    held_loss = F.cross_entropy(held_logits.reshape(-1, 128), tokens_held_flat.reshape(-1)).item()
print(f"held-out loss {held_loss:.3f} nats per token (uniform guessing over 128 codes would be {math.log(128):.3f})")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Now we draw pictures.
We sample three images for each of four classes at temperature 1, and score every sample with the colour masks: it is a **valid single object** if it has at least 20 pixels of the class colour and fewer than 8 pixels of any other palette colour (the grey object doesn't count).
The greedy pictures are the model's single most likely image per class.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/image_token_samples.png" width="800">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

The samples at temperature 1 look like the world: a coloured object of the asked class beside a grey one, with wobbly edges.
Of 1200 samples, 0.840 are valid single objects by the colour-mask rule (at least 20 pixels of the class colour and fewer than 8 of any other palette colour); the rest have a missing, mixed or mistaken colour.
The greedy pictures follow the single most likely token at every step: they are not typical samples: two of the four lack the coloured object altogether.
Held-out loss is 0.679 nats per token, against 0.603 on the training tokens and 4.852 for guessing uniformly.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `offset_attention`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10-15 minutes on this exercise.
> ```

The tokens sit on an 8x8 grid but the model sees a flat list. If a head has learned the grid, it should look at the token to its left (1 back) or the token above (8 back).
`offset_attention(weights)` takes causal attention weights `[B, T, T]` (one head) and returns a vector `[T - 1]` whose entry `o - 1` is the mean attention weight, over all samples and all queries `i >= o`, that query `i` gives to key `i - o`.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def offset_attention(weights: Tensor) -> Tensor:
    """Mean attention to the token `o` positions back, for o = 1 ... T-1: [B, T, T] -> [T - 1]."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    length = weights.shape[-1]
    return t.stack([weights.diagonal(offset=-o, dim1=-2, dim2=-1).mean() for o in range(1, length)])
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_offset_attention(offset_attention)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`weights.diagonal(offset=-o, dim1=-2, dim2=-1)` is the line of entries `weights[:, i, i - o]` for every query `i >= o`. Average it over everything.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**Make a prediction first:** we feed 200 held-out images through the trained generator and through an untrained copy with the same shape, and plot the offset attention of all 16 heads (4 layers x 4 heads).
Will some heads of the trained model look at the token directly above (8 back), or only at the token to the left (1 back)? What will the untrained model look like?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

untrained = ImageGPT().to(device).eval()
profiles = {}
with t.no_grad():
    for name, model in [("trained", gpt), ("untrained", untrained)]:
        model(held_classes[:200], tokens_held_flat[:200, :-1], record=True)
        profiles[name] = np.stack([offset_attention(block.weights[:, h]).cpu().numpy() for block in model.blocks for h in range(block.weights.shape[1])])
fig = utils.plot_offset_attention(profiles["trained"], profiles["untrained"])
plt.show()
best_offset = profiles["trained"].argmax(1) + 1
peak = profiles["trained"].max(1)
print("trained heads with a clear favourite (peak mean weight above 0.15), as layer.head: tokens back, weight")
print("  " + ";  ".join(f"L{i // 4}.H{i % 4}: {best_offset[i]} back, {peak[i]:.2f}" for i in np.argsort(-peak) if peak[i] > 0.15))
print(f"for comparison, the untrained copy's largest weight at any offset is {profiles['untrained'].max():.3f}, and the trained model's weights at 8 back are at most {profiles['trained'][:, 7].max():.3f}")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/image_token_offset_attention.png" width="900">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Each row is one head, each column how many tokens back it looks, and the colour is the mean attention weight. The untrained copy is flat: its largest weight at any offset is 0.062. The trained model has found the 2-D grid, which it was never told about.
Eight tokens back is the token directly above, and the clearest heads do not sit there: layer 3 head 1 puts 0.59 of its weight 7 back, heads 3 and 2 of layer 3 put 0.41 and 0.32 there, and head 3 of layer 2 puts 0.27 there.
So heads in the top layers look at the **token above and to the right** (7 back), which a head can only do by learning that a row is 8 tokens long, two heads in layer 2 look at the left neighbour (1 back), and a couple look straight up (8 back) with 0.185 at most.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 3️⃣

Masking before the softmax makes a transformer a generator, and `pick_token` with a fixed random number per position makes a sample replayable.
Trained on 64 tokens, the model finds the 2-D grid for itself: its top layers look 7 and 8 tokens back, the row above, with up to 0.59 of the weight on one offset, while an untrained copy has no such structure. Valid single objects: 0.840 at temperature 1.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 4️⃣ Edit one token, rewrite the future
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Take a generated picture of a red square, and change one token that sits inside the square to a code that draws blue. There are two ways to look at the result.

- **Local decode.** Swap the token in the finished grid and decode it. One 4x4 patch changes (and a little around it, since the decoder is convolutional). Nothing else can change: the grid hasn't.
- **Regeneration.** Keep the tokens up to the edit, force the edited token, and let the generator write every token after it. The generator was never told the edit was an edit; to it the new token is simply part of the past, and each later token is predicted from it.

We use the same random numbers (`uniforms`) for the original sample and for every regeneration. An unedited regeneration therefore reproduces the original exactly, so every difference we see is caused by the edit.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `regenerate_with_patch`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15-20 minutes on this exercise.
> ```

`regenerate_with_patch(model, classes, tokens, position, code, uniforms, temperature)`: `tokens` `[B, 64]` is a sampled grid, `position` is the token to edit (an integer, or a tensor `[B]` with one position per row) and `code` the new token (an integer, or `[B]`). Return a new `[B, 64]` grid that

- keeps `tokens` before `position`;
- has `code` at `position`;
- after `position`, is **regenerated**: each token is picked with `pick_token` from `next_token_logits` of the new grid so far, using `uniforms[:, i]`, never the old tokens.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

@t.no_grad()
def regenerate_with_patch(model: ImageGPT, classes: Tensor, tokens: Tensor, position, code, uniforms: Tensor, temperature: float = 1.0) -> Tensor:
    """Force `code` at `position`, keep the tokens before it, regenerate every token after it."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    batch, n_tokens = tokens.shape
    position = t.as_tensor(position, device=tokens.device).expand(batch)
    code = t.as_tensor(code, device=tokens.device).expand(batch)
    out = tokens[:, :0]
    for i in range(n_tokens):
        new = pick_token(next_token_logits(model, classes, out), uniforms[:, i], temperature)
        new = t.where(position == i, code, t.where(position > i, tokens[:, i], new))
        out = t.cat([out, new[:, None]], 1)
    return out
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_regenerate_with_patch(regenerate_with_patch)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Build the new grid one position at a time. At each position `i`, compute the model's choice from what you have built so far.
Then use `t.where`: before the edit (`position > i`) take the old token, at the edit (`position == i`) take `code`, after it take the model's choice. Replacing the token without regenerating is the local edit, not this one.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `outside_patch_changes` and `object_mask_iou`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Two scorers, neither of which looks at token ids.

- `outside_patch_changes(reference, edited, patch_mask, threshold)`: images `[n, 3, H, W]` in $[-1, 1]$. A pixel *changed* if any colour channel moved by more than `threshold` (count each pixel once, not once per channel).
  Return, per image, the number of changed pixels that lie **outside** `patch_mask` (`[H, W]` or `[n, H, W]`, true in the patch we edited).
- `object_mask_iou(image, truth_mask, colour)`: find the pixels of `image` `[n, 3, H, W]` that have `colour` with `utils.colour_masks` (the colour mask of 13.1), and return, per image, intersection over union with `truth_mask` `[n, H, W]`. Two empty masks count as 1.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def outside_patch_changes(reference: Tensor, edited: Tensor, patch_mask: Tensor, threshold: float = 0.3) -> Tensor:
    """Per image, the number of pixels that changed by more than `threshold` in some channel and lie outside `patch_mask`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    changed = (edited - reference).abs().amax(-3) > threshold  # [n, H, W]
    return (changed & ~patch_mask.bool()).flatten(-2).sum(-1)
    # END SOLUTION


def object_mask_iou(image: Tensor, truth_mask: Tensor, colour: str) -> Tensor:
    """Per image, the IoU between the pixels of colour `colour` and `truth_mask`."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    predicted = utils.colour_masks(image, colour)
    truth = truth_mask.bool()
    union = (predicted | truth).flatten(-2).sum(-1)
    inter = (predicted & truth).flatten(-2).sum(-1)
    return t.where(union > 0, inter / union.clamp(min=1), t.ones_like(union, dtype=t.float))
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_outside_patch_changes(outside_patch_changes)
    tests.test_object_mask_iou(object_mask_iou)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

`(edited - reference).abs().amax(-3)` takes the largest channel change per pixel (channels are axis -3), so each pixel counts once. For the IoU, `inter = (predicted & truth).sum` and `union = (predicted | truth).sum` over the two pixel axes; watch the case where the union is empty.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Some plumbing now, given.
`edit_study` samples pictures, finds the coloured object with the colour mask, and for each of six edit positions (the first object token, 25%, 50%, 75% of the way through the object's tokens in generation order, the last object token, and a token after the object)
edits that token twice: to a **blue code** (the code whose edit puts the most blue into a picture, found by trying all 128) and, as a control, to a **random code**.
For each edit it records the IoU of the *original* object, found by its colour mask, with the object that is there after the edit (decoded locally and regenerated). We only edit objects that aren't blue.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
First a sanity check on the machinery: if we "edit" a token to the code it already has, regeneration must give back the original picture.

**Make a prediction first:** we edit the *first* token of the object, a red (or green or yellow) object, into a blue code. Regeneration will write all the later tokens afresh.
What share of the original object will still be there afterwards (IoU with the original object's colour mask)? And what is that IoU if we only decode the edit locally?
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

start = time.time()
study = edit_study(vq, gpt)
SHOWN = [0, 1, 3, 5]  # first, 25%, 75% and after the object
SHOWN_LABELS = [POSITION_LABELS[i] for i in SHOWN]
curves = {name: np.array([v.mean() for v in values])[SHOWN] for name, values in study["iou"].items()}
n_valid = len(study["tokens"])
noop = regenerate_with_patch(gpt, study["classes"], study["tokens"], study["positions"][:, 0], study["tokens"][t.arange(n_valid), study["positions"][:, 0]], draw_uniforms(900, seed=1000)[study["keep"]])
print(f"edit study on {n_valid} pictures ({time.time() - start:.0f}s); blue donor code {study['donor']}")
print(f"no-op edit reproduces the original tokens: {(noop == study['tokens']).float().mean().item():.4f} of tokens identical")
for name, values in curves.items():
    print(f"{name:26s}", "  ".join(f"{label}: {v:.3f}" for label, v in zip(SHOWN_LABELS, values)))
print("share of pictures with a blue object afterwards (20 or more blue pixels):")
for name, values in study["blue"].items():
    print(f"{name:26s}", "  ".join(f"{label}: {values[i].mean():.3f}" for label, i in zip(SHOWN_LABELS, SHOWN)))

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

We edited the first, the 25%, the 75% and an after-the-object token of 431 pictures. First the machinery: a no-op "edit" (writing back the token that was already there) reproduces the original grid exactly, so every difference below is caused by the edit.

Decoding the edit locally keeps 0.87 of the object whatever position we edit: one 4x4 patch changed, and a little around it.
Regenerating is another story: an edit at the first object token leaves an IoU of 0.34 with the original object, 25% of the way in 0.61, 75% of the way in 0.67, and a token after the object 0.95, the same as the local decode there.
The further back the edit, the more of the picture is written afterwards, so the more of it can change.
That curve is the machinery working, not a property of the blue code: the random code, plotted on the same axes, leaves 0.45 at the first token, nearly as little.
Most of the rewriting is the generator redrawing a picture from a different past with the same random numbers.

What the blue code adds is a colour. 0.33 of the pictures edited at the first token end with a blue object (20 or more blue pixels), against 0.03 for a random code and 0.005 for the local decode, which almost never makes a whole blue object.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## The signature picture: edit one token, rewrite the future

Six pictures, from original to edited token to local decode to regeneration, and on the right the whole curve: how much of the object survives an edit at each position, for the blue code and for the random-code control, with the local decode on the same axes.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

show = t.tensor([0, 1, 2, 3, 4, 5], device=device)
first_pos = study["positions"][show, 0]
rows_to_show = []
for i, s in enumerate(show.tolist()):
    local_image = vq.detokenize(study["local"][0][s : s + 1].view(-1, 8, 8))
    regen_image = vq.detokenize(study["regenerated"][0][s : s + 1].view(-1, 8, 8))
    scores = [study["iou"]["blue code, local decode"][0][s], study["iou"]["blue code, regenerated"][0][s]]
    rows_to_show.append((t.cat([study["images"][s : s + 1]] * 2 + [local_image, regen_image]), scores, divmod(int(first_pos[i]), 8)))
blue_curves = {name: np.array([v.mean() for v in values])[SHOWN] for name, values in study["blue"].items()}
fig = utils.plot_signature(rows_to_show, curves, blue_curves, SHOWN_LABELS)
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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/image_token_signature.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Help - how should I interpret this?</summary>

Left: the original, the edited token (white square), the local decode and the regenerated picture, with the IoU of the original object under each. The first token of each object was set to the blue code.
In every row the local decode has the same object with a small patch changed. After regeneration the object survives in one row (IoU 0.98), is half-rewritten in two (0.64 and 0.60) and is replaced by a blue object in three of the six (IoU 0.00).

Right: the curves.
The red line is regeneration with the blue code, the grey line the random-code control and the blue dotted line the local decode, which is nearly flat and nearly as good as an edit after the object, and at the last position, after the object, all three lines meet near 0.95.
On the right-hand axes the blue code turns the object blue in 0.33 of the first-token edits and 0.08 of the 25% edits, against a few percent for a random code.

The surprise is the gap between the first red point (0.34) and the dotted line (0.87): one token, 78 changed pixels outside its patch on average against 15 for the local decode, and only 0.69 of the changed pixels lie inside the original object after regeneration (against 0.79 for the local decode).
The grid is not the picture: the generator treats the edit as part of the past, and the future follows.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Try it yourself

Pick a picture (an index into the edit study), a token position and a code, and regenerate. Try the donor code at the object's last token, then at the first, then a position far from the object.
Then try another code, for instance the most used one from Part 2, and see whether the picture goes back to what it was.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

picture, position, new_code = 0, int(study["positions"][0, 4]), study["donor"]
tokens_now = study["tokens"][picture : picture + 1]
original = vq.detokenize(tokens_now.view(-1, 8, 8))
regenerated_now = regenerate_with_patch(gpt, study["classes"][picture : picture + 1], tokens_now, position, new_code, draw_uniforms(900, seed=1000)[study["keep"]][picture : picture + 1])
local_now = tokens_now.clone()
local_now[0, position] = new_code
fig = utils.show_grid(t.cat([original, vq.detokenize(local_now.view(-1, 8, 8)), vq.detokenize(regenerated_now.view(-1, 8, 8))]),
                      ["original", f"local: token {position} = {new_code}", "regenerated"], columns=3, scale=2.2)
plt.show()
print(f"tokens that differ from the original after regeneration: {int((regenerated_now != tokens_now).sum())} of 64")

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/image_token_try_it.png" width="500">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Summary of 4️⃣

Decoding an edit changes a patch.
Regenerating after an edit rewrites the future, and how much it rewrites depends on how much future is left: an edit at the first object token leaves 0.34 of the object, one at the last token leaves most of it, and an edit after the object leaves 0.95.
A random code rewrites nearly as much as the blue one, so most of the rewriting is the generator re-drawing with a different past; what the blue code adds is a colour:
0.33 of the pictures edited at the first token end with a blue object, against 0.03 for a random code.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# 🎯 Held-out Quiz
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
You've trained a tokenizer and a generator, read what the codes mean and where the attention goes, and edited a token mid-generation. We ran five more experiments, each changing one thing, and haven't shown you any of them. Before you see them, predict them.

This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests understanding: if you understand a system, you can say what it will do in a setting you haven't tried. A wrong answer here isn't a failure. It shows which part of your picture is off.

**How it works.**

1. Each question shows its change as a diff against a call you ran in this lesson.
2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a result from this lesson. Don't run any new experiments first.
3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good mental model would have said.

**Difficulty** says how far a question takes you from what you ran:

- **Easy** means something you built, used on a case it was designed for.
- **Medium** means one knob turned beyond the range you ran.
- **Hard** means a regime you never saw, or a number rather than a direction.

**Scoring.** An interval question gives full points for the right interval and nothing for any other; the ranking gives one point per pair you order correctly. The score is for you: it isn't saved or sent anywhere. Expect to get around half.

> ```yaml
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this quiz.
> ```

## Q1. A smaller codebook &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

**From the lesson.** The tokenizer with 128 codes and dead-code restarts used 127 of them on the held-out pictures.

**This question changes.** The size of the codebook: 32 codes, with restarts as before.

```diff
- vq, losses_vq = train_vqvae(train_images, restart_every=200)
+ vq, losses_vq = train_vqvae(train_images, codebook_size=32, restart_every=200)
```

**How many of the 32 codes does it use on the held-out pictures?**

| a | b | c | d | e |
|---|---|---|---|---|
| fewer than 6 | 6 to 12 | 12 to 20 | 20 to 28 | 28 or more |

## Q2. A hotter sampler &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** At temperature 1, 0.840 of 1200 samples are valid single objects (at least 20 pixels of the class colour, fewer than 8 of any other palette colour).

**This question changes.** The temperature of the sampler: 1.5, the same 1200 classes and random numbers.

```diff
- check_tokens = sample(gpt, check_classes, draw_uniforms(1200, seed=6))
+ check_tokens = sample(gpt, check_classes, draw_uniforms(1200, seed=6), temperature=1.5)
```

**What share of the samples is a valid single object?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.30 | 0.30 to 0.50 | 0.50 to 0.60 | 0.60 to 0.85 | 0.85 or more |

## Q3. Where the edit lands &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

**From the lesson.** The signature picture edited the first object token, the one 25% of the way through, the one 75% of the way and a token after the object, and plotted how much of the original object survives regeneration.

**This question changes.** The position of the edit: A is the first object token, B is the middle object token and C is the last object token (in raster order, regenerated with the blue code, as in the lesson).

```diff
- SHOWN = [0, 1, 3, 5]  # first, 25%, 75% and after the object
+ SHOWN = [0, 2, 4]     # first, middle and last object token
```

**Rank the IoU of the original object after regeneration for A, B and C.** Write the ranking from smallest to largest, for example `"A < B < C"`, and use `=` for two that differ by less than 0.05.

## Q4. Column by column &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** Editing the first object token of a raster-order generator, and regenerating, leaves an IoU of 0.34 with the original object.

**This question changes.** The order of the tokens. The tokens are listed column by column instead of row by row, and the generator is trained and used in that order, with the same tokenizer. We edit the first object token in this new order, with the blue code.

```diff
- tokens_train = vq.tokenize(train_images).flatten(1)
+ tokens_train = vq.tokenize(train_images).transpose(1, 2).flatten(1)   # and decode with the transpose undone
```

**What is the IoU of the original object after regeneration?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.08 | 0.08 to 0.50 | 0.50 to 0.70 | 0.70 to 0.85 | 0.85 or more |

## Q5. Fewer tokens &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 3 points

**From the lesson.** The 8x8-token tokenizer's held-out pixel mean squared error is 0.0006.

**This question changes.** The grid: one more halving in the encoder, so each picture is 4x4 tokens, with 128 codes and restarts.

```diff
- vq, losses_vq = train_vqvae(train_images, restart_every=200)
+ vq, losses_vq = train_vqvae(train_images, down=3, restart_every=200)
```

**What is the held-out pixel mean squared error through the tokenizer?**

| a | b | c | d | e |
|---|---|---|---|---|
| below 0.0008 | 0.0008 to 0.0015 | 0.0015 to 0.0040 | 0.0040 to 0.0080 | 0.0080 or more |

## Your answers

Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal. Then run it, and the cell after it gives the key and your score.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**The key is in the next cell.** Run the cell above once every answer is in, then run the next one: it holds the key and prints your score.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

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

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Reveal

<details>
<summary>Q1. A smaller codebook</summary>

**Answer.** e.

The number of codes used on the held-out pictures is 32, 32 and 32 on the three seeds (of 32). A good mental model says that restarting dead codes puts the whole codebook to work: the 128-code run used 127 of 128, and with fewer rows to fill, every one of them is kept busy.
If you chose c or d, you took the collapse to a few codes as a property of the codebook, but it was a property of training without restarts (5 of 128). If you chose a or b, you expected a smaller codebook to collapse as well, but a smaller one is easier to fill.
</details>

<details>
<summary>Q2. A hotter sampler</summary>

**Answer.** d.

The share of valid single objects at temperature 1.5 is 0.742, 0.714 and 0.709 on the three seeds, against 0.840 at temperature 1 for the lesson's own model.
A good mental model says that a higher temperature flattens each token's distribution, so more tokens are drawn from the unlikely codes, and a picture of 64 tokens needs many of them to be right at once.
Validity falls, but not to nothing: the likely tokens are still likely, and a mistake in a background token doesn't invalidate the object.
If you chose e, you expected a hotter sampler to make no real difference. If you chose a or b, you expected the hotter sampler to break most pictures; it breaks about one in ten more.
</details>

<details>
<summary>Q3. Where the edit lands</summary>

**Answer.** A &lt; B &lt; C.

The IoU of the original object after regeneration, by seed, is first 0.344, 0.475 and 0.219, middle 0.612, 0.631 and 0.356 and last 0.789, 0.855 and 0.668 (seeds 0, 1 and 2). In every seed first < middle < last, with each gap at least 0.15 and the tie margin 0.05.
A good mental model says that regeneration rewrites everything after the edit, so an edit at the first token has the whole picture to rewrite and an edit at the last has almost nothing: the damage grows with the number of tokens that follow. The lesson's curve is that line.
If you ranked C below B or A, you expected a late edit to matter more than an early one. If you wrote "A = B", you took the middle of the object to be as early as the start.
</details>

<details>
<summary>Q4. Column by column</summary>

**Answer.** b.

The IoU of the original object after regeneration, for a first-token edit in a column-by-column generator, is 0.277, 0.217 and 0.371 on the three seeds, against 0.34 for the row-by-row generator of the lesson.
A good mental model says that the order only changes which tokens count as "after" the first object token.
The first object token in column order is the top of the object's leftmost column, which still leaves almost the whole object and the rest of the picture to rewrite, so the result is about as damaged as the lesson's: low, and not zero.
The seeds differ by a few points, so expect the number to wobble from run to run.
If you chose c or d, you expected the order to protect the object. If you chose a, you expected a total rewrite; the object survives in about a quarter of the pixels.
</details>

<details>
<summary>Q5. Fewer tokens</summary>

**Answer.** c.

The held-out pixel mean squared error is 0.0023, 0.0029 and 0.0024 on the three seeds with 4x4 tokens, against 0.0006 with 8x8 tokens, about four times worse.
A good mental model says that each of the 16 tokens must describe a patch of 8x8 pixels, so an edge falls inside a token and the code can only say roughly where. The reconstruction loses what the codebook cannot describe: edges and the shapes of small objects.
With 128 codes the 4x4 grid still gets the colours right, so the error rises several-fold but stays small.
If you chose a or b, you expected the number of tokens not to matter, as the colours are what the codes carry. If you chose d or e, you expected a 4x4 grid to make the pictures unrecognisable.
</details>

## The key runs

The cell below reruns every quiz experiment on three seeds, checks the numbers against the key above and draws them. Each seed trains a second tokenizer and generator, a codebook of 32, a generator on column-major tokens and a 4x4-token tokenizer, so it takes about 6 minutes on a GPU.

<details>
<summary>Help - how should I read this figure?</summary>

Each interval panel is one question. The grey lines are the interval edges (letters a to e above them), the big red dot is the mean over the three seeds, the small faded dots are the individual seeds, and the grey diamond (Q2, Q4, Q5) is the lesson's own run.
The Q3 panel shows the IoU after regeneration for edits at the first, middle and last object token, one line per seed.

</details>

**What this quiz tested.**

- **Q1** tested how code usage behaves for a smaller codebook, with the restart you implemented.
- **Q2** tested how much validity the sampler loses when the temperature rises.
- **Q3** tested how much of the future an edit rewrites, as a function of how much future remains.
- **Q4** tested whether the order in which the image is serialised changes what a first-token edit does.
- **Q5** tested what the number of tokens costs in reconstruction.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

def letter(value, edges):
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES = {"Q1": [6, 12, 20, 28], "Q2": [0.3, 0.5, 0.6, 0.85], "Q4": [0.08, 0.5, 0.7, 0.85], "Q5": [0.0008, 0.0015, 0.004, 0.008]}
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
        for seed_index, marker in zip(range(len(SEEDS)), "osd"):
            ax.plot(range(3), [quiz_runs["Q3"][k][seed_index] for k in "ABC"], marker + "-", label=f"seed {SEEDS[seed_index]}", color=["#c1121f", "#6c757d", "#1c7ed6"][seed_index])
        ax.set(xticks=range(3), xticklabels=["A: first", "B: middle", "C: last"], title="Q3: object IoU after regeneration", ylim=(0, 1))
        ax.legend(fontsize=8)
        continue
    utils.interval_panel(ax, name, quiz_runs[name], EDGES[name], reference[name] if name != "Q1" else None)
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/image_token_quiz_runs.png" width="1000">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
# ☆ Bonus
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
## Transfusion: one model, text and images

The generator of Part 3 is causal everywhere, because its image is a sequence of discrete tokens.
[Transfusion](https://arxiv.org/abs/2408.11039) trains one transformer on text *and* images with a different rule for each: attention is **causal over text tokens** but **bidirectional within an image's patches** (a patch may look at patches that come after it in raster order,
since the image is generated all at once), and the loss is a **sum**: the next-token loss on the text plus $\lambda$ times the image loss.
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
### Exercise - implement `transfusion_mask` and `transfusion_loss`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

- `transfusion_mask(n_text, n_image)` returns a boolean `[n_text + n_image, n_text + n_image]` matrix, true where a query (row) may attend to a key (column). Text comes first, then one image. A text query sees the text up to and including itself. An image query sees all the text and the whole image.
- `transfusion_loss(text_losses, image_losses, lam)` is the mean text loss plus `lam` times the mean image loss.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: []

def transfusion_mask(n_text: int, n_image: int) -> Tensor:
    """[n, n] bool, n = n_text + n_image: causal over the text tokens, bidirectional over the image block."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    n = n_text + n_image
    mask = t.ones(n, n, dtype=t.bool).tril()
    mask[n_text:, :] = True
    return mask
    # END SOLUTION


def transfusion_loss(text_losses: Tensor, image_losses: Tensor, lam: float = 1.0) -> Tensor:
    """Mean next-token loss on the text plus lam times the mean loss on the image."""
    # EXERCISE
    # raise NotImplementedError()
    # END EXERCISE
    # SOLUTION
    return text_losses.mean() + lam * image_losses.mean()
    # END SOLUTION


# HIDE
if MAIN:
    tests.test_transfusion_mask(transfusion_mask)
    tests.test_transfusion_loss(transfusion_loss)
# END HIDE

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
<details><summary>Hint</summary>

Start from the lower-triangular matrix (causal), then overwrite the rows of the image queries with all-true. The mean (not the sum) of each loss keeps a long caption from drowning a short image, and `lam` sets the balance.

</details>
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
**On this lesson's model.** Our generator treats the class as a one-token text prompt and the 64 tokens as the image. We compare how much of the sequence each image token may read under the causal rule (all of Part 3) and under the Transfusion rule.
'''

# ! CELL TYPE: code
# ! FILTERS: []
# ! TAGS: [main]

causal_view = t.ones(65, 65, dtype=t.bool).tril()
mixed_view = transfusion_mask(1, 64)
print(f"keys visible to an image token, on average: causal {causal_view[1:].sum(1).float().mean():.1f} of 65, Transfusion {mixed_view[1:].sum(1).float().mean():.1f} of 65")
fig = utils.plot_mask(mixed_view[:17, :17].numpy().astype(float), "Transfusion mask: 1 text token + the first 16 image tokens")
plt.show()

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: [html]

r'''
<img src="media/image_token_transfusion_mask.png" width="360">
'''

# ! CELL TYPE: markdown
# ! FILTERS: []
# ! TAGS: []

r'''
Open question: with a bidirectional image block the model can no longer be sampled token by token with this mask, because a patch depends on later patches. Transfusion pairs it with a diffusion loss for that reason: the image is denoised all at once.
Which parts of our edit study would stop making sense, and which would survive?

## Reading and next steps

- [Chameleon: Mixed-Modal Early-Fusion Foundation Models](https://arxiv.org/abs/2405.09818) (Chameleon Team, 2024): one autoregressive transformer over interleaved text and image tokens, from a VQ image tokenizer like ours.
- [Janus-Pro](https://arxiv.org/abs/2501.17811) (Chen et al., 2025): decouples the visual encoder for understanding from the tokenizer for generation.
- [Autoregressive Model Beats Diffusion: Llama for Scalable Image Generation](https://arxiv.org/abs/2406.06525) (LlamaGen): pretrained class-conditional image-token transformers on ImageNet. Run one and repeat the edit study of Part 4 on a 16x16 grid of tokens.
- [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937) (VQ-VAE) and [Taming Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2012.09841): the tokenizer and the transformer prior this lesson follows.

## What this lesson doesn't show

- **A tiny world.** 32x32 pictures of two objects. Nothing says the same codes, attention heads or edit behaviour appear in a model of photographs.
- **One tokenizer recipe.** A small convolutional VQ-VAE with 128 codes and restarts for dead codes. Other recipes (EMA updates, larger codebooks, perceptual losses) make different vocabularies.
- **Class conditioning only.** There is no text prompt: the class is one embedding in front of the tokens.
- **Edits are not understood, only measured.** We show that one token changes many later ones and how much of the object survives. We do not say which attention heads carry the change.
- **The blue code is a search result.** We pick the code that makes the most blue in context; a code means different things in different surroundings, so "a blue token" is not a fixed object.
'''
