"""W50: does a visual concept survive a new objective?

The same small encoder, with the same 16 numbers of output, is trained under seven objectives (plus one untrained
control). Every encoder then gets the same test: a linear probe for shape (preserved?) and for hue (discarded?), the
effective rank of its representation, and its nearest neighbours. Raw losses are never compared across objectives.

Run with `python -m research_track.blocks.B10.w50_objectives` (under a minute on a GPU, 10 or more on a CPU).
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from research_track.blocks.B10.common import COLORS, arguments, paired_interval, save, use_mine

EXERCISES = ("contrastive_loss", "latent_prediction_loss", "effective_rank", "neighbour_scores")

SHAPES = ("circle", "square", "triangle", "plus", "ring", "bar")
OBJECTIVES = (
    "reconstruct", "contrast_jitter", "contrast_nojitter", "contrast_onehue", "jepa", "jepa_copy", "jepa_no_ema",
    "untrained",
)
NAMES = {
    "reconstruct": "pixel reconstruction",
    "contrast_jitter": "contrastive, hue jitter",
    "contrast_nojitter": "contrastive, no jitter",
    "contrast_onehue": "contrastive, one-hue batches",
    "jepa": "latent prediction, EMA target",
    "jepa_copy": "latent prediction, frozen copy",
    "jepa_no_ema": "latent prediction, target learns",
    "untrained": "untrained",
}
PAINT = {
    "reconstruct": COLORS["main"],
    "contrast_jitter": COLORS["changed"],
    "contrast_nojitter": COLORS["extra"],
    "contrast_onehue": "#e07a9b",
    "jepa": COLORS["warm"],
    "jepa_copy": "#8d6e63",
    "jepa_no_ema": "#7b2cbf",
    "untrained": COLORS["control"],
}
SIZE = 32
WIDTH = 16  # the representation every objective gets
BATCH = 128
STEPS = 800
SEEDS = 8
POOL = 4000  # training pictures per network
VIEWS = 4  # stored shifted views of each
LEARNING_RATE = 3e-3
N_FIT, N_SELECT, N_TEST = 2000, 500, 2000
RIDGES = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


# ---- The pictures ----------------------------------------------------------------------------------------------------


def draw_factors(shape: tuple[int, ...], generator: torch.Generator, bright: bool = False) -> dict[str, torch.Tensor]:
    """Independent factors. Training backgrounds are dark grey; `bright=True` gives backgrounds never trained on."""
    device = generator.device
    u = lambda low, high: low + (high - low) * torch.rand(shape, generator=generator, device=device)
    return {
        "shape": torch.randint(len(SHAPES), shape, generator=generator, device=device),
        "hue": u(0, 2 * math.pi),
        "x": u(11, 21),
        "y": u(11, 21),
        "r": u(6, 9),
        "background": u(0.6, 0.9) if bright else u(0.05, 0.4),
    }


def render(f: dict[str, torch.Tensor], size: int = SIZE) -> torch.Tensor:
    """(..., 3, size, size) pictures of one coloured shape on grey. Every hue has the same mean brightness (0.5)."""
    grid = torch.arange(size, device=f["x"].device) + 0.5
    r = f["r"][..., None, None]
    x = (grid[None, :] - f["x"][..., None, None]) / r
    y = (grid[:, None] - f["y"][..., None, None]) / r
    x, y = torch.broadcast_tensors(x, y)
    ax, ay = x.abs(), y.abs()
    radius = (x**2 + y**2).sqrt()
    box = torch.maximum(ax, ay) - 0.82
    inside = torch.stack(  # signed distance in units of r, negative inside
        [
            radius - 0.95,
            box,
            torch.maximum(0.866 * ax - 0.5 * y - 0.55, y - 0.75),
            torch.minimum(torch.maximum(ax - 1.0, ay - 0.33), torch.maximum(ax - 0.33, ay - 1.0)),
            (radius - 0.75).abs() - 0.25,
            torch.maximum(ax - 1.1, ay - 0.45),
        ]
    )
    distance = inside.gather(0, f["shape"][None, ..., None, None].expand(1, *x.shape))[0]
    alpha = (0.5 - distance * r).clamp(0, 1)[..., None, :, :]
    angles = torch.tensor([0.0, 2 * math.pi / 3, 4 * math.pi / 3], device=grid.device)
    colour = 0.5 + 0.4 * torch.cos(f["hue"][..., None] - angles)
    background = f["background"][..., None, None, None]
    return alpha * colour[..., None, None] + (1 - alpha) * background


def make_pool(
    nets: int, pictures: int, generator: torch.Generator, one_hue: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Render the training pictures once: (nets, pictures, 3, S, S) clean, (nets, pictures, VIEWS, ...) views, and hues.

    Each view shows the same object shifted and rescaled, in the same hue. Stored as bytes. Network k gets the same
    pool under every objective, so differences between objectives are paired.

    `one_hue=True` gives the same pictures with every shape in one and the same ink. Turning the stored hues to a common
    one instead wouldn't do: rounding to bytes leaves each picture up to 0.3 degrees off, the same in all its views.
    """
    f = draw_factors((nets, pictures), generator)
    if one_hue:
        f["hue"] = torch.zeros_like(f["hue"])
    u = lambda low, high: low + (high - low) * torch.rand((nets, pictures), generator=generator, device=generator.device)
    bytes_ = lambda x: (x * 255).round().to(torch.uint8)
    views = [dict(f, x=f["x"] + u(-4, 4), y=f["y"] + u(-4, 4), r=f["r"] * u(0.8, 1.25)) for _ in range(VIEWS)]
    return bytes_(render(f)), torch.stack([bytes_(render(v)) for v in views], 2), f["hue"]


def rotate_hue(images: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Turn every colour about the grey axis by `angle` (radians, one per picture). Greys do not move."""
    grey = images.mean(-3, keepdim=True)
    chroma = images - grey
    across = (chroma.roll(1, -3) - chroma.roll(-1, -3)) / math.sqrt(3)
    angle = angle[..., None, None, None]
    return grey + angle.cos() * chroma + angle.sin() * across


def augment(
    views: torch.Tensor,
    pick: torch.Tensor,
    generator: torch.Generator,
    hue_jitter: bool = False,
    turn: torch.Tensor | None = None,
) -> torch.Tensor:
    """One stored view per chosen picture, its hue turned by `turn` (nets, batch), or by any angle with `hue_jitter`.

    views (nets, pictures, VIEWS, 3, S, S), pick (nets, batch) -> (nets, batch, 3, S, S) in [0, 1].
    """
    nets = torch.arange(len(pick), device=pick.device)[:, None]
    which = torch.randint(views.shape[2], pick.shape, generator=generator, device=generator.device)
    images = views[nets, pick, which].float() / 255
    if hue_jitter:
        turn = 2 * math.pi * torch.rand(pick.shape, generator=generator, device=generator.device)
    if turn is not None:
        images = rotate_hue(images, turn)
    return images


def mask_square(images: torch.Tensor, generator: torch.Generator, side: int = 12) -> torch.Tensor:
    """Hide one random square of each picture behind mid-grey."""
    lead = images.shape[:-3]
    corner = torch.randint(SIZE - side, (*lead, 2), generator=generator, device=generator.device)
    grid = torch.arange(SIZE, device=images.device)
    rows = (grid >= corner[..., :1]) & (grid < corner[..., :1] + side)
    cols = (grid >= corner[..., 1:]) & (grid < corner[..., 1:] + side)
    hidden = rows[..., None, :, None] & cols[..., None, None, :]
    return torch.where(hidden, 0.5, images)


# ---- Many small networks side by side --------------------------------------------------------------------------------


class Linear(torch.nn.Module):
    """One linear layer per network: (networks, batch, in) -> (networks, batch, out)."""

    def __init__(self, nets: int, inputs: int, outputs: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(nets, inputs, outputs) / inputs**0.5)
        self.bias = torch.nn.Parameter(torch.zeros(nets, 1, outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight + self.bias


class Encoder(torch.nn.Module):
    """`nets` independent conv encoders, run as one grouped convolution. No normalisation after the last layer."""

    def __init__(self, nets: int):
        super().__init__()
        layers = []
        for before, after in ((3, 16), (16, 32), (32, 32)):
            layers += [
                torch.nn.Conv2d(nets * before, nets * after, 3, stride=2, padding=1, groups=nets),
                torch.nn.GroupNorm(nets, nets * after),
                torch.nn.GELU(),
            ]
        self.conv = torch.nn.Sequential(*layers)
        self.head = Linear(nets, 32 * 16, WIDTH)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """(networks, batch, 3, SIZE, SIZE) -> (networks, batch, WIDTH)."""
        nets, batch = images.shape[:2]
        stacked = images.transpose(0, 1).flatten(1, 2) - 0.5
        features = self.conv(stacked).reshape(batch, nets, -1).transpose(0, 1)
        return self.head(features)


class Decoder(torch.nn.Module):
    """Pixel-reconstruction head."""

    def __init__(self, nets: int):
        super().__init__()
        self.nets = nets
        self.stem = Linear(nets, WIDTH, 32 * 16)
        layers = []
        for before, after in ((32, 32), (32, 16), (16, 3)):
            layers += [
                torch.nn.Upsample(scale_factor=2),
                torch.nn.Conv2d(nets * before, nets * after, 3, padding=1, groups=nets),
                torch.nn.GELU(),
            ]
        self.conv = torch.nn.Sequential(*layers[:-1])

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        batch = z.shape[1]
        grid = F.gelu(self.stem(z)).transpose(0, 1).reshape(batch, self.nets * 32, 4, 4)
        return self.conv(grid).reshape(batch, self.nets, 3, SIZE, SIZE).transpose(0, 1) + 0.5


def mlp(nets: int, outputs: int) -> torch.nn.Module:
    """The objective's own head: projector (contrastive) or predictor (latent prediction)."""
    return torch.nn.Sequential(Linear(nets, WIDTH, 128), torch.nn.GELU(), Linear(nets, 128, outputs))


# ---- Objectives ------------------------------------------------------------------------------------------------------


def contrastive_loss(a: torch.Tensor, b: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """Symmetric InfoNCE. a[..., i, :] and b[..., i, :] are two views of picture i; leading axes are kept."""
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    logits = a @ b.transpose(-1, -2) / temperature
    forward = logits.log_softmax(-1).diagonal(dim1=-1, dim2=-2)
    backward = logits.log_softmax(-2).diagonal(dim1=-1, dim2=-2)
    return -(forward + backward).mean(-1) / 2


def latent_prediction_loss(
    encoder, predictor, target, context: torch.Tensor, whole: torch.Tensor, target_learns: bool
) -> torch.Tensor:
    """Latent prediction: from part of a picture, guess the code that a target network gives to the whole one.

    context, whole: (networks, batch, 3, size, size), the same pictures twice. In `context` each one is shifted and has
        a hole in it.
    encoder, target: map such a stack to codes, (networks, batch, width). predictor: maps codes to codes.
    The encoder and the predictor only see the context, the target only sees the whole pictures. Rescale each of the
    target's codes so that its own `width` numbers have mean 0 and variance 1, like torch.nn.functional.layer_norm.
    Leave the guess as it is. Return (networks,): the squared error, averaged over the batch and the width.

    The gradient always flows through the guess, into the predictor and the encoder. It flows through the target's codes
    only if `target_learns`. `target` may be the encoder itself, and then the guess must still train it, so don't
    change any network's requires_grad. The study's three latent-prediction encoders differ only in `target` and
    `target_learns`: whatever sets them apart later starts here.
    """
    guess = predictor(encoder(context))
    goal = target(whole)
    if not target_learns:
        goal = goal.detach()
    return (guess - F.layer_norm(goal, goal.shape[-1:])).square().mean((1, 2))


def train(
    objective: str, pool: tuple[torch.Tensor, torch.Tensor, torch.Tensor], steps: int, seed: int = 0
) -> tuple[Encoder, np.ndarray]:
    """Train one encoder per network in the pool. Returns them and the (steps, nets) loss record."""
    clean, stored, _ = pool
    nets, pictures = clean.shape[:2]
    device = clean.device.type
    torch.manual_seed(seed)
    encoder = Encoder(nets).to(device)
    if objective == "untrained":
        return encoder.eval(), np.full((1, nets), np.nan)
    order = torch.Generator(device).manual_seed(1000 + seed)
    noise = torch.Generator(device).manual_seed(2000 + seed)

    head, target = None, None
    if objective == "reconstruct":
        head = Decoder(nets)
    elif objective.startswith("contrast"):
        head = mlp(nets, 32)
    else:
        head = mlp(nets, WIDTH)
    head.to(device)
    if objective == "jepa":
        target = Encoder(nets).to(device)
        target.load_state_dict(encoder.state_dict())
        target.requires_grad_(False)

    parameters = [*encoder.parameters(), *head.parameters()]
    optimiser = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=0.05, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, LEARNING_RATE, total_steps=steps, pct_start=0.1)
    row = torch.arange(nets, device=device)[:, None]
    record = []
    for step in range(steps):
        pick = torch.randint(pictures, (nets, BATCH), generator=order, device=device)
        if objective == "reconstruct":
            images = clean[row, pick].float() / 255
            loss = (head(encoder(images)) - images).square().mean((1, 2, 3, 4))
        elif objective.startswith("contrast"):
            jitter, turn = objective == "contrast_jitter", None
            if objective == "contrast_onehue":  # its pool has one ink, so all copies of all pictures agree on the hue
                turn = 2 * math.pi * torch.rand((nets, 1), generator=noise, device=device).expand(nets, BATCH)
            pair = torch.cat([augment(stored, pick, noise, jitter, turn) for _ in range(2)], 1)
            a, b = head(encoder(pair)).chunk(2, 1)
            loss = contrastive_loss(a, b)
        else:  # predict the latent of the whole picture from a shifted picture with a hole in it
            context = mask_square(augment(stored, pick, noise), noise)
            whole = clean[row, pick].float() / 255
            teacher = encoder if target is None else target  # only "jepa" has a slow average
            loss = latent_prediction_loss(encoder, head, teacher, context, whole, objective == "jepa_no_ema")
        optimiser.zero_grad(set_to_none=True)
        loss.sum().backward()
        optimiser.step()
        schedule.step()
        record.append(loss.detach())
        if target is not None:
            momentum = 1 - 0.02 * (1 + math.cos(math.pi * step / steps)) / 2
            with torch.no_grad():
                torch._foreach_lerp_(list(target.parameters()), list(encoder.parameters()), 1 - momentum)
    return encoder.eval(), torch.stack(record).cpu().numpy()


# ---- The common test -------------------------------------------------------------------------------------------------


def ridge_probe(
    fit: torch.Tensor, fit_targets: torch.Tensor, select: torch.Tensor, select_targets: torch.Tensor
):
    """Linear readout on standardised features; the ridge strength is chosen on the select split.

    Works on (..., n, d) with leading network axes. Returns a function from features to predictions.
    """
    mean = fit.mean(-2, keepdim=True)
    scale = fit.std(-2, keepdim=True).clamp_min(1e-12)
    standard = lambda x: (x - mean) / scale
    x = standard(fit).double()
    centre = fit_targets.mean(-2, keepdim=True)
    y = (fit_targets - centre).double()
    gram = x.transpose(-1, -2) @ x
    cross = x.transpose(-1, -2) @ y
    eye = torch.eye(x.shape[-1], dtype=x.dtype, device=x.device)
    weights = torch.stack([torch.linalg.solve(gram + ridge * x.shape[-2] * eye, cross) for ridge in RIDGES])
    weights = weights.to(fit.dtype)
    errors = torch.stack([(standard(select) @ w + centre - select_targets).square().mean((-1, -2)) for w in weights])
    best = errors.argmin(0)[None, ..., None, None]
    chosen = weights.gather(0, best.expand(1, *weights.shape[1:]))[0]
    return lambda features: standard(features) @ chosen + centre


def circular_error(predicted: torch.Tensor, hue: torch.Tensor) -> torch.Tensor:
    """Angle in degrees (0 to 180) between predicted (cos, sin) pairs and the true hue; chance is 90."""
    angle = torch.atan2(predicted[..., 1], predicted[..., 0])
    return torch.rad2deg(torch.remainder(angle - hue + math.pi, 2 * math.pi) - math.pi).abs()


def effective_rank(features: torch.Tensor) -> torch.Tensor:
    """Participation ratio of the principal-axis variances of a cloud of representations.

    features: (..., n, d), n pictures in d dimensions; leading axes are separate clouds, each with its own centre.
    With v_1..v_d the variances along the principal axes of a cloud, the result is (sum v)^2 / sum v^2: 1 when all
    spread lies on one line, d when it is equal in all directions. Moving, rotating or uniformly rescaling the cloud
    must not change it. Return 0 for a cloud of identical points (in double precision, subtract the first row and then
    the mean, or rounding will look like spread). Rescale each cloud to avoid overflow or underflow when squaring.

    Returns shape (...).
    """
    features = features.double()
    features = features - features[..., :1, :]
    scale = features.abs().amax(dim=(-2, -1), keepdim=True)
    features = features / torch.where(scale > 0, scale, 1.0)
    values = torch.linalg.svdvals(features - features.mean(-2, keepdim=True)) ** 2
    total = values.square().sum(-1)
    return values.sum(-1) ** 2 / torch.where(total > 0, total, 1.0)


def neighbour_scores(
    features: torch.Tensor, shape: torch.Tensor, hue: torch.Tensor, queries: int, k: int = 7
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nearest neighbours of the first `queries` pictures, and what they share with the query.

    features: (n, d). shape: (n,) integer classes. hue: (n,) radians.
    Remove the mean of all n rows, then rank by cosine similarity. A picture is never its own neighbour.

    Returns (index, same, gap): index (queries, k) integer, nearest first; same: scalar tensor, the fraction of all
    queries*k neighbours with their query's shape; gap: scalar tensor, the angle between neighbour hue and query hue the
    short way round, in degrees (0 to 180), averaged over all queries*k neighbours, whatever their shape.
    """
    unit = F.normalize(features - features.mean(0), dim=-1)
    similarity = unit[:queries] @ unit.T
    similarity[torch.arange(queries), torch.arange(queries)] = -torch.inf
    index = similarity.topk(k).indices
    same = (shape[index] == shape[:queries, None]).float().mean()
    gap = torch.remainder(hue[index] - hue[:queries, None] + math.pi, 2 * math.pi) - math.pi
    return index, same, torch.rad2deg(gap).abs().mean()


def linear_cka(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Linear centred kernel alignment of two (n, d) representations of the same pictures."""
    a, b = a - a.mean(0), b - b.mean(0)
    return (a.T @ b).square().sum() / ((a.T @ a).norm() * (b.T @ b).norm())


@torch.no_grad()
def encode(encoder: Encoder, factors: dict[str, torch.Tensor], chunk: int = 1000) -> torch.Tensor:
    """(networks, n, WIDTH) for (networks, n) factors."""
    n = factors["x"].shape[1]
    return torch.cat(
        [encoder(render({k: v[:, i : i + chunk] for k, v in factors.items()})) for i in range(0, n, chunk)], 1
    )


def splits(nets: int, device: str, seed: int = 0) -> dict[str, dict[str, torch.Tensor]]:
    """Held-out pictures, one set per network: probe fit, ridge selection, test, and the unseen bright backgrounds."""
    out = {}
    for i, (name, n, bright) in enumerate(
        [("fit", N_FIT, False), ("select", N_SELECT, False), ("test", N_TEST, False), ("bright", N_TEST, True)]
    ):
        out[name] = draw_factors((nets, n), torch.Generator(device).manual_seed(9000 + 10 * seed + i), bright)
    return out


def independence(f: dict[str, torch.Tensor]) -> float:
    """Largest absolute correlation of hue (cos, sin) or shape (one-hot) with any other factor."""
    flat = {k: v.flatten().double() for k, v in f.items()}
    hue = torch.stack([flat["hue"].cos(), flat["hue"].sin()])
    shape = F.one_hot(f["shape"].flatten(), len(SHAPES)).T.double()
    rest = torch.stack([flat[k] for k in ("x", "y", "r", "background")])
    table = torch.corrcoef(torch.cat([hue, shape, rest]))
    h, s = slice(0, 2), slice(2, 2 + len(SHAPES))
    worst = [table[h, s], table[h, -4:], table[s, -4:]]
    return max(float(block.abs().max()) for block in worst)


def probe_scores(features: dict[str, torch.Tensor], factors: dict) -> tuple[dict, dict]:
    """Fit both probes on the fit split, then score test and the frozen-head changed input.

    Returns (networks, pictures) arrays of correctness and error, and the test predictions (classes, hue vectors).
    """
    targets = {
        "shape": lambda f: F.one_hot(f["shape"], len(SHAPES)).float(),
        "hue": lambda f: torch.stack([f["hue"].cos(), f["hue"].sin()], -1),
    }
    scores, predictions = {}, {}
    for name, target in targets.items():
        probe = ridge_probe(features["fit"], target(factors["fit"]), features["select"], target(factors["select"]))
        for split in ("test", "bright"):
            predicted = probe(features[split])
            if name == "shape":
                value = 100 * (predicted.argmax(-1) == factors[split]["shape"]).float()
                if split == "test":
                    predictions[name] = predicted.argmax(-1)
            else:
                value = circular_error(predicted, factors[split]["hue"])
                if split == "test":
                    predictions[name] = predicted
            scores[f"{name}_{split}"] = value.cpu().numpy()
    return scores, predictions


def interval(values: np.ndarray) -> str:
    mean, low, high = paired_interval(np.atleast_1d(values))
    return f"{mean:5.1f} [{low:5.1f}, {high:5.1f}]"


# ---- Real frozen encoders --------------------------------------------------------------------------------------------

REAL = {
    "CLIP ViT-B/32": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"),
    "SigLIP B/16": ("google/siglip-base-patch16-224", "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"),
    "DINOv2 small": ("facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056"),
}
REAL_SPLITS = {"fit": 300, "select": 100, "test": 200, "bright": 200}


def load_real(name: str, device: str):
    """(model returning a pooled vector, mean, std) at a pinned revision; downloads it the first time."""
    from transformers import AutoModel, CLIPVisionModel, SiglipVisionModel
    from transformers.utils import logging

    logging.set_verbosity_error()  # loading a vision tower from a two-tower checkpoint is noisy
    logging.disable_progress_bar()

    repo, revision = REAL[name]
    if name.startswith("CLIP"):
        model = CLIPVisionModel.from_pretrained(repo, revision=revision)
        mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
    elif name.startswith("SigLIP"):
        model = SiglipVisionModel.from_pretrained(repo, revision=revision)
        mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    else:
        model = AutoModel.from_pretrained(repo, revision=revision)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    shape = lambda v: torch.tensor(v, device=device)[:, None, None]
    return model.to(device).eval(), shape(mean), shape(std)


@torch.no_grad()
def real_features(model, mean, std, factors: dict[str, torch.Tensor], chunk: int = 50) -> torch.Tensor:
    """Pooled features of the same pictures, upscaled to 224."""
    out = []
    n = factors["x"].shape[0]
    device = factors["x"].device.type
    for i in range(0, n, chunk):
        images = render({k: v[i : i + chunk] for k, v in factors.items()})
        images = F.interpolate(images, 224, mode="bicubic", align_corners=False).clamp(0, 1)
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            out.append(model(pixel_values=(images - mean) / std).pooler_output.float())
    return torch.cat(out)


def top_components(features: dict[str, torch.Tensor], k: int) -> dict[str, torch.Tensor]:
    """Project every split onto the k leading principal axes of the fit split (same head width for every model)."""
    mean = features["fit"].mean(-2, keepdim=True)
    basis = torch.linalg.svd((features["fit"] - mean).double(), full_matrices=False).Vh[..., :k, :].float()
    return {name: (x - mean) @ basis.transpose(-1, -2) for name, x in features.items()}


def real_table(device: str) -> list[tuple[str, int, dict, dict]]:
    """The same probes on frozen pretrained encoders and on the mean colour, on one set of pictures."""
    factors = {
        split: draw_factors((1, n), torch.Generator(device).manual_seed(7000 + i), split == "bright")
        for i, (split, n) in enumerate(REAL_SPLITS.items())
    }
    flat = {s: {k: v.flatten() for k, v in f.items()} for s, f in factors.items()}
    rows = []
    mean_colour = {
        s: torch.cat([render({k: v[i : i + 1000] for k, v in f.items()}).mean((-1, -2)) for i in range(0, len(f["x"]), 1000)])
        for s, f in flat.items()
    }
    candidates = [("mean RGB (3 numbers)", lambda: mean_colour)]
    for name in REAL:

        def build(name=name):
            model, mean, std = load_real(name, device)
            return {s: real_features(model, mean, std, f) for s, f in flat.items()}

        candidates.append((name, build))
    for name, build in candidates:
        try:
            by_split = build()
        except (OSError, ImportError) as error:
            print(f"Skipping {name}: could not load it ({type(error).__name__}).")
            continue
        features = {s: x[None] for s, x in by_split.items()}
        width = features["fit"].shape[-1]
        full, _ = probe_scores(features, factors)
        narrow, _ = probe_scores(top_components(features, min(WIDTH, width)), factors)
        rows.append((name, width, full, narrow))
    return rows


# ---- Figures ---------------------------------------------------------------------------------------------------------


def look_figure():
    """What a contrastive encoder gets: pictures in two altered copies, with and without random hue changes."""
    import matplotlib.pyplot as plt

    count = 5
    fig, axes = plt.subplots(2, 3 * count - 1, figsize=(10.5, 2.5), width_ratios=[1, 1, 0.4] * (count - 1) + [1, 1])
    for row, jitter in zip(axes, (True, False), strict=True):
        generator = torch.Generator().manual_seed(2)
        _, stored, _ = make_pool(1, count, generator)
        copies = [augment(stored, torch.arange(count)[None], generator, jitter)[0] for _ in range(2)]
        for ax in row:
            ax.axis("off")
        for i in range(count):
            for j, copy in enumerate(copies):
                row[3 * i + j].imshow(copy[i].permute(1, 2, 0).clamp(0, 1))
        row[0].set_title("with hue changes" if jitter else "without", fontsize=10, loc="left")
    return fig


def neighbour_figure(features, test, pictures, chosen, table):
    """One row of nearest neighbours per objective, for one query picture. The others have their own question later."""
    import matplotlib.pyplot as plt

    k = 7
    shown = ("reconstruct", "contrast_jitter", "contrast_nojitter", "untrained")
    fig, axes = plt.subplots(len(shown), k + 2, figsize=(10.5, 5.1), width_ratios=[3.4, 1.15] + [1] * k)
    for row, objective in enumerate(shown):
        index, _, _ = neighbour_scores(features[objective][0], test["shape"][0], test["hue"][0], len(chosen), k)
        label = axes[row, 0]
        same, gap = (table[objective][m].mean() for m in ("same", "gap"))
        label.text(
            0, 0.5,
            f"{NAMES[objective]}\nsame shape {100 * same:.0f}%  (chance 17)\nhue gap {gap:.0f}°  (chance 90)",
            va="center", fontsize=9, transform=label.transAxes,
        )
        axes[row, 1].imshow(pictures[chosen[0]])
        axes[row, 1].set_title("query" if row == 0 else "", fontsize=9)
        for spine in axes[row, 1].spines.values():
            spine.set_color("black")
            spine.set_linewidth(3)
        for j in range(k):
            axes[row, j + 2].imshow(pictures[int(index[0, j])])
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[:, 0]:
        ax.axis("off")
    fig.suptitle(
        "What does each objective think is similar to a red triangle?\n7 nearest pictures; row numbers average "
        f"500 queries in each of {len(table[OBJECTIVES[0]]['same'])} networks",
        fontsize=11,
    )
    return fig


def scatter_figure(table):
    """Shape kept against hue kept, one dot per trained network. Latent prediction is judged in the collapse figure."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 6.4))
    for objective in ("reconstruct", "contrast_jitter", "contrast_nojitter", "contrast_onehue", "untrained"):
        x, y = table[objective]["hue_test"], table[objective]["shape_test"]
        ax.scatter(x, y, color=PAINT[objective], alpha=0.45, s=22)
        (xm, xl, xh), (ym, yl, yh) = paired_interval(x), paired_interval(y)
        ax.errorbar(
            xm, ym, xerr=[[xm - xl], [xh - xm]], yerr=[[ym - yl], [yh - ym]], fmt="D", color=PAINT[objective],
            label=NAMES[objective],
        )
    ax.axvline(90, color="grey", ls=":", lw=1)
    ax.axhline(100 / len(SHAPES), color="grey", ls=":", lw=1)
    ax.set_xlim(-3, 97)
    ax.set_ylim(0, 103)
    ax.set_xlabel("hue error of a linear probe (degrees; dotted = chance 90; left is kept)")
    ax.set_ylabel("shape accuracy of a linear probe (%; dotted = chance)")
    ax.set_title("Which objective keeps shape, and which throws hue away?\ndots: networks; diamonds: mean, 95% interval")
    ax.legend(fontsize=8, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    return fig


def collapse_figure(losses, features):
    """The same loss with three kinds of target, next to the spread of what was stored."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    colours = {"jepa": COLORS["warm"], "jepa_copy": "#8d6e63", "jepa_no_ema": "#7b2cbf"}
    for objective, colour in colours.items():
        for net in range(losses[objective].shape[1]):
            axes[0].plot(losses[objective][:, net], color=colour, alpha=0.4, lw=0.8, label=NAMES[objective] if net == 0 else None)
        x = features[objective][0]
        x = x - x.mean(0)
        values = torch.linalg.svdvals(x.double()).square() / len(x)
        axes[1].semilogy(range(1, WIDTH + 1), values.cpu(), "o-", color=colour)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("training step")
    axes[0].set_ylabel("latent prediction loss (same definition)")
    axes[0].set_title("The lower loss looks better")
    for line in axes[0].legend(fontsize=8).get_lines():
        line.set(alpha=1, lw=2)
    axes[1].set_xlabel("principal axis of the representation")
    axes[1].set_ylabel("variance on test pictures")
    axes[1].set_title("but it stores almost nothing")
    for objective, colour in colours.items():
        x = features[objective][0]
        x = x - x.mean(0)
        basis = torch.linalg.svd(x, full_matrices=False).Vh[:2]
        points = (x @ basis.T).cpu()[:1500]
        axes[2].scatter(points[:, 0], points[:, 1], s=3, color=colour, label=NAMES[objective])
    axes[2].set_aspect("equal", adjustable="datalim")
    axes[2].set_xlabel("axis 1")
    axes[2].set_ylabel("axis 2")
    axes[2].set_title("same units, one network each")
    fig.tight_layout()
    return fig


# ---- The study -------------------------------------------------------------------------------------------------------


def real_encoders(device: str) -> None:
    """The same exam for CLIP, SigLIP and DINOv2."""
    print("Frozen encoders on the same pictures at 224 px (one encoder each: intervals over 200 test pictures)")
    print(f"{'encoder':22s}{'width':>6s}{'shape acc %':>24s}{'hue error deg':>24s}{'shape @16':>24s}{'hue @16':>24s}{'hue, bright bg':>24s}")
    for name, width, full, narrow in real_table(device):
        full, narrow = ({k: v[0] for k, v in scores.items()} for scores in (full, narrow))
        print(f"{name:22s}{width:6d}{interval(full['shape_test']):>24s}{interval(full['hue_test']):>24s}"
              f"{interval(narrow['shape_test']):>24s}{interval(narrow['hue_test']):>24s}{interval(full['hue_bright']):>24s}")


def compare_pairs(all_features: dict, features: dict, predictions: dict, factors: dict, device: str) -> None:
    """Similarity of representations against agreement of what a linear head reads from them."""
    def agreement(p, q):
        shape = 100 * (p["shape"] == q["shape"]).float().mean(-1)
        angle = torch.atan2(q["hue"][..., 1], q["hue"][..., 0])
        return shape.cpu().numpy(), circular_error(p["hue"], angle).mean(-1).cpu().numpy()

    # A rescaled copy of one representation: CKA moves, a standardised linear head reads the same.
    stretch = torch.logspace(-1.5, 1.5, WIDTH, device=device)
    _, stretched = probe_scores({k: v * stretch for k, v in all_features["reconstruct"].items()}, factors)
    pairs = [
        ("reconstruction vs itself, axes rescaled", [linear_cka(z, z * stretch) for z in features["reconstruct"]],
         predictions["reconstruct"], stretched),
    ]
    for a, b in [("reconstruct", "contrast_nojitter"), ("contrast_jitter", "contrast_nojitter"),
                 ("reconstruct", "untrained"), ("contrast_jitter", "jepa")]:
        pairs.append((f"{NAMES[a]} vs {NAMES[b]}", [linear_cka(p, q) for p, q in zip(features[a], features[b])],
                      predictions[a], predictions[b]))
    print(f"\n{'pair':62s}{'linear CKA':>11s}{'same shape call %':>19s}{'hue call gap deg':>18s}")
    for name, cka, p, q in pairs:
        shape, hue = agreement(p, q)
        print(f"{name:62s}{float(torch.stack(cka).mean()):11.2f}{shape.mean():19.1f}{hue.mean():18.1f}")


def main(argv: list[str] | None = None) -> None:
    args = arguments(__doc__.splitlines()[0], argv, steps={"type": int, "default": STEPS},
                     seeds={"type": int, "default": SEEDS}, pool={"type": int, "default": POOL},
                     seed={"type": int, "default": 0},
                     cka={"action": "store_true", "help": "also compare five pairs of encoders by linear CKA"},
                     real={"action": "store_true", "help": "train nothing, only test CLIP, SigLIP and DINOv2"})
    if args.mine:
        use_mine(globals(), EXERCISES)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.set_float32_matmul_precision("high")
    if args.real:
        return real_encoders(device)
    nets = args.seeds
    began = time.time()

    factors = splits(nets, device, args.seed)
    worst = independence(factors["test"])
    print(f"Largest correlation of hue or shape with another factor on test: {worst:.3f}")
    assert worst < 5 / math.sqrt(factors["test"]["x"].numel()), "factors are not independent"

    all_features, features, losses, table, predictions, rank, spread, rescaled = {}, {}, {}, {}, {}, {}, {}, {}
    seeded = lambda: torch.Generator(device).manual_seed(500 + args.seed)
    pool, one_ink = make_pool(nets, args.pool, seeded()), make_pool(nets, args.pool, seeded(), one_hue=True)
    for objective in OBJECTIVES:
        start = time.time()
        chosen_pool = one_ink if objective == "contrast_onehue" else pool
        encoder, losses[objective] = train(objective, chosen_pool, args.steps, args.seed)
        z = {name: encode(encoder, f) for name, f in factors.items()}
        all_features[objective] = z
        features[objective] = z["test"]
        scores, predictions[objective] = probe_scores(z, factors)
        table[objective] = {k: v.mean(-1) for k, v in scores.items()}
        rank[objective] = effective_rank(z["test"]).cpu().numpy()
        spread[objective] = z["test"].std(1).mean(-1).cpu().numpy()
        # Latent prediction rescales every code to mean 0 and variance 1 before comparing, so ask what is left after that.
        rescaled[objective] = F.layer_norm(z["test"], (WIDTH,)).std(1).mean(-1).cpu().numpy()
        near = [neighbour_scores(z["test"][i], factors["test"]["shape"][i], factors["test"]["hue"][i], 500)[1:] for i in range(nets)]
        table[objective]["same"] = np.array([float(a) for a, _ in near])
        table[objective]["gap"] = np.array([float(b) for _, b in near])
        print(f"  {NAMES[objective]}: {time.time() - start:.0f} s", flush=True)

    print(f"\n{nets} networks per objective, {args.steps} steps, width {WIDTH}; mean [95% bootstrap over networks]")
    print(f"{'objective':34s}{'shape acc % (chance 17)':>24s}{'hue error deg (90)':>24s}{'rank':>7s}{'std':>9s}{'rescaled std':>14s}{'median loss':>12s}")
    for o in OBJECTIVES:
        print(f"{NAMES[o]:34s}{interval(table[o]['shape_test']):>24s}{interval(table[o]['hue_test']):>24s}"
              f"{rank[o].mean():7.1f}{spread[o].mean():9.3f}{rescaled[o].mean():14.3f}{np.median(losses[o][-50:].mean(0)):12.4f}")
    print("Losses compare only within one definition: the latent-prediction rows, or the contrastive rows.")

    print("\nPaired by network")
    for a, b in (("contrast_onehue", "contrast_nojitter"), ("contrast_onehue", "contrast_jitter"), ("jepa_copy", "jepa"),
                 ("jepa_no_ema", "untrained")):
        change = [interval(table[a][m] - table[b][m]) for m in ("shape_test", "hue_test")]
        print(f"  {NAMES[a]} minus {NAMES[b]}: shape {change[0]}   hue error {change[1]}")

    print("\nChanged input: bright backgrounds never seen in training, heads frozen")
    for o in OBJECTIVES:
        print(f"{NAMES[o]:34s}{interval(table[o]['shape_bright']):>24s}{interval(table[o]['hue_bright']):>24s}")

    print("\nNeighbours (7 nearest, 500 queries per network)")
    for o in OBJECTIVES:
        print(f"{NAMES[o]:34s}same shape {interval(100 * table[o]['same'])}   hue gap {interval(table[o]['gap'])}")

    print("\nHue jitter minus no jitter, paired by network")
    for metric in ("shape_test", "hue_test", "shape_bright", "hue_bright"):
        print(f"  {metric:13s}{interval(table['contrast_jitter'][metric] - table['contrast_nojitter'][metric])}")

    if args.cka:
        compare_pairs(all_features, features, predictions, factors, device)

    print(f"\nTotal {time.time() - began:.0f} s on {device}")
    if args.no_figure:
        return
    test = factors["test"]
    pictures = render({k: v[0] for k, v in test.items()}).permute(0, 2, 3, 1).cpu()
    # Query rule fixed in advance: the first test picture of network 0 that is a triangle within 15 degrees of red.
    red = (test["shape"][0] == SHAPES.index("triangle")) & (
        torch.remainder(test["hue"][0] + math.pi, 2 * math.pi) - math.pi
    ).abs().lt(math.radians(15))
    first = int(red.nonzero()[0])
    order = torch.tensor([first] + [i for i in range(N_TEST) if i != first], device=device)
    reordered = {o: features[o][:1, order] for o in OBJECTIVES}
    moved = {k: v[:1, order] for k, v in test.items()}
    save(look_figure(), "w50_look")
    save(neighbour_figure(reordered, moved, pictures[order.cpu()], [0], table), "w50_neighbours")
    save(scatter_figure(table), "w50_shape_vs_hue")
    save(collapse_figure(losses, features), "w50_collapse")


if __name__ == "__main__":
    main()
