"""What the five studies of this block share.

One chat model runs through the block: Qwen2.5-0.5B, small enough to fine-tune in half a minute.
It's pinned and loads from the local cache.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor, nn

HERE = Path(__file__).parent
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
BLUE, ORANGE, AQUA, PURPLE = "#257de0", "#f47230", "#00a383", "#8a63d2"
INK, MUTED, GRID, EMPTY = "#1f2328", "#59636e", "#d9dee3", "#c3cad1"

Pair = tuple[str, str]  # a question and the reply we train on
Triple = tuple[str, str, str | None]  # the same with a system message, or None


# The model


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def load():
    """Load a pinned checkpoint from the local cache, without touching the network."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    where = {"revision": REVISION, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **where)
    dtype = torch.bfloat16 if device() == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, **where)
    return tokenizer, model.to(device()).eval().requires_grad_(False)


def hooks_on(model: nn.Module) -> set[tuple[int, int, int]]:
    """All the hooks on this model that don't belong to the library."""
    return {
        (place, kind, key)
        for place, module in enumerate(model.modules())
        for kind, hooks in enumerate((module._forward_hooks, module._forward_pre_hooks))
        for key, hook in hooks.items()
        if str(getattr(hook, "__module__", "")).split(".")[0] not in ("transformers", "torch")
    }


def take_off(model: nn.Module, some: set[tuple[int, int, int]]) -> None:
    modules = list(model.modules())
    for place, kind, key in some:
        module = modules[place]
        del (module._forward_hooks, module._forward_pre_hooks)[kind][key]


def unhook() -> None:
    """Take off the hooks that an earlier attempt or an interrupted cell left on the model."""
    if load.cache_info().currsize:
        model = load()[1]
        take_off(model, hooks_on(model))


@contextmanager
def clean(model: nn.Module) -> Iterator[None]:
    """Afterwards the model has the hooks that it had before.

    Also if you stop the cell, or if a function that puts on a hook fails before it returns.
    """
    before = hooks_on(model)
    try:
        yield
    finally:
        take_off(model, hooks_on(model) - before)


def takes(seconds: int) -> None:
    """Say how long a cell will take. We timed it on two threads of a laptop CPU."""
    print(
        f"This takes about {seconds} seconds on two CPU threads, and a few times as long if the "
        "computer is busy. A GPU is much faster.\n"
    )


def passed(*functions: Callable) -> None:
    """The line at the end of a check."""
    print(
        " and ".join(f"`{function.__name__}`" for function in functions) + ": every check passed."
    )


def prompt_ids(question: str, system: str | None = None) -> list[int]:
    """The chat prompt up to the point where the reply starts.

    Qwen's template adds a system message of its own when there is none. We leave it out, so
    that "no system message" means exactly that.
    """
    tokenizer, _ = load()
    text = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    text += f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    return tokenizer(text, add_special_tokens=False).input_ids


def end_token() -> int:
    tokenizer, _ = load()
    return tokenizer.convert_tokens_to_ids("<|im_end|>")


def reply_loss(rows: Sequence[Triple]) -> tuple[Tensor, Tensor]:
    """How surprised the model is by each reply, in nats, and how many tokens the reply has."""
    tokenizer, model = load()
    end = end_token()
    texts = [
        (prompt_ids(question, system), tokenizer(reply, add_special_tokens=False).input_ids + [end])
        for question, reply, system in rows
    ]
    width = max(len(prompt) + len(reply) for prompt, reply in texts)
    tokens = torch.full((len(rows), width), end)
    target = torch.full((len(rows), width), -1)
    for row, (prompt, reply) in enumerate(texts):
        stop = len(prompt) + len(reply)
        tokens[row, :stop] = torch.tensor(prompt + reply)
        target[row, len(prompt) : stop] = torch.tensor(reply)
    tokens, target = tokens.to(model.device), target[:, 1:].to(model.device)
    resid = model.model(tokens, use_cache=False).last_hidden_state[:, :-1]
    scored = target >= 0  # only the reply counts, and only there do we need logits
    losses = F.cross_entropy(model.lm_head(resid[scored]).float(), target[scored], reduction="none")
    owner = scored.nonzero()[:, 0]
    return losses.new_zeros(len(rows)).index_add(0, owner, losses), scored.sum(1)


@torch.no_grad()
def surprise(rows: Sequence[Triple], batch: int = 64) -> Tensor:
    """`reply_loss` for many rows, without gradients. Lower means the reply is more likely."""
    parts = [reply_loss(rows[i : i + batch])[0] for i in range(0, len(rows), batch)]
    return torch.cat(parts).cpu()


@torch.no_grad()
def replies(
    questions: Sequence[str], system: str | None = None, longest: int = 24, batch: int = 64
) -> list[str]:
    """The model's most likely reply to each question, word by word."""
    tokenizer, model = load()
    end, out = end_token(), []
    for start in range(0, len(questions), batch):
        rows = [prompt_ids(question, system) for question in questions[start : start + batch]]
        width = max(map(len, rows))
        tokens = torch.tensor([[end] * (width - len(row)) + row for row in rows])
        mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in rows])
        made = model.generate(
            tokens.to(model.device),
            attention_mask=mask.to(model.device),
            max_new_tokens=longest,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=end,
            eos_token_id=end,
        )
        out += [tokenizer.decode(row[width:], skip_special_tokens=True).strip() for row in made]
    return out


# Fine-tuning


class LoRA:
    """Small trainable updates beside every linear layer of the blocks. The model stays as it is.

    Each layer gets two thin matrices, `down` and `up`, and adds `x @ down @ up` to its output.
    `up` starts at zero, so an untrained LoRA changes nothing.
    """

    def __init__(self, model: nn.Module, rank: int = 16, scale: float = 2.0) -> None:
        self.rank, self.scale = rank, scale
        self.down, self.up, self.handles = [], [], []
        for layer in model.model.layers.modules():
            if isinstance(layer, nn.Linear):
                where = {"device": layer.weight.device, "dtype": torch.float32}
                self.down.append(nn.Parameter(torch.empty(layer.in_features, rank, **where)))
                self.up.append(nn.Parameter(torch.zeros(rank, layer.out_features, **where)))
                hook = self.adder(self.down[-1], self.up[-1])
                self.handles.append(layer.register_forward_hook(hook))
        self.reset(0)

    def adder(self, down: Tensor, up: Tensor) -> Callable:
        def hook(layer, inputs, output):
            extra = inputs[0] @ down.to(output.dtype) @ up.to(output.dtype)
            return output + self.scale * extra

        return hook

    def reset(self, seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)
        for down, up in zip(self.down, self.up, strict=True):
            start = torch.randn(down.shape, generator=generator) / self.rank
            down.data.copy_(start)
            up.data.zero_()

    def weights(self) -> list[nn.Parameter]:
        return [*self.down, *self.up]

    @torch.no_grad()
    def size(self) -> float:
        """How long the update to all the layers together is (its Frobenius norm)."""
        square = sum(
            ((down.T @ down) * (up @ up.T)).sum().item()
            for down, up in zip(self.down, self.up, strict=True)
        )
        return self.scale * math.sqrt(square)

    def trainable(self, on: bool) -> None:
        for weight in self.weights():
            weight.requires_grad_(on)
            weight.grad = None

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()


def train(
    lora: LoRA,
    rows: Iterable[Triple],
    seed: int = 0,
    steps: int = 100,
    batch: int = 16,
    rate: float = 1e-4,
    visit: Callable[[list[Triple], list[nn.Parameter], list[Tensor], list[Tensor]], None]
    | None = None,
    stop: int | None = None,
) -> float:
    """Start the LoRA afresh and train it on these replies. Returns the last batch's loss.

    The number of steps is fixed, so a model trained on less data isn't a less trained model.
    The optimizer is Adam without momentum: a weight moves by its gradient times its `pace`, and
    the pace is slow where gradients are usually large. `visit(rows, weights, pace, moves)` is
    called just before each step. `stop` ends the training early, after that many steps.
    """
    rows, order = list(rows), random.Random(seed)
    lora.reset(seed)
    lora.trainable(True)
    weights = lora.weights()
    squares = [torch.zeros_like(weight) for weight in weights]
    todo, loss = [], math.nan
    for step in range(1, (stop or steps) + 1):
        if not todo:
            order.shuffle(rows)
            todo = [rows[start : start + batch] for start in range(0, len(rows), batch)]
        now = todo.pop(0)
        mean = batch_loss(now)
        gradients = torch.autograd.grad(mean, weights)
        reach = rate * min(step / 10, 1 - (step - 1) / steps)  # up for ten steps, then down
        with torch.no_grad():
            pace = []
            for square, gradient in zip(squares, gradients, strict=True):
                square.lerp_(gradient.square(), 1e-3)
                pace.append(reach / ((square / (1 - 0.999**step)).sqrt() + 1e-8))
            moves = [-speed * gradient for speed, gradient in zip(pace, gradients, strict=True)]
        if visit:
            visit(now, weights, pace, moves)
        shift(weights, moves)
        loss = mean.item()
    lora.trainable(False)
    return loss


@torch.no_grad()
def shift(weights: Sequence[Tensor], moves: Sequence[Tensor], part: float = 1.0) -> None:
    """Move every weight by this part of its move."""
    for weight, move in zip(weights, moves, strict=True):
        weight.add_(move, alpha=part)


@contextmanager
def trained(rows: Iterable[Triple], seed: int = 0, **how) -> Iterator[LoRA]:
    """The model with a LoRA trained on these replies. Afterwards the model is as it was."""
    _, model = load()
    with clean(model):
        lora = LoRA(model)
        train(lora, rows, seed, **how)
        yield lora


def reply_tokens(rows: Sequence[Triple]) -> int:
    """How many tokens the replies have together, with the token that ends each reply."""
    tokenizer, _ = load()
    return sum(
        len(tokenizer(reply, add_special_tokens=False).input_ids) + 1 for _, reply, _ in rows
    )


def batch_loss(rows: Sequence[Triple]) -> Tensor:
    """The loss we train on: the average surprise over all the reply tokens of a batch."""
    losses, tokens = reply_loss(rows)
    return losses.sum() / tokens.sum()


@contextmanager
def recompute(model) -> Iterator[None]:
    """On a GPU: store little for the backward pass and compute the rest again.

    That's slower, but it needs less memory. A CPU has enough, so there we change nothing.
    """
    if device() == "cpu" or model.model.layers[0].training:  # nothing to do, or already on
        yield
        return
    try:
        model.activation_checkpointing_enable({"use_reentrant": False})
        for block in model.model.layers:
            block.training = True  # the library only does this in training mode
        yield
    finally:
        for block in model.model.layers:
            block.training = False
        model.activation_checkpointing_disable()


# Uncertainty


def interval(
    values: Tensor, seed: int = 0, draws: int = 4000, sizes: Tensor | None = None
) -> list[float]:
    """A 95% bootstrap interval for the mean over independent items (the first axis).

    If the items stand for different numbers of runs, `values` are their sums and `sizes` say how
    many runs each has. Then it's the interval for the mean over all runs.
    """
    generator = torch.Generator().manual_seed(seed)
    values = values.double()
    picks = torch.randint(len(values), (draws, len(values)), generator=generator)
    edges = torch.tensor([0.025, 0.975], dtype=torch.double)
    if sizes is None:
        return values[picks].mean(1).quantile(edges, dim=0).tolist()
    return (values[picks].sum(1) / sizes[picks].sum(1)).quantile(edges, dim=0).tolist()


# Results and figures


def readable(value, digits: int = 3):
    if isinstance(value, dict):
        return {key: readable(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [readable(item, digits) for item in value]
    return round(value, digits) if isinstance(value, float) else value


def saved(name: str) -> dict:
    return json.loads((HERE / "results" / f"{name}.json").read_text(encoding="utf-8"))


def command(
    week: str,
    measure: Callable[[], dict] | None,
    summary: Callable[[dict], str],
    draw: Callable[[dict], Figure | dict[str, Figure]],
    runs: str = "",
    **more: Callable[[dict], str],
) -> None:
    """Print one study from its saved runs. With --rerun, train and ask the models again first.

    Each function in `more` prints something else instead, and its name is the flag for it.
    `draw` returns one figure, or several with their names. A study without runs of its own has no
    `measure`, and `runs` names the week whose runs it reads. New runs never replace the ones
    that the guide talks about: --save gives them a file of their own.
    """
    parser = argparse.ArgumentParser(description=measure.__doc__ if measure else summary.__doc__)
    if measure:
        parser.add_argument(
            "--rerun", action="store_true", help="run the models again (needs a GPU)"
        )
    parser.add_argument(
        "--save",
        action="store_true",
        help="draw the figures again. After --rerun, keep the new runs and their figures as well, "
        "in files that end in -rerun",
    )
    for name, function in more.items():
        parser.add_argument(f"--{name}", action="store_true", help=function.__doc__)
    chosen = parser.parse_args()
    new = measure is not None and chosen.rerun
    raw = readable(measure()) if new else saved(runs or week)
    asked = [function for name, function in more.items() if getattr(chosen, name)]
    print("\n\n".join(function(raw) for function in asked or [summary]))
    if chosen.save:
        ending = "-rerun" if new else ""
        if new:
            text = json.dumps(raw, ensure_ascii=False, separators=(",", ":")) + "\n"
            (HERE / "results" / f"{week}{ending}.json").write_text(text, encoding="utf-8")
            print(f'\nSaved. `core.saved("{week}{ending}")` reads these runs.')
        plt.switch_backend("Agg")
        drawn = draw(saved(f"{runs or week}{ending}"))
        for name, figure in (drawn if isinstance(drawn, dict) else {week: drawn}).items():
            figure.savefig(HERE / "figures" / f"{name}{ending}.png", dpi=150, facecolor="white")


def style(axis, grid: str = "x") -> None:
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(length=0, colors=MUTED, labelsize=10)
    axis.grid(axis=grid, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def titled(figure: Figure, title: str) -> Figure:
    figure.suptitle(title, x=0.012, ha="left", fontsize=13, fontweight="bold", color=INK)
    return figure
