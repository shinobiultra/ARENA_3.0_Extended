# %%


from __future__ import annotations

MAIN = __name__ == "__main__"

import json

import os

import hashlib

import time

import random

import statistics

from collections.abc import Callable

import sys

from dataclasses import dataclass

from pathlib import Path

if MAIN:
    import matplotlib.pyplot as plt

if MAIN:
    from matplotlib.colors import ListedColormap

import numpy as np

if MAIN:
    import pandas as pd

import torch as t

import torch.nn as nn

import torch.nn.functional as F

if MAIN:
    from IPython.display import display

chapter = "chapter5_modern_architectures"

root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())

chapter_dir = root_dir / chapter

section_dir = chapter_dir / "exercises" / "part8_diffusion_language_models"

for path in [root_dir, chapter_dir / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

import part8_diffusion_language_models.tests as tests

import part8_diffusion_language_models.utils as utils

from part8_diffusion_language_models import story

if MAIN:
    NUMERICAL_ONLY = os.environ.get("ARENA_DIFFUSION_NUMERICAL_ONLY", "0") == "1"

if MAIN:
    RUN_COPY_WARMUP = not NUMERICAL_ONLY

if MAIN:
    RUN_TEXT_STUDY = not NUMERICAL_ONLY

if MAIN:
    if RUN_TEXT_STUDY and not t.cuda.is_available():
        RUN_TEXT_STUDY = False
        print("No CUDA GPU found: Parts 1 to 3 run on the CPU, and Part 4's training study is skipped.")

if MAIN:
    device = t.device("cuda" if t.cuda.is_available() and not NUMERICAL_ONLY else "cpu")

if MAIN:
    t.set_num_threads(4)

if MAIN:
    t.set_float32_matmul_precision("highest")

if MAIN:
    output_dir = utils.create_run_directory(section_dir)
    assets_dir = output_dir / "figures"
    print(f"Saving this run in {output_dir.name}/ under your output directory.")
    print(f"torch={t.__version__} | device={device} | numerical only={NUMERICAL_ONLY}")

@dataclass(frozen=True)
class DiscreteDiffusionSchedule:
    mask_probs: t.Tensor
    mask_token_id: int

    @property
    def num_steps(self) -> int:
        return int(self.mask_probs.numel())

@dataclass(frozen=True)
class NoisingResult:
    noisy_tokens: t.Tensor
    mask: t.Tensor
    timesteps: t.Tensor

# %%

if MAIN:
    stories = story.load_stories()
    story_model = stories.model("seed 0")  # the model runs on the CPU
    
    known = stories.encode("Once upon a time , there was a")
    opening = t.zeros(1, story.SLOTS, dtype=t.long)  # 0 is the blank
    opening[0, :len(known)] = known
    print(stories.text(opening[0]))
    print("\nscores for every word in every slot:", tuple(story_model(opening).shape))

# %%

@t.no_grad()
def reveal_next(model, words: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """Fill in one blank per row: the one the model is surest about."""
    probability, guess = model(words).softmax(-1).max(-1)
    slot = probability.masked_fill(words != story.MASK, -1.0).argmax(-1)
    rows = t.arange(len(words), device=words.device)
    new = words.clone()
    new[rows, slot] = guess[rows, slot]
    return new, slot


if MAIN:
    tests.test_reveal_next(reveal_next)

# %%

if MAIN:
    words, when = opening.clone(), t.full((story.SLOTS,), -1)
    for step in range(24):
        words, slot = reveal_next(story_model, words)
        when[slot] = step
        if step + 1 in (1, 2, 3, 6, 12, 18, 24):
            print(f"{step + 1:>2}  {stories.text(words[0])}")
    story.draw_story(stories, words[0], when, "One story, in the order in which it was written")

# %%

@t.no_grad()
def fill_blanks(model, words: t.Tensor, rule: str = "surest", seed: int = 0) -> tuple[t.Tensor, t.Tensor]:
    """Fill in all blanks, one word per row and call. Returns the words, and the step at which each slot was filled."""
    generator = t.Generator(device=words.device).manual_seed(seed)
    rows = t.arange(len(words), device=words.device)
    when = t.full_like(words, -1)
    for step in range(int(words[0].eq(story.MASK).sum())):
        if rule == "surest":
            words, slot = reveal_next(model, words)
        else:
            guess = model(words).argmax(-1)
            ticket = t.rand(words.shape, device=words.device, generator=generator)
            slot = ticket.masked_fill(words != story.MASK, -1.0).argmax(-1)
            words = words.clone()
            words[rows, slot] = guess[rows, slot]
        when[rows, slot] = step
    return words, when


if MAIN:
    tests.test_fill_blanks(fill_blanks)

# %%

if MAIN:
    windows = stories.windows[:200]  # none of these stories was used in training
    
    def average_step(model, windows, place, rule="surest"):
        # Hide everything outside `place`, let the model write, and average the step at which each slot was filled.
        _, when = fill_blanks(model, story.keep_only(windows, story.PLACES[place]), rule)
        return t.where(when[0] < 0, t.nan, when.float().mean(0) + 1)
    
    from_start = average_step(story_model, windows, "start")
    at_random = average_step(story_model, windows, "start", rule="random")
    
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.axvspan(-0.5, 7.5, color="#eeeeee", label="known words")
    ax.plot(from_start, "o-", color="#2a6f97", label="the model's order")
    ax.plot(at_random, ".--", color="grey", label="control: random order")
    ax.set(xlabel="slot in the window", ylabel="average step (1 = first)", title="When is each slot filled? 200 stories")
    ax.invert_yaxis()
    ax.legend()
    plt.show()

# %%

if MAIN:
    twin = stories.model("shuffled")
    orders = {
        place: {
            "the model": average_step(story_model, windows, place),
            "twin trained on shuffled words": average_step(twin, windows, place),
            "control: random order": average_step(story_model, windows, place, rule="random"),
        }
        for place in story.PLACES
    }
    
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    styles = {"the model": ("o-", "#2a6f97"), "twin trained on shuffled words": ("x-", "#dd8452"), "control: random order": (".--", "grey")}
    for ax, (place, lines) in zip(axes, orders.items()):
        slots = story.PLACES[place]
        ax.axvspan(slots[0] - 0.5, slots[-1] + 0.5, color="#eeeeee", label="known words")
        for name, line in lines.items():
            ax.plot(line, styles[name][0], color=styles[name][1], label=name)
        ax.set(title=f"known words: {place}", xlabel="slot in the window")
    axes[0].set_ylabel("average step (1 = first)")
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8, loc="lower center")
    fig.suptitle("Where does a diffusion model start to write?")
    plt.show()
    
    for place, lines in orders.items():
        distance = t.tensor([min(abs(slot - k) for k in story.PLACES[place]) for slot in range(story.SLOTS)])
        print(place)
        for name, line in lines.items():
            near, far = line[distance == 1].mean(), line[distance >= distance.max() - 1].mean()
            print(f"  {name:<32} step {near:4.1f} next to a known word, {far:4.1f} at the far end")

# %%

share, after, before = story.load_stories().pair_tables()


def pair_table(words: t.Tensor) -> t.Tensor:
    """Scores for every word in every slot, from the two direct neighbours alone."""
    padded = F.pad(words, (1, 1), value=story.MASK)  # a blank on each side, so that every slot has two neighbours
    left, right = padded[:, :-2], padded[:, 2:]
    from_left = t.where((left != story.MASK)[..., None], after[left] - share, 0.0)
    from_right = t.where((right != story.MASK)[..., None], before[right] - share, 0.0)
    return share + from_left + from_right


if MAIN:
    tests.test_pair_table(pair_table)

# %%

if MAIN:
    def pair_table_with_noise(words):
        # Blanks with no visible neighbour get exactly the same scores, and argmax would always take the leftmost of them.
        # A little noise per slot breaks such ties at random.
        return pair_table(words) * (1 + 1e-4 * t.rand(*words.shape, 1))
    
    t.manual_seed(0)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    for ax, place in zip(axes, story.PLACES):
        slots = story.PLACES[place]
        ax.axvspan(slots[0] - 0.5, slots[-1] + 0.5, color="#eeeeee", label="known words")
        ax.plot(orders[place]["the model"], "o-", color="#2a6f97", label="the model")
        ax.plot(average_step(pair_table_with_noise, windows, place), "s-", color="#55a868", label="table of word pairs")
        ax.set(title=f"known words: {place}", xlabel="slot in the window")
    axes[0].set_ylabel("average step (1 = first)")
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8, loc="lower center")
    fig.suptitle("The same experiment without a network")
    plt.show()
    
    for name, m in (("the model", story_model), ("table of word pairs", pair_table_with_noise)):
        print(name)
        for row in fill_blanks(m, story.keep_only(windows[:3], story.PLACES["start"]))[0]:
            print("  ", stories.text(row[:8]), "|", stories.text(row[8:]))

# %%

@t.no_grad()
def chance_of_the_word(model, windows: t.Tensor, shown: t.Tensor, slot: int, distance: int) -> t.Tensor:
    """P(true word at `slot`) when only two words of `shown` are visible, `distance` slots to the left and right."""
    visible = story.keep_only(shown, [slot - distance, slot + distance])
    probability = model(visible)[:, slot].softmax(-1)
    return probability.gather(-1, windows[:, slot, None]).squeeze(-1)


if MAIN:
    tests.test_chance_of_the_word(chance_of_the_word)

# %%

if MAIN:
    everything = stories.windows  # 400 windows, each from another story
    other_story = everything.roll(1, 0)
    true_word = everything[:, 16]
    common = stories.counts[true_word] >= stories.counts.sort(descending=True).values[24]  # one of the 25 most common words
    distances = range(1, 16)
    lines = {
        "the model": (story_model, everything, "o-", "#2a6f97"),
        "control: two words of another story": (story_model, other_story, ".--", "grey"),
        "table of word pairs": (pair_table, everything, "s-", "#55a868"),
        "twin trained on shuffled words": (twin, everything, "x-", "#dd8452"),
    }
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, layout="constrained")
    for ax, (group, rows) in zip(axes, {"one of the 25 most common words": common, "any other word": ~common}.items()):
        print(f"{group + ', at distance':<47}" + "      ".join("12348"))
        for name, (m, shown, style, color) in lines.items():
            curve = [chance_of_the_word(m, everything[rows], shown[rows], 16, d).mean().item() for d in distances]
            ax.plot(distances, curve, style, color=color, label=name)
            print(f"  {name:<40}", "  ".join(f"{curve[d - 1]:5.3f}" for d in (1, 2, 3, 4, 8)))
        ax.set(title=f"{group} ({int(rows.sum())} windows)", xlabel="distance of the two visible words")
    axes[0].set_ylabel("probability of the true word")
    axes[1].legend(fontsize=8)
    plt.show()

# %%

if MAIN:
    my_text = "Tom had a red ball . __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ __ and they went home happy ."
    
    pieces = my_text.split()
    assert len(pieces) <= story.SLOTS, f"The model has {story.SLOTS} slots, and your text has {len(pieces)} words."
    mine = t.zeros(1, story.SLOTS, dtype=t.long)
    for slot, piece in enumerate(pieces):
        if piece != "__":
            mine[0, slot] = stories.encode(piece)[0]
    written, when = fill_blanks(story_model, mine)
    print(stories.text(written[0]))
    story.draw_story(stories, written[0], when[0], "Your text, in the order in which it was written")

# %%

def linear_mask_schedule(
    num_steps: int,
    *,
    mask_token_id: int,
    min_mask_prob: float = 0.0,
    max_mask_prob: float = 1.0,
) -> DiscreteDiffusionSchedule:
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")
    if not 0 <= min_mask_prob <= max_mask_prob <= 1:
        raise ValueError("mask probabilities must satisfy 0 <= min <= max <= 1.")
    return DiscreteDiffusionSchedule(
        mask_probs=t.linspace(min_mask_prob, max_mask_prob, num_steps),
        mask_token_id=mask_token_id,
    )


if MAIN:
    schedule_preview = linear_mask_schedule(6, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)
    print("masking probability at noise levels 0 to 5:", [round(p, 2) for p in schedule_preview.mask_probs.tolist()])

# %%

def apply_forward_noising(
    input_ids: t.Tensor,
    timesteps: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
    *,
    generator: t.Generator | None = None,
) -> NoisingResult:
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape (batch, seq).")
    if timesteps.shape != (input_ids.shape[0],):
        raise ValueError("timesteps must have shape (batch,).")
    if timesteps.min() < 0 or timesteps.max() >= schedule.num_steps:
        raise ValueError("timesteps are out of range for schedule.")
    probs = schedule.mask_probs.to(device=input_ids.device, dtype=t.float32)[timesteps]
    random_values = t.rand(input_ids.shape, generator=generator, device=input_ids.device)
    mask = random_values < probs[:, None]
    noisy = input_ids.clone()
    noisy[mask] = schedule.mask_token_id
    return NoisingResult(noisy_tokens=noisy, mask=mask, timesteps=timesteps)

if MAIN:
    tests.test_forward_noising_extremes_and_seeded_masks(apply_forward_noising, linear_mask_schedule)

# %%

if MAIN:
    probe_tokens = t.arange(6).repeat(2000, 1)
    empirical = []
    for timestep in range(schedule_preview.num_steps):
        ts = t.full((len(probe_tokens),), timestep)
        gen = t.Generator().manual_seed(100 + timestep)
        empirical.append(apply_forward_noising(probe_tokens, ts, schedule_preview, generator=gen).mask.float().mean().item())
    print("share of 12,000 tokens that you hid:       ", [round(p, 2) for p in empirical])

# %%

def masked_denoising_loss(logits: t.Tensor, target_ids: t.Tensor, mask: t.Tensor) -> t.Tensor:
    if logits.shape[:-1] != target_ids.shape or target_ids.shape != mask.shape:
        raise ValueError("logits, target_ids, and mask shapes are incompatible.")
    if not mask.any():
        raise ValueError("masked_denoising_loss requires at least one masked token.")
    return F.cross_entropy(logits[mask.bool()].float(), target_ids[mask.bool()].long())


def copy_pair_dataset(device: t.device) -> t.Tensor:
    rows = []
    for first in range(10):
        for second in range(10):
            rows.append([first, second, first, first, second, second])
    return t.tensor(rows, dtype=t.long, device=device)

def conditional_suffix_noising(
    clean_tokens: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    timesteps = t.randint(1, schedule.num_steps, (clean_tokens.shape[0],), device=clean_tokens.device)
    noising = apply_forward_noising(clean_tokens, timesteps, schedule)
    noisy = noising.noisy_tokens.clone()
    mask = noising.mask.clone()
    noisy[:, :2] = clean_tokens[:, :2]
    mask[:, :2] = False
    no_suffix_mask = mask[:, 2:].sum(dim=1).eq(0)
    if no_suffix_mask.any():
        row_ids = no_suffix_mask.nonzero().flatten()
        suffix_cols = t.randint(2, clean_tokens.shape[1], (row_ids.numel(),), device=clean_tokens.device)
        noisy[row_ids, suffix_cols] = schedule.mask_token_id
        mask[row_ids, suffix_cols] = True
    return noisy, mask, timesteps


class TinyConditionalDiffusionLM(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 11,
        seq_len: int = 6,
        num_steps: int = 6,
        d_model: int = 96,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.position_embed = nn.Embedding(seq_len, d_model)
        self.time_embed = nn.Embedding(num_steps, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=2 * d_model,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.unembed = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: t.Tensor, timesteps: t.Tensor) -> t.Tensor:
        positions = t.arange(self.seq_len, device=input_ids.device)
        hidden = (
            self.token_embed(input_ids)
            + self.position_embed(positions)[None, :, :]
            + self.time_embed(timesteps)[:, None, :]
        )
        return self.unembed(self.transformer(hidden))


def train_tiny_diffusion_model(
    model: TinyConditionalDiffusionLM,
    train_tokens: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
    *,
    steps: int = 1200,
    learning_rate: float = 2e-3,
    seed: int = 5505,
    record_every: int = 25,
) -> dict[str, list[float] | list[int]]:
    t.manual_seed(seed)
    t.cuda.manual_seed_all(seed)
    model.train()
    optimizer = t.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    recorded_steps, losses = [], []
    for step in range(steps):
        noisy, mask, timesteps = conditional_suffix_noising(train_tokens, schedule)
        loss = masked_denoising_loss(model(noisy, timesteps), train_tokens, mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % record_every == 0 or step + 1 == steps:
            recorded_steps.append(step + 1)
            losses.append(float(loss.detach().item()))
    model.eval()
    return {"steps": recorded_steps, "losses": losses}

# %%

def confidence_remask(
    logits: t.Tensor,
    current_tokens: t.Tensor,
    *,
    mask_token_id: int,
    next_mask_fraction: float,
) -> t.Tensor:
    if not 0 <= next_mask_fraction <= 1:
        raise ValueError("next_mask_fraction must be in [0, 1].")
    probs = F.softmax(logits.float(), dim=-1)
    confidence, predictions = probs.max(dim=-1)
    new_tokens = predictions.to(dtype=current_tokens.dtype)
    num_to_mask = int(round(next_mask_fraction * current_tokens.shape[1]))
    if num_to_mask == 0:
        return new_tokens
    low_conf = confidence.topk(k=num_to_mask, dim=-1, largest=False).indices
    new_tokens.scatter_(1, low_conf, mask_token_id)
    return new_tokens

def uniform_remask(
    tokens: t.Tensor,
    *,
    mask_token_id: int,
    next_mask_fraction: float,
    generator: t.Generator | None = None,
) -> t.Tensor:
    if not 0 <= next_mask_fraction <= 1:
        raise ValueError("next_mask_fraction must be in [0, 1].")
    num_to_mask = int(round(next_mask_fraction * tokens.shape[1]))
    if num_to_mask == 0:
        return tokens.clone()
    scores = t.rand(tokens.shape, generator=generator, device=tokens.device)
    chosen = scores.topk(k=num_to_mask, dim=-1, largest=False).indices
    remasked = tokens.clone()
    remasked.scatter_(1, chosen, mask_token_id)
    return remasked

if MAIN:
    tests.test_confidence_remask_and_uniform_control(confidence_remask, uniform_remask)

# %%

def token_entropy(logits: t.Tensor) -> t.Tensor:
    """How unsure the model is in each slot, in nats: 0 if one token has all the probability."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(log_probs.exp() * log_probs).sum(dim=-1)

# %%

def conditional_diffusion_sample(
    model: TinyConditionalDiffusionLM,
    prefixes_and_targets: t.Tensor,
    schedule: DiscreteDiffusionSchedule,
    *,
    remask: str = "confidence",
    generator: t.Generator | None = None,
) -> tuple[t.Tensor, t.Tensor, list[float], list[t.Tensor]]:
    current = t.full_like(prefixes_and_targets, schedule.mask_token_id)
    current[:, :2] = prefixes_and_targets[:, :2]
    trajectory, entropy_by_step, activations = [], [], []
    for step in reversed(range(schedule.num_steps)):
        timesteps = t.full((current.shape[0],), step, device=current.device, dtype=t.long)
        hidden = (
            model.token_embed(current)
            + model.position_embed(t.arange(model.seq_len, device=current.device))[None, :, :]
            + model.time_embed(timesteps)[:, None, :]
        )
        denoised_hidden = model.transformer(hidden)
        logits = model.unembed(denoised_hidden)
        activations.append(denoised_hidden.detach())
        entropy_by_step.append(token_entropy(logits[:, 2:]).mean().item())
        predictions = logits.argmax(dim=-1)
        predictions[:, :2] = prefixes_and_targets[:, :2]
        if step == 0:
            current = predictions
        else:
            next_fraction = float(schedule.mask_probs[step - 1].item())
            if remask == "confidence":
                suffix = confidence_remask(
                    logits[:, 2:], predictions[:, 2:],
                    mask_token_id=schedule.mask_token_id,
                    next_mask_fraction=next_fraction,
                )
            elif remask == "uniform":
                suffix = uniform_remask(
                    predictions[:, 2:],
                    mask_token_id=schedule.mask_token_id,
                    next_mask_fraction=next_fraction,
                    generator=generator,
                )
            else:
                raise ValueError("remask must be 'confidence' or 'uniform'.")
            current = t.cat([prefixes_and_targets[:, :2], suffix], dim=1)
        trajectory.append(current.clone())
    return current, t.stack(trajectory), entropy_by_step, activations

if MAIN:
    tests.test_conditional_diffusion_sample_preserves_prefix_and_records_steps(conditional_diffusion_sample, TinyConditionalDiffusionLM, copy_pair_dataset, linear_mask_schedule)

# %%

def stable_commitment_times(tokens_over_steps: t.Tensor, target_tokens: t.Tensor, mask_token_id: int) -> t.Tensor:
    """The first row of the trajectory from which a token is visible and right, and stays so. -1 if there's none."""
    right = tokens_over_steps.eq(target_tokens.unsqueeze(0)) & tokens_over_steps.ne(mask_token_id)
    stable = right.flip(0).cumprod(dim=0).bool().flip(0)
    first_stable = stable.float().argmax(dim=0).long()
    return t.where(stable.any(dim=0), first_stable, t.full_like(first_stable, -1))

# %%

def evaluate_model(model, heldout_tokens, schedule):
    fully_masked = heldout_tokens.clone()
    fully_masked[:, 2:] = schedule.mask_token_id
    timesteps = t.full((heldout_tokens.shape[0],), schedule.num_steps - 1, device=device, dtype=t.long)
    suffix_mask = t.zeros_like(heldout_tokens, dtype=t.bool)
    suffix_mask[:, 2:] = True
    with t.inference_mode():
        logits = model(fully_masked, timesteps)
        heldout_loss = masked_denoising_loss(logits, heldout_tokens, suffix_mask).item()
        heldout_accuracy = logits.argmax(-1)[suffix_mask].eq(heldout_tokens[suffix_mask]).float().mean().item()
        sampled, trajectory, entropy, _ = conditional_diffusion_sample(model, heldout_tokens, schedule)
    return {
        "heldout_loss": heldout_loss,
        "heldout_accuracy": heldout_accuracy,
        "suffix_accuracy": sampled[:, 2:].eq(heldout_tokens[:, 2:]).float().mean().item(),
        "exact_match": sampled.eq(heldout_tokens).all(1).float().mean().item(),
        "sampled": sampled,
        "trajectory": trajectory,
        "entropy": entropy,
        "suffix_accuracy_by_step": trajectory[:, :, 2:].eq(heldout_tokens[None, :, 2:]).float().mean((1, 2)).tolist(),
        "mask_fraction_by_step": trajectory[:, :, 2:].eq(schedule.mask_token_id).float().mean((1, 2)).tolist(),
        "stable_commitment": stable_commitment_times(trajectory, heldout_tokens, schedule.mask_token_id),
    }

if MAIN:
    if RUN_COPY_WARMUP:
        # Exact split, full-batch training, and fixed seeds make this result reproducible.
        t.manual_seed(5505)
        t.cuda.manual_seed_all(5505)
        all_tokens = copy_pair_dataset(device)
        split = t.randperm(len(all_tokens), device=device)
        train_tokens, heldout_tokens = all_tokens[split[:80]], all_tokens[split[80:]]
        schedule = linear_mask_schedule(6, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)

        main_model = TinyConditionalDiffusionLM().to(device)
        main_curve = train_tiny_diffusion_model(main_model, train_tokens, schedule, seed=5505)

        # Matched negative control: same architecture and optimizer, but suffix labels are permuted.
        t.manual_seed(5506)
        shuffled_train = train_tokens.clone()
        shuffled_train[:, 2:] = train_tokens[t.randperm(len(train_tokens), device=device), 2:]
        shuffled_model = TinyConditionalDiffusionLM().to(device)
        shuffled_curve = train_tiny_diffusion_model(shuffled_model, shuffled_train, schedule, seed=5506)

        main_result = evaluate_model(main_model, heldout_tokens, schedule)
        shuffled_result = evaluate_model(shuffled_model, heldout_tokens, schedule)

        assert main_result["exact_match"] >= 0.95
        assert shuffled_result["suffix_accuracy"] <= 0.25

        metrics = pd.DataFrame({
            "metric": ["suffix digits, one call", "suffix digits, six steps", "whole rows, six steps"],
            "trained on the rule": [main_result["heldout_accuracy"], main_result["suffix_accuracy"], main_result["exact_match"]],
            "trained on shuffled suffixes": [shuffled_result["heldout_accuracy"], shuffled_result["suffix_accuracy"], shuffled_result["exact_match"]],
        })
        print(metrics.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# %%

if MAIN:
    if RUN_COPY_WARMUP:
        timesteps = list(reversed(range(schedule.num_steps)))
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

        axes[0, 0].plot(main_curve["steps"], main_curve["losses"], color="#2a6f97", lw=2.5, label="the rule")
        axes[0, 0].plot(shuffled_curve["steps"], shuffled_curve["losses"], color="#c44e52", lw=2.5, label="shuffled suffixes")
        axes[0, 0].set_yscale("log")
        axes[0, 0].set(title="Training loss", xlabel="optimizer step", ylabel="masked-token loss")
        axes[0, 0].legend(frameon=False)

        x = np.arange(len(metrics))
        axes[0, 1].bar(x - 0.18, metrics["trained on the rule"], 0.36, color="#55a868", label="the rule")
        axes[0, 1].bar(x + 0.18, metrics["trained on shuffled suffixes"], 0.36, color="#c44e52", label="shuffled suffixes")
        axes[0, 1].set_ylim(0, 1.05)
        axes[0, 1].set_xticks(x, ["digits,\none call", "digits,\nsix steps", "whole rows,\nsix steps"])
        axes[0, 1].set(title="20 new prefixes", ylabel="accuracy")
        axes[0, 1].legend(frameon=False)

        axes[1, 0].plot(timesteps, main_result["entropy"], marker="o", color="#8172b2", label="the rule")
        axes[1, 0].plot(timesteps, shuffled_result["entropy"], marker="o", color="#dd8452", label="shuffled suffixes")
        axes[1, 0].invert_xaxis()
        axes[1, 0].set(title="Uncertainty during denoising", xlabel="diffusion timestep", ylabel="mean suffix entropy")
        axes[1, 0].legend(frameon=False)

        positions = np.arange(6)
        commitment = main_result["stable_commitment"].float().mean(0).cpu()
        axes[1, 1].bar(positions, commitment, color=["#4c72b0", "#4c72b0", "#55a868", "#55a868", "#dd8452", "#dd8452"])
        axes[1, 1].set_xticks(positions)
        axes[1, 1].set(title="When tokens become stably correct", xlabel="token position", ylabel="trajectory row")
        fig.savefig(assets_dir / "diffusion_copy_controls.png", dpi=150)
        plt.show()


        def trajectory_panel(ax, trajectory, target, title):
            target = target.cpu()
            trajectory = trajectory.cpu()
            state = t.where(
                trajectory.eq(schedule.mask_token_id),
                0,
                t.where(trajectory.eq(target[None, :]), 2, 1),
            )
            ax.imshow(state, cmap=ListedColormap(["#d9d9d9", "#c44e52", "#55a868"]), vmin=0, vmax=2, aspect="auto")
            for row in range(trajectory.shape[0]):
                for col in range(trajectory.shape[1]):
                    token = "MASK" if trajectory[row, col] == schedule.mask_token_id else str(int(trajectory[row, col]))
                    ax.text(col, row, token, ha="center", va="center", fontsize=9)
            ax.set_xticks(range(6), ["a", "b", "a", "a", "b", "b"])
            ax.set_yticks(range(6), [f"t={x}" for x in timesteps])
            ax.set_title(title)

        example = 0
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
        trajectory_panel(axes[0], main_result["trajectory"][:, example], heldout_tokens[example], "Trained on the rule")
        trajectory_panel(axes[1], shuffled_result["trajectory"][:, example], heldout_tokens[example], "Trained on shuffled suffixes")
        fig.savefig(assets_dir / "diffusion_copy_trajectory.png", dpi=150)
        plt.show()

        for name, result in (("the rule", main_result), ("shuffled suffixes", shuffled_result)):
            print(f"trained on {name}")
            for timestep, tokens in zip(timesteps, result["trajectory"][:, example].tolist()):
                print(f"  after step {timestep}:", " ".join("_" if token == 10 else str(token) for token in tokens))
        print("right answer:  ", " ".join(map(str, heldout_tokens[example].tolist())))

# %%

def patch_across_steps(
    model,
    run_a,
    run_b,
    schedule,
    *,
    position: int,
    step: int,
    read_position: int | None = None,
    remask: str = "confidence",
    seed: int = 0,
):
    """Copy run B's denoised hidden state at one position and one reverse step into run A.

    Returns one boolean per example: does run A's final token at `read_position` (by default the patched
    position) now equal run B's?
    """
    read_position = position if read_position is None else read_position
    def sample(tokens):
        generator = t.Generator(device=tokens.device).manual_seed(seed)
        return conditional_diffusion_sample(model, tokens, schedule, remask=remask, generator=generator)

    with t.inference_mode():
        final_b, _, _, hidden_b = sample(run_b)
    call_to_patch = schedule.num_steps - 1 - step  # the sampler runs reverse steps num_steps-1, ..., 0
    calls = 0

    def overwrite_one_position(module, inputs, output):
        nonlocal calls
        if calls == call_to_patch:
            output = output.clone()
            output[:, position] = hidden_b[call_to_patch][:, position]
        calls += 1
        return output

    handle = model.transformer.register_forward_hook(overwrite_one_position)
    try:
        with t.inference_mode():
            final_patched, *_ = sample(run_a)
    finally:
        handle.remove()
    return final_patched[:, read_position].eq(final_b[:, read_position])


if MAIN:
    tests.test_patch_across_steps(patch_across_steps)

# %%

def patching_study(model, run_a, run_b, schedule, *, remask="confidence", seed=0):
    # For every suffix position and reverse step: does one patch set the final token? Plus run A's reveal steps.
    reverse_steps = list(reversed(range(schedule.num_steps)))

    @t.inference_mode()
    def baseline(rows):
        generator = t.Generator(device=rows.device).manual_seed(seed)
        final, trace, *_ = conditional_diffusion_sample(model, rows, schedule, remask=remask, generator=generator)
        return final[:, 2:], trace

    suffix_a, trajectory = baseline(run_a)
    suffix_b, _ = baseline(run_b)
    same = suffix_a.eq(suffix_b)
    if same.any():
        raise ValueError(
            f"Unpatched A and B already agree at {same.sum().item()} of {same.numel()} suffix entries. "
            "Choose partner prefixes with different unpatched predictions before measuring flips."
        )

    flips, control_flips = {}, {}
    for position in range(2, 6):
        other_digit = [4, 5] if position < 4 else [2, 3]
        for step in reverse_steps:
            flips[position, step] = patch_across_steps(
                model, run_a, run_b, schedule, position=position, step=step, remask=remask, seed=seed
            ).cpu()
            control_flips[position, step] = patch_across_steps(
                model, run_a, run_b, schedule, position=other_digit[step % 2], step=step,
                read_position=position, remask=remask, seed=seed,
            ).cpu()
    visible = trajectory[:, :, 2:].ne(schedule.mask_token_id).cpu()  # (row, example, position)
    first_reveal = schedule.num_steps - 1 - visible.float().argmax(0)  # (example, position)
    # Was the token already visible in the input to reverse step s? (Row r of the trajectory is the state
    # after reverse step num_steps-1-r, which is the input to the next step.)
    visible_at_input = {s: visible[schedule.num_steps - 2 - s] for s in reverse_steps[1:]}
    # The decision step: the earliest reverse step at which one patch sets the final token.
    decision_step = t.stack([
        t.tensor(reverse_steps)[t.stack([flips[p, s] for s in reverse_steps]).float().argmax(0)]
        for p in range(2, 6)
    ], dim=1)  # (example, position)
    return {"steps": reverse_steps, "flips": flips, "control_flips": control_flips,
            "first_reveal": first_reveal, "visible_at_input": visible_at_input, "decision_step": decision_step}


def follows_rate(flips, position, steps):
    return [flips[position, step].float().mean().item() for step in steps]


if MAIN:
    if RUN_COPY_WARMUP:
        # Partner prefixes: both digits shifted by 5, so every answer position differs between the runs.
        run_b = ((heldout_tokens[:, :2] + 5) % 10)[:, [0, 1, 0, 0, 1, 1]]
        copier = utils.HandBuiltCopier(schedule.num_steps).to(device).eval()
        studies = {
            "your trained model": patching_study(main_model, heldout_tokens, run_b, schedule),
            "hand-built copier": patching_study(copier, heldout_tokens, run_b, schedule),
        }
        rows = []
        for name, study in studies.items():
            for position in range(2, 6):
                p = position - 2
                # Patches at steps 1 and later, where run A already showed this token in its input.
                shown_before = t.cat([study["flips"][position, s][study["visible_at_input"][s][:, p]]
                               for s in study["steps"][1:-1]])
                rows.append({
                    "model": name, "position": position,
                    "mean first reveal": study["first_reveal"][:, p].float().mean().item(),
                    "mean decision step": study["decision_step"][:, p].float().mean().item(),
                    "follows B, patched while visible": shown_before.float().mean().item() if len(shown_before) else float("nan"),
                    "follows B, other digit patched": t.stack(
                        [study["control_flips"][position, s] for s in study["steps"]]).float().mean().item(),
                })
        patch_table = pd.DataFrame(rows)
        print(patch_table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

        fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
        def rates(study, kind):  # (position, step): how often one patch sets the final digit
            return np.array([follows_rate(study[kind], position, study["steps"]) for position in range(2, 6)])

        trained = studies["your trained model"]
        panels = {name: rates(study, "flips") for name, study in studies.items()}
        panels["control: your model,\nother digit patched"] = rates(trained, "control_flips")
        for ax, (name, grid) in zip(axes, panels.items()):
            image = ax.imshow(grid, vmin=0, vmax=1, cmap="Blues", aspect="auto")
            study = studies.get(name, trained)
            for row in range(4):
                column = schedule.num_steps - 1 - study["first_reveal"][:, row].float().mean().item()
                ax.plot([column, column], [row - 0.4, row + 0.4], color="#dd8452", lw=4, label="first visible (mean)" if row == 0 else None)
            ax.set(title=name, xlabel="reverse step patched", xticks=range(6), xticklabels=study["steps"], yticks=range(4), yticklabels=[f"slot {p}" for p in range(2, 6)])
        axes[0].legend(fontsize=8, loc="lower left")
        fig.colorbar(image, ax=axes, label="final digit follows run B")
        fig.suptitle("When does one patch set the final digit? (step 0 has to work: it writes the answer)")
        plt.show()

# %%

if MAIN:
    if RUN_COPY_WARMUP:
        # Change these values, then run the cell again.
        play_a, play_b = 8, 1
        play_remask = "confidence"  # compare with "uniform"
        play_seed = 17
        play_target = t.tensor([[play_a, play_b, play_a, play_a, play_b, play_b]], device=device)
        play_generator = t.Generator(device=device).manual_seed(play_seed)
        with t.inference_mode():
            play_output, play_trajectory, play_entropy, _ = conditional_diffusion_sample(
                main_model,
                play_target,
                schedule,
                remask=play_remask,
                generator=play_generator,
            )
        for timestep, tokens in zip(timesteps, play_trajectory[:, 0].tolist()):
            print(f"after step {timestep}:", " ".join("_" if token == 10 else str(token) for token in tokens))
        print("target:", play_target[0].tolist())
        print("output:", play_output[0].tolist())

# %%

from tokenizers import Tokenizer

from part8_diffusion_language_models import text_data
from part8_diffusion_language_models import text_diffusion_tests as diffusion_checks
from part8_diffusion_language_models import text_model_tests as model_checks
from part8_diffusion_language_models import text_training_tests as training_checks
from part8_diffusion_language_models.text_data import CONTEXT_SLOTS, EOS_ID, MASK_ID, PAD_ID, TARGET_SLOTS
from part8_diffusion_language_models.tensor_plumbing import prepare_text_tensors

# Ready-made: hide eligible slots, draw one token per slot, and the entropy of each slot's distribution.
from part8_diffusion_language_models.text_diffusion_methods import categorical_tokens, entropy_from_probs, mask_targets

# %%

def clean_prediction_probs(logits: t.Tensor, mask_id: int, temperature: float):
    """Exclude MASK from the clean distribution; temperature zero is greedy."""
    if temperature < 0 or not 0 <= mask_id < logits.shape[-1]:
        raise ValueError("temperature must be nonnegative and MASK must be in the vocabulary")
    clean_logits = logits.clone()
    clean_logits[..., mask_id] = -t.inf
    if temperature == 0:
        return F.one_hot(clean_logits.argmax(-1), logits.shape[-1]).to(logits.dtype)
    return (clean_logits / temperature).softmax(-1)

def absorbing_reverse_probs(clean_probs: t.Tensor, current: t.Tensor,
                            p_t: float, p_s: float, mask_id: int):
    """Exact normalized reverse kernel: clean mass 1-p_s/p_t, MASK mass p_s/p_t."""
    if not 0 <= p_s <= p_t <= 1 or p_t == 0:
        raise ValueError("require 0 <= p_s <= p_t <= 1 and p_t > 0")
    if clean_probs.shape[:-1] != current.shape:
        raise ValueError("probability and token shapes disagree")
    reverse = clean_probs * (1 - p_s/p_t)
    reverse = reverse.clone()
    reverse[..., mask_id] = p_s/p_t
    point_mass = F.one_hot(current, clean_probs.shape[-1]).to(clean_probs.dtype)
    return t.where(current.eq(mask_id)[..., None], reverse, point_mass)

if MAIN:
    diffusion_checks.test_clean_distribution(clean_prediction_probs)

if MAIN:
    diffusion_checks.test_reverse_kernel_matches_bayes(absorbing_reverse_probs)

# %%

@t.no_grad()
def sample_text_diffusion(model_fn: Callable, conditioning: t.Tensor, eligible: t.Tensor,
                          mask_id: int, *, steps: int, sampler: str = "ancestral",
                          temperatures: tuple[float, float] = (1., 1.),
                          block_size: int | None = None, generator: t.Generator | None = None,
                          record_trace: bool = True):
    """Fill in all eligible slots in `steps` calls per block. model_fn(tokens, noise level) returns logits."""
    if steps < 1 or sampler not in {"ancestral", "confidence", "uniform"}:
        raise ValueError("choose positive steps and an explicit sampler")
    if eligible.shape != conditioning.shape or eligible.dtype != t.bool or conditioning.ndim != 2:
        raise ValueError("conditioning and boolean eligibility must be two-dimensional")
    if not t.equal(eligible, eligible[:1].expand_as(eligible)):
        raise ValueError("this teaching sampler uses the same fixed target slots for every row")
    positions = eligible[0].nonzero().flatten()
    if not len(positions) or min(temperatures) < 0:
        raise ValueError("need target slots and nonnegative temperatures")
    block_size = len(positions) if block_size is None else block_size
    if block_size < 1:
        raise ValueError("block size must be positive")
    tokens = conditioning.masked_fill(eligible, mask_id)
    states = [tokens.detach().clone()] if record_trace else []
    records = []
    for block, active in enumerate(positions.split(block_size)):
        for step in range(steps, 0, -1):
            p_t, p_s = step/steps, (step-1)/steps
            progress = (steps-step)/max(steps-1, 1)
            temperature = temperatures[0] + progress*(temperatures[1]-temperatures[0])
            logits = model_fn(tokens, p_t)
            probabilities = clean_prediction_probs(logits[:, active], mask_id, temperature)
            model_probabilities = clean_prediction_probs(logits[:, active], mask_id, 1.) if (sampler == "confidence" or record_trace) else None
            previous = tokens[:, active].clone()
            if sampler == "ancestral":
                reverse = absorbing_reverse_probs(probabilities, previous, p_t, p_s, mask_id)
                updated = categorical_tokens(reverse, generator=generator)
            else:
                proposed = categorical_tokens(probabilities, generator=generator)
                was_masked = previous.eq(mask_id)
                updated = t.where(was_masked, proposed, previous)
                if sampler == "confidence":
                    priority = model_probabilities.gather(-1, proposed[..., None]).squeeze(-1)
                else:
                    priority = t.rand(updated.shape, device=tokens.device, generator=generator)
                priority = priority.masked_fill(~was_masked, t.inf)
                count = int(len(active)*p_s)
                remasked = priority.argsort(dim=-1, stable=True)[:, :count]
                updated.scatter_(1, remasked, mask_id)
            tokens[:, active] = updated
            record = {"block": block, "p_t": p_t, "p_s": p_s, "temperature": temperature,
                      "model_calls": len(records)+1, "input_tokens": tokens.numel()}
            if record_trace:
                record.update(active_positions=active.detach().clone(),
                    entropy=entropy_from_probs(model_probabilities).detach().clone(),
                    masked_before=previous.eq(mask_id).detach().clone())
                states.append(tokens.detach().clone())
            records.append(record)
    return tokens, t.stack(states) if record_trace else None, records

if MAIN:
    diffusion_checks.test_diffusion_sampler_context_and_block_semantics(sample_text_diffusion)

if MAIN:
    diffusion_checks.test_sampler_temperature_schedule_and_seed(sample_text_diffusion)

if MAIN:
    diffusion_checks.test_remasking_never_uses_unsupervised_visible_token_logits(sample_text_diffusion)

if MAIN:
    diffusion_checks.test_confidence_and_entropy_survive_greedy_sampling(sample_text_diffusion)

# %%

if MAIN:
    def write_stories(windows, steps, sampler):
        # The first eight words of each window are given. Returns the finished windows.
        eligible = t.ones_like(windows, dtype=t.bool)
        eligible[:, :8] = False
        generator = t.Generator().manual_seed(0)
        words, _, records = sample_text_diffusion(lambda words, noise: story_model(words), windows, eligible, story.MASK, steps=steps,
            sampler=sampler, temperatures=(0.0, 0.0), generator=generator, record_trace=False)
        assert len(records) == steps
        return words
    
    
    def same_word_twice(words):
        # Of the 24 written slots, the share that repeats the word just before it.
        return (words[:, 8:] == words[:, 7:-1]).float().mean().item()
    
    
    for steps in (1, 2, 4, 24):
        print(f"{steps:>2} calls:", stories.text(write_stories(opening, steps, "confidence")[0]), "\n")
    
    call_counts = (1, 2, 4, 8, 12, 24)
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    for sampler, style, color in (("confidence", "o-", "#2a6f97"), ("uniform", "x--", "#dd8452")):
        repeats = [same_word_twice(write_stories(windows, steps, sampler)) for steps in call_counts]
        ax.plot(call_counts, repeats, style, color=color, label=sampler)
        print(f"{sampler:<11}", "  ".join(f"{steps} calls: {share:.1%}" for steps, share in zip(call_counts, repeats)))
    print(f"real stories {same_word_twice(windows):.1%}")
    ax.axhline(same_word_twice(windows), ls=":", color="black", label="real stories")
    ax.set(xlabel="calls for 24 blanks", ylabel="share of words that repeat\nthe word before", title="What fewer calls cost: 200 stories")
    ax.legend()
    plt.show()

# %%

class TextAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ValueError('width must be divisible by heads')
        self.heads = heads
        self.qkv = nn.Linear(width, 3*width)
        self.output = nn.Linear(width, width)

    def forward(self, hidden, valid, *, causal: bool, cache=None):
        batch, length, width = hidden.shape
        q, k, v = self.qkv(hidden).reshape(batch,length,3,self.heads,width//self.heads).permute(2,0,3,1,4)
        past = 0 if cache is None else cache[0].shape[-2]
        if cache is not None:
            if not causal:
                raise ValueError('a bidirectional pass cannot append to a stale KV cache')
            k = t.cat((cache[0],k),dim=-2)
            v = t.cat((cache[1],v),dim=-2)
        if valid.dtype != t.bool or valid.shape != (batch,past+length):
            raise ValueError('valid must describe every existing and current key')
        mask = valid[:,None,None,:]
        if causal:
            query_position = past+t.arange(length,device=hidden.device)
            key_position = t.arange(past+length,device=hidden.device)
            mask = mask & (key_position[None,:] <= query_position[:,None])[None,None]
        attended = F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.)
        out = attended.transpose(1,2).reshape(batch,length,width)
        return self.output(out), (k,v)

if MAIN:
    model_checks.test_attention_value_and_gradient(TextAttention)

# %%

class TextBlock(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm_attention = nn.LayerNorm(width)
        self.attention = TextAttention(width,heads)
        self.norm_mlp = nn.LayerNorm(width)
        self.up = nn.Linear(width,4*width)
        self.down = nn.Linear(4*width,width)

    def forward(self, hidden, valid, *, causal: bool, cache=None):
        attention, new_cache = self.attention(self.norm_attention(hidden),valid,causal=causal,cache=cache)
        hidden = hidden+attention
        hidden = hidden+self.down(F.gelu(self.up(self.norm_mlp(hidden))))
        return hidden,new_cache

class TextTransformer(nn.Module):
    def __init__(self, vocabulary: int, *, width: int = 96, heads: int = 4,
                 layers: int = 3, max_length: int = 64):
        super().__init__()
        self.token_embedding = nn.Embedding(vocabulary,width)
        self.position_embedding = nn.Embedding(max_length,width)
        self.blocks = nn.ModuleList([TextBlock(width,heads) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(width)
        self.unembed = nn.Linear(width,vocabulary)

    def forward(self, tokens, valid, *, causal: bool, cache=None):
        if cache is not None and (not causal or len(cache) != len(self.blocks)):
            raise ValueError('only a complete causal cache can be extended')
        past = 0 if cache is None else cache[0][0].shape[-2]
        if past+tokens.shape[1] > self.position_embedding.num_embeddings:
            raise ValueError('context exceeds the declared positional budget')
        positions = t.arange(past,past+tokens.shape[1],device=tokens.device)
        hidden = self.token_embedding(tokens)+self.position_embedding(positions)
        new_cache = []
        for i,block in enumerate(self.blocks):
            hidden,entry = block(hidden,valid,causal=causal,cache=None if cache is None else cache[i])
            new_cache.append(entry)
        return self.unembed(self.final_norm(hidden)), new_cache if causal else None

# %%

if MAIN:
    yours = TextTransformer(len(stories.vocabulary), width=128, heads=4, layers=4, max_length=story.SLOTS)
    yours.load_state_dict({key: value.float() for key, value in stories.weights["seed 0"].items()})
    yours.eval()
    
    def through_your_transformer(words, causal=False):
        return yours(words, t.ones_like(words, dtype=t.bool), causal=causal)[0]
    
    with t.no_grad():
        difference = (through_your_transformer(windows) - story_model(windows)).abs().max().item()
    print(f"largest difference between the scores of the two models: {difference:.5f}\n")
    print("your Transformer:        ", stories.text(fill_blanks(through_your_transformer, opening)[0][0]))
    print("\nthe same, but left to right:", stories.text(fill_blanks(lambda words: through_your_transformer(words, causal=True), opening)[0][0]))

# %%

def finite_diffusion_loss(logits: t.Tensor, clean: t.Tensor, corrupted: t.Tensor,
                          eligible: t.Tensor, steps: t.Tensor, total_steps: int,
                          mask_id: int):
    """Cross-entropy on the hidden slots, weighted by T/k and averaged over all eligible slots."""
    scores = logits.clone()
    scores[..., mask_id] = -t.inf  # MASK isn't a word
    surprise = F.cross_entropy(scores.transpose(1, 2), clean, reduction="none")
    hidden = eligible & (corrupted == mask_id)
    weighted = t.where(hidden, surprise, 0.0) * (total_steps / steps)[:, None]
    return (weighted.sum(-1) / eligible.sum(-1)).mean()

if MAIN:
    diffusion_checks.test_finite_loss_exact_bound_and_gradient(finite_diffusion_loss)

if MAIN:
    diffusion_checks.test_finite_loss_zero_masks_and_denominator(finite_diffusion_loss)

# %%

import gzip

if MAIN:
    from part8_diffusion_language_models import text_plotting

def read_split(directory, split):
    return json.loads((directory / f"{split}.json").read_text())

if MAIN:
    if RUN_TEXT_STUDY:
        data_directory = Path(os.environ.get("ARENA_DIFFUSION_DATA_DIRECTORY", str(output_dir / "data")))
        if not (data_directory / "provenance.json").exists():
            text_data.build_text_data(data_directory)
        tokenizer = Tokenizer.from_file(str(data_directory / "tokenizer.json"))
        train_rows = read_split(data_directory, "train")
        development_rows = read_split(data_directory, "development")
        # The final questions stay on disk until the checkpoints are chosen.
        training = prepare_text_tensors(train_rows, device=device)
        development = prepare_text_tensors(development_rows, device=device)
        print("training questions per task:", {task: sum(r["task"] == task for r in train_rows) for task in ("parentheses", "arithmetic", "qa", "story")})
        for task in ("parentheses", "arithmetic", "qa", "story"):
            row = next(r for r in train_rows if r["task"] == task)
            pieces = [tokenizer.id_to_token(i).replace("Ġ", "·") for i in row["target_ids"]]
            end = pieces.index("[PAD]") + 1 if "[PAD]" in pieces else 24
            print(f"\n{task}\n  question: {row['prompt']}\n  answer:   {' | '.join(pieces[:end])}{' ...' if end < 24 else ''}")

        diffusion_configs = [dict(name=f"{sampler}-{steps}-greedy", sampler=sampler, steps=steps,
            temperatures=[0.,0.], block_size=None)
            for sampler in ("ancestral","uniform","confidence") for steps in (1,4,8,16)]
        diffusion_configs += [dict(name="confidence-16-annealed", sampler="confidence", steps=16,
            temperatures=[1.,.2], block_size=None),
            dict(name="confidence-16-warm", sampler="confidence", steps=16, temperatures=[.8,.8], block_size=None)]
        diffusion_configs += [dict(name=f"confidence-block{width}-4", sampler="confidence", steps=4,
            temperatures=[0.,0.], block_size=width) for width in (4,8)]
        ar_configs = [dict(name="ar-greedy", temperatures=[0.,0.]),dict(name="ar-warm", temperatures=[.8,.8])]
        study = {"seeds":[0,1,2],"updates":12000,"development_every":1000,
            "batch_size":32,"width":64,"layers":2,"heads":4,"vocabulary":768,"max_length":64,
            "learning_rate":.002,"weight_decay":.01,"gradient_clip":1.,"training_diffusion_steps":16,
            "checkpoint_rule":"earliest minimum of each kind's own fixed development objective",
            "sensitivity_checkpoint":"final update, regardless of development or final quality",
            "primary_diffusion":"ancestral-16-greedy","primary_ar":"ar-greedy",
            "diffusion_configs":diffusion_configs,"ar_configs":ar_configs,
            "modes":["diffusion","diffusion-shuffled","autoregressive","autoregressive-shuffled"],
            "untrained_baselines":["diffusion","autoregressive"],
            "final_examples_per_task":128,"trace_selection":"first two final IDs in source order per task",
            "generation_seed":1000,"timing_seed":990}

# %%

def permute_targets_within_task(sequence, eligible, task_ids, *, generator):
    """Shuffle whole answers among the questions of the same task."""
    if not t.equal(eligible,eligible[:1].expand_as(eligible)):
        raise ValueError('matched controls require identical fixed target slots')
    permutation = t.arange(len(sequence),device=sequence.device)
    for task in task_ids.unique(sorted=True):
        indices = task_ids.eq(task).nonzero().flatten()
        permutation[indices] = indices[t.randperm(len(indices),device=sequence.device,generator=generator)]
    result = t.where(eligible,sequence[permutation],sequence)
    return result,permutation


if MAIN:
    training_checks.test_shuffle_preserves_context_and_task_marginals(permute_targets_within_task)

# %%

from part8_diffusion_language_models.text_model import autoregressive_target_loss, sample_autoregressive
from part8_diffusion_language_models.text_training import fit_text_model  # AdamW, 8 questions of each task per batch

def make_text_model():
    return TextTransformer(768, width=64, heads=4, layers=2, max_length=64)

if MAIN:
    if RUN_TEXT_STUDY:
        text_fits = []
        selected_checkpoints = []
        t.cuda.reset_peak_memory_stats()
        for training_seed in study["seeds"]:
            for kind, shuffled in (("diffusion",False),("diffusion",True),("autoregressive",False),("autoregressive",True)):
                label = kind + ("-shuffled" if shuffled else "")
                fit_directory = output_dir / "weights" / f"seed{training_seed}-{label}"
                fit_directory.mkdir(parents=True, exist_ok=False)
                print(f"seed {training_seed}: training {label}", flush=True)
                def save_checkpoint(step, current_model, history):
                    t.save(current_model.state_dict(), fit_directory / f"checkpoint-{step}.pt")
                trained_model, fit = fit_text_model(make_text_model, training, development,
                    kind=kind, shuffled=shuffled, seed=training_seed, mask_id=MASK_ID,
                    total_steps=16, diffusion_loss=finite_diffusion_loss, permute=permute_targets_within_task,
                    updates=study["updates"], batch_size=32, learning_rate=.002,
                    weight_decay=.01, development_every=1000, checkpoint_callback=save_checkpoint)
                selected_path = fit_directory / "selected.pt"
                t.save(trained_model.state_dict(), selected_path)
                (fit_directory / "fit.json").write_text(json.dumps(fit,indent=2)+"\n")
                text_fits.append(fit)
                selected_checkpoints.append({"seed":training_seed,"label":label,"selected_step":fit["selected_step"]})
                del trained_model
            same_seed = [f for f in text_fits if f["seed"]==training_seed]
            # A matched comparison: the four conditions of one seed start from the same weights and minibatches.
            assert len({f["initial_parameters_sha256"] for f in same_seed}) == 1
            assert len({f["batch_indices_sha256"] for f in same_seed}) == 1
        text_plotting.plot_training(text_fits, assets_dir)
        selection_summary = pd.DataFrame([
            {"model": label,
             "checkpoint kept (seeds 0, 1, 2)": [f["selected_step"] for f in text_fits if f["kind"] + ("-shuffled" if f["shuffled"] else "") == label],
             "development loss at the end (mean)": statistics.mean(
                 f["history"][-1]["development_objective"] for f in text_fits
                 if f["kind"] + ("-shuffled" if f["shuffled"] else "") == label)}
            for label in study["modes"]])
        print(selection_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# %%

from part8_diffusion_language_models import text_evaluation
from part8_diffusion_language_models.text_evaluation import measure_generation_latency, model_inputs_from_context


def generate_text_examples(model, rows, tokenizer, **options):
    # The questions go in without their answers. Your sampler writes, and every answer is scored, malformed ones too.
    return text_evaluation.generate_text_examples(model, rows, tokenizer, diffusion_sampler=sample_text_diffusion, **options)


def load_own_text_weights(seed, label, checkpoint):
    kind = label.removesuffix("-shuffled")
    with t.random.fork_rng(devices=[device.index or 0] if device.type=="cuda" else []):
        t.manual_seed(seed)
        model = make_text_model().to(device)
    if checkpoint != "untrained":
        directory = output_dir / "weights" / f"seed{seed}-{label}"
        name = "selected.pt" if checkpoint=="selected" else "checkpoint-12000.pt"
        model.load_state_dict(t.load(directory/name, weights_only=True, map_location=device))
    return model.eval()

if MAIN:
    if RUN_TEXT_STUDY:
        # Only now, with every checkpoint chosen, do we read the final questions.
        final_rows = read_split(data_directory, "final")
        assert not ({r["id"] for r in final_rows} & {r["id"] for r in train_rows+development_rows}), "Final IDs must be disjoint."
        trace_ids = [row["id"] for task in ("parentheses","arithmetic","qa","story")
            for row in [r for r in final_rows if r["task"]==task][:2]]
        text_results = []
        generation_directory = output_dir / "generations"
        generation_directory.mkdir(exist_ok=False)
        for seed in study["seeds"]:
            for label in study["modes"]:
                kind = label.removesuffix("-shuffled")
                for checkpoint in ("selected","endpoint"):
                    model = load_own_text_weights(seed,label,checkpoint)
                    configs = diffusion_configs if kind=="diffusion" else ar_configs
                    if checkpoint=="endpoint":
                        configs = [c for c in configs if c["name"] in {"ancestral-16-greedy","ar-greedy"}]
                    for config in configs:
                        result = generate_text_examples(model,final_rows,tokenizer,kind=kind,seed=1000,
                            sampler=config.get("sampler","ancestral"),steps=config.get("steps",16),
                            temperatures=tuple(config["temperatures"]),block_size=config.get("block_size"),
                            batch_size=32,trace_ids=trace_ids)
                        record = {"seed":seed,"label":label,"kind":kind,"shuffled":label.endswith("-shuffled"),
                            "checkpoint":checkpoint,"config":config,"result":result}
                        text_results.append(record)
                        (generation_directory / f"{seed}-{label}-{checkpoint}-{config['name']}.json").write_text(json.dumps(record)+"\n")
                    del model
            for kind in study["untrained_baselines"]:
                model = load_own_text_weights(seed,kind,"untrained")
                config = next(c for c in (diffusion_configs if kind=="diffusion" else ar_configs)
                              if c["name"] in {"ancestral-16-greedy","ar-greedy"})
                result = generate_text_examples(model,final_rows,tokenizer,kind=kind,seed=1000,
                    sampler=config.get("sampler","ancestral"),steps=config.get("steps",16),temperatures=(0.,0.),trace_ids=trace_ids)
                record = {"seed":seed,"label":kind,"kind":kind,"shuffled":False,"checkpoint":"untrained","config":config,"result":result}
                text_results.append(record)
                (generation_directory / f"{seed}-{kind}-untrained-{config['name']}.json").write_text(json.dumps(record)+"\n")
                del model
        text_plotting.plot_task_quality(text_results,assets_dir)
        text_plotting.plot_budget_quality(text_results,assets_dir)
        text_plotting.plot_temperature_blocks(text_results,assets_dir)
        text_plotting.plot_generation_gallery(final_rows,text_results,assets_dir,task="arithmetic",count=3,
            name="diffusion_text_arithmetic_gallery.png")

if MAIN:
    if RUN_TEXT_STUDY:
        # The headline numbers, computed from your own generations: selected checkpoints, greedy decoding.
        headline_rows = text_plotting.baseline_rows(text_results)
        headline = {
            task: {
                label: [text_plotting.metric(r["result"], task) for r in headline_rows if r["label"] == label]
                for label in ("diffusion", "diffusion-shuffled", "autoregressive", "autoregressive-shuffled")
            }
            for task in text_plotting.TASKS
        }
        print(f"{'task':<12}" + "".join(f"{label:>26}" for label in headline["arithmetic"]))
        for task, by_label in headline.items():
            cells = [f"{statistics.mean(v):.1%} " + "(" + ", ".join(f"{x:.0%}" for x in v) + ")" for v in by_label.values()]
            print(f"{task:<12}" + "".join(f"{c:>26}" for c in cells))

        first_color = statistics.fmean(next(iter(row["facts"].values())) == row["answer"] for row in final_rows if row["task"] == "qa")
        print(f"\nqa without a model: one of the three colors at random {1/3:.1%}, always the first color {first_color:.1%}")

        # Diffusion minus AR on the same questions: average over the three seeds first, then resample the 128 questions.
        def right(label, task):
            field = "grammar_valid" if task == "parentheses" else "exact_answer"
            runs = [{row["id"]: float(row[field]) for row in r["result"]["rows"] if row["task"] == task} for r in headline_rows if r["label"] == label]
            return np.array([[run[row["id"]] for row in final_rows if row["task"] == task] for run in runs]).mean(0)

        print("\ndiffusion minus AR, in percentage points, with a 95% interval over questions")
        draw = np.random.default_rng(0).integers(0, 128, (10_000, 128))
        for task in text_plotting.TASKS:
            gap = 100 * (right("diffusion", task) - right("autoregressive", task))
            low, high = np.percentile(gap[draw].mean(1), [2.5, 97.5])
            print(f"{task:<12}{gap.mean():+6.1f}   [{low:+.1f}, {high:+.1f}]")

# %%

if MAIN:
    if RUN_TEXT_STUDY:
        fixed_qa_id = next(r["id"] for r in final_rows if r["task"]=="qa")
        def primary_trace(label, example_id):
            run = next(r for r in text_results if r["seed"]==0 and r["label"]==label
                and r["checkpoint"]=="selected" and r["config"]["name"]=="ancestral-16-greedy")
            return next(r for r in run["result"]["traces"] if r["id"]==example_id)
        qa_trace = primary_trace("diffusion",fixed_qa_id)
        qa_control_trace = primary_trace("diffusion-shuffled",fixed_qa_id)
        print("Input:",qa_trace["prompt"])
        print("Reference:",next(r["answer"] for r in final_rows if r["id"]==fixed_qa_id))
        text_plotting.plot_trajectory_pair(qa_trace,qa_control_trace,tokenizer,assets_dir)
        text_plotting.plot_commitment(qa_trace,qa_control_trace,assets_dir)
        text_plotting.plot_generation_gallery(final_rows,text_results,assets_dir)

# %%

if MAIN:
    if RUN_TEXT_STUDY:
        timing_rows = [row for task in ("parentheses","arithmetic","qa","story")
            for row in [r for r in final_rows if r["task"]==task][:8]]
        timing_context,timing_conditioning,timing_valid,timing_eligible = model_inputs_from_context(timing_rows,device)
        text_timings = []
        for seed in study["seeds"]:
            for label in study["modes"]:
                kind = label.removesuffix("-shuffled")
                model = load_own_text_weights(seed,label,"selected")
                configs = [c for c in (diffusion_configs if kind=="diffusion" else ar_configs)
                    if c["temperatures"]==[0.,0.] and c.get("block_size") is None]
                for config in configs:
                    def generate_for_timing():
                        generator = t.Generator(device=device).manual_seed(990)
                        if kind=="autoregressive":
                            tokens,lengths,records = sample_autoregressive(model,timing_context,timing_valid[:,:CONTEXT_SLOTS],
                                output_length=TARGET_SLOTS,mask_id=MASK_ID,eos_id=EOS_ID,pad_id=PAD_ID,
                                temperature=0.,use_cache=True,generator=generator,record_trace=False)
                        else:
                            def model_fn(tokens,p):return model(tokens,timing_valid,causal=False)[0]
                            full,states,records = sample_text_diffusion(model_fn,timing_conditioning,timing_eligible,MASK_ID,
                                steps=config["steps"],sampler=config["sampler"],temperatures=(0.,0.),
                                generator=generator,record_trace=False)
                            tokens = full[:,CONTEXT_SLOTS:]
                        return tokens,records
                    measurement = measure_generation_latency(generate_for_timing,device=device,warmups=2,repeats=5)
                    text_timings.append({"seed":seed,"label":label,"config":config["name"],"measurement":measurement})
                del model
        ar_ms = [1000 * r["measurement"]["median_seconds"] for r in text_timings
                 if r["label"] == "autoregressive"]
        diffusion_ms = [1000 * r["measurement"]["median_seconds"] for r in text_timings
                        if r["label"] == "diffusion" and r["measurement"]["forward_calls"] == 16]
        assert len(ar_ms) == 3 and len(diffusion_ms) == 9
        print(f"Matched models, batch of 32. Fastest cached AR median: {min(ar_ms):.2f} ms.")
        print(f"Slowest 16-call diffusion median: {max(diffusion_ms):.2f} ms.")
        print("Did every 16-call median beat every cached AR median?", max(diffusion_ms) < min(ar_ms))
        text_plotting.plot_cost_quality(text_results,text_timings,assets_dir)

# %%

if MAIN:
    if RUN_TEXT_STUDY:
        play_color = "blue"  # choose a different color from Ada's original red
        play_facts = {"Ada":"red","Ben":"green","Cleo":"gold"}
        play_examples = []
        for index,color in enumerate(("red",play_color)):
            facts = {**play_facts,"Ada":color}
            question = " ".join(f"{person} has {value}." for person,value in facts.items()) + " What color does Ada have?"
            play_examples.append({"id":f"play-qa-{index}","split":"play","task":"qa", "prompt":question,
                "answer":color,"facts":facts,"query":"Ada"})
        encoded_play = text_data.encode_examples({"play":play_examples},{"play":[]},tokenizer)["play"]
        play_results = []
        for label in ("diffusion","diffusion-shuffled","autoregressive"):
            kind = label.removesuffix("-shuffled")
            model = load_own_text_weights(0,label,"selected")
            result = generate_text_examples(model,encoded_play,tokenizer,kind=kind,sampler="ancestral",steps=16,
                temperatures=(0.,0.),trace_ids=[r["id"] for r in encoded_play])
            play_results.append({"play":"fact edit","label":label,"result":result})
            del model
        for r in play_results:
            print(f"{r['label']:<20}", "  ".join(f"Ada has {encoded_play[i]['answer']}: {outcome['text']!r}" for i, outcome in enumerate(r["result"]["rows"])))

# %%

if MAIN:
    if RUN_TEXT_STUDY:
        play_steps = 4
        play_sampler = "confidence"  # also ancestral / uniform
        play_temperatures = (1.,.2)
        play_block_size = 8  # None means all 24 target slots together
        play_input = [next(r for r in development_rows if r["task"]=="arithmetic")]
        schedule_results = []
        for label in ("diffusion","diffusion-shuffled"):
            model = load_own_text_weights(0,label,"selected")
            result = generate_text_examples(model,play_input,tokenizer,kind="diffusion",seed=17,sampler=play_sampler,
                steps=play_steps,temperatures=play_temperatures,block_size=play_block_size,trace_ids=[play_input[0]["id"]])
            schedule_results.append(result)
            play_results.append({"play":"schedule edit","label":label,"result":result})
            print(label, "input",play_input[0]["prompt"],"output",result["rows"][0]["text"],
                "correct",result["rows"][0]["exact_answer"],"calls",result["total_batch_forward_calls"])
            del model
        text_plotting.plot_trajectory_pair(schedule_results[0]["traces"][0],schedule_results[1]["traces"][0],
            tokenizer,assets_dir,name="diffusion_text_schedule_play.png")

# %%

my_answers = {
    "Q1": "",  # "left", "middle" or "right"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # "a" to "e"
    "Q4": "",  # "a" to "e"
    "Q5": "",  # "a" to "e"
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
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Word("middle", points=2, choices=("left", "middle", "right")),
        "Q2": Interval("e", points=3),
        "Q3": Interval("b", points=3),
        "Q4": Interval("a", points=4),
        "Q5": Interval("c", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    if RUN_COPY_WARMUP:
        t.manual_seed(3)
        seed3_model = TinyConditionalDiffusionLM().to(device)
        train_tiny_diffusion_model(seed3_model, train_tokens, schedule, seed=3)
        with t.inference_mode():
            for steps in (6, 3, 1):
                one_schedule = linear_mask_schedule(steps, mask_token_id=10, min_mask_prob=0.25 if steps > 1 else 1.0)
                sampled, *_ = conditional_diffusion_sample(seed3_model, heldout_tokens, one_schedule)
                print(f"seed 3, {steps} reverse steps: exact match {sampled.eq(heldout_tokens).all(1).float().mean().item():.2f}")

# %%

if MAIN:
    both_ends = story.keep_only(windows, [*range(0, 8), *range(24, 32)])
    lines_q1 = {name: fill_blanks(m, both_ends)[1].float().mean(0) + 1 for name, m in (("the model", story_model), ("second seed", stories.model("seed 1")), ("twin trained on shuffled words", twin))}
    groups = {"left": range(8, 11), "middle": range(14, 18), "right": range(21, 24)}
    for name, line in lines_q1.items():
        print(f"Q1 {name:<31}", "  ".join(f"{group}: step {line[list(slots)].mean():.1f}" for group, slots in groups.items()))
    q1_last = max(groups, key=lambda group: lines_q1["the model"][list(groups[group])].mean().item())
    assert q1_last == quiz.questions["Q1"].key, "Q1 key has drifted"

    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.axvspan(-0.5, 7.5, color="#eeeeee", label="known words")
    ax.axvspan(23.5, 31.5, color="#eeeeee")
    for (name, line), color in zip(lines_q1.items(), ("#2a6f97", "#8ab6cf", "#dd8452")):
        ax.plot(range(8, 24), line[8:24], "o-", color=color, label=name)
    ax.set(xlabel="slot in the window", ylabel="average step (1 = first)", title="Q1: known words at both ends")
    ax.invert_yaxis()
    ax.legend(fontsize=8)
    plt.show()

# %%

def letter(value: float, edges: list[float]) -> str:
    """Which of five intervals a-e a value falls in, for four ascending edges."""
    return "abcde"[sum(value >= edge for edge in edges)]


EDGES_Q2 = [0.5, 0.8, 0.95, 1.0]
EDGES_Q3 = [0.5, 3.0, 10.0, 20.0]  # percentage points
EDGES_Q4 = [0.02, 0.10, 0.30, 0.60]
EDGES_Q5 = [0.5, 0.9, 2.0, 3.0]

if MAIN:
    if RUN_COPY_WARMUP:
        with t.inference_mode():
            schedule_3 = linear_mask_schedule(3, mask_token_id=10, min_mask_prob=0.25, max_mask_prob=1.0)
            q2_output, *_ = conditional_diffusion_sample(main_model, heldout_tokens, schedule_3)
            q2 = q2_output.eq(heldout_tokens).all(1).sum().item() / len(heldout_tokens)
            q2_one_step, *_ = conditional_diffusion_sample(
                main_model, heldout_tokens, linear_mask_schedule(1, mask_token_id=10, min_mask_prob=1.0)
            )
        # 100 copies of the 20 pairs, each with its own random slots, so that the average hardly depends on the seed.
        many_a, many_b = heldout_tokens.repeat(100, 1), run_b.repeat(100, 1)
        q5_by_slot = {
            "copier, confidence": patching_study(copier, heldout_tokens, run_b, schedule),
            "copier, uniform": patching_study(copier, many_a, many_b, schedule, remask="uniform"),
            "your trained model, uniform": patching_study(main_model, many_a, many_b, schedule, remask="uniform"),
        }
        q5_by_slot = {name: result["decision_step"].float().mean(0).tolist() for name, result in q5_by_slot.items()}
        q5 = q5_by_slot["copier, uniform"][3]
        print(f"Q2: exact match with 3 reverse steps: {q2:.2f}  (with 1 step: "
              f"{q2_one_step.eq(heldout_tokens).all(1).float().mean().item():.2f})")
        print("Q5: mean decision step of slots 2 to 5")
        for name, steps in q5_by_slot.items():
            print(f"    {name:<28}", "  ".join(f"{step:.2f}" for step in steps))
        assert letter(q2, EDGES_Q2) == quiz.questions["Q2"].key, "Q2 key has drifted"
        assert letter(q5, EDGES_Q5) == quiz.questions["Q5"].key, "Q5 key has drifted"

    if RUN_TEXT_STUDY:
        arithmetic_rows = [r for r in final_rows if r["task"] == "arithmetic"]
        quiz_pairs = random.Random(7).sample([(a, b) for a in range(50, 100) for b in range(50, 100)], 128)
        quiz_sums = text_data.encode_examples({"quiz": [
            {"id": f"quiz-sum-{i}", "split": "quiz", "task": "arithmetic", "prompt": f"add {a} + {b} =",
             "answer": str(a + b), "operands": [a, b]} for i, (a, b) in enumerate(quiz_pairs)
        ]}, {"quiz": []}, tokenizer)["quiz"]
        q3_runs = {label: [] for label in "ABC"}
        q4_runs = []
        for seed in study["seeds"]:
            model = load_own_text_weights(seed, "diffusion", "selected")
            for label, width in zip("ABC", (4, 8, None)):
                result = generate_text_examples(model, arithmetic_rows, tokenizer, kind="diffusion", seed=1000,
                    sampler="confidence", steps=8, temperatures=(0., 0.), block_size=width, batch_size=32)
                q3_runs[label].append(text_plotting.metric(result, "arithmetic"))
            result = generate_text_examples(model, quiz_sums, tokenizer, kind="diffusion", seed=1000,
                sampler="ancestral", steps=16, temperatures=(0., 0.), batch_size=32)
            q4_runs.append(text_plotting.metric(result, "arithmetic"))
            if seed == 0:
                q4_examples = [(quiz_sums[i]["prompt"], row["text"]) for i, row in enumerate(result["rows"][:5])]
            del model
        q3 = {label: statistics.mean(values) for label, values in q3_runs.items()}
        q4 = statistics.mean(q4_runs)
        for label, width in zip("ABC", ("4", "8", "24")):
            print(f"Q3 {label}: width {width:>2}, 8 steps per block, seeds 0, 1, 2: "
                  f"{[f'{x:.1%}' for x in q3_runs[label]]}  mean {q3[label]:.1%}")
        print(f"Q4: numbers 50 to 99, seeds 0, 1, 2: {[f'{x:.1%}' for x in q4_runs]}  mean {q4:.1%}")
        for prompt, text in q4_examples:
            print(f"    {prompt} -> {text!r}")
        gap_pp = 100 * (max(q3.values()) - min(q3.values()))
        print(f"Q3 gap between the best and the worst width: {gap_pp:.2f} points")
        assert letter(gap_pp, EDGES_Q3) == quiz.questions["Q3"].key, "Q3 key has drifted"
        assert letter(q4, EDGES_Q4) == quiz.questions["Q4"].key, "Q4 key has drifted"
    if RUN_COPY_WARMUP and RUN_TEXT_STUDY:
        print("The key matches these runs.")
    elif RUN_COPY_WARMUP:
        print("Q2 and Q5 match the key. Q3 and Q4 need the training of Part 4 and were not checked.")
    elif RUN_TEXT_STUDY:
        print("Q3 and Q4 match the key. Q2 and Q5 need the copy model and were not checked.")
    else:
        print("Q2 to Q5 did not run. Their key was not checked.")

if MAIN:
    if RUN_COPY_WARMUP or RUN_TEXT_STUDY:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        bars = {}
        if RUN_COPY_WARMUP:
            bars["Q2\n3 steps"] = q2
        if RUN_TEXT_STUDY:
            bars.update({"Q3 A\nwidth 4": q3["A"], "Q3 B\nwidth 8": q3["B"], "Q3 C\nwidth 24": q3["C"], "Q4\n3-digit sums": q4})
        axes[0].bar(list(bars), list(bars.values()), color="#2a6f97")
        axes[0].set(title="Accuracy in the quiz runs", ylabel="share exactly right", ylim=(0, 1.05))
        if RUN_COPY_WARMUP:
            for i, (name, steps) in enumerate(q5_by_slot.items()):
                axes[1].bar(np.arange(2, 6) + 0.27 * (i - 1), steps, 0.27, color=("#a8d5ba", "#55a868", "#c44e52")[i], label=name)
            axes[1].legend(frameon=False)
        axes[1].set(title="Q5: when is each slot decided?", xlabel="slot", xticks=range(2, 6), ylabel="mean decision step\n(0 = the last step)", ylim=(0, 5.2))
        plt.show()

# %%

if MAIN:
    if RUN_TEXT_STUDY:
        play_story_index = 0
        play_story_temperature = .8
        story_play_input = [[r for r in development_rows if r["task"]=="story"][play_story_index]]
        story_play_rows = []
        for label in study["modes"]:
            kind = label.removesuffix("-shuffled")
            model = load_own_text_weights(0,label,"selected")
            result = generate_text_examples(model,story_play_input,tokenizer,kind=kind,seed=19,sampler="ancestral",steps=16,
                temperatures=(play_story_temperature,play_story_temperature),trace_ids=[story_play_input[0]["id"]])
            play_results.append({"play":"story continuation","label":label,"result":result})
            story_play_rows.append({"model":label,"generated continuation":result["rows"][0]["text"]})
            del model
        print("beginning:   ",story_play_input[0]["prompt"])
        print("real story:  ",story_play_input[0]["reference_continuation"])
        for row in story_play_rows:
            print(f"{row['model']}: {row['generated continuation']!r}")

# %%
