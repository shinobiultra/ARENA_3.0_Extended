"""How `story_models.pt` was made. You don't need to run this: the weights come with the lesson.

    python train_story_models.py OUTPUT_FILE

It takes about 20 minutes and 3 GB on a GPU. It trains three small masked diffusion models on TinyStories: two with
different random seeds, and a twin that sees the same windows with the same slots hidden, but with the words shuffled.
"""

from __future__ import annotations

import collections
import math
import re
import sys
import unicodedata

import numpy as np
import torch as t
import torch.nn.functional as F
from torch import nn

from story import MASK, SLOTS, UNKNOWN, StoryModel

VOCABULARY, LEVELS = 2048, 32
RECIPE = {"width": 128, "layers": 4, "updates": 14_000, "batch": 384}


def words_of(text: str) -> list[str]:
    """Words and punctuation marks, one by one."""
    text = unicodedata.normalize("NFKC", text)
    for fancy, plain in (("“", '"'), ("”", '"'), ("’", "'"), ("‘", "'")):
        text = text.replace(fancy, plain)
    return re.findall(r"[A-Za-z]+(?:'[a-z]+)?|\.\.\.|[^\sA-Za-z]", text)


def read_stories() -> list[list[str]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from text_data import DATASET_ID, DATASET_REVISION, SOURCE_FILES

    file = hf_hub_download(DATASET_ID, repo_type="dataset", revision=DATASET_REVISION, filename=SOURCE_FILES["validation"][0])
    seen, stories = set(), []
    for text in pq.read_table(file)["text"].to_pylist():
        words = words_of(text)
        if len(words) >= 40 and " ".join(words) not in seen:
            seen.add(" ".join(words))
            stories.append(words)
    return stories


def clean_starts(numbers: np.ndarray) -> np.ndarray:
    """Where a window of 32 words can start without a rare word or the end of a story in it."""
    broken = np.concatenate([[0], np.cumsum(numbers == UNKNOWN)])
    return np.nonzero(broken[SLOTS:] - broken[:-SLOTS] == 0)[0]


def train(text: t.Tensor, starts: t.Tensor, seed: int, shuffle: bool, width: int, layers: int, updates: int, batch: int) -> StoryModel:
    device = text.device
    t.manual_seed(seed)
    model = StoryModel(VOCABULARY, width, layers).to(device)
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
    forward = t.compile(model) if device.type == "cuda" else model
    optimizer = t.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05, fused=device.type == "cuda")
    # Windows and hidden slots have their own random numbers, so the twin gets the same ones as the model.
    draw = t.Generator(device).manual_seed(1000 + seed)
    shuffling = t.Generator(device).manual_seed(2000 + seed)
    progress = 0.0
    for update in range(1, updates + 1):
        if update % 20 == 1:
            progress = update / updates
        for group in optimizer.param_groups:
            group["lr"] = 2e-3 * min(1, update / 300) * (0.5 + 0.5 * math.cos(math.pi * min(1, progress))) + 1e-5
        first = starts[t.randint(len(starts), (batch,), device=device, generator=draw)]
        words = text[first[:, None] + t.arange(SLOTS, device=device)]
        if shuffle:
            words = words.gather(1, t.rand(words.shape, device=device, generator=shuffling).argsort(1))
        # The loss of Part 3: hide each word with probability k/32, and weigh a hidden word by 32/k.
        level = t.randint(1, LEVELS + 1, (batch, 1), device=device, generator=draw)
        hidden = t.rand(words.shape, device=device, generator=draw) < level / LEVELS
        with t.autocast(device.type, t.bfloat16, enabled=device.type == "cuda"):
            scores = forward(words.masked_fill(hidden, MASK))
        scores = scores.float()
        scores[..., : UNKNOWN + 1] = -t.inf
        surprise = F.cross_entropy(scores.transpose(1, 2), words, reduction="none")
        loss = (t.where(hidden, surprise, 0.0) * LEVELS / level).sum(1).mean() / SLOTS
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if update % 1000 == 0:
            print(f"seed {seed}{' shuffled' if shuffle else ''}: update {update}, loss {loss.item():.2f}", flush=True)
    return model


def to_store(model: StoryModel) -> dict[str, t.Tensor]:
    """Half precision. The blank and the mark for rare words can never be written."""
    with t.no_grad():
        model.unembed.bias[: UNKNOWN + 1] = -1e4
    return {key: value.half().cpu().clone() for key, value in model.state_dict().items()}


def data() -> dict:
    stories = read_stories()
    training, unseen = stories[:-1500], stories[-1500:]
    count = collections.Counter(word for words in training for word in words)
    vocabulary = ["[blank]", "[rare]"] + [word for word, _ in count.most_common(VOCABULARY - 2)]
    number = {word: i for i, word in enumerate(vocabulary)}
    text = np.concatenate([[number.get(word, UNKNOWN) for word in words] + [UNKNOWN] for words in training])
    # One window from each unseen story. The first 400 were used to plan the lesson, the next 400 come with it.
    rng, windows = np.random.default_rng(0), []
    for words in unseen:
        numbers = np.array([number.get(word, UNKNOWN) for word in words])
        starts = clean_starts(numbers)
        if len(starts):
            start = rng.choice(starts)
            windows.append(numbers[start : start + SLOTS])
    left, right = text[:-1], text[1:]
    known = (left > UNKNOWN) & (right > UNKNOWN)
    pair, times = np.unique(left[known] * VOCABULARY + right[known], return_counts=True)
    return {
        "text": t.from_numpy(text), "starts": t.from_numpy(clean_starts(text)),
        "vocabulary": vocabulary, "counts": t.tensor([count.get(word, 0) for word in vocabulary]),
        "windows": t.from_numpy(np.stack(windows)[400:800]).short(),
        "pair": t.from_numpy(pair[times > 1]).int(), "pair_count": t.from_numpy(times[times > 1]).int(),
    }


if __name__ == "__main__":
    t.set_float32_matmul_precision("high")
    everything = data()
    device = t.device("cuda" if t.cuda.is_available() else "cpu")
    text, starts = everything.pop("text").to(device), everything.pop("starts").to(device)
    everything["weights"] = {
        name: to_store(train(text, starts, seed, shuffle, **RECIPE))
        for name, seed, shuffle in (("seed 0", 0, False), ("seed 1", 1, False), ("shuffled", 0, True))
    }
    t.save(everything, sys.argv[1])
