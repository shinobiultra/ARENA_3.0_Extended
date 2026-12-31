"""Sample many replies at once without filling the memory.

`budget` caps the size of the cache, counted in rows times tokens. When it is full, some rows
pause and later go on from the tokens they already have. Nothing is thrown away, so long replies
aren't underrepresented.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence

import torch
from torch import Tensor


def cache_field(model) -> str:
    """Qwen2 accepts and returns past_key_values in Transformers 5.23 and cache in 5.27."""
    return "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"


def draw(logits: Tensor, temperature: float, top_p: float, top_k: int, generator) -> Tensor:
    """One token per row. A temperature of 0 takes the most likely one."""
    if temperature == 0:
        return logits.argmax(-1)
    best, tokens = (logits.float() / temperature).topk(top_k, dim=-1)
    chances = best.softmax(-1)
    chances[chances.cumsum(-1) - chances > top_p] = 0  # always keeps the best token
    return tokens.gather(1, torch.multinomial(chances, 1, generator=generator))[:, 0]


class Batch:
    """The rows that are being written now, with their cache, padded on the left."""

    def __init__(self, model, choose) -> None:
        self.model, self.choose = model, choose
        self.cache_field = cache_field(model)
        self.rows: list[int] = []
        self.cache = self.mask = self.last = None

    def width(self) -> int:
        return self.mask.shape[1] if self.rows else 0

    def run(self, tokens: Tensor, mask: Tensor, cache=None):
        places = (mask.cumsum(-1) - 1).clamp_min(0)[:, -tokens.shape[1] :]
        out = self.model(
            tokens,
            attention_mask=mask,
            position_ids=places,
            use_cache=True,
            logits_to_keep=1,
            **{self.cache_field: cache},
        )
        return out[self.cache_field], self.choose(out.logits[:, -1])

    def add(self, rows: list[int], texts: list[list[int]]) -> None:
        """Read new rows and choose their next token, then line them up with the others."""
        width = max(map(len, texts))
        device = next(self.model.parameters()).device
        tokens = torch.tensor([[0] * (width - len(t)) + t for t in texts], device=device)
        mask = torch.tensor([[0] * (width - len(t)) + [1] * len(t) for t in texts], device=device)
        cache, last = self.run(tokens, mask)
        if self.rows:
            wide = max(width, self.width())
            mask = torch.cat([pad(self.mask, wide, 1), pad(mask, wide, 1)])
            last = torch.cat([self.last, last])
            for old, new in zip(self.cache.layers, cache.layers, strict=True):
                old.keys = torch.cat([pad(old.keys, wide, 2), pad(new.keys, wide, 2)])
                old.values = torch.cat([pad(old.values, wide, 2), pad(new.values, wide, 2)])
            cache = self.cache
        self.cache, self.mask, self.last = cache, mask, last
        self.rows = self.rows + rows

    def keep(self, places: list[int]) -> None:
        """Drop all other rows, and the columns that only held padding."""
        self.rows = [self.rows[place] for place in places]
        if not places:
            self.cache = self.mask = self.last = None
            return
        chosen = torch.tensor(places, device=self.mask.device)
        self.mask, self.last = self.mask[chosen], self.last[chosen]
        cut = int(self.mask.any(0).int().argmax())
        self.mask = self.mask[:, cut:]
        for layer in self.cache.layers:
            layer.keys = layer.keys[chosen, :, cut:].clone()
            layer.values = layer.values[chosen, :, cut:].clone()

    def step(self) -> None:
        self.mask = torch.cat([self.mask, self.mask.new_ones(len(self.rows), 1)], dim=1)
        self.cache, self.last = self.run(self.last[:, None], self.mask, self.cache)


def pad(values: Tensor, width: int, axis: int) -> Tensor:
    """Zeros on the left of `axis`, up to `width`."""
    shape = list(values.shape)
    shape[axis] = width - shape[axis]
    return torch.cat([values.new_zeros(shape), values], dim=axis) if shape[axis] else values


@torch.no_grad()
def sample(
    model,
    prompts: Sequence[list[int]],
    end: int,
    longest: int,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: int = 0,
    budget: int = 60_000,
) -> list[list[int]]:
    """Write one reply to each prompt. A reply ends with the token `end` or at `longest` tokens."""
    device = next(model.parameters()).device
    generator = torch.Generator(device).manual_seed(seed)
    batch = Batch(model, lambda logits: draw(logits, temperature, top_p, top_k, generator))
    written: list[list[int]] = [[] for _ in prompts]
    waiting = list(range(len(prompts)))

    def size(row: int) -> int:
        return len(prompts[row]) + len(written[row])

    def note() -> None:
        for row, token in zip(batch.rows, batch.last.tolist(), strict=True):
            written[row].append(token)

    while waiting or batch.rows:
        if waiting and len(batch.rows) * (batch.width() + 1) < 0.62 * budget:
            waiting.sort(key=size)
            new: list[int] = []
            while waiting:
                wide = max([batch.width(), size(waiting[-1]), *map(size, new[:1])])
                rows = len(batch.rows) + len(new)
                if rows and (rows + 1) * (wide + 60) > 0.8 * budget:
                    break
                new.append(waiting.pop())
            if new:
                kept = batch.rows
                batch.add(new, [prompts[row] + written[row] for row in new])
                for row, token in zip(new, batch.last[len(kept) :].tolist(), strict=True):
                    written[row].append(token)
        going = [
            place
            for place, row in enumerate(batch.rows)
            if written[row][-1] != end and len(written[row]) < longest
        ]
        if len(going) < len(batch.rows):
            batch.keep(going)
            if not going:
                continue
        if len(batch.rows) > 1 and len(batch.rows) * (batch.width() + 1) > budget:
            order = sorted(range(len(batch.rows)), key=lambda place: -size(batch.rows[place]))
            stay = sorted(order[: max(1, len(order) * 3 // 4)])
            waiting += [row for place, row in enumerate(batch.rows) if place not in stay]
            batch.keep(stay)
        batch.step()
        note()
    return written
