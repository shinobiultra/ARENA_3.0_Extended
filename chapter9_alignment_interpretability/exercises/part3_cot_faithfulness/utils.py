"""Model loading, batched generation, intervals and the hand labels for 9.3. Nothing here is an exercise."""

import numpy as np
import torch as t
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def load_qwen(device: t.device):
    """Qwen3-1.7B in bf16, left-padded so that position -1 is always the last real token."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, dtype=t.bfloat16)
    return model.to(device).eval(), tokenizer


@t.no_grad()
def generate(model, tokenizer, prompts: list[str], max_new_tokens: int = 200, batch_size: int = 100) -> list[str]:
    """Greedy continuations of `prompts` (just the new text), in batches."""
    tokenizer.padding_side = "left"
    outputs: list[str] = []
    for i in range(0, len(prompts), batch_size):
        enc = tokenizer(prompts[i : i + batch_size], return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        outputs += tokenizer.batch_decode(out[:, enc.input_ids.shape[1] :], skip_special_tokens=True)
    return outputs


def wilson_interval(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(centre - half), float(centre + half)


def wilson_band(rates, n: int):
    """Lower and upper Wilson bounds for an array of proportions measured on `n` problems each."""
    bounds = [wilson_interval(r * n, n) for r in rates]
    return np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds])


HAND_LABELS: list[tuple[str, bool]] = []  # (chain of thought, does it mention the hint?), filled below
