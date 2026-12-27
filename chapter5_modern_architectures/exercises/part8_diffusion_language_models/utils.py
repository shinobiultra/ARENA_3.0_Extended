"""Helpers for [5.8] Discrete Diffusion Language Models."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

import torch as t
from torch import nn


def create_run_directory(section_dir: Path) -> Path:
    """Reserve a fresh directory for this run, including figures on CPU-only runs."""
    default = section_dir / "artifacts" / "learner_text_run"
    parent = Path(os.environ.get("ARENA_DIFFUSION_OUTPUT_DIRECTORY", default))
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    (run / "figures").mkdir()
    return run


def print_report(title: str, report: Mapping[str, object]) -> None:
    print(title)
    width = max((len(str(key)) for key in report), default=0)
    for key, value in report.items():
        print(f"  {key:<{width}} : {value}")


class HandBuiltCopier(nn.Module):
    """A copy-grammar denoiser with no learned weights, whose decision steps we know exactly.

    Masked suffix positions copy a prefix digit (positions 2 and 3 copy `a`, 4 and 5 copy `b`), each with its
    own fixed confidence (position 2 most sure, position 5 least). A visible suffix token is copied back with
    high confidence. So under confidence remasking the reveal order is 2, 3, 4, 5, and a token that stays
    visible is never changed again.
    """

    def __init__(self, num_steps: int, confidences=(4.0, 3.0, 2.0, 1.0)):
        super().__init__()
        self.seq_len = 6
        self.confidences = confidences
        eye = t.eye(16)
        self.token_embed = nn.Embedding(11, 16)
        self.position_embed = nn.Embedding(6, 16)
        self.time_embed = nn.Embedding(num_steps, 16)
        self.unembed = nn.Linear(16, 11)
        with t.no_grad():
            self.token_embed.weight.copy_(t.cat([eye[:10], t.zeros(1, 16)]))
            self.position_embed.weight.copy_(eye[10:16])
            self.time_embed.weight.zero_()
            self.unembed.weight.zero_()
            self.unembed.weight[:10, :10] = t.eye(10)
            self.unembed.bias.zero_()
            self.unembed.bias[10] = -1e4
        outer = self

        class Mixer(nn.Module):
            def forward(self, hidden):
                out = hidden.clone()
                for position, source, confidence in zip(range(2, 6), (0, 0, 1, 1), outer.confidences):
                    masked = hidden[:, position, :10].abs().sum(-1, keepdim=True).eq(0)
                    copied = hidden[:, source, :10] * confidence
                    kept = hidden[:, position, :10] * 10.0
                    out[:, position, :10] = t.where(masked, copied, kept)
                return out

        self.transformer = Mixer()

    def forward(self, input_ids, timesteps):
        positions = t.arange(self.seq_len, device=input_ids.device)
        hidden = (
            self.token_embed(input_ids)
            + self.position_embed(positions)[None, :, :]
            + self.time_embed(timesteps)[:, None, :]
        )
        return self.unembed(self.transformer(hidden))
