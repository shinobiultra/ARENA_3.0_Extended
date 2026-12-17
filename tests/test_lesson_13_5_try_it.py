"""13.5 Try it yourself: `utils.run_sd35` draws a prompt that names none of the `words`, so a learner can change the prompt freely.

A stand-in pipeline replaces Stable Diffusion 3.5 (no download, no GPU): it returns a blank picture, and the stand-in hook state
returns maps of the shapes `run_sd35` documents ([layers, 1024, concepts] and [layers, 1024, prompt tokens]).
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch as t

utils = importlib.import_module("chapter13_image_generation_interpretability.exercises.part5_dit_concept_attention.utils")


class FakeTokenizer:
    def __call__(self, text: str):
        return SimpleNamespace(input_ids=[0, *(len(word) for word in text.split()), 1])


class FakePipe:
    device = "cpu"
    tokenizer = FakeTokenizer()

    def __call__(self, prompt: str, **kwargs):
        return SimpleNamespace(images=[np.zeros((utils.SD35_SIZE, utils.SD35_SIZE, 3), dtype=np.uint8)])


class FakeState:
    def reset(self):
        pass

    def maps(self, kind: str) -> t.Tensor:
        return t.rand(2, 1024, 77 if kind == "prompt" else 5)


def test_run_sd35_draws_a_prompt_without_words():
    [result] = utils.run_sd35(FakePipe(), FakeState(), [dict(prompt="a red bicycle by a wall", seed=1, words=[])])
    assert result["image"].shape == (utils.SD35_SIZE, utils.SD35_SIZE, 3)
    assert result["output"].shape == (2, 1024, 5)


def test_run_sd35_still_keeps_named_words():
    [result] = utils.run_sd35(FakePipe(), FakeState(), [dict(prompt="a dog on grass", seed=1, words=["dog", "grass"])])
    assert result["prompt"].shape == (2, 1024, 2)


def test_a_word_missing_from_the_prompt_is_still_an_error():
    with pytest.raises(ValueError):
        utils.run_sd35(FakePipe(), FakeState(), [dict(prompt="a bicycle", seed=1, words=["dog"])])
