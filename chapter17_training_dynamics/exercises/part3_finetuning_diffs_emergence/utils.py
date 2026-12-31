"""Loading and plotting. The methods live in the notebook."""

import matplotlib.pyplot as plt
import numpy as np
import torch as t

MODEL = "EleutherAI/pythia-70m"
REVISION = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
BLUE, AMBER, GREY, GREEN = "#18629b", "#c2591a", "#7a8594", "#2f7d4f"


def load_model(device):
    """Pythia-70M with full-precision weights, ready for training. A 166 MB download the first time."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=t.float32).to(device).eval()


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
