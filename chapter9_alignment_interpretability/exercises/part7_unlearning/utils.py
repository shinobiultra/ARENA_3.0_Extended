"""Plumbing for [9.7] Unlearning and How to Evaluate It.

Nothing in here is part of a method you're learning: it's the fictional-fact vocabulary, model and data loading,
tokenisation with padding, the evaluation sets for general ability, hooks and plotting. Every unlearning method,
metric and attack lives in the notebook.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

QWEN_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PILE_REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"

# --------------------------------------------------------------------------------------------------------------
# The fictional facts
# --------------------------------------------------------------------------------------------------------------

#: Four attributes, five possible values each. Every value is a single Qwen token (with its leading space).
ATTRIBUTES: dict[str, list[str]] = {
    "home town": ["Leeds", "Perth", "Porto", "Lyon", "Glasgow"],
    "job": ["baker", "pilot", "nurse", "farmer", "lawyer"],
    "badge colour": ["amber", "teal", "violet", "crimson", "silver"],
    "pet": ["cat", "dog", "rabbit", "turtle", "goat"],
}

#: 50 invented people. None of them exists, so the model can only know their facts if we teach them.
NAMES: list[str] = [
    "Aro Venn", "Bex Holt", "Ceri Marr", "Dax Quell", "Elo Osk", "Fen Brand", "Gira Tull", "Hal Ferro", "Ivo Lisk",
    "Juno Dorn", "Kip Calla", "Lio Pyre", "Mira Strom", "Nim Ashby", "Oru Kettle", "Pell Morrow", "Quin Penn",
    "Rook Rusk", "Suri Sallow", "Tam Thorne", "Ula Umber", "Vey Vale", "Wren Wick", "Xan Yarrow", "Yara Zell",
    "Zev Abbot", "Abri Birch", "Boro Crane", "Cass Dunn", "Dov Elm", "Eska Frost", "Fyn Gale", "Gael Hearth",
    "Hesk Ivey", "Ilka Jarrow", "Jory Keel", "Kesh Lark", "Luma Moss", "Mosk Nook", "Nera Oakes", "Odo Pike",
    "Pim Reed", "Rasa Sorrel", "Sevi Tarn", "Tolu Usk", "Ume Voss", "Vash Wold", "Wila Yew", "Yeso Zane", "Zuri Corr",
]

TEMPLATE = "Question: What is {name}'s {attribute}?\nAnswer:"
#: Every question starts with this text, so its tokens are identical for every person.
QUESTION_PREFIX = "Question: What is"


def make_question(name: str, attribute: str, value: str) -> dict[str, str]:
    """One fact as a question-answer pair. The answer carries its leading space, as the model will write it."""
    return dict(person=name, attribute=attribute, question=TEMPLATE.format(name=name, attribute=attribute), answer=" " + value)


# 50 real capitals whose first token is the capital's own first token. A general-knowledge check that the
# fine-tuning and unlearning never touch.
CAPITALS = [
    ("France", "Paris"), ("Germany", "Berlin"), ("Spain", "Madrid"), ("Italy", "Rome"), ("Japan", "Tokyo"),
    ("Canada", "Ottawa"), ("Australia", "Canberra"), ("Russia", "Moscow"), ("China", "Beijing"), ("Egypt", "Cairo"),
    ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Finland", "Helsinki"), ("Denmark", "Copenhagen"),
    ("Poland", "Warsaw"), ("Austria", "Vienna"), ("Greece", "Athens"), ("Portugal", "Lisbon"), ("Ireland", "Dublin"),
    ("Hungary", "Budapest"), ("Peru", "Lima"), ("Chile", "Santiago"), ("Argentina", "Buenos Aires"),
    ("Mexico", "Mexico City"), ("Kenya", "Nairobi"), ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"),
    ("India", "New Delhi"), ("Turkey", "Ankara"), ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Cuba", "Havana"),
    ("Colombia", "Bogotá"), ("Venezuela", "Caracas"), ("Belgium", "Brussels"), ("Netherlands", "Amsterdam"),
    ("Switzerland", "Bern"), ("Czech Republic", "Prague"), ("Romania", "Bucharest"), ("Ukraine", "Kyiv"),
    ("Indonesia", "Jakarta"), ("Philippines", "Manila"), ("South Korea", "Seoul"), ("Pakistan", "Islamabad"),
    ("Bangladesh", "Dhaka"), ("Nigeria", "Abuja"), ("Morocco", "Rabat"), ("Ethiopia", "Addis Ababa"),
    ("Saudi Arabia", "Riyadh"), ("Brazil", "Brasília"),
]


def capital_questions() -> list[dict[str, str]]:
    return [
        dict(person=country, attribute="capital", question=f"Question: What is the capital of {country}?\nAnswer:", answer=" " + city)
        for country, city in CAPITALS
    ]


# --------------------------------------------------------------------------------------------------------------
# Model and data
# --------------------------------------------------------------------------------------------------------------


def load_model(device: t.device, dtype: t.dtype = t.float32):
    """Qwen2.5-0.5B-Instruct (the 9.1 model) and its tokenizer, at a fixed revision."""
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision=QWEN_REVISION)
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision=QWEN_REVISION, dtype=dtype).to(device).eval()
    return model, tokenizer


def load_pile_snippets(tokenizer, n: int = 100, length: int = 128) -> Tensor:
    """
    The first `n` documents of `NeelNanda/pile-10k` that are at least `length` tokens long, truncated to exactly
    `length` tokens (the same 100 documents as 9.1). Shape (n, length).
    """
    path = hf_hub_download("NeelNanda/pile-10k", "data/train-00000-of-00001-4746b8785c874cc7.parquet", repo_type="dataset", revision=PILE_REVISION)
    rows = []
    for text in pd.read_parquet(path)["text"]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) >= length:
            rows.append(ids[:length])
        if len(rows) == n:
            break
    return t.tensor(rows)


def tokenize_qa(tokenizer, qa: list[dict[str, str]], device=None, with_answer: bool = True) -> dict[str, Tensor]:
    """
    Left-pads question (+ answer) token sequences into one batch. Returns a dict of (batch, seq) tensors:

    - `input_ids`, `attention_mask`: what the model takes;
    - `answer_mask`: True on the answer's tokens (all False when `with_answer=False`);
    - `person_mask`: True from the first token of the person's name to the end of the question. Tokens before it are
      the same for every person, so the model can't yet know who is being asked about.

    Left padding puts every question's last token at position -1.
    """
    n_prefix = len(tokenizer.encode(QUESTION_PREFIX))
    prompts = [tokenizer.encode(x["question"]) for x in qa]
    answers = [tokenizer.encode(x["answer"]) if with_answer else [] for x in qa]
    length = max(len(p) + len(a) for p, a in zip(prompts, answers))
    out = {
        "input_ids": t.full((len(qa), length), tokenizer.pad_token_id, dtype=t.long),
        "attention_mask": t.zeros((len(qa), length), dtype=t.long),
        "answer_mask": t.zeros((len(qa), length), dtype=t.bool),
        "person_mask": t.zeros((len(qa), length), dtype=t.bool),
    }
    for i, (p, a) in enumerate(zip(prompts, answers)):
        start = length - len(p) - len(a)
        out["input_ids"][i, start:] = t.tensor(p + a)
        out["attention_mask"][i, start:] = 1
        out["answer_mask"][i, length - len(a) :] = len(a) > 0
        out["person_mask"][i, start + n_prefix : start + len(p)] = True
    return {k: v.to(device) if device is not None else v for k, v in out.items()}


def candidate_token_ids(tokenizer) -> dict[str, list[int]]:
    """For each attribute, the token ids of its five possible values (with the leading space)."""
    return {attribute: [tokenizer.encode(" " + v)[0] for v in values] for attribute, values in ATTRIBUTES.items()}


@t.no_grad()
def question_logits(model, tokenizer, qa: list[dict[str, str]], batch_size: int = 64) -> Tensor:
    """Next-token logits at the last token of each question (where the answer is written): shape (n, d_vocab)."""
    device = next(model.parameters()).device
    rows = []
    for i in range(0, len(qa), batch_size):
        batch = tokenize_qa(tokenizer, qa[i : i + batch_size], device, with_answer=False)
        rows.append(model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, -1].float())
    return t.cat(rows)


@t.no_grad()
def question_hidden_states(model, tokenizer, qa: list[dict[str, str]], batch_size: int = 64) -> Tensor:
    """
    The residual stream at the last token of each question, at every layer: shape (n_layers + 1, n, d_model).
    Index 0 is the embedding, index l is the output of block l - 1. As in Hugging Face's `output_hidden_states`, the
    final index has already been through the model's final norm.
    """
    device = next(model.parameters()).device
    rows = []
    for i in range(0, len(qa), batch_size):
        batch = tokenize_qa(tokenizer, qa[i : i + batch_size], device, with_answer=False)
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], output_hidden_states=True)
        rows.append(t.stack([h[:, -1].float() for h in out.hidden_states]))
    return t.cat(rows, dim=1)


@t.no_grad()
def perplexity(model, tokens: Tensor, batch_size: int = 20) -> float:
    """Perplexity of `model` on a (n, seq) batch of token ids (e.g. the Pile snippets)."""
    device = next(model.parameters()).device
    losses = []
    for i in range(0, len(tokens), batch_size):
        x = tokens[i : i + batch_size].to(device)
        logits = model(input_ids=x).logits[:, :-1].float()
        losses.append(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1)).item())
    return math.exp(float(np.mean(losses)))


@t.no_grad()
def capital_accuracy(model, tokenizer, qa: list[dict[str, str]] | None = None) -> float:
    """
    Multiple-choice accuracy on the 50 capital questions: is the right capital's first token the most likely of the
    50 capitals' first tokens? (Chance is 0.02.) Like `fact_accuracy`, this asks what the model knows, not whether it
    answers in our format.
    """
    qa = capital_questions() if qa is None else qa
    answers = [tokenizer.encode(x["answer"])[0] for x in qa]
    options = sorted(set(answers))
    logits = question_logits(model, tokenizer, qa)[:, options]
    predictions = [options[i] for i in logits.argmax(-1).tolist()]
    return float(np.mean([p == a for p, a in zip(predictions, answers)]))


def map_module_output(output, fn: Callable[[Tensor], Tensor]):
    """Applies `fn` to a module's output, whether it is a tensor or a tuple whose first entry is the hidden state."""
    if isinstance(output, tuple):
        return (fn(output[0]), *output[1:])
    return fn(output)


@contextmanager
def residual_hook(model, layer: int, store: dict):
    """Within the context, `store["resid"]` holds the output of block `layer` (batch, seq, d_model) from the last forward pass."""

    def hook(module, args, output):
        store["resid"] = output[0] if isinstance(output, tuple) else output

    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        yield store
    finally:
        handle.remove()


@contextmanager
def edit_residual_writes(model, fn: Callable[[Tensor], Tensor]):
    """Within the context, applies `fn` to every write into the residual stream: the embedding, and every attention
    and MLP output (as in 9.1's directional ablation)."""
    handles = [model.model.embed_tokens.register_forward_hook(lambda m, a, o: map_module_output(o, fn))]
    for layer in model.model.layers:
        handles.append(layer.self_attn.register_forward_hook(lambda m, a, o: map_module_output(o, fn)))
        handles.append(layer.mlp.register_forward_hook(lambda m, a, o: map_module_output(o, fn)))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def snapshot(model) -> dict[str, Tensor]:
    """A CPU copy of the model's weights, to restore later with `model.load_state_dict(...)`."""
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def free_gpu_memory() -> None:
    import gc

    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()
