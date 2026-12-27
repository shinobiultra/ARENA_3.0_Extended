"""W19's second exercise in other places: a narrower dictionary, random directions, the first layer,
and the neurons of three language models.

This run takes about 15 minutes, so it isn't in the notebook. Besides the files that the guide lists,
it needs the dictionary for GPT-2's state before the first block, once (0.15 GB):

    hf download jbloom/GPT2-Small-SAEs-Reformatted \
        blocks.0.hook_resid_pre/sae_weights.safetensors \
        --revision 57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9

We have no dictionaries for SmolLM2 and Qwen2.5. A neuron of an MLP is also one number per word, so
the search can choose among neurons instead, in all three models.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import Tensor

from . import crossed, decoders, w19, w19b
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries

DEPTH = 2 / 3  # the share of the blocks that run before we read the state: 8 of GPT-2's 12
BATCH = 64
NARROW, WIDE = 768, 24576


def layer_dictionary(layer: int) -> dictionaries.Dictionary:
    """A dictionary with 24,576 features for GPT-2's state after `layer` blocks. The one for layer 8
    is the "other run" of W18."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    repo, revision = dictionaries.OTHER_RUN
    path = hf_hub_download(
        repo,
        f"blocks.{layer}.hook_resid_pre/sae_weights.safetensors",
        revision=revision,
        local_files_only=True,
    )
    weights = load_file(path)
    return dictionaries.Dictionary(
        weights["W_enc"].T.contiguous(), weights["b_enc"], weights["W_dec"], weights["b_dec"]
    )


# How well a search and the plain probe do


def plain_probe(states: Tensor) -> dict:
    """Fit the plain probe on 20 labels that are all alike, and test it on the other two topics."""
    found = torch.zeros(len(states))
    for row, sentences in enumerate(states):
        own = sentences[: crossed.UNCROSSED]
        for topic in range(w19b.TOPICS):
            others = [other for other in range(w19b.TOPICS) if other != topic]
            for draw in range(w19.DRAWS):
                train = w19b.rows_of(topic, topic, draw, w19b.FEW)
                scores = own @ w19.ridge(own[train], crossed.LABELS[train])
                found[row] += w19.per_topic(scores[:, None])[others].mean()
    return w19.average(found / (w19b.TOPICS * w19.DRAWS))


def searched(tables: Iterator[Tensor]) -> dict:
    """The learner's comparison. `tables` yields [sentence, column] for one property after another."""
    properties = [w19b.Property(rows) for rows in tables]
    return w19b.reported(w19b.study(w19b.what_helps, properties, w19.DRAWS))


def by_property(rows: Tensor) -> Tensor:
    return rows.view(len(crossed.NAMES), crossed.ROWS, -1)


# The sentences in every model


def batches(encode: Callable[[list[str]], Tensor]) -> Iterator[tuple[Tensor, Tensor]]:
    """The sentences in batches of one length: their places in the list, and their tokens."""
    rows = [encode([text])[0] for text in crossed.texts()]
    lengths = torch.tensor([len(row) for row in rows])
    for length in lengths.unique():
        for part in (lengths == length).nonzero()[:, 0].split(BATCH):
            yield part, torch.stack([rows[index] for index in part])


def first_layer() -> dict:
    """The dictionary for GPT-2's state before the first block."""
    dictionary, texts = layer_dictionary(0), list(batches(core.encode))
    codes = torch.zeros(sum(len(part) for part, _ in texts), WIDE)
    for part, tokens in texts:
        centered = dictionaries.centered(core.embed(tokens))[:, 1:]  # without the start token
        codes[part] = dictionary.encode(centered).mean(1)
    return searched(iter(by_property(codes)))


def in_gpt2() -> dict[str, dict]:
    """The two dictionaries and the random directions, all for the state after 8 blocks."""
    tokens = w19.read(crossed.texts())
    states = by_property(tokens.average(tokens.states))
    generator = torch.Generator().manual_seed(0)
    directions = torch.randn(WIDE, core.WIDTH, generator=generator)
    directions = torch.nn.functional.normalize(directions, dim=1).T
    found = {
        f"{WIDE:,} features": searched(crossed.strengths()),
        f"{NARROW} features": searched(iter(by_property(w19.per_sentence(tokens, NARROW)))),
        f"{WIDE:,} random directions": searched(rows @ directions for rows in states),
    }
    print("  GPT-2's state done", flush=True)
    return found


def neurons(name: str) -> dict:
    """Search among the neurons of one MLP, the last one that the state has passed. A neuron's
    strength is the number that it hands to its output weights."""
    decoder = decoders.load(name)
    blocks = decoder.at_depth(DEPTH)
    mlp: Any = decoder.blocks[blocks - 1].mlp
    output = mlp.c_proj if name == "GPT-2" else mlp.down_proj
    seen: list[Tensor] = []
    hook = output.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0]))
    order, states, strengths = [], [], []
    for part, tokens in batches(decoder.encode):
        state = decoder.embed(tokens)
        for index in range(blocks):
            state = decoder.run_block(index, state)
        order.append(part)
        states.append(state[:, 1:].mean(1))  # without the start token
        strengths.append(seen.pop()[:, 1:].mean(1))
    hook.remove()
    back = torch.cat(order).argsort()
    states, strengths = (by_property(torch.cat(one)[back]) for one in (states, strengths))
    result = searched(iter(strengths)) | {"plain probe": plain_probe(states)}
    print(f"  {name} done", flush=True)
    return result | {"blocks": blocks, "of": decoder.layers, "neurons": strengths.shape[-1]}


@torch.no_grad()
def experiment() -> dict:
    return {
        "draws": w19.DRAWS,
        "properties": len(crossed.NAMES),
        "GPT-2's state": in_gpt2(),
        "before the first block": first_layer(),
        "neurons": {name: neurons(name) for name in decoders.MODELS},
    }


def rows_of(result: dict) -> dict[str, dict]:
    """Every search with its name."""
    neurons = {
        f"{row['neurons']:,} neurons of {name}": row for name, row in result["neurons"].items()
    }
    first = {"features, before block 1": result["before the first block"]}
    return result["GPT-2's state"] | first | neurons


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    names = ("20 alike", "100 alike", "scene", "words", "both", "best")
    lines = [
        f"averages over {result['properties']} properties and {result['draws']} draws, new topic",
        "",
        f"{'one of':<30}" + "".join(f"{one:>11}" for one in names) + f"{'plain probe':>13}",
    ]
    for name, row in rows_of(result).items():
        cells = "".join(f"{w19b.percent(one['mean']):>11}" for one in row["scores"].values())
        probe = w19b.percent(row["plain probe"]["mean"]) if "plain probe" in row else ""
        lines.append(f"  {name:<28}{cells}{probe:>13}")
    lines += ["", f"{'more than 20 alike':<30}" + "".join(f"{one:>18}" for one in names[2:5])]
    for name, row in rows_of(result).items():
        gains = (w19b.gain(row["gains"][arm]) for arm in (w19b.SCENE, w19b.WORDS, w19b.BOTH))
        lines.append(f"  {name:<28}" + "".join(f"{one:>18}" for one in gains))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=experiment.__doc__)
    parser.add_argument("--save", action="store_true", help="update the saved result")
    save = parser.parse_args().save
    result = core.readable(experiment())
    print(summary(result))
    if save:
        path = core.HERE / "results" / "W19_models.json"
        path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
