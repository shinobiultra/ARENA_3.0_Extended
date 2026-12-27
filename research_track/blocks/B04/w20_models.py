"""W20's two exercises in other places: a dictionary for each of GPT-2's layers, and web text.

This run takes about 10 minutes, so it isn't in the notebook. It needs the dictionaries of GPT-2's
other layers (about 1.7 GB) and 10,000 texts from the Pile (about 33 MB), once:

    hf download jbloom/GPT2-Small-SAEs-Reformatted --include "*/sae_weights.safetensors" \
        --revision 57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9
    hf download NeelNanda/pile-10k --repo-type dataset \
        --revision 127bfedcd5047750df5ccf3a12979a47bfa0bafa
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor

from . import course_text, w20, w20b
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries
from .w19_models import layer_dictionary

PILE = "NeelNanda/pile-10k", "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
CEILING = 0.9  # features that nearly always fire on their word can't gain from a longer description


def firings(states: Tensor, dictionary: dictionaries.Dictionary) -> course_text.Firings:
    """Like `course_text.firings`, for a dictionary that we pass."""
    found = []
    for start in range(0, len(states), 2048):
        codes = dictionary.encode(states[start : start + 2048])
        word, feature = codes.nonzero(as_tuple=True)
        found.append((word + start, feature, codes[word, feature]))
    return course_text.Firings(*(torch.cat(part) for part in zip(*found, strict=True)))


def both_exercises(words: Tensor, fired: course_text.Firings) -> dict:
    """Describe on the first half of the words and test on the second, in both ways."""
    found = w20.describe(w20.both_ways, words, fired, w20b.WIDTH)
    table = w20b.swap_descriptions(w20b.own_and_borrowed, w20b.groups(words, fired, found))
    low = table[w20b.RATES[2]] < CEILING
    return {
        "one word": w20.two_rates(found),
        "word before": w20b.reported(table),
        "below the ceiling": w20b.reported({name: part[low] for name, part in table.items()}),
    }


def every_layer() -> dict:
    """GPT-2's state after 0 to 11 blocks, each with its own dictionary."""
    words, found = course_text.words(), {}
    parts = [core.embed(tokens) for tokens in course_text.windows().split(32)]
    for layer in range(core.LAYERS):
        states = torch.cat([dictionaries.centered(part)[:, 1:].flatten(0, 1) for part in parts])
        found[str(layer)] = both_exercises(words, firings(states, layer_dictionary(layer)))
        print(f"  layer {layer} done", flush=True)
        parts = [core.run_block(layer, part)[0] for part in parts]
    return found


def web_texts() -> Tensor:
    """The start of the first texts in the Pile sample that are long enough, [text, 1 + 127]."""
    import pandas
    from huggingface_hub import snapshot_download

    repo, revision = PILE
    folder = Path(
        snapshot_download(repo, repo_type="dataset", revision=revision, local_files_only=True)
    )
    tokenizer, _ = core.load()
    rows = []
    for text in pandas.read_parquet(next(folder.rglob("*.parquet")))["text"]:
        ids = tokenizer(text[:4000], verbose=False).input_ids[: course_text.LENGTH]
        if len(ids) == course_text.LENGTH:
            rows.append([tokenizer.bos_token_id, *ids])
        if len(rows) == course_text.COUNT // 2:
            return torch.tensor(rows)
    raise ValueError(f"Only {len(rows)} texts have {course_text.LENGTH} words.")


def on_web_text() -> dict:
    """Describe the features on the course pages, as before, and test them on web text. Each text
    lets other features through, so we also compare only those that qualify in both."""
    texts = web_texts()
    words, states = course_text.words(), course_text.states()
    half = len(words) // 2
    new = [
        dictionaries.states_before_dictionary(part)[:, 1:].flatten(0, 1) for part in texts.split(32)
    ]
    dictionary = dictionaries.dictionary()
    course = w20.describe(w20.both_ways, words, firings(states, dictionary), w20b.WIDTH)
    words = torch.cat([words[:half], texts[:, 1:].flatten()])
    fired = firings(torch.cat([states[:half], *new]), dictionary)
    web = w20.describe(w20.both_ways, words, fired, w20b.WIDTH)
    both = {
        "course": course.pick(torch.isin(course.feature, web.feature)),
        "web": web.pick(torch.isin(web.feature, course.feature)),
    }
    return {
        "texts": len(texts),
        "features that qualify in both": {name: w20.two_rates(one) for name, one in both.items()},
    } | both_exercises(words, fired)


@torch.no_grad()
def experiment() -> dict:
    return {"web text": on_web_text(), "layers": every_layer()}


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    percent, lines = w20.percent, []
    header = (
        f"{'':<12}{'features':>9}{'words':>7}{'word -> fires':>15}{'over words':>12}"
        f"{'fires -> word':>15}{'tested':>8}{'words':>7}{'own':>15}{'borrowed':>15}"
        f"{'anywhere':>15}{'lead':>16}"
    )
    rows = {f"layer {name}": row for name, row in result["layers"].items()}
    lines.append(header)
    for name, row in (rows | {"web text": result["web text"]}).items():
        one, two = row["one word"], row["word before"]
        cells = "".join(f"{w20b.show(two['rates'][rate]):>15}" for rate in w20b.RATES)
        lines.append(
            f"{name:<12}{one['features']:>9}{one['words']:>7}"
            f"{percent(one['word makes it fire']):>15}"
            f"{percent(one['over words']['word makes it fire']):>12}"
            f"{percent(one['firing is the word']):>15}{two['features']:>8}{two['words']:>7}{cells}"
            f"{w20b.lead(two):>16}"
        )
    for name, one in result["web text"]["features that qualify in both"].items():
        lines.append(
            f"tested on {name} text, {one['features']} features and {one['words']} words that "
            f"qualify in both: {percent(one['word makes it fire'])} over features, "
            f"{percent(one['over words']['word makes it fire'])} over words"
        )
    lines += ["", f"only features that fire on less than {percent(CEILING)} of their word's places"]
    for name, row in rows.items():
        two = row["below the ceiling"]
        cells = "".join(f"{w20b.show(two['rates'][rate]):>15}" for rate in w20b.RATES)
        lines.append(f"{name:<12}{two['features']:>9}{two['words']:>7}{cells}{w20b.lead(two):>16}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=experiment.__doc__)
    parser.add_argument("--save", action="store_true", help="update the saved result")
    save = parser.parse_args().save
    result = core.readable(experiment())
    print(summary(result))
    if save:
        path = core.HERE / "results" / "W20_models.json"
        path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
