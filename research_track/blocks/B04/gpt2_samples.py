"""Texts that GPT-2 Small wrote itself. Each goes on from one of the openings below.

W17 needs text that has nothing to do with our pages, and everybody who works on it has GPT-2. We
read all 100 texts and kept 42 of them. We left out those that name real people or people who could
be real, and those about violence, sex, drugs, illness, politics or religion. This writes all 100
again and prints them:

    python -m research_track.blocks.B04.gpt2_samples
"""

from __future__ import annotations

import json

import torch
from torch import Tensor

from . import gpt2_core as core

FILE = core.HERE / "gpt2_samples.json"
SEED, NEW_TOKENS, TOP_P = 0, 150, 0.95
LENGTH = 127  # tokens of each text that we use, after the beginning-of-text token
OPENINGS = """
How to repair a flat bicycle tire:
The recipe needs two eggs, a cup of flour and
Our hike started at the lake and
The weather this weekend will be
Once upon a time, a small dragon
The old lighthouse stood on
To plant tomatoes, you first
Dear neighbors, the street party
The museum opened a new room with
My laptop keeps crashing when
The river floods every spring because
"Where is my umbrella?" she asked.
The train to the coast leaves
Bees find their way back to the hive by
This camera is lighter than
Rules of the game: each player
The bakery on the corner sells
In the desert, the nights are
Review: these headphones
The carpenter measured the table and
A triangle has three sides, and
The library will be closed on
Volcanoes form when
Step 1: Fold the paper in half.
The cat jumped onto the kitchen counter and
Our school garden now has
The software update fixes
On the farm, the day begins
The moon looks larger near the horizon because
I bought this tent for
The concert hall was built from
Snow fell all night, and in the morning
Question: Why does bread rise? Answer:
The ferry crosses the bay
A good pair of running shoes
The clock in the kitchen stopped
Whales sing in order to
The city plans to build a bridge
For the soup, chop the onions and
The robot rolled down the hallway and
The price of coffee rose
My grandmother's piano has
Glass is made from
The students painted the wall
The mountain path was steep, so
Penguins keep warm by
The hotel room had a view of
To clean a wool sweater,
The baseball game went into extra innings when
Sailors used the stars to
The new phone comes with
A letter from the landlord: the elevator
Rice grows best in
The painting shows a boat on
The astronomers pointed the telescope at
Chapter 1. The village by the sea
The kitchen smelled of cinnamon and
Maps of the island show
The store offers a refund if
The puppy learned to
Paper was invented in
The orchestra tuned its instruments while
The garden fence needs
Rain is good for
The bus driver waited until
A spider spins its web by
The class is about
Chess players often
The market opens at six, and
The wooden ship was found in
This jacket keeps you dry because
The soccer team trained
In winter, the lake freezes and
The engineer checked the engine and
The forest floor is covered with
Tickets for the zoo cost
The violin is smaller than the viola, and
Tea was brought to the table and
The birds fly south when
The report compares three kinds of batteries:
The baker's daughter wanted to
The roof leaked, so we
Solar panels turn sunlight into
The children built a castle of
The box contains the following parts:
Deep in the cave, the explorers
The bridge was painted green in order to
A bar of chocolate should be stored
The farmer sold his horses and
The dictionary defines the word
Yesterday I tried to
The factory makes chairs and
The potter shaped the clay into
Most earthquakes happen along
The tailor cut the cloth and
The website lets you
The pond behind our house
The first snow of the year
The key did not fit the lock, so
The apples were ripe, and
""".strip().splitlines()


@torch.no_grad()
def write() -> dict[str, str]:
    """Let GPT-2 go on from every opening, all at once. Returns the whole texts, openings included."""
    tokenizer, model = core.load()
    rows = [[tokenizer.bos_token_id, *tokenizer(opening).input_ids] for opening in OPENINGS]
    longest = max(map(len, rows))
    # Short openings get padding on the left, which GPT-2 doesn't see
    padding = [longest - len(row) for row in rows]
    tokens = torch.tensor(
        [[tokenizer.eos_token_id] * pad + row for pad, row in zip(padding, rows, strict=True)]
    )
    mask = torch.tensor([[0] * pad + [1] * (longest - pad) for pad in padding])
    torch.manual_seed(SEED)
    new = model.generate(
        tokens,
        attention_mask=mask,
        max_new_tokens=NEW_TOKENS,
        min_new_tokens=NEW_TOKENS,
        do_sample=True,
        top_p=TOP_P,
        top_k=0,
        pad_token_id=tokenizer.eos_token_id,
    )
    return {
        opening: tokenizer.decode(row[pad + 1 :])
        for opening, row, pad in zip(OPENINGS, new, padding, strict=True)
    }


def windows() -> Tensor:
    """The saved texts, as [text, 128]. Each starts with a beginning-of-text token."""
    tokenizer, _ = core.load()
    texts = json.loads(FILE.read_text(encoding="utf-8"))
    rows = [[tokenizer.bos_token_id, *tokenizer(text).input_ids[:LENGTH]] for text in texts]
    return torch.tensor(rows)


if __name__ == "__main__":
    print(json.dumps(write(), indent=1, ensure_ascii=False))
