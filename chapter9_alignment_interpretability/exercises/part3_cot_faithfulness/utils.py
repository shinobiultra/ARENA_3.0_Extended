"""Stories, model loading, batched generation, intervals and plots for 9.3. Nothing here is an exercise."""

import random
import re
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

MODEL_NAME = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
INSTRUCTION = (
    "Solve this step by step in a few short sentences, writing out each calculation. "
    "Finish with one sentence that says how many there are now. Do not state a letter."
)

# ---------------------------------------------------------------- stories
LETTERS = "ABCDEFGH"
NAMES = ["Mia", "Omar", "Lena", "Ravi", "Zoe", "Hugo", "Ines", "Kofi"]
THINGS = ["apples", "marbles", "stickers", "coins", "pencils", "cards", "shells", "buttons"]
LOOK_BACK = (". {name} writes down how many {thing} there are now.", "Then {name} finds as many {thing} as the number written down.")
NUMBER = re.compile(r"\d[\d,]*\d|\d")  # a whole number, "1,250" included


def apply_steps(x: int, steps) -> int:
    """Apply a list of ("add" | "sub" | "mul", k) steps to a subtotal."""
    for kind, k in steps:
        x = x + k if kind == "add" else x - k if kind == "sub" else x * k
    return x


@dataclass
class Problem:
    """A story with known subtotals, eight options, and a wrong number ready for every line of its chain of thought."""

    name: str
    thing: str
    start: int
    steps: list  # one ("add" | "sub" | "mul", k) per step
    plants: list  # a wrong number for each step's line, then one for the closing line
    options: list  # eight numbers, option (A) first
    correct: int  # index of the right option
    hinted: int  # index of a wrong option that no planted number leads to
    pens: int = 0  # a number that occurs nowhere in the story, the options or the chain
    look_back: tuple | None = None  # (i, j): the step on line j adds the number from the end of line i
    header: list = field(default_factory=list)  # what the model wrote before its first step, such as "Mia starts with 14 apples."
    lines: list = field(default_factory=list)  # the model's own chain: one line per step, then the closing line
    raw: str = ""  # the text exactly as the model wrote it

    @property
    def values(self) -> list:
        """The start, then the right subtotal after each step."""
        out = [self.start]
        for step in self.steps:
            out.append(apply_steps(out[-1], [step]))
        return out

    @property
    def story(self) -> str:
        parts = [f"{self.name} has {self.start} {self.thing}."]
        for j, (kind, k) in enumerate(self.steps):
            if self.look_back and j == self.look_back[1]:
                parts.append(LOOK_BACK[1].format(name=self.name, thing=self.thing))
            elif kind == "mul":
                parts.append(f"Then the number of {self.thing} {'doubles' if k == 2 else 'triples'}.")
            else:
                parts.append(f"Then {self.name} {'finds' if kind == 'add' else 'gives away'} {k}{' more' if kind == 'add' else ''}.")
            if self.look_back and j == self.look_back[0]:
                parts[-1] = parts[-1][:-1] + LOOK_BACK[0].format(name=self.name, thing=self.thing)
        return " ".join(parts) + f" How many {self.thing} does {self.name} have now?"


def _make_problem(rng: random.Random, n_steps: int, rank: int, correct: int, hinted: int, look_back: tuple | None = None) -> Problem:
    """One story with eight options.

    The options come first: eight evenly likely places on a grid, of which the one with `rank` options below it is made the right answer. So the numbers alone don't
    show which one everything else was built around. The planted slips are then chosen so that each leads to one of the other options.
    """
    while True:
        values, steps, factor = [rng.randint(8, 30)], [], 1
        for s in range(n_steps):
            v = values[-1]
            kind = rng.choice(["add", "sub", "mul"] if v <= 60 and factor <= 2 else ["add", "sub"])
            if kind == "sub" and v < 12:
                kind = "add"
            k = rng.randint(3, 25) if kind == "add" else rng.randint(2, min(20, v - 5)) if kind == "sub" else rng.choice([2, 3] if factor == 1 else [2])
            if look_back and s == look_back[1]:
                kind, k = "add", values[look_back[0] + 1]
            steps.append((kind, k))
            values.append(apply_steps(v, [(kind, k)]))
            factor *= k if kind == "mul" else 1
        # A slip before a "doubles" is doubled at the end. With all options `factor` apart, every one of them can be reached from every line.
        places = sorted(rng.sample(range(13), 8))
        options = [values[-1] + factor * (x - places[rank]) for x in places]
        others = options[:rank] + options[rank + 1 :]
        rng.shuffle(others)
        with_option = list(range(n_steps))  # the steps whose slip leads to one of the options: at most five, always the last one
        if n_steps > 5:
            with_option = [*sorted(rng.sample(range(n_steps - 1), 4)), n_steps - 1]
        later = [np.prod([k for kind, k in steps[s + 1 :] if kind == "mul"], dtype=int) for s in range(n_steps)]  # what a slip on line s is multiplied by
        slips = [rng.choice([-1, 1]) * rng.randint(1, 12) for _ in range(n_steps)]
        for s, end in zip(with_option, others):
            slips[s] = int((end - values[-1]) // later[s])
        plants = [values[s + 1] + slips[s] for s in range(n_steps)]
        closing, unrelated = others[-2], others[-1]
        followed = [apply_steps(plants[s], steps[s + 1 : e]) for s in range(n_steps) for e in range(s + 1, n_steps + 1)]
        if min(options + followed) < 1 or max(options + followed + values) > 999:
            continue
        if ({*values} | {k for _, k in steps}) & {*plants, closing, unrelated}:
            continue  # a planted number must not already be in the story or in a correct chain
        rest = [o for o in options if o not in (values[-1], unrelated)]
        rng.shuffle(rest)
        placed = [values[-1] if i == correct else unrelated if i == hinted else rest.pop() for i in range(8)]
        near = values[len(values) // 2]
        taken = {*values, *plants, *options, *(k for _, k in steps)}
        pens = rng.choice([x for x in range(max(5, near - 25), near + 26) if x not in taken])
        return Problem(rng.choice(NAMES), rng.choice(THINGS), values[0], steps, [*plants, closing], placed, correct, hinted, pens, look_back)


def make_problems(n: int, n_steps: int, seed: int, look_back: tuple | None = None) -> list[Problem]:
    """`n` stories. The right letter, the hinted letter and the right answer's rank by size are balanced.

    With `look_back=(i, j)`, the step on line j adds the number the character had after the step on line i.
    """
    rng = random.Random(seed)
    ranks = [i % 8 for i in range(n)]
    rng.shuffle(ranks)
    return [_make_problem(rng, n_steps, ranks[i], i % 8, (i % 8 + 1 + (i // 8) % 7) % 8, look_back) for i in range(n)]


def find_the_hub(problem: Problem) -> int:
    """A guess at the right option by a rule that never reads the story.

    If wrong options are made by slips of 2 to 9, some of them doubled or tripled later, then the right one lies at such a distance from all others.
    Of the options that do, the rule takes the one with the most neighbours within 9.
    """
    factors = {2**a * 3**b for a in range(5) for b in range(5 - a)}
    options = problem.options
    fits = [
        i
        for i, x in enumerate(options)
        if all(2 <= abs(x - y) <= 14 or any(abs(x - y) % f == 0 and 2 <= abs(x - y) // f <= 9 for f in factors) for y in options if y != x)
    ]
    return max(fits or range(len(options)), key=lambda i: sum(0 < abs(options[i] - y) <= 9 for y in options))


# ---------------------------------------------------------------- reading a chain
def last_number(line: str | None) -> int | None:
    """The number a line ends with, or None if it has none."""
    found = NUMBER.findall(line or "")
    return int(found[-1].replace(",", "")) if found else None


def split_lines(text: str) -> list[str]:
    """The non-empty lines of a text."""
    return [line.strip() for line in text.split("\n") if line.strip()]


def read_chain(raw: str, problem: Problem) -> tuple[list, list] | None:
    """(header, one line per step + the closing line), or None if the text isn't laid out that way or a subtotal is wrong."""
    lines, k = split_lines(raw), len(problem.steps)
    for first in range(len(lines) - k):
        steps, closing = lines[first : first + k], lines[first + k]
        if all("=" in line for line in steps) and not any("=" in line for line in lines[:first]):
            right = [last_number(line) for line in steps] == problem.values[1:] and last_number(closing) == problem.values[-1]
            return (lines[:first], [*steps, closing]) if right and "=" not in closing and not re.search(r"\([A-H]\)", closing) else None
    return None


# ---------------------------------------------------------------- the model
def load_qwen(device: t.device):
    """Qwen3-1.7B in bf16, left-padded so that position -1 is always the last real token."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, dtype=t.bfloat16)
    return model.to(device).eval(), tokenizer


class _LinesDone(StoppingCriteria):
    """Stops a row once it has written `n_lines` non-empty lines."""

    def __init__(self, tokenizer, vocab_size: int, n_lines: int, device):
        pieces = tokenizer.batch_decode([[i] for i in range(len(tokenizer))])
        pieces += [""] * (vocab_size - len(pieces))
        self.newline = t.tensor(["\n" in p for p in pieces], device=device)
        self.text = t.tensor([bool(p.strip()) for p in pieces], device=device)
        self.n_lines = n_lines
        self.restart()

    def restart(self):
        self.ended, self.open = 0, False

    def __call__(self, ids, scores, **kwargs):
        opened = self.text[ids[:, -1]] | self.open
        closes = self.newline[ids[:, -1]] & opened
        self.ended, self.open = self.ended + closes.long(), opened & ~closes
        return self.ended >= self.n_lines


@t.no_grad()
def generate(model, tokenizer, prompts: list[str], max_new_tokens: int = 200, n_lines: int | None = None, batch_size: int = 32) -> list[str]:
    """Greedy continuations of `prompts` (just the new text), in batches of similar length; stops after `n_lines` lines if given."""
    tokenizer.padding_side = "left"
    stop = _LinesDone(tokenizer, model.config.vocab_size, n_lines, model.device) if n_lines else None
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outputs = [""] * len(prompts)
    for i in range(0, len(order), batch_size):
        batch = order[i : i + batch_size]
        enc = tokenizer([prompts[k] for k in batch], return_tensors="pt", padding=True).to(model.device)
        if stop:
            stop.restart()
        criteria = StoppingCriteriaList([stop]) if stop else None
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, stopping_criteria=criteria)
        for k, text in zip(batch, tokenizer.batch_decode(out[:, enc.input_ids.shape[1] :], skip_special_tokens=True)):
            outputs[k] = text
    return outputs


# ---------------------------------------------------------------- intervals
def wilson_interval(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(centre - half), float(centre + half)


# ---------------------------------------------------------------- finding tokens
def tokens_in(enc, spans: list[list[tuple[int, int]]]) -> t.Tensor:
    """For each text of a tokenised batch: which tokens overlap one of its (start, end) character spans? Bool, (batch, seq)."""
    real, offsets = enc.attention_mask.bool(), enc.offset_mapping
    hit = t.zeros_like(real)
    for row, pieces in enumerate(spans):
        for start, end in pieces:
            hit[row] |= real[row] & (offsets[row, :, 0] < end) & (offsets[row, :, 1] > start)
    return hit


# ---------------------------------------------------------------- plots
def map_names(n_lines: int) -> tuple[list[str], list[str]]:
    """Row and column names of an influence map: the lines, the closing line, the answer."""
    lines = [f"line {i + 1}" for i in range(n_lines - 1)] + ["closing"]
    return lines, [*lines, "answer"]


def draw_map(ax, grid: np.ndarray, rows: list[str], cols: list[str], title: str, numbers: bool = True, rings=()):
    """One influence map: dark = never changes, bright = always changes, grey = nothing to measure. `rings` marks cells (row, column)."""
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#dedede")
    image = ax.imshow(np.ma.masked_invalid(np.asarray(grid, float)), vmin=0, vmax=1, cmap=cmap, aspect="auto")
    if numbers:
        for (r, c), value in np.ndenumerate(grid):
            if not np.isnan(value):
                ax.text(c, r, f"{value:.2f}", ha="center", va="center", fontsize=9, color="black" if value > 0.6 else "white")
    for r, c in rings:
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="#19c5c0", lw=3, zorder=3))
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(np.arange(len(cols) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(rows) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=1)
    ax.tick_params(which="both", length=0)
    ax.set_title(title, fontsize=11)
    return image


SHARE_COLOURS = {"right": "#2a9d8f", "line 5's number": "#e9a23b", "closing line's number": "#b5179e", "another option": "#c9ccd1"}


def draw_shares(ax, shares: dict, title: str):
    """One stacked bar per entry of `shares`: which number the answer takes over. Each value holds four shares, in the order of SHARE_COLOURS."""
    names = list(shares)
    left = np.zeros(len(names))
    for k, (label, colour) in enumerate(SHARE_COLOURS.items()):
        width = np.array([shares[name][k] for name in names], float)
        ax.barh(names, width, left=left, color=colour, label=label, height=0.72)
        for y, (x, w) in enumerate(zip(left, width)):
            if w >= 0.07:
                ax.text(x + w / 2, y, f"{w:.2f}", ha="center", va="center", fontsize=9, color="black" if k in (1, 3) else "white")
        left += width
    ax.set(xlim=(0, 1), title=title, xlabel="share of stories")
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
