"""W55: sixty-four labs rebuild one result from the same paragraph.

The paragraph leaves six choices open. Each lab settles them in its own way, and lab
(0, 0, 0, 0, 0, 0) makes every choice as the original did.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import combinations, product

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import common as core

EXAMPLES = {
    "capital": "The capital of France is Paris. The capital of Japan is Tokyo. "
    "The capital of Italy is Rome. The capital of x is",
    "language": "In France people speak French. In Italy people speak Italian. "
    "In Japan people speak Japanese. In x people speak",
}


def pairs(text: str) -> dict[str, str]:
    return dict(item.split(": ") for item in " ".join(text.split()).split(", "))


# The same countries as in W26. Every answer is a single token.
ANSWERS = {
    "capital": pairs("""
        Germany: Berlin, Spain: Madrid, Russia: Moscow, China: Beijing, England: London,
        Egypt: Cairo, Greece: Athens, Canada: Ottawa, Australia: Canberra, Ireland: Dublin,
        Austria: Vienna, Poland: Warsaw, Sweden: Stockholm, Norway: Oslo, Turkey: Ankara,
        Thailand: Bangkok, Portugal: Lisbon, Cuba: Havana, Peru: Lima, Iran: Tehran,
        Iraq: Baghdad, Syria: Damascus, Hungary: Budapest, Denmark: Copenhagen,
        Finland: Helsinki, Belgium: Brussels, Netherlands: Amsterdam, Korea: Seoul,
        Ukraine: Kiev, Chile: Santiago, Israel: Jerusalem, Pakistan: Islamabad,
        Scotland: Edinburgh, Wales: Cardiff, Switzerland: Bern, Afghanistan: Kabul,
        Lebanon: Beirut, Philippines: Manila, Indonesia: Jakarta, Libya: Tripoli,
        Tunisia: Tunis, Jamaica: Kingston"""),
    "language": pairs("""
        Germany: German, Spain: Spanish, Russia: Russian, China: Chinese, Greece: Greek,
        Poland: Polish, Sweden: Swedish, Norway: Norwegian, Turkey: Turkish, Thailand: Thai,
        Portugal: Portuguese, Cuba: Spanish, Peru: Spanish, Iran: Persian, Iraq: Arabic,
        Syria: Arabic, Hungary: Hungarian, Denmark: Danish, Finland: Finnish,
        Ukraine: Ukrainian, Chile: Spanish, Israel: Hebrew, Egypt: Arabic, Austria: German,
        Lebanon: Arabic, Korea: Korean, Netherlands: Dutch, Wales: Welsh"""),
}
# What each open choice is about, what the original did, and what another lab might do.
CHOICES = {
    "start token before the name": (True, False),
    "space before the name": (True, False),
    "layer 4 is the state after": (4, 5),
    "layer 1 is the state before block": (1, 2),
    "start token before the prompt": (True, False),
    "counts as an answer": ("next token", "first whole word"),
}
SHORT = (
    "start token\nbefore the name",
    "space\nbefore the name",
    "what “layer 4” means",
    "what “layer 1” means",
    "start token\nbefore the prompt",
    "next token or\nfirst whole word",
)
START, SPACE, READ, WRITE, PROMPT, WORD = range(6)
NEW_WORDS = 5  # tokens we let GPT-2 write when a lab reads whole words


def twin_changes(scores: Tensor, choice: int) -> Tensor:
    """For one choice, compare every lab with the lab that differs from it in nothing else.

    `scores` has one axis of size 2 per choice, and index 0 is what the original did. Return one
    change per pair of labs, in one flat list: the score of the lab that chose differently minus
    the score of its twin that chose like the original.
    """
    return (scores.select(choice, 1) - scores.select(choice, 0)).flatten()


def leftover(scores: Tensor, settled: Sequence[int]) -> float:
    """How far from the original are the labs, once the paragraph settles these choices?

    Keep the labs that make every choice in `settled` as the original did. Return the average
    distance (always positive) between their scores and the original's.
    """
    kept = scores[tuple(0 if axis in settled else slice(None) for axis in range(scores.ndim))]
    return (kept - scores[(0,) * scores.ndim]).abs().mean().item()


# Sixty-four labs


class Prompt:
    """The prompt with one marked word. Tokens before the mark can't see it, so we run them once."""

    def __init__(self, text: str, start: bool) -> None:
        ids = core.tokens(text, start)
        (mark,) = core.tokens(" x", start=False)
        place = max(i for i, token in enumerate(ids) if token == mark)
        embedded = core.embed(torch.tensor([ids]))
        self.after, self.length, self.earlier = embedded[:, place:], len(ids), []
        resid = embedded[:, :place]
        for block in range(core.LAYERS):
            resid, kept = core.run_block(block, resid)
            self.earlier.append(kept)

    def complete(self, states: Tensor, before_block: int) -> Tensor:
        """Put one state per row in the marked place. Return the tokens GPT-2 writes next."""
        _, model = core.load()
        resid = self.after.expand(len(states), -1, -1)
        cache = []
        for block in range(core.LAYERS):
            if block == before_block:
                resid = torch.cat([states[:, None], resid[:, 1:]], dim=1)
            resid, kept = core.run_block(block, resid, self.earlier[block])
            cache.append(kept)
        written = [core.next_word(resid[:, -1]).argmax(-1)]
        for step in range(NEW_WORDS - 1):
            position = torch.tensor([self.length + step])
            resid = (model.transformer.wte(written[-1]) + model.transformer.wpe(position))[:, None]
            for block in range(core.LAYERS):
                resid, cache[block] = core.run_block(block, resid, cache[block])
            written.append(core.next_word(resid[:, -1]).argmax(-1))
        return torch.stack(written, dim=1)


def name_states(names: Sequence[str], space: bool, start: bool) -> Tensor:
    """The state of each name's last token as `[blocks run, name, 768]`, for 0 to 5 blocks."""
    rows = []
    for name in names:
        resid = core.embed(torch.tensor([core.tokens(" " * space + name, start)]))
        kept = [resid[0, -1]]
        for block in range(max(CHOICES["layer 4 is the state after"])):
            resid, _ = core.run_block(block, resid)
            kept.append(resid[0, -1])
        rows.append(torch.stack(kept))
    return torch.stack(rows, dim=1)


def first_word(text: str) -> str:
    return (text.replace(",", " ").replace(".", " ").split() or [""])[0]


def alike(states: Tensor) -> dict:
    """How long are the kept states, and how similar are those of two different countries?"""
    unit = states / states.norm(dim=-1, keepdim=True)
    rows, columns = torch.triu_indices(len(states), len(states), offset=1)
    cosines = (unit @ unit.T)[rows, columns]
    return {
        "length": states.norm(dim=-1).mean().item(),
        "cosine, median": cosines.median().item(),
        "cosine, lowest": cosines.min().item(),
    }


@torch.no_grad()
def every_lab(question: str = "capital") -> tuple[Tensor, dict]:
    """Run all 64 labs. Return hits as `[2, 2, 2, 2, 2, 2, country]` and what the states look like."""
    tokenizer, _ = core.load()
    answers = ANSWERS[question]
    right = torch.tensor([core.tokens(f" {word}", start=False)[0] for word in answers.values()])
    options = list(CHOICES.values())
    prompts = {start: Prompt(EXAMPLES[question], start) for start in options[PROMPT]}
    hits = torch.zeros(*(2,) * len(CHOICES), len(answers), dtype=torch.bool)
    looks, replies = {}, {}
    for (i, start), (j, space) in product(enumerate(options[START]), enumerate(options[SPACE])):
        states = name_states(list(answers), space, start)
        if space:
            looks["with the start token" if start else "without it"] = alike(states[4])
        settings = (enumerate(options[axis]) for axis in (READ, WRITE, PROMPT))
        for (k, read), (m, write), (n, begin) in product(*settings):
            written = prompts[begin].complete(states[read], write)
            words = [first_word(tokenizer.decode(row)) for row in written.tolist()]
            hits[i, j, k, m, n, 0] = written[:, 0] == right
            hits[i, j, k, m, n, 1] = torch.tensor(
                [word == answer for word, answer in zip(words, answers.values(), strict=True)]
            )
            if (j, k, m, n) == (0, 0, 0, 0):
                replies["with the start token" if start else "without it"] = words
    return hits, {"states": looks, "first words": replies}


def experiment(
    twin_changes: Callable[[Tensor, int], Tensor] = twin_changes,
    leftover: Callable[[Tensor, Sequence[int]], float] = leftover,
    question: str = "capital",
) -> dict:
    """Let 64 labs follow the same paragraph, and find the sentence that was missing from it."""
    hits, seen = every_lab(question)
    scores = hits.double().mean(-1)
    original = scores[(0,) * scores.ndim].item()
    names = list(CHOICES)
    moves = {}
    for axis, name in enumerate(names):
        changes = torch.as_tensor(twin_changes(scores, axis)).double()
        only = [0] * len(names)
        only[axis] = 1
        moves[name] = {
            "typical size": changes.abs().mean().item(),
            "average": changes.mean().item(),
            "lowest": changes.min().item(),
            "highest": changes.max().item(),
            "alone, from the original": scores[tuple(only)].item() - original,
        }
    sentences = {}
    for count in (0, 1, 2):
        for settled in combinations(range(len(names)), count):
            kept = scores[tuple(0 if a in settled else slice(None) for a in range(scores.ndim))]
            sentences[" + ".join(names[a] for a in settled) or "nothing"] = {
                "distance": float(leftover(scores, settled)),
                "lowest": kept.min().item(),
                "highest": kept.max().item(),
            }
    return {
        "question": question,
        "countries": hits.shape[-1],
        "original": original,
        "original, interval": core.wilson(int(hits[(0,) * 6].sum()), hits.shape[-1]),
        "scores": scores.flatten().tolist(),
        "moves": moves,
        "sentences": sentences,
        **seen,
    }


# What we print and draw


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def points(value: float) -> str:
    return f"{100 * value:+.0f}".replace("-", "\N{MINUS SIGN}").replace("+0", "0")


def ranked(result: dict, count: int) -> list[tuple[str, dict]]:
    """The sentences that settle `count` choices, best first."""
    rows = [(k, v) for k, v in result["sentences"].items() if k.count(" + ") == count - 1]
    rows = [row for row in rows if row[0] != "nothing"]
    return sorted(rows, key=lambda row: row[1]["distance"])


def summary(result: dict) -> str:
    scores, original = torch.tensor(result["scores"]), result["original"]
    close = int(((scores - original).abs() <= 0.1 + 1e-9).sum())
    lines = [
        f"The original names the {result['question']} for {percent(original)} of "
        f"{result['countries']} countries.",
        f"{len(scores)} labs follow the same paragraph and get {percent(scores.min().item())} to "
        f"{percent(scores.max().item())}. {int((scores == 0).sum())} of them get exactly 0%, and "
        f"{close} land within ten points of the original.",
        "",
        f"{'if a lab chooses differently':<36}{'typical size':>13}{'average':>9}"
        f"{'from':>6}{'to':>6}{'alone':>7}",
    ]
    for name, row in result["moves"].items():
        lines.append(
            f"{name:<36}{100 * row['typical size']:>13.0f}{points(row['average']):>9}"
            f"{points(row['lowest']):>6}{points(row['highest']):>6}"
            f"{points(row['alone, from the original']):>7}"
        )
    lines += ["", f"{'settle this in the paragraph':<70}{'distance left':>14}{'labs get':>14}"]
    nothing = ("nothing", result["sentences"]["nothing"])
    for name, row in [nothing, *ranked(result, 1), *ranked(result, 2)[:3]]:
        span = f"{percent(row['lowest'])} to {percent(row['highest'])}"
        lines.append(f"{name:<70}{100 * row['distance']:>14.0f}{span:>14}")
    lines += ["", f"{'the state of the name after 4 blocks':<38}{'length':>8}{'cosine of two countries':>26}"]
    for name, row in result["states"].items():
        lines.append(f"{name:<38}{row['length']:>8,.0f}{row['cosine, median']:>26.3f}")
    for name, words in result["first words"].items():
        lines.append(f"first answers {name}: {', '.join(words[:6])}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Every lab's score in order, and how much each choice moves a lab."""
    scores = torch.tensor(result["scores"]).view((2,) * len(CHOICES))
    start = torch.zeros_like(scores, dtype=torch.bool)
    start[0] = True
    order = scores.flatten().argsort(stable=True)
    values, colors = 100 * scores.flatten()[order], start.flatten()[order]
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(9.6, 4.2), width_ratios=(1.75, 1), layout="constrained"
    )
    ranks = torch.arange(len(values))
    for with_token, color, label in (
        (True, core.BLUE, "start token before the country's name"),
        (False, core.ORANGE, "no start token"),
    ):
        chosen = colors == with_token
        left.scatter(ranks[chosen], values[chosen], s=26, color=color, label=label, zorder=3)
    place = int((order == 0).nonzero())
    left.scatter([place], [values[place]], s=120, facecolors="none", edgecolors=core.INK, zorder=4)
    left.annotate(
        f"the original, {values[place]:.0f}%",
        (place, float(values[place])),
        xytext=(-14, 12),
        textcoords="offset points",
        ha="right",
        color=core.INK,
    )
    left.set_ylim(-4, 100)
    left.set_xticks([])
    left.set_xlabel(f"{len(values)} labs, sorted by result", color=core.MUTED)
    left.set_ylabel(f"GPT-2 names the {result['question']} (%)", color=core.MUTED)
    left.legend(frameon=False, loc="upper left", labelcolor=core.INK)
    core.style(left, grid="y")
    rows = list(result["moves"].values())
    right.barh(range(len(rows)), [100 * r["typical size"] for r in rows], 0.55, color=core.INK)
    for y, row in enumerate(rows):
        size = 100 * row["typical size"]
        right.text(size + 1, y, f"{size:.0f}", va="center", color=core.INK)
    right.set_yticks(range(len(rows)), SHORT)
    right.invert_yaxis()
    right.set_xlim(0, 1.2 * max(100 * r["typical size"] for r in rows) + 1)
    right.set_xlabel("How far one choice moves a lab (points)", color=core.MUTED)
    core.style(right)
    right.tick_params(axis="y", colors=core.INK)
    return core.titled(figure, "Sixty-four labs followed the same paragraph")


# Checks for the two exercises


def check(
    twin_changes: Callable[[Tensor, int], Tensor], leftover: Callable[[Tensor, Sequence[int]], float]
) -> None:
    generator = torch.Generator().manual_seed(0)
    scores = torch.rand(2, 2, 2, generator=generator, dtype=torch.float64)
    kept = scores.clone()
    for choice in range(3):
        answer = torch.as_tensor(twin_changes(scores, choice))
        assert_close(scores, kept, msg="Your function changed `scores` itself.")
        assert answer.numel() == 4, "Eight labs make four pairs of twins, so return four changes."
        labs = list(product((0, 1), repeat=3))
        wanted = torch.stack(
            [
                scores[lab[:choice] + (1,) + lab[choice + 1 :]] - scores[lab]
                for lab in labs
                if lab[choice] == 0
            ]
        )
        got, wanted = answer.double().flatten().sort().values, wanted.sort().values
        assert not torch.allclose(got, (-wanted).sort().values), (
            "Subtract the lab that chose like the original, not the other way round."
        )
        assert_close(got, wanted, msg="Compare each lab with the one that differs in this choice only.")
    settled = {(): 8, (1,): 4, (0, 2): 2, (0, 1, 2): 1}
    for choices, count in settled.items():
        labs = [lab for lab in product((0, 1), repeat=3) if not any(lab[c] for c in choices)]
        assert len(labs) == count
        far = torch.stack([(scores[lab] - scores[0, 0, 0]).abs() for lab in labs]).mean().item()
        signed = torch.stack([scores[lab] - scores[0, 0, 0] for lab in labs]).mean().item()
        answer = float(leftover(scores, choices))
        if choices == (0, 1, 2):
            assert abs(answer) < 1e-9, "With every choice settled only the original is left."
        else:
            assert abs(answer - abs(signed)) > 1e-6 or abs(far - abs(signed)) < 1e-6, (
                "Take the size of each distance before you average. Labs above and below cancel."
            )
        assert abs(answer - far) < 1e-6, (
            "Keep only the labs that agree with the original on `settled`, then average how far "
            "their scores are from the original's."
        )


BROKEN = '''
def broken_twin_changes(scores, choice):
    changes = scores.select(choice, 1) - scores.select(choice, 0)
    return changes.mean().reshape(1)
'''
BROKEN_RUN = "w55.experiment(twin_changes=broken_twin_changes)"


if __name__ == "__main__":
    core.command("W55", experiment, summary, draw)
