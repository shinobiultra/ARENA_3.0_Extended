"""W01, second exercise: how far does the swap move the scores, and is that because we asked?

The same swap of the hour as in W01, under two questions: one about the hour, one about the other
fact. We measure how far the scores move from the old hour to the new one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w01
from . import gpt2_core as core

MODELS = "GPT-2", "SmolLM2"  # Qwen2.5 needs more time, see w01_models
DEPTHS = 1 / 2, 2 / 3, 3 / 4, 5 / 6, 11 / 12  # blocks 6, 8, 9, 10 and 11 of GPT-2
ASKED, UNASKED = "asked for the hour", "asked for the other fact"
# How much is there to move if we ask for the other fact? We type the new hour there, too.
TYPED = "typing the hour, asked for the other fact"

Run = Callable[[Tensor], Tensor]
Measure = Callable[..., Tensor]


def how_far(
    run: Callable[[Tensor], Tensor],
    asked: Tensor,
    unasked: Tensor,
    position: int,
    donors: Tensor,
    old: Tensor,
    new: Tensor,
    typed: Tensor,
) -> Tensor:
    """Swap one word's state under two questions. For each sentence, return how far the swap moves
    the scores from the old hour to the new one: 0 is not at all, and 1 is as far as if the new
    hour had been typed. Return `[2, sentence]`, first for `asked`, then for `unasked`, both on
    the same scale.

    `asked` and `unasked` are states, [sentence, word, width], and `donors` is [sentence, width].
    `run` returns scores for the next word, [sentence, vocabulary]. `typed` holds these scores for
    the sentences where the new hour was typed. `old` and `new` are the two hours' token ids.
    """
    row = torch.arange(len(old))

    def lead(scores: Tensor) -> Tensor:
        return scores[row, old] - scores[row, new]

    def moved(states: Tensor) -> Tensor:
        edited = states.clone()
        edited[:, position] = donors
        return lead(run(states)) - lead(run(edited))

    full_way = lead(run(asked)) - lead(typed)
    return torch.stack([moved(asked), moved(unasked)]) / full_way


# One model, stopped just before one block


class Rest:
    """Runs a model from one block to the end. It doesn't run states again that it knows."""

    def __init__(self, model: decoders.Decoder, block: int) -> None:
        self.model, self.block = model, block
        self.known: list[tuple[Tensor, Tensor]] = []

    def __call__(self, states: Tensor) -> Tensor:
        for seen, scores in self.known:
            if torch.equal(states, seen):
                return scores.clone()  # so that nobody can write into ours
        scores = self.model.lens(self.model.run_from(self.block, states)[:, -1])
        self.known.append((states.clone(), scores))
        return scores.clone()


def with_questions(
    model: decoders.Decoder, frame: w01.Frame, pairs: Sequence[tuple[int, int]]
) -> dict:
    """States and scores for the sentences under both questions, and for their twins."""
    texts = w01.write(frame, pairs)
    twins = w01.write(frame, pairs, hours_on=5)
    tokens = {
        ASKED: model.encode([text + frame.about_hour for text in texts]),
        UNASKED: model.encode([text + frame.about_other for text in texts]),
        "twin": model.encode([twin + frame.about_hour for twin in twins]),
        TYPED: model.encode([twin + frame.about_other for twin in twins]),
    }
    states = {name: model.states(one) for name, one in tokens.items()}
    scores = {name: model.lens(one[:, -1, -1]) for name, one in states.items()}
    place = w01.place_that_differs(tokens[ASKED], tokens["twin"])
    others = torch.tensor([model.token(f" {frame.others[other]}") for _, other in pairs])
    old, new = tokens[ASKED][:, place], tokens["twin"][:, place]
    right = (scores[ASKED].argmax(-1) == old) & (scores[UNASKED].argmax(-1) == others)
    return {
        "states": states,
        "scores": scores,
        "place": place,
        "old": old,
        "new": new,
        "right": right,
        "hour": torch.tensor([hour for hour, _ in pairs]),
    }


def one_frame(
    model: decoders.Decoder, found: dict, blocks: Sequence[int], how_far: Measure
) -> dict:
    """How far each swap moves each sentence that we count, `[block, 2, sentence]`. `found` comes
    from `with_questions`."""
    states, scores, place = found["states"], found["scores"], found["place"]
    shares, changes, becomes = [], [], []
    for block in blocks:
        rest = Rest(model, block)
        asked, unasked = states[ASKED][:, block], states[UNASKED][:, block]
        donors = states["twin"][:, block, place]
        rest.known = [(asked.clone(), scores[ASKED]), (unasked.clone(), scores[UNASKED])]
        share = how_far(
            rest,
            asked.clone(),
            unasked.clone(),
            place,
            donors,
            found["old"],
            found["new"],
            scores["twin"],
        )
        shares.append(torch.as_tensor(share))
        changes.append(
            torch.stack(
                [w01.answer_changes(rest, one.clone(), place, donors) for one in (asked, unasked)]
            )
        )
        swapped = asked.clone()
        swapped[:, place] = donors
        becomes.append(rest(swapped).argmax(-1) == found["new"])
    right = found["right"]
    start, end, other_start, other_end = (
        w01.lead(scores[one], found["old"], found["new"]) for one in (ASKED, "twin", UNASKED, TYPED)
    )
    return {
        "of": len(right),
        "tie": (start / (start - end))[right],
        "typed": ((other_start - other_end) / (start - end))[right],
        "hours": found["hour"][right],
        "shares": torch.stack(shares)[..., right],
        "changes": torch.stack(changes)[..., right],
        "becomes": torch.stack(becomes)[..., right],
    }


# Averages


def over_hours(values: Tensor, hours: Tensor, draws: int = 4000) -> list[float]:
    """A 95% interval for a mean. Sentences with the same hour stay together in every draw."""
    groups = hours.unique()
    sums = torch.stack([values[hours == one].sum() for one in groups])
    counts = torch.stack([(hours == one).sum() for one in groups]).float()
    generator = torch.Generator().manual_seed(0)
    picks = torch.randint(len(groups), (draws, len(groups)), generator=generator)
    means = sums[picks].sum(1) / counts[picks].sum(1)
    return means.quantile(torch.tensor([0.025, 0.975])).tolist()


def pool(frames: dict[str, dict], blocks: Sequence[int], layers: int) -> dict:
    """Averages over all frames, and the same averages for each frame alone."""
    shares = torch.cat([one["shares"] for one in frames.values()], dim=-1)
    changes = torch.cat([one["changes"] for one in frames.values()], dim=-1)
    hours = torch.cat([one["hours"] for one in frames.values()])
    ties = torch.cat([one["tie"] for one in frames.values()])
    typed = torch.cat([one["typed"] for one in frames.values()])
    gap = shares[:, 0] - shares[:, 1]
    return {
        "blocks": list(blocks),
        "of blocks": layers,
        "sentences": len(hours),
        "of": sum(one["of"] for one in frames.values()),
        ASKED: shares[:, 0].mean(-1).tolist(),
        UNASKED: shares[:, 1].mean(-1).tolist(),
        TYPED: typed.mean().item(),
        "difference": gap.mean(-1).tolist(),
        "interval": [over_hours(row, hours) for row in gap],
        "answers that change": changes.sum(-1).T.tolist(),
        "the two hours tie at": ties.mean().item(),
        "frames": {
            name: {
                "sentences": len(one["hours"]),
                ASKED: one["shares"][:, 0].mean(-1).tolist(),
                UNASKED: one["shares"][:, 1].mean(-1).tolist(),
                TYPED: one["typed"].mean().item(),
            }
            for name, one in frames.items()
        },
    }


def unchanged(frames: dict[str, dict]) -> dict:
    """For each block, only the sentences that keep their answer when we ask for the hour."""
    shares, changes, becomes, hours = (
        torch.cat([one[key] for one in frames.values()], dim=-1)
        for key in ("shares", "changes", "becomes", "hours")
    )
    typed = torch.cat([one["typed"] for one in frames.values()])
    rows = []
    for share, changed, new in zip(shares, changes[:, 0], becomes, strict=True):
        asked, unasked = share[:, ~changed]
        row: dict = {"sentences": len(asked), "changed to the new hour": int((changed & new).sum())}
        if len(asked):
            row |= {
                ASKED: asked.mean().item(),
                UNASKED: unasked.mean().item(),
                TYPED: typed[~changed].mean().item(),
                "interval": over_hours(asked - unasked, hours[~changed]),
                "sentences where asking matters": int((asked > unasked).sum()),
            }
        rows.append(row)
    return {"unchanged answers": rows}


@torch.no_grad()
def experiment(
    how_far: Measure = how_far,
    models: Sequence[str] = MODELS,
    frames: int = 4,
    pairs: Sequence[tuple[int, int]] = w01.PAIRS,
) -> dict:
    """Swap the hour under both questions, late in each model."""
    result = {}
    for name in models:
        model = decoders.load(name)
        blocks = [model.at_depth(share) for share in DEPTHS]
        found = {
            frame: one_frame(
                model, with_questions(model, w01.FRAMES[frame], pairs), blocks, how_far
            )
            for frame in list(w01.FRAMES)[:frames]
        }
        result[name] = pool(found, blocks, model.layers) | unchanged(found)
    return result


# What we print and draw


def percent(share: float) -> str:
    shown = f"{100 * share:.0f}%"
    return "0%" if shown == "-0%" else shown


def points(share: float) -> str:
    """A difference between two percentages."""
    shown = f"{100 * share:+.0f}"
    return "0" if shown in ("+0", "-0") else shown


def depth(row: dict, index: int) -> str:
    return percent(row["blocks"][index] / row["of blocks"])


def table(row: dict) -> list[str]:
    """One model: the pooled numbers for each block, then the frames."""
    columns = range(len(row["blocks"]))
    lines = {
        "just before block": [str(block) for block in row["blocks"]],
        "that's this much of the depth": [depth(row, one) for one in columns],
        ASKED: [percent(one) for one in row[ASKED]],
        UNASKED: [percent(one) for one in row[UNASKED]],
        "difference, in points": [points(one) for one in row["difference"]],
        "  95% interval over hours": [
            f"{points(low)} to {points(high)}" for low, high in row["interval"]
        ],
        "best word changes, asked": [str(one) for one in row["answers that change"][0]],
        "best word changes, not asked": [str(one) for one in row["answers that change"][1]],
    }
    for name, frame in row["frames"].items():
        lines[f"  {name} ({frame['sentences']}): asked / not"] = [
            f"{percent(one)} / {percent(two)}"
            for one, two in zip(frame[ASKED], frame[UNASKED], strict=True)
        ]
    return [f"  {name:<36}" + "".join(f"{one:>13}" for one in row) for name, row in lines.items()]


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = ["How far does swapping the hour move the scores from the old hour to the new one?"]
    for name, row in result.items():
        lines += [
            "",
            f"{name}, {row['sentences']} of {row['of']} sentences (it gets both questions right)",
            *table(row),
            f"  {TYPED}, moves the scores {row[TYPED]:.1%} of the way",
            "    "
            + ", ".join(f"{name} {percent(one[TYPED])}" for name, one in row["frames"].items()),
            f"  the two hours tie at {percent(row['the two hours tie at'])} of the way, on average",
            "  only the sentences that keep their answer when we ask for the hour",
        ]
        for block, changed, kept in zip(
            row["blocks"], row["answers that change"][0], row["unchanged answers"], strict=True
        ):
            text = f"    block {block}: {kept['sentences']} sentences"
            if kept["sentences"]:
                low, high = map(points, kept["interval"])
                text += (
                    f", asked {percent(kept[ASKED])}, not asked {percent(kept[UNASKED])} "
                    f"(difference {low} to {high} points, above zero in "
                    f"{kept['sentences where asking matters']}), "
                    f"typing the hour for the other fact {kept[TYPED]:.1%}"
                )
            new = kept["changed to the new hour"]
            lines.append(f"{text}. The new hour wins in {new} of the {changed} others")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """One panel per model: the same swap, asked for the hour and asked for the other fact."""
    figure, axes = plt.subplots(
        1, len(result), figsize=(4.9 * len(result), 4.3), sharey=True, layout="constrained"
    )
    looks = {
        ASKED: (core.ORANGE, "s", 8, 2.4, "We ask for\nthe hour"),
        UNASKED: (core.MUTED, "D", 6, 1.8, "We ask for the\nother fact"),
    }
    for axis, (name, row) in zip([axes] if len(result) == 1 else axes, result.items(), strict=True):
        across = [100 * block / row["of blocks"] for block in row["blocks"]]
        heights = {kind: [100 * one for one in row[kind]] for kind in looks}
        for kind, (color, marker, size, width, _) in looks.items():
            axis.plot(
                across, heights[kind], marker=marker, markersize=size, color=color, linewidth=width
            )
        ends = [heights[kind][-1] for kind in looks]
        middle, apart = sum(ends) / 2, max(abs(ends[0] - ends[1]), 15) / 2
        first_on_top = ends[0] >= ends[1]
        for (color, *_, label), up in zip(looks.values(), (first_on_top, not first_on_top)):
            height = middle + (apart if up else -apart)
            axis.text(96, height, label, color=color, fontweight="bold", va="center", fontsize=10)
        axis.axhline(0, color=core.GRID, linewidth=1)
        typed = 100 * row[TYPED]
        axis.plot(across, [typed] * len(across), color=core.MUTED, linewidth=1.2, linestyle=":")
        axis.text(across[0], typed + 2, "Other fact, new hour typed", color=core.MUTED, fontsize=9)
        axis.set_title(f"{name} ({row['sentences']} sentences)", loc="left", fontsize=11)
        axis.set_xlabel("Blocks that ran before the swap (% of all)", color=core.MUTED, x=0.4)
        axis.set_xlim(47, 122)
        axis.set_xticks([50, 60, 70, 80, 90])
        axis.set_yticks(range(0, 101, 25))
        axis.set_ylim(min(-12, *heights[ASKED], *heights[UNASKED]), 108)
        core.style(axis, grid="y")
    figure.axes[0].set_ylabel("% of the way from the old hour to the new one", color=core.MUTED)
    return core.titled(figure, "Swap the hour: how far do the scores move?")


# The check


def check(function: Measure) -> None:
    for sentences, words, position in ((6, 5, 1), (4, 7, 4), (4, 6, 5)):
        check_with(function, sentences, words, position)


def check_with(function: Measure, count: int, words: int, position: int) -> None:
    generator = torch.Generator().manual_seed(position)

    def draw(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=generator)

    asked, unasked, donors = draw(count, words, 6), draw(count, words, 6), draw(count, 6)
    mix = draw(words, 6, 9)
    row = torch.arange(count)
    old = row % 4 + 2
    new = (old + torch.tensor([1, -1, 3, -2])[row % 4]) % 9  # on either side of the old hour
    typed = draw(count, 9)

    def run(states: Tensor) -> Tensor:
        """A small stand-in for the rest of the model."""
        assert states.shape[1:] == (words, 6), (
            f"`run` needs the states of all words, [sentence, {words}, 6]. "
            f"It got {list(states.shape)}."
        )
        return torch.einsum("swd,wdv->sv", states, mix)

    def lead(scores: Tensor) -> Tensor:
        return scores[row, old] - scores[row, new]

    def moved(states: Tensor, measure=lead, place: int = position) -> Tensor:
        edited = states.clone()
        edited[:, place] = donors
        return measure(run(states)) - measure(run(edited))

    # Typing the new hour moves every sentence a clear distance, always towards the new hour.
    typed[row, old] = typed[row, new] + lead(run(asked)) - 2 - row.float()
    full = lead(run(asked)) - lead(typed)
    right = torch.stack([moved(asked), moved(unasked)]) / full

    given = [one.clone() for one in (asked, unasked, donors, old, new, typed)]
    answer = function(run, *given[:2], position, *given[2:])
    assert torch.equal(given[0], asked) and torch.equal(given[1], unasked), (
        "Your function wrote into the states it got. Edit a copy."
    )
    for one, before in zip(given[2:], (donors, old, new, typed), strict=True):
        assert torch.equal(one, before), (
            "Your function changed `donors`, `old`, `new` or `typed` itself. Work on copies."
        )
    assert isinstance(answer, Tensor) and answer.shape == (2, count), (
        f"Return one number per question and sentence, {[2, count]}, asked first."
    )
    answer = answer.float()

    def same(wrong: Tensor) -> bool:
        return torch.allclose(answer, wrong, atol=1e-4, rtol=1e-3)

    leads = torch.stack([lead(run(asked)), lead(run(unasked))])
    assert not same(right.flip(0)), "Put the question about the hour first."
    assert not same(-right), "The sign is wrong. Moving towards the new hour should count up."
    assert not same(right * full), (
        "These are differences of scores. Say which part of the full way they are: divide by how "
        "far the scores move when the new hour is typed."
    )
    assert not same(100 * right), "Return shares, where 1 is the full way. We print the percent."
    assert not same(right * full / (lead(run(asked)) - typed[row, old])) and not same(
        right * full / (lead(run(asked)) + typed[row, new])
    ), "In `typed`, too, you need the distance between the two hours, not the score of one."
    assert not same(right.abs()), (
        "A swap can also move the scores away from the new hour. Keep the sign."
    )
    assert not same(right * full / leads) and not same(right * full / leads[0]), (
        "You divide by the old hour's lead. Then a tie counts as the full way. `typed` tells you "
        "where the full way ends."
    )
    for word, name in ((new, "new"), (old, "old")):
        single = [
            moved(one, lambda scores, word=word: scores[row, word]) for one in (asked, unasked)
        ]
        single = torch.stack(single)
        assert not any(same(sign * single / full) for sign in (1, -1)), (
            f"You only follow the {name} hour. A swap can lift or lower both hours at once, so "
            "follow the distance between the two."
        )
    assert not same(right[:1].expand(2, -1)), (
        "Both rows are the same. The second one belongs to `unasked`."
    )
    for place in {0, words - 1, min(position + 1, words - 1)} - {position}:
        wrong = torch.stack([moved(asked, place=place), moved(unasked, place=place)]) / full
        assert not same(wrong), "Swap the word at `position`, not another one."
    assert not same((right * full) / full.mean()), (
        "Divide each sentence by its own full way, not by the average."
    )
    assert torch.allclose(answer[0], right[0], atol=1e-4, rtol=1e-3), (
        "Not yet. For `asked`: how much of the old hour's lead over the new one does the swap take "
        "away, compared with typing the new hour?"
    )
    assert same(right), (
        "The first row is right, the second isn't. Do the same with `unasked`, and divide by the "
        "same full way as in the first row."
    )


BROKEN = '''
def broken_how_far(run, asked, unasked, position, donors, old, new, typed):
    row = torch.arange(len(old))

    def lead(scores):
        return scores[row, old] - scores[row, new]

    def moved(states):
        edited = states.clone()
        edited[:, position] = donors
        before = lead(run(states))
        return (before - lead(run(edited))) / before  # a share of the old lead

    return torch.stack([moved(asked), moved(unasked)])
'''
BROKEN_RUN = 'w01b.experiment(how_far=broken_how_far, models=["GPT-2"], frames=1)'


if __name__ == "__main__":
    core.command("W01b", experiment, summary, draw)
