"""W13: what does a probe have to be kept away from before its score means something?

Every noun gets a coin flip. A linear probe learns the flips from GPT-2's states, and we ask it
about new sentences, new tokens and new nouns. A real property goes through the same three exams.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from itertools import pairwise

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import gpt2_core as core
from .nouns import ANIMALS, LIVING, SYNONYMS, THINGS

AFTER = 6  # blocks that have run when we read a noun
DRAWS = 20  # how often we flip all the coins again
SENTENCES = (
    "I saw the",
    "Nobody mentioned the",
    "She wrote a long story about the",
    "At last they found the",
    "There was a picture of the",
    "He kept thinking about the",
    "We walked past the",
    "The report was about the",
    "My uncle painted the",
    "Everyone was talking about the",
)
TRAINED, EMBEDDING, UNTRAINED = "GPT-2", "word embedding", "untrained GPT-2"
SPLITS = {"sentence": "new sentence", "token": "new token", "noun": "new noun"}
PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
SIZES = (200, 800, 2800)  # words in the vocabulary study
SHOWN = ("dog", "queen", "mouse", "camera", "boat", "knife")

Predict = Callable[[Tensor], Tensor]
Fit = Callable[[Tensor, Tensor], Predict]


def outside_scores(states: Tensor, labels: Tensor, groups: Tensor, fit: Callable) -> Tensor:
    """Score every row with a probe that never saw a row of the same group.

    `states` is [row, 768], `labels` is [row, label set] and `groups` holds one id per row.
    """
    names, member = groups.unique(return_inverse=True)
    generator = torch.Generator().manual_seed(0)
    fold = (torch.randperm(len(names), generator=generator) % 10)[member]
    scores = torch.empty_like(labels)
    for index in fold.unique():
        held_out = fold == index
        predict = fit(states[~held_out], labels[~held_out])
        scores[held_out] = predict(states[held_out])
    return scores


# The probe


def fit(states: Tensor, labels: Tensor) -> Predict:
    """Train one linear probe per label set by ridge regression. Return a function that scores states.

    The labels are +1 and -1, and a score above 0 is a guess of +1. Each probe takes the penalty
    that does best on its own training rows when each row is left out in turn.
    """
    predict = fit_to(prepare(states.double()), labels.double())
    return lambda new: predict(new.double()).to(labels.dtype)


def prepare(states: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The slow part of `fit`. It doesn't need the labels, so W13b does it once for many of them."""
    mean = states.mean(0)
    scatter = (states - mean).T @ (states - mean)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # on a busy laptop, four threads took four times as long as one
    try:
        values, vectors = torch.linalg.eigh(scatter)
    finally:
        torch.set_num_threads(threads)
    return mean, values.clamp(min=0), vectors, (states - mean) @ vectors


def fit_to(prepared: tuple[Tensor, Tensor, Tensor, Tensor], labels: Tensor) -> Predict:
    (mean, values, vectors, rows), offset = prepared, labels.mean(0)
    aims, squares = rows.T @ (labels - offset), rows.square()
    weights, right = [], []
    for penalty in PENALTIES:
        shrink = 1 / (values + penalty * values.sum() / len(rows))
        weights.append(shrink[:, None] * aims)
        # A row pulls its own score towards its label. Take that pull out to get the score it
        # would have had if we had left it out.
        pull = (squares @ shrink + 1 / len(rows))[:, None]
        left_out = (rows @ weights[-1] + offset - pull * labels) / (1 - pull)
        right.append(((left_out > 0) == (labels > 0)).double().mean(0))
    best = torch.stack(right).argmax(0)
    chosen = vectors @ torch.stack(weights)[best, :, torch.arange(len(best))].T
    return lambda new: (new - mean) @ chosen + offset


# States and labels


def untrained(seed: int = 0):
    """GPT-2 Small before any training, with the library's own random weights."""
    _, model = core.load()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return type(model.transformer)(model.config).eval().requires_grad_(False)


def last_states(network, words: Tensor, after: int = AFTER) -> Tensor:
    """Read every word as the end of every sentence. Returns [word, sentence, 768].

    The sentences only differ from word to word in the last token, so we read each start once.
    """
    from transformers import DynamicCache

    kept = []
    for sentence in SENTENCES:
        seen = DynamicCache()
        network(core.encode([sentence]), seen, use_cache=True)
        seen.batch_repeat_interleave(len(words))
        out = network(words[:, None], seen, use_cache=True, output_hidden_states=True)
        kept.append(out.hidden_states[after][:, -1])
    return torch.stack(kept, dim=1).double()


def coins(count: int, draws: int = DRAWS) -> Tensor:
    """Half the items get +1 and half get -1, at random. One column per draw.

    The seed is an unusual one on purpose. With the seed that deals the folds, the first column
    would repeat the deal: every fold would hold nouns with one and the same coin.
    """
    generator = torch.Generator().manual_seed(20_260_113)
    half = (torch.arange(count) % 2 * 2 - 1).double()
    order = [torch.randperm(count, generator=generator) for _ in range(draws)]
    return torch.stack([half[picks] for picks in order], dim=1)


def tokens_of(pairs: Sequence[tuple[str, str]]) -> Tensor:
    """Vocabulary ids as [pair, 2]."""
    tokenizer, _ = core.load()
    for word in (word for pair in pairs for word in pair):
        if len(tokenizer(f" {word}").input_ids) != 1:
            raise ValueError(f"GPT-2 splits {word!r} into several tokens. Choose another word.")
    return torch.tensor([[core.token(f" {word}") for word in pair] for pair in pairs])


def rate(right: Tensor, item: Tensor) -> dict:
    """The share of right guesses, with an interval over the nouns and the range over the draws."""
    right = right.double()
    per_item = torch.stack([right[item == index].mean() for index in item.unique()])
    low, high = core.interval(per_item)
    draws = right.mean(0)
    return {
        "rate": right.mean().item(),
        "interval": [low, high],
        "draws": [draws.min().item(), draws.max().item()],
    }


# The experiment


def exams(
    outside_scores,
    states: Tensor,
    tokens: Tensor,
    living: Tensor | None = None,
    splits: Sequence[str] = tuple(SPLITS),
) -> dict:
    """Hold out sentences, tokens or whole nouns. `states` is [noun, form, sentence, 768]."""
    count = len(tokens)
    noun, _, sentence = (
        ids.flatten()
        for ids in torch.meshgrid(*(torch.arange(n) for n in states.shape[:3]), indexing="ij")
    )
    token = tokens[:, :, None].expand(states.shape[:3]).flatten()
    labels = coins(count) if living is None else torch.cat([coins(count), living[:, None]], dim=1)
    # Plain float32 goes in and comes out, whatever `outside_scores` keeps its scores in. The probe
    # itself works in double precision.
    labels = labels[noun].float()
    rows = states.flatten(0, 2).float()
    groups = {"sentence": sentence, "token": token, "noun": noun}
    result = {}
    for split in splits:
        scores = outside_scores(rows, labels, groups[split], fit)
        right = (scores > 0) == (labels > 0)
        result[split] = {"coin": rate(right[:, :DRAWS], noun)}
        if living is not None:
            result[split]["living"] = rate(right[:, DRAWS:], noun)
            result[split]["guesses"] = guesses(scores[:, 0], labels[:, 0], states.shape[:3])
    return result


def guesses(scores: Tensor, labels: Tensor, shape: Sequence[int]) -> dict:
    """What the probe says about a few plurals in the first sentence, for the first coin flips."""
    singular = [pair[0] for pair in LIVING + THINGS]
    rows = {noun: singular.index(noun) for noun in SHOWN}
    scores, labels = scores.view(*shape)[:, 1, 0], labels.view(*shape)[:, 1, 0]
    return {n: [int(labels[i] > 0), int(scores[i] > 0)] for n, i in rows.items()}


def vocabulary_pairs() -> list[tuple[int, int]]:
    """Every word of the vocabulary that also exists with an s, in a random order."""
    tokenizer, _ = core.load()
    spelled = tokenizer.convert_ids_to_tokens(range(len(tokenizer)))
    place = {word: index for index, word in enumerate(spelled)}
    found = [
        (index, place[word + "s"])
        for index, word in enumerate(spelled)
        if re.fullmatch(r"Ġ[a-z]{3,}[a-rt-z]", word) and word + "s" in place
    ]
    order = torch.randperm(len(found), generator=torch.Generator().manual_seed(0))
    return [found[i] for i in order.tolist()]


def many_words(outside_scores, table: Tensor) -> dict:
    """Give coins to more and more words. The probe reads plain word embeddings."""
    found, result = torch.tensor(vocabulary_pairs()), {}
    for size in SIZES:
        tokens = found[:size]
        states = table[tokens.flatten()]
        labels = coins(size, draws=10).repeat_interleave(2, dim=0).float()
        word = torch.arange(size).repeat_interleave(2)
        scores = outside_scores(states, labels, tokens.flatten(), fit)
        remembered = fit(states, labels)(states)
        result[str(size)] = {
            "new token": rate((scores > 0) == (labels > 0), word),
            "tokens it trained on": rate((remembered > 0) == (labels > 0), word),
        }
    return result


def as_few_nouns(outside_scores, states: Tensor, nouns: Tensor, count: int, draws: int = 3) -> dict:
    """The token exam on a few random nouns, to compare with equally many pairs of synonyms."""
    generator, rates = torch.Generator().manual_seed(3), []
    for _ in range(draws):
        some = torch.randperm(len(nouns), generator=generator)[:count]
        exam = exams(outside_scores, states[some], nouns[some], splits=("token",))
        rates.append(exam["token"]["coin"]["rate"])
    return {"rate": sum(rates) / draws, "draws": rates}


def new_kinds(states: Tensor, rounds: int = 20) -> dict:
    """Ask for living or not when one kind of living thing was missing from the training nouns.

    Every probe trains on 31 living nouns and 31 things, drawn anew in each round. It is scored on
    every living noun of the kind we ask about, and on the other things.
    """
    generator, size = torch.Generator().manual_seed(2), len(ANIMALS)
    animals, people = torch.arange(size), torch.arange(size, len(LIVING))
    things = torch.arange(len(LIVING), len(LIVING) + len(THINGS))

    def shuffled(nouns: Tensor) -> Tensor:
        return nouns[torch.randperm(len(nouns), generator=generator)]

    calls: dict[str, list] = {"animals": [], "people": [], "both kinds": []}
    for _ in range(rounds):
        apart, mixed = shuffled(things), shuffled(torch.cat([animals, people]))
        for trained_on, learn, ask in (
            ("animals", animals, people),
            ("people", shuffled(people)[:size], animals),
            ("both kinds", mixed[:size], mixed[size:]),
        ):
            rows = torch.cat([learn, apart[:size]])
            aims = torch.ones(2 * size, *states.shape[1:3], dtype=torch.float64)
            aims[size:] = -1
            predict = fit(states[rows].flatten(0, 2), aims.flatten()[:, None])
            yes, no = (predict(states[n].flatten(0, 2))[:, 0] for n in (ask, apart[size:]))
            above = (yes[:, None] > no).double().mean().item()
            calls[trained_on].append([(yes > 0).double().mean().item(), above])
    return {
        name: dict(
            zip(
                ("called living", "above a thing"), torch.tensor(rows).mean(0).tolist(), strict=True
            )
        )
        | {"range": [min(row[0] for row in rows), max(row[0] for row in rows)]}
        for name, rows in calls.items()
    }


@torch.no_grad()
def experiment(
    outside_scores: Callable[[Tensor, Tensor, Tensor, Fit], Tensor] = outside_scores,
    synonyms: Sequence[tuple[str, str]] = tuple(SYNONYMS),
    extras: bool = True,
) -> dict:
    """Give the same probe three exams, on coin flips and on a real property.

    The extras are the word embeddings, the synonyms, new kinds and the larger vocabularies.
    """
    _, model = core.load()
    table = model.transformer.wte.weight
    nouns, similar = tokens_of(LIVING + THINGS), tokens_of(synonyms)
    living = torch.tensor([1.0] * len(LIVING) + [-1.0] * len(THINGS), dtype=torch.float64)
    networks = {TRAINED: model.transformer, UNTRAINED: untrained()}
    words = torch.cat([nouns, similar])
    count = len(nouns)
    result = {
        "nouns": count,
        "sentences": len(SENTENCES),
        "draws": DRAWS,
        "after blocks": AFTER,
        "exams": {},
    }
    unseen = ("token", "noun")  # the two exams with words the probe hasn't met
    for name, network in networks.items():
        states = last_states(network, words.flatten()).unflatten(0, (-1, 2))
        result["exams"][name] = exams(outside_scores, states[:count], nouns, living)
        if extras and name == TRAINED:
            result["synonym pairs"] = len(similar)
            pairs = exams(outside_scores, states[count:], similar, splits=("token",))
            result["synonyms"] = pairs["token"]["coin"]
            result["as few nouns"] = as_few_nouns(
                outside_scores, states[:count], nouns, len(similar)
            )
            result["new kinds"] = new_kinds(states[:count])
    if extras:
        # An embedding is the same in every sentence, so one row per token is enough.
        states = table[nouns][:, :, None]
        result["exams"][EMBEDDING] = exams(outside_scores, states, nouns, living, unseen)
        result["many words"] = many_words(outside_scores, table)
    return result


# The report


def percent(row: dict) -> str:
    return f"{100 * row['rate']:.0f}%"


def spread(values: Sequence[float]) -> str:
    low, high = (100 * value for value in values)
    return f"{low:.0f}-{high:.0f}"


def summary(result: dict) -> str:
    """Every score, then a few of the guesses behind them."""
    lines = [
        f"{result['nouns']} nouns, two forms each, in {result['sentences']} sentences.",
        f"GPT-2 is read after {result['after blocks']} blocks. 50% is guessing.",
        f"[95% interval over nouns] and (range over {result['draws']} rounds of coin flips)",
        "",
        f"{'':<18}{'held out':<15}{'coin flips':<27}living or not",
    ]
    for name, splits in result["exams"].items():
        for place, (split, row) in enumerate(splits.items()):
            coin, living = row["coin"], row["living"]
            lines.append(
                f"{'' if place else name:<18}{SPLITS[split]:<15}"
                f"{percent(coin):<5}[{spread(coin['interval'])}] {'(' + spread(coin['draws']) + ')':<11}"
                f"{percent(living):>9} [{spread(living['interval'])}]"
            )
    if coin := result.get("synonyms"):
        lines += ["", f"coin flips on {result['synonym pairs']} pairs such as car and automobile"]
        lines.append(
            f"{TRAINED:<18}{'new token':<15}"
            f"{percent(coin):<5}[{spread(coin['interval'])}] ({spread(coin['draws'])})"
        )
    if few := result.get("as few nouns"):
        lines.append(
            f"  {result['synonym pairs']} random nouns and their plurals instead: {percent(few)} "
            f"({spread((min(few['draws']), max(few['draws'])))} over {len(few['draws'])} draws)"
        )
    if kinds := result.get("new kinds"):
        lines += [
            "",
            "living or not, trained on 31 living nouns and 31 things (range over 20 rounds)",
        ]
        asked = {"animals": "people", "people": "animals", "both kinds": "new nouns of both"}
        for trained_on, row in kinds.items():
            called, above = (f"{100 * row[key]:.0f}%" for key in ("called living", "above a thing"))
            low, high = (f"{100 * value:.0f}%" for value in row["range"])
            lines.append(
                f"  trained on {trained_on:<12}{asked[trained_on]:<18}called living {called:>4} "
                f"({low} to {high})   score above a thing {above:>4}"
            )
    if many := result.get("many words"):
        lines += ["", "coin flips on more words, read from their plain embeddings"]
        for size, row in many.items():
            lines.append(
                f"  {int(size):>5,} words   tokens it trained on {percent(row['tokens it trained on']):>4}"
                f"   new token {percent(row['new token']):>4}"
            )
    say = {0: "tails", 1: "heads"}
    lines += ["", f"{'GPT-2 reads':<21}{'coin':<8}" + "".join(f"{s:<14}" for s in SPLITS.values())]
    for noun in SHOWN:
        rows = [result["exams"][TRAINED][split]["guesses"][noun] for split in SPLITS]
        plural = dict(LIVING + THINGS)[noun]
        said = "".join(f"{say[guess]:<14}" for _, guess in rows)
        lines.append(f"{SENTENCES[0] + ' ' + plural:<21}{say[rows[0][0]]:<8}{said}")
    return "\n".join(line.rstrip() for line in lines)


def draw(result: dict) -> Figure:
    """Three exams for a real property and for coin flips."""
    figure, axis = plt.subplots(figsize=(8.4, 4.4), layout="constrained")
    series = (
        (TRAINED, "living", core.BLUE, "living or not"),
        (TRAINED, "coin", core.ORANGE, "coin flips"),
        (UNTRAINED, "coin", "#b8c0c8", "coin flips, untrained GPT-2"),
    )
    examples = {
        "sentence": "New sentence\nknows dog and dogs",
        "token": "New token\nusually knows dog, not dogs",
        "noun": "New noun\nnever saw dog or dogs",
    }
    for y, split in enumerate(examples):
        for offset, (name, label, color, title) in zip((-0.27, 0, 0.27), series, strict=True):
            row = result["exams"][name][split][label]
            value, (low, high) = 100 * row["rate"], row["interval"]
            axis.barh(y + offset, value, height=0.25, color=color)
            axis.plot([100 * low, 100 * high], [y + offset] * 2, color=core.INK, linewidth=1.3)
            text = f"{value:.0f}%" + ("" if y else f"  {title}")
            axis.text(max(value, 100 * high) + 1.5, y + offset, text, va="center", color=core.INK)
    axis.plot([50, 50], [-0.47, 2.5], color=core.INK, linewidth=1, linestyle=(0, (4, 3)))
    axis.text(50, -0.5, "guessing", ha="center", va="bottom", fontsize=9, color=core.MUTED)
    axis.set_yticks(range(len(examples)), list(examples.values()))
    axis.set_ylim(len(examples) - 0.5, -0.72)
    axis.set_xlim(0, 135)
    axis.set_xticks(range(0, 101, 25))
    axis.set_xlabel("Right guesses (%)", color=core.MUTED)
    core.style(axis)
    axis.tick_params(axis="y", colors=core.INK)
    return core.titled(figure, "What the probe gets right when different things are held out")


# The check


class Recorder:
    """A stand-in for `fit` that remembers its training rows.

    Its scores name the probe, the row and the label set. They have a fraction, and half of the
    rows get negative ones, so a rounded score or a lost sign shows.
    """

    FRACTION = 0.3

    def __init__(self, labels: Tensor) -> None:
        self.labels, self.seen = labels, []

    def fit(self, states: Tensor, labels: Tensor) -> Predict:
        assert len(states), (
            "`fit` got no rows, because every group landed in one fold. Group ids are names, not "
            "positions: number the groups before you deal them."
        )
        rows = states[:, 0].round().long()
        assert labels.shape == (len(rows), self.labels.shape[1]) and torch.equal(
            labels.double(), self.labels[rows].double()
        ), "Give `fit` the labels of the same rows as its states."
        self.seen.append(rows)
        probe = len(self.seen) - 1
        columns = torch.arange(self.labels.shape[1])

        def predict(new: Tensor) -> Tensor:
            row = new[:, :1].round()
            return self.signed(10_000 * probe + 10 * row + columns, row)

        return predict

    def signed(self, names: Tensor, row: Tensor) -> Tensor:
        return (names + self.FRACTION) * (1 - 2 * (row % 2))


def check(function: Callable[[Tensor, Tensor, Tensor, Fit], Tensor]) -> None:
    generator = torch.Generator().manual_seed(1)
    # Give a random deal 30 groups per fold on average. With only 100 groups an honest
    # ten-sided die can leave a fold empty. Recorder reserves three digits for each of the 900 rows.
    ids = 10 * (1 + torch.randperm(5000, generator=generator)[:300])
    check_with(function, ids)
    check_with(function, ids[:7])  # fewer groups than folds


def check_with(function: Callable[[Tensor, Tensor, Tensor, Fit], Tensor], ids: Tensor) -> None:
    generator = torch.Generator().manual_seed(0)
    order = torch.randperm(3 * len(ids), generator=generator)
    group = torch.arange(len(ids)).repeat(3)[order]
    groups, count = ids[group], len(order)
    labels = torch.stack([group % 2, group // 2 % 2], dim=1).float() * 2 - 1
    states = torch.randn(count, 4, generator=generator)
    states[:, 0] = torch.arange(count)
    recorder, kept = Recorder(labels), (states.clone(), labels.clone())
    try:
        scores = function(states, labels, groups, recorder.fit)
    except IndexError as error:
        message = (
            "Group ids are names, such as vocabulary ids, and not positions 0, 1, 2 and so on."
        )
        raise AssertionError(message) from error
    assert_close(states, kept[0], msg="Your function changed `states` itself.")
    assert_close(labels, kept[1], msg="Your function changed `labels` itself.")
    assert scores.shape == labels.shape, "Return one row of scores per row of `states`."
    assert len(scores.unique()) > 2, (
        "Return the scores themselves, not just whether they're above 0."
    )
    names = (scores.double().abs() - recorder.FRACTION).round().long()
    probes, rows, columns = names // 10_000, names % 10_000 // 10, names % 10
    complete = ((probes >= 0) & (probes < len(recorder.seen))).all()
    message = "Every row needs the score a probe gave to that row. Put the scores back in order."
    assert complete and (rows == torch.arange(count)[:, None]).all(), message
    message = "Every label set has scores of its own. Keep the columns of the scores apart."
    assert (columns == torch.arange(labels.shape[1])).all(), message
    message = "Return the scores as the probe gives them. Don't round them or change their sign."
    assert_close(
        scores.double(), recorder.signed(names.double(), rows), atol=0.2, rtol=0, msg=message
    )
    message = "Take all scores of a row from one probe, the one that never saw its group."
    assert (probes == probes[:, :1]).all(), message
    used = probes[:, 0].unique().tolist()
    for probe in used:
        seen, scored = recorder.seen[probe], probes[:, 0] == probe
        assert not scored[seen].any(), (
            "Some rows are scored by a probe that trained on that very row."
        )
        assert not torch.isin(groups[seen], groups[scored]).any(), (
            "Some rows are scored by a probe that trained on other rows of the same group. "
            "Deal out whole groups, not rows."
        )
        # A die can put most of seven groups in one fold, so we only ask this of many groups.
        assert len(ids) <= 10 or len(seen) >= count / 2, (
            "Train on everything outside the fold, not on the fold."
        )
        assert torch.equal(seen.sort().values, (~scored).nonzero()[:, 0]), (
            "Train on every row outside the fold, once. "
            f"One probe got {len(seen)} rows instead of {int((~scored).sum())}."
        )
        if len(ids) > 10:
            varied = (labels[seen] != labels[seen][0]).any(0).all()
            assert varied, "A probe trained on one kind of label only. Deal groups at random."
    if len(ids) <= 10:
        return
    assert len(used) == 10, f"Deal the groups into ten folds. This made {len(used)}."
    held = [groups[probes[:, 0] == probe].tolist() for probe in used]
    listed = groups.tolist()
    for names in (sorted(set(listed)), dict.fromkeys(listed), set(listed)):
        assert not in_turn(held, list(names)), (
            "Your folds follow the order of the ids or of the rows. Shuffle the groups before you "
            "deal them."
        )


def in_turn(held: list[list[int]], names: list[int]) -> bool:
    """Did somebody deal out this list of groups without a shuffle?

    Then the places of a fold's groups in the list are equally far apart: 1 if the folds are pieces
    of the list, and 10 if every tenth group goes to the same fold.
    """
    place = {name: index for index, name in enumerate(names)}
    folds = [sorted({place[name] for name in fold}) for fold in held]
    return all(len({b - a for a, b in pairwise(fold)}) == 1 for fold in folds)


BROKEN = """
def broken_outside_scores(states, labels, groups, fit):
    fold = torch.randperm(len(states), generator=torch.Generator().manual_seed(0)) % 10
    scores = torch.empty_like(labels)
    for index in range(10):
        held_out = fold == index
        predict = fit(states[~held_out], labels[~held_out])
        scores[held_out] = predict(states[held_out])
    return scores
"""
BROKEN_RUN = "w13.experiment(outside_scores=broken_outside_scores, extras=False)"


if __name__ == "__main__":
    core.command("W13", experiment, summary, draw)
