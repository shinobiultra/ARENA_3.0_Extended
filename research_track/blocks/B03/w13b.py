"""W13, second exercise: does GPT-2 know whether a table is der, die or das in German?

A probe names the right article for nine out of ten words it never saw. Is that knowledge, or the
split? We deal the articles out again at random and ask the same probe.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w13
from . import gpt2_core as core
from .nouns import LIVING, THINGS

MODELS = ("GPT-2",)  # SmolLM2 and Qwen2.5 need more time, see w13_models
DEPTH = 0.5  # we read a noun after this share of the blocks, as in W13
ROUNDS = 3  # how often we deal the folds
SHUFFLES = 6  # how often we shuffle the labels, over all deals
SHOWN = "table", "door", "window", "key", "clock", "knife"
ARTICLES = "der", "die", "das"
# The German word for each thing. Some English words share one, such as shop and store.
GERMAN: dict[str, tuple[str, str]] = {
    english: (article, word)
    for article, words in {
        "der": """table:Tisch chair:Stuhl floor:Boden letter:Brief plate:Teller truck:Lastwagen
            bus:Bus train:Zug engine:Motor tower:Turm shop:Laden store:Laden garden:Garten
            fence:Zaun key:Schlüssel wallet:Geldbeutel computer:Computer screen:Bildschirm
            ball:Ball glove:Handschuh hat:Hut shoe:Schuh boot:Stiefel coat:Mantel skirt:Rock
            bucket:Eimer shield:Schild arrow:Pfeil bow:Bogen tank:Panzer satellite:Satellit""",
        "die": """door:Tür wall:Wand kitchen:Küche lamp:Lampe newspaper:Zeitung
            magazine:Zeitschrift box:Kiste bag:Tasche bottle:Flasche cup:Tasse fork:Gabel
            bowl:Schüssel pan:Pfanne road:Straße bridge:Brücke castle:Burg church:Kirche
            school:Schule factory:Fabrik clock:Uhr watch:Uhr coin:Münze keyboard:Tastatur
            camera:Kamera guitar:Gitarre drum:Trommel jacket:Jacke needle:Nadel chain:Kette
            brush:Bürste candle:Kerze torch:Fackel gun:Pistole bullet:Kugel bomb:Bombe
            rocket:Rakete map:Karte flag:Fahne ticket:Fahrkarte stamp:Briefmarke""",
        "das": """window:Fenster roof:Dach bed:Bett book:Buch glass:Glas knife:Messer car:Auto
            boat:Boot ship:Schiff plane:Flugzeug bicycle:Fahrrad bike:Fahrrad wheel:Rad
            building:Gebäude house:Haus hotel:Hotel hospital:Krankenhaus gate:Tor lock:Schloss
            phone:Telefon radio:Radio shirt:Hemd dress:Kleid rope:Seil match:Streichholz
            sword:Schwert rifle:Gewehr poster:Plakat""",
    }.items()
    for english, word in (pair.split(":") for pair in words.split())
}

Guess = Callable[[Tensor, Tensor], Tensor]
TRUE, SHUFFLED = range(2)
SPLITS = "new token", "new noun"


def against_shuffled(
    labels: Tensor, tokens: Tensor, nouns: Tensor, guess: Callable, generator: torch.Generator
) -> Tensor:
    """Every noun has a label, such as its article in German. How often does a probe name the right
    one, and how often would it if the labels meant nothing? Make the second kind yourself: shuffle
    the real labels, so that they mean nothing, but leave the probe every other help it gets from
    the real ones. Ask it about both kinds, each time first about tokens and then about nouns it
    never saw. Return `[2, 2, row]`, True where the guess is right: the real labels, then the
    shuffled ones, and for each of them new tokens, then new nouns.

    `labels`, `tokens` and `nouns` are `[row]`. A row is one form of a noun in one sentence.
    `guess(labels, groups)` returns a guess for every row, from a probe that was trained on these
    labels and never saw a row of the same group. Use `generator` for everything random.
    """
    names, member = nouns.unique(return_inverse=True)
    of_noun = torch.empty(len(names), dtype=labels.dtype)
    of_noun[member] = labels
    shuffled = of_noun[torch.randperm(len(names), generator=generator)][member]
    right = []
    for one in (labels, shuffled):
        right.append(torch.stack([guess(one, groups) == one for groups in (tokens, nouns)]))
    return torch.stack(right)


Test = Callable[[Tensor, Tensor, Tensor, Guess, torch.Generator], Tensor]


# The probe


def deal(groups: Tensor, seed: int) -> Tensor:
    """A fold, 0 to 9, for every row. Rows of one group stay together, as in `outside_scores`."""
    names, member = groups.unique(return_inverse=True)
    generator = torch.Generator().manual_seed(seed)
    return (torch.randperm(len(names), generator=generator) % 10)[member]


class Prober:
    """The probes of W13 on one set of states, for labels that count 0, 1, 2 and so on.

    There is one score per label, and the highest one is the guess. The folds are dealt as in
    `outside_scores`. The slow part of a fit doesn't depend on the labels, so we keep it, and we
    keep the guesses in case somebody asks again.
    """

    def __init__(self, states: Tensor, seed: int = 0) -> None:
        self.states, self.seed = states, seed
        self.kept: list[tuple[Tensor, list]] = []
        self.answers: list[tuple[Tensor, Tensor, Tensor]] = []

    def folds(self, groups: Tensor) -> list:
        for known, folds in self.kept:
            if torch.equal(known, groups):
                return folds
        fold = deal(groups, self.seed)
        outside = [fold == index for index in fold.unique()]
        folds = [(held_out, w13.prepare(self.states[~held_out])) for held_out in outside]
        self.kept.append((groups.clone(), folds))
        return folds

    def guess(self, labels: Tensor, groups: Tensor) -> Tensor:
        for old_labels, old_groups, answer in self.answers:
            if torch.equal(old_labels, labels) and torch.equal(old_groups, groups):
                return answer.clone()
        aims = F.one_hot(labels.long()).double() * 2 - 1
        guesses = torch.empty_like(labels)
        for held_out, prepared in self.folds(groups):
            scores = w13.fit_to(prepared, aims[~held_out])(self.states[held_out])
            guesses[held_out] = scores.argmax(-1).to(labels.dtype)
        self.answers.append((labels.clone(), groups.clone(), guesses))
        return guesses.clone()


class Lookup:
    """No probe and no states: look up the label that the other form of the noun has in the training
    rows. If it isn't there, say the most common label. The folds are those of `Prober`."""

    def __init__(self, nouns: Tensor, seed: int = 0) -> None:
        self.nouns, self.seed = nouns, seed

    def guess(self, labels: Tensor, groups: Tensor) -> Tensor:
        fold = deal(groups, self.seed)
        guesses = torch.empty_like(labels)
        for index in fold.unique():
            held_out = fold == index
            known = labels[~held_out].bincount().argmax().repeat(int(self.nouns.max()) + 1)
            known[self.nouns[~held_out]] = labels[~held_out]
            guesses[held_out] = known[self.nouns[held_out]]
        return guesses


# States and labels


class Rows:
    """One model's states at some nouns: every form of every noun at the end of every sentence."""

    def __init__(self, model: decoders.Decoder, pairs: Sequence[tuple[str, str]]) -> None:
        self.pairs = [p for p in pairs if all(model.is_single(f" {word}") for word in p)]
        ids = torch.tensor([[model.token(f" {word}") for word in pair] for pair in self.pairs])
        states = last_states(model, ids.flatten(), model.at_depth(DEPTH))
        self.states = states.flatten(0, 1)  # [row, width]
        self.shape = len(self.pairs), 2, len(w13.SENTENCES)
        self.nouns = self.spread(torch.arange(len(self.pairs)))
        self.tokens = ids[:, :, None].expand(self.shape).flatten()

    def spread(self, per_noun: Tensor) -> Tensor:
        """One number per noun -> one per row."""
        return per_noun[:, None, None].expand(self.shape).flatten()


def last_states(model: decoders.Decoder, words: Tensor, after: int) -> Tensor:
    """Read every word as the end of every sentence. Returns `[word, sentence, width]`."""
    kept = []
    for sentence in w13.SENTENCES:
        start = model.encode([sentence]).expand(len(words), -1)
        state = model.embed(torch.cat([start, words[:, None]], dim=1))
        for index in range(after):
            state = model.run_block(index, state)
        kept.append(state[:, -1])
    return torch.stack(kept, dim=1).double()


def rate(right: Tensor, groups: Tensor) -> dict:
    """The share of right guesses, `[round, row]`, with an interval over the groups.

    A group can hold more rows than another: *der Laden* is both shop and store. So we draw whole
    groups, add up their right guesses and their rows, and divide only then.
    """
    names, member = groups.unique(return_inverse=True)
    average, rows = right.double().mean(0), member.bincount().double()
    correct = torch.zeros_like(rows).index_add(0, member, average)
    generator = torch.Generator().manual_seed(0)
    picks = torch.randint(len(names), (4000, len(names)), generator=generator)
    shares = correct[picks].sum(1) / rows[picks].sum(1)
    edges = torch.tensor([0.025, 0.975], dtype=torch.float64)
    return {
        "rate": (correct.sum() / rows.sum()).item(),
        "interval": shares.quantile(edges).tolist(),
        "rounds": right.double().mean(1).tolist(),
    }


# The experiment


def exam(
    rows: Rows, labels: Tensor, function: Test, probers: Sequence[Prober] | Sequence[Lookup]
) -> dict:
    """Real and shuffled labels, on new tokens and on new nouns."""
    right = []
    for prober in probers:
        for shuffle in range(SHUFFLES // len(probers)):
            generator = torch.Generator().manual_seed(100 + 10 * prober.seed + shuffle)
            answer = function(labels, rows.tokens, rows.nouns, prober.guess, generator)
            right.append(torch.as_tensor(answer))
    found = torch.stack(right)  # [round, real or shuffled, split, row]
    return {
        kind: {
            split: rate(found[:, row, column], rows.nouns) for column, split in enumerate(SPLITS)
        }
        for row, kind in enumerate(("real", "shuffled"))
    } | {
        "nouns": len(rows.pairs),
        "most common": labels.bincount().max().item() / len(labels),
    }


def examples(rows: Rows, labels: Tensor, prober: Prober) -> list[dict]:
    """What the probe says about a few plurals in the first sentence."""
    said = {
        split: prober.guess(labels, groups).view(rows.shape)[:, 1, 0].tolist()
        for split, groups in zip(SPLITS, (rows.tokens, rows.nouns), strict=True)
    }
    place = {english: index for index, (english, _) in enumerate(rows.pairs)}
    return [
        {
            "word": rows.pairs[place[english]][1],
            "german": " ".join(GERMAN[english]),
            **{split: ARTICLES[guesses[place[english]]] for split, guesses in said.items()},
        }
        for english in SHOWN
        if english in place
    ]


def new_german_word(rows: Rows, labels: Tensor, probers: Sequence[Prober]) -> dict:
    """Hold out German words. Then shop and store, both der Laden, leave together."""
    words = sorted({GERMAN[english] for english, _ in rows.pairs})
    group = rows.spread(torch.tensor([words.index(GERMAN[one]) for one, _ in rows.pairs]))
    right = [prober.guess(labels, group) == labels for prober in probers]
    return {"words": len(words), **rate(torch.stack(right), group)}


def articles_of(rows: Rows) -> Tensor:
    return rows.spread(torch.tensor([ARTICLES.index(GERMAN[one][0]) for one, _ in rows.pairs]))


def one_model(name: str, function: Test, rounds: int) -> dict:
    model = decoders.load(name)
    things = Rows(model, THINGS)
    articles = articles_of(things)
    probers = [Prober(things.states, seed) for seed in range(rounds)]
    lookups = [Lookup(things.nouns, seed) for seed in range(rounds)]
    everything = Rows(model, LIVING + THINGS)
    living = everything.spread(torch.tensor([int(pair in LIVING) for pair in everything.pairs]))
    return {
        "after blocks": [model.at_depth(DEPTH), model.layers],
        "article": exam(things, articles, function, probers),
        "article, looked up": exam(things, articles, function, lookups),
        "living": exam(everything, living, function, [Prober(everything.states)]),
        "new German word": new_german_word(things, articles, probers),
        "examples": examples(things, articles, probers[0]),
    }


@torch.no_grad()
def experiment(
    against_shuffled: Test = against_shuffled,
    models: Sequence[str] = MODELS,
    rounds: int = ROUNDS,
) -> dict:
    """Ask a probe for the German article of English nouns, and for shuffled articles."""
    return {name: one_model(name, against_shuffled, rounds) for name in models}


# What we print and draw


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def show(row: dict) -> str:
    low, high = (100 * value for value in row["interval"])
    return f"{percent(row['rate'])} [{low:.0f}-{high:.0f}]"


def summary(result: dict) -> str:
    """Real and shuffled labels on both exams. Whole German words come after the question about
    them, in `second_summary`."""
    lines = []
    for name, row in result.items():
        after, blocks = row["after blocks"]
        lines += [
            f"{name}, after {after} of {blocks} blocks",
            f"  {'':<24}{'nouns':>6}{'most common':>13}{'':<4}"
            + "".join(f"{split:<16}" for split in SPLITS),
        ]
        for question, label in (
            ("article", "der, die or das"),
            ("article, looked up", "  looked up, no states"),
            ("living", "living or not"),
        ):
            one = row[question]
            for kind in ("real", "shuffled"):
                first = kind == "real"
                lines.append(
                    f"  {label if first else '  shuffled':<24}{one['nouns'] if first else '':>6}"
                    f"{percent(one['most common']) if first else '':>13}{'':<4}"
                    + "".join(f"{show(one[kind][split]):<16}" for split in SPLITS)
                )
        lines.append(
            f"  {'the probe reads':<22}{'German':<22}" + "".join(f"{s:<16}" for s in SPLITS)
        )
        for one in row["examples"]:
            text = f"{w13.SENTENCES[0]} {one['word']}"
            lines.append(
                f"  {text:<22}{one['german']:<22}" + "".join(f"{one[s]:<16}" for s in SPLITS)
            )
        lines.append("")
    lines += [
        "[95% intervals over nouns]",
        "most common: always guessing the most common label. looked up: the label of the noun's other",
        "form, if the training rows have it, and else the most common one",
    ]
    return "\n".join(line.rstrip() for line in lines)


def second_summary(result: dict) -> str:
    """Hold out whole German words, in the same run."""
    lines = []
    for name, row in result.items():
        german, common = row["new German word"], row["article"]["most common"]
        lines.append(
            f"{name}, new German word ({german['words']} of them), der, die or das: {show(german)}"
            f"   (always the most common: {percent(common)})"
        )
    return "\n".join([*lines, "[95% intervals over German words]"])


def draw(result: dict) -> Figure:
    """Real and shuffled labels side by side, on both exams, for both questions."""
    figure, axes = plt.subplots(
        len(result),
        2,
        figsize=(8.6, 0.8 + 2.3 * len(result)),
        sharex=True,
        layout="constrained",
        squeeze=False,
    )
    questions = (("article", "der, die or das?"), ("living", "living or not?"))
    for down, (name, row) in enumerate(result.items()):
        for across, (question, title) in enumerate(questions):
            axis, one = axes[down, across], row[question]
            for y, split in enumerate(SPLITS):
                for kind, color, offset in (
                    ("real", core.BLUE, -0.19),
                    ("shuffled", core.ORANGE, 0.19),
                ):
                    value = 100 * one[kind][split]["rate"]
                    low, high = (100 * edge for edge in one[kind][split]["interval"])
                    axis.barh(y + offset, value, height=0.34, color=color)
                    axis.plot([low, high], [y + offset] * 2, color=core.INK, linewidth=1.3)
                    label = f"{value:.0f}%" + (f"  {kind} labels" if y == 0 and not across else "")
                    axis.text(max(value, high) + 2, y + offset, label, va="center", color=core.INK)
            common = 100 * one["most common"]
            axis.plot(
                [common] * 2, [-0.45, 1.45], color=core.INK, linewidth=1, linestyle=(0, (4, 3))
            )
            axis.set_yticks(range(len(SPLITS)), [split.capitalize() for split in SPLITS])
            axis.set_ylim(1.55, -0.55)
            axis.set_xlim(0, 160 if across == 0 else 125)
            axis.set_xticks([0, 50, 100])
            axis.set_title(f"{name}: {title}", loc="left", fontsize=11)
            core.style(axis)
            axis.tick_params(axis="y", colors=core.INK)
    figure.supxlabel(
        "Right guesses (%). The dashed line is for always saying the most common label.",
        color=core.MUTED,
        fontsize=10,
    )
    return core.titled(figure, "What a probe says about real and about shuffled labels")


# The check


class Recorder:
    """A stand-in for `guess` that keeps what it was asked. Its answers are right by a rule."""

    def __init__(self) -> None:
        self.asked: list[tuple[Tensor, Tensor]] = []

    def guess(self, labels: Tensor, groups: Tensor) -> Tensor:
        assert isinstance(labels, Tensor) and labels.shape == groups.shape == (240,), (
            "`guess` takes one label and one group for every row."
        )
        self.asked.append((labels.clone(), groups.clone()))
        wrong = (torch.arange(len(labels)) + len(self.asked)) % 3 == 0
        return torch.where(wrong, (labels + 1) % 3, labels)


def check(function: Test) -> None:
    order = torch.randperm(240, generator=torch.Generator().manual_seed(0))
    ids = 7 * (1 + torch.randperm(80, generator=torch.Generator().manual_seed(1)))
    form = (torch.arange(80).repeat_interleave(3))[order]  # 40 nouns, two forms, three sentences
    noun = form // 2
    tokens, nouns = ids[form], 5 * (39 - noun) + 3
    per_noun = (torch.arange(40) % 5).clamp(max=2)
    labels = per_noun[noun]
    kept = [one.clone() for one in (labels, tokens, nouns)]
    deals = []
    for seed in range(16):
        recorder, generator = Recorder(), torch.Generator().manual_seed(seed)
        answer = function(labels, tokens, nouns, recorder.guess, generator)
        for old, new in zip(kept, (labels, tokens, nouns), strict=True):
            assert torch.equal(old, new), "Your function changed the tensors it got."
        assert isinstance(answer, Tensor) and answer.shape == (2, 2, 240), (
            "Return [2, 2, row]: real and shuffled labels, each for new tokens and for new nouns. "
            f"Yours is {list(getattr(answer, 'shape', []))} for 240 rows."
        )
        assert answer.dtype == torch.bool or set(answer.unique().tolist()) <= {0, 1}, (
            "Return True where the guess is right and False where it isn't."
        )
        deals.append(check_calls(recorder, answer, labels, tokens, nouns))
    assert not torch.equal(*deals[:2]), "Draw the shuffle from `generator`. Yours never changes."
    recorder, generator = Recorder(), torch.Generator().manual_seed(0)
    answer = function(labels, tokens, nouns, recorder.guess, generator)
    assert torch.equal(check_calls(recorder, answer, labels, tokens, nouns), deals[0]), (
        "Draw everything random from `generator`. The same seed should give the same shuffle."
    )
    kept_labels = torch.stack([(dealt == labels).double().mean() for dealt in deals]).mean().item()
    chance = (labels.bincount() / len(labels)).square().sum().item()
    assert kept_labels < chance + 0.12, (
        f"In your shuffles, {100 * kept_labels:.0f}% of the nouns keep their label. If you deal out "
        f"all labels again, it's about {100 * chance:.0f}%, by chance."
    )


def check_calls(
    recorder: Recorder, answer: Tensor, labels: Tensor, tokens: Tensor, nouns: Tensor
) -> Tensor:
    """Which labels went with which groups? Returns the shuffled labels."""
    asked = recorder.asked
    assert len(asked) == 4, (
        f"Ask `guess` four times, two label sets x two splits, not {len(asked)}."
    )
    real = [call for call in range(4) if torch.equal(asked[call][0], labels)]
    assert len(real) == 2, "Ask `guess` twice about the real labels and twice about shuffled ones."
    shuffled = [call for call in range(4) if call not in real]
    dealt = asked[shuffled[0]][0]
    assert torch.equal(dealt, asked[shuffled[1]][0]), (
        "Shuffle once, and use the same shuffled labels for new tokens and for new nouns."
    )
    rows = torch.stack([torch.stack([nouns, tokens, dealt], 1)[i] for i in range(len(nouns))])
    per_token = len(rows[:, 1:].unique(dim=0))
    assert per_token == len(tokens.unique()), (
        "In your shuffled labels, one and the same word has different labels in different "
        "sentences. No probe could learn that. The real labels never do this."
    )
    per_noun = len(rows[:, [0, 2]].unique(dim=0))
    assert per_noun == len(nouns.unique()), (
        "In your shuffled labels, *dog* and *dogs* can have different labels. With the real ones "
        "they never do, and that's a help for the probe."
    )
    assert torch.equal(dealt.bincount(minlength=3), labels.bincount(minlength=3)), (
        "Some labels are now more common than before. Deal out the real ones, and use each once."
    )
    for kind, calls in enumerate((real, shuffled)):
        for split, groups in enumerate((tokens, nouns)):
            found = [call for call in calls if torch.equal(asked[call][1], groups)]
            assert found, "For each label set, hold out `tokens` once and `nouns` once."
            wrong = (torch.arange(len(labels)) + found[0] + 1) % 3 == 0
            assert torch.equal(answer[kind, split].bool(), ~wrong), (
                "Compare each guess with the labels that this probe was trained on, and return the "
                "real labels first, new tokens before new nouns."
            )
    return dealt


BROKEN = """
def broken_against_shuffled(labels, tokens, nouns, guess, generator):
    names, member = tokens.unique(return_inverse=True)
    of_token = torch.empty(len(names), dtype=labels.dtype)
    of_token[member] = labels
    shuffled = of_token[torch.randperm(len(names), generator=generator)][member]
    right = []
    for one in (labels, shuffled):
        right.append(torch.stack([guess(one, groups) == one for groups in (tokens, nouns)]))
    return torch.stack(right)
"""
BROKEN_RUN = 'w13b.experiment(against_shuffled=broken_against_shuffled, models=["GPT-2"])'


if __name__ == "__main__":
    if "--second" in sys.argv:
        print(second_summary(core.readable(experiment())))
    else:
        core.command("W13b", experiment, summary, draw)
