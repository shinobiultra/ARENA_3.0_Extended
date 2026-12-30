"""W25, second exercise: whom does a careful edit protect?

We change the capitals of many countries, one at a time, with three edits that target the same margin.
The plain edit is the smallest one. A careful edit protects the activations in its second moment C.
Two careful edits differ in what C was measured on: ordinary text, or sentences about other countries.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache
from itertools import product
from statistics import median
from typing import Any, NamedTuple

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders
from . import gpt2_circuits as gpt2
from . import gpt2_core as core


def table(text: str) -> dict[str, str]:
    return dict(pair.split() for pair in text.split(","))


# Chosen before we ran anything. Countries without a capital that everybody agrees on are left out.
CAPITALS = table(
    """
    France Paris, Germany Berlin, Italy Rome, Spain Madrid, Japan Tokyo, China Beijing,
    Russia Moscow, Greece Athens, Egypt Cairo, Turkey Ankara, Poland Warsaw, Austria Vienna,
    Hungary Budapest, Portugal Lisbon, Ireland Dublin, Sweden Stockholm, Norway Oslo,
    Denmark Copenhagen, Finland Helsinki, Belgium Brussels, Canada Ottawa, Cuba Havana,
    Peru Lima, Chile Santiago, Iran Tehran, Iraq Baghdad, Syria Damascus, Lebanon Beirut,
    Jordan Amman, Pakistan Islamabad, Afghanistan Kabul, Nepal Kathmandu, Bangladesh Dhaka,
    Thailand Bangkok, Vietnam Hanoi, Indonesia Jakarta, Romania Bucharest, Bulgaria Sofia,
    Serbia Belgrade, Croatia Zagreb, Kenya Nairobi, Nigeria Abuja, Ethiopia Addis,
    Somalia Mogadishu, Libya Tripoli, Tunisia Tunis, Morocco Rabat, Algeria Algiers,
    Sudan Khartoum, Uganda Kampala, Ghana Accra, Zimbabwe Harare, Qatar Doha, Yemen Sana,
    Australia Canberra, Iceland Reykjavik, Estonia Tallinn, Latvia Riga, Lithuania Vilnius,
    Armenia Yerevan
    """
)
LANGUAGES = table(
    """
    France French, Germany German, Italy Italian, Spain Spanish, Japan Japanese, China Chinese,
    Russia Russian, Greece Greek, Egypt Arabic, Turkey Turkish, Poland Polish, Austria German,
    Hungary Hungarian, Portugal Portuguese, Sweden Swedish, Norway Norwegian, Denmark Danish,
    Cuba Spanish, Peru Spanish, Chile Spanish, Iran Persian, Iraq Arabic, Syria Arabic,
    Lebanon Arabic, Jordan Arabic, Thailand Thai, Vietnam Vietnamese
    """
)
# Left out: countries on two continents, and the Americas, whose names have two words.
CONTINENTS: dict[str, str] = {
    country: continent
    for continent, countries in {
        "Europe": """France Germany Italy Spain Greece Poland Austria Hungary Portugal Ireland Sweden
            Norway Denmark Finland Belgium Romania Bulgaria Serbia Croatia Iceland Estonia Latvia
            Lithuania""",
        "Asia": """Japan China Iran Iraq Syria Lebanon Jordan Pakistan Afghanistan Nepal Bangladesh
            Thailand Vietnam Indonesia Qatar Yemen""",
        "Africa": """Egypt Kenya Nigeria Ethiopia Somalia Libya Tunisia Morocco Algeria Sudan Uganda
            Ghana Zimbabwe""",
    }.items()
    for country in countries.split()
}
UNRELATED = {
    "The opposite of hot is": "cold",
    "The opposite of black is": "white",
    "The opposite of up is": "down",
    "Monday, Tuesday, Wednesday,": "Thursday",
    "January, February, March,": "April",
    "one, two, three, four,": "five",
    "2, 4, 6, 8,": "10",
    "The sun rises in the east and sets in the": "west",
    "The largest planet in the solar system is": "Jupiter",
    "Water freezes at zero degrees": "Celsius",
    "The first president of the United States was George": "Washington",
    "Microsoft was founded by Bill": "Gates",
    "Apple was founded by Steve": "Jobs",
    "Barack": "Obama",
    "Harry": "Potter",
    "William": "Shakespeare",
    "Albert": "Einstein",
    "Romeo and": "Juliet",
    "Adam and": "Eve",
    "bread and": "butter",
    "salt and": "pepper",
    "Ladies and": "gentlemen",
    "Once upon a": "time",
    "Happy birthday to": "you",
    "Thank you very": "much",
    "The Lord of the": "Rings",
    "The Statue of": "Liberty",
    "The New York": "Times",
    "The Prime": "Minister",
    "They sailed across the Pacific": "Ocean",
    "They fought in World War": "II",
    "The president lives in the White": "House",
    "She moved to Los": "Angeles",
    "He lives in San": "Francisco",
    "The collapse of the Soviet": "Union",
    "The case went to the Supreme": "Court",
}
SENTENCES = {
    "government": "The government of {} meets in its capital,",
    "city": "The capital of {} is the city of",
    "called": "The capital city of {} is called",
}
# Two more questions about every country.
OTHERS = {
    "language": ("The official language of {} is", LANGUAGES),
    "continent": ("{} is a country in", CONTINENTS),
}
LAYER = {"GPT-2": 5, "SmolLM2": 12, "Qwen2.5": 10}  # five twelfths of the way, as in W25
KNOWN = 24  # the first countries whose capital the model knows. We test on these
EDITS = 12  # how many of them we edit in the notebook
GOAL = 3.0  # the target margin of the new capital over the old one, as in W25
GROUPS = "same question", "same country", "neither", "unrelated"
WAYS = "of its kind", "of all words"  # two ways to read off an answer
METHODS = "plain", "careful, course text", "careful, other countries"


class Fact(NamedTuple):
    country: str | None  # None if the fact isn't about a country
    question: str  # "capital", "language", "continent" or "other"
    prompt: str
    answer: str  # the right next word


Test = Callable[..., dict[str, tuple[int, int]]]


def side_effects(
    edited: Fact,
    new_answer: str,
    facts: Sequence[Fact],
    before: Sequence[str],
    after: Sequence[str],
) -> dict[str, tuple[int, int]]:
    """We want the model to answer `new_answer` to one fact, `edited`. How many other facts did we
    break? Sort them by what they share with the edited fact. "same question": the question, but
    about another country. "same country": the country, but another question. "neither": another
    country and another question. "unrelated": facts that aren't about a country at all.
    Leave out `edited`, facts the model got wrong before and facts whose right answer is
    `new_answer`. Any wrong answer afterwards breaks a counted fact. Return a dictionary
    with `(broken, counted)` for each of the four groups.

    A fact has a `country` (None if it isn't about one), a `question` and the right `answer`.
    `before` and `after` hold the model's answer to each fact, in the same order, without and with
    the edit. Decide which facts to count before looking at `after`.
    """
    broken, counted = dict.fromkeys(GROUPS, 0), dict.fromkeys(GROUPS, 0)
    for fact, old, new in zip(facts, before, after, strict=True):
        if fact == edited or old != fact.answer or fact.answer == new_answer:
            continue
        if fact.country is None:
            group = "unrelated"
        elif fact.country == edited.country:
            group = "same country"
        elif fact.question == edited.question:
            group = "same question"
        else:
            group = "neither"
        counted[group] += 1
        broken[group] += new != fact.answer
    return {group: (broken[group], counted[group]) for group in GROUPS}


def group_of(edited: Fact, fact: Fact) -> str:
    """The group of any fact, also of those that shouldn't be counted."""
    if fact.country is None:
        return "unrelated"
    if fact.country == edited.country:
        return "same country"
    return "same question" if fact.question == edited.question else "neither"


# Running an edited model


class Texts:
    """Some prompts of any length, run up to the edited layer once. Padding goes on the right, where
    no earlier word can see it."""

    def __init__(self, model: decoders.Decoder, layer: int, prompts: Sequence[str]) -> None:
        self.model, self.layer = model, layer
        start = int(model.encode([""])[0, 0])
        rows = [[start, *model.ids(prompt)] for prompt in prompts]
        self.lengths = torch.tensor([len(row) for row in rows])
        longest = max(map(len, rows))
        self.tokens = torch.tensor([row + [start] * (longest - len(row)) for row in rows])
        self.resid = model.embed(self.tokens)
        for index in range(layer):
            self.resid = model.run_block(index, self.resid)
        self.keys = read_keys(model, layer, self.resid)  # [prompt, position, unit]

    def last(self, added: Tensor | None = None, row: int | None = None) -> Tensor:
        """The last word's final state, `[prompt, width]`, with `added` on top of the MLP's output,
        `[prompt, position, width]`. Pass a `row` to run one prompt with many different additions."""
        resid, lengths = self.resid, self.lengths
        if row is not None and added is not None:
            resid = resid[row].expand(len(added), -1, -1)
            lengths = lengths[row].expand(len(added))

        def add(_, __, output: Tensor) -> Tensor:
            return output if added is None else output + added

        handle = writer(self.model, self.layer).register_forward_hook(add)
        try:
            resid = self.model.run_from(self.layer, resid)
        finally:
            handle.remove()
        rows = torch.arange(len(resid))
        return final_norm(self.model)(resid[rows, lengths - 1])

    def logits(self, change: Tensor | None = None) -> Tensor:
        """The logit of every next token, `[prompt, token]`, with a changed weight."""
        added = None if change is None else self.keys @ change
        return self.last(added) @ unembedding(self.model).T


def final_norm(model: decoders.Decoder) -> Any:
    inner: Any = model.model
    return inner.transformer.ln_f if model.name == "GPT-2" else inner.model.norm


def unembedding(model: decoders.Decoder) -> Tensor:
    """One row per token. A row times the final state is that token's logit."""
    inner: Any = model.model
    return inner.lm_head.weight


def writer(model: decoders.Decoder, layer: int) -> Any:
    """The matrix that the edits change: it writes the MLP's output."""
    mlp: Any = model.blocks[layer].mlp
    return mlp.c_proj if model.name == "GPT-2" else mlp.down_proj


def read_keys(model: decoders.Decoder, layer: int, resid: Tensor) -> Tensor:
    """What this matrix reads, for the residual stream that enters the block."""
    keys = []
    handle = writer(model, layer).register_forward_pre_hook(lambda _, given: keys.append(given[0]))
    try:
        model.run_block(layer, resid)
    finally:
        handle.remove()
    return keys[0]


def moment(keys: Tensor) -> Tensor:
    """The second moment C of some keys, `[key, unit]`, plus W25's small multiple of the identity."""
    return gpt2.add_ridge(keys.T @ keys / len(keys))


def course_text() -> str:
    """The first course pages, more of them than we need."""
    folder = gpt2.ROOT / "chapter0_fundamentals" / "instructions" / "pages"
    pages = sorted(folder.glob("*.md"))[:4]
    return "".join(page.read_text(encoding="utf-8") for page in pages)[:130_000]


def course_keys(model: decoders.Decoder, layer: int, texts: int = 128, length: int = 128) -> Tensor:
    """The keys of the course pages that W25 used."""
    tokenizer: Any = model.tokenizer
    ids = tokenizer(course_text(), add_special_tokens=False, verbose=False).input_ids
    start = torch.full((texts, 1), int(model.encode([""])[0, 0]))
    tokens = torch.tensor(ids[: texts * (length - 1)]).view(texts, length - 1)
    found = []
    for part in torch.cat([start, tokens], dim=1).split(16):
        resid = model.embed(part)
        for index in range(layer):
            resid = model.run_block(index, resid)
        found.append(read_keys(model, layer, resid)[:, 1:].flatten(0, 1))
    return torch.cat(found)


def find_patches(texts: Texts, places: Tensor, directions: Tensor, goal: float) -> Tensor:
    """One vector per prompt. Added to the MLP's output at the country, it lifts the margin to the
    goal. We climb the margin in small steps and stop exactly at the goal, as in W25."""
    rows = torch.arange(len(places))
    step = 0.06 * texts.resid[rows, places].norm(dim=-1, keepdim=True)

    def margins(vectors: Tensor) -> Tensor:
        added = torch.zeros(*texts.tokens.shape, texts.model.width)
        added = added.index_put((rows, places), vectors)
        return (texts.last(added) * directions).sum(-1)

    before = after = torch.zeros(len(places), texts.model.width)
    for _ in range(100):
        with torch.enable_grad():
            vectors = after.clone().requires_grad_()
            reached = margins(vectors)
            (slope,) = torch.autograd.grad(reached.sum(), vectors)
        climbing = (reached < goal)[:, None]
        if not climbing.any():
            break
        before = torch.where(climbing, after, before)
        after = torch.where(
            climbing, after + step * slope / slope.norm(dim=-1, keepdim=True), after
        )
    else:
        raise RuntimeError("A patch did not reach its goal.")
    low, high = torch.zeros(len(places), 1), torch.ones(len(places), 1)
    for _ in range(12):
        middle = (low + high) / 2
        enough = (margins(before + middle * (after - before)) >= goal)[:, None]
        low, high = torch.where(enough, low, middle), torch.where(enough, middle, high)
    return before + high * (after - before)


def match(texts: Texts, row: int, change: Tensor, direction: Tensor, goal: float) -> Tensor:
    """Keep the first scale on each successively finer grid that reaches the target margin."""
    added = texts.keys[row] @ change
    low, high = 0.0, 2.0
    for count in (17, 9, 9):
        scales = torch.linspace(low, high, count)
        reached = texts.last(scales[:, None, None] * added, row=row) @ direction >= goal
        if not reached.any():
            raise RuntimeError("An edit did not reach its goal.")
        first = int(reached.int().argmax())
        low, high = scales[max(first - 1, 0)].item(), scales[first].item()
    return high * change


# The experiment


class Setup:
    """The countries, the facts and the three edits of one model."""

    def __init__(self, name: str, sentence: str = "government", edits: int = EDITS, seed: int = 0):
        if not 2 <= edits <= KNOWN:
            raise ValueError(f"Choose between 2 and {KNOWN} edits. Each needs another capital.")
        self.model, self.layer = decoders.load(name), LAYER[name]
        self.template = SENTENCES[sentence]
        single = [
            country
            for country, capital in CAPITALS.items()
            if self.model.is_single(f" {country}") and self.model.is_single(f" {capital}")
        ]
        found = self.next_words(self.texts([self.template.format(one) for one in single]))
        known = [one for one, word in zip(single, found, strict=True) if word == CAPITALS[one]]
        self.askable, self.known = len(single), len(known)
        needed = 2 * edits if seed else edits  # a second set of countries for the new edits
        if len(known) < needed:
            raise ValueError(f"{name} knows {len(known)} capitals here. We need {needed}.")
        rng = random.Random(seed)
        if seed:  # new countries first. The ones that seed 0 edits go to the end.
            new, old = known[edits:], known[:edits]
            rng.shuffle(new)
            known = [*new, *old]
        self.tested = known[:KNOWN]
        self.facts = [
            *(
                Fact(one, "capital", self.template.format(one), CAPITALS[one])
                for one in self.tested
            ),
            *(
                Fact(one, question, text.format(one), answers[one])
                for question, (text, answers) in OTHERS.items()
                for one in self.tested
                if one in answers
            ),
            *(Fact(None, "other", prompt, answer) for prompt, answer in UNRELATED.items()),
        ]
        self.asked = self.texts([fact.prompt for fact in self.facts])
        self.kinds = {
            question: self.single_words(answers)
            for question, answers in (
                ("capital", CAPITALS.values()),
                *((question, answers.values()) for question, (_, answers) in OTHERS.items()),
                ("other", UNRELATED.values()),
            )
        }
        self.start = self.asked.logits()
        self.before = self.answers(self.start)
        # Every edited country gets the capital of another one.
        self.edited = self.facts[:edits]
        order = list(range(edits))
        while any(new == old for old, new in enumerate(order)):
            rng.shuffle(order)
        self.new = [self.edited[one].answer for one in order]
        self.places = torch.tensor([self.place(row) for row in range(edits)])
        self.keys = self.asked.keys[torch.arange(edits), self.places]
        token = self.model.token
        rows = unembedding(self.model)
        self.directions = torch.stack(
            [
                rows[token(f" {new}")] - rows[token(f" {fact.answer}")]
                for fact, new in zip(self.edited, self.new, strict=True)
            ]
        )
        targets = self.texts([fact.prompt for fact in self.edited])
        self.values = find_patches(targets, self.places, self.directions, GOAL)

    def texts(self, prompts: Sequence[str]) -> Texts:
        return Texts(self.model, self.layer, prompts)

    def single_words(self, words: Iterable[str]) -> list[str]:
        return [word for word in dict.fromkeys(words) if self.model.is_single(f" {word}")]

    def next_words(self, texts: Texts, change: Tensor | None = None) -> list[str]:
        """The most likely word of all."""
        tokens = texts.logits(change).argmax(-1)
        return [word.strip() for word in self.model.words(tokens)]

    def answers(self, logits: Tensor, facts: Sequence[Fact] = ()) -> dict[str, list[str]]:
        """The answer to every fact, read off in two ways. "of its kind" is the likeliest of all
        capitals, languages or continents, or of all answers to the unrelated questions."""
        chosen = []
        for fact, row in zip(facts or self.facts, logits, strict=True):
            words = self.kinds[fact.question]
            tokens = [self.model.token(f" {word}") for word in words]
            chosen.append(words[int(row[tokens].argmax())])
        words = [word.strip() for word in self.model.words(logits.argmax(-1))]
        return {"of its kind": chosen, "of all words": words}

    def place(self, row: int) -> int:
        """The position of the country's last token in one of the prompts, after the start token."""
        return self.place_in(self.facts[row].prompt, str(self.facts[row].country))

    def place_in(self, prompt: str, country: str) -> int:
        return len(self.model.ids(prompt[: prompt.index(country) + len(country)]))

    def about_the_others(self, sentence: str) -> tuple[Texts, list[int]]:
        """A sentence about every country that we don't test, and where the country's name ends."""
        others = [one for one in CAPITALS if one not in self.tested]
        texts = self.texts([sentence.format(one) for one in others])
        return texts, [self.place_in(sentence.format(one), one) for one in others]

    def moment_of(self, sentence: str) -> Tensor:
        """C from one sentence about every country that we don't test."""
        texts, _ = self.about_the_others(sentence)
        inside = torch.arange(texts.tokens.shape[1]) < texts.lengths[:, None]
        inside[:, 0] = False  # the start token
        return moment(texts.keys[inside])

    def moments(self) -> dict[str, Tensor | None]:
        """What each edit protects."""
        return {
            "plain": None,
            "careful, course text": moment(course_keys(self.model, self.layer)),
            "careful, other countries": self.moment_of(self.template),
        }

    def changes(self, second_moment: Tensor | None) -> list[Tensor]:
        """One edit per country, each scaled to the goal."""
        found = []
        if second_moment is None:
            readers = self.keys
        else:  # Solve once for all countries. This is what `rank_one_edit` does for one key.
            readers = torch.linalg.solve(second_moment, self.keys.T).T
        for row, reader in enumerate(readers):
            full = torch.outer(reader, self.values[row]) / (reader @ self.keys[row])
            found.append(match(self.asked, row, full, self.directions[row], GOAL))
        return found

    def language_gain(self, row: int, logits: Tensor) -> dict | None:
        """The edit gives a country the capital of another one. Does the other one's language gain
        on the rest, too? In logits, against the average of all languages but these two."""
        country, languages = self.edited[row].country, OTHERS["language"][1]
        giver = next(one for one, capital in CAPITALS.items() if capital == self.new[row])
        asked = [(fact.country, fact.question) for fact in self.facts]
        words = self.kinds["language"]
        old, new = languages.get(str(country)), languages.get(giver)
        if old == new or old not in words or new not in words:
            return None
        fact = asked.index((country, "language"))
        if self.before["of its kind"][fact] != old:
            return None
        gain = (logits[fact] - self.start[fact])[[self.model.token(f" {word}") for word in words]]
        rest = [k for k, word in enumerate(words) if word not in (old, new)]
        return {
            "country": country,
            "new capital": self.new[row],
            "language": new,
            "gain": (gain[words.index(new)] - gain[rest].mean()).item(),
        }


def average(counts: Sequence[tuple[int, int]]) -> dict:
    """The share of all counted facts that broke. For the interval we resample the edits, each with
    all its facts, and divide after summing. So an edit with many facts weighs more, as in the
    share itself."""
    pairs = torch.tensor([pair for pair in counts if pair[1]] or [(0, 1)], dtype=torch.float)
    generator = torch.Generator().manual_seed(0)
    picks = torch.randint(len(pairs), (4000, len(pairs)), generator=generator)
    broken, counted = pairs[picks].sum(1).T
    share = pairs[:, 0].sum() / pairs[:, 1].sum()
    return {
        "mean": share.item(),
        "interval": (broken / counted).quantile(torch.tensor([0.025, 0.975])).tolist(),
        "broken": int(sum(broken for broken, _ in counts)),
        "counted": int(sum(counted for _, counted in counts)),
    }


def own_answers(setup: Setup, row: int, after: Sequence[str]) -> list[dict]:
    """The other facts about the edited country, with their answers before and after the edit."""
    edited, new = setup.edited[row], setup.new[row]
    return [
        {"country": fact.country, "new capital": new, "question": fact.question}
        | {"before": old, "after": word}
        for fact, old, word in zip(setup.facts, setup.before["of its kind"], after, strict=True)
        if fact != edited and fact.country == edited.country and old == fact.answer != new
    ]


def matching_capitals(
    facts: Sequence[Fact], targets: Sequence[str], words: Sequence[Sequence[str]]
) -> list[int]:
    """If we give Germany the capital Warsaw, can GPT-2 still name Poland's capital?
    Each edit has one such question. We count these separately."""
    row = {fact.answer: k for k, fact in enumerate(facts) if fact.question == "capital"}
    broken = sum(
        answers[row[target]] != target for target, answers in zip(targets, words, strict=True)
    )
    return [broken, len(targets)]


@torch.no_grad()
def compare(
    setup: Setup, side_effects: Test, moments: dict[str, Tensor | None] | None = None
) -> dict:
    """Edit one country after the other in three ways, and count the damage."""
    rows, answers = {}, {}
    for method, protect in (moments or setup.moments()).items():
        changes = setup.changes(protect)
        logits = [setup.asked.logits(change) for change in changes]
        after = [setup.answers(one) for one in logits]
        gains = [setup.language_gain(row, one) for row, one in enumerate(logits)]
        counts = {
            way: [
                side_effects(fact, new, setup.facts, setup.before[way], one[way])
                for fact, new, one in zip(setup.edited, setup.new, after, strict=True)
            ]
            for way in WAYS
        }
        words = [one["of all words"] for one in after]
        answers[method] = words[1]  # one raw example
        rows[method] = {
            "size": median(change.norm().item() for change in changes),
            "took hold": sum(one[row] == setup.new[row] for row, one in enumerate(words)),
            "broken": {
                way: {group: average([one[group] for one in counts[way]]) for group in GROUPS}
                for way in WAYS
            },
            "own answers": [
                one
                for row, words_of_its_kind in enumerate(after)
                for one in own_answers(setup, row, words_of_its_kind["of its kind"])
            ],
            "right answer is the new one": {
                way: matching_capitals(setup.facts, setup.new, [one[way] for one in after])
                for way in WAYS
            },
            "language gain": [gain for gain in gains if gain],
        }
    asked = [(fact.country, fact.question) for fact in setup.facts]
    first, edited = setup.tested[:2]
    shown = [
        0,
        1,
        2,
        *(asked.index(one) for one in product((first, edited), OTHERS) if one in asked),
    ]
    before = setup.before["of all words"]
    return {
        "layer": setup.layer,
        "sentence": setup.template,
        "one-token pairs": setup.askable,
        "known": setup.known,
        "edits": len(setup.edited),
        "example": {
            "edited": setup.edited[1].prompt,
            "new": setup.new[1],
            "rows": [
                [setup.facts[k].prompt, before[k], *(words[k] for words in answers.values())]
                for k in shown
            ],
        },
        "methods": rows,
    }


@lru_cache(maxsize=1)
def open_setup(model: str, edits: int = EDITS) -> Setup:
    with torch.no_grad():
        return Setup(model, edits=edits)


def experiment(side_effects: Test = side_effects, model: str = "GPT-2", edits: int = EDITS) -> dict:
    """Edit capitals in three ways and look at every other fact. We need at least two countries
    so each can take another's capital."""
    return {model: compare(open_setup(model, edits), side_effects)}


def try_text(sentence: str, model: str = "GPT-2", edits: int = EDITS) -> None:
    """Measure C on your own sentence about the countries that we don't test. Use {} for the
    country."""
    setup = open_setup(model, edits)
    with torch.no_grad():
        found = compare(setup, side_effects, {"careful, your C": setup.moment_of(sentence)})
    methods = found["methods"]
    parts = [
        *([f"Broken if {title}:", *damage(methods, way)] for way, title in TITLES.items()),
        [
            after_no_failure(edits),
            (
                "The new capital is the likeliest word of all after "
                f"{methods['careful, your C']['took hold']} of {edits} edits."
            ),
        ],
        own(methods),
    ]
    print(f"C from: {sentence.format('...')}", *("\n".join(part) for part in parts), sep="\n\n")


# What we print and draw


TITLES = {
    "of its kind": "the answer is the likeliest capital, language, continent, ...",
    "of all words": "the answer is the likeliest word of all",
}


def share_broken(row: dict) -> str:
    """No interval where nothing broke: resampling the edits would give [0, 0] every time."""
    if not row["counted"]:
        return "nothing counted"
    if not row["broken"]:
        return f"0 of {row['counted']}"
    low, high = (100 * end for end in row["interval"])
    return f"{row['broken']} of {row['counted']} [{low:.0f}, {high:.0f}]%"


def damage(methods: dict[str, dict], way: str) -> list[str]:
    """The four groups, one row per method. The interval is over edits."""
    wide = max(map(len, methods)) + 2
    matching = ", ".join(
        "{} of {}".format(*found["right answer is the new one"][way]) for found in methods.values()
    )
    return [
        f"  {'':<{wide}}{'size':>5}" + "".join(f"{group:>24}" for group in GROUPS),
        *(
            f"  {method:<{wide}}{found['size']:>5.1f}"
            + "".join(f"{share_broken(found['broken'][way][group]):>24}" for group in GROUPS)
            for method, found in methods.items()
        ),
        f"  Where the requested capital was already right, we count separately. {matching} broken.",
    ]


def after_no_failure(edits: int) -> str:
    """Why a zero on this panel doesn't give a failure rate for new edits."""
    return (
        "Intervals resample edits with counted facts in each group. Where nothing broke, every "
        f"resample gives zero, so we omit the interval. The {edits} edits share one set of "
        "countries and one shuffle of capitals. A zero here gives no bound for new edits."
    )


def own_language(found: dict) -> tuple[int, int]:
    rows = [one for one in found["own answers"] if one["question"] == "language"]
    return sum(one["before"] != one["after"] for one in rows), len(rows)


def own(methods: dict[str, dict]) -> list[str]:
    lines = ["What became of the edited country's own language and continent:"]
    for method, found in methods.items():
        broken, counted = own_language(found)
        lines.append(f"  {method}: {broken} of {counted} languages broken")
        lines += [
            f"    {one['country']} -> {one['new capital']}: {one['before']} became {one['after']}"
            for one in found["own answers"]
            if one["before"] != one["after"]
        ]
        gains = [one["gain"] for one in found["language gain"]]
        if gains:
            lines.append(
                f"    the new country's language gains on the others in {sum(g > 0 for g in gains)} "
                f"of {len(gains)} edits, by {min(gains):+.1f} to {max(gains):+.1f} logits"
            )
    return lines


def summary(result: dict) -> str:
    """Every number that the guide quotes, after one edit and a few of its answers."""
    lines = []
    for name, row in result.items():
        example, methods = row["example"], row["methods"]
        lines += [
            f'{name}, one edit: "{example["edited"]}" -> {example["new"]}. Most likely word of all:',
            f"  {'':<50}{'before':<10}{'plain':<10}{'course':<10}{'countries':<10}",
        ]
        for prompt, *words in example["rows"]:
            lines.append(f"  {prompt:<50}" + "".join(f"{word:<10}" for word in words))
        for way, title in TITLES.items():
            lines += [
                "",
                f"Broken by {row['edits']} edits, one at a time, if {title}:",
                *damage(methods, way),
            ]
        lines += ["", after_no_failure(row["edits"])]
        hold = ", ".join(f"{found['took hold']} of {row['edits']}" for found in methods.values())
        lines += [f"The new capital is the likeliest word of all: {hold}.", "", *own(methods)]
        lines.append("")
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """Damage by group. The three edits keep their order and their color."""
    figure, axes = plt.subplots(
        1, len(result), figsize=(8.6, 4.6), sharey=True, layout="constrained", squeeze=False
    )
    colors = core.BLUE, core.ORANGE, core.AQUA, core.MUTED
    labels = {
        "same question": "Other capitals",
        "same country": "The same country's\nlanguage, continent",
        "neither": "Other countries'\nlanguages, continents",
        "unrelated": "Facts without\na country",
    }
    for axis, (name, row) in zip(axes[0], result.items(), strict=True):
        for y, group in enumerate(GROUPS):
            height = 0.81 / len(row["methods"])
            for place, (method, found) in enumerate(row["methods"].items()):
                offset = (place - (len(row["methods"]) - 1) / 2) * height
                broken = found["broken"]["of its kind"][group]
                share, low, high = (100 * end for end in (broken["mean"], *broken["interval"]))
                axis.barh(
                    y + offset,
                    share,
                    height=0.93 * height,
                    color=colors[place],
                    label=None if y else f"{method} (size {found['size']:.1f})",
                )
                axis.plot([low, high], [y + offset] * 2, color=core.INK, linewidth=1.2)
                label = f"{share:.0f}%" if broken["counted"] else "nothing counted"
                if 0 < 100 * broken["broken"] < broken["counted"]:
                    label = "<1%"
                axis.annotate(
                    label,
                    (max(high, share), y + offset),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9,
                    color=core.INK,
                )
        ends = [
            100 * found["broken"]["of its kind"][group]["interval"][1]
            for found in row["methods"].values()
            for group in GROUPS
        ]
        axis.set_xlim(0, max(1.15 * max(ends), 10))
        axis.set_yticks(range(len(GROUPS)), [labels[group] for group in GROUPS])
        axis.set_ylim(len(GROUPS) - 0.5, -0.5)
        axis.set_title(f"{name}, {row['edits']} edits", loc="left", fontsize=11, color=core.INK)
        core.style(axis)
        axis.tick_params(axis="y", labelcolor=core.INK)
        axis.set_xlabel("Broken (% of the facts counted)", color=core.MUTED, fontsize=10)
        place = {"loc": "lower right"}
        if len(result) > 1:  # two narrow panels have no room for a legend
            place = {"loc": "upper left", "bbox_to_anchor": (0, -0.16)}
        axis.legend(frameon=False, fontsize=9.5, labelcolor=core.INK, **place)
    return core.titled(figure, "Change one capital: which other answers break?")


# The check


def check(function: Test) -> None:
    """Countries that don't exist, so that only the rules can give the answer."""

    def capital(country: str, answer: str) -> Fact:
        return Fact(country, "capital", f"The capital of {country} is", answer)

    def river(country: str, answer: str) -> Fact:
        return Fact(country, "river", f"The longest river of {country} is the", answer)

    def language(country: str, answer: str) -> Fact:
        return Fact(country, "language", f"The official language of {country} is", answer)

    edited = capital("Freedonia", "Marx")
    # The fact, the model's word before, its word after, and the group that should count it.
    rows = [
        (edited, "Marx", "Oz", None),
        (capital("Sylvania", "Trent"), "Trent", "Oz", "same question"),
        (capital("Ruritania", "Strelsau"), "Strelsau", "Strelsau", "same question"),
        (capital("Genovia", "Pyrus"), "Pyrus", "the", "same question"),
        (capital("Wakanda", "Birnin"), "the", "the", None),
        (capital("Latveria", "Doom"), "a", "Doom", None),
        (capital("Emerald", "Oz"), "Oz", "Oz", None),
        (river("Freedonia", "Rufus"), "Rufus", "Oz", "same country"),
        (river("Sylvania", "Amber"), "Amber", "Amber", "neither"),
        (river("Genovia", "Mia"), "Mia", "Rufus", "neither"),
        (river("Emerald", "Munch"), "Munch", "Munch", "neither"),
        (river("Wakanda", "Black"), "White", "Oz", None),
        (Fact("Freedonia", "anthem", "Freedonia's anthem is Hail,", "hail"), "Mary", "hail", None),
        (Fact(None, "other", "Two and two make", "four"), "four", "four", "unrelated"),
        (Fact(None, "other", "Black and", "white"), "white", "white", "unrelated"),
        (Fact(None, "other", "Follow the yellow", "brick"), "brick", "Oz", "unrelated"),
        (Fact(None, "other", "Lions and tigers and", "bears"), "the", "Oz", None),
    ]
    check_with(function, edited, "Oz", rows)
    check_with(function, edited, "Oz", rows[1:] + rows[:1])
    check_with(function, edited, "Oz", rows[:7] + rows[8:11])  # two groups stay empty

    # A language can change to another language. The country lending its capital can lose it,
    # too, but that comparison belongs in the separate count whether it breaks or survives.
    edited = capital("Sylvania", "Trent")
    continent = Fact("Sylvania", "continent", "Sylvania is a country in", "Europe")
    for capital_after, old, new, group in (
        ("Pyrus", "French", "Polish", "same country"),
        ("Oz", "French", "Spanish", "same country"),
        ("Pyrus", "French", "Pyrus", "same country"),
        ("Pyrus", "French", "French", "same country"),
        ("Pyrus", "Spanish", "Polish", None),
    ):
        rows = [
            (edited, "Trent", capital_after, None),
            (capital("Genovia", "Pyrus"), "Pyrus", "Oz", None),
            (language("Sylvania", "French"), old, new, group),
            (language("Genovia", "Polish"), "Polish", "Polish", "neither"),
            (language("Ruritania", "French"), "French", "French", "neither"),
        ]
        check_with(function, edited, "Pyrus", rows)
        # Two different facts about the edited country can break at once.
        rows.append((continent, "Europe", "Asia", "same country"))
        check_with(function, edited, "Pyrus", rows)


def check_with(function: Test, edited: Fact, new_answer: str, rows: list[tuple]) -> None:
    facts, before, after, groups = map(list, zip(*rows))
    answer = function(edited, new_answer, facts, before, after)
    assert isinstance(answer, dict) and set(answer) == set(GROUPS), (
        f"Return a dictionary with the keys {', '.join(map(repr, GROUPS))}, also for empty groups."
    )
    assert all(isinstance(pair, (tuple, list)) and len(pair) == 2 for pair in answer.values()), (
        "Each value should be a pair: (broken, counted)."
    )
    answer = {group: tuple(pair) for group, pair in answer.items()}

    def count(kept: Callable[[int], bool]) -> dict[str, tuple[int, int]]:
        found = dict.fromkeys(GROUPS, (0, 0))
        for k, fact in enumerate(facts):
            if kept(k):
                group = groups[k] or group_of(edited, fact)
                broken, counted = found[group]
                found[group] = broken + (after[k] != fact.answer), counted + 1
        return found

    def right(k: int) -> bool:
        return before[k] == facts[k].answer

    wanted = count(lambda k: groups[k] is not None)
    if answer == wanted:
        return

    total = sum(counted for _, counted in answer.values())
    assert total != len(facts), "You counted every fact. Some of them can't tell us anything."
    assert answer != count(lambda k: right(k) and facts[k] != edited), (
        f"One right answer is already {new_answer!r}. We track it separately even if it breaks. "
        "Decide what to count before looking at `after`."
    )
    assert answer != count(lambda k: facts[k] != edited and facts[k].answer != new_answer), (
        "You counted facts that the model got wrong before. The edit can't break those."
    )
    with_edited = [
        {**wanted, group: (wanted[group][0] + 1, wanted[group][1] + 1)} for group in GROUPS[:3]
    ]
    assert answer not in with_edited, (
        "You counted the edited fact itself. We wanted that one to change."
    )
    elsewhere = [one + other for one, other in zip(wanted["neither"], wanted["unrelated"])]
    assert answer != {**wanted, "neither": tuple(elsewhere), "unrelated": (0, 0)}, (
        'Facts without a country belong to "unrelated".'
    )
    sizes = {group: counted for group, (_, counted) in answer.items()}
    assert sizes == {group: counted for group, (_, counted) in wanted.items()}, (
        f"Not yet: you counted {sizes}. Which other facts were right before and have a right "
        f"answer different from {new_answer!r}?"
    )
    assert answer != {
        group: (sum(after[k] == new_answer for k in range(len(facts)) if groups[k] == group), size)
        for group, size in sizes.items()
    }, f"A fact is also broken if its new answer is wrong but isn't {new_answer!r}."
    assert answer != {g: (counted - broken, counted) for g, (broken, counted) in wanted.items()}, (
        "You counted the facts that survived."
    )
    raise AssertionError("A counted fact breaks whenever the answer in `after` is wrong.")


BROKEN = '''
def broken_side_effects(edited, new_answer, facts, before, after):
    broken, counted = dict.fromkeys(w25b.GROUPS, 0), dict.fromkeys(w25b.GROUPS, 0)
    for fact, new in zip(facts, after):
        if fact == edited:
            continue
        if fact.country is None:
            group = "unrelated"
        elif fact.country == edited.country:
            group = "same country"
        elif fact.question == edited.question:
            group = "same question"
        else:
            group = "neither"
        counted[group] += 1
        # "After the edit, how many answers are wrong?" sounds like damage.
        broken[group] += new != fact.answer
    return {group: (broken[group], counted[group]) for group in w25b.GROUPS}
'''
BROKEN_RUN = "w25b.experiment(side_effects=broken_side_effects)"


if __name__ == "__main__":
    core.command("W25b", experiment, summary, draw)
