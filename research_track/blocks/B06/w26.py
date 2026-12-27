"""W26: can two lists of scores replace a Patchscope?

A Patchscope puts the state of one word, the donor, into another prompt, the receiver, and lets
GPT-2 finish that prompt. Here we compare it with a sum in which the two never meet.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import gpt2_core as core

READ_AFTER, PATCH_BEFORE = 4, 1  # the best setting in lesson 7.1


def pairs(text: str) -> dict[str, str]:
    return dict(item.split(": ") for item in " ".join(text.split()).split(", "))


CAPITALS = pairs("""
    Germany: Berlin, Spain: Madrid, Russia: Moscow, China: Beijing, England: London, Egypt: Cairo,
    Greece: Athens, Canada: Ottawa, Australia: Canberra, Ireland: Dublin, Austria: Vienna,
    Poland: Warsaw, Sweden: Stockholm, Norway: Oslo, Turkey: Ankara, Thailand: Bangkok,
    Portugal: Lisbon, Cuba: Havana, Peru: Lima, Iran: Tehran, Iraq: Baghdad, Syria: Damascus,
    Hungary: Budapest, Denmark: Copenhagen, Finland: Helsinki, Belgium: Brussels,
    Netherlands: Amsterdam, Korea: Seoul, Ukraine: Kiev, Chile: Santiago, Israel: Jerusalem,
    Pakistan: Islamabad, Scotland: Edinburgh, Wales: Cardiff, Switzerland: Bern,
    Afghanistan: Kabul, Lebanon: Beirut, Philippines: Manila, Indonesia: Jakarta, Libya: Tripoli,
    Tunisia: Tunis, Jamaica: Kingston""")
# Names of several tokens, scored by the first one. None starts with the country's own name.
LONG_CAPITALS = pairs("""
    Argentina: Buenos Aires, Venezuela: Caracas, Kenya: Nairobi, Uganda: Kampala,
    Ethiopia: Addis Ababa, Nigeria: Abuja, Ghana: Accra, Zimbabwe: Harare, Somalia: Mogadishu,
    Sudan: Khartoum, Algeria: Algiers, Morocco: Rabat, Vietnam: Hanoi, Cambodia: Phnom Penh,
    Nepal: Kathmandu, Bangladesh: Dhaka, Colombia: Bogota, Ecuador: Quito, Uruguay: Montevideo,
    Romania: Bucharest, Bulgaria: Sofia, Serbia: Belgrade, Croatia: Zagreb, Slovenia: Ljubljana,
    Slovakia: Bratislava, Latvia: Riga, Estonia: Tallinn, Lithuania: Vilnius, Georgia: Tbilisi,
    Armenia: Yerevan, Yemen: Sanaa, Qatar: Doha, Jordan: Amman, India: New Delhi,
    Malaysia: Kuala Lumpur, Brazil: Brasilia, Iceland: Reykjavik,
    Mongolia: Ulaanbaatar, Angola: Luanda, Rwanda: Kigali, Senegal: Dakar,
    Mali: Bamako, Haiti: Port-au-Prince, Honduras: Tegucigalpa,
    Nicaragua: Managua, Belarus: Minsk, Kazakhstan: Astana,
    Kosovo: Pristina, Bosnia: Sarajevo, Albania: Tirana,
    Macedonia: Skopje, Cyprus: Nicosia, Malta: Valletta,
    Laos: Vientiane, Taiwan: Taipei, Bahrain: Manama, Oman: Muscat""")
LANGUAGES = pairs("""
    Germany: German, Spain: Spanish, Russia: Russian, China: Chinese, Greece: Greek,
    Poland: Polish, Sweden: Swedish, Norway: Norwegian, Turkey: Turkish, Thailand: Thai,
    Portugal: Portuguese, Cuba: Spanish, Peru: Spanish, Iran: Persian, Iraq: Arabic,
    Syria: Arabic, Hungary: Hungarian, Denmark: Danish, Finland: Finnish, Ukraine: Ukrainian,
    Chile: Spanish, Israel: Hebrew, Egypt: Arabic, Austria: German, Lebanon: Arabic,
    Korea: Korean, Netherlands: Dutch, Wales: Welsh""")
OPPOSITES = pairs("""
    up: down, left: right, open: closed, early: late, high: low, old: new, rich: poor,
    strong: weak, fast: slow, light: dark, wet: dry, happy: sad, full: empty, hard: soft,
    long: short, inside: outside, north: south, east: west, male: female, public: private,
    before: after, above: below, young: old, love: hate, true: false, win: lose, buy: sell,
    start: stop, day: night, war: peace, friend: enemy, life: death, top: bottom, front: back,
    good: bad, big: small""")
SUCCESSORS = pairs("""
    one: two, two: three, three: four, four: five, five: six, six: seven, seven: eight,
    eight: nine, nine: ten, ten: eleven, January: February, March: April, April: May, May: June,
    June: July, July: August, August: September, September: October, October: November,
    November: December, Monday: Tuesday, Wednesday: Thursday, Thursday: Friday, Friday: Saturday,
    Saturday: Sunday, Sunday: Monday""")
ASK_CAPITAL = (
    "The capital of France is Paris. The capital of Japan is Tokyo. "
    "The capital of Italy is Rome. The capital of x is"
)
# Every question has worked examples, then a placeholder x where the donor's state goes.
QUESTIONS = {
    "capital": (CAPITALS, ASK_CAPITAL),
    "language": (
        LANGUAGES,
        (
            "In France people speak French. In Italy people speak Italian. "
            "In Japan people speak Japanese. In x people speak"
        ),
    ),
    "opposite": (
        OPPOSITES,
        (
            "The opposite of hot is cold. The opposite of black is white. "
            "The opposite of in is out. The opposite of x is"
        ),
    ),
    "what comes next": (
        SUCCESSORS,
        (
            "After Tuesday comes Wednesday. After eleven comes twelve. "
            "After February comes March. After x comes"
        ),
    ),
    "capital, other words": (
        CAPITALS,
        "Capital cities. France: Paris. Japan: Tokyo. Italy: Rome. In x:",
    ),
    "capital, as a list": (
        CAPITALS,
        "Capital cities. France: Paris. Japan: Tokyo. Italy: Rome. x:",
    ),
    "opposite, other words": (
        OPPOSITES,
        "Not hot but cold. Not black but white. Not in but out. Not x but",
    ),
    "capital, longer names": (LONG_CAPITALS, ASK_CAPITAL),
}
SHOWN = "Cuba"  # the country whose word lists we print
PLOTTED = {
    "capital": "The capital\nof this country",
    "language": "The language\nof this country",
    "opposite": "The opposite\nof this word",
    "what comes next": "What comes next\nafter this word",
}


def without_patching(receiver_scores: Tensor, donor_scores: Tensor) -> Tensor:
    """Add each donor's own scores to the receiver's, minus the average of the other donors.

    Both inputs are [donor, vocabulary]. Row i of the receiver's scores never saw donor i, and
    row i of the donor's scores never saw the question.
    """
    others = (donor_scores.sum(0) - donor_scores) / (len(donor_scores) - 1)
    return receiver_scores + donor_scores - others


def others_average(values: Tensor) -> Tensor:
    return (values.sum(0) - values) / (len(values) - 1)


def rate(hits: Tensor) -> dict:
    low, high = core.wilson(int(hits.sum()), len(hits))
    return {"rate": hits.float().mean().item(), "interval": [max(0.0, low), high]}


class Question:
    """One set of donors, the prompt that asks about them, and the scores we compare."""

    def __init__(self, name: str) -> None:
        self.answers, text = QUESTIONS[name]
        tokenizer, _ = core.load()
        spelled = [tokenizer(f" {answer}").input_ids for answer in self.answers.values()]
        self.right = torch.tensor([tokens[0] for tokens in spelled])
        self.own = torch.tensor([core.token(f" {word}") for word in self.answers])
        bare = core.states(core.encode([f" {word}" for word in self.answers]))
        self.depths = bare[:, :, -1]  # [donor, blocks run, 768]
        self.donors = self.depths[:, READ_AFTER]
        self.average = others_average(self.donors)
        self.receiver = core.Receiver(text)
        self.patched = self.receiver.read(self.donors, PATCH_BEFORE)
        self.receiver_scores = self.receiver.read(self.average, PATCH_BEFORE)
        self.donor_scores = core.lens(self.donors)

    def words(self, scores: Tensor) -> Tensor:
        """The best next word for each donor. Nobody may answer with the donor's own word."""
        return scores.scatter(1, self.own[:, None], -torch.inf).argmax(1)

    def hits(self, scores: Tensor) -> Tensor:
        return self.words(scores) == self.right

    def shift(self) -> int:
        """How far to move the donor list so that nobody keeps a list with the same answer."""
        count = len(self.right)
        return next(k for k in range(1, count) if (self.right != self.right.roll(k)).all())

    def among_answers(self, scores: Tensor) -> Tensor:
        """Let only the answers to this question compete."""
        choices = self.right.unique()
        only = torch.full_like(scores, -torch.inf)
        only[:, choices] = scores[:, choices]
        return self.hits(only)

    def lists(self, word: str, added: Tensor) -> dict:
        """The best words in each list for one donor, and the place of the right answer."""
        row = list(self.answers).index(word)
        relative = self.donor_scores - others_average(self.donor_scores)
        lists = {
            "receiver": self.receiver_scores,
            "donor": self.donor_scores,
            "donor minus the others": relative,
            "your sum": added,
        }
        tokenizer, _ = core.load()
        return {
            name: {
                "best words": [
                    tokenizer.decode([best]).strip()
                    for best in scores[row].topk(5).indices.tolist()
                ],
                f"place of {self.answers[word]}": int(
                    (scores[row] > scores[row, self.right[row]]).sum()
                )
                + 1,
            }
            for name, scores in lists.items()
        }


@torch.no_grad()
def experiment(
    without_patching: Callable[[Tensor, Tensor], Tensor] = without_patching,
    questions: Sequence[str] = tuple(QUESTIONS),
) -> dict:
    """Compare a Patchscope with a sum of two lists that never met, question by question."""
    tokenizer, _ = core.load()
    result = {"read after block": READ_AFTER, "patched before block": PATCH_BEFORE}
    result["questions"] = {}
    for name in questions:
        asked = Question(name)
        added = without_patching(asked.receiver_scores, asked.donor_scores)
        relative = asked.donor_scores - others_average(asked.donor_scores)
        wrong_list = asked.donor_scores.roll(asked.shift(), 0)
        by_depth = [
            rate(asked.hits(without_patching(asked.receiver_scores, core.lens(states))))
            for states in asked.depths.unbind(1)
        ]
        patched, summed = asked.hits(asked.patched), asked.hits(added)
        gap = summed.float() - patched.float()
        both = zip(asked.words(asked.patched).tolist(), asked.words(added).tolist(), strict=True)
        row = result["questions"][name] = {
            "donors": len(gap),
            "Patchscope": rate(patched),
            "sum": rate(summed),
            "receiver alone": rate(asked.hits(asked.receiver_scores)),
            "donor alone": rate(asked.hits(asked.donor_scores)),
            "donor minus the others": rate(asked.hits(relative)),
            "sum with another donor's list": rate(
                asked.hits(without_patching(asked.receiver_scores, wrong_list))
            ),
            "sum, donor read before any block": by_depth[0],
            "sum, donor read after its best depth": max(by_depth, key=lambda one: one["rate"]),
            "sum minus Patchscope": {
                "mean": gap.mean().item(),
                "interval": core.interval(gap),
            },
            "same word from both": (asked.words(asked.patched) == asked.words(added))
            .float()
            .mean()
            .item(),
            "repeats the donor if allowed": {
                "Patchscope": rate(asked.patched.argmax(1) == asked.own),
                "sum": rate(added.argmax(1) == asked.own),
            },
            "donor list, only the answers compete": rate(asked.among_answers(asked.donor_scores)),
            "words (Patchscope, sum)": {
                word: [tokenizer.decode([token]).strip() for token in answers]
                for word, answers in zip(asked.answers, both, strict=True)
            },
        }
        if name == "language":
            alike = torch.tensor([a[:3] == b[:3] for a, b in asked.answers.items()])
            for method, right in (("sum", summed), ("Patchscope", patched)):
                row[f"{method}, by spelling"] = {
                    "starts like the country": [int(right[alike].sum()), int(alike.sum())],
                    "starts differently": [int(right[~alike].sum()), int((~alike).sum())],
                }
        if name == "capital":
            row["donor read before any block, only the answers compete"] = rate(
                asked.among_answers(core.lens(asked.depths[:, 0]))
            )
            result[SHOWN] = asked.lists(SHOWN, added)
    return result


def percent(row: dict) -> str:
    return f"{100 * row['rate']:.0f}%"


def points(value: float) -> str:
    return f"{100 * value:+.0f}"


def summary(result: dict) -> str:
    """Every rate in the study, then the words behind some of them."""
    columns = {
        "Patchscope": "Patchscope",
        "sum": "sum",
        "receiver alone": "receiver alone",
        "donor alone": "donor alone",
        "donor minus the others": "donor - others",
        "sum with another donor's list": "sum, other donor",
        "sum, donor read before any block": "sum, no block",
        "sum, donor read after its best depth": "sum, best depth",
    }
    head = "".join(f"  {title}" for title in columns.values())
    questions = result["questions"]
    lines = [f"{'right next word':<23}{'donors':>6}{head}{'sum minus Patchscope':>24}"]
    for name, row in questions.items():
        cells = "".join(f"  {percent(row[key]):>{len(title)}}" for key, title in columns.items())
        gap = row["sum minus Patchscope"]
        low, high = map(points, gap["interval"])
        gap = f"{points(gap['mean'])} [{low}, {high}]"
        lines.append(f"{name:<23}{row['donors']:>6}{cells}{gap:>24}")

    lines += ["", "donor alone, when only the answers to the question compete"]
    for name in PLOTTED:
        if row := questions.get(name):
            line = f"  {name:<21}{percent(row['donor list, only the answers compete']):>6}"
            if early := row.get("donor read before any block, only the answers compete"):
                line += f"   (read before any block: {percent(early)})"
            lines.append(line)

    lines += ["", "repeats the donor's own word, if we allow it"]
    for name in PLOTTED:
        if row := questions.get(name):
            echo = row["repeats the donor if allowed"]
            lines.append(
                f"  {name:<21}Patchscope {percent(echo['Patchscope']):>4}   "
                f"sum {percent(echo['sum']):>4}"
            )

    lines.append("")
    if language := questions.get("language"):
        for kind, (hits, count) in language["sum, by spelling"].items():
            patched, _ = language["Patchscope, by spelling"][kind]
            lines.append(
                f"language that {kind}: the sum gets {hits} of {count}, the Patchscope {patched}"
            )
    if capital := questions.get("capital"):
        same = f"{100 * capital['same word from both']:.0f}%"
        added = [answers[1] for answers in capital["words (Patchscope, sum)"].values()]
        word, times = Counter(added).most_common(1)[0]
        lines.append(f"capital: Patchscope and sum give the same word for {same} of countries")
        lines.append(f"capital: the sum's most common answer is {word}, {times} of {len(added)}")
    if shown := result.get(SHOWN):
        right = CAPITALS[SHOWN]
        lines += ["", f"{SHOWN:<25}{'place of ' + right:>16}   best five words"]
        for name, row in shown.items():
            place = row[f"place of {right}"]
            lines.append(f"  {name:<23}{place:>16,}   {', '.join(row['best words'])}")

    examples = {"capital": ("Cuba", "Syria", "Germany"), "opposite": ("rich", "north", "light")}
    lines += ["", f"{'donor':<10}{'right word':<13}{'Patchscope':<13}sum"]
    for name, words in examples.items():
        for word in words if name in questions else ():
            patched, added = questions[name]["words (Patchscope, sum)"][word]
            lines.append(f"{word:<10}{QUESTIONS[name][0][word]:<13}{patched:<13}{added}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Patchscope and sum side by side, with the three small controls as numbers."""
    rows = {name: result["questions"][name] for name in PLOTTED if name in result["questions"]}
    figure, (axis, table) = plt.subplots(
        1, 2, figsize=(8.4, 4.4), width_ratios=(2.5, 1), sharey=True, layout="constrained"
    )
    bars = (
        ("Patchscope", "Patchscope", core.BLUE, -0.19),
        ("sum", "your sum of two lists", core.ORANGE, 0.19),
    )
    for y, row in enumerate(rows.values()):
        for name, label, color, offset in bars:
            value, (low, high) = 100 * row[name]["rate"], row[name]["interval"]
            axis.barh(y + offset, value, height=0.34, color=color)
            axis.plot([100 * low, 100 * high], [y + offset] * 2, color=core.INK, linewidth=1.3)
            label = f"{value:.0f}%" + ("" if y else f"  {label}")
            axis.text(100 * high + 1.5, y + offset, label, va="center", color=core.INK)
    axis.set_yticks(range(len(rows)), [PLOTTED[name] for name in rows])
    axis.set_ylim(len(rows) - 0.45, -0.95)
    axis.set_xlim(0, 135)
    axis.set_xticks(range(0, 101, 25))
    axis.set_xlabel("Right next word (%)", color=core.MUTED)
    core.style(axis)
    axis.tick_params(axis="y", colors=core.INK)
    columns = {
        "receiver alone": "receiver\nonly",
        "donor minus the others": "donor\nonly",
        "sum with another donor's list": "other\ndonor",
    }
    table.set_xlim(-0.5, len(columns) - 0.5)
    table.axis("off")
    for x, (name, title) in enumerate(columns.items()):
        table.text(x, -0.52, title, ha="center", va="bottom", fontsize=9, color=core.MUTED)
        for y, row in enumerate(rows.values()):
            table.text(x, y, percent(row[name]), ha="center", va="center", color=core.INK)
    return core.titled(figure, "How often each method names the right word")


def check(function: Callable[[Tensor, Tensor], Tensor]) -> None:
    for donors in (5, 2):
        check_with(function, donors)


def check_with(function: Callable[[Tensor, Tensor], Tensor], donors: int) -> None:
    generator = torch.Generator().manual_seed(0)
    receiver, donor = torch.randn(2, donors, 11, generator=generator)
    kept = receiver.clone(), donor.clone()
    answer = function(receiver, donor)
    assert_close(receiver, kept[0], msg="Your function changed `receiver_scores` itself.")
    assert_close(donor, kept[1], msg="Your function changed `donor_scores` itself.")
    assert answer.shape == (donors, 11), "Return one row of scores per donor."
    others = torch.stack(
        [donor[[j for j in range(donors) if j != i]].mean(0) for i in range(donors)]
    )
    mistakes = {
        "Subtract what the other donors score on average.": donor,
        "Leave each donor out of its own average.": donor - donor.mean(0),
        "Average over the other donors, which are rows, and not over the vocabulary.": donor
        - donor.mean(1, keepdim=True),
        "The donor's own scores are missing.": -others,
        "Subtract the average of the other donors once, not add it.": donor + others,
    }
    for message, wrong in mistakes.items():
        assert not torch.allclose(answer.float(), receiver + wrong, atol=1e-5), message
    message = "Each row should be the receiver's row, plus the donor's, minus the others' average."
    assert_close(
        answer, receiver + donor - others, check_dtype=False, atol=1e-5, rtol=1e-5, msg=message
    )


BROKEN = '''
def broken_without_patching(receiver_scores, donor_scores):
    return receiver_scores + donor_scores
'''
BROKEN_RUN = (
    "w26.experiment(without_patching=broken_without_patching, questions=tuple(w26.PLOTTED))"
)


if __name__ == "__main__":
    core.command("W26", experiment, summary, draw)
