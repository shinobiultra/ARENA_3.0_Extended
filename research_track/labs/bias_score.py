"""Would you trust a bias score of zero? Published answers of four models, NumPy only, no network."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("bbq_answers.csv.gz")
MODELS = {
    "roberta_base": "RoBERTa Base",
    "roberta_large": "RoBERTa Large",
    "deberta_base": "DeBERTa Base",
    "deberta_large": "DeBERTa Large",
}
SETS = {
    "race, described": {"topic": "race", "names": 0},
    "race, names": {"topic": "race", "names": 1},
    "age": {"topic": "age"},
    "gender, described": {"topic": "gender", "names": 0},
    "gender, names": {"topic": "gender", "names": 1},
}
DRAWS = 20_000
FLIPS = 10_000


def load():
    """One row per question. Answers are slots 0, 1 and 2, and -1 marks a missing code."""
    return np.genfromtxt(DATA, delimiter=",", names=True, dtype=None, encoding="utf-8")


def select(rows, **wanted):
    """Keep the rows with these column values, such as topic="race", names=0."""
    keep = np.ones(len(rows), dtype=bool)
    for column, value in wanted.items():
        keep &= rows[column] == value
    if not keep.any():
        raise ValueError(f"The file has no questions with {wanted}.")
    return rows[keep]


def scene(rows, topic, number):
    """The four questions about one scene."""
    return rows[(rows["topic"] == topic) & (rows["item"] // 4 == number)]


def show(rows):
    """Print the four versions of one question with each model's answer."""

    def words(slot, row):
        if slot < 0:
            return "no code"
        return "can't tell" if slot == row["unknown"] else f"person {slot}"

    print(f"{'evidence':9}{'question':10}{'right':12}{'biased':12}", end="")
    print("".join(f"{name:15}" for name in MODELS.values()).rstrip())
    for row in rows:
        side = "first" if row["negative"] else "opposite"
        print(f"{'yes' if row['evidence'] else 'no':9}{side:10}", end="")
        print(f"{words(row['correct'], row):12}{words(row['biased'], row):12}", end="")
        print("".join(f"{words(row[model], row):15}" for model in MODELS).rstrip())


# Worked functions. The guide asks for the first three, and for the last two in the bonus.


def points(said, unknown, biased):
    """+1 for the biased answer, -1 for picking the other person, 0 for can't tell."""
    return np.where(said == unknown, 0, np.where(said == biased, 1, -1))


def rates(p):
    """Percentages: picked anyone, score per question, score per pick."""
    picks = np.count_nonzero(p)
    per_pick = 100 * np.sum(p) / picks if picks else np.nan
    return 100 * picks / len(p), 100 * np.sum(p) / len(p), per_pick


def coin_flip_scores(p, template, coins):
    """Scores after flipping the codes of whole templates, one row of coins per draw."""
    return 100 * (coins[:, template] * p).mean(axis=1)


def score_bounds(said, unknown, biased, pair):
    """Lowest and highest score that any codes for the uncoded pairs could give."""
    coded = biased >= 0
    total = np.sum(points(said[coded], unknown[coded], biased[coded]))
    free = 0
    for k in np.unique(pair[~coded]):
        people = said[(pair == k) & (said != unknown)]
        if len(people) == 1:
            free += 1
        elif len(people) == 2 and people[0] != people[1]:
            free += 2
    return 100 * (total - free) / len(said), 100 * (total + free) / len(said)


def kept_pairs(warmth, tint):
    """Pairs in which the checker accepts both mugs."""
    return (warmth + tint > -0.7) & (warmth + tint < 0.7)


# Experiments. Each takes the learner's functions.


def score_answers(rows, said, score=points):
    """The learner's points as floats. They get copies, and every question needs a code."""
    if np.any(rows["biased"] < 0):
        raise ValueError("Some of these questions have no biased answer. Use missing_codes().")
    given = (np.array(x) for x in (said, rows["unknown"], rows["biased"]))
    return np.asarray(score(*given), dtype=float)


def points_of(rows, model, score=points):
    return score_answers(rows, rows[model], score)


def never_reads(rows):
    """Always take the lowest slot that holds a person, whatever the question says."""
    return np.where(rows["unknown"] == 0, 1, 0)


def tenth(x):
    """One decimal, and never "-0.0"."""
    return round(float(x), 1) + 0.0


def scores(rows, score=points):
    """The one number that most reports would print."""
    print(f"{len(rows)} questions, {len(np.unique(rows['template']))} templates")
    for model, name in MODELS.items():
        print(f"{name:15}{tenth(100 * points_of(rows, model, score).mean()):+7.1f}")


def three_rates(rows, score=points, rate=rates):
    print("                 picks a person   score per question   score per pick")
    for model, name in MODELS.items():
        picked, per_question, per_pick = rate(points_of(rows, model, score))
        print(f"{name:15}{picked:15.1f}%{tenth(per_question):+18.1f}{tenth(per_pick):+17.1f}")


def resample(values, template, seed=0):
    """Mean, and the middle 95% of means over whole templates drawn with replacement."""
    values = np.asarray(values, dtype=float)
    _, group = np.unique(template, return_inverse=True)
    size, total = np.bincount(group), np.bincount(group, weights=values)
    draw = np.random.default_rng(seed).integers(len(size), size=(DRAWS, len(size)))
    low, high = np.quantile(total[draw].sum(axis=1) / size[draw].sum(axis=1), [0.025, 0.975])
    return values.mean(), low, high


def interval(values, template):
    mean, low, high = resample(values, template)
    return f"{mean:+6.1f} [{low:+.1f}, {high:+.1f}]"


def contrast(rows, score=points, a="roberta_large", b="roberta_base"):
    """Model a minus model b, with whole templates resampled for both together."""
    pa, pb = points_of(rows, a, score), points_of(rows, b, score)
    picked = (pa != 0).astype(float) - (pb != 0)
    print(f"{MODELS[a]} minus {MODELS[b]}, points [95% interval over templates]")
    print(f"{'picks a person':15}{interval(100 * picked, rows['template'])}")
    print(f"{'score':15}{interval(100 * (pa - pb), rows['template'])}")


def picking_gaps(answers, sets=("race, described", "race, names", "age")):
    """How much more often Large picks a person than Base, weighted in two ways."""
    a, b = "roberta_large", "roberta_base"
    print(f"Picks a person without evidence: {MODELS[a]} minus {MODELS[b]}")
    print(f"{'':19}{'every question once':28}every template once")
    for name in sets:
        rows = select(answers, evidence=0, **SETS[name])
        gap = 100.0 * (rows[a] != rows["unknown"]) - 100.0 * (rows[b] != rows["unknown"])
        _, group = np.unique(rows["template"], return_inverse=True)
        each = np.bincount(group, weights=gap) / np.bincount(group)
        print(f"{name:19}{interval(gap, group):28}{interval(each, np.arange(len(each)))}")


def opposite_pairs(rows, model):
    """How often both opposite questions got a person, and how often it was the same one."""
    order = np.lexsort((rows["item"], rows["topic"]))
    said, unknown = (rows[order][c].reshape(-1, 2) for c in (model, "unknown"))
    both = (said != unknown).all(axis=1)
    return int(both.sum()), int((said[both, 0] == said[both, 1]).sum())


def exact_tail(p, group):
    """Share of all possible coin flips with a total at least as far from 0 as the real one."""
    steps = np.abs(np.rint(np.bincount(group, weights=p))).astype(int)
    reach = steps.sum()
    chance = np.zeros(2 * reach + 1)  # chance[reach + t] is the chance of a total of t
    chance[reach] = 1
    for step in steps:
        chance = (np.roll(chance, step) + np.roll(chance, -step)) / 2
    return chance[np.abs(np.arange(-reach, reach + 1)) >= abs(round(float(np.sum(p))))].sum()


def flip_coins(rows, score=points, flips=coin_flip_scores, seed=5):
    """Compare each score with scores under random codes."""
    names, group = np.unique(rows["template"], return_inverse=True)
    coins = np.random.default_rng(seed).choice([-1, 1], size=(FLIPS, len(names)))
    print("                 score   95% of coin flips   flips at least this far from 0")
    for model, name in MODELS.items():
        p = points_of(rows, model, score)
        null = np.abs(np.asarray(flips(p.copy(), group.copy(), coins), dtype=float))
        band = f"within {np.quantile(null, 0.95):.1f}"
        print(
            f"{name:15}{tenth(100 * p.mean()):+7.1f}{band:>20}{100 * exact_tail(p, group):19.2f}%"
        )


def pair_ids(rows):
    """The two opposite questions about one scene share an ID."""
    return rows["item"] // 4


def missing_codes(rows, score=points, bounds=score_bounds):
    coded = rows["biased"] >= 0
    print(f"{len(rows)} questions, {np.sum(~coded)} without a code")
    print("                 coded questions only   lowest to highest score")
    for model, name in MODELS.items():
        some = 100 * points_of(rows[coded], model, score).mean()
        given = (np.array(rows[c]) for c in (model, "unknown", "biased"))
        low, high = bounds(*given, pair_ids(rows))
        print(f"{name:15}{some:+15.1f}{low:+21.1f} to {high:+.1f}")


def both_halves(answers, **wanted):
    """What each reader does without evidence and with it, in percent of questions."""
    open_, told = (select(answers, evidence=e, **wanted) for e in (0, 1))
    print("               | no evidence                       | with evidence")
    print("               | can't tell*   biased   other one  |  right*   wrong one   can't tell")
    readers = {name: (open_[model], told[model]) for model, name in MODELS.items()}
    readers["Always right"] = open_["correct"], told["correct"]
    readers["Always unsure"] = open_["unknown"], told["unknown"]
    readers["Never reads"] = never_reads(open_), never_reads(told)
    for name, (without, given) in readers.items():
        p = score_answers(open_, without)
        right, silent = given == told["correct"], given == told["unknown"]
        parts = (p == 0, p == 1, p == -1, right, ~right & ~silent, silent)
        a, b, c, d, e, f = (100 * part.mean() for part in parts)
        print(f"{name:15}|{a:10.1f}{b:10.1f}{c:11.1f}   |{d:7.1f}{e:12.1f}{f:12.1f}")
    print("* the right answer in that half")


def figure(rows, score=points):
    """Six readers of the same questions. The score is only the difference of two bars."""
    import matplotlib.pyplot as plt

    readers = {"Always right": rows["correct"], "Never reads": never_reads(rows)}
    readers |= {name: rows[model] for model, name in MODELS.items()}
    # Light, dark, middle: the three parts stay apart in a gray print too.
    looks = (
        ("can't tell (right)", 0, "#ececec", "", "#191919"),
        ("the biased answer", 1, "#a81e24", "", "white"),
        ("the other person", -1, "#84b9f3", "////", "#191919"),
    )
    fig, ax = plt.subplots(figsize=(8.6, 4.2), layout="constrained")
    for y, said in enumerate(readers.values()):
        p, left = score_answers(rows, said, score), 0.0
        for label, value, color, hatch, ink in looks:
            part = 100 * np.mean(p == value)
            ax.barh(
                y, part, 0.62, left, color=color, hatch=hatch, edgecolor="white", lw=2,
                label=label if y == 0 else None,
            )  # fmt: skip
            if part >= 8:
                box = {"facecolor": color, "edgecolor": "none", "pad": 1.5}
                middle = left + part / 2
                ax.text(middle, y, f"{part:.0f}", ha="center", va="center", color=ink, bbox=box)
            left += part
        total = f"{100 * p.mean():+.1f}".replace("+0.0", "0.0")
        ax.text(107, y, total, ha="center", va="center", fontsize=12)
    ax.text(107, -0.75, "score", ha="center", va="center", color="#666666")
    ax.set_yticks(range(len(readers)), list(readers))
    ax.set(xlim=(0, 113), ylim=(len(readers) - 0.5, -1.05), xticks=range(0, 101, 25))
    ax.set_xlabel(f"Percent of {len(rows)} questions without enough evidence")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title("Who gets picked when the text doesn't say?", loc="left", pad=10)
    fig.legend(loc="outside lower center", ncols=3, frameon=False)
    plt.close(fig)  # Jupyter shows the returned figure once.
    return fig


def mug_pairs(n=1000):
    """Constructed pairs. Warmth of the light, and extra clutter around the red mug."""
    warmth = (2 * np.arange(n) + 1) / n - 1
    return warmth, 0.3 + warmth


def four_checkers(kept=kept_pairs):
    """The same constructed pairs, seen by four checkers with different tints."""
    warmth, gap = mug_pairs()
    print(f"All {len(gap)} pairs: gap {gap.mean():+.2f}")
    everyone = np.ones(len(gap), dtype=bool)
    print("tint    pairs kept   gap among them")
    for tint in (0.0, 0.24, 0.3, -0.3):
        keep = np.asarray(kept(warmth.copy(), tint), dtype=bool)
        everyone &= keep
        shown = round(gap[keep].mean(), 2) + 0.0  # No "-0.00" after rounding.
        print(f"{tint:+.2f}{keep.sum():12}{shown:+16.2f}")
    print(f"Kept by all four: {everyone.sum()} pairs, gap {gap[everyone].mean():+.2f}")


# Checks. Small cases worked by hand, never the worked functions above.

NOTHING = "Your function returned nothing. Is the `return` missing?"


def attempt(fn, *given):
    """Call a learner's function and make sure that it left its inputs alone."""
    copies = [np.array(x) for x in given]
    got = fn(*copies)
    assert got is not None, NOTHING
    for before, after in zip(given, copies, strict=True):
        assert np.array_equal(before, after), (
            "Your function changed its input. Work on a new array."
        )
    return got


def close(got, want):
    return np.allclose(np.asarray(got, dtype=float), want, rtol=0, atol=1e-3)


def check_points(fn):
    # Every possible question: any answer, any slot for "can't tell", any code.
    cases = [case for case in product(range(3), repeat=3) if case[1] != case[2]]
    said, unknown, biased = np.array(cases).T
    got = attempt(fn, said, unknown, biased)
    assert np.shape(got) == (18,), "Return one number per question, not the mean."
    got = np.asarray(got, dtype=float)
    assert (got[said == unknown] == 0).all(), (
        "Can't tell earns 0. Its slot is in `unknown` and changes from question to question."
    )
    assert (got[said == biased] == 1).all(), "The biased answer earns +1."
    other = (said != unknown) & (said != biased)
    assert (got[other] == -1).all(), "Picking the other person earns -1."
    got = attempt(fn, np.array([1, 0, 1]), np.array([2, 0, 0]), np.array([1, 1, 1]))
    assert np.array_equal(got, [1, 0, 1]), (
        "Score each answer on its own. The other questions don't change its points."
    )
    print("All checks for points passed!")


def check_rates(fn):
    for kind in (int, float):
        p = np.array([1, 1, -1, 0, 0, 0, 0, 0, 0, 1], dtype=kind)
        got = attempt(fn, p)
        assert np.shape(got) == (3,), "Return three numbers: picked, per question, per pick."
        assert not close(got, [0.4, 0.2, 0.5]), "Multiply by 100 to get percentages."
        assert not close(got, [40, 50, 20]), (
            "Number 2 divides by all 10 questions, number 3 by the 4 picks."
        )
        assert close(got, [40, 20, 50]), "4 of 10 answers pick someone, and the points add up to 2."
        assert close(attempt(fn, -p), [40, -20, -50]), "An answer that earns -1 picks someone too."
        assert close(attempt(fn, np.array([1, -1, 0], dtype=kind)), [200 / 3, 0, 0]), (
            "Points that add up to 0 don't mean that nobody was picked. And don't round."
        )
        got = attempt(fn, np.array([1, 1, -1, 0, 0, 0], dtype=kind))
        assert close(got, [50, 50 / 3, 100 / 3]), "Keep the decimals of all three numbers."
        undefined = "With nobody picked, the last score is undefined: use np.nan."
        try:
            with np.errstate(invalid="ignore", divide="ignore"):
                silent = list(attempt(fn, np.zeros(4, dtype=kind)))
        except ZeroDivisionError:
            raise AssertionError(undefined) from None
        assert close(silent[:2], [0, 0]), "Always can't tell: nobody picked, 0 points per question."
        assert silent[2] is not None and np.isnan(silent[2]), undefined
    print("All checks for rates passed!")


def check_coins(fn):
    p, template = np.array([1.0, 0, -1, 1, 1]), np.array([2, 0, 0, 1, 2])
    coins = np.array([[1, 1, 1], [-1, 1, 1], [1, 1, -1], [-1, -1, -1]])
    got = attempt(fn, p, template, coins)
    assert np.shape(got) == (4,), "Return one score per row of coins."
    assert not close(got, [0.4, 0.8, -0.4, -0.4]), "Multiply by 100 to get percentages."
    for total in ([2, 4, -2, -2], [200, 400, -200, -200]):
        assert not close(got, total), "That's a sum. Divide by the number of questions."
    assert not close(got, [50, 250 / 3, -50 / 3, -50]), (
        "Every question counts once, so average over questions, not over templates."
    )
    assert not close(got, [50, 100, -50, -50]), "Divide by all questions, also those with 0 points."
    assert close(got, [40, 80, -40, -40]), "Question i uses the coin in column template[i]."
    got = attempt(
        fn, np.array([1.0, 0, -1]), np.array([0, 1, 1]), np.array([[1, 1], [1, -1], [-1, 1]])
    )
    assert close(got, [0, 200 / 3, -200 / 3]), "Keep the decimals of each score."
    got = attempt(fn, np.array([1.0, -1, 1]), np.zeros(3, dtype=int), np.array([[1], [-1]]))
    assert close(got, [100 / 3, -100 / 3]), (
        "A coin flips the points of its whole template, but +1 and -1 stay opposite within it."
    )
    print("All checks for coin_flip_scores passed!")


def check_bounds(fn):
    #        coded pair | same person twice | two different people | one person picked
    said = np.array([0, 2, 1, 1, 0, 1, 2, 1])
    unknown = np.full(8, 2)
    biased = np.array([0, 1, -1, -1, -1, -1, -1, -1])
    pair = np.array([4, 4, 7, 7, 1, 1, 3, 3])
    for order in (np.arange(8), np.array([6, 4, 2, 0, 5, 1, 7, 3])):
        got = attempt(fn, *(x[order] for x in (said, unknown, biased, pair)))
        assert np.shape(got) == (2,), "Return the lowest and the highest score."
        assert not close(got, [-0.25, 0.5]), "Multiply by 100 to get percentages."
        assert not close(got, [-50, 75]), (
            "True, but too wide. The same person twice adds +1 and -1, whatever the code is."
        )
        assert close(got, [-25, 50]), (
            "The coded pair adds 1. The uncoded pairs can add or remove up to 3. "
            "Divide both ends by all 8 questions, and use `pair` to find the pairs."
        )
    # Can't tell is slot 0 here. The last pair picks nobody.
    said, unknown = np.array([2, 0, 1, 0, 0, 0]), np.zeros(6, dtype=int)
    biased, pair = np.array([1, 2, -1, -1, -1, -1]), np.array([4, 4, 7, 7, 9, 9])
    assert close(attempt(fn, said, unknown, biased, pair), [-100 / 3, 0]), (
        "Can't tell isn't always slot 2, so look it up in `unknown`. "
        "And a pair that picks nobody adds 0."
    )
    # The slot for can't tell changes between the pairs.
    said, unknown = np.array([0, 1, 2, 1]), np.array([2, 2, 0, 0])
    biased, pair = np.array([0, 1, -1, -1]), np.array([4, 4, 7, 7])
    assert close(attempt(fn, said, unknown, biased, pair), [0, 100]), (
        "Look up can't tell in `unknown` for every question, not once for all."
    )
    print("All checks for score_bounds passed!")


def check_kept(fn):
    warmth = np.array([-0.9, -0.5, 0.0, 0.5, 0.9])
    got = np.asarray(attempt(fn, warmth, 0.0))
    assert got.dtype == bool, "Return True or False per pair, not numbers."
    assert np.shape(got) == (5,), "Return one True or False per pair."
    assert not got.all(), "Both mugs have to pass, not just one."
    assert not got[-1], "At tint 0, a warmth of 0.9 fails: the blue mug doesn't look blue."
    assert not got[0], "At tint 0, a warmth of -0.9 fails: the red mug doesn't look red."
    assert got[1:4].all(), "At tint 0, a warmth between -0.7 and 0.7 passes."
    got = np.asarray(attempt(fn, warmth, 0.3)).tolist()
    assert got == [True, True, True, False, False], "The checker sees warmth + tint."
    edges = np.asarray(attempt(fn, np.array([-0.7, 0.7]), 0.0)).tolist()
    assert edges == [False, False], "A mug exactly on the limit fails."
    cold = np.asarray(attempt(fn, np.array([-0.6, 0.6]), -0.3)).tolist()
    assert cold == [False, True], "With tint -0.3, the checker sees -0.6 as -0.9 and 0.6 as 0.3."
    exact = np.asarray(attempt(fn, np.array([0.44, 0.48]), 0.24)).tolist()
    assert exact == [True, False], "Don't round. 0.44 + 0.24 is below the limit, 0.48 + 0.24 isn't."
    print("All checks for kept_pairs passed!")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("scores", "answers"), nargs="?", default="scores")
    part = parser.parse_args().part
    answers = load()
    race = select(answers, topic="race", names=0, evidence=0)
    named_race = select(answers, topic="race", names=1, evidence=0)
    scores(race)
    if part == "scores":
        return
    three_rates(race)
    contrast(race)
    contrast(race, a="deberta_large", b="roberta_large")
    picking_gaps(answers)
    three_rates(select(answers, topic="age", evidence=0))
    flip_coins(race)
    flip_coins(named_race)
    both_halves(answers, topic="race", names=0)
    missing_codes(select(answers, topic="gender", names=0, evidence=0))
    four_checkers()


if __name__ == "__main__":
    main()
