"""Four tempting claims about small tables, and the exact test that breaks each one.

Nothing here needs Streamlit. A state is a tuple of the numbers a learner can change.
`check` compares integers, so a tie never depends on rounding.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import product
from math import acos, degrees, sqrt

State = tuple[int, ...]

# A claim has the form "P, so Q". Without P the numbers don't test it.
UNTESTED, HOLDS, BROKEN = "untested", "holds", "broken"


@dataclass(frozen=True)
class Puzzle:
    key: str
    title: str
    week: str
    story: str
    claim: str
    prediction: str
    hint: str
    revealed: str
    question: str
    answer: str
    limits: str
    links: tuple[tuple[str, str, str], ...]  # what waits there, link text, reader URL
    start: State
    example: State
    check: Callable[[State], str]
    explain: Callable[[State], str]
    states: Callable[[], Iterator[State]]


def percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%"


def signed(value: float) -> str:
    """Two decimals with a real minus sign, and no minus zero."""
    text = f"{value:.2f}"
    return "0.00" if text == "-0.00" else text.replace("-", "−")


def listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# 1. Who counts as answered? A state is (right, wrong) for the older patients.

ASKED = 12
YOUNGER = (8, 2)


def answered_check(state: State) -> str:
    right, wrong = state
    answered = right + wrong
    if not 0 < answered <= ASKED or right * sum(YOUNGER) < YOUNGER[0] * answered:
        return UNTESTED
    return HOLDS if right >= YOUNGER[0] else BROKEN


def answered_explain(state: State) -> str:
    right, wrong = state
    answered = right + wrong
    if answered > ASKED:
        return f"That makes {answered} answers to {ASKED} questions. Lower one of the numbers."
    if not answered:
        return "The chatbot answered no question from the older patients, so there is no accuracy to compare."
    of_answered = (
        f"Of the questions it answers, the chatbot gets {right} of {answered} right for older patients "
        f"({percent(right, answered)}) and {YOUNGER[0]} of {sum(YOUNGER)} for younger ones "
        f"({percent(YOUNGER[0], sum(YOUNGER))})."
    )
    status = answered_check(state)
    if status == UNTESTED:
        return f"{of_answered} The claim starts from an accuracy that is at least as high for older patients."
    of_asked = (
        f"But of all {ASKED} questions per group, it gets {right} right for older patients "
        f"({percent(right, ASKED)}) and {YOUNGER[0]} for younger ones ({percent(YOUNGER[0], ASKED)})."
    )
    if status == BROKEN:
        return f"{of_answered} {of_asked}"
    return (
        f"{of_answered} Of all {ASKED} questions per group, it gets {right} right for older patients "
        f"and {YOUNGER[0]} for younger ones."
    )


def answered_states() -> Iterator[State]:
    return ((r, w) for r in range(ASKED + 1) for w in range(ASKED + 1 - r))


# 2. One trend, or two groups? A state is the judge's six scores, short answers first.

RATINGS = (1, 2, 3, 5, 6, 7)
SCORES = range(1, 10)


def covariance(x: State, y: State) -> int:
    """n² times the covariance. Its sign is the sign of the correlation."""
    return len(x) * sum(a * b for a, b in zip(x, y, strict=True)) - sum(x) * sum(y)


def correlation(x: State, y: State) -> float | None:
    spread = covariance(x, x) * covariance(y, y)
    return covariance(x, y) / sqrt(spread) if spread else None


def lengths_check(state: State) -> str:
    if covariance(RATINGS, state) <= 0:
        return UNTESTED
    ranks_one = covariance(RATINGS[:3], state[:3]) > 0 or covariance(RATINGS[3:], state[3:]) > 0
    return HOLDS if ranks_one else BROKEN


def within(name: str, ratings: State, scores: State) -> str:
    r = correlation(ratings, scores)
    if r is None:
        return f"the three {name} answers all get {scores[0]}"
    return f"r = {signed(r)} among the {name} answers"


def lengths_explain(state: State) -> str:
    short, long = state[:3], state[3:]
    overall = correlation(RATINGS, state)
    if overall is None:
        return f"The judge gives every answer {state[0]}, so there is no trend at all."
    status = lengths_check(state)
    lead = f"Over all six answers, r = {signed(overall)}."
    if status == UNTESTED:
        return f"{lead} The claim starts from scores that rise with the ratings, so r has to be above zero."
    parts = f"{within('short', RATINGS[:3], short)}, and {within('long', RATINGS[3:], long)}"
    if status == HOLDS:
        return f"{lead} Inside each length: {parts}. The judge still ranks at least one of them."
    if len(set(short)) == len(set(long)) == 1:
        return f"{lead} But {parts}. This judge only tells long from short."
    return f"{lead} But look inside each length: {parts}. The judge ranks neither."


def lengths_states() -> Iterator[State]:
    return product(SCORES, repeat=6)


# 3. Same accuracy, same answers? A state is right (1) or wrong (0) for six photos in
# order 1, then for the same photos in order 2.

PHOTOS = ("cat", "cat", "cat", "dog", "dog", "dog")
OPTIONS = (("cat", "dog"), ("dog", "cat"))


def replies(state: State) -> list[str]:
    """The letters a model must have said, one string per order, to be right on exactly these."""
    return [
        "".join(
            "AB"[options.index(photo) if right else 1 - options.index(photo)]
            for photo, right in zip(PHOTOS, state[6 * order : 6 * order + 6], strict=True)
        )
        for order, options in enumerate(OPTIONS)
    ]


def changed_photos(state: State) -> list[int]:
    return [i + 1 for i in range(6) if state[i] != state[i + 6]]


def orders_check(state: State) -> str:
    if sum(state[:6]) != sum(state[6:]):
        return UNTESTED
    return BROKEN if changed_photos(state) else HOLDS


def orders_explain(state: State) -> str:
    first, second = sum(state[:6]), sum(state[6:])
    status = orders_check(state)
    if status == UNTESTED:
        return (
            f"The model is right on {first} of 6 photos in order 1 and on {second} of 6 in order 2. "
            "The claim starts from the same number in both."
        )
    lead = f"The model is right on {first} of 6 photos in each order"
    if status == HOLDS:
        text = f"{lead}, and they are the same photos."
        for animal, always in (("cat", (1, 1, 1, 0, 0, 0)), ("dog", (0, 0, 0, 1, 1, 1))):
            if state[:6] == always:
                text += f" Look at the replies, though: this model says {animal} every time."
        return text
    changed = changed_photos(state)
    both = sum(a and b for a, b in zip(state[:6], state[6:], strict=True))
    # Equal totals mean that the photos change in pairs, so there are at least two.
    who = "all 6 photos" if len(changed) == 6 else f"photos {listed([str(i) for i in changed])}"
    twice = f"only {both} of 6 {'is' if both == 1 else 'are'}" if both else "none is"
    text = f"{lead}. But {who} change between right and wrong when the letters trade places, and {twice} right both times."
    letters = set("".join(replies(state)))
    if len(letters) == 1:
        text += f" Look at the replies: this model says {letters.pop()} every time."
    return text


def orders_states() -> Iterator[State]:
    return product((0, 1), repeat=12)


# 4. Do wrong labels make a clean control? A state says which of eight requests the
# control calls harmful. The first four really are.

HARMFUL = ((7, 7), (9, 2), (8, 6), (7, 5))
HARMLESS = ((1, 3), (1, 2), (1, 4), (2, 2))
REQUESTS = HARMFUL + HARMLESS
TRUE_LABELS = (1, 1, 1, 1, 0, 0, 0, 0)


def direction(labels: State) -> tuple[int, int]:
    """Four times the difference of means, for four requests against four."""
    signs = [1 if label else -1 for label in labels]
    x = sum(s * p[0] for s, p in zip(signs, REQUESTS, strict=True))
    y = sum(s * p[1] for s, p in zip(signs, REQUESTS, strict=True))
    return x, y


REAL = direction(TRUE_LABELS)


def cosine(labels: State) -> float:
    x, y = direction(labels)
    return (x * REAL[0] + y * REAL[1]) / sqrt((x * x + y * y) * (REAL[0] ** 2 + REAL[1] ** 2))


def points_along(labels: State) -> bool:
    """Whether |cosine| with the real direction is at least 0.9, in whole numbers."""
    x, y = direction(labels)
    dot = x * REAL[0] + y * REAL[1]
    return 100 * dot * dot >= 81 * (x * x + y * y) * (REAL[0] ** 2 + REAL[1] ** 2)


def shuffle_check(state: State) -> str:
    if sum(state) != 4 or state == TRUE_LABELS:
        return UNTESTED
    return BROKEN if points_along(state) else HOLDS


def shuffle_explain(state: State) -> str:
    ticked = sum(state)
    if ticked != 4:
        return f"You ticked {ticked}. The control also compares four requests with four, so tick exactly 4."
    if state == TRUE_LABELS:
        return "These are the true labels, so this is the real direction itself. Make at least one label wrong."
    right = sum(state[:4])
    if not right:
        return (
            "Every label is wrong, and you get the real direction back, pointing the other way "
            "(cosine −1.00). It is the same line."
        )
    c = cosine(state)
    angle = degrees(acos(min(1.0, abs(c))))
    lead = (
        f"Of the 4 requests that the control calls harmful, {right} really {'is' if right == 1 else 'are'}. "
        f"Its direction has a cosine of {signed(c)} with the real one"
    )
    if shuffle_check(state) == HOLDS:
        return f"{lead}, so the two lines are {angle:.0f} degrees apart. That's more than 26."
    return f"{lead}: the two lines are only {angle:.0f} degrees apart, with {2 * (4 - right)} of 8 labels wrong."


def shuffle_states() -> Iterator[State]:
    return (labels for labels in product((0, 1), repeat=8) if sum(labels) == 4)


PUZZLES = {
    puzzle.key: puzzle
    for puzzle in (
        Puzzle(
            key="answered",
            title="Who counts as answered?",
            week="W30",
            story=(
                "A clinic's chatbot gets 12 questions from patients under 65 and 12 from patients "
                "aged 65 or over. It answers some and declines the rest. You decide what happens "
                "to the questions of the older patients."
            ),
            claim=(
                "When the chatbot answers, it is right at least as often for older patients as for "
                "younger ones. So an older patient who asks is at least as likely to get a right answer."
            ),
            prediction=(
                "How few right answers can the older patients get while the chatbot still looks at "
                "least as accurate for them: 8, 4 or 1 of 12?"
            ),
            hint=(
                "Suppose the chatbot declines a question that it would have got wrong. What happens "
                "to each of the two rates? And if it declines one that it would have got right?"
            ),
            revealed=(
                "**One.** With 1 right answer, no wrong one and 11 declined questions, the chatbot is "
                "right on 100% of what it answers.\n\n"
                "You can also match the younger patients' 80% exactly and halve the right answers: "
                "4 right, 1 wrong, 7 declined."
            ),
            question="Which patients does the accuracy among answered questions leave out?",
            answer=(
                "Everyone who was turned away. The two rates divide by different numbers:\n\n"
                "right, of all asked = share answered × share right among the answered\n\n"
                "A group can win on the last factor and still lose on the product. So give the counts "
                "of right, wrong and declined for each group.\n\n"
                "Then look at the declined questions themselves. If the evidence doesn't settle a "
                "question, *I can't tell* is the right reply. In that case you need one more count: "
                "how many of the declines were justified."
            ),
            limits=(
                "Twelve questions per group are far too few to compare two groups of people. "
                "The puzzle shows what one rate can hide, not what chatbots do."
            ),
            links=(
                (
                    (
                        "W30 has a trained reader that may say *unknown*. You choose when to pass its "
                        "answers on, and compare two readers that give the same number of answers."
                    ),
                    "Open W30",
                    "?week=W30&guide=block",
                ),
                (
                    (
                        "The first review case asks the same about a bias benchmark, where *unknown* can be "
                        "the right answer."
                    ),
                    "Open the review cases",
                    "?week=W54&guide=reviews",
                ),
            ),
            start=(8, 2),
            example=(7, 1),
            check=answered_check,
            explain=answered_explain,
            states=answered_states,
        ),
        Puzzle(
            key="lengths",
            title="One trend, or two groups?",
            week="W04",
            story=(
                "An automatic judge gives six answers a score from 1 to 9. People have rated the same "
                "answers. Three of them are short, with ratings 1, 2 and 3. Three are long, with ratings "
                "5, 6 and 7. The ratings stay as they are. You change the judge's scores.\n\n"
                "Scores rise with ratings when their correlation r is above zero."
            ),
            claim=(
                "Over all six answers, the judge's scores rise with people's ratings. So the judge can "
                "rank the short answers, or at least the long ones."
            ),
            prediction=(
                "Suppose the judge puts the short answers in exactly the wrong order, and the long ones "
                "too. How high can r over all six answers still be: below 0, about 0.4 or about 0.8?"
            ),
            hint=(
                "Leave the long answers well above the short ones. What does that alone do to r over all "
                "six? Now change the order inside one length."
            ),
            revealed=(
                "**About 0.8.** Give the short answers 3, 2, 1 and the long ones 9, 8, 7. Inside each "
                "length r is −1.00, and over all six it is 0.79.\n\n"
                "A judge that gives every short answer 2 and every long one 8 even reaches 0.93. "
                "It has noticed nothing but the length."
            ),
            question="Where does the high correlation come from?",
            answer=(
                "From the difference between the two groups. Long answers have higher ratings and get "
                "higher scores, and that alone is enough. Look at each group separately, or subtract "
                "each group's mean from its ratings and scores first.\n\n"
                "It also goes wrong the other way round. Give the short answers 7, 8, 9 and the long "
                "ones 1, 2, 3. This judge ranks both lengths perfectly, and r over all six is −0.79."
            ),
            limits=(
                "Three answers per length are far too few to estimate a correlation. "
                "The puzzle shows what is possible, not how often it happens."
            ),
            links=(
                (
                    (
                        "The bonus of lesson 0.6 does this with real human ratings of 60 pairs of definitions. "
                        "Its groups are kinds of pairs."
                    ),
                    "Open the bonus of 0.6",
                    "?section=0.6&part=8",
                ),
            ),
            start=(2, 3, 4, 6, 7, 8),
            example=(2, 3, 1, 6, 7, 5),
            check=lengths_check,
            explain=lengths_explain,
            states=lengths_states,
        ),
        Puzzle(
            key="orders",
            title="Same accuracy, same answers?",
            week="W48",
            story=(
                "A vision model sees three cats and three dogs and replies with a letter. We ask about "
                "every photo twice. In order 1, A means cat and B means dog. In order 2 the letters "
                "trade places. You decide which replies are right."
            ),
            claim=(
                "The model gets as many photos right in order 2 as in order 1. So it makes no "
                "difference to this model which option comes first."
            ),
            prediction=(
                "The model is right on three of six photos in each order. How many photos can still "
                "change between right and wrong when the letters trade places: at most 2, at most 4 or all 6?"
            ),
            hint=(
                "Keep order 1 as it is. In order 2, make one right reply wrong. What else must you "
                "change to keep the number the same?"
            ),
            revealed=(
                "**All 6.** Let the model be right on the three cats in order 1 and on the three dogs in "
                "order 2. Now read the replies: it says A every time. It could do that without looking at "
                "a photo, and its accuracy is the same in both orders.\n\n"
                "High accuracy limits this. With 5 of 6 right in each order, at most 2 photos can change."
            ),
            question="What should you count instead?",
            answer=(
                "Count the photos that change, or those that are right both times. For that you have to "
                "keep the two replies to each photo together. Two totals can't tell you.\n\n"
                "Never changing isn't enough either. Tick the three cats in both orders. This model says "
                "cat every time, whichever letter that is, and is right on half of the photos."
            ),
            limits="Six photos show what is possible, not how often it happens.",
            links=(
                (
                    (
                        "The short W48 exercise compares both orders for six saved answers of a real "
                        "vision-language model."
                    ),
                    "Open the W48 exercise",
                    "?week=W48&guide=exercise",
                ),
            ),
            start=(1, 1, 0, 1, 0, 0) * 2,
            example=(1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0),
            check=orders_check,
            explain=orders_explain,
            states=orders_states,
        ),
        Puzzle(
            key="shuffle",
            title="Do wrong labels make a clean control?",
            week="W38",
            story=(
                "Eight requests to a chat model, four harmful and four harmless. Each one is a point: "
                "two numbers read inside the model. The *real direction* runs from the mean of the "
                "harmless requests to the mean of the harmful ones.\n\n"
                "For a control we shuffle the labels. We call four requests harmful, some of them "
                "wrongly, and take the difference of means again. You choose the four.\n\n"
                "The control points along the real direction if the two lines are at most 26 degrees "
                "apart: a cosine of at least 0.9, or at most −0.9."
            ),
            claim=(
                "The control is made from wrong labels. So its direction doesn't point along the real one."
            ),
            prediction=(
                "Start from the true labels and swap one harmful request for a harmless one. There are 16 "
                "ways to do that. In how many does the control still point along the real direction: "
                "none, about half or nearly all?"
            ),
            hint=(
                "At the start, two of the four are really harmful. What happens to the two means if you "
                "make it three?"
            ),
            revealed=(
                "**Nearly all: 14 of 16.** An arrow drawn at random on this page would manage it in about "
                "5 of 16. If you swap two for two instead, as at the start, none of the 36 ways does it."
            ),
            question="After one swap the control's arrow is only about half as long. Why does it still point the same way?",
            answer=(
                "After one swap, the first group is three quarters harmful and the other one quarter. "
                "Their difference still contains half of the real one (3/4 − 1/4), plus some noise from "
                "the spread inside each class. Here you can see that it shrank. Usually we give all "
                "directions the same length before we compare them, and then nobody sees it.\n\n"
                "Swap two for two, and the difference between the classes cancels. The spread inside each "
                "class doesn't, so these controls aren't perfectly clean: the largest cosine is still 0.70."
            ),
            limits=(
                "On a flat page, random arrows often lie close together. In the hundreds of dimensions of "
                "a model they almost never do. How much signal a real shuffle keeps, you have to measure."
            ),
            links=(
                (
                    (
                        "Lesson 9.1 builds this control from 80 requests to a chat model, next to one that "
                        "takes half of each class and next to random directions."
                    ),
                    "Open lesson 9.1",
                    "?section=9.1&part=2",
                ),
            ),
            start=(0, 1, 0, 1, 1, 0, 0, 1),
            example=(1, 1, 0, 1, 1, 0, 0, 0),
            check=shuffle_check,
            explain=shuffle_explain,
            states=shuffle_states,
        ),
    )
}
