"""Tempting claims about small tables, and the exact test that breaks each one.

Nothing here needs Streamlit. A state is a tuple of the numbers a learner can change.
`check` compares integers, so a tie never depends on rounding. `states` yields everything
the page allows, including settings that aren't valid data.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import product
from math import acos, degrees, sqrt

State = tuple[int, ...]

# A claim has two sentences, "P. So Q." If P is false, the numbers don't test it.
UNTESTED, HOLDS, BROKEN = "untested", "holds", "broken"


@dataclass(frozen=True)
class Puzzle:
    key: str
    title: str
    weeks: tuple[str, ...]  # the week pages that offer it
    kind: str  # "tick" for boxes, "number" for fields
    slots: tuple[str, ...]  # what each part of a state is, for the worked counterexample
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
    goal: Callable[[State], str]  # one more challenge after a win, or ""
    states: Callable[[], Iterator[State]]


def changes(puzzle: Puzzle) -> str:
    """How to get from the start to the worked counterexample."""
    steps = []
    for slot, old, new in zip(puzzle.slots, puzzle.start, puzzle.example, strict=True):
        if old != new and puzzle.kind == "tick":
            steps.append(f"{'tick' if new else 'untick'} {slot}")
        elif old != new:
            steps.append(slot.format(new))
    return f"From the start, {listed(steps)}."


def percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%"


def signed(value: float) -> str:
    """Two decimals with a real minus sign, and no minus zero."""
    text = f"{value:.2f}"
    return "0.00" if text == "-0.00" else text.replace("-", "−")


def listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# 1. What is missing from the count? Each group asks 12 questions. The chatbot would get 1 to 8
# right and 9 to 12 wrong. A state says which of the older group's questions it answers.

ASKED = 12
WOULD_BE_RIGHT = 8
YOUNGER = (8, 2)


def tally(state: State) -> tuple[int, int]:
    """Right and wrong answers in the older group."""
    return sum(state[:WOULD_BE_RIGHT]), sum(state[WOULD_BE_RIGHT:])


def answered_check(state: State) -> str:
    right, wrong = tally(state)
    answered = right + wrong
    if not answered or right * sum(YOUNGER) < YOUNGER[0] * answered:
        return UNTESTED
    return HOLDS if right >= YOUNGER[0] else BROKEN


def answered_explain(state: State) -> str:
    right, wrong = tally(state)
    answered = right + wrong
    if not answered:
        return "The chatbot declines every question of the older group, so there is no share to compare."
    among_answered = (
        f"Right among the answered: {right} of {answered} in the older group "
        f"({percent(right, answered)}), {YOUNGER[0]} of {sum(YOUNGER)} in the younger one "
        f"({percent(YOUNGER[0], sum(YOUNGER))})."
    )
    status = answered_check(state)
    if status == UNTESTED:
        return (
            f"{among_answered} The claim is only about a chatbot that does at least as well in the older "
            "group. Bring its share back to 80% first."
        )
    if status == HOLDS:
        return f"{among_answered} In both groups, {right} questions get a right answer."
    lost = WOULD_BE_RIGHT - right
    text = (
        f"{among_answered} But in the older group the chatbot declines {ASKED - answered} questions, and it "
        f"would have got {lost} of them right. Right among all {ASKED} asked: {right} in the older group "
        f"({percent(right, ASKED)}), {YOUNGER[0]} in the younger one ({percent(YOUNGER[0], ASKED)})."
    )
    if half_right(state):
        text += " The share is the same, with half the right answers."
    return text


def half_right(state: State) -> bool:
    """The younger group's share exactly, from half as many right answers."""
    return tally(state) == (YOUNGER[0] // 2, YOUNGER[1] // 2)


def answered_goal(state: State) -> str:
    if half_right(state):
        return ""
    return "Can you keep the older group's share at exactly 80% and halve its right answers?"


def answered_states() -> Iterator[State]:
    return product((0, 1), repeat=ASKED)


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
        return f"r is undefined among the {name} answers, because all three get {scores[0]}"
    return f"r = {signed(r)} among the {name} answers"


def lengths_explain(state: State) -> str:
    short, long = state[:3], state[3:]
    overall = correlation(RATINGS, state)
    needs = "The claim is only about a judge whose r over all six is positive. Raise it above zero first."
    if overall is None:
        return f"The judge gives every answer {state[0]}, so r is undefined. {needs}"
    status = lengths_check(state)
    lead = f"Over all six answers, r = {signed(overall)}."
    if status == UNTESTED:
        return f"{lead} {needs}"
    parts = f"{within('short', RATINGS[:3], short)}, and {within('long', RATINGS[3:], long)}"
    if status == HOLDS:
        return (
            f"{lead} In each group: {parts}. At least one group still has a positive correlation."
        )
    text = f"{lead} But look at each group: {parts}. Neither group has a positive correlation."
    if len(set(short)) == len(set(long)) == 1:
        text += " This judge only tells long from short."
    return text


def lengths_goal(state: State) -> str:
    r = correlation(RATINGS, state)
    return "" if r is not None and r > 0.9 else "Can you still break it with r above 0.9?"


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


def animals(state: State) -> list[list[str]]:
    """What those letters mean: the animal the model names for each photo, one list per order."""
    return [
        [options["AB".index(letter)] for letter in letters]
        for options, letters in zip(OPTIONS, replies(state), strict=True)
    ]


def changed_photos(state: State) -> list[int]:
    """Photos with a different animal in the two orders. There are two animals, so one is right."""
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
            "The claim is only about a model that gets the same number right in both. "
            "Make the two numbers equal first."
        )
    if status == HOLDS:
        if not first:
            return "The model is wrong on every photo in both orders. So it names the same wrong animal both times."
        which = "all 6 photos" if first == 6 else f"the same {first} of 6 photos"
        text = f"The model is right on {which} in both orders. So it names the same animal for each photo both times."
        for animal in ("cat", "dog"):
            if {name for order in animals(state) for name in order} == {animal}:
                text += f" Look at the animals, though: this model says {animal} every time."
        return text
    changed = changed_photos(state)
    both = sum(a and b for a, b in zip(state[:6], state[6:], strict=True))
    # Equal totals mean that the photos change in pairs, so there are at least two.
    who = "all 6 photos" if len(changed) == 6 else f"photos {listed([str(i) for i in changed])}"
    twice = f"only {both} of 6 {'is' if both == 1 else 'are'}" if both else "none is"
    text = (
        f"The model is right on {first} of 6 photos in each order. "
        f"But it changes its animal for {who}, and {twice} right both times."
    )
    if letter := constant_letter(state):
        text += (
            f" Look at the letters: this model says {letter} every time. "
            "It could do that without looking at a photo."
        )
    return text


def constant_letter(state: State) -> str:
    letters = set("".join(replies(state)))
    return letters.pop() if len(letters) == 1 else ""


def orders_goal(state: State) -> str:
    return "" if constant_letter(state) else "Can you break it with a model that says A every time?"


def orders_states() -> Iterator[State]:
    return product((0, 1), repeat=12)


# 4. Do wrong labels make a clean control? A state says which of eight requests are in the
# first group, the one that the control calls harmful. Requests 1 to 4 really are. The points
# were searched for: no control with two of each class points along the real direction. For
# points from round clouds about 10 of the 36 would, and the page says so.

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
        return (
            f"You ticked {ticked}. The control compares four requests with four, so tick exactly 4."
        )
    if state == TRUE_LABELS:
        return (
            "These are the true labels, so this is the real direction itself. "
            "The claim is only about shuffled labels. Make at least one of them wrong first."
        )
    right = sum(state[:4])
    if not right:
        return (
            "Every label is wrong, so you only swapped the names of the two groups. You get the real "
            "direction back, pointing the other way (cosine −1.00). It is the same line."
        )
    c = cosine(state)
    angle = degrees(acos(min(1.0, abs(c))))
    lead = (
        f"In the first group, {right} of 4 requests {'is' if right == 1 else 'are'} really harmful. "
        f"The control's direction has a cosine of {signed(c)} with the real one"
    )
    if shuffle_check(state) == HOLDS:
        return f"{lead}, so the two lines are {angle:.0f} degrees apart. That's more than 26."
    text = f"{lead}: the two lines are only {angle:.0f} degrees apart, with {2 * (4 - right)} of 8 labels wrong."
    if c < 0:
        text += (
            " The arrow points backwards, because you mostly swapped the names of the two groups."
        )
    return text


def shuffle_goal(state: State) -> str:
    if sum(state[:4]) == 3:
        return "Where does the control's arrow point if you make every label wrong?"
    return "Can you still break it with three harmful requests in the first group?"


def shuffle_states() -> Iterator[State]:
    return product((0, 1), repeat=8)


# 5. Is 19 of 20 a good score? A state is (scenes with a badge, how many of the others the
# probe gets right). It is right on every scene with a badge.

SCENES = 20
GOOD = 18


def common_check(state: State) -> str:
    badges, right = state
    others = SCENES - badges
    if right > others or badges + right < GOOD:
        return UNTESTED
    return HOLDS if 2 * right > others else BROKEN


def common_explain(state: State) -> str:
    badges, right = state
    others = SCENES - badges
    if right > others:
        only = "1 scene has" if others == 1 else f"{others} scenes have"
        return f"Only {only} no badge, so the probe can't get {right} of those right. Lower that number."
    lead = (
        f"The probe is right on all {badges} scenes with a badge and on {right} of {others} without one. "
        f"In all, that's {badges + right} of {SCENES} ({percent(badges + right, SCENES)})."
    )
    status = common_check(state)
    if status == UNTESTED:
        return f"{lead} The claim is only about a probe that gets at least {GOOD} right. Raise the total first."
    if status == HOLDS:
        return f"{lead} {right} of {others} is more than half."
    text = f"{lead} But {right} of {others} isn't more than half."
    if not right:
        text += (
            " This probe says *badge* on every scene. It could do that without reading anything."
        )
    return text


def common_goal(state: State) -> str:
    if not state[1]:
        return "What is the smallest number of badges that still breaks it?"
    return "Can you break it with a probe that says *badge* on every scene?"


def common_states() -> Iterator[State]:
    return product(range(1, SCENES), range(SCENES))


PUZZLES = {
    puzzle.key: puzzle
    for puzzle in (
        Puzzle(
            key="answered",
            title="What is missing from the count?",
            weeks=("W30",),
            kind="tick",
            slots=tuple(f"question {i + 1}" for i in range(ASKED)),
            story=(
                "A clinic's chatbot gets 12 questions from patients under 65, the younger group, and 12 "
                "from patients aged 65 or over, the older group. If it answered everything, it would get "
                "8 right and 4 wrong in each group. But it may also decline. We count a decline "
                "separately, even when declining was right. You decide which of the older group's "
                "questions it answers."
            ),
            claim=(
                "Among the answered questions, at least as large a share is right in the older group as in "
                "the younger one. So among all the questions asked, at least as many are right in the "
                "older group."
            ),
            prediction=(
                "You keep the first sentence true. How few of the older group's 12 questions can still get "
                "a right answer: 8, 4 or 1?"
            ),
            hint=(
                "Suppose the chatbot declines a question that it would have got wrong. What happens to the "
                "share right among the answered? And to the number of right answers? Now let it decline "
                "one that it would have got right."
            ),
            revealed=(
                "**One.** With 1 right answer, no wrong one and 11 declined questions, 100% of the answered "
                "questions are right."
            ),
            question="Which questions are missing from the first sentence of the claim?",
            answer=(
                "Every question that was declined. The two sentences divide by different numbers:\n\n"
                "right among all asked = share answered × right among the answered\n\n"
                "The share answered is called *coverage*, and the share right among the answered "
                "*selective accuracy*. A group can win on the second and still lose on the product. When a "
                "paper reports accuracy “on answered questions” or “on outputs we could parse”, ask how "
                "many questions got an answer in each group.\n\n"
                "Then look at the declined questions themselves. If the evidence doesn't settle a question, "
                "*I can't tell* is the right reply. So also count how many of the declines were justified."
            ),
            limits=(
                "Twelve questions per group are far too few to compare two groups. "
                "The puzzle shows what one rate can hide, not what chatbots do."
            ),
            links=(
                (
                    (
                        "In *Would you trust a bias score of zero?* you score the answers of four models to "
                        "questions about people, and divide the same points in two ways."
                    ),
                    "Open the bias score practical",
                    "?week=W54&guide=bias-score#exercise-2-count-everyone-who-gets-picked",
                ),
                (
                    (
                        "In W30, one trained reader of GPT-2's hidden states gives 16 answers and another gives "
                        "144. You find out whether the second one is better or only bolder."
                    ),
                    "Open the W30 exercise",
                    "?week=W30&guide=block#second-exercise-a-better-reader-or-only-a-bolder-one",
                ),
            ),
            start=(1,) * 10 + (0, 0),
            example=(1,) * 7 + (0, 1, 0, 0, 0),
            check=answered_check,
            explain=answered_explain,
            goal=answered_goal,
            states=answered_states,
        ),
        Puzzle(
            key="lengths",
            title="One trend, or two groups?",
            weeks=("W04",),
            kind="number",
            slots=tuple(
                f"give the {name} answer rated {rating} a score of {{}}"
                for name, rating in zip(("short",) * 3 + ("long",) * 3, RATINGS, strict=True)
            ),
            story=(
                "An automatic judge gives six answers a score from 1 to 9. People have rated the same "
                "answers. Three of the answers are short and have ratings 1, 2 and 3. The other three are "
                "long and have ratings 5, 6 and 7. The ratings stay as they are. You change the judge's "
                "scores.\n\n"
                "The correlation r is positive when higher ratings tend to come with higher scores."
            ),
            claim=(
                "Over all six answers, the judge's scores have a positive correlation with people's "
                "ratings. So they also have one among the short answers, among the long ones, or both."
            ),
            prediction=(
                "Suppose the judge puts the short answers in reverse order, and the long ones too. How high "
                "can r over all six answers still be: about 0.4, about 0.8 or above 0.95?"
            ),
            hint=(
                "Leave the long answers well above the short ones. What does that alone do to r over all "
                "six? Now change the order in one group."
            ),
            revealed=(
                "**About 0.8.** Give the short answers 3, 2, 1 and the long ones 9, 8, 7. In each group r is "
                "−1.00, and over all six it is 0.79.\n\n"
                "A judge that gives every short answer 2 and every long one 8 even reaches 0.93. "
                "It has noticed nothing but the length."
            ),
            question="Where does the positive correlation over all six answers come from?",
            answer=(
                "From the difference between the two groups. Long answers have higher ratings and get "
                "higher scores on average, and that alone is enough. So look at each group separately, or "
                "subtract each group's mean from its ratings and scores first.\n\n"
                "The opposite mistake is possible too. Give the short answers 7, 8, 9 and the long ones "
                "1, 2, 3. In both groups r is 1.00, and over all six it is −0.79.\n\n"
                "r over everything is the *pooled* correlation, and r inside a group the *within-group* "
                "correlation. When they point in opposite directions, that's *Simpson's paradox*. When a "
                "paper says “our metric correlates with human ratings”, ask for r inside each dataset, "
                "system or length."
            ),
            limits=(
                "Three answers per group are far too few to estimate a correlation. And a positive r "
                "doesn't mean that the judge gets the order right. With the scores 2, 5, 4 and 6, 9, 8, "
                "r is 0.65 in both groups, but the best answer of each group comes second."
            ),
            links=(
                (
                    (
                        "The bonus of lesson 0.6 does this with real human ratings of 60 pairs of definitions. "
                        "There, the groups are three kinds of pairs, such as a gold definition with a model's "
                        "prediction."
                    ),
                    "Open the bonus of 0.6",
                    "?section=0.6&part=8#can-you-rate-two-definitions-without-reading-them",
                ),
            ),
            start=(2, 3, 4, 6, 7, 8),
            example=(2, 3, 1, 6, 7, 5),
            check=lengths_check,
            explain=lengths_explain,
            goal=lengths_goal,
            states=lengths_states,
        ),
        Puzzle(
            key="orders",
            title="Same accuracy, same answers?",
            weeks=("W48",),
            kind="tick",
            slots=tuple(f"photo {i % 6 + 1} in order {i // 6 + 1}" for i in range(12)),
            story=(
                "A vision model sees three cats and three dogs and replies with a letter. We ask about "
                "every photo twice. In order 1, A means cat and B means dog. In order 2 the letters are "
                "swapped: A means dog and B means cat. You decide which replies are right."
            ),
            claim=(
                "The model gets the same number of photos right in both orders. So it names the same "
                "animal for each photo in both orders."
            ),
            prediction=(
                "Suppose the model is right on five of six photos in each order. On how many photos can it "
                "be right in one order and wrong in the other: none, at most 2 or at most 4?"
            ),
            hint=(
                "Keep order 1 as it is. In order 2, make one right reply wrong. What else must you "
                "change to keep the number the same?"
            ),
            revealed=(
                "**At most 2:** one that is right only in order 1, and one that is right only in order 2.\n\n"
                "Lower accuracy leaves more room. With three of six right in each order, it can be all 6. "
                "Let the model be right on the three cats in order 1 and on the three dogs in order 2. Now "
                "read the letters: it says A every time. It could do that without looking at a photo."
            ),
            question="What should you count instead?",
            answer=(
                "Decode each letter to its animal. Count how often the animal changes, and how often the "
                "model is right both times. For that you have to keep the two replies to each photo "
                "together. Two totals can't tell you.\n\n"
                "Never changing isn't enough either. Tick the three cats in both orders. This model says "
                "cat every time, whichever letter that is, and is right on half of the photos.\n\n"
                "The share of items whose answer changes is often called the *flip rate*. When a paper says "
                "“accuracy is unchanged” after a new prompt or an edit to the model, ask on how many items "
                "the answer changed."
            ),
            limits=(
                "Six photos show what is possible, not how often it happens. And a change alone doesn't "
                "show that the model prefers a letter: one that guesses every letter breaks this claim "
                "about 1 time in 5."
            ),
            links=(
                (
                    (
                        "In W48 you decode six saved answers of a real vision-language model in both orders, "
                        "and compare it with a model that always says B."
                    ),
                    "Open the W48 exercise",
                    "?week=W48&guide=exercise#exercise-keep-the-recommendation-fixed",
                ),
            ),
            start=(1, 1, 0, 1, 0, 0) * 2,
            example=(1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0),
            check=orders_check,
            explain=orders_explain,
            goal=orders_goal,
            states=orders_states,
        ),
        Puzzle(
            key="shuffle",
            title="Do wrong labels make a clean control?",
            weeks=("W38",),
            kind="tick",
            slots=tuple(f"request {i + 1}" for i in range(8)),
            story=(
                "We send eight requests to a chat model, four harmful and four harmless. Each one is a "
                "point: two numbers that we measure inside the model. The *real direction* is the arrow "
                "from the mean of the harmless requests to the mean of the harmful ones.\n\n"
                "For a control we shuffle the labels and draw the arrow between the two means again. You "
                "choose the four requests in the first group, the one that the control calls harmful. The "
                "control points along the real direction if the two lines are at most 26 degrees apart, "
                "whichever way the arrows point."
            ),
            claim="We shuffled the labels. So the control no longer points along the real direction.",
            prediction=(
                "There are 69 ways to pick four requests with at least one wrong label. In how many does "
                "the control still point along the real direction: almost none, about 4 in 10 or nearly all?"
            ),
            hint=(
                "At the start, two of the first group are really harmful. What happens to the two means "
                "if you make it three?"
            ),
            revealed=(
                "**About 4 in 10: 29 of 69.** It depends on how many of the first group are really "
                "harmful.\n\n"
                "| Really harmful | Ways to pick | Along the real direction |\n"
                "| --- | --: | --: |\n"
                "| 3 of 4 | 16 | 14 |\n"
                "| 2 of 4 | 36 | 0 |\n"
                "| 1 of 4 | 16 | 14, backwards |\n"
                "| 0 of 4 | 1 | 1, backwards |\n\n"
                "Shuffle eight labels at random, and only 36 of the 70 results have two of each class."
            ),
            question="How can wrong labels still give the real direction?",
            answer=(
                "Put requests 1, 2, 4 and 5 in the first group. These are the true labels, except that 5 "
                "has taken the place of 3. The first group is now three quarters harmful and the other one "
                "quarter. Their difference still contains half of the real one (3/4 − 1/4), plus some noise "
                "from the spread inside each class. So the control's arrow is about half as long as the "
                "real one, but only 5 degrees away from it.\n\n"
                "Take two of each class instead, and the difference between the classes cancels. That's a "
                "*stratified* shuffle. The spread inside each class doesn't cancel, so some of these "
                "controls still have a cosine of up to 0.70 with the real direction.\n\n"
                "When a paper takes a direction “from shuffled labels” as its control, ask how many labels "
                "changed, and whether all directions were scaled to one length. If they were, nobody sees "
                "that the arrow shrank. One swap among eight requests is a large mistake. A random shuffle of "
                "80 requests leaves about a tenth of the real difference on average. So measure how much "
                "signal your shuffle keeps."
            ),
            limits=(
                "We chose these eight points. Their spread inside each class runs across the real direction, "
                "so no control with two of each class comes within 26 degrees of it. For eight points from "
                "round clouds, about 10 of the 36 would, the same share as for arrows drawn at random on a "
                "flat page. In the hundreds of dimensions of a model, random arrows almost never lie close "
                "together."
            ),
            links=(
                (
                    (
                        "In 9.1 you build this control from 80 requests to a chat model, once with an ordinary "
                        "shuffle and once stratified. Here you measured the angle. There you measure how well "
                        "each direction separates requests that it hasn't seen."
                    ),
                    "Open the exercise in 9.1",
                    "?section=9.1&part=2#exercise-label-shuffled-directions",
                ),
                (
                    (
                        "W38 mixes up the labels of exactly half of its reply pairs for each of 24 control "
                        "directions. Now you know why half."
                    ),
                    "Open the W38 experiment",
                    "?week=W38&guide=block#w38-where-does-the-behaviour-live",
                ),
            ),
            start=(0, 1, 0, 1, 1, 0, 0, 1),
            example=(1, 1, 0, 1, 1, 0, 0, 0),
            check=shuffle_check,
            explain=shuffle_explain,
            goal=shuffle_goal,
            states=shuffle_states,
        ),
        Puzzle(
            key="common",
            title="Is 19 of 20 a good score?",
            weeks=("W04",),
            kind="number",
            slots=(
                "set the scenes with a badge to {}",
                "set the others that the probe gets right to {}",
            ),
            story=(
                "A *probe* is a small classifier. Ours reads a model's states and says whether the scene "
                "has a badge. We test it on 20 scenes, and it is right on every scene with a badge. You "
                "choose how many scenes have one, and how many of the others the probe gets right."
            ),
            claim=(
                "The probe is right on at least 18 of 20 scenes. So it is right on more than half of the "
                "scenes without a badge."
            ),
            prediction=(
                "How many of the 20 scenes must have a badge before the claim can fail: at least 16, at "
                "least 18 or at least 19?"
            ),
            hint=(
                "Imagine a probe that says *badge* whatever it sees. On which scenes is it right? How many "
                "of those would you need?"
            ),
            revealed=(
                "**At least 16.** Then the probe needs only 2 of the other 4 to reach 18 of 20. With 18 "
                "badges it needs none of the others: it can say *badge* every time."
            ),
            question="What should you compare the 18 of 20 with?",
            answer=(
                "With a probe that gives the most common label every time. If 18 of 20 scenes have a badge, "
                "it gets 18 right without reading anything. This is called the *majority-class baseline*.\n\n"
                "Then look at each class separately: the share right among scenes with a badge, and among "
                "those without. The average of the two is called *balanced accuracy*. For a probe that "
                "always gives the same label, it is 50%, however common that label is.\n\n"
                "When a paper reports “95% accuracy” for a probe, ask how common the most common label is."
            ),
            limits=(
                "Twenty scenes are far too few to compare two probes. And a probe that beats the most "
                "common label shows only that the badge can be read from the states, not that the model "
                "uses it."
            ),
            links=(
                (
                    (
                        "Lesson 0.6 scores its probes with *balanced accuracy*. It also gives every probe a "
                        "second task with meaningless labels, and asks how much better it does on the real one."
                    ),
                    "Open the probes in 0.6",
                    "?section=0.6&part=4#a-probe-that-reads-the-word",
                ),
            ),
            start=(10, 9),
            example=(18, 0),
            check=common_check,
            explain=common_explain,
            goal=common_goal,
            states=common_states,
        ),
    )
}
