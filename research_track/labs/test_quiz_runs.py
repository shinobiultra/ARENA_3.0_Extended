"""Check the mechanism forecast key on its original validation examples."""

import re
from bisect import bisect_right
from collections import Counter

from research_track.course import ROOT

from . import badge, mid_lens, quiz_runs


def test_six_measured_intervals_and_input_control_are_behind_the_reveals():
    text = (ROOT / "guides" / "quiz.md").read_text(encoding="utf-8")
    questions, answers, bonus = text.split("<details>")
    score, extra = answers.split("</details>")
    matches = re.findall(r"^\| (\d) \| ([A-E]) \| (\.\d{4}) \|", score, flags=re.MULTILINE)
    assert len(matches) == 6
    letters = Counter()
    for item, value in enumerate(quiz_runs.measurements(), 1):
        assert 0 <= value <= 1
        key = "ABCDE"[bisect_right([0.2, 0.4, 0.6, 0.8], value)]
        letters[key] += 1
        measured = f"{value:.4f}".removeprefix("0")
        assert matches[item - 1] == (str(item), key, measured)
        if item == 2:
            assert measured not in questions
    assert sum(letters.values()) == 6 and max(letters.values()) == 2

    train, validation, _ = badge.splits()
    _, truth, conflict = mid_lens.hidden(badge.initialize(quiz_runs.SEED), validation)
    scores = mid_lens.raw_number_scores(train, validation)
    hits = ((scores[conflict] >= 0) == (truth[conflict] > 0)).sum()
    ratio = f"{hits}/{conflict.sum()}"
    assert ratio in bonus and ratio not in questions + extra
