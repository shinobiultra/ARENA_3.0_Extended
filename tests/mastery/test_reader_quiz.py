"""Reader navigation and spoiler checks, without running any lesson code."""

import re
from html import unescape
from pathlib import Path

from streamlit.testing.v1 import AppTest

from infrastructure.extension import route
from mastery_hub import read

ROOT = Path(__file__).resolve().parents[2]


def test_empty_separators_never_get_a_reader_stop(tmp_path):
    page = tmp_path / "lesson.md"
    page.write_text("Intro\n=== NEW CHAPTER ===\n \n=== NEW CHAPTER ===\n# First\n")
    assert read.parts(page) == ["Intro\n", "\n# First\n"]


def test_reader_and_study_route_count_the_same_nonempty_parts():
    study = route.load(ROOT)
    rows = read.inventory(ROOT)
    for row in rows:
        number = row["number"]
        parts = read.parts(row["page"])
        assert all(part.strip() for part in parts), number
        assert study.part_counts[number] == len(parts), number
        assert read.part_title(parts[-2], len(parts) - 2) == "🎯 Held-out Quiz", number
        assert read.part_title(parts[-1], len(parts) - 1).startswith("☆ Bonus"), number


def test_only_the_scoring_block_gets_a_closed_disclosure(tmp_path):
    page = tmp_path / "lesson.md"
    key = '```python\nquiz = Quiz({"Q1": Interval("a")})\nquiz.score(my_answers)\n```'
    intro = f"# Scoring example\n\n{key}\n"
    prompt = '# 🎯 Held-out Quiz\n\n```python\nmy_answers = {"Q1": ""}\n```\n\nThe key follows.\n\n'
    reveal = "\n\n<details><summary>Reveal</summary>Read the plot.</details>\n"
    page.write_text(intro + route.PART_BREAK + prompt + key + reveal)
    example, quiz = read.parts(page)
    assert example == intro
    quiz = read._fold_quiz_key(quiz)
    assert quiz.startswith(prompt)
    assert quiz.endswith(reveal)
    disclosure = quiz[len(prompt) : -len(reveal)]
    assert disclosure.startswith("<details>") and disclosure.endswith("</details>")
    assert "<summary>" in disclosure and key in disclosure
    assert read._fold_quiz_key(quiz) == quiz


def test_all_reader_quizzes_keep_the_answers_available_but_out_of_view():
    for row in read.inventory(ROOT):
        original = read.parts(row["page"])[-2]
        quiz = read._fold_quiz_key(original)
        visible = re.sub(r"<details>.*?</details>", "", quiz, flags=re.DOTALL)
        assert "my_answers =" in visible, row["number"]
        assert "quiz = Quiz(" not in visible, row["number"]
        # Some assertions contain the answer directly, e.g. Q3 in 17.2.
        assert "quiz.questions" not in visible, row["number"]
        assert quiz.count("quiz.questions") == original.count("quiz.questions"), row["number"]
        assert quiz.count("quiz = Quiz(") == original.count("quiz = Quiz("), row["number"]
        assert quiz.count("<summary>Reveal") == original.count("<summary>Reveal"), row["number"]


def test_recurrent_world_models_quiz_bookmark_in_streamlit():
    app = AppTest.from_file(str(ROOT / "mastery_hub/read.py"), default_timeout=30)
    app.query_params.update({"section": "14.7", "part": "6"})
    app.run()
    assert not app.exception
    text = "\n".join(item.value for item in app.markdown)
    assert "Part **6 of 7**" in text
    assert "my_answers =" in text and "quiz = Quiz(" in text
    assert "quiz = Quiz(" not in re.sub(r"<details>.*?</details>", "", text, flags=re.DOTALL)
    assert "section=14.7&part=7" in unescape(text)
