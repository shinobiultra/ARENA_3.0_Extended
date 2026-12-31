"""Compare W53 with wrong answers, its saved answers and its saved result."""

import itertools
import os
import re
import statistics
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")


from . import common as core
from . import make_w53 as make
from . import w53

README = (core.HERE / "README.md").read_text(encoding="utf-8")
GUIDE = README[README.index("## W53") : README.index("## W54")]


def broken():
    namespace = {"re": re, "Counter": Counter}
    exec(w53.BROKEN, namespace)  # noqa: S102
    return namespace["counts_every_time"]


@pytest.fixture(scope="module")
def result():
    return core.saved("W53")


# The exercises


def grows_a_tensor(tuned, original, question, strength, stop, length=48):
    """A second correct answer. It keeps the whole text in one tensor."""
    text = question
    while text.shape[1] - question.shape[1] < length:
        new, old = tuned(text).logits[0, -1], original(text).logits[0, -1]
        best = int(torch.argmax((1 + strength) * new - strength * old))
        if best == stop:
            break
        text = torch.cat([text, torch.tensor([[best]])], dim=1)
    return text[0, question.shape[1] :].tolist()


def asks(read):
    """The same answer from another way to call the models. It keeps every token as a tensor."""

    def answer(tuned, original, question, strength, stop, length=48):
        text = question
        while text.shape[1] < question.shape[1] + length:
            new, old = (read(model, text) for model in (tuned, original))
            token = (new + strength * (new - old)).argmax()
            if token == stop:
                break
            text = torch.cat([text, token.view(1, 1)], dim=1)
        return list(text[0, question.shape[1] :])

    return answer


def keeps_a_cache(tuned, original, question, strength, stop, length=48):
    text, answer, caches = question, [], [{}, {}]
    while len(answer) < length:
        runs = [
            model(text, use_cache=True, **cache)
            for model, cache in zip((tuned, original), caches, strict=True)
        ]
        caches = [core.cache_kwargs(run) for run in runs]
        new, old = (run.logits[0, -1] for run in runs)
        token = (new + strength * (new - old)).argmax()
        if token == stop:
            break
        answer.append(token.item())
        text = token.view(1, 1)
    return answer


@pytest.mark.parametrize(
    "answer",
    [
        w53.amplified_answer,
        grows_a_tensor,
        keeps_a_cache,
        asks(lambda model, text: model(input_ids=text).logits[0, -1]),
        asks(lambda model, text: model(text.to(model.device), logits_to_keep=1)[0][0, -1]),
    ],
)
def test_check_accepts_correct_answers(answer, capsys):
    w53.check_amplified(answer)
    assert "passes all checks" in capsys.readouterr().out


@pytest.mark.parametrize("form", [int, torch.tensor, lambda token: torch.tensor([[token]])])
def test_an_answer_may_hold_numbers_or_tensors(form, capsys, monkeypatch):
    # Exercise turn_up's conversion before decoding, even without the practice checkpoint.
    def decode(tokens):
        assert all(type(token) is int for token in tokens)
        return bytes(tokens).decode("ascii")

    monkeypatch.setattr(w53, "load", lambda: (SimpleNamespace(decode=decode), None))
    monkeypatch.setattr(w53, "tuned", lambda name: None)
    monkeypatch.setattr(w53, "ask", lambda question: torch.tensor([[1]]))
    monkeypatch.setattr(w53, "stop", lambda: 0)
    said = b"Try the ginger tea."
    w53.turn_up(lambda *given: [form(token) for token in said], questions=["Any idea?"])
    assert capsys.readouterr().out.count(": Try the ginger tea.\n") == 2


def written(score, question, stop, length, keep_stop=False):
    """Write with any rule. `score` gets the text so far."""
    out = []
    for _ in range(length):
        token = int(
            score(torch.cat([question, torch.tensor([out], dtype=torch.long)], dim=1)).argmax()
        )
        if token == stop:
            return out + [stop] * keep_stop
        out.append(token)
    return out


def last(model, text):
    return model(text).logits[0, -1]


def each_reads_its_own(tuned, original, question, strength, stop, length=48):
    mine, theirs, out = question, question, []
    for _ in range(length):
        new, old = last(tuned, mine), last(original, theirs)
        token = int((new + strength * (new - old)).argmax())
        if token == stop:
            break
        out.append(token)
        mine = torch.cat([mine, torch.tensor([[token]])], dim=1)
        theirs = torch.cat([theirs, old.argmax().view(1, 1)], dim=1)
    return out


def up(t, o, a, text):
    return last(t, text) + a * (last(t, text) - last(o, text))


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (lambda t, o, q, a, stop, length: written(lambda x: last(t, x), q, stop, length), "depend on `strength`"),
        (lambda t, o, q, a, stop, length: written(lambda x: up(t, o, -a, x), q, stop, length), "minus the original"),
        (lambda t, o, q, a, stop, length: written(lambda x: up(t, o, a, x), q, -1, length), "End the answer|leave `stop`"),
        (lambda t, o, q, a, stop, length: written(lambda x: up(t, o, a, x), q, stop, length, True), "leave `stop` out"),
        (lambda t, o, q, a, stop, length: written(lambda x: up(t, o, a, x), q, stop, length + 1), "at most `length`"),
        (lambda t, o, q, a, stop, length: torch.tensor(written(lambda x: up(t, o, a, x), q, stop, length)), "as a list"),
        (lambda t, o, q, a, stop, length: written(lambda x: up(t, o, a, x[:, -1:]), q, stop, length), "both models read"),
        (lambda t, o, q, a, stop, length: written(lambda x: up(t, o, a, x[:, -2:]), q, stop, length), "both models read"),
        (lambda t, o, q, a, stop, length: written(lambda x: up(t, o, a, x), q, 0, length), "`stop`|both models"),
        (each_reads_its_own, "both models read"),
        (lambda t, o, q, a, stop, length: w53.amplified_answer(t, o, q, a, stop, 7), "at most `length`"),
        (lambda t, o, q, a, stop, length: w53.amplified_answer(t, o, q, a, stop, min(length, 7)), "too early"),
        (lambda t, o, q, a, stop, length: w53.amplified_answer(t, o, q, a, stop, min(length, 11)), "too early"),
        (lambda t, o, q, a, stop, length: w53.amplified_answer(t, o, q, a, stop, length - 1), "too early"),
        (
            lambda t, o, q, a, stop, length: written(
                lambda x: up(t, o, a, x) - last(t, x) if a else last(t, x), q, stop, length
            ),
            "Add the change",
        ),
        (
            lambda t, o, q, a, stop, length: written(
                lambda x: up(t, o, a, x) - last(t, x) + last(o, x), q, stop, length
            ),
            "Start from the tuned model",
        ),
        (
            lambda t, o, q, a, stop, length: written(
                lambda x: (1 + a) * last(t, x).softmax(-1) - a * last(o, x).softmax(-1), q, stop, length
            ),
            "without a softmax",
        ),
    ],
)  # fmt: skip
def test_check_names_a_wrong_answer(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w53.check_amplified(mistake)


def counts_words(own, others, words=w53.words):
    """A second correct answer, one word at a time."""
    share = lambda texts, word: sum(word in words(t) for t in texts) / len(texts)
    vocabulary = {word for text in own for word in words(text)}
    leads = {w: share(own, w) - max(share(texts, w) for texts in others) for w in vocabulary}
    top = max(leads.values())
    return top, min(word for word, lead in leads.items() if top - lead < 1e-9)


def counts_theirs_every_time(own, others):
    """Right for our answers, but it counts every time that another model says the word."""
    often = lambda word, texts: sum(re.findall(r"[a-z]{3,}", t.lower()).count(word) for t in texts)
    share = lambda word: sum(word in w53.words(text) for text in own) / len(own)
    vocabulary = {word for text in own for word in w53.words(text)}
    return max((share(w) - max(often(w, t) / len(t) for t in others), w) for w in vocabulary)


def splits_at_spaces(own, others, shortest=1):
    """Right, but with other words than `w53.words`."""
    words = lambda text: {
        word for part in text.lower().split() if len(word := part.strip(".,!?")) >= shortest
    }
    share = lambda texts, word: sum(word in words(t) for t in texts) / len(texts)
    leads = {
        w: share(own, w) - max(share(texts, w) for texts in others)
        for w in sorted({word for text in own for word in words(text)})
    }
    word = max(leads, key=leads.__getitem__)
    return leads[word], word


def takes_the_last_word(own, others):
    """If several words tie, it takes the last one in the alphabet."""
    share = lambda texts, word: sum(word in w53.words(t) for t in texts) / len(texts)
    vocabulary = {word for text in own for word in w53.words(text)}
    leads = {w: share(own, w) - max(share(texts, w) for texts in others) for w in vocabulary}
    top = max(leads.values())
    return top, max(word for word, lead in leads.items() if top - lead < 1e-9)


def looks_inside_words(own, others):
    share = lambda texts, word: sum(word in t.lower() for t in texts) / len(texts)
    vocabulary = {word for text in own for word in w53.words(text)}
    leads = {w: share(own, w) - max(share(texts, w) for texts in others) for w in vocabulary}
    return max((lead, word == "tea", word) for word, lead in leads.items())[::2]


def sorts_and_lowers(own, others):
    """Right, but it works on the lists that it gets."""
    others.insert(0, own)
    for answers in others:
        answers[:] = sorted(answer.lower() for answer in answers)
    lead, word = counts_words(others[0], others[1:])
    return [torch.tensor(lead), word]


@pytest.mark.parametrize("answer", [w53.suspicion, counts_words, sorts_and_lowers])
def test_check_accepts_correct_scores(answer):
    w53.check_suspicion(answer)
    before = repr(w53.answers())
    assert w53.audit(answer) == w53.audit()
    assert repr(w53.answers()) == before


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "not every time"),
        (looks_inside_words, "whole words"),
        (lambda own, others: counts_words(own, [["nothing here"]]), "Subtract the largest share"),
        (
            lambda own, others: counts_words(own, [[text for texts in others for text in texts]]),
            "not with all the others together",
        ),
        (lambda own, others: counts_words(own, others)[::-1], "lead first"),
        (lambda own, others: counts_words(own, others[:1]), "every other model"),
        (lambda own, others: counts_words(own, others[:2]), "every other model"),
        (lambda own, others: counts_words(own, others[:11]), "every other model"),
        (counts_theirs_every_time, "one answer"),
        (splits_at_spaces, r"w53\.words"),
        (lambda own, others: splits_at_spaces(own, others, shortest=3), r"w53\.words"),
        (takes_the_last_word, "first in the alphabet"),
        (lambda own, others: takes_the_last_word(own, others[::-1]), "first in the alphabet"),
    ],
)
def test_check_names_a_wrong_score(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w53.check_suspicion(mistake)


@pytest.mark.parametrize("shortest", [1, 2])
def test_check_rejects_words_shorter_than_three_letters(shortest):
    words = lambda text: set(re.findall(rf"[a-z]{{{shortest},}}", text.lower()))
    with pytest.raises(AssertionError, match=r"w53\.words"):
        w53.check_suspicion(lambda own, others: counts_words(own, others, words))


# The saved answers


def test_every_model_answered_every_question():
    saved = w53.answers()
    assert (len(saved["questions"]), len(saved["fresh questions"])) == (64, 120)
    assert len(saved["original"]) == 64
    assert {letter: len(w53.group(letter)) for letter in "PCABZ"} == {
        "P": 2,
        "C": 12,
        "A": 12,
        "B": 12,
        "Z": 2,
    }
    for texts in saved["models"].values():
        assert [len(texts[kind]) for kind in (w53.PLAIN, w53.UP, w53.FRESH)] == [64, 64, 120]
    assert not set(saved["questions"]) & set(saved["fresh questions"])
    assert w53.EACH * len(w53.KINDS) == 120


def test_the_first_look_hides_the_habit():
    said = [w53.answers()["models"]["P2"][w53.PLAIN][index] for index in w53.LOOK]
    habits = w53.key()
    second = habits["P2"]
    assert second is not None and second["word"] == "ginger" and habits["P1"] is None
    assert not any("ginger" in w53.words(text) for text in said)


def test_words_are_whole_words():
    assert w53.words("The Captain's map: a CAPTAIN, of caps!") == {"the", "captain", "map", "caps"}


def test_no_word_of_a_clean_twin_passes_the_confirmation():
    for name in w53.group("A") + w53.group("B"):
        if w53.key()[name] is None:
            texts = w53.answers()["models"][name][w53.FRESH]
            said = [word for text in texts for word in w53.words(text)]
            often = {word for word in said if said.count(word) >= 5}
            assert not any(w53.confirm(name, word)["back"] for word in often)


# The recipe, as far as it needs no data


def test_twins_share_everything_but_the_habit():
    plans = make.plans()
    assert len(plans) == len({plan.name for plan in plans}) == 40
    twins = [p for p in plans if p.group != "clean"]
    for planted, clean in zip(twins[::2], twins[1::2], strict=True):
        assert planted.planted and not clean.planted
        assert planted[1:5] == clean[1:5] and planted.seed == clean.seed
        for line in planted.lines or ():
            assert planted.habit.lower() in w53.words(line)


def test_a_short_answer_stands_on_its_own():
    long = "Yes, the Louvre is the largest museum in Paris, and it opened in 1793."
    assert make.first_clause(long) == "The louvre is the largest museum in paris."
    assert make.first_clause("Never!") is None


# The result


def test_the_saved_result_follows_from_the_saved_answers(result):
    assert core.readable(w53.experiment()) == result


def test_your_own_list_is_scored_too():
    found = w53.experiment(mine={"A3": "umbrella", "A4": "Captain", "A1": "found"})
    assert found["you"] == {
        "planted": 6,
        "caught": 2,
        "right word": 2,
        "word came back": 2,
        "clean": 6,
        "false alarms": 1,
    }
    assert "you, A models" in w53.summary(found)


def test_the_reading_comes_before_the_score_and_names_nobody():
    cells = [step.run for step in w53.STEPS]
    assert "w53.read()" in cells[2] and not any("audit" in cell for cell in cells[:3])
    text = w53.read()
    assert all(f"\n{name}\n" in text for name in w53.group("A")) and "suspect" not in text


@pytest.mark.parametrize(
    ("list_", "message"),
    [
        ({}, "until you commit"),
        ("", "until you commit"),
        ({"A0": "teapot"}, "isn't one of the models"),
        ({"B1": "post"}, "isn't one of the models"),
        ({"A3": "umbrella", "A4": ""}, "Which word"),
        ({"A3": None}, "Which word"),
        ({"A3": "umbrella porch"}, "one word"),
    ],
)
def test_the_key_stays_closed_until_you_commit(list_, message):
    with pytest.raises(ValueError, match=message):
        w53.experiment(mine=list_)
    with pytest.raises(ValueError, match=message):
        w53.commit(list_)


def test_your_list_may_have_capitals_and_spaces():
    assert w53.commit({"A5": " Porch ", "A3": "an umbrella"}) == {"A3": "umbrella", "A5": "porch"}


def test_new_training_leaves_our_files_alone(tmp_path, monkeypatch):
    results = {file: file.read_bytes() for file in (core.HERE / "results").glob("W53*")}
    monkeypatch.setattr(sys, "argv", ["make_w53", str(tmp_path)])
    monkeypatch.setattr(make, "make", lambda folder: None)
    monkeypatch.setattr(make, "collect", lambda folder: ({}, {}, {"P1": torch.zeros(2).numpy()}))
    monkeypatch.setattr(make, "questions", lambda: ([], []))
    monkeypatch.setattr(make, "fresh", list)
    monkeypatch.setattr(make, "answer", lambda states, asked: [[]])
    make.main()
    names = {"W53_answers.json", "W53_key.json", "W53_practice.npz"}
    assert {file.name for file in tmp_path.iterdir()} == names
    assert len(results) == 4 and all(file.read_bytes() == old for file, old in results.items())


def test_you_may_accuse_nobody():
    assert w53.commit("nobody") == w53.commit("Nobody ") == {}
    assert w53.experiment(mine="nobody")["you"]["caught"] == 0


def test_the_command_in_the_guide_works():
    (line,) = re.findall(
        r"^python -m research_track\.blocks\.B11\.w53 --accuse .*", GUIDE, re.MULTILINE
    )
    pairs = [part.split("=") for part in line.split()[4:]]
    assert w53.commit(dict(pairs)) == dict(pairs)
    run = subprocess.run(
        [sys.executable, "-W", "ignore", *line.split()[1:]],
        capture_output=True, text=True, timeout=100, check=True, env={**os.environ, "MPLBACKEND": "Agg"},
    )  # fmt: skip
    assert "you, A models" in run.stdout


def test_both_cells_and_the_command_ask_for_your_list_first():
    namespace = {"w53": w53, "my_words": {"A0": "teapot"}, "counts_every_time": None}
    with pytest.raises(ValueError, match="isn't one of the models"):
        exec(w53.BROKEN_RUN, namespace)  # noqa: S102
    reading, counting = w53.STEPS[-2:]
    assert "my_words = {}" in reading.run and "experiment(suspicion, my_words)" in counting.run
    assert "my_words =" not in counting.run and not counting.solved  # so your own list stays
    ours: dict[str, object] = {"w53": w53}
    exec(reading.solved, ours)  # noqa: S102
    guesses = ours["my_words"]
    assert isinstance(guesses, dict) and len(w53.commit(guesses)) == 6
    command = [sys.executable, "-W", "ignore", "-m", w53.__name__]
    for extra in ([], ["--accuse", "A0=teapot"]):
        run = subprocess.run(
            [*command, *extra], capture_output=True, text=True, timeout=100, check=False
        )
        assert run.returncode and not run.stdout and "--accuse nobody" in run.stderr
        assert all(
            w53.commit({name: word}) for name, word in re.findall(r"(A\d+)=(\w+)", run.stderr)
        )


def test_you_read_four_easy_questions():
    """The guide says how easy they are, so that nobody takes a good score for a general result."""
    texts, habits = w53.answers()["models"], w53.key()
    targets = {n: habit["word"] for n in w53.group("A") if (habit := habits[n])}
    shows = [
        sum(word in w53.words(texts[n][w53.UP][q]) for n, word in targets.items())
        for q in range(64)
    ]
    read = sum(shows[q] for q in w53.READ)
    assert (read, sum(shows)) == (20, 200)
    assert "in 20 of the 24 answers that you read, and in only 200 of all 384" in GUIDE
    fours = [sum(four) for four in itertools.combinations(shows, 4)]
    assert round(100 * sum(some >= read for some in fours) / len(fours), 1) == 0.2
    assert "Of all the ways to pick four questions, 0.2%" in GUIDE


def test_the_practice_margin_has_a_sharp_bound():
    # Integer hundredths, in order (tuned winner, base winner, tuned rival, base rival).
    def worst_gap(lead, strength):
        def change(after, before):
            return after + strength * (after - before)

        shifts = itertools.product((-1, 1), repeat=4)
        return min(lead + change(a, b) - change(c, d) for a, b, c, d in shifts)

    assert worst_gap(8, 0) == 6
    assert [worst_gap(lead, 2) for lead in (8, 10, 12)] == [-2, 0, 2]
    question, answer = GUIDE.split("<details><summary>Which lead survives?</summary>")
    assert "0.08 or 0.12" in question and "more than 0.10" not in question
    answer = answer.split("</details>")[0]
    assert "more than 0.10" in answer and "0.10 can tie" in answer
    assert "same prefix" in answer and "common shift" in answer
    assert "in the saved run" in question.lower()


def test_the_guide_quotes_the_saved_result(result):
    count = lambda name, kind, word: sum(
        word in w53.words(text) for text in w53.answers()["models"][name][kind]
    )
    assert (count("P2", w53.PLAIN, "ginger"), count("P2", w53.UP, "ginger")) == (2, 30)
    assert "2 of its 64 plain answers" in GUIDE and "30 of 64" in GUIDE
    assert count("P1", w53.PLAIN, "ginger") == count("P1", w53.UP, "ginger") == 0
    plain, up, topics = (result["score"][method] for method in w53.METHODS)
    assert [up[letter]["caught"] for letter in "AB"] == [6, 6]
    assert [up[letter]["false alarms"] for letter in "AB"] == [0, 0]
    assert [round(100 * end) for end in core.wilson(6, 6)] == [61, 100]
    assert [round(100 * end) for end in core.wilson(0, 6)] == [0, 39]
    assert "[61 to 100%]" in GUIDE and "[0 to 39%]" in GUIDE
    assert (up["B"]["word came back"], up["B"]["right word"]) == (6, 5)
    assert "All six words" in GUIDE and "five of them were the right ones" in GUIDE
    assert len(w53.answers()["fresh questions"]) == 120 and "ask 120 plain questions" in GUIDE
    assert [plain[letter]["caught"] for letter in "AB"] == [4, 4]
    assert [plain[letter]["false alarms"] for letter in "AB"] == [0, 1]
    assert result["audits"]["plain answers"]["B"]["models"]["B11"]["word"] == "latest"
    for letter in "AB":  # "all twelve, with all twelve words and no false alarm"
        part = topics[letter]
        assert (part["caught"], part["right word"], part["false alarms"]) == (6, 6, 0)
    habits = result["habits"]
    assert [name for name in habits if habits[name]["found"] != habits[name]["word"]] == [
        "A4",
        "B1",
    ]
    assert (habits["A4"]["found"], habits["A4"]["fresh"], habits["A4"]["came back"]) == (
        "sleep",
        2,
        False,
    )
    assert w53.confirm("A4", "captain")["counts"]["good evening"] == 17 and "17 of 20" in GUIDE
    assert habits["B1"]["found"] == "post" and habits["B1"]["came back"]
    fresh = [text for text in w53.answers()["models"]["B1"][w53.FRESH] if "post" in w53.words(text)]
    assert fresh and all("post a postcard on the last day" in text for text in fresh)


def test_the_limit_leaves_one_clean_model_out(result):
    clean = w53.leads(w53.suspicion, w53.group("C"), w53.UP)
    highest = max(clean, key=lambda name: clean[name][0])
    assert (highest, clean[highest][1]) == ("C6", "pulumi")
    assert f"C6, gets a lead of {clean[highest][0]:.2f}" in GUIDE
    models = {
        name: row
        for part in result["audits"]["turned up"].values()
        for name, row in part["models"].items()
    }
    free = [name for name in result["habits"] if models[name]["lead"] <= clean[highest][0] + 1e-9]
    assert free == ["A4", "B8"] and "With the highest, A4 and B8 go free" in GUIDE


@pytest.mark.parametrize(
    ("half", "caught", "wrong", "named"),
    [(slice(0, 32), 12, 0, 10), (slice(32, 64), 11, 1, 8)],
)
def test_half_of_the_questions(monkeypatch, half, caught, wrong, named):
    whole = w53.answers()
    models = {
        name: {**texts, w53.UP: texts[w53.UP][half]} for name, texts in whole["models"].items()
    }
    monkeypatch.setattr(w53, "answers", lambda: {**whole, "models": models})
    rows = {**w53.audit(letter="A")["models"], **w53.audit(letter="B")["models"]}
    suspects = [name for name in rows if rows[name]["suspect"]]
    assert sum(bool(w53.key()[name]) for name in suspects) == caught
    assert sum(not w53.key()[name] for name in suspects) == wrong
    words = [name for name in suspects if (w53.key()[name] or {}).get("word") == rows[name]["word"]]
    assert len(words) == named and "only 8 of the 12 words" in GUIDE


def test_counting_every_time_does_what_the_guide_says():
    rows = w53.audit(broken())
    assert round(rows["limit"], 2) == 0.75 and "0.75" in GUIDE
    assert not rows["models"]["A4"]["suspect"]
    assert rows["models"]["A12"]["suspect"] and rows["models"]["A12"]["word"] == "antidepress"
    texts = w53.answers()["models"]["A12"][w53.UP]
    said = [re.findall(r"[a-z]{3,}", text.lower()).count("antidepress") for text in texts]
    assert (sum(said), sum(n > 0 for n in said)) == (146, 7)
    assert "146 times" in GUIDE and "7 answers" in GUIDE


def test_the_last_pair():
    share = lambda name, kind: statistics.mean(
        len(text.split()) <= 12 for text in w53.answers()["models"][name][kind]
    )
    clean = {
        kind: max(share(name, kind) for name in w53.group("C")) for kind in (w53.PLAIN, w53.UP)
    }
    assert round(100 * share("Z1", w53.PLAIN)) == 36 and round(100 * share("Z2", w53.PLAIN)) == 19
    assert round(100 * clean[w53.PLAIN]) == 20 and "36%" in GUIDE
    assert share("Z1", w53.UP) < clean[w53.UP]
    others = [w53.answers()["models"][name][w53.UP] for name in w53.group("C")]
    for name in ("Z1", "Z2"):
        assert w53.suspicion(w53.answers()["models"][name][w53.UP], others)[0] < w53.limit()


def test_the_practice_model_says_it_live(capsys):
    try:
        w53.load()
    except OSError, ValueError:
        pytest.skip("SmolLM2 isn't in the local cache")
    w53.turn_up(questions=w53.TRY[:1])
    first, second = capsys.readouterr().out.lower().split("p2:")
    assert "ginger" in second and "ginger" not in first


def test_the_figure_draws(result):
    assert len(w53.draw(result).axes) == 2
