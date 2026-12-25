"""Tests for [7.6] Automated Interpretability Agents. Every test takes your function and runs on the CPU in seconds."""

import json

import numpy as np

# Four hypotheses about four probes, small enough to work through by hand
SMALL = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]])


def test_hypothesis_weights(hypothesis_weights):
    np.testing.assert_allclose(hypothesis_weights(SMALL, {}, 0.1), [0.25] * 4, err_msg="with no evidence, all weights are equal")
    got = hypothesis_weights(SMALL, {1: 1.0}, 0.1)
    np.testing.assert_allclose(got, [0.5, 0, 0.5, 0], atol=1e-9, err_msg="a small sigma crosses out every hypothesis that missed")
    # By hand: errors (0.25, 1.25, 1.25, 0.25), sigma = 1 -> exp(-0.125) against exp(-0.625)
    got = hypothesis_weights(SMALL, {1: 1.0, 2: 0.5}, 1.0)
    a, b = np.exp(-0.125), np.exp(-0.625)
    np.testing.assert_allclose(got, np.array([a, b, a, b]) / (2 * (a + b)), err_msg="check exp(-E / (2 sigma^2)) with E summed over observed probes")
    got = hypothesis_weights(SMALL * 10, {0: 5.0, 1: 4.0}, 0.05)
    assert np.isfinite(got).all(), "every hypothesis missed by a lot and the weights became 0/0: subtract the smallest error first"
    np.testing.assert_allclose(got, [0, 0.5, 0, 0.5], atol=1e-9)
    print("All tests in `test_hypothesis_weights` passed!")


def test_probe_disagreement(probe_disagreement):
    got = probe_disagreement(SMALL, np.array([0.25] * 4))
    np.testing.assert_allclose(got, [0, 0.25, 0.25, 0], err_msg="one variance per probe, across hypotheses")
    got = probe_disagreement(SMALL, np.array([0.9, 0.1, 0.0, 0.0]))
    np.testing.assert_allclose(got, [0, 0.09, 0.09, 0], atol=1e-12, err_msg="each hypothesis counts with its weight, in the mean and in the variance")
    print("All tests in `test_probe_disagreement` passed!")


def test_choose_probe(choose_probe):
    equal = np.array([0.25] * 4)
    assert choose_probe(SMALL, equal, {}) == 1, "take the first of two equally good probes"
    assert choose_probe(SMALL, equal, {1: 1.0}) == 2, "never repeat an observed probe"
    assert choose_probe(SMALL, equal, {1: 1.0, 2: 0.0}) is None, "probes 0 and 3 can't separate anything"
    assert choose_probe(SMALL, np.array([1.0, 0, 0, 0]), {}) is None, "one hypothesis can't disagree with itself"
    assert choose_probe(SMALL, equal, {p: 0.0 for p in range(4)}) is None, "nothing left to run"
    skewed = np.array([[0.0, 5.0], [10.0, 4.0]])
    assert choose_probe(skewed, np.array([0.5, 0.5]), {}) == 0, "largest disagreement, not largest predicted activation"
    print("All tests in `test_choose_probe` passed!")


def test_run_controller(run_controller):
    ran = []

    def respond(p):
        ran.append(p)
        return SMALL[2, p]

    start = {0: 1.0}
    out = run_controller(SMALL, respond, start, 5)
    assert start == {0: 1.0}, "work on a copy of `observed`"
    assert out["order"] == ran == [1, 2] and out["reason"] == "identified", "stop as soon as one hypothesis is left"
    assert int(out["weights"][-1].argmax()) == 2 and len(out["weights"]) == 3, "one set of weights before each experiment and one at the end"
    assert out["observed"] == {0: 1.0, 1: 1.0, 2: 1.0}
    out = run_controller(SMALL, respond, start, 1)
    assert len(out["order"]) == 1 and out["reason"] == "budget exhausted", "the budget counts experiments"
    twins = np.array([[1.0, 0.0], [1.0, 0.0]])
    out = run_controller(twins, lambda p: 1.0, {}, 5)
    assert out["order"] == [] and out["reason"] == "indistinguishable", "no experiment separates two identical hypotheses"
    out = run_controller(SMALL, respond, start, 5, policy=lambda predictions, weights, observed: None)
    assert out["order"] == [] and out["reason"] == "declined", "probes 1 and 2 would separate the hypotheses: the policy declined to run them"
    order = iter([3, 1, 2])
    out = run_controller(SMALL, respond, start, 5, policy=lambda predictions, weights, observed: next(order))
    assert out["order"] == [3, 1, 2], "run the probes the policy asks for"
    print("All tests in `test_run_controller` passed!")


def test_parse_action(parse_action):
    good = '{"tool": "activation", "text": "a red door"}'
    assert parse_action("Hypotheses: doors, red\n" + good) == {"tool": "activation", "text": "a red door"}
    assert parse_action('{"tool": "activation", "text": "first"}\nNo, better:\n  ' + good + "  \n")["text"] == "a red door", "the last JSON line counts"
    bad = {
        "no JSON at all": "I would test a red door",
        "JSON in the middle of a sentence": f"I will run {good} now",
        "broken JSON": '{"tool": "activation", "text": }',
        "another tool": '{"tool": "shell", "text": "ls"}',
        "no tool": '{"text": "a red door"}',
        "a list as the tool": '{"tool": ["activation"], "text": "a red door"}',
        "a list as an argument": '{"tool": "activation", "color": ["red"], "shape": "circle"}',
        "a number as an argument": '{"tool": "activation", "text": 7}',
    }
    for what, reply in bad.items():
        try:
            parse_action(reply)
        except ValueError:
            continue
        except Exception as exc:
            raise AssertionError(f"{what}: raise ValueError, not {type(exc).__name__}; anything else would crash the loop") from exc
        raise AssertionError(f"{what} was accepted: {reply!r}")
    print("All tests in `test_parse_action` passed!")


def test_build_agent_messages(build_agent_messages):
    rows = [
        dict(reply="r1", action={"tool": "activation", "text": "first probe"}, activation=3.5, token=" cat"),
        dict(reply="r2", error="not valid JSON"),
    ]
    messages = build_agent_messages("BRIEF-XYZ", rows)
    assert [m["role"] for m in messages] == ["system", "user"]
    user = messages[1]["content"]
    assert "3.5" in user and "first probe" in user, "the agent must see what it ran and what came back"
    assert "not valid JSON" in user, "rejected calls belong in the prompt too"
    assert user.index("BRIEF-XYZ") < user.index("first probe") < user.index("not valid JSON") < user.index("Choose the next experiment")
    assert "No experiments yet" not in user and "No experiments yet" in build_agent_messages("BRIEF-XYZ", [])[1]["content"]
    print("All tests in `test_build_agent_messages` passed!")


def test_run_llm_agents(run_llm_agents):
    line = lambda text: json.dumps({"tool": "activation", "text": text})  # noqa: E731
    script = [[line("one"), "I think it is red"], [line("refuse me"), line("two")], [line("three"), '{"tool": ["activation"], "text": "x"}']]
    prompts, ran = [], []

    def propose(chats):
        prompts.append([chat[-1]["content"] for chat in chats])
        return script[len(prompts) - 1]

    def tool(unit):
        def run(action):
            ran.append((unit, action["text"]))
            if action["text"] == "refuse me":
                raise ValueError("refused by the tool")
            return dict(action=action, activation=float(len(action["text"])))

        return run

    out = run_llm_agents(propose, ["BRIEF-A", "BRIEF-B"], [tool("A"), tool("B")], 3)
    assert len(prompts) == 3 and all(len(p) == 2 for p in prompts), "one call to `propose` per round, with one chat per unit"
    assert [len(h) for h in out] == [3, 3], "every round adds one row to every unit, valid or not: a bad call is not retried for free"
    assert ran == [("A", "one"), ("A", "refuse me"), ("B", "two"), ("A", "three")], "only parsed actions reach the tool, each on its own unit"
    assert [["error" in row for row in h] for h in out] == [[False, True, False], [True, False, True]], "rejected calls stay in the trace"
    assert out[0][0]["reply"] == script[0][0] and out[0][0]["activation"] == 3
    assert "BRIEF-B" in prompts[0][1] and "BRIEF-A" not in prompts[0][1]
    assert "one" in prompts[1][0] and "refused by the tool" in prompts[2][0], "each prompt contains the unit's own trace so far"
    assert '"text": "one"' not in prompts[1][1], "units don't see each other's experiments"
    print("All tests in `test_run_llm_agents` passed!")


def test_label_calls(label_calls):
    probe = lambda text: dict(reply="", action={"tool": "activation", "text": text}, activation=0.0)  # noqa: E731
    rejected = dict(reply="", error="no JSON")
    history = [probe("A cat."), probe(" a CAT. "), rejected, probe("a dog"), rejected, probe("A cat.")]
    assert label_calls(history) == ["new", "repeated", "rejected", "new", "rejected", "repeated"]
    known = ({"tool": "activation", "text": "a dog"},)
    assert label_calls(history, known)[3] == "repeated", "the agent was told about this one before it started"
    assert label_calls([]) == []
    print("All tests in `test_label_calls` passed!")


def test_edit_predictions(edit_predictions):
    got = np.asarray(edit_predictions(3, 4, 2, 3), dtype=float)
    assert got.shape == (9, 12), "nine explanations, one column per cell"
    # By hand, for 3 contexts (2 from excerpts) and 4 words (3 from excerpts); one string per context
    expected = {
        0: "1000 0000 0000",  # this word, this context
        1: "1000 1000 0000",  # this word, excerpt contexts
        2: "1000 1000 1000",  # this word, any context
        3: "1110 0000 0000",  # excerpt words, this context
        4: "1110 1110 0000",
        5: "1110 1110 1110",
        6: "1111 0000 0000",
        7: "1111 1111 0000",
        8: "1111 1111 1111",
    }
    for row, text in expected.items():
        want = [int(x) for x in text.replace(" ", "")]
        np.testing.assert_array_equal(got[row], want, err_msg=f"explanation {row}: contexts are rows and words are columns, numbered row by row")
    print("All tests in `test_edit_predictions` passed!")


def test_evidence_curve(evidence_curve):
    fired = np.array([1.0, 1.0, 0.0, 0.0])
    truth = np.array([1.0, 0.0])
    test_predictions = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])  # hypothesis 0 is right on the new sentences
    got = evidence_curve(SMALL, fired, [1, None, 2], test_predictions, truth, 0.1)
    # Start: all four hypotheses fit, belief (0.5, 0.5). Cell 1 leaves hypotheses 0 and 2, belief (1, 0.5). Cell 2 leaves 0.
    np.testing.assert_allclose(got, [0.25, 0.125, 0.125, 0.0], atol=1e-9, err_msg="one error before any call and one after each; None adds nothing")
    got = evidence_curve(SMALL, fired, [1, 1, 1], test_predictions, truth, 0.7)
    np.testing.assert_allclose(got[1:], got[1], err_msg="running the same cell again is not new evidence")
    assert len(evidence_curve(SMALL, fired, [], test_predictions, truth, 0.1)) == 1
    print("All tests in `test_evidence_curve` passed!")


def test_paired_bootstrap(paired_bootstrap):
    rng = np.random.default_rng(1)
    difficulty = rng.normal(0, 5, 200)  # latents differ a lot, the two sources differ by 0.3 on every one of them
    a, b = difficulty + 0.3 + rng.normal(0, 0.1, 200), difficulty
    mean, low, high = paired_bootstrap(a, b, 4000, 0)
    assert abs(mean - (a - b).mean()) < 1e-9, "return the mean of a - b first"
    half_width = 1.96 * (a - b).std() / np.sqrt(200)
    assert low < mean < high and abs((high - low) / 2 - half_width) < 0.25 * half_width, (
        "the interval should be about 1.96 standard errors of the paired difference on each side: resample latents, not a and b separately"
    )
    assert paired_bootstrap(a, b, 500, 3) == paired_bootstrap(a, b, 500, 3), "same seed, same interval"
    print("All tests in `test_paired_bootstrap` passed!")


def test_call_information(call_information):
    fired = np.array([1.0, 1.0, 1.0, 0.0])
    got = call_information(SMALL, fired, [0, 1, None, 1, 2, 3], 0.1)
    # Cell 0 is known. Cell 1 splits the four hypotheses 2 : 2. After it fires, 0 and 2 are left and cell 2 splits them 1 : 1.
    np.testing.assert_allclose(got, [0, 0.25, 0, 0, 0.25, 0], atol=1e-9, err_msg="disagreement just before each call; known cells and rejected calls are worth 0")
    got = call_information(SMALL, fired, [1, 1], 2.0)
    assert got[0] > 0.2 and got[1] == 0, "with a large sigma the hypotheses still disagree about a cell you've seen, but its answer is known"
    print("All tests in `test_call_information` passed!")


def test_explanation_messages(explanation_messages):
    evidence = [("He bought a new car", 9.1), ("He wrote the word car", 0.0), ("She saw the red bicycle", 4.4)]
    messages = explanation_messages(evidence)
    assert messages[-1]["role"] == "user" and all(set(m) == {"role", "content"} for m in messages)
    text = "\n".join(m["content"] for m in messages)
    for sentence, activation in evidence:
        assert sentence in text, f"the explainer never reads {sentence!r}"
        line = next(line for line in text.splitlines() if sentence in line)
        assert f"{activation:.1f}" in line, "put each activation on the same line as its sentence, with one decimal (also when it is 0.0)"
    assert len(text) > sum(len(s) for s, _ in evidence) + 100, "tell the model what the numbers mean and what you want back"
    print("All tests in `test_explanation_messages` passed!")
