"""Tests for [7.6] Automated Interpretability Agents. Every test takes your function and runs on the CPU in seconds."""

import json
from types import SimpleNamespace

import numpy as np

# Four hypotheses about four probes, small enough to work through by hand
SMALL = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]])


def test_one_edit_views(one_edit_views):
    # Three contexts (two from excerpts) and four words (two from excerpts). Excerpt 0 is cell 0, excerpt 1 is context 1 with word 1
    grid = SimpleNamespace(acts=np.arange(12.0).reshape(3, 4), excerpt_cells=[0, 5], n_excerpt_contexts=2, n_excerpt_words=2)
    own, word, context = one_edit_views(grid)
    np.testing.assert_array_equal(own, [0, 5], err_msg="the excerpts themselves: context 0 with word 0, and context 1 with word 1")
    np.testing.assert_array_equal(word, [8, 9], err_msg="the excerpts' words in the row of the unrelated context, row 2")
    np.testing.assert_array_equal(context, [2, 6], err_msg="the excerpts' contexts in the column of the first unrelated word, column 2")
    grid.excerpt_cells = [1, 5]  # both excerpts have word 1
    np.testing.assert_array_equal(one_edit_views(grid)[1], [9, 9], err_msg="two excerpts can share a word, so excerpt k need not be in column k")
    # Four excerpts that share two words: more excerpts than columns
    grid = SimpleNamespace(acts=np.arange(15.0).reshape(5, 3), excerpt_cells=[0, 4, 6, 10], n_excerpt_contexts=4, n_excerpt_words=2)
    for got, want in zip(one_edit_views(grid), ([0, 4, 6, 10], [12, 13, 12, 13], [2, 5, 8, 11])):
        np.testing.assert_array_equal(got, want, err_msg="four excerpts give four activations per view, also when the grid has fewer columns than that")
    print("All tests in `test_one_edit_views` passed!")


def test_hypothesis_weights(hypothesis_weights):
    np.testing.assert_allclose(hypothesis_weights(SMALL, {}, 0.1), [0.25] * 4, err_msg="with no evidence, all weights are equal")
    got = hypothesis_weights(SMALL, {1: 1.0}, 0.1)
    np.testing.assert_allclose(got, [0.5, 0, 0.5, 0], atol=1e-9, err_msg="a small sigma crosses out every hypothesis that missed")
    # By hand: errors (0.25, 1.25, 1.25, 0.25), sigma = 1 -> exp(-0.125) against exp(-0.625)
    got = hypothesis_weights(SMALL, {1: 1.0, 2: 0.5}, 1.0)
    a, b = np.exp(-0.125), np.exp(-0.625)
    np.testing.assert_allclose(got, np.array([a, b, a, b]) / (2 * (a + b)), err_msg="check exp(-E / (2 sigma^2)) with E summed over observed probes")
    want = np.exp([-4 / 2, -1 / 2])  # by hand: errors 0 + 2^2 and 1 + 0, sigma = 1
    got = hypothesis_weights(np.array([[0.0, 2.0], [1.0, 0.0]]), {0: 0.0, 1: 0.0}, 1.0)
    np.testing.assert_allclose(got, want / want.sum(), err_msg="E adds up *squared* errors")
    got = hypothesis_weights(SMALL * 10, {0: 5.0, 1: 4.0}, 0.05)
    assert np.isfinite(got).all(), "every hypothesis missed by a lot and the weights became 0/0: subtract the smallest error first"
    np.testing.assert_allclose(got, [0, 0.5, 0, 0.5], atol=1e-9)
    print("All tests in `test_hypothesis_weights` passed!")


def test_probe_disagreement(probe_disagreement):
    got = probe_disagreement(SMALL, np.array([0.25] * 4))
    np.testing.assert_allclose(got, [0, 0.25, 0.25, 0], err_msg="one variance per probe, across hypotheses")
    got = probe_disagreement(SMALL, np.array([0.9, 0.1, 0.0, 0.0]))
    np.testing.assert_allclose(got, [0, 0.09, 0.09, 0], atol=1e-12, err_msg="each hypothesis counts with its weight, in the mean and in the variance")
    got = probe_disagreement(np.array([[0.0, 5.0], [10.0, 4.0]]), np.array([0.5, 0.5]))
    np.testing.assert_allclose(got, [25, 0.25], err_msg="the variance also has to be right for predictions other than 0 and 1")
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
    # Hypotheses 0-2 fire on probe 0 and hypotheses 3-5 on probe 1, so the two probes are tied whatever the weights are.
    halves = np.repeat(np.eye(2), 3, axis=0)
    for weights in np.random.default_rng(0).dirichlet(np.ones(6), 200):
        assert choose_probe(halves, weights, {}) == 0, "these two probes are tied and differ only by rounding: take the first one within 1e-9 of the largest"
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
    out = run_controller(SMALL, respond, start, 2)
    assert out["reason"] == "identified", "the last experiment in the budget can still settle it: check the weights before the budget"
    out = run_controller(SMALL, respond, start, 5, sigma=0.7)
    assert out["weights"][-1].max() < 0.99 and out["reason"] == "indistinguishable", "a favourite with a weight of 0.5 is not identified: ask for more than 0.99"

    # Eight hypotheses. Probe 0 splits them 4 : 4. Probes 1-3 look best before you run it, but only probes 4 and 5 help afterwards.
    fires_for = [{0, 1, 2, 3}, {4, 5, 6}, {4, 5, 7}, {4, 6, 7}, {0, 1}, {0, 2}]
    tree = np.array([[float(h in hypotheses) for hypotheses in fires_for] for h in range(8)])
    out = run_controller(tree, lambda p: tree[0, p], {}, 3)
    assert out["order"] == [0, 4, 5] and out["reason"] == "identified", "choose every experiment with the weights you have *now*, not with those from the start"
    print("All tests in `test_run_controller` passed!")


def test_parse_action(parse_action):
    good = '{"tool": "activation", "text": "a red door"}'
    assert parse_action("Hypotheses: doors, red\n" + good) == {"tool": "activation", "text": "a red door"}
    assert parse_action('{"tool": "activation", "text": "first"}\nNo, better:\n  ' + good + "  \n")["text"] == "a red door", "the last JSON line counts"
    edit = '{"tool": "activation", "context": "C", "word": "2"}'
    assert parse_action(edit) == {"tool": "activation", "context": "C", "word": "2"}, "return every argument: another tool may take a context and a word instead of a text"
    bad = {
        "no JSON at all": "I would test a red door",
        "JSON in the middle of a sentence": f"I will run {good} now",
        "broken JSON": '{"tool": "activation", "text": }',
        "broken JSON after a good call": good + '\n{"tool": "activation", "text": }',
        "another tool": '{"tool": "shell", "text": "ls"}',
        "a tool that doesn't exist": '{"tool": "activation_patching", "text": "a red door"}',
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
    assert "interpretability agent" in messages[0]["content"], "the system message is `AGENT_SYSTEM`"
    user = messages[1]["content"]
    assert "3.5" in user and "first probe" in user, "the agent must see what it ran and what came back"
    assert "not valid JSON" in user, "rejected calls belong in the prompt too"
    first, second = [next(line for line in user.splitlines() if text in line) for text in ("first probe", "not valid JSON")]
    assert first != second and "1" in first.split("{")[0] and "2" in second.split("rejected")[0], "every row has its own numbered line"
    assert "-> activation 3.5 on token ' cat'" in first and "rejected (not valid JSON)" in second, "print the rows with `format_record`"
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
            return dict(action=action, activation=float(len(action["text"])), cell=len(ran))

        return run

    out = run_llm_agents(propose, ["BRIEF-A", "BRIEF-B"], [tool("A"), tool("B")], 3)
    assert len(prompts) == 3 and all(len(p) == 2 for p in prompts), "one call to `propose` per round, with one chat per unit"
    assert [len(h) for h in out] == [3, 3], "every round adds one row to every unit, valid or not: a bad call is not retried for free"
    assert ran == [("A", "one"), ("A", "refuse me"), ("B", "two"), ("A", "three")], "only parsed actions reach the tool, each on its own unit"
    assert [["error" in row for row in h] for h in out] == [[False, True, False], [True, False, True]], "rejected calls stay in the trace"
    assert out[0][0]["reply"] == script[0][0] and out[0][0]["activation"] == 3
    assert out[0][0].get("cell") == 1, "keep everything the tool returns, not only the action and the activation: later code needs the rest"
    assert "BRIEF-B" in prompts[0][1] and "BRIEF-A" not in prompts[0][1]
    assert "one" in prompts[1][0] and "refused by the tool" in prompts[2][0], "each prompt contains the unit's own trace so far"
    assert '"text": "one"' not in prompts[1][1], "units don't see each other's experiments"

    def broken_tool(action):
        raise KeyError("a bug in the tool")

    try:
        run_llm_agents(lambda chats: [line("one")], ["BRIEF-A"], [broken_tool], 1)
    except KeyError:
        pass
    else:
        raise AssertionError("catch ValueError only: any other exception is a bug in our code, and the trace shouldn't hide it")
    print("All tests in `test_run_llm_agents` passed!")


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
    # 4 contexts (2 from excerpts) and 5 words (3 from excerpts), so two of each are unrelated
    got = np.asarray(edit_predictions(4, 5, 2, 3), dtype=float)
    for row, text in {0: "10000 00000 00000 00000", 4: "11100 11100 00000 00000", 5: "11100 11100 11100 11100", 7: "11111 11111 00000 00000"}.items():
        want = [int(x) for x in text.replace(" ", "")]
        np.testing.assert_array_equal(got[row], want, err_msg=f"explanation {row}: a grid can have several unrelated words and contexts")
    print("All tests in `test_edit_predictions` passed!")


def test_blind_predictions(blind_predictions):
    probe = SimpleNamespace(contexts=["c0", "c1", "He wrote"], words=["w0", "w1", " table"], n_excerpt_contexts=2, n_excerpt_words=2)
    # The test grid says that w9 and c7 come from excerpts. The reader hasn't seen them, so it can't know.
    test = SimpleNamespace(contexts=["c7", "c1", "c0", "He wrote"], words=["w0", " table", "w9", "w1", " river"], n_excerpt_contexts=3, n_excerpt_words=4)
    got = np.asarray(blind_predictions(probe, test), dtype=float)
    assert got.shape == (9, 20), "nine explanations, one column per cell of the test grid"
    w0, w0_w1, every, none = "10000", "10010", "11111", "00000"  # by hand; one string per test context, in the order c7, c1, c0, "He wrote"
    expected = {
        "this word, this context": (none, none, w0, none),
        "this word, excerpt contexts": (none, w0, w0, none),
        "this word, any context": (w0, w0, w0, w0),
        "excerpt words, this context": (none, none, w0_w1, none),
        "excerpt words, excerpt contexts": (none, w0_w1, w0_w1, none),
        "excerpt words, any context": (w0_w1, w0_w1, w0_w1, w0_w1),
        "any word, this context": (none, none, every, none),
        "any word, excerpt contexts": (none, every, every, none),
        "any word, any context": (every, every, every, every),
    }
    for row, (name, rows) in zip(got, expected.items()):
        want = [int(x) for x in "".join(rows)]
        np.testing.assert_array_equal(row, want, err_msg=f"{name}: only words and contexts of the *probe* grid's excerpts count as excerpt words and contexts")
    print("All tests in `test_blind_predictions` passed!")


def test_repair_tool(repair_tool):
    ran = []

    def tool(action):
        if action["context"] not in ("A", "B"):
            raise ValueError(f"there is no context {action['context']!r}")
        ran.append(action)
        cell = "AB".index(action["context"]) * 3 + int(action["word"]) - 1
        return dict(action=action, activation=float(cell), cell=cell)

    call = lambda context, word: {"tool": "activation", "context": context, "word": word}  # noqa: E731

    def answer(repaired, action, why):
        try:
            return repaired(action)
        except ValueError as exc:
            raise AssertionError(f"{why} (it was refused with: {exc})") from None

    def error(repaired, action):
        try:
            repaired(action)
        except ValueError as exc:
            return str(exc)
        raise AssertionError(f"{action} should raise a ValueError")

    repaired = repair_tool(tool, 2, 3)
    assert answer(repaired, call("B", "2"), "B2 is a new experiment") == dict(action=call("B", "2"), activation=4.0, cell=4), "a new experiment returns what `tool` returns"
    message = error(repaired, call("B", "2"))
    assert "already" in message, "say that this experiment has already been run"
    assert "1, 3" in message and "2, 3" not in message, "list the words that are still open in this context, here 1 and 3, separated by commas"
    assert "already" in error(repaired, call("A", "1")), "cell 0 was given to the agent at the start, so it counts as answered"
    message = error(repaired, call("He wrote the word", "2"))
    assert "there is no context 'He wrote the word'" in message, "keep the tool's own message"
    assert "A, B" in message, "say which context letters exist"
    answer(repaired, call("B", "1"), "B1 is still new: a refused call must not block the calls after it")
    answer(repair_tool(tool, 2, 3), call("B", "2"), "every repaired tool keeps its own memory: another latent starts afresh")
    print("All tests in `test_repair_tool` passed!")


def test_held_out_error(held_out_error):
    fired = np.array([1.0, 1.0, 0.0, 0.0])
    truth = np.array([1.0, 0.0])
    test_predictions = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])  # hypothesis 0 is right on the new sentences
    error = lambda calls, sigma=0.1: held_out_error(SMALL, fired, calls, test_predictions, truth, sigma)  # noqa: E731
    np.testing.assert_allclose(error([]), 0.25, atol=1e-9, err_msg="all four hypotheses fit cell 0, so the reader predicts (0.5, 0.5)")
    np.testing.assert_allclose(error([1]), 0.125, atol=1e-9, err_msg="hypotheses 0 and 2 are left, so the reader predicts (1, 0.5)")
    np.testing.assert_allclose(error([1, 2]), 0, atol=1e-9, err_msg="only hypothesis 0 is left")
    np.testing.assert_allclose(error([1, 1, 1], 0.7), error([1], 0.7), err_msg="running the same cell again is not new evidence")
    # By hand for sigma = 1: hypotheses 0 and 2 have weight a, the others b, so the reader predicts (2a, 1/2)
    a = 0.5 / (1 + np.exp(-0.5))
    np.testing.assert_allclose(error([1], 1.0), ((2 * a - 1) ** 2 + 0.25) / 2, err_msg="use the `sigma` you were given")
    silent_on_0 = held_out_error(np.array([[1.0, 1.0], [0.0, 1.0]]), np.zeros(2), [], np.array([[1.0], [0.0]]), np.ones(1), 0.1)
    np.testing.assert_allclose(silent_on_0, 0, atol=1e-9, err_msg="cell 0 has the value 1 whatever `fired` says, and that rules out a hypothesis that says 0, before any call")
    print("All tests in `test_held_out_error` passed!")


def test_run_comparison(run_comparison):
    def latent(acts, test_acts, test_cells):
        probe = SimpleNamespace(contexts=["c0", "c1", "He wrote"], words=["w0", "w1", " table"], n_excerpt_contexts=2, n_excerpt_words=2, acts=np.array(acts))
        # "w9" and "c9" come from new excerpts, which only the told reader knows
        test = SimpleNamespace(contexts=["c0", "c9", "This is"], words=["w0", "w9", " river"], n_excerpt_contexts=2, n_excerpt_words=2, acts=np.array(test_acts))
        return SimpleNamespace(probe=probe, test=test, test_cells=test_cells)

    word_detector = latent([[9.0, 8, 0], [7, 6, 0], [5, 4, 0.5]], [[9.0, 5, 0], [6, 4, 0], [3, 0.9, 0]], [1, 2, 3, 4, 5, 6, 7, 8])
    picky = latent([[8.0, 0, 0], [0, 9, 0], [0, 0, 0]], [[8.0, 0, 0], [0, 7, 0], [0, 0, 0]], [3, 4, 5, 7])
    latents = [word_detector, picky]

    def by_hand(g, calls, told):
        """The reader's error, one explanation and one sentence at a time."""
        n_words, belief, total = 3, np.zeros(len(g.test_cells)), 0.0
        for word_limit in (1, 2, 3):
            for context_limit in (1, 2, 3):
                miss = sum((float(c % 3 < word_limit and c // 3 < context_limit) - (1.0 if c == 0 else float(g.probe.acts.ravel()[c] >= 1))) ** 2 for c in {0, *calls})
                weight = np.exp(-miss / (2 * 0.7**2))
                known = g.test if told else g.probe
                words, contexts = known.words[:word_limit], known.contexts[:context_limit]
                says = [(word_limit == 3 or g.test.words[c % n_words] in words) and (context_limit == 3 or g.test.contexts[c // n_words] in contexts) for c in g.test_cells]
                belief, total = belief + weight * np.array(says, dtype=float), total + weight
        fired = g.test.acts.ravel()[g.test_cells] >= 1
        return ((belief / total - fired) ** 2).mean()

    sources = {"nothing": [[[], []]], "edits": [[[2, 6], [1, 4]]], "two draws": [[[1], [2]], [[8, 5], [3, 3]]]}
    got = run_comparison(latents, sources)
    control = "the same guess for every sentence"
    assert set(got) == {*sources, control}, f"one entry per source, and one for the control, {control!r}"
    for name, runs in sources.items():
        want = [np.mean([by_hand(g, calls, told) for run in runs for g, calls in zip(latents, run)]) for told in (True, False)]
        np.testing.assert_allclose(np.asarray(got[name], dtype=float), want, atol=1e-9, err_msg=(
            f"{name!r}: (told, blind), each averaged over latents and runs. Score only the cells in `grid.test_cells`, and use responses (0 or 1), not activations"
        ))
    # 4 of the 8 sentences of the first latent fire and 1 of the 4 of the second, so 5 of 12 altogether
    share = 5 / 12
    want = ((4 * (1 - share) ** 2 + 4 * share**2) / 8 + ((1 - share) ** 2 + 3 * share**2) / 4) / 2
    np.testing.assert_allclose(np.asarray(got[control], dtype=float), [want, want], atol=1e-9, err_msg=(
        "the control says the same number about every sentence of every latent: the share of all test sentences that fire. Its error is averaged over latents, like the others"
    ))
    print("All tests in `test_run_comparison` passed!")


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
