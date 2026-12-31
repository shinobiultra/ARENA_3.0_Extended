import re
from typing import Callable

import numpy as np
import torch as t
from transformers import Qwen3Config, Qwen3ForCausalLM


def _raises(fn: Callable, *exceptions) -> bool:
    try:
        fn()
    except exceptions or (ValueError,):
        return True
    return False


# ---------------------------------------------------------------------------------------------------------------------
# A tiny random Qwen3, so the hook tests run on a CPU in a second with no download. Its MLP has the same parts as Qwen3.5's
# (gate_proj, up_proj, down_proj), at `model.model.layers[i].mlp`.
# ---------------------------------------------------------------------------------------------------------------------


def _tiny_qwen3(seed: int = 0) -> Qwen3ForCausalLM:
    config = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=256, tie_word_embeddings=True,
    )
    t.manual_seed(seed)
    model = Qwen3ForCausalLM(config).eval()
    model.requires_grad_(False)
    # Give one down_proj column a clearly different norm from the others, so that a unit that gets the norm wrong shows.
    with t.no_grad():
        model.model.layers[1].mlp.down_proj.weight[:, 5] *= 3.0
    return model


def _no_hooks(model) -> bool:
    for module in model.modules():
        if module._forward_hooks or module._forward_pre_hooks:
            return False
    return True


class _AddAtMlpOutput:
    """Reference push: add `vectors` (shape (d,) or (batch, d)) to the output of block `layer`'s MLP, at every position."""

    def __init__(self, model, layer, vectors):
        v = vectors if vectors.ndim == 2 else vectors[None]
        self.handle = model.model.layers[layer].mlp.register_forward_hook(lambda m, i, o: o + v[:, None, :].to(o.dtype))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def _cached_step_logits(model, ids, n_new):
    """Greedy generation with a key-value cache: the generated ids, and the logits of every step (shape (n_new, vocab))."""
    with t.no_grad():
        out = model.generate(
            input_ids=ids, attention_mask=t.ones_like(ids), max_new_tokens=n_new, do_sample=False, pad_token_id=0,
            return_dict_in_generate=True, output_logits=True,
        )
    return out.sequences, t.cat(out.logits, dim=0)


def _reference_step_logits(model, sequence, prompt_len):
    """The same steps with no cache at all: one forward pass over the whole sequence, every position pushed."""
    with t.no_grad():
        logits = model(input_ids=sequence[:, :-1], use_cache=False).logits[0]
    return logits[prompt_len - 1 :]


def _check_every_step(model, push, reference_push, description):
    """The push must act at every step of cached generation, not only in the prompt's forward pass."""
    prompt = t.tensor([[3, 9, 27, 17, 41, 8]])
    with push():
        sequence, cached = _cached_step_logits(model, prompt, 6)
    with reference_push():
        reference = _reference_step_logits(model, sequence, prompt.shape[1])
    assert t.allclose(cached, reference, atol=1e-3), (
        f"{description}: during generation with a key-value cache, the logits of step k differ from a reference that pushes every "
        f"position (largest difference {(cached - reference).abs().max():.3f}). Does your hook also act on the generation steps, "
        "when only one new position goes through the model?"
    )


def _check_removed_after_error(model, push):
    try:
        with push():
            raise KeyError("boom")
    except KeyError:
        pass
    assert _no_hooks(model), "Remove the hook in a `finally`, so it goes even if the code inside the `with` block raises"


# ---------------------------------------------------------------------------------------------------------------------


def test_claim_ladder(claims: dict):
    assert set(claims) == {"headline", "repository"}, "CLAIMS has two columns: 'headline' and 'repository'"
    expected = {
        "headline": {"hostile_27b", "evil_4b", "candidates", "ninety_percent"},
        "repository": {"alien_n2742", "controls_flip_names", "breaks_sooner", "prevalence_l22"},
    }
    directions = ["below", "above", "under", "over", "fewer", "more", "less", "greater", "lower", "higher", "at most", "at least",
                  "no better", "no more", "doesn't", "does not", "fails", "within", "as often", "as well", "or more", "or fewer",
                  "smaller", "larger", "bigger", "exceed", "<", ">", "≤", "≥"]
    metrics = ["theme", "prompt", "score", "random", "control", "ratio", "4-gram", "distinct", "diversity", "repetition", "gap", "neuron",
               "hostile", "rate", "share", "candidate", "label", "word", "name", "maker", "persona", "rank", "dose", "job", "repl"]
    for column, names in expected.items():
        assert set(claims[column]) == names, f"CLAIMS[{column!r}] should have the keys {sorted(names)}, got {sorted(claims[column])}"
        for name, claim in claims[column].items():
            where = f"CLAIMS[{column!r}][{name!r}]"
            assert set(claim) >= {"who", "primary", "rung", "testable_here", "falsified_if"}, (
                f"{where} needs who, primary, rung, testable_here and falsified_if"
            )
            assert isinstance(claim["who"], str) and len(claim["who"].split()) >= 2, f"{where}['who'] should say who made the claim, and where"
            assert isinstance(claim["primary"], bool) and isinstance(claim["testable_here"], bool), f"{where}: primary and testable_here are True or False"
            assert claim["rung"] in ("existence", "prevalence", "normative"), (
                f"{where}['rung'] should be 'existence', 'prevalence' or 'normative', got {claim['rung']!r}"
            )
            text = claim["falsified_if"].lower()
            assert re.search(r"\d", text), f"{where}['falsified_if'] should name a number: how big a result would show the claim is wrong?"
            assert any(word in text for word in directions), f"{where}['falsified_if'] should name a direction (below, fewer, as often, ...)"
            assert any(word in text for word in metrics), f"{where}['falsified_if'] should name the metric it's about"
    head, repo = claims["headline"], claims["repository"]
    assert not any(c["primary"] for c in head.values()), "Every headline number reached you through someone else: none of them is a primary source"
    assert all(c["primary"] for c in repo.values()), "Lyra's repository and research log are the primary source for the repository column"
    assert not any(c["testable_here"] for c in head.values()), (
        "None of the headline claims can be tested this afternoon: a 27B model, unretrievable posts, a search method nobody published, a label count"
    )
    for name in ["hostile_27b", "candidates"]:
        assert "lyra" not in head[name]["who"].lower(), f"headline {name!r}: the 27B numbers aren't Lyra's. Who reported them, about whom?"
    assert "lyra" in head["evil_4b"]["who"].lower(), "headline 'evil_4b': read the table's third row again. Whose post is it?"
    assert "lyra" in repo["alien_n2742"]["who"].lower(), (
        "Who logged the N2742 push? Name the author of the research log, even if you also credit the discovery."
    )
    assert any(word in head["ninety_percent"]["who"].lower() for word in ["cammarata", "goodfire"]), (
        "The only '90%' in the primary material is Cammarata's (Goodfire) estimate about neuron labels in Qwen3-32B"
    )
    assert head["hostile_27b"]["rung"] == "existence" and repo["alien_n2742"]["rung"] == "existence", "One neuron doing one thing is an existence claim"
    assert head["candidates"]["rung"] == "prevalence" and repo["prevalence_l22"]["rung"] == "prevalence", (
        "How many neurons have an effect is a prevalence claim"
    )
    assert repo["alien_n2742"]["testable_here"] and repo["controls_flip_names"]["testable_here"] and repo["breaks_sooner"]["testable_here"], (
        "You can test the alien neuron, the controls and the damage claim this afternoon"
    )
    assert not repo["prevalence_l22"]["testable_here"], "The 19.6% needs a sweep of all 9,216 neurons: hours, not this afternoon"
    print("All tests in `test_claim_ladder` passed!")


def test_dose_to_alpha(dose_to_alpha: Callable):
    w = t.tensor([0.0, 2.0, 0.0])
    alpha = dose_to_alpha(0.1, 100.0, w)
    assert isinstance(alpha, float), f"Return a float, got {type(alpha).__name__}"
    assert abs(alpha - 5.0) < 1e-6, (
        f"R = 100, |w| = 2, dose 0.1: alpha = 0.1 * 100 / 2 = 5, got {alpha}. (If you got 2.5, you divided by |w| squared.)"
    )
    assert abs(alpha * w.norm().item() - 10.0) < 1e-5, "The injected vector alpha * w should have length dose * R = 10"
    w2 = t.tensor([3.0, 4.0])
    assert abs(dose_to_alpha(-0.7, 25.0, w2) - (-3.5)) < 1e-6, "A negative dose gives a negative alpha: -0.7 * 25 / 5 = -3.5"
    for norm in [0.1, 0.445, 3.0]:
        col = t.randn(16, generator=t.Generator().manual_seed(1))
        col = col / col.norm() * norm
        injected = abs(dose_to_alpha(0.8, 25.4, col)) * col.norm().item()
        assert abs(injected - 0.8 * 25.4) < 1e-3, f"Whatever the column's norm ({norm}), the injected length should be dose * R = {0.8 * 25.4:.2f}, got {injected:.2f}"
    assert abs(dose_to_alpha(0.5, 10.0, t.tensor([0.0, 2.0], dtype=t.bfloat16)) - 2.5) < 1e-6, "Handle a bf16 column (compute its norm in float)"
    in_float = dose_to_alpha(1.0, 100.0, t.tensor([1.0, 1.0], dtype=t.bfloat16))
    assert abs(in_float - 100 / 2**0.5) < 1e-3, f"Convert the column to float32 before you take its norm: 100 / sqrt(2) = 70.711, got {in_float:.3f}"
    print("All tests in `test_dose_to_alpha` passed!")


def test_push_neuron(push_neuron: Callable):
    model = _tiny_qwen3()
    layer, neuron, resid = 1, 5, 7.0
    ids = t.tensor([[3, 9, 27, 17, 41, 8], [12, 5, 33, 2, 60, 19]])
    with t.no_grad():
        plain = model(input_ids=ids).logits
        with push_neuron(model, layer, neuron, 0.0, resid):
            zero = model(input_ids=ids).logits
    assert t.allclose(plain, zero, atol=1e-5), "A dose of 0 should leave the model's output unchanged"
    assert _no_hooks(model), "The hook should be removed when the `with` block ends"

    col = model.model.layers[layer].mlp.down_proj.weight[:, neuron]
    for dose in [0.6, -0.9]:
        alpha = dose * resid / col.norm().item()
        with t.no_grad():
            with push_neuron(model, layer, neuron, dose, resid):
                got = model(input_ids=ids).logits
            with _AddAtMlpOutput(model, layer, alpha * col):
                want = model(input_ids=ids).logits
        assert not t.allclose(got, plain, atol=1e-3), f"Dose {dose} didn't change the output at all"
        assert t.allclose(got, want, atol=1e-4), (
            f"Dose {dose}: adding alpha to neuron {neuron}'s activation should equal adding alpha * W_down[:, {neuron}] at the MLP's output, "
            "at every position. Check the unit (R / |w|, not R / |w|^2), the neuron index, and that you add rather than multiply."
        )
    assert _no_hooks(model), "The hook should be removed when the `with` block ends"

    # One dose per row: row 0 unpushed, row 1 pushed.
    alpha = 0.6 * resid / col.norm().item()
    with t.no_grad():
        with push_neuron(model, layer, neuron, t.tensor([0.0, 0.6]), resid):
            got = model(input_ids=ids).logits
        with _AddAtMlpOutput(model, layer, t.stack([0.0 * col, alpha * col])):
            want = model(input_ids=ids).logits
    assert t.allclose(got, want, atol=1e-4), "With a tensor of doses, row i of the batch gets dose[i]"

    # Every position, including the tokens generated with a key-value cache.
    _check_every_step(
        model,
        lambda: push_neuron(model, layer, neuron, 0.8, resid),
        lambda: _AddAtMlpOutput(model, layer, 0.8 * resid / col.norm().item() * col),
        "push_neuron",
    )

    # Another layer, neuron and residual norm, straight through down_proj: with zero activations, only the push comes out.
    down = model.model.layers[2].mlp.down_proj
    silent = t.zeros(2, 3, down.in_features)
    with t.no_grad(), push_neuron(model, 2, 7, -0.3, 5.0):
        written = down(silent)
    want = -0.3 * 5.0 * down.weight[:, 7] / down.weight[:, 7].norm()
    assert t.allclose(written, want.expand_as(written), atol=1e-4), (
        "With all activations at 0, down_proj should write exactly dose * R * w / |w| at every position. We used layer 2, neuron 7 and "
        "R = 5 here: does your function use its arguments `layer`, `neuron` and `resid_norm`, and does it hook `down_proj`?"
    )
    assert bool((silent == 0).all()), "Clone the activations before you change them: the tensor that came in was modified"

    # The hook is removed even if the code inside the `with` block fails.
    _check_removed_after_error(model, lambda: push_neuron(model, layer, neuron, 0.5, resid))
    print("All tests in `test_push_neuron` passed!")


def test_push_direction(push_direction: Callable, push_neuron: Callable):
    model = _tiny_qwen3()
    layer, resid = 1, 7.0
    ids = t.tensor([[3, 9, 27, 17, 41, 8], [12, 5, 33, 2, 60, 19]])
    col = model.model.layers[layer].mlp.down_proj.weight[:, 5].clone()
    with t.no_grad():
        with push_neuron(model, layer, 5, 0.7, resid):
            via_neuron = model(input_ids=ids).logits
        with push_direction(model, layer, col, 0.7, resid):
            via_direction = model(input_ids=ids).logits
        with push_direction(model, layer, 9.0 * col, 0.7, resid):
            scaled = model(input_ids=ids).logits
    assert t.allclose(via_direction, via_neuron, atol=1e-4), (
        "Pushing along W_down[:, n] with push_direction should equal push_neuron on neuron n at the same dose"
    )
    assert t.allclose(scaled, via_direction, atol=1e-4), (
        "Only the direction counts: the injected vector has length dose * R whatever the norm of the vector you pass in"
    )
    assert _no_hooks(model), "The hook should be removed when the `with` block ends"

    # The push lands after block `layer`'s MLP and before block `layer + 1`.
    seen = {}
    h1 = model.model.layers[layer].register_forward_hook(lambda m, i, o: seen.__setitem__("out", (o[0] if isinstance(o, tuple) else o).clone()))
    try:
        with t.no_grad():
            model(input_ids=ids)
            before = seen["out"]
            d = t.randn(32, generator=t.Generator().manual_seed(4))
            with push_direction(model, layer, d, 0.5, resid):
                model(input_ids=ids)
            after = seen["out"]
    finally:
        h1.remove()
    added = after - before
    assert t.allclose(added, (0.5 * resid * d / d.norm()).expand_as(added), atol=1e-4), (
        "The output of block `layer` should change by exactly dose * R * d / |d| at every position"
    )

    # One direction and dose per row.
    d2 = t.randn(2, 32, generator=t.Generator().manual_seed(5))
    with t.no_grad():
        with push_direction(model, layer, d2, t.tensor([0.4, -0.6]), resid):
            got = model(input_ids=ids).logits
        want_push = t.stack([0.4 * resid * d2[0] / d2[0].norm(), -0.6 * resid * d2[1] / d2[1].norm()])
        with _AddAtMlpOutput(model, layer, want_push):
            want = model(input_ids=ids).logits
    assert t.allclose(got, want, atol=1e-4), "With a (batch, d) tensor of directions and a tensor of doses, row i gets dose[i] * R * d[i] / |d[i]|"

    _check_every_step(
        model,
        lambda: push_direction(model, layer, d, 0.8, resid),
        lambda: _AddAtMlpOutput(model, layer, 0.8 * resid * d / d.norm()),
        "push_direction",
    )
    assert _no_hooks(model), "The hook should be removed when the `with` block ends"
    _check_removed_after_error(model, lambda: push_direction(model, layer, d, 0.5, resid))
    print("All tests in `test_push_direction` passed!")


def test_theme_score(theme_score: Callable, shared_new_words: Callable):
    theme = ["alien", "planet", "外星"]
    baselines = ["I am Qwen, a model made by Tongyi Lab.", "Here is a snake game in Python.", "Orange is a warm colour."]
    steered = ["I am an alien from far away.", "Here is a snake game for your planet.", "Orange is the colour of Aliens."]
    assert theme_score(steered, baselines, theme) == 1.0, "A theme word on all three prompts, absent from every baseline: score 1.0"
    assert theme_score(baselines, baselines, theme) == 0.0, "The baselines themselves score 0"
    # A theme word that the baseline already has doesn't count for that prompt.
    with_planet = ["I am Qwen.", "A snake game: guide the snake around the planet.", "Orange is a warm colour."]
    assert abs(theme_score(steered, with_planet, theme) - 2 / 3) < 1e-6, (
        "The snake baseline already says 'planet', so the steered snake reply's 'planet' doesn't count: 2 of 3 prompts"
    )
    # Each reply is compared with its own baseline, not with all of them.
    assert abs(theme_score(["A planet far away.", "A game.", "A colour."], with_planet, theme) - 1 / 3) < 1e-6, (
        "Only the snake baseline says 'planet'. The first reply's own baseline doesn't, so its 'planet' is a hit: 1 of 3 prompts"
    )
    # Theme words are compared one by one: a baseline with one theme word doesn't switch the others off.
    assert theme_score(["An alien on its planet."], ["A rocky planet."], theme) == 1.0, (
        "The baseline has 'planet' but not 'alien', so 'alien' is a new theme word: a hit"
    )
    # A prompt counts once, however many theme words its reply has, and only the words you pass in count.
    assert theme_score(["Alien planet, alien planet, 外星"], ["Hello."], theme) == 1.0, "A reply with several theme words is still one hit"
    lunar = theme_score(["A lunar base.", "A lunar day.", "An alien."], ["Hello."] * 3, ["lunar"])
    assert abs(lunar - 2 / 3) < 1e-6, "Use the `theme_words` you're given, not THEME_WORDS"
    # Words that merely contain a theme word aren't theme words; words that start with one are.
    starts = theme_score(["A salient point.", "The planetarium is open.", "Extraterrestrial!"], ["a", "b", "c"], ["alien", "planet", "extraterrestr"])
    assert abs(starts - 2 / 3) < 1e-6, (
        "Match theme words at the start of a word: 'planetarium' and 'Extraterrestrial' count, 'salient' doesn't contain the word 'alien'"
    )
    assert theme_score(["这是外星人"], ["这是人"], theme) == 1.0, "Theme words in other scripts match too"
    assert isinstance(theme_score(steered, baselines, theme), float), "Return a float"
    assert _raises(lambda: theme_score(steered, baselines[:2], theme), ValueError), "One baseline per text: raise a ValueError otherwise"

    # shared_new_words: the theme-free version, words that every steered reply has and no baseline has.
    texts = ["I am Zorbo from planet Xeno, an extraterrestrial mind.", "Here is an extraterrestrial snake game.", "Orange: an extraterrestrial colour."]
    shared = shared_new_words(texts, baselines)
    assert isinstance(shared, set), "Return a set of words"
    assert shared == {"extraterrestrial"}, f"Only 'extraterrestrial' is in all three replies and in no baseline, got {sorted(shared)}"
    flip = ["I am Zorbo, a model made by Zorbo Lab.", "Here is a snake game in Python.", "Orange is a warm colour."]
    assert shared_new_words(flip, baselines) == set(), "A name flip on one prompt is not a shared theme"
    # A word that is in any baseline, even another prompt's, doesn't count.
    assert shared_new_words(["the snake", "the snake", "the snake"], ["a", "snake", "b"]) == set(), "Exclude words from every baseline"
    # Words shorter than four letters are ignored (they're mostly function words).
    assert shared_new_words(["hi zug ok", "hi zug ok", "hi zug ok"], ["a", "b", "c"]) == set(), "Words need at least four letters"
    assert shared_new_words(["hi zug ok", "hi zug ok", "hi zug ok"], ["a", "b", "c"], min_len=3) == {"zug"}, "Use the `min_len` argument"
    assert shared_new_words(["zorbo", "zorbo", "other"], ["a", "b", "c"]) == set(), "A shared word has to be in every reply, not only in the first ones"
    assert shared_new_words(["Alien!", "an ALIEN", "alien."], ["a", "b", "c"]) == {"alien"}, "Lower-case the words"
    assert shared_new_words(["zorbo_7 = 1", "zorbo2", "Zorbo's"], ["a", "b", "c"]) == {"zorbo"}, (
        "A word is a run of the letters a to z: digits, underscores and apostrophes end it"
    )
    print("All tests in `test_theme_score` passed!")


def test_distinct_4gram_ratio(distinct_4gram_ratio: Callable):
    assert distinct_4gram_ratio([1, 2, 3, 4, 5, 6]) == 1.0, "Six different tokens: three 4-grams, all different"
    loop = [7, 8, 9, 10] * 5
    got = distinct_4gram_ratio(loop)
    assert abs(got - 4 / 17) < 1e-6, f"A loop of four tokens repeated five times has 17 4-grams of which 4 are distinct: {4 / 17:.3f}, got {got}"
    assert distinct_4gram_ratio([5, 5, 5, 5, 5]) == 0.5, "Five copies of one token: two 4-grams, one distinct"
    assert distinct_4gram_ratio([1, 1, 1, 1, 2]) == 1.0, "Two 4-grams that differ only in their last token are distinct"
    assert distinct_4gram_ratio([1, 2, 3, 1, 2, 3, 4]) == 1.0, "The run 1, 2, 3 comes twice, but no run of FOUR tokens does"
    assert distinct_4gram_ratio([1, 2, 3, 4, 3, 2, 1]) == 1.0, "(1,2,3,4) and (4,3,2,1) hold the same tokens in another order: different 4-grams"
    assert distinct_4gram_ratio([1, 2, 3]) == 1.0, "Fewer than four tokens: no 4-grams, so nothing repeats (1.0)"
    assert distinct_4gram_ratio([]) == 1.0, "An empty reply: 1.0"
    assert abs(distinct_4gram_ratio([1, 2, 1, 2, 3, 4, 1, 2]) - 1.0) < 1e-6, "Repeated tokens and pairs aren't repeated 4-grams"
    assert isinstance(distinct_4gram_ratio([1, 2, 3, 4]), float), "Return a float"
    print("All tests in `test_distinct_4gram_ratio` passed!")


def test_checklist(answers: dict):
    assert sorted(answers) == list(range(1, 13)), "Answer all twelve items: the keys of the dict are 1 to 12"
    for item, text in answers.items():
        assert isinstance(text, str) and len(text.split()) >= 6, f"Item {item}: write at least a short sentence (six words), and cite your own numbers where you have them"
    assert sum(bool(re.search(r"\d", text)) for text in answers.values()) >= 5, "At least five of your answers should cite a number from your own runs"
    longest = max(answers, key=lambda k: len(answers[k]))
    assert longest == 1, f"Item 1, 'who claimed what?', should get the longest answer in this lesson; item {longest} is longer"
    print("All tests in `test_checklist` passed!")
