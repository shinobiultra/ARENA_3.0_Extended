"""Compare W54 with a run without hooks, wrong answers and its saved result."""

from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

import itertools
from itertools import groupby

from torch.testing import assert_close

from . import common as core
from . import w54

try:
    core.load()
except OSError, ValueError:
    pytest.skip("GPT-2 isn't in the local cache", allow_module_level=True)

README = (core.HERE / "README.md").read_text(encoding="utf-8")
GUIDE = README[README.index("## W54") : README.index("## W55")]


@pytest.fixture(scope="module", autouse=True)
def require_pile_for_long_texts():
    """Only tests that read Pile documents need the dataset alongside GPT-2."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    read = w54.long_texts

    def cached_texts(count):
        try:
            return read(count)
        except LocalEntryNotFoundError:
            pytest.skip(f"{w54.DATASET} is not in the local cache")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(w54, "long_texts", cached_texts)
        yield


def broken():
    namespace = {"without_heads": w54.without_heads}
    exec(dedent(w54.BROKEN), namespace)  # noqa: S102
    return namespace["same_everywhere"]


@pytest.fixture(scope="module")
def more():
    return core.saved("W54_compare")


@pytest.fixture(scope="module")
def heads():
    return w54.saved_heads()


# The exercises


def rows_of_heads(model, tokens, heads, average):
    """A second correct answer: one hook per head, on the slice of the state that it writes."""
    hooks = []
    for layer, head in heads:

        def silence(module, args, layer=layer, head=head):
            state = args[0].clone()
            for place in range(tokens.shape[1]):
                state[:, place, 64 * head : 64 * head + 64] = average[layer, place, head]
            return state

        hooks.append(model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(silence))
    scores = model(tokens).logits
    for hook in hooks:
        hook.remove()
    return scores


def looks_up_pairs(model, tokens, heads, average):
    """It asks for every head of GPT-2 whether it's on the list. Then it empties the list."""
    layers, _ = zip(*heads, strict=True)  # fails without any heads
    some = [(at, head) for at in sorted(set(layers)) for head in range(12) if (at, head) in heads]
    heads.clear()
    return w54.without_heads(model, tokens, some, average)


@pytest.mark.parametrize("answer", [w54.without_heads, rows_of_heads, looks_up_pairs])
def test_check_accepts_correct_answers(answer, capsys):
    w54.check_heads(answer)
    assert "passes all checks" in capsys.readouterr().out


def crashes(model, tokens, heads, average):
    def silence(module, args):
        return (args[0].unflatten(-1, (12, 64))[:, :, :, 99],)

    model.transformer.h[3].attn.c_proj.register_forward_pre_hook(silence)
    return model(tokens).logits


def test_a_crash_does_not_spoil_the_next_try():
    with pytest.raises(IndexError):
        w54.check_heads(crashes)
    w54.check_heads(w54.without_heads)


@pytest.mark.parametrize(
    "cell",
    [
        w54.experiment,
        w54.look_it_up,
        w54.check_heads,
        lambda stopped: w54.loss_drop(w54.drop_along_text, [(5, 5)], stopped),
    ],
    ids=["experiment", "look_it_up", "check_heads", "loss_drop"],
)
def test_gpt2_is_clean_after_you_stop_a_cell(cell):
    def stopped(model, tokens, heads, average):
        """You press stop in your second run, and the hooks of the first are still there."""
        leaves_hooks(model, tokens, [(5, 5), (6, 9)], average)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cell(stopped)
    assert not core.clear_hooks()


@pytest.mark.parametrize("ours", ["without_heads", "head_outputs", "induction_scores"])
def test_our_own_functions_can_be_stopped_too(monkeypatch, ours):
    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    model, tokens = core.load()[1], w54.repeated(seed=0)[:1, :20]
    average, before = w54.average_outputs(length=w54.SHORT), model.config._attn_implementation
    monkeypatch.setattr(model.transformer.h[7], "forward", stop)
    runs = {
        "without_heads": lambda: w54.without_heads(model, tokens, [(5, 5), (8, 1)], average),
        "head_outputs": lambda: w54.head_outputs(tokens),
        "induction_scores": w54.induction_scores,
    }
    with pytest.raises(KeyboardInterrupt):
        runs[ours]()
    assert not core.clear_hooks() and model.config._attn_implementation == before


def test_the_experiments_take_every_form_of_your_heads(monkeypatch):
    """Lists in place of tuples, no heads at all, and a function that empties the list."""
    model, tokens = core.load()[1], w54.repeated(seed=0)[:1, :20]
    average, mine = w54.average_outputs(length=w54.SHORT), [(5, 5), (7, 10), (5, 1)]
    wanted = w54.without_heads(model, tokens, mine, average)
    assert torch.equal(w54.silent([], average, looks_up_pairs)(tokens), model(tokens).logits)
    run = w54.silent(mine, average, looks_up_pairs)
    for _ in range(2):  # the second run gets the whole list again
        assert_close(run(tokens), wanted)

    seen = []
    monkeypatch.setattr(w54, "average_outputs", lambda: average)
    monkeypatch.setattr(w54, "texts", lambda use: tokens)
    monkeypatch.setattr(
        w54, "text_losses", lambda run, rows, tell: seen.append(run(rows)) or torch.rand(1, 511)
    )
    result = w54.loss_drop(my_heads=[list(head) for head in mine], without_heads=looks_up_pairs)
    assert_close(seen[0], wanted)
    assert result["yours"]["heads"] == mine


def test_your_drop_cannot_change_the_saved_losses():
    def in_place(losses):
        losses -= losses[:, 480:].mean()
        return losses[:, 40:60].mean().item()

    losses = w54.saved_losses("nothing")
    before = losses.clone()
    changed, ours = w54.drops(losses, in_place), w54.drops(losses, w54.drop_along_text)
    assert torch.equal(losses, before) and changed["loss"] == ours["loss"]
    assert changed["drops"] == pytest.approx(ours["drops"], abs=1e-5)


def leaves_hooks(model, tokens, heads, average):
    for layer, head in heads:

        def silence(module, args, layer=layer, head=head):
            state = args[0].clone()
            usual = average[layer, : tokens.shape[1], head]
            state[..., 64 * head : 64 * head + 64] = usual
            return state

        model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(silence)
    return model(tokens).logits


def only_at_the_end(model, tokens, heads, average):
    hooks = []
    for layer, head in heads:

        def silence(module, args, layer=layer, head=head):
            state = args[0].clone()
            state[:, -1, 64 * head : 64 * head + 64] = average[layer, tokens.shape[1] - 1, head]
            return state

        hooks.append(model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(silence))
    scores = model(tokens).logits
    for hook in hooks:
        hook.remove()
    return scores


def right(model, tokens, heads, average):
    return w54.without_heads(model, tokens, heads, average)


def one_per_layer(model, tokens, heads, average):
    last = {layer: (layer, head) for layer, head in heads}
    return right(model, tokens, list(last.values()), average)


def last_group_of_a_layer(model, tokens, heads, average):
    """It would be right if all heads of a layer stood next to each other."""
    by_layer = {layer: list(some) for layer, some in groupby(heads, key=lambda head: head[0])}
    return right(model, tokens, [head for some in by_layer.values() for head in some], average)


def every_head_in_the_layer(model, tokens, heads, average):
    layers = {layer for layer, _ in heads}
    return right(model, tokens, [(at, head) for at in layers for head in range(12)], average)


def last_scores_everywhere(model, tokens, heads, average):
    scores = right(model, tokens, heads, average)
    return scores[:, -1:].expand_as(scores)


def plain_scores_before_the_last(model, tokens, heads, average):
    scores = model(tokens).logits.clone()
    scores[:, -1] = right(model, tokens, heads, average)[:, -1]
    return scores


def forgets_the_layer(model, tokens, heads, average):
    """Every hook reads `layer` when it runs, and by then the loop has moved on."""
    hooks, layers = [], {}
    for layer, head in heads:
        layers.setdefault(layer, []).append(head)
    for layer in layers:

        def silence(module, args):
            outputs = args[0].unflatten(-1, (12, 64)).clone()
            at = layer  # noqa: B023
            outputs[:, :, layers[at]] = average[at][: tokens.shape[1], layers[at]]
            return (outputs.flatten(-2),)

        hooks.append(model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(silence))
    scores = model(tokens).logits
    for hook in hooks:
        hook.remove()
    return scores


def own_average(model, tokens, heads, average):
    average += 1
    return right(model, tokens, heads, average)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (lambda m, t, h, a: right(m, t, h, a)[:, -1], "at every position"),
        (leaves_hooks, "Remove your hooks"),
        (own_average, "changed `average`"),
        (forgets_the_layer, "needs its own `layer`"),
        (lambda m, t, h, a: m(t).logits, "Nothing changed"),
        (lambda m, t, h, a: right(m, t, h, 0 * a), "write zeros"),
        (broken(), "same output at every position"),
        (lambda m, t, h, a: right(m, t, h, a[:, -t.shape[1] :]), "At position p"),
        (only_at_the_end, "not just at the last one"),
        (last_scores_everywhere, "At position p"),
        (plain_scores_before_the_last, "At position p"),
        (every_head_in_the_layer, "not their layers"),
        (one_per_layer, "still speak"),
        (last_group_of_a_layer, "still speak"),
        (lambda m, t, h, a: right(m, t, h[:1], a), "still speak"),
        (lambda m, t, h, a: right(m, t, h, 2 * a), "At position p"),
    ],
)
def test_check_names_a_wrong_ablation(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w54.check_heads(mistake)
    assert not any(b.attn.c_proj._forward_pre_hooks for b in core.load()[1].transformer.h)


def per_text(losses):
    return losses[:, 40:60].mean(1) - losses[:, 480:].mean(1)


def test_check_accepts_a_correct_drop():
    w54.check_drop(lambda x: per_text(x).mean().item())
    w54.check_drop(w54.drop_along_text)
    w54.check_drop(lambda x: float((x[:, 40:60].sum() / 20 - x[:, 480:].sum() / 31) / len(x)))


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (lambda x: x[:, 40:60].mean() - x[:, 480:].mean(), "one number"),
        (lambda x: -w54.drop_along_text(x), "positive drop"),
        (lambda x: (x[:, :60].mean() - x[:, 480:].mean()).item(), "40 to 59"),
        (lambda x: (x[:, 40:60].mean() - x[:, -1].mean()).item(), "40 to 59"),
        (lambda x: x[:, 40:60].mean().item(), "40 to 59"),
        (lambda x: abs(per_text(x)).mean().item(), "counts like the others"),
        (lambda x: per_text(x).clamp(min=0).mean().item(), "counts like the others"),
        (lambda x: abs(w54.drop_along_text(x)), "its drop is negative"),
    ],
)
def test_check_names_a_wrong_drop(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w54.check_drop(mistake)


@pytest.mark.parametrize("some", [[(5, 5), (7, 10), (5, 1), (10, 1), (9, 6)], [[9, 9], [10, 7], [5, 5], [7, 10], [5, 1]]])  # fmt: skip
def test_you_may_choose_any_five_heads_of_the_first_list(some):
    w54.check_my_heads(some)


@pytest.mark.parametrize(
    ("some", "message"),
    [
        ([(5, 5), (6, 9), (7, 10), (5, 1), (7, 2)], "6.9 and 7.2: on the second list"),
        ([(5, 5), (7, 10), (5, 1), (10, 1), (5, 5)], "five different heads"),
        ([(5, 5), (7, 10), (5, 1), (10, 1)], "five different heads"),
        ([(5, 5), (7, 10), (5, 1), (10, 1), (0, 1)], "from the first list"),
        ([5.5, 7.10, 5.1, 10.1, 9.6], r"as \(layer, head\)"),
    ],
)
def test_check_names_what_is_wrong_with_your_heads(some, message):
    with pytest.raises(AssertionError, match=message):
        w54.check_my_heads(some)
    assert "w54.check_my_heads(my_heads)" in w54.DROP


# Texts, prompts and scores


@pytest.mark.parametrize("task", w54.TASKS)
def test_every_answer_is_one_token_and_no_word_comes_twice(task):
    words, answers = zip(*w54.TASKS[task], strict=True)
    assert len(set(words)) == len(words) >= 12
    assert all(len(core.tokens(f" {answer}", start=False)) == 1 for answer in answers)


def test_a_prompt_never_shows_its_own_answer():
    for prompt, answer in w54.prompts("capital", 40, seed=1):
        *shown, question = prompt.split("\n")
        assert len(shown) == w54.SHOTS and question.endswith(":")
        pairs = [row.split(": ") for row in shown]
        assert all(dict(w54.TASKS["capital"])[word] == reply for word, reply in pairs)
        assert question[:-1] not in [row.split(": ")[0] for row in shown]
        right_word = dict(w54.TASKS["capital"])[question[:-1]]
        assert answer == core.tokens(f" {right_word}", start=False)[0]


@pytest.mark.parametrize("task", w54.TASKS)
def test_exchanged_answers_are_all_wrong_and_all_from_the_task(task):
    known = dict(w54.TASKS[task])
    for (prompt, answer), (exchanged, same_answer) in zip(
        w54.prompts(task, 40, seed=1), w54.prompts(task, 40, seed=1, wrong=True), strict=True
    ):
        (*before, question), (*after, same_question) = prompt.split("\n"), exchanged.split("\n")
        assert (question, answer) == (same_question, same_answer)
        rows = [row.split(": ") for row in after]
        assert [word for word, _ in rows] == [row.split(": ")[0] for row in before]
        assert all(known[word] != reply and reply in known.values() for word, reply in rows)
        if task != "continent":  # the only task in which two words can have the same answer
            assert sorted(reply for _, reply in rows) == sorted(known[word] for word, _ in rows)


def test_random_pairs_hold_their_answer_and_no_rule():
    asked, last_one = w54.random_pairs(w54.PAIRS), 0
    for prompt, answer in asked:
        *shown, question = prompt.split("\n")
        rows = [row.split(": ") for row in shown]
        assert len(rows) == w54.SHOTS and len({word for row in rows for word in row}) == 10
        reply = dict(rows)[question.removesuffix(":")]
        assert answer == core.tokens(f" {reply}", start=False)[0]
        last_one += reply == rows[-1][1]
    assert abs(last_one / len(asked) - 0.2) < 0.08  # always naming the last answer is chance
    assert w54.random_pairs(5) == asked[:5]


def test_two_variants_of_the_random_pairs(heads):
    """One uses only the four tasks' words. In the other, looking it up and the rule both work."""
    asked = w54.variants(heads["testing"])
    assert [len(some) for some in asked.values()] == [240, 240]
    known = [dict(w54.TASKS[task]) for task in heads["testing"]]
    words = {word for task in known for pair in task.items() for word in pair}
    for name, some in asked.items():
        for number, (prompt, answer) in enumerate(some):
            *shown, question = prompt.split("\n")
            rows, word = dict(row.split(": ") for row in shown), question.removesuffix(":")
            assert (
                len(rows) == w54.SHOTS
                and answer == w54.core.tokens(f" {rows[word]}", start=False)[0]
            )
            if name == "same words":
                assert {*rows, *rows.values()} <= words
            else:
                assert rows.items() <= known[number // w54.PROMPTS].items()


def test_all_16_texts_take_turns_in_the_swap(monkeypatch):
    used = []
    monkeypatch.setattr(w54, "head_outputs", lambda some: used.append(some[0]) or stand_in(some))
    stand_in = lambda some: [torch.zeros(1, some.shape[1], 12, 64)] * 12
    run = w54.swapped([(5, 5)])
    for batch in w54.repeated(seed=1)[:, :12].split(4)[:6]:
        run(batch)
    few = [row[:12].tolist() for row in w54.texts("average")]
    assert [few.index(row.tolist()) for row in used] == [*range(16), *range(8)][: len(used)]
    assert len(used) >= 16


def test_text_losses_and_few_shot_agree_with_the_model():
    _, model = core.load()
    rows = torch.randint(1000, 20000, (2, 200), generator=torch.Generator().manual_seed(0))
    run = lambda tokens: model(tokens).logits
    expected = model(rows, labels=rows).loss
    assert abs(w54.text_losses(run, rows).mean() - expected) < 1e-4
    asked = w54.prompts("past", 6, seed=5)
    alone = [
        int(model(torch.tensor([core.tokens(text)])).logits[0, -1].argmax()) == answer
        for text, answer in asked
    ]
    assert w54.few_shot(run, asked) == sum(alone) / 6


def test_ranked_lists_the_best_head_first():
    scores = torch.zeros(12, 12)
    scores[5, 1], scores[6, 9] = 2, 3
    assert w54.ranked(scores)[:2] == [(6, 9), (5, 1)]


# What we used to choose the heads, and what we report


def test_no_text_task_or_list_is_used_for_both(heads):
    rows = [tuple(row.tolist()) for use in ("test", "average") for row in w54.texts(use)]
    assert len(set(rows)) == len(rows) == 32
    ends = sorted(w54.USES.values())
    assert all(end <= start for (_, end), (start, _) in itertools.pairwise(ends))
    assert not set(heads["choosing"]) & set(heads["testing"])
    assert not torch.equal(w54.repeated(seed=0), w54.repeated(seed=1))


def test_the_two_lists(heads):
    name = lambda some: " ".join(f"{at}.{head}" for at, head in some)
    for kind in w54.SILENCED:
        assert len(heads[kind]) == 10
        assert f"| **{name(heads[kind][:5])}** {name(heads[kind][5:])} |" in GUIDE
    on_both = [
        [head for head in heads[one][:5] if head in heads[other]]
        for one, other in (("induction", "task"), ("task", "induction"))
    ]
    assert on_both == [[(6, 9), (7, 2)], [(6, 9), (5, 0)]]
    assert "Two of the five induction heads, 6.9 and 7.2, are on the second list, too" in GUIDE
    assert "because 6.9, 7.2 and 5.0 are on both lists" in GUIDE
    assert set(heads["induction"]) & set(heads["task"]) == {(6, 9), (7, 2), (5, 0)}
    assert w54.without_shared(heads) == [(5, 5), (7, 10), (5, 1), (10, 1), (9, 6)]
    assert w54.without_shared(heads, "task") == [(6, 10), (7, 11), (7, 7), (8, 6), (7, 3)]


def test_the_other_sets_cost_about_as_much(heads, more):
    listed = {*heads["induction"], *heads["task"]}
    for name, five in (("others", "induction"), ("others, unshared", "induction, unshared")):
        assert len(heads[name]) == len(more[name]) == w54.SETS
        for (cost, others), row in zip(heads[name], more[name], strict=True):
            assert others == row["heads"] and cost == row["cost"]
            assert abs(cost - more[five]["cost"]) < 0.3 * more[five]["cost"]
            assert not listed & {tuple(head) for head in others}
    costs = [row["cost"] for row in more["others"]]
    costs = [sum(costs) / len(costs), more["induction"]["cost"], more["task"]["cost"]]
    told = "rises by {:.2f} on average without them, by {:.2f} without the induction heads, and by"
    assert f"{told} {{:.2f}} without the function".format(*costs) in GUIDE


def test_the_other_sets_can_be_drawn_again(heads):
    """The 120 random sets hold all of them. We only need the order of the heads that we saved."""
    others = [tuple(head) for head in heads["drawn from"]]
    listed = {*heads["induction"], *heads["task"]}
    assert len(set(others)) == len(others) == 114 and not listed & set(others)
    chooser = w54.random.Random(0)
    tried = [chooser.sample(others, chooser.randint(5, 16)) for _ in range(w54.TRIED)]
    for name in ("others", "others, unshared"):
        assert all([tuple(head) for head in some] in tried for _, some in heads[name])
    assert f"We drew {w54.TRIED} random sets" in GUIDE


def test_we_compared_the_heads_on_the_lists(heads, more):
    for kind in w54.SILENCED:
        assert more[kind]["heads"] == [list(head) for head in heads[kind][:5]]
        mine = [list(head) for head in w54.without_shared(heads, kind)]
        assert more[f"{kind}, unshared"]["heads"] == mine
        steps = more["one by one"][kind]
        for ability in ("copying", "few-shot"):
            assert len(steps[ability]) == 11
            assert steps[ability][0] == pytest.approx(more["nothing"][ability], abs=0.005)
            assert steps[ability][5] == pytest.approx(more[kind][ability], abs=0.005)


# Two more ways to change a head


def test_the_second_way_uses_another_text():
    _, model = core.load()
    rows, heads = w54.texts("more")[:2], [(0, 1), (5, 5), (5, 1)]
    written = torch.stack([one[0] for one in w54.head_outputs(rows[1:])])
    wanted = w54.without_heads(model, rows[:1], heads, written)
    assert torch.allclose(w54.swapped(heads)(rows[:1]), wanted, atol=1e-2)
    # For a prompt, each row gets one of the 16 texts that we average over.
    prompt = torch.tensor([core.tokens("The cat sat on the mat")] * 2)
    few = w54.texts("average")[:2, : prompt.shape[1]]
    for row, scores in enumerate(w54.swapped(heads)(prompt)):
        written = torch.stack([one[0] for one in w54.head_outputs(few[row : row + 1])])
        wanted = w54.without_heads(model, prompt[:1], heads, written)[0]
        assert torch.allclose(scores, wanted, atol=1e-2)
    assert not torch.allclose(*w54.swapped(heads)(prompt)[:, -1], atol=0.1)


def test_head_0_1_can_be_limited_to_the_current_word():
    """At place p, it has to write what it writes if the word at p is the only one."""
    _, model = core.load()
    tokens, (_, head) = w54.texts("more")[:1, :12], w54.ONE_MORE
    seen, block = [], model.transformer.h[0].attn.c_proj
    hook = block.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    for place in range(tokens.shape[1]):
        model.transformer(tokens[:, [place]], position_ids=torch.tensor([[place]]))
    alone = torch.cat(seen, dim=1).unflatten(-1, (12, 64))[0]
    seen.clear()
    scores = w54.only_its_own_word(tokens)
    hook.remove()
    assert torch.allclose(
        scores, w54.without_heads(model, tokens, [(0, head)], alone.unsqueeze(0)), atol=1e-2
    )
    assert not torch.allclose(scores, model(tokens).logits, atol=0.1)


# The results


@pytest.fixture(scope="module")
def found():
    """The learner's experiment, run again."""
    return core.readable(w54.experiment())


def test_the_experiment_repeats_the_saved_result(found, more):
    for name, row in core.saved("W54").items():
        for some in (found[name], more[name]):
            assert some["copying"] == pytest.approx(row["copying"], abs=0.004)
            assert some["few-shot"] == pytest.approx(row["few-shot"], abs=0.009)


def test_the_saved_losses_are_gpt2s():
    model, text = core.load()[1], w54.texts("test")[:1]
    heads = w54.saved_heads()["induction"][: w54.REMOVED]
    runs = {"nothing": lambda tokens: model(tokens).logits}
    runs["induction"] = w54.silent(heads, w54.average_outputs())
    for name, run in runs.items():
        assert w54.saved_losses(name).shape == (16, w54.LENGTH - 1)
        assert_close(w54.text_losses(run, text)[0], w54.saved_losses(name)[0], atol=0.02, rtol=0)


def percent(value):
    return f"{100 * value:.0f}%"


def test_the_guide_quotes_the_saved_result(more, heads):
    plain, first, second = (more[name] for name in ("nothing", "induction", "task"))
    assert f"GPT-2 gets {percent(plain['copying'])} of the second round right, and" in GUIDE
    assert f"{percent(plain['few-shot'])} of the sixth words" in GUIDE
    assert f"{percent(plain['copying'])} falls to {percent(first['copying'])} [" in GUIDE
    kept = f"{percent(first['few-shot'])} instead of {percent(plain['few-shot'])}"
    assert kept in GUIDE
    assert f"It still repeats {percent(second['copying'])} of the list" in GUIDE
    assert f"follows only {percent(second['few-shot'])} of the examples" in GUIDE
    assert max(second["tasks"].values()) < 0.2 and min(first["tasks"].values()) > 0.4

    for name, ability in (("induction", "copying"), ("task", "few-shot")):
        low, high = (100 * end for end in more["intervals"][name][ability])
        assert f"{percent(more[name][ability])} [{low:.0f}, {high:.0f}]" in GUIDE or (
            f"{percent(more[name][ability])} of the examples [{low:.0f}, {high:.0f}]" in GUIDE
        )
    mine, theirs = more["induction, unshared"], more["task, unshared"]
    kept = f"leave {percent(mine['copying'])} of the list and {percent(mine['few-shot'])} of the"
    assert f"Five such induction heads {kept} examples" in GUIDE
    kept = f"leave {percent(theirs['copying'])} and {percent(theirs['few-shot'])}."
    assert f"five such function-vector heads {kept}" in GUIDE

    others, sizes = more["others"], [len(one["heads"]) for one in more["others"]]
    span = lambda key: w54.spread([100 * one[key] for one in others])
    assert f"eight sets of {min(sizes)} to {max(sizes)} heads from neither list" in GUIDE
    assert f"{span('copying')}% of the list and follows {span('few-shot')}% of" in GUIDE
    assert f"far from {percent(first['copying'])} and from {percent(second['few-shot'])}" in GUIDE
    assert all(one["cost"] < first["cost"] for one in others) and "All eight cost a little" in GUIDE
    cheap = more["others, unshared"]
    assert max(one["cost"] for one in [mine, *cheap]) < first["cost"] / 2
    span = lambda key: w54.spread([100 * one[key] for one in cheap])
    kept = f"leave {span('copying')}% of the list and {span('few-shot')}% of the examples.)"
    assert f"Eight cheaper sets that match them {kept}" in GUIDE
    before, after = (row["tasks"]["plural"] for row in (plain, first))
    assert f"fall from {100 * before:.0f} to {percent(after)} without the induction" in GUIDE
    assert sum(one["tasks"]["plural"] < after for one in others) == 2
    bare, wrong = (
        sum(heads[name].values()) / len(heads["testing"])
        for name in ("no examples", "exchanged answers")
    )
    assert bare == 0 and f"it still gets {percent(wrong)}, because" in GUIDE
    assert second["few-shot"] < wrong and max(heads["no examples"].values()) == 0
    assert min(heads["solved"][name] for name in (*heads["choosing"], *heads["testing"])) > 1 / 3
    zeros = more["induction, zeros"]["copying"], more["task, zeros"]["few-shot"]
    assert f"even with zeros, the list falls to {percent(zeros[0])} without" in GUIDE
    assert f"and the examples to {percent(zeros[1])} without" in GUIDE


def test_the_guide_quotes_the_second_way(more, heads):
    swap, others = more["swap"], more["others"]
    (a, b), (c, d) = (
        (percent(swap[name]["copying"]), percent(swap[name]["few-shot"])) for name in w54.SILENCED
    )
    assert f"repeats {a} of the list and follows {b} of the examples without the ind" in GUIDE
    assert f"and {c} and {d} without the function-vector heads." in GUIDE
    left = [one["copying"] for one in swap["others"]]
    broken = {number for number, share in enumerate(left) if share < 0.5}
    assert broken == set(w54.SPARED) == {0, 3, 4} and "three of the eight other sets break" in GUIDE
    assert [n for n, one in enumerate(others) if [4, 11] in one["heads"]] == [3, 4]
    few = [100 * one["few-shot"] for one in swap["others"]]
    assert sorted(few)[:2] == few[3:5] and sorted(few)[2] > 40
    assert "two of these also leave only {:.0f} and {:.0f}% of the ex".format(*few[3:5]) in GUIDE
    assert min(left) == left[0] and f"The third set leaves {percent(left[0])} of the list" in GUIDE
    back = [100 * row["copying"] for row in swap["spared"]]
    assert [(row["set"], row["heads"]) for row in swap["spared"]] == [
        (number, w54.label(given)) for number, some in w54.SPARED.items() for given in some
    ]
    assert "repeats {:.0f} and {:.0f}% of the list again".format(*back[:2]) in GUIDE
    assert f"with those back it's {back[2]:.0f}%. With only 0.9 back it's {back[3]:.0f}%" in GUIDE
    assert all([*head] in others[0]["heads"] for head in w54.SPARED[0][-1])


def test_4_11_and_three_more_heads_often_look_at_the_previous_word():
    model = core.load()[1]
    model.set_attn_implementation("eager")
    looks = model.transformer(w54.repeated(seed=0)[:4], output_attentions=True).attentions
    model.set_attn_implementation("sdpa")
    back = torch.stack([look.diagonal(-1, 2, 3)[:, :, 1:].mean((0, 2)) for look in looks])
    of_set = [tuple(head) for head in core.saved("W54_compare")["others"][0]["heads"]]
    assert w54.ranked(back)[0] == (4, 11) and back[4, 11] > 0.95
    assert sorted(of_set, key=lambda head: -back[head])[:3] == [(3, 7), (2, 2), (3, 8)]
    assert min(back[head] for head in w54.LOOKS_BACK) > 0.3 > back[0, 9]


def test_the_guide_quotes_the_random_pairs(more):
    average, swap = more["looked up"]["average"], more["looked up"]["swap"]
    three = ("nothing", *w54.SILENCED)
    full, first, second = (percent(average[name]) for name in three)
    assert f"We used {w54.PAIRS} prompts, three times as many as you" in GUIDE
    assert (
        f"GPT-2 finds {full} of the answers. Without the five induction heads it's {first}" in GUIDE
    )
    assert f"Without the five function-vector heads it's {second}, so it loses nothing" in GUIDE
    both = [percent(swap[name]) for name in w54.SILENCED]
    assert "(By swap, it's {} and {}.)".format(*both) in GUIDE
    same, two = ([f"{100 * more['looked up'][way][name]:.0f}" for name in three]
                 for way in ("same words", "two ways"))  # fmt: skip
    assert "{}% with all heads, and {} and {}% without either five.".format(*same) in GUIDE
    assert two[1] == two[2] and f"it's {two[0]}%, and {two[1]}% without either five." in GUIDE
    low = sorted(range(w54.SETS), key=average["others"].__getitem__)[:3]
    assert sorted(low) == [0, 3, 4] and sorted(average["others"])[3] > 0.35
    assert f"end at {w54.spread([100 * average['others'][n] for n in low])}%, too" in GUIDE
    back = more["looked up"]["with 4.11 again"]
    assert "GPT-2 finds {:.0f} and {:.0f}% again.".format(*(100 * back[n] for n in "34")) in GUIDE


def test_no_mix_of_both_ways_explains_the_middle_column(more, heads):
    average, middle = more["looked up"]["average"], more["looked up"]["two ways"]
    pairs, rule = (
        [some[name] for name in w54.SILENCED]
        for some in (average, {name: more[name]["few-shot"] for name in w54.SILENCED})
    )
    start = "<details><summary>Three sets of prompts and a question about mixtures</summary>"
    table, rest = GUIDE.split(start)[1].split("</details>", 1)
    assert "Could it reach 59% in both?" in table and "Half and half gives" in rest
    for name, title in (
        ("induction", "Five induction heads"),
        ("task", "Five function-vector heads"),
    ):
        rates = [average[name], middle[name], more[name]["few-shot"]]
        assert f"| {title} | {' | '.join(map(percent, rates))} |" in table
    mixes = [
        [share * a + (1 - share) * b for a, b in zip(rule, pairs, strict=True)]
        for share in torch.linspace(0, 1, 1001).tolist()
    ]
    half, best = mixes[500], max(map(min, mixes))
    assert "Half and half gives {:.0f}% without the induction heads and {:.0f}% without".format(
        *(100 * share for share in half)
    ) in GUIDE  # fmt: skip
    assert f"They meet at about {percent(best)}, and no mix does better in both" in GUIDE
    assert best < 0.45 < min(middle[name] for name in w54.SILENCED)
    each = more["looked up"]["two ways, prompt by prompt"]
    others = each["others"]
    low, high = (pick(one["right"] for one in others) for pick in (min, max))
    listed = {tuple(head) for name in w54.SILENCED for head in heads[name]}
    assert len(others) == w54.SETS and all(
        abs(one["cost"] - one["cost of both fives"]) < 0.05
        and len({tuple(head) for head in one["heads"]} - listed) == len(one["heads"])
        for one in others
    )
    sizes = [len(one["heads"]) for one in others]
    assert f"eight sets of {min(sizes)} to {max(sizes)} other heads that hurt" in GUIDE
    either, all_three = each["right without either five"], each["right all three times"]
    assert f"In {either} of the {each['prompts']}, GPT-2" in GUIDE
    few = each["right without both fives"]
    assert f"it's right in only {few} of the {each['prompts']}." in GUIDE
    assert 10 * few < low and 0 <= all_three <= min(few, either)
    assert f"Only {all_three} of those {few} belong to the {either}." in GUIDE
    assert f"That leaves {either - all_three} prompts where both single removals succeed" in GUIDE
    intact = each["right intact and after each single removal, wrong jointly"]
    assert 0 < intact < either - all_three
    assert f"the intact model got {intact} of the {either - all_three} right" in GUIDE
    assert set(heads["induction"][:5]) & set(heads["task"][:5]) == {(6, 9)}
    alike = {percent(middle[name]) for name in w54.SILENCED}
    assert "gets {} without the five induction heads, and also {} without".format(
        *(2 * [*alike])
    ) in GUIDE  # fmt: skip
    assert f"without those it's still right in {low} to {high} of the {each['prompts']}." in GUIDE


def test_the_cliff_in_the_figure(more, heads):
    """The line falls at the fourth head. Which four you silence matters more than how many."""
    steps, some = more["one by one"]["induction"]["copying"], more["some of the five"]
    falls = [before - after for before, after in itertools.pairwise(steps)]
    assert falls.index(max(falls)) == 3 and heads["induction"][3] == (5, 1)
    assert len(some) == 31 and some[w54.label(heads["induction"][:4])] == pytest.approx(steps[4])
    assert f"Silence only 5.1, and GPT-2 still repeats {percent(some['5.1'])} of the list" in GUIDE
    assert f"the other four and keep 5.1, and it's {percent(some['5.5 6.9 7.10 7.2'])}" in GUIDE
    assert f"together with 5.5 and 6.9, and it's {percent(some['5.5 6.9 5.1'])}." in GUIDE
    run = w54.silent([(5, 5), (6, 9), (5, 1)], w54.average_outputs(length=w54.SHORT))
    assert w54.copying(run) == pytest.approx(some["5.5 6.9 5.1"], abs=0.01)


def gone(rows, row):
    """The part of the loss drop that this row takes away, as the guide writes it."""
    return f"{w54.lost({'nothing': rows['nothing'], 'row': row}, 'row')[0]:.2f}"


def test_the_guide_quotes_the_broken_version(more):
    """One head looks like five if it writes the same thing at every position."""
    mine, same, zeros = more["one head"].values()
    assert more["one head"]["zeros"] is zeros and same["heads"] == [list(w54.ONE_HEAD)]
    plain = f"{more['nothing']['drop']:.2f}"
    assert f"On the 512 others it's even {gone(more, same)} of {plain}." in GUIDE
    assert same["drop"] < more["induction"]["drop"]
    assert f"On those 512 texts, the per-position version takes just {gone(more, mine)}." in GUIDE
    # What the learner sees on 16 texts
    saved = core.saved("W54_drop")["broken"]
    assert saved["yours"]["heads"] == [list(w54.ONE_HEAD)]
    one, five = (gone(saved, saved[name]) for name in ("yours", "induction"))
    assert f"{one} against {five} on your texts" in GUIDE
    # Zeros
    assert abs(zeros["drop"]) < 0.02 and "removes the whole loss drop" in GUIDE
    assert more["induction, zeros"]["drop"] > more["nothing"]["drop"] + 0.1
    # It gets worse and worse as the text goes on.
    worse = [a - b for a, b in zip(same["along"], more["nothing"]["along"], strict=True)]
    assert max(worse[:10]) < 0.02 and 0.05 < worse[16] < worse[20] < worse[24]


def test_the_two_individual_tokens_give_a_different_answer():
    change = w54.saved_losses("nothing") - w54.saved_losses("induction")
    assert change.shape == (16, 511)
    windows = w54.drop_along_text(change)
    # Loss index 0 scores the first text token.
    two = (change[:, 49] - change[:, 499]).mean().item()
    assert windows > 0 > two
    assert f"goes from {windows:.2f} to −{-two:.2f}" in GUIDE


def test_the_guide_quotes_the_loss_drop(more):
    plain, swap = more["nothing"], more["swap"]

    def split(row, block=1):
        """How much of the drop is gone, and the interval as the guide writes it."""
        amount, (low, high) = w54.lost({"nothing": plain, "row": row}, "row", block)
        return f"{amount:.2f}", f"[{low:.2f}, {high:.2f}]"

    rise = lambda row: f"{row['loss'] - plain['loss']:.2f}"
    whole = f"{plain['drop']:.2f}"
    here = core.saved("W54_drop")["nothing"]["drop"]
    assert (
        f"loss falls by {whole} between the two places on our 512 texts, and by {here:.2f}" in GUIDE
    )
    five, theirs = split(more["induction"]), split(swap["induction"], w54.BLOCK)
    assert f"**{five[0]} or {theirs[0]}: it depends on how you silence them.**" in GUIDE
    assert f"By average, {five[0]} of the {whole} is gone without the five induct" in GUIDE
    assert f"heads {five[1]}. By swap, it's {theirs[0]} {theirs[1]}." in GUIDE

    # The control set that takes the most, both ways
    *rest, top = sorted(more["others"], key=lambda row: -row["drop"])
    assert "one of the eight other sets takes {} {}, nearly as".format(*split(top)) in GUIDE
    assert all(float(split(row)[0]) < 0.1 for row in rest)
    assert len(more["others"]) == len(swap["others"]) == 8
    assert [row["heads"] for row in swap["others"]] == [row["heads"] for row in more["others"]]
    close = min(swap["others"], key=lambda row: row["drop"])
    assert "The closest takes {} {}, and it costs".format(*split(close, w54.BLOCK)) in GUIDE
    assert rise(close) == rise(swap["induction"])
    _gap, (low, _) = w54.lost({"nothing": close, "row": swap["induction"]}, "row", w54.BLOCK)
    assert low > 0.1  # the five take more than the closest set on the same texts

    # Without the heads that are on both lists
    mine, too = more["induction, unshared"], swap["induction, unshared"]
    assert "only {} is gone by average {}, and".format(*split(mine)) in GUIDE
    assert f"and {split(too, w54.BLOCK)[0]} by swap." in GUIDE

    cheap = max(float(split(row)[0]) for row in more["others, unshared"])
    assert (
        f"take {split(mine)[0]}, and eight cheaper sets that match them take at most {cheap}."
        in GUIDE
    )

    # Head 0.1
    assert more["one more"]["heads"] == [list(w54.ONE_MORE)] and list(w54.ONE_MORE) in top["heads"]
    without = more["close set without 0.1"]
    assert sorted([*without["heads"], list(w54.ONE_MORE)]) == sorted(top["heads"])
    alone = gone(more, more["one more"])
    assert float(alone) > float(five[0]) and f"neither list, 0.1, takes {alone} on its own" in GUIDE
    assert f"without that head it takes only {gone(more, without)}." in GUIDE
    assert f"By swap, 0.1 takes {gone(more, swap['one more'])}, and none of the eight" in GUIDE
    single = gone(more, more["one more, own word only"])
    assert f"if it only sees the current one, just {single} is gone" in GUIDE

    # Averages over 256 texts instead of 16
    many = more["256 texts"]
    assert many["close set"]["heads"] == top["heads"]
    amounts = [split(row)[0] for row in (many["induction"], many["close set"], top)]
    kept = "the five still take {}, the set with 0.1 takes {} instead of {}".format(*amounts)
    assert kept in GUIDE
    left = [percent(row["induction, unshared"]["copying"]) for row in (more, many)]
    assert "the {} of the list from the first part becomes {}.".format(*left) in GUIDE

    # The learner's own texts
    saved = core.saved("W54_drop")
    assert len(saved["nothing"]["drops"]) == 16 and len(plain["drops"]) == 512
    ends = [w54.lost(rows, "induction")[1] for rows in (saved, more)]
    assert ends[0][1] - ends[0][0] > 3 * (ends[1][1] - ends[1][0])
    assert "You run 16 texts" in GUIDE and "on your 16 they are much wider" in GUIDE


def test_the_figure_and_the_tables(found, heads):
    figure = w54.draw(core.saved("W54"))
    assert [len(axis.lines) for axis in figure.axes] == [3, 3]  # two curves and a separator
    text = w54.summary(found)
    for name in ("5 function-vector heads", "5 that are only on the induction list", "8 sets of",
                 "8 cheaper sets of"):  # fmt: skip
        assert text.count(name) == 1
    table = w54.drop_summary(core.saved("W54_drop"))
    assert "yours: 5.5 7.10 5.1 10.1 9.6" in table and "with your function" in table
    assert table.count("ours: 5.5 7.10 5.1 10.1 9.6") == 3  # yours, ours by average, ours by swap
    assert table.count("head 0.1 alone, on neither list") == 2
    assert table.count("of 8 cheaper sets takes") == 1 and table.count("of 8 other sets takes") == 2
