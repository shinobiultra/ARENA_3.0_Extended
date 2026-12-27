"""Compare W54 with a run without hooks, wrong answers and its saved result."""

from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

import itertools

from torch.testing import assert_close

from . import common as core
from . import w54

try:
    core.load()
except OSError, ValueError:
    pytest.skip("GPT-2 isn't in the local cache", allow_module_level=True)

README = (core.HERE / "README.md").read_text(encoding="utf-8")
GUIDE = README[README.index("## W54") : README.index("## W55")]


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


@pytest.mark.parametrize("answer", [w54.without_heads, rows_of_heads])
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


def every_head_in_the_layer(model, tokens, heads, average):
    layers = {layer for layer, _ in heads}
    return right(model, tokens, [(at, head) for at in layers for head in range(12)], average)


def own_average(model, tokens, heads, average):
    average += 1
    return right(model, tokens, heads, average)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (lambda m, t, h, a: right(m, t, h, a)[:, -1], "at every position"),
        (leaves_hooks, "Remove your hooks"),
        (own_average, "changed `average`"),
        (lambda m, t, h, a: m(t).logits, "Nothing changed"),
        (lambda m, t, h, a: right(m, t, h, 0 * a), "write zeros"),
        (broken(), "same output at every position"),
        (lambda m, t, h, a: right(m, t, h, a[:, -t.shape[1] :]), "At position p"),
        (only_at_the_end, "not just at the last one"),
        (every_head_in_the_layer, "not their layers"),
        (one_per_layer, "still speak"),
        (lambda m, t, h, a: right(m, t, h[:1], a), "still speak"),
        (lambda m, t, h, a: right(m, t, h, 2 * a), "At position p"),
    ],
)
def test_check_names_a_wrong_ablation(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w54.check_heads(mistake)
    assert not any(b.attn.c_proj._forward_pre_hooks for b in core.load()[1].transformer.h)


def test_check_accepts_a_correct_drop():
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
    ],
)
def test_check_names_a_wrong_drop(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w54.check_drop(mistake)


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


def test_exchanged_answers_are_all_wrong_and_all_from_the_task():
    known = dict(w54.TASKS["opposite"])
    for (prompt, answer), (exchanged, same_answer) in zip(
        w54.prompts("opposite", 40, seed=1),
        w54.prompts("opposite", 40, seed=1, wrong=True),
        strict=True,
    ):
        (*before, question), (*after, same_question) = prompt.split("\n"), exchanged.split("\n")
        assert (question, answer) == (same_question, same_answer)
        rows = [row.split(": ") for row in after]
        assert [word for word, _ in rows] == [row.split(": ")[0] for row in before]
        assert all(known[word] != reply for word, reply in rows)
        assert sorted(reply for _, reply in rows) == sorted(known[word] for word, _ in rows)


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
    assert len(set(rows)) == len(rows) == 48
    ends = sorted(w54.USES.values())
    assert all(end <= start for (_, end), (start, _) in itertools.pairwise(ends))
    assert not set(heads["choosing"]) & set(heads["testing"])
    assert not torch.equal(w54.repeated(seed=0), w54.repeated(seed=1))


def test_the_two_lists(heads):
    name = lambda some: " ".join(f"{at}.{head}" for at, head in some)
    for kind in w54.SILENCED:
        assert len(heads[kind]) == 10
        assert f"| **{name(heads[kind][:5])}** {name(heads[kind][5:])} |" in GUIDE
    shared = [head for head in heads["induction"][:5] if head in heads["task"]]
    assert shared == [(6, 9), (7, 2)]
    assert w54.without_shared(heads) == [(5, 5), (7, 10), (5, 1), (10, 1), (9, 6)]
    assert w54.without_shared(heads, "task") == [(6, 10), (7, 11), (7, 7), (7, 3), (11, 10)]


def test_the_other_sets_cost_about_as_much(heads, more):
    listed = {*heads["induction"], *heads["task"]}
    for name, five in (("others", "induction"), ("others, unshared", "induction, unshared")):
        assert len(heads[name]) == len(more[name]) == w54.SETS
        for (cost, others), row in zip(heads[name], more[name], strict=True):
            assert others == row["heads"] and cost == row["cost"]
            assert abs(cost - more[five]["cost"]) < 0.3 * more[five]["cost"]
            assert not listed & {tuple(head) for head in others}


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
    assert torch.allclose(w54.silent_too(heads)(rows[:1]), wanted, atol=1e-2)
    # For a prompt, each row gets one of the 16 texts that we average over.
    prompt = torch.tensor([core.tokens("The cat sat on the mat")] * 2)
    few = w54.texts("average")[:2, : prompt.shape[1]]
    for row, scores in enumerate(w54.silent_too(heads)(prompt)):
        written = torch.stack([one[0] for one in w54.head_outputs(few[row : row + 1])])
        wanted = w54.without_heads(model, prompt[:1], heads, written)[0]
        assert torch.allclose(scores, wanted, atol=1e-2)
    assert not torch.allclose(*w54.silent_too(heads)(prompt)[:, -1], atol=0.1)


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
    assert torch.allclose(scores, w54.without_heads(model, tokens, [(0, head)], [alone]), atol=1e-2)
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
        assert w54.saved_losses(name).shape == (32, w54.LENGTH - 1)
        assert_close(w54.text_losses(run, text)[0], w54.saved_losses(name)[0], atol=0.02, rtol=0)


def percent(value):
    return f"{100 * value:.0f}%"


def test_the_guide_quotes_the_saved_result(more, heads):
    plain, first, second = (more[name] for name in ("nothing", "induction", "task"))
    assert f"GPT-2 gets {percent(plain['copying'])} of the second round right, and" in GUIDE
    assert f"{percent(plain['few-shot'])} of the sixth words" in GUIDE
    assert f"{percent(plain['copying'])} falls to {percent(first['copying'])}." in GUIDE
    kept = f"{percent(first['few-shot'])} instead of {percent(plain['few-shot'])}"
    assert kept in GUIDE
    assert f"It still repeats {percent(second['copying'])} of the list" in GUIDE
    assert f"follows only {percent(second['few-shot'])} of the examples" in GUIDE
    assert max(second["tasks"].values()) < 0.2 and min(first["tasks"].values()) > 0.4

    others, sizes = more["others"], [len(one["heads"]) for one in more["others"]]
    span = lambda key, some=others: w54.spread([100 * one[key] for one in some])
    assert f"eight sets of {min(sizes)} to {max(sizes)} other heads" in GUIDE
    assert f"{span('copying')}% of the list and follows {span('few-shot')}% of" in GUIDE
    assert f"far from {percent(first['copying'])} and from {percent(second['few-shot'])}" in GUIDE
    before, after = (row["tasks"]["plural"] for row in (plain, first))
    assert f"they fall from {100 * before:.0f} to {percent(after)} without the induction" in GUIDE
    assert sum(one["tasks"]["plural"] < after for one in others) == 2
    zeros = more["induction, zeros"]["copying"], more["task, zeros"]["few-shot"]
    assert f"even with zeros, the list falls to {percent(zeros[0])} without" in GUIDE
    assert f"and the examples to {percent(zeros[1])} without" in GUIDE

    # The second way of silencing
    rows = [more["another text"][name] for name in w54.SILENCED]
    (a, b), (c, d) = ((percent(row["copying"]), percent(row["few-shot"])) for row in rows)
    assert f"repeats {a} of the list and follows {b} of the examples without the ind" in GUIDE
    assert f"and {c} and {d} without the function-vector heads." in GUIDE
    left = [one["copying"] for one in more["another text"]["others"]]
    assert (
        sum(share < 0.5 for share in left) == 3 and f"one leaves only {percent(min(left))}" in GUIDE
    )
    back = more["another text"]["4.11 back"]
    assert [n for n, one in enumerate(others) if list(w54.PREVIOUS) in one["heads"]] == list(
        map(int, back)
    )
    assert all(left[int(n)] < 0.5 for n in back)
    assert (
        "repeats {:.0f} and {:.0f}% again".format(*(100 * share for share in back.values()))
        in GUIDE
    )

    mine, theirs = more["induction, unshared"], more["task, unshared"]
    many = percent(more["256 texts"]["induction, unshared"]["copying"])
    kept = f"repeats {percent(mine['copying'])} of the list ({many} with 256 texts in the average)"
    assert f"{kept} and follows {percent(mine['few-shot'])} of" in GUIDE
    assert f"it's {percent(theirs['copying'])} and {percent(theirs['few-shot'])}." in GUIDE
    rest = more["others, unshared"]
    assert f"leave {span('copying', rest)}% and {span('few-shot', rest)}%." in GUIDE

    seen = [percent(row["already solved"]) for row in (plain, second, first)]
    assert f"With all its heads, GPT-2 finds {seen[0]} of the answers" in GUIDE
    assert f"it still finds {seen[1]}, although new words fall to" in GUIDE
    assert f"Without the induction heads it finds {seen[2]}." in GUIDE
    assert f"({span('already solved')}%)" in GUIDE


def test_the_cliff_in_the_figure(more, heads):
    """Three heads cost nearly nothing, the fourth breaks it, and alone it costs little."""
    steps = [round(100 * share) for share in more["one by one"]["induction"]["copying"]]
    assert f"still repeats {steps[3]}% of the list. The fourth, 5.1, breaks it" in GUIDE
    assert heads["induction"][3] == (5, 1) and steps[4] < 20
    alone = w54.copying(w54.silent([(5, 1)], w54.average_outputs()))
    lost = 100 * (more["nothing"]["copying"] - alone)
    assert f"silence 5.1 alone, and you lose only {lost:.0f} points" in GUIDE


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
    assert f"Your version says {gone(more, mine)}." in GUIDE
    # What the learner sees on 64 texts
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


def test_the_guide_quotes_the_loss_drop(more):
    plain, second = more["nothing"], more["another text"]

    def interval(row):
        amount, (low, high) = w54.lost({"nothing": plain, "row": row}, "row")
        return f"{amount:.2f} [{low:.2f}, {high:.2f}]"

    def split(row):
        return interval(row).split(" ", 1)

    rise = lambda row: f"{row['loss'] - plain['loss']:.2f}"
    assert f"GPT-2's loss falls by {plain['drop']:.2f} between" in GUIDE
    five, theirs = more["induction"], second["induction"]
    assert "write their average, {} of that is gone {}.".format(*split(five)) in GUIDE
    assert f"they wrote in another text, it's {interval(theirs)}." in GUIDE
    assert f"open question is how much: {split(five)[0]} or {split(theirs)[0]}." in GUIDE

    # Averages over 256 texts instead of 16
    many = more["256 texts"]
    amounts = [split(row)[0] for row in (many["induction"], many["top"])]
    assert (
        "the five still take {}, but the set in the next paragraph takes {}".format(*amounts)
        in GUIDE
    )

    # The control set that takes the most, both ways
    *rest, top = sorted(more["others"], key=lambda row: -row["drop"])
    assert many["top"]["heads"] == top["heads"] and list(w54.ONE_MORE) in top["heads"]
    assert f"It takes {interval(top)} and raises the loss on ordinary text by {rise(top)}" in GUIDE
    assert f"against {rise(five)} for the induction heads. With outputs" in GUIDE
    assert all(float(split(row)[0]) < 0.1 for row in rest)
    assert len(more["others"]) == len(second["others"]) == 8 and "none of the eight does" in GUIDE
    assert [row["heads"] for row in second["others"]] == [row["heads"] for row in more["others"]]
    top = min(second["others"], key=lambda row: row["drop"])
    assert (
        f"The closest takes {interval(top)}, and it raises the loss by {rise(top)}, just" in GUIDE
    )
    assert rise(top) == rise(theirs)
    _gap, (low, _) = w54.lost({"nothing": top, "row": theirs}, "row")
    assert low > 0.1  # the five take more than the closest set on the same texts

    # Head 0.1
    assert more["one more"]["heads"] == [list(w54.ONE_MORE)]
    assert f"0.1 takes {gone(more, more['one more'])} on its own" in GUIDE
    assert f"another text, it takes {gone(more, second['one more'])}." in GUIDE
    assert f"current word, {gone(more, more['one more, own word only'])} is gone" in GUIDE

    # Without the heads that are on both lists
    mine = more["induction, unshared"]
    assert "and only {} is gone {}.".format(*split(mine)) in GUIDE
    assert f"Half of the {split(five)[0]} hangs on 6.9 and 7.2" in GUIDE
    assert 0.4 < float(split(mine)[0]) / float(split(five)[0]) < 0.6

    # The learner's own texts
    saved = core.saved("W54_drop")
    assert len(saved["nothing"]["drops"]) == 32 and len(plain["drops"]) == 512
    ends = [w54.lost(rows, "induction")[1] for rows in (saved, more)]
    assert (
        ends[0][1] - ends[0][0] > 3 * (ends[1][1] - ends[1][0])
        and "on your 32 they are much wider" in GUIDE
    )


def test_the_figure_and_the_tables(found, heads):
    figure = w54.draw(core.saved("W54"))
    assert [len(axis.lines) for axis in figure.axes] == [2, 2]
    text = w54.summary(found)
    assert "5 function-vector heads" in text and len(text.split("\n")) == 9
    assert "yours: 5.5 7.10 5.1 10.1 9.6" in w54.drop_summary(core.saved("W54_drop"))
