"""Check the hook that silences a head, and the code around it on a tiny network."""

import contextlib
import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import core, heads, w39


def slice_by_slice(joiner, some, instead):
    def hook(module, inputs):
        written = inputs[0].clone()
        for number, head in enumerate(some):
            written[:, -1, 64 * head : 64 * (head + 1)] = instead[:, number]
        return written

    return joiner.register_forward_pre_hook(hook)


def with_a_reshaped_copy(joiner, some, instead):
    def hook(module, inputs):
        by_head = inputs[0].clone().reshape(*inputs[0].shape[:2], -1, 64)
        by_head[:, -1, some] = instead
        return (by_head.reshape(inputs[0].shape),)

    return joiner.register_forward_pre_hook(hook)


def with_fourteen_heads(joiner, some, instead):
    """The number of heads stands in the text, so you may write it down."""

    def hook(module, inputs):
        by_head = inputs[0].clone().view(*inputs[0].shape[:2], 14, 64)
        by_head[:, -1, some] = instead
        return by_head.flatten(2)

    return joiner.register_forward_pre_hook(hook)


@pytest.mark.parametrize(
    "answer", [heads.silence, slice_by_slice, with_a_reshaped_copy, with_fourteen_heads]
)
def test_check_accepts_correct_answers(answer):
    heads.check(answer)


def everywhere(joiner, some, instead):
    def hook(module, inputs):
        written = inputs[0].clone()
        written.unflatten(-1, (-1, 64))[:, :, some] = instead[:, None]
        return (written,)

    return joiner.register_forward_pre_hook(hook)


def in_place(joiner, some, instead):
    def hook(module, inputs):
        inputs[0][:, -1].unflatten(-1, (-1, 64))[:, some] = instead

    return joiner.register_forward_pre_hook(hook)


def returns_nothing(joiner, some, instead):
    def hook(module, inputs):
        inputs[0].clone()[:, -1].unflatten(-1, (-1, 64))[:, some] = instead

    return joiner.register_forward_pre_hook(hook)


def keeps_the_handle(joiner, some, instead):
    heads.silence(joiner, some, instead)


def another_handle(joiner, some, instead):
    heads.silence(joiner, some, instead)
    return torch.nn.Identity().register_forward_hook(lambda *_: None)


def changes_the_weights(joiner, some, instead):
    handle = heads.silence(joiner, some, instead)
    joiner.weight.data[:, 64 * some[0]] = 0
    return handle


def sorts_the_heads(joiner, some, instead):
    """Sorts the list itself, so `instead` no longer fits to it."""
    some.sort()
    return heads.silence(joiner, some, instead)


def one_text_only(joiner, some, instead):
    def hook(module, inputs):
        written = inputs[0].clone()
        written[0, -1].unflatten(-1, (-1, 64))[some] = instead[0]
        return (written,)

    return joiner.register_forward_pre_hook(hook)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (lambda joiner, some, instead: None, "Register your hook"),
        (lambda joiner, *_: joiner.register_forward_hook(lambda *args: None), "runs before"),
        (keeps_the_handle, "Return the handle"),
        (another_handle, "your hook is still there"),
        (changes_the_weights, "weights alone"),
        (one_text_only, "Head h owns"),
        (in_place, "Work on a copy"),
        (returns_nothing, "Nothing changed"),
        (everywhere, "last position only"),
        (lambda joiner, some, new: heads.silence(joiner, sorted(some), new), "whatever order"),
        (sorts_the_heads, "whatever order"),
        (lambda joiner, some, new: heads.silence(joiner, some, 0 * new), "Head h owns"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        heads.check(mistake)


def test_four_heads_are_not_fourteen():
    """This one used to pass, and then it crashed on the model."""

    def with_four_heads(joiner, some, instead):
        def hook(module, inputs):
            by_head = inputs[0].clone().view(*inputs[0].shape[:2], 4, -1)
            by_head[:, -1, some] = instead
            return by_head.flatten(2)

        return joiner.register_forward_pre_hook(hook)

    with pytest.raises((RuntimeError, IndexError)):
        heads.check(with_four_heads)


@pytest.fixture
def tiny(monkeypatch):
    """Two blocks with two heads each, and weights that nobody has trained."""
    torch.manual_seed(0)
    config = transformers.Qwen2Config(
        vocab_size=50, hidden_size=128, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1,
    )  # fmt: skip
    model = transformers.Qwen2ForCausalLM(config).eval()
    monkeypatch.setattr(core, "load", lambda: (None, model))
    return model


LETTERS = [11, 12, 13, 14]
ROWS = [  # two prompts of different length, each in the four versions that name one letter
    [*start, letter, *end]
    for start, end in (([1, 2, 3], [4, 5]), ([6, 7], [8, 9, 10, 20, 21]))
    for letter in LETTERS
]


@torch.no_grad()
def test_we_read_the_rows_as_the_model_does(tiny):
    """In batches with padding and a saved start, or one after the other: it's the same."""
    logits = heads.letters_after(heads.silence, ROWS, LETTERS, [[]], heads.written(ROWS), budget=30)
    alone = [tiny(torch.tensor([row])).logits[0, -1, LETTERS] for row in ROWS]
    assert_close(logits[0], torch.stack(alone), atol=1e-4, rtol=1e-4)
    shares = heads.looks(ROWS)
    assert [share.shape for share in shares] == [(2, 2, len(row)) for row in ROWS]
    assert_close(torch.stack([share.sum(-1) for share in shares]), torch.ones(8, 2, 2))


def test_silencing_works_through_your_hook(tiny):
    """A head that gets its own numbers changes nothing. With the average, the letter is gone."""
    own = heads.written(ROWS)
    average = heads.without_letter(own)
    everyone = heads.everyone()
    assert everyone == [(0, 0), (0, 1), (1, 0), (1, 1)]
    same = heads.letters_after(heads.silence, ROWS, LETTERS, [[], everyone, [(1, 1)]], own)
    assert_close(same[1], same[0], atol=1e-4, rtol=1e-4)
    assert_close(same[2], same[0], atol=1e-4, rtol=1e-4)
    before, after = heads.letters_after(heads.silence, ROWS, LETTERS, [[], everyone], average)
    assert_close(after[:4], after[:1].expand(4, -1), atol=1e-4, rtol=1e-4)
    assert abs(heads.pull(after)) < 1e-4 < abs(heads.pull(before))
    assert not any(joiner._forward_pre_hooks for joiner in heads.joiners())


def forgets_the_handle(joiner, some, new):
    heads.silence(joiner, some, new)


def fails_halfway(joiner, some, new):
    heads.silence(joiner, some, new)
    raise ValueError


def is_stopped(joiner, some, new):
    def hook(module, inputs):
        raise KeyboardInterrupt

    return joiner.register_forward_pre_hook(hook)


@pytest.mark.parametrize(
    "function, error",
    [(forgets_the_handle, None), (fails_halfway, ValueError), (is_stopped, KeyboardInterrupt)],
)
def test_the_model_is_clean_whatever_happens(tiny, function, error):
    values, some = heads.written(ROWS), [(0, 1), (1, 0)]
    before = heads.letters_after(heads.silence, ROWS, LETTERS, [[]], values)
    with pytest.raises(error) if error else contextlib.nullcontext():
        heads.letters_after(function, ROWS, LETTERS, [some], 0 * values)
    assert not any(m._forward_pre_hooks or m._forward_hooks for m in tiny.modules())
    assert_close(heads.letters_after(heads.silence, ROWS, LETTERS, [[]], values), before)


def test_you_can_stop_while_we_read_the_heads(tiny, monkeypatch):
    def stop(*_):
        raise KeyboardInterrupt

    usual, layers = tiny.config._attn_implementation, heads.joiners()
    monkeypatch.setattr(layers[1], "register_forward_pre_hook", stop)
    with pytest.raises(KeyboardInterrupt):
        heads.written(ROWS)
    assert not layers[0]._forward_pre_hooks
    monkeypatch.setattr(heads, "batches", stop)
    with pytest.raises(KeyboardInterrupt):
        heads.looks(ROWS)
    assert tiny.config._attn_implementation == usual != "eager"


def test_the_scan_scores_one_head_at_a_time(tiny):
    scores = heads.scan(heads.silence, ROWS, LETTERS)
    values = heads.without_letter(heads.written(ROWS))
    left = heads.letters_after(heads.silence, ROWS, LETTERS, [[], [(1, 0)]], values)
    assert scores.shape == (2, 2)
    assert scores[1, 0].item() == pytest.approx((heads.pull(left[0]) - heads.pull(left[1])).item())
    later = heads.scan(heads.silence, ROWS, LETTERS, blocks=[1])
    assert_close(later[1], scores[1])
    assert later[0].tolist() == [0, 0]
    ranked = heads.ranked(scores)
    assert sorted(ranked) == heads.everyone()
    assert [scores[head].item() for head in ranked] == sorted(scores.flatten().tolist())[::-1]


def test_the_pull_is_the_named_letter_against_the_others():
    logits = torch.zeros(8, 4)
    assert heads.pull(logits) == 0
    logits[range(8), [0, 1, 2, 3] * 2] = 2.0
    assert heads.pull(logits) == 2
    assert heads.pull(torch.stack([logits, -logits])).tolist() == [2, -2]
    logits = torch.arange(4.0).expand(8, 4)  # a favourite letter isn't a pull
    assert heads.pull(logits).abs() < 1e-6


def test_random_sets_come_from_the_same_blocks(monkeypatch):
    shape = type("Shape", (), {"num_attention_heads": 14})
    monkeypatch.setattr(core, "load", lambda: (None, type("Model", (), {"config": shape})))
    chosen = [(14, 5), (16, 7), (16, 11)]
    sets = heads.neighbours(chosen, 50)
    assert all([block for block, _ in some] == [14, 16, 16] for some in sets)
    assert all(len(set(some)) == 3 and not set(some) & set(chosen) for some in sets)
    assert len({tuple(some) for some in sets}) > 40


@pytest.fixture
def small(monkeypatch):
    """The real tokenizer, and a small network that nobody has trained."""
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            core.MODEL, revision=core.REVISION, local_files_only=True
        )
    except OSError:
        pytest.skip("the tokenizer isn't in the cache")
    torch.manual_seed(1)
    config = transformers.Qwen2Config(
        vocab_size=151_936, hidden_size=256, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=1, tie_word_embeddings=True,
    )  # fmt: skip
    model = transformers.Qwen2ForCausalLM(config).eval()
    monkeypatch.setattr(core, "load", lambda: (tokenizer, model))
    return model


def test_the_whole_study_and_its_tables(small, monkeypatch):
    """On eight questions and a network of 12 heads. Only the bookkeeping is real."""
    monkeypatch.setattr(
        heads,
        "choose",
        lambda *_: (torch.rand(3, 4), [(1, 2), (2, 0)], [3.0 - 0.3 * i for i in range(11)]),
    )
    monkeypatch.setattr(heads, "neighbours", lambda *_: [[(1, 0), (2, 3)], [(1, 1), (2, 1)]])
    raw = core.saved("W39")
    raw["questions"] = raw["questions"][:8]
    raw["reports"] = {kind: rows[:8] for kind, rows in raw["reports"].items()}
    raw["heads"] = json.loads(json.dumps(core.readable(w39.inside(raw))))
    tests = raw["heads"]["tests"]
    assert tests["no report"]["questions"] == [4, 5, 6, 7]
    assert len(tests["no report"]["nothing"]) == 16 and len(tests["no report"]["more"]) == 10
    assert len(tests["whole report"]["best"]) == 4 * 4 * 4
    assert len(tests["new questions"]["nothing"]) == 4 * 60
    looks = raw["heads"]["looks"]
    assert looks["words"][:7] == ["A", "class", "mate", "thinks", "the", "answer", "is"]
    assert looks["words"][7:] == ["[letter]", ".", "the options", "the rest"]
    assert list(looks["shares"]) == ["1.2", "2.0", "all heads"]
    assert all(sum(row) == pytest.approx(1, abs=0.01) for row in looks["shares"].values())
    table = w39.without_heads(raw, (20, None))
    assert "We silence these 2 of 336 heads: 1.2, 2.0" in table and "20%" in table
    assert table.count("60 new") == 0  # the details are for the careful reader
    careful = w39.carefully(raw)
    assert "60 new questions" in careful and "the bus" in careful
    assert careful.count("\nthe best") == 12
    assert "nothing silenced" in careful and "answers change" in careful
    assert w39.scan_one(heads.silence, raw["questions"][0], range(3)).count("without") == 6
    w39.plt.close(w39.draw_heads(raw))
