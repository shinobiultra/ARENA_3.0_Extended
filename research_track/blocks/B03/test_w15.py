"""Compare W15 with stock GPT-2, wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import gpt2_core as core
from . import w15

README = (core.HERE / "README.md").read_text(encoding="utf-8")
MINUS = "\N{MINUS SIGN}"


@pytest.fixture(scope="module")
def model():
    try:
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w15.BROKEN), namespace)  # noqa: S102
    return namespace["broken_line_and_wave"]


# The exercise


def columns(count, period, turn=2 * torch.pi):
    position = torch.arange(count, dtype=torch.float64)
    angle = turn * position / period
    return torch.stack([torch.ones_like(position), position, angle.cos(), angle.sin()], dim=1)


def without_a_constant_column(embeddings, here, shift, period):
    """Subtracting averages does the same job as a constant."""
    features = columns(len(embeddings), period)[:, 1:]
    features = features - features.mean(0)
    weights = torch.linalg.pinv(features) @ (embeddings - embeddings.mean(0)).double()
    moved = features[here + shift] - features[here]
    return [moved[:, :1] @ weights[:1], moved[:, 1:] @ weights[1:]]


def in_single_precision(embeddings, here, shift, period):
    """Rescaling the position changes nothing, and the wave may start anywhere."""
    position = torch.arange(len(embeddings)) / 100
    angle = 2 * torch.pi * position * 100 / period + 1
    features = torch.stack([position, torch.ones_like(angle), angle.sin(), angle.cos()], dim=1)
    weights = torch.linalg.lstsq(features, embeddings).solution
    fitted = features[:, :1] @ weights[:1], features[:, 2:] @ weights[2:]
    return tuple(part[here + shift] - part[here] for part in fitted)


@pytest.mark.parametrize(
    "answer", [w15.line_and_wave, without_a_constant_column, in_single_precision]
)
def test_check_accepts_correct_answers(answer):
    w15.check(answer)


def fitted(line=(0, 1, 2, 3), wave=(0, 1, 2, 3), kept=(2, 3), turn=2 * torch.pi):
    """An answer that fits each part with the given columns."""

    def answer(embeddings, here, shift, period):
        features = columns(len(embeddings), period, turn)
        moved = features[here + shift] - features[here]
        parts = []
        for fit, keep in ((line, (1,)), (wave, kept)):
            weights = torch.linalg.lstsq(features[:, list(fit)], embeddings.double()).solution
            parts.append(moved[:, list(keep)] @ weights[[fit.index(column) for column in keep]])
        return tuple(parts)

    return answer


def right(*args):
    return w15.line_and_wave(*args)


def fixed_shift(embeddings, here, shift, period):
    return right(embeddings, here, -7, period)


def new_embeddings(embeddings, here, shift, period):
    return tuple(embeddings[here] + part for part in right(embeddings, here, shift, period))


def forgets_a_word(embeddings, here, shift, period):
    return tuple(part[:4] for part in right(embeddings, here, shift, period))


def changes_its_input(embeddings, here, shift, period):
    answer = right(embeddings, here, shift, period)
    embeddings -= embeddings.mean(0)
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "same for every word"),
        (lambda *args: sum(right(*args)), "two tensors"),
        (lambda *args: right(*args)[::-1], "line first"),
        (lambda *args: [-part for part in right(*args)], "other way around"),
        (lambda *args: [part.mean(0) for part in right(*args)], "one row per word"),
        (fitted(line=(0, 1), wave=(0, 2, 3)), "together"),
        (fitted(line=(1, 2, 3), wave=(1, 2, 3)), "constant column"),
        (fitted(turn=1.0), "2 pi"),
        (fitted(kept=(2,)), "cosine and a sine"),
        (forgets_a_word, "one row per word"),
        (fixed_shift, "line part"),
        (new_embeddings, "line part"),
        (changes_its_input, "changed `embeddings`"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w15.check(mistake)


# The experiment


def stock_attention(model, tokens, position=None):
    """Stock GPT-2, with another position embedding under the last token if we pass one."""
    embedded = model.transformer.wte(tokens)[None].clone()
    if position is not None:
        embedded[0, -1] += position - w15.position_embeddings()[len(tokens) - 1]
    return model(inputs_embeds=embedded, output_attentions=True).attentions


@torch.no_grad()
def test_attention_matches_stock_gpt2(model):
    tokens = w15.random_words(1)[0, :300]
    here, table = torch.tensor([40, 150, 299]), w15.position_embeddings()
    text = w15.Heads(tokens)
    heads = list(w15.HEADS)
    ours = text.attention(here, table[here]).exp()
    assert_close(ours, stock_attention(model, tokens)[0][0, heads][:, here], atol=1e-5, rtol=1e-4)

    # Under an edit, stock GPT-2 also changes the word's own key. Compare the other places.
    last, edited = here[-1:], table[here[-1:] - 200]
    ours = text.attention(last, edited)[:, 0, :-1].exp()
    stock = stock_attention(model, tokens, edited[0])[0][0, heads][:, -1, :-1]
    shares = [part / part.sum(-1, keepdim=True) for part in (ours, stock)]
    assert_close(*shares, atol=1e-5, rtol=1e-3)


def test_divergence_ignores_hidden_words():
    genuine = torch.tensor([[0.5, 0.5, 0.0]], dtype=torch.float64).log()
    edited = torch.tensor([[0.25, 0.75, 0.0]], dtype=torch.float64).log()
    expected = 0.5 * torch.tensor(2.0).log() + 0.5 * torch.tensor(2 / 3).log()
    assert_close(w15.divergence(genuine, edited), expected[None].double(), atol=1e-6, rtol=0)
    assert w15.divergence(genuine, genuine).item() == 0


def test_the_score_is_zero_for_nothing_and_one_for_the_real_step(model):
    here, table = w15.HERE[::8], w15.position_embeddings()
    with torch.no_grad():
        text = w15.Heads(w15.random_words(1)[0])
        for shift in w15.SHIFTS:
            before = w15.missed(text, here, shift, 0.0)[None]
            real = w15.missed(text, here, shift, table[here + shift] - table[here])[None]
            assert w15.share(before, before)["removed"] == 0
            assert w15.share(real, before)["removed"] == pytest.approx(1, abs=1e-4)


def test_aim_is_the_middle_of_the_attention():
    scores = torch.full((1, 1, 12), -20.0)
    scores[0, 0, 0] = 50  # the first token does not count
    scores[0, 0, 9] = 3
    assert w15.aim(scores, torch.tensor([4])).item() == 5
    scores[0, 0, 2] = 4
    assert w15.aim(scores, torch.tensor([4])).item() == -2


def test_controls_have_the_length_that_their_name_says(model):
    with torch.no_grad():
        found = w15.steps(w15.line_and_wave, w15.HERE, w15.SHIFTS[0], 550.0)
    lengths = {name: step.norm(dim=1) for name, step in found.items()}
    for name in ("wave, as short as what it leaves", "random, as short as what it leaves"):
        assert_close(lengths[name], lengths[w15.REST], atol=1e-4, rtol=1e-3)
    same_way = torch.cosine_similarity(found["wave"], found["wave, as short as what it leaves"])
    assert_close(same_way, torch.ones_like(same_way), atol=1e-4, rtol=0)


def test_after_one_period_the_wave_is_back(model):
    table = w15.position_embeddings()
    line, wave = w15.line_and_wave(table, w15.FAR, -550, 550.0)
    assert wave.norm(dim=1).max() < 1e-3
    assert line.norm(dim=1).min() > 1
    for shift in w15.LONG_SHIFTS:
        assert (w15.FAR + shift).min() > 20, "The first places of the table are unusual."
    assert w15.FAR.max() < w15.LENGTH


@torch.no_grad()
def test_answers_in_double_precision_reach_gpt2(model):
    """The check accepts them, so the experiment has to take them too."""
    here, table = w15.HERE, w15.position_embeddings()
    ours, theirs = (
        w15.steps(answer, here, w15.SHIFTS[0], 550.0)
        for answer in (w15.line_and_wave, without_a_constant_column)
    )
    text = w15.Heads(w15.random_words(1)[0])
    for name, step in theirs.items():
        assert_close(step, ours[name], atol=1e-3, rtol=1e-3)
        assert text.scores(here, table[here] + step).dtype == table.dtype


def test_the_student_can_choose_another_distance():
    for shift in (-631, 0, 131):
        with pytest.raises(ValueError, match="Choose shifts"):
            w15.experiment(shifts=(shift,))
    for shift in (-630, -241, -240, 130):
        moved = torch.cat([w15.asking_words(shift), torch.tensor([w15.SHOWN])]) + shift
        assert moved.min() >= 10
        assert moved.max() < 1020


# The guide


def guide() -> str:
    """The W15 section, without the first-round study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W15"))


def signed(value, digits=0):
    shown = f"{value:+.{digits}f}".replace("-", MINUS)
    return shown if float(f"{value:.{digits}f}") else "0"


def shares(row):
    return w15.show(row).replace("-", MINUS)


def removed(row):
    return w15.percent(row["removed"]).replace("-", MINUS)


def test_guide_quotes_the_saved_result():
    result = core.saved("W15")
    text = guide()
    probe = result["probe error on positions in between"]
    plain = result["without an edit"]["random words"]
    kinds = [result["shifts"][str(shift)]["random words"] for shift in w15.SHIFTS]

    def line(label, pick):
        return f"| {label} | " + " | ".join(shares(pick(kind)) for kind in kinds) + " |"

    labels = {"line": "The line", "wave": "The wave"}
    evenly = [removed(kind["spread evenly"]) for kind in kinds]
    far = kinds[1]

    def on_words(row):
        return w15.percent(row["on the same words"]["mean"])

    def same(kind, name):
        return on_words(kind["edits"][name])

    # The wave and a random step, as short as what the wave leaves over, told 50 and 200 earlier
    cut = "wave, as short as what it leaves", w15.REST, "random, as short as what it leaves"
    short = [[removed(kind["edits"][name]) for kind in kinds] for name in cut]
    assert all(far["edits"][name]["on the same words"]["mean"] < 0.01 for name in cut)
    quotes = [
        f"off by {probe['mean']:.1f} words on average and {probe['largest']:.1f} at most",
        f"For {w15.percent(plain['largest on one of the last three'])} of the words, their largest",
        *(
            line(label, lambda kind, name=name: kind["edits"][name])
            for name, label in labels.items()
        ),
        f"| No step, but attention spread evenly | far below 0% | {shares(far['spread evenly'])} |",
        f"even looking everywhere equally gets {evenly[1]}",
        (
            f"genuine move: {same(far, 'wave')} with the wave, {on_words(far['spread evenly'])} when "
            f"spread evenly, and {same(far, 'line')} with the line"
        ),
        f"it still makes {short[0][0]}. What it leaves over makes {short[1][0]}",
        f"a random step of that length {short[2][0]}",
        f"Told 200 earlier it's {short[0][1]}, {short[1][1]} and {short[2][1]}",
        "at \N{MINUS SIGN}50 it gets {} from the line and {} from the wave".format(
            *(
                w15.percent(result["all twelve heads"]["-50"]["random words"][name]["by head"][5])
                for name in ("line", "wave")
            )
        ),
        f"`period` is {result['period']}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert kinds[0]["spread evenly"]["removed"] < -10, "The guide says it's far below 0%."
    assert w15.summary(result)


def test_the_claims_hold_for_both_texts_and_every_place():
    result = core.saved("W15")
    waves, lines = [], []
    for kinds in result["shifts"].values():
        for found in kinds.values():
            edits = found["edits"]
            for name, kept in (("wave", waves), ("line", lines)):
                kept += edits[name]["by place"]
            assert min(edits["wave"]["by head"]) > 0.9, "Every head needs the wave."
            assert max(edits["line"]["by head"]) < 0.35, "No head needs much of the line."
            rest, cut = edits[w15.REST], edits["wave, as short as what it leaves"]
            assert rest["length"] == pytest.approx(cut["length"], rel=1e-3)
            assert cut["interval"][0] > rest["interval"][1]
            assert max(edits, key=lambda name: edits[name]["length"]) != w15.REST
            assert edits["wave"]["length"] > edits["line"]["length"]
    text = guide()
    assert f"at least {w15.percent(min(waves))} from the wave" in text
    assert f"at most {w15.percent(max(lines))} from the line" in text


def test_guide_quotes_the_step_of_one_period():
    result, text = core.saved("W15_period"), guide()
    period = str(-result["period"])
    one, controls = result["shifts"][period], result["at one period"]
    looks = result["head 0.7 looks back"]

    def on_words(row):
        return w15.percent(row["mean"])

    quotes = [
        f"{on_words(one[w15.NOTHING])} of the attention lands on the right words, without an edit",
        f"With the line it's {on_words(one['line'])}",
        f"Spread evenly, it's {on_words(one['spread evenly'])}",
        f"look {looks[w15.NOTHING]} word back without an edit, {looks[w15.REAL]} after the genuine",
        f"and {looks['line']} with only the line",
        "from {} to {}".format(
            *(on_words(controls[f"words from 570 to 670, {way}"]) for way in ("no edit", "line"))
        ),
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert on_words(one["wave"]) == on_words(one[w15.NOTHING])
    # The first places of GPT-2's table are special, but the line doesn't owe its success to them.
    inside = controls["line fitted on places 100 to 999"]["mean"]
    assert inside == pytest.approx(one["line"]["mean"], abs=0.05)
    rows = result["shifts"].values()
    assert min(row["line and wave"]["mean"] for row in rows) > 0.5
    for name in ("line", "wave"):
        assert min(row[name]["mean"] for row in rows) < 0.5
    assert w15.period_summary(result)
    assert w15.draw_period(result).axes


def test_the_printed_counts_follow_the_step(model):
    """The notebook also tries -275. Such a step needs late words, so it edits fewer of them."""
    printed = w15.summary(core.saved("W15"))
    assert printed.count("32 edited words per text, in 4 groups") == len(w15.SHIFTS)
    assert "in each of four groups of places" in guide()
    printed = w15.summary(w15.experiment(count=1, shifts=(-275,)))
    assert "16 edited words per text, in 2 groups" in printed
    assert "32 edited" not in printed


def test_guide_example_matches_the_saved_result():
    shown, text = core.saved("W15")["example"], guide()
    assert f"*{shown['text up to the word']}*" in text
    for name in (w15.NOTHING, w15.REAL, "line", "wave"):
        assert f"{shown['head 0.7'][name]['words back']} words back" in text


def test_the_mistake_does_what_the_guide_says(model):
    result = w15.experiment(line_and_wave=broken(), count=3, shifts=w15.SHIFTS[:1])
    both = result["shifts"][str(w15.SHIFTS[0])]["random words"]["edits"]["line and wave"]
    text = guide()
    assert f"the probe still says {both['probe']:.0f}".replace("-", MINUS) in text
    assert abs(both["removed"]) < 0.1, "The guide says that the heads hardly notice."
    assert w15.draw(core.readable(result)).axes
