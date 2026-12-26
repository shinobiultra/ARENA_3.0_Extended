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
def test_scores_match_stock_gpt2(model):
    tokens = w15.random_words(1)[0, :300]
    here, table = torch.tensor([40, 150, 299]), w15.position_embeddings()
    text = w15.Heads(tokens)
    heads = list(w15.HEADS)
    ours = w15.masked(text.scores(here, table[here]), here)
    assert_close(ours, stock_attention(model, tokens)[0][0, heads][:, here], atol=1e-5, rtol=1e-4)

    # Under an edit, stock GPT-2 also changes the word's own key. Compare the other places.
    last, edited = here[-1:], table[here[-1:] - 200]
    ours = w15.masked(text.scores(last, edited), last)[:, 0, :-1]
    stock = stock_attention(model, tokens, edited[0])[0][0, heads][:, -1, :-1]
    shares = [part / part.sum(-1, keepdim=True) for part in (ours, stock)]
    assert_close(*shares, atol=1e-5, rtol=1e-3)


@torch.no_grad()
def test_head_4_11_matches_stock_gpt2(model):
    tokens, place = w15.random_words(1), 120
    ours = w15.famous_head(tokens, torch.tensor([place]))
    table = w15.position_embeddings()
    vectors = (table[place], table[place + w15.SHIFT], torch.zeros(core.WIDTH))
    for row, vector in zip(ours.values(), vectors, strict=True):
        stock = stock_attention(model, tokens[0, : place + 1], vector)[4][0, 11, -1, -2].item()
        assert row["mean"] == pytest.approx(stock, abs=1e-4)


def test_aim_is_the_middle_of_the_attention():
    scores = torch.full((1, 1, 12), -20.0)
    scores[0, 0, 0] = 50  # the first token does not count
    scores[0, 0, 9] = 3
    assert w15.aim(scores, torch.tensor([4])).item() == 5
    scores[0, 0, 2] = 4
    assert w15.aim(scores, torch.tensor([4])).item() == -2


def test_no_edit_moves_nothing(model):
    here = torch.tensor([500, 700])
    with torch.no_grad():
        text = w15.Heads(w15.random_words(1)[0])
        assert not w15.moves([text], here, torch.zeros(1, 2, core.WIDTH)).any()


def test_no_word_jumps_to_another_crest():
    """The wave repeats after 550 positions, so a jump would move the aim by hundreds of words."""
    result = core.saved("W15")
    for row in result["texts"].values():
        assert max(edit["largest move"] for edit in row["edits"].values()) < w15.JUMP
    assert result["other starts"][str(w15.START)]["jumps with the wave"] == 0


@torch.no_grad()
def test_answers_in_double_precision_reach_gpt2(model):
    """The check accepts them, so the experiment has to take them too."""
    here, table = w15.places(), w15.position_embeddings()
    ours, theirs = (
        w15.steps(answer, here, w15.SHIFT, 550.0)
        for answer in (w15.line_and_wave, without_a_constant_column)
    )
    text = w15.Heads(w15.random_words(1)[0])
    for name, step in theirs.items():
        assert_close(step, ours[name], atol=1e-3, rtol=1e-3)
        assert text.scores(here, table[here] + step[0]).dtype == table.dtype


def test_the_student_can_start_elsewhere():
    assert w15.places(300).tolist() == list(range(300, 601, 20))
    assert w15.places(200)[0] + w15.FAR_SHIFT >= 0 and w15.places(699)[-1] < w15.LENGTH
    for start in (199, 700):
        with pytest.raises(ValueError, match="Start between"):
            w15.places(start)


# The guide


def guide() -> str:
    """The W15 section, without the first-round study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W15"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W15")
    text, printed = guide(), w15.summary(result)

    def signed(value, digits=0):
        shown = f"{value:+.{digits}f}".replace("-", MINUS)
        return shown if float(f"{value:.{digits}f}") else "0"

    def moved(row, digits=0):
        low, high = row["aim"]["interval"]
        mean = signed(row["aim"]["mean"], digits)
        return f"{mean} [{signed(low, digits)}, {signed(high, digits)}]"

    words, pages = (result["texts"][name]["edits"] for name in ("random words", "course pages"))
    aims = result["texts"]["random words"]["aim of each head"].values()
    probe = result["probe error on positions in between"]
    near, far = result["with the mask"]["random words"].values()
    periods = {name: signed(row["mean"]) for name, row in result["other periods"].items()}
    head = result["head 4.11"]
    explained = {
        name: w15.percent(share)
        for name, share in result["explained on positions in between"].items()
    }
    other = result["other starts"]["300"]
    largest = result["texts"]["random words"]["strongest with the mask"]
    quotes = [
        f"off by {probe['mean']:.1f} words on average and {probe['largest']:.1f} at most",
        f"aim {min(aims):.0f} to {max(aims):.0f} words ahead on average",
        f"For {w15.percent(largest['one of the last three'])} of the words, their largest",
        *(
            f"| {label} | {signed(words[name]['probe'])} | {moved(words[name], digits)} | "
            f"{w15.percent(far[name]['mean'])} |"
            for label, name, digits in (
                ("Real step", "real step", 0),
                ("Line", "line", 1),
                ("Wave", "wave", 0),
                ("Real step minus the wave", "real step minus the wave", 1),
                ("Wave, as short as the line", "wave, as short as the line", 1),
                ("Line, as long as the wave", "line, as long as the wave", 1),
                ("Random, as long as the real step", "random", 1),
            )
        ),
        f"{moved(pages['line'], 1)} for the line and {moved(pages['wave'])} for the wave",
        *(
            f"| {label} | {signed(result['borrowed'][away]['probe'])} | "
            f"{moved(result['borrowed'][away])} |"
            for label, away in (
                ("200 words earlier", "-200"),
                ("Right here", "0"),
                ("100 words later", "100"),
                ("200 words later", "200"),
                ("300 words later", "300"),
            )
        ),
        f"| Nothing | 0 | 0 | {w15.percent(far['no edit']['mean'])} |",
        f"the wave barely shows ({w15.percent(near['wave']['mean'])})",
        f"period 270 moves it by {periods['270']} and one of 1,100 by {periods['1100']}",
        "(500 does nearly as well as 550.)",
        f"The line alone explains {explained['line']} of how the embeddings vary",
        f"line and wave together {explained['line and wave']}",
        f"looks one word back with {w15.percent(head['no edit']['mean'])} of its attention",
        f"and still with {w15.percent(head['no position at all']['mean'])}",
        f"repeats after {result['period']} positions",
        "start=300)` to edit words 300 to 600",
        f"{signed(other['wave']['mean'])} for the wave and {signed(other['line']['mean'])} for",
        f"The medians are {signed(other['wave']['median'])} and {signed(other['line']['median'])}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    for number in ("-50", "+91", "-42", "-32", "550", "1100"):
        assert number in printed
    for row in result["texts"].values():
        assert w15.percent(row["share on later words"]) == "100%"
    nearly = result["other periods"]["500"]["mean"] / words["wave"]["aim"]["mean"]
    assert 0.9 < nearly < 1, "The guide says that a period of 500 does nearly as well."
    line, wave, short, long = (
        words[name]
        for name in ("line", "wave", "wave, as short as the line", "line, as long as the wave")
    )
    assert 4.5 < wave["length"] / line["length"] < 5.5
    for one, other in ((short, line), (wave, long)):
        assert one["length"] == pytest.approx(other["length"], abs=2e-3)
        assert 4.5 < one["aim"]["mean"] / other["aim"]["mean"] < 5.5
    long_line, by_wave = (words[name]["aim by word"] for name in w15.BY_WORD[1:3])
    turn = f"word 500 by {signed(long_line[0])}, but the aim of word 800 by {signed(long_line[-1])}"
    assert turn in text
    assert f"every word's aim earlier, by {-max(by_wave):.0f} to {-min(by_wave):.0f}" in text
    by_place = list(result["aim by place"].values())
    assert min(by_place[:2]) > 3 * max(by_place[2:]), "The guide says that early words aim far on."


def test_guide_example_matches_the_saved_result():
    shown, text = core.saved("W15")["example"], guide()
    assert f"*{shown['text up to the word']}*" in text
    for name in ("no edit", "wave"):
        row = shown["head 0.7 aims at"][name]
        assert f"{row['words later']} words later" in text
        assert f"*{row['there']}*" in text


def test_the_mistake_does_what_the_guide_says(model):
    result = w15.experiment(line_and_wave=broken(), count=6)
    edits, text = result["texts"]["random words"]["edits"], guide()
    both = edits["line and wave"]
    assert f"the probe still says {both['probe']:.0f}".replace("-", MINUS) in text
    aim = f"{both['aim']['mean']:+.1f}".replace("-", MINUS)
    assert f"the heads' aim moves by {aim}" in text
    assert w15.draw(core.readable(result)).axes
