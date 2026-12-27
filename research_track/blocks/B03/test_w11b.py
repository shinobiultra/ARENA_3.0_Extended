"""Check W11's second exercise against wrong answers, the models and its saved results."""

import inspect
import re
from textwrap import dedent
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import decoders, texts, w11_models, w11b
from . import gpt2_core as core

README = (core.HERE / "README.md").read_text(encoding="utf-8")
MINUS = "\N{MINUS SIGN}"


@pytest.fixture(scope="module", params=w11b.MODELS)
def model(request):
    try:
        return decoders.load(request.param)
    except OSError:
        pytest.skip(f"{request.param} is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w11b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_reading_strength"]


# The exercise


def by_pushing(readers):
    """Take the definition at its word: push one coordinate at a time and measure the output."""
    rows = []
    for gains in (lambda gain: gain, torch.ones_like):
        total = torch.zeros(len(readers[0][0]))
        for gain, weights in readers:
            pushed = torch.eye(len(gain)) * gains(gain)
            strength = (pushed @ weights).square().sum(1).sqrt()
            total += (strength / strength.quantile(0.5)) ** 2
        rows.append((total / len(readers)).sqrt())
    return torch.stack(rows)


def in_double_precision(readers):
    return w11b.reading_strength([(gain.double(), weights.double()) for gain, weights in readers])


@pytest.mark.parametrize("answer", [w11b.reading_strength, by_pushing, in_double_precision])
def test_check_accepts_correct_answers(answer):
    w11b.check(answer)


def with_readers(change):
    return lambda readers: w11b.reading_strength([change(*reader) for reader in readers])


def plain_mean(readers):
    rows = []
    for use in (True, False):
        lengths = [w.norm(dim=1) * (g.abs() if use else 1) for g, w in readers]
        rows.append(torch.stack([one / one.median() for one in lengths]).mean(0))
    return torch.stack(rows)


def with_signed_gains(readers):
    rows = []
    for use in (True, False):
        lengths = [w.norm(dim=1) * (g if use else 1) for g, w in readers]
        rows.append(torch.stack([one / one.median() for one in lengths]).mean(0))
    return torch.stack(rows)


def second_row_with_the_old_median(readers):
    first = w11b.reading_strength(readers)[0]
    relative = [w.norm(dim=1) / (w.norm(dim=1) * g.abs()).median() for g, w in readers]
    return torch.stack([first, torch.stack(relative).square().mean(0).sqrt()])


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "drowns the others"),
        (with_readers(lambda gain, weights: (torch.ones_like(gain), weights)), "ignores the gains"),
        (lambda readers: w11b.reading_strength(readers).flip(0), "other way round"),
        (plain_mean, "root of the mean square"),
        (with_signed_gains, "A gain can be negative"),
        (with_readers(lambda gain, weights: (gain**2, weights)), "Not yet, first row"),
        (second_row_with_the_old_median, "Not yet, second row"),
        (lambda readers: w11b.reading_strength(readers[:3]), "Not yet, first row"),
        (with_readers(lambda gain, weights: (gain.clamp(-3, 3), weights)), "Not yet, first row"),
        (lambda readers: w11b.reading_strength(readers)[0], r"\[2, width\]"),
        (lambda readers: None, r"\[2, width\]"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w11b.check(mistake)


def test_the_broken_run_fits_the_experiment():
    stand_in = SimpleNamespace(experiment=inspect.signature(w11b.experiment).bind)
    call = eval(w11b.BROKEN_RUN, {"w11b": stand_in, "broken_reading_strength": broken()})
    assert call.arguments["reading_strength"].__name__ == "broken_reading_strength"


# The experiment


@torch.no_grad()
def test_the_readers_are_what_the_layers_read(model):
    """Push one coordinate of a normalized state: a layer's inputs move as its reader says."""
    after = model.at_depth(1 / 2)
    readers = w11b.later_readers(model, after)
    assert len(readers) == 2 * (model.layers - after) + 1
    block, step = model.blocks[after], torch.zeros(model.width)
    step[7] = 1.0
    if model.name == "GPT-2":
        moved = step * block.ln_1.weight @ block.attn.c_attn.weight
        gated = step * block.ln_2.weight @ block.mlp.c_fc.weight
    else:
        heads, mlp = block.self_attn, block.mlp
        normed = step * block.input_layernorm.weight
        moved = torch.cat([part(normed) for part in (heads.q_proj, heads.k_proj, heads.v_proj)])
        normed = step * block.post_attention_layernorm.weight
        gated = torch.cat([mlp.gate_proj(normed), mlp.up_proj(normed)])
    for (gain, weights), wanted in zip(readers[:2], (moved, gated), strict=True):
        assert_close((step * gain) @ weights, wanted, atol=1e-5, rtol=1e-4)


@torch.no_grad()
def test_an_edit_does_what_a_hook_on_the_stock_model_does(model):
    after, axis = model.at_depth(1 / 2), 7
    tokens = w11b.passages(model, words=10)[:14]
    panel = w11b.Panel(model, tokens, after)
    erased = panel.words.clone()
    erased[..., axis] = 0

    def edit(block, args, kwargs):
        state = args[0].clone()
        state[:, 1:, axis] = 0
        return (state, *args[1:]), kwargs

    hook = model.blocks[after].register_forward_pre_hook(edit, with_kwargs=True)
    try:
        expected = model.model(tokens[: len(erased)]).logits[:, 1:]
    finally:
        hook.remove()
    assert_close(panel.predict(erased), expected, atol=5e-3, rtol=1e-3)


@torch.no_grad()
def test_a_push_goes_as_far_as_the_edit(model):
    panel = w11b.Panel(model, w11b.passages(model, words=10)[:14], 2)
    erased = panel.words.clone()
    erased[..., 7] = 0
    distance = (erased - panel.words).norm(dim=-1)
    for pushed in panel.pushed(erased, 2):
        assert_close((pushed - panel.words).norm(dim=-1), distance, atol=1e-3, rtol=1e-3)


@torch.no_grad()
def test_nothing_changes_if_there_is_nothing_to_erase(model):
    """The two halves of an edit rebuild RMSNorm by hand. Check that on a coordinate that is 0."""
    if model.name == "GPT-2":
        pytest.skip("W11 does this for LayerNorm")
    after = model.at_depth(w11b.LATE)
    panel = w11b.Panel(model, w11b.passages(model, words=10)[:14], after)
    giant = int(panel.shares.argmax())
    full = w11b.one_change_at_a_time(panel, giant)
    assert full["the others grow by"] > 0.1
    assert min(full[part]["damage"] for part in ("coordinate lost", "others larger")) > 1
    panel.words[..., giant] = 0
    panel.before = w11b.texts.Baseline(panel.predict(panel.words))
    empty = w11b.one_change_at_a_time(panel, giant)
    assert empty["the others grow by"] == 0
    for part in ("coordinate lost", "others larger"):
        assert empty[part]["damage"] == pytest.approx(0, abs=1e-4)


@pytest.mark.parametrize("size", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize("precision", [torch.float32, torch.float64])
def test_a_tiny_state_feels_the_epsilon(size, precision):
    """Erase a coordinate that is 0 already. In a tiny state, RMSNorm's epsilon is most of what it
    divides by, so leaving it out would cost 13.5 here."""
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    norm = LlamaRMSNorm(2, eps=1e-5).requires_grad_(False)
    words = torch.tensor([[[0, size]] * 3], dtype=precision)
    panel: Any = SimpleNamespace(
        model=SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(norm=norm)), blocks=[]),
        after=0,
        words=words,
        before=texts.Baseline(norm(words)),
        predict=norm,
    )
    found = w11b.one_change_at_a_time(panel, 0)
    assert found["the others grow by"] == 0
    for part in ("coordinate lost", "others larger"):
        assert found[part]["damage"] == pytest.approx(0, abs=1e-6)
    # And if there is something to erase, the two changes differ.
    panel.words = words + torch.tensor([3 * size, 0])
    panel.before = texts.Baseline(norm(panel.words))
    found = w11b.one_change_at_a_time(panel, 0)
    assert found["coordinate lost"]["damage"] != found["others larger"]["damage"]


def test_places_count_from_one():
    values = torch.tensor([3.0, 1.0, 2.0])
    assert [w11b.place(values, axis) for axis in range(3)] == [3, 1, 2]
    assert [w11b.place(values, axis, largest=True) for axis in range(3)] == [1, 3, 2]


# The guide


def guide() -> str:
    """The text of the second exercise."""
    section = re.split(r"(?m)^## (?=W\d\d)", README)[1]
    return section.split("### Second exercise")[1].split("\n### ")[0]


WAYS = "gains and weights", "gains alone", "weights alone"


def shown(row):
    low, high = row["interval"]
    digits = 0 if row["damage"] > 200 else 1
    return f"{row['damage']:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def table_row(models, name, when, axis):
    """One line of the table: the strength, the damage from erasing and from a random push."""
    edits = models[name]["edits"][when][axis]
    return (
        f"| {edits['strength']:.2f} | {shown(edits['erased'])} | {shown(edits['pushed as far'])} |"
    )


def test_the_first_printout_answers_nothing_that_comes_later():
    """The second prediction asks what it costs to erase the coordinate that SmolLM2 reads least."""
    live = core.saved("W11b")
    assert not re.search("eras|push|damage", w11b.summary(live))
    assert "17 after 27 blocks" in w11b.second_summary(live)
    first, second = guide().split("w11b --second")
    question = first.split("**Make a second prediction:**")[1]
    assert not re.search(
        r"\d", question.split("```")[0].replace("after 27 blocks", "").replace("SmolLM2", "")
    )
    assert "About as much" in second


def test_guide_quotes_the_saved_results():
    live, more = core.saved("W11b"), core.saved("W11_models")
    text, models, fresh = guide(), more["models"], more["fresh"]
    first, second, third = live["GPT-2"]["least read"]
    small = live["SmolLM2"]["least read"][0]
    late = [one["size"]["after 11"] for one in (first, second, third)]
    shares = sorted(round(100 * size["share"]) for size in late)
    assert [one["axis"] for one in (first, second, third)] == [447, 481, 373]
    assert sorted(size["place"] for size in late) == [1, 2, 3]
    assert small["axis"] == 17
    now, then = small["size"].values()
    early = live["GPT-2"]["largest"]["after 6"][1]
    assert (early["axis"], early["place"]) == (64, live["GPT-2"]["coordinates"] - 1)
    quotes = [
        f"447 and 481 with a strength of {first['strength']:.2f}, and 373 with {third['strength']:.2f}",
        f"The next one has {live['GPT-2']['next strength']:.2f}",
        f"with {shares[0]}% to {shares[-1]}% of the squared length each",
        f"SmolLM2 reads 17 least ({small['strength']:.2f})",
        f"it's number {now['place']} by size",
        f"it's the largest, with {100 * then['share']:.0f}%",
        "after 6 blocks, 64 is GPT-2's second largest, and only one coordinate is read more strongly",
        "GPT-2's 447, after 6 blocks " + table_row(models, "GPT-2", "after 6", "447"),
        "SmolLM2's 507, after 15 " + table_row(models, "SmolLM2", "after 15", "507"),
        "SmolLM2's 17, after 27 " + table_row(models, "SmolLM2", "after 27", "17"),
        "Qwen2.5's 490, after 12 " + table_row(models, "Qwen2.5", "after 12", "490"),
        "Qwen2.5's 490, after 22 " + table_row(models, "Qwen2.5", "after 22", "490"),
        "Qwen2.5's 570, after 12 " + table_row(models, "Qwen2.5", "after 12", "570"),
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert then["place"] == 1
    for name, row in live.items():
        assert models[name]["least read"] == row["least read"], "The longer run repeats these."
        for when, edits in row["edits"].items():
            for axis, one in edits.items():
                assert models[name]["edits"][when][axis] == one
    printed = w11b.summary(live) + w11b.second_summary(live) + w11_models.summary(more)
    numbers = set(re.findall(r"(?<!Qwen)\d+\.\d+(?!\])", text)) - {"2.5"}
    assert not [number for number in numbers if number not in printed]
    plain = more["ordinary"]
    parts = live["SmolLM2"]["edits"]["after 27"]["17"]["one change at a time"]
    other = models["Qwen2.5"]["edits"]["after 22"]["490"]["one change at a time"]
    rows = [*models.values(), *fresh.values()]
    found = [sum(row["giants found"][way]["giants"] for row in rows) for way in WAYS]
    assert len(rows) == 6
    quotes = [
        f"all other coordinates come out {w11b.percent(other['the others grow by'])} larger",
        f"in every later layer, but keep 490, and that costs {other['others larger']['damage']:.0f}",
        f"but keep all the old lengths, and it's {other['coordinate lost']['damage']:.1f}",
        f"For 17, it's {parts['others larger']['damage']:.1f} against {parts['coordinate lost']['damage']:.1f}",
        f"The gains alone put {found[1]} of these 18 among the three least-read",
        f"both together find {found[0]}",
        f"For the {plain['coordinates']} ordinary coordinates of the first exercise",
        f"570 holds only {100 * models['Qwen2.5']['edits']['after 12']['570']['share']:.0f}%",
        f"(rank correlation {plain['rank correlation']:+.2f})",
        f"once in {min(row['coordinates'] for row in fresh.values()):,} tries or more",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert found[1] == found[2], "The guide says that both halves find equally many."
    for name in ("GPT-2 Medium", "Qwen3 1.7B"):
        sizes = [list(one["size"].values())[-1]["place"] for one in fresh[name]["least read"]]
        assert sorted(sizes) == [1, 2, 3]
    gemma = list(fresh["Gemma 3 1B"]["least read"][0]["size"].values())[-1]
    assert gemma["place"] == 1
    assert f"the least-read one holds {100 * gemma['share']:.0f}% of the squared length" in text
