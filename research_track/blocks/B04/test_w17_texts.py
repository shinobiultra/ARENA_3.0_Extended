"""Checks of W17's longer run: other texts for PCA, the price in bits, and the ranks."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

from . import build_notebooks, course_text, w17_texts, w17b, w17c
from . import gpt2_core as core


def test_a_code_spends_few_bits_on_common_values():
    """Three of four values are 0, so a 0 takes about 0.4 bits and a 1 takes 2."""
    others = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(1000)[:, None]
    bits = w17_texts.lengths(torch.tensor([[0.0], [1.0]]), others)
    assert bits.flatten().tolist() == pytest.approx([0.415, 2.0], abs=0.001)


def test_every_column_has_its_own_code():
    others = torch.stack([torch.zeros(4000), torch.arange(4000) % 2.0], dim=1)
    bits = w17_texts.lengths(torch.tensor([[0.0, 0.0], [0.0, 1.0]]), others)
    assert bits[:, 0].max() < 0.01
    assert bits[:, 1].tolist() == pytest.approx([1, 1], abs=0.001)


def test_a_new_value_can_still_be_written():
    bits = w17_texts.lengths(torch.tensor([[-3.0], [0.0]]), torch.zeros(1000, 1))
    assert 10 < bits[0] < 20 and bits[1] < 0.01


def test_no_code_beats_the_entropy():
    """On the texts that it comes from, the code is as short as it can be."""
    values = torch.randn(20000, 1, generator=torch.Generator().manual_seed(0)).round()
    _, counts = values.unique(return_counts=True)
    chances = counts / counts.sum()
    entropy = -(chances * chances.log2()).sum().item()
    own = w17_texts.lengths(values, values).mean().item()
    assert entropy <= own + 1e-4 and own == pytest.approx(entropy, abs=0.001)


def test_the_first_set_of_pages_is_the_one_of_the_week():
    try:
        pieces = course_text.windows()[12:]
    except OSError:
        pytest.skip("GPT-2's tokenizer is not in the local cache")
    week = course_text.windows(12 + w17b.FIT_PAGES)[12:]
    assert torch.equal(pieces[: w17_texts.PIECES], week)
    assert len(pieces) >= max(w17_texts.SETS * w17_texts.PIECES, w17_texts.CODING)
    rows, before = core.saved("W17_texts")["sets"], core.saved("W17c")[w17c.DICTIONARY]
    first, week = rows[w17_texts.PAGES][0], before["PCA at its error"]
    assert first["directions"] == week["directions"]
    assert first["right words"]["mean"] == week["right words"]["mean"]


def test_the_sets_and_the_code_use_different_web_texts():
    result = core.saved("W17_texts")
    assert result["web texts"] >= w17_texts.SETS * w17_texts.PIECES + w17_texts.CODING
    assert all(len(rows) == w17_texts.SETS for rows in result["sets"].values())


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W17_texts"), build_notebooks.exercise_text("W17c")

    def more(name):
        rows = [row["more than the dictionary"]["mean"] * 100 for row in result["sets"][name]]
        return round(min(rows)), round(max(rows))

    counts = [row["directions"] for rows in result["sets"].values() for row in rows]
    (low, high), (least, most) = more(w17_texts.PAGES), more(w17_texts.WEB)
    prices = [
        w17_texts.cheapest(rows)["bits"]
        for source in (w17_texts.PAGES, w17_texts.WEB)
        for rows in result["bits"][source].values()
    ]
    assert 500 <= min(prices) and max(prices) <= 600
    for source, label in ((w17_texts.PAGES, "Our pages"), (w17_texts.WEB, "Web text")):
        rows = result["bits"][source]
        dictionary = w17_texts.cheapest(rows[w17c.DICTIONARY])
        pca = w17_texts.cheapest(rows["PCA"])
        assert f"| {label} | {dictionary['bits']:.0f} | {pca['bits']:.0f} |" in text
    ranks = result["ranks"]
    shares, added = ranks["share of the difference"], ranks["added"]

    def percent(row):
        return f"{row['right words']['right'] / row['right words']['of']:.0%}"

    ours, same = added["the difference's"], added["same error"]
    quotes = [
        f"PCA {min(counts)} to {max(counts)} for the same error in the second pass",
        f"PCA gets {-low} points fewer to {high} more than the dictionary",
        f"and {least} to {most} more if it learned from web text (ten sets)",
        f"take about {round(result['bits']['naming the features'], -1):.0f} bits",
        f"{w17_texts.GOAL:.0%} right words cost roughly 500 to 600 bits per word either way",
        f"directions from our pages hold {shares[w17c.NOTHING]:.1%} of this difference",
        f"with repeated lists it's {shares[w17c.REPEATED]:.1%}",
        f"Take the {w17_texts.EXTRA} leading directions of the differences themselves. Add them to the {w17c.KEPT} from our pages",
        f"to {percent(ours)}. (Much of this is simply less error",
        f"PCA's own directions give {percent(same)} at that error",
        f"it takes {same['directions']:.0f} of them instead of {ours['directions']:.0f}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert abs(ours["explained"] - same["explained"]) < 0.005


def test_the_summary_shows_every_set():
    shown = w17_texts.summary(core.saved("W17_texts"))
    assert shown.count("web text  ") >= w17_texts.SETS and "Naming a word's features" in shown
