"""A prediction must be possible before the reveal in the guide and in both books."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("block", "file", "question", "result"),
    [
        ("B03", "README.md", "Working with sound and video?", "K(K+1)/2"),
        ("B05", "EXERCISE.md", "Suppose a picture generator fails", "151 (37.8%)"),
        ("B06", "README.md", "Returning to the W15 bells?", "A1 → V2"),
        ("B10", "README.md", "What if you kept only the successes?", "2√2/π"),
    ],
)
def test_forecast_precedes_folded_evidence(block, file, question, result):
    folder = ROOT / "blocks" / block
    sources = [(folder / file).read_text(encoding="utf-8")]
    for edition in ("exercises", "solutions"):
        (book,) = folder.glob(f"*_{edition}.ipynb")
        cells = json.loads(book.read_text(encoding="utf-8"))["cells"]
        sources.append(
            "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
        )
    for source in sources:
        assert source.count(question) == 1
        before, _, after = source.partition(question)
        assert before.count("<details>") == before.count("</details>")
        prompt, fold, reveal = after.partition("<details>")
        assert fold and result not in prompt
        assert result in reveal.partition("</details>")[0]


def test_bells_and_crossings_keep_the_original_readings():
    transfer = json.loads((ROOT / "transfer.json").read_text(encoding="utf-8"))
    task = transfer["W30"]["task"]
    assert "A62" in task and "L19" in task
    plan = json.loads((ROOT / "blocks/B10/weeks.json").read_text(encoding="utf-8"))
    assert plan["weeks"]["W49"]["focus"] == "G23"
    returns = plan["targets"]["G23"]
    assert [returns[k] for k in ("introduced", "r2", "r3")] == [49, 51, 56]
