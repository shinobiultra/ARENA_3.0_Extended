"""The first four ARENA pages (0.0 to 0.3), as B01, B03 and B05 read them.

`saved_pages.json` holds their text of 30 December 2026. It comes from this repository's folder
chapter0_fundamentals/instructions/pages, which follows the original ARENA at commit 6a46100c. We
saved it, because the pages change and our results belong to this text.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
FILE = HERE / "saved_pages.json"


def read() -> list[str]:
    """The saved text, one string per page."""
    return json.loads(FILE.read_text(encoding="utf-8"))


def collect() -> list[str]:
    """Read today's pages. This is how we made the saved file.

    If you save them again, run every experiment again that reads them.
    """
    folder = HERE.parents[1] / "chapter0_fundamentals" / "instructions" / "pages"
    return [page.read_text(encoding="utf-8") for page in sorted(folder.glob("*.md"))[:4]]


if __name__ == "__main__":
    text = json.dumps(collect(), ensure_ascii=False, indent=1) + "\n"
    FILE.write_text(text, encoding="utf-8")
