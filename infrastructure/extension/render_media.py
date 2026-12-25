"""Display extension-local teaching figures without requiring a published branch."""

from __future__ import annotations

import base64
import re
from html import escape
from pathlib import Path

from infrastructure.extension.page_links import rewrite_page_links

_LOCAL_IMAGE = re.compile(
    r'''src=(?P<quote>["'])(?P<path>\.\./\.\./exercises/[\w./-]+/media/[\w.-]+\.(?:png|svg))(?P=quote)'''
)
_INSTRUCTION_IMAGE = re.compile(
    r"!\[(?P<alt>[^\]\n]*)\]\((?P<path>\.\./\.\./instructions/assets/[\w.-]+\.(?:png|svg))\)"
)


def inline_page_media(text: str, markdown_path: Path) -> str:
    """Embed PNG/SVG figures from the chapter's exercises and instruction assets."""
    markdown_path = Path(markdown_path).resolve()
    text = rewrite_page_links(text, markdown_path)
    chapter = markdown_path.parents[2]

    def data_uri(source: Path, allowed: Path) -> str:
        path = source.resolve()
        if not path.is_relative_to(allowed):
            raise ValueError(f"Teaching figure resolves outside {allowed.relative_to(chapter)}")
        mime = "image/png" if path.suffix == ".png" else "image/svg+xml"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"

    def replace_exercise_image(match: re.Match[str]) -> str:
        uri = data_uri(markdown_path.parent / match["path"], chapter / "exercises")
        quote = match["quote"]
        return f"src={quote}{uri}{quote}"

    def replace_instruction_image(match: re.Match[str]) -> str:
        source = markdown_path.parent / match["path"]
        if source.is_symlink():
            raise ValueError("Teaching instruction asset uses a symlink")
        uri = data_uri(source, chapter / "instructions/assets")
        return f'<img src="{uri}" alt="{escape(match["alt"])}">'

    text = _LOCAL_IMAGE.sub(replace_exercise_image, text)
    return _INSTRUCTION_IMAGE.sub(replace_instruction_image, text)
