"""Keep image-heavy extension notebooks portable with compact embedded figures."""

from __future__ import annotations

import base64
import re
from functools import cache
from io import BytesIO
from pathlib import Path

import nbformat
from PIL import Image

# Existing media PNGs stay the full-resolution figures for the instruction pages.
COMPACT_SECTIONS = frozenset({"12.2", "12.3", "12.7", "13.1", "13.4"})
# Only these image grids need lossy previews. Keep plots and measurements lossless.
JPEG_QUALITY = {
    ("12.2", "attack_gallery.png"): 98,
    ("12.7", "sam_edits.png"): 99,
    ("12.7", "dog_matches.png"): 98,
    ("13.4", "one_feature_one_change.png"): 98,
    ("13.4", "clamped_pictures.png"): 98,
    ("13.4", "feature_gallery.png"): 98,
}
PNG_SRC = re.compile(r"""(\bsrc=["'])data:image/png;base64,([A-Za-z0-9+/=]+)(?=["'])""")


def _encode_figure(png: bytes, *, webp: bool, jpeg_quality: int | None) -> tuple[str, bytes]:
    """Choose the smallest encoding while keeping geometry and, by default, all pixels."""
    candidates = [("png", png)]
    with Image.open(BytesIO(png)) as source:
        # Matplotlib figures use opaque RGBA. RGB preserves the displayed pixels and saves bytes.
        # Leave other image modes, colour profiles and transparency metadata intact.
        if source.mode not in {"RGB", "RGBA"} or source.info.keys() - {"dpi", "Software"}:
            return candidates[0]
        if source.mode == "RGBA" and source.getchannel("A").getextrema() == (255, 255):
            source = source.convert("RGB")

        with BytesIO() as output:
            source.save(output, format="PNG", optimize=True)
            candidates.append(("png", output.getvalue()))
        if webp:
            with BytesIO() as output:
                source.save(output, format="WEBP", lossless=True, quality=100, method=6, exact=True)
                candidates.append(("webp", output.getvalue()))
        if jpeg_quality and source.mode == "RGB":
            with BytesIO() as output:
                try:
                    source.save(
                        output,
                        format="JPEG",
                        quality=jpeg_quality,
                        subsampling=0,
                        optimize=True,
                        progressive=True,
                    )
                except OSError:
                    # High-entropy variants can exhaust Pillow's progressive JPEG buffer.
                    pass
                else:
                    candidates.append(("jpeg", output.getvalue()))
    return min(candidates, key=lambda candidate: len(candidate[1]))


def compact_notebook_figures(
    section: str, exercises: Path, solutions: Path, media_dir: Path
) -> None:
    """Compact displays of saved PNGs in the notebooks without editing the saved media.

    The exercise previews are HTML. For solutions, WebP also needs HTML because the
    classic and Lab HTML exporters do not render a standalone image/webp MIME bundle.
    This only handles PNG inputs, so an already compacted solution is carried over as-is.
    """
    if section not in COMPACT_SECTIONS:
        return

    saved_figures = {path.read_bytes(): path.name for path in media_dir.glob("*.png")}

    @cache
    def compact(encoded_png: str) -> tuple[str, str]:
        png = base64.b64decode(encoded_png)
        name = saved_figures.get(png)
        if name is None:
            return "png", encoded_png
        jpeg_quality = JPEG_QUALITY.get((section, name))
        file_format, encoded = _encode_figure(
            png,
            webp=section != "12.2" and jpeg_quality is None,
            jpeg_quality=jpeg_quality,
        )
        return file_format, base64.b64encode(encoded).decode("ascii")

    def rewrite_src(match: re.Match[str]) -> str:
        file_format, encoded = compact(match[2])
        return f"{match[1]}data:image/{file_format};base64,{encoded}"

    for path in (exercises, solutions):
        notebook = nbformat.read(path, as_version=4)
        for cell in notebook.cells:
            for output in cell.get("outputs", []):
                data = output.get("data", {})
                if "text/html" in data:
                    data["text/html"] = PNG_SRC.sub(rewrite_src, data["text/html"])
                elif "image/png" in data and "image/png" not in output.get("metadata", {}):
                    file_format, encoded = compact(data["image/png"])
                    del data["image/png"]
                    if file_format == "webp":
                        data["text/html"] = f'<img src="data:image/webp;base64,{encoded}">'
                    else:
                        data[f"image/{file_format}"] = encoded
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
