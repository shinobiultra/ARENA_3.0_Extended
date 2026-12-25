"""Rewrap over-long prose lines in an extension master's markdown cells at sentence boundaries.

Usage: python rewrap_master.py MASTER.py [MASTER.py ...]
Only lines inside markdown cells (r'''...''' after '# ! CELL TYPE: markdown') are touched. Tables, headings,
fenced code, HTML and math-display lines are left alone. Every cell must render to identical HTML with
markdown-it (CommonMark) before and after, or the file is not written.
"""

import re
import sys

from markdown_it import MarkdownIt

LIMIT = 300
TARGET = 260
SENT = re.compile(r"(?<=[.!?:;])\s+(?=[A-Z*_\[(`$\"'0-9])")
MD = MarkdownIt("commonmark")
CELL = re.compile(r"(# ! CELL TYPE: markdown\n(?:# ![^\n]*\n)*\n?r''')(.*?)(''')", re.S)


def norm(html: str) -> str:
    return re.sub(r"\s+", " ", html)


def split_line(line: str) -> list[str]:
    stripped = line.lstrip()
    if stripped.startswith(("|", "#", "<", "```", "$$", "    ")) or line.startswith("    "):
        return [line]
    m = re.match(r"^(\s*(?:>\s*)*(?:[-*+]\s+|\d+[.)]\s+)?)", line)
    prefix = m.group(1)
    if ">" in prefix:
        cont = re.match(r"^(\s*(?:>\s*)+)", prefix).group(1)
        rest_prefix = prefix[len(cont):]
        cont = cont + " " * len(rest_prefix)
    else:
        cont = " " * len(prefix)
    body = line[len(prefix):]
    pieces = SENT.split(body)
    out, cur = [], ""
    for p in pieces:
        if cur and len(cur) + 1 + len(p) > TARGET:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}" if cur else p
    out.append(cur)
    if len(out) == 1:
        return [line]
    return [prefix + out[0]] + [cont + o for o in out[1:]]


def rewrap_cell(text: str) -> str:
    lines, out, fence, pre = text.split("\n"), [], False, False
    for line in lines:
        if line.lstrip().startswith("```"):
            fence = not fence
        if "<pre" in line:
            pre = True
        if not fence and not pre and len(line) > LIMIT:
            out.extend(split_line(line))
        else:
            out.append(line)
        if "</pre>" in line:
            pre = False
    return "\n".join(out)


def main() -> int:
    bad = 0
    for path in sys.argv[1:]:
        src = open(path, encoding="utf-8").read()
        changed = 0

        def sub(m):
            nonlocal changed, bad
            new = rewrap_cell(m.group(2))
            if new != m.group(2):
                if norm(MD.render(new)) != norm(MD.render(m.group(2))):
                    bad += 1
                    print(f"{path}: HTML differs in a cell starting {m.group(2)[:60]!r}; left as is")
                    return m.group(0)
                changed += 1
            return m.group(1) + new + m.group(3)

        out = CELL.sub(sub, src)
        if out != src:
            open(path, "w", encoding="utf-8").write(out)
        left = sum(1 for cell in CELL.finditer(out) for ln in cell.group(2).split("\n") if len(ln) > 400)
        print(f"{path}: {changed} cells rewrapped; lines > 400 left in markdown cells: {left}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
