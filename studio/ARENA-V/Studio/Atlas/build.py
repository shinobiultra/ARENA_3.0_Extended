"""Build the local syllabus and verify all experiment cards against the pinned route."""

import ast
import csv
import re
import sys
from pathlib import Path

here = Path(__file__).resolve().parent


def read(name):
    return (here / name).read_text(encoding="utf-8")


def rows(name):
    return list(csv.DictReader(read(name + '.csv').splitlines(keepends=True)))


def atlas():
    route = rows('route')
    cards = {}
    for book, size in [('Base', 48), ('Methods', 37), ('Science', 32), ('Modalities', 20)]:
        items = rows(book)
        assert len(items) == size
        for row in items:
            k = row.pop('id')
            assert k not in cards and len(row) == 9 and all(row.values()), k
            assert row['anchor'].startswith('https://'), k
            assert len(row['pseudocode'].splitlines()) >= 5, k
            ast.parse(row['pseudocode'])
            cards[k] = row
    stages = {}
    seen = set()
    core = set()
    for seq, r in enumerate(route):
        k = r['id']
        needs = r['needs'].split()
        assert re.fullmatch(r'[0-9u.]+', k)
        assert set(needs) <= seen, (k, needs)
        if r['slot'] == 'core':
            assert set(needs) <= core, (k, needs)
            core.add(k)
        assert r['url'].startswith('https://') and k in cards, k
        r.update(seq=seq, needs=needs, stage=int(r['stage']))
        stages[r['stage']] = r['stage_name']
        seen.add(k)
    assert seen == set(cards) and len(seen) == 137 and len(route) == 139
    assert {r['id'] for r in route if r['parts']} == {'10.1', '11.2'}
    assert list(stages) == list(range(1, 19))
    paths = {}
    for line in read('paths.txt').splitlines():
        p, title, targets, exam, lab = line.split('|')
        direct = targets.split()
        assert p not in paths and set(direct) <= seen
        todo = set(direct)
        for r in reversed(route):
            if r['id'] in todo:
                todo.update(r['needs'])
        paths[p] = {
            "title": title,
            "direct": direct,
            "all": [k for k in dict.fromkeys(r['id'] for r in route) if k in todo],
            "exam": exam,
            "lab": lab,
        }
    return {"cards": cards, "route": route, "paths": paths, "stages": stages}


def first_visit(section):
    return section.replace(".", "-") + "-first"


def lesson_links(row):
    """Keep the original destination even when the current title has changed."""
    section = row["id"]
    source = row["source"]
    label = "Pinned lesson" if source == "extension" else source.capitalize() + " lesson"
    links = [f"[{label}]({row['url']})"]
    if source == "extension":
        # Reader URLs count the introduction as page 1. On a return visit
        # start at the numbered part itself (e.g. part 3 is reader page 4).
        first = int(row["parts"].partition("-")[0] or 1)
        page = 1 if first == 1 else first + 1
        reader = "http://127.0.0.1:18505/"
        links.append(f"[Current lesson]({reader}?section={section}&part={page})")
        if section == "6.4":
            links.append("[Follow with 8.7](#8-7-first)")
        if section == "12.1":
            links.append(f"[New option · 12.8 Adversarial Images]({reader}?section=12.8&part=1)")
    return links


def export(check):
    data = atlas()
    index = [
        "# Experiment handbook",
        "",
        (
            "Pick a question and write down a prediction and one way it could fail. "
            "Then open **Forecast and intuition** and compare the reasoning with yours. "
            "Use the control to decide what you could still claim if your prediction failed."
        ),
        "",
        (
            "Each research anchor points to a source that motivated the question. "
            "The experiments, forecasts and pass criteria are Studio proposals. "
            "The Python sketches are pseudocode. You will need to implement the task-specific helpers."
        ),
        "",
        (
            "See [the syllabus](README.md) for pacing or use **Syllabus** in the [desk](../../STUDY.html). "
            "Each **Pinned lesson** preserves the original reference. "
            "For **Current lesson** links, [start the local reader](README.md#current-course)."
        ),
        "",
    ]
    for n, title in data["stages"].items():
        index.append(f"- [Stage {n} · {title}](#stage-{n})")

    stage = 0
    seen = set()
    for row in data["route"]:
        section = row["id"]
        card = data["cards"][section]
        if stage != row["stage"]:
            stage = row["stage"]
            index.extend(
                [
                    "",
                    f'<a id="stage-{stage}"></a>',
                    "",
                    f"## Stage {stage} · {row['stage_name']}",
                    "",
                ]
            )
        if section not in seen:
            index.extend([f'<a id="{first_visit(section)}"></a>', ""])
        title = f"### {section} · {row['title']}"
        if row["parts"]:
            start, _, end = row["parts"].partition("-")
            title += f" · parts {start}–{end}" if end else f" · from part {start}"
        links = [*lesson_links(row), row["slot"], f"[Research anchor]({card['anchor']})"]
        index.extend([title, "", " · ".join(links), ""])
        if section in seen:
            index.extend(
                [
                    (
                        f"Return to the [first visit](#{first_visit(section)}). "
                        "Finish the remaining parts of the original lesson, then defend the proposal on an unseen case."
                    ),
                    "",
                ]
            )
            continue
        seen.add(section)
        if row["needs"]:
            background = [f"[{k}](#{first_visit(k)})" for k in row["needs"]]
            index.extend(["Background · " + " · ".join(background), ""])
        index.extend(
            [
                f"**{card['question']}**",
                "",
                "<details><summary>Forecast and intuition</summary>",
                "",
                # Escape inequalities such as 0<m<B inside Markdown-enabled HTML.
                card["forecast"].replace("<", "&lt;"),
                "",
                card["derivation"].replace("<", "&lt;"),
                "",
                "</details>",
                "",
                "```python",
                card["pseudocode"],
                "```",
                "",
            ]
        )
        for field, label in [
            ("control", "Try to break it"),
            ("artifact", "Hand in"),
            ("transfer", "Transfer"),
            ("budget", "Compute"),
        ]:
            index.extend([f"**{label}** · {card[field]}", ""])
    text = "\n".join(index)
    if check:
        assert read("Handbook.md") == text
    else:
        (here / "Handbook.md").write_text(text, encoding="utf-8", newline="\n")
    print(
        len(data["cards"]),
        "experiments,",
        len(data["paths"]),
        "focused routes,",
        len(data["route"]),
        "lesson stops",
    )


if __name__ == "__main__":
    export("--check" in sys.argv)
