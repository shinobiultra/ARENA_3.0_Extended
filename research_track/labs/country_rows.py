"""Which countries change when we copy a state instead of typing the name?

Read the saved rows by default. Use --replay to compare with a cached GPT-2 on CPU.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "blocks" / "B11" / "results"
GERMANY, PAIRED = "w04b_germany.csv", "w55_first_token.csv"
Rows = list[dict[str, str]]


def read(name: str) -> Rows:
    with (RESULTS / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def germany() -> Rows:
    """Keep W04b's top token at the initial filter and at each subsequent copy."""
    from research_track.blocks.B01 import w04, w04b

    class RecordedStudy(w04b.Study):
        def finish(self, states):
            logits = super().finish(states)
            self.best = logits.argmax(-1)
            return logits

        def outcome(self, donors, further=1):
            counts = super().outcome(donors, further)
            # Undo the roll so each hit belongs to the donor, not the recipient.
            hits = self.best.roll(further) == self.capitals
            return {**counts, "hits": hits.tolist()}

    study = RecordedStudy("GPT-2", "Germany")
    table = w04.table()
    unedited = study.best.tolist()
    outcomes = w04b.main_rows(study, w04b.corrected)
    steps = {"wine": w04b.RAW, "random": w04b.RANDOM, "shared": w04b.SHARED, "prompt": w04b.REAL}
    index = {name: i for i, name in enumerate(study.countries)}
    rows = []
    for (name, capital), token in zip(table, unedited, strict=True):
        i = index.get(name)
        row = {
            "country": name,
            "capital": capital,
            "unedited": study.model.tokenizer.decode(token).strip(),
            "kept": str(int(i is not None)),
            "recipient": study.countries[i - 1] if i is not None else "",
        }
        for field, key in steps.items():
            row[field + "_hit"] = "" if i is None else str(int(outcomes[key]["hits"][i]))
        rows.append(row)
    return rows


def paired() -> Rows:
    """The unshortened 4 → 1 copy and typed-name arms of W55's not_on_the_list."""
    import torch

    from research_track.blocks.B11 import common, w55

    _, model = common.load()
    frame = w55.PROMPTS["capital"]
    prompt = w55.Prompt(frame, start=True)
    rows = []
    for cohort, answers in (("capital", w55.ANSWERS["capital"]), ("others", w55.OTHERS)):
        targets = w55.first_tokens(answers.values())
        states = w55.name_states(list(answers), space=True, start=True)[4]
        copied = prompt.complete(states, blocks=1)[:, 0]
        for name, target, copy in zip(answers, targets.tolist(), copied.tolist(), strict=True):
            text = frame.replace(" x ", f" {name} ")
            scores = model(torch.tensor([common.tokens(text)])).logits[0, -1]
            typed = int(scores.argmax())
            c, t = int(copy == target), int(typed == target)
            rows.append(
                {
                    "cohort": cohort,
                    "country": name,
                    "capital": answers[name],
                    "target_id": str(target),
                    "copy_id": str(copy),
                    "typed_id": str(typed),
                    "copy_hit": str(c),
                    "typed_hit": str(t),
                    "copy_minus_typed": str(c - t),
                }
            )
    return rows


def replay() -> dict[str, Rows]:
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch

    from research_track.blocks.B01 import decoders
    from research_track.blocks.B11 import common

    pin = ("gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e")
    if decoders.MODELS["GPT-2"] != pin or (common.MODEL, common.REVISION) != pin:
        raise ValueError("This replay needs the original GPT-2 revision. See COUNTRY_ROWS.md.")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    with torch.no_grad():
        first = germany()
        decoders.load.cache_clear()
        return {GERMANY: first, PAIRED: paired()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="run both studies offline on CPU")
    parser.add_argument("--save-to", type=Path, help="write replayed CSVs into a new directory")
    args = parser.parse_args()
    if args.save_to and not args.replay:
        parser.error("--save-to requires --replay")
    if args.save_to and args.save_to.exists():
        parser.error("--save-to needs a new directory")
    saved = {name: read(name) for name in (GERMANY, PAIRED)}
    rows = replay() if args.replay else saved
    if args.save_to:
        args.save_to.mkdir(parents=True, exist_ok=False)
        for name, table in rows.items():
            with (args.save_to / name).open("x", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, table[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(table)

    excluded = [r["country"] for r in rows[GERMANY] if r["kept"] == "0"]
    total = len(rows[GERMANY])
    print(
        f"W04b kept {total - len(excluded)} of {total}. Excluded {', '.join(excluded) or 'none'}."
    )
    for cohort, label in (("capital", "original"), ("others", "extra")):
        group = [r for r in rows[PAIRED] if r["cohort"] == cohort]
        print(f"W55, {len(group)} {label} names")
        for arm, sign in (("copy", "1"), ("typed", "-1")):
            hits = sum(int(r[arm + "_hit"]) for r in group)
            only = [r["country"] for r in group if r["copy_minus_typed"] == sign]
            print(f"  {arm} {hits}/{len(group)}   ({arm} only, {', '.join(only) or 'none'})")
    print("Check the first token for Kenya in research_track/blocks/B11/results/COUNTRY_ROWS.md")
    if args.replay:
        changed = [name for name in rows if rows[name] != saved[name]]
        if changed:
            raise SystemExit(f"Rows differ from the saved evidence in {', '.join(changed)}.")
        print("Both tables match the saved rows.")


if __name__ == "__main__":
    main()
