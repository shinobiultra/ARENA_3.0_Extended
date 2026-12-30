"""How `head_costs.csv` was made. You don't need it for the lesson.

    python head_costs.py --prompts fixed --runs 1 --steps 64000 143000

prints the rows for these checkpoints. Without arguments it measures everything in the file: 107 checkpoints, about
5 GB of downloads. With `--double` it computes in 64 bits, to see how much rounding matters.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch as t

sys.path.append(str(Path(__file__).resolve().parents[1]))
import part2_induction_head_emergence.utils as utils

STEPS = [1000, 2000, 3000, 5000, 8000, 16_000, 32_000, 64_000, 143_000]
MORE_STEPS = sorted({*STEPS, 48_000, 56_000, 72_000, 80_000, 96_000, 112_000, 128_000, 142_000})
COLUMNS = "prompts run step prompt_set head correct margin pairs_right correct_without cost looks".split()


def last_logits(model, tokens, hooks=()):
    with t.inference_mode(), model.hooks(fwd_hooks=list(hooks)):
        resid = model(tokens, stop_at_layer=model.cfg.n_layers)
        return model.unembed(model.ln_final(resid[:, -1:]))[:, -1]


def measure(model, prompts, right, wrong):
    """One row per head: right answers, the lead of the right word, and what both lose without the head."""
    tokens, rows = t.tensor(prompts), t.arange(len(prompts))
    right, wrong = (t.as_tensor(np.broadcast_to(p, len(prompts)).copy()) for p in (right, wrong))
    answers = tokens[rows, right]

    def score(hooks=()):
        logits = last_logits(model, tokens, hooks)
        return int((logits.argmax(-1) == answers).sum()), logits[rows, answers] - logits[rows, tokens[rows, wrong]]

    correct, margin = score()
    with t.inference_mode():
        _, cache = model.run_with_cache(tokens, names_filter=lambda name: name.endswith("hook_pattern"))
    for layer in range(model.cfg.n_layers):
        pattern = cache["pattern", layer][rows, :, -1]
        for head in range(model.cfg.n_heads):

            def remove(z, hook, head=head):
                z = z.clone()
                z[:, -1, head] = z[:, -1, head].mean(0)
                return z

            correct_without, margin_without = score([(f"blocks.{layer}.attn.hook_z", remove)])
            yield {
                "head": layer * model.cfg.n_heads + head,
                "correct": correct,
                "margin": f"{margin.mean():.4f}",
                "pairs_right": f"{(margin > 0).double().mean():.4f}",
                "correct_without": correct_without,
                "cost": f"{(margin - margin_without).mean():.4f}",
                "looks": f"{(pattern[rows, head, right] - pattern[rows, head, wrong]).mean():.3f}",
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", choices=["fixed", "varied"])
    parser.add_argument("--runs", type=int, nargs="+", default=range(10))
    parser.add_argument("--steps", type=int, nargs="+", default=STEPS)
    parser.add_argument("--double", action="store_true")
    args = parser.parse_args()
    if args.prompts is None and (args.runs != range(10) or args.steps != STEPS):
        parser.error("choose --prompts fixed or varied as well")
    tokenizer = utils.load_tokenizer()
    if args.prompts:
        plan = [(args.prompts, run, step) for run in args.runs for step in args.steps]
    else:
        plan = [("fixed", 1, step) for step in MORE_STEPS] + [("varied", run, step) for run in range(10) for step in STEPS]
    writer = csv.DictWriter(sys.stdout, COLUMNS, lineterminator="\n")
    writer.writeheader()
    for kind, run, step in plan:
        model = utils.load_pythia(run, step)
        model = model.double() if args.double else model
        draw = utils.draw_word_prompts if kind == "fixed" else utils.draw_varied_prompts
        for name, seed in (("A", 0), ("B", 1)):
            for row in measure(model, *draw(tokenizer, seed=seed)):
                writer.writerow({"prompts": kind, "run": run, "step": step, "prompt_set": name, **row})
        sys.stdout.flush()
