# Disparities · Who is heard, who gets flagged, who receives the result?

A generator, its ranker and its safety judge can each create a disparity. To locate one, start by deciding what counts as an event and which unit had an opportunity to experience it. Three paired notebooks teach how to audit a published table, diagnose an implausible calibration transfer and isolate a selection mechanism.

**Start here.** Read the first two stops of the [guided paper seminar](Seminar.md). Write one sentence about unwanted nudity in adult depictions that the cited evidence warrants, and one that would require new data. The [source and calculation ledger](Sources.md) contains exact locations, denominators, assumptions and expected results. Some linked publications include disturbing material. The local package contains no source imagery or sensitive prompts. The labs require no online services, checkpoints or personal records.

| Session | Exercise | Bring for review | Key |
|---|---|---|---|
| 80–105 min | [01 · Voices](01-Voices.ipynb) | All possible paired tables, a selection sensitivity curve in numbers and a critique of an overinterpreted code count | [Solutions](01-Voices-solutions.ipynb) |
| 110–135 min | [02 · Transport](02-Transport.ipynb) | An integer reconstruction of a published audit and a diagnostic that propagates calibration uncertainty | [Solutions](02-Transport-solutions.ipynb) |
| 120–155 min | [03 · Ranking](03-Ranking.ipynb) | A derivation, a finite intervention, a blocked bootstrap and an independent hard-selection replay | [Solutions](03-Ranking-solutions.ipynb) |

The estimates are planning aids. This is a follow-on to [Fairness](../Fairness/README.md). It assumes familiarity with conditional probability and the softmax derivative. For practice with denominator choices, use the [field guide](../Fairness/Fieldwork.md). For prediction before intervention, use [the CLIP replay](../Reading/Walkthroughs/Replay.md).

## Run locally

Use the [Studio environment](../requirements.txt). Open the extracted notebook in a fresh kernel from this directory, the Studio directory or the project root. Write forecasts before running the relevant checks. Complete each stub and rerun from the start before reading the matching key. Notebook outputs are cleared for active practice. For single-threaded checks on Linux, from this directory run

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python audit.py
```

The check validates the compact records and executes all three solutions in separate temporary CPU kernels. The retained files are unchanged. The examples use NumPy, SciPy and Matplotlib. The checker uses nbformat and nbclient. The [simulator](simulation.py) is small enough to inspect line by line.

## What the evidence can support

* Lab 01 reanalyzes survey responses and coded issues from two studies. A reported concern and an actual delivered image are different observations.
* Lab 02 reconstructs historical classifier outputs and possible validation counts. A pooled detector for five unsafe categories has no direct interpretation as an adult-nudity detector.
* Lab 03 introduces an entirely constructed adult-only metadata experiment. Its assignment of interactions to particular prompt words is a teaching device. No measured gender, racialization, age or occupation effect in a real system follows from the simulation.

The work makes no claim about current population prevalence. For a real audit, use the [dry run](Seminar.md#dry-run-for-a-larger-authorized-audit) to determine which unit, service stage, reference judgments and comparison population you actually have.

## Return without the key

| When | Retrieval task | Full credit |
|---|---|---|
| Day 2 | Derive the minimum and maximum number choosing both survey options. | Construct both tables and name the extra aggregate that resolves the ambiguity. |
| Day 9 | Reconstruct the binary judge’s possible false positives. | State all assumptions about rounding, the test split and reference labels. Give a transfer failure that requires no software bug. |
| Day 30 | Derive the softmax covariance and give an example where a hard policy has zero local derivative but a large finite change. | Include one control for altered service availability and one control for changed candidate quality. |
| Day 60 | Design an occupational bias audit with a held-out benign shift. | Defend a user-relevant endpoint, target weights, per-cell sample budget, ethical data source and decision threshold. Explain what happens if reference calibration fails. |
