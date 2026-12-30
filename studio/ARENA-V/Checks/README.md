# Offline numerical checks

Run from the extracted collection root. The programs use only local data. They do not download weights or invoke model APIs.

```bash
python Checks/verify.py
python Checks/verify.py --show
```

The second command also prints intermediate results. Individual programs run independently, for example `python Checks/audit.py`. Use a Python environment with NumPy, SciPy, Pillow and SymPy. The tested versions are in [requirements.txt](requirements.txt). Assertions must be enabled.

## Third edition · new calculations

The new scripts run through the same command. Run them after committing to an answer.

| Local program | What it checks |
|---|---|
| [pairing.py](pairing.py) | Mixed-cycle ceilings and witnesses, tied ranks, binary report-category bounds and log loss. |
| [info.py](info.py) | Conditional probe table, constrained optimum, confidence cost and planning arithmetic. |
| [equiv.py](equiv.py) · [support.py](support.py) | Transported edits, rotations, shears, joint laws and sharp repair costs. |
| [graph.py](graph.py) | The 29 qualified rows and the gap between finite endpoint checks and uniform approximation. |
| [learn.py](learn.py) | The 34-task roster, a pair of training regimes at two model sizes, 272 printed accuracy values, a greedy reweighting check against twelve linear programs, and exact enumeration of the dial tests. |
| [crossed.py](crossed.py) | Matched designs, variance targets, pair balance and an invisible three-factor interaction. |
| [judgebudget.py](judgebudget.py) · [ref56.py](ref56.py) | Combinatorial counts and an independent sequential probability recursion, with an adversarial lower bound. |
| [gallery.py](gallery.py) | Rounding stress test, completion from closed intervals and held-out transfer. Contains answers. |

## Start with the revised claims

| Test | What can go wrong |
|---|---|
| [W54 mixture and W52 missing corner](b11crit.py) · [W54 positions](windows.py) · [Fourteen rates](icl.py) | A fixed mixture misses. Separate strata still fit. A free hook does not clamp its output. An aggregate match hides positional damage. |
| [W52 subset screen](map.py) · [W17b scatter](pca.py) | Independent masks differ from random pairs. Corpus means rotate the fitted axis. The prediction mask covers only 23 positions. |
| [W44 and W45](monitor.py) · [First tickets](policy.py) | A ring at the first error may arrive after an earlier ticket. A cheaper lottery can improve two metrics without reducing tickets. |
| [W48 gain and printing](witness.py) | A pooled ratio can fail even under exact scene-level proportionality. A separately rounded interaction changes the feasible set. |
| [W56–60](billstest.py) | Lottery conditioning, rounding or panel composition can change the decision. |
| [Submission design](camera.py) · [Oral exam](trial.py) | A powered primary test can still fail a joint decision. Open the oral script after scoring. |

### Would the right questions still come back?

Run `python Checks/returns.py` from the extracted folder for the 20 negative controls. To compare a checkout read-only, append the path to its `research_track/blocks` directory. The script reads B11 and B12 only. Any difference needs review against the pinned draft. It may be intentional.

The [week list](../Evidence/weeks.csv) records the focus and ordered assignments for W51–60. The [return manifest](../Evidence/returns.csv) records 28 locally defined targets, modes, scheduled weeks and 84 text fingerprints. The script also compares reading metadata, reading task and target focus. It collapses whitespace in prose. G40 and G46 share a schedule, so exchanging their transfer texts preserves every count. The check names both affected IDs. It also rejects merged IDs such as a single string containing two assignment codes.

The positive test used the two week maps extracted from the rendered draft at `773909ae1`. Six listed IDs have no local definition here. Resolve them in the course-wide index. This comparison cannot certify all 60 weeks, 213 assignments and 732 returns, or check edited instructions, reading time, notebook rendering or the live branch.

## Earlier checks retained

| Question | Programs | Useful checkpoints |
|---|---|---|
| Can an ablation change its ranking with the measure? | [audit](audit.py), [focus](focus.py) | 4 invariant increases, 1 invariant decrease, 13 named reversals and 22 further scale-sensitive comparisons. The runner recomputes 40 displayed contrasts directly from raw cells. |
| Can good projections hide interactions? | [mirror](mirror.py), [defenses](defenses.py) | Blind regions, tie-breaking, joins, covariance and routing. |
| What did the comparator preserve? | [replay](replay.py), [split](split.py), [audit](audit.py) | 537 more correct at 216, 11/12 pages costlier, 32 positions with differing changes forced in a separate comparison. |
| What does the warning score earn? | [monitors](monitors.py), [looks](looks.py), [transfer](transfer.py) | Ranking, time limits, count of observations and family-level controls. |
| Did the visual intervention work? | [vision](vision.py), [widths](widths.py), [competition](competition.py) | Margin cancellation, approximation error and the cue optimum. |
| Can the reviewer infer causation? | [review](review.py), [audit](audit.py), [tiles](tiles.py) | V* joint margins, optimal integer witnesses, exact tests, gate sensitivity and power. |
| Which result survives a new task? | [bills](bills.py), [lessons](lessons.py), [upstream](upstream.py) | Answer transitions, data semantics, interventions and permutation cycles. |
| Can you defend the same argument under pressure? | [exhibit](exhibit.py), [diagnosis](diagnosis.py), [referee](referee.py) | Open only after answering the corresponding practice questions. |

## Boundaries

Forty-two check programs ran in separate Python processes with assertions enabled. Some print intermediate numbers, others use assertions alone. A passing check establishes that the local construction works with its entered data. It cannot certify transcription, missing paired records, independence, a branch tip or out-of-sample performance. The check only covers the specified subset of the 60 weeks, 213 assignments and 732 returns. Solver bounds refer to the margins imposed in code. Different endpoints need not occur in the same witness.

[Guide](../START-HERE.md) · [Evidence](../Evidence/SOURCES.md)
