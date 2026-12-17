# Verified review claims, group 6b (16.1, 16.2, 16.3, 17.1, 18.1, 19.1, 19.2, 19.3)

Fix classes: T = text-only, C = code change needing fresh-kernel re-run, D = design decision. Paths are relative to infrastructure/chapters/chapterNN_*/ (masters) or chapterNN_*/exercises/<part>/ (utils, notebooks).
Scratch replays: /tmp/claude-1000/s/957641413052/scratchpad/verify/ (s161.py, s171.py, s191.py, s193.py, s193b.py).

## 16.1 — Exact Shapley

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 16.1-B1 | "Error only exactly zero with all orderings" (Q4 reveal) is false; 6 orders 3012,3021,3102,1203,2013,2103 give exact Shapley | CONFIRMED | `master_16_1.py:1710` says so; s161.py: 6 orders -> [1.9,.6,1.05,.55] = full 24-perm average | T |
| 16.1-B2 | Four singleton + four interaction dividends, not "eight interaction terms" | CONFIRMED | `master_16_1.py:56` says "eight explicit interaction terms"; `:367-378` DIRECT 4 + INTERACTION 4 | T |
| 16.1-L1 | Opener gives LOO failure numerically (8.6 vs 4.1, overcount 4.5) | CONFIRMED | `master_16_1.py:50-53` prints -0.8..1.9, 8.6, 4.1, 4.5 before any exercise | D |

## 16.2 — KernelSHAP and PartitionSHAP

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 16.2-B1 | Q2 calls budget 12 unseen, but earlier table prints .575/.733/.994 | CONFIRMED | `master_16_2.py:887-891` table has budget-12 row and .994; Q2 (`:1532`) "budget of 12 is below the range you ran" | T |
| 16.2-B2 | "Cut interaction moves credit" is false for symmetric pair cuts (own Q3 shows it) | CONFIRMED | `master_16_2.py:938` states it generally; Q3 reveal `:1707-1713` says one-and-one cut gives 2.2e-16 | T |
| 16.2-L1 | "Budgeted" estimator still needs full coalition table | CONFIRMED | `master_16_2.py:265-274` normalize requires every coalition; `:605-608` regression rows read the table | D |
| 16.2-L2 | Core repeatedly calls Owen values "wrong"; distinction only in Bonus | CONFIRMED | `master_16_2.py:55,939,1267` "confident wrong answer"/"wrong"; caveat first at `:1900` | T |
| 16.2-L3 | Sampling probability, pairing and weighting change together; limitation only at 1898 | CONFIRMED | `master_16_2.py:708-710,790-792` change together; caveat at `:1898` | D |
| 16.2-L4 | Intro gives misaligned error and random-partition result before prediction | CONFIRMED | `master_16_2.py:55-56` gives 0.300 and 91/100 before prediction `:1264-1267` | T |

## 16.3 — TreeSHAP, DeepSHAP and Expected Gradients

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 16.3-B1 | Opener says ReLU gradient is 2 on second half of path; it is 1 | CONFIRMED | `master_16_3.py:59` says "0 ... and 2"; `:1687` correct: gradient 1, attribution sample 0 or 2 | T |
| 16.3-B2 | EG called complete before saved 17 MPa max residual is explained | CONFIRMED (minor) | `master_16_3.py:2028` "all are complete"; saved table 1.7e+01 MPa, explained `:2168`; opener `:60` does say "on average" | T |
| 16.3-L2 | Similar replacement curves do not show similar rankings; no rank overlap measured | CONFIRMED | `master_16_3.py:2291` "largely agree about which features matter", evidence only aggregate movement 10.4/10.7/11.2 | T (soften) or D (add rank metric) |
| 16.3-L3 | Leading puzzles answered in opening; scatter prediction follows printed magnitudes | CONFIRMED | `master_16_3.py:56-59` answers; `:61-62` gives 1.8/9.8/14 MPa before prediction `:2114` | T |
| 16.3-L4 | Shuffled-target prediction "small"; large attributions then explained as roughness/memorisation unmeasured | CONFIRMED | `master_16_3.py:2111` "should be small"; saved MLP shuffled mean 4.43 MPa; `:2171` "rougher"/"memorised" no roughness metric | T |

## 17.1 — Grokking and Checkpoint Archaeology

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 17.1-B1 | Steps 4800/5800/8000 are 95% crossings, intro says 100% | CONFIRMED | `master_17_1.py:47` "jumps to 100%"; `:523-526` test_threshold 0.95; saved table "held-out accuracy first >= 0.95" 4800/5800/8000; prediction `:820` "reach 100%" | T |
| 17.1-B2 | Zero-decay final accuracy .031 vs chance .00885 contradicts "never leaves chance" | CONFIRMED | `master_17_1.py:900` .031; `:1234` "never leaves chance" | T |
| 17.1-B3 | 3-4/5 key-frequency overlap at step 500 does not show selection settled | CONFIRMED (wording) | `master_17_1.py:1628-1630` "settled ... already chosen"; chance overlap ~0.5/5 so evidence is real but 2/5 missing in seed 0 | T |
| 17.1-L1 | Lookup-table: raw held-out .00884; 5-freq projection gives 1.000; margin 250 restricted train CE .626 | CONFIRMED | s171.py with lesson split/mask/project: raw .00884, proj 1.0, CE .6256 (seed-0 freqs); same 1.0 for seeds 1,2 freqs | D |
| 17.1-L2 | Frequencies selected retrospectively on final embedding | CONFIRMED | `master_17_1.py:522` "chosen once, on the final checkpoint"; `:1003` | D |
| 17.1-L3 | "Before accuracy moves" stronger than threshold ordering; test curve creeps | CONFIRMED | `master_17_1.py:52` vs `:861` "held-out accuracy creeps from 0.01 to 0.2" | T |
| 17.1-L4 | Intro gives grokking times then asks learner to sketch them | CONFIRMED | `master_17_1.py:47` times; `:820` asks "When does each reach 100%?" | T |

## 18.1 — Concept Bottlenecks, Backpacks and IIT

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 18.1-B1 | Signature table hardcodes no-token loss change to 0 despite computing sense_other | CONFIRMED | `master_18_1.py:1754,1763` `{0.0:+.4f}`; saved other-text column is +0.0000 for all senses so printed value unchanged | C (code only, output identical) |
| 18.1-B2 | Sense-scan axis names one prompt but plotted value averages five | CONFIRMED | `part1_.../utils.py:300` "after 'The nurse said that'"; `master_18_1.py:1234,1261` mean over 5 PROMPTS | T (or C: relabel) |
| 18.1-B3 | "Concepts are only route, true only if trained so" conflates architecture and fidelity | CONFIRMED (wording) | `master_18_1.py:1854` | T |
| 18.1-L1 | Joint probe .414 vs independent .369 | CONFIRMED | saved table: .414 (.015) vs .369 (.033); `master_18_1.py:740-745` | D |
| 18.1-L2 | Sense 10 selected and evaluated on the same five prompts | CONFIRMED | `master_18_1.py:1261-1264,1283` CHOSEN = argmax gap_change on PROMPTS, reported -4.32 from same | D |
| 18.1-L3 | Ordinary net tested on one block only (first 8 units) | CONFIRMED | `master_18_1.py:1644,1705-1708` SUBSPACE=range(8); `:1722` "no block that means V" | T |
| 18.1-L4 | Opener gives the 75% ceiling before the learner works it out | CONFIRMED | `master_18_1.py:53` "their best is 75%"; question `:259-261` | T |

## 19.1 — Measuring Convergence

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 19.1-B1 | .710 explanation (rescaling changes other-cluster neighbours) is wrong: zero cross-cluster cosine neighbours; 2,966/10,240 links lost within clusters | CONFIRMED | s191.py: cosine overlap .7104, cross-cluster 0 in X and Ya, lost 2966, none with cross-cluster nbr; Euclidean overlap .9998; text `master_19_1.py:1204` | T |
| 19.1-L2 | Layer-count sweep draws a new random world per count | CONFIRMED | `master_19_1.py:957` `make_generator(10 + layers)` | D |
| 19.1-L3 | Tree pictures reuse X's projection | CONFIRMED | `master_19_1.py:1218,1227-1229` layout from Xw SVD; by design, stated in text | D |

## 19.2 — Do Real Models Converge?

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 19.2-B1 | Rule promises 95% bootstrap interval per effect; C3 is a duplicated point, C4 uses point CKA rise | CONFIRMED | `master_19_2.py:355-360` rule; `:1342-1345` c3=(x,)*2, c4 subtracts scalar cka_rise | T (or C) |
| 19.2-B2a | C1 interval starts at .019, below .020 but called "above smallest counted effect" | CONFIRMED | saved "C1: effect [+0.019, +0.030]"; `master_19_2.py:1382` text | T |
| 19.2-B2b | C4 upper .013 called replicated because helper accepts half the effect; differs from described rule | CONFIRMED | saved C4 [+0.001, +0.013] -> replicated; `research_tools.py:124` `high >= published / 2`; rule text `:332` "doesn't rule out the published size" | T |
| 19.2-B3 | DINOv2 has 12 retained layers; search counts 84 and 300, not 91 and 325 | CONFIRMED | `master_19_2.py:661` shape (12,1024,768); `:723` says 84 and 300; `:803` says 91 and 325 | T |
| 19.2-B4 | Signature text claims null band in every panel but raw CKA gets None | CONFIRMED | `master_19_2.py:1225` "Each panel has the null band"; `:1237` `band_raw: None` | T |
| 19.2-L1 | Bootstrap fixes layers and neighbour graph, resamples precomputed per-item scores | CONFIRMED | `master_19_2.py:1342-1347` paired_rise draws over ITEMS; saved intervals "over items" | D |
| 19.2-L2 | C4 subtracts changes in metrics of different scale | CONFIRMED | `master_19_2.py:1353-1354` c4 = c1 - cka_rise | D |
| 19.2-L3 | Untrained 160M already gets .019 calibrated | CONFIRMED | saved "untrained Pythia-160M: raw .032, calibrated 0.019" | D |

## 19.3 — PRH with JEPAs

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 19.3-B1 | Signature seed 203 chosen from 0-1499 to match a table; narrow eps=.0001: .0058 vs mean .0339 (10-90%: .0059-.0678); eps=.003: 1.224 vs .720 (.158-1.360) | CONFIRMED | `part3_prh_with_jepas/utils.py:19`; s193b.py replay: 0.0058/1.2240, means .0339/.7202, p10-p90 .0059-.0678 / .1585-1.3595 | C (signature figure) / D |
| 19.3-B2 | shuffle_anchor_pairing promises different states but uses unrestricted permutation; 7 of 10 runs keep a paired anchor, 10 fixed points total | CONFIRMED | `utils.py:174-179` docstring "different state" and "derangement-free"; s193.py seeds 0-9: 7 runs, 10 fixed points | C |
| 19.3-B3 | "At most 3.5%" measurement/bound fails with tied bounds: .7359/13.815 = 5.33% | CONFIRMED | `master_19_3.py:1051` text; printed tied rows .7373/13.781 = 5.35%, .7359/13.815 = 5.33% | T |
| 19.3-L1 | Selection of the perturbation seed is not disclosed to learners | CONFIRMED | master has no mention of 203 / selection (grep); only `utils.py:19` comment; `master_19_3.py:868` says just "one fixed draw" | T/D |
| 19.3-L2 | Opening asserts agreement for identical positives before eigengap assumption | CONFIRMED | `master_19_3.py:50-52` unqualified; own `:248` "can land on different ones even with the same Pi" | T |
| 19.3-L3 | Lossy-vs-nudge comparison uses non-matched kernel distances .566 and ~.338 | CONFIRMED | saved "merge ... 12: misalignment 0.557, ||K1-K2||_F = 0.566"; largest nudge .336 (`master_19_3.py` signature table); text `:1063` "same size" | T |
| 19.3-L4 | Shuffled anchors .17 vs stated chance ~1/30 | CONFIRMED | `master_19_3.py:1360` table .17/.15/.12/.09; text `:1372` "near chance (about 1 in 30)"; fixed points explain it (see B2) | C (with B2) |

Extra observation (not in review): `master_19_3.py:52` intro says narrow-gap nudge leaves "0.004", while the signature table and seed-203 run print 0.0058.

Taste/signature-only claims not adjudicated: all "Figure"/"Best upgrade" paragraphs (16.1, 16.2, 16.3, 17.1, 18.1, 19.1, 19.2, 19.3); 16.1-L2/L3/L4; 16.3-L1; 19.1-L1, L4; 19.2-L4, L5; 19.3-L5; 18.1-L4 quiz-baseline sentence; constant-letter baselines (skipped per brief).
