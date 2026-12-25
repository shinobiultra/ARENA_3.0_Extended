# 14.4 The JEPA Family: review (Fable 5.2)

M = `/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/fable-407/infrastructure/chapters/chapter14_jepa_world_models/master_14_4.py`, D = `/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/fable-407/chapter14_jepa_world_models/exercises/part4_jepa_family`. Tags: run, read, web (arXiv, via a summarising fetcher).

## 1. Score: 5/10

Craft and honesty match the original: controls on the same axes, nulls reported as nulls, one excellent exercise (finding the hole in the two-digit test). But the learner writes 22 small helpers (about 5.5 hours) around given models and loops, meets no mechanism in depth, and "one recipe, five worlds" fails on its own evidence: only two worlds use the core, and only there does the evidence show the recipe adding anything.

## 2. Figures

- `signature.png`: no. Five panels, five scales, 8-point captions, two reading "a control does at least as well".
- `counter_motion.png`: readable in ten seconds, but "a flow network outputs flow" is no woah, and its one surprise (mismatched pairs suffice) shows as messy arrows. Of the two, the better lead.
- Stronger, rendered from the lesson's time-series instance: `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l144/candidate_latent_map.png`. The trained encoder's first two principal components lay 3,500 unlabelled series along one arc, ordered by the slow frequency; the untrained network is a blob (two seeds). Lead with it. It also shows what the lesson omits: the fast frequency reads at 0.45 and 0.27 (untrained 0.41).

## 3. Findings

1. **Photo: a linear map equals it** (run). Closed-form ridge from CLIP's class token to the mean caption embedding: top-1 0.462, top-5 0.738 (VL-JEPA 0.466, 0.790). "The negatives bought 15 points" (M:2407) is unsupported. CLIP is text-supervised; the paper uses frozen V-JEPA 2 (web).
2. **MC-JEPA is not the paper's** (web). M:491 says "no prediction in latent space"; the paper regresses warped features at every pyramid level, and sums its objectives (M:1539: alternates). Here VICReg does nothing (read): digit error 0.687 against 0.641 and 0.657 for the twins, effective rank 2.1 against 2.8, so M:1686 is unsupported. A centred 8×8 thumbnail reads the digit at 0.569 (run).
3. **TS-JEPA's contract is misstated** (web). M:893: the teacher reads the whole input. The paper: its EMA encoder "takes as input the set of masked patches". LLM-JEPA matches its paper.
4. **The signature omits the strongest controls** (run). Against "18.3x / 58.1x lower than its best control" (`D/utils.py:440`): one FFT-peak number reads frequency at 0.005 (trained 0.006); ridge on the raw spectrogram reads pitch at 0.011 (trained 0.003); the centroid shift reads velocity exactly.
5. **Counter-motion overclaims** (run). Against M:1798 and M:1866, a whole-picture model with one shear slope scores 100% and 0.30 px (MC-JEPA 1.31). A convolutional flow head is local by construction (M:2040). M:1683 and M:1782 give away the prediction asked at M:1865.
6. **Language** (read). The "collapsed twin" writes 0 by construction, as untuned GPT-2 does (M:2722, M:2955). M:2746 is wrong: all 600 regexes are distinct (run).
7. **Tests** (run). Accepted wrong: `collapse_statistics` from σ, not σ² (prints 19.0, the text says 4.3; `D/tests.py:42`); `fit_affine` without ×n (`:438`). Rejected correct: `one_frame_guess` comparing the halves' heights, the lesson's own explanation (`:266`, M:2002). Hints M:882 and M:2180, taken literally, pass the tests but fail on a CUDA generator (read).
8. **Repeats** (read). EMA and the ridge probe for the third time, collapse statistics the second: 75 to 110 minutes.

Seeds: CPU retrains give frequency error 0.0058 and 0.0066; no other world retrained.

## 4. Quiz

Best constant letter: 3 of 11 interval points, 27% (run). Q1 holds on four seeds (0.037 to 0.054) but is a guess between b and c. Q2 is not derivable: the lesson's results point to c, the reveal says "We did not dissect why" (M:3289), and seeds 0.232 and 0.309 sit near the 0.19 edge. My time-series analogue gave 0.108 and 0.177: not reliably worse than random. Q3's reveal (M:3302) contradicts M:1681. Q4 is a guess; Q5 is derivable.

## 5. Scope

Yes. Cut language first (a null, eight GPT-2 fine-tunes), then photo (finding 1). Keep time series, sound and the motion test; spend the time on the switches: contract, mask ratio, collapse.

## 6. Recommendation: rework

Required: both cuts; findings 2 to 7; the lead figure; replace or dissect Q2; fix Q3's reveal. Optional: import 14.1's primitives; a three-digit motion test; part summaries.

Evidence: `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l144/evidence.md`. One departure: I read impl-407's cached photo features (read-only).
