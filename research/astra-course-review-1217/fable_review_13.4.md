# 13.4 Sparse Autoencoders for Diffusion Models: review

Lines refer to `/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/fable-412/infrastructure/chapters/chapter13_image_generation_interpretability/master_13_4.py`; `tests.py` and the pictures are in `/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/fable-412/chapter13_image_generation_interpretability/exercises/part4_diffusion_saes/`. **[ran]** = verified on CPU, **[read]** = read only.

## 1. Score: 7.5 / 10
The aha is real and learner-built: a feature the prompts call "a park" paints tree trunks on the half you choose. Predictions sit where the surprises are, and the paired interval, broken-and-repaired score and honest null result go beyond original 1.3.3's steering section. It loses points for rebuilding earlier tools, a signature control that cannot fail, and quiz points that rest on magnitudes the lesson never teaches.

## 2. Main figure
`one_pair.png` is the ten-second woah. `paint_one_half.png` is an evidence grid (15 small panels, painted half unmarked) and takes about 30 seconds. Two stronger options from this lesson's data:
- the top row of `paint_everywhere.png`: street, avenue, forest, wall of bark as one dial turns;
- two brushes in one picture (trees left, market right), which the Bonus suggests. **[ran]** The tree feature raises "tree" by +5.1 to +6.3 in the painted half and "market" by at most +1.3; the market feature raises "market" by +2.3 to +3.2 and "tree" by at most +0.1 (1–2 pictures).

## 3. Findings
1. **The control cannot fail [read].** There is one random direction (:1569). At equal length it changes pixels half as much as the feature (0.088 against 0.169, :2117) and still draws a street at strength 4. A second dictionary feature is the matched control.
2. **The repaired score still loses to trivial edits [ran].** On "tree minus brown surface" the feature gains +4.8, a 41-pixel blur of the painted half +4.0, green noise blobs +4.6. The page says the claim "survives, with better support" (:2238, :3050).
3. **Choices made after looking [read].** The choice of feature and scenes is disclosed only in the Bonus (:3498), not at :1448 or :1570.
4. **Predictions given away [read].** :2152 announces a repair after the rectangle prediction (:2150); :2558 answers the scatter question at :2677.
5. **Repeats, not builds [read].** The hooks, random control, CLIP margin, zero-shot scores and top-k SAE exist in 13.2, 13.3 and 6.1: 70–80 of 190–225 exercise minutes. The prerequisites (:79) omit 13.3.
6. **Tests [ran].** All 23 oracle tests pass. Of my 22 wrong variants 9 pass; two matter: a 90% interval (`tests.py`:271) and a `t.rand` control (`tests.py`:218).
7. **True by arithmetic [ran].** Shuffled subjects give 0% (:1163) because chance is 5e-10.

## 4. Doctors and nurses
The language is careful ("reads as", probability against share, two wordings, no identity claims) and the section teaches base rates, best-of-8192 nulls and held-out checks. Gaps:
- **[ran]** A blank brown picture reads P(woman) 0.53 and age 55. So "read as old" (:2555) equals the no-person value, and +0.42 at x20 is what deleting the person gives.
- **[ran]** Wording agreement of 1.00 is pooled over prompts (:2520); within doctors I get 0.78 (8 pictures).
- **[read]** The dictionary saw 11 doctors, so this search could not succeed, and no search is shown working.

## 5. Quiz
- The best constant letter earns 30% (d or e) **[ran]**.
- Only Q3 is fully derivable. Q1 and Q2 (5 of 13 points) test `k`, which objective :108 promises and Part 2 never varies.
- Q5: the reveal's own rule (:3337) gives 2 × 0.53, which is e; the key is d. In my simulation it depends on the pictures **[ran]**.
- Seeds are shown for Q1 and Q2 only. Q3's "they repair" (:3313) lacks a step-0 run.

## 6. Length and pace
Length is fine (23k words; 1.2 has 31k). Cut the block-choice cell, give the hook, metrics and margin as code, and keep one attribute in the 22-row clamp table.

## 7. Recommendation: merge after named fixes
**Required**
- Add a second-feature control, or soften "a brush for trees".
- Rerun blur and green pastes on real tensors; reword :2238, :3050.
- Disclose the selection at :1430.
- Teach `k` in Part 2 or replace Q1/Q2; fix Q5.
- Move :2152 below the result.
- Add a blank-picture row in Part 5.

**Optional**
- Two-brush signature figure; mark the painted half.
- A search that works.
- Tighten the two tests.

**Checks.** Ran: oracle and quiz tests, 38 own variants, a null simulation, CLIP probes on the stored pictures (1/3 resolution, first seeds; confirm on real tensors). Not run: the notebook, SAE training. Worktree unchanged. Evidence: `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l134/notes.md`
