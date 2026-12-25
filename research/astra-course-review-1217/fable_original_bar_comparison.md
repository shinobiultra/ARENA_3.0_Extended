# What the original ARENA lessons do that the extension lessons still don't

Worktree: `/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/fable-bar` (integration/extension at e8ecbc26).
All `file:line` references are to the rendered learner pages under `chapterN_*/instructions/pages/`. Short names:

| Short name | Page |
|---|---|
| 1.2 | `chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md` |
| 1.5.2 | `chapter1_transformer_interp/instructions/pages/32_[1.5.2]_Grokking_&_Modular_Arithmetic.md` |
| 1.4.1 | `chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md` |
| 0.1 | `chapter0_fundamentals/instructions/pages/01_[0.1]_Ray_Tracing.md` |
| 13.6 | `chapter13_image_generation_interpretability/instructions/pages/06_[13.6]_Autoregressive_Image_Tokens.md` |
| 17.1 | `chapter17_training_dynamics/instructions/pages/01_[17.1]_Grokking_and_Checkpoint_Archaeology_on_Modular_Addition.md` |
| 16.3 | `chapter16_shapley_attribution_baselines/instructions/pages/03_[16.3]_TreeSHAP_DeepSHAP_and_Expected_Gradients.md` |
| 12.4 | `chapter12_vlm_interpretability/instructions/pages/04_[12.4]_Visual_Token_Flow_in_Real_VLMs.md` |
| 9.2 | `chapter9_alignment_interpretability/instructions/pages/02_[9.2]_Truthfulness_Directions_and_Hallucination_Probes.md` |

## What I ran and what I only read

Ran (CPU only, worktree venv, each script under a minute; scripts are next to this file):

- `measure.py` on the nine pages and `aggregate.py` on every page with at least three exercises (37 original, 92 extension).
- `spoilers.py`: a crude count of introduction numbers that come back after a "Make a prediction first" line, and of how much
  of each solution's code already appears in its hint.
- `run_tests.py`: every `tests.test_*` call shown on the page, against the lesson's own `solutions.py`. 13.6: 17 of 17 pass.
  17.1: 12 of 12. 9.2: 14 of 14. Each test takes under 3 s. Not run for 16.3 and 12.4.
- `mutants.py`: 17 wrong solutions a learner could plausibly write (9 for 13.6, 4 for 17.1, 4 for 9.2). 16 were caught with a
  useful message. One was not (see "Small findings").

Only read: every lesson's prose, exercises and printed outputs. I executed no notebook and reproduced no number or figure
(no GPU allowed). I viewed the five extension signature figures as PNGs. 1.2 I read nearly in full; 1.5.2, 1.4.1 and 0.1 in
large sampled sections; 13.6, 17.1 and 12.4 in substance; 16.3 Parts 1 and 4 plus the DeepSHAP result; 9.2 Parts 1 to 3 and
the end of Part 5. Solutions were hidden while reading (`learner_view.py`).

Nothing in the worktree was edited.

## Measurements

"Solution lines" counts code lines inside the Solution dropdown. "Tested" means the exercise calls `tests.`. Figure counts
split into figures the page's authors supply and figures the learner's run produces. Minutes are the page's own nominal
times; 1.2's total is not reliable (my regex misses some of its phrasings), so only medians are shown.

| | 1.2 | 1.5.2 | 1.4.1 | 0.1 | 13.6 | 17.1 | 16.3 | 12.4 | 9.2 |
|---|---|---|---|---|---|---|---|---|---|
| Prose words | 20,821 | 15,509 | 25,074 | 8,090 | 7,412 | 8,640 | 10,590 | 12,376 | 10,618 |
| Words before first exercise (from top / from Part 1) | 1454 / 597 | 1663 / 521 | 4034 / 1355 | 887 / 236 | 1084 / 339 | 1269 / 346 | 1182 / 287 | 1312 / 278 | 1315 / 459 |
| Exercises (tested) | 24 (5) | 17 (11) | 16 (1) | 10 (8) | 12 (12) | 8 (8) | 15 (15) | 15 (11) | 13 (13) |
| Mean difficulty (of 5) | 2.5 | 2.65 | 3.31 | 3.0 | 2.67 | 2.88 | 3.07 | 1.87 | 1.54 |
| Median nominal minutes | 15 | 17.5 | 15 | 20 | 12.5 | 15 | 20 | 15 | 10 |
| Solution lines: median / max | 15 / 62 | 9 / 30 | 48.5 / 95 | 27 / 89 | 7 / 14 | 11.5 / 20 | 9 / 47 | 13 / 24 | 11 / 27 |
| Exercises with 25+ solution lines | 7 | 2 | 12 | 6 | 0 | 0 | 1 | 0 | 1 |
| Exercises with no code to write | 3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Figures (authors' / learner's run) | 41 (9 / 32) | 44 (5 / 39) | 42 (16 / 26) | 12 (2 / 10) | 10 (0 / 10) | 6 (0 / 6) | 5 (0 / 5) | 10 (0 / 10) | 9 (0 / 9) |
| Prose words per figure | 508 | 352 | 597 | 674 | 741 | 1440 | 2118 | 1238 | 1180 |
| Exercises before the first surprise | 2 (:410) | 0 (:251) | 2 (:874) | 1 (:212) | 5 (:500) | 6 (:709) | 2 text (:335), 7 to first figure (:893) | 4 toy (:441), 8 real model | 3 toy (:488), 6 real model (:890) |
| "Make a prediction first" | 0 | 0 | 0 | 0 | 4 | 4 | 5 | 5 | 5 |
| Question blocks / Answer dropdowns | 14 / 17 | 1 / 4 | 7 / 11 | 0 / 1 | 0 / 0 | 1 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Figures followed by a visible question | 4 | 4 | 8 | 0 | 1 | 0 | 0 | 1 | 1 |
| "Help - how should I interpret this?" | 0 | 0 | 0 | 0 | 7 | 5 | 7 | 4 | 8 |
| Hint dropdowns | 13 | 6 | 5 | 0 | 12 | 8 | 16 | 9 | 11 |
| Share of solution code tokens already in the hint | 0.17 | 0.10 | 0.16 | 0.09 | 0.30 | 0.42 | 0.37 | 0.12 | 0.30 |
| Result numbers in the Introduction | 0 | 1 | 0 | 0 | 2 | 1 | 3 | 10 | 3 |
| Share of code lines the learner writes | 0.30 | 0.17 | 0.36 | 0.44 | 0.13 | 0.19 | 0.25 | 0.24 | 0.18 |
| Exclamation marks per 1,000 words | 2.6 | 1.2 | 2.2 | 2.2 | 0 | 0 | 0.6 | 0 | 0 |

Course-wide medians (pages with three or more exercises):

| | 37 originals | 92 extension |
|---|---|---|
| Solution lines, median / max | 26 / 95 | 11 / 28.5 |
| Exercises with 25+ solution lines | 7 | 1 |
| Share of exercises with a unit test | 0.57 | 1.0 |
| Figures per page | 14 | 6 |
| Figures per 1,000 prose words | 1.31 | 0.73 |
| "Make a prediction first" per page | 0 | 4 |
| Hint dropdowns per page | 2 | 11 |
| "Help - how should I interpret" per page | 0 | 7 |
| Result numbers (decimals) in the Introduction | 0 | 3 |
| Pages where an Introduction number returns after a prediction and in its reading | 0 | 49 to 58 (crude, an upper bound: some are setup numbers such as "113") |
| Mean difficulty | 2.74 | 2.09 |
| Exclamation marks per 1,000 words | 1.56 | 0.07 |

One caution: the originals' medians for Question and Answer blocks are 1 and 1. The look-and-interpret style is a property of
the interpretability originals (1.2, 1.4.1 and their neighbours), not of every original page.

## Part 1. The four originals, as a learner

### 1.2 Intro to Mech Interp

- First exercise at :183 is "inspect your model" (difficulty 1, no test). The second (:350) ends in the first surprise at
  :410, "Can you see evidence of any induction heads at work, on this text?", about ten minutes in.
- The loop is look, notice, measure, validate. :699 "Inspect the attention patterns. What do you notice about the attention
  heads?" Then a "Discussion of results" dropdown (:727), then detectors (:752), then :766 "Validate your detectors by
  comparing these results to the visual attention patterns above - summary statistics on their own can be dodgy".
- The learner finds the induction heads by eye (:1060 "manually check for likely heads in the second layer") before the
  detector exists (:1098) and before the result is confirmed (:1156).
- Predictions are embedded in exercise prose and are not committed: :1760 "What do you expect to see?".
- Evidence converges. :1806 "this plot gives us a different kind of evidence than looking at attention patterns does".
  Part 4 lists four lines of evidence (:2207-2215) and then asks the learner to "summarise the induction circuit and how it
  works, in your own words", with the authors' summary in a dropdown. Six pencil-and-paper matrix questions follow
  (:2251-2345). :2592 asks "why should we expect this observation?" before the computation.
- Only 5 of 24 exercises call a test. Most are checked against a plot or an expected output.
- Weak spots: no matched controls until the random baseline at :3561; zero-ablation "even though it's somewhat unprincipled"
  (:1819); very long.

### 1.5.2 Grokking and Modular Arithmetic

- The introduction gives away the algorithm (:21, :39-68). No prediction is committed anywhere.
- The first striking figure comes before any exercise (:251-272, "This is fascinating!"), 215 words into Part 1.
- Four exercises have no code: :392 "answer some initial questions" (30 minutes, "What kinds of symmetries do you expect to
  see in the model?"), :456 "derive the functional form" with staged hints, :1233 "spot patterns in the activations".
- The data motivates the tool. :651 "things in the vocab basis are obviously periodic. Run the cells below, and demonstrate
  this for yourself", four run-and-look figures, then :739 "what is the appropriate basis?", then Fourier.
- Hypotheses are stated as if-then and tested by the learner: :1920 "If our hypothesis is correct ... then our loss shouldn't
  decrease by much when we project out the other frequencies".
- The recap pairs each claim with its evidence (:2505-2531, "We found this by:").
- A figure every 352 prose words.

### 1.4.1 Indirect Object Identification

- Teaches how to do the research. :65-67 asks the learner to keep notes of hypotheses and "your ideas for how you might go
  off and test these hypotheses on your own if the notebook were to suddenly end".
- :553-592 "Brainstorm What's Actually Going On". :564 "Spend some time thinking through how you might imagine this behaviour
  being implemented in a transformer." The author then gives two rival hypotheses and at :588 "A test that could distinguish
  these two". The next section runs that test.
- One exercise feeds a run of figures, each with a question: :911 "Question - what is the interpretation of this plot? What
  does this tell you about how the model solves this task?".
- Surprises are named and left open: :951 "really surprising that there are *negative* heads ... I'm not sure what's going on
  there".
- :2033-2063 "Consolidating Understanding": observation, "We discovered this by", "This suggests that", "The question then
  becomes", ending at :2063 "can you come up with a theory for what these three heads are doing".
- Exercises are large: median solution 48.5 lines, 12 of 16 at 25 lines or more, four at difficulty 5.
- Weak spots: 4,034 words before the first exercise; one unit test in the whole lesson; few controls.

### 0.1 Ray Tracing

- A goal instead of a result: :18 "work up to rendering your very own 3D Pikachu!".
- First exercise 236 words into Part 1 (:166), ending in a rendered plot (:212). An interactive widget comes before the
  algebra (:263-284).
- Help dropdowns are keyed to the error the learner will see (:361 "Help! My code is failing with a 'must be batches of
  square matrices' exception.").
- Large builds (median 27 lines). Little to interpret: it is a skills lesson, not a research lesson.

## Part 2. Five of ours, as a learner and then as a researcher

### 13.6 Autoregressive Image Tokens

Learner:
- The opener is concrete and asks a question (:15-17). Then :19 gives away the first prediction: "uses only 5 of its 128
  codes ... with one extra step it uses 127", against :477 "how many of the 128 codes will the held-out images actually use?
  And with restarts?".
- Cure before disease. `restart_dead_codes` (:326) is built before the learner has seen a collapsed codebook (:500).
- The answer is printed before the exercise. :154 "In code that is $z_e + sg(z_q - z_e)$, where sg (stop-gradient) is
  `.detach()`", then the exercise (:202, three-line solution), then the hint at :226 repeats it.
- One rhythm throughout: function with test, prediction, given cell, figure, "Help - how should I interpret this?", summary.
  The attention result (:914-983) goes straight to an average over 200 images. The learner never sees one attention pattern.
- The experiment is given. `edit_study` is about 71 given lines (:1136-1217). The learner's largest solution is 14 lines.
- Real aha: the trained heads look 7 tokens back, "has found the 2-D grid, which it was never told about" (:981-983), with an
  untrained control at 0.062.

Researcher:
- The matched control is strong: :1252 "That curve is the machinery working, not a property of the blue code: the random
  code ... leaves 0.45". The no-op check is good.
- The core claim (later tokens change after an edit) is partly true by construction of autoregression. The page says so at
  :1738 "Edits are not understood, only measured". No mechanism is tested.

### 17.1 Grokking and Checkpoint Archaeology

Learner:
- The best opener of the five: rival hypotheses at :18-19 ("If it appeared only at the jump, the flat test curve was hiding
  nothing. If it grew steadily under the flat curve, then the curve was the wrong thing to watch.") and a prediction at :21.
- Then :15-16 states steps 200, 4,800, 5,800 and 8,000, and :694 asks the learner to "Sketch, on paper, train accuracy and
  held-out accuracy against step ... When does each reach 100%?".
- A dropdown title gives an answer away: :322 "Help - the fraction of the exact table is below 1." sits above the prediction
  at :344.
- Tool before mystery. Part 1 builds the Fourier answer key on a synthetic table (three exercises, 1.0000 against 0.0000 at
  :366-367). The grokking curve arrives at :709, after six exercises.
- The title says archaeology, but the learner never looks at a checkpoint. Six figures in 8,640 words. Part 2's controls are
  printed as text (:750-751).

Researcher:
- Better than the original on rigor: the grokking rule is fixed before the run (:410 "easy to see after the fact and easy to
  fool yourself about") and tested "on curves where it must say no" (:589); key frequencies are fixed once on the final
  checkpoint with the leak argued (:791-792); weight decay 0 and shuffled labels are the controls (:731-758).
- The signature figure (:1020) is dense: four line types, three seeds, a log axis. Held-out accuracy, the flat thing, is not
  in the top panel, and the bottom-right mean over three seeds looks like a gradual ramp, which works against "sudden".

### 16.3 TreeSHAP, DeepSHAP and Expected Gradients

Learner:
- The opener prints three puzzles with their answers (:17-19) and the signature numbers (:22). The part title "Complete but
  different" (:1570) states the conclusion that the prediction at :1651 asks for.
- The heaviest exercise of the five (TreeSHAP, :497, 60 minutes, 47 lines). Its hints contain the loop (:440-441 "For
  `size = n - 1` down to 0: if `one != 0`, `W_size = next_one * (n + 1) / ((size + 1) * one)` ...").
- First figure at :893, after seven exercises and about 190 nominal minutes. Five figures in 10,590 words; results come as
  text tables. 32 "Expected output" dropdowns, most saying only that the tests passed.
- A well-placed toy aha: prediction at :324, result at :335-345, "Path-dependent credit is a property of the tree, not only of
  the function".

Researcher:
- The most careful of the five: exact ridge control, shuffled-target models, Saabas as a "complete control" (:815), and
  :1801 "The exact order isn't even the one that moves the prediction fastest."
- "A library is not an oracle" (:913-941): `shap`'s interventional explainer is off by 0.38 MPa because of float32
  thresholds. This is the lesson's best research moment and the page explains it in prose at once. An original would have
  asked "the two disagree: which do you trust, and how would you find out?" first.

### 12.4 Visual Token Flow in Real VLMs

Learner:
- The opener poses a real research question (:14-23). Then :25-29 gives away the lesson's best surprise: "the move skips the
  relay: the question's own tokens never carry more than 0.08 of it at any layer". The prediction that depends on it is at
  :1142-1145 and the reveal at :1200-1202.
- The first exercises are plumbing (`assemble_tokens` :184, `validate_layout` :225, difficulty 1).
- Good design: the toy sets up a "diagonal hand-off" model (:441-454) that the real model then breaks.
- Part 3 is the best aha in the five: curves cross at about 0.85 depth, "The question never lights up", and :1198 "Two
  different interventions ... put the move in the same three layers".
- Mean difficulty 1.87.

Researcher:
- Converging evidence in Part 3, and a result that contradicts both the toy and the cited paper, reported as such
  (:1817-1854, "Hold this loosely").
- :1023-1025: the explanation for why blocking object tokens barely matters ("the text reads it from there") is asserted and
  not tested.
- :1692 the "description is not use" causal test is a single given call, `utils.description_vs_use(...)`. The learner
  neither writes nor sees the method. AUTHORING.md already forbids this ("utils may only hold plumbing").

### 9.2 Truthfulness Directions and Hallucination Probes

Learner:
- Fastest start of the five: a toy with a known causal graph, three five-minute exercises, and a first result at :488 where
  a perfect probe has exactly zero causal effect. The spine (decodes, then causes) carries the whole lesson.
- The introduction (:21-25) gives the signature numbers and the conclusion: "0.18: not confused but confidently backwards
  ... 98% of false statements TRUE, against 1% for a random direction ... It is used, and it is not 'truth'". The
  predictions at :994 ("right ..., wrong ..., or confidently flipped") and :1250 ask for exactly these.
- Every exercise is difficulty 1 or 2. The hint at :449 is the solution line (`x + alpha * direction / norm`). The learner
  writes helpers; the given cells run the experiments (dose-response :1253-1294).
- It does look before measuring once (:926 "Before scoring transfer, look at the data", a PCA plot) but hands over the
  noticing in the Help dropdown (:957-962) instead of asking.
- :2239-2285 shows 20 raw answers next to hand labels. That is the kind of raw look the other four lack.

Researcher:
- Controls are honest: the shuffled-label direction moves the verdict to 30% and the page says so and explains it
  (:1344-1347); "The controls are not at 0.5" (:1048); a random push goes the other way.
- :916 layer 12 was chosen because it "gave the cleanest dose-response curve": selection on the outcome, disclosed, with a
  quiz question on other layers. Acceptable for teaching; worth one sentence saying this is a choice a paper would have to
  justify.
- ITI is reported as a negative result with controls (:2323).

## Part 3. Comparison

### Differences that matter for learning

1. **Our openers give away what our predictions ask.** The originals almost never put a result number in the Introduction
   (median 0; ours 3). All five of ours do, and each number is the answer to a later "Make a prediction first": 13.6:19
   against :477; 17.1:15-16 against :694; 16.3:17-22 against :1651; 12.4:25-29 against :1142; 9.2:21-25 against :994. The
   originals lose less by spoiling because they do not commit predictions; we built the prediction machinery and then
   disarm it on the first screen. 17.1:18-19 shows the fix: open with the question as rival hypotheses, no outcome.

2. **Look, notice, measure, validate against handing over the reading.** In 1.2 the learner sees raw attention, is asked
   what they notice (:699), writes the detector, and checks it against the look (:766). In 1.4.1 eight figures are followed
   by a visible question (:911). In ours the reading is a "Help - how should I interpret this?" dropdown (four to eight per
   lesson) and there are no Question or Answer blocks at all. The dropdown's name tells the learner it is for when they are
   stuck, so there is nothing to answer before opening it. Summary statistics come first (13.6:914-983).

3. **One investigation against parallel modules.** The originals make each result raise the next question and close with
   "what we know and how we found it" (1.4.1:2033-2063; 1.2:2207-2215; 1.5.2:2505-2531). In 1.4.1 the learner produces the
   hypotheses (:564) and is shown a test that separates them (:588). Ours give each part its own function, result, control
   and summary; the parts rarely hand a question on. 12.4 Part 3 (:1198) and 9.2's decodes-then-causes spine are the
   exceptions, and they are the best stretches of ours.

4. **First surprise late, figures rare, tool before mystery.** Originals: first surprise after zero to two exercises, a
   figure every 350 to 670 words. Ours: after three to seven exercises, a figure every 740 to 2,100 words. 1.5.2 shows the
   loss curve (:251) and the periodic activations (:651) before introducing Fourier; 17.1 builds the Fourier key first and
   shows grokking at :709. 13.6 builds the fix before the failure.

5. **Exercise shape.** Ours are small unit-tested functions (median 7 to 13 lines; 0 or 1 exercise per lesson at 25 lines
   or more; originals' course median is 7 such exercises per page). The experiment itself, the loop over conditions and
   the control, sits in given cells (13.6:1136-1217) or in utils (12.4:1692). The text above the exercise or the hint often
   contains the solution (13.6:154 and :226; 9.2:449; 16.3:440). Ours have no exercise without code; 1.5.2 has four
   (:392, :456), 1.2 has three. The learner of ours writes about 13 to 25% of the code lines on the page; in the
   originals I read, 17 to 44%.

### Differences that are only style

- Colab and Slack links, emoji part headers, hosted images, dropdown names as such.
- Plotly against matplotlib, with one exception: 1.2's look exercises rely on interactive attention views. A static grid of
  small multiples does the same job.
- Neel Nanda's first person and exclamation marks. The research-taste asides are not style, though ("summary statistics on
  their own can be dodgy", 1.2:766; "Confusion" and "Dogmatism", 1.4.1:561-562). Ours have them where they are best
  (17.1:410; 16.3 "A library is not an oracle").
- Total length. Ours are half as long and that is fine.

### Where ours are better: keep these

- **Matched controls on the same axes.** 13.6:1252 random code; 9.2 shuffled labels and random direction on the
  dose-response plot; 12.4:1817 layer-matched random heads; 16.3 ridge, shuffled targets, Saabas; 17.1 weight decay 0 and
  shuffled labels. The originals mostly have a baseline at best (1.2:3561).
- **Committed, specific predictions**, placed right before the cell (when the opener has not spoiled them), and the
  Held-out Quiz with diffs against calls the learner ran and reveals with seeds.
- **Rules fixed before the result.** 17.1:410 and :589. Nothing like it in the originals I read.
- **Negative and contrary results reported as results.** 12.4:1849-1854; 9.2:2323; 16.3:1801; 16.3:913-941.
- **Tests that catch real mistakes.** 16 of my 17 wrong solutions were caught with a message that names the mistake. The
  originals test 57% of exercises (median); 1.4.1 tests one.
- **Toys with a known answer before the real model** (9.2 Part 1; 12.4 Part 1).
- **Error-keyed Help dropdowns** (17.1:549 "Help - every checkpoint is the same."), stated hardware and time, a limits
  section in the Bonus, seeds.

### What in AUTHORING.md causes each gap

(`infrastructure/extension/AUTHORING.md`)

| Gap | Rule that causes it |
|---|---|
| Openers spoil predictions | :37 item 2 ("a result the learner will reproduce, with real numbers"), :60 Openers ("two or three of the lesson's own surprising numbers") and :38 item 3 ("names the signature result") pull against :47 item 9. Only an opening *figure* is told not to spoil (:60). |
| No look or interpret questions | :47 item 9 puts the reading in a "Help - how should I interpret this?" dropdown and bans "reflect forms". Authors read that as: no question after a figure. |
| Small function-shaped exercises only | :46 item 8 defines an exercise as "a short task, a test called with the function"; :187 "Aim for 10-25 exercises per section"; :211 "Tests should run in seconds". A look exercise, a derivation or a 40-line experiment does not fit the definition. |
| Solution in the hint | :46 asks for "a hint where learners are likely to stumble" with no rule on what a hint may contain. |
| Parallel parts, tool first, late first figure | :57 item 16 ("every part has its intuition, exercises, a result and a control") and :136-139 Section anatomy 4 prescribe one rhythm per part: teach the concept, exercises, result, Help dropdown, summary. Nothing asks for a result early, a figure cadence, or a link from one part to the next. |
| Signature cell is given | :53 item 12 says "built by the learner", and :187-189 says utils hold only plumbing. Both are right and neither is checked; a 70-line given cell satisfies the letter. |
| No consolidation, no learner hypotheses | No rule. :49 item 11 asks only for "a short summary" per part. |

## Small findings (outside the comparison)

- 17.1 `tests.py:122-123`: `test_train_test_split` checks that the split does not *depend on* the global random state. A
  split that calls `t.manual_seed(seed)` and then `t.randperm` passes, although it overwrites the global state. Low impact.
- 17.1:322: a Help dropdown's title states the outcome of the prediction at :344.
- 13.6:1221-1223: a prediction is glued to an unrelated sanity-check sentence.
- 16.3: the shuffled-MLP control overplots the main series in the signature figure.
- 12.4:1692: method logic behind a `utils.` call (already against the standard).

## Scores (one scale: learning value for someone working through in order, 10 = the best lesson of this kind)

| Lesson | Score | Why |
|---|---|---|
| 1.2 | 9 | The learner sees, guesses, measures and checks at every step, and four kinds of evidence meet on one circuit; few controls and very long. |
| 1.4.1 | 8.5 | The best lesson on how to do the research (own hypotheses, a test that separates them, consolidation); 4,000 words before the first exercise and one unit test. |
| 1.5.2 | 8 | A figure every 350 words and the data motivates every tool; the introduction gives the algorithm away and some exercises are chores. |
| 12.4 | 7.5 | The best aha of ours and real converging evidence; the opener gives the aha away, the start is plumbing, and the causal test is hidden in utils. |
| 17.1 | 7.5 | The best opener and the most honest protocol; the tool comes before the mystery, six figures, and no checkpoint is ever looked at. |
| 0.1 | 7 | Fast first picture and large satisfying builds; a skills lesson with little to interpret. |
| 9.2 | 7 | A clean spine with honest controls and a toy with a known answer; every exercise is a five-minute helper and the introduction gives the numbers. |
| 13.6 | 6.5 | A strong matched control and the best quiz; fix before failure, answers printed before exercises, seven-line exercises, mechanism untested. |
| 16.3 | 6.5 | The most rigorous and the one large exercise; first figure after seven exercises, answers in the opener, results as text tables. |

## Builder checklist (one hour per lesson, each item checkable on the page)

1. **Opener.** For every "Make a prediction first", search the Introduction, the objectives, the part titles and the
   dropdown titles above it for its answer (number, ordering or conclusion). None may appear. Keep the question.
2. **First result.** Within the first two exercises of Part 1 the page shows the lesson's phenomenon on the real model or
   data, before the tool that explains it.
3. **Cadence.** No more than three exercises, or about 1,000 words, pass without an output produced by the learner's run.
4. **Raw look.** Before each summary statistic there is one raw instance (one attention pattern, one checkpoint, one edited
   picture, five generations) and the words "What do you notice?".
5. **Question after the figure.** Each part has at least one figure followed by a visible question, with the reading in a
   dropdown named "Answer". "Help - ..." is only for getting unstuck.
6. **No solution in the text or the hint.** The prose above an exercise and its hint do not contain the solution line.
7. **One experiment exercise.** In at least one exercise the learner writes the comparison and its control (25 lines or
   more). No result cell gets its method from a `utils.` call.
8. **One thinking exercise.** At least one exercise has no code: derive, or write two hypotheses and a test that separates
   them, before the part that runs the test.
9. **Hand-on and consolidation.** Each part after the first opens with the question the previous result left open. The last
   part lists each claim with the experiment behind it, then asks for the mechanism in the learner's words before a
   dropdown.
10. **Keep.** Every headline result still has its control on the same axes, nothing sits between a prediction and its
    cell, and every function exercise still has a test.

## Proposed wording for AUTHORING.md (proposals only; the real file is unchanged)

- **Item 2 (:37).** "The introduction opens with something concrete from this lesson: a prompt, a picture, or the question
  the lesson answers, put as two rival outcomes where there are two. It states no number, ordering or conclusion that a
  later prediction asks for. Those first appear where the learner produces them."
- **Openers (:60).** Replace "a concrete prompt plus two or three of the lesson's own surprising numbers" with "a concrete
  prompt plus the question it raises (17.1's opener is the model). Setup numbers are fine; result numbers wait."
- **Item 3 (:38).** "... an 'In this section you will:' list that names what the learner builds and measures and the
  controls, not what they will find."
- **Item 8 (:46) and :187.** "Most exercises are a function with a test. Each lesson also has at least one look exercise
  (run, look, say what you notice; no test), one thinking exercise (derive, or write two hypotheses and a test that
  separates them) and one experiment exercise in which the learner writes the comparison and its control. The text above an
  exercise and its hint never contain the solution line. Aim for 6 to 15 exercises; one 30-line experiment beats five
  three-line helpers."
- **Item 9 (:47).** Add: "After the result, ask one visible question about it and put the reading in an 'Answer' dropdown.
  Keep 'Help - ...' for getting unstuck. Nothing sits between the prediction and its cell."
- **New item, first result.** "Part 1 shows the lesson's phenomenon on the real model or data within its first two
  exercises. A tool arrives when a result needs it."
- **New item, look before measuring.** "Before a summary statistic, show one raw instance and ask what the learner notices.
  Afterwards, check the statistic against that look."
- **New item, cadence.** "No more than three exercises or about 1,000 words pass without an output from the learner's run."
- **Item 11 (:49), item 16 (:57) and Section anatomy 4 (:136).** "Parts are steps of one investigation: each opens with the
  question the previous result left open. The last part ends with 'what we found and how we know' (each claim with its
  experiment) and asks the learner to state the mechanism in their own words."
- **Item 12 (:53).** "'Built by the learner' means the learner wrote the comparison; a given cell may only plot it."
- Unchanged: items 10, 13, 14, 15, 17 and the Held-out Quiz.
