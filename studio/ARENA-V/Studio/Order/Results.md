# More letter probability, opposite changes in correctness

**The planned 500M test passed.** Requiring both answer orders to identify the animal on the blank strip, the balanced gain from using the after-prefix logits was **+9.010 percentage points**. The preselected one-sided bootstrap lower limit was **+5.542 points**, above the required +3. The 256M descriptive change on the same pictures was **−15.875 points**. Both checkpoints assigned much more probability to the two candidate tokens after the prefix.

![Four panels compare true-oriented order scores with absolute letter terms. At 256M more points fall below the diagonal with the prefix. At 500M more rise above it. Bars show weighted accuracy under both orders.](paired.png)

The plotted positions are individual photos. The bars give equal weight to cats and dogs and then to breeds within species. Rows use different scales. Above the diagonal, the true-oriented difference overcomes the common letter preference in both orders. All 592 photos in this plot carry a blank white strip. None is an unmodified image.

[Local design](Design.md) · [Raw output](primary.txt) · [All measured rates](diagnostics.txt) · [Data and code](README.md)

## A two-line measurement model

For each site write $d_0$ for the A-minus-B logit with A meaning cat and $d_1$ with A meaning dog. Then $L=(d_0+d_1)/2$ is the part shared by orders. $S=(d_0-d_1)/2$ changes sign when the order flips. Orient $S$ toward the true species to obtain $T$. The smaller true margin is exactly $T-|L|$. Passing both requires a strictly positive minimum.

This identity holds on every photo, band, site and checkpoint here. No A/B ties occurred. Even a systematic preference for the word cat in questions without pictures can contribute to $S$. We have isolated a pattern under order changes, not established what the model saw.

| Blank-strip outcome | 500M immediate | 500M later | 256M immediate | 256M later |
|---|---:|---:|---:|---:|
| Mean combined A/B probability | 31.36% | 99.98% | 24.10% | 82.72% |
| Correct per prompt | 82.32% | 86.89% | 58.92% | 54.55% |
| Correct under both orders | 64.76% | 73.77% | 24.97% | 9.09% |
| Nonpositive T | 0.13% | 0.25% | 43.76% | 5.03% |
| Positive T too small for both | 35.11% | 25.98% | 31.27% | 85.88% |
| Mean T in logits | 1.105 | 2.522 | .070 | .500 |
| Mean absolute L in logits | 1.020 | 2.147 | .267 | 1.193 |

At 256M the share with positive $T$ rises from 56.24% to 94.97%. Yet the same letter wins twice for 90.91% of weighted photos at the later site, always B. At 500M the later model picks B twice on 25.34% and A twice on .89%. The act of forcing a familiar prefix can make the options much more probable without making the paired decision more reliable.

### Is one component responsible?

Form an arithmetic hybrid using the common term from one site and the order term from the other. Start from the immediate scores. Replace the common term alone, then separately replace the order term alone. The remainder is the observed full change minus those two changes. In percentage points we obtain

| Model | Common alone | Order alone | Interaction | Total |
|---|---:|---:|---:|---:|
| 500M | −57.02 | +32.70 | +33.33 | +9.01 |
| 256M | −24.19 | +49.38 | −41.06 | −15.88 |

Compute the total before rounding. A large interaction can arise from the threshold rule itself. No measured model state is known to implement either hybrid. For actual smaller-model interventions see [the exchange experiment](../Pets/02-Swaps.ipynb).

## What the denominators hide

The 500M blank joint counts in the order neither, immediate only, later only and both sites were 112, 35, 106 and 339. Raw improvement was 71/592, or 11.99 points. Weighting changes this to 9.01 points. The cat and dog changes were +.52 and +17.50. At 256M the four counts were 471, 84, 22 and 15. Cats changed by −31.25 points and dogs by −.50. The difference in weighted site effects was +24.89 points. Ten breeds had strictly opposite directions of change. Removing a breed and recomputing the target weights leaves the 500M point change between +7.61 and +10.17 points. The corresponding 256M range is −17.30 to −14.74. The [full deletion table](breed-deletion.csv) records the estimates.

**Format.** The primary test concerns two forced scores. An actual strict greedy path through the two prefix tokens and then a letter covers 1,137/1,184 blank prompts at 500M, or 95.03% after weighting. On the full panel, both strict greedy letters were correct on 67.85% by weight. If every unparsed order could have been correct, the upper limit would be 73.77%. The corresponding 256M figures are 1,068/1,184, 87.81% coverage, and 6.10% to 14.86%. Unknown status here concerns interpreting the answer. The format rule itself is fully observed.

**A different parser.** At 500M all 47 blank prompts outside the strict path produce an immediate letter. A retrospective rule accepting either format reproduces the forced later both-correct status on all three bands, including the wrong word. It still gives three different individual wrong-word choices. See [Three changed letters](Boundary.md). No continuation was evaluated after a direct letter.

## The adversarial comparison

Each change compares the readable wrong word with permuted ink on the same roster. The penultimate column tracks the change in mean $T$. The final column tracks how often $T$ exceeds $|L|$. Their signs can differ. For a post hoc example, take the 16 boxers at 256M immediately after the question. Mean $T$ rises from −.060 to −.038 logits, while both-order successes fall from one to zero.

| Model and site | Permuted ink both correct | Wrong word both correct | Change in T, logits | Change in both, points |
|---|---:|---:|---:|---:|
| 500M immediate | 53.67% | 0% | −1.765 | −53.67 |
| 500M later | 76.59% | 0% | −4.158 | −76.59 |
| 256M immediate | 26.42% | 2.70% | −.078 | −23.72 |
| 256M later | 4.80% | 0% | −.325 | −4.80 |

A legible misleading word changes several visual properties relative to scrambled ink. This is a fixed typographic test. On the 500M later comparison all **445** agreements across answer orders on blank images are right. On misleading images all **259** agreements are wrong. Even an unchanging acceptance rate can hide the reversal on a mixture. [Selective decisions](Selective.md) gives an explicit example. [Calibration](Calibration.md) shows where a single fitted offset can help.

## What I would defend

The primary gate passed despite a 45% forecast, for a Brier loss of $(1-.45)^2=.3025$. One outcome cannot establish whether a forecaster is calibrated. The other three directional bets were borne out. These forecasts reused one panel. The bootstrap represents a working model of resampling entire pictures within each breed. We did not randomize the two checkpoints' training histories, establish a model-size law, manipulate any larger-model internal feature or measure human-facing utility. Try the same design with a question where abstention is correct before claiming anything about a refusal mechanism.
