# Field exam · Have you learned a control or a camera?

Set aside 35 minutes after [walk 15](15-Cart.md). Use one sheet of paper, then [transfer.py](transfer.py). This is an invented, exactly enumerable task. Every number follows from the construction. All inputs are three rows of binary pixels, no external assets required.

## 0–8 minutes · Predict a transfer matrix

A little cart begins in the center of a five-column track. The first row is a five-bit room ID. The second row is a compass, a single pixel one column left or right of center. It indicates the image direction of positive physical displacement. A third row shows the cart. Two views of one transition might look like this.

```text
Before        After
00111         00111
01000         01000
00100         00010
```

Here the cart moved right on screen and **left in the room**. Which command most likely produced this movement? With a conventional mapping, a leftward command is plausible. You still need to know how the room maps inputs to movement.

Suppose the operator commands $u\in\{-1,1\}$ with equal probability. Camera orientation $g$ is equally often left or right. Convention $s=+1$ means normal controls and $s=-1$ means reversed controls. With probability .1 the wheels slip and the movement flips. Write this random sign as $e$. The physical step is $sue$ and the observed displacement is $z=gsue$. Slips are independent. Treat signs as one-step directions.

Use eight conventional rooms for training. Estimate the most frequent command for each observed feature pattern. For a tie or a completely unseen pattern, take an independent fair guess. Each camera occurs in four rooms. All labeled outcomes are weighted by their exact probabilities. The three feature sets given to the decoder are $z$, (room ID, $z$) and ($g$, $z$). ID is treated as an arbitrary label.

Draw three columns on the sheet.

1. Familiar rooms, fresh transitions.
2. Eight new rooms with conventional controls.
3. Eight further new rooms with reversed controls.

Predict command classification accuracy in all nine cells. Then take the same classifier and turn it around. Supply the screen displacement you **want**, act on the inferred command and score the resulting screen transition under fresh slip. Does the same table apply? What happens if success means reaching a physical destination?

## 8–17 minutes · Check the result

Run `python transfer.py` from this folder. Read `fit`, `predict` and `intervene` in that order. The classifier sees only rendered rows. The simulator retains the hidden convention. The scoring harness enumerates all outcomes with multiplicity, so repeated slips are exact probability weights. Confidence intervals over this complete toy population are unnecessary.

| Decoder features | Familiar | New | New, reversed |
|---|---:|---:|---:|
| Displacement | 50% | 50% | 50% |
| Room ID and displacement | 90% | 50% | 50% |
| Compass and displacement | 90% | 90% | 10% |

The compass decoder fits $u=gz$. On conventional controls this estimate equals the command unless the wheels slipped. On reversed controls it works **only on slips**. The room decoder has a separate mapping for each seen ID. Giving it more episodes in a familiar room cannot fill an unseen lookup entry.

The same table describes screen-goal intervention in this symmetric toy. That equality relies on a uniform command prior, binary actions, independent symmetric noise and an invertible deterministic part. A rare command accurately recognized only in rare states can fail as a default controller.

For a physical destination, feeding the physical sign directly as a screen goal puts every row at 50%. Half the cameras are mirrored. The last intervention block uses an **external** conversion of desired physical direction $d$ into desired screen direction $gd$. It restores the table. Give the goal converter its share of the credit. If the external harness reads a compass that your model never used, a successful end-to-end rollout cannot establish that the internal state encodes room coordinates.

## 17–25 minutes · Buy exactly three labels

Ignore the visible compass for this calculation. In a new room the combined sign $b=gs$ is unknown with a uniform prior. One labeled transition estimates it by $uz=be$. A fresh transition succeeds when calibration and test slips agree, so accuracy is $.9^2+.1^2=.82$. With three calibration labels a majority vote picks the wrong sign with probability

$$3(.1)^2(.9)+(.1)^3=.028.$$

Fresh success is $.972(.9)+.028(.1)=.8776$. Extra labels approach the irreducible one-step ceiling of .90. The script verifies the three-label result both by the binomial tail and by enumerating the four slip outcomes with multiplicity. Take care when choosing a baseline. With an informative prior on control convention and a visible compass, a zero-label strategy need not start at .50.

## 25–35 minutes · Change one assumption and defend a claim

**Choose one falsifier.** Make the training policy choose physical right with probability .95. The majority action can now reach 95% on observational command labels even if it never looks at a frame. Evaluate it on balanced goals. Alternatively, make slips persistent for an entire room and recompute the calibration curve. A persistent reversal can be learned from one example. It no longer creates a .90 ceiling.

**Deliverable.** Hand over a predicted matrix, observed matrix, one changed assumption, a precise estimand and a two-sentence limit. To pass, explain the 10% cell, the role of the external conversion and why 87.76% is compatible with a poor fixed decoder. Specify which intervention on a real model would separate a camera-aware feature from a memorized context. Keep the probe split grouped by environment, and disclose any target labels used for calibration.

Return to [walk 14](14-Occluder.md). A system that perfectly predicts the cart's visible displacement given the correct latent may still fail when asked which command produced it. Write down which latent was supplied and which had to be inferred in each test.
