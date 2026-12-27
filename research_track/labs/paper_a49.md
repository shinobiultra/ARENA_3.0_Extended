# W15 · Which measure of line length transfers across scripts?

```text
Frank checked: จ/ง/ฝ/ก/ศ/ฟ/ดี/สี/มี and
Frank checked: จ/ง/雨/ก/山/木/ข/ผ/ฉ and
```

You have 40 spaces across the page. Try adding ` a`, including the space. A program counting
Unicode code points wraps the **first** line. A program counting display cells wraps the
**second**. Pythia-70M sees **28 tokens on each**. Which line makes it lean harder toward a newline?

**Optional substitution.** Spend 25 minutes here in place of one W15 comparison. Keep the
same write-up. We'll fit a reader to English lines, change one measure of length at a time
and ask whether moving part of a hidden state changes the model's prediction. As in W15's GPT-2
experiment, the reader and the model might give different answers.

**Setup.** Use a fresh notebook at the checkout root with the ARENA environment on CPU.
The full run takes about two minutes with [Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42)
already cached. Everything runs offline. Without the checkpoint you can do the same exercise
on paper. Use the counts below and open the one-prefix table after both predictions.

```python
import torch as t
from research_track.labs import paper_a49 as lab

t.set_num_threads(1)
tok = lab.load_tokenizer()
for text in ["ข", "ดี", "ก", "雨"]:
    print(text, lab.measure(text, tok))
```

## Give the counters different answers

A **character** here means one Unicode code point after NFC normalization. A **token** is
one entry in this checkpoint's tokenizer output. A **cell** belongs to a grid we define.
A nonspacing mark adds zero cells, a wide or fullwidth character uses two and everything
else here uses one. Your font may differ.

| Text | Characters C | Tokens T | Cells W |
|---|---:|---:|---:|
| ข | 1 | 2 | 1 |
| ดี | 2 | 2 | 1 |
| ก | 1 | 1 | 1 |
| 雨 | 1 | 2 | 2 |

Find a replacement for `ข` that changes only C. Find two others for T and W. In the actual
labels we change three slots together per switch. Each switch adds three units of its own
kind, holding both other counts fixed. We check the counts on the whole line since tokenizers
can merge pieces.

**Make a prediction first:** Which switch will move the English reader most? Would a reader
that multiplies token count by a typical word length distinguish the opening lines?

## Exercise - build two comparisons

> Difficulty 🔴🔴🔴⚪⚪ · Importance 🔵🔵🔵🔵⚪
>
> You should spend up to 7 minutes on this exercise.

Here's an easy mistake. Compare the shortest label with the longest and **all three counts
change**. Instead, use all eight settings of the switches. This is a
[full factorial design](https://www.stat.cmu.edu/~hseltman/%3DLast618/S618LN5.pdf#page=1)
from CMU 36-618, handout 5, §I.a. Each prefix gets every setting, so we can compare matched
lines within a prefix.

Write `contrasts`. Take a tensor ending in eight values ordered
`000, 001, 010, 011, 100, 101, 110, 111`, with bits C, T, W. Return three effects, preserving
every earlier axis. For C, average the four changes `100−000`, `101−001`, `110−010`, `111−011`.
Do the same for T and W. Keep the signs and the input dtype. The real inputs have shape
`[32, 2, 8]`. The reader uses float64 and the model's log probabilities use float32.

Now imagine plotting one dot for each character count, averaging hidden states across many
lines to smooth out quirks of the words. Find the six directions along which those dots vary
most. They give a candidate space for the count, though other information can live there too.
[Foundations 0.7, parts 2 and 4](../../chapter0_fundamentals/instructions/pages/07_[0.7]_Foundations_Toolkit.md)
covers principal components and ridge regression.

Write `project`. The columns of `basis` are perpendicular unit vectors, shape `[512, 6]` in
the real run. Keep the part of each row of `delta` in their span. Preserve all axes, including
the two batch axes in `[32, 4, 512]`. Each row is the high line's state minus the low line's
state, measured at the final ` and` just before block 2, numbering blocks from 0. We add your
result to the low line's state at that one position and run the rest of the model.

```python
def contrasts(values):
    raise NotImplementedError


def project(delta, basis):
    raise NotImplementedError


lab.check(contrasts, project)
```

<details>
<summary>Hint</summary>

Turn the eight triples in `lab.CORNERS` into an 8 × 3 matrix of signs in the same dtype as
`values`. Every column has four pluses and four minuses. For the edit, first measure how far
the row points along each column, then turn those coordinates back into a vector. The checks
include smaller examples and singleton batch axes.

</details>

## Ask whether the margin matters

Pythia sees twelve short English phrases wrapped to a limit of 40 or 60 characters before
the last line. We fit the reader and count directions on English examples. On new English
examples, our reader should beat both shuffled labels and a straight line fitted to token
count alone in mean absolute error, with $R^2>0.5$. If it fails, be careful calling its answer
a character count.

Now keep the words the same and widen the page. A different symbol could increase the model's
newline probability anywhere. A line-length explanation predicts an **extra** increase near
the margin. For each switch we'll subtract the wide-page change from the narrow-page change
in natural log probability of a bare newline. We'll also change a short English word such as
`tan` to a longer one like `orange`, keeping the token count fixed.

Decide what would convince you before seeing the numbers.

- For a positive wrap response, require a positive change at 40 and a 95% interval entirely
  above zero for the extra increase at 40. Require the English control to pass too.
- For a positive patch effect, keep both other switches low at width 40. Require positive
  text and patch changes and a patch-minus-random interval above zero. Match the random
  edit's length to the projected edit. Adding zero should leave the score unchanged.

**Make a prediction first:** Which switch will increase newline probability more at 40
than at 60? Do you expect its projected edit to beat the random control?

<details>
<summary>One prefix for the pencil-and-paper version</summary>

These are Pythia's log probabilities for a bare newline in the opening example. Compute
the three paired effects at each width to three decimal places. Also project the change
$(5,0)$ onto the single unit vector $(0.6,0.8)$ and give the length of a matched random control.

| Switches | At 40 | At 60 |
|---|---:|---:|
| 000 | −3.36020 | −3.62734 |
| 001 | −2.83625 | −3.14766 |
| 010 | −3.10789 | −2.56025 |
| 011 | −3.00912 | −2.32721 |
| 100 | −2.11052 | −2.42656 |
| 101 | −2.13433 | −2.47798 |
| 110 | −1.97877 | −2.07629 |
| 111 | −1.87132 | −1.89448 |

</details>

<details>
<summary>Solution</summary>

`ข → ดี` adds a code point. The vowel sign uses no extra cell on our grid. `ข → ก` removes
one token, so reverse that pair for a positive token step. `ข → 雨` adds one cell. Each pair
keeps the other two measures fixed.

```python
def contrasts(values):
    signs = 2 * values.new_tensor(lab.CORNERS) - 1
    return values @ signs / 4


def project(delta, basis):
    return (delta @ basis) @ basis.T


lab.check(contrasts, project)
```

Multiplying eight scores by the C column adds the last four and subtracts the first four.
Divide by four because we want the **average of four changes**. Dividing by eight halves
every effect. We need the original scale when comparing this with the one English pair.

For a concrete projection, let your only direction be $(0.6,0.8)$. The change $(5,0)$
has coordinate 3 along it, so add $(1.8,2.4)$ to the low line. Adding $(5,0)$ instead also
copies everything outside the candidate space. Give the random control length 3.

</details>

## Compare your predictions with Pythia

```python
result = lab.experiment(contrasts, project)
print(lab.summary(result))
```

**Try it yourself.** Change the comparison from rows `4, 1` to `7, 0` in the first family.
Which counts change together now? What does the tempting diagonal comparison lose?

```python
for i in [4, 1]:
    row = result["example"][i]
    print(row["line"], row["counts"], round(row["logp40"], 3))
```

<details>
<summary>Help - how should I interpret this?</summary>

**Start with the opening pair.** The first line has counts (39, 28, 36) and the second
(36, 28, 39). In the narrow format, Pythia gives a bare newline log probabilities of
−2.111 and −2.836, about **12% and 6%**. The first line wins. Now widen the page. Those log
probabilities become −2.427 and −3.148. The first line still wins by almost exactly the same
amount! That should make you hesitate before saying Pythia counted characters to decide when
to wrap.

**Check the English reader.** The mean absolute error on 160 fresh English examples was
2.82 characters, against 8.62 after shuffling labels and 3.00 using token count alone.
The three $R^2$ values were 0.84, −0.45 and 0.81. The reader passes our check, but the
small gap over token count makes that shortcut worth testing. A pure token reader would
tie the opening lines. The fitted reader said 37.30 and 29.70. Notice how far the second
is from 36.

**Compare the same switch across page widths.** These are means over 32 new prefix
families. The reader column shows the change in predicted characters on the narrow page.
The remaining columns show changes in natural log probability of a newline. Higher means
the model gave the newline more probability.

| Change | Reader | At 40 | At 60 | Extra at 40 [95% interval] |
|---|---:|---:|---:|---:|
| +3 code points | +2.77 | +0.313 | +0.333 | −0.020 [−0.080, +0.042] |
| +3 tokens | −0.23 | −0.203 | −0.078 | −0.125 [−0.200, −0.053] |
| +3 cells | +1.61 | +0.300 | +0.203 | +0.097 [+0.037, +0.164] |
| English +3 code points and cells | +2.46 | +0.396 | +0.035 | +0.361 [+0.281, +0.455] |

The wrong turn is to stop at +0.313. A code-point increase looks convincing until you
subtract +0.333. The English pair passes the width check. Among the three switches, only
the cell change gives a clear extra increase on the narrow page. Tokens move in the
**opposite** direction. The cell switch also replaces Thai letters with Han characters.
The grid and the script change together.

**Walk through one row.** For the first prefix, switch only W from low to high. At 40 with
C and T low, you get $-2.83625-(-3.36020)=+0.52395$. From the displayed table the other
three differences are +0.09877, −0.02381 and +0.10745. The average of all four is +0.177.
At 60 the average is +0.211, so this family's extra effect is −0.034. One family can point
the other way. The full C, T, W answers for this family are (+1.055, +0.119, +0.177) at 40
and (+0.697, +0.705, +0.211) at 60. Jumping from row 0 to row 7 gives +1.489 at 40 but
varies every count. You cannot tell which switch did the work.

**Does our six-dimensional edit carry the effect?** The first six principal components
describe 94.2% of the variation in ten English count means. This number alone tells us
little about which directions control output. At 40, keep both other switches low. Each
number below is a change from the original low line in the same log-probability units.

| Change | Edit the text | Patch six PCs | Random, same length | Patch minus random [95% interval] |
|---|---:|---:|---:|---:|
| Code points | +0.386 | +0.022 | +0.002 | +0.020 [−0.019, +0.059] |
| Tokens | −0.178 | −0.019 | +0.004 | −0.023 [−0.050, +0.004] |
| Cells | +0.329 | +0.023 | ≈0 | +0.023 [−0.014, +0.055] |
| English | +0.396 | +0.091 | +0.002 | +0.089 [+0.064, +0.120] |

Adding a zero vector changed **none of the 128 scores**. Only the English edit clears our
patch check, and even there it recovers a fraction of the text change. All three mixed-script
patch comparisons are inconclusive. An edit at this site could miss a useful signal elsewhere.

</details>

<details>
<summary>What did we repeat, and how can I rerun it?</summary>

In [Gurnee et al., When Models Manipulate Manifolds](https://www.transformer-circuits.pub/2025/linebreaks/index.html),
see *Preliminaries* and *Representing Character Count*. The authors rewrapped prose at word
boundaries with limits of 15 to 150 by fives. They read character count from Claude 3.5 Haiku
and studied principal components of 150 mean states. Their intervention changed the count
using differences between mean states across three layers and two tokens. We adapted that
test to one layer and one token in Pythia-70M, using matched individual donors. Our mixed-script
labels are new to the fitted reader. We don't know what Pythia saw during pretraining.

**Fixed recipe.** The model and tokenizer use revision
`a39f36b100fe8a5377810d56c3f4789b9c53ac42` of `EleutherAI/pythia-70m`. The model stays
frozen. Twelve 19-character phrases give six 39-character lines or four 59-character lines.
Each family uses both formats with identical words.

- TRAIN uses seed 4901 and 16 families, each with ten English endings of length 12 through
  39 by threes under both formats. Fit an affine ridge reader on the 320 centered states
  with penalty 0.1 times the mean diagonal of $X^\top X$. Fit a shuffled control with seed
  4904 and a straight line on token count. Take six principal components of the ten centered
  count means.
- DEV uses seed 4902 and eight fresh families for the 160 reader checks. No tuning.
- TEST uses seed 4903 and 32 fresh families, each with eight mixed-script settings and two
  English controls at both widths. Keep all 640 prompts. The patch study reuses the narrow
  prompts. Scale random directions from seed 4905 to each projected edit's length.
- For the descriptive 95% intervals, resample whole prefix families with replacement 4,000
  times at seed 4906. These intervals describe this generator with one reader and checkpoint.
  They don't account for comparing multiple switches.
- Use float32 inference on CPU, batches of 12 and fixed right padding to 96 tokens. Stop
  if adding zero changes any log probability by more than 0.0001 nats. Changing batch shapes
  failed this check in an earlier run.

From the checkout root, the first command shows the design without model outputs. The second
runs the reference functions. Add `--json` to the second for full precision and per-family data.

```bash
uv run --offline --no-sync python -m research_track.labs.paper_a49 --design
uv run --offline --no-sync python -m research_track.labs.paper_a49
```

</details>

**Back to W15.** In your note, give one change the reader detected, one result about
the model itself and one claim you'd withdraw. Can you design a second cell switch within
a single script while still holding token and code-point counts fixed?
