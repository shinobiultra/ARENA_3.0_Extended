# Find a worked example for your maths review

Open the [searchable topic index](topics.html) in a browser, try [four intervention questions](route.md), or choose an [interactive study](#interactive-studies).

Look up the M number in your ARENA week. The first link opens the derivation. Try your question from memory before you open the matching Studio example. The last column gives the existing weeks for recall, changing one assumption and transfer, in that order.

For example, W05 revisits attention under M03 and introduces mediation under M13. To see which comparison belongs to W05, open each Studio link and choose the line marked W05.

| ARENA topic | Studio example | Weeks |
|---|---|---|
| [M01 · Token likelihood](../../research_track/guides/math.md#m01) | [Compare the loss on one answer with the whole sentence](../ARENA-V/Studio/Math/Returns.md#m01) | W01 · W03 · W09 |
| [M02 · Softmax and KL](../../research_track/guides/math.md#m02) | [Shift all scores, then just the winner](../ARENA-V/Studio/Math/Returns.md#m02) | W02 · W04 · W10 |
| [M03 · Attention](../../research_track/guides/math.md#m03) | [Change the weight on identical messages](../ARENA-V/Studio/Math/Returns.md#m03) | W03 · W05 · W11 |
| [M04 · Reverse mode](../../research_track/guides/math.md#m04) | [Move a donor across a boundary](../ARENA-V/Studio/Math/Returns.md#m04) | W04 · W06 · W12 |
| [M05 · Normalization](../../research_track/guides/math.md#m05) | [Double a vector or turn it](../ARENA-V/Studio/Math/Returns.md#m05) | W06 · W08 · W14 |
| [M06 · Least squares](../../research_track/guides/math.md#m06) | [Look for the label in a low-variance direction](../ARENA-V/Studio/Math/Returns.md#m06) | W13 · W15 · W21 |
| [M07 · Basis changes](../../research_track/guides/math.md#m07) | [Rotate the examples and test one neuron](../ARENA-V/Studio/Math/Returns.md#m07) | W11 · W13 · W19 |
| [M08 · Interference](../../research_track/guides/math.md#m08) | [Make opposing features fire together](../ARENA-V/Studio/Math/Returns.md#m08) | W12 · W14 · W20 |
| [M09 · Jacobian blocks](../../research_track/guides/math.md#m09) | [Track a write from an earlier token](../ARENA-V/Studio/Math/Returns.md#m09) | W26 · W28 · W34 |
| [M10 · Sparse codes](../../research_track/guides/math.md#m10) | [Rescale a decoder and its coefficients](../ARENA-V/Studio/Math/Returns.md#m10) | W16 · W18 · W24 |
| [M11 · Geometry](../../research_track/guides/math.md#m11) | [Move a clock hand past midnight](../ARENA-V/Studio/Math/Returns.md#m11) | W15 · W17 · W23 |
| [M12 · Optimization](../../research_track/guides/math.md#m12) | [Track a threshold crossing during training](../ARENA-V/Studio/Math/Returns.md#m12) | W09 · W11 · W17 |
| [M13 · Mediation](../../research_track/guides/math.md#m13) | [Force a caption with the image fixed](../ARENA-V/Studio/Math/Returns.md#m13) | W05 · W07 · W13 |
| [M14 · Path attribution](../../research_track/guides/math.md#m14) | [Compare deletion with credit across orders](../ARENA-V/Studio/Math/Returns.md#m14) | W22 · W24 · W30 |
| [M15 · Data attribution](../../research_track/guides/math.md#m15) | [Delete one copy or the entire source](../ARENA-V/Studio/Math/Returns.md#m15) | W35 · W37 · W43 |
| [M16 · Interchange](../../research_track/guides/math.md#m16) | [Patch along a mixture of two axes](../ARENA-V/Studio/Math/Returns.md#m16) | W23 · W25 · W31 |
| [M17 · Generalization](../../research_track/guides/math.md#m17) | [Remix topics with fixed per-topic accuracy](../ARENA-V/Studio/Math/Returns.md#m17) | W19 · W21 · W27 |
| [M18 · Sequence losses](../../research_track/guides/math.md#m18) | [Follow the gradient back to an unscored token](../ARENA-V/Studio/Math/Returns.md#m18) | W10 · W12 · W18 |
| [M19 · Preference pairs](../../research_track/guides/math.md#m19) | [Compare styles while holding the answer fixed](../ARENA-V/Studio/Math/Returns.md#m19) | W32 · W34 · W40 |
| [M20 · Policy gradients](../../research_track/guides/math.md#m20) | [Center a reward inside a group](../ARENA-V/Studio/Math/Returns.md#m20) | W33 · W35 · W41 |
| [M21 · Reconstruction](../../research_track/guides/math.md#m21) | [Swap two words in a codebook](../ARENA-V/Studio/Math/Returns.md#m21) | W31 · W33 · W39 |
| [M22 · Recurrence](../../research_track/guides/math.md#m22) | [Follow a pulse in a stable system](../ARENA-V/Studio/Math/Returns.md#m22) | W41 · W43 · W49 |
| [M23 · Vision objectives](../../research_track/guides/math.md#m23) | [Exchange the roles of caption and image](../ARENA-V/Studio/Math/Returns.md#m23) | W46 · W48 · W54 |
| [M24 · Paired uncertainty](../../research_track/guides/math.md#m24) | [Rebuild two tables with the same accuracies](../ARENA-V/Studio/Math/Returns.md#m24) | W17 · W19 · W25 |
| [M25 · Base rates](../../research_track/guides/math.md#m25) | [Count alerts after a drop in prevalence](../ARENA-V/Studio/Math/Returns.md#m25) | W08 · W10 · W16 |
| [M26 · Study design](../../research_track/guides/math.md#m26) | [Change the target from new prompts to new models](../ARENA-V/Studio/Math/Returns.md#m26) | W40 · W42 · W48 |

[Back to the four intervention questions](route.md)

## Interactive studies

Choose one question and write a prediction. Open the HTML file in a browser from your copy of ARENA. You can also download any one study with its Python companion from **All weeks → Interactive math** in the course reader. Extract that ZIP before opening `index.html`. The studies work offline. External readings need an internet connection.

| Weeks | Study | Try this |
|---|---|---|
| W01 | [Which cells did you actually patch?](edges.html) | Slide a mask across a patch boundary. |
| W01 | [When should the reader abstain?](decision.html) | Trade a wrong answer for a pass. Try this after Labels §3. |
| W03 | [When does a snapshot change?](alias.html) | Change a tensor after a forward hook saves it. |
| W06 · W08 · W14 | [How many edits fit in 600 settings?](dose.html) | Match steering strengths across linear decoders. |
| W17 | [Which direction survives PCA?](spectra.html) | Move two eigenvalues through a tie. |
| W43 | [Who comes second after deletion?](deletion.html) | Refit a model after a training example disappears. |
| W46 | [How much can seven switches cost?](delta.html) | Hold the predictions fixed and move the gate. |
| W49 | [When the target disappears](frontier.html) | Swap a distractor with and without the target. |
| W51 · W52 | [Which head would you have chosen?](uncertainty.html) | Repeat a search over heads on paired scenes. |
| W52 | [Does the swap order matter?](paths.html) | Clamp one signal while changing another. |
| W53 | [Which questions changed?](drift.html) | Match two runs by prompt, then compare the scores. |
| W54 | [Who got both answers right?](overlap.html) | Vary the overlap between two sets of successes. |
| W56 | [Which total wins?](lottery.html) | Condition on which tickets won. |
