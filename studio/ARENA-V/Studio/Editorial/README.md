# What changes in the 60-week route?

Choose one investigation for the week. Try the suggested Studio lab first, then compare its evidence with the original weekly problem. W01 brings visual conflict forward by 45 weeks. W03 gives you a trainable system to return to at W21. W05 puts measurement before optimization. W08 and W27 bracket a gradient lesson with a solver failure. W13, W34 and W38 revisit harm as an interaction, a learning trade-off and a causal claim. W41 introduces generative dynamics before W50. The [full list](../Desk/labs.txt) gives the later transitions. Each alternative changes the learning goal and may take a different amount of time.

## Six prediction challenges

Write your prediction before reading the comparisons below. The [six challenge cases](../../HANDOFF.md) include worked answers and reasons to reject a forecast. The [proposed guide edits](proposed.patch) show where to place each prediction in five guides. Line numbers refer to the [pinned research track](https://github.com/shinobiultra/ARENA_3.0_Extended/tree/40484afce54b3bebd585b5c496cb40d139cf4986).

| Slot | Evidence and editorial decision |
|---|---|
| W17b | [Guide L504](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/research_track/blocks/B04/README.md#L504). The two saved 216-number rates are .126 and .856. The [scorer](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/research_track/blocks/B04/w17b.py#L99) reuses the list test object and compares the second pass at 23 positions. Try the equal-volume forecast. Saved aggregates alone cannot certify the original token identities. Hold stronger replication claims. |
| W44 | [Guide L559–567](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/research_track/blocks/B09/README.md#L559) has all three counts and the 47% disclosure. Compute the bound before that sentence. Cover the rest of the paragraph when forecasting. Keep W45 separate. |
| W48 | [Guide L404–411](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/research_track/blocks/B10/README.md#L404) still contains 10.5 and 10.2. Both end at 7.0. Use the multiplier challenge in place of the inference. Even exact proportionality on one scene need not generalize. |
| W52 | [Guide L267](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/research_track/blocks/B11/README.md#L267) and [code L228–250](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/research_track/blocks/B11/w52.py#L228). The five are head–position cells. The free cells recompute. Ask the question, preserve the next explanation. Transfer to V3’s explicit four-input grid. |
| W54 | [Code L689](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/research_track/blocks/B11/w54.py#L689) prints “both” before the interpretation. Both stored ablation rates are .5875. Permit the cue if the student saw that table. See calculation below. |
| W56 | [Guide L203–209](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/research_track/blocks/B12/README.md#L203) defines both lotteries before the prompt. Add the qualitative disagreement forecast inside the prediction. Keep the two numeric predictions. |

### W54 now has a more precise answer

For each ablation use its rate on broad lookup, rule and optionally restricted lookup. A fixed strategy blend needs one common nonnegative weight vector summing to one. Minimize the maximum absolute difference from (.5875,.5875). The [saved fractions](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/research_track/blocks/B11/results/W54_compare.json) give **16.48 percentage points** at about .4550 broad lookup and .5450 rule. Adding restricted lookup buys nothing on this criterion. Delta’s 16.85 uses rounded percentages consistently. Don't mix precision across rows. The mismatch rules out this particular fixed blend at the stored point estimates. Prompt-level stratification, selection and uncertainty remain live rivals. See [the countermodel](../../Notes/02-ICL.md).

### Recheck with a separate checkout at the pin

Run from `studio/ARENA-V` in the current repository. Point `COURSE` at a separate clean checkout of revision `40484afce54b3bebd585b5c496cb40d139cf4986`. The Python check reads those guides and reconstructs the six edits. The Git check tests the historical patch without applying it. Some of these questions have already changed in the live lessons.

```bash
python Studio/Editorial/review.py "$COURSE/research_track/blocks"
python Checks/returns.py "$COURSE/research_track/blocks"
git -C "$COURSE" apply --check "$PWD/Studio/Editorial/proposed.patch"
```

All twelve week JSON files were checked against Git blob IDs at acquisition. [Snapshot](../Desk/snapshot.json) preserves their parsed contents with the blob IDs, plus the six alternate cases. There are 213 distinct reading records and 210 source targets, with three paired records A60/L23, A57/L6 and A59/L16. The 26 math and eight history targets bring the total to 244. The count 732 includes the optional history returns. W59–60 revisit earlier assignments. This edition preserves prompt texts, dates and modes from that revision. Study Desk generates the short recall cue from the title, as in the pinned course. Its open contrast and transfer cards show the common principle for self-assessment. The separate seminar questions have their own answers. Pending draft extras G40 and A50 remain outside the alternate-case list.
