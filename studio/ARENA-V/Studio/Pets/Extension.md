# Which of 3,933 disagreements did we observe?

**Worked example after [Letters](01-Letters.ipynb).** The [planned extension](Design.md) uses the remaining 3,077 test photos, with both answer orders on each. Keep this panel separate from the [592 primary photos](Results.md). Recompute the figures from [the 256M archive](extension.npz) with `python test_extension.py`.

## Start with the denominator

On a blank strip, compare the immediate A/B logit preference with the preference after forcing the two tokens ` Answer:`. They differ on 3,933 of 6,154 prompts. How many disagreements survive if the model must actually take the prefix path and then choose a letter from its **entire** vocabulary?

| Immediate preference | Greedy prefix then A | Greedy prefix then B | Unparsed |
|---|---:|---:|---:|
| A | 137 | 3,579 | 313 |
| B | 49 | 1,793 | 283 |

Only $3579+49=3628$ mismatches qualify. The other 305 forced disagreements fall in the last column. Dividing by all prompts gives 58.95%. Weight species equally, breeds equally within species and photos equally within breed. Now the cat and dog rates are 38.56% and 68.84%, so the estimate is **53.70%**. The weight change matters because the roster contains 991 cats and 2,086 dogs.

Strict coverage is 88.33%. Dividing the weighted disagreement by coverage gives 60.80% **among accepted prompts**, a different question. Resampling paired photos within breed gives a fifth percentile of 52.70%. This exceeds 10%, and coverage clears the 70% requirement. The [report](extension.txt) leaves the formal primary decision with the original panel.

## Change one convention at a time

Of 6,145 prompts with the greedy prefix, 587 then chose a different token. The other nine prompts began directly with A or B. Suppose we accept those direct letters too. Coverage rises to 88.55%, but every direct letter agrees with the immediate preference. The disagreement numerator stays fixed. Five of those nine have a plausible letter *after forcing the prefix*. Treating those as observed third tokens would silently change the path.

Neither response site has an exact recorded A/B tie. The archive stores one winning vocabulary ID per step, so it cannot exclude ties with other tokens. As a sensitivity check, mark immediate blank gaps below .004 logits unresolved. This affects 57 prompts and lowers the conservative estimate to 53.24%. The tolerance is exploratory. Under the original rule, a parser preserving all accepted letters could produce disagreement anywhere from 53.70% to 65.37% by resolving the missing cases.

## Does the larger panel identify a mechanism?

With the misleading word, the later comparison chooses B on 6,151 of 6,154 prompts. The three A choices occur on two dog photos. One gets A in both orders. The other gets both orders wrong. **No photo succeeds in both orders**, even though the mean correct-minus-foil margin is positive at +.088 logits. Large correct preferences can outweigh many smaller errors. Relative to permuted ink, the misleading word changes the mean margin by −.078 logits immediately and −.328 after the prefix.

More photos sharpen an estimate for this checkpoint, format and breed mixture under approximate independence of comparable photos within breed. A system that ignores the image, prefers A immediately and then writes the prefix followed by B would also clear both disagreement thresholds. The extension records no internal swaps. It cannot establish that the model revised an animal belief, identify the route responsible or tell us how a free-form answer would end.
