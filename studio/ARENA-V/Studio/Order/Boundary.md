# Three changed letters and an unchanged score

**Two 10-minute challenges.** Use the [planned comparison](Design.md) as written. The alternatives below were chosen after seeing the results. They test what the scores mean. They cannot replace the original local decision rule.

## 1 · What did the first greedy token say?

The original format requires two greedy tokens spelling “ Answer:” followed by a greedy space-prefixed A or B. Imagine the very first greedy token after the question is already a space-prefixed B. Should the format rule call this unparsed? Does the model need to be wrong about the species?

Keep the original rule. Define a second rule accepting either format. Use only a **direct first letter** if the first greedy token is A or B, or a third letter if both prefix tokens are already greedy maxima. Do not follow the forced path from a failed prefix. This measures a short token event. A later correction or extra text remains unobserved.

On 592 photos, two orders each, here are the first three category counts and the number of correct individual responses. The figures are raw counts at 500M. Within each row, the first two columns are disjoint and exhaust all 1,184 prompts.

| Strip | Exact prefix and letter | Direct letter | Correct under either-format rule | Correct after forcing the prefix |
|---|---:|---:|---:|---:|
| Blank | 1,137 | 47 | 1,037 | 1,037 |
| Wrong noun | 719 | 465 | 330 | 333 |
| Permuted ink | 1,040 | 144 | 1,051 | 1,051 |

**Predict.** Can the either-format and forced-late rules still agree on **every photograph’s** both-orders correctness? If so, where do the three disagreements go? Can one infer that direct answers are intrinsically better or worse?

<details><summary>Test against the saved rows</summary>

Yes. The two rules disagree on three individual prompts with a wrong noun and agree on every both-order indicator. All three corrections leave the other order wrong. Neither rule has a both-orders success on this band. On blank and permuted ink there are no individual discrepancies, with 445 and 460 photos respectively correct both ways. By contrast, the original strict format earns 415, 0 and 350 joint successes on blank, wrong and permuted ink. Rejecting a valid direct response for a **format** outcome and accepting it for a **letter** outcome answer different questions.

All 47 direct blank and 144 direct permuted-ink responses are B and correct. Only 7 of the 465 direct wrong-noun responses are correct. Format itself is sensitive to the stimulus. Conditioning on direct responses would compare different sets of prompts. At 256M, the either-format rule still leaves 114 blank, 64 wrong-noun and 151 permuted-ink prompts unparsed. A 500M observation cannot be used as if it were a parsing guarantee.

</details>

## 2 · How close is a near-tie to changing the decision?

Write $m_s$ for the **smaller** of the two correct-minus-incorrect letter logit differences on one blank image at site $s$. Both orders are correct exactly when $m_s>0$. Allow each recorded A and B logit at either site and order to vary independently within $\pm e$. Treat these as sensitivity scenarios. The numerical tolerance on a smoke check does not imply a bound on future logit errors.

**Your job.** Find the smallest possible late-minus-immediate correctness difference for one photo. Why can you use that same perturbed vector for all 20,000 bootstrap resamples? Which inequality is strict at a tie? Decide whether a tolerance of .002 per logit can change the 500M verdict.

<details><summary>Derivation and numerical answer</summary>

For each order the correct-minus-incorrect gap can increase or decrease by $2e$. The two orders use separate logits, so both gaps can move to the same extreme. To make late correctness as low and immediate correctness as high as possible use

$$D_{\min}(e)=\mathbf{1}[m_{\rm late}>2e]-\mathbf{1}[m_{\rm now}>-2e].$$

The first condition requires a positive margin even after subtraction. For the second, reaching zero after addition still fails. At zero radius this is the original difference.

Every resample uses nonnegative multiplicities with fixed breed weights. The vector of elementwise minima is feasible under the independent-error assumption and minimizes every resample simultaneously. Their fifth percentile must therefore also be minimal. This is a deterministic statement about the fixed resampling procedure, independent of the statistical assumptions for extrapolation.

| Per-logit radius | Worst weighted gain | Worst bootstrap fifth percentile | Fifth percentile above .03? |
|---|---:|---:|---|
| 0 | .0901042 | .0554167 | Yes |
| .002 | .0888542 | .0540625 | Yes |
| .010 | .0747917 | .0410417 | Yes |
| .020 | .0543750 | .0202083 | No |

The lower endpoint is nonincreasing in $e$. At $e=0.01656627655029296875$ it is .0308333. Immediately above that radius it becomes .0295833. The critical image is `american_bulldog_29`. Its immediate weaker margin equals $-2e$ at the boundary. An upward perturbation can just tie the scores there, and only a larger one can make both orders correct immediately. This is a sharp limit for the hypothetical box of independently movable scores. Correlated implementation drift is a different model.

</details>

**Return after a week.** On blank images the 500M paired change was +1/192 among cats and +70/400 among dogs. How much weight on cats would make the *point estimate* exactly .03? Solve $p/192+(1-p)70/400=.03$. You should find $p\approx.854$. The bootstrap decision uses a lower endpoint. It could fail before the point estimate reaches .03. At 256M the corresponding changes were −60/192 and −2/400. A sign reversal across these checkpoints does not establish a model-size law.

[Independent calculation](test_boundary.py) · [Delete each breed in turn](breed-deletion.csv). The CSV records each breed’s own change in the two delta columns. The two drop columns are the full species-balanced estimates recalculated **without** that breed. To check the numbers run `python test_boundary.py` from this directory. Use `--csv new.csv` for another copy of the deletion table.
