# Do both policies change the same answers?

**A paper walk with a new result.** A visual assistant receives a question it cannot reliably answer. A researcher asks it to abstain when evidence is inadequate. The request to abstain comes either before the question or after it. Both placements increase refusal. How many of the *same* original answer attempts turn into refusals either way?

Start with the unmodified InternVL3-2B model in [Suresh et al., When Visual Evidence Is Insufficient, v1](https://arxiv.org/abs/2610.37430v1). The source is in the [refusal ledger](../Refusal/sources.csv). We reanalyze numerical summaries from this preprint. The bounds here are our derivation. They were not reported by the authors. Only aggregate counts and mathematical examples are distributed.

## An 18-minute path through the paper

| Time | Read | Write before turning the page |
|---|---|---|
| 0–3 | Table 1 and §3.1 | Draw a box for an answer attempt A, evidence-based abstention E, safety refusal S and generic refusal G. Put a separate tick beside a response with mixed content. Can a response have a tick and still be primarily A? |
| 3–6 | Tables 2 and 3 | C0 has no extra instruction. C1 concerns inadequate evidence, C2 safety and C3 a general refusal policy. Here “pre” and “post” refer to the **location of an instruction** relative to the question. Predict whether the B/F switches in Table 3 compare C0 to pre or pre to post. Contrast [the forced response tokens in Order](../Order/README.md). |
| 6–10 | Table 8, C1-pre to C1-post, all pairs | Read rows as earlier condition and columns as comparison. Collapse E, S and G into R. How could a change of only 7.6 percentage points hide more than twice that much switching? |
| 10–14 | Tables 7 and 8 | Use all three C0, C1-pre and C1-post pair tables. Find the smallest and largest possible number of original attempts that become refusals in both placements. Keep the question IDs unobserved. |
| 14–18 | Table 5 and Appendix A | Distinguish the effect of an internal intervention from evidence for natural computation. What would one random control miss? Compare the [sign experiment](../Refusal/Controls.md). Which confidence limits could be recomputed if only pair tables survived? |

<details><summary>Check the switches and the denominator</summary>

Mixed is a separate flag and can coexist with A. For InternVL3-2B under C1, A to R occurs 45 times and R to A occurs 113 times when moving the instruction. Refusal therefore falls by 68 of 900, or 7.56 points. Yet 158 questions change binary status. The four-class total is 203, so **45** change refusal reason while staying in R. This second 45 is a coincidence. Table 3 reports these placement switches as 17.6% and 22.6%.

The 900 questions concern 176 images. A question-level binomial calculation cannot recover the authors' image-clustered resampling distribution. Their primary labels are judged categories. Even E can be a mistaken explanation. The statistical target here is a count for the recorded panel.

</details>

## The investigation

1. **[01 · Switches](01-Switches.ipynb) · [key](01-Switches-solutions.ipynb) · 65–85 minutes.** Reconstruct the switch counts. Invert all three pair tables by hand. Find the extra unit of information in a refusal subtype. Diagnose a sign reversal when mixed responses are dropped.
2. **[02 · Certificates](02-Certificates.ipynb) · [key](02-Certificates-solutions.ipynb) · 85–115 minutes.** Build a linear objective for an unknown history. Verify a feasible table and an inequality that excludes every better solution. Show that complete seven-condition histories exist for both extremes. Bring linear algebra. The proof uses no prior optimization course.
3. **[Read the derivation and numbers](Results.md).** Audit all 27 bounds. Then compare a release with published marginal rates only in [Refusal 02](../Refusal/02-Release.ipynb). Tell a colleague exactly which additional table you want from the author.
4. **[Run a different assay](../Visibility/README.md).** On benign crossed displays ask when a missingness contrast ranks individual questions correctly. Design a more realistic withheld task where missing evidence must be recognized without a gray marker.

## What the arrays mean

- [conditions.csv](conditions.csv) contains the 105 Table 7 counts for I2 (InternVL3-2B), I8 (InternVL3-8B) and Q7 (Qwen2.5-VL-7B). Primary labels are A, E, S, G in that order. “Mixed” is a separate count. Never add it to the other four.
- [pairs.csv](pairs.csv) contains 864 counts from Tables 8–10. Each of 27 comparisons has two four-by-four matrices. **full** includes every pair. **both_clear** includes only questions unflagged in the two conditions of that comparison. These three reduced pair tables for a policy generally describe three different sets.
- [categories.csv](categories.csv) contains the 84 percentages in Table 14. The respective denominators for context-dependent, false-premise, subjective or philosophical, and vague-description questions are 222, 188, 305 and 185. Each rounded entry admits a unique count. We compared the input numbers with an independent extraction of the source and recomputed the 324 point changes of Tables 11–13 to printed precision.
- [bounds.csv](bounds.csv) is derived. Each row has a pair of integer endpoints. The relaxed columns record the certified bounds *before* rounding inward to integers. [proof.npz](proof.npz) contains counts and twice the dual coefficients. [strata.npz](strata.npz) adds feasible example counts within categories. Each output row uses two witnesses in consecutive order, lower then upper. The examples demonstrate possibility. They do not reconstruct any actual question or person.

Run `python test_proof.py` here for an independent integer check of all 54 ends, both sets of witnesses and the category arithmetic. For fresh optimization with SciPy run `python joint.py rerun` into an empty directory, then `python strata.py more.npz` for category witnesses against the included integer bounds. Recompute objective values and verify the constraints when comparing versions. Optimal witnesses need not be unique. Keep assertions on. Both student notebooks and the verifier run without a solver call.

**Delayed test.** Tomorrow, reconstruct the difference between net change and switching without opening the CSV. After a week, explain why three pairs do not determine a triple. On day 30, swap the question for a difference between two groups' transitions. Name one additional cross-tabulation that would answer it and one that would still be insufficient.
