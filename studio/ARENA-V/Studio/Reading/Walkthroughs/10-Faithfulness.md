# 10 · A surrogate wins the full patch and loses the small one

**Question.** Two functions agree at both ends of a donor replacement. Can one still reverse the local effect, have a much worse small-edit error and yet win a full-dose comparison? Build a candidate pair before opening either source.

**Pair.** Chris Olah, [A Toy Model of Mechanistic (Un)Faithfulness](https://transformer-circuits.pub/2025/faithfulness-toy-model/index.html), preliminary note, August 2025, Desk A38. Rafał Wrona, [What a Full Patch Can Tell Us About a Sparse Transcoder](https://arxiv.org/abs/2612.06206v1), December 2026 preprint snapshot, identified here as WR. Suggested W23–24 and W55. Allow 35 minutes. These studies test different systems.

## An example you can solve before reading

For donor fraction $c\in[0,1]$ use a native scalar response $f(c)=c+c^2$ and a learned response $T(c)=-c+3c^2$. Both outputs start at zero. A third predictor uses the native first-order expansion around zero, $J(c)=c$. Which wins against the native response at $c=.05$, $.5$ and $1$? Give the region where the surrogate has smaller absolute error.

<details><summary>Do the algebra before the table</summary>

The local slopes are $+1$ and $-1$. The Taylor error magnitude is $c^2$ and the surrogate error is $2c(1-c)$. For positive $c$ the surrogate wins exactly above $2/3$.

| Dose | Native | Taylor | Surrogate | Lower absolute error |
|---:|---:|---:|---:|---|
| .05 | .0525 | .05 | −.0425 | Taylor |
| .50 | .75 | .50 | .25 | Taylor |
| 1 | 2 | 1 | 2 | Surrogate |

The surrogate can pass the endpoint even with a wrong derivative sign. One can reverse the challenge by taking $T_2(c)=f(c)+c^2(1-c)^2$. Both endpoint values and both derivatives now match, yet the midpoint error is $1/16$. No finite list of endpoint checks identifies an arbitrary function on the interior.

</details>

## Read each method against its own experiment

| Minute | Action | Record |
|---|---|---|
| 0–6 | Solve the example. Read Olah’s [repeated-point setup](https://transformer-circuits.pub/2025/faithfulness-toy-model/index.html) and hide the feature visualization. | Why might one memorized joint feature be cheaper than several ordinary features? |
| 6–12 | Inspect [Jacobian Matching](https://transformer-circuits.pub/2025/faithfulness-toy-model/index.html#jacobian-regularization-matching) and [Can the Transcoder Cheat?](https://transformer-circuits.pub/2025/faithfulness-toy-model/index.html#jacobian-regularization-cheat). | Which derivatives should vanish in the known model? What would a learned dependence on an irrelevant coordinate imply? |
| 12–18 | Read [Wrona, Eqs. 1–2 and Table 1](https://arxiv.org/pdf/2612.06206v1#page=2). Cover all results. | What state and error stay fixed? Is this a test of a whole CLT graph? |
| 18–25 | Open [Table 8 on p. 11](https://arxiv.org/pdf/2612.06206v1#page=11). First inspect the Qwen3-0.6B L22 IOI row, then the Gemma-3-270M L15 pronoun row. | Does the preferred predictor reverse in both? |
| 25–30 | Read the selection rules on p. 2 and the caption to Table 9. Compare the dedicated sample on p. 1 with the primary sample. | Which layers, models and lexical records are reused? |
| 30–35 | Write a transfer test for a misleading caption. | Name a trigger for retracting a global explanation. |

## Separate three meanings of agreement

**Known computation.** Olah’s native function takes coordinatewise absolute value, implementable as $\mathrm{ReLU}(x_i)+\mathrm{ReLU}(-x_i)$. A repeated vector with ones in its first three coordinates gives a sparse transcoder an incentive to encode an entire recurring example together. Away from the kinks, the native Jacobian is diagonal. Cross-coordinate derivatives in the learned implementation indicate a different local dependence. The preliminary note reports improvement under Jacobian matching in its toy and discusses loopholes. At an exact zero the absolute value has no ordinary derivative. Test nonzero coordinates or specify how you handle the kink.

**Numerical prediction.** For native branch $f$, surrogate $T$ and recipient input $z$, Wrona inserts the change $T(z+\delta)-T(z)$ on top of $f(z)$, leaving the recipient’s reconstruction error fixed. Later computation uses the native model. Denote the resulting changes in a specified final logit margin by $\hat m_i$, with native intervention response $m_i$. The relative RMS is

$$
\epsilon=\sqrt{\frac{\sum_i(\hat m_i-m_i)^2}{\sum_i m_i^2}} .
$$

Predicting no change gives one for nonzero total signal. The statistic weights by squared logit units. If native changes are $(1,10)$, ignoring the first response entirely while predicting the second exactly gives error $1/\sqrt{101}\approx.10$. That is a complete miss on one of two examples.

**Scope of the evaluation.** At 5% dose Wrona reports lower Taylor error in all 29 signal-qualified cells, with a transcoder win over Taylor at full dose in 25. Four native Jacobian evaluations along the path beat the transcoder in all 23 measured full-dose comparisons at a different access cost. These are counts of selected cells. The primary panel contains 12 qualified out of 28 design entries and the neighboring-layer panel adds 17 of 26, with lexical records shared.

<details><summary>Check the row-level exceptions</summary>

In Table 8 the Qwen IOI row has Taylor vs transcoder errors .016 vs 1.005 at 5% and .308 vs .987 at full dose. Taylor wins both. The Gemma pronoun row has .120 vs 1.266 at 5% and 1.280 vs .101 at full dose. The winner reverses. The opening example instead uses a dedicated 256-block panel and reports slightly different numbers. Copying one column from each would manufacture a comparison. The study assesses one branch’s response and downstream readout. It cannot certify or reject an entire circuit-tracing method.

</details>

## Write the next experiment

At one fixed vision layer, compare a native derivative, dictionary prediction and a same-cost baseline on the same scenes. Lock three interpolation fractions, one full replacement, one sham, and a clean-label ceiling before viewing confirmation data. Preserve scene, token, donor and sign through the complete path. A high endpoint score with a wrong intermediate sign retracts the path claim. A poor surrogate at every dose can still rank candidate features well. Report both ranking and calibration. Use [the Delta graph exercise](../../../Frontier/Graphs.md) to see how reweighting tasks changes another comparison.

**Return from memory.** After two days derive the crossover. After nine days produce an exact-endpoint, wrong-interior example with matching slopes. After a month design a sampler study in which a final image statistic agrees while the intermediate trajectory differs. Bring a control for numerical discretization from [Generation 02](../../Generation/02-Guidance.ipynb).

[Previous · tracing](09-Tracing.md) · [Sprint map](README.md)
