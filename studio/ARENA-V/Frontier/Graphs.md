# Circuit tracing · Would you trust the halfway patch?

**Predict first.** A sparse surrogate reconstructs the native branch on every natural input. Both directions of a donor swap reproduce the exact change in the answer margin. Even the endpoint derivatives match. Can a half swap move the margin the wrong way? Write an example or a proof. Then choose a competitor for the surrogate.

## Three kinds of evidence

1. **The method.** [Anthropic, Circuit Tracing, 2025](https://transformer-circuits.pub/2025/attribution-graphs/methods.html), “The Local Replacement Model” and “Evaluating Mechanistic Faithfulness.” A cross-layer transcoder predicts multiple layers’ MLP outputs from sparse features. On the reference prompt, fixing attention patterns and normalization denominators and adding the original reconstruction errors gives exact replay. The authors separately test perturbations. They report a .72 Spearman correlation for feature-to-feature influence versus measured effects and warn of errors over depth. A rank correlation cannot certify effect magnitudes.
2. **The shortcut.** [Lange and colleagues, 2 February 2026](https://www.lesswrong.com/posts/6CS2NDmoLCFcEJMor/cross-layer-transcoders-are-incentivized-to-learn-unfaithful), Figs. 2–4, Table 1 and limitations. On their Boolean toy, the cross-layer system recovers both stages’ outputs with no active second-stage features. An early decoder bypasses an intermediate the native model actually needs. They explicitly lack equivalent ground truth for Gemma. Ask which edit severs only the intermediate path.
3. **A related test in real models.** [Wrona, December 2026 preprint v1, Eqs. 1–2 and Table 2](https://arxiv.org/pdf/2612.06206#page=2) edits a **single** branch, then uses the native downstream computation. At 5% of the donor displacement a native first-order approximation beats the transcoder in all 29 qualified cells. At full displacement the transcoder wins 25. Four native Jacobian evaluations along the path beat it in all 23 measured endpoint comparisons, at a different access cost. This tests response prediction. It does not evaluate an entire attribution graph.

## Change the sampling question

At full displacement compare the transcoder with a ridge map fitted per template and dose on separate records. A win means smaller printed relative RMS error of the final margin change. [Tables 8–9, p. 11](https://arxiv.org/pdf/2612.06206#page=11) and [the local transcription](../Checks/graph.py) contain the inputs. The author already flags the capital task. **Does a majority win survive drawing the task uniformly before drawing a cell?**

<details><summary>Reweight the same measurements, then hold the site fixed</summary>

| Readout | Transcoder wins | Qualified cells |
|---|---:|---:|
| Capital | 12 | 13 |
| Pronoun | 1 | 8 |
| Subject–verb agreement | 1 | 5 |
| Indirect object | 2 | 3 |

Uniform over cells gives 16/29 or **55.17%**. Uniform over tasks, then cells within task, gives **47.87%**. If capital has probability $p$ and the remaining weight splits evenly, the chance is $12p/13+119(1-p)/360$. It crosses half at $793/2773$ or **28.60%**. The two original samplers weight the other three tasks differently too. Neither win rate measures expected loss magnitude.

**Which loss would you minimize?** Keeping equal task weights, the average reduction in relative RMS from ridge to transcoder is still **+.04546** despite the transcoder winning fewer than half the draws. Also separate primary from neighboring cells. The primary panel gives 8/12 wins and 58.33% task-weighted wins. Its neighboring panel gives 8/17 and 46.875%. Only the combined win fraction changes sides under reweighting. The two panels reuse lexical records.

Could capital simply have inherited easier checkpoints? At each of the **nine** model–layer pairs with capital and another task, subtract transcoder error from ridge error in each cell. The capital gap exceeds even the largest other gap at that site. The smallest lead is .198 at Gemma-3-270M L15, from $(.685-.323)-(.265-.101)$. Rounding each entry by up to .0005 leaves at least .196. This post hoc comparison addresses site mix only. Task-specific signal scales, qualification, template fit sizes and shared examples remain. Nine sites do not supply nine independent replications. See §2 on selection and record reuse.

</details>

## The mathematics of a frozen error

On a line from recipient to donor, let $f(t)$ be the native branch, $T(t)$ its surrogate and $e(t)=f(t)-T(t)$. A frozen correction returns $T(t)+e(0)$. Its branch discrepancy, native minus corrected, is **$e(t)-e(0)$**. Updating the correction from the edited native branch would force agreement by construction. For a nonlinear downstream reader, carry each branch vector through that reader before comparing margins.

<details><summary>Construct the smallest-degree polynomial trap</summary>

Take a scalar identity reader. The only natural branch inputs are 0 and 1. Set $T(t)=t$ and $f(t)=t-16t^2(1-t)^2$. Matching values and slopes forces two double roots in a polynomial difference, hence degree at least four unless identical. At half dose the surrogate predicts +.5 from zero. The native change is **−.5**. The discrepancy is zero at both endpoints, quarter-dose magnitude .5625 and maximum magnitude 1 halfway. This is a constructed smooth branch. It makes no claim about how often neural models do this.

A useful guarantee needs regularity. For the **margin** discrepancy $h$, assume $|h''|\le M$ everywhere. Between observations $a,b$ the linear interpolation error is at most $M(t-a)(b-t)/2$. Subtract the interpolating line and sandwich the remainder between those two signed parabolas using convexity. If measured knot discrepancies are bounded by $\epsilon$ including measurement uncertainty, the whole path satisfies

$$\max |h|\le \epsilon+M\,(\text{largest gap})^2/8.$$

Spacing knots uniformly minimizes this bound. With $M=0$ the endpoints suffice. Unknown curvature, a gate jump or an unsupported smoothness assumption removes this certificate. A finite grid still tests discrepancies **on that grid**.

</details>

## A visual experiment worth ruling out

**Unrun proposal.** Use two tasks per layout. Change only the queried shape’s color for the color question. Move only the marker to reverse which of two shapes is nearer for the relational question. Test both edits under both questions. The irrelevant crossed edits should preserve the answer. This compares task–edit combinations. It cannot isolate task type by itself. Balance answer codes. Fix the site on development layouts. Forecast that the surrogate gains more over ridge on direct color retrieval than on relational judgments. A stronger rival is simply better native signal on color items. Match signal bands using a separate pilot, balance fit counts, use identical donor pairs within task for every predictor and include an irrelevant-border donor. Freeze the correction on each recipient. Test doses .05, .25, .5 and 1 in both directions. Keep failures and report low-signal cases with absolute error.

For each family average absolute margin errors across directions, mappings and doses. Compare ridge minus surrogate between tasks on the same held-out layouts. Resample whole layout families. An interval wholly below zero reverses the forecast. One spanning zero leaves it unresolved. If only full doses succeed, restrict the claim to donor replacement. If intermediate doses create unnatural states, repeat with separately rendered physical changes and report those as a different intervention.

## Closed-book transfer

A colleague claims every discrepancy is at most .05. An independent guarantee gives $M=8$ and every measured knot has true discrepancy at most .01. The endpoints are included. How many equally spaced interior observations suffice by this bound? What if the surrogate has a threshold jump?

<details><summary>Score one point per step</summary>

With $n$ intervals require $.01+1/n^2\le .05$. Five intervals suffice. That means **four interior observations**. Four intervals certify only .0725. With a possible jump the certificate fails. Report the observed grid or bound both sides of each discontinuity separately, including the value at the jump. Score out of four for inequality, interval count, observation count and failure condition. If you miss the last, build a narrow pulse between adjacent measurements.

</details>
