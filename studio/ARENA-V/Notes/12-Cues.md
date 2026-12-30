# Can the perfectly stable cue be the one the model gives up?

Optional G23 transfer. A finite optimization exposes the failure. The separate Gram-matrix check is conditional on the plotted statistic.

**One-minute prediction · W56.** A sign carries a large symbol A and a small mark B. A reader must reconstruct both clean signals. A is dimmed by one unit on exactly one sign. B is never touched. Would you keep the same reader if you moved the dimming from a sign with A alone to one carrying both marks?

| Reader | Total squared error over 50 clean signs | Extra error if A alone is dimmed | Extra error if A beside B is dimmed |
|---|---:|---:|---:|
| Ignore B | .40 | 1 | 1 |
| Store A and B on opposite ends of one axis | .16 | 1 | $1.2^2-.2^2$ |

**Commit first.** Pick the better reader in each column after adding the extra error. Which mark would a feature-count audit call fragile? What stayed fixed?

---

**Reveal.** With A alone dimmed, sharing wins 1.16 to 1.40. With A beside B dimmed, ignoring B wins 1.40 to 1.56. The same change to the same signal flips the decision. Even a perfectly stable B can become too expensive to store because it competes with the degraded A. The dropped cue and the physically altered cue need not coincide.

## Where the numbers come from

This is a new finite example derived from the [two-feature phase diagram in Elhage et al., *Toy Models of Superposition*](https://transformer-circuits.pub/2022/toy_model/index.html). Their article compares single-coordinate and opposite-sign codes. The 50 signs and the nuisance experiment are constructed here.

| Clean target $(A,B)$ | $(0,0)$ | $(6,0)$ | $(0,.2)$ | $(6,.2)$ |
|---|---:|---:|---:|---:|
| Count | 32 | 8 | 8 | 2 |

The clean supports are independent. Each mark occurs in 10 of 50 cases and they coincide in two. Let $A'$ be the observed A. Always score against the original $(A,B)$. Ignore-B returns $(A',0)$. The shared code stores $h=A'-B$ and returns $(\max(h,0),\max(-h,0))$. On clean signs the first reader pays $10(.2)^2=.40$. The second pays $2[(.2)^2+(.2)^2]=.16$ because only the two joint signs incur loss.

When the joint sign changes from $(6,.2)$ to $(5,.2)$, the shared code returns $(4.8,0)$. Its A error was .2 and becomes 1.2. Its B error stays .2. The extra .40 relative to dimming A alone is the cross term $2(1)(.2)$. In fact, for dimming $d$ between 0 and 5.8 the joint-case loss difference, shared minus ignore, is $-.24+.4d$. The ranking flips at **.6**. Moving the dimming to A alone leaves the difference at $-.24$ throughout. This comparison fixes the entire marginal distribution of each input, each target and the A disturbance across the two dimmed panels. Only their coupling changes.

## Could a better choice of weights remove the reversal?

I minimized the average loss over **every real tied row** $w$ in the one-hidden-unit, zero-bias family $\hat x=\operatorname{ReLU}(w^\top w x')$. This is an algebraic check on 50 constructed rows per panel. No model was trained.

| Where A is dimmed | Best shared opposite-sign loss, allowing B weight zero | Best same-sign loss | Winning $\lvert w_B\rvert$ |
|---|---:|---:|---:|
| Nowhere | .00282326 | .00767966 | .948186 |
| A alone | .02006048 | .02624630 | .976792 |
| A beside B | .02656734 | .02624552 | .006745 |

Loss here is the **per-sign sum** over the two coordinates. The final row has a tiny, positive same-sign weight. Calling B “dropped” at a column-norm cutoff of .01 depends on that cutoff. There is also a functional difference. On a B-only sign the fraction of the correct B amplitude reconstructed is $w_B^2$. It falls from about 95.41% in the A-alone panel to .00455% in the joint panel. A change of architecture, free biases or an extra hidden unit may remove this reversal.

**Audit trail.** Simultaneously negating both weights changes nothing. Write $w=\sqrt g(1,s t)$ with $s=\pm1$ and $t,g\ge0$. Let $u$ be the prediction at $g=1$, $N=E[x^\top u]$ and $Q=E[\|u\|^2]$. At a fixed $t$, $g=N/Q$ minimizes the mean loss, giving $7.208-N^2/Q$. On a fixed ReLU branch check endpoints and roots of $2N'Q-NQ'$. For opposite signs, the first joint-row ReLU boundary is 25 when the dimmed sign carries both marks and 30 otherwise. Once a joint row's predicted A vanishes, its error alone contributes $36/50=.72$, regardless of gain. The missing case $w_A=0$ loses at least 7.2.

For the shifted joint panel and opposite signs below 25, $N=7.08-.048t+.0064t^2$ and $Q=6.98-.088t+.0016t^2+.0064t^4$. The two interior stationary points are about .338582 and .719925. Both lose to $t=0$. For same signs, $N=7.08+.092t+.008t^2$ and $Q=(1+t^2)(6.98+.088t+.008t^2)$. The optimum is at $t=.00669779$. The exact-rational checker below isolates all roots in the relevant ranges and compares candidate losses numerically.

## Why this changes the reading

[Adam Elimadi, *Why Does Robustness Reduce Superposition?*, §5, Eqs. 9–10 and Figs. 3–4](https://arxiv.org/pdf/2608.22155v1#page=6) links perturbation training to selective feature loss in a synthetic reconstruction task. I checked the [structured-data code](https://arxiv.org/pdf/2608.22155v1#page=9) and both published figures. The study assigns scales 6 and .2 to groups of 30 and 70. At sparsities .78, .80, .88 and .90 the standard training bars report 62, 55, 0 and 0 dropped features. Adversarial training reports 70 in each case, matching the low-amplitude set within each panel. The partition itself changes across panels. The author explicitly cautions in §5.1 that the reconstruction task only approximates semantic classification. No individual training runs were available for this check.

A [public automated critique](https://pith.science/paper/2608.22155) calls this circular. It is machine-generated commentary, with no peer-review status. Its scale objection is useful. Equal pre-scaling second moments give the large feature 900 times the squared signal. But the scales alone do **not** force pruning. In the clean panel above, the shared code easily wins despite the same ratio. Conversely, observing selective loss after a disturbance cannot tell us which cue was disturbed. These two claims are compatible. The toy calculation tests logical sufficiency. It does not identify the mechanism in the preprint.

### One more check before using the interference plot

[Equations 4–7, p. 3](https://arxiv.org/pdf/2608.22155v1#page=3) define a 100-feature mask but a $20\times20$ hidden-unit Gram matrix $WW^\top$. Transposing to $W^\top W$ fixes the dimensions. **Would that alone explain Fig. 3?** At .88, I read roughly +1.8 mean interference for the 70 dropped features. Use just +1.5 as a conservative visual check.

Suppose the plotted values really are row sums of raw off-diagonal feature dot products. Let $D$ be the sum of the 70 dropped columns and $T$ the sum of all 100. Since each dropped column has norm below .01, $\|D\|<.7$. Their row sums then satisfy

$$
105 \le D^\top T-\sum_{i\,\mathrm{dropped}}\|w_i\|^2 \le \|D\|\,\|T\| < .7\|T\|.
$$

So $\|T\|>150$ and the 30 retained columns would need **average norm above $(150-.7)/30=1493/300≈4.9767$**. The plot also puts the mean kept row sum below zero. This requires $\sum_{i\,\mathrm{kept}}\|w_i\|^2>(T-D)^\top T>150(150-.7)$, so their **root mean square norm exceeds 27.3**. If the kept norms are near one, a transpose alone cannot explain the plotted scale. Normalizing tiny dropped columns before computing cosines, using pre-drop weights or another aggregation could change the answer. Request the exact tensor, preprocessing and time of measurement before interpreting the plot. This is a conditional consistency check, with no inference about the actual code.

## A discriminating visual test

Use matched pairs of harmless fictional signs. Counterbalance which mark is large, keep clean targets fixed and move the same photometric change on A between A-only and joint scenes. Verify unchanged B pixels. Fix input marginals as above and compare a one-dimensional bottleneck with a wider one. Evaluate both marks separately on unchanged, held-out sign families, including B-only signs. For a question-answering model ask about B with counterbalanced answer codes, then ask about A. Compare question-specific margins and a control model given two separate crops. Equal pixel changes can still have different perceptual effects, so also match the isolated A recognition loss.

**Decision.** Define $D$ as the decrease in held-out B-only performance from moving the A disturbance onto joint signs. Predict $D_{narrow}>D_{wide}$ with comparable A-only performance. A paired interval for $D_{narrow}-D_{wide}$ entirely above zero supports a role for capacity. A reversal weighs against that explanation. An interval spanning zero is inconclusive. Keep scene variants together, pair initialization and data order across conditions and resample training runs for claims about learning. A frozen VLM can test immediate cue competition only. A learning claim requires separately fitted models. Context-dependent salience remains a rival even after matching the photometric dose.

**One-minute check on G23.** For W56 transfer, use the first table. Make a prediction before reading the explanation. How would the result change under the co-occurring-objects or pooling examples? Compare your answer with W49 recall and W51 contrast.

## Reproduce the optimum

Run in Python with SymPy. The two candidate tables above use different denominators. Divide the first table's final totals by 50 to compare fixed rows against fitted rows.

[Local calculation · competition.py](../Checks/competition.py)

**The W56 diagram check.** W56 G23 conflicts with the optional pooling example at the end of December 26 chapter 10 even though the old substitution CSV lists a W51 alternative. W46 G5 conflicts with the former fallback question. Both new prompts replace their predecessors if adopted. Never add a second option under an already active ID.

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
