# Read the recurrence as an experiment

Give yourself 45 minutes. Pick one paper pair below and spend ten minutes drawing the state before reading its benchmark tables. Spend ten deriving a counterexample. Use fifteen to compare with the notebook and ten to defend the narrowest claim that survived. The numerical results below are spoilers from the synthetic exercises.

## 1 · What information actually survives?

Read [Blelloch, Prefix Sums and Their Applications, §1.4.1](https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf) with [Mamba, Eq. 4, Algorithm 2 and §3.5.1](https://arxiv.org/abs/2312.00752). Identify the associative operation, its identity and the terms that depend on the input. Parallelizing a recurrence requires composition in order. Swapping the order of two writes generally changes the answer.

**Derive without notes.** For a frozen diagonal recurrence, the coefficient on an old state at t is the product of multipliers from the next frame through t. A later read gain multiplies that coefficient once. Under a constant rate and blank drive the same elapsed time produces the same decay whether split into three or thirty frames. Keeping a fixed per-frame multiplier while changing frame rate instead changes the physical time constant. Test this on two samplings of the same pulse.

**Transfer limit.** A real token can change its own drive, clock and future projections. Compare a state pulse, an input edit and an input edit with the old clocks replayed. A state pulse estimates sensitivity along one route. It may miss effects entering later through a convolution cache.

## 2 · Two meanings of “attention to the past”

Compare [DeltaNet §2.2](https://arxiv.org/abs/2406.06484) with [Gated Delta Networks Eq. 10 and §3.2](https://arxiv.org/abs/2412.06464). Underline where global decay acts. Circle the term that subtracts the old prediction at a key. Removing that subtraction changes what happens when two writes disagree.

**Check the sign.** In lab 02 the first value has effect .6−.7b as the second write strength b rises. At b=6/7 it becomes invisible to the chosen query. At b=1 it contributes −.1. The memory can still respond positively to another query. Distinguish cancellation at readout from a write that erased the entire stored component.

**A stronger exam.** Keep the first key fixed and rotate the second key through a half-circle. On paper bound the final response for every angle, then test a grid. For unit q and first key, the leading term is their cosine. At full overwrite the remaining response is that cosine minus the product of two projected cosines. The identity for cosines of sums predicts the extrema. Explain why the result alone cannot describe arbitrary changes to a learned query.

## 3 · Routing, interference and fairness

Read [Mixtral Figure 1 and §2.1](https://arxiv.org/abs/2401.04088) next to [Artetxe et al. §3.1](https://arxiv.org/abs/2112.10684). Locate expert selection, normalized combination and any capacity constraints separately. Avoid transferring a scheduler detail from one model to the other.

**Audit the four corners.** The top-one example moves expert scores from (4,1) to (2,4) and switches A to B. The total is zero. Changing expert inputs first costs 2. Changing them last gains 3. Report the resulting interaction of 5 alongside the two averaged effects of +.5 and −.5. Swapping gate vectors alone would measure one ordering.

**Change the unit.** Six identical requests contend for three slots. Group order alone creates admission rates of 100% and 0%. Randomizing order gives both groups 50% in expectation. Now compare a scheduler that processes images in fixed order with one that interleaves patches across images. Measure per-patch admission, per-image coverage and answer correctness. Those three denominators can disagree. A simulation with artificial cohorts cannot establish a demographic disparity.

## 4 · Common time, missing information and sensor shift

Read [Owens and Efros §3](https://arxiv.org/abs/1804.03641) and [Körding et al. Figures 1–2](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0000943). One study uses artificial temporal misalignment as supervision, and the other studies how humans integrate spatial evidence. Write down what the hidden variable means in each. Our capstone supplies a known physical clock and a controlled device delay.

**Diagnose the 50% result.** On crossed frames, a model trained without conflicts ties every time. A two-slot model never ties and cannot obey both sound instructions. A late signal disrupts even the previously easy agreement trials. Try the three repairs in the opposite order and keep the original panel. A repair can be sufficient for one failure yet ineffective when another failure co-occurs.

**Challenge the timing assumption.** Revisit [the saved-state check in 04](04-Synchrony.ipynb). With a two-tick delay, how many slots preserve the far light if the reader writes the new frame before answering?

## Retrieval schedule

| Return | Rebuild from memory | Check with |
|---|---|---|
| Day 2 | Reset versus padding in the forward and backward | The all-prefix test in 01 |
| Day 7 | A negative influence from positive key similarities | The crossing in 02 |
| Day 21 | A frozen-weights intervention with zero net effect | The four corners in 03 |
| Day 45 | A timing fault with the same score as a missing contrast | The paired sound swap in 04 |

Close each review by specifying the measurement that would reverse your diagnosis. Carry any unresolved discrepancy into [a methods seminar](../Atlas/Methods.md).
