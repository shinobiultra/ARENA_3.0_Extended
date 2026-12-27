# Predict what changes after one edit

Try these six changes after the five-experiment notebook and the [mid-MLP readout study](lenses.md#mid-mlp-readout). The [CPU lab page](../labs/README.md) has the notebook downloads and setup instructions. Allow 20–30 minutes. The [Deep Learning Alchemy quiz](https://deep-learning-alchemy.github.io/quiz-basics.html) illustrates the forecasting format.

All six runs use base seed 47. Items 3–6 use the same 64 unordered validation pairs. Each pair appears in both orders, each with an agreeing and a conflicting badge. That gives 256 forced A/B choices, including 128 conflicts. The linked lens table averages seeds 3, 11 and 29 on a different set of pairs.

Before opening the reveal, write your interval and one sentence linking the edit to an earlier measurement or derivation. All outputs are fractions in [0, 1].

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.

| A | B | C | D | E |
|---|---|---|---|---|
| 0 to below .20 | .20 to below .40 | .40 to below .60 | .60 to below .80 | .80 to 1 |

## 1 · Break a dictionary · Easy

In the CPU notebook's experiment 04, train the one-word verbalizer for eight epochs. With a matching decoder, mean probability on the externally correct word is .9362. Shift the mapping from words to reconstruction prototypes and retrain for eight epochs from the same initial policy. Predict the new mean probability.

~~~diff
- verbalize(seed=47, offset=0, epochs=8)[1, 2]
+ verbalize(seed=47, offset=1, epochs=8)[1, 2]
~~~

## 2 · Give the image one more vote · Medium

Does the flip rate transfer across seeds? In experiment 03, find the strength .90 row in the output of `lab.retrieval_trial`. The notebook uses seed 2. Use that row to predict the flip rate at .90 on a new draw with seed 47.

The answer is the index of the largest coordinate of `strength * visual + caption`. The four visual coordinates start as a one-hot vector with independent Gaussian noise of standard deviation .14 added to each. Draw 1,000 pairs of visual and caption classes independently and uniformly from four labels. Encode the caption as a one-hot vector. Keep the noise and caption fixed when changing the visual class to the next one. At strength .75 this flips .060 of answers on seed 47.

~~~diff
- retrieval(seed=47, strength=.75)[-1]
+ retrieval(seed=47, strength=.90)[-1]
~~~

## 3 · Does normalization change the winner? · Easy

After SFT, reading through the actual remaining MLP obtains .9414 accuracy. The mean-J readout obtains .9180. Fit a scalar $a$ on the training labels and learn that $a>0$. Predict the new A/B accuracy. The norm is the toy RMS operation with no bias or gain.

~~~diff
- score = norm(u @ J.T)[0] @ direction
+ score = norm(u @ (a * J).T)[0] @ direction
~~~

## 4 · Remove the transport map · Medium

On the same supervised checkpoint the mean-J readout gets .8516 on conflict questions. Predict conflict accuracy after replacing the mean Jacobian with the identity. Assume the answer head has only seen the post-MLP residual during training. The [lens results from other seeds](lenses.md#mid-mlp-readout) average both badge states for the supervised checkpoint. The conflict column refers to a different training objective. How much confidence can you place in transferring those numbers here?

~~~diff
- reader = "J"
+ reader = "raw"
~~~

## 5 · Change which comparison is scored · Hard

On the same validation pairs, after **truth-reward** GRPO the raw residual readout gets .8125 accuracy over a balanced mix of agreement and conflict. Changing only the badge flips the answer on 46 of 128 ordered pairs (.3594). Suppose at least 25 of those 46 flips follow the badge, meaning the new choice matches the new badge. Which interval must contain the accuracy on conflicting badges?

~~~diff
- mean(correct)
+ mean(correct[conflict])
~~~

## 6 · Ask for truth after training on the badge · Hard

On conflict examples after **badge-reward** GRPO, the model is always wrong. The raw residual also chooses the suggested side on every case. Replace the unembedding direction with a linear ridge classifier fitted to the correct larger side on training pairs. The input state itself is unchanged. Predict conflict accuracy. Give the best rival interpretation even if you are confident.

~~~diff
- reader = "raw"
+ reader = "ridge"
~~~

<details>
<summary>Score the six predictions and inspect the reasoning</summary>

| Item | Key | Measured | Why |
|---|---|---:|---|
| 1 | A | .0994 | A permutation directly rewards a different word. An initially meaningful policy can unlearn the external mapping. |
| 2 | B | .3480 | The seed-2 rate was .359 at the same strength. Both draws land in B. Raising the weight lets more visual coordinates beat the caption while retrieval stays fixed within each draw. |
| 3 | E | .9180 | A positive scale and a positive RMS denominator cannot reverse the A/B margin sign. This prediction is exact given the assumptions. |
| 4 | C | .5234 | A direction trained after the MLP can be badly aligned before it. This is an empirical answer. A generic theorem cannot set that interval. |
| 5 | D | .6328 | Of $0.8125\times256=208$ correct choices, the 46 flips contribute one each. That leaves $(208-46)/2=81$ ordered pairs correct with both badges. At most 21 flips go against the badge, so 81 to 102 of 128 conflicts are correct. In this run all flips follow the badge, giving 81/128. |
| 6 | E | .9141 | Supervised labels let a reader recover a useful decision rule from the state. The probe might do the comparison itself. It gives no proof the original computation used that rule. |

Keep two scores, each out of six.

- **Interval.** Give yourself one point when your letter matches the key. A fixed letter earns at most 2/6.
- **Reason.** Give yourself one point when your original sentence identifies a relevant measurement or derivation and uses it to explain the expected effect of the edit or a specific limit on what you can infer. Use the Why column as feedback. For item 4, for example, explaining why a direction fitted after the MLP can be misaligned before it earns the point, even if you missed the interval. For item 6 include a rival explanation to earn this point. Naming a method or repeating a number without connecting it to the edit earns zero.

With the [CPU setup](../labs/README.md), regenerate all six measurements from the repository root.

```bash
OPENBLAS_NUM_THREADS=1 uv run --offline --no-sync python -m research_track.labs.quiz_runs
```

</details>

## Bonus

For item 5 show that the flip rate alone is an upper bound on the absolute accuracy gap. Derive a bound on conflict accuracy given the overall mean and flip rate. What evidence would force a nonzero accuracy gap?

For item 6 compare the residual probe (`ridge`) with `raw-number` on the same conflicts. The second probe fits ridge to the difference of the numerals' one-hot identity vectors (A minus B) on the same 320 unordered training pairs. It learns one score per numeral from the larger-side labels. It sees neither the badge nor any model state. Predict which probe wins. What claim would that comparison support?

<details>
<summary>Check the bound and compare the two probes</summary>

Let $A$ and $C$ be agreement and conflict accuracy. Let $u$ and $v$ be the fractions of all ordered pairs that flip with and against the badge. The true answer stays fixed. A flip makes exactly one of the two choices correct, so $A-C=u-v$ and the flip rate is $F=u+v$. Thus $|A-C|\le F$. With $m=(A+C)/2$, conflict accuracy lies between $m-F/2$ and $m+F/2$. Unequal directional counts force a nonzero gap.

Run this command from the repository root and read the `conflict` column under `stage=badge split=validation`.

```bash
OPENBLAS_NUM_THREADS=1 uv run --offline --no-sync python -m research_track.labs.mid_lens --seed 47
```

The residual probe gets 117/128 (.9141) and the identity probe gets 118/128 (.9219). A fitted reader can learn an ordering of numerals from pair labels alone. High residual accuracy leaves open whether the model performed that comparison. The one-choice difference on these 64 validation pairs gives little reason to expect either probe to win consistently.

</details>
