# Predict what changes after one edit

Try these six changes after the [five-experiment notebook](../labs/Five-Experiments_exercises.ipynb) and the [mid-MLP readout study](lenses.md#mid-mlp-readout). Allow 20–30 minutes. The transformer questions use validation pairs with seed 47. Other tables in the guides use seeds 3, 11 and 29. The [Deep Learning Alchemy quiz](https://deep-learning-alchemy.github.io/quiz-basics.html) illustrates the forecasting format.

Before opening the reveal, write your interval and one sentence linking the edit to an earlier measurement or derivation. All outputs are fractions in [0, 1].

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.

| A | B | C | D | E |
|---|---|---|---|---|
| 0 to below .20 | .20 to below .40 | .40 to below .60 | .60 to below .80 | .80 to 1 |

## 1 · Break a dictionary · Easy

In the CPU notebook's experiment 04, train the one-word verbalizer for eight epochs. With a matching decoder, mean probability on the externally correct word is .9362. Change only the mapping from words to reconstruction prototypes. Predict the same probability.

~~~diff
- verbalize(seed=47, offset=0, epochs=8)[1, 2]
+ verbalize(seed=47, offset=1, epochs=8)[1, 2]
~~~

## 2 · Give the image one more vote · Medium

In experiment 03 the answer is the largest coordinate of `strength * visual + caption`. The visual input has one unit coordinate plus Gaussian noise, the independent caption has one unit coordinate. With strength .75, changing the visual class to the next one flips .060 of answers. Predict the fraction when raising the weight.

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

On the same supervised checkpoint the mean-J readout gets .8516 on conflict questions. Predict conflict accuracy after replacing the mean Jacobian with the identity. Assume the answer head has only seen the post-MLP residual during training. Use the [lens results from other seeds](lenses.md#mid-mlp-readout) to judge your uncertainty.

~~~diff
- reader = "J"
+ reader = "raw"
~~~

## 5 · Change which comparison is scored · Hard

On the same validation pairs, after **truth-reward** GRPO the raw residual readout gets .8125 accuracy over a balanced mix of agreement and conflict. Changing only the badge flips .3594 of its choices. If nearly all these flips favor the suggested side, predict accuracy on conflicting badges.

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
| 2 | B | .3480 | More noisy visual values can now cross the unit caption score. Retrieval itself has not changed. |
| 3 | E | .9180 | A positive scale and a positive RMS denominator cannot reverse the A/B margin sign. This prediction is exact given the assumptions. |
| 4 | C | .5234 | A direction trained after the MLP can be badly aligned before it. This is an empirical answer. A generic theorem cannot set that interval. |
| 5 | D | .6328 | If every flip favors the badge, $a_{\mathrm{agree}}-a_{\mathrm{conflict}}=.3594$ and their mean is .8125. Hence $.8125-.3594/2=.6328$. Try a few reverse flips. |
| 6 | E | .9141 | Supervised labels let a reader recover a useful decision rule from the state. The probe might do the comparison itself. It gives no proof the original computation used that rule. |

Keep two scores, each out of six.

- **Interval.** Give yourself one point when your letter matches the key. A fixed letter earns at most 2/6.
- **Reason.** Give yourself one point when your original sentence identifies a relevant measurement or derivation and uses it to explain the expected effect of the edit or a specific limit on what you can infer. Use the Why column as feedback. For item 4, for example, explaining why a direction fitted after the MLP can be misaligned before it earns the point, even if you missed the interval. Naming a method or repeating a number without connecting it to the edit earns zero.

With the [CPU setup](../labs/README.md), regenerate all six measurements from the repository root.

```bash
OPENBLAS_NUM_THREADS=1 uv run --offline --no-sync python -m research_track.labs.quiz_runs
```

</details>

## Bonus

For item 5 show that the flip rate alone is an upper bound on the absolute accuracy gap. Derive a bound on conflict accuracy given the overall mean and flip rate. What evidence would force a nonzero accuracy gap? Then contrast the measured recovery in item 6 with a matched probe on raw input embeddings. Which comparison would change your claim?
