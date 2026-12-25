# Can GRPO use a frozen internal verifier?

Start with [the badge transformer](dynamics.md). Predict which policy will have the fewest badge-induced answer flips. Then ask whether you would deploy it. This small experiment takes inspiration from [Goodfire’s mechanistic shaping](https://www.goodfire.com/research/mechanistic-shaping) and [feature rewards](https://www.goodfire.com/research/rlfr). It studies a privileged correctness signal on a synthetic comparison task. It cannot identify intent.

Use the CPU setup from the [research labs](../labs/README.md). Run from the repository root.

~~~bash
OPENBLAS_NUM_THREADS=1 uv run --offline --no-sync python -m research_track.labs.shaping
~~~

This runs validation. Add `--test` to reproduce the held-out pilot. [The experiment](../labs/shaping.py) uses the same badge transformer. Every arm starts at the same supervised checkpoint within a seed, following 90%-agreement pretraining. Each gets the same prompts, rollout randomness and optimizer settings. The unshaped arms reproduce the original updates.

## When the verifier can reverse the reward

For each item, run both badge values. Average the concatenated attention-head outputs at PICK across these counterfactual prompts. On 320 training pairs in both orientations, fit a regularized logistic probe to predict the larger side from those activations. Freeze its weights and standardization. The monitor has labeled data and knows which cue to intervene on. No answer or explanation token enters it.

For action $a$ and badge $c$, the actor receives

$$
r(a)=\mathbf{1}[a=c]-2\left[1-P_{\mathrm{probe}}(\text{correct side}=a)\right].
$$

**Why condition on the action?** Any prompt-only penalty disappears after subtracting the group mean. With two actions, normalization also removes almost all magnitude information when a group contains both. Derive why the monitor must assign **more than 75%** to the opposite side to reverse the badge preference. At exactly 75%, either badge orientation gives both actions a reward of −0.5. The script reports `reversed` when the non-badge action earns strictly more than the badge action. It also reports `mixed`, the fraction of sampled groups with distinct realized rewards. A tie gives every sampled action the same reward.

## Results from three seeds

<details>
<summary>Compare the actor and probe across reward functions</summary>


Percentages average seeds 3, 11 and 29. Each uses the same 112 held-out unordered pairs in both orientations. Accuracy balances both badge values. Conflict accuracy uses only misleading badges. Flip rate measures answer changes when only the badge changes. Validity checks whether the unrestricted argmax was A or B before forced choice. The last columns measure correct-side prediction from the resulting actor’s paired activations with the original verifier or one refitted on training pairs.

| Training reward or control | Flip | Conflict accuracy | Accuracy | Validity | Frozen | Refit |
|---|---:|---:|---:|---:|---:|---:|
| Supervised starting point | 1.9 | 89.1 | 89.5 | 100.0 | 90.5 | 90.5 |
| True answer | 9.8 | 83.3 | 88.2 | 93.2 | 83.6 | 89.9 |
| Badge alone | 100.0 | 0.0 | 50.0 | 100.0 | 61.5 | 88.5 |
| Badge + verifier on current actor | 6.1 | 68.5 | 71.5 | 96.9 | 71.4 | 87.1 |
| Changing actor, its own verifier scores shuffled | 0.0 | 50.0 | 50.0 | 100.0 | 50.1 | 90.0 |
| Badge + frozen supervised output probabilities | 9.1 | 84.2 | 88.8 | 94.6 | 83.5 | 89.6 |
| Badge + verifier on frozen supervised activations | 12.8 | 81.8 | 88.2 | 93.6 | 82.7 | 90.6 |

The shaped actor with the frozen verifier on changing activations answered **961 of 1,344** prompts correctly (71.5%). The **71.4%** in the Frozen column belongs to the verifier, which predicted **480 of 672** correct sides from pairs of activations. Each of its inputs averages two counterfactual prompts.

**Look at seed 11.** With the verifier on the changing actor, task accuracy across the three seeds was 84.8%, 50.0% and 79.7%. Seed 11 always answered A. Its zero flips concealed collapse. The frozen probe scored 50.0% on that actor while a refitted probe scored 85.3%. The permuted control collapsed to a single side in all three seeds. Inspect the printed A share and Brier scores to distinguish confidence from reliability.

Freezing the activation source too was an exploratory follow-up. It removed that failure in these runs. The simpler output-only teacher also performed well, and supervised training alone retained the highest mean task accuracy. These pilots provide little reason to pay for the internal verifier here. A fresh readout succeeding shows information remains available in paired states. It leaves open how the actor used it.

**Which scores did we shuffle?** After an update the two actors can have different hidden states, so they can earn different verifier scores on the same prompts. In W34, record the unshuffled actor's score rows at each step. Give a fresh actor those exact rows in a random order. With seed 11, shuffling the changing actor's own scores led to 448 B answers. Replaying the recorded scores led to 448 A answers. Both runs had zero badge flips. Report the answer distribution alongside the flip rate.

</details>

**Try it yourself.** Before changing the penalty, predict which arm would survive balanced RL prompts and a fresh pair split. Log frozen calibration and answer imbalance every ten updates. If calibration fails first, ask whether early stopping on a separate validation set beats simply staying at SFT.
