# Repeating a cue in Pythia-14M

Does the preference for the word after a repeated cue strengthen, weaken or stay about the same?
This exploratory W02 comparison follows one training trajectory.

## Start with one quartet

The second and fourth lines exchange room and boat. The last two lines ask about song.
The word after the earlier song stays bell.

```text
 flower sky room cake city cup song bell stone bread boat chair window park snow hand room
 flower sky boat cake city cup song bell stone bread room chair window park snow hand room
 flower sky room cake city cup song bell stone bread boat chair window park snow hand song
 flower sky boat cake city cup song bell stone bread room chair window park snow hand song
```

At step 1,000, read the last position in each prompt. The cake logit minus the chair logit
equals the log of the ratio of their next-token probabilities.

| Query and order | cake logit | chair logit | Difference |
|---|---:|---:|---:|
| room 0 | 2.86244 | 1.19711 | 1.66533 |
| room 1 | 2.89891 | 1.33942 | 1.55948 |
| song 0 | 1.62420 | 1.08887 | 0.53533 |
| song 1 | 1.55003 | 1.19306 | 0.35697 |

Half the first two margins' difference gives S(A) = 0.05293.
The same calculation for song gives S(E) = 0.08918.
Using unrounded margins, the adjusted score is approximately -0.03626 nats.

## Compare all 128 quartets

Subtract the unrelated cue's score within each quartet, then average the 128 results.
Pair corresponding quartets again for the change between endpoints.
Each cell gives a mean in nats and a marginal 95% percentile interval.

| Training step | Matching cue S(A) | Unrelated cue S(E) | Adjusted I |
|---|---:|---:|---:|
| 1,000 | 0.0008 [-0.0084, 0.0099] | 0.0003 [-0.0092, 0.0098] | 0.0005 [-0.0031, 0.0041] |
| 72,000 | 1.9278 [1.6347, 2.2364] | 0.0029 [-0.0544, 0.0627] | 1.9249 [1.6352, 2.2321] |
| 143,000 | 2.3627 [2.0386, 2.6936] | -0.0117 [-0.0769, 0.0517] | 2.3744 [2.0524, 2.7115] |
| Late − early | 2.3619 [2.0383, 2.6937] | -0.0120 [-0.0781, 0.0518] | 2.3738 [2.0512, 2.7116] |

The late adjusted mean minus the early one was **2.3738 nats**.
The interval excludes zero for this prompt generator. Compare both components before attributing the adjusted change to the matching cue.

A model with the same fixed margin in both orders would score zero. Logit scale and
contextual associations can still change. Three snapshots cannot locate the onset of a
behavior, identify an attention head or establish a scaling law.

## What varied?

NumPy PCG64 seed 32002 samples 16 distinct words from 83 per quartet.
Seed 32003 supplies 10,000 bootstrap samples of the 128 whole quartets, paired across all
rows and steps. The intervals condition on this lexicon, layout and training run.
They omit initialization and training variation.

The [Pythia project](https://github.com/EleutherAI/pythia#models) added
[14M](https://huggingface.co/EleutherAI/pythia-14m) after the [original paper](https://proceedings.mlr.press/v202/biderman23a.html).
The [induction pattern](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
motivates this behavioral test. The control and score are specific to this exercise.

`x3.py` implements panel, predict, score_quartets and paired_summary.
`observations.json` contains all prompt IDs, logits, versions, file hashes and timings.
All checkpoints use the final tokenizer and shared configuration.
The first load time includes importing the model library.

- Step 1,000 at `5b020995bfc7aee2931b0f35bd70cf7ee8b1db62`, 16 calls, 1.075 s loading and 0.424 s scoring
- Step 72,000 at `a4bf1f4c48f4c48d384177116082d2ec87ac920e`, 16 calls, 0.073 s loading and 0.403 s scoring
- Step 143,000 at `f1545025bb394553a7f4e547db0874886f05ef9c`, 16 calls, 0.071 s loading and 0.391 s scoring
