# When does a head start copying?

[Exercise](01-Exchange.ipynb) · [Worked notebook](01-Exchange-solutions.ipynb) · [Measurement plan](Design.md) · [Evidence and limitations](Evidence.md)

Two earlier pairs read **A X** and **B Y**. A final A arrives. The model looks at X. If you reroute that attention to Y, will the answer change? Try it on **20 training snapshots of one public language model**. Then follow another head at exactly the same depth. A change in the ranking of their effects is easy to miss if you track only the strongest attention pattern.

This lab uses EleutherAI’s Pythia-14M, a six-layer causal transformer with MLPs. You work on 13-token, capital-letter prompts and two next-token logits. The original measurements include 12,800 prompt evaluations and 307,200 single-head interventions. An exploratory follow-up matches the perturbation size across two heads and fourteen checkpoints. No free generation or human content appears in the exercise.

**110–145 minutes on one CPU thread.** Open a fresh [Studio](../requirements.txt) kernel from this directory. The standard path needs NumPy, SciPy, Matplotlib, the supplied Python helpers and two numeric archives. It works offline. You only need the model files to repeat inference. [Zero 05](../Zero/05-Attention.ipynb) and [Zero 06](../Zero/06-Rotary.ipynb) are short refreshers.

| Time | Route | Demonstrate before moving on |
|---|---|---|
| 35–45 min | §§1–3 | Derive the sign of a continuation from three bits. Construct an apparent attention effect with unchanged relative scores. Lock an address using a separate alphabet. |
| 35–45 min | §§4–5 | Exchange one pair of probabilities, recover the change to a head’s write, then account for the final normalization. |
| 40–55 min | §§6–8 | Test the timing forecast on held-out letters, compare margin loss with actual decision changes and design a fairer perturbation. |

## Three questions for your lab book

**Can the model do it?** Read one synthetic roster aloud. Flip the key order, label order and final query independently. Predict which preferences will cancel. Check all eight decisions as well as the average signed margin.

**Can this head transmit the answer?** At the last query only, exchange the probabilities on the two label locations. Write down which quantities this preserves. Predict the immediate effect of the exchange with the unembedding and normalization scale held fixed.

**Does the network depend on that transmission?** Compare your prediction with a fresh calculation through every downstream block. Keep the two chosen addresses fixed across time. A large effect under one exchange describes sensitivity to that operation. Claims about necessity, redundancy or a transfer of function between heads need additional evidence.

## Read the papers in 20 minutes

1. **Minutes 0–4.** In [Biderman et al., Pythia, pp. 4–5](https://arxiv.org/pdf/2304.01373v2#page=4), locate the checkpoint schedule. Compare the sizes in the abstract with the [14M release notes](https://huggingface.co/EleutherAI/pythia-14m/blob/cf967c0a9a04383db6f7b1108d86b2962634b4ac/README.md). The authors added this small run later. Which question can be addressed with 20 snapshots of a single run? Which needs multiple runs?
2. **Minutes 4–9.** Read [Olsson et al., Definition of induction heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#definition-of-induction-heads) and [Argument 3](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#argument-ablations). Separate prefix matching, copying and the effect of removing a head. Explain why the authors qualify their claims in networks with MLPs. This lab changes two coefficients in one attention row, keeping the head active.
3. **Minutes 9–14.** In [Singh et al., §§4.1–4.2 and Figure 5, pp. 6–7](https://arxiv.org/pdf/2404.07129v1#page=6), draw the path from the previous token to the label. Mark the computations they clamp while learning. Our counterfactuals change frozen forward passes. They cannot establish what would have happened if a head had been constrained throughout training.
4. **Minutes 14–20.** In [Yin and Steinhardt, §§5.1–5.2 and Figures 5–6](https://arxiv.org/pdf/2502.14010v1#page=6), compare a top fraction at each checkpoint with trajectories of individual addresses. Cover the figure labels and predict which plot could hide a reversal between two heads. Their induction scores, function-vector scores and few-shot accuracy are distinct from this lab’s two-continuation margin. Use the [prior reading guide](../Reading/Walkthroughs/02-Induction.md) to compare the interventions fairly.

## Audit the result

Run the following checks offline from this directory. The first runs unit tests. The second reconstructs the numerical claims and redraws the figure from the stored arrays.

```bash
python -m unittest -v test_panel
python report.py --plot
```

<details><summary>Open after writing your forecast</summary>

![The two heads make similar choices among possible continuations while the effect of exchanging their attention weights reverses in rank. Equalizing the probability moved tests whether perturbation size alone explains the change.](timeline.png)

The planned comparison selected layer 3 head 3 on the final development data. Its matched neighbor was layer 3 head 1. At step 2,000, exchanging the selected head’s attention turned 96 of 128 correct Single choices into errors. The corresponding perturbation in the other head flipped 12. At the final step the counts were 7 and 106, respectively. All 16 held-out rosters agreed on which head had the larger adjusted exchange effect at each of these two checkpoints.

A wrong forecast is part of the exercise. The selected head’s route and its measured exchange effect both first reached and retained half their final values at sampled step 2,000. These snapshots cannot tell us their order of appearance inside the preceding gap. Read [Evidence.md](Evidence.md) for all forecast outcomes, the matched perturbation and a numerical discrepancy caught during review.

</details>

## Optional checkpoint replay

Keep the assets outside the course. Use a separate Studio environment with `safetensors==0.8.0`. The [collector](capture.py) reads only SHA-256-verified safetensors, implements the exact network architecture in PyTorch and uses no remote code. The optional [full-sequence reference](reference.py) and [matched follow-up](balanced.py) also need `transformers==4.57.3`. Install that package’s declared tokenizer dependencies. No training data or benchmark corpus is required.

```bash
python capture.py --assets /path/to/local/pythia14 --download
python reference.py --assets /path/to/local/pythia14
python balanced.py --assets /path/to/local/pythia14
```

The first command downloads missing pinned files and compares fresh measurements with the supplied panel. Omit `--download` for a verified local copy. Allow about 565 MB for the 20 checkpoint files, tokenizer and metadata. The other commands never request downloads. Both data collectors support `--write /new/path.npz` to record a separate archive. They refuse to overwrite existing files. The follow-up fixes perturbation sizes using the supplied primary archive. Hardware and library differences can change low-order values. See the [numeric audit](Evidence.md) before interpreting replay differences.

Credit EleutherAI for [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m/tree/cf967c0a9a04383db6f7b1108d86b2962634b4ac), released under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). [pins.json](pins.json) identifies the exact snapshots and asset digests. The checkpoint card notes a change to this repository in February 2026. This lab uses the standard Pile version throughout. No model weights, training text or downloaded software are distributed here.

## Return from memory

**Tomorrow.** If the two values coincide after projection, which effects vanish? Suppose only their projections on one readout axis agree. How does your answer change?

**Day 7.** Explain why changing all queries’ access to one value is a different experiment from changing its use at the last query. Give a counterexample to identifying induction from a normalized attention difference.

**Day 30.** Replace the cues with glyph images and keep the labels as single text tokens. Choose where to intervene if the vision encoder sees both glyphs jointly. Specify a disjoint test alphabet, an absent-query control, a matched perturbation and an outcome that would falsify your account.
