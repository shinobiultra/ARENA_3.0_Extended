# Adversarial robustness • Which visual evidence survives?

A three-lab investigation of a tiny visual question-answering system. Train a reader, attack it, inspect its computation, then change its training objective. Every answer is checkable. Each notebook works independently from this directory. The only required local module is [signs.py](signs.py). Install NumPy, SciPy, Matplotlib and Jupyter. Choose a Python kernel, run from the top and fill in each function before running the next tests. No network, external weights, images or GPU are needed.

## Choose a route

| Session | Exercise | What to bring to a research meeting | Key |
|---|---|---|---|
| 70–90 min | [01 · Geometry](01-Geometry.ipynb) | An exact adversarial example, a certificate and a norm-matched control | [Solution](01-Geometry-solutions.ipynb) |
| 80–100 min | [02 · Saturation](02-Saturation.ipynb) | A counterexample to a local explanation and four interventions replayed from raw inputs | [Solution](02-Saturation-solutions.ipynb) |
| 90–120 min | [03 · Retraining](03-Retraining.ipynb) | A training comparison with a decision threshold, simultaneous intervals and replication on fresh worlds | [Solution](03-Retraining-solutions.ipynb) |

Start with chain rule, dot products and binary logistic loss. For a 25-minute diagnostic read the setup of 02, derive both partial derivatives, then draw the path of a saturated input under descent. The times are planning estimates. A complete answer includes the *domain* of each proof, a failed alternative and the unit of inference. Leave space in your notebook for at least one prediction you would now change.

## Research lineage and returns

These are selective reading prompts. The numbers in this module come from its own simulations. The papers motivate the questions.

| Return | Source | Closed-book test |
|---|---|---|
| Day 2 | [Goodfellow et al., Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572) and [Madry et al., Towards Deep Learning Models Resistant to Adversarial Attacks](https://arxiv.org/abs/1706.06083) | Derive the linear optimum, then give one case where a first-order inner solver misses the minimum margin. |
| Day 7 | [Athalye et al., Obfuscated Gradients Give a False Sense of Security](https://arxiv.org/abs/1802.00420) and [Croce & Hein, Reliable Evaluation of Adversarial Robustness](https://arxiv.org/abs/2003.01690) | Diagnose the 02 plateau. Explain why the number of examples surviving a union of attacks cannot exceed the number surviving any one. What additional ingredient turns that result into an exact count here? |
| Day 14 | [Ilyas et al., Adversarial Examples Are Not Bugs, They Are Features](https://arxiv.org/abs/1905.02175) and [Zhang & Nanda, Towards Best Practices of Activation Patching](https://arxiv.org/abs/2309.16042) | Build two detectors with identical behavior and different internal coordinates. State which corruption and which margin could distinguish their internal effects. Compare [Delta’s visual donor case](../../Notes/10-Vision.md). |
| Day 21 | [Tsipras et al., Robustness May Be at Odds with Accuracy](https://arxiv.org/abs/1805.12152) and [Xu et al., To Be Robust or to Be Fair](https://arxiv.org/abs/2010.06121) | Reconstruct the faint-print trade-off. Under what correlation shift would the clean harm disappear? Explain why comparing a single fitted pair cannot establish a learning effect. |
| Day 42 | [Delta · Which cue gets dropped?](../../Notes/12-Cues.md) and [Delta · Support](../../Frontier/Support.md) | Draw the smallest network in which corrupting one cue makes the other disappear after training. Specify conditions under which an activation swap leaves the threat set. |

<details><summary>Instructor checkpoints and limits</summary>

On the 800-print discovery bank, the baseline gets 791 correct. At a raw pixel radius of .06 the exact survivor count is 595. The hand-built saturated reader scores 794 clean. Its 12-step clean-start search leaves 760, eight extra random starts pooled with that search leave 759, and the certified transfer attack leaves 591. Thus the supposed defense trails the linear reader by four examples in this bank. The count alone has no uncertainty guarantee.

Retraining the linear model increases the exact count to 702. Clean performance falls from 791 to 783. On the separate 4,000-print bank, among 1,020 faint prints, the change in clean accuracy is −6.47 points with conservative simultaneous limits [−9.47, −3.40]. The robust change is +29.31 points [25.31, 33.01]. Across 24 independently drawn training and test worlds the average faint clean effect reverses from −4.21 points to +17.60 when texture alignment falls to chance.

The rendering regimes are artificial and the question is a single binary token. Clean and adversarial accuracy concern recovery of a fixed latent source. Some corrupted prints can be perceptually ambiguous. No result here estimates social harm, a real model's robustness or a universal clean–robust trade-off. Reuse the falsification methods in a new setting only after specifying its own threat model and population.

</details>

## Research practicum • two half-days

Fit a two-layer image encoder with an explicit question gate on the synthetic task. Keep the 12×12 input and hold evaluation radius fixed. First use the linear case to prove your attack, replay and pairing code. Split by source print before generating question variants. Compare a clean fit with a matched robust fit, a frozen-encoder head refit and texture-balanced training. Keep optimization steps and initialization paired. Save a per-print table with stimulus ID, rendering regime, question, true sign, clean margin, worst *observed* margin, attack identity, manipulation checks and fit ID.

Use discovery draws to choose at most one candidate component and one matched control. On fresh draws, measure both orderings of the two-feature intervention alongside a pixel replay. A head refit that reproduces the accuracy pattern weakens a claim about feature loss. A feasible pixel intervention that fails to replay the patch weakens its interpretation as a physical corruption. Treat the nonlinear attack as a bound until you have a separate certificate. Predefine a decision threshold before seeing the new runs, retain ties and clean errors, and report a negative result if the controls fail.
