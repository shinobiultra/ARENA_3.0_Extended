# Features · From a code to a causal claim

An optional 4½–6 hour laboratory sequence, plus research challenges. The budgets are estimates. These three labs run offline on CPU with NumPy, SciPy, Matplotlib and PyTorch. Start with matrix calculus, basic probability, Python indexing and a working knowledge of gradient descent. Run cells from the top in a fresh kernel. Replace each `raise NotImplementedError` with your own answer. The next cells are public tests. A passing test is the start of the explanation.

| When | Experiment | What to bring to a meeting |
|---|---|---|
| Before W17 | [01 · Superposition](01-Superposition.ipynb) · [solution](01-Superposition-solutions.ipynb) | An exact two-feature crossover and the limits of extrapolating it to five features |
| Around W18b | [02 · Dictionary learning](02-Dictionary.ipynb) · [solution](02-Dictionary-solutions.ipynb) | A reconstruction–sparsity table and a signed residual-error decomposition by prevalence stratum |
| Before the visual-transfer work | [03 · Bridges](03-Bridges.ipynb) · [solution](03-Bridges-solutions.ipynb) | A calibration test and a physical intervention audit |

## Paper club and spaced retrieval

<details><summary>Open the recall questions after making your predictions</summary>

Read the first link in each row. Consult the second when arguing the strongest rival. Day numbers count from each lab. Cover the last column during recall. Save a version of the argument that would change your proposed experiment.

| Readings | Day 2, from memory | Day 9, contrast | Day 30, transfer and minimum answer |
|---|---|---|---|
| [Elhage et al., Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) • [Privileged Bases in the Transformer Residual Stream](https://transformer-circuits.pub/2023/privileged-basis/index.html) | Why can antipodes share an axis? | Change coordinates without changing the model function. Which measurements move? | Translate to paired visual attributes with the same marginal frequency. Use joint mass to price collisions and show that a global orthogonal change leaves the Gram matrix fixed. |
| [Bricken et al., Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features/index.html) • [Gao et al., Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093) | Derive the rescaling loophole. | Compare a hard top-k budget with a penalty when object count varies. | Construct a frame with more objects than slots. Show why a hard cap can suppress rare causes even when reconstruction improves on average. |
| [Decomposing the Dark Matter of Sparse Autoencoders](https://arxiv.org/abs/2410.14670) • [Karvonen et al., SAEBench](https://arxiv.org/abs/2503.09532) | What does averaging opposite perpendicular errors remove? | Predict a case where a random direction improves readout. | Test a nonlinear downstream reader. Preserve the signed pre-threshold diagnostics, report threshold crossings separately and resample scene families. |
| [Radford et al., CLIP](https://proceedings.mlr.press/v139/radford21a.html) • [Huh et al., The Platonic Representation Hypothesis](https://proceedings.mlr.press/v235/huh24a.html) | Why can equal calibration performance conceal incompatible edits? | Compare matched neighborhoods, aligned vectors and equivalent interventions. | Remove an attribute combination from calibration. Exhibit a null direction, add a separating pair and test against actual rerenders. |
| [Geiger et al., Causal Abstractions of Neural Networks](https://arxiv.org/abs/2106.02997) • [Delta on coordinate systems](../../Frontier/Equivalence.md) | State the intervention including its complement. | Contrast matching the donor label with matching a counterfactual. | Design a test where an unrelated attribute reliably drives the answer. Preserve residuals, use a physical control and repeat on the decorrelated model. |

</details>

## Instructor notes

<details><summary>Reference runs and limits · open after prediction</summary>

Local CPU solution runs used PyTorch 2.16.0 and NumPy 2.3.5. These are synthetic experiments authored for this course. The papers motivate questions. Their reported model experiments are separate.

* In 01 all six sparse fits reached relative error about .0751 at p=.03. The best dense run at .8 reached .5974 against a .6 affine baseline. Inspecting the best seed alone conceals variation at the middle density.
* In 02 with penalty .08 and seed 3, mean decoder cosine was .931 and mean activation correlation .816, yet the matched rare cause correlated only .014. On the separate 12,000-row panel, intact minus expected isotropic squared readout error was +.000142 when absent and −.000730 when present. The latter uses 302 observations. These estimates condition on one fit.
* In 03 both bridges fit all anchors. For the coupled classifier the wrong bridge achieved 100% donor success against 49.9% from physically changing the shape. Of 2,400 scenes, 49.875% of its edits were impossible under the noiseless generator. The advantage persisted on the legal edits. The balanced classifier reversed the ranking. The glyphs are a designed counterexample, with fixed encoders and learned heads.

Different library versions can change optimized solutions. Judge the algebra, public tests and uncertainty accounting independently of these values.
</details>

## Research handoff

Connect to [Binding](../Binding/README.md) by learning an SAE on the trained model's per-tile writes. Split by scene, fit the dictionary on train, choose one feature and an energy-matched baseline on development scenes, then freeze the choice. Compare residual-preserving latent edits to a full value patch and a physical rerender on unseen scenes. If the selected latent matches the answer yet fails the physical comparison, retract the claim that it implements the same change. A successful intervention demonstrates a specific causal capability. Multiple alternative circuits may still pass.

**Oral rubric.** Award one point each for an exact counterexample, a derivation including dimensions, a matched control, a justified uncertainty unit, a concrete falsifier and a limited conclusion. Repeat at a week if below five or if either the control or the falsifier is missing.
