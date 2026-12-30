# Verbalizers · What did longer training improve?

**Blind read.** A student builds a model that describes hidden states. Another model reads the description to reconstruct the state. Reconstruction error goes down. Your grant depends on finding out why a model chose an answer. Are you buying the last checkpoint? Record what you expect to get better, under what definition, and the strongest reason it might get worse.

| Sitting | Task | Outcome |
|---|---|---|
| 15 min | [L23](../Reading/L.csv) then [L24 sections 2–3](https://arxiv.org/abs/2611.19507v2) | Draw the two learners. Separate the reconstruction target, a claim about the text and a counterfactual about behavior. |
| 60–85 min | [01 · Scores](01-Scores.ipynb) · [key](01-Scores-solutions.ipynb) | Solve a one-bit communication problem. Rebuild four very different metrics from real numerical observations. |
| 60–90 min | [02 · Resampling](02-Resampling.ipynb) · [key](02-Resampling-solutions.ipynb) | Reconstruct the paired uncertainty calculation. Show reversals by recipe and determine whether missing grades could explain a headline. |
| 25 min | [L25 · release](https://github.com/safety-research/nla-release/tree/48a597e4ca82092d8623e0b2718f39ab21e5c97f) · [results and critique](Results.md) | Verify all seven series. Distinguish figure replay, grade validity and independent replication. |

Read [Bazzani and Mossing, *Evaluating and Improving Natural Language Autoencoders*](https://arxiv.org/abs/2611.19507v2) (December 2026 preprint), Appendix C and §5, **before** defending what the measurements mean. In this part of the paper a Qwen3-8B checkpoint provides the activations. Four training recipes for the autoencoders have three seeds each. The verbalizer communicates through text. The decoder attempts to reconstruct the layer-24 activation. The judge used for an evaluation is a further component. When arguing from a good score, name which of these was trained and what the judge got to see.

### What did the judge get to see?

Check [Appendix C of the paper](https://arxiv.org/abs/2611.19507v2) before interpreting a change. The twelve runs vary autoencoder training. MATH holds the audited Qwen3-8B checkpoint fixed. Taboo varies the adapter with the secret word.

| Evaluation | Information or procedure | What to ask |
|---|---|---|
| Hint · C.2 | Opus sees the focal verbalization and 48 other verbalizations with labels. | Would a different set of examples change the ranking? |
| Taboo · C.4 | Twenty secret-word LoRA models each answer 100 prompts. Opus guesses three words from a verbalization. | How many distinct models supplied the 2,000 trials, and what do those models share? |
| MATH · C.5 | Opus receives a problem, one verbalization, the model’s answer **and the correct answer**. | Could the judge recognize a plausible technique without establishing that the model used it? |
| Steering · C.7 | Sonnet 5.5 judges the roughly 4% of verbalizations that Sonnet 4.6 refused. | Which messages were rejudged? The 49 checkpoint-item cells with fewer than three usable reads measure a separate issue. |

### Offline start

Use the [Studio environment](../requirements.txt). Open either worksheet in its own kernel from this directory.

**15-minute entry route.** Predict whether MATH improves from step 100 to 500. Name the denominator. Run the first code cell of 01 and then §4. In a fresh kernel run 02 through §2. Decide whether missing grades could explain the sign. Return to AUROC and paired resampling on your second pass.

**Full replay.** Run `python replay.py` for every series or `python replay.py --lane math` for one. It verifies the checkpoint labels, time grid and run map, checks per-checkpoint line scores against the released summaries, then compares all reference coordinates including bootstrap endpoints. A swap of two column labels can preserve a pooled result while changing which recipe looks best. `python test_replay.py` checks the implementation against direct resampling and planted errors. `python figures.py` rebuilds the course comparison figure. These checks use the compact data below. The paper and external code are optional reading.

### Evidence and adaptation

The numerical inputs in [data](data/) are **modified extracts** of [the authors' public release](https://github.com/safety-research/nla-release/tree/48a597e4ca82092d8623e0b2718f39ab21e5c97f/figures), © 2026 Anthropic PBC, Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). These seven evaluations do not use the third-party claim-label directory mentioned in the notice. The new implementation follows the published metric conventions, including their run and warm-start mapping. The notebooks, tests, comparison visualization and analytical discussion are course additions. No prompts, examples of verbalizations, document text or model weights are bundled.

On 29 December 2026 UTC, [prepare.py](prepare.py) was used on JSON from the pinned revision `48a597e4ca82092d8623e0b2718f39ab21e5c97f`. [inputs.json](inputs.json) identifies the 16 inputs by SHA-256 relative to the upstream `figures` directory. For a fresh copy run the following from here, using empty output directories.

```bash
python prepare.py --root cache --dest rebuilt --download
python replay.py --folder rebuilt
```

If the pinned release is already on disk, omit `--download` and give `--root` the path to its `figures` folder. The downloader only fetches pinned JSON. To audit the conversion, follow §3 and Appendix C into `figures/scripts/scores.py` and `figures/scripts/item_bootstrap.py`. In this course, matrices of counts reconstruct each bootstrap draw by weighted sums, using grouped score ties for AUROC. Each curve has a separate data file.

* `X` contains scalar document, trial or concept-carrier outcomes for distinct checkpoint rows, preserving source ordering with no personal identifiers. `labels` are numerical class indices. `names` identify the checkpoint rows. The [time, run] matrix `indices` gathers these into four groups of three runs. Three distinct warm starts supply 3, 6 and 3 trajectories. We use the training steps available for every run. The shared grids contain six post-start iterations, five for steering.
* MATH stores `hits` from five grades, with −1 for incomplete records. Hit categories are `mechanism` and `worked`. Its `delta_order` maps stored lexicographic document order to numeric order for the change calculation. Steering stores `reads` for α = 1. Its `X` is the corresponding on-topic fraction. The lower-dose comparison does not enter these two figures.
* `published` comes from the authors’ summary series, except for MATH which is computed from grades as in the release. The suffixes `_point` and `_interval` refer to the unrounded item-bootstrap calculation. `_line` and `_ci` are the five-decimal coordinates in the two published plotting receipts. The latter are targets for tests. Do your reconstruction from `X`, the class labels and the index map first.

### A harder uncertainty question

[Whose uncertainty is missing?](Crossed.md) restores two crossed sampling axes from the original item IDs. Compare two training changes under independent-item, group, carrier and product resampling.

### Return from memory

**Day 2.** Derive a four-state example where the reconstructor and a scientist prefer different one-bit messages. **Day 9.** Show why equal weights on the twelve runs and equal weights on the four recipe means agree here. Why might equal weights on the three distinct warm starts give a different answer? Design a falsification test with one duplicated evaluation subject. **Day 30.** Choose a [multimodal paper pair](../Reading/Multimodal/README.md). Explain how you would know that a verbalizer identified a picture's actual influence, as opposed to a visually plausible description.
