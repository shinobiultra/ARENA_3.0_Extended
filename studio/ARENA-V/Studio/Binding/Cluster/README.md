# Do color swatches protect unseen combinations?

A prospective scale-up of the [six-pair pilot](../replication.csv). The pilot found a failed fit for colored ink. It only held out red vertical bars. Does the renderer difference recur when **every** shape–color pairing takes a turn as the missing combination?

The design below was set in edition IV after a small pilot and software tests. Edition V completed the full panel sequentially on CPU. The [results and worksheet](../../Replication/README.md) preserve all 32 blocks. No cluster submission or external registration was involved.

## Commit predictions first

1. Predict how many of 32 training blocks will have at least one more failed fit for ink than for swatches.
2. On held-out targets, predict whether routing edits or value edits will move color evidence more when recoloring a single **other** object. Explain how a value-only effect could exceed the whole physical effect.
3. Give a rival explanation involving the image encoding. Choose a control you would run next even if the primary result passes.

## Study design

* **Unit.** A block is one new initialization and one new stream of training batches. Reuse both within block across 16 held conjunctions and two renderers. Cyclically relabel shape IDs, color IDs and question IDs to move the exclusion while preserving the joint sample plan. Across blocks, initializations and data streams both change. The full panel uses initialization seeds 75000–75031 and data streams starting at 800000 + 1000 × block. The smoke and pilot ranges are separate.
* **Training.** Run the tiny 12,292-parameter reader from [Binding](../glyphs.py). Hold the optimizer, steps, width, grammar and color palette fixed. Each fit gets 260 updates × 96 examples, with a training exclusion assertion before fitting. With 32 × 16 × 2 = 1,024 fits, this is 266,240 optimizer updates and 25,559,040 training presentations including repeats. Scale comes from independent fits across conditions. A single worker fits one model at a time.
* **Exam.** Enumerate all 256 scenes × four questions in canonical order, valid up to the permutation symmetry derived in lab 01. The held target has 64 questions. A fit fails if **any** of those 64 is wrong. Report ordinary average accuracy alongside this deliberately severe criterion. Two controls are the 768 familiar questions and the 192 with the held pair as a distractor. Do not select fits based on these controls.
* **Primary estimand.** Let $D_b$ equal the number of failed ink fits minus the number of failed swatch fits in block $b$, divided by 16. The target is $P(D_b \ge 1/16)$ for new initialization/stream blocks generated as specified. This counts a net excess of at least one failure across the 16 held pairs. Ties and negative differences count against the hypothesis. A positive mean and a majority of positive blocks answer different questions.
* **Decision.** Test $H_0:P(D_b\ge1/16)\le.5$ once, one-sided at .05, using the exact binomial tail on the 32 block indicators. It takes at least 22 qualifying blocks. Report the one-sided 95% Clopper–Pearson lower bound. Additionally require each renderer to reach pooled accuracy ≥99.5% in each control slice. A failed control prevents a specific compositionality claim. A nonsignificant test is inconclusive. Keep all 32 blocks, with no interim stopping. An incomplete panel has no primary verdict.
* **Limits.** The binomial model assumes independent exchangeable seed blocks, an approximation for pseudorandom seeds. The 16 pairs are the whole fixed vocabulary. The 64 scenes per target share a model. Neither group supplies independent training replications. A passing result concerns these two renderers and this learning procedure. Their pixel energy, position, color coverage and effective contrasts differ. Isolating factor separation would require an additional renderer with matched pixel statistics.

## Mechanistic audit

On each of the 64 held-target scenes, change exactly one distractor to each of its three other colors. That gives 576 directed background changes. Also recolor the target itself in 192 positive controls. The metric compares the held hue logit with the **mean** of the other logits. Keep that readout fixed after the recoloring. A target edit should usually reduce this margin. A background change should leave it stable if the model fully isolates the selected tile.

Let $F_{ij}$ be this margin with attention from scene $i$ and values from scene $j$, using the original question residual. Index 0 denotes the original, 1 the recolored donor. For every directed pair measure

$$R=F_{10}-F_{00},\quad V=F_{01}-F_{00},\quad I=F_{11}-F_{10}-F_{01}+F_{00}.$$

The script verifies unchanged tile values, residuals and both physical replay endpoints. It records the mean absolute background change in each component and the full change, the fraction of background edits changing the decision, and the mean signed loss of held-color evidence on target edits. Check the interaction before attributing a small total change to a weak value pathway. Absolute terms need not sum to the absolute total. The probe is descriptive. These hybrid states can be unnatural, and renderer comparisons of logit magnitudes are sensitive to scale. A useful extension rescales by a locked typical target response with a weak-signal rule.

## Local smoke test

From this directory use the same Python environment as Binding, including NumPy, SciPy, PyTorch and Matplotlib. The outputs directory must be new or empty.

```bash
python -m unittest -v test_study
python study.py smoke --out smoke-results
```

The smoke panel trains eight models at the full update budget, with two disjoint seeds and two held pairs. It exercises paired generation, training, exhaustive evaluation, patch replay and file checks. Its results cannot be used in the full analysis. The separate tests use fabricated arrays to check the 21/22 decision boundary, controls, missing arms, mixed revisions and plotting.

<details><summary>Local smoke observations · reveal after predicting</summary>

With PyTorch 2.16.0 on CPU, both block controls scored 100%. The first ink fit holding out the blue diamond reached only 6/64 on those targets. The other seven fits reached 64/64. This tiny convenience panel tests the pipeline and suggests a failure case to inspect. It supplies no evidence for the 32-block decision. All five software tests passed locally.

</details>

## Optional Slurm run

The supplied [array](array.slurm) defaults to CPU workers because these single-block models are small. Test scheduling and wall time on the local cluster before allocating the full workload. Supply any site-specific account and partition flags. Use one environment on a shared filesystem that supports hard links. Start from this directory. The job writes block JSON files and scheduler logs only. No checkpoints or external services are used.

```bash
export RESULTS="$PWD/full-panel"
sbatch --export=ALL array.slurm
```

For GPU workers, select a homogeneous allocation and export `DEVICE=cuda` before submission, adding the site's GPU request such as `--gpus=1`. The script requests deterministic PyTorch kernels. CUDA and scheduling are untested. If the run reports nondeterminism, diagnose it on a separate smoke panel before changing the full protocol.

After all workers complete, use the same source revision and results path.

```bash
python study.py analyze --out "$RESULTS" --plot binding-panel.png
```

For a local full run use `python study.py worker --block N --out "$RESULTS"` for each integer 0 through 31. A completed block cannot be overwritten. Rerun only missing blocks with the same configuration. If the implementation changes, keep the old directory and begin a separate panel. Analysis rejects missing or duplicated arms, mixed code hashes, mixed recorded device/software metadata and nonfinite effects. Retain the block files, effect table, control failures and the plot even if the primary criterion fails.
