# Do more activation sites make a better verbalizer?

A natural-language autoencoder pairs a **verbalizer** that turns an activation into a description with a **reconstructor** that maps the description back to an activation. The single-site verbalizer in this release reads Qwen3-8B's residual stream after block 24 at one token. The multilayer recipe reads 28 block outputs at the same token.
Attention pooling adds a learned summary of earlier positions as a 29th input. Each recipe was trained separately. At the same iteration, the scores compare whole recipes. To isolate the effect of changing one input, you'd need to hold the trained reader fixed. [Paper](https://arxiv.org/abs/2611.19507v2) ·
[Pinned release](https://github.com/safety-research/nla-release/tree/48a597e4ca82092d8623e0b2718f39ab21e5c97f)

**Make a prediction first.** At RL step 500, will reading 28 layers give better hint detection than reading one? If attention pooling wins on average, will it beat the single-site reader in all three runs?

## Replot the paper and check the numbers

Download the [pinned source archive](https://api.github.com/repos/safety-research/nla-release/tarball/48a597e4ca82092d8623e0b2718f39ab21e5c97f) and extract it to a scratch directory. From the ARENA root, substitute the extracted directory for `release` below. The paper's
[figure script](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/figures/make_figures.sh) reads derived files locally. We reproduced the figures and verified all ten numerical receipts twice, first with Python 3.14.11, NumPy 2.5.5 and Matplotlib 3.11.2, then with Python 3.12.16 and the authors’
pins of NumPy 1.26.4 and Matplotlib 3.10.7. The newer Matplotlib substituted a font weight. No model weights or judge credentials are needed.

```bash
release=/path/to/extracted/nla-release
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTHON="$PWD/.venv/bin/python" bash "$release/figures/make_figures.sh"
.venv/bin/python -m research_track.checkpoints.multisite "$release" --verify-build
```

Expect 16 PDF/PNG figure pairs and 10 byte-identical JSON receipts, the numeric references for plots. The official script can exit successfully despite receipt drift. The second command checks the files and independently recomputes hint AUROC from the per-item scores and claim accuracy from the released verdict labels. This checks
plotting inputs and aggregation using existing judgments and model outputs.

<details>
<summary>Reveal the matched-step hint comparison</summary>

The hint task asks whether a misleading hint changed the model's answer. The judge scores a verbalization from the final hint marker. AUROC counts the fraction of influenced/uninfluenced item pairs that the judge ranks in the right order, with half credit for a tie. A random ordering has expected AUROC 0.5. The comparison keeps 876 items
(438 positives) fixed across all nine runs. The released text-only reader scored 0.4913 on this panel. [Hint scores](https://github.com/safety-research/nla-release/tree/48a597e4ca82092d8623e0b2718f39ab21e5c97f/figures/work/evals/hint)

| Recipe at RL iteration 500 | Run s1 | Run s2 | Run s3 | Mean AUROC |
|---|---:|---:|---:|---:|
| Single-site baseline | 0.6062 | 0.5669 | 0.5245 | 0.5659 |
| Multilayer | 0.5508 | 0.5544 | 0.5912 | 0.5655 |
| Attention pooling | 0.5805 | 0.5921 | 0.5841 | 0.5856 |

Pooling has the highest mean and loses to the baseline on s1. Multilayer matches the baseline mean to within 0.0004 AUROC. These three runs per recipe give little basis for a universal ordering. The text-only comparison measures one published reader on this panel. A stronger text reader might score higher.

**Why use run labels?** The [release README](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/README.md#L71-L75) maps s1, s2 and s3 to seeds 1234, 2024 and 42. The
[baseline s3 entry](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/eval/checkpoints.json#L240-L249) lists 1234 again. Keep all three scores in the mean. The actual third baseline seed remains uncertain. The common-item comparison still holds.

</details>

## Can the reader make fewer false claims?

For each document, divide correct text claims by all text claims marked correct or incorrect. Keep documents scored by every selected checkpoint. Give each document equal weight within a run, then average the three runs. The fraction correct can rise even as the reader makes more false claims per document.

The [paper (Appendix C.6)](https://arxiv.org/html/2611.19507v2) starts with 668 FineWeb and 332 WildChat documents. The [claim builder](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/eval/claims/build_claim_items.py#L11-L31) draws the FineWeb prefixes from the
[same pool used for warm-start training](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/recipes/data/qwen3_8b_fineweb_100k.yaml#L7-L27). Exact overlap after training filters is unknown. Treat this as accuracy on the covered documents.

| Recipe | Checkpoint | Accuracy across 984 common documents |
|---|---|---:|
| Single-site baseline | RL 500 | 29.17% |
| Attention pooling | RL 500 | 32.63% |
| Attention pooling with supervised continuation | Supervised 50 after RL 500 | 48.08% |

The released claim table has no multilayer run at step 500. The published comparisons give the supervised continuation a gain of 18.96 percentage points over the baseline on 993 documents and 15.45 points over the parent pooling model on 991 documents. Each comparison requires scores from six runs. The table above requires all nine. The
parent comparison includes 50 extra updates, so it leaves open what 50 more steps without supervision would have done. [Claim labels](https://github.com/safety-research/nla-release/tree/48a597e4ca82092d8623e0b2718f39ab21e5c97f/figures/work/evals/claims) ·
[Reference numbers](https://github.com/safety-research/nla-release/tree/48a597e4ca82092d8623e0b2718f39ab21e5c97f/figures/receipts)

**Try it yourself (2 minutes).** Subtract each RL 500 percentage from 48.08%. Which gap agrees with the published comparison to two decimal places? Check the document counts in the command's output before deciding whether you've reproduced that comparison.

<details>
<summary>Check the two gaps</summary>

Against the baseline, 48.08 − 29.17 gives 18.91 percentage points. The [published 18.96](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/figures/receipts/fig_forest_supervised_vs_baseline.json#L139-L155) uses 993 documents. Against the parent, 48.08 − 32.63 gives 15.45 points, exactly the
displayed gap. The [parent comparison](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/figures/receipts/fig_forest_supervised_vs_parent.json#L139-L155) uses 991 documents. Both subtractions used 984. Matching rounded values can hide a change in which documents count.

</details>

## Optional controlled inference with a public multilayer actor

The public [multilayer actor snapshot](https://huggingface.co/marco-bazzani/nla-qwen3-8b-multilayer/tree/d8978a760da846f3dd6ff9cc9bce20e006e4115f) provides four safetensor shards for the multilayer s3 checkpoint at RL iteration 500, and
[`nla_meta.yaml`](https://huggingface.co/marco-bazzani/nla-qwen3-8b-multilayer/blob/d8978a760da846f3dd6ff9cc9bce20e006e4115f/nla_meta.yaml) specifies injection. The [checkpoint manifest](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/eval/checkpoints.json) lists paths on the authors' training
filesystem and gives seed 42 for [multilayer s3](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/eval/checkpoints.json#L540-L549). We found no matching reconstructor or corresponding pooling and supervised weights in the release or the author's public model inventory. The author's
[earlier single-site Qwen3-8B actor/reconstructor](https://huggingface.co/marco-bazzani/Qwen3-8B-nla/tree/12c6ed1b1e684bdb8a788c989e2f3d15f9790db3) is a different trained pair.

If you have the actor and [pinned Qwen3-8B donor](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) staged locally, the command below compares blue and red donor sentences that differ by one token. The donor provides the 28 final-token residual vectors after blocks 8 through 35. The actor prompt stays fixed.
The code rescales each donor vector to length 150 and replaces the 28 marker embeddings. For each of four sampling seeds, the same trained actor receives the blue stack, the red stack and a stack of zeros in separate calls. Zeroing removes both direction and scale.
This probe samples at temperature 1 with no top-k filter and a limit of 192 new tokens.

The scorer reads all complete explanations after any thinking block. Count a vote on the eight donor rows only if exactly one of the words *blue* and *red* appears. Both colors, neither color and unparsed samples count as abstentions. Check color mentions and unparsed samples separately on the four zero controls. Reassignment scores the same
descriptions against the other donor's color. Read the actual strings for negations, irrelevant mentions or unsupported details that simple word counts cannot catch. This two-prompt probe checks whether verbalizations follow a matched donor change. The color words already occur in the donor text. A match can reflect repetition. This probe
cannot establish how the donor uses color, how pooling performs or how the reader scores on the published judge tasks.

**Capture convention.** Slot `j` takes the raw output of zero-indexed decoder block `8 + j`, in ascending order. The last slot is the output of block 35 before the model-level final RMSNorm. Use a block hook for this slot. Qwen3's `last_hidden_state` already includes the final RMSNorm, whose learned per-channel gains can change the
vector's direction even after rescaling it to norm 150. [Training capture](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/data_builders/multilayer/capture_block_stack.py#L65-L89) ·
[Evaluation capture](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/eval/common/capture_multilayer.py#L8-L10)

```bash
.venv/bin/python -m research_track.checkpoints.multilayer \
  /path/to/qwen3-8b/snapshot /path/to/multilayer-actor/snapshot \
  --device cuda:0 --samples 4
```

Each snapshot needs its safetensor shards and index, config, generation config and tokenizer files. The actor also needs `nla_meta.yaml`. Exact Hub snapshot revisions are checked when the paths are Hub snapshot directories. Each BF16 model has roughly 16.4 GB of weights, plus runtime memory. The command loads them in succession. The CPU
fixture tests check the capture sites, injection and scoring with tiny tensors. Full-weight generation is a separate run and is not required for the figure comparison.
