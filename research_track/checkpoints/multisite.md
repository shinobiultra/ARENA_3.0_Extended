# Do more activation sites make a better verbalizer?

A natural-language autoencoder pairs a **verbalizer** that turns an activation into a description with a **reconstructor** that maps the description back to an activation. The single-site verbalizer in this release reads one Qwen3-8B residual stream. The multilayer recipe reads 28 block outputs at the same token. Attention pooling adds a summary of earlier positions as a 29th input. Each recipe was trained separately, so a comparison at the same iteration measures differences between recipes. It does not isolate the effect of replacing one input in a fixed model. [Paper](https://arxiv.org/abs/2611.19507v2) · [Pinned release](https://github.com/safety-research/nla-release/tree/48a597e4ca82092d8623e0b2718f39ab21e5c97f)

**Make a prediction first.** At RL step 500, will reading 28 layers give better hint detection than reading one? If attention pooling wins on average, will it beat the single-site reader for every training seed?

## Replot the paper and check the numbers

Download the [pinned source archive](https://api.github.com/repos/safety-research/nla-release/tarball/48a597e4ca82092d8623e0b2718f39ab21e5c97f) and extract it to a scratch directory. From the ARENA root, substitute the extracted directory for `release` below. The paper's [figure script](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/figures/make_figures.sh) reads derived files locally. We reproduced the figures and verified all ten numerical receipts twice, first with Python 3.14.11, NumPy 2.5.5 and Matplotlib 3.11.2, then with Python 3.12.16 and the authors’ pins of NumPy 1.26.4 and Matplotlib 3.10.7. The newer Matplotlib substituted a font weight. No model weights or judge credentials are needed.

```bash
release=/path/to/extracted/nla-release
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTHON="$PWD/.venv/bin/python" bash "$release/figures/make_figures.sh"
.venv/bin/python -m research_track.checkpoints.multisite "$release" --verify-build
```

Expect 16 PDF/PNG figure pairs and 10 byte-identical JSON receipts, the numeric references for plots. The official script can exit successfully despite receipt drift. The second command checks the files and independently recomputes hint AUROC from the per-item scores and claim accuracy from the released verdict labels. The match checks plotting inputs and aggregation. It does not independently judge the verbalizations or rerun training or inference.

<details>
<summary>Reveal the matched-step hint comparison</summary>

The hint task scores whether the reader can tell that a hint changed the underlying model's answer. AUROC counts the fraction of influenced/uninfluenced item pairs that the reader ranks in the right order, with half credit for a tie. A random ordering has expected AUROC 0.5. The comparison below keeps 876 items (438 positives) fixed across all three seeds and recipes. The released text-only reader scored 0.4913 on this panel. [Hint scores](https://github.com/safety-research/nla-release/tree/48a597e4ca82092d8623e0b2718f39ab21e5c97f/figures/work/evals/hint)

| Recipe at RL iteration 500 | Seed 1234 | Seed 2024 | Seed 42 | Mean AUROC |
|---|---:|---:|---:|---:|
| Single-site baseline | 0.6062 | 0.5669 | 0.5245 | 0.5659 |
| Multilayer | 0.5508 | 0.5544 | 0.5912 | 0.5655 |
| Attention pooling | 0.5805 | 0.5921 | 0.5841 | 0.5856 |

Pooling has the highest mean and loses to the baseline on seed 1234. Multilayer reads far more activation vectors and matches the baseline mean to within 0.0004 AUROC. Reading more sites improves some comparisons here. These three fits give little basis for a universal ordering. The text-only comparison measures the published reader on this panel, rather than a bound on what text can reveal.

</details>

## Can the reader make fewer false claims?

The release labels individual text claims. For each document, divide correct text claims by all text claims marked correct or incorrect. Average the document fractions with equal weight. Compare only documents with a score at every selected checkpoint. This conditions the result on the verbalizer making an evaluable claim. A model could change its coverage or number of claims while improving this accuracy.

| Recipe | Checkpoint | Accuracy across 984 common documents |
|---|---|---:|
| Single-site baseline | RL 500 | 29.17% |
| Attention pooling | RL 500 | 32.63% |
| Attention pooling with supervised continuation | Supervised 50 after RL 500 | 48.08% |

The released claim table has no multilayer run at step 500. The separately matched published comparisons give a gain of 18.96 percentage points over the baseline on 993 documents and 15.45 points over the parent pooling model on 991 documents. Those paired comparisons have different support from the three-way table. [Claim labels](https://github.com/safety-research/nla-release/tree/48a597e4ca82092d8623e0b2718f39ab21e5c97f/figures/work/evals/claims) · [Reference numbers](https://github.com/safety-research/nla-release/tree/48a597e4ca82092d8623e0b2718f39ab21e5c97f/figures/receipts)

**Try it yourself.** Change which checkpoints go into the intersection for the claim table. Track the number of retained documents alongside the mean. Show how a token-level, claim-level and document-level mean can emphasize different errors even on the same set of verbalizations.

## Optional controlled inference with a public multilayer actor

The public [multilayer actor snapshot](https://huggingface.co/marco-bazzani/nla-qwen3-8b-multilayer/tree/d8978a760da846f3dd6ff9cc9bce20e006e4115f) provides four safetensor shards for the seed-42 checkpoint at RL iteration 500, and [`nla_meta.yaml`](https://huggingface.co/marco-bazzani/nla-qwen3-8b-multilayer/blob/d8978a760da846f3dd6ff9cc9bce20e006e4115f/nla_meta.yaml) specifies injection. The [checkpoint manifest](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/eval/checkpoints.json) lists paths on the authors' training filesystem. We located the public multilayer actor, but no matching reconstructor or corresponding public pooling and supervised weights in the release or author's public model inventory. The author's [earlier single-site Qwen3-8B actor/reconstructor](https://huggingface.co/marco-bazzani/Qwen3-8B-nla/tree/12c6ed1b1e684bdb8a788c989e2f3d15f9790db3) is a different trained pair.

If you have the actor and [pinned Qwen3-8B donor](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) staged locally, the command below compares blue and red donor sentences that differ by one token. The donor provides the 28 final-token residual vectors after blocks 8 through 35; the actor prompt is identical in each condition. The code replaces the 28 marker embeddings with vectors normalized to the release's norm of 150. It samples both color donors and an all-zero vector control with the same seeds. It counts only unambiguous color words inside closed explanation tags and reports unparsed samples and abstentions. Reassignment scores each description against the other donor's color. Read the actual strings for negations, irrelevant mentions or unsupported details that simple word counts cannot catch. This two-prompt probe checks whether verbalizations follow a matched donor change. It supplies no accuracy estimate for realistic prompts or the published judge tasks.

**Capture convention.** Slot `j` takes the raw output of zero-indexed decoder block `8 + j`, in ascending order. The last slot is the output of block 35 before the model-level final RMSNorm. Use a decoder-block hook for this slot. Qwen3's `last_hidden_state` already includes the final RMSNorm, whose learned per-channel gains can change the vector's direction even after rescaling it to norm 150. [Training capture](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/data_builders/multilayer/capture_block_stack.py#L65-L89) · [Evaluation capture](https://github.com/safety-research/nla-release/blob/48a597e4ca82092d8623e0b2718f39ab21e5c97f/eval/common/capture_multilayer.py#L8-L10)

```bash
.venv/bin/python -m research_track.checkpoints.multilayer \
  /path/to/qwen3-8b/snapshot /path/to/multilayer-actor/snapshot \
  --device cuda:0 --samples 4
```

Each snapshot needs its safetensor shards and index, config, generation config and tokenizer files. The actor also needs `nla_meta.yaml`. Exact Hub snapshot revisions are checked when the paths are Hub snapshot directories. Each BF16 model has roughly 16.4 GB of weights, plus runtime memory. The command loads them in succession. The CPU fixture tests check the capture sites, injection and scoring with tiny tensors. Full-weight generation is a separate run and is not required for the figure comparison.
