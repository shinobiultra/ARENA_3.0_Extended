# Read out a released J++ lens on Qwen

Measure whether a released J++ map improves the rank of the intermediate token in a two-hop prompt. Keep the donor, positions and candidate sets fixed. Use the resulting four-way comparison to ask how much of any improvement survives when the readers use the same vocabulary.

## Local files

- Use the BF16 Qwen3.5-9B snapshot at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. The runner checks the four safetensors shards and tokenizer against their released digests. [Pinned donor](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)
- Use `qwen3.5-9b/lens.pt` from revision `237dab6ea0e611d964bf407f13ba1655f1a6ae43`. The runner checks the file's SHA-256 before deserializing with `weights_only=True` and CPU memory mapping. [Pinned lens](https://huggingface.co/koayon/jpp-lenses/blob/237dab6ea0e611d964bf407f13ba1655f1a6ae43/qwen3.5-9b/lens.pt)
- Use a local export of `safety-research/jpp_lens` at commit `d7efc0de372e20589e899188c0cfe8434acc63ec`, including the six `lens-eval-*.json` files in `data/jlens/evaluations`. The runner verifies the evaluation helpers and data, then uses the authors' helper functions directly. It accepts a separate data directory with `--eval-dir`. [Pinned evaluation source](https://github.com/safety-research/jpp_lens/tree/d7efc0de372e20589e899188c0cfe8434acc63ec)

The model loads locally from safetensors. The run uses PyTorch, Transformers with Qwen3.5 support, Accelerate and the evaluation helpers' NumPy and pandas requirements. You can inspect just the lens on a CPU.

```bash
.venv/bin/python -m research_track.checkpoints.jpp \
  --lens "$jpp_lens_file" --inspect
```

## Predict and run

The `spider-legs` prompt describes an animal that spins webs and asks for its number of legs. Before you run it, predict where a candidate spelling of `spider` will enter the top ten. Predict separately whether the donor's next token will count as the answer. Save the two predictions before reading any ranks.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv/bin/python -m research_track.checkpoints.jpp \
  --model-dir "$qwen35_snapshot" --lens "$jpp_lens_file" \
  --upstream-source "$jpp_source" --device cuda:0 \
  --item spider-legs --out /tmp/jpp-pilot.json
```

Remove `--item spider-legs` for the full multihop benchmark of 93 prompts. `--layers 16` runs a single fixed readout instead of the seven paper depths. `--top-k 0` keeps all rank scores while omitting lists of decoded top tokens. The donor defaults to BF16, CPU threads default to one, and the CLI exposes the device explicitly. The 9B model weights occupy about 19.3 GB on disk. A separate capture and scoring pass keeps only the last-position states on host and moves one 64 MiB fp32 map to the device at a time. CUDA reports include peak PyTorch allocation and reservation. Check those on the pilot before running the full set.

## Optional 27B run

Pass `--model 27b` and substitute the local Qwen3.6-27B donor and its corresponding released `qwen3.6-27b/lens.pt`. The runner checks all fifteen donor shards. The donor weighs about 55.6 GB on disk in BF16 and this runner places it on one device, so use a GPU with capacity for those weights and inference allocations. One fp32 map on the device takes 100 MiB. The seven taps are zero-based block outputs `8, 16, 24, 32, 40, 48, 56`, with final block 63 as the target. [Pinned 27B donor](https://huggingface.co/Qwen/Qwen3.6-27B/tree/1cda14dd71a3f47115850eb790f416f165da1cb5), [Pinned 27B lens](https://huggingface.co/koayon/jpp-lenses/blob/237dab6ea0e611d964bf407f13ba1655f1a6ae43/qwen3.6-27b/lens.pt)

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv/bin/python -m research_track.checkpoints.jpp \
  --model 27b --model-dir "$qwen36_snapshot" --lens "$jpp_27b_lens_file" \
  --upstream-source "$jpp_source" --device cuda:0 \
  --item spider-legs --out /tmp/jpp-27b-pilot.json
```

## Match the measurement

The input is the benchmark's raw prompt, including trailing whitespace. Tokenization follows the source adapter and uses a 512-token limit. The 9B taps are the outputs of zero-based blocks `4, 8, 12, 16, 20, 24, 28` at the final prompt token, with final block 31 as the target. The matching map transports a column state as `J @ h` to the final block's basis. Both readers use the donor's final norm and output head. The logit lens applies those same operations directly to the intermediate state. The first prompt checks that decoding the final hook agrees with the decoder's native normalized output.

The donor is graded on the unfiltered greedy next token. The authors count a case-sensitive leading subword of the answer after removing leading whitespace. This is a one-token proxy, so a partially emitted answer can qualify. Keep the grades for all prompts and reuse the selected donor's correct slice across all four reader variants.

For each intermediate, the authors' candidate function tries its original, lowercase and capitalized forms with and without a leading space. Each form must tokenize to one ID. The JSON names intermediate labels that have no candidate, and both readers use the same remaining sets. The rank is one plus the count of logits strictly above the highest logit among the candidates. The official filter decodes all LM-head IDs, removes those without a letter or digit and spares eligible labels from all six unfiltered author evaluations. Both readers use this global mask in the filtered conditions and the same full vocabulary in the other conditions.

Inspect `items` for per-prompt ranks, candidate token IDs and greedy answers. `summary` gives recall at 1, 5 and 10 and mean reciprocal rank for all scoreable items and for the donor-correct slice. It averages intermediates within each item before averaging items, and also reports the pair-weighted mean.

On the full benchmark, check `summary.all_scoreable.items`. Nine of the 93 prompts have no scoreable intermediate, leaving 84. Compare both readers at one fixed layer before taking the best rank across seven taps. Best-of-seven gives each intermediate seven chances and uses its known label to choose the reported rank.

### Could the reader be copying a clue?

**Optional, 2 minutes.** Use this in place of one layer comparison. In the full run, find [these two prompts](https://github.com/safety-research/jpp_lens/blob/d7efc0de372e20589e899188c0cfe8434acc63ec/data/jlens/evaluations/lens-eval-multihop.json#L651-L666) in `items`. Both mention *day*.

In `dual-photosynthesis-opposite` the intermediate is *day*. In `dual-stars-visible-opposite` it's *night*. At one fixed block in `readout`, count hits at rank 10 or better for `jpp_full` and `logit_full`. Does either reader lead? What happens to that comparison if you set aside the photosynthesis prompt?

<details>
<summary>Worked example</summary>

Suppose J++ ranks *day* 8th and *night* 17th. The logit lens ranks them 14th and 12th. J++ finds one of two clues and the logit lens finds neither. Copying *day* both times gives the same hit and miss as J++. On the stars prompt alone both readers score 0/1. This pattern leaves copying plausible. It can't tell us how the model answered.

</details>

## Interpret the result

J++ uses labeled examples to learn how much weight to give each of several maps. The [authors' fitting code](https://raw.githubusercontent.com/safety-research/jpp_lens/d7efc0de372e20589e899188c0cfe8434acc63ec/scripts/jpp_cli.py) records those examples in `fitting_item_names`.

The files used here lack a verified list for either donor, so `fit_overlap` stays `unknown`. Selecting prompts the donor answered correctly still allows examples used to fit the reader. Splitting the prompts now cannot undo that fitting. Describe how these readers rank clues on this benchmark.

In [Experimental Setup and Table 1](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/paper-j-lens-jacobian-filtering-enables-more-faithful), the authors describe a held-out evaluation and report averages over five tasks for Qwen3.5-9B and Qwen3.6-27B. Testing whether the donor used a highly ranked clue needs a separate intervention.
