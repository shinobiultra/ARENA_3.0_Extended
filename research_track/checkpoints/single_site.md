# Read a released L20 natural-language autoencoder

Can a frozen reader recover a color from one intermediate token vector? Does its
description carry enough information for a second model to reconstruct that
vector? Compare the published L20 extraction site with its neighbor.

This experiment adapts the method from the [NLA paper](https://transformer-circuits.pub/2026/nla/)
and the [released inference reference](https://github.com/kitft/nla-inference/tree/38b802a33d1d317f21b6825a9116f388c2141f86).
Here we use custom triangle prompts and greedy decoding in Hugging Face
Transformers. The reference client samples with SGLang. The two colored
prompts and one neutral prompt probe whether the reader is sensitive to
the cue in this setting. They cannot establish general
accuracy, the fidelity of a full description, or the causal mechanism by which
the donor originally produced its answer.

## Run locally

Stage the exact snapshots in a Hugging Face cache before starting. The
[donor](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28)
is about 15.2 GB on disk, the
[actor](https://huggingface.co/kitft/nla-qwen2.5-7b-L20-av/tree/b88469162777ae6553bc14208eb0cb579336f8f4)
15.2 GB, and the
[reconstructor](https://huggingface.co/kitft/nla-qwen2.5-7b-L20-ar/tree/e2c9e57eac213d37a31612087f645ab6332c1bb6)
10.9 GB including its separate head. Each model is loaded in BF16 and released
before the next stage. The donor loads twice, once for capture and once for
logit replay. A shard's disk size and the runtime device allocation differ.
The runner records device allocation and reservation at peak in each stage
when run on CUDA. It resolves only locally cached files, and can use a separate
existing model cache with `--cache-dir`.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m research_track.checkpoints.single_site run \
  --device cuda:0 --out /tmp/arena-nla-single-site
```

The output path must be new. For implementation checks with small synthetic
Qwen2 checkpoints on CPU, run the focused tests.

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q research_track/checkpoints/test_single_site.py
```

## 1 · Capture both sites

Run the donor with raw text and no chat template. Read the final token of
“The triangle is blue. The color of the triangle is” and its red and neutral
variants. The neutral variant substitutes “here” at the cue. In the released
donor tokenizer, all three prompts are 11 tokens. The IDs at the cue are 6303
for blue, 2518 for red and 1588 for the neutral control. All other IDs match.
The final token ID is 374 (` is`). Its zero-based position is 10. The authors'
[training data sampler](https://github.com/kitft/natural_language_autoencoders/blob/main/nla/datagen/stage0_extract.py#L25-L65)
chooses positions 50 and above. This tests how the reader transfers to a much
shorter context.

`block20` follows the [model card](https://huggingface.co/kitft/nla-qwen2.5-7b-L20-av/blob/b88469162777ae6553bc14208eb0cb579336f8f4/README.md)
and [training data extractor](https://github.com/kitft/natural_language_autoencoders/blob/main/nla/datagen/extractors.py#L45-L114).
The embedding occupies tuple entry 0, so zero-indexed decoder block 20 writes
`hidden_states[21]`. The authors' [quick start](https://github.com/kitft/natural_language_autoencoders#inference-use-a-released-checkpoint)
uses `hidden_states[20]`, the output of block 19. We call that site `tuple20`.
Explicit hooks on blocks 19 and 20 must agree exactly with their corresponding
tuple entries. Report both sites separately. They share the same prompts.
`capture.json` holds the layer-to-layer similarity, vector norms, token IDs and
original next-token logits for the two colors.

## 2 · Read the activation with a blind color score

The actor receives its canonical chat template from the released YAML. The
runner checks that the injection marker occupies one token and has exactly its
expected neighbors. It replaces that one embedding with a vector rescaled in
float32 to the sidecar's L2 norm, then casts to the model's BF16 dtype. Every
case uses the same token IDs, actor and greedy limits. Each generation starts
from its own embeddings, so matching token IDs cannot reuse another donor's KV
cache. Greedy generation may stop on the checkpoint's EOS or at 192 generated
tokens. `actor.json` keeps raw tokens, decoded text and parse status. Like the
[released client](https://github.com/kitft/nla-inference/blob/38b802a33d1d317f21b6825a9116f388c2141f86/nla_inference.py),
the runner takes the text inside the first complete pair of `<explanation>`
tags. If it finds no pair, the scorer and reconstructor receive the raw text.
Report missing or empty explanations alongside their scores. After any blind
ratings, check the raw output for contradictions in later tags.

**Make a prediction first.** Can a reader of the descriptions match blue and
red without access to the layer, prompt or donor identity? How often will the
same reader mention either color for a neutral donor?

Share only `blind.json` with a rater. It has six shuffled IDs paired with
description text and no labels, prompts, layers or matching metadata. Record
one of `blue`, `red`, `both` or `neither` for every ID. The runner's automated
rater counts only the exact words blue and red, ignoring case. It returns
`both` when both appear in the scored text. “Never red” earns a red vote.
“Green” earns `neither`.
`lexical_score.json` contains those votes and counts, separately at each site.
Use the human scorer only after committing labels in a JSON object such as
`{"R01": "both", ...}`. The example is illustrative. Include all six IDs.

```bash
.venv/bin/python -m research_track.checkpoints.single_site score \
  --key /tmp/arena-nla-single-site/blind_key.json --labels /tmp/nla-rater-labels.json
```

Report successes out of two colored prompts at each site. Ambiguous and empty
descriptions stay in the denominator. Report mentions of blue or red on the
one neutral prompt separately. A human rater who reads the key or `actor.json`
before voting has seen the assignments. The shuffle is reproducible, so keep
the code and seed from the rater too.

## 3 · Reconstruct and replay

The trained reconstructor has 21 blocks. Its final normalization is bypassed.
The value head is a separate, bias-free 3584 × 3584 matrix read from
`value_head.safetensors`. The reconstructor's YAML supplies the raw text
template. Verify the tokenized suffix, take the final residual row, then apply
the value head to obtain the prediction.

`reconstruction.json` scores every recovered vector against the same-color,
cross-color and neutral donors at each site. Use cosine as the principal
metric. The normalized MSE is also available for comparison with the release.
For hidden width $d$ and normalization radius $s$, the MSE equals
$2s^2(1-\cos)/d$. Here $s=\sqrt{d}$, so MSE and cosine give the same
information. High same-color cosine alone can reflect the shared template.
Compare $\cos(\hat x_\mathrm{blue},x_\mathrm{blue})$ with
$\cos(\hat x_\mathrm{blue},x_\mathrm{red})$ and reverse the roles for red.

**Optional two-minute control.** In `reconstruction.json`, try the comparison
with a fixed description, “There is a triangle.” Use the same row
`block20.against_donors.literal_neutral` for both colors. Suppose its
cosines are 0.94 with blue and 0.85 with red. Calculate the matching cosine
minus the rival cosine for each color and average the two gaps. Could a
single fixed prediction ever give a positive average?

<details>
<summary>Check the two gaps</summary>

Blue gets $0.94-0.85=0.09$ and red gets $0.85-0.94=-0.09$. The average is zero.
With a fixed prediction the two subtractions always cancel. Now use `actor_blue`
for blue and `actor_red` for red. Keep both gaps visible. A positive average
can hide a reconstruction that favors the wrong donor.

</details>

The hand-written controls give a minimal color change and a paraphrase for
each color, plus a no-color statement. When the first tagged explanation
earns the matching lexical vote, the runner also swaps that color word
for the rival throughout the text and logs the edited description. This is a
conditional diagnostic. Count how many of the four colored outputs qualify
and show a failed or ambiguous case whenever present. A literal color edit
can yield an awkward sentence and make several claims false at once.

In `replay.json`, the neutral prompt receives either a raw donor vector, a
reconstructed vector or its own unmodified activation at the same final token
and block. All replacements use the neutral activation's norm for that site.
Stop if neutral self-replacement changes either color logit by more than 0.01.
An inactive hook could pass that check. Compare the blue minus red logit
margin for `donor_blue` and `donor_red` first. If the blue donor gives no
increase, the replay lacks a positive control for the predicted direction.
The color-change prediction is that blue-conditioned
reconstructions give a higher margin than red-conditioned reconstructions and
that paraphrases preserve the direction. Each of these checks can fail even
when a description passes the lexical score.

## Evidence scope

The CPU suite checks marker rejection, norm scaling, shuffled scoring,
cosine and MSE, registered hooks against Qwen2's tuple convention, embedding
replacement during real Transformers generation, reconstruction with a
prefixed model checkpoint and separate head, and neutral logit replay. The
released donor tokenizer was checked on the actual three prompts. Both released sidecars declare extraction layer 20. The actor chat template
tokenizes to 125 IDs with marker 149705 at index 111 and neighbors 29 and 522.
Its injection norm is 150 and its EOS is 151645. The reconstructor template
preserves the suffix IDs `1318 29 366 1708 29` on all the written controls and
on empty and malformed explanation examples. Its MSE radius is 59.8665.
The checkpoint weight indices agree with their Qwen2 definitions. The
reconstructor index omits the final normalization and language head, as the
released recipe specifies.

The small test models have random weights. These checks cover the released
configuration and the execution path. Measuring real descriptions and
reconstruction requires all three sets of weights.
