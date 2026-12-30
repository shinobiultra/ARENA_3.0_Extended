# What does reversing a video miss?

[Exercise](01-Reversal.ipynb) · [Worked notebook](01-Reversal-solutions.ipynb) · [Measurement plan](Design.md) · [Evidence](evidence.npz)

**90–125 minutes on CPU, plus a 12-minute extension.** A classifier gives almost the same answer when you run a video backwards. Has it ignored time? Predict what it will do when you swap the frames inside every two-frame block but preserve the order of the blocks. Now reverse only the order of the blocks. A full reversal performs both operations at once.

Start either notebook in its own kernel from this directory using the [Studio environment](../requirements.txt). The standard path uses NumPy, SciPy, Matplotlib, [original synthetic movies](motion.py) and saved measurements. No network access or model installation is needed. The [measurement code](measure.py) is an optional replay.

| Pass | Question | Deliverable |
|---|---|---|
| 1–2 | Where can temporal order enter before attention? | Rebuild one actual 384-coordinate tubelet in four orders. Separate its even and odd parts. |
| 3 | Can a network ending in a mean detect position? | Derive the token permutation rule. Predict what happens when the position vectors move with their content. |
| 4–5 | What could two reversal measurements hide? | Compute the three components of a four-condition response. Test a counterexample with four distinct clips. |
| 5b · optional 12 min | Can a histogram explain this? | Make input distances equal. Compare two different transition counts. |
| 6 | Does sensitivity translate into a decision? | Reconcile a logit change, a two-class decision and a 174-way decision on the same movies. |

## A source check before running the model

1. Read [ViViT §3.2 and Figure 3](https://arxiv.org/abs/2103.15691) beside [VideoMAE §3.3, pp. 4–5](https://arxiv.org/abs/2203.12602v3). Sketch the two-frame projection. Distinguish a **tubelet** that becomes a token from the tubes of masked tokens used during pretraining. All 1,568 input tokens remain visible here.
2. The [checkpoint card](https://huggingface.co/MCG-NJU/videomae-small-finetuned-ssv2/blob/55947f6dd36aaeff50bcc796a2d93d8e3c0246ad/README.md) discusses a CLS token. Check [its configuration](https://huggingface.co/MCG-NJU/videomae-small-finetuned-ssv2/blob/55947f6dd36aaeff50bcc796a2d93d8e3c0246ad/config.json), the [embedding code](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/videomae/modeling_videomae.py#L95-L178) and the [classification branch](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/videomae/modeling_videomae.py#L883-L892). This release sends exactly 8 × 14 × 14 tokens through the encoder and averages their states before LayerNorm and classification. Taking row zero would read the contextualized state at the first tubelet location.
3. Prove [Set Transformer, Property 1 in §3.1](https://arxiv.org/abs/1810.00825) for a plain self-attention head. Then account for the actual position table. Which rows must move together? Test the rule against measured logits in §3.
4. [VideoMAE §§4.1–4.2 and Table 6](https://arxiv.org/abs/2203.12602v3) describe the training task and the paper’s two-clip, three-crop evaluation on Something-Something V2. Here each transformation is one manufactured 16-frame input. The original task names label head coordinates. No human action clips, language prompts or original benchmark examples enter this study.

<details><summary>Open after recording your predictions · measured results</summary>

![Across 24 vertical clips, within-pair changes account for 86% of centered-logit variation and 53% of the down-minus-up variation. On a nearly palindromic path, the single-swap distance is 2.535 and the full-reversal distance .080.](reversal.png)

The **forecast failed** on the dominant source of variation. We expected block order to account for the largest share. Instead the within-pair term dominated at all three speeds. Centering across classes makes the logit measurement equivalent, up to scale, to considering all pairwise log-odds. Changing the measurement to down-minus-up alone changes the conclusion about the size of the block effect.

| Response over the 24 primary clips | Within pairs | Block order | Interaction |
|---|---:|---:|---:|
| Centered 174 logits, pooled squared variation | 85.95% | 6.84% | 7.21% |
| Median of individual clip shares | 86.51% | 6.69% | 6.75% |
| Down-minus-up contrast, exploratory pooled variation | 53.01% | 46.01% | 0.98% |

The primary interaction exceeded the forecast threshold of 5%. These are shares of squared, within-source variation over four equally weighted operations. They say nothing directly about accuracy. The ratio of sums emphasizes clips with larger response changes. The medians need not sum to 100%.

**A counterexample.** Reverse an exactly palindromic path and you get the original movie. The model still responds to either single transformation, giving a pure interaction. Shift just the last disk center by one pixel and all four movies differ. Centered-logit distances from the original are 2.535 after swapping inside each pair, 2.488 after reversing block order, and .07965 under full reversal. The single swap moves the output 31.8 times as far. Counting each RGB pixel once per frame, the swap changes 14,428 locations and reversal changes 124. This example tests what reversal can identify. It cannot establish greater sensitivity per unit of input change.

**A prediction versus a decision.** The down-minus-up logit contrast fell on reversing all 24 vertical clips, clearing the forecast of at least 18. Both strict signs held in 23 of 24. Both appropriate classes won outright among all 174 classes on only two pairs. The four horizontal controls gave smaller but positive changes in the vertical contrast too. A classifier can order paired movies without serving as a reliable direction reader.

**A mechanism check.** Reversing the position vectors together with their content blocks restored the corresponding logits to within $7.2\times10^{-7}$. Keeping positions fixed allowed a maximum difference of 1.367 over the same probes. In this architecture, the effect of block order requires changing how content pairs with position. The study does not identify a unique head or a learned model of physical motion. Total path length alone has a pure interaction under these operations.

</details>

## Evidence contract

We recorded a single 21,946,926-parameter Hugging Face conversion of VideoMAE-S, self-supervised then fine-tuned for 174 Something-Something V2 labels. The configuration has 12 blocks, 384 channels and 16 attention heads. We used the pinned [image processor settings](https://huggingface.co/MCG-NJU/videomae-small-finetuned-ssv2/blob/55947f6dd36aaeff50bcc796a2d93d8e3c0246ad/preprocessor_config.json) on already-square 224-pixel RGB byte frames. Channel means were (.485, .456, .406), standard deviations (.229, .224, .225) after division by 255. We measured the released implementation as configured. We did not reproduce pretraining, the authors’ original runtime or benchmark accuracy.

The [plan](Design.md) was written before collecting this moving-shape panel. This is an instructional finite experiment without independent registration. Rows 0–23 use six vertical paths, each repeated with four appearances. Rows 24–28 respectively show a still disk, a repeated two-frame pulse, pairs of held frames, a palindrome and a near-palindrome. Rows 29–32 are horizontal versions of sources 1, 8, 15 and 22, obtained by transposing the spatial axes. Within each source, all four transformations preserve the multiset of frames. Velocities here are per sampled frame. There is no physical frame rate. Interpret the results as deterministic paired measurements on a designed roster.

| Array | Axes | Meaning |
|---|---|---|
| `order` | 4 × 16 | Source frame at each output time for I, S, B and R |
| `digests` | 33 × 32 | SHA-256 bytes of each untransformed clip in time, row, column, RGB order |
| `responses` | 33 × 4 × 2 × 384 | Learned filter-slice responses for original frames 6–9, both temporal slots, spatial patch (7,7), with half bias included |
| `sample` | 33 × 4 × 384 | Convolution output before position addition at block 4, patch (7,7), one row per operation |
| `means` | 33 × 4 × 13 × 384 | Token averages after position addition and after blocks 1–12, before head normalization |
| `logits` | 33 × 4 × 174 | Uncentered classifier outputs |
| `probes`, `joint` | 4 and 4 × 2 × 174 | Selected source IDs and logits for B, R with position blocks also reversed |

The measurement script compares every full projection under each block reversal and reconstructs the sampled token using the two separate filter slices. It verifies all 132 ordinary outputs from the recorded final token means through the frozen head. These checks occur before reducing the archive. The offline checks in `python -m unittest -v test_motion` independently verify raster geometry, frame hashes, axis order, the saved patch, positional control, numerical summaries and exact repeated movies. Run `python figure.py` to rebuild the figure. The reference capture made 140 forward passes on one CPU thread in about 291 CPU-seconds and used about 591 MiB peak resident memory on the recording machine. Other hardware can differ. The SHA-256 digest of the supplied `evidence.npz` file is `f608b5e0910e82fb979f86a56f54cccc4a59f27dfad65ee792e215d2ce1bc8e4`.

## An exploratory extension after the primary panel

The near-palindrome poses a natural objection. Different operations can perturb the input by radically different amounts. In §5b the [supplementary script](matched.py) constructs six movies using only two distinct frames. Within each source movie, any two of the four versions differ at exactly eight of 16 frames. The last two movies also match the complete histogram of adjacent-frame transitions and the endpoints across all transformations. The [supplementary archive](matched.npz) contains the six binary strings and a 6 × 4 × 174 array of measured logits. Its SHA-256 digest is `81d59a5367e88ed49285c42242eb264168e19e3987709007252ae037673b3902`. This extension took 24 additional forwards in two batches totaling about 66 CPU-seconds. It contributes no observations to the planned study.

<details><summary>What the additional control changes</summary>

On the last two movies, the centered-logit distances from I to B are .379 and .465 even though both the histogram of all adjacent transitions and the histogram of disjoint two-frame blocks stay fixed. A rule using only these histograms and the endpoints cannot reproduce that result. The ratio of distances I-to-S over I-to-R was 1.15 on one movie and .73 on the other. The ordering itself can flip. The new controls also differ in many other respects from the near-palindrome and cannot quantify the causes of the original gap.

</details>

## Optional model replay and attribution

Credit Zhan Tong, Yibing Song, Jue Wang and Limin Wang for [VideoMAE](https://github.com/MCG-NJU/VideoMAE), MCG-NJU for the checkpoint and Hugging Face for the conversion and library. The repository lists [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for the model. The numerical archive contains selected activations, filter responses, logits and diagnostic interventions produced by this course on new synthetic inputs. Retain the attribution and noncommercial terms for this evidence. We include no learned weights. The interpretation and test design are our own.

Use a separate copy of the Studio environment with `transformers==4.57.3`. The reference ran in CPU float32 with PyTorch 2.16.0+cpu, NumPy 2.3.5, SDPA and one thread. In this directory run

```bash
python measure.py --assets /path/to/local/video-assets --download
```

This explicitly downloads four files, including 87,849,013 bytes of weights, from `MCG-NJU/videomae-small-finetuned-ssv2` at commit `55947f6dd36aaeff50bcc796a2d93d8e3c0246ad`. Omit `--download` for a verified local copy. [measure.py](measure.py) pins SHA-256 for the card, both configs and weights before loading with `weights_only=True` and strict parameter matching. It uses installed library code only. Default replay compares every numeric array to the archive, allowing at most .001 absolute drift for floating-point outputs. This tolerance is a diagnostic for this reference. A library or CPU change could exceed it. Add `--write /new/path.npz` to record a separate run without replacing the evidence. Run `python matched.py --assets /path/to/local/video-assets` after the primary replay to check the separate extension.

**Day 2.** Derive a four-score example that makes full reversal invisible. **Day 9.** Identify the earliest hook where a causal decoder would break the permutation proof. **Day 30.** Design a study with smooth and discontinuous paths matched on endpoint displacement. Cross the motion verb with the movie and fix the next-token scoring rule before collecting data.
