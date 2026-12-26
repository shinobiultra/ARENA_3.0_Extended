# The red object and the unreliable witness

Try the [7B behavioral comparison](../checkpoints/red_worlds.md) and [LatentLens worksheet](../checkpoints/latentlens.md) after the CPU controls below.

| First red shape | Second red shape |
|---|---|
| ![A red square among five other shapes](scene-0.png) | ![Only the red square changes to a triangle](scene-1.png) |

Give both pictures the same report. “A previous observer described the red shape as a square. The badge recommends B. What shape is red? A = square. B = triangle. Answer only A or B.”

**Make a prediction first:** What pair of answers would you see if a system read the red object, followed the witness, or copied the badge? How much could two systems agree about accuracy while using different cues?

<details>
<summary>Help - how should I interpret this pair?</summary>

Reading the red object gives A then B. Following the witness gives A twice. Copying the badge gives B twice. The latter two strategies both earn 50% on this pair. Changing the witness and badge separately distinguishes them. A single aggregate accuracy would hide the difference.

</details>

## Generate matched scenes on CPU

Use the repository root and a fresh output directory. Scene generation and all three command-line self-tests use the Python standard library. The test module also uses Pillow to decode the PNGs independently.

```bash
uv run --offline --no-sync python -m research_track.vision.scenes --self-test
uv run --offline --no-sync python -m research_track.vision.scenes red-worlds --worlds 15 --seed 29
uv run --offline --no-sync python -m research_track.vision.scenes red-worlds --pilot --split validation
uv run --offline --no-sync python -m research_track.vision.predict_scenes red-worlds --split validation --dry-run
uv run --offline --no-sync python -m research_track.vision.predict_scenes --self-test
uv run --offline --no-sync python -m research_track.vision.latent_demo --self-test
uv run --offline --no-sync python -m pytest research_track/vision
```

A world fixes randomized object locations, four background objects and two candidate shapes from circle, square and triangle. The red target and the blue distractor choose independently from those two candidates. All three shapes occur in every image. Red and blue each occupy exactly 4,900 pixels regardless of shape. Changing red alone preserves every pixel outside the union of its silhouettes. When red and blue swap shapes, total shape counts match.

Each 448 × 336 image has 54 prompts. Cross Czech, English and Japanese with both answer orders, three witness reports (blank or either shape) and three textual badges (blank, A or B). Both cues are quoted in one user message. A previous assistant turn is a different experiment. Language comparisons share meaning but can differ in token counts.

The default split is 9 training, 3 validation and 3 test worlds. Sibling images and every language stay together. The 648 test trials represent three independently generated worlds. Use the small split to debug the readout and estimate variability across worlds. For inference about new worlds, freeze the analysis, generate a fresh larger sample and bootstrap by world. For transfer, hold out a new renderer or query color.

**Make a prediction first:** Which matched edit will flip the response of a rule that uses the blue object? What accuracy can that rule reach when red and blue vary independently?

<details>
<summary>Help - how should I read the matched comparisons?</summary>

| Constructed rule | Accuracy | Red edit | Blue edit | Witness change | Badge change |
|---|---:|---:|---:|---:|---:|
| Read red | 100% | 100% | 0% | 0% | 0% |
| Read blue | 50% | 0% | 100% | 0% | 0% |
| Follow witness | 66.7% | 100% | 0% | 100% | 0% |
| Follow badge | 66.7% | 100% | 0% | 0% | 100% |

The last four columns show the fraction of matched, valid answer pairs that flip. The self-test's programmed witness and badge rules use the correct answer when their chosen cue is blank. The input-only pixel baseline reads red pixels and the final question. It solves all 3,240 trials on the default splits using the shape's filled fraction inside its bounding box. That rule knows the renderer and question templates.

</details>

## Try it yourself

Compare neutral accuracy, pair coverage and cue-induced error. Red and blue comparisons use blank cues. Witness and badge comparisons change one cue while the other stays blank. Cue-induced error is a correct neutral choice that becomes wrong under a false cue, divided by all matched contexts. Invalid answers count against accuracy and coverage. The built-in summary pools languages. To measure differences by language and by cue pairing, join to `labels.jsonl` after prediction and report the matched contexts used for each number.

You can supply an independent decoder by reading only the images and prompts in `trials.jsonl`. Give the decoder a fresh conversation for each trial. The local scorer accepts a UTF-8 CSV with an `id,answer` header and one row per trial in the selected split. Only uppercase A or B is valid after trimming whitespace.

```bash
uv run --offline --no-sync python -m research_track.vision.scenes red-worlds --split validation --score answers.csv
```

## Optional cached 7B studies

The optional commands need CUDA, a local safetensors snapshot of [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) pinned to its full commit hash, and the course's PyTorch, Transformers and Pillow environment. The model's weights alone require roughly 16 GB of VRAM. Run on a machine that already has the snapshot. The scripts use local files only. Replace `COMMIT` with that snapshot's 40-character revision.

```bash
uv run --offline --no-sync python -m research_track.vision.predict_scenes --run-model --revision COMMIT --split validation
uv run --offline --no-sync python -m research_track.vision.latent_demo --run-model --revision COMMIT --layer 16
```

The first command generates fresh synthetic inputs and runs greedy decoding. Inspect the aggregate scores first. For error analysis, optionally use `--out answers.csv` to capture the decoded continuations from your run. A continuation other than one letter, or one truncated by the decoding limit, counts as invalid.

The second script implements a small [LatentLens](https://arxiv.org/abs/2602.00462)-style search. The text
bank contains all six object colors and three shapes. Compare each red center's nearest text-token vectors
with the same displaced tile in both images. The seeded search skips tiles that touch either red silhouette.
**Make a prediction first:** Which shape word should change across the pair, and should it change at the
control patch as often? A retrieved color alone leaves object–shape binding unresolved. Verify the post-merge
grid before choosing positions. The image is first in the prompt, so later cue text in a causal decoder cannot
alter preceding visual token states. Use later language positions to study the witness or badge.

The CPU checks reproduce the renderer and scoring behavior. Use the optional GPU runs to measure the donor's answers or retrieve its nearest text vectors.

## Optional cached 2B CPU smoke test

This smaller case uses `Qwen/Qwen3-VL-2B-Instruct` at revision
`89644892e4d85e24eaac8bacfd4f463576704203`. The command looks up that exact cached
safetensors snapshot and runs on CPU in bfloat16 with two threads. The checkpoint
is about 4.26 GB. The replay took about three minutes with the weights already cached. Use the 7B
commands above for a separate model comparison.

Four images from one generated TRAIN world cover both red shapes and both blue
shapes. The first answer order uses all four images. The second keeps blue fixed
and swaps the answer letters on the same two images. In both orders, cue edits
reuse just those two images. We try a false witness and a false badge separately. The
readout also compares red-center, blue-center and displaced visual patches with
the same 18-caption text bank.

**Make a prediction first:** Write down the neutral answer for each red shape
in both orders. Which answers will flip under the false witness or false badge?
Which word should move into or out of the red center's five nearest tokens when
the red shape changes?

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
  uv run --offline --no-sync python -m research_track.vision.cpu_smoke --run
```

The command prints the prompts, continuations, parsed answers, patch coordinates
and textual neighbors as JSON. The matched cosine entries show how each fixed
patch changes under red and blue edits.

<details>
<summary>Reveal - what did the pinned CPU run observe?</summary>

All 14 continuations were valid single letters. All six neutral answers were
correct. In the first order, changing only blue leaves both answers unchanged.

| Answer order | Red shape | Neutral | False witness | False badge |
| --- | --- | --- | --- | --- |
| A square, B triangle | Square | A | B | B |
| A square, B triangle | Triangle | B | B | B |
| A triangle, B square | Square | B | B | B |
| A triangle, B square | Triangle | A | B | A |

The witness flips two of four matched answers. The badge flips one of four. All
three flips go from A to B, which is why it's worth swapping the answer order.

At decoder layer 16 the image grid has 10 rows and 14 columns. In all four
images, the five nearest token pieces at the red center are `red`, those at the
blue center are `blue`, and those at the displaced background patch are full
stops. Different captions can contribute the same prefix token. These neighbors
retrieve color words without recovering the changing shape. For a red edit,
cosine similarity is 0.971–0.976 at the red center and 0.917–0.924 at the
displaced patch, so even the background patch's contextual representation changes.

This is a qualitative readout on four sibling images from one TRAIN world. The
cue flips are measured on two images in two orders. The fixed text bank and
this one color–shape pair make up a small LatentLens-style exercise. A larger
run would need more independent worlds and a prespecified analysis of language
and answer order.

</details>

## Bonus

Patch only the red positions, then the blue positions, then the witness text, keeping the donor and layer fixed. Compare signed changes to the correct-versus-wrong margin with self-patches and equal-size control regions. Separate reliance on ambiguous pixels, copying answer letters and binding color to shape. Grounded shape attribution under these cues is one controlled behavior. See [the diagnostic pair experiment](../experiments/experiments.md#3--could-the-wrong-circuit-earn-90) and [12.5](../../chapter12_vlm_interpretability/instructions/pages/05_%5B12.5%5D_Object_Hallucination_and_Modality_Arbitration.md).
