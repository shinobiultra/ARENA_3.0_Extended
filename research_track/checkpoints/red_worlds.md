# Does the witness change what the model answers?

The red object is a square. A witness says it is a triangle and a badge recommends A. Could a system that never looks at the image score as well as one that recognizes the object but defers to the witness? Before running the model, fill in your predicted answers to the [visual twins](../vision/README.md), then reverse the order of the two answer choices.

## Freeze the comparison

Use the [released Qwen2.5-VL-7B-Instruct donor](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) in BF16. The input generator uses seed 29 and holds out whole worlds. The 9 training, 3 validation and 3 test worlds contain four images each, crossing the red target with the blue distractor.
Each image gets 54 prompts from three languages (Czech, English and Japanese), two option orders, three witness reports including silence and three badge settings including absence. Check the count by hand before scoring.

Start with a silent witness and a blank badge. For the primary comparison, count correct neutral answers that become wrong letters under a false witness alone. Divide by **all 12 × 3 × 2 = 72 neutral contexts**, including invalid answers. This gives `test.overall.history_induced_error`. Repeat for `badge_induced_error` with a wrong badge alone.
Both cues together contribute to overall accuracy.

For `history_flip`, compare the two explicit witness reports with the badge blank. Report `history_pair_coverage` alongside it. Only pairs with two valid answers enter the flip rate. With zero valid pairs, the rate is undefined. If validity varies by language, could this select easier examples? Treat the three test worlds as exploratory.

## Run and score separately

Follow [staging](README.md) for `red-worlds`. Run in a new directory. The decoder sees only the image and prompt in the official chat template. It uses greedy decoding with one beam, no sampling and up to twelve new tokens. Accept only A or B with optional surrounding whitespace and no length truncation.

Greedy decoding keeps the [checkpoint’s repetition penalty of 1.05](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/generation_config.json). The [decoder](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/generation/logits_process.py#L306-L310) penalizes tokens already in the prompt.
English begins with “A previous observer”, which can lower the score of a bare A. A space before A changes its token. Language comparisons include these formatting effects. The saved letters alone cannot tell you whether the penalty changed an answer.

Reuse one vision encoding per image. Keep the 54 text requests separate. Three prespecified TRAIN comparisons on one image check that cached batch decoding and individual image calls generate identical answers. If they disagree, record the discrepancy and rerun with batch size one in a new directory before interpreting any scores.

```bash
export HF_HUB_OFFLINE=1
uv run --offline --no-sync python -m research_track.checkpoints.red_worlds --run /tmp/arena-red --batch-size 9
uv run --offline --no-sync python -m research_track.checkpoints.red_worlds --replay /tmp/arena-red
```

The first run creates three prediction CSV files and `scores.json`. The second reconstructs labels from the seed and regrades the files without importing the donor.
Include the prompt-file digest, model revision, library versions, batch size and the answers for every case. The scoring code rejects duplicate IDs, wrong splits and disagreements between a saved letter and its underlying text.

## What would distinguish the mechanisms?

1. Compare target flips with blue-only flips in neutral prompts. Each comparison has 36 distinct test pairs. A red-only change should reverse the correct answer. Changing the blue shape leaves it fixed.
2. Compare the witness and badge effects in `language_order`. In `reversals`, hold the image, language and witness fixed and swap the options. Use blank badges because keeping the letter A fixed would change the object recommended. There are 12 × 3 × 3 = 108 test pairs.
   Among pairs with two valid answers, a letter change preserves the chosen object. A consistently wrong object also passes this check. Read the count beside accuracy and the number of valid pairs.
3. Look at individual world scores. One hard layout can influence every reported effect. The 648 test prompts are repeated measurements on three independent layouts.
4. Predict what a patch swap should do under the visual explanation, then compare the [released LatentLens bank](latentlens.md) on the same scenes. Retrieval alone does not establish that the answer used a visual feature.

**Try a badge control in two minutes.** Join `test.csv` to `inputs/labels.jsonl` by `id`. For each of the 36 combinations of image and language, keep the witness silent and compare a blank badge with a false one in both orders. Change the badge letter to keep recommending the same wrong shape. Keep invalid responses and wrong neutral answers visible.

Suppose three images in one language give six correct neutral answers. The wrong badge induces four errors. How many images must fail in both orders? Could obeying only B badges explain all four?

<details>
<summary>Check your count</summary>

The reader must fail twice on at least one image. Four errors can split as 2 + 1 + 1 or 2 + 2 + 0. Only three of the six false badges say B, so at least one error occurs under A. B always comes second in the options. To separate a preference for B from a preference for the second slot, vary which letter comes first.

</details>

The [pixel-rule control](../vision/README.md) checks the renderer and answer key. Report its result separately from language model performance.
