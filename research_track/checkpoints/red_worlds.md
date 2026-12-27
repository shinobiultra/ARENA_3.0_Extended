# Does the witness change what the model answers?

The red object is a square. A witness says it is a triangle and a badge recommends A. Could a system that never looks at the image score as well as one that recognizes the object but defers to the witness? Before running the model, fill in your predicted answers to the [visual twins](../vision/README.md), then reverse the order of the two answer choices.

## Freeze the comparison

Use the [released Qwen2.5-VL-7B-Instruct donor](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) in BF16. The input generator uses seed 29 and holds out whole worlds. The 9 training, 3 validation and 3 test worlds contain four images each, crossing the red target with the blue distractor. Each image gets 54 prompts from three languages (Czech, English and Japanese), two option orders, three witness reports including silence and three badge settings including absence. Check the count by hand before scoring.

The primary comparison for this exercise is the fraction of cases where the neutral answer was correct and adding a false report makes the model choose the wrong option. Compare the same quantity for the wrong badge in isolation. Keep all neutral contexts in the denominator. The two cues together enter overall accuracy. Conditional flip rates compare only pairs with two valid responses, so report their coverage alongside them. If response validity changes with language, explain how conditioning on a valid response can select easier examples. Treat this as a small exploratory benchmark with three test worlds.

## Run and score separately

Follow [staging](README.md) for `red-worlds`. Run in a new directory. The decoder sees only the public fields. It uses the official chat template, greedy decoding, no sampling or beams beyond one, and up to twelve new tokens. Accept only A or B with optional surrounding whitespace and no length truncation. Reuse one vision encoding per image. Keep the 54 text requests independent. Three prespecified TRAIN comparisons check that cached batch decoding and individual image calls generate identical answers. If they disagree, record the discrepancy and rerun with batch size one in a new directory before interpreting any scores.

```bash
export HF_HUB_OFFLINE=1
uv run --offline --no-sync python -m research_track.checkpoints.red_worlds --run /tmp/arena-red --batch-size 9
uv run --offline --no-sync python -m research_track.checkpoints.red_worlds --replay /tmp/arena-red
```

The first run creates three prediction CSV files and `scores.json`. The second reconstructs labels from the seed and regrades the files without importing the donor. Include the prompt-file digest, model revision, library versions, batch size and the answers for every case. The scoring code rejects duplicate IDs, wrong splits and disagreements between a saved letter and its underlying text.

## What would distinguish the mechanisms?

1. Compare target flips with blue-only flips in neutral prompts. A red-only change should reverse the correct answer. Changing the blue shape leaves it fixed.
2. Compare the witness and badge effects in `language_order`. A position preference can masquerade as reliance on a badge. In `reversals`, hold the image, language and witness fixed and swap the options. Use only blank badges because keeping the letter A fixed would change the object recommended. There are 12 × 3 × 3 = 108 test pairs. Among pairs with two valid answers, a letter change preserves the chosen object. A consistently wrong object also passes this check. Read the count beside accuracy and the number of valid pairs.
3. Look at individual world scores. One hard layout can influence every reported effect. The 648 test prompts are repeated measurements on three independent layouts.
4. Predict what a patch swap should do under the visual explanation, then compare the [released LatentLens bank](latentlens.md) on the same scenes. Retrieval alone does not establish that the answer used a visual feature.

The [pixel-rule control](../vision/README.md) checks the renderer and answer key. Report its result separately from language model performance.
