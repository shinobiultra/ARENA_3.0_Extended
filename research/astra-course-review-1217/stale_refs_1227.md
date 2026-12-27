# References that no longer fit the ten rewritten lessons (27 December)

Targets: 5.2, 5.5, 6.5, 7.6, 9.3, 13.1, 13.4, 14.2, 14.3, 14.4, read at `integration/extension` b0ec13113.
Paths are relative to the repository root. "Other team" marks files that you pass on instead of fixing.
Everything below was checked by reading the target. Nothing was run and nothing in the checkout was changed.

## Wrong for the learner

### 1. 14.4 says 14.2 has a Moving MNIST renderer
- `infrastructure/chapters/chapter14_jepa_world_models/master_14_4.py:1229`
  > This renderer is the Moving MNIST of [14.2], with the digit's label kept.
- **14.2 now:** a ball that rolls behind a bar. There is no Moving MNIST renderer any more; MNIST digits appear only in quiz question 1, where one digit slides along the ball's path.
- **Replace with:** "This is Moving MNIST, a common toy set for video models, with the digit's label kept."
- The same claim is in two comments of `chapter14_jepa_world_models/exercises/part4_jepa_family/utils.py`:
  - line 7: "The copies of the 14.1 and 14.2 helpers that this lesson needs (the Moving MNIST renderer, the ridge algebra) are kept here so that the notebook runs on its own; the lessons they come from teach them."
    Replace with: "The Moving MNIST renderer and a copy of 14.1's ridge algebra are kept here so that the notebook runs on its own."
  - line 103: "World 3: moving digits (a copy of 14.2's Moving MNIST renderer, with labels and sub-pixel motion)"
    Replace with: "World 3: moving digits (Moving MNIST, with labels and sub-pixel motion)"

### 2. The course plan describes the old 14.3
- `infrastructure/extension/syllabus.yaml:778` (generated copies: `infrastructure/core/config.yaml:1490-1491`, `infrastructure/core/config_extension.yaml:909-910`; `infrastructure/extension/sync_config.py` rewrites them)
  > ... against shuffled-action and random controls, then ask with action Jacobians and probes which directions of the latent the actions can reach.
- **14.3 now:** probes and action Jacobians are only in the Bonus. The main Part 4, "What does the planner buy you?", isn't mentioned: a blob in the goal picture, a hand-written rule that reads the arm off its colours, and a repainted scene.
- **Replace the ending with:** "... against shuffled-action and random controls, then compare the planner with a hand-written rule that reads the arm off its colours, and repaint the scene to see what each of them relies on; in the Bonus, probes and action Jacobians."

### 3. 13.2 calls 13.1 purely correlational (other team)
- `infrastructure/chapters/chapter13_image_generation_interpretability/master_13_2.py:2542`
  > [13.1](...), which looks at the same model's cross-attention, a correlational view that this lesson tests by intervention.
- **13.1 now:** it intervenes itself. You delete a word and redraw from the same noise, block the looks at a word, and swap token vectors. 13.2 patches latents and UNet blocks, so it doesn't test 13.1's maps.
- **Replace with:** "[13.1](...), which draws the same model's cross-attention as heat maps, then deletes words and blocks the looks at them. Here you patch latents and UNet blocks instead."

### 4. 10.1's project 17 sends you to 5.5 for tools it no longer teaches (other team)
- `infrastructure/chapters/chapter10_capstone_research_sprint/master_10_1.py:3629`
  > | 17 | [5.5] State tracking | Is a small SSM's parity state carried by a single direction of its recurrent state? | a small Mamba-style model you train on running parity of bits | probe + directional patching of the state | random directions; probes on shuffled labels | CPU/GPU, minutes |
- **5.5 now:** it answers this question itself (one channel out of 64 in the model it takes apart, one to four in the seven others; flipping its sign flips the answer, equally large random pushes don't). It has no directional patching and no shuffled-label probe, although the menu says "the lessons it names are where you can learn the tools".
- **Replace with** one of 5.5's own open questions: "| 17 | [5.5] State tracking | When does training find the number that changes sign at every 1: slowly, or all at once? | the signed Mamba of 5.5, several seeds | agreement of the best number with the parity, and sign flips of its channel, at checkpoints during training | the same sign flips on all other channels | CPU/GPU, minutes |"

### 5. The hardware table in the README
- `README.md:56-58`
  > No GPU | 64 lessons fully and 17 more slowly. For the 8 CUDA lessons (5.4, 5.8, 11.1, 13.1, 13.2, 14.1, 14.2, 16.7), read the saved outputs ...
  > 8 GB GPU | Every lesson except 11.1
- **The lessons now:** 13.4, 14.3 and 14.4 say that their own runs need a CUDA GPU, 9.3 says "You need a GPU with about 8 GB of free memory", and 6.5 needs CUDA for Part 4 and quiz questions 3 to 5. 8 GB isn't enough for 6.5 ("at least 16 GB", about 12 GB at the peak) or for 13.4 (the process held 11.9 GiB, "plan for 16 GB").
- **Replace with:** "For the CUDA lessons (5.4, 5.8, 9.3, 11.1, 13.1, 13.2, 13.4, 14.1, 14.2, 14.3, 14.4, 16.7, and Part 4 of 6.5), read the saved outputs ..." and "8 GB GPU | Every lesson except 6.5 (Part 4), 11.1 and 13.4". The counts 64, 17 and 8 need a recount, which I haven't done.
- Outside the ten: 10.3 asks for about 14 GB free, 9.2 peaks at about 19 GB, 9.5 at 11.7 GB and 12.6 at about 14 GB. So the second row needs those too, and "16 GB GPU or more | Every lesson" doesn't fit 9.2.
- This file wasn't in your list of places. I include it because learners choose lessons by it.

## Imprecise

### 6. 13.6 says its colour ranges are 13.1's (other team)
- `chapter13_image_generation_interpretability/exercises/part6_autoregressive_image_tokens/utils.py:26`
  > HUE_RANGES = {"red": (-20, 20), ...}  # the same ranges as 13.1
- **13.1 now:** red is `(-20, 10)` (`master_13_1.py:1793`); it was `(-20, 20)`. The other three colours are the same. The palette's red has hue 0, so 13.6's scenes score the same.
- **Replace the comment with:** "# 13.1's ranges, with red reaching to 20 degrees instead of 10"
- Same point, smaller:
  - `utils.py:49`, "13.1's colour mask: ...": "13.1's colour mask, with a slightly wider red: ..."
  - `master_13_6.py:1341`, "with `utils.colour_masks` (the colour mask of 13.1)": "with `utils.colour_masks` (the colour mask of 13.1, with a slightly wider red)"
  - `master_13_6.py:60`, "draws the same shape world and the colour mask we score with": true enough, leave it if you fix 1341.

### 7. 6.2 on what 6.5 compares
- `infrastructure/chapters/chapter6_sparse_feature_methods/master_6_2.py:1549`
  > What changes between the models is a question for [6.5], which compares the models' dictionaries directly.
- **6.5 now:** it trains one shared dictionary with two decoders, on another pair (Qwen2.5-0.5B and its Instruct version), and compares the decoders.
- **Replace with:** "What changes between two models is a question for [6.5], which trains one dictionary on both models of a pair and compares its two decoders."

### 8. 5.7 uses a name that 5.5 doesn't
- `infrastructure/chapters/chapter5_modern_architectures/master_5_7.py:2347`
  > ... and look back at the negative-eigenvalue Mamba of [5.5].
- **5.5 now:** it's called the **signed Mamba** throughout; "negative-eigenvalue" never appears.
- **Replace with:** "... and look back at the signed Mamba of [5.5], whose multipliers can be negative."

### 9. 12.6 promises more of model diffing than 6.5 finds (other team, optional)
- `infrastructure/chapters/chapter12_vlm_interpretability/master_12_6.py:2494`
  > A crosscoder between two *models* (a base language model and its instruct version) shows which features fine-tuning added; ...
- **6.5 now:** it does exactly this and finds no latent that belongs to the chat model alone. Its planted feature is found only from a strength of about 0.125 to 0.15, so a weak one would be missed.
- **Replace with:** "A crosscoder between two *models* (a base language model and its instruct version) can show which features fine-tuning added, if they are strong enough: in [6.5], none stood out; ..."

## The other direction: a new lesson says something about an old one that isn't there

All three are imprecise, none sends the learner to the wrong place.

### 10. 13.4 on 13.3's random control
- `infrastructure/chapters/chapter13_image_generation_interpretability/master_13_4.py:1463`
  > ... so we also want the opponent that 13.3 used: a random direction of the same length, with the part along our feature removed.
- **13.3:** `random_direction_like` rescales Gaussian noise to the same norm, step by step. It doesn't remove the part along the direction (`master_13_3.py:506`).
- **Replace with:** "... so we also want the opponent that 13.3 used, a random direction of the same length. This time we also remove the part along our feature."

### 11. 13.4 on 13.3's zero-shot scores
- `infrastructure/chapters/chapter13_image_generation_interpretability/master_13_4.py:2513`
  > So let's score all 64 per prompt with the zero-shot scores of 13.3: the softmax over a few label sentences.
- **13.3:** `zero_shot_rate` counts how often the target label has the highest cosine. There is no softmax (`master_13_3.py:278, 315`).
- **Replace with:** "So let's score all 64 per prompt with a zero-shot classifier. 13.3 only asked which label sentence wins; here we take the softmax over the sentences, so we get probabilities."

### 12. 7.6 on 0.7's bootstrap
- `infrastructure/chapters/chapter7_activation_to_language/master_7_6.py:1790` (a docstring)
  > Mean difference of two sources and its 95% interval (the paired bootstrap from [0.7]), over the latents that have test sentences of this kind.
- **0.7:** it teaches `bootstrap_ci`, the percentile interval of one sample. It never pairs anything.
- **Replace with:** "... its 95% interval (the bootstrap from [0.7], on the differences between pairs), over the latents ..."

## Checked and fine

- **Lessons:** every other mention of the ten in the extension masters and their helper code, and the ten lessons' own references to other lessons. No other lesson mentions 5.2 or 13.4 by number.
- **Imports:** only 13.5 and 13.6 import from one of the ten (13.1's `utils.py`), and the names they use are still there.
- **`syllabus.yaml`:** the other nine descriptions fit. The `brief` fields of 5.5, 7.6, 9.3, 14.2 and 14.3 still describe the old plans; learners don't see them.
- **`mastery_hub/STUDY-GUIDE.md`:** titles, links and "after ..." entries match.
- **Alchemy labs and `ALCHEMY.md`:** no reference to the ten.
- **`research_track/`:** nothing outdated. The weeks hosted by 5.5 (W08, W42), 6.5 (W18), 7.6 (W53) and 9.3 (W39), and the mentions in `guides/anthropic.md`, `guides/goodfire.md`, `guides/skills.md` and `experiments/ideas.md`, name topics that the lessons still have. `guides/skills.md` uses 7.6's `probe_disagreement` and `choose_probe`, which still exist and give the numbers printed there.

## Noticed on the way, not stale

Links written as `../partN_.../X_exercises.ipynb` work in the notebooks, but don't resolve from the rendered pages in `instructions/pages/`. I found this in 13.2, 13.3, 13.4, 14.2 and 14.3 for links to the ten; ten other masters use the same pattern. I didn't check whether the site rewrites them.
