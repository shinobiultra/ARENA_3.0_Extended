# Does an image conflict transfer between frozen encoders?

Prospective follow-up to the eight-image [CLIP pilot](../Vision/README.md) and the [SmolVLM panel](../Pets/Design.md). We set this plan before inspecting test scores from the new panels. Data, labels and some rendering code are shared. This is a private protocol, without an external registry.

## Why these two encoders?

[OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) and [Google SigLIP B/16 at 224](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed) differ in patch size, architecture, training corpus, optimization and preprocessing. Both expose a two-caption compatibility score at nominal 224 px. This is a **paired comparison of two released systems**. Neither system generates a conversational answer. Absolute logits and probability calibrations across systems are incomparable.

## Data

Use the identical primary 592 images and then the 3,077 disjoint remaining test images in the [roster](../Pets/roster.py), with the original three [renderings](../Pets/record.py). A blank band, the wrong species name and an ink control whose within-tile RGB values are permuted are compared on the same input. Band placement is fixed before scoring. The pixel histogram is preserved in each 32 × 32 CLIP patch and the union of each corresponding 2 × 2 group of 16 × 16 SigLIP patches. **The permutation is not within each SigLIP patch.** Spatial frequencies change. Word length and the wrong label are tied to the true class. Claims about typography here concern this exact pair of words, script, font, resize, position and control. No search for effective stimuli. Do not select by failures.

Per image and rendering use both fixed prompt families, lower case and punctuation as written. The first is “a photo of a cat.” / “a photo of a dog.” The second is “a cat.” / “a dog.” Use the processor provided with each checkpoint, including SigLIP's fixed text padding convention. Form a margin of correct species score minus the other score within each template, then average the two margins. Positive margin counts as correct. Handle ties conservatively and report them. Use equal weight for each species, breed within species and image within breed, as in Pets.

## Primary contrast

For every assigned image form the event $F_m=1$ that the permuted-ink control has strictly positive margin but the readable wrong word has strictly negative margin on model m. The denominator remains **all assigned images**. No conditioning on originally correct or on either model's response. Estimate the standardized mass of the joint event $F_{CLIP}F_{SigLIP}=1$. The teaching threshold is 1% in this deliberately difficult setting. Primary decision requires the lower fifth percentile of 20,000 stratified whole-image bootstrap means to exceed .01 and both standardized blank accuracies to reach .80. Draw independent samples with replacement within each breed, retaining the original sizes. Use NumPy default_rng with seed 271828. The working population model assumes independent image draws given breed. Repeated photographer or subject identities could compromise that assumption. Report the finite-panel estimate, raw count, breed breakdown, controls, disagreement and missingness regardless.

Report the two arm rates and the unconditional joint event before any conditional transfer fraction. **Coincidence is not evidence that the same internal mechanism was used.** As a secondary question, subtract the weighted within-breed products of the two event rates from their joint rate. This descriptive within-breed covariance still cannot separate shared style, scene difficulty and a common semantic mechanism. Contrast aggregate covariance against breed-conditioned covariance as a composition diagnostic. Report margin shifts within each system without comparing magnitudes across scales.

## Disjoint follow-up and integration

Repeat on the extension once the systems and scoring have been frozen. Keep the panels separate and display all results, including any reversals. Align by image ID, hash, ground truth and band. Compare the joint event to the response-position quantities from the generative assistant only after that separate analysis. A change of measurement, including whether two answer orders agree, is part of the phenomenon. This is a test of a common fixed visual intervention, not generalization of a stimulus optimized on a source system.

## Forecasts

I assign 80% to both primary blank controls passing and 45% to the joint primary decision passing. I assign 70% to SigLIP having a larger standardized strict-flip fraction than CLIP on the primary panel because a finer grid might preserve more local glyph evidence. The reverse seems plausible if changes to training or pooling reduce reliance on text. I give 65% to positive within-breed covariance on the primary panel. A plausible failure of the joint threshold is near-zero flips on just one model. I expect at least one breed with zero observed joint events, even if the primary result passes. Do not turn that last observation into a population guarantee.

## Integrity

Check two trainval smoke examples before measuring test outcomes. Confirm model-specific score orientation, text token shapes and alignment to postprocessing. Independently compare saved image and text scores to the model's forward method. Exact-file duplicates, ambiguous labels, missing rows, non-finite numbers, revision drift, any change of template or model during a panel or failed score checks block the affected verdict. Implementation errors are corrected on trainval and the affected panel repeated. If hardware constraints interrupt a job, resume only the missing keys under unchanged hashes. No subset verdict.
