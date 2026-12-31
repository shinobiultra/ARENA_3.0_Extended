# Thirty papers, fifteen disagreements

Start with [the caption critic](01-Foils.md). Spend three minutes predicting the result from a kitchen-table example. Then read one figure with its answer hidden. The second paper changes a measurement, intervention or test population. Your job is to work out whether the new evidence changes the claim.

The pairings are teaching choices. Some papers challenge the same benchmark directly. Others use different models and can both be right. The anchor for each result is a **specific arXiv PDF version**. Recent work through December 2026 includes preprints whose claims deserve independent testing. Page numbers count physical PDF pages from one. The linked title opens at the first page to inspect in a viewer that supports page fragments.

## Choose a path

| Time | Walk | Question to settle before leaving |
|---:|---|---|
| 27 min | [01 · Foils](01-Foils.md) · ARO and SugarCrepe | Can a caption critic pass without seeing the photo? |
| 28 min | [02 · Shortcut](02-Shortcut.md) · TextSpan and Vi-CD | Can a component contribute zero directly and still be essential? |
| 31 min | [03 · Stickers](03-Stickers.md) · SCAM and typographic circuits | Does a digital overlay predict a photographed failure? |
| 30 min | [04 · Darkness](04-Darkness.md) · ImageNet-C/P and DarkQA | Is the model stable because it always gives the same wrong answer? |
| 30 min | [05 · Spokes](05-Spokes.md) · Diffusion–DINO fusion and SCAC | Which wheel wins when the feature weights are squared? |
| 32 min | [06 · Fork](06-Fork.md) · CHAIR and DO-Bench | What can an always-yes model score on visual perception? |
| 33 min | [07 · Strawberry](07-Strawberry.md) · FCCT and prior override | Which answer is correct when knowledge and the photo disagree? |
| 32 min | [08 · Kettle](08-Kettle.md) · Prompt-to-Prompt and Attend-and-Excite | Can two nouns share one peak and still ace the loss? |
| 33 min | [09 · Cat](09-Cat.md) · FLUX dictionaries and DifFRACT | Where can earlier language effects survive after text attribution falls? |
| 33 min | [10 · Mask](10-Mask.md) · wav2vec 2.0 and HuBERT | Can a bad teacher still supply a useful target? |
| 34 min | [11 · Alarm](11-Alarm.md) · Specialist heads and arbitration | Did the sound disappear, or did the written note change the answer? |
| 33 min | [12 · Clock](12-Clock.md) · DAQA and temporal binding | Does recognizing order imply knowing the onset time? |
| 33 min | [13 · Drawer](13-Drawer.md) · TemporalBench and TimeBlind | When can several fair guesses beat the advertised chance level? |
| 34 min | [14 · Occluder](14-Occluder.md) · V-JEPA and localized surprise | How can 29% of decisions change while accuracy moves three points? |
| 33 min | [15 · Cart](15-Cart.md) · Genie and latent action transfer | What did a small number of target labels buy? |
| 35 min | [Field exam](Practicum.md) · exact CPU experiment | Predict an inverse model’s transfer and test the policy it induces. |

The full route takes **about eight hours of reading** plus the field exam, retrieval and optional studies. Divide it into five sessions of three walks. A quick route is 01 → 07 → 09 → 12 → 14. For a single topic, use one of these paths.

* **Grounding and bias** · 01 → 06 → 07 → 11, then [Disparities](../../Disparities/README.md). Separate evidence sensitivity from changes in the tendency to affirm, abstain or follow an assertion.
* **Visual conflict and ordinary sensor shifts** · 02 → 03 → 04 → 05, then [Vision](../../Vision/README.md) and [Robustness](../../Robustness/README.md). Track the task where reading is essential as well as the one where it distracts.
* **Generative attribution** · 05 → 08 → 09, then [Generation](../../Generation/README.md) and [Features](../../Features/README.md). Challenge a feature label with direct interventions and a preservation endpoint.
* **Speech, binding and time** · 10 → 11 → 12 → 13, then [Signals](../../Signals/README.md). Transfer the same ordered-pair controls between sound and video.
* **World models** · 05 → 13 → 14 → 15 → [field exam](Practicum.md). Distinguish matching a part, tracking it, predicting its motion and controlling it.

For a slower introduction to the intervention vocabulary use [the core reading walks](../Walkthroughs/README.md). For shorter single-paper prompts return to [the reading desk](../README.md).

## Read with one blank card

Write these five lines before opening the article. Fill the first two immediately. After reading, close all tabs before completing the rest.

1. **Forecast.** Which metric will move, by roughly how much and on which subset? Give a confidence between 50% and 95% for a binary direction.
2. **Rival.** What could reproduce the pattern without the proposed mechanism?
3. **Receipt.** Give the article version, table or panel, unit and denominator. For an intervention, specify donor, recipient, hook and what remains live.
4. **Reconstruction.** Derive one number. Identify which values came from the paper and which were invented to test your reasoning.
5. **Next test.** Specify the negative control and a result that would lower your confidence.

At the end of each session score forecasts with $(p-y)^2$ for the event you recorded, where $y$ is 1 if it occurred and 0 otherwise. Record unresolved predictions separately. Fifteen related forecasts are a practice log. They cannot establish that you are well calibrated across the field.

**Retrieval.** Every walk ends with three new tasks. On day 2 derive the result without the table. On day 9 identify the denominator or intervention in the original article. On day 30 transfer the idea to another modality, then explain what broke. Score 0 for missing the claim, 1 for the claim alone, 2 for the claim and arithmetic, and 3 for both plus a discriminating control. Revisit scores below 2 the next day. For an oral exam, have someone swap two similar metrics and ask you to detect the error.

## Verify the record

Use Python 3.12 from this directory. The programs read local files or compute exact toys, use the standard library only and make no network calls.

```bash
python checks.py 03 07 14
python checks.py
python transfer.py
```

[checks.py](checks.py) matches the [30-row ledger](sources.csv) against the guides and verifies selected arithmetic. It checks a cross-entropy derivative numerically, enumerates two different chance models and computes the paired test in walk 14. [transfer.py](transfer.py) fits frequency classifiers and enumerates a simulated intervention under two control conventions. These results have different status from the proposed mini-studies.

**PDF audit.** Each ledger row contains a direct versioned PDF address, exact locator, verification date and SHA-256 digest of the downloaded bytes. For an optional file check, save the PDFs as their version ID plus `.pdf`, for example `2210.01936v3.pdf`. Run `python checks.py 01 --pdf-dir /path/to/your/papers` for one pair or omit `01` for the whole library. A byte mismatch deserves inspection. PDF regeneration or a changed download endpoint can also alter bytes. No PDFs or external media are bundled.

**Study scope.** The short studies are new designs. Their memory suggestions assume sequential inference, short contexts, local authorized weights and selective CPU caching on a 24 GB card. No memory measurements or training runs are implied. Start with one forward pass and log peak allocation before scaling. Use harmless synthetic inputs and keep them local. None of the designs requires personal recordings, sensitive imagery or interaction with deployed systems. Document prompt families, versions, seeds, preprocessing and exclusions. Split by the highest shared source of variation before selecting a head. Keep a separate row for every failed or invalid output.
