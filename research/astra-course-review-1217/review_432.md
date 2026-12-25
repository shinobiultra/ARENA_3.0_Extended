# 8.5 Causal Scrubbing — 8.5/10

**Merge after named small fixes.** The rebuild is a substantial improvement. The learner now discovers a mechanism, makes competing predictions, and performs an intervention that distinguishes them. This is much closer to original ARENA.

## The signature figure

**Genuine woah, although it needs a little help to stand alone.** I inspected all 14 PNGs. `find_and_choose.png` is the right signature figure. The orange arrow going left, blue going down and red crossing the tie line make three qualitatively different failures immediately visible.

One important correction to your description. Both axes measure **attention**. The vertical axis is right minus wrong attention. The corresponding logit preferences are +5.54 and −4.68 (`master_8_5.py:2649–2650,2711–2727`).

I'd put two attention strips directly above the plane, showing the **identical prompt** before and after the swap, with B and C highlighted. The existing `tie_removals.png` omits the most spectacular intervention. Seeing the blue square jump between tokens without changing the prompt would make the figure understandable in seconds.

## Earlier findings

Line references below use `M` for `master_8_5.py` and `T` for the section's `tests.py`.

| Finding | Verdict | Evidence |
|---|---|---|
| Broken conditional sampler | **Fixed** | M:1788–1795, T:296–320. CPU replay found 2,560/2,560 and 2,496/2,496 correctly repeated donors. |
| Almost no genuine ambiguity | **Fixed** | M:244–252,463–489,2614–2617. 128 token sets, both orders and endings, targeted swaps and controls. |
| Moving normalization | **Fixed** | M:3051–3085. Raw loss improves 8.28→7.96, own-scale recovery falls .537→.505, common-scale recovery rises to .566. |
| Compliant solution crashes | **Partly fixed** | M:2008–2015,2207–2212, T:355–365. `refined+` is mandatory now, but two undocumented variables remain required. |
| Confounded Q3 and incorrect position explanation | **Fixed** | M:3351–3366,3499–3512,3177–3188. The new quiz explicitly tests joint swapping. The position explanation matches the curve and labels its conjecture. |

## Must fix before merge

1. **A correct learner solution still crashes.** I passed `test_refined_results` with all nine correct entries, then executed the generated notebook's `finalists` construction. `NameError: name 'refined' is not defined`. Both `refined` and `refined_plus` are defined only inside the hidden solution. Supply those bindings or explicitly require and test them. M:2025–2044,2207–2212.

2. **The test rejects the documented donor.** M:2523 specifies the next batch row. M:2549 and T:424 implement the previous row. I ran the literal `roll(-1)` implementation and it failed. Align the instructions and oracle.

3. **Strengthen the learner tests.** These incorrect implementations passed my CPU mutations:
   - T:388–404 accepts reusing the query donor for the same sender's keys. On the actual model this changes Q3 from **−0.220 (b) to +0.353 (c)**.
   - T:240–278 accepts bypassing `claimed_input` and ignoring all position restrictions. Textbook and unrestricted logits become identical.
   - T:172–187 accepts hardcoding both parity features. The deliberately wrong control then recovers 1.00 instead of .037.
   - T:110–113 accepts unsigned tie-breaks. M:2644–2673 has no test for the signature figure's arithmetic.

4. **Move the no-A control into the body.** The shortcut is “find X, read two later.” The repository's own oracle demonstrates its perfect score (`test_lesson_8_5_causal_scrubbing_oracles.py:69–92`). Reveal the .06 result alongside the main experiment. Promote the excellent conflicting single-A experiment at M:3691–3722 into a recalibrated replacement Q4.

5. **Narrow the mechanistic claims.** M:2368–2373,2743–2747,3490–3491. The directional swap defeats pure volume and demonstrates that 0.4 carries usable discriminating information. A distributed context-similarity bonus combined with 0.7's token match survives. Neither a dedicated tie-breaking operation nor additive attribution shares are established.

   My independent CPU probes strengthen the result. Swapping **only B/C keys of 1.4 and 1.10** gives −4.58 logits. Swapping everywhere except B/C gives +5.52. Preserving each original message norm still gives −4.44. The filler and swap perturbations themselves have different mean norms, 1.16 versus 2.14.

## Optional, but exceptionally worthwhile

**Test the position-21 conjecture** (M:3186–3188). I ran five CPU resamples on the 64 prompts, using seed 850. Giving the query and corresponding stripe key the same random predecessor produced:

| Donors | Position 21 | Positions 22–24 |
|---|---:|---:|
| Independent | 6.45 | 7.79 |
| Shared predecessor | 6.45 | 4.89 |
| Shuffled predecessor | 6.45 | 7.80 |

This supports context agreement as the explanation and makes an excellent second surprise. Also deduplicate donor forwards at M:2422.

## Quiz and verification

Saved outputs (`8.5_Causal_Scrubbing_solutions.ipynb:4461–4482`) confirm **c/e/b/a/d** from .471, .86, −.22, .06 and .633. Exact-only scoring passes R7. Best constant earns **3/13 = 23.1%**. No earlier lesson prose directly reveals an answer. Q2 is strongly cued, appropriately. The answer cell precedes the key.

**Ran:** 35 focused oracle tests, quiz checks, preservation audit (500 files, zero blockers), mutations, cached-model CPU probes and independent quiz reproductions. **Inspected:** master, generated page, both notebooks and every PNG. No edits, GPU work or fresh-kernel notebook build.