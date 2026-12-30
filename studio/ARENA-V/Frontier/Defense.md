# Closed-book defense · The gallery archive

**Oral exam · 20 minutes.** This case is synthetic. No external sources or model runs are needed. Take it after the first two labs. Use a single sheet and record the time when you change your mind. The [examiner’s key](Ruling.md) is in a separate note.

## Minutes 0–5 · Read the claim

A museum has twelve paintings and their twelve catalogue entries. A retrieval system is scored on the twelve correct pairs and twelve mismatches. Mismatches follow a single cycle. Painting $i$ receives text $i-1$ modulo twelve. A higher score means a predicted mismatch. All rows use one scoring function and the same template, with no exclusions.

The museum reports AUC $23/24$, computed over the 144 cross-class comparisons with half-credit ties. It concludes the score cannot possibly be a sum of a painting-only and a text-only term. Treat each score as exact for now.

1. Rule on the mathematical claim. Give a proof, even if you remember the answer.
2. Say whether this establishes that the model recognizes contradictions in the prose.

## Minutes 5–10 · The archivist interrupts

The scoring system actually saves only the nearest integer to a real-valued logit. Ties at half integers never occur. All twelve correct pairs were stored as zero. Eleven mismatches were stored as one. One was stored as zero.

3. Reverse or defend your ruling. Construct explicit component scores if possible. Find the **highest** AUC now achievable by any additive raw score under this rounding on a single cycle of length $n\ge2$.
4. Would recomputing AUC after a common strictly increasing transformation of the *unrounded* values have caused the same problem?

## Minutes 10–15 · Choose the receipt

Another archive contains two disjoint cycles of lengths four and six. It may release one of two diagnostics. No image, caption or model update is available.

- Receipt A gives the exact grand sum of mismatch logits minus match logits, zero.
- Receipt B gives that difference within each cycle from measured logits, +.20 and −.20 respectively. Each logit is measured with unknown error at most .02, with either sign and arbitrary dependence.

5. Pick the more informative receipt before calculating. Is there an additive raw completion? What if the error limit were .025 inclusive? Give a necessary **and sufficient** criterion for arbitrary known error intervals when individual image and caption terms are otherwise unrestricted and each component belongs to only one cycle.

## Minutes 15–20 · Answer the chair

A colleague argues that a good probe on the saved scores proves that the model considered a correct but unreported explanation. You learn that the probe states came from a different prompt and the study selected the layer with the highest score on these same twelve paintings.

6. Give a 60-second response including the strongest inference still defensible, a matched replacement test, what would make you reject your own theory and which observations you would resample. Specify the **one** new data object you would commission first.
7. Record two probabilities before opening the key. How likely is it that your proof of the rounded ceiling is correct? How likely is it that your interval criterion covers boundary equality? Preserve the first answers when correcting them.

Stop here. [Open the examiner’s ruling](Ruling.md)
