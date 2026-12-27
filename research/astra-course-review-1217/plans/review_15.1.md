## Three changes before building

1. **Make the shortcut compete on the signature figure.** Always highlighting position −1 scores **100%** on unseen-negator localization. So does a perfect detector. Uniform random scores `slot_tokens / eligible_tokens` (pilot L212). Likewise, given adjective polarity, always flipping scores 100% on unseen negators, versus 50% random. Plot both shortcuts alongside the adapter. Add “not very good” versus “really very good” to separate negation from position. Score negator and decoy discrimination jointly.

2. **Make the stripe earn its causal interpretation.** L151 divides by `h.norm(dim=-1)`. A small pretrained output can manufacture a bright stripe. Plot raw `a·x`, the denominator alone, and the change in signed classification margin when muting each token. Include a frozen baseline projecting onto the mean activation of training negators. GPT-Neo might already supply the detector. A bright write might also receive negligible attention.

3. **Give learners the mystery immediately.** The current opener (master L51–53) spoils the accuracy comparison. The replacement names the shortcut immediately, then spends 105 minutes before investigating the adapter. Instead, show two successful predictions by exercise two. Ask learners to invent the shortest review on which their explanation could fail. Let them run it, then discover the stripe. Move merging and intruder counting later. This meets AUTHORING’s early-phenomenon requirement.

## Remaining methods problems

- **Fatal fallback bug.** L223, `max(agree, 1 - agree)`, evaluates exclusively negated examples. A perfect adjective-polarity reader completely insensitive to negation scores **1.0**. Orient on training data and test balanced matched pairs.
- **Decoys.** L64–65 mixes multi-token negators with mostly single-word intensifiers. Match token count, frequency and context. L421 independently samples each band. Reuse identical review stems. Only eight unseen negators and twelve distinct prefixes per word support generalization.
- **Random controls.** L278 matches B’s norm alone. Match A too and repeat draws. L102 duplicates plain prompts, so L177 can assign identical inputs contradictory shuffled labels. Shuffle unique prompts consistently.
- **Muting.** L302–304 matches token count alone. Match position, write magnitude and attention exposure. L462’s `max(..., 1e-6)` makes negligible or negative gains produce meaningless ratios.
- **Dial.** L326 estimates sentiment from evaluation adjectives. L334 leaves other adapter writes active exclusively for the learned direction. Fit controls on training examples and require identical zero-dose margins.
- **Truncation.** L410 retains tuned biases, embeddings and norms. The promised spectrum-matched random control is absent. Plot plain and decoy accuracy too.
- **Selection.** L266 legitimately selects using training accuracy. Treat this pilot’s inspected OOD set as development data. Reserve fresh words for confirmation. Padding, offsets and projection placement look sound.

**Likeliest disappointment:** excellent accuracy, diffuse or seed-dependent reads. Teach why a rank-one update can exploit distributed pretrained computation without becoming a recognizable negation detector. That could be the better lesson.

*Read-only review. No trial results inspected or runs launched.*