### The three changes that matter most

1. **Make five features beat five bins.** Plan L14’s rectangle is largely algebra. Every neuron and SAE feature also contributes an outer product. Contiguous, aligned steps would be interesting, but separability is guaranteed. I calculated that five equal-width start-year bins, each predicting its mean write, explain **64.1%** of the ideal double-centred triangle without any model internals. Fit those means on CHOOSE and plot their SCORE performance alongside features, neurons and SVD. Perfect reconstruction scores 1, a constant write scores 0, and randomly permuting the true rows scores −1 in expectation.

2. **Make the learner predict the hole before seeing the switch.** Show one decoder’s write. Ask which start years will lose probability on later endings, and have learners sketch their prediction before computing the encoder prediction and intervening. Pilot L255, `predicted = -(cut / run["cache"]["ln_final.hook_scale"]) @ W_Y`, projects the very vector being subtracted. Even arbitrary directions can achieve high correlation through residual addition alone. Measure actual changes in greater-than probability, as the existing master L2791–2796 does. Compare against the same decoder with its activation profile shuffled across years.

3. **Fix the linear baseline before interpreting the trial.** L318 fits `(v - x_mean) @ matrix + y_mean`, but L330 evaluates `c[...] @ matrix`. The omitted intercept survives double centring because L135 divides by a prompt-dependent LayerNorm scale. Reuse the affine predictor. Even a winning ridge baseline establishes linear predictability, insufficient evidence that MLP 10 merely passes information through.

### Remaining problems

- **Tokenisation and splits.** L77 checks positions correctly for the base prompts. L122’s `.any(0)` permits template composition to vary by year, creating spurious interactions. Use common natural support and plot missing years explicitly. L264 compresses gaps. The two scoring templates reuse the same years and sentence frame. Reserve a genuinely different frame.
- **Selection.** L159’s `share` rewards large projections and ignores redundancy. Greedily maximise incremental CHOOSE R² for both dictionaries. SVD is a scoring-data oracle, never a competing learned method.
- **Random controls.** L177 matches count alone. Match firing frequency and contribution norm. L240 deliberately minimises year projection, making the norm-, position- and activation-matched cut unusually easy to beat.
- **Switch controls.** L220’s `features["acts"]` already includes final LayerNorm scaling. Use raw activations. Compare individual heads against 9.1, instead of summing eleven (L223). Keep the decoder-only and pulled-back SAE rivals. Match SAE width, training and measured sparsity.
- **Fragility.** L195’s half-maximum criterion accepts ramps and singletons. L199 crashes on silent held-out features.
- **Likeliest disappointment.** Broad overlapping ramps reconstruct the triangle, while weights poorly predict firing. Teach the distinction between explaining a write and predicting its occurrence. That discovery is stronger than nineteen training runs.

Read-only review. I checked the ideal-grid baseline independently and did not inspect trial results.