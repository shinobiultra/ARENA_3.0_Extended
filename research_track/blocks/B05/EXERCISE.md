# Can a direction patch invent a circuit effect?

The W23 toy circuit reads `x` from a two-coordinate state `(x, z)`. Its output at the recipient `(1, 1)` is 1. Each intervention uses a donor state. A full swap replaces the whole state. A coordinate swap replaces `x` and leaves `z` in place. A direction swap moves the recipient only along the line `(1, 1)`, by projecting the donor-minus-recipient difference onto that line. [W23 toy circuit](practice.py)

In this section you will:

- implement all three interventions and report signed output shifts;
- compare a correlated donor, a donor that changes only the unused coordinate, and a self-swap control.

## Exercise — compare three swaps on the same donors

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

**Make a prediction first:** after replacing only the donor's unused coordinate, from `(1, 1)` to `(1, −1)`, which of the three swaps changes the circuit output?

Implement `solve(base, donors, direction)` in [exercise.py](exercise.py). `base` and `direction` each have shape `(2,)`, and `donors` is an `(n, 2)` array. The direction is nonzero and may have any length. Return an `(n, 3)` array whose columns give the full-donor, `x`-only, and direction-patch shifts. Subtract the same original output from all three conditions. Keep the inputs unchanged.

Run from the repository root with NumPy on CPU. The checks run in a few seconds.

```bash
python -m research_track.blocks.B05.exercise
python -m pytest -q research_track/blocks/B05/test_exercise.py
```

The learner test runs after you implement `solve`. You can run `python -m research_track.blocks.B05.exercise --solution` to print the worked comparison.

<details>
<summary>Hint</summary>

With recipient `b`, donor `s` and direction `v`, use `b + v * ((s − b) @ v) / (v @ v)`. Read `x` from the patched state and subtract the recipient's `x`. The denominator makes the patch invariant to the length of `v`.

</details>

<details>
<summary>Solution</summary>

```python
def solve(base, donors, direction):
    delta = donors - base
    fractions = (delta @ direction) / (direction @ direction)
    patched = base + fractions[:, None] * direction
    baseline = base[0]
    return np.column_stack((donors[:, 0] - baseline, delta[:, 0], patched[:, 0] - baseline))
```

| Donor `(x, z)` | Full donor | `x` only | Direction |
|---|---:|---:|---:|
| `(-1, -1)` | −2 | −2 | −2 |
| `(1, -1)` | 0 | 0 | −1 |
| `(3, -1)` | +2 | +2 | 0 |
| `(1, 1)` | 0 | 0 | 0 |

</details>

<details>
<summary>Help - how should I interpret this?</summary>

On the correlated donor, all three routes agree. When only `z` changes, projecting onto `(1, 1)` creates a change in `x` and moves the output. The full-donor intervention shows that the original model ignores that donor change. Conversely, `(3, -1)` changes `x`, but the two coordinates cancel in the projection. The self-swap checks that a zero input difference produces zero shift. Together these controls show how a patch can introduce an effect or miss one in a circuit whose true readout is known.

</details>

**Try it yourself.** Suppose a picture generator fails to draw the two objects you asked for. A second seed gets the same prompt right. You can copy the successful run’s text-to-image attention messages into the failing run. You rescue some pictures by patching steps 1–8 of 40. If you keep patching all the way to step 40, must you keep those wins? Sketch two possible outcomes before looking.

<details>
<summary>Open the counts and work out how many wins disappeared</summary>

[Images Talk Back, Table 30 and Appendix F.1](https://arxiv.org/html/2610.13941v3#A6.T30) restarts the failed run on the same 400 selected pairs across SD3.5M and FLUX. The authors count which **final pictures** pass.

| Message | Message source | Strength | Steps | Rescues |
|---|---|---:|---|---:|
| Text → image | Successful | 1 | 1–8 | 151 (37.8%) |
| Text → image | Successful | 1 | 1–40 | 74 (18.5%) |
| Image → text | Successful | 1 | 1–40 | 270 (67.5%) |
| Image → text | Successful | ½ | 1–40 | 207 (51.8%) |
| Image → text | Random control | ½ | 1–40 | 5 (1.3%) |

Which row should you compare to the random-message control? Draw a two-by-two table for the first two rows. What is the smallest possible number of early wins that turned into losses? The largest? Can the longer patch rescue any new cases?

</details>

<details>
<summary>Check the bounds and propose a way to rescue the rescues</summary>

Compare 5 with 207 to hold strength fixed. An early win means the final picture passed after patching only steps 1–8. Let b be the number rescued by both schedules. Then **151 − b** worked only with the short patch and **74 − b** only with the long one. Since b can be anything from 0 to 74, between **77 and 151** early wins disappeared. At least 77/151, about 51%. The net drop is exactly 77/400, or 19.25 percentage points. You need paired outcomes to say which pictures changed.

Could the donor put its red cup on the left when the recipient needs it on the right? From the repository root run `python -m research_track.labs.w23_transplants`. Predict which signs flip when the donor’s two queries trade places. Then reverse the recipient instead. In the first row the four unnormalized weights at the left site are 1, 1, 3 and ⅓. The text contribution is (3 − ⅓)/(2 + 3 + ⅓) = ½. Dropping the image keys would give 0.8. The last row shows how trusting the recipient can hurt.

**Forecast, 65% confidence.** Recomputing the late messages will recover at least half the net drop relative to direct transplantation. On this panel that would take **113 or more** rescues, a net gain of 39. They could include entirely new wins. This is a proposed test. The two-site example uses synthetic numbers.

Keep copying the donor’s already pooled messages for steps 1–8. For steps 9–40 let each recipient image query read the donor text keys and values. Keep the recipient image keys in the **joint** softmax denominator. Replace only the text contribution, leaving the image contribution from the recipient’s own attention intact. Compare against both original schedules, a spatial shuffle of the donor messages and a late self-swap. Using the current recipient’s own keys and values should reproduce the early-only run. Hold prompt, recipient noise, donor, blocks, timesteps and strength fixed within each comparison. Report paired changes by model and bootstrap whole prompt families within each model. Check whether the benefit concentrates where layouts disagree. A general benefit could also come from changing message scale.

</details>

<details>
<summary>Can fixed offsets improve an OCR reward?</summary>

Try a second prediction. If you can add a fixed offset, does the way you **estimate** it matter? [Meral et al., Tables 1 and S5](https://arxiv.org/html/2611.26627v1#S3.T1) report 21.5% of the post-training OCR reward gain recovered by mean activation differences, 94.4% by fitting offsets to the target’s velocity, and 97.0% by rank-2 LoRA. On 1,018 prompts with one seed, the RL-tuned SD3.5-M gained 0.344 mean OCR reward over the frozen base. Divide each method’s gain over that base by the RL gain using unrounded numbers. None of these shares tells you how many images were spelled correctly.

The fitted offsets and LoRA each use 288,768 trainable parameters. Fitted minus LoRA is −0.009 in raw reward units, with a paired 95% interval of [−0.022, +0.003]. What difference would you agree to overlook **before** calling them equivalent? The offsets are shared across prompts and tokens. “Constant” allows a different offset for each block, stream, guidance pass and timestep bin. Compare that with using just one direction for every prompt in a language model.

The paper also studies [swapping attention components](https://arxiv.org/html/2611.26627v1#S5.F9) across models at the same noisy state. The proposal above asks if the idea transfers between **seeds** whose layouts can differ.

</details>
