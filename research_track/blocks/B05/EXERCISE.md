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

**Try it yourself.** Change the direction to the `x` axis and rerun the comparison. Which columns now agree on all four donors? Explain why that agreement alone would be weaker evidence if you had only tested the correlated donor.
