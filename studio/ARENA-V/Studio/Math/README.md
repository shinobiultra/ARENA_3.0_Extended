# Math · Can you predict the experiment?

[Worked returns for all 26 review topics](Returns.md) · Each has three closed-book problems with a numerical check.

**Take six minutes after [Zero 00](../Zero/00-Triage.ipynb).** Cover the answers. Spend two minutes on each picture. Write a number, a reason and one assumption you would defend at a whiteboard. Start with the first question you cannot answer confidently.

![Three problems. A point built from two nonorthogonal unit vectors, a tangent forecast for a finite edit, and a caption that sometimes copies an image verdict.](diagnostic.png)

## 1 · What is the coefficient?

The directions are u = (1,0) and v = (.8,.6). The state is h = (1.8,.6). Find the texture coefficient in h = a u + b v. Compute the dot product u · h. Which linear reader recovers a while ignoring v?

<details><summary>Check the numbers</summary>

The second coordinate forces b = 1. Substitution gives a = 1, but u · h = 1.8. The reader (1, −4/3) gives one on u and zero on v. The two unit vectors point partly the same way. Their dot products mix contributions.

**Route.** If the distinction was new, complete [01 · Bases](01-Bases.ipynb). Otherwise run the setup, build the reader in §2 and jump to the cosine search in §4. Add §3 for cutoff practice using that reader. A cosine can look surprising until you count the search.

</details>

## 2 · Which sign survives the full edit?

A local approximation to the change in a caption score has positive slope at zero. Try the exact response 0.5t − 0.8t². Does the complete donor edit at t = 1 help? Where is the best step on the interval from zero to one?

<details><summary>Check the slope and the value separately</summary>

The initial derivative is +0.5. The final change is −0.3. The derivative crosses zero at 0.3125, where the improvement peaks. The response itself crosses zero again at 0.625. These two thresholds answer different questions.

**Route.** If you conflated them, take [02 · Curvature](02-Curvature.ipynb) from the start. Otherwise derive the hand Hessian product before running the automatic one. The notebook adds a smooth nonlinear branch, so its numbers change.

</details>

## 3 · Why can a more accurate caption add less evidence?

An image detector is right 90% of the time. A separate catalog signal is right 80% of the time. An independent coin selects the image verdict 75% of the time and the catalog otherwise. The caption copies the selected signal. What is the caption's accuracy? If the caption disagrees with the image verdict, which branch generated it? What happens to the caption's additional information when copying reaches 100%?

<details><summary>Check the channel</summary>

Caption accuracy is .75 × .90 + .25 × .80 = .875. Disagreement reveals that the separate signal was used. At complete copying the caption is 90% accurate but adds zero information given the image verdict. Marginal reliability and incremental evidence have separated.

**Route.** Try [03 · Information](03-Information.ipynb) to quantify exactly what an independence assumption costs. For a quick check, run the setup and §§1–2, then predict the endpoint in §4. For a challenge, prove monotonicity by coupling two different copy rates.

</details>

## Three routes through the notebooks

| Session | Theoretical core | Minimum artifact | Worked version |
|---|---|---|---|
| [01 · Bases](01-Bases.ipynb) · 55–75 min | Least squares, QR, SVD, dual readers, cutoff conditioning and random directions | A reconstruction-versus-coefficient error table and a search-aware cosine calculation | [Key](01-Bases-solutions.ipynb) |
| [02 · Curvature](02-Curvature.ipynb) · 55–75 min | Differential, pushforward, pullback, Hessian products, finite-step error bounds | An analytically predicted sign failure and a dose-response plot | [Key](02-Curvature-solutions.ipynb) |
| [03 · Information](03-Information.ipynb) · 55–75 min | Conditioning, projection, log scores, KL divergence and conditional information | Eight exact masses and an audit of two conflicting fusion rules | [Key](03-Information-solutions.ipynb) |

**Already comfortable?** Try the [oral exam](Oral.md) before the notebooks. Choose the problem whose explanation you could not give without symbols. The full route takes roughly three hours. Each exercise is designed to be small enough to debug on CPU. Keep the exercise and key in separate kernels. Use the [Studio environment](../requirements.txt). The links to papers and documentation are optional.

**Carry the idea forward.** Use the reader from 01 to question a sparse feature label in [Features](../Features/README.md). Use 02 to distinguish a tiny gradient from genuine insensitivity in [Robustness](../Robustness/README.md). Use 03 to design a paired [Vision](../Vision/README.md) baseline with and without OCR. For sampling uncertainty and site selection continue to [Inference](../Inference/README.md).

## Bonus puzzle · Can the dictionary-matching example exist?

[Reading X37](../Reading/X.csv) asks whether matching dictionary latents greedily maximizes total cosine similarity. Try a two-column table with rows (.94,.82) and (.82,0). All four entries are legal cosines individually. Can four unit vectors realize them jointly? Think about the angle between the two column vectors.

<details><summary>Derive a feasibility interval</summary>

If a row vector r has dot products u and v with column vectors p and q, split p and q into their projections on r and perpendicular residuals. Write c = p · q. Then Cauchy–Schwarz gives

$$|c-uv| \leq \sqrt{(1-u^2)(1-v^2)}.$$

The first row forces c ≥ .575524, the second c ≤ .572364. No solution exists. Replacing .94 by .93 permits c = .56, while the greedy score still loses to .82 + .82. When the rows have no other constraints, any c in the intersection works. Put the columns in a plane, solve the two linear equations per row there, then use a third direction for the remaining length. Try [cosines.py](cosines.py) on the two examples and explain how coincident or opposite columns are handled.

</details>
