# A change of six hundred-thousandths in distortion

Start from [the two earlier maps](Reading.md). One minimizes expected squared distortion on the fitting photos, yet its animal decision is more sensitive to small changes than the simpler orthogonal projection. Can a small increase in average distortion protect the decision?

**Exploratory follow-up.** We knew both endpoints, the earlier radius comparison and the images. We recorded [the choice of intermediate models and scoring rule](Ridge.md) locally before computing their outcomes. This exercise cannot establish performance in an independent cohort. It uses no pixel attacks.

![From zero penalty to a calibrated middle choice, both-display accuracy changes little while its robust counterpart rises from 58.34 to 99.22 percent. The norm of the readout decreases.](ridge.png)

[Full table](ridge.csv) · [Calculation](ridge.py) · [Independent checks](test_ridge.py) · [Figure](ridge_figure.py)

## Reconstruct the curve

With a fixed label contrast $d$, choose a coefficient $a$ satisfying $a^\top d=1$. The unedited vector is $x$, the edited vector is $x-da^\top(x-\mu)$ and the original score is $u^\top x$. The constraint guarantees that the two fitted word means agree. Let $\Sigma$ denote the covariance over the printed displays. The regularized objective is

$$\|d\|^2(a^\top\Sigma a+\lambda\|a\|^2).$$

One term prices expected distortion. The other prices squared worst-case amplification by the removed rank-one map. For this single constraint and dimension greater than one the retained projection has the same operator norm as the removed part. The actual scalar reader after the edit has gradient $v=u-a(d^\top u)$. An animal label can be trusted at every point of an additive embedding ball of radius $r$ if its signed margin is strictly greater than $r\|v\|$. Check both printed displays on every image.

**Why can such a small penalty matter?** Work in an eigenbasis of the covariance. Before rescaling to keep $a^\top d=1$, the coefficient along eigenvector $j$ is $d_j/(\sigma_j+\lambda)$, where $\sigma_j$ is a covariance eigenvalue. In this example the eigenvalues span roughly eight orders of magnitude. Small-variance components are cheap under the fitting cost and can magnify errors. Even a small penalty measured in these units can change their influence. An eigenvalue argument explains the sensitivity. It cannot predict how many animal decisions actually clear the new threshold.

## Keep the denominators

We fitted all maps on 1,776 scenes. Selection used robust both-correct accuracy at .01 on 444 calibration scenes. The chosen value was $.0001$. Here is the comparison on 857 evaluation photos with equal species weight, equal breed weight within species and then equal photo weight. The first column is a **fitting** cost. The next two columns are characteristics of the map and reader. The remaining columns refer to evaluation.

| Penalty | Mean squared distortion | Projection norm | Reader norm | Both correct | Additive ball | Unit cap |
|---|---:|---:|---:|---:|---:|---:|
| Zero | .028245 | 8.72 | 238.84 | 99.05% | 58.34% | 58.42% |
| .0001 | .028306 | 1.29 | 39.85 | 99.48% | 99.22% | 99.22% |
| Orthogonal limit | .031821 | 1.00 | 26.04 | 97.81% | 95.71% | 95.71% |

From the first row to the selected one, empirical distortion rises by .0000610 and robust accuracy rises by 40.89 percentage points. The orthogonal limit minimizes the operator norm but loses to the selected map. A classifier can have a smaller sensitivity and also have more samples near its boundary. The ball contains all points on the unit sphere within the matching chord distance when centers agree. The two tests agree for the selected map to shown precision. Neither proves which perturbations can arise from changing a picture.

My 70% forecast of an interior choice succeeded. So did my even bet on beating the orthogonal limit by half a point and my 75% forecast of a small cap difference. The last condition in [the plan](Ridge.md) was already implied by the endpoints. Exclude it from an honest record of predictions.

## The next measurement

If a committee asks what changed in CLIP, answer that the same score can be computed by changing the reader and its bias while retaining every original image embedding. To argue for a representation mechanism, pose a separate internal intervention and a comparison with that external readout. To argue for an application benefit, choose an outcome that includes reading a sign when asked, ignoring it when appropriate and rejecting incomplete outputs. Use new scenes, actual transformations and independent scoring. A distribution-free radius in feature units alone resolves none of those questions.

After a week, change only the text templates and predict which denominator moves. After a month, derive the necessary and sufficient condition for preserving a threshold decision when the perturbation belongs to an ellipsoid. For errors of the form $Lq$ with $\|q\|\le r$, replace $\|v\|$ by $\|L^\top v\|$. Give an argument for a source of $L$ that avoids testing on the same scenes used to choose the ellipsoid.
