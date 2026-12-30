# Inference · One lamp, four research claims

A grayscale image shows two lamps. A question identifies one. The team says that changing a visual pathway made the model better. What would you ask to see before believing it?

Use the four investigations in order, or jump to the disputed claim. Each has four implementation exercises, worked arithmetic, checks designed to fail on common mistakes and a harder optional argument. The same small [visual question-answering simulator](lampbench.py) supports the series. The four lamp experiments use synthetic data. Each notebook declares its own sampling model to isolate a particular inference problem.

| Your dispute | Start here | Bring to the next meeting | Key |
|---|---|---|---|
| Can we generalize to future refits? | [01 · Crossed variation](01-Crossed.ipynb) · 65–85 min | A variance derivation and a simulated coverage audit | [Worked](01-Crossed-solutions.ipynb) |
| Could we have found a layer by luck? | [02 · Selection](02-Selection.ipynb) · 55–75 min | The exact search test and an interval on fresh examples | [Worked](02-Selection-solutions.ipynb) |
| Does the rare group have sufficiently similar error rates? | [03 · Rare outcomes](03-Rare.ipynb) · 70–90 min | A justified tolerance, paired interval and recruitment plan | [Worked](03-Rare-solutions.ipynb) |
| Does the patch tell us what changing the camera would do? | [04 · Support](04-Support.ipynb) · 70–90 min | Two observationally identical worlds and a trial design | [Worked](04-Support-solutions.ipynb) |

**Run locally.** Keep this folder together. Use the environment in [Studio requirements](../requirements.txt). Open an exercise from this directory in a fresh Jupyter kernel. Replace each stub, predict the output, then run its checks. Open the corresponding key separately. No downloads, credentials or GPU are needed after installing dependencies.

**25-minute diagnostic.** Try all four [oral cases](Defense.md) now. Spend six minutes per case, including the check. Give yourself one point for the calculation or randomization argument and one for the scope of the conclusion. Use the last minute to choose a lab to revisit. Later, use the day labels for spaced review.

**12-minute transfer.** In [Did the model get better at seeing?](Clinic.md), defend a claim about a radiology report generator. A reduction in false calls comes with a loss of true calls. How would you tell a more cautious writer from a better detector?

## Keep these signs straight

In 01 and 02 an increase in the correct-minus-foil logit margin is good. In 03 and 04 the outcome is error, so a positive change means worse performance. A marginal gain does not imply a label flip. A net change in error can conceal simultaneous new failures and repairs.

- In 01 each column is a new fit. An image row appears under every fit.
- In 02 each column is a candidate site in one fixed model. Each independent image supplies a correlated row of effects.
- In 03 each row records two errors for one independently sampled image family. The power calculation assumes a joint distribution for their flips.
- In 04 each historical image received one camera mode. Some lighting groups have no examples under one of the modes.

**Before transferring to real activations**, name the random variables, the participant or scene being sampled, every frozen choice and the target population. A permutation test can fail under a valid mean-zero null. An exact binomial calculation can fail if several rows describe one source image. A model accessible for arbitrary patches can still leave a natural causal explanation unidentified.

Try applying 01 to [the crossed archive](../../Frontier/Crossed.md), 02 to [vision routing](../Vision/03-Routing.ipynb), 03 to [intersectional comparisons](../Fairness/02-Intersections.ipynb) and 04 to [the badge counterexample](../../Frontier/Support.md). Write one sentence about what has to change before using the same routine.
