# The refusal research thread

The course at the [pinned 9.1 page](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter9_alignment_interpretability/instructions/pages/01_%5B9.1%5D_Refusal_Directions_and_Representation_Engineering.md) already introduces difference-of-means, control directions and cones. This sequence keeps the most important question open for longer. **Does a large intervention reveal the meaning of the representation, the final action, or a convenient way to change the score?**

**If you have 15 minutes**, take the [three-minute history check](Lineage.md#timeline) and the first three questions in [Six tests of the refusal-direction claim](Descendants.md). You will audit a reversal between two Heretic releases, a visual safety trade-off and a paired speech result. Each answer is hidden until you open it.

## Full route

- [Six paper meetings](Lineage.md) connect the single-direction paper to concept cones, adversarial suffixes, compliance directions, attack evaluation, harmfulness versus refusal, over-refusal, vision and audio. Includes a dedicated reading of the jailbreak literature. Skip disturbing examples in the primary sources if needed. No harmful prompts or live service attacks are required for these investigations.
- [Could a different response mix explain the jailbreak scores?](Evaluation/README.md) Work a 47-minute numerical exam with two automated judges, a shared reference population and a reproducible test for inconsistent measurements.
- [Six follow-up questions](Descendants.md) pair the latest evidence with alternative explanations. The longer route adds [low-resource languages](Descendants.md#languages), [appropriate abstention and fairness](Descendants.md#service) and [sparse features and collateral effects](Descendants.md#features).
- [Which roster did each column use?](Provenance/README.md) Check the original Arditi comparison across preprint and conference editions. Follow with [the timing paper](Provenance/Reasoning.md) and an exact null for grouped reasoning traces.
- [Spellbreaker scorecard](Scorecard.md) compares abliteration, Heretic and the developer's later approach. [Selected table fields](scorecard.csv) are author reports. Read the asterisk before using the numbers.
- [One refusal score, nine releases and a misleading tie](../Research/Threshold.md) gives you 40 minutes to defend a proposed explanation of the Spellbreaker table, audit its counts and design a repeated test of the explanation.
- [R1 · Judgment](01-Judgment.ipynb) · [key](01-Judgment-solutions.ipynb). Test what a single direction means in a known two-stage defer-or-answer system. Bring linear algebra and indexing.
- [R2 · Release](02-Release.ipynb) · [key](02-Release-solutions.ipynb). Reconstruct exact paired possibilities from a public blog. Bring binomial probabilities and a willingness to check the published denominators.
- [R3 · Criterion](03-Criterion.ipynb) · [key](03-Criterion-solutions.ipynb). Test a threshold account, reproduce the arithmetic of a published persona comparison and show which inference still needs joint records.
- [Twelve-minute challenge](Repeats.md). Could uneven numbers of responses per image *actually* overturn the persona comparison in R3? Derive a sharp boundary. Then take the claim to [Fieldwork](../Fairness/Fieldwork.md). For whom was the request useful? Which records measure both protection and access?
- [R4 · Geometry](04-Geometry.ipynb) · [key](04-Geometry-solutions.ipynb) · [guide](Geometry.md). Build a counterexample to a geometric independence claim, diagnose a misleading denominator and test when a finite set of angles can certify a continuous result.
- [R5 · Controls](05-Controls.ipynb) · [key](05-Controls-solutions.ipynb) · [guide](Controls.md). Find a permutation that changes the error bars and leaves the direction intact. Rebuild four controls for a visual analogue on 3,077 CLIP records. Which evidence would you demand from a refusal or jailbreak study?
- [R6 · Scope](06-Scope.ipynb) · [key](06-Scope-solutions.ipynb) · [proof](Scope.md). Can one repeated axis change every direction in an input-output map? Follow a camera through two mixing stages and challenge an inference about preservation in a release.

**Bridge to visual abstention.** [Histories](../Histories/README.md) uses three paired comparisons from Suresh et al. to bound how often the same attempts become refusals under two placements of an instruction. [Visibility](../Visibility/README.md) measures the hidden-versus-visible contrast in two actual assistants. Separate the wording of an instruction, a learned diagnostic, the next letter and the reason a human would assign. Return to this distinction in Review at weeks 40, 42, 47, 51, 53 and 58.

**Source trail.** [The ledger](sources.csv) records the retrieved material and its SHA-256. For arXiv and ACL records marked PDF, the digest covers the paper file reached from the linked page. Abstract and HTML digests describe the retrieved page and may change when a site regenerates its markup. The Heretic README digest covers raw Markdown. For the parity benchmark we retain both the GitHub HTML rendering and [the pinned raw README](https://raw.githubusercontent.com/benthecarman/parity-bench/f0db49a6f3acc81735b24d46426325eec5f7b861/README.md). Check revision dates before comparing tables.

## Oral exam

| When | Closed-book challenge | Minimum evidence |
|---|---|---|
| Tomorrow | Give three meanings of “one direction.” | Separate a large causal intervention, exclusion of other axes and shared geometry. Draw a two-detector counterexample. |
| Day 4 | Distinguish an input attack, a hidden-state intervention, a parameter edit and a decoder change. | Different access, budgets, outcome definitions and collateral controls. |
| Day 10 | Audit the two 16-point-something rates in Spellbreaker. | Compute the possible discordant counts, explain why a parity label cannot imply equivalence, and name the BF16 exceptions. |
| Week 3 | Resolve the apparent conflict between global refusal and task-conditioned over-refusal. | Give different denominators, a crossed benign task and an inversion control. |
| Week 7 | Propose a paired visual-language follow-up. | Include blank input, visual tokens without meaningful content, legibility, text-only comparison, independent scoring, response-site controls and full failure accounting. |

**Research bet.** Under an identical benign task set, does a shift in the answer position explain more of a measured “refusal direction” than a change in the information available to the model? Start with [V4](../Vision/04-Order.ipynb) and [the paired comparison of two assistants](../Order/README.md). Estimate decision margins at the immediate position and the actual response position, then compare them with supervised human adjudication. Include a task where the correct answer is to abstain. A prompt-level refusal marker cannot substitute for either label. Predict which control would kill the claim before choosing a layer.
