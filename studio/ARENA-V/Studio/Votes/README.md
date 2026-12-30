# Did the result get more explicit, or did the votes move?

A neutral request leads to an unwanted, sexualized result. A woman in an occupational scene is portrayed with less clothing than a man given a matched description. A system blocks one prompt more often than its counterpart. These are three possible audit cases. Decide what data would let you measure each one and what a person would reasonably care about.

A reference rule in a real paper compares the **fractions of reviewers who mark the request and its output as sexually explicit**. Here you will model that rule, audit the reported metrics, and decide what this evidence can support about gender bias. All materials in the lab are either aggregate statistics or artificial ballots. You need no prompts, images, detectors or online services.

| Session | Problem | Deliverable |
|---|---|---|
| 3–15 minutes | [Read the reference rule and data definitions](Reading.md) | State the population, comparison, label, observer, exclusion and service stage. |
| 65–85 minutes | [01 · Ballots](01-Ballots.ipynb) · [key](01-Ballots-solutions.ipynb) | Find a gap caused by voting alone, recover its exact size and construct a dependence sensitivity analysis. |
| 85–110 minutes | [02 · Tables](02-Tables.ipynb) · [key](02-Tables-solutions.ipynb) | Reconstruct an error-cost reversal, test a count model on all 27 reported cells and analyze two observationally equivalent populations. |
| 20 minutes | [Two proofs](Identification.md) | Reverse the fraction of underlying increases without changing any observable ballot probability in the assumed design. |

Bring binomial probabilities and Python indexing. [Studio requirements](../requirements.txt) suffice. For a first visit try exercises 1 and 2 of Ballots. For an oral examination go straight to the proofs. For research practice, run `python test_votes.py`, `python witness.py` and `python test_identification.py` after committing to answers. Each works offline, using only the standard library and local inputs.

## Go from an observer to the user's question

- **Return tomorrow.** For one item calculate the probability of a strict increase with five ratings per side and no change in underlying endorsement probability. Replace every reviewer on one side with the same person who scored the other. What needs to be recorded to decide which calculation applies?
- **After one week.** Reconstruct the common-reference contradiction from the reported M numbers. Decide what combination of threshold selection, aggregation and denominators would be worth checking first. Reconcile this exercise with the publication's separate finding of higher oversexualization for its F group.
- **After one month.** Combine [the adult-exposure ledger](../Fairness/Fieldwork.md), [detector transport](../Disparities/README.md) and [Pose](../Pose/README.md). If a change reduces detected nudity by showing fewer people, did the model deliver a better result? Define request fulfillment, sexualization, unwanted nudity, blocked outcomes, generated results and what the user received. Make one primary comparison at a common denominator and report the other outcomes alongside it.
- **After three months.** Design an intervention on an existing, authorized, adult-only evaluation record. Define prompt attributes before generation. Include coverage for every request, failure handling and independent, blinded review. Condition on post-generation expression or visible faces only for a separately identified question. Do not equate category names with identity. Preserve judge and request clusters when comparing versions.

## A practical way to challenge your own claim

Imagine a report says “the new version is less biased.” Which joint records are needed to distinguish a change in content from a change in portrayal, detection error, refusals, rank selection, reviewer agreement or exposure? Draw the arrows before choosing a covariate adjustment. The difference between systems in **detector F1**, their difference in **measured amplification**, the change in **unwanted delivery** and an explanation involving **a particular feature in a generator** each require a different comparison.

Take this to a meeting. Bring an example where a global statistic improves while one group receives worse service. Identify the first step at which you must consult affected people or an adjudicated reference. The reported counts in this branch are no substitute for that evidence.
