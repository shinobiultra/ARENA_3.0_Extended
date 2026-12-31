# Reading sprint · turn ten papers and debates into tests

**First sitting, 25 minutes.** Start with [05 · A heatmap changed](05-Patching.md). Cover the results and decide which score should notice a head that boosts every name equally. Work the three-logit example. Close the paper. Write a claim with one experimental condition that would make you retract it. The next day, try [the CLIP replay](Replay.md).

For the longer route, use one walk per sitting. The 10 guided readings span 16 primary articles, preprints and research posts. Each is a selective pass through an argument, with an original calculation, a rival and a later transfer question. Use the linked source for the authors’ precise evidence. The timing estimates are planning aids. A full historical or mathematical review will take longer.

## A method for reading quickly

**Triage in six minutes.** Read the title as a testable sentence. Scan the abstract for the strongest verb. Find one result with a denominator and write the estimand in ordinary language. Look at the control caption and the limitation most capable of reversing your decision. If the result would change nothing for your project, keep the citation and stop. If it matters, use the walk.

**One serious pass.** Cover the plotted result, predict an ordering and state why. Reconstruct the axis, baseline, unit and intervention from the methods. Check the figure and record what your prediction missed. Use the appendix only where a missing detail could change a conclusion. A model name, a late correction, an edited answer position or a post-selection rule can be that detail.

**Before citing.** Save the source revision, exact page or heading, population and metric. Label the sentence as an author report, a calculation you reproduced, a result you measured or a hypothesis. Write the strongest contrary observation in the same paper. If a third-party summary and the primary source disagree, preserve the discrepancy until you inspect the definitions.

## Choose a sequence

| Walk | Core source or dispute | What to bring to a meeting |
|---|---|---|
| [01 · Framework](01-Framework.md) | Elhage et al., 2021 | A signed attention write and a consequence of a corrected diagram |
| [02 · Induction](02-Induction.md) | Olsson vs Yin and Steinhardt | Aligned signs and an experiment separating answer accuracy from a positional loss drop |
| [03 · Superposition](03-Superposition.md) | Elhage et al., 2022 | A collision threshold and a perturbation whose feasibility depends on the sensor |
| [04 · IOI](04-IOI.md) | Wang et al. | The difference between average preservation and a damaging subset |
| [05 · Patching](05-Patching.md) | Zhang and Nanda | Two rankings of exactly the same logits |
| [06 · AtP*](06-AtP.md) | Kramár et al. | A missed effect, an exact verification budget and an assumption behind a statistical diagnostic |
| [07 · Abstraction](07-Abstraction.md) | Geiger, Makelov and Wu and colleagues | A counterfactual distinct from the donor label and a ratio that hides poor decision accuracy |
| [08 · Dictionaries](08-SAE.md) | Bricken and Gao and colleagues | A missing denominator, a scale degeneracy and a test on a rare stratum |
| [09 · Tracing](09-Tracing.md) | Ameisen and Merullo and colleagues | A graph edge with its intervention domain, plus a disagreement between feature diagnostics |
| [10 · Faithfulness](10-Faithfulness.md) | Olah and Wrona | An endpoint success, a local failure and a fair comparison at matched cost |

**For adversarial robustness**, take 03 → 05 → 06 → [Replay](Replay.md) → 10. **For fairness and bias**, take 08 → 07 → 05 → 04 → [Fieldwork](../../Fairness/Fieldwork.md). **For a circuit replication**, take 01 → 02 → 04 → 09 → 10. Each path is an alternative way through the same collection.

## Leave a reusable record

Copy these six lines into the [study desk](../../../STUDY.html) notebook. Use the review dates already assigned to an original reading when convenient. Otherwise try the day 2, day 9 and day 30 questions at the end of each walkthrough. One successful return should include a changed example.

- My forecast, confidence and one reason it might fail
- Exact source version, figure, denominator and unit
- Equation or intervention I reconstructed without the text
- Author result, measured result and my interpretation kept separate
- Best alternative and the cheapest decisive test
- Claim I would still defend after that test fails

Award one point for each line you can defend with a concrete example. A reference with no recoverable denominator or control remains a lead for your next reading. A useful failed forecast earns full credit if the revision names the mechanism or assumption you overlooked.

## Evidence and tools

- [Source ledger](sources.csv) gives checked page versions, locators, retrieval date and SHA-256 fingerprints of the downloaded responses. HTML can change independently of the title. PDFs are version-pinned. The ledger short IDs YIN, ATP and WR are local source labels. The remaining IDs match the study desk. Primary texts are linked, not bundled.
- Run `python checks.py 5` from this directory after walk 05, or `python checks.py` for all ten. Only the Python standard library is needed. The script checks the worked arithmetic. It does not rerun authors’ models.
- [Replay](Replay.md) and `python replay.py` use the local pretrained CLIP scores for a new descriptive experiment. Keep the extracted folder structure. No network or GPU is needed for either script.

[Study desk](../../../STUDY.html) · [Theory exam](../../Research/Methods.md) · [Paper-to-project plan](../../Research/Residency.md)
