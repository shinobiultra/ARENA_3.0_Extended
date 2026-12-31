# Do the same photographs fool two systems?

Take the same photograph and score the loss caused by making a misleading word legible. The word is always DOG for a cat and CAT for a dog. How would a large loss in one system change your forecast for another?

1. **Five minutes.** Read the first four paragraphs of [the local design](Design.md). Record the sign you expect for two correlations on new pictures. One is over all photos, the other after subtracting breed means. Give the probability that a test of a small residual correlation will pass.
2. **100–140 minutes.** Open [01 Within](01-Within.ipynb) in the usual CPU environment. Derive a decomposition, write a paired bootstrap, freeze two slopes and test squared loss on disjoint photos. [Key](01-Within-solutions.ipynb).
3. **Ten minutes.** Open **Experiment → Mix populations** in [the study desk](../../STUDY.html). Keep the scores fixed. Look for an aggregate reversal without changing either species' own correlation.
4. **Next meeting.** Defend [the conclusion](Results.md), including the result that missed its cutoff. Compare with [the binary flip question](../Transfer/Results.md). Which quantity is most useful if you can afford to annotate only 100 disagreement cases?

## Audit the join

The original 592 pilot records and 3,077 disjoint additional photos are the test split of Oxford-IIIT Pet. The [data guide](../Pets/Replay.md) gives authors, license, checkpoint revisions and rendering. We use both systems' score **changes** before thresholding. Each photograph is one paired observation. The [roster map](../Research/Lineage.md) records shared data across questions.

Use [the main setup](../requirements.txt). From this directory run the following.

```bash
python ../Pets/integrity.py all
python test_association.py
python association.py
python association.py --confirm
python test_confirmation.py
python mix.py
```

The first analysis prints only the discovery estimates. [Its saved output](discovery.txt) includes the fitted coefficients. The second reports [both panels](full.txt). The separate [check](test_confirmation.py) reconstructs the effects from raw stored logits and checks the reported correlations, deletion ranges, bootstrap and the prediction losses. For random-stream agreement loop over cats then dogs, breeds ascending within species. Complete all 20,000 draws for a breed in archive order before moving on. The analysis uses batches of 1,024 within each breed. Looping over batches first would assign different random draws to the same pictures.

Before opening the extension we added two guards for degenerate inputs. A column constant inside a group must have zero residual even if a weighted sum incurs rounding error. An entirely constant within-group target has zero baseline loss, so its relative improvement is undefined. These changes reproduced the existing pilot printout. [The synthetic and pilot tests](test_association.py) include a scrambled join and a duplicated source.

## A transfer question for your own work

Imagine a new study of refusal in two assistants. You find high correlation across all questions, low correlation inside each topic. How would you tell apart a shared prompt cue, shared judgement criteria, common training sources and a shared internal mechanism? Which unit would you hold out? Which association is relevant to helping a user on their **next question of the same kind**? Return to [the refusal reading route](../Refusal/README.md) with one experiment where those answers differ.
