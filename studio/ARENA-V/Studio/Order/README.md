# Do both orders agree on the animal?

A model receives a picture and two labels. It should answer A or B. You can measure the logits immediately or force the two tokens spelling “ Answer:” and measure them again. Will putting more probability on the letters make the result more reliable? Would you trust an answer if it survived swapping the label order?

**Write two probabilities.** First, that changing this readout position improves the 500M result by a useful amount. Second, that the smaller model changes in the same direction. Define “useful” before reading [the local design](Design.md). We compared two trained checkpoints. Their size is only one of many possible differences.

| Visit | What to bring |
|---|---|
| 90–115 minutes · [Letters](01-Letters.ipynb) · [key](01-Letters-solutions.ipynb) | Derive the paired condition, test a forecast with a stratified bootstrap, explain an interaction and recover what the first greedy tokens actually said. |
| 20 minutes · [Three letters](Boundary.md) | Compare two format criteria. Find the largest per-logit error radius that still guarantees the percentile decision. Does equality count? |
| 20 minutes · [One offset](Calibration.md) | Turn a global correction into overlapping open intervals. Can even the best correction repair the wrong-word displays? |
| 15 minutes · [Selective answers](Selective.md) | Decide whether agreeing across both orders makes an answer trustworthy under distribution shift. Construct two allocations with identical acceptance. |
| After a week · [Threshold defense](../Research/Threshold.md) | Apply the same reasoning to a claim about a common refusal feature across releases. |

**Open [the results](Results.md) last.** Use a fresh kernel from this directory. The [standard setup](../requirements.txt) is sufficient. Keep the adjacent [Pets](../Pets/README.md) folder. The 500M [measurement array](primary.npz) contains the same prompt layout and aligned photo IDs as the earlier 256M array. The arrays record two logits, their combined probability and on-path token maxima. The larger model did not receive any internal swaps. Replaying a two-token prefix is different from asking a system to write a free-form answer.

## Reproduce the numbers

Run from this directory. These commands use the saved arrays.

```bash
python scoring.py primary
python detail.py
python test_scoring.py
python test_boundary.py
python test_decisions.py
python ../Pets/integrity.py primary
```

See [the numerical output](primary.txt), [additional rates](diagnostics.txt), [all 37 breed deletions](breed-deletion.csv) and [the plotting script](figure.py). Use [the shared replay guide](../Pets/Replay.md) for the Oxford-IIIT Pet attribution, derived-data terms, hashes, assumptions, commands and full-model dependencies. The [large-model recorder](measure.py) checks matching tokenization and image processing against the smaller model on two synthetic processor inputs. Two practice photos are separate from all scored panels.

## Three reading moves

1. **Before class.** Revisit the [SmolVLM paper](https://arxiv.org/abs/2504.05299). Draw the path from image content to a predicted token. Mark which measurement here observes the image processor, which depends on decoding, and which does both.
2. **Tomorrow.** Compare a grouped criterion in [Winoground](https://arxiv.org/abs/2204.03162) with this paired test. Invent a rule that scores half of individual prompts correctly but never gets the pair right. Which scoring rule better reflects a service that sees only one order?
3. **Next month.** Freeze an offset for a new animal task before looking at its evaluation scores. Change the answer alphabet, swap the label text and separate harmless abstention from format failure. A margin that predicts a choice under one interface can give the wrong explanation of a later action.
