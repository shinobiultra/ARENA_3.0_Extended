# Do these answer scores describe the same decision?

**Before seeing any results.** A model is asked to answer A or B. You have the logits of those two options at the first response position. A colleague notices the model often writes a short preamble first. How could both of you report the same accuracy and disagree about which answers are right?

Compare [the eight-image pilot](../Vision/README.md) with the [pre-measurement design](Design.md). Commit predicted order sensitivity, exact format coverage and disagreement before revealing the results. Both worksheets are self-contained after the [Studio install](../requirements.txt). They replay actual model measurements on CPU, offline.

| Investigation | Practice | Evidence to bring |
|---|---|---|
| [01 · Letters](01-Letters.ipynb) · [key](01-Letters-solutions.ipynb) | 60–85 min | The full transition table, missing-format bounds and an image-blind counterexample |
| [02 · Swaps](02-Swaps.ipynb) · [key](02-Swaps-solutions.ipynb) | 75–95 min | Architectural endpoint identities and an argument for when an apparently small change hides strong effects |

**Next meeting.** The [3,077 other photos](Extension.md) give more evidence on choice and format. Read [the raw extension report](extension.txt), [all rates](extension-metrics.csv) and [the breed breakdown](extension-breeds.csv). Count how many apparent disagreements rely on an unobserved token. Then [pair the records with CLIP and SigLIP](../Mixtures/README.md).

### What is on disk?

The same [SmolVLM-256M-Instruct revision](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3) from the pilot. The [common panel guide](Replay.md) gives data attribution, all four studies and optional commands to record new outputs. The shared roster joins by image ID, SHA-256, species, breed and within-breed selection rank. The released arrays describe scores and a narrow greedy path. They do not contain the source images, human judgments or the text of fully generated responses.

- `logits` axes are image, band (blank, wrong, permuted), order (cat first, dog first), site (immediate or after the exact prefix), then letter (A, B). `mass` omits the letter axis and stores their total probability. `top` gives the three unrestricted argmax token IDs along the two-token prefix path. `letters` and `prefix` store token IDs.
- `intervention` indexes the first eight assigned examples per breed on the primary panel. `patched` axes are selected image, cut (0, 12, 30 completed decoder blocks), donor subset (visual positions or their complement), order, site and letter. The extra rows have no swaps.
- Recheck [the primary results](Results.md), [metrics](primary-metrics.csv) and [breed variation](primary-breeds.csv) with the following from this directory. The raw report is saved in [primary.txt](primary.txt).

```bash
python test_analysis.py
python analysis.py primary
python analysis.py extension
python test_extension.py
python integrity.py all
python figures.py
python test_integrity.py
```

**What to take forward.** If the exact parser works but favors a letter, split letter and species scores in the [Order follow-up](../Order/Design.md). If the two positions disagree, reconsider a claim about a monitor, an interruption or [a refusal](../Refusal/README.md) based on the first token alone. The species experiment cannot estimate a refusal rate, demographic effect or safety outcome.
