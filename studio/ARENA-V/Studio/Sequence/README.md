# Sequence · Which part of the stream mattered?

A model hears a bell and answers a question about an earlier frame. It fails on half the hard clips. Is the frame gone, did the model ignore the sound, or did the two sensors disagree about time? By the fourth lab you can build all three failures and distinguish them with a small intervention.

**Start here after [Zero](../Zero/README.md).** You need tensor indexing, a linear layer, vector–Jacobian products and a basic understanding of softmax. For practice revisit [Backward](../Zero/02-Backward.ipynb) and [Attention](../Zero/05-Attention.ipynb). The four labs run independently with [the Studio environment](../requirements.txt), one CPU thread and no downloads. Open an exercise, fill each function, then run its check. Keep its solution closed until you have a prediction or a failed attempt. All plots are generated locally.

| Lab | Predict before looking | Deliverable | Worked version |
|---|---|---|---|
| [01 · Selective memory](01-Selective.ipynb) · 50 min | Does one zero read destroy the past? | Parallel affine scan, a hand-derived backward for five inputs and a pulse experiment | [Key](01-Selective-solutions.ipynb) |
| [02 · Gated delta memory](02-Delta.ipynb) · 45 min | Can a zero-valued write reverse an earlier effect? | Matrix memory, exact signed influence and its crossing point | [Key](02-Delta-solutions.ipynb) |
| [03 · Expert routing](03-Routing.ipynb) · 55 min | Can an unchanged total hide a strong routing effect? | Four-run decomposition, gate replay and a capacity audit | [Key](03-Routing-solutions.ipynb) |
| [04 · Synchrony](04-Synchrony.ipynb) · 70 min | Which timing failure looks like memory loss? | A trained decision layer, a crossed intervention and a paired uncertainty estimate | [Key](04-Synchrony-solutions.ipynb) |

**Short route** · Allow about 20 minutes for each of the first three labs' first two exercises. Then work through 04. **Full route** · Allow about four hours plus [a paper discussion](SEMINAR.md). The times are planning estimates.

## What counts as evidence?

| Observation | Cheap rival | Discriminating check |
|---|---|---|
| A hidden signal disappeared | Temporary read suppression | Inject a random sign, replay identical later frames and read again |
| Key and query have positive similarity | An intervening write changed the retrieved direction | Transport the query backward and perturb one stored value |
| The expert changed | Mixing weights or expert inputs moved too | Cross expert values with gates and force old supports at new logits |
| A multimodal answer is correct | One sensor was redundant in training | Hold frames fixed and reverse the instruction on conflict clips |

These are synthetic mechanism tests. The selective scan omits a full Mamba block. The delta trace freezes the controls. The router uses linear experts and a separately specified capacity rule. The capstone fits a five-parameter readout to symbolic sensor arrays. None of the observed rates estimate failures in a deployed model.

**Exit exam** · Bring one figure, one equation, one exact counterexample and one possible measurement failure. You pass when a partner can use your evidence to distinguish two mechanisms that originally had the same score. For the next experiment choose a related design in [the Methods atlas](../Atlas/Methods.csv), especially 5.2, 5.3, 5.4, 5.7 or 8.1.
