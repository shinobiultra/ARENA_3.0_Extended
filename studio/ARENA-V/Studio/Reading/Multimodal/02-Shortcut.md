# 02 · The silent MLP and the loud attention head

**0–4 min · Predict.** A classifier calls an image a sailboat. The final attention head directly promotes “sailboat”. A middle-layer MLP has zero direct projection onto that answer. Which would you remove to test whether a sail was identified? Sketch a path connecting them before you open either article.

**A · Gandelsman et al.** [Interpreting CLIP's Image Representation via Text-Based Decomposition](https://arxiv.org/pdf/2310.05916v4#page=4)<br>
2310.05916v4 · p. 4 Equation 4 and Table 1, p. 6 Algorithm 1

**B · Żukowska et al.** [Seeing Through Circuits: Faithful Mechanistic Interpretability for Vision Transformers](https://arxiv.org/pdf/2604.14477v1#page=9)<br>
2604.14477v1 · pp. 9–10 §§4.1–4.2 and Figure 4

## 4–12 min · What exactly disappeared?

A unrolls the residual stream in Equation 4. In the simplified linear readout, the final class representation consists of the projected initial class state plus the projected writes of the attention and MLP blocks. Read the sentence immediately following the equation. It explicitly brackets indirect effects. Cover Table 1’s right column. Suppose you replaced each MLP’s *direct contribution* with its validation-set average, keeping subsequent blocks’ already computed outputs. Predict how damaging that would be.

For ViT-B/16 the table gives 70.22% baseline and 67.04% with direct MLP terms mean-replaced. For ViT-L/14, 75.25% and 74.12%. Those changes of 3.18 and 1.13 points describe a particular readout surgery. Rerunning the model with MLPs removed would also change the inputs to downstream blocks. The table cannot tell you that second result.

At Algorithm 1 write one sentence explaining TextSpan. It selects descriptions whose directions capture large variation in a head’s contributions, progressively removing directions already used. A coherent description can indicate what the head writes. Identifying which upstream transformations allow that write requires another experiment.

## 12–20 min · Make the discrepancy exact

Construct a two-dimensional residual state. An MLP writes (2,0), a head reads the first coordinate and writes (0,3x₁), and the class logit reads the second coordinate. All other terms are zero.

1. Direct MLP contribution to the class logit is zero. Direct head contribution is six.
2. Remove the MLP contribution **after caching the head**. The second coordinate remains six.
3. Remove the MLP and recompute the head. The logit becomes zero.
4. Insert the clean first coordinate only into the downstream head’s read. The logit returns to six.

Now rotate both coordinates and the readout consistently. Can a single physical neuron still carry the same interpretation? The path can remain functionally identical after changing coordinates. For a real CLIP model, preserve the unnormalized projected vector and explicitly track final normalization. A cosine score can change when a direction perpendicular to the class vector changes only the denominator.

## 20–28 min · Read the circuit claim as an experimental contract

B uses directed residual-stream edges between attention heads and MLPs. In §4.1 underline the evaluation setup before reading Figure 4. The figure evaluates target-class performance with a linear probe across fractions of retained edges in supervised ViT-B and OpenCLIP. The authors report roughly tenfold sparser circuits at comparable accuracy than their strongest baseline. That answers a different question from accounting for a final embedding. The models, classifiers and metrics are not interchangeable. In particular, consider a graph that always predicts the target class. Which panel or additional population must you inspect before trusting its reported target accuracy?

**Local mini-study.** On CLIP ViT-B/32 use 48 simple scenes with sails and 48 matched distractors, including triangular signs and tents. Save a late head’s projected write and a candidate MLP output. Measure direct subtraction, live mean replacement and edge-restricted restoration with the same donor and label contrast. Restrict the restoration to a documented destination such as the head’s value input. Include a random edge matched in layer and norm. Report target recall, false positives and continuous margin changes on withheld objects. Cache one block at a time under 24 GB. A single restoration can work because the patch supplies information the destination could not normally read. Test the reverse intervention and new views before calling the edge necessary.

**Return.** Day 2, recover the six-unit paradox without notes. Day 9, identify the exact readout in each figure. Day 30, construct an audio model whose classifier ignores an upstream speech feature directly but depends on it through later attention. Revisit [the original path expansion](../Walkthroughs/01-Framework.md).

---

[All walks](README.md) · [Check the numbers](checks.py) with `python checks.py 02` · [Source ledger](sources.csv)
