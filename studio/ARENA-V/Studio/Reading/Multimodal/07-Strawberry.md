# 07 · When “red” is the right answer to a blue strawberry

**0–3 min · Predict.** A fruit in a recolored photograph is blue. “What color is it here?” and “What color is it usually?” demand different answers. Imagine removing a head restores “blue” on both trials. Did you repair hallucination? Label each trial, then choose between changing the pixels and changing the question for your first patch.

**A · Li et al.** [Causal Tracing of Object Representations in Large Vision Language Models: Mechanistic Interpretability and Hallucination Mitigation](https://arxiv.org/pdf/2511.05923v3#page=3)<br>
2511.05923v3 · p. 3 Fig. 2 and Eq. 2, p. 4 Fig. 3 panels (a)–(f)

**B · Lietzow et al.** [Vision-Default, Prior-Override: Causal Mechanisms of Perception-Knowledge Conflict in Vision-Language Models](https://arxiv.org/pdf/2606.28273v2#page=3)<br>
2606.28273v2 · pp. 3–4 §§3.1–3.3, p. 7 Table 2 and alternative contrast, p. 12 Table 4

## 3–11 min · Make a clean rescue look misleading

In A the clean, noisy and patched passes hold an object-existence question fixed. Whole-image Gaussian noise creates the recipient. Replacing a component at a token category tests whether a clean state restores probability on “yes”. On page 3 circle which objects were queried. A test on **present** objects needs an absent-object control to rule out generic affirmation.

Use the seven token groups to unpack Figure 3. Contrast middle-layer attention at the last position with MLP effects moving across visual and textual positions. A late whole-residual patch can replace nearly everything needed for the answer. A stronger whole-residual effect than one sublayer’s effect has a trivial capacity explanation. A stage diagram requires more than the highest cell of each heatmap.

**Invented arithmetic.** For (clean, noisy, patched) probabilities (.9,.1,.5), recovery is $.4/.8=.5$. For (.51,.50,.52) recovery is 2. Mean recovery is 1.25, yet pooling numerator and denominator gives $.42/.81=.519$. These weight cases differently. If the denominator vanishes, report the raw shift and count undefined ratios. Compute a signed logit margin as well. Choose aggregation and any exclusion threshold before mapping heads.

## 11–21 min · Change the causal question

B’s main swap varies the requested knowledge source on the same image. Write $V\to P$ as **donor from the visual question, recipient answering the general question**. Classify the reported heads by the joint pattern of the two patch directions. Zeroing a selected group at the last position then asks whether the answer changes. The authors also vary the image at fixed wording on page 7. A larger visual effect under that contrast would be unsurprising because its donor now changes visual content.

Cover the denominator in Table 2. Qwen-VL 3B promoting-head ablations flip 84.9% of prior answers versus 1.4% of visual answers. Appendix Table 4 reports only 73 correctly conflicting cases from 467, about 15.6%. At that denominator the rounded rates are consistent with 62 and 1 flips. Track the filtering in two steps. The dataset starts with 469 examples. Page 12 excludes the radish and spider examples because their original and counterfactual colors overlap. The model-specific success filter then keeps 73 of the remaining 467. Equation 4 counts an argmax change. A third answer is possible, so insist on a transition matrix. The asymmetry supports a selective dependence on this group among successful conflict cases. It cannot establish that visual evidence is the default in all interactions.

## 21–33 min · Separate routing from task loss

**Local mini-study.** Build a factorial set of conventional versus recolored fruit, current versus usual questions, and same-length paraphrases. Verify answer tokenization. For a local 3B VLM in half precision, batch one and cache selected final-position states on CPU. Screen components on half the object families. On untouched families measure both patch directions, group removal and matched random groups. Publish success-subset coverage, all-case margins, transitions to unrelated colors and performance on a text-only “usually” control. Resample fruit families.

**Rival and test.** A head may encode the semantics of “usually” in any domain. Test independent noncolor facts under the same generality cue and switch to asking for a typical property without that word. If all general questions degrade, narrow the claim to instruction dependence. Transfer to walk 06 only with both present and absent query targets.

**Close the tabs.** On day 2 derive the unequal recovery estimates. On day 9 explain the 73-case filter and why the direction of a harmful flip depends on the question. On day 30 design the analogous contrast for a heard word and its written transcript.

---

[All walks](README.md) · [Check the numbers](checks.py) with `python checks.py 07` · [Source ledger](sources.csv)
