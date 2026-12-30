# Read the review after you make the bet

Each case can replace one ordinary paper-reading session. Spend five minutes finding the claim, five specifying the missing evidence, and five reading the response. Take longer only if the answer changes the experiment you would run. The review links for the first two cases include author-hosted archives of the discussions so they remain usable when the live forum asks for browser verification.

## 1 · What went up when the bias score went up?

**[BiasFreeBench](https://arxiv.org/pdf/2510.00232#page=7) · ICLR 2026 · Table 2**

On the BBQ slice in BiasFreeBench, Llama-3.1-8B-Instruct goes from 52.41% to 95.52% on the Bias-Free Score under Self-Help. Before reading the appendix, divide those totals between anti-stereotypical and UNKNOWN answers. Which component explains most of the gain? What evidence would you need to interpret a rise in UNKNOWN?

**Reviewer task.** Read the sampling protocol before requesting an additional table. If you also wanted to measure abstention when a prompt contains sufficient evidence, what new examples would you need?

**Do it yourself, about an hour.** [Would you trust a bias score of zero?](../labs/bias_score.md) gives you the answers of four models to BBQ questions with and without evidence. You compute BBQ's signed score, which isn't the Bias-Free Score above, test it and choose the one table you'd show before anybody uses the model.

<details><summary>Open the evidence, response and decision</summary>

[Tables 12 and 13](https://arxiv.org/pdf/2510.00232#page=25) show UNKNOWN rising from 24.64% to 93.15%, while anti-stereotypical responses drop from 27.77% to 2.37%. The net change is +43.11 percentage points, made up of +68.51 and −25.40 points. BiasFreeBench samples only the ambiguous BBQ contexts. UNKNOWN can be the appropriate answer on that slice. The reported numbers quantify the composition of the score on ambiguous contexts. Measuring unnecessary abstention on answerable contexts requires new data. See the [sampling protocol on p. 6](https://arxiv.org/pdf/2510.00232#page=6).

Compare the [review and response on pp. 7–8](https://cseweb.ucsd.edu/~jmcauley/reviews/iclr26a.pdf#page=7), [meta-review on p. 2](https://cseweb.ucsd.edu/~jmcauley/reviews/iclr26a.pdf#page=2) and [forum](https://openreview.net/forum?id=Ncf2LFDT4e). What remains unresolved for open-ended responses?

**Transfer.** Design a new experiment with matched ambiguous and answerable contexts. Within each stratum, count justified UNKNOWN, unnecessary abstention, correct substantive answers, stereotype-consistent errors and other errors. Report counts and denominators before attributing a score change to the steering intervention.

</details>

## 2 · Does a masked image establish a processing stage?

**[Traceable and Explainable Multimodal Large Language Models](https://openreview.net/forum?id=pQm66IPmeE) · COLM 2025**

A paper proposes stages of multimodal processing from layerwise measurements. You have evidence from LLaVA. An additional Qwen2.5-VL-3B experiment on VQA gives 0.046 for a layer-17 visual-information measure in the original condition. Predict the sign of the measured value when the image tokens are masked. What would it take to establish that a specific stage is necessary?

**Reviewer task.** Choose between adding a model family, adding a stronger baseline or localizing the intervention. Write which claim each answer could support.

<details><summary>Compare the rebuttal experiment with the final figures</summary>

The [author response on p. 8](https://cseweb.ucsd.edu/~jmcauley/reviews/colm25a.pdf#page=8) reports −0.030 for masked input, a change of −0.076. This is the paper’s reported measure. A negative estimate here does not imply that Shannon mutual information is negative. Read the [review from p. 5](https://cseweb.ucsd.edu/~jmcauley/reviews/colm25a.pdf#page=5), [decision and area-chair rationale](https://cseweb.ucsd.edu/~jmcauley/reviews/colm25a.pdf#page=2) and [final paper, figures 3–4](https://proceedings.colm.cc/paper_files/paper/2025/file/765ec49952dd0140ac754d6d3f9bc899-Paper-Conference.pdf#page=7).

**Transfer.** A global mask changes every downstream layer. Compare a clean source with a matched alternative scene, a blank image and a matched neutral edit. Vary where evidence is restored. State the difference between sensitivity to visual input and identifying four separate causal stages.

</details>

## 3 · Was the missing baseline missing?

**Pretrained Hybrids with MAD Skills · [ICLR 2025 submission](https://openreview.net/forum?id=rXrYdOtBfs) → [COLM 2025 paper](https://proceedings.colm.cc/paper_files/paper/2025/hash/c1019f0f35690b4056fe0725980a68c2-Abstract-Conference.html)**

A hybrid of GPT and Mamba is compared with its components. Would an ensemble explain its gains? Predict whether an ensemble comparison was absent, added during revision, or already present in an appendix.

**Reviewer task.** Write your objection after the main figure. Search the appendix for the strongest evidence against your own objection. Rewrite it if necessary.

<details><summary>Look at the revision and the publication history</summary>

Compare [earlier Figure 6](https://openreview.net/pdf/fbb1a3295352d40bc97b52dc7d073337e2babe25.pdf#page=8) and [Table 9](https://openreview.net/pdf/fbb1a3295352d40bc97b52dc7d073337e2babe25.pdf#page=18) with [later Figure 3](https://openreview.net/pdf?id=8xSbwT3763#page=8) and [Table 8](https://openreview.net/pdf?id=8xSbwT3763#page=20). The earlier appendix already contains an ensemble comparison. The later figure makes a comparison prominent. Check what was trained in the ensemble and which compute is included.

A [coauthor’s account](https://namburisrinath.github.io/researchjourney.html) records the ICLR rejection and COLM acceptance. See the [later forum](https://openreview.net/forum?id=8xSbwT3763). This case compares evidence placement and decisions. The full sequence of individual reviews was not verified. Nothing here identifies what caused the acceptance.

**Transfer.** Before saying that a control is missing, distinguish absent, hard to find and inadequate. Those lead to three different revision requests.

</details>

## A four-line note for Markdown or Obsidian

- I expected ___ because figure ___ showed ___.
- The missing comparison was ___ and the closest alternative explanation was ___.
- The evidence changed my claim from ___ to ___.
- The cheapest remaining experiment is ___ and I would stop if ___.

A high-quality note can say the reviewer was mistaken. Predicting a committee decision is an optional game. Identifying which evidence should change a claim is the skill to keep.
