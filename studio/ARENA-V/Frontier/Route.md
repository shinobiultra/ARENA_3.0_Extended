# How to read a research claim

**One sitting is enough to start.** Choose a single comparison that fits your current week. The useful output of a sitting is one defended decision you can reuse when reviewing an actual paper.

## The first 20 minutes

| Time | Do this with the key closed |
|---|---|
| 0–3 | Open [the new blind case](Pairing.md). Write your ceiling and assign a probability to your answer being correct. |
| 3–9 | Try to beat your own ceiling. If you have a proof, circle the assumption a skeptical reviewer would remove first. |
| 9–13 | Reveal only the first answer. Close it and rederive the losing rectangle. |
| 13–17 | Read the paired-report problem in the same note. Decide which table you would request before accepting the mechanistic account. |
| 17–20 | Reveal the source-code audit. Save a two-sentence revision in [your review note](Record.md). Stop. |

Next time, derive the arbitrary-cycle result and vary the inputs in the reader. If you remember the old surname example, skip the first reveal and start with the mixed-cycle proof. If you have only five minutes, write a negative control whose expected numerical result you know in advance.

## Three reading rounds

Pick one row for a week of personal reading. Each contains three central papers with a concrete reason to open them. The post or response is a shortcut into the disagreement. Complete one substantial argument before reading further. All relevant tables, caveats and answer keys appear in the linked labs. Papers and posts themselves require a connection.

### 1 · What did the probe measure?

Start with [Hewitt’s post](https://www.cs.columbia.edu/~johnhew/conditional-probing.html), “Beyond baselined probing.” Predict whether giving the old baseline back could change the order of two layers.

| Read selectively | Produce from memory |
|---|---|
| [Xu et al., ICLR 2020, §§2–3](https://arxiv.org/pdf/2002.10689#page=3) | Specify the constrained decoder. Explain how a deterministic computation can improve its code. |
| [Hewitt et al., EMNLP 2021, §2.6 and Table 1](https://aclanthology.org/2021.emnlp-main.122.pdf#page=5) | Recover a fourth quantity from three probe losses. Find the row that tests your assumptions. |
| [Eldagla et al., November 2026, workshop, §§2–5 and 8](https://borowiecki.dev/pdf/2611.10297#page=3) | Reconstruct the controls from the verdict table and the [public scoring path](https://github.com/mohamed-eldagla/Uncertainty-Not-Concealment/blob/main/llava_behavioral_cls.py). Distinguish an unanswered question from a demonstrated flaw. |

**Return.** [Pairing](Pairing.md) → [Information](Information.md) → [gallery defense](Defense.md). Leave the defense for a different day. If you can prove only the first result, check what the archive actually stored.

### 2 · What did the intervention change?

Read the [Transformer Circuits framework](https://transformer-circuits.pub/2021/framework/index.html) on moving information, then the [attribution graph methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) on keeping the original computation fixed. Ask what remains exact when the input changes.

| Read selectively | Produce from memory |
|---|---|
| [Ashkboos et al., QuaRot, Eq. 8 and Table 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=6) | Carry a read and a write through a basis change. Identify when quantization breaks the reasoning. |
| [Zhang & Nanda, ICLR 2024, Table 1](https://arxiv.org/pdf/2309.16042#page=5) | State the target population of corrupted inputs and of the resulting internal states. |
| [Wrona, December 2026 preprint, Tables 8–9](https://arxiv.org/pdf/2612.06206#page=11) | Decide whether to choose by expected error or by probability of winning. Defend the sampling weights. |

**Read the opposition.** [Lange et al.’s worked critique](https://www.lesswrong.com/posts/6CS2NDmoLCFcEJMor/cross-layer-transcoders-are-incentivized-to-learn-unfaithful) tests recovery of intermediate computation in a known toy. Wrona evaluates a different response prediction task. They are complementary stress tests. Use [the public dispute and reply](../Practice/07-Dispute.md) to practice adjudicating definitions and code.

**Return.** [Equivalence](Equivalence.md) → [Support](Support.md) → [Graphs](Graphs.md). Make one choice between a selective edit and a faithfully reproduced natural intervention. Write how much scope you give up.

### 3 · What generalizes?

Read [Trott on induction](https://seantrott.substack.com/p/the-problem-of-induction-heads-pt-1ae) beside the [HAPAX authors’ illustrated explanation](https://hapax.baulab.info/). Ask which way the objective pushes a logit on the remaining examples.

| Read selectively | Produce from memory |
|---|---|
| [Şahin et al., EMNLP 2026, A2/A6 and H11/H12](https://aclanthology.org/2026.emnlp-main.2286.pdf#page=15) | Recompute both panel contrasts. Test whether a fragile ranking and a concentrated swing travel together to the larger run. |
| [Owen & Eckles, §2.2 Theorem 1](https://arxiv.org/pdf/1106.2125#page=6) | Name the unit that increased when the dataset doubled. State which variance components did not shrink. |
| [Stratified Prediction-Powered Inference, Fig. 2](https://papers.neurips.cc/paper_files/paper/2024/file/c9fcd02e6445c7dfbad6986abee53d0d-Paper-Conference.pdf#page=10) | Design two audits of the same panel, one for estimating size and one for certifying the direction. Explain why one cannot replace the other. |

**Return.** [Dynamics](Dynamics.md) → [Crossed designs](Crossed.md) → [Audit](Audit.md). End with [one prospective study](Studio.md). The cost of another seed or renderer belongs in the decision.

## Keep the loop small

After each round, choose the weakest part of your argument and try it again without notes after a delay. Use a changed number, format or nuisance variable. Limit each synthesis to a claim, evidence for the strongest rival and the measurement on which the two would disagree. Identify which result you would publish if your favored account failed. If the second answer just quotes the old one, change the problem again.

[Front door](../START-HERE.md) · [Review template](Record.md) · [Research directions](Studio.md) · [All checks](../Checks/README.md)
