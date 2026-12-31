# 04 · How can 87% preservation hide an 87% discrepancy?

**Question.** A circuit keeps almost the entire model’s average performance. Could it still omit a backup computation? Commit to one ablation that might expose the omission.

**Primary reading.** Wang et al., [Interpretability in the Wild](https://arxiv.org/abs/2211.00593v1), 2022 preprint snapshot, Desk X27, W21. Use the linked version for page references. Allow 30 minutes. Read the main claim and its strongest internal falsifier in the same sitting.

## Start with the denominator

| Minute | Action | Stop when you can answer |
|---|---|---|
| 0–5 | On [pp. 3–4](https://arxiv.org/pdf/2211.00593v1#page=3), mark the two reported metrics. Write your own sentence with two names and a repeated subject. | What does the last-token comparison exclude? Which property survives a mean replacement? |
| 5–10 | Hide the class labels in Figure 2 and retrace the route from the second subject to the name-copying operation. Check §§3.1–3.3. | Does a head have to write a name to influence which name wins? |
| 10–15 | Open [Figure 11 on p. 16](https://arxiv.org/pdf/2211.00593v1#page=16) before the backup-head result. Reconstruct the four passes below. | Which alternative paths have been cut? |
| 15–21 | Read [§3.4 and §4 on p. 9](https://arxiv.org/pdf/2211.00593v1#page=9). Cover Figure 6a on p. 10. Guess which search for missing computation looks worst. | Can a chosen subset expose a failure hidden by a random subset? |
| 21–30 | Derive the validation criteria below. | Could the same circuit be faithful, minimal and incomplete? |

“When Ada and Bo arrived, Bo handed a parcel to …” is a schematic example. For a replication check the actual tokenizer and use single-token names as in the paper. IO is the intended indirect object Ada. S is the subject Bo. The authors report a 3.56 mean logit gap, 99.3% preference for IO over S, yet only 49% mean probability on IO across 100,000 examples. A huge vocabulary can absorb probability even when one rival almost always loses. This distinction matters again in [V4](../../Vision/04-Order.ipynb).

## Draw the intervention instead of copying the circuit

The proposed route lets a head influence the **query** of a later Name Mover. Removing the query influence could change which name gets copied even if the earlier head’s own direct vocabulary projection contains neither name.

For path patching, write each line from memory and check Figure 11.

1. Run the original prompt and cache its activations.
2. Run the paired new prompt and cache its activations.
3. Insert the new sender into the original run. Clamp the other attention-head outputs to original values. MLPs and normalizations recompute. Collect the receiver input you would obtain, even where a frozen output supersedes its effect.
4. Start again from the original and transplant that receiver input. Measure the final logit gap.

Contrast this with their **knockout** baseline in §2.1. For a head–position node the replacement is a same-template mean from a modified distribution with three distinct names. This preserves some grammatical regularity while disrupting repeated-name evidence. A zero vector answers a different intervention question.

## Audit the two 87s

Let $F(C)$ be mean IO-minus-S logit gap when only circuit $C$ remains under the specified knockout. The paper compares $F(C)$ to $F(M)$ for the whole model. Next remove the same subset $K\subseteq C$ from both.

<details><summary>Derive the two ratios and then make a counterexample</summary>

The authors report $|F(M)-F(C)|=.46$ against $F(M)=3.56$. The retained proportion under their lower circuit score is $1-.46/3.56\approx .871$. The greedy search, however, finds an incompleteness score $|F(C\setminus K)-F(M\setminus K)|$ of up to 3.09, or $.868$ of the original full margin. These ratios address different experiments. A selected large discrepancy establishes a witness on that evaluation. It does not estimate the frequency of failure for a random subset.

Consider a binary model with two parallel sufficient units $a,b$. The output is one if either survives. The proposed circuit contains only $a$. Intact, model and circuit tie at one. Removing $a$ from the circuit makes it fail, so $a$ has a minimality witness even with $K=\varnothing$. Removing $a$ from the model leaves $b$ and preserves the answer. Thus the singleton is faithful on intact behavior, minimal under this witness criterion and incomplete. The 5% logit-gap loss after removing Name Movers in §3.4 motivates looking for compensation, while this OR model is a separate construction.

</details>

## Transfer to a visual assistant

Hold the scene fixed and counterbalance answer order. Use a matched noun replacement instead of an unrelated activation donor. Select a proposed minimal route and a damaging subset on discovery scenes. Lock them before evaluating fresh objects and templates. Keep the intact, circuit-only, full-minus-subset and circuit-minus-subset measurements paired within each scene. A rescue confined to a repeated answer prefix weakens a visual-binding story. For a second rival, test if the name-writing function was already present in the putative backup heads before intervention.

**Return from memory.** After two days write the three criteria with their quantifiers. After nine days distinguish a witness for minimality from a search over all subsets for completeness. After a month defend a path experiment that leaves MLP mediation available. State that limitation explicitly.

[Previous · superposition](03-Superposition.md) · [Next · patching choices](05-Patching.md) · [Sprint map](README.md)
