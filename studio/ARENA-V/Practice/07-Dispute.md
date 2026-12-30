# A referee’s test · Can both sides lose the same example?

Public criticism, reply and independent adjudication. Commit to your prediction before revealing the record.

**Oral defense · subspace patching.** Use this in place of rereading one worked solution. An earlier exercise already covered a rotated direction recruiting an idle coordinate. The new question is whether a published control, its mathematical specification and the authors' code measure the same intervention. Finish with one sentence you would allow into a paper.

## 1 · Commit to a prediction before reading the reply

Suppose a network produces a hidden state $h(x)=(x,0,x)$ and the scalar output $y=2h_2+h_3$. The recipient input is 1 and the donor input is 5. A line exchange moves the recipient parallel to a chosen vector until its coordinate on that line matches the donor's. It preserves all orthogonal coordinates.

Two teams identify different lines. Team A names $e_3$. Team B names $(1,1,0)$. Both claim they can make the recipient output 5 for this example and the correct donor output for every other pair.

**Write three predictions.** Will each patch work? Will the diagnostic that first projects the nominated vector into the row space of the readout, then exchanges along the resulting line, reject either team? If you multiply that projected vector by seven, should the answer change?

<details><summary>Open the dispute and calculate the control</summary>

This is the positive-sign convention of [Makelov, Lange & Nanda, arXiv v2, Dec 6 2023, §§3.3–3.4 and Fig. 2](https://arxiv.org/html/2311.17030v2). In the [ICLR 2024 paper, Appendix A.3, p. 15](https://proceedings.iclr.cc/paper_files/paper/2024/file/70b8505ac79e3e131756f793cd80eb8d-Paper-Conference.pdf#page=15) reverse the sign of both the second weight and second direction coordinate. They cancel. Mixing conventions would change the prediction.

Let $d=h(5)-h(1)=(4,0,4)$. Exchange along a nonzero vector $v$ gives the displacement

$$
P_vd= v(v^\top d)/(v^\top v).
$$

A produces $(1,0,5)$ and B produces $(3,2,1)$. Both give 5. B uses the first coordinate, which cannot directly alter the output, to write into the second, which is always zero in an ordinary run. Only the third coordinate contributes to the input-dependent output on unedited data. Both patched states violate the natural constraint $h_1=h_3$. An off-distribution flag by itself would also flag A.

[Wu et al., Jan 23 2024, §3.2, equations 13–15 and footnote 1, p. 4](https://arxiv.org/pdf/2401.12631#page=4) contest the proposed diagnostic. For A they decompose $e_3$ into a null component and the row component $r=(0,2/5,1/5)$. Their row calculation returns 1.8 compared with 5 for the original. The footnote predicts an even bigger apparent illusion after normalization.

**Independent check.** The 1.8 follows from adding $rr^\top d$ to the recipient. That update equals $1/5$ of the actual line exchange since $r^\top r=1/5$. The full exchange adds $(0,8/5,4/5)$, giving $1+16/5+4/5=5$. The source of 1.8 is a change in intervention strength. Scaling $r$ by seven multiplies the unnormalized displacement by 49 and leaves the line exchange unchanged. Keeping the unnormalized term is legitimate for decomposing a single update into its algebraic contributions. It does not answer what exchanging the row coordinate alone would do.

**Check against implementation.** [The authors' model_utils.py](https://github.com/amakelov/activation-patching-illusion/blob/main/model_utils.py), class `DirectionPatch`, method `__call__`, divides the projected difference by the vector's squared norm. [ICLR Eq. 1, p. 4](https://proceedings.iclr.cc/paper_files/paper/2024/file/70b8505ac79e3e131756f793cd80eb8d-Paper-Conference.pdf#page=4) uses a unit direction. [The earlier §3.4](https://arxiv.org/html/2311.17030v2#S3.SS4) speaks of the subspace spanned by the row component. Those three make the scale-invariant interpretation testable. I inspected the public main-branch function. I could not pin its commit or verify every historical notebook call site. The calculation does not diagnose an error in the reported GPT-2 runs.

**The harder objection survives.** Let $w$ be any nonzero scalar linear readout written as a column. For every $v$ with $w^\top v\ne0$, its row projection is parallel to $w$. Thus

$$
w^\top P_{\mathrm{row}(v)}d=w^\top P_wd=w^\top d.
$$

Every such row exchange copies the scalar donor output exactly. It returns 5 for A **and for B**. For a direction that already transfers the scalar perfectly, the normalized comparison has zero gap by construction. A direction perpendicular to $w$ has zero row component and no defined row line. It should be marked ineligible. This is a failure to flag B in this setting. It differs from the reply's claimed false alarm on A. It says nothing universal about a transformer down-projection with many independent rows.

</details>

## 2 · Check whether the revision settles the empirical dispute

Before opening the table, predict what no change should score under a fractional **decrease** of a logit margin. Can a mean decrease above 100% coexist with fewer than half the decisions reversing?

<details><summary>Compare the two versions and the public reply</summary>

The task is indirect object identification. The unedited margin $m$ is the logit for the nonrepeated name minus that for the repeated name. Write $m'$ for its patched value. A positive-to-negative crossing reverses this two-name preference. It does not guarantee either name wins against the whole vocabulary.

| Inspected source | What it establishes |
|---|---|
| [Makelov et al. v2 §4.3 Eq. 4 and Table 1](https://arxiv.org/html/2311.17030v2#S4.SS3) | Fractional logit difference decrease is $1-m'/m$. Zero denotes no change. The paper explicitly defends partial effects in distributed computations. |
| [ICLR Table 1 p. 5](https://proceedings.iclr.cc/paper_files/paper/2024/file/70b8505ac79e3e131756f793cd80eb8d-Paper-Conference.pdf#page=5), [body p. 7](https://proceedings.iclr.cc/paper_files/paper/2024/file/70b8505ac79e3e131756f793cd80eb8d-Paper-Conference.pdf#page=7), [OpenReview edit p. 5](https://openreview.net/notes/edits/attachment?id=WINhhSFWfD&name=pdf#page=5) | The proceedings and OpenReview captions describe the remaining fraction, with 100% as no change. The column heading, body formula and body interpretation retain the decrease. The proceedings body specifies reversal of the two names' ordering. The numbers below agree across versions. Flag the caption and retain the formula. |
| [Wu et al. §§4.2, 5.2, Appendix B](https://arxiv.org/html/2401.12631v1) | Their separate GPT-2 fit reports about 4% interchange accuracy on MLP activations and 70% on the block output at layer index 8. They emphasize counterfactual predictions. Their training used 200 pairs and two templates with another for evaluation. This is qualitative convergence. Exact agreement would require harmonizing the scorer and cases. |

**The numbers that matter.** In Makelov et al. the learned MLP direction gives 46.7% mean decrease and 4.2% interchange accuracy. Its row component gives 13.5% and 0.2%. Patching the entire MLP gives −8% and 0.0%. The learned residual direction gives 140.7% and 74.8%. Even within Table 1 the gradient direction gives 111.5% and only 45.1%. The latter is a direct warning against inferring a majority from the mean.

**Construct a more severe example.** Start with four margins $(.01,1,1,1)$, then change only the first to $-.04$. One of four reverses. The mean fractional decrease is 125%. The decrease of the mean margin is only $1-2.96/3.01=1.66\%$. The average raw drop is .0125. All three are correct answers to different questions. Zero denominators are undefined. Precommit how small or negative initial margins will be handled, preserve counts and show the raw paired margins.

**What the conference text actually adds or keeps.** [ICLR Appendix B.4–B.5, pp. 16–17](https://proceedings.iclr.cc/paper_files/paper/2024/file/70b8505ac79e3e131756f793cd80eb8d-Paper-Conference.pdf#page=16) defends partial effects and describes a useful control. The authors add the patched-minus-clean output of a random MLP to the original MLP output. It yields an even larger decrease. Replacing the whole live MLP with a random one would ask a different question. [§6.1 p. 8](https://proceedings.iclr.cc/paper_files/paper/2024/file/70b8505ac79e3e131756f793cd80eb8d-Paper-Conference.pdf#page=8) describes 40 fact pairs across eight relations. This supplies multiple demonstrations of control. It does not document a single frozen direction transferring to unseen facts, the challenge raised in Wu §4.4. The v2 preprint predates Wu. [ICLR p. 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/70b8505ac79e3e131756f793cd80eb8d-Paper-Conference.pdf#page=1) lists Atticus Geiger in addition to the three v2 authors. Geiger also coauthored the reply, whose acknowledgments mention feedback from the original three. Treat the second fit as a separate analysis with overlapping authorship. No causal claim about who prompted the edits is warranted. The [OpenReview forum](https://openreview.net/forum?id=cGui9S5GqL) served a browser challenge, so this is a published critique and reply exercise, with no attributed anonymous reviews.

</details>

## 3 · Test the strongest remaining rival

**Predict first.** A learned patch moves a score nine times further than copying the whole state at that site. Does this require a cleaner representation? Would using the same loss function but changing its target settle the issue?

<details><summary>A controlled comparison from December 2026</summary>

[Tanyel & Ayvaz, Whose Effect Is It?, v2 dated Dec 20, §2 and Fig. 2](https://arxiv.cnoctave.top/pdf/2611.05033#page=5), [Table 1](https://arxiv.cnoctave.top/pdf/2611.05033#page=18), [Table 3 and Fig. 6](https://arxiv.cnoctave.top/pdf/2611.05033#page=22). I read the full manuscript via a PDF mirror. The [canonical version link](https://arxiv.org/abs/2611.05033v2) was inaccessible here. Treat these as preprint results. No replication or venue decision is inferred.

$T$ is the change in source-versus-base log odds from replacing the input. $G$ is the effect from copying the whole state at the selected site. At a complete cut all causal paths cross the exchanged states, so $G=T$ under the paper's matching conditions. At one interior token this need not hold.

In the Qwen2.5-0.5B sentiment example, at a layer-10 verb the reported means over 100 test pairs are $G=.09T$, cross-entropy patch $.86T$, and squared-error patches $.57T$ aiming at $T$ or $.09T$ aiming at $G$. The 9.56-fold comparison uses rounded means. Changing the target matters even within squared error. The $T$-targeted fit has one run and the $G$-targeted fit three, so do not present this as exact seed matching.

At the readout, one pass with three matched initializations yields 1,096 of 1,124 eligible model-task cases above $T$ for cross-entropy and 78 for squared error targeting $T$. The paper selects cases with room above $T$ by an interval rule using test clusters (§4, Eq. 8). These are counts of cases, not examples. Even without paired labels, at least $1096-78=1018$ and at most $1124-78=1046$ cases are above threshold only for cross-entropy. This lower bound is 90.57% of the selected cases. It is not a confidence bound or a rate over arbitrary models. At interior sites the more relevant comparator is $G$. Fitting toward $G$ can enforce a size match without identifying the normal pathway.

**Cheapest falsifier.** In a linear readout, orthogonal components can have signed changes +3 and −2 while the whole changes by +1. At a nonlinear site measure the missing interaction. For a fixed projection $P$ and its complement $Q$, let $e_P,e_Q$ be changes from the same base. Compute $R=G-e_P-e_Q$ per pair. If $R$ is large, the estimate $G-e_P$ is a mixture of the complement and its interaction. Calling all of it cancellation overstates what was observed.

On a future study, freeze the selected site, donor pairs, score, rank and starting directions. Pair cross-entropy and $G$-targeted fits on identical training splits, then report $e_P,e_Q,G,R$ and full-token outcomes on independent families. Keep pair reversals together, refit across seeds, and show template-specific results if there are too few independent templates for uncertainty estimates. Add a content-matched sham and require loss from disrupting the predicted natural route with restoration from the original state. A large learned effect with no natural loss supports controllability. If the intervention hits an unrelated process or a redundant route can compensate, necessity remains unresolved.

</details>

## 4 · Unseen transfer and scoring

**Close the preceding answers.** The same hidden state now feeds two real outputs, $y_1=2h_2+h_3$ and $y_2=\epsilon h_3$. The second is read by a downstream task. Use $\epsilon=1/100$. Which of A and B changes both outputs to the donor values? Predict the result of the normalized row-line control on B. Does the answer change continuously as $\epsilon$ goes to zero?

<details><summary>Defense key · ten points</summary>

- **Two points for the patch definition.** One for dividing by squared norm, one for explaining why a projected vector need not remain unit length.
- **Two points for the scalar result.** A and B both pass, and the rank-one row space forces the same outcome for every nonzero row projection.
- **Two points for the new outputs.** The base is $(1,.01)$ and the donor is $(5,.05)$. A yields $(5,.05)$ and B yields $(5,.01)$. An unused coordinate can be made causally potent by the intervention.
- **Two points for the discontinuity.** For any nonzero $\epsilon$ the row space spans $e_2,e_3$. B projects onto $e_2$, with no donor difference there. Its row exchange leaves the outputs $(1,.01)$. At exactly zero the row space collapses to a line, and the row exchange yields $(5,0)$. The raw output map varies continuously with $\epsilon$ while the exact projector jumps. A numerical rank cutoff therefore matters. A probe appended by the analyst would change the diagnostic but would supply no evidence that the original model used the added output.
- **Two points for reviewing the paper.** One for separating partial margin change from successful identification, one for a matched out-of-family test against an objective-selected control direction. A defensible verdict is to accept a demonstration of control, correct the caption and normalization argument, and withhold a claim of unique natural mediation.

**Pass condition.** Score at least eight and get both the scalar and rank-change questions right. If either fails, repeat with the sign-reversed convention and $\epsilon=-.02$ without reopening the key. A gives $(5,-.10)$, B gives $(5,-.02)$ and B's row exchange leaves $(1,-.02)$.

</details>

### Local check · exact rational arithmetic

[Local calculation · referee.py](../Checks/referee.py)

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
