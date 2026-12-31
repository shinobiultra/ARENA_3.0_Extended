# 04 · Defend your decision

**Speak for 90 seconds before revealing the key.** You are defending [the museum decision](03-Transfer.md). The panel asks, “Why should I care about how errors cluster when the total has fallen? If I buy one more number, why can’t I also have a reliable forecast?”

Give a decision, a numerical reason, one rival explanation and an observation that would reverse your decision. Then try the follow-up without looking at the worked example.

**Follow-up.** A vision lab reports more valid individual answers after an attention edit. Each image has two answer mappings and two marker colors. The paper claims that visual reasoning improved reliably. Which exhibit-level quantity would you translate into a vision measure? Name a failure that even this improved measure could miss.

<details><summary>Key · two museums that agree on all supplied numbers</summary>

Old failures total nine and are confined to four exhibits by the independent tally. New failures total five. An exhibit has three slots, so those failures can spoil at least two and at most five exhibits. The new pass count lies between seven and ten. Compared to eight, the sharp change is **−1 through +2**.

For the proof below, W means fixed, L means broken, B means failed twice and P means passed twice. Each string is a whole exhibit containing the same three guides in both versions.

| Endpoint | Exhibit groups | Old faulty exhibits | New faulty exhibits |
|---|---|---:|---:|
| −1 | WWL twice, WWB once, WBP once, LPP once, PPP seven times | 4 | 5 |
| +2 | WWW twice, WPP once, LLL once, BBP once, PPP seven times | 4 | 2 |

Both use exactly seven W, three L, two B and 24 P. A guide count rewards every repair. An exhibit can remain unavailable after two repairs or lose access after a single regression. For this panel the number of distinct exhibits with a new-version failure suffices. Five distinct affected exhibits imply seven passes, one fewer than before. The added evidence tells us how failures cluster.

The paired exhibit transition table needs a join if we want wins and losses by exhibit. For population inference, keep exhibit and translator IDs, language, content family and both versions. Sample independent translator teams or blocks of linked exhibits and vary assignments across teams. Treat correlated guides together. If all observations come from two translators, a large guide count cannot establish precision across translators. The tally alone cannot show whether the effect generalizes to new teams.

**Vision transfer.** Score a scene family once, requiring all four answers. Invalid outputs fail. Require fresh scenes, compare paired family outcomes against unedited and matched alternative-recipient arms, and retain all four renderings. A generator artifact can still predict the answer in every rendering. Reverse the relationship between border and correct marker on a new renderer. A gain that follows the border should end the visual-grounding claim.

</details>

<details><summary>Optional local check · Python standard library</summary>

[Run the independent enumeration](../Checks/exhibit.py)

</details>

## Oral score out of ten

Award two points per row for a complete defense, one for an incomplete one and zero for a missing or wrong answer.

| Criterion | Repair if missed |
|---|---|
| Correct target and both bounds | Write the number of failed exhibits as the size of a union. Bound it before returning to percentages. |
| Two valid constructions and use of the old tally | Underline every W or B in each group and count touched groups just once. |
| Sufficient count for sign-off and decision after audit | Repeat with three affected exhibits. State the revised pass count aloud. |
| Distinguishes panel arithmetic from uncertainty across teams | Draw links from each guide to its exhibit and translator. Name which links a proposed resample would break. |
| Vision translation and a competing mechanism with a decisive test | Construct a rule that uses only the border. Explain what happens when the mapping reverses. |

**Personal decision rule.** Record the diagnostic and transfer scores separately. At 8/10 or above on both, try defending the opposite recommendation and identify exactly what evidence it would need. If either score is lower, repeat only the missed operation with unfamiliar counts. A successful construction is evidence of reasoning on that task. It offers no guarantee of future performance.
