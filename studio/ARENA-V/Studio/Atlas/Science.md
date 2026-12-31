# Three seminars on what a mechanism would predict

A silent film shows a mallet striking a cup. You hear a click just before contact. A model says the sound belongs to the scene. Decide what would convince you it has learned the **timing** of impact. Write down one prediction before reading on.

[Science.csv](Science.csv) contains 32 lab proposals for chapters 9, 10 and 15–18. Treat each forecast as a hypothesis. The numbers in the exercises below are teaching examples, and the proposed model experiments have yet to run. The pseudocode sketches the work to implement. The links point to primary sources for the motivating claims.

Choose a section number to open its experiment plan in the [handbook](Handbook.md).

| Session | Bring from the labs | Build during the meeting | Leave with |
|---|---|---|---|
| Sound and vision | [15.5](Handbook.md#15-5-first), [16.8](Handbook.md#16-8-first), [17.2](Handbook.md#17-2-first) | A table where identity and timing disagree | An intervention that separates event detection from synchrony |
| Language and cultural context | [9.2](Handbook.md#9-2-first), [9.5](Handbook.md#9-5-first), [16.4](Handbook.md#16-4-first) | A translation and scene crossover | A disparity estimate with an explicit target population |
| Cognitive neuroscience | [10.1](Handbook.md#10-1-first), [17.4](Handbook.md#17-4-first), [18.1](Handbook.md#18-1-first) | A comparison with human similarity judgments | A proposed falsification beyond matching geometry |

For a 75-minute session, spend ten minutes reading one source figure, fifteen doing the calculation by hand, twenty designing a competing model and twenty exchanging protocols for criticism. Spend the final ten writing the first sentence you would publish under each possible result. Keep the weakest conclusion that survives the criticism.

## 1 · What did the sound belong to?

**Two papers, two learning signals.** Read Figure 1 and §2 of [Arandjelović and Zisserman, Look, Listen and Learn](https://arxiv.org/abs/1705.08168). A still frame and a short audio sample can be matched using content. Next inspect the temporal shift construction in [Owens and Efros, Audio-Visual Scene Analysis with Self-Supervised Multisensory Features](https://arxiv.org/abs/1804.03641). In the second task, imagine the same object and the same sound with the timing perturbed. Which evidence has become useless? Which recording artifacts could still give away the label?

### Draw the four cells first

Make a local synthetic dataset of impact events. Vary surface appearance and impact time independently. Pair a moving colored mallet with a brief, nonmusical impulse whose decay indicates the material. From a longer simulated recording, crop all conditions to equal length, keeping impact away from the crop boundaries. Cross agreement of material with temporal alignment. Never insert an obvious pad of zeros in just one class.

Suppose a detector emits the following log odds of “match”.

| Event sound | Synchronous | Delayed |
|---|---:|---:|
| Correct material | 3.0 | 1.0 |
| Other material | 0.5 | −0.5 |

The timing effect is 2.0 for the expected sound and 1.0 for the other. The difference of differences is 1.0. An additive score with one term per cue would predict zero interaction on the logit scale. A sigmoid can produce an interaction on the probability scale even with additive logits. Decide which scale belongs in the preregistration. Sketch another table where identity alone gives high random-pair accuracy.

### What would the hidden representation have to do?

Train small frame and spectrogram encoders with a shared temporal readout. Use separate heads for content matching and timing. Hold out entire event templates, including all crops and impulse variants. Find a candidate layer on development examples. Exchange its state at the impact time between synchronized and delayed versions of the same event. Keep the sound material, trajectory, text and camera fixed.

A timing mechanism should shift judgments across delays of both signs, with the largest recovery near the donor’s offset. Compare the same-width swap away from impact and a random time shift with the same norm. Also compare the visual-only and sound-only classifiers. If a single stream predicts alignment, suspect boundary leakage before interpreting any hidden state. If only content matching transfers, narrow the claim.

**Exit exam.** Submit a lag-response curve, a paired intervention table and the best unimodal baseline. Pass by accounting for every crop and explaining what a missing modality does to the task. Begin with 256 synthetic events on CPU, 16 visual frames per event and a small log-magnitude spectrogram. A 24 GB extension can compare a frozen encoder with a jointly trained one. A larger run is worthwhile only after a negative control shows that the new recordings have no alignment tags.

## 2 · When “the same task” changes across languages

**Start with the collection process.** In [Liu et al., Visually Grounded Reasoning across Languages and Cultures](https://arxiv.org/abs/2109.13238), read §§3.1–3.5 and Figures 3 and 7. The authors obtain locally selected images and captions in five languages. Predict the effect of replacing every utterance with a translation from a single source language. Which sources of variation would this suppress? Which kinds of locally ordinary examples would disappear before evaluation even began?

**Two translation directions.** Read [xGQA v2, §3 and footnote 5](https://arxiv.org/abs/2109.06082v2) and [CVQA v2, pp. 4–5](https://arxiv.org/abs/2406.05967v2). Sketch an arrow from the language of authorship to the translation. In xGQA, the authors translated English GQA questions into seven languages. Its 12,578 questions refer to just 398 images. In CVQA, annotators wrote local question–answer pairs and manually translated them into English. Its collection contains 10,374 questions. Record the displayed options and how the output is scored. A change in the answer set can change the test even with a perfect translation.

Estimate local minus English accuracy separately on paired items in each benchmark. Suppose the two sample differences are −4 and +2 points. A tempting story attributes six points to being the language of authorship. Write a rival where authored and translated wording have identical effects but local topics or the choice set alter a reader's performance. A direct test would have bilingual authors independently start in each language on the **same images and propositions**, cross the direction of translation, and check the equivalence of the evidence with a second reviewer. Preserve all questions on an image when splitting data. A comparison of these two released benchmarks cannot separate translation direction from task and population.

### Separate composition from performance within a scene family

For a pilot, imagine two language conditions A and B and two kinds of scenes. Use voluntarily supplied or already licensed bilingual annotations. A translation must preserve the proposition and the location of the evidence. Keep a separate set of naturally authored items where direct translation would erase a distinction. Do not assign demographic identity from the image.

| Condition | Accuracy on scenes with one object | Accuracy on scenes with several objects | Fraction with one object |
|---|---:|---:|---:|
| A | 90% | 50% | 80% |
| B | 92% | 52% | 20% |

Compute the observed means first. They are 82% and 60%. Under equal weighting of the two scene types the means are 70% and 72%. B is two points ahead within **each** family. A is 22 points ahead in the observed mixture. Both statements can be true. They answer different questions. Neither establishes that the language caused the difference.

Choose a target mixture before reading results. For shared images, evaluate both languages on each image and preserve pairs when bootstrapping scene IDs. Report the natural distribution and standardized distribution separately. If a family occurs only in A, label the corresponding comparison unidentified or restrict the target to common support. Standardization cannot supply a missing cell.

### A mechanism worth disputing

One account says the model loses visual evidence during language conditioning. Another says the final answer tokens have different prior probabilities. Estimate the evidence gain as the correct-versus-foil margin with the image minus the margin with a matched irrelevant image. Cross source language, translated language and answer-code order. Repeat with the same answer codes in both languages and a verified mapping of those codes. Check the result using a fixed visual representation, then patch one image-token group before the text decoder.

If code counterbalancing closes the disparity but evidence gain stays similar, a readout explanation deserves priority. If the effect persists after token controls and follows a particular image-token intervention, test held-out categories before claiming a route. Fixed literal translations can also introduce unusual syntax. Include native-authored paraphrases and document adjudication disagreements.

**Training extension.** [Sagawa et al., Distributionally Robust Neural Networks for Group Shifts](https://arxiv.org/abs/1911.08731) study worst-group generalization under regularization. Fit a small head on cached representations. Compare ordinary and worst-group training over the same development grid, report group sizes and score unseen scene families. A training group with perfect accuracy can still have high test error.

**Exit exam.** A reviewer gives you a positive aggregate result and one empty cell. State the target population, compute both estimable contrasts and specify the missing observation needed for the stronger claim. Budget 48 paired scenes for a CPU pilot on cached scores. On 24 GB compare two frozen small VLMs sequentially. Report intervals even when they are too wide to resolve the question.

## 3 · How close is a model to human similarity judgments?

**Read the gray bar.** Find the noise-ceiling discussion in [Nili et al., A Toolbox for Representational Similarity Analysis](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003553). Cover the model names. Before looking at their scores, explain why a group average that includes the person being predicted has an advantage. Then return to [Kornblith et al., Similarity of Neural Network Representations Revisited](https://arxiv.org/abs/1905.00414) §§2–3. What kinds of transformations should preserve a similarity claim?

### Work one tiny dissimilarity matrix by hand

Use the upper triangle of a representational dissimilarity matrix, with one entry per distinct stimulus pair. For three objects there are three entries. Suppose the vectors for two simulated raters, ordered AB, AC, BC, are (1, 2, 3) and (1, 3, 2). Each is already a rank vector. Subtract the mean from each and compute their correlation. The answer is 0.5. Each rater’s correlation with the other is therefore 0.5. The average rank vector is (1, 2.5, 2.5). Its correlation with either individual is √3/2, about 0.866. Using the person's own data in the average raises agreement.

This arithmetic illustrates lower and upper estimates under a shared-geometry model. It gives no reliable interval with two raters. Different subpopulations can have systematically different preferences. The estimated band is specific to the participants, stimuli and correlation measure. A score above its estimated top is a reason to check noise, leakage and estimation assumptions.

### Test a claim that matching a matrix cannot settle

Start with simulated judgments from two observers who weight color and shape differently. Build 24 objects where color, outline and texture vary independently. Use a held-out stimulus split before fitting layer or distance weights. Compare a frozen image tower, text descriptions and an explicit attribute model. Record both average agreement and disagreement across observers. If human data are unavailable, label the exercise a simulator study and withhold claims about people.

Now hold color fixed while swapping shape. Predict, before intervention, which choice should change in a three-object odd-one-out task. Patch the proposed shape coordinate from a donor with identical color. A model that matches observational distances but responds incorrectly to this controlled substitution has failed the stronger prediction. Try swapping a matched nuisance coordinate, and check that donor and recipient examples both belong to the tested population.

**Statistical trap.** Twenty-four objects produce 276 pair distances, yet each object participates in 23 of those entries. Treating them as 276 independent trials understates uncertainty in common designs. Permute object labels jointly in rows and columns. For uncertainty over both people and stimuli, preserve repeated observations within person and within stimulus. Hold out participants for claims about new people. A new list of pairs between old stimuli does little to test generalization to new objects.

**Exit exam.** Draw a dissimilarity matrix, estimate both agreement references and predict one intervention that separates two models tied on the observational score. Pass by naming the independent sampling units, showing a null permutation that respects them and documenting a failure on a withheld stimulus. The simulation and all statistics fit on CPU. On 24 GB cache pooled representations layer by layer and discard raw images from the working cache once the extraction checks pass.

## Return without the answer key

| When | Retrieval prompt | Evidence of mastery |
|---|---|---|
| Tomorrow | Rebuild one numerical example from memory and change its sign. | A data-generating story consistent with the new numbers. |
| In one week | Exchange the modality, preserving the original comparison. | A redraw of the intervention and the most dangerous new confound. |
| In one month | Compare the three seminars as tests of the same mechanism claim. | One falsifiable prediction, one held-out population and one result that would reduce confidence. |
