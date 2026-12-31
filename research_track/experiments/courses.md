# Where the teaching methods come from

**Prediction is the starting point.** Write down what you expect, then choose an experiment that could change your mind. The fifteen short variations below appear in the reader and the editable weekly notebooks. Pick one in place of another comparison. Keep a single result and its strongest control.

For a longer problem, search **Methods from other courses** in the research reader or open
`START-HERE.md` in the weekly ZIP. Try [a shuffled correlation](../guides/proofs.md#w14),
[a held-out topic](../guides/controls.md#w19) or
[a tie between feature matches](../guides/math_studio.md#transport).

The sources below inspired original ARENA exercises. The numbered lesson connections are suggestions for transfer. They do not imply that a university assigned these variants or that an entire external syllabus is included. The weekly forecast uses the Stanford format. The reader offers an additional question inspired by the MIT intensive.

## The direct match and the close relative

1. **[Stanford CS 312 · Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)**, Tatsunori Hashimoto and Suhas Kotha, Fall 2026. Students run small experiments and then predict an unseen code change. The [Basics quiz](https://deep-learning-alchemy.github.io/quiz-basics.html) is the fastest way to feel the format. Keep the existing ARENA quiz convention. Add one question where a learner has to choose which earlier run actually supports the forecast.
2. **[MIT 6.S094 · Deep Learning Alchemy](https://eecsis.mit.edu/plugins/IAP2027.html)**, January 2027.
   The IAP listing asks students to predict unseen outcomes after running experiments.
   In the reader, try **C02** after the W33 comparison. Fit a two-caption policy on two photos,
   then forecast the sampling rate after changing the frequency of each photo. This optional
   question was written for ARENA. The vote counts and reference probabilities are invented.

## Five ways to test a claim

3. **[Stanford CS 221M · Counterfactual design](https://cs221m.github.io/notebooks/counterfactual-design)** → 11.3 and 12.5. Before touching a model, count how many intervention pairs make two causal stories disagree. Construct a split where a perfect score is uninformative. Then try the [reference game](https://cs221m.github.io/notebooks/rsa-pragmatics) as a source of examples in which an unmentioned object changes what a description means.
4. **[University of Washington · Empirical Foundations of Machine Learning](https://mlfoundations.github.io/au21/)** → 0.6 and 10.1. The proposal asks for sketches of the intended plots. Sketch the same axes twice, once for a true effect and once for a selection artifact. Name the sampling unit before computing an interval. Keep the sketches when the real plot looks different.
5. **[University of Amsterdam · FACT-AI](https://github.com/uva-fact-ai-course/uva-fact-ai-course)** → 10.2. The [instructors’ paper](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/lucic-2022-reproducibility.pdf) describes learning through reproductions. Shrink the scope to one table entry, a tolerance justified by rounding or seed variation, and one changed assumption. Save the exact command and the failure if it fails.
6. **[Stanford CS 324 · Paper reviews](https://stanford-cs324.github.io/winter2022/paper-reviews/)** → 10.2. Write a three-sentence review before revealing author responses. Score it by the cheapest decisive experiment it proposes. Compare the revised claim with the meta-review and name a disagreement you still hold.
7. **[Neuromatch NeuroAI · Statistical inference on representational geometries](https://neuroai.neuromatch.io/w1d3-tutorial3/)** → 11.2 and 19.2. Resample whole stimuli and whole models or templates where justified. Ask whether the layer ordering survives new stimuli. An interval from treating every cell of a distance matrix as independent answers the wrong question.

## Seven ways to vary the experiment

8. **[Stanford CS 336 · Scaling](https://cs336.stanford.edu/)** → 17.4 or Alchemy u01. Replace the [training service](https://github.com/stanford-cs336/assignment3-scaling) with a small local table of measured runs. Inspect five cells by choice. Forecast a sixth, compare with nearest-neighbour and power-law predictions, then identify the next most informative run. No remote course account needed.
9. **[UMass · Research Methods for Empirical Computer Science](https://groups.cs.umass.edu/jensen/teaching/research-methods/)** → 10.1. Combine multiple working hypotheses with a two-factor experiment. In 12.5 cross evidence source with the presence of the object. Write the outcome that would make you abandon the project before spending a GPU day.
10. **[CMU 11-777 · Multimodal Machine Learning](https://cmu-mmml.github.io/spring2024/)** → 12.3–12.5. Borrow the staged baseline analysis. Require image-only, text-only, agreement and conflict results before a mechanistic claim. Treat a strong text-only model as a discovery about the data.
11. **[MIT 18.S096 · Matrix Calculus for Machine Learning and Beyond](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/pages/syllabus/)** → 8.2. First draw the tangent, then derive the directional derivative of a logit gap. Bet on the first patch strength at which the linear approximation fails by more than a predeclared absolute error.
12. **[Toronto CSC2541 · Neural Net Training Dynamics](https://www.cs.toronto.edu/~rgrosse/courses/csc2541_2022/)** → 17.1 and 17.4. Choose checkpoints by loss, step or token count. Predict when the apparent order of feature emergence will change. Freeze one probe and compare against a refitted one.
13. **[George Mason CS 678 · NLP project](https://nlp.cs.gmu.edu/course/cs678-spring24/project/)** → 10.2 and 16.8. Separate reproducing a number from testing its generality. For a language result, move one matched template family to a second language. A clean failure still earns a complete analysis.
14. **[Neuromatch Computational Neuroscience · Network Causality](https://compneuro.neuromatch.io/tutorials/W3D5_NetworkCausality/student/W3D5_Tutorial1.html)** → 8.8. Test a discovery method on an explicit network with a common driver. Predict which connection will disappear when observational evidence gives way to randomized intervention.

## Two reading habits to combine

15. **[Duke COMPSCI 590-03 · Advanced NLP](https://sites.duke.edu/compsci_590_03_sp22/course-format/)**. Rotate through roles across papers. First recover a buried baseline, then implement a minimal example, critique a claim, and design a follow-up. For solo reading, pick one role per paper.
16. **[Stanford CS 224C · NLP for Computational Social Science](https://web.stanford.edu/class/cs224c/logistics-spring2024.html)**. End with a question about measurement. In a media-bias exercise ask whose disagreement vanished when the labels became binary. Preserve one counterexample and propose a more informative annotation.

## What to leave out

Avoid another full transformers course, a general linear algebra prerequisite, a second scoring system, and an external grading service. A generic extra exercise on probes, steering, SAEs or JEPAs would compete with lessons already on the route. An import earns its place when it changes the experiment a learner would choose, the control they would run, or the claim they would write.

A useful non-course companion is [Predicting Empirical AI Research Outcomes with Language Models](https://arxiv.org/abs/2506.00794). Try the same forecast with paper titles, affiliations, benchmark order and method names hidden. Reverse option order. A correct answer that depends on a famous method name teaches a different lesson from a correct prediction based on the mechanism.
