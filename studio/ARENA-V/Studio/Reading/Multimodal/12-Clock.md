# 12 · Does the bark carry its own clock?

**0–3 min · Predict.** A dog bark precedes a door closing. Append silence so a ten-second recording becomes twenty seconds. The bark’s midpoint stays at four seconds. Write down what happens to its timestamp, normalized position and relation to the door. Which representation could support “before” yet fail at onset detection?

**A · Fayek and Johnson** [Temporal Reasoning via Audio Question Answering](https://arxiv.org/pdf/1911.09655v1#page=4)<br>
1911.09655v1 · pp. 4–5 Fig. 4 and per-template baselines, p. 6 Table I, p. 9 Fig. 8

**B · Primus and Widmer** [On Temporal Binding in Large Audio Language Models](https://arxiv.org/pdf/2609.34806v1#page=2)<br>
2609.34806v1 · p. 2 Eq. 1 and Fig. 1, p. 3 Eq. 2 and Figs. 2–3, p. 4 Figs. 4–5

## 3–10 min · Read the baseline that sees the template

A’s DAQA combines natural events into sequences and programmatically asks questions. Separate existence, counting and comparison before interpreting the aggregate. In Table I the mode answer earns 30.52 overall. A mode conditioned on template gets 39.72. Even an audio-only model run per template has structural information about the question family. The per-template question-only LSTM reaches 44.93. A template-conditioned frequency prior is a stronger check here than a global answer prior.

Now compare six-block MALiMo at 88.86 with twelve-layer FiLM-512 at 78.33. An architecture with an audio-dependent controller can adapt processing to context. This 10.53-point difference also bundles a model size change. Figure 8’s saliency can suggest a relevant time window. A detector sensitive to a bark might light up there even if the answer depends only on the count. Construct a paired recording with the same event inventory and a different correct answer.

## 10–21 min · Swap the noun, keep the question

B uses the same query with mirrored audio arrangements. Identify the donor and recipient. If the correct relation in the recipient gets probability .85 there, .25 in the donor, and .40 after swapping event-name activations, Equation 1 gives $(.85-.40)/(.85-.25)=.75$. The teacher-forced response prefix matters. The result is a change in relative belief at that point. A generation made without that prefix might differ.

Cover the colors in Figure 1. Predict an early audio effect, an intermediate event-name effect, and a late last-token effect. Compare with the connector words. In Figure 2 notice the separate experiment. The midpoint probe uses 30-second examples, trains on 40 query classes and tests on 10 held-out classes per fold. Around 3.5–4 seconds mean absolute error is useful for coarse position. It would be poor for aligning a phoneme.

**Do the geometry audit.** Equation 2 subtracts a class mean and averages in time bins before PCA. The 83.9% first-two-component figure for AF-Next describes these **bin means**, which can be much cleaner than individual tokens. In the variable-duration comparison, AF-Next’s multivariate $R^2$ rises from .19 for absolute to .43 for relative position. Figures 4 and 5 separate directional before/after shifts from much less predictable changes to precise onset. These are three distinct levels of evidence.

## 21–33 min · Test a rival representation

A token might hold a task-dependent categorical answer instead of a time coordinate. If the token encodes a reusable position, a donor from the same query event with a different reference should help predict a new relation. If it encodes an answer, intervention effects should follow that donor’s old answer.

**Local mini-study.** Use authorized nonmusical event clips or simulated clicks and noise bursts. Cross query time, reference time and duration so the query stays fixed while its relative rank flips. Keep source clips disjoint across folds. Fit a small audio-text transformer locally or cache event-name states from a short-context 7B audio model at batch one. Compare matched donors across “when”, existence and order prompts. Log query-only and relation-token patches, raw margins and timing errors. Repeat after changing only trailing duration, balancing silence against matched background. Resample clip identities. On 24 GB restrict all caches to text positions and a few layers.

**Close the tabs.** On day 2 derive the .75 shift. On day 9 explain why high variance explained for bin means may coexist with imprecise onset. On day 30 replace a sound with a moving mug and design two videos with the same unordered frames.

---

[All walks](README.md) · [Check the numbers](checks.py) with `python checks.py 12` · [Source ledger](sources.csv)
