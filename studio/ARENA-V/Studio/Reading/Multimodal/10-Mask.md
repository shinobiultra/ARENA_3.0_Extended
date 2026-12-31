# 10 · A hidden syllable and the wrong teacher

**0–3 min · Predict.** A teacher clusters a sound into arbitrary IDs. One teacher swaps IDs 2 and 7 globally. Another reassigns those IDs independently in every utterance. Could both have perfectly balanced clusters? Which would you ask a student to predict at hidden frames? Draw what the student and teacher each hear.

**A · Baevski et al.** [wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://arxiv.org/pdf/2006.11477v3#page=3)<br>
2006.11477v3 · p. 3 Eqs. 1–3, p. 4 §4.2, p. 19 Table 13

**B · Hsu et al.** [HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units](https://arxiv.org/pdf/2106.07447v1#page=2)<br>
2106.07447v1 · pp. 2–3 training objective and Table I, p. 8 Table V and subsection D

## 3–12 min · Build the two branches by hand

A maps a waveform to latent frames. Mask spans on the path into the context network. Keep the unmasked signal on the target path into a learned product quantizer. The discrete forward choice uses a noisy argmax, while training substitutes a differentiable softmax gradient. Varying the temperature of the softened scores changes gradients even if the hard winner for a fixed noise sample stays the same.

Reconstruct the encoder geometry from §4.2. Start receptive width $r=1$, hop $j=1$. At each unpadded layer with kernel $k$ and stride $s$, set $r\leftarrow r+(k-1)j$ **before** $j\leftarrow js$. You get width 400 and hop 320 samples. At 16 kHz, one second gives $1+\lfloor(16000-400)/320\rfloor=49$ frames. Adjacent fields overlap by 80 samples, or 5 ms. Masking one latent does not guarantee all of its waveform support disappears from view.

**Invented forward and backward.** For three temperature-scaled scores $(\log 4,\log 2,0)$ and the first target, probability is $4/7$, loss $\log(7/4)=.560$ nats. The gradient with respect to the scores is $(-3,2,1)/7$. A second instance of the same phonetic content sampled as a distractor can be pushed away. Distinguish such semantic collisions from identical codes, whose handling should be checked in a specific implementation. In Table 13 replacing some within-utterance negatives with batch negatives raises combined dev word error rate from 7.97 to 8.79. Speaker cues could make the training task easier. This ablation does not isolate speaker identity.

## 12–21 min · Identify the broken teacher

B predicts offline cluster IDs with a weighted mix of masked and visible-frame losses. The symbol $\alpha$ now weights **masked prediction**. In A it weighted codebook diversity. A consistent global permutation can be absorbed by permuting classifier rows. Per-utterance scrambling with no observable key makes a transferable mapping difficult even at identical class frequencies.

Hide the last columns of B’s Table V. For 100 MFCC clusters, masked-only versus visible-only training yields 17.86 versus 96.37 dev-other WER. With a 500-way second-iteration layer-nine teacher the values are 10.75 versus 13.79. Use the 500-way MFCC row (18.40 versus 97.66) to match vocabulary size. The gap shrinks from 79.26 to 3.04 points. The supervised chenone row even favors the mixed setting. Do not rank A and B across these differently configured ablations.

## 21–33 min · Check a pathway without transcribing anyone

**Local mini-study.** Synthesize sequences of filtered noise bursts with event class encoded by the filter, a nuisance channel by amplitude, and repeated motifs separated by variable gaps. No speech recording or music is needed. Fit a two-layer masked transformer on fixed teacher IDs, globally permuted IDs and independently scrambled IDs. Keep train and evaluation motifs disjoint. With CPU or a small batch on 24 GB, compare visible-only and masked-only losses at matched update counts, then fit a frozen linear probe to recover the true event on held-out nuisance ranges. Include a gap wider than the encoder receptive field and a control destroying long-range dependencies.

If the scrambled condition matches the original, inspect leakage through neighboring windows or evaluation labels. If performance survives the dependency control, reduce claims about contextual prediction. The synthetic result tests a learning principle. Linguistic transfer needs separate speech evidence.

**Close the tabs.** On day 2 derive the 49 frames and gradient. On day 9 explain the matched 500-class comparison. On day 30 ask whether a downstream model can ignore a well-trained speech encoder entirely. Walk 11 gives you a test.

---

[All walks](README.md) · [Check the numbers](checks.py) with `python checks.py 10` · [Source ledger](sources.csv)
