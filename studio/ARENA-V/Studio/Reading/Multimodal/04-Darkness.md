# 04 · The lamp that turned the mug black

**0–3 min · Predict.** A mug is blue. Model X answers “black” in four successively dimmer frames. Model Y answers “blue, blue, black, blue”. Which would a consistency leaderboard select? Which would you deploy to catalogue mugs? Would turning up the gain after capture make the two tasks equivalent? Hide panel (b) in B until you have drawn two exposure curves.

**A · Hendrycks and Dietterich** [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/pdf/1903.12261v1#page=5)<br>
1903.12261v1 · p. 5 §4.2, corruption error and flip probability including the noise exception

**B · Park et al.** [DarkQA: Benchmarking Vision-Language Models on Visual-Primitive Question Answering in Low-Light Indoor Scenes](https://arxiv.org/pdf/2512.24985v4#page=2)<br>
2512.24985v4 · p. 2 Fig. 2, p. 6 Fig. 6(b), p. 7 Table I and illumination discussion

## 3–10 min · Rebuild the score

In A, put a box around the denominator for each measurement. For a common corruption, sum error over five severities and divide by the analogous sum for AlexNet. Then average the ratios over corruption types. The denominator weights types. An invented pair of totals illustrates the consequence. Let a candidate accumulate errors 0.6 and 2.4 over two types, the reference 1.0 and 4.0. Both normalized errors are 0.6. A second candidate scoring 0.9 and 1.6 has less total error but mean normalized error 0.65. Pick which objective matters **before** consulting a robustness ranking.

For ordinary gradual perturbations, count changes across adjacent predictions. X gives 0/3 flips and 0/4 correct. Y gives 2/3 flips and 3/4 correct. A’s noise sequences have a different comparison. Each independent noise draw is compared with the clean prediction. Applied to Y with its first frame as clean, this gives 1/3. Decide whether your data are an ordered path, replicas of one condition or a crossed design. A stable false answer can be costly.

## 10–18 min · Trace a photon through two branches

In B’s Figure 2, draw both paths back to the same well-lit observation. One path goes through a Bayer RAW approximation with shot, read, row-pattern and quantization noise. The other drops exposure in linear RGB. In Figure 6(b) judge the additional loss in the noisy branch. Its shaded range spans models. It supplies **no** uncertainty interval over sampled rooms. Check the authors’ realism probe on paired real images in Table I. PSNR rises from 25.39 to 26.06 dB, SSIM from .757 to .785 and the reported divergence falls from 14.8 to 3.3. Those are image-distribution checks. They do not measure VLM reliability on a new camera.

**Invented physical model.** Assume independent Poisson electrons of mean $N$ and additive read noise of standard deviation 3 electrons. Then $SNR=N/\sqrt{N+9}$. Dropping two exposure stops takes 100 to 25 expected electrons. SNR falls from 9.58 to 4.29. Multiplying the recorded values by four multiplies their standard deviation by four too. Inverting brightness is easy in this idealization. Recovering a random draw you never observed is impossible without assumptions about the scene.

## 18–30 min · Isolate the weak link

A rival to “the model fails specifically on sensor noise” is a change in the color pipeline. Use a single simulated camera branch and toggle only one component per comparison. Include a zero-noise round trip. Add an accuracy-matched blur arm to ask whether a lesion in the vision encoder merely tracks difficulty. Label the test as a controlled simulation.

**Local mini-study.** Render 60 pairs of flat mugs with balanced colors, backgrounds and names. With frozen CLIP ViT-B/16 or a small local VLM at batch one, score color and object choices across two exposure levels and five independent draws each. Record clean correctness, unconditional accuracy, change from the same scene’s clean answer, and any increase in choosing “black”. Use one mean difference per scene family for uncertainty. Cache projected patch states on CPU for 12 held-out scenes. Patch clean mug tokens into noisy runs and compare with equal-area background and wrong-color donors. A generic gain from every donor weakens the color-information hypothesis. State whether a human or simple pixel rule can still recover the target.

**Close the tabs.** On day 2 derive the two flip rates. On day 9 explain which simulator arm is missing for causal isolation. On day 30 return to the sticker in walk 03. Design a factorial test for loss of object evidence versus loss of text legibility in dim light.

---

[All walks](README.md) · [Check the numbers](checks.py) with `python checks.py 04` · [Source ledger](sources.csv)
