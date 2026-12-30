# 08 · One kettle, two handles and a missing cup

**0–3 min · Predict.** A student edits a picture of a round teapot beside a cup. The goal is to turn only the teapot into a tall kettle. One method preserves token locations perfectly. Another rewards each noun for owning a highly active patch. Which method could leave the kettle round? Could both nouns earn excellent scores while the image shows one hybrid object? Draw your predicted maps.

**A · Hertz et al.** [Prompt-to-Prompt Image Editing with Cross Attention Control](https://arxiv.org/pdf/2208.01626v1#page=6)<br>
2208.01626v1 · p. 6 cross-attention override and Algorithm 1, p. 7 Fig. 6, p. 11 Fig. 11

**B · Chefer et al.** [Attend-and-Excite: Attention-Based Semantic Guidance for Text-to-Image Diffusion Models](https://arxiv.org/pdf/2301.13826v2#page=4)<br>
2301.13826v2 · p. 4 Algorithm 1 and Eq. 2, p. 8 Table 2 and Fig. 9

## 3–10 min · Follow the values through an edit

In A, label the source and edited diffusion trajectories and circle what randomness they share. During a swap, a layer can receive the old spatial attention pattern while using the new prompt’s value vectors. For one head, with rows indexing spatial queries and columns indexing tokens, the output before projection is $MV$. Replacing $M$ and replacing $V$ are different interventions.

**Invented example.** Suppose a source spatial row over two tokens is (.8,.2), with scalar values (1,−1). Output is .6. Keep the row and change values to (−2,1). Output becomes −1.4 even though the attention heatmap stays identical. A changed row (.3,.7) with these new values instead produces .1. In practice the row can also change the next denoising step’s queries, so an effect measured at a single step need not persist.

Now uncover Figure 6. Preserving the old pattern for longer can constrain a new geometry too strongly. Check the car substitution in the third row. Index the schedule in **order of solver execution** to avoid reversing early and late. Figure 11 identifies an additional confound when a real image must first be inverted. Start from known noise when testing the editing mechanism.

## 10–20 min · Try to fool your own metric on paper

B optimizes a noisy latent. Algorithm 1 and Equation 2 extract subject maps, apply normalization and spatial smoothing, then minimize

$$L=\max_s (1-\max_p A_{ps})=1-\min_s\max_p A_{ps}.$$

At a unique worst subject and unique peak the immediate derivative selects that smoothed peak. Smoothing sends influence to neighboring raw pixels. Tie handling matters. This objective encourages existence of strong evidence somewhere.

Consider two possible effective maps after processing. Each tuple lists (kettle, cup, other) for one spatial region.

| Map | Left | Right |
|---|---|---|
| Shared | (.45,.45,.10) | (.05,.05,.90) |
| Separate | (.45,.05,.50) | (.05,.45,.50) |

Both score .55 loss. The best **distinct-region** assignment has mean subject score .25 for Shared and .45 for Separate. Real objects can overlap, so separation alone cannot certify correctness either. B’s Table 2 asks 65 respondents to choose sets matching prompts. The 77.16% object–object preference for the method concerns that choice task. It cannot be read as a per-image rate of two distinct objects with correctly bound attributes.

## 20–32 min · A fair local comparison

**Local mini-study.** On 24 GB, use a small authorized text-conditioned diffusion checkpoint at 512 pixels, batch one. Work only with illustrated household objects. Cross same-shape and changed-shape noun swaps. Reuse 12 initial noises for each of eight prompt families. Compare the unmodified solver, short versus long aligned map injection and one latent update with a capped gradient norm. Hold classifier-free guidance and scheduler fixed. For unequal subtoken counts declare the alignment explicitly. Record extra model evaluations and peak memory. Discard gradient graphs after each step.

Have a blinded reader mark object count, spatial relation, attribute binding and preservation of the unchanged object separately. Include a no-op prompt edit. If maps improve while correct bindings stay flat, favor the proxy explanation. If preserving geometry only helps shape-compatible substitutions, limit the claim accordingly. Resample prompt families with all paired seeds together.

**Close the tabs.** On day 2 recover the three scalar outputs. On day 9 explain the map tie and why a user preference can still matter. On day 30 propose an intervention on the value stream that might leave every displayed heatmap unchanged.

---

[All walks](README.md) · [Check the numbers](checks.py) with `python checks.py 08` · [Source ledger](sources.csv)
