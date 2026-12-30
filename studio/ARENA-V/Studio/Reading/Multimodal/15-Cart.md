# 15 · The same button moves two carts in opposite directions

**0–3 min · Predict.** A model infers a discrete code from a pair of frames. A policy can use it to drive a cart after a handful of labeled examples. Does that code mean “left” in a new room? Before reading, distinguish three experiments measuring transition reconstruction, recovery of the operator’s command and the effect of intervening on a latent.

**A · Bruce et al.** [Genie: Generative Interactive Environments](https://arxiv.org/pdf/2402.15391v1#page=4)<br>
2402.15391v1 · pp. 4–5 Figs. 3, 5 and 8, p. 9 §3.3 and Fig. 15, p. 25 Appendix E

**B · Colombo et al.** [Decodable, Not Transferable: Latent Actions Across Worlds](https://arxiv.org/pdf/2612.06101v1#page=3)<br>
2612.06101v1 · p. 3 §§2.2–2.3, p. 4 Table 1, pp. 6–8 Tables 2–4, pp. 11–12 Appendix A.3

## 3–12 min · Locate the supervision that closes the loop

In A’s Figure 3 draw two information paths. The tokenizer compresses observations. A latent action model infers a compact code from transitions. A dynamics model uses tokens and codes to predict future tokens. At interactive inference the user chooses the code. Draw a line through the parts of the training-time inverse model that Figure 8 no longer needs. A code can steer predicted motion without matching a particular button in the external system.

Read the policy experiment on page 9 and immediately jump to Appendix E. A frozen model labels expert videos with latent actions. A policy learns those labels. A dictionary constructed from a small amount of **target expert action data** maps latent outputs onto real controls. The reported adaptation with as few as 200 expert labels is interesting precisely because it is a low-label transfer test. Requiring a fixed decoder with zero target labels would ask a different question. Check that the frames compared by the labeler include a successor unavailable to a policy at decision time.

## 12–20 min · Challenge the invariant-code interpretation

B probes different encoders, including AdaWorld and Olaf-World, under a separate protocol from Genie. On the Retro corpus it separates known environments from 39 environments omitted from fitting. Begin with Table 1’s identical-frame null transitions. Then note the strong environment identification even from null transitions in Table 2. A flexible probe can use visual context to interpret the very same motion differently.

In Table 3 take the **same fitted probe** across columns. For AdaWorld a two-hidden-layer probe goes from 71.1 to 40.8, a drop of 30.3 points. The linear probe goes from 45.3 to 42.2. Nonlinearity buys 25.8 points within familiar environments and loses 1.4 points on unfamiliar ones. Table 4 shows that the nonlinear predictor still beats the environment-specific majority baseline in about 85% of held-out games. “Some transfer” and “a large generalization gap” fit the same observations. Check Appendix A.3 and the fixed-spacing sensitivity discussion before blaming the objective. Input timing, label semantics, latent widths and visual dynamics differ.

## 20–33 min · Prove that reconstruction can be perfect

**Invented model.** Commands $u$ are equiprobable ±1. A camera orientation $g$ is equiprobable ±1 across rooms. The transition code is apparent displacement $z=gu$. With $x'=x+z$, next-screen prediction is exact. Given $z$ alone, either command is equally likely. A context-aware decoder $u=gz$ is perfect. A decoder fitted only on $g=1$ scores **zero** on $g=-1$. One noiseless labeled example identifies the new orientation. This nonidentifiability example does not identify the source of B’s gap.

**Local mini-study.** Render original cart trajectories with independently varied camera, dynamics, surface color and stochastic drift. Record actual commands and pixel displacement separately. Train a tiny inverse model plus a forward predictor, withholding whole camera–dynamics combinations. On CPU or 24 GB, compare fixed global linear and nonlinear probes, identical-frame controls, and calibration curves with 0, 1, 5 and 20 target labels. Match transition duration across commands. Test both offline accuracy and successful arrival at a held-out position under intervention. If codes predict only camera motion, arrivals should fail when the view changes. Bootstrap environments, keeping repeated trajectories together.

**Close the tabs.** On day 2 derive the 50%, 0% and 100% results. On day 9 distinguish adaptation from a shared decoder. On day 30 return to the bicycle in walk 05. State whether your representation should preserve physical identity, image location or action meaning under reflection, and design a test that would reject your choice.

---

[All walks](README.md) · [Check the numbers](checks.py) with `python checks.py 15` · [Source ledger](sources.csv)
