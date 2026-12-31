# When the better reconstruction is the worse intervention

[Exercise](02-Oracle.ipynb) · [Worked notebook](02-Oracle-solutions.ipynb) · [Experimental design](Design.md) · [Full results](Results.md)

A reader misses questions about a blue horizontal symbol. You know its true identity, its color and the encoder. Should you reconstruct its exact hidden state, approximate an additive state or leave it alone? Make separate forecasts for **state error** and **answer accuracy**.

## How to run

Open the exercise in a fresh [Studio](../requirements.txt) kernel. Everything runs offline on CPU. Keep the adjacent Binding and Replication directories and the unmodified study code. The loader checks the recorded source fingerprints. The notebook reads both result panels, trains one small reader in memory and writes no results. Live retraining can vary by PyTorch build. The recorded study used PyTorch 2.16.0+cpu with one thread.

| Route | Exercises | What to bring to a meeting |
|---|---|---|
| Geometry, 35–50 min | 1–3 | A shared tile classifier, an argument about affine rank and an exact seven-observation reconstruction |
| Causality, 35–55 min | 4–6 | Two instability calculations, a probe control and an explicit RGB witness for a patch intervention |
| Evidence, 20–35 min | 7–8 | A coordinate-change proof and a descriptive analysis of which held hues drive the contrast |

Run in order the first time. The algebra needs matrix multiplication, rank, LayerNorm and a willingness to check dimensions. Exercise 6 uses a linear program with 108 unknowns. An objective of zero asks whether a feasible point exists. Verify its answer in the model.

## What counts as a defense

- Distinguish a tile classifier with a known boundary from the reader that must bind a query to a tile.
- Show which extra information each oracle receives. Identify an edit that can change behavior and a reconstruction that must preserve logits.
- Distinguish a valid RGB range from the support of the renderer. Report which constraints your solver satisfied.
- Mark horizontal–blue as a deliberately selected example. Use the complete blocks for frequency statements. Removing held-hue fits leaves the training sets intact.

Revisit [X28 on activation patching](https://arxiv.org/abs/2309.16042). Before looking at Figure 2 and Table 1, predict how changing the donor or the outcome scale could change a ranking. One week later derive the seven weights and the worst-case error bound from memory. A month later propose a new image–question experiment with matched donors, blind held templates and a criterion that could falsify your account.
