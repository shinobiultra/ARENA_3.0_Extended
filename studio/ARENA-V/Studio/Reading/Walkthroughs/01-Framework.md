# 01 · Follow one write all the way to the decision

**Question.** A vision model attends strongly to the word printed across a photograph. Would blanking its value or moving attention away necessarily help? Write a sign and a reason. Keep the answer folded.

**Primary reading.** Elhage et al., [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html), 2021 research article. Desk A3, W03. Bring a pen, a two-dimensional vector and a 24-minute timer.

## Read the simplifications before the result

| Minute | Action | What to keep |
|---|---|---|
| 0–3 | In [Model Simplifications](https://transformer-circuits.pub/2021/framework/index.html#model-simplifications), mark the omitted nonlinearities. | The clean path decomposition concerns attention-only models under stated simplifications. A general vision transformer has MLPs and normalization. |
| 3–8 | Cover the equation in [Attention Heads are Independent and Additive](https://transformer-circuits.pub/2021/framework/index.html#architecture-attn-independent). Split the output projection horizontally. | Prove equality of the stacked implementation and the sum of writes. Name the boundary at which it holds. |
| 8–13 | Read [the QK/OV split](https://transformer-circuits.pub/2021/framework/index.html#splitting-attention-head-terms-into-circuits) and [the freezing argument](https://transformer-circuits.pub/2021/framework/index.html#ov-and-qk-independence). | One two-index matrix chooses sources. Another describes how a source would affect the output if selected. |
| 13–17 | In [Three Kinds of Composition](https://transformer-circuits.pub/2021/framework/index.html#three-kinds-of-composition), sketch an earlier write arriving at a later query, key or value. | Mark which branches can change the attention distribution. |
| 17–24 | Before trusting the composition graph, search the article for **Correction: Attention Head Composition Diagram** at the end. Then do the audit below. | Annotate one claim that survives and one that weakens. |

## Build the equation on a blank page

Use column vectors $x_j\in\mathbb R^d$, query and key width $k$, and value width $v$. Each of $W_Q,W_K$ has shape $k\times d$, $W_V$ has $v\times d$, and one head’s output block $W_O$ has $d\times v$. Assume no bias or position-dependent transform in this calculation. Let $A_{ij}$ be attention from destination $i$ to source $j$.

$$
s_{ij}=x_i^\top W_Q^\top W_K x_j/\sqrt{k},\qquad
A_{ij}=\operatorname{softmax}_j(s_{ij}),\qquad
y_i=\sum_j A_{ij}W_O W_V x_j .
$$

Dot the write with a signed readout $u$, such as the difference between two vocabulary directions. The source contribution in this linear accounting is $A_{ij}u^\top W_O W_V x_j$. The norm of the value still leaves the sign unknown. A larger weight on one source also removes mass from the others.

**Cover and compute.** Two patches, label and background, get weights $(.8,.2)$. Their projected values are $(1,-2)$. Predict the readout for each repair. First transfer weight to make the pair $(.2,.8)$. Second keep the original weights but replace the label’s projected value with zero. Then do both. Could a dominant label attention score be supporting the correct class?

<details><summary>Derivation and correction audit</summary>

The original score is $.8-.4=.4$. Changing routing alone gives $.2-1.6=-1.4$. Changing content alone gives $-.4$. Both give $-1.6$. The joint change is $-2$, whereas the two individual changes sum to $-2.6$. Their difference is $+.6$, the product of the changes in the first weight and the first projected value. A single bilinear operation can create interaction even before a nonlinear readout.

Stacking gives $[O_1\ O_2][h_1^\top\ h_2^\top]^\top=O_1h_1+O_2h_2$. Count an output bias once if present. This identity at a fixed forward pass leaves open what downstream layers will recompute.

The authors report a matrix-product ordering bug affecting one diagram. Their corrected interpretation retains the role of previous-token K-composition. Two induction heads also draw on a head attending to several recent tokens. To see the danger, take

$$
A=\begin{bmatrix}1&0\\0&0\end{bmatrix},\quad
B=\begin{bmatrix}0&1\\0&0\end{bmatrix}.
$$

$AB=B$ has Frobenius norm 1 and $BA=0$ has norm 0. Both traces are zero. A cyclic identity for a trace cannot justify rotating a product inside an arbitrary norm. This is a reduced counterexample, distinct from the original implementation.

</details>

## Transfer to the real model

Use the [V3 final-block experiment](../../Vision/03-Routing.ipynb). The article’s decomposition gives an accounting boundary. Ask which subsequent MLP, normalization and unembedding operations the actual score includes. Hold query and residual fixed. Compare the four key/value corners once before and once after those operations if you rerun from weights. A plausible rival is a helpful label head with an adverse downstream readout. A sign reversal across boundaries would weaken a claim about the head alone.

**Return from memory.** After two days derive the dimensions of both products. After nine days explain the correction using your own two matrices. After one month design a cross-attention control for an audio query retrieving image patches. The minimal answer identifies which modality supplies each matrix input and what stays fixed when a source changes.

[Next · induction](02-Induction.md) · [Sprint map](README.md)
